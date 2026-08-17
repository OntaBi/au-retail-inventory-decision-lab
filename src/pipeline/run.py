from pathlib import Path
import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "data" / "generated"
RUN = ROOT / "data" / "runtime"
OUT = ROOT / "outputs" / "runtime"

SEED = 42


def log(message):
    print(f"[AU Retail] {message}", flush=True)


def section(title):
    print()
    print(title)
    print("-" * 58)


def dims():
    dates = pd.read_csv(GEN / "dim_date_au.csv", parse_dates=["date"])
    sites = pd.read_csv(GEN / "dim_site_au.csv")
    products = pd.read_csv(GEN / "dim_product_au.csv")
    cfcs = pd.read_csv(GEN / "dim_cfc_au.csv")
    return dates, sites, products, cfcs


def generate(quick):
    log("1/5 Generating synthetic Australian retail demand...")

    dates, sites, products, _ = dims()

    if quick:
        dates = dates.tail(365).reset_index(drop=True)
        sites = sites.head(12).copy()
        products = products.head(300).copy()

    carry = {
        "Flagship": 0.90,
        "Large": 0.80,
        "Standard": 0.66,
    }

    rows = []

    for _, store in sites.iterrows():
        rng = np.random.default_rng(SEED + int(str(store.site_id)[-3:]))

        products_store = products[
            rng.random(len(products)) < carry.get(store.site_tier, 0.75)
        ].copy()

        base_demand = (
            products_store.base_daily_demand.to_numpy(float)
            * float(store.demand_index)
            * rng.lognormal(0, 0.30, len(products_store))
        )

        sku = products_store.sku_id.to_numpy()
        category = products_store.category.to_numpy()
        subcategory = products_store.subcategory.to_numpy()
        rrp = products_store.rrp_aud.to_numpy(float)

        for day in dates.itertuples(index=False):
            seasonality = {
                1: 0.86,
                2: 0.82,
                3: 0.85,
                4: 0.85,
                5: 0.87,
                6: 0.94,
                7: 0.86,
                8: 0.87,
                9: 0.88,
                10: 0.93,
                11: 1.15,
                12: 1.33,
            }[int(day.month)]

            demand_lambda = base_demand * seasonality

            if bool(day.is_weekend):
                demand_lambda *= 1.10

            event = "" if pd.isna(day.event) else str(day.event)

            if event:
                demand_lambda *= 1.15

            if day.month in [5, 6, 7, 8]:
                heater_multiplier = {
                    "Cool Temperate": 2.00,
                    "Temperate": 1.55,
                    "Warm": 0.70,
                }.get(store.climate_band, 1.00)

                fan_multiplier = 0.45

            elif day.month in [11, 12, 1, 2]:
                heater_multiplier = 0.40

                fan_multiplier = {
                    "Cool Temperate": 1.15,
                    "Temperate": 1.65,
                    "Warm": 2.10,
                }.get(store.climate_band, 1.00)

            else:
                heater_multiplier = 0.85
                fan_multiplier = 0.85

            demand_lambda = np.where(
                subcategory == "Heaters",
                demand_lambda * heater_multiplier,
                demand_lambda,
            )

            demand_lambda = np.where(
                subcategory == "Fans",
                demand_lambda * fan_multiplier,
                demand_lambda,
            )

            promo = rng.random(len(products_store)) < (
                0.10 if event else 0.03
            )

            discount = np.zeros(len(products_store))

            if promo.any():
                discount[promo] = rng.choice(
                    [0.10, 0.15, 0.20, 0.25, 0.30],
                    promo.sum(),
                )

                demand_lambda[promo] *= (
                    1 + 1.40 * discount[promo]
                )

            units = rng.poisson(
                np.clip(demand_lambda, 0.0001, None)
            )

            keep = units > 0

            if keep.any():
                rows.append(
                    pd.DataFrame(
                        {
                            "date": day.date,
                            "site_id": store.site_id,
                            "state": store.state,
                            "climate_band": store.climate_band,
                            "sku_id": sku[keep],
                            "category": category[keep],
                            "subcategory": subcategory[keep],
                            "units": units[keep],
                            "rrp_aud": rrp[keep],
                            "selling_price": np.round(
                                rrp[keep] * (1 - discount[keep]),
                                2,
                            ),
                            "event": event,
                        }
                    )
                )

    fact = pd.concat(rows, ignore_index=True)

    fact.to_csv(
        RUN / "fact_sales.csv.gz",
        index=False,
        compression="gzip",
    )

    log(
        f"Generated {len(fact):,} active sales rows | "
        f"{fact.site_id.nunique():,} stores | "
        f"{fact.sku_id.nunique():,} SKUs"
    )

    return fact


def create_eda(fact):
    log("2/5 Building demand matrix and EDA outputs...")

    fact["date"] = pd.to_datetime(fact["date"])

    monthly = (
        fact.assign(
            month=fact["date"].dt.to_period("M").astype(str)
        )
        .groupby("month", as_index=False)
        .units.sum()
    )

    monthly.to_csv(
        OUT / "monthly_units.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        monthly["month"],
        monthly["units"],
    )

    ax.set_title(
        "Synthetic Australian Tech Retail - Monthly Units"
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Units")
    ax.tick_params(axis="x", rotation=90)

    fig.tight_layout()

    fig.savefig(
        OUT / "monthly_units.png",
        dpi=140,
    )

    plt.close(fig)


def build_matrix(fact):
    fact["date"] = pd.to_datetime(fact["date"])

    keys = (
        fact[
            [
                "site_id",
                "sku_id",
                "state",
                "climate_band",
                "category",
                "subcategory",
                "rrp_aud",
            ]
        ]
        .drop_duplicates(["site_id", "sku_id"])
        .reset_index(drop=True)
    )

    all_dates = pd.date_range(
        fact.date.min(),
        fact.date.max(),
        freq="D",
    )

    key_index = {
        (row.site_id, row.sku_id): i
        for i, row in keys.iterrows()
    }

    date_index = {
        date: i
        for i, date in enumerate(all_dates)
    }

    demand_matrix = np.zeros(
        (len(keys), len(all_dates)),
        dtype=np.float32,
    )

    daily = (
        fact.groupby(
            ["site_id", "sku_id", "date"],
            as_index=False,
        )
        .units.sum()
    )

    for row in daily.itertuples(index=False):
        demand_matrix[
            key_index[(row.site_id, row.sku_id)],
            date_index[pd.Timestamp(row.date)],
        ] = row.units

    np.savez_compressed(
        RUN / "demand_matrix.npz",
        units=demand_matrix,
    )

    keys.to_csv(
        RUN / "series_metadata.csv",
        index=False,
    )

    log(
        f"Demand matrix: "
        f"{demand_matrix.shape[0]:,} series x "
        f"{demand_matrix.shape[1]:,} days"
    )

    return demand_matrix, keys, all_dates


def score(y_true, y_pred):
    denominator = np.abs(y_true).sum()

    wape = (
        float(np.abs(y_true - y_pred).sum() / denominator)
        if denominator
        else 0.0
    )

    bias = (
        float((y_pred - y_true).sum() / denominator)
        if denominator
        else 0.0
    )

    mae = float(mean_absolute_error(y_true, y_pred))

    return mae, wape, bias


def forecast(demand_matrix, keys, all_dates, quick):
    log("3/5 Training baseline + XGBoost + routed forecast...")

    n_series, n_days = demand_matrix.shape

    historical_rate = (
        demand_matrix[:, : n_days - 35] > 0
    ).mean(axis=1)

    velocity = np.select(
        [
            historical_rate <= 0.03,
            historical_rate <= 0.08,
            historical_rate <= 0.18,
        ],
        [
            "Very Low",
            "Low",
            "Medium",
        ],
        default="High",
    )

    category_code = pd.Categorical(
        keys.category
    ).codes

    subcategory_code = pd.Categorical(
        keys.subcategory
    ).codes

    site_code = pd.Categorical(
        keys.site_id
    ).codes

    def make_features(t):
        rolling_28 = demand_matrix[:, t - 27 : t + 1]

        X = np.column_stack(
            [
                demand_matrix[:, t],
                demand_matrix[:, t - 6],
                demand_matrix[:, t - 13],
                demand_matrix[:, t - 27],
                demand_matrix[:, t - 6 : t + 1].sum(axis=1),
                rolling_28.sum(axis=1),
                rolling_28.mean(axis=1),
                rolling_28.std(axis=1),
                (rolling_28 > 0).mean(axis=1),
                np.full(
                    n_series,
                    pd.Timestamp(all_dates[t]).month,
                ),
                category_code,
                subcategory_code,
                site_code,
                keys.rrp_aud.to_numpy(float),
            ]
        ).astype(np.float32)

        y = demand_matrix[
            :,
            t + 1 : t + 8,
        ].sum(axis=1)

        return X, y

    validation_origins = np.arange(
        n_days - 35,
        n_days - 7,
    )

    training_origins = np.arange(
        60,
        validation_origins.min() - 1,
        28 if quick else 14,
    )

    X_train = []
    y_train = []

    for t in training_origins:
        X, y = make_features(t)

        X_train.append(X)
        y_train.append(y)

    X_train = np.vstack(X_train)
    y_train = np.concatenate(y_train)

    model = XGBRegressor(
        n_estimators=80 if quick else 200,
        max_depth=6,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        n_jobs=4,
        random_state=SEED,
        objective="reg:squarederror",
    )

    model.fit(
        X_train,
        y_train,
    )

    actual_all = []
    baseline_all = []
    xgb_all = []
    routed_all = []

    for t in validation_origins:
        X, actual = make_features(t)

        baseline = (
            0.5
            * demand_matrix[
                :,
                t - 6 : t + 1,
            ].sum(axis=1)
            + 0.5
            * demand_matrix[
                :,
                t - 13 : t - 6,
            ].sum(axis=1)
        )

        xgb = np.clip(
            model.predict(X),
            0,
            None,
        )

        routed = np.where(
            np.isin(
                velocity,
                ["Medium", "High"],
            ),
            xgb,
            baseline,
        )

        actual_all.append(actual)
        baseline_all.append(baseline)
        xgb_all.append(xgb)
        routed_all.append(routed)

    actual_all = np.concatenate(actual_all)
    baseline_all = np.concatenate(baseline_all)
    xgb_all = np.concatenate(xgb_all)
    routed_all = np.concatenate(routed_all)

    model_results = []

    for model_name, predictions in [
        ("50/50 baseline", baseline_all),
        ("XGBoost", xgb_all),
        ("Routed forecast", routed_all),
    ]:
        mae, wape, bias = score(
            actual_all,
            predictions,
        )

        model_results.append(
            {
                "model": model_name,
                "mae": mae,
                "wape": wape,
                "bias": bias,
            }
        )

    model_results = pd.DataFrame(model_results)

    model_results.to_csv(
        OUT / "model_comparison.csv",
        index=False,
    )

    section("Forecast validation")

    print(
        f"{'Model':<20}"
        f"{'MAE':>10}"
        f"{'WAPE':>12}"
        f"{'Bias':>12}"
    )

    for row in model_results.itertuples(index=False):
        print(
            f"{row.model:<20}"
            f"{row.mae:>10.3f}"
            f"{row.wape:>11.1%}"
            f"{row.bias:>11.1%}"
        )

    latest_origin = validation_origins[-1]

    X_latest, actual_latest = make_features(
        latest_origin
    )

    baseline_latest = (
        0.5
        * demand_matrix[
            :,
            latest_origin - 6 : latest_origin + 1,
        ].sum(axis=1)
        + 0.5
        * demand_matrix[
            :,
            latest_origin - 13 : latest_origin - 6,
        ].sum(axis=1)
    )

    xgb_latest = np.clip(
        model.predict(X_latest),
        0,
        None,
    )

    forecast_latest = np.where(
        np.isin(
            velocity,
            ["Medium", "High"],
        ),
        xgb_latest,
        baseline_latest,
    )

    return (
        forecast_latest,
        actual_latest,
        velocity,
    )


def decisions(
    keys,
    forecast_7d,
    actual_7d,
    velocity,
):
    log("4/5 Simulating inventory and availability...")

    rng = np.random.default_rng(
        SEED + 99
    )

    daily_rate = np.maximum(
        forecast_7d / 7,
        0.02,
    )

    target_stock = np.ceil(
        daily_rate * 35
    ).astype(int)

    closing_soh = np.maximum(
        np.round(
            target_stock
            * rng.lognormal(
                0,
                0.50,
                len(keys),
            )
            - rng.poisson(
                np.maximum(
                    forecast_7d * 0.35,
                    0.1,
                )
            )
        ).astype(int),
        0,
    )

    inbound = np.where(
        rng.random(len(keys)) < 0.16,
        np.ceil(
            daily_rate
            * rng.integers(
                2,
                9,
                len(keys),
            )
        ).astype(int),
        0,
    )

    result = keys.copy()

    result["velocity_band"] = velocity
    result["forecast_7d"] = forecast_7d
    result["actual_next7"] = actual_7d
    result["closing_soh"] = closing_soh
    result["inbound"] = inbound

    result["shortfall"] = np.maximum(
        result.forecast_7d
        - result.closing_soh
        - result.inbound,
        0,
    )

    result["excess"] = np.maximum(
        result.closing_soh
        - np.ceil(
            result.forecast_7d * 4
        ),
        0,
    )

    donors = {
        sku: group[
            group.excess > 0
        ].sort_values(
            "excess",
            ascending=False,
        )
        for sku, group
        in result.groupby("sku_id")
    }

    actions = []

    for _, row in result.iterrows():
        need = int(
            np.ceil(
                row.shortfall
            )
        )

        action = "NO ACTION"
        quantity = 0
        cost = 0.0

        if need > 0:
            candidates = donors.get(
                row.sku_id,
                pd.DataFrame(),
            )

            if len(candidates):
                candidates = candidates[
                    candidates.site_id
                    != row.site_id
                ]

            if len(candidates):
                quantity = min(
                    need,
                    int(
                        candidates.iloc[0].excess
                    ),
                )

                expected_margin = (
                    quantity
                    * row.rrp_aud
                    * 0.93
                    * 0.30
                )

                if (
                    quantity > 0
                    and expected_margin >= 25
                ):
                    action = "TRANSFER STOCK"
                    cost = (
                        8
                        + 1.75
                        * quantity
                    )

            if action == "NO ACTION":
                cfc_available = int(
                    rng.integers(
                        0,
                        6,
                    )
                )

                if cfc_available > 0:
                    action = "REPLENISH FROM CFC"

                    quantity = min(
                        need,
                        cfc_available,
                    )

                    cost = (
                        4
                        + 0.65
                        * quantity
                    )

                else:
                    action = (
                        "MONITOR / ACCEPT RISK"
                    )

                    quantity = 0
                    cost = 0

        actions.append(
            (
                action,
                quantity,
                cost,
            )
        )

    result[
        [
            "recommended_action",
            "action_qty",
            "action_cost",
        ]
    ] = pd.DataFrame(
        actions,
        index=result.index,
    )

    log(
        f"Availability risks identified: "
        f"{(result.shortfall > 0).sum():,}"
    )

    log("5/5 Evaluating recommendations...")

    result["lost_no_action"] = np.maximum(
        result.actual_next7
        - result.closing_soh
        - result.inbound,
        0,
    )

    result["lost_with_action"] = np.maximum(
        result.actual_next7
        - result.closing_soh
        - result.inbound
        - result.action_qty,
        0,
    )

    result["units_protected"] = (
        result.lost_no_action
        - result.lost_with_action
    )

    result["sales_protected"] = (
        result.units_protected
        * result.rrp_aud
        * 0.93
    )

    result["margin_protected"] = (
        result.sales_protected
        * 0.30
    )

    result["net_margin_benefit"] = (
        result.margin_protected
        - result.action_cost
    )

    result.to_csv(
        OUT / "recommendation_queue.csv",
        index=False,
    )

    summary = {
        "series": int(len(result)),
        "risk_series": int(
            (result.shortfall > 0).sum()
        ),
        "lost_units_no_action": float(
            result.lost_no_action.sum()
        ),
        "lost_units_with_action": float(
            result.lost_with_action.sum()
        ),
        "units_protected": float(
            result.units_protected.sum()
        ),
        "sales_protected": float(
            result.sales_protected.sum()
        ),
        "net_margin_benefit": float(
            result.loc[
                result.action_qty > 0,
                "net_margin_benefit",
            ].sum()
        ),
        "action_mix": (
            result.recommended_action
            .value_counts()
            .to_dict()
        ),
    }

    (
        OUT
        / "pipeline_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    section("Business impact")

    print(
        f"{'SKU x Site series':<32}"
        f"{summary['series']:>12,.0f}"
    )

    print(
        f"{'Availability risks':<32}"
        f"{summary['risk_series']:>12,.0f}"
    )

    print(
        f"{'Lost units - no action':<32}"
        f"{summary['lost_units_no_action']:>12,.0f}"
    )

    print(
        f"{'Lost units - with action':<32}"
        f"{summary['lost_units_with_action']:>12,.0f}"
    )

    print(
        f"{'Units protected':<32}"
        f"{summary['units_protected']:>12,.0f}"
    )

    print(
        f"{'Sales protected':<32}"
        f"${summary['sales_protected']:>11,.0f}"
    )

    print(
        f"{'Net margin benefit':<32}"
        f"${summary['net_margin_benefit']:>11,.0f}"
    )

    print()

    print("Recommended actions")

    for action, count in (
        result.recommended_action
        .value_counts()
        .items()
    ):
        print(
            f"  {action:<28}"
            f"{count:>8,}"
        )

    return result


def run(quick=False):
    RUN.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = time.time()

    mode = (
        "QUICK"
        if quick
        else "FULL"
    )

    section(
        f"AU Retail Availability Analytics - "
        f"{mode} Pipeline"
    )

    fact = generate(quick)

    create_eda(fact)

    demand_matrix, keys, all_dates = (
        build_matrix(fact)
    )

    (
        forecast_latest,
        actual_latest,
        velocity,
    ) = forecast(
        demand_matrix,
        keys,
        all_dates,
        quick,
    )

    decisions(
        keys,
        forecast_latest,
        actual_latest,
        velocity,
    )

    elapsed = time.time() - start

    print()
    log(
        f"Pipeline complete in "
        f"{elapsed:.1f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Run a smaller 12-store, "
            "300-product, 365-day QA build."
        ),
    )

    args = parser.parse_args()

    run(args.quick)