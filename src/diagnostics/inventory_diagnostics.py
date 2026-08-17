from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "outputs" / "runtime"
DIAGNOSTICS = ROOT / "outputs" / "diagnostics"


def section(title):
    print()
    print(title)
    print("-" * 72)


def load_data():
    queue = pd.read_csv(
        RUNTIME / "recommendation_queue.csv"
    )

    return queue


def add_diagnostics(df):
    df = df.copy()

    df["forecast_error"] = (
        df["forecast_7d"]
        - df["actual_next7"]
    )

    df["absolute_error"] = (
        df["forecast_error"].abs()
    )

    df["underforecast_units"] = np.maximum(
        df["actual_next7"]
        - df["forecast_7d"],
        0,
    )

    df["overforecast_units"] = np.maximum(
        df["forecast_7d"]
        - df["actual_next7"],
        0,
    )

    df["available_supply"] = (
        df["closing_soh"]
        + df["inbound"]
    )

    df["forecast_cover_ratio"] = np.where(
        df["forecast_7d"] > 0,
        df["available_supply"]
        / df["forecast_7d"],
        np.nan,
    )

    df["actual_cover_ratio"] = np.where(
        df["actual_next7"] > 0,
        df["available_supply"]
        / df["actual_next7"],
        np.nan,
    )

    df["projected_overstock_units"] = np.maximum(
        df["available_supply"]
        - df["forecast_7d"],
        0,
    )

    df["actual_surplus_units"] = np.maximum(
        df["available_supply"]
        - df["actual_next7"],
        0,
    )

    df["inventory_value"] = (
        df["closing_soh"]
        * df["rrp_aud"]
    )

    df["projected_overstock_value"] = (
        df["projected_overstock_units"]
        * df["rrp_aud"]
    )

    return df


def forecast_by_segment(df, column):
    rows = []

    for segment, group in df.groupby(
        column,
        dropna=False,
    ):
        actual = group["actual_next7"].sum()

        absolute_error = (
            group["absolute_error"].sum()
        )

        forecast_error = (
            group["forecast_error"].sum()
        )

        wape = (
            absolute_error / actual
            if actual > 0
            else np.nan
        )

        bias = (
            forecast_error / actual
            if actual > 0
            else np.nan
        )

        rows.append(
            {
                column: segment,
                "series": len(group),
                "actual_units": actual,
                "forecast_units":
                    group["forecast_7d"].sum(),
                "absolute_error_units":
                    absolute_error,
                "wape": wape,
                "bias": bias,
                "underforecast_units":
                    group["underforecast_units"].sum(),
                "overforecast_units":
                    group["overforecast_units"].sum(),
            }
        )

    return pd.DataFrame(rows)


def inventory_summary(df):
    return pd.DataFrame(
        {
            "metric": [
                "SKU x Site series",
                "Projected availability risks",
                "Actual shortage series",
                "Projected overstock series",
                "Inventory value",
                "Projected overstock value",
                "Lost units - no action",
                "Lost units - with action",
                "Units protected",
                "Sales protected",
                "Net margin benefit",
            ],
            "value": [
                len(df),
                (df["shortfall"] > 0).sum(),
                (df["lost_no_action"] > 0).sum(),
                (
                    df["projected_overstock_units"]
                    > 0
                ).sum(),
                df["inventory_value"].sum(),
                df[
                    "projected_overstock_value"
                ].sum(),
                df["lost_no_action"].sum(),
                df["lost_with_action"].sum(),
                df["units_protected"].sum(),
                df["sales_protected"].sum(),
                df["net_margin_benefit"].sum(),
            ],
        }
    )


def imbalance_opportunities(df):
    shortages = df[
        df["shortfall"] > 0
    ].copy()

    excess = df[
        df["excess"] > 0
    ].copy()

    shortage_skus = set(
        shortages["sku_id"]
    )

    excess_skus = set(
        excess["sku_id"]
    )

    overlapping_skus = (
        shortage_skus
        & excess_skus
    )

    overlap_shortages = shortages[
        shortages["sku_id"].isin(
            overlapping_skus
        )
    ]

    return pd.DataFrame(
        {
            "metric": [
                "SKUs with projected shortage",
                "SKUs with excess elsewhere",
                "Shortage SKU x Site positions",
                "Shortage positions with network excess",
            ],
            "value": [
                shortages["sku_id"].nunique(),
                len(overlapping_skus),
                len(shortages),
                len(overlap_shortages),
            ],
        }
    )


def print_percent(value):
    if pd.isna(value):
        return "n/a"

    return f"{value:.1%}"


def run():
    DIAGNOSTICS.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_data()

    df = add_diagnostics(df)

    velocity = forecast_by_segment(
        df,
        "velocity_band",
    )

    category = forecast_by_segment(
        df,
        "category",
    )

    state = forecast_by_segment(
        df,
        "state",
    )

    inventory = inventory_summary(df)

    imbalance = imbalance_opportunities(df)

    velocity.to_csv(
        DIAGNOSTICS
        / "forecast_by_velocity.csv",
        index=False,
    )

    category.to_csv(
        DIAGNOSTICS
        / "forecast_by_category.csv",
        index=False,
    )

    state.to_csv(
        DIAGNOSTICS
        / "forecast_by_state.csv",
        index=False,
    )

    inventory.to_csv(
        DIAGNOSTICS
        / "inventory_summary.csv",
        index=False,
    )

    imbalance.to_csv(
        DIAGNOSTICS
        / "inventory_imbalance.csv",
        index=False,
    )

    section(
        "Forecast diagnostic by velocity"
    )

    display = velocity.copy()

    display["WAPE"] = (
        display["wape"]
        .apply(print_percent)
    )

    display["Bias"] = (
        display["bias"]
        .apply(print_percent)
    )

    print(
        display[
            [
                "velocity_band",
                "series",
                "actual_units",
                "WAPE",
                "Bias",
            ]
        ].to_string(
            index=False
        )
    )

    section(
        "Inventory imbalance"
    )

    print(
        imbalance.to_string(
            index=False
        )
    )

    section(
        "Diagnostic files created"
    )

    print(
        DIAGNOSTICS
    )


if __name__ == "__main__":
    run()