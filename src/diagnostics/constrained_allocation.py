from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RUNTIME = ROOT / "outputs" / "runtime"
DIAGNOSTICS = ROOT / "outputs" / "diagnostics"


CFC_REGION = {
    "VIC": "AU_CFC_01",
    "SA": "AU_CFC_01",
    "TAS": "AU_CFC_01",
    "NSW": "AU_CFC_02",
    "ACT": "AU_CFC_02",
    "QLD": "AU_CFC_03",
    "WA": "AU_CFC_03",
}


VELOCITY_WEIGHT = {
    "Very Low": 0.75,
    "Low": 1.00,
    "Medium": 1.20,
    "High": 1.50,
}


def section(title):
    print()
    print(title)
    print("-" * 80)


def load_data():
    df = pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )

    df["cfc_region"] = (
        df["state"].map(CFC_REGION)
    )

    return df


def prepare_inventory(df):
    df = df.copy()

    df["available_supply"] = (
        df["closing_soh"]
        + df["inbound"]
    )

    #
    # Donor must preserve four weeks
    # of its own forecast demand.
    #
    df["protected_stock"] = np.ceil(
        df["forecast_7d"] * 4
    )

    df["transferable_units"] = np.maximum(
        df["available_supply"]
        - df["protected_stock"],
        0,
    )

    df["projected_shortage_units"] = np.maximum(
        df["forecast_7d"]
        - df["available_supply"],
        0,
    )

    df["unit_sales_value"] = (
        df["rrp_aud"] * 0.93
    )

    df["unit_margin_value"] = (
        df["unit_sales_value"] * 0.30
    )

    df["velocity_weight"] = (
        df["velocity_band"]
        .map(VELOCITY_WEIGHT)
        .fillna(1.0)
    )

    #
    # Priority is intentionally business-led:
    # shortage size × unit margin × velocity importance.
    #
    df["allocation_priority"] = (
        df["projected_shortage_units"]
        * df["unit_margin_value"]
        * df["velocity_weight"]
    )

    return df


def estimate_transfer_cost(
    receiver_state,
    donor_state,
    quantity,
):
    if receiver_state == donor_state:
        fixed_cost = 8.0
    else:
        fixed_cost = 24.0

    variable_cost = (
        1.75 * quantity
    )

    return (
        fixed_cost
        + variable_cost
    )


def build_donor_pool(df):
    donors = df[
        df["transferable_units"] > 0
    ].copy()

    donor_stock = {}

    donor_rows = {}

    for row in donors.itertuples(
        index=False
    ):
        key = (
            row.site_id,
            row.sku_id,
        )

        donor_stock[key] = float(
            row.transferable_units
        )

        donor_rows[key] = row

    return (
        donor_stock,
        donor_rows,
    )


def get_candidates(
    receiver,
    donor_stock,
    donor_rows,
):
    candidates = []

    for key, units in (
        donor_stock.items()
    ):
        if units <= 0:
            continue

        donor_site, donor_sku = key

        if donor_sku != receiver.sku_id:
            continue

        if donor_site == receiver.site_id:
            continue

        donor = donor_rows[key]

        #
        # Only same CFC region is allowed
        # in this scenario.
        #
        if (
            donor.cfc_region
            != receiver.cfc_region
        ):
            continue

        same_state = int(
            donor.state
            == receiver.state
        )

        candidates.append(
            {
                "key": key,
                "site_id": donor.site_id,
                "state": donor.state,
                "same_state":
                    same_state,
                "available_units":
                    units,
            }
        )

    if not candidates:
        return []

    candidates = sorted(
        candidates,
        key=lambda x: (
            x["same_state"],
            x["available_units"],
        ),
        reverse=True,
    )

    return candidates


def allocate_transfer(
    receiver,
    donor_stock,
    donor_rows,
):
    remaining = float(
        receiver.projected_shortage_units
    )

    original_shortage = remaining

    transfers = []

    candidates = get_candidates(
        receiver,
        donor_stock,
        donor_rows,
    )

    for candidate in candidates:
        if remaining <= 0:
            break

        donor_key = candidate["key"]

        donor_available = (
            donor_stock[
                donor_key
            ]
        )

        if donor_available <= 0:
            continue

        quantity = min(
            remaining,
            donor_available,
        )

        if quantity <= 0:
            continue

        transfer_cost = (
            estimate_transfer_cost(
                receiver.state,
                candidate["state"],
                quantity,
            )
        )

        expected_margin = (
            quantity
            * receiver.unit_margin_value
        )

        #
        # Maintain the same economics rule:
        # protected margin must be at least
        # 3x estimated transfer cost.
        #
        if (
            expected_margin
            < transfer_cost * 3
        ):
            continue

        donor_stock[
            donor_key
        ] -= quantity

        remaining -= quantity

        transfers.append(
            {
                "donor_site_id":
                    candidate["site_id"],

                "donor_state":
                    candidate["state"],

                "same_state":
                    candidate["same_state"],

                "transfer_units":
                    quantity,

                "transfer_cost":
                    transfer_cost,
            }
        )

    transferred = (
        original_shortage
        - remaining
    )

    return (
        transferred,
        remaining,
        transfers,
    )


def run_allocation(df):
    donor_stock, donor_rows = (
        build_donor_pool(df)
    )

    shortages = (
        df[
            df[
                "projected_shortage_units"
            ]
            > 0
        ]
        .copy()
        .sort_values(
            "allocation_priority",
            ascending=False,
        )
    )

    results = []

    transfer_detail = []

    for receiver in (
        shortages.itertuples(
            index=False
        )
    ):
        (
            transferred,
            unresolved,
            transfers,
        ) = allocate_transfer(
            receiver,
            donor_stock,
            donor_rows,
        )

        if transferred <= 0:
            classification = (
                "UNRESOLVED BY TRANSFER"
            )

        elif unresolved <= 0.001:
            classification = (
                "FULLY RESOLVED"
            )

        else:
            classification = (
                "PARTIALLY RESOLVED"
            )

        total_cost = sum(
            item[
                "transfer_cost"
            ]
            for item in transfers
        )

        protected_sales = (
            transferred
            * receiver.unit_sales_value
        )

        protected_margin = (
            transferred
            * receiver.unit_margin_value
        )

        net_margin = (
            protected_margin
            - total_cost
        )

        results.append(
            {
                "site_id":
                    receiver.site_id,

                "state":
                    receiver.state,

                "cfc_region":
                    receiver.cfc_region,

                "sku_id":
                    receiver.sku_id,

                "category":
                    receiver.category,

                "subcategory":
                    receiver.subcategory,

                "velocity_band":
                    receiver.velocity_band,

                "forecast_7d":
                    receiver.forecast_7d,

                "available_supply":
                    receiver.available_supply,

                "shortage_units":
                    receiver.projected_shortage_units,

                "allocation_priority":
                    receiver.allocation_priority,

                "transfer_units":
                    transferred,

                "unresolved_units":
                    unresolved,

                "transfer_cost":
                    total_cost,

                "sales_protected":
                    protected_sales,

                "margin_protected":
                    protected_margin,

                "net_margin":
                    net_margin,

                "classification":
                    classification,

                "donor_count":
                    len(transfers),
            }
        )

        for transfer in transfers:
            transfer_detail.append(
                {
                    "receiver_site_id":
                        receiver.site_id,

                    "receiver_state":
                        receiver.state,

                    "sku_id":
                        receiver.sku_id,

                    "donor_site_id":
                        transfer[
                            "donor_site_id"
                        ],

                    "donor_state":
                        transfer[
                            "donor_state"
                        ],

                    "same_state":
                        transfer[
                            "same_state"
                        ],

                    "transfer_units":
                        transfer[
                            "transfer_units"
                        ],

                    "transfer_cost":
                        transfer[
                            "transfer_cost"
                        ],
                }
            )

    return (
        pd.DataFrame(results),
        pd.DataFrame(
            transfer_detail
        ),
        donor_stock,
    )


def build_summary(results):
    shortage_units = (
        results[
            "shortage_units"
        ].sum()
    )

    transfer_units = (
        results[
            "transfer_units"
        ].sum()
    )

    unresolved_units = (
        results[
            "unresolved_units"
        ].sum()
    )

    resolution_rate = (
        transfer_units
        / shortage_units
        if shortage_units > 0
        else 0
    )

    return pd.DataFrame(
        {
            "metric": [
                "Projected shortage positions",
                "Fully resolved positions",
                "Partially resolved positions",
                "Unresolved positions",
                "Projected shortage units",
                "Allocated transfer units",
                "Unresolved shortage units",
                "Shortage units resolved %",
                "Estimated sales protected",
                "Estimated margin protected",
                "Estimated transfer cost",
                "Estimated net margin",
            ],
            "value": [
                len(results),

                (
                    results[
                        "classification"
                    ]
                    == "FULLY RESOLVED"
                ).sum(),

                (
                    results[
                        "classification"
                    ]
                    == (
                        "PARTIALLY RESOLVED"
                    )
                ).sum(),

                (
                    results[
                        "classification"
                    ]
                    == (
                        "UNRESOLVED BY TRANSFER"
                    )
                ).sum(),

                shortage_units,

                transfer_units,

                unresolved_units,

                resolution_rate,

                results[
                    "sales_protected"
                ].sum(),

                results[
                    "margin_protected"
                ].sum(),

                results[
                    "transfer_cost"
                ].sum(),

                results[
                    "net_margin"
                ].sum(),
            ],
        }
    )


def category_summary(results):
    return (
        results.groupby(
            "category",
            as_index=False,
        )
        .agg(
            shortage_positions=(
                "sku_id",
                "size",
            ),

            shortage_units=(
                "shortage_units",
                "sum",
            ),

            transferred_units=(
                "transfer_units",
                "sum",
            ),

            unresolved_units=(
                "unresolved_units",
                "sum",
            ),

            sales_protected=(
                "sales_protected",
                "sum",
            ),

            net_margin=(
                "net_margin",
                "sum",
            ),
        )
        .sort_values(
            "net_margin",
            ascending=False,
        )
    )


def state_summary(results):
    return (
        results.groupby(
            "state",
            as_index=False,
        )
        .agg(
            shortage_positions=(
                "sku_id",
                "size",
            ),

            shortage_units=(
                "shortage_units",
                "sum",
            ),

            transferred_units=(
                "transfer_units",
                "sum",
            ),

            unresolved_units=(
                "unresolved_units",
                "sum",
            ),

            net_margin=(
                "net_margin",
                "sum",
            ),
        )
        .sort_values(
            "unresolved_units",
            ascending=False,
        )
    )


def run():
    DIAGNOSTICS.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_data()

    df = prepare_inventory(
        df
    )

    (
        results,
        transfer_detail,
        donor_stock,
    ) = run_allocation(df)

    summary = build_summary(
        results
    )

    category = category_summary(
        results
    )

    state = state_summary(
        results
    )

    results.to_csv(
        DIAGNOSTICS
        / (
            "constrained_"
            "allocation_detail.csv"
        ),
        index=False,
    )

    transfer_detail.to_csv(
        DIAGNOSTICS
        / (
            "constrained_"
            "transfer_detail.csv"
        ),
        index=False,
    )

    summary.to_csv(
        DIAGNOSTICS
        / (
            "constrained_"
            "allocation_summary.csv"
        ),
        index=False,
    )

    category.to_csv(
        DIAGNOSTICS
        / (
            "constrained_"
            "allocation_by_category.csv"
        ),
        index=False,
    )

    state.to_csv(
        DIAGNOSTICS
        / (
            "constrained_"
            "allocation_by_state.csv"
        ),
        index=False,
    )

    section(
        "Constrained allocation scenario"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    section(
        "Resolution classification"
    )

    print(
        results[
            "classification"
        ]
        .value_counts()
        .to_string()
    )

    section(
        "Top categories"
    )

    display = category.head(
        10
    ).copy()

    for col in [
        "shortage_units",
        "transferred_units",
        "unresolved_units",
        "sales_protected",
        "net_margin",
    ]:
        display[col] = (
            display[col]
            .round(1)
        )

    print(
        display.to_string(
            index=False
        )
    )

    section(
        "Unresolved shortage by state"
    )

    state_display = (
        state.copy()
    )

    for col in [
        "shortage_units",
        "transferred_units",
        "unresolved_units",
        "net_margin",
    ]:
        state_display[col] = (
            state_display[col]
            .round(1)
        )

    print(
        state_display.to_string(
            index=False
        )
    )

    section(
        "Files created"
    )

    print(
        DIAGNOSTICS
    )


if __name__ == "__main__":
    run()