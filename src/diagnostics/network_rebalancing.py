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


def section(title):
    print()
    print(title)
    print("-" * 78)


def load_data():
    df = pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )

    df["cfc_region"] = df["state"].map(CFC_REGION)

    return df


def prepare_inventory(df):
    df = df.copy()

    df["available_supply"] = (
        df["closing_soh"]
        + df["inbound"]
    )

    df["minimum_donor_stock"] = np.ceil(
        df["forecast_7d"] * 4
    )

    df["transferable_units"] = np.maximum(
        df["available_supply"]
        - df["minimum_donor_stock"],
        0,
    )

    df["projected_shortage_units"] = np.maximum(
        df["forecast_7d"]
        - df["available_supply"],
        0,
    )

    df["stock_value"] = (
        df["closing_soh"]
        * df["rrp_aud"]
    )

    df["transferable_stock_value"] = (
        df["transferable_units"]
        * df["rrp_aud"]
    )

    return df


def estimate_transfer_cost(
    receiver_state,
    donor_state,
    quantity,
):
    if receiver_state == donor_state:
        fixed_cost = 8
    else:
        fixed_cost = 24

    variable_cost = 1.75 * quantity

    return fixed_cost + variable_cost


def analyse_shortage(
    shortage_row,
    inventory,
):
    sku = shortage_row["sku_id"]

    shortage = float(
        shortage_row["projected_shortage_units"]
    )

    candidates = inventory[
        (inventory["sku_id"] == sku)
        & (
            inventory["site_id"]
            != shortage_row["site_id"]
        )
        & (
            inventory["transferable_units"]
            > 0
        )
    ].copy()

    total_network_excess = (
        candidates["transferable_units"].sum()
    )

    regional = candidates[
        candidates["cfc_region"]
        == shortage_row["cfc_region"]
    ].copy()

    regional_excess = (
        regional["transferable_units"].sum()
    )

    regional["same_state"] = (
        regional["state"]
        == shortage_row["state"]
    ).astype(int)

    regional = regional.sort_values(
        [
            "same_state",
            "transferable_units",
        ],
        ascending=[
            False,
            False,
        ],
    )

    remaining = shortage

    transfer_units = 0
    estimated_transfer_cost = 0
    donor_count = 0
    donor_sites = []

    for donor in regional.itertuples(
        index=False
    ):
        if remaining <= 0:
            break

        quantity = min(
            remaining,
            donor.transferable_units,
        )

        if quantity <= 0:
            continue

        cost = estimate_transfer_cost(
            shortage_row["state"],
            donor.state,
            quantity,
        )

        expected_margin = (
            quantity
            * shortage_row["rrp_aud"]
            * 0.93
            * 0.30
        )

        #
        # Only transfer when commercial benefit
        # materially exceeds logistics cost.
        #
        if expected_margin < cost * 3:
            continue

        transfer_units += quantity
        estimated_transfer_cost += cost

        remaining -= quantity

        donor_count += 1
        donor_sites.append(
            donor.site_id
        )

    resolved_pct = (
        transfer_units / shortage
        if shortage > 0
        else 0
    )

    unresolved_units = max(
        shortage - transfer_units,
        0,
    )

    if shortage <= 0:
        classification = "NO SHORTAGE"

    elif resolved_pct >= 0.999:
        classification = (
            "FULLY RESOLVABLE BY TRANSFER"
        )

    elif transfer_units > 0:
        classification = (
            "PARTIALLY RESOLVABLE BY TRANSFER"
        )

    elif regional_excess > 0:
        classification = (
            "REGIONAL EXCESS NOT ECONOMIC"
        )

    elif total_network_excess > 0:
        classification = (
            "EXCESS OUTSIDE REGION"
        )

    else:
        classification = (
            "NO NETWORK EXCESS"
        )

    protected_sales = (
        transfer_units
        * shortage_row["rrp_aud"]
        * 0.93
    )

    protected_margin = (
        protected_sales
        * 0.30
    )

    net_margin = (
        protected_margin
        - estimated_transfer_cost
    )

    return {
        "site_id":
            shortage_row["site_id"],

        "state":
            shortage_row["state"],

        "cfc_region":
            shortage_row["cfc_region"],

        "sku_id":
            shortage_row["sku_id"],

        "category":
            shortage_row["category"],

        "subcategory":
            shortage_row["subcategory"],

        "velocity_band":
            shortage_row.get(
                "velocity_band",
                None,
            ),

        "forecast_7d":
            shortage_row["forecast_7d"],

        "available_supply":
            shortage_row["available_supply"],

        "shortage_units":
            shortage,

        "network_excess_units":
            total_network_excess,

        "regional_excess_units":
            regional_excess,

        "feasible_donor_sites":
            donor_count,

        "donor_sites":
            ", ".join(
                donor_sites
            ),

        "transfer_units":
            transfer_units,

        "resolved_pct":
            resolved_pct,

        "unresolved_units":
            unresolved_units,

        "estimated_transfer_cost":
            estimated_transfer_cost,

        "estimated_sales_protected":
            protected_sales,

        "estimated_margin_protected":
            protected_margin,

        "estimated_net_margin":
            net_margin,

        "classification":
            classification,
    }


def build_rebalancing_analysis(
    df
):
    shortages = df[
        df[
            "projected_shortage_units"
        ]
        > 0
    ].copy()

    results = []

    for _, shortage in (
        shortages.iterrows()
    ):
        results.append(
            analyse_shortage(
                shortage,
                df,
            )
        )

    return pd.DataFrame(
        results
    )


def summary_table(results):
    total_shortages = len(
        results
    )

    fully_resolved = (
        results[
            "classification"
        ]
        == (
            "FULLY RESOLVABLE "
            "BY TRANSFER"
        )
    ).sum()

    partially_resolved = (
        results[
            "classification"
        ]
        == (
            "PARTIALLY RESOLVABLE "
            "BY TRANSFER"
        )
    ).sum()

    no_transfer = (
        total_shortages
        - fully_resolved
        - partially_resolved
    )

    return pd.DataFrame(
        {
            "metric": [
                "Projected shortage positions",
                "Fully resolvable by transfer",
                "Partially resolvable by transfer",
                "Not resolvable by transfer",
                "Projected shortage units",
                "Transferable units recommended",
                "Unresolved shortage units",
                "Estimated sales protected",
                "Estimated margin protected",
                "Estimated transfer cost",
                "Estimated net margin",
            ],
            "value": [
                total_shortages,
                fully_resolved,
                partially_resolved,
                no_transfer,
                results[
                    "shortage_units"
                ].sum(),
                results[
                    "transfer_units"
                ].sum(),
                results[
                    "unresolved_units"
                ].sum(),
                results[
                    "estimated_sales_protected"
                ].sum(),
                results[
                    "estimated_margin_protected"
                ].sum(),
                results[
                    "estimated_transfer_cost"
                ].sum(),
                results[
                    "estimated_net_margin"
                ].sum(),
            ],
        }
    )


def category_summary(
    results
):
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
            transfer_units=(
                "transfer_units",
                "sum",
            ),
            unresolved_units=(
                "unresolved_units",
                "sum",
            ),
            sales_protected=(
                "estimated_sales_protected",
                "sum",
            ),
            net_margin=(
                "estimated_net_margin",
                "sum",
            ),
        )
        .sort_values(
            "net_margin",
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

    results = (
        build_rebalancing_analysis(
            df
        )
    )

    summary = summary_table(
        results
    )

    category = category_summary(
        results
    )

    results.to_csv(
        DIAGNOSTICS
        / "network_rebalancing_detail.csv",
        index=False,
    )

    summary.to_csv(
        DIAGNOSTICS
        / "network_rebalancing_summary.csv",
        index=False,
    )

    category.to_csv(
        DIAGNOSTICS
        / "network_rebalancing_by_category.csv",
        index=False,
    )

    section(
        "Network rebalancing scenario"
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
        "Top categories by net margin opportunity"
    )

    print(
        category.head(
            10
        ).to_string(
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