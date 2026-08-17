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


SCENARIOS = [
    {
        "scenario": "Current Policy",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.00,
        "medium_forecast_uplift": 0.00,
    },
    {
        "scenario": "Lean Donor",
        "donor_cover_weeks": 3,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.00,
        "medium_forecast_uplift": 0.00,
    },
    {
        "scenario": "Service Led",
        "donor_cover_weeks": 4,
        "economics_hurdle": 2.0,
        "high_forecast_uplift": 0.00,
        "medium_forecast_uplift": 0.00,
    },
    {
        "scenario": "Conservative Donor",
        "donor_cover_weeks": 6,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.00,
        "medium_forecast_uplift": 0.00,
    },
    {
        "scenario": "Bias Adjusted",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.20,
        "medium_forecast_uplift": 0.10,
    },
    {
        "scenario": "Service + Bias",
        "donor_cover_weeks": 4,
        "economics_hurdle": 2.0,
        "high_forecast_uplift": 0.20,
        "medium_forecast_uplift": 0.10,
    },
]


def section(title):
    print()
    print(title)
    print("-" * 86)


def load_data():
    df = pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )

    df["cfc_region"] = (
        df["state"].map(CFC_REGION)
    )

    return df


def apply_forecast_adjustment(
    df,
    high_uplift,
    medium_uplift,
):
    df = df.copy()

    df["scenario_forecast_7d"] = (
        df["forecast_7d"]
    )

    high_mask = (
        df["velocity_band"] == "High"
    )

    medium_mask = (
        df["velocity_band"] == "Medium"
    )

    df.loc[
        high_mask,
        "scenario_forecast_7d",
    ] *= (
        1 + high_uplift
    )

    df.loc[
        medium_mask,
        "scenario_forecast_7d",
    ] *= (
        1 + medium_uplift
    )

    return df


def prepare_inventory(
    df,
    donor_cover_weeks,
):
    df = df.copy()

    df["available_supply"] = (
        df["closing_soh"]
        + df["inbound"]
    )

    df["protected_stock"] = np.ceil(
        df["scenario_forecast_7d"]
        * donor_cover_weeks
    )

    df["transferable_units"] = (
        np.maximum(
            df["available_supply"]
            - df["protected_stock"],
            0,
        )
    )

    df["projected_shortage_units"] = (
        np.maximum(
            df["scenario_forecast_7d"]
            - df["available_supply"],
            0,
        )
    )

    df["unit_sales_value"] = (
        df["rrp_aud"]
        * 0.93
    )

    df["unit_margin_value"] = (
        df["unit_sales_value"]
        * 0.30
    )

    df["velocity_weight"] = (
        df["velocity_band"]
        .map(VELOCITY_WEIGHT)
        .fillna(1.0)
    )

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
    fixed_cost = (
        8.0
        if receiver_state == donor_state
        else 24.0
    )

    variable_cost = (
        1.75
        * quantity
    )

    return (
        fixed_cost
        + variable_cost
    )


def build_donor_pool(df):
    donor_stock = {}
    donor_rows = {}

    donors = df[
        df["transferable_units"] > 0
    ]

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


def candidate_donors(
    receiver,
    donor_stock,
    donor_rows,
):
    candidates = []

    for key, available in (
        donor_stock.items()
    ):
        if available <= 0:
            continue

        donor_site, donor_sku = key

        if donor_sku != receiver.sku_id:
            continue

        if donor_site == receiver.site_id:
            continue

        donor = donor_rows[key]

        if (
            donor.cfc_region
            != receiver.cfc_region
        ):
            continue

        candidates.append(
            {
                "key": key,
                "site_id":
                    donor.site_id,
                "state":
                    donor.state,
                "same_state":
                    int(
                        donor.state
                        == receiver.state
                    ),
                "available":
                    available,
            }
        )

    return sorted(
        candidates,
        key=lambda x: (
            x["same_state"],
            x["available"],
        ),
        reverse=True,
    )


def allocate_receiver(
    receiver,
    donor_stock,
    donor_rows,
    economics_hurdle,
):
    original_shortage = float(
        receiver.projected_shortage_units
    )

    remaining = (
        original_shortage
    )

    total_transfer = 0.0
    total_cost = 0.0
    donor_count = 0

    for donor in candidate_donors(
        receiver,
        donor_stock,
        donor_rows,
    ):
        if remaining <= 0:
            break

        donor_available = (
            donor_stock[
                donor["key"]
            ]
        )

        quantity = min(
            remaining,
            donor_available,
        )

        if quantity <= 0:
            continue

        cost = estimate_transfer_cost(
            receiver.state,
            donor["state"],
            quantity,
        )

        protected_margin = (
            quantity
            * receiver.unit_margin_value
        )

        if (
            protected_margin
            < cost
            * economics_hurdle
        ):
            continue

        donor_stock[
            donor["key"]
        ] -= quantity

        remaining -= quantity

        total_transfer += quantity
        total_cost += cost
        donor_count += 1

    return {
        "shortage_units":
            original_shortage,

        "transfer_units":
            total_transfer,

        "unresolved_units":
            max(
                remaining,
                0,
            ),

        "transfer_cost":
            total_cost,

        "donor_count":
            donor_count,
    }


def evaluate_actual_outcome(
    receiver,
    transfer_units,
):
    actual_demand = float(
        receiver.actual_next7
    )

    available_supply = float(
        receiver.available_supply
    )

    lost_no_action = max(
        actual_demand
        - available_supply,
        0,
    )

    lost_with_transfer = max(
        actual_demand
        - available_supply
        - transfer_units,
        0,
    )

    units_protected = max(
        lost_no_action
        - lost_with_transfer,
        0,
    )

    return {
        "lost_no_action":
            lost_no_action,

        "lost_with_transfer":
            lost_with_transfer,

        "actual_units_protected":
            units_protected,
    }


def run_scenario(
    base_df,
    scenario,
):
    base_df = base_df.copy()

    if "cfc_region" not in base_df.columns:
        base_df["cfc_region"] = (
            base_df["state"].map(CFC_REGION)
        )

    df = apply_forecast_adjustment(
        base_df,
        scenario[
            "high_forecast_uplift"
        ],
        scenario[
            "medium_forecast_uplift"
        ],
    )

    df = prepare_inventory(
        df,
        scenario[
            "donor_cover_weeks"
        ],
    )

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

    for receiver in (
        shortages.itertuples(
            index=False
        )
    ):
        allocation = (
            allocate_receiver(
                receiver,
                donor_stock,
                donor_rows,
                scenario[
                    "economics_hurdle"
                ],
            )
        )

        actual = (
            evaluate_actual_outcome(
                receiver,
                allocation[
                    "transfer_units"
                ],
            )
        )

        sales_protected = (
            actual[
                "actual_units_protected"
            ]
            * receiver.unit_sales_value
        )

        margin_protected = (
            actual[
                "actual_units_protected"
            ]
            * receiver.unit_margin_value
        )

        net_margin = (
            margin_protected
            - allocation[
                "transfer_cost"
            ]
        )

        results.append(
            {
                "scenario":
                    scenario[
                        "scenario"
                    ],

                "site_id":
                    receiver.site_id,

                "state":
                    receiver.state,

                "sku_id":
                    receiver.sku_id,

                "category":
                    receiver.category,

                "velocity_band":
                    receiver.velocity_band,

                "forecast_7d":
                    receiver.scenario_forecast_7d,

                "actual_next7":
                    receiver.actual_next7,

                **allocation,

                **actual,

                "actual_sales_protected":
                    sales_protected,

                "actual_margin_protected":
                    margin_protected,

                "actual_net_margin":
                    net_margin,
            }
        )

    return pd.DataFrame(
        results
    )


def summarise_scenario(
    results,
    scenario,
):
    if results.empty:
        return {
            "scenario":
                scenario["scenario"]
        }

    shortage_units = (
        results[
            "shortage_units"
        ].sum()
    )

    transferred_units = (
        results[
            "transfer_units"
        ].sum()
    )

    unresolved_units = (
        results[
            "unresolved_units"
        ].sum()
    )

    actual_lost_no_action = (
        results[
            "lost_no_action"
        ].sum()
    )

    actual_lost_with_transfer = (
        results[
            "lost_with_transfer"
        ].sum()
    )

    actual_units_protected = (
        results[
            "actual_units_protected"
        ].sum()
    )

    return {
        "scenario":
            scenario["scenario"],

        "donor_cover_weeks":
            scenario[
                "donor_cover_weeks"
            ],

        "economics_hurdle":
            scenario[
                "economics_hurdle"
            ],

        "high_forecast_uplift":
            scenario[
                "high_forecast_uplift"
            ],

        "medium_forecast_uplift":
            scenario[
                "medium_forecast_uplift"
            ],

        "projected_shortage_positions":
            len(results),

        "projected_shortage_units":
            shortage_units,

        "transfer_units":
            transferred_units,

        "projected_unresolved_units":
            unresolved_units,

        "projected_resolution_pct":
            (
                transferred_units
                / shortage_units
                if shortage_units > 0
                else 0
            ),

        "actual_lost_units_no_action":
            actual_lost_no_action,

        "actual_lost_units_with_transfer":
            actual_lost_with_transfer,

        "actual_units_protected":
            actual_units_protected,

        "actual_lost_unit_reduction_pct":
            (
                actual_units_protected
                / actual_lost_no_action
                if actual_lost_no_action
                > 0
                else 0
            ),

        "actual_sales_protected":
            results[
                "actual_sales_protected"
            ].sum(),

        "actual_margin_protected":
            results[
                "actual_margin_protected"
            ].sum(),

        "transfer_cost":
            results[
                "transfer_cost"
            ].sum(),

        "actual_net_margin":
            results[
                "actual_net_margin"
            ].sum(),
    }


def run():
    DIAGNOSTICS.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_df = load_data()

    all_results = []
    scenario_summary = []

    for scenario in SCENARIOS:
        print(
            f"Running scenario: "
            f"{scenario['scenario']}"
        )

        results = run_scenario(
            base_df,
            scenario,
        )

        all_results.append(
            results
        )

        scenario_summary.append(
            summarise_scenario(
                results,
                scenario,
            )
        )

    all_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    summary = pd.DataFrame(
        scenario_summary
    )

    summary = summary.sort_values(
        "actual_net_margin",
        ascending=False,
    )

    all_results.to_csv(
        DIAGNOSTICS
        / "scenario_lab_detail.csv",
        index=False,
    )

    summary.to_csv(
        DIAGNOSTICS
        / "scenario_lab_summary.csv",
        index=False,
    )

    section(
        "Scenario comparison"
    )

    display = summary[
        [
            "scenario",
            "projected_shortage_positions",
            "transfer_units",
            "projected_unresolved_units",
            "projected_resolution_pct",
            "actual_units_protected",
            "actual_lost_unit_reduction_pct",
            "actual_sales_protected",
            "transfer_cost",
            "actual_net_margin",
        ]
    ].copy()

    display[
        "projected_resolution_pct"
    ] = (
        display[
            "projected_resolution_pct"
        ]
        .map(
            lambda x: f"{x:.1%}"
        )
    )

    display[
        "actual_lost_unit_reduction_pct"
    ] = (
        display[
            "actual_lost_unit_reduction_pct"
        ]
        .map(
            lambda x: f"{x:.1%}"
        )
    )

    for col in [
        "transfer_units",
        "projected_unresolved_units",
        "actual_units_protected",
        "actual_sales_protected",
        "transfer_cost",
        "actual_net_margin",
    ]:
        display[col] = (
            display[col].round(1)
        )

    print(
        display.to_string(
            index=False
        )
    )

    section(
        "Best scenario by realised net margin"
    )

    best = summary.iloc[0]

    print(
        f"Scenario: "
        f"{best['scenario']}"
    )

    print(
        f"Actual units protected: "
        f"{best['actual_units_protected']:.1f}"
    )

    print(
        f"Actual lost-unit reduction: "
        f"{best['actual_lost_unit_reduction_pct']:.1%}"
    )

    print(
        f"Actual sales protected: "
        f"${best['actual_sales_protected']:,.0f}"
    )

    print(
        f"Transfer cost: "
        f"${best['transfer_cost']:,.0f}"
    )

    print(
        f"Actual net margin: "
        f"${best['actual_net_margin']:,.0f}"
    )

    section(
        "Files created"
    )

    print(
        DIAGNOSTICS
    )


if __name__ == "__main__":
    run()