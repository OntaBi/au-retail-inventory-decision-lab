from pathlib import Path

import pandas as pd

from src.diagnostics.scenario_lab import (
    load_data,
    run_scenario,
    summarise_scenario,
)


ROOT = Path(__file__).resolve().parents[2]

DIAGNOSTICS = (
    ROOT
    / "outputs"
    / "diagnostics"
)


UPLIFT_GRID = [
    {
        "scenario": "H00_M00",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.00,
        "medium_forecast_uplift": 0.00,
    },
    {
        "scenario": "H10_M05",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.10,
        "medium_forecast_uplift": 0.05,
    },
    {
        "scenario": "H15_M10",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.15,
        "medium_forecast_uplift": 0.10,
    },
    {
        "scenario": "H20_M10",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.20,
        "medium_forecast_uplift": 0.10,
    },
    {
        "scenario": "H20_M15",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.20,
        "medium_forecast_uplift": 0.15,
    },
    {
        "scenario": "H25_M15",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.25,
        "medium_forecast_uplift": 0.15,
    },
    {
        "scenario": "H30_M20",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.30,
        "medium_forecast_uplift": 0.20,
    },
]


def section(title):
    print()
    print(title)
    print("-" * 90)


def run():
    DIAGNOSTICS.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_df = load_data()

    summaries = []

    detail_frames = []

    for scenario in UPLIFT_GRID:
        print(
            "Testing "
            f"{scenario['scenario']} "
            f"| High "
            f"{scenario['high_forecast_uplift']:.0%} "
            f"| Medium "
            f"{scenario['medium_forecast_uplift']:.0%}"
        )

        detail = run_scenario(
            base_df,
            scenario,
        )

        detail_frames.append(
            detail
        )

        summaries.append(
            summarise_scenario(
                detail,
                scenario,
            )
        )

    summary = pd.DataFrame(
        summaries
    )

    detail = pd.concat(
        detail_frames,
        ignore_index=True,
    )

    #
    # Incremental metrics versus
    # the current-policy forecast.
    #
    baseline = summary[
        summary["scenario"]
        == "H00_M00"
    ].iloc[0]

    summary[
        "incremental_risk_positions"
    ] = (
        summary[
            "projected_shortage_positions"
        ]
        - baseline[
            "projected_shortage_positions"
        ]
    )

    summary[
        "incremental_transfer_units"
    ] = (
        summary[
            "transfer_units"
        ]
        - baseline[
            "transfer_units"
        ]
    )

    summary[
        "incremental_units_protected"
    ] = (
        summary[
            "actual_units_protected"
        ]
        - baseline[
            "actual_units_protected"
        ]
    )

    summary[
        "incremental_sales_protected"
    ] = (
        summary[
            "actual_sales_protected"
        ]
        - baseline[
            "actual_sales_protected"
        ]
    )

    summary[
        "incremental_net_margin"
    ] = (
        summary[
            "actual_net_margin"
        ]
        - baseline[
            "actual_net_margin"
        ]
    )

    #
    # Efficiency of the additional
    # inventory movement.
    #
    summary[
        "incremental_units_protected_per_transfer"
    ] = (
        summary[
            "incremental_units_protected"
        ]
        / summary[
            "incremental_transfer_units"
        ].replace(
            0,
            pd.NA,
        )
    )

    #
    # Rank separately by service
    # and commercial outcome.
    #
    summary[
        "service_rank"
    ] = (
        summary[
            "actual_lost_unit_reduction_pct"
        ]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    summary[
        "commercial_rank"
    ] = (
        summary[
            "actual_net_margin"
        ]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    summary.to_csv(
        DIAGNOSTICS
        / "forecast_sensitivity_summary.csv",
        index=False,
    )

    detail.to_csv(
        DIAGNOSTICS
        / "forecast_sensitivity_detail.csv",
        index=False,
    )

    section(
        "Forecast uplift sensitivity"
    )

    display = summary[
        [
            "scenario",
            "high_forecast_uplift",
            "medium_forecast_uplift",
            "projected_shortage_positions",
            "transfer_units",
            "actual_units_protected",
            "actual_lost_unit_reduction_pct",
            "actual_sales_protected",
            "actual_net_margin",
            "incremental_risk_positions",
            "incremental_units_protected",
            "incremental_net_margin",
            "service_rank",
            "commercial_rank",
        ]
    ].copy()

    display[
        "high_forecast_uplift"
    ] = (
        display[
            "high_forecast_uplift"
        ]
        .map(
            lambda x: f"{x:.0%}"
        )
    )

    display[
        "medium_forecast_uplift"
    ] = (
        display[
            "medium_forecast_uplift"
        ]
        .map(
            lambda x: f"{x:.0%}"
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
        "actual_units_protected",
        "actual_sales_protected",
        "actual_net_margin",
        "incremental_units_protected",
        "incremental_net_margin",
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
        "Best service outcome"
    )

    best_service = (
        summary.sort_values(
            [
                "actual_lost_unit_reduction_pct",
                "actual_net_margin",
            ],
            ascending=[
                False,
                False,
            ],
        )
        .iloc[0]
    )

    print(
        f"Scenario: "
        f"{best_service['scenario']}"
    )

    print(
        f"High uplift: "
        f"{best_service['high_forecast_uplift']:.0%}"
    )

    print(
        f"Medium uplift: "
        f"{best_service['medium_forecast_uplift']:.0%}"
    )

    print(
        f"Units protected: "
        f"{best_service['actual_units_protected']:.1f}"
    )

    print(
        f"Lost-unit reduction: "
        f"{best_service['actual_lost_unit_reduction_pct']:.1%}"
    )

    print(
        f"Net margin: "
        f"${best_service['actual_net_margin']:,.0f}"
    )

    section(
        "Best commercial outcome"
    )

    best_commercial = (
        summary.sort_values(
            [
                "actual_net_margin",
                "actual_lost_unit_reduction_pct",
            ],
            ascending=[
                False,
                False,
            ],
        )
        .iloc[0]
    )

    print(
        f"Scenario: "
        f"{best_commercial['scenario']}"
    )

    print(
        f"High uplift: "
        f"{best_commercial['high_forecast_uplift']:.0%}"
    )

    print(
        f"Medium uplift: "
        f"{best_commercial['medium_forecast_uplift']:.0%}"
    )

    print(
        f"Units protected: "
        f"{best_commercial['actual_units_protected']:.1f}"
    )

    print(
        f"Lost-unit reduction: "
        f"{best_commercial['actual_lost_unit_reduction_pct']:.1%}"
    )

    print(
        f"Net margin: "
        f"${best_commercial['actual_net_margin']:,.0f}"
    )

    section(
        "Files created"
    )

    print(
        DIAGNOSTICS
    )


if __name__ == "__main__":
    run()