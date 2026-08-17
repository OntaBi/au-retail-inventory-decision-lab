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
    {
        "scenario": "H35_M20",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.35,
        "medium_forecast_uplift": 0.20,
    },
    {
        "scenario": "H35_M25",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.35,
        "medium_forecast_uplift": 0.25,
    },
    {
        "scenario": "H40_M25",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.40,
        "medium_forecast_uplift": 0.25,
    },
    {
        "scenario": "H45_M30",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.45,
        "medium_forecast_uplift": 0.30,
    },
]


def section(title):
    print()
    print(title)
    print("-" * 100)


def run():
    DIAGNOSTICS.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_df = load_data()

    summaries = []

    details = []

    for scenario in UPLIFT_GRID:
        print(
            f"Testing {scenario['scenario']} "
            f"| High "
            f"{scenario['high_forecast_uplift']:.0%} "
            f"| Medium "
            f"{scenario['medium_forecast_uplift']:.0%}"
        )

        detail = run_scenario(
            base_df,
            scenario,
        )

        detail["useful_intervention"] = (
            detail[
                "actual_units_protected"
            ]
            > 0
        ).astype(int)

        details.append(
            detail
        )

        summary = summarise_scenario(
            detail,
            scenario,
        )

        summary[
            "useful_interventions"
        ] = int(
            detail[
                "useful_intervention"
            ].sum()
        )

        summary[
            "intervention_precision"
        ] = (
            detail[
                "useful_intervention"
            ].mean()
            if len(detail)
            else 0
        )

        summary[
            "transfer_units_per_unit_protected"
        ] = (
            summary[
                "transfer_units"
            ]
            / summary[
                "actual_units_protected"
            ]
            if summary[
                "actual_units_protected"
            ] > 0
            else None
        )

        summary[
            "net_margin_per_transfer_unit"
        ] = (
            summary[
                "actual_net_margin"
            ]
            / summary[
                "transfer_units"
            ]
            if summary[
                "transfer_units"
            ] > 0
            else None
        )

        summary[
            "net_margin_per_risk_position"
        ] = (
            summary[
                "actual_net_margin"
            ]
            / summary[
                "projected_shortage_positions"
            ]
            if summary[
                "projected_shortage_positions"
            ] > 0
            else None
        )

        summaries.append(
            summary
        )

    summary = pd.DataFrame(
        summaries
    )

    detail = pd.concat(
        details,
        ignore_index=True,
    )

    #
    # Incremental comparison versus
    # H30_M20, which approximates
    # the observed bias correction.
    #
    reference = summary[
        summary[
            "scenario"
        ]
        == "H30_M20"
    ].iloc[0]

    for metric in [
        "projected_shortage_positions",
        "transfer_units",
        "actual_units_protected",
        "actual_sales_protected",
        "actual_net_margin",
    ]:
        summary[
            f"incremental_{metric}"
        ] = (
            summary[metric]
            - reference[metric]
        )

    #
    # Multi-objective indicators.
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

    summary[
        "efficiency_rank"
    ] = (
        summary[
            "transfer_units_per_unit_protected"
        ]
        .rank(
            ascending=True,
            method="min",
        )
        .astype(int)
    )

    summary[
        "precision_rank"
    ] = (
        summary[
            "intervention_precision"
        ]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    #
    # Simple balanced score:
    # lower total rank is better.
    #
    summary[
        "balanced_rank_score"
    ] = (
        summary[
            "service_rank"
        ]
        + summary[
            "commercial_rank"
        ]
        + summary[
            "efficiency_rank"
        ]
        + summary[
            "precision_rank"
        ]
    )

    summary[
        "balanced_rank"
    ] = (
        summary[
            "balanced_rank_score"
        ]
        .rank(
            ascending=True,
            method="min",
        )
        .astype(int)
    )

    summary.to_csv(
        DIAGNOSTICS
        / "forecast_efficiency_summary.csv",
        index=False,
    )

    detail.to_csv(
        DIAGNOSTICS
        / "forecast_efficiency_detail.csv",
        index=False,
    )

    section(
        "Extended sensitivity + intervention efficiency"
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
            "intervention_precision",
            "transfer_units_per_unit_protected",
            "actual_net_margin",
            "net_margin_per_transfer_unit",
            "incremental_actual_units_protected",
            "incremental_actual_net_margin",
            "service_rank",
            "commercial_rank",
            "efficiency_rank",
            "precision_rank",
            "balanced_rank",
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

    display[
        "intervention_precision"
    ] = (
        display[
            "intervention_precision"
        ]
        .map(
            lambda x: f"{x:.1%}"
        )
    )

    for col in [
        "transfer_units",
        "actual_units_protected",
        "transfer_units_per_unit_protected",
        "actual_net_margin",
        "net_margin_per_transfer_unit",
        "incremental_actual_units_protected",
        "incremental_actual_net_margin",
    ]:
        display[col] = (
            display[col]
            .round(2)
        )

    print(
        display.to_string(
            index=False
        )
    )

    section(
        "Best by objective"
    )

    best_service = summary.sort_values(
        "service_rank"
    ).iloc[0]

    best_commercial = (
        summary.sort_values(
            "commercial_rank"
        ).iloc[0]
    )

    best_efficiency = (
        summary.sort_values(
            "efficiency_rank"
        ).iloc[0]
    )

    best_precision = (
        summary.sort_values(
            "precision_rank"
        ).iloc[0]
    )

    best_balanced = (
        summary.sort_values(
            "balanced_rank"
        ).iloc[0]
    )

    print(
        "Maximise availability:"
        f" {best_service['scenario']}"
    )

    print(
        "Maximise net margin:"
        f" {best_commercial['scenario']}"
    )

    print(
        "Minimise transfer effort:"
        f" {best_efficiency['scenario']}"
    )

    print(
        "Maximise intervention precision:"
        f" {best_precision['scenario']}"
    )

    print(
        "Balanced policy:"
        f" {best_balanced['scenario']}"
    )

    section(
        "Reference comparison: H30_M20"
    )

    comparison = summary[
        [
            "scenario",
            "incremental_projected_shortage_positions",
            "incremental_transfer_units",
            "incremental_actual_units_protected",
            "incremental_actual_net_margin",
        ]
    ].copy()

    for col in [
        "incremental_transfer_units",
        "incremental_actual_units_protected",
        "incremental_actual_net_margin",
    ]:
        comparison[col] = (
            comparison[col]
            .round(2)
        )

    print(
        comparison.to_string(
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