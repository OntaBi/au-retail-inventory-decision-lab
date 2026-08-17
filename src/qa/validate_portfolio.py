from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.diagnostics.scenario_lab import (
    CFC_REGION,
    run_scenario,
    summarise_scenario,
)


RUNTIME = ROOT / "outputs" / "runtime"
DIAGNOSTICS = ROOT / "outputs" / "diagnostics"


def pass_check(name, detail=""):
    suffix = f" | {detail}" if detail else ""
    print(f"[PASS] {name}{suffix}")


def fail_check(name, detail):
    raise AssertionError(
        f"[FAIL] {name} | {detail}"
    )


def assert_equal(
    name,
    actual,
    expected,
):
    if actual != expected:
        fail_check(
            name,
            f"actual={actual}, expected={expected}",
        )

    pass_check(
        name,
        str(actual),
    )


def assert_close(
    name,
    actual,
    expected,
    tolerance=0.01,
):
    if not np.isclose(
        actual,
        expected,
        atol=tolerance,
        rtol=0,
    ):
        fail_check(
            name,
            (
                f"actual={actual}, "
                f"expected={expected}, "
                f"tolerance={tolerance}"
            ),
        )

    pass_check(
        name,
        f"{actual:,.2f}",
    )


def load_data():
    queue = pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )

    allocation = pd.read_csv(
        DIAGNOSTICS
        / "constrained_allocation_detail.csv",
        low_memory=False,
    )

    model = pd.read_csv(
        RUNTIME / "model_comparison.csv"
    )

    if "cfc_region" not in queue.columns:
        queue["cfc_region"] = (
            queue["state"].map(CFC_REGION)
        )

    return (
        queue,
        allocation,
        model,
    )


def validate_foundation(queue):
    print()
    print("FOUNDATION")
    print("-" * 72)

    assert_equal(
        "SKU x Site series",
        len(queue),
        45432,
    )

    assert_equal(
        "Stores",
        queue["site_id"].nunique(),
        50,
    )

    assert_equal(
        "SKUs",
        queue["sku_id"].nunique(),
        1200,
    )

    if queue[
        [
            "site_id",
            "sku_id",
        ]
    ].duplicated().any():
        fail_check(
            "Unique SKU x Site grain",
            "Duplicate SKU x Site rows detected",
        )

    pass_check(
        "Unique SKU x Site grain"
    )

    required = [
        "forecast_7d",
        "actual_next7",
        "closing_soh",
        "inbound",
        "shortfall",
        "excess",
        "lost_no_action",
        "lost_with_action",
        "units_protected",
        "sales_protected",
    ]

    missing = [
        col
        for col in required
        if col not in queue.columns
    ]

    if missing:
        fail_check(
            "Required decision columns",
            f"Missing {missing}",
        )

    pass_check(
        "Required decision columns"
    )


def validate_network_health(queue):
    print()
    print("NETWORK HEALTH")
    print("-" * 72)

    risk_positions = int(
        (queue["shortfall"] > 0).sum()
    )

    excess_positions = int(
        (queue["excess"] > 0).sum()
    )

    shortage_units = float(
        queue["shortfall"].sum()
    )

    excess_units = float(
        queue["excess"].sum()
    )

    assert_equal(
        "Projected shortage positions",
        risk_positions,
        379,
    )

    assert_equal(
        "Positions with excess",
        excess_positions,
        28950,
    )

    assert_close(
        "Projected shortage units",
        shortage_units,
        211.105524,
        0.01,
    )

    if excess_units <= shortage_units:
        fail_check(
            "Network excess exceeds shortage",
            (
                f"excess={excess_units}, "
                f"shortage={shortage_units}"
            ),
        )

    pass_check(
        "Network excess exceeds shortage",
        f"{excess_units:,.0f} excess units",
    )


def validate_realised_outcome(queue):
    print()
    print("REALISED OUTCOME")
    print("-" * 72)

    lost_no_action = float(
        queue["lost_no_action"].sum()
    )

    lost_with_action = float(
        queue["lost_with_action"].sum()
    )

    units_protected = float(
        queue["units_protected"].sum()
    )

    sales_protected = float(
        queue["sales_protected"].sum()
    )

    assert_close(
        "Lost units - no action",
        lost_no_action,
        2165,
        0.01,
    )

    assert_close(
        "Lost units - current action",
        lost_with_action,
        1995,
        0.01,
    )

    assert_close(
        "Units protected reconciliation",
        (
            lost_no_action
            - lost_with_action
        ),
        units_protected,
        0.01,
    )

    if sales_protected <= 0:
        fail_check(
            "Sales protected positive",
            sales_protected,
        )

    pass_check(
        "Sales protected positive",
        f"${sales_protected:,.0f}",
    )


def validate_rebalancing(allocation):
    print()
    print("NETWORK REBALANCING")
    print("-" * 72)

    assert_equal(
        "Shortage positions assessed",
        len(allocation),
        379,
    )

    fully = int(
        (
            allocation[
                "classification"
            ]
            == "FULLY RESOLVED"
        ).sum()
    )

    unresolved = int(
        (
            allocation[
                "classification"
            ]
            == "UNRESOLVED BY TRANSFER"
        ).sum()
    )

    assert_equal(
        "Fully resolvable positions",
        fully,
        209,
    )

    assert_equal(
        "Unresolved positions",
        unresolved,
        170,
    )

    assert_equal(
        "Classification reconciliation",
        fully + unresolved,
        len(allocation),
    )

    assert_close(
        "Allocated transfer units",
        allocation[
            "transfer_units"
        ].sum(),
        129.466894,
        0.01,
    )

    assert_close(
        "Unresolved units",
        allocation[
            "unresolved_units"
        ].sum(),
        81.638630,
        0.01,
    )


def validate_model(model):
    print()
    print("MODEL")
    print("-" * 72)

    expected_models = {
        "50/50 baseline",
        "XGBoost",
        "Routed forecast",
    }

    actual_models = set(
        model["model"]
    )

    if actual_models != expected_models:
        fail_check(
            "Model set",
            actual_models,
        )

    pass_check(
        "Model set"
    )

    routed = model[
        model["model"]
        == "Routed forecast"
    ].iloc[0]

    xgb = model[
        model["model"]
        == "XGBoost"
    ].iloc[0]

    if routed["wape"] >= xgb["wape"]:
        fail_check(
            "Routed WAPE improves on XGBoost",
            (
                f"routed={routed['wape']:.4f}, "
                f"xgb={xgb['wape']:.4f}"
            ),
        )

    pass_check(
        "Routed WAPE improves on XGBoost",
        f"{routed['wape']:.1%}",
    )

    if abs(xgb["bias"]) >= abs(
        routed["bias"]
    ):
        fail_check(
            "XGBoost bias better controlled",
            (
                f"xgb={xgb['bias']:.4f}, "
                f"routed={routed['bias']:.4f}"
            ),
        )

    pass_check(
        "XGBoost bias better controlled",
        f"{xgb['bias']:.1%}",
    )


def validate_scenario(queue):
    print()
    print("SCENARIO LAB")
    print("-" * 72)

    current_policy = {
        "scenario": "QA Current",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.00,
        "medium_forecast_uplift": 0.00,
    }

    balanced_policy = {
        "scenario": "QA Balanced",
        "donor_cover_weeks": 4,
        "economics_hurdle": 3.0,
        "high_forecast_uplift": 0.35,
        "medium_forecast_uplift": 0.20,
    }

    current_detail = run_scenario(
        queue,
        current_policy,
    )

    balanced_detail = run_scenario(
        queue,
        balanced_policy,
    )

    current = summarise_scenario(
        current_detail,
        current_policy,
    )

    balanced = summarise_scenario(
        balanced_detail,
        balanced_policy,
    )

    assert_equal(
        "Current-policy risk positions",
        current[
            "projected_shortage_positions"
        ],
        379,
    )

    assert_equal(
        "Balanced-policy risk positions",
        balanced[
            "projected_shortage_positions"
        ],
        468,
    )

    if (
        balanced[
            "actual_units_protected"
        ]
        <= current[
            "actual_units_protected"
        ]
    ):
        fail_check(
            "Balanced policy improves units protected",
            (
                f"balanced="
                f"{balanced['actual_units_protected']}, "
                f"current="
                f"{current['actual_units_protected']}"
            ),
        )

    pass_check(
        "Balanced policy improves units protected",
        (
            f"{current['actual_units_protected']:.1f}"
            f" -> "
            f"{balanced['actual_units_protected']:.1f}"
        ),
    )

    if (
        balanced[
            "actual_net_margin"
        ]
        <= current[
            "actual_net_margin"
        ]
    ):
        fail_check(
            "Balanced policy improves net margin",
            (
                f"balanced="
                f"{balanced['actual_net_margin']}, "
                f"current="
                f"{current['actual_net_margin']}"
            ),
        )

    pass_check(
        "Balanced policy improves net margin",
        (
            f"${current['actual_net_margin']:,.0f}"
            f" -> "
            f"${balanced['actual_net_margin']:,.0f}"
        ),
    )


def run():
    queue, allocation, model = (
        load_data()
    )

    validate_foundation(
        queue
    )

    validate_network_health(
        queue
    )

    validate_realised_outcome(
        queue
    )

    validate_rebalancing(
        allocation
    )

    validate_model(
        model
    )

    validate_scenario(
        queue
    )

    print()
    print("=" * 72)
    print(
        "ALL PORTFOLIO QA CHECKS PASSED"
    )
    print("=" * 72)


if __name__ == "__main__":
    run()