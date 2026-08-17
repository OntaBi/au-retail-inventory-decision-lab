from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.diagnostics.scenario_lab import (
    CFC_REGION,
    run_scenario,
    summarise_scenario,
)

RUNTIME = ROOT / "outputs" / "runtime"


st.title("Scenario Lab")

st.caption(
    "Test how forecast conservatism, donor protection and transfer economics "
    "change availability, intervention effort and commercial outcomes."
)


@st.cache_data
def load_queue():
    df = pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )

    if "cfc_region" not in df.columns:
        df["cfc_region"] = (
            df["state"].map(CFC_REGION)
        )

    return df


queue = load_queue()


# ------------------------------------------------------------
# FILTERS
# ------------------------------------------------------------

st.sidebar.header("Analysis Scope")

state_options = ["All"] + sorted(
    queue["state"]
    .dropna()
    .unique()
    .tolist()
)

state = st.sidebar.selectbox(
    "State",
    state_options,
    key="scenario_state",
)


site_source = queue.copy()

if state != "All":
    site_source = site_source[
        site_source["state"] == state
    ]

site_options = ["All"] + sorted(
    site_source["site_id"]
    .dropna()
    .unique()
    .tolist()
)

site = st.sidebar.selectbox(
    "Site",
    site_options,
    key="scenario_site",
)


category_options = ["All"] + sorted(
    queue["category"]
    .dropna()
    .unique()
    .tolist()
)

category = st.sidebar.selectbox(
    "Category",
    category_options,
    key="scenario_category",
)


velocity_options = ["All"] + sorted(
    queue["velocity_band"]
    .dropna()
    .unique()
    .tolist()
)

velocity = st.sidebar.selectbox(
    "Velocity band",
    velocity_options,
    key="scenario_velocity",
)


sku_source = queue.copy()

if state != "All":
    sku_source = sku_source[
        sku_source["state"] == state
    ]

if site != "All":
    sku_source = sku_source[
        sku_source["site_id"] == site
    ]

if category != "All":
    sku_source = sku_source[
        sku_source["category"] == category
    ]

if velocity != "All":
    sku_source = sku_source[
        sku_source["velocity_band"] == velocity
    ]


sku_options = ["All"] + sorted(
    sku_source["sku_id"]
    .dropna()
    .unique()
    .tolist()
)

sku = st.sidebar.selectbox(
    "SKU",
    sku_options,
    key="scenario_sku",
)


# ------------------------------------------------------------
# APPLY ANALYSIS SCOPE
# ------------------------------------------------------------

scenario_queue = queue.copy()

if state != "All":
    scenario_queue = scenario_queue[
        scenario_queue["state"] == state
    ]

if site != "All":
    scenario_queue = scenario_queue[
        scenario_queue["site_id"] == site
    ]

if category != "All":
    scenario_queue = scenario_queue[
        scenario_queue["category"] == category
    ]

if velocity != "All":
    scenario_queue = scenario_queue[
        scenario_queue["velocity_band"] == velocity
    ]

if sku != "All":
    scenario_queue = scenario_queue[
        scenario_queue["sku_id"] == sku
    ]


st.sidebar.caption(
    f"{len(scenario_queue):,} SKU × Site positions in scope"
)


# ------------------------------------------------------------
# POLICY CONTROLS
# ------------------------------------------------------------

st.subheader("Policy assumptions")

c1, c2, c3, c4 = st.columns(4)

high_uplift = c1.slider(
    "High-velocity forecast adjustment",
    min_value=0,
    max_value=50,
    value=35,
    step=5,
    format="%d%%",
)

medium_uplift = c2.slider(
    "Medium-velocity forecast adjustment",
    min_value=0,
    max_value=40,
    value=20,
    step=5,
    format="%d%%",
)

donor_cover = c3.slider(
    "Donor safety cover",
    min_value=2,
    max_value=8,
    value=4,
    step=1,
    format="%d weeks",
)

economics_hurdle = c4.slider(
    "Transfer economics hurdle",
    min_value=1.0,
    max_value=5.0,
    value=3.0,
    step=0.5,
    format="%.1fx",
)


current_policy = {
    "scenario": "Current Policy",
    "donor_cover_weeks": 4,
    "economics_hurdle": 3.0,
    "high_forecast_uplift": 0.00,
    "medium_forecast_uplift": 0.00,
}


selected_policy = {
    "scenario": "Selected Policy",
    "donor_cover_weeks": donor_cover,
    "economics_hurdle": economics_hurdle,
    "high_forecast_uplift": high_uplift / 100,
    "medium_forecast_uplift": medium_uplift / 100,
}


def evaluate_policy(
    high_adjustment,
    medium_adjustment,
    donor_weeks,
    hurdle,
):
    policy = {
        "scenario": "Selected Policy",
        "donor_cover_weeks": donor_weeks,
        "economics_hurdle": hurdle,
        "high_forecast_uplift": high_adjustment,
        "medium_forecast_uplift": medium_adjustment,
    }

    detail = run_scenario(
        scenario_queue,
        policy,
    )

    summary = summarise_scenario(
        detail,
        policy,
    )

    return detail, summary


def evaluate_current_policy():
    detail = run_scenario(
        scenario_queue,
        current_policy,
    )

    summary = summarise_scenario(
        detail,
        current_policy,
    )

    return detail, summary


current_detail, current_summary = (
    evaluate_current_policy()
)

selected_detail, selected_summary = (
    evaluate_policy(
        selected_policy[
            "high_forecast_uplift"
        ],
        selected_policy[
            "medium_forecast_uplift"
        ],
        selected_policy[
            "donor_cover_weeks"
        ],
        selected_policy[
            "economics_hurdle"
        ],
    )
)


# ------------------------------------------------------------
# OUTCOME KPIs
# ------------------------------------------------------------

st.divider()

st.subheader("Scenario outcome")

risk_delta = (
    selected_summary[
        "projected_shortage_positions"
    ]
    - current_summary[
        "projected_shortage_positions"
    ]
)

protected_delta = (
    selected_summary[
        "actual_units_protected"
    ]
    - current_summary[
        "actual_units_protected"
    ]
)

transfer_delta = (
    selected_summary[
        "transfer_units"
    ]
    - current_summary[
        "transfer_units"
    ]
)

margin_delta = (
    selected_summary[
        "actual_net_margin"
    ]
    - current_summary[
        "actual_net_margin"
    ]
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Projected risk positions",
    f"{selected_summary['projected_shortage_positions']:,.0f}",
    delta=f"{risk_delta:+,.0f} vs current",
    delta_color="off",
)

c2.metric(
    "Units protected",
    f"{selected_summary['actual_units_protected']:,.1f}",
    delta=f"{protected_delta:+,.1f}",
)

c3.metric(
    "Transfer units",
    f"{selected_summary['transfer_units']:,.1f}",
    delta=f"{transfer_delta:+,.1f}",
    delta_color="inverse",
)

c4.metric(
    "Net margin",
    f"${selected_summary['actual_net_margin']:,.0f}",
    delta=f"${margin_delta:+,.0f}",
)


useful_interventions = int(
    (
        selected_detail[
            "actual_units_protected"
        ]
        > 0
    ).sum()
)

intervention_precision = (
    useful_interventions
    / len(selected_detail)
    if len(selected_detail)
    else 0
)

transfer_efficiency = (
    selected_summary["transfer_units"]
    / selected_summary[
        "actual_units_protected"
    ]
    if selected_summary[
        "actual_units_protected"
    ]
    > 0
    else 0
)


c1, c2, c3 = st.columns(3)

c1.metric(
    "Lost-unit reduction",
    (
        f"{selected_summary['actual_lost_unit_reduction_pct']:.1%}"
    ),
)

c2.metric(
    "Intervention precision",
    f"{intervention_precision:.1%}",
    help=(
        "Share of projected intervention positions "
        "that actually protected realised demand."
    ),
)

c3.metric(
    "Transfer efficiency",
    f"{transfer_efficiency:.2f}",
    help=(
        "Transfer units moved per realised unit protected. "
        "Lower is better."
    ),
)


st.caption(
    "Selected policy vs current policy. "
    "Higher protection can require more alerts and more inventory movement."
)


# ------------------------------------------------------------
# CURRENT VS SELECTED
# ------------------------------------------------------------

st.divider()

st.subheader("Current vs selected policy")

comparison = pd.DataFrame(
    {
        "Metric": [
            "High forecast adjustment",
            "Medium forecast adjustment",
            "Donor safety cover",
            "Transfer hurdle",
            "Projected risk positions",
            "Transfer units",
            "Units protected",
            "Lost-unit reduction",
            "Sales protected",
            "Transfer cost",
            "Net margin",
        ],
        "Current Policy": [
            "0%",
            "0%",
            "4 weeks",
            "3.0x",
            (
                f"{current_summary['projected_shortage_positions']:,.0f}"
            ),
            (
                f"{current_summary['transfer_units']:,.1f}"
            ),
            (
                f"{current_summary['actual_units_protected']:,.1f}"
            ),
            (
                f"{current_summary['actual_lost_unit_reduction_pct']:.1%}"
            ),
            (
                f"${current_summary['actual_sales_protected']:,.0f}"
            ),
            (
                f"${current_summary['transfer_cost']:,.0f}"
            ),
            (
                f"${current_summary['actual_net_margin']:,.0f}"
            ),
        ],
        "Selected Policy": [
            f"{high_uplift}%",
            f"{medium_uplift}%",
            f"{donor_cover} weeks",
            f"{economics_hurdle:.1f}x",
            (
                f"{selected_summary['projected_shortage_positions']:,.0f}"
            ),
            (
                f"{selected_summary['transfer_units']:,.1f}"
            ),
            (
                f"{selected_summary['actual_units_protected']:,.1f}"
            ),
            (
                f"{selected_summary['actual_lost_unit_reduction_pct']:.1%}"
            ),
            (
                f"${selected_summary['actual_sales_protected']:,.0f}"
            ),
            (
                f"${selected_summary['transfer_cost']:,.0f}"
            ),
            (
                f"${selected_summary['actual_net_margin']:,.0f}"
            ),
        ],
    }
)

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True,
)


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

st.divider()

st.subheader("Decision interpretation")

if margin_delta > 0 and protected_delta > 0:
    st.success(
        "The selected policy improves both realised service outcomes "
        "and simulated commercial value versus the current policy."
    )

elif margin_delta > 0:
    st.info(
        "The selected policy improves simulated commercial value, "
        "but does not materially improve realised service outcomes."
    )

elif protected_delta > 0:
    st.warning(
        "The selected policy protects more realised demand, "
        "but additional operational cost reduces net commercial value."
    )

else:
    st.warning(
        "The selected policy does not outperform the current policy "
        "on either realised units protected or simulated net margin."
    )


# ------------------------------------------------------------
# DETAIL
# ------------------------------------------------------------

with st.expander(
    "View selected-policy intervention detail"
):
    detail_columns = [
        "site_id",
        "state",
        "sku_id",
        "category",
        "velocity_band",
        "forecast_7d",
        "actual_next7",
        "shortage_units",
        "transfer_units",
        "unresolved_units",
        "actual_units_protected",
        "actual_sales_protected",
        "actual_net_margin",
    ]

    detail_display = (
        selected_detail[
            detail_columns
        ]
        .sort_values(
            "actual_net_margin",
            ascending=False,
        )
        .rename(
            columns={
                "site_id": "Site",
                "state": "State",
                "sku_id": "SKU",
                "category": "Category",
                "velocity_band": "Velocity",
                "forecast_7d": "7-Day Forecast",
                "actual_next7": "Actual Next 7 Days",
                "shortage_units": "Shortage Units",
                "transfer_units": "Transfer Units",
                "unresolved_units": "Unresolved Units",
                "actual_units_protected": "Actual Units Protected",
                "actual_sales_protected": "Actual Sales Protected",
                "actual_net_margin": "Net Margin",
            }
        )
    )

    st.dataframe(
        detail_display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Site": st.column_config.TextColumn(
                "Site",
                width="small",
            ),
            "State": st.column_config.TextColumn(
                "State",
                width="small",
            ),
            "SKU": st.column_config.TextColumn(
                "SKU",
                width="small",
            ),
            "Category": st.column_config.TextColumn(
                "Category",
                width="medium",
            ),
            "Velocity": st.column_config.TextColumn(
                "Velocity",
                width="small",
            ),
            "7-Day Forecast": st.column_config.NumberColumn(
                "7-Day Forecast",
                format="%.1f",
            ),
            "Actual Next 7 Days": st.column_config.NumberColumn(
                "Actual Next 7 Days",
                format="%.0f",
            ),
            "Shortage Units": st.column_config.NumberColumn(
                "Shortage Units",
                format="%.1f",
            ),
            "Transfer Units": st.column_config.NumberColumn(
                "Transfer Units",
                format="%.1f",
            ),
            "Unresolved Units": st.column_config.NumberColumn(
                "Unresolved Units",
                format="%.1f",
            ),
            "Actual Units Protected": st.column_config.NumberColumn(
                "Actual Units Protected",
                format="%.1f",
            ),
            "Actual Sales Protected": st.column_config.NumberColumn(
                "Actual Sales Protected",
                format="$%.0f",
            ),
            "Net Margin": st.column_config.NumberColumn(
                "Net Margin",
                format="$%.0f",
            ),
        },
    )
    
    st.caption(
        "Scenario settings are policy hypotheses rather than optimised production thresholds. "
        "All outcomes use synthetic retail data."
    )
    