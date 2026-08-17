from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

RUNTIME = ROOT / "outputs" / "runtime"
DIAGNOSTICS = ROOT / "outputs" / "diagnostics"


st.title("Availability Risk")

st.caption(
    "Which SKU × Site positions are most likely to lose sales, "
    "and where should the business focus first?"
)


@st.cache_data
def load_queue():
    return pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )


@st.cache_data
def load_rebalancing():
    return pd.read_csv(
        DIAGNOSTICS / "constrained_allocation_detail.csv",
        low_memory=False,
    )


queue = load_queue()
rebalancing = load_rebalancing()


# ------------------------------------------------------------
# FILTERS
# ------------------------------------------------------------

st.sidebar.header("Filters")

state_options = ["All"] + sorted(
    queue["state"]
    .dropna()
    .unique()
    .tolist()
)

state = st.sidebar.selectbox(
    "State",
    state_options,
    key="risk_state",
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
    key="risk_site",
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
    key="risk_category",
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
    key="risk_velocity",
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
    key="risk_sku",
)


# ------------------------------------------------------------
# PREPARE RISK DATA
# ------------------------------------------------------------

filtered = queue.copy()

if state != "All":
    filtered = filtered[
        filtered["state"] == state
    ]

if site != "All":
    filtered = filtered[
        filtered["site_id"] == site
    ]

if category != "All":
    filtered = filtered[
        filtered["category"] == category
    ]

if velocity != "All":
    filtered = filtered[
        filtered["velocity_band"] == velocity
    ]

if sku != "All":
    filtered = filtered[
        filtered["sku_id"] == sku
    ]


risks = filtered[
    filtered["shortfall"] > 0
].copy()


risks["actual_shortage"] = (
    risks["lost_no_action"] > 0
)

risks["forecast_error"] = (
    risks["forecast_7d"]
    - risks["actual_next7"]
)

risks["underforecast_units"] = (
    risks["actual_next7"]
    - risks["forecast_7d"]
).clip(lower=0)

risks["unit_sales_value"] = (
    risks["rrp_aud"] * 0.93
)

risks["potential_sales_at_risk"] = (
    risks["shortfall"]
    * risks["unit_sales_value"]
)

risks["realised_sales_at_risk"] = (
    risks["lost_no_action"]
    * risks["unit_sales_value"]
)

risks["risk_priority_score"] = (
    risks["potential_sales_at_risk"]
    + risks["realised_sales_at_risk"]
)


# ------------------------------------------------------------
# HEADLINE KPIs
# ------------------------------------------------------------

st.subheader("Risk overview")

if risks.empty:
    st.success(
        "No projected availability risks for the selected filters."
    )
    st.stop()


risk_precision = (
    risks["actual_shortage"].mean()
)

projected_shortage_units = float(
    risks["shortfall"].sum()
)

actual_lost_units = float(
    risks["lost_no_action"].sum()
)

potential_sales_at_risk = float(
    risks["potential_sales_at_risk"].sum()
)

realised_sales_at_risk = float(
    risks["realised_sales_at_risk"].sum()
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Projected risk positions",
    f"{len(risks):,}",
)

c2.metric(
    "Projected shortage units",
    f"{projected_shortage_units:,.1f}",
)

c3.metric(
    "Actual shortage positions",
    f"{risks['actual_shortage'].sum():,}",
)

c4.metric(
    "Risk precision",
    f"{risk_precision:.1%}",
)


c1, c2, c3 = st.columns(3)

c1.metric(
    "Actual lost units",
    f"{actual_lost_units:,.0f}",
)

c2.metric(
    "Forecast shortage value",
    f"${potential_sales_at_risk:,.0f}",
)

c3.metric(
    "Realised lost-sales exposure",
    f"${realised_sales_at_risk:,.0f}",
)


st.divider()


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

if risk_precision < 0.30:
    st.warning(
        "Less than 30% of projected shortage positions became realised "
        "shortages in this evaluation period. The forecast still identifies "
        "useful opportunities, but intervention volume should be balanced "
        "against alert precision."
    )

elif risk_precision < 0.60:
    st.info(
        "Projected shortage risk has moderate precision. "
        "Prioritisation and intervention economics remain important "
        "because not every risk will become a realised lost sale."
    )

else:
    st.success(
        "Projected shortage positions show comparatively strong precision "
        "against realised demand for the selected filters."
    )


# ------------------------------------------------------------
# RISK BY CATEGORY
# ------------------------------------------------------------

st.subheader("Risk concentration by category")

category_risk = (
    risks.groupby(
        "category",
        as_index=False,
    )
    .agg(
        projected_risk_positions=(
            "sku_id",
            "size",
        ),
        actual_shortage_positions=(
            "actual_shortage",
            "sum",
        ),
        projected_shortage_units=(
            "shortfall",
            "sum",
        ),
        actual_lost_units=(
            "lost_no_action",
            "sum",
        ),
        potential_sales_at_risk=(
            "potential_sales_at_risk",
            "sum",
        ),
    )
)

category_risk[
    "risk_precision"
] = (
    category_risk[
        "actual_shortage_positions"
    ]
    / category_risk[
        "projected_risk_positions"
    ]
)


category_chart_data = (
    category_risk[
        [
            "category",
            "projected_risk_positions",
            "actual_shortage_positions",
        ]
    ]
    .rename(
        columns={
            "category": "Category",
            "projected_risk_positions": "Projected Risks",
            "actual_shortage_positions": "Actual Shortages",
        }
    )
    .melt(
        id_vars="Category",
        var_name="Risk Type",
        value_name="Positions",
    )
)


category_chart = (
    alt.Chart(
        category_chart_data
    )
    .mark_bar()
    .encode(
        x=alt.X(
            "Category:N",
            title=None,
            axis=alt.Axis(
                labelAngle=0,
                labelLimit=140,
            ),
        ),
        y=alt.Y(
            "Positions:Q",
            title="Positions",
        ),
        xOffset=alt.XOffset(
            "Risk Type:N"
        ),
        color=alt.Color(
            "Risk Type:N",
            title=None,
        ),
        tooltip=[
            alt.Tooltip(
                "Category:N",
                title="Category",
            ),
            alt.Tooltip(
                "Risk Type:N",
                title="Risk Type",
            ),
            alt.Tooltip(
                "Positions:Q",
                title="Positions",
                format=",",
            ),
        ],
    )
    .properties(
        height=340
    )
)


st.altair_chart(
    category_chart,
    use_container_width=True,
)


with st.expander(
    "View category risk detail"
):
    category_display = category_risk.copy()

    category_display[
        "projected_shortage_units"
    ] = (
        category_display[
            "projected_shortage_units"
        ]
        .round(1)
    )

    category_display[
        "actual_lost_units"
    ] = (
        category_display[
            "actual_lost_units"
        ]
        .round(1)
    )

    category_display[
        "potential_sales_at_risk"
    ] = (
        category_display[
            "potential_sales_at_risk"
        ]
        .round(0)
    )

    category_display[
        "risk_precision"
    ] = (
        category_display[
            "risk_precision"
        ]
        .map(
            lambda x: f"{x:.1%}"
        )
    )

    category_display = (
        category_display.rename(
            columns={
                "category": "Category",
                "projected_risk_positions": "Projected Risk Positions",
                "actual_shortage_positions": "Actual Shortage Positions",
                "projected_shortage_units": "Projected Shortage Units",
                "actual_lost_units": "Actual Lost Units",
                "potential_sales_at_risk": "Forecast Shortage Value",
                "risk_precision": "Risk Precision",
            }
        )
    )

    st.dataframe(
        category_display.sort_values(
            "Forecast Shortage Value",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )


# ------------------------------------------------------------
# PRIORITY QUEUE
# ------------------------------------------------------------

st.subheader("Priority availability risks")

priority_columns = [
    "site_id",
    "state",
    "sku_id",
    "category",
    "velocity_band",
    "forecast_7d",
    "shortfall",
    "potential_sales_at_risk",
    "recommended_action",
]


priority = (
    risks[
        priority_columns
    ]
    .sort_values(
        [
            "potential_sales_at_risk",
            "shortfall",
        ],
        ascending=False,
    )
    .copy()
)


priority["available_supply"] = (
    risks.loc[
        priority.index,
        "closing_soh",
    ]
    + risks.loc[
        priority.index,
        "inbound",
    ]
)


for column in [
    "forecast_7d",
    "available_supply",
    "shortfall",
]:
    priority[column] = (
        priority[column]
        .round(1)
    )

priority[
    "potential_sales_at_risk"
] = (
    priority[
        "potential_sales_at_risk"
    ]
    .map(lambda x: f"${x:,.0f}")
)


priority_display = priority[
    [
        "site_id",
        "state",
        "sku_id",
        "category",
        "velocity_band",
        "forecast_7d",
        "available_supply",
        "shortfall",
        "potential_sales_at_risk",
        "recommended_action",
    ]
].rename(
    columns={
        "site_id": "Site",
        "state": "State",
        "sku_id": "SKU",
        "category": "Category",
        "velocity_band": "Velocity",
        "forecast_7d": "7-Day Forecast",
        "available_supply": "Available Supply",
        "shortfall": "Shortage Units",
        "potential_sales_at_risk": "Forecast Shortage Value",
        "recommended_action": "Recommended Action",
    }
)


st.dataframe(
    priority_display,
    use_container_width=True,
    hide_index=True,
)


# ------------------------------------------------------------
# REBALANCING FEASIBILITY
# ------------------------------------------------------------

st.subheader("Can existing network stock solve the risk?")

rebalance = rebalancing.copy()

if state != "All":
    rebalance = rebalance[
        rebalance["state"] == state
    ]

if site != "All":
    rebalance = rebalance[
        rebalance["site_id"] == site
    ]

if category != "All":
    rebalance = rebalance[
        rebalance["category"] == category
    ]

if velocity != "All":
    rebalance = rebalance[
        rebalance["velocity_band"] == velocity
    ]

if sku != "All":
    rebalance = rebalance[
        rebalance["sku_id"] == sku
    ]


if rebalance.empty:
    st.info(
        "No matching network rebalancing analysis "
        "for the selected filters."
    )

else:
    fully = int(
        (
            rebalance["classification"]
            == "FULLY RESOLVED"
        ).sum()
    )

    unresolved = int(
        (
            rebalance["classification"]
            == "UNRESOLVED BY TRANSFER"
        ).sum()
    )

    transfer_units = float(
        rebalance["transfer_units"].sum()
    )

    unresolved_units = float(
        rebalance["unresolved_units"].sum()
    )

    resolution_pct = (
        transfer_units
        / rebalance["shortage_units"].sum()
        if rebalance["shortage_units"].sum() > 0
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Fully resolvable positions",
        f"{fully:,}",
    )

    c2.metric(
        "Unresolved positions",
        f"{unresolved:,}",
    )

    c3.metric(
        "Shortage units resolved",
        f"{resolution_pct:.1%}",
    )

    c4.metric(
        "Unresolved units",
        f"{unresolved_units:,.1f}",
    )

    st.caption(
        f"{transfer_units:,.1f} projected shortage units can be "
        "rebalanced using economically feasible regional transfers "
        "under the current policy."
    )


# ------------------------------------------------------------
# SINGLE SKU INVESTIGATION
# ------------------------------------------------------------

if sku != "All":
    st.divider()

    st.subheader(
        f"Risk investigation — {sku}"
    )

    sku_network = queue[
        queue["sku_id"] == sku
    ].copy()

    sku_network[
        "available_supply"
    ] = (
        sku_network["closing_soh"]
        + sku_network["inbound"]
    )

    sku_network[
        "inventory_position"
    ] = (
        sku_network["available_supply"]
        - sku_network["forecast_7d"]
    )

    sku_view = (
        sku_network[
            [
                "site_id",
                "state",
                "velocity_band",
                "forecast_7d",
                "actual_next7",
                "closing_soh",
                "inbound",
                "available_supply",
                "shortfall",
                "excess",
                "inventory_position",
                "recommended_action",
            ]
        ]
        .sort_values(
            "inventory_position"
        )
        .copy()
    )


    for column in [
        "forecast_7d",
        "actual_next7",
        "closing_soh",
        "inbound",
        "available_supply",
        "shortfall",
        "excess",
        "inventory_position",
    ]:
        sku_view[column] = (
            sku_view[column]
            .round(1)
        )


    sku_view = sku_view.rename(
        columns={
            "site_id": "Site",
            "state": "State",
            "velocity_band": "Velocity",
            "forecast_7d": "7-Day Forecast",
            "actual_next7": "Actual Next 7 Days",
            "closing_soh": "Closing SOH",
            "inbound": "Inbound",
            "available_supply": "Available Supply",
            "shortfall": "Shortage Units",
            "excess": "Excess Units",
            "inventory_position": "Inventory Position",
            "recommended_action": "Recommended Action",
        }
    )


    st.dataframe(
        sku_view,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Negative inventory position indicates forecast demand exceeds "
        "available supply. Positive values indicate forecast surplus."
    )


# ------------------------------------------------------------
# DOWNLOAD
# ------------------------------------------------------------

csv = priority_display.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download filtered risk queue",
    data=csv,
    file_name="availability_risk_queue.csv",
    mime="text/csv",
)


st.caption(
    "Risk outcomes are evaluated against synthetic realised demand. "
    "The purpose is to demonstrate prioritisation and decision logic, "
    "not observed retailer performance."
)