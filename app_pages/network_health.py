from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

RUNTIME = ROOT / "outputs" / "runtime"
DIAGNOSTICS = ROOT / "outputs" / "diagnostics"


st.title("Network Health")

st.caption(
    "Do we have enough stock across the network, "
    "and is inventory sitting in the right locations?"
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
        DIAGNOSTICS
        / "constrained_allocation_detail.csv",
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
    key="network_state",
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
    key="network_site",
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
    key="network_category",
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
    key="network_velocity",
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
    key="network_sku",
)


risk_only = st.sidebar.toggle(
    "Projected shortage positions only",
    value=False,
    key="network_risk_only",
)


# ------------------------------------------------------------
# APPLY FILTERS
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

if risk_only:
    filtered = filtered[
        filtered["shortfall"] > 0
    ]


# ------------------------------------------------------------
# KPI LAYER
# ------------------------------------------------------------

risk_positions = int(
    (filtered["shortfall"] > 0).sum()
)

excess_positions = int(
    (filtered["excess"] > 0).sum()
)

shortage_units = float(
    filtered["shortfall"].sum()
)

excess_units = float(
    filtered["excess"].sum()
)

lost_no_action = float(
    filtered["lost_no_action"].sum()
)

protected_units = float(
    filtered["units_protected"].sum()
)

sales_protected = float(
    filtered["sales_protected"].sum()
)


st.subheader("Network inventory position")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "SKU × Site positions",
    f"{len(filtered):,}",
)

c2.metric(
    "Projected shortage positions",
    f"{risk_positions:,}",
)

c3.metric(
    "Positions with excess stock",
    f"{excess_positions:,}",
)

c4.metric(
    "Units protected by current actions",
    f"{protected_units:,.0f}",
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Projected shortage units",
    f"{shortage_units:,.1f}",
)

c2.metric(
    "Excess units",
    f"{excess_units:,.0f}",
)

c3.metric(
    "Lost units — no intervention",
    f"{lost_no_action:,.0f}",
)

c4.metric(
    "Simulated sales protected",
    f"${sales_protected:,.0f}",
)


# ------------------------------------------------------------
# BUSINESS INTERPRETATION
# ------------------------------------------------------------

st.divider()

if (
    risk_positions > 0
    and excess_positions > risk_positions
):
    st.info(
        "The network is not simply short of inventory. "
        "There are projected shortages at some locations while "
        "substantial excess stock exists elsewhere, indicating an "
        "inventory positioning and rebalancing opportunity."
    )

elif risk_positions == 0:
    st.success(
        "No projected shortage positions are present for the current filters."
    )

else:
    st.warning(
        "Projected shortages are present and network excess is comparatively limited."
    )


# ------------------------------------------------------------
# CATEGORY VIEW
# ------------------------------------------------------------

st.subheader("Shortage vs excess by category")

category_health = (
    filtered.groupby(
        "category",
        as_index=False,
    )
    .agg(
        shortage_positions=(
            "shortfall",
            lambda x: int((x > 0).sum()),
        ),
        excess_positions=(
            "excess",
            lambda x: int((x > 0).sum()),
        ),
        shortage_units=(
            "shortfall",
            "sum",
        ),
        excess_units=(
            "excess",
            "sum",
        ),
        lost_units=(
            "lost_no_action",
            "sum",
        ),
    )
    .sort_values(
        "shortage_units",
        ascending=False,
    )
)


category_chart_data = (
    category_health[
        [
            "category",
            "shortage_units",
            "excess_units",
        ]
    ]
    .rename(
        columns={
            "category": "Category",
            "shortage_units": "Shortage Units",
            "excess_units": "Excess Units",
        }
    )
    .melt(
        id_vars="Category",
        var_name="Inventory Position",
        value_name="Units",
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
            sort=None,
            axis=alt.Axis(
                labelAngle=0,
                labelLimit=140,
            ),
        ),
        y=alt.Y(
            "Units:Q",
            title="Units",
        ),
        xOffset=alt.XOffset(
            "Inventory Position:N"
        ),
        color=alt.Color(
            "Inventory Position:N",
            title=None,
        ),
        tooltip=[
            alt.Tooltip(
                "Category:N",
                title="Category",
            ),
            alt.Tooltip(
                "Inventory Position:N",
                title="Position",
            ),
            alt.Tooltip(
                "Units:Q",
                title="Units",
                format=",.1f",
            ),
        ],
    )
    .properties(
        height=360
    )
)


st.altair_chart(
    category_chart,
    use_container_width=True,
)


with st.expander(
    "View category detail"
):
    display = (
        category_health.copy()
    )

    for column in [
        "shortage_units",
        "excess_units",
        "lost_units",
    ]:
        display[column] = (
            display[column]
            .round(1)
        )

    display = display.rename(
        columns={
            "category": "Category",
            "shortage_positions": "Shortage Positions",
            "excess_positions": "Excess Positions",
            "shortage_units": "Shortage Units",
            "excess_units": "Excess Units",
            "lost_units": "Lost Units",
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )


# ------------------------------------------------------------
# REBALANCING OPPORTUNITY
# ------------------------------------------------------------

st.subheader("Network rebalancing opportunity")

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
        "No projected rebalancing opportunities for the selected filters."
    )

else:
    fully_resolved = int(
        (
            rebalance[
                "classification"
            ]
            == "FULLY RESOLVED"
        ).sum()
    )

    unresolved = int(
        (
            rebalance[
                "classification"
            ]
            == "UNRESOLVED BY TRANSFER"
        ).sum()
    )

    transfer_units = float(
        rebalance[
            "transfer_units"
        ].sum()
    )

    unresolved_units = float(
        rebalance[
            "unresolved_units"
        ].sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Shortage positions assessed",
        f"{len(rebalance):,}",
    )

    c2.metric(
        "Fully resolvable by transfer",
        f"{fully_resolved:,}",
    )

    c3.metric(
        "Transfer units",
        f"{transfer_units:,.1f}",
    )

    c4.metric(
        "Unresolved units",
        f"{unresolved_units:,.1f}",
    )

    st.caption(
        f"{unresolved:,} shortage positions remain unresolved by "
        "economically feasible regional transfer under the current policy."
    )


# ------------------------------------------------------------
# SKU DRILL-DOWN
# ------------------------------------------------------------

if sku != "All":
    st.divider()

    st.subheader(
        f"SKU network view — {sku}"
    )

    sku_network = queue[
        queue["sku_id"] == sku
    ].copy()

    if state != "All":
        sku_network = sku_network[
            sku_network["state"]
            == state
        ]

    sku_network["inventory_position"] = (
        sku_network["closing_soh"]
        + sku_network["inbound"]
        - sku_network["forecast_7d"]
    )

    sku_display = (
        sku_network[
            [
                "site_id",
                "state",
                "velocity_band",
                "forecast_7d",
                "actual_next7",
                "closing_soh",
                "inbound",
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
        "shortfall",
        "excess",
        "inventory_position",
    ]:
        sku_display[column] = (
            sku_display[column]
            .round(1)
        )

    sku_display = sku_display.rename(
        columns={
            "site_id": "Site",
            "state": "State",
            "velocity_band": "Velocity",
            "forecast_7d": "7-Day Forecast",
            "actual_next7": "Actual Next 7 Days",
            "closing_soh": "Closing SOH",
            "inbound": "Inbound",
            "shortfall": "Shortage Units",
            "excess": "Excess Units",
            "inventory_position": "Inventory Position",
            "recommended_action": "Recommended Action",
        }
    )

    st.dataframe(
        sku_display,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Negative inventory position indicates forecast demand exceeds "
        "available supply. Positive values indicate forecast surplus."
    )


# ------------------------------------------------------------
# TOP IMBALANCE SKUs
# ------------------------------------------------------------

st.subheader("Top inventory imbalance SKUs")

sku_imbalance = (
    filtered.groupby(
        "sku_id",
        as_index=False,
    )
    .agg(
        shortage_sites=(
            "shortfall",
            lambda x: int((x > 0).sum()),
        ),
        excess_sites=(
            "excess",
            lambda x: int((x > 0).sum()),
        ),
        shortage_units=(
            "shortfall",
            "sum",
        ),
        excess_units=(
            "excess",
            "sum",
        ),
        lost_units=(
            "lost_no_action",
            "sum",
        ),
    )
)

sku_imbalance = sku_imbalance[
    sku_imbalance[
        "shortage_units"
    ]
    > 0
].copy()

sku_imbalance[
    "imbalance_score"
] = (
    sku_imbalance[
        "shortage_units"
    ]
    + sku_imbalance[
        "lost_units"
    ]
)

sku_imbalance = (
    sku_imbalance.sort_values(
        "imbalance_score",
        ascending=False,
    )
    .head(15)
)

for column in [
    "shortage_units",
    "excess_units",
    "lost_units",
    "imbalance_score",
]:
    sku_imbalance[column] = (
        sku_imbalance[column]
        .round(1)
    )


if sku_imbalance.empty:
    st.info(
        "No material SKU-level inventory imbalances for the selected filters."
    )

else:
    imbalance_display = (
        sku_imbalance.rename(
            columns={
                "sku_id": "SKU",
                "shortage_sites": "Shortage Sites",
                "excess_sites": "Excess Sites",
                "shortage_units": "Shortage Units",
                "excess_units": "Excess Units",
                "lost_units": "Lost Units",
                "imbalance_score": "Imbalance Score",
            }
        )
    )

    st.dataframe(
        imbalance_display,
        use_container_width=True,
        hide_index=True,
    )


st.caption(
    "All transaction, forecast and inventory records are synthetic. "
    "Outputs demonstrate decision-analysis logic rather than observed retailer performance."
)