from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

RUNTIME = ROOT / "outputs" / "runtime"
DIAGNOSTICS = ROOT / "outputs" / "diagnostics"


st.title("Recommendation Queue")

st.caption(
    "Prioritised inventory actions based on projected shortage, "
    "network excess, transfer feasibility and commercial value."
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
    key="rec_state",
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
    key="rec_site",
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
    key="rec_category",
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
    key="rec_velocity",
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
    key="rec_sku",
)


# ------------------------------------------------------------
# FILTER REBALANCING QUEUE
# ------------------------------------------------------------

filtered = rebalancing.copy()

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


# ------------------------------------------------------------
# ACTION STATUS
# ------------------------------------------------------------

def action_label(row):
    if row["classification"] == "FULLY RESOLVED":
        return "TRANSFER STOCK"

    if row["classification"] == "PARTIALLY RESOLVED":
        return "TRANSFER + FOLLOW-UP"

    return "CFC / SUPPLY REVIEW"


if not filtered.empty:
    filtered["recommended_action"] = filtered.apply(
        action_label,
        axis=1,
    )

    filtered["priority_score"] = (
        filtered["net_margin"]
        + filtered["shortage_units"] * 10
    )


# ------------------------------------------------------------
# KPI SUMMARY
# ------------------------------------------------------------

st.subheader("Action summary")

if filtered.empty:
    st.info(
        "No recommendation rows match the selected filters."
    )
    st.stop()


transfer_actions = int(
    (
        filtered["recommended_action"]
        == "TRANSFER STOCK"
    ).sum()
)

follow_up_actions = int(
    (
        filtered["recommended_action"]
        == "TRANSFER + FOLLOW-UP"
    ).sum()
)

supply_review_actions = int(
    (
        filtered["recommended_action"]
        == "CFC / SUPPLY REVIEW"
    ).sum()
)

transfer_units = float(
    filtered["transfer_units"].sum()
)

net_margin = float(
    filtered["net_margin"].sum()
)

sales_protected = float(
    filtered["sales_protected"].sum()
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Actions in queue",
    f"{len(filtered):,}",
)

c2.metric(
    "Transfer actions",
    f"{transfer_actions:,}",
)

c3.metric(
    "Transfer units",
    f"{transfer_units:,.1f}",
)

c4.metric(
    "Estimated net margin",
    f"${net_margin:,.0f}",
)


c1, c2, c3 = st.columns(3)

c1.metric(
    "Transfer + follow-up",
    f"{follow_up_actions:,}",
)

c2.metric(
    "CFC / supply review",
    f"{supply_review_actions:,}",
)

c3.metric(
    "Estimated sales protected",
    f"${sales_protected:,.0f}",
)


# ------------------------------------------------------------
# BUSINESS INTERPRETATION
# ------------------------------------------------------------

st.divider()

if transfer_actions > 0:
    st.info(
        "The queue separates shortage positions that can be resolved through "
        "economically feasible stock transfers from those requiring broader "
        "CFC or supply intervention."
    )

else:
    st.warning(
        "No economically feasible transfer actions are available for the "
        "selected scope. Remaining shortages require CFC or supply review."
    )


# ------------------------------------------------------------
# PRIORITY QUEUE
# ------------------------------------------------------------

st.subheader("Prioritised actions")

display_columns = [
    "site_id",
    "state",
    "sku_id",
    "category",
    "velocity_band",
    "shortage_units",
    "transfer_units",
    "unresolved_units",
    "donor_count",
    "recommended_action",
    "sales_protected",
    "net_margin",
]


priority = (
    filtered[
        display_columns
    ]
    .sort_values(
        [
            "net_margin",
            "shortage_units",
        ],
        ascending=False,
    )
    .copy()
)


for column in [
    "shortage_units",
    "transfer_units",
    "unresolved_units",
]:
    priority[column] = (
        priority[column]
        .round(1)
    )


priority[
    "sales_protected"
] = (
    priority[
        "sales_protected"
    ]
    .map(
        lambda x: f"${x:,.0f}"
    )
)

priority[
    "net_margin"
] = (
    priority[
        "net_margin"
    ]
    .map(
        lambda x: f"${x:,.0f}"
    )
)


priority_display = (
    priority.rename(
        columns={
            "site_id": "Site",
            "state": "State",
            "sku_id": "SKU",
            "category": "Category",
            "velocity_band": "Velocity",
            "shortage_units": "Shortage Units",
            "transfer_units": "Transfer Units",
            "unresolved_units": "Unresolved Units",
            "donor_count": "Donor Sites",
            "recommended_action": "Recommended Action",
            "sales_protected": "Estimated Sales Protected",
            "net_margin": "Estimated Net Margin",
        }
    )
)


st.dataframe(
    priority_display,
    use_container_width=True,
    hide_index=True,
)


# ------------------------------------------------------------
# ACTION MIX
# ------------------------------------------------------------

st.subheader("Action mix")

action_mix = (
    filtered[
        "recommended_action"
    ]
    .value_counts()
    .rename_axis(
        "Action"
    )
    .reset_index(
        name="Positions"
    )
)


action_chart = (
    alt.Chart(
        action_mix
    )
    .mark_bar()
    .encode(
        x=alt.X(
            "Positions:Q",
            title="Number of positions",
            axis=alt.Axis(
                labelAngle=0,
            ),
        ),
        y=alt.Y(
            "Action:N",
            title=None,
            sort="-x",
            axis=alt.Axis(
                labelAngle=0,
                labelLimit=220,
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "Action:N",
                title="Recommended action",
            ),
            alt.Tooltip(
                "Positions:Q",
                title="Positions",
                format=",",
            ),
        ],
    )
    .properties(
        height=180,
    )
)


st.altair_chart(
    action_chart,
    use_container_width=True,
)


# ------------------------------------------------------------
# SELECTED SKU INVESTIGATION
# ------------------------------------------------------------

if sku != "All":
    st.divider()

    st.subheader(
        f"SKU decision view — {sku}"
    )

    sku_rows = queue[
        queue["sku_id"] == sku
    ].copy()

    sku_rows[
        "available_supply"
    ] = (
        sku_rows["closing_soh"]
        + sku_rows["inbound"]
    )

    sku_rows[
        "inventory_position"
    ] = (
        sku_rows[
            "available_supply"
        ]
        - sku_rows[
            "forecast_7d"
        ]
    )


    sku_view = (
        sku_rows[
            [
                "site_id",
                "state",
                "velocity_band",
                "forecast_7d",
                "actual_next7",
                "available_supply",
                "shortfall",
                "excess",
                "inventory_position",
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
            "available_supply": "Available Supply",
            "shortfall": "Shortage Units",
            "excess": "Excess Units",
            "inventory_position": "Inventory Position",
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
).encode(
    "utf-8"
)

st.download_button(
    "Download recommendation queue",
    data=csv,
    file_name="inventory_recommendation_queue.csv",
    mime="text/csv",
)


st.caption(
    "Recommendations are simulated decision outputs using synthetic inventory, "
    "forecast and cost assumptions. They are intended to demonstrate an "
    "explainable inventory decision workflow."
)