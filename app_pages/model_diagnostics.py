from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "outputs" / "runtime"


st.title("Model Diagnostics")

st.caption(
    "How well does the demand forecast perform, where does it fail, "
    "and what does that mean for inventory decisions?"
)


@st.cache_data
def load_model_comparison():
    return pd.read_csv(
        RUNTIME / "model_comparison.csv"
    )


@st.cache_data
def load_queue():
    return pd.read_csv(
        RUNTIME / "recommendation_queue.csv",
        low_memory=False,
    )


model_comparison = load_model_comparison()
queue = load_queue()


# ------------------------------------------------------------
# ANALYSIS SCOPE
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
    key="model_state",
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
    key="model_site",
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
    key="model_category",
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
    key="model_velocity",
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
    key="model_sku",
)


# ------------------------------------------------------------
# APPLY SCOPE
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


st.sidebar.caption(
    f"{len(filtered):,} SKU × Site positions in scope"
)


if filtered.empty:
    st.warning(
        "No SKU × Site positions match the selected filters."
    )
    st.stop()


# ------------------------------------------------------------
# METRIC FUNCTIONS
# ------------------------------------------------------------

def calculate_metrics(df):
    actual = df["actual_next7"].to_numpy(float)
    forecast = df["forecast_7d"].to_numpy(float)

    error = forecast - actual
    absolute_error = np.abs(error)

    denominator = np.abs(actual).sum()

    mae = absolute_error.mean()

    wape = (
        absolute_error.sum() / denominator
        if denominator > 0
        else np.nan
    )

    bias = (
        error.sum() / denominator
        if denominator > 0
        else np.nan
    )

    return {
        "series": len(df),
        "actual_units": actual.sum(),
        "forecast_units": forecast.sum(),
        "mae": mae,
        "wape": wape,
        "bias": bias,
        "underforecast_units":
            np.maximum(
                actual - forecast,
                0,
            ).sum(),
        "overforecast_units":
            np.maximum(
                forecast - actual,
                0,
            ).sum(),
    }


def segment_metrics(
    df,
    segment_column,
):
    rows = []

    for segment, group in df.groupby(
        segment_column,
        dropna=False,
    ):
        metrics = calculate_metrics(
            group
        )

        metrics[
            segment_column
        ] = segment

        rows.append(
            metrics
        )

    return pd.DataFrame(
        rows
    )


scope_metrics = calculate_metrics(
    filtered
)


# ------------------------------------------------------------
# NETWORK-WIDE MODEL COMPARISON
# ------------------------------------------------------------

st.subheader(
    "Forecast model comparison"
)

st.caption(
    "Network-wide temporal validation. "
    "These results remain unchanged when analysis-scope filters are applied."
)


display_models = (
    model_comparison.copy()
)

display_models["WAPE"] = (
    display_models["wape"]
    .map(
        lambda x: f"{x:.1%}"
    )
)

display_models["Bias"] = (
    display_models["bias"]
    .map(
        lambda x: f"{x:.1%}"
    )
)

display_models["MAE"] = (
    display_models["mae"]
    .round(3)
)

display_models = (
    display_models[
        [
            "model",
            "MAE",
            "WAPE",
            "Bias",
        ]
    ]
)

display_models.columns = [
    "Model",
    "MAE",
    "WAPE",
    "Bias",
]


st.dataframe(
    display_models,
    use_container_width=True,
    hide_index=True,
)


best_wape = (
    model_comparison
    .sort_values(
        "wape"
    )
    .iloc[0]
)

best_bias = (
    model_comparison
    .assign(
        abs_bias=lambda x:
        x["bias"].abs()
    )
    .sort_values(
        "abs_bias"
    )
    .iloc[0]
)


st.markdown(
    "### Model selection summary"
)

summary_table = pd.DataFrame(
    {
        "Decision lens": [
            "Lowest WAPE",
            "Lowest absolute bias",
            "Primary business guardrail",
        ],
        "Result": [
            best_wape["model"],
            best_bias["model"],
            (
                "Bias + downstream "
                "availability outcome"
            ),
        ],
        "Evidence": [
            (
                f"WAPE "
                f"{best_wape['wape']:.1%}"
            ),
            (
                f"Bias "
                f"{best_bias['bias']:.1%}"
            ),
            (
                "Model changes must improve "
                "inventory decisions"
            ),
        ],
    }
)


st.dataframe(
    summary_table,
    use_container_width=True,
    hide_index=True,
)


st.info(
    "The lowest-WAPE model is not automatically the best inventory model. "
    "Systematic underforecasting can increase OOS risk even when absolute "
    "forecast error improves."
)


# ------------------------------------------------------------
# FILTERED SCOPE PERFORMANCE
# ------------------------------------------------------------

st.divider()

st.subheader(
    "Selected-scope forecast performance"
)

st.caption(
    "Metrics below use the latest seven-day realised-demand evaluation "
    "for the selected State / Site / Category / Velocity / SKU scope."
)


c1, c2, c3, c4 = st.columns(
    4
)

c1.metric(
    "SKU × Site series",
    f"{scope_metrics['series']:,}",
)

c2.metric(
    "WAPE",
    (
        f"{scope_metrics['wape']:.1%}"
        if not pd.isna(
            scope_metrics["wape"]
        )
        else "n/a"
    ),
)

c3.metric(
    "Bias",
    (
        f"{scope_metrics['bias']:.1%}"
        if not pd.isna(
            scope_metrics["bias"]
        )
        else "n/a"
    ),
)

c4.metric(
    "MAE",
    f"{scope_metrics['mae']:.2f}",
)


c1, c2, c3, c4 = st.columns(
    4
)

c1.metric(
    "Actual units",
    f"{scope_metrics['actual_units']:,.0f}",
)

c2.metric(
    "Forecast units",
    f"{scope_metrics['forecast_units']:,.0f}",
)

c3.metric(
    "Underforecast units",
    (
        f"{scope_metrics['underforecast_units']:,.0f}"
    ),
)

c4.metric(
    "Overforecast units",
    (
        f"{scope_metrics['overforecast_units']:,.0f}"
    ),
)


if (
    not pd.isna(
        scope_metrics["bias"]
    )
    and scope_metrics[
        "bias"
    ] < -0.10
):
    st.warning(
        "The selected scope is materially underforecast. "
        "For availability decisions, this can make stock positions appear "
        "safer than realised demand ultimately supports."
    )

elif (
    not pd.isna(
        scope_metrics["bias"]
    )
    and scope_metrics[
        "bias"
    ] > 0.10
):
    st.warning(
        "The selected scope is materially overforecast. "
        "This may increase excess inventory or unnecessary intervention risk."
    )

else:
    st.success(
        "Forecast bias for the selected scope is comparatively controlled."
    )


# ------------------------------------------------------------
# VELOCITY DIAGNOSTICS
# ------------------------------------------------------------

st.divider()

st.subheader(
    "Forecast performance by velocity"
)


velocity_df = segment_metrics(
    filtered,
    "velocity_band",
)


velocity_order = [
    "Very Low",
    "Low",
    "Medium",
    "High",
]


velocity_df[
    "velocity_band"
] = pd.Categorical(
    velocity_df[
        "velocity_band"
    ],
    categories=velocity_order,
    ordered=True,
)

velocity_df = (
    velocity_df.sort_values(
        "velocity_band"
    )
)


velocity_display = (
    velocity_df.copy()
)

velocity_display[
    "Actual units"
] = (
    velocity_display[
        "actual_units"
    ]
    .round(0)
)

velocity_display[
    "Forecast units"
] = (
    velocity_display[
        "forecast_units"
    ]
    .round(0)
)

velocity_display[
    "WAPE"
] = (
    velocity_display[
        "wape"
    ]
    .map(
        lambda x:
        f"{x:.1%}"
        if not pd.isna(x)
        else "n/a"
    )
)

velocity_display[
    "Bias"
] = (
    velocity_display[
        "bias"
    ]
    .map(
        lambda x:
        f"{x:.1%}"
        if not pd.isna(x)
        else "n/a"
    )
)

velocity_display[
    "Underforecast units"
] = (
    velocity_display[
        "underforecast_units"
    ]
    .round(0)
)

velocity_display[
    "Overforecast units"
] = (
    velocity_display[
        "overforecast_units"
    ]
    .round(0)
)


velocity_display = (
    velocity_display[
        [
            "velocity_band",
            "series",
            "Actual units",
            "Forecast units",
            "WAPE",
            "Bias",
            "Underforecast units",
            "Overforecast units",
        ]
    ]
)

velocity_display.columns = [
    "Velocity band",
    "Series",
    "Actual units",
    "Forecast units",
    "WAPE",
    "Bias",
    "Underforecast units",
    "Overforecast units",
]


st.dataframe(
    velocity_display,
    use_container_width=True,
    hide_index=True,
)


# Only show the chart when more than one
# velocity band is being compared.
if len(velocity_df) > 1:

    velocity_chart_data = (
        velocity_df[
            [
                "velocity_band",
                "wape",
                "bias",
            ]
        ]
        .copy()
    )

    velocity_chart_data[
        "WAPE"
    ] = (
        velocity_chart_data[
            "wape"
        ]
        * 100
    )

    velocity_chart_data[
        "Bias"
    ] = (
        velocity_chart_data[
            "bias"
        ]
        * 100
    )


    velocity_long = (
        velocity_chart_data.melt(
            id_vars=[
                "velocity_band"
            ],
            value_vars=[
                "WAPE",
                "Bias",
            ],
            var_name="Metric",
            value_name="Percent",
        )
    )


    velocity_chart = (
        alt.Chart(
            velocity_long
        )
        .mark_bar()
        .encode(
            x=alt.X(
                "velocity_band:N",
                title="Velocity band",
                sort=velocity_order,
                axis=alt.Axis(
                    labelAngle=0,
                    labelLimit=120,
                ),
            ),
            xOffset=alt.XOffset(
                "Metric:N"
            ),
            y=alt.Y(
                "Percent:Q",
                title="Forecast metric (%)",
                axis=alt.Axis(
                    labelAngle=0,
                ),
            ),
            color=alt.Color(
                "Metric:N",
                title=None,
                scale=alt.Scale(
                    domain=[
                        "WAPE",
                        "Bias",
                    ],
                    range=[
                        "#76B7E5",
                        "#2BB3A3",
                    ],
                ),
            ),
            tooltip=[
                alt.Tooltip(
                    "velocity_band:N",
                    title="Velocity band",
                ),
                alt.Tooltip(
                    "Metric:N",
                    title="Metric",
                ),
                alt.Tooltip(
                    "Percent:Q",
                    title="Percent",
                    format=".1f",
                ),
            ],
        )
        .properties(
            height=320
        )
    )


    st.altair_chart(
        velocity_chart,
        use_container_width=True,
    )


# ------------------------------------------------------------
# CATEGORY DIAGNOSTICS
# ------------------------------------------------------------

if category == "All":
    st.divider()

    st.subheader(
        "Forecast bias by category"
    )

    category_df = (
        segment_metrics(
            filtered,
            "category",
        )
    )

    category_df[
        "bias_pct"
    ] = (
        category_df[
            "bias"
        ]
        * 100
    )


    category_chart = (
        alt.Chart(
            category_df
        )
        .mark_bar()
        .encode(
            x=alt.X(
                "bias_pct:Q",
                title="Forecast bias %",
                axis=alt.Axis(
                    labelAngle=0,
                ),
            ),
            y=alt.Y(
                "category:N",
                title=None,
                sort="x",
                axis=alt.Axis(
                    labelAngle=0,
                    labelLimit=180,
                ),
            ),
            tooltip=[
                alt.Tooltip(
                    "category:N",
                    title="Category",
                ),
                alt.Tooltip(
                    "bias_pct:Q",
                    title="Bias %",
                    format=".1f",
                ),
                alt.Tooltip(
                    "wape:Q",
                    title="WAPE",
                    format=".1%",
                ),
                alt.Tooltip(
                    "actual_units:Q",
                    title="Actual units",
                    format=",.0f",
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


# ------------------------------------------------------------
# STATE DIAGNOSTICS
# ------------------------------------------------------------

if state == "All":
    st.subheader(
        "Forecast bias by state"
    )

    state_df = (
        segment_metrics(
            filtered,
            "state",
        )
    )

    state_df[
        "bias_pct"
    ] = (
        state_df[
            "bias"
        ]
        * 100
    )


    state_chart = (
        alt.Chart(
            state_df
        )
        .mark_bar()
        .encode(
            x=alt.X(
                "bias_pct:Q",
                title="Forecast bias %",
                axis=alt.Axis(
                    labelAngle=0,
                ),
            ),
            y=alt.Y(
                "state:N",
                title=None,
                sort="x",
                axis=alt.Axis(
                    labelAngle=0,
                ),
            ),
            tooltip=[
                alt.Tooltip(
                    "state:N",
                    title="State",
                ),
                alt.Tooltip(
                    "bias_pct:Q",
                    title="Bias %",
                    format=".1f",
                ),
                alt.Tooltip(
                    "wape:Q",
                    title="WAPE",
                    format=".1%",
                ),
            ],
        )
        .properties(
            height=260
        )
    )


    st.altair_chart(
        state_chart,
        use_container_width=True,
    )


# ------------------------------------------------------------
# BUSINESS INTERPRETATION
# ------------------------------------------------------------

st.divider()

st.subheader(
    "What does this mean for the business?"
)


st.markdown(
    """
**1. Forecast accuracy is uneven by demand pattern.**  
Sparse SKU × Site demand naturally creates volatile percentage error.

**2. Volume and business consequence matter.**  
An error on a high-velocity SKU can matter more for availability than a
larger percentage error on an intermittent SKU.

**3. Bias is an inventory guardrail.**  
Systematic underforecasting can hide future OOS exposure, while persistent
overforecasting can drive excess inventory.

**4. Model performance therefore needs downstream validation.**  
Forecast changes should ultimately be judged on whether they improve
availability, intervention efficiency and commercial outcomes.
"""
)


st.success(
    "Recommended analytical approach: monitor WAPE, MAE and Bias together, "
    "then validate model changes through realised availability and "
    "commercial outcomes."
)


st.caption(
    "Network-wide model comparison uses temporal validation. "
    "Filtered diagnostics use the latest synthetic seven-day evaluation snapshot."
)