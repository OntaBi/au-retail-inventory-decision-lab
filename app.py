import streamlit as st


st.set_page_config(
    page_title="AU Retail Inventory Decision Lab",
    page_icon="📦",
    layout="wide",
)


st.markdown(
    """
    <div style="margin-bottom: 0.75rem;">
        <h1 style="margin-bottom: 0.25rem;">
            AU Retail Inventory Decision Lab
        </h1>
        <p style="
            color: #9CA3AF;
            margin-top: 0;
            margin-bottom: 0.75rem;
        ">
            Synthetic Australian technology retail scenario |
            50 stores |
            1,200 SKUs |
            Forecast → Availability → Rebalancing → Decision
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


pages = [
    st.Page(
        "app_pages/network_health.py",
        title="Network Health",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        "app_pages/availability_risk.py",
        title="Availability Risk",
        icon=":material/warning:",
    ),
    st.Page(
        "app_pages/recommendation_queue.py",
        title="Recommendation Queue",
        icon=":material/swap_horiz:",
    ),
    st.Page(
        "app_pages/scenario_lab.py",
        title="Scenario Lab",
        icon=":material/tune:",
    ),
    st.Page(
        "app_pages/model_diagnostics.py",
        title="Model Diagnostics",
        icon=":material/analytics:",
    ),
]


navigation = st.navigation(
    pages,
    position="top",
)

navigation.run()