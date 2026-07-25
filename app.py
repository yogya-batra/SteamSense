"""SteamSense Dashboard Home Landing Page.

Main Streamlit entry point for the SteamSense NLP Sentiment & Topic Modeling Analytics platform.
"""

from datetime import datetime
import streamlit as st

from components.charts import (
    render_compound_score_chart,
    render_sentiment_distribution_chart,
    render_top_games_chart,
    render_topic_distribution_chart,
)
from components.filters import render_horizontal_filter_bar
from components.insights import render_key_insights
from components.metrics import render_kpi_cards
from components.sidebar import render_sidebar
from utils.constants import APP_SUBTITLE, APP_TITLE, APP_VERSION, CSS_PATH
from utils.data_loader import load_dataset_safe
from utils.helpers import apply_filters, format_number, render_theme_css

# 1. Page Configuration (Must be first Streamlit command)
st.set_page_config(
    page_title=f"{APP_TITLE} - Intelligence Dashboard",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Inject Enterprise Custom CSS (theme-aware; base stylesheet is cached)
render_theme_css(CSS_PATH)

# 3. Load Cached Dataset
df = load_dataset_safe()

# 4. Render Sidebar Branding & Info
render_sidebar(df)

# 5. Header Bar (Compact Enterprise Layout)
current_time_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.markdown(
        f"""
        <div style="padding: 4px 0 12px 0;">
            <h1 style="font-size: 1.6rem; font-weight: 700; color: var(--text-primary); margin: 0; letter-spacing: -0.02em;">
                🎮 {APP_TITLE}
            </h1>
            <p style="font-size: 0.875rem; color: var(--text-secondary); margin: 2px 0 0 0;">
                {APP_SUBTITLE}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_col2:
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# 6. Dataset Status Bar
if df is not None and not df.empty:
    total_reconciliation_count = len(df)
    unique_games_count = df["app_name"].nunique() if "app_name" in df.columns else 0
    unique_topics_count = df["dominant_topic"].nunique() if "dominant_topic" in df.columns else 0

    st.markdown(
        f"""
        <div class="status-bar-container">
            <div class="status-item">
                <span class="status-label">Dataset</span>
                <span class="status-value">Steam Reviews</span>
            </div>
            <div class="status-item">
                <span class="status-label">Records</span>
                <span class="status-value">{format_number(total_reconciliation_count)}</span>
            </div>
            <div class="status-item">
                <span class="status-label">Games</span>
                <span class="status-value">{format_number(unique_games_count)}</span>
            </div>
            <div class="status-item">
                <span class="status-label">Topics</span>
                <span class="status-value">{format_number(unique_topics_count)}</span>
            </div>
            <div class="status-item">
                <span class="status-label">Last Updated</span>
                <span class="status-value">{current_time_str}</span>
            </div>
            <div class="status-item">
                <span class="status-label">Pipeline Status</span>
                <span class="status-value"><span class="badge-healthy">● Healthy</span></span>
            </div>
            <div class="status-item">
                <span class="status-label">Version</span>
                <span class="status-value">{APP_VERSION}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 7. Render Metrics Cards
if df is None or df.empty:
    st.warning("⚠️ No data available. Please verify dataset file at `data/processed/steam_reviews_topics.csv`.")
else:
    render_kpi_cards(df)

    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    # 8. Horizontal Filter Toolbar
    filter_choices = render_horizontal_filter_bar(df)

    filtered_df = apply_filters(
        df,
        selected_games=filter_choices["selected_games"],
        selected_sentiments=filter_choices["selected_sentiments"],
        selected_topics=filter_choices["selected_topics"],
        search_keyword=filter_choices["search_keyword"],
    )

    if filtered_df.empty:
        st.warning("⚠️ No records match the selected filter criteria.")
    else:
        # Active Filter Banner if applicable
        active_filters = []
        if filter_choices["selected_games"] and "All Games" not in filter_choices["selected_games"]:
            active_filters.append(f"Games ({len(filter_choices['selected_games'])})")
        if filter_choices["selected_sentiments"] and "All Sentiments" not in filter_choices["selected_sentiments"]:
            active_filters.append(f"Sentiments ({', '.join(filter_choices['selected_sentiments'])})")
        if filter_choices["selected_topics"] and "All Topics" not in filter_choices["selected_topics"]:
            active_filters.append(f"Topics ({len(filter_choices['selected_topics'])})")
        if filter_choices["search_keyword"]:
            active_filters.append(f"Keyword: '{filter_choices['search_keyword']}'")

        if active_filters:
            st.info(f"🔍 Filtered subset: **{len(filtered_df):,}** of **{len(df):,}** reviews matching: {', '.join(active_filters)}")

        # 9. 2x2 Plotly Visual Analytics Grid
        row1_col1, row1_col2 = st.columns(2)

        with row1_col1:
            st.plotly_chart(
                render_sentiment_distribution_chart(filtered_df),
                use_container_width=True,
            )

        with row1_col2:
            st.plotly_chart(
                render_topic_distribution_chart(filtered_df, top_n=8),
                use_container_width=True,
            )

        row2_col1, row2_col2 = st.columns(2)

        with row2_col1:
            st.plotly_chart(
                render_compound_score_chart(filtered_df),
                use_container_width=True,
            )

        with row2_col2:
            st.plotly_chart(
                render_top_games_chart(filtered_df, top_n=8),
                use_container_width=True,
            )

        st.markdown("<div style='margin-bottom: 16px;'></div>", unsafe_allow_html=True)

        # 10. Key Insights Section
        render_key_insights(filtered_df)

        st.markdown("<div style='margin-bottom: 16px;'></div>", unsafe_allow_html=True)

        # 11. Recent Reviews Enterprise Table
        st.markdown('<div class="filter-toolbar-title">Recent Ingested Reviews</div>', unsafe_allow_html=True)
        st.dataframe(
            filtered_df[
                [
                    "app_id",
                    "app_name",
                    "sentiment_label",
                    "compound_score",
                    "dominant_topic_label",
                    "topic_probability",
                    "review_text",
                ]
            ].head(100),
            use_container_width=True,
            height=300,
        )

# 12. Footer
st.markdown(
    f"""
    <div class="app-footer">
        <b>SteamSense Intelligence Platform</b> • Version {APP_VERSION} • Data Engine: LDA & VADER
    </div>
    """,
    unsafe_allow_html=True,
)
