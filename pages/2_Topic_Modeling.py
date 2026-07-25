"""Topic Modeling Page for SteamSense Dashboard.

Dedicated LDA Topic Cluster Analytics, Sentiment-Topic Breakdown, Confidence Scores, and Representative Reviews Inspector.
"""

import streamlit as st

from components.charts import (
    render_topic_confidence_histogram,
    render_topic_distribution_chart,
    render_topic_sentiment_stacked_bar,
)
from components.sidebar import render_sidebar
from utils.constants import CSS_PATH
from utils.data_loader import load_dataset_safe
from utils.helpers import (
    format_number,
    format_percentage,
    format_score,
    get_unique_sorted_values,
    render_theme_css,
)

# 1. Page Configuration
st.set_page_config(
    page_title="Topic Modeling | SteamSense",
    page_icon="📌",
    layout="wide",
)

# 2. Inject CSS (theme-aware; base stylesheet is cached)
render_theme_css(CSS_PATH)

# 3. Load Cached Dataset
df = load_dataset_safe()

# 4. Render Sidebar
render_sidebar(df)

# 5. Header
st.markdown(
    """
    <div style="padding: 4px 0 16px 0;">
        <h1 style="font-size: 1.6rem; font-weight: 700; color: var(--text-primary); margin: 0;">📌 LDA Topic Modeling & Cluster Discovery</h1>
        <p style="font-size: 0.875rem; color: var(--text-secondary); margin-top: 4px;">
            Explore extracted Latent Dirichlet Allocation (LDA) topic categories, sentiment cross-tabulations, and cluster representative reviews.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df is None or df.empty:
    st.warning("⚠️ Dataset not available. Please verify dataset file.")
else:
    total_reviews = len(df)
    num_topics = df["dominant_topic"].nunique() if "dominant_topic" in df.columns else 0
    avg_confidence = float(df["topic_probability"].mean()) if "topic_probability" in df.columns else 0.0

    # Topic KPIs
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Extracted Topics</div>
                <div class="metric-card-value">{format_number(num_topics)}</div>
                <div class="metric-card-status">LDA Clusters</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Analyzed Reviews</div>
                <div class="metric-card-value">{format_number(total_reviews)}</div>
                <div class="metric-card-status">Clustered Records</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Mean Assignment Confidence</div>
                <div class="metric-card-value">{avg_confidence:.1%}</div>
                <div class="metric-card-status">Topic Probability Average</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        topic_counts = df["dominant_topic_label"].value_counts()
        top_topic_name = topic_counts.index[0] if not topic_counts.empty else "N/A"
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Largest Cluster</div>
                <div class="metric-card-value" style="font-size: 1.1rem; line-height: 1.4;">{top_topic_name}</div>
                <div class="metric-card-status">{format_percentage(topic_counts.iloc[0], total_reviews)} of reviews</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    # Charts Grid: Topic Volume Distribution & Topic vs Sentiment Stacked Bar
    r1_col1, r1_col2 = st.columns(2)

    with r1_col1:
        st.plotly_chart(render_topic_distribution_chart(df, top_n=10), use_container_width=True)

    with r1_col2:
        st.plotly_chart(render_topic_sentiment_stacked_bar(df), use_container_width=True)

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)

    # Interactive Topic Deep Dive Inspector
    st.markdown('<div class="filter-toolbar-title">Interactive Topic Deep Dive</div>', unsafe_allow_html=True)

    available_topics = get_unique_sorted_values(df, "dominant_topic_label")
    selected_topic = st.selectbox(
        "Select Topic Cluster to Inspect:",
        options=available_topics,
        index=0,
    )

    if selected_topic:
        topic_df = df[df["dominant_topic_label"] == selected_topic]
        topic_rev_count = len(topic_df)
        topic_avg_score = float(topic_df["compound_score"].mean()) if "compound_score" in topic_df.columns else 0.0
        topic_avg_prob = float(topic_df["topic_probability"].mean()) if "topic_probability" in topic_df.columns else 0.0

        st.markdown(
            f"""
            <div class="status-bar-container" style="margin-top: 8px; margin-bottom: 16px;">
                <div class="status-item">
                    <span class="status-label">Selected Topic</span>
                    <span class="status-value">{selected_topic}</span>
                </div>
                <div class="status-item">
                    <span class="status-label">Review Volume</span>
                    <span class="status-value">{format_number(topic_rev_count)} ({format_percentage(topic_rev_count, total_reviews)})</span>
                </div>
                <div class="status-item">
                    <span class="status-label">Avg Compound Score</span>
                    <span class="status-value">{format_score(topic_avg_score)}</span>
                </div>
                <div class="status-item">
                    <span class="status-label">Avg Topic Probability</span>
                    <span class="status-value">{topic_avg_prob:.1%}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Representative Reviews (Highest Model Confidence)")
        rep_reviews = topic_df.sort_values(by="topic_probability", ascending=False).head(50)
        st.dataframe(
            rep_reviews[["app_name", "topic_probability", "sentiment_label", "compound_score", "review_text"]],
            use_container_width=True,
            height=300,
        )

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)

    # Model Confidence Distribution
    st.plotly_chart(render_topic_confidence_histogram(df), use_container_width=True)
