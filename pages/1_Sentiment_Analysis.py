"""Sentiment Analysis Page for SteamSense Dashboard.

Dedicated VADER Sentiment Polarity Analytics, Score Distributions, Game Rankings, and Extreme Reviews Inspector.
"""

import streamlit as st

from components.charts import (
    render_compound_score_chart,
    render_game_sentiment_rankings,
    render_sentiment_distribution_chart,
)
from components.sidebar import render_sidebar
from utils.constants import CSS_PATH
from utils.data_loader import load_dataset_safe
from utils.helpers import format_number, format_percentage, format_score, render_theme_css

# 1. Page Configuration
st.set_page_config(
    page_title="Sentiment Analysis | SteamSense",
    page_icon="😃",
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
        <h1 style="font-size: 1.6rem; font-weight: 700; color: var(--text-primary); margin: 0;">😃 VADER Sentiment Analysis & Polarity</h1>
        <p style="font-size: 0.875rem; color: var(--text-secondary); margin-top: 4px;">
            Deep dive into review sentiment distributions, compound score distributions, game sentiment rankings, and extreme reviews.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df is None or df.empty:
    st.warning("⚠️ Dataset not available. Please verify dataset file.")
else:
    total_reviews = len(df)
    counts = df["sentiment_label"].value_counts().to_dict()
    pos_count = counts.get("Positive", 0)
    neg_count = counts.get("Negative", 0)
    neu_count = counts.get("Neutral", 0)
    avg_compound = float(df["compound_score"].mean())
    median_compound = float(df["compound_score"].median())

    # Sentiment KPIs
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Analyzed Reviews</div>
                <div class="metric-card-value">{format_number(total_reviews)}</div>
                <div class="metric-card-status">VADER Processed</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Positive Share</div>
                <div class="metric-card-value" style="color: var(--color-positive);">{format_percentage(pos_count, total_reviews)}</div>
                <div class="metric-card-status status-positive">{format_number(pos_count)} reviews</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Negative Share</div>
                <div class="metric-card-value" style="color: var(--color-negative);">{format_percentage(neg_count, total_reviews)}</div>
                <div class="metric-card-status status-negative">{format_number(neg_count)} reviews</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Neutral Share</div>
                <div class="metric-card-value" style="color: var(--text-muted);">{format_percentage(neu_count, total_reviews)}</div>
                <div class="metric-card-status status-neutral">{format_number(neu_count)} reviews</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col5:
        bias_text = "Positive" if avg_compound > 0.05 else ("Negative" if avg_compound < -0.05 else "Neutral")
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Mean Compound Score</div>
                <div class="metric-card-value">{format_score(avg_compound)}</div>
                <div class="metric-card-status">Median: {format_score(median_compound)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    # Charts Grid: Sentiment Donut & Compound Score Histogram
    r1_col1, r1_col2 = st.columns(2)

    with r1_col1:
        st.plotly_chart(render_sentiment_distribution_chart(df), use_container_width=True)

    with r1_col2:
        st.plotly_chart(render_compound_score_chart(df), use_container_width=True)

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)

    # Game Sentiment Rankings
    st.markdown('<div class="filter-toolbar-title">Game Sentiment Rankings</div>', unsafe_allow_html=True)
    r2_col1, r2_col2 = st.columns(2)

    with r2_col1:
        st.plotly_chart(render_game_sentiment_rankings(df, positive=True, top_n=10), use_container_width=True)

    with r2_col2:
        st.plotly_chart(render_game_sentiment_rankings(df, positive=False, top_n=10), use_container_width=True)

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)

    # Extreme Reviews Inspector
    st.markdown('<div class="filter-toolbar-title">Extreme Reviews Inspector</div>', unsafe_allow_html=True)

    tab_pos, tab_neg = st.tabs(["🟢 Most Positive Reviews (Highest Score)", "🔴 Most Negative Reviews (Lowest Score)"])

    with tab_pos:
        pos_extreme = df.sort_values(by="compound_score", ascending=False).head(25)
        st.dataframe(
            pos_extreme[["app_name", "compound_score", "positive_score", "review_text"]],
            use_container_width=True,
            height=300,
        )

    with tab_neg:
        neg_extreme = df.sort_values(by="compound_score", ascending=True).head(25)
        st.dataframe(
            neg_extreme[["app_name", "compound_score", "negative_score", "review_text"]],
            use_container_width=True,
            height=300,
        )
