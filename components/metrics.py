"""KPI metrics component for SteamSense dashboard overview page."""

from typing import Dict, Any
import pandas as pd
import streamlit as st

from utils.helpers import format_number, format_percentage, format_score


def calculate_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate KPI metric statistics directly from DataFrame.

    Args:
        df: Processed reviews DataFrame.

    Returns:
        Dictionary of metric keys and formatted values.
    """
    if df is None or df.empty:
        return {
            "total_reviews": 0,
            "total_games": 0,
            "avg_compound": 0.0,
            "pos_count": 0,
            "pos_pct": "0.0%",
            "neg_count": 0,
            "neg_pct": "0.0%",
            "neu_count": 0,
            "neu_pct": "0.0%",
            "num_topics": 0,
        }

    total_reviews = len(df)
    total_games = df["app_name"].nunique() if "app_name" in df.columns else 0
    avg_compound = float(df["compound_score"].mean()) if "compound_score" in df.columns else 0.0

    sentiment_counts = df["sentiment_label"].value_counts().to_dict() if "sentiment_label" in df.columns else {}
    pos_count = sentiment_counts.get("Positive", 0)
    neg_count = sentiment_counts.get("Negative", 0)
    neu_count = sentiment_counts.get("Neutral", 0)

    num_topics = df["dominant_topic"].nunique() if "dominant_topic" in df.columns else 0

    return {
        "total_reviews": total_reviews,
        "total_games": total_games,
        "avg_compound": avg_compound,
        "pos_count": pos_count,
        "pos_pct": format_percentage(pos_count, total_reviews),
        "neg_count": neg_count,
        "neg_pct": format_percentage(neg_count, total_reviews),
        "neu_count": neu_count,
        "neu_pct": format_percentage(neu_count, total_reviews),
        "num_topics": num_topics,
    }


def render_kpi_cards(df: pd.DataFrame) -> None:
    """Render compact Stripe-style enterprise KPI cards.

    Args:
        df: Processed reviews DataFrame.
    """
    m = calculate_metrics(df)

    # First row: Total Reviews, Total Games, Avg Compound Score, Topics
    r1_col1, r1_col2, r1_col3, r1_col4 = st.columns(4)

    with r1_col1:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Total Reviews</div>
                <div class="metric-card-value">{format_number(m['total_reviews'])}</div>
                <div class="metric-card-status">Processed Ingest Volume</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r1_col2:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Total Games</div>
                <div class="metric-card-value">{format_number(m['total_games'])}</div>
                <div class="metric-card-status">Unique Steam Titles</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r1_col3:
        score_val = m["avg_compound"]
        score_status_class = "status-positive" if score_val > 0.05 else ("status-negative" if score_val < -0.05 else "status-neutral")
        bias_text = "Positive Polarity" if score_val > 0.05 else ("Negative Polarity" if score_val < -0.05 else "Neutral Polarity")
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Avg Compound Score</div>
                <div class="metric-card-value">{format_score(score_val)}</div>
                <div class="metric-card-status {score_status_class}">{bias_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r1_col4:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Extracted Topics</div>
                <div class="metric-card-value">{format_number(m['num_topics'])}</div>
                <div class="metric-card-status">LDA Clusters</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    # Second row: Positive, Negative, Neutral Reviews
    r2_col1, r2_col2, r2_col3 = st.columns(3)

    with r2_col1:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Positive Reviews</div>
                <div class="metric-card-value" style="color: var(--color-positive);">{format_number(m['pos_count'])}</div>
                <div class="metric-card-status status-positive">{m['pos_pct']} of dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r2_col2:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Negative Reviews</div>
                <div class="metric-card-value" style="color: var(--color-negative);">{format_number(m['neg_count'])}</div>
                <div class="metric-card-status status-negative">{m['neg_pct']} of dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r2_col3:
        st.markdown(
            f"""
            <div class="metric-card-box">
                <div class="metric-card-label">Neutral Reviews</div>
                <div class="metric-card-value" style="color: var(--text-muted);">{format_number(m['neu_count'])}</div>
                <div class="metric-card-status status-neutral">{m['neu_pct']} of dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
