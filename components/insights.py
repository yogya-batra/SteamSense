"""Key insights card component for SteamSense dashboard."""

from typing import Dict, Any
import pandas as pd
import streamlit as st

from utils.helpers import format_number, format_percentage, format_score


def calculate_key_insights(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract key statistical insights from the DataFrame.

    Args:
        df: Processed reviews DataFrame.

    Returns:
        Dictionary containing key insight metadata.
    """
    if df is None or df.empty:
        return {
            "dominant_sentiment": "N/A",
            "pos_pct": "0.0%",
            "top_topic": "N/A",
            "top_topic_count": 0,
            "top_game": "N/A",
            "top_game_count": 0,
            "avg_compound": 0.0,
        }

    total_reviews = len(df)

    # Dominant Sentiment
    sentiment_counts = df["sentiment_label"].value_counts()
    dominant_sentiment = sentiment_counts.index[0] if not sentiment_counts.empty else "N/A"
    pos_count = sentiment_counts.get("Positive", 0)
    pos_pct = format_percentage(pos_count, total_reviews)

    # Top Topic
    topic_counts = df["dominant_topic_label"].value_counts() if "dominant_topic_label" in df.columns else pd.Series()
    top_topic = topic_counts.index[0] if not topic_counts.empty else "N/A"
    top_topic_count = int(topic_counts.iloc[0]) if not topic_counts.empty else 0

    # Top Game
    game_counts = df["app_name"].value_counts() if "app_name" in df.columns else pd.Series()
    top_game = game_counts.index[0] if not game_counts.empty else "N/A"
    top_game_count = int(game_counts.iloc[0]) if not game_counts.empty else 0

    avg_compound = float(df["compound_score"].mean()) if "compound_score" in df.columns else 0.0

    return {
        "dominant_sentiment": dominant_sentiment,
        "pos_pct": pos_pct,
        "pos_count": pos_count,
        "top_topic": top_topic,
        "top_topic_count": top_topic_count,
        "top_game": top_game,
        "top_game_count": top_game_count,
        "avg_compound": avg_compound,
    }


def render_key_insights(df: pd.DataFrame) -> None:
    """Render clean, enterprise insight cards.

    Args:
        df: Processed reviews DataFrame.
    """
    insights = calculate_key_insights(df)

    st.markdown('<div class="filter-toolbar-title" style="margin-top: 8px; margin-bottom: 12px;">Key Analytical Insights</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-card-header">
                    <div class="insight-card-icon">📊</div>
                    <div class="insight-card-title">Sentiment Distribution</div>
                </div>
                <div class="insight-card-value">Positive Dominance ({insights['pos_pct']})</div>
                <div class="insight-card-desc">
                    {format_number(insights['pos_count'])} out of {format_number(len(df))} total reviews classified as Positive polarity.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-card-header">
                    <div class="insight-card-icon">📌</div>
                    <div class="insight-card-title">Most Discussed Topic</div>
                </div>
                <div class="insight-card-value">{insights['top_topic']}</div>
                <div class="insight-card-desc">
                    Accounts for {format_number(insights['top_topic_count'])} reviews ({format_percentage(insights['top_topic_count'], len(df))}).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-card-header">
                    <div class="insight-card-icon">🎮</div>
                    <div class="insight-card-title">Highest Volume Game</div>
                </div>
                <div class="insight-card-value">{insights['top_game']}</div>
                <div class="insight-card-desc">
                    Leads dataset with {format_number(insights['top_game_count'])} total user reviews.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
