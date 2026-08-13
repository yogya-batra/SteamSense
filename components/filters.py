"""Horizontal toolbar filter component for SteamSense dashboard."""

from typing import Dict, List, Any
import pandas as pd
import streamlit as st

from utils.helpers import get_unique_sorted_values


def render_horizontal_filter_bar(df: pd.DataFrame) -> Dict[str, Any]:
    """Render a compact horizontal toolbar for filtering dashboard analytics.

    Args:
        df: Input DataFrame containing games, sentiments, and topics.

    Returns:
        Dictionary of selected filter choices.
    """
    filters: Dict[str, Any] = {
        "selected_games": [],
        "selected_sentiments": [],
        "selected_topics": [],
        "search_keyword": "",
        "date_range": None,
    }

    if df is None or df.empty:
        return filters

    st.markdown('<div class="filter-toolbar-card"><div class="filter-toolbar-title">Analytics Filters</div>', unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns([1.2, 1, 1.2, 1.2, 0.8])

    with col1:
        available_games: List[str] = get_unique_sorted_values(df, "app_name")
        selected_games = st.multiselect(
            "Game Filter",
            options=["All Games"] + available_games,
            default=["All Games"],
            label_visibility="collapsed",
            placeholder="Select Game...",
        )
        filters["selected_games"] = selected_games

    with col2:
        available_sentiments: List[str] = get_unique_sorted_values(df, "sentiment_label")
        selected_sentiments = st.multiselect(
            "Sentiment Filter",
            options=["All Sentiments"] + available_sentiments,
            default=["All Sentiments"],
            label_visibility="collapsed",
            placeholder="Select Sentiment...",
        )
        filters["selected_sentiments"] = selected_sentiments

    with col3:
        available_topics: List[str] = get_unique_sorted_values(df, "dominant_topic_label")
        selected_topics = st.multiselect(
            "Topic Filter",
            options=["All Topics"] + available_topics,
            default=["All Topics"],
            label_visibility="collapsed",
            placeholder="Select Topic...",
        )
        filters["selected_topics"] = selected_topics

    with col4:
        search_keyword = st.text_input(
            "Search Text",
            value="",
            placeholder="Search keyword...",
            label_visibility="collapsed",
        )
        filters["search_keyword"] = search_keyword

    with col5:
        st.date_input(
            "Date Range",
            value=(),
            disabled=True,
            label_visibility="collapsed",
        )

    st.markdown('</div>', unsafe_allow_html=True)

    return filters
