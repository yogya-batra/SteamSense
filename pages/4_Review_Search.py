"""Review Search Page for SteamSense Dashboard.

Full-text review search engine, multi-criteria filtering, compound score range slider, result sorting, pagination, and CSV export.
"""

import math
import pandas as pd
import streamlit as st

from components.sidebar import render_sidebar
from utils.constants import CSS_PATH
from utils.data_loader import load_dataset_safe
from utils.helpers import format_number, get_unique_sorted_values, render_theme_css

# 1. Page Configuration
st.set_page_config(
    page_title="Review Search | SteamSense",
    page_icon="🔎",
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
        <h1 style="font-size: 1.6rem; font-weight: 700; color: var(--text-primary); margin: 0;">🔎 Full-Text Review Search Engine</h1>
        <p style="font-size: 0.875rem; color: var(--text-secondary); margin-top: 4px;">
            Search raw review texts, filter by sentiment, topic, and compound score range, sort results, and export CSV reports.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df is None or df.empty:
    st.warning("⚠️ Dataset not available. Please verify dataset file.")
else:
    # Search Toolbar Controls Container
    st.markdown('<div class="filter-toolbar-card">', unsafe_allow_html=True)

    # 1. Full-Text Search Input Bar
    search_query = st.text_input(
        "🔍 Full-Text Keyword Search",
        value="",
        placeholder="Type keyword or phrase to search raw review_text (e.g. graphics, lag, refund)...",
    )

    r1_col1, r1_col2, r1_col3, r1_col4 = st.columns(4)

    with r1_col1:
        available_games = get_unique_sorted_values(df, "app_name")
        selected_game = st.selectbox(
            "Game Filter",
            options=["All Games"] + available_games,
            index=0,
        )

    with r1_col2:
        available_sentiments = get_unique_sorted_values(df, "sentiment_label")
        selected_sentiments = st.multiselect(
            "Sentiment Filter",
            options=available_sentiments,
            default=available_sentiments,
        )

    with r1_col3:
        available_topics = get_unique_sorted_values(df, "dominant_topic_label")
        selected_topics = st.multiselect(
            "Topic Filter",
            options=available_topics,
            default=available_topics,
        )

    with r1_col4:
        score_range = st.slider(
            "Compound Score Range",
            min_value=-1.0,
            max_value=1.0,
            value=(-1.0, 1.0),
            step=0.05,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # Filtering Logic — combine the cheap filters into a single boolean mask
    # (one pass instead of copying the DataFrame at every step), then run the
    # expensive review_text substring search last, on the already-reduced rows.
    mask = pd.Series(True, index=df.index)

    # Game filter
    if selected_game != "All Games":
        mask &= df["app_name"] == selected_game

    # Sentiment filter
    if selected_sentiments:
        mask &= df["sentiment_label"].isin(selected_sentiments)

    # Topic filter
    if selected_topics:
        mask &= df["dominant_topic_label"].isin(selected_topics)

    # Score range filter
    min_s, max_s = score_range
    mask &= (df["compound_score"] >= min_s) & (df["compound_score"] <= max_s)

    filtered_df = df[mask]

    # Keyword filter
    if search_query and search_query.strip():
        kw = search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df["review_text"].astype(str).str.lower().str.contains(kw, regex=False, na=False)
        ]

    # Sort & Control Toolbar
    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.5, 1, 1])

    with ctrl_col1:
        sort_option = st.selectbox(
            "Sort Results By:",
            options=[
                "Compound Score (High to Low)",
                "Compound Score (Low to High)",
                "Topic Confidence (High to Low)",
                "Game Title (A-Z)",
            ],
            index=0,
        )

    # Apply Sorting
    if sort_option == "Compound Score (High to Low)":
        filtered_df = filtered_df.sort_values(by="compound_score", ascending=False)
    elif sort_option == "Compound Score (Low to High)":
        filtered_df = filtered_df.sort_values(by="compound_score", ascending=True)
    elif sort_option == "Topic Confidence (High to Low)":
        filtered_df = filtered_df.sort_values(by="topic_probability", ascending=False)
    elif sort_option == "Game Title (A-Z)":
        filtered_df = filtered_df.sort_values(by="app_name", ascending=True)

    with ctrl_col2:
        rows_per_page = st.selectbox(
            "Rows Per Page:",
            options=[20, 50, 100],
            index=1,
        )

    # CSV Exporter Button
    with ctrl_col3:
        st.markdown("<div style='margin-top: 26px;'></div>", unsafe_allow_html=True)
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Results CSV",
            data=csv_data,
            file_name="steamsense_search_export.csv",
            mime="text/csv",
            use_container_width=True,
        )

    total_results = len(filtered_df)
    st.info(f"📊 Found **{format_number(total_results)}** matching reviews out of {format_number(len(df))} total records.")

    if total_results > 0:
        total_pages = math.ceil(total_results / rows_per_page)
        
        # Pagination Controls
        if total_pages > 1:
            page_num = st.number_input(
                f"Page (1 to {total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
            )
        else:
            page_num = 1

        start_idx = (page_num - 1) * rows_per_page
        end_idx = start_idx + rows_per_page
        page_df = filtered_df.iloc[start_idx:end_idx]

        st.markdown(f"##### Displaying Page {page_num} of {total_pages} (Rows {start_idx + 1} - {min(end_idx, total_results)})")
        st.dataframe(
            page_df[
                [
                    "app_id",
                    "app_name",
                    "sentiment_label",
                    "compound_score",
                    "dominant_topic_label",
                    "topic_probability",
                    "review_text",
                ]
            ],
            use_container_width=True,
            height=450,
        )
