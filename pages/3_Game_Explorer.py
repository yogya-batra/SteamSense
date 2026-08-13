"""Game Explorer Page for SteamSense Dashboard.

Interactive single-game deep dive with game-level KPIs, sentiment breakdown, topic distribution, and review inspection.
"""

import streamlit as st

from components.charts import (
    render_sentiment_distribution_chart,
    render_topic_distribution_chart,
)
from components.page_header import render_page_header
from components.sidebar import render_sidebar
from utils.constants import CSS_PATH
from utils.data_loader import load_dataset_safe
from utils.helpers import format_number, format_percentage, format_score, render_theme_css

# 1. Page Configuration
st.set_page_config(
    page_title="Game Explorer | SteamSense",
    layout="wide",
)

# 2. Inject CSS (theme-aware; base stylesheet is cached)
render_theme_css(CSS_PATH)

# 3. Load Cached Dataset
df = load_dataset_safe()

# 4. Render Sidebar
render_sidebar(df)

# 5. Header
render_page_header(
    eyebrow="Game Intelligence",
    title="Game Explorer",
    subtitle="Select a Steam game to analyze its sentiment profile, top user discussion topics, and individual reviews.",
)

if df is None or df.empty:
    st.warning("Dataset not available. Please verify dataset file.")
else:
    # Get games ordered by review volume
    game_volumes = df["app_name"].value_counts()
    available_games = game_volumes.index.tolist()

    selected_game = st.selectbox(
        "Select Game to Analyze:",
        options=available_games,
        index=0,
    )

    if selected_game:
        st.markdown(
            f'<div style="font-size:1.7rem;font-weight:800;letter-spacing:-0.01em;color:var(--text-primary);margin:4px 0 14px 0;">{selected_game}</div>',
            unsafe_allow_html=True,
        )

        game_df = df[df["app_name"] == selected_game]
        g_total = len(game_df)
        g_avg_compound = float(game_df["compound_score"].mean()) if "compound_score" in game_df.columns else 0.0
        
        g_sent_counts = game_df["sentiment_label"].value_counts().to_dict()
        g_pos = g_sent_counts.get("Positive", 0)
        g_neg = g_sent_counts.get("Negative", 0)
        g_neu = g_sent_counts.get("Neutral", 0)

        g_topic_counts = game_df["dominant_topic_label"].value_counts()
        g_primary_topic = g_topic_counts.index[0] if not g_topic_counts.empty else "N/A"

        # Game KPIs
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.markdown(
                f"""
                <div class="metric-card-box">
                    <div class="metric-card-label">Game Reviews</div>
                    <div class="metric-card-value">{format_number(g_total)}</div>
                    <div class="metric-card-status">Sample Volume</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.markdown(
                f"""
                <div class="metric-card-box">
                    <div class="metric-card-label">Avg Compound Score</div>
                    <div class="metric-card-value">{format_score(g_avg_compound)}</div>
                    <div class="metric-card-status">{"Positive" if g_avg_compound > 0.05 else ("Negative" if g_avg_compound < -0.05 else "Neutral")}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col3:
            st.markdown(
                f"""
                <div class="metric-card-box">
                    <div class="metric-card-label">Positive Share</div>
                    <div class="metric-card-value" style="color: var(--color-positive);">{format_percentage(g_pos, g_total)}</div>
                    <div class="metric-card-status status-positive">{format_number(g_pos)} reviews</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col4:
            st.markdown(
                f"""
                <div class="metric-card-box">
                    <div class="metric-card-label">Negative Share</div>
                    <div class="metric-card-value" style="color: var(--color-negative);">{format_percentage(g_neg, g_total)}</div>
                    <div class="metric-card-status status-negative">{format_number(g_neg)} reviews</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col5:
            st.markdown(
                f"""
                <div class="metric-card-box">
                    <div class="metric-card-label">Primary Topic</div>
                    <div class="metric-card-value" style="font-size: 1.0rem; line-height: 1.3;">{g_primary_topic}</div>
                    <div class="metric-card-status">{format_percentage(g_topic_counts.iloc[0], g_total) if not g_topic_counts.empty else '0.0%'} of reviews</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

        # Game Charts: Game Sentiment Donut & Game Topic Bar
        r1_col1, r1_col2 = st.columns(2)

        with r1_col1:
            st.plotly_chart(render_sentiment_distribution_chart(game_df), use_container_width=True)

        with r1_col2:
            st.plotly_chart(render_topic_distribution_chart(game_df, top_n=8), use_container_width=True)

        st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

        # Reserved slot for the future SteamSense AI contextual assistant —
        # scoped to this game's own reviews once built. Not implemented yet.
        st.markdown(
            f"""
            <div class="ai-panel">
                <span class="ai-dot"></span>
                <div>
                    <h5>Ask about {selected_game}</h5>
                    <p>"Why is this game receiving negative reviews?" &middot; "What topics dominate its criticism?" — reserved for the SteamSense AI assistant.</p>
                </div>
                <span class="ai-soon">Coming Soon</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Game Reviews Table Inspector
        st.markdown(f'<div class="filter-toolbar-title">Reviews for {selected_game}</div>', unsafe_allow_html=True)
        
        sent_filter = st.radio(
            "Filter Reviews by Sentiment:",
            options=["All", "Positive", "Negative", "Neutral"],
            horizontal=True,
        )

        filtered_game_df = game_df
        if sent_filter != "All":
            filtered_game_df = filtered_game_df[filtered_game_df["sentiment_label"] == sent_filter]

        st.dataframe(
            filtered_game_df[["sentiment_label", "compound_score", "dominant_topic_label", "topic_probability", "review_text"]],
            use_container_width=True,
            height=350,
        )
