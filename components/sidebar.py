"""Minimal enterprise sidebar component for SteamSense dashboard."""

import os
from typing import Dict, Optional
import pandas as pd
import streamlit as st

from utils.constants import (
    APP_AUTHOR,
    APP_TITLE,
    APP_VERSION,
    DATA_PATH,
    GITHUB_REPO,
)
from utils.data_loader import get_quick_stats
from utils.helpers import format_number, get_theme, sync_theme_choice


def render_sidebar(df: Optional[pd.DataFrame] = None) -> None:
    """Render a compact, minimal enterprise sidebar.

    Args:
        df: Processed reviews DataFrame (if loaded).
    """
    with st.sidebar:
        # Title Branding (Wordmark Logo)
        st.markdown(
            f"""
            <div style="padding-bottom: 12px; border-bottom: 1px solid var(--border-color); margin-bottom: 14px;">
                <div class="sidebar-brand">{APP_TITLE}</div>
                <div class="sidebar-sub">Steam Review Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Appearance / theme toggle. `default` is seeded from the durable
        # "app_theme" session_state entry (get_theme()) on every render, and
        # the widget's own key is intentionally different -- see
        # sync_theme_choice()'s docstring for why.
        st.markdown('<div class="sidebar-section-title">Appearance</div>', unsafe_allow_html=True)
        selected_theme = st.segmented_control(
            "Theme",
            options=["Light", "Dark"],
            default=get_theme().capitalize(),
            key="theme_toggle_widget",
            label_visibility="collapsed",
        )
        sync_theme_choice(selected_theme)

        st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

        # Dataset Summary
        st.markdown('<div class="sidebar-section-title">Dataset Summary</div>', unsafe_allow_html=True)
        if df is not None and not df.empty:
            stats: Dict[str, int] = get_quick_stats(df)
            st.markdown(
                f"""
                <div style="font-size: 0.825rem; line-height: 1.6; color: var(--text-secondary);">
                    <div>• <b>Source</b>: <code>{os.path.basename(DATA_PATH)}</code></div>
                    <div>• <b>Records</b>: <code>{format_number(stats['total_reviews'])}</code></div>
                    <div>• <b>Games</b>: <code>{format_number(stats['total_games'])}</code></div>
                    <div>• <b>Topics</b>: <code>{format_number(stats['total_topics'])}</code></div>
                    <div>• <b>Status</b>: <span style="color: var(--color-positive); font-weight: 600;">Active & Cached</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Dataset not loaded")

        st.markdown("<div style='margin-top: 24px; border-top: 1px solid var(--border-color); padding-top: 16px;'></div>", unsafe_allow_html=True)

        # Footer
        st.markdown(
            f"""
            <div style="font-size: 0.775rem; color: var(--text-muted);">
                <div><b>Version</b>: {APP_VERSION}</div>
                <div><b>Author</b>: {APP_AUTHOR}</div>
                <div style="margin-top: 4px;"><a href="{GITHUB_REPO}" target="_blank" style="color: var(--accent-blue); text-decoration: none;">GitHub Repository →</a></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
