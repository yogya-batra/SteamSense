"""Helper functions for formatting and data processing in Streamlit frontend."""

import os
from typing import List, Optional
import pandas as pd
import streamlit as st

from utils.constants import DEFAULT_THEME, THEMES


def format_number(val: int) -> str:
    """Format integer with comma separators for clean UI display.

    Args:
        val: Integer value.

    Returns:
        Formatted string (e.g. 50,002).
    """
    return f"{val:,}"


def format_percentage(count: int, total: int) -> str:
    """Format ratio as percentage string.

    Args:
        count: Numerator count.
        total: Denominator total.

    Returns:
        Formatted percentage string (e.g. 42.5%).
    """
    if total <= 0:
        return "0.0%"
    pct = (count / total) * 100.0
    return f"{pct:.1f}%"


def format_score(score: float) -> str:
    """Format compound score with + / - sign and 3 decimal places.

    Args:
        score: Floating point compound score between -1.0 and 1.0.

    Returns:
        Formatted string (e.g. +0.412 or -0.215).
    """
    return f"{score:+.3f}"


def apply_filters(
    df: pd.DataFrame,
    selected_games: Optional[List[str]] = None,
    selected_sentiments: Optional[List[str]] = None,
    selected_topics: Optional[List[str]] = None,
    search_keyword: Optional[str] = None,
) -> pd.DataFrame:
    """Filter dataset based on selected sidebar criteria.

    Args:
        df: Input pandas DataFrame.
        selected_games: List of game titles to filter by.
        selected_sentiments: List of sentiment labels to filter by.
        selected_topics: List of topic labels to filter by.
        search_keyword: Substring query to search within review_text.

    Returns:
        Filtered DataFrame.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    # Combine the cheap categorical filters into a single boolean mask so we do
    # one pass over the DataFrame instead of copying it at every step.
    mask = pd.Series(True, index=df.index)

    # Filter by Game
    if selected_games and "All Games" not in selected_games:
        mask &= df["app_name"].isin(selected_games)

    # Filter by Sentiment
    if selected_sentiments and "All Sentiments" not in selected_sentiments:
        mask &= df["sentiment_label"].isin(selected_sentiments)

    # Filter by Topic
    if selected_topics and "All Topics" not in selected_topics:
        mask &= df["dominant_topic_label"].isin(selected_topics)

    filtered_df = df[mask] if not mask.all() else df

    # Filter by Keyword (applied last, on the already-reduced row set, since a
    # substring scan over review_text is the most expensive filter to run).
    if search_keyword and search_keyword.strip():
        kw = search_keyword.strip().lower()
        filtered_df = filtered_df[
            filtered_df["review_text"].astype(str).str.lower().str.contains(kw, regex=False, na=False)
        ]

    return filtered_df


@st.cache_data(show_spinner=False)
def get_unique_sorted_values(df: pd.DataFrame, column: str) -> List[str]:
    """Return sorted unique non-null values for a column, cached per dataset.

    Used to populate filter dropdown options without re-sorting the full
    column on every Streamlit rerun (e.g. every keystroke in a search box).

    Args:
        df: Input DataFrame.
        column: Column name to extract unique values from.

    Returns:
        Sorted list of unique non-null values, or [] if unavailable.
    """
    if df is None or df.empty or column not in df.columns:
        return []
    return sorted(df[column].dropna().unique().tolist())


@st.cache_data(show_spinner=False)
def load_css(css_path: str) -> Optional[str]:
    """Read and cache a CSS file's contents for repeated style injection.

    Args:
        css_path: Path to the CSS file.

    Returns:
        File contents as a string, or None if the file does not exist.
    """
    if not os.path.exists(css_path):
        return None
    with open(css_path, "r", encoding="utf-8") as f:
        return f.read()


def get_theme() -> str:
    """Return the active theme name ('light' or 'dark') for this render.

    Reads two session_state entries, in order:

    1. The toggle widget's own key ("theme_toggle_widget"). Streamlit updates
       a widget's session_state entry the instant the user interacts with it
       -- before the script even starts re-running -- so this reflects a
       just-clicked change immediately, even though render_theme_css() runs
       earlier in the script than the widget itself.
    2. The durable "app_theme" entry as a fallback, for the first render of a
       freshly-navigated-to page: this app's page navigation resets a
       *widget-keyed* session_state entry to its `default` (confirmed
       empirically -- plain entries persist fine, widget-bound ones don't),
       so the widget's own key is briefly unset right after a page switch.

    Returns:
        "light" or "dark".
    """
    choice = st.session_state.get("theme_toggle_widget") or st.session_state.get(
        "app_theme", DEFAULT_THEME.capitalize()
    )
    theme = str(choice).lower()
    return theme if theme in THEMES else DEFAULT_THEME


def sync_theme_choice(selected: Optional[str]) -> None:
    """Persist the sidebar theme toggle's value into the durable theme key.

    Call this right after rendering the toggle widget on every page. Safe to
    call unconditionally -- when the user hasn't touched the toggle this run,
    `selected` just echoes the current value back.

    Args:
        selected: The toggle widget's current return value.
    """
    if selected:
        st.session_state["app_theme"] = selected


def render_theme_css(css_path: str) -> None:
    """Inject the active theme's CSS variables plus the base stylesheet.

    The base stylesheet (assets/styles.css) only ever reads `var(--token)`
    values, so swapping which variable block renders is the entire
    light/dark switch -- no selector-level duplication needed.

    Args:
        css_path: Path to the base CSS file.
    """
    theme = get_theme()
    tokens = THEMES[theme]
    var_lines = "\n".join(f"    --{name}: {value};" for name, value in tokens.items())
    overrides = f":root {{\n{var_lines}\n}}\n"

    # The override block must come AFTER the base stylesheet: styles.css
    # declares its own static `:root {}` defaults, and for equal-specificity
    # selectors CSS lets the later declaration win -- so ours has to be last.
    base_css = load_css(css_path) or ""
    st.markdown(f"<style>{base_css}\n{overrides}</style>", unsafe_allow_html=True)
