"""Constants used across the SteamSense Streamlit application."""

from typing import Dict, List

# File Paths
DATA_PATH: str = "data/processed/steam_reviews_topics.csv"
FALLBACK_DATA_PATH: str = "data/processed/steam_reviews_sentiment.csv"
CSS_PATH: str = "assets/styles.css"

# Schema Validation Requirements
REQUIRED_COLUMNS: List[str] = [
    "app_id",
    "app_name",
    "review_text",
    "compound_score",
    "sentiment_label",
    "dominant_topic",
    "dominant_topic_label",
]

# SteamSense "Signal Console" Palette — sentiment/topic meaning stays fixed;
# only the surrounding surface treatment changed from light to dark.
SENTIMENT_COLORS: Dict[str, str] = {
    "Positive": "#34D6A6",  # Signal Green
    "Neutral": "#93A0BD",   # Cool Slate
    "Negative": "#FF6B7A",  # Signal Red
}

TOPIC_COLOR_PALETTE: List[str] = [
    "#7C8CFF", "#4FD1C5", "#F2B84B", "#E081C4",
    "#5CA8F2", "#8FD46B", "#D98C5F", "#B49CF0",
]

# CSS custom-property values for the permanent dark "signal console" theme.
# Keys are kebab-case to match the `--var-name` tokens consumed throughout
# assets/styles.css. This is the single source of truth for all CSS variables.
THEMES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg-primary": "#090C11",
        "bg-secondary": "#10141D",
        "bg-card": "#171C28",
        "bg-hover": "#1E2536",
        "border-color": "#262C3B",
        "border-soft": "#1A2030",
        "border-hover": "#7C8CFF",
        "text-primary": "#ECEFF6",
        "text-secondary": "#98A1BA",
        "text-muted": "#6B7590",
        "accent-blue": "#7C8CFF",
        "accent-soft": "rgba(124, 140, 255, 0.14)",
        "color-positive": "#34D6A6",
        "color-positive-soft": "rgba(52, 214, 166, 0.14)",
        "color-negative": "#FF6B7A",
        "color-negative-soft": "rgba(255, 107, 122, 0.14)",
        "color-neutral": "#93A0BD",
        "color-neutral-soft": "rgba(147, 160, 189, 0.14)",
        "color-warning": "#F2B84B",
        "badge-positive-bg": "rgba(52, 214, 166, 0.14)",
        "badge-positive-text": "#34D6A6",
        "radius-main": "10px",
        "shadow-subtle": "0 1px 2px rgba(0, 0, 0, 0.5), 0 6px 16px -6px rgba(0, 0, 0, 0.6)",
        "shadow-hover": "0 1px 2px rgba(0, 0, 0, 0.5), 0 16px 32px -10px rgba(0, 0, 0, 0.7)",
    },
}

# Plotly figures need literal color values (not CSS var() refs), kept separate
# from THEMES so chart code can pull exactly what plotly's API expects.
CHART_THEME_TOKENS: Dict[str, str] = {
    "template": "plotly_dark",
    "paper_bg": "#171C28",
    "plot_bg": "#171C28",
    "grid_color": "#262C3B",
    "text_color": "#98A1BA",
    "title_color": "#ECEFF6",
    "muted_color": "#6B7590",
    "accent": "#7C8CFF",
}

# Application Metadata
APP_TITLE: str = "SteamSense"
APP_SUBTITLE: str = "Steam Review Intelligence"
APP_VERSION: str = "v1.0.0"
APP_AUTHOR: str = "SteamSense AI Team"
GITHUB_REPO: str = "https://github.com/steam-sense/steamsense"
