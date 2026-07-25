"""Constants used across the SteamSense Streamlit application."""

from typing import Dict, List

# File Paths
DATA_PATH: str = "data/processed/steam_reviews_topics.csv"
FALLBACK_DATA_PATH: str = "data/processed/steam_reviews_sentiment.csv"
CSS_PATH: str = "assets/styles.css"
LOGO_PATH: str = "assets/logo.png"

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

# Modern Enterprise Palette
SENTIMENT_COLORS: Dict[str, str] = {
    "Positive": "#22C55E",  # Emerald Green
    "Neutral": "#8A8A8A",   # Cool Neutral Slate
    "Negative": "#EF4444",  # Vivid Red
}

TOPIC_COLOR_PALETTE: List[str] = [
    "#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899",
    "#6366F1", "#14B8A6", "#F97316", "#06B6D4", "#64748B"
]

# CSS custom-property values per theme. Keys are kebab-case to match the
# `--var-name` tokens already consumed throughout assets/styles.css — swapping
# this dict at render time is the entire light/dark switch, no selectors change.
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg-primary": "#F8F7F4",
        "bg-secondary": "#F3F0EA",
        "bg-card": "#FFFFFF",
        "bg-hover": "#EFEBE3",
        "border-color": "#E7E2D9",
        "border-hover": "#3B82F6",
        "text-primary": "#1F2328",
        "text-secondary": "#5B6270",
        "text-muted": "#8A8F99",
        "accent-blue": "#3B82F6",
        "color-positive": "#22C55E",
        "color-negative": "#EF4444",
        "color-warning": "#F59E0B",
        "badge-positive-bg": "#DCFCE7",
        "badge-positive-text": "#166534",
        "radius-main": "10px",
        "shadow-subtle": "0 1px 3px rgba(0, 0, 0, 0.04), 0 1px 2px rgba(0, 0, 0, 0.02)",
        "shadow-hover": "0 6px 16px rgba(31, 35, 40, 0.10)",
    },
    "dark": {
        "bg-primary": "#12141A",
        "bg-secondary": "#181B22",
        "bg-card": "#1D2129",
        "bg-hover": "#252A34",
        "border-color": "#2B303B",
        "border-hover": "#5B9BFF",
        "text-primary": "#EDEEF0",
        "text-secondary": "#A6ACB8",
        "text-muted": "#767C89",
        "accent-blue": "#5B9BFF",
        "color-positive": "#34D399",
        "color-negative": "#F87171",
        "color-warning": "#FBBF24",
        "badge-positive-bg": "#0F2E1D",
        "badge-positive-text": "#4ADE80",
        "radius-main": "10px",
        "shadow-subtle": "0 1px 3px rgba(0, 0, 0, 0.35), 0 1px 2px rgba(0, 0, 0, 0.25)",
        "shadow-hover": "0 8px 20px rgba(0, 0, 0, 0.45)",
    },
}

# Plotly figures need literal color values (not CSS var() refs), kept separate
# from THEMES so chart code can pull exactly what plotly's API expects.
CHART_THEME_TOKENS: Dict[str, Dict[str, str]] = {
    "light": {
        "template": "plotly_white",
        "paper_bg": "#FFFFFF",
        "grid_color": "#E7E2D9",
        "text_color": "#5B6270",
        "title_color": "#1F2328",
        "muted_color": "#8A8F99",
    },
    "dark": {
        "template": "plotly_dark",
        "paper_bg": "#1D2129",
        "grid_color": "#333844",
        "text_color": "#A6ACB8",
        "title_color": "#EDEEF0",
        "muted_color": "#767C89",
    },
}

DEFAULT_THEME: str = "light"

# Application Metadata
APP_TITLE: str = "SteamSense"
APP_SUBTITLE: str = "Steam Review Intelligence Dashboard"
APP_VERSION: str = "v1.0.0"
APP_AUTHOR: str = "SteamSense AI Team"
GITHUB_REPO: str = "https://github.com/steam-sense/steamsense"
