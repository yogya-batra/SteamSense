"""Unit tests for SteamSense Streamlit dashboard utilities and data helpers."""

import os
import pandas as pd
import pytest

from utils.constants import REQUIRED_COLUMNS
from utils.data_loader import DataLoaderError, get_quick_stats, validate_dataframe
from utils.helpers import (
    apply_filters,
    format_number,
    format_percentage,
    format_score,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Fixture providing a sample DataFrame matching steam_reviews_topics schema."""
    return pd.DataFrame(
        {
            "app_id": [101, 101, 102, 103],
            "app_name": ["Game Alpha", "Game Alpha", "Game Beta", "Game Gamma"],
            "review_text": [
                "Awesome graphics and gameplay!",
                "Terrible performance and lag.",
                "Okay game, nothing special.",
                "Loved the graphics and sound.",
            ],
            "compound_score": [0.85, -0.65, 0.00, 0.72],
            "sentiment_label": ["Positive", "Negative", "Neutral", "Positive"],
            "dominant_topic": [1, 2, 0, 1],
            "dominant_topic_label": [
                "Graphics & Visuals",
                "Performance & Bugs",
                "General Gameplay",
                "Graphics & Visuals",
            ],
        }
    )


def test_validate_dataframe_valid(sample_df: pd.DataFrame):
    """Test dataframe validation with all required columns present."""
    is_valid, missing = validate_dataframe(sample_df, REQUIRED_COLUMNS)
    assert is_valid is True
    assert missing == []


def test_validate_dataframe_missing(sample_df: pd.DataFrame):
    """Test dataframe validation when columns are missing."""
    incomplete_df = sample_df.drop(columns=["compound_score"])
    is_valid, missing = validate_dataframe(incomplete_df, REQUIRED_COLUMNS)
    assert is_valid is False
    assert "compound_score" in missing


def test_get_quick_stats(sample_df: pd.DataFrame):
    """Test quick stats calculation."""
    stats = get_quick_stats(sample_df)
    assert stats["total_reviews"] == 4
    assert stats["total_games"] == 3
    assert stats["total_topics"] == 3


def test_get_quick_stats_empty():
    """Test quick stats on empty or None DataFrame."""
    stats = get_quick_stats(None)
    assert stats["total_reviews"] == 0
    assert stats["total_games"] == 0
    assert stats["total_topics"] == 0


def test_format_helpers():
    """Test string formatting helper functions."""
    assert format_number(1234567) == "1,234,567"
    assert format_percentage(50, 200) == "25.0%"
    assert format_percentage(0, 0) == "0.0%"
    assert format_score(0.4567) == "+0.457"
    assert format_score(-0.123) == "-0.123"


def test_apply_filters_by_game(sample_df: pd.DataFrame):
    """Test filtering dataset by game title."""
    filtered = apply_filters(sample_df, selected_games=["Game Alpha"])
    assert len(filtered) == 2
    assert set(filtered["app_name"]) == {"Game Alpha"}


def test_apply_filters_by_sentiment(sample_df: pd.DataFrame):
    """Test filtering dataset by sentiment label."""
    filtered = apply_filters(sample_df, selected_sentiments=["Positive"])
    assert len(filtered) == 2
    assert set(filtered["sentiment_label"]) == {"Positive"}


def test_apply_filters_by_topic(sample_df: pd.DataFrame):
    """Test filtering dataset by topic label."""
    filtered = apply_filters(sample_df, selected_topics=["Performance & Bugs"])
    assert len(filtered) == 1
    assert filtered.iloc[0]["app_name"] == "Game Alpha"


def test_apply_filters_by_keyword(sample_df: pd.DataFrame):
    """Test filtering dataset by keyword search."""
    filtered = apply_filters(sample_df, search_keyword="graphics")
    assert len(filtered) == 2
    assert "Awesome graphics" in filtered.iloc[0]["review_text"]


def test_real_dataset_metrics():
    """Verify that actual processed dataset matches expected dataset metrics."""
    from utils.constants import DATA_PATH
    from utils.data_loader import load_processed_data

    if os.path.exists(DATA_PATH):
        df = load_processed_data(DATA_PATH)
        assert len(df) == 50000
        assert df["app_name"].nunique() == 4329
        assert df["dominant_topic"].nunique() == 8

