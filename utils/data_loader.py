"""Data loading module for SteamSense dashboard with Streamlit caching and error handling."""

import os
from typing import Dict, Optional, Tuple
import pandas as pd
import streamlit as st

from utils.constants import DATA_PATH, REQUIRED_COLUMNS


class DataLoaderError(Exception):
    """Custom exception raised when data loading or validation fails."""
    pass


# Columns present in the processed CSV that no dashboard page reads. Excluding
# them at read time (rather than dropping after) cuts parse time and memory,
# since cleaned_review/review_text otherwise duplicate a large text column.
_UNUSED_COLUMNS = {"review_score", "review_votes", "cleaned_review"}

# Score/probability columns only ever displayed rounded to 1-4 decimal places,
# so float32 loses no visible precision while halving their memory footprint.
_FLOAT32_COLUMNS = [
    "positive_score",
    "neutral_score",
    "negative_score",
    "compound_score",
    "topic_probability",
]


def validate_dataframe(df: pd.DataFrame, required_cols: list[str]) -> Tuple[bool, list[str]]:
    """Check if all required columns are present in the DataFrame.

    Args:
        df: Pandas DataFrame to validate.
        required_cols: List of expected column names.

    Returns:
        Tuple of (is_valid, list_of_missing_columns).
    """
    missing = [col for col in required_cols if col not in df.columns]
    return len(missing) == 0, missing


@st.cache_data(show_spinner="Loading SteamSense dataset...")
def load_processed_data(file_path: str = DATA_PATH) -> pd.DataFrame:
    """Load processed Steam review topics CSV file into a cached DataFrame.

    Args:
        file_path: Relative or absolute path to CSV dataset.

    Returns:
        pd.DataFrame containing the reviews dataset.

    Raises:
        DataLoaderError: If file is missing, empty, corrupted, or missing required columns.
    """
    if not os.path.exists(file_path):
        raise DataLoaderError(
            f"Dataset file not found at path: `{file_path}`. "
            "Please run the topic modeling pipeline first."
        )

    try:
        df = pd.read_csv(
            file_path,
            usecols=lambda col: col not in _UNUSED_COLUMNS,
            memory_map=True,
        )
    except pd.errors.EmptyDataError:
        raise DataLoaderError(f"Dataset file at `{file_path}` is empty.")
    except pd.errors.ParserError as e:
        raise DataLoaderError(f"Dataset file at `{file_path}` is corrupted: {str(e)}")
    except Exception as e:
        raise DataLoaderError(f"Unexpected error loading dataset: {str(e)}")

    if df.empty:
        raise DataLoaderError(f"Loaded DataFrame from `{file_path}` contains 0 rows.")

    is_valid, missing_cols = validate_dataframe(df, REQUIRED_COLUMNS)
    if not is_valid:
        raise DataLoaderError(
            f"Dataset at `{file_path}` is missing required columns: {missing_cols}"
        )

    # Downcast numeric columns in place to shrink memory (values unchanged;
    # string/label columns are left untouched to avoid altering dtype-sensitive
    # behavior like value_counts()).
    for col in _FLOAT32_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("float32")
    if "app_id" in df.columns:
        df["app_id"] = df["app_id"].astype("int32")
    if "dominant_topic" in df.columns:
        df["dominant_topic"] = df["dominant_topic"].astype("int16")

    return df


def load_dataset_safe(file_path: str = DATA_PATH) -> Optional[pd.DataFrame]:
    """Safely load dataset and display Streamlit error alerts if loading fails.

    Args:
        file_path: Path to CSV dataset.

    Returns:
        pd.DataFrame if successful, None if an error occurred.
    """
    try:
        return load_processed_data(file_path)
    except DataLoaderError as err:
        st.error(f"⚠️ **Data Loading Error**: {err}")
        return None
    except Exception as err:
        st.error(f"🚨 **Unexpected System Error**: {err}")
        return None


def get_quick_stats(df: pd.DataFrame) -> Dict[str, int]:
    """Calculate summary counters for quick sidebar display.

    Args:
        df: Processed reviews DataFrame.

    Returns:
        Dictionary containing counts of total reviews, unique games, and unique topics.
    """
    if df is None or df.empty:
        return {"total_reviews": 0, "total_games": 0, "total_topics": 0}

    return {
        "total_reviews": int(len(df)),
        "total_games": int(df["app_name"].nunique()) if "app_name" in df.columns else 0,
        "total_topics": int(df["dominant_topic"].nunique()) if "dominant_topic" in df.columns else 0,
    }
