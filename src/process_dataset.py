"""Dataset Processing Pipeline Module.

This module provides a reusable processing pipeline that loads the raw/sampled
Steam review dataset, applies the text preprocessing pipeline (`clean_review`)
to every review, preserves original columns, and saves the cleaned dataset along with
a detailed markdown report.
"""

import os
import sys
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

# Ensure parent directory is in sys.path for flexible script/module execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from src.preprocessing import _ensure_nltk_resources, clean_review
except ImportError:
    from preprocessing import _ensure_nltk_resources, clean_review  # type: ignore


REQUIRED_COLUMNS: List[str] = ["review_text"]


def verify_required_columns(df: pd.DataFrame, required_cols: Optional[List[str]] = None) -> None:
    """Verify that all required columns are present in the DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame to validate.
        required_cols (Optional[List[str]]): List of column names that must exist.
            Defaults to REQUIRED_COLUMNS.

    Raises:
        ValueError: If any required column is missing from the DataFrame.
    """
    if required_cols is None:
        required_cols = REQUIRED_COLUMNS

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required column(s): {missing_cols}. "
            f"Available columns are: {list(df.columns)}"
        )


def generate_markdown_report(
    df: pd.DataFrame,
    report_filepath: str,
    num_sample_examples: int = 8
) -> None:
    """Generate a detailed preprocessing Markdown report.

    Args:
        df (pd.DataFrame): Processed DataFrame containing 'review_text' and 'cleaned_review'.
        report_filepath (str): Output path for the Markdown report.
        num_sample_examples (int): Number of before/after review examples to include.
    """
    total_reviews = len(df)
    
    # Calculate empty cleaned reviews
    empty_cleaned_mask = (df["cleaned_review"] == "") | (df["cleaned_review"].isna())
    num_empty_cleaned = int(empty_cleaned_mask.sum())
    pct_empty_cleaned = (num_empty_cleaned / total_reviews * 100) if total_reviews > 0 else 0.0

    # Calculate review lengths (characters and words)
    orig_text_series = df["review_text"].fillna("").astype(str)
    cleaned_text_series = df["cleaned_review"].fillna("").astype(str)

    avg_orig_char_len = orig_text_series.str.len().mean()
    avg_clean_char_len = cleaned_text_series.str.len().mean()

    avg_orig_word_len = orig_text_series.apply(lambda text: len(text.split())).mean()
    avg_clean_word_len = cleaned_text_series.apply(lambda text: len(text.split())).mean()

    # Select representative before/after examples
    # Filter for non-empty interesting examples if possible
    valid_examples_df = df[df["review_text"].notna() & (df["review_text"].str.strip() != "")].copy()
    
    if len(valid_examples_df) >= num_sample_examples:
        sample_df = valid_examples_df.sample(n=num_sample_examples, random_state=42)
    else:
        sample_df = df.head(num_sample_examples)

    report_lines = [
        "# Steam Review Dataset Preprocessing Report",
        "",
        "## Executive Summary",
        "",
        f"- **Total Processed Reviews**: {total_reviews:,}",
        f"- **Empty Cleaned Reviews**: {num_empty_cleaned:,} ({pct_empty_cleaned:.2f}%)",
        f"- **Average Original Review Length**: {avg_orig_char_len:.2f} characters ({avg_orig_word_len:.2f} words)",
        f"- **Average Cleaned Review Length**: {avg_clean_char_len:.2f} characters ({avg_clean_word_len:.2f} words)",
        "",
        "## Preprocessing Pipeline Details",
        "",
        "The text preprocessing pipeline performs the following transformation steps:",
        "1. Whitespace stripping & input validation",
        "2. URL removal (HTTP/HTTPS/WWW/FTP)",
        "3. HTML entity unescaping & HTML tag removal",
        "4. Lowercase normalization",
        "5. Punctuation removal (preserving internal apostrophes in contractions, numbers, emojis)",
        "6. Whitespace normalization",
        "7. NLTK tokenization (`word_tokenize`)",
        "8. Stopword removal (strictly retaining sentiment-critical negation terms: *not, no, never, don't, etc.*)",
        "9. WordNet lemmatization (verbs fallback to nouns)",
        "",
        "## Representative Before & After Examples",
        ""
    ]

    for idx, (_, row) in enumerate(sample_df.iterrows(), 1):
        orig = str(row.get("review_text", ""))
        cleaned = str(row.get("cleaned_review", ""))
        score = row.get("review_score", "N/A")
        app_name = row.get("app_name", "N/A")

        # Clean newlines for clean display in markdown table/codeblocks
        orig_disp = orig.replace("\n", " ")
        cleaned_disp = cleaned.replace("\n", " ")

        report_lines.extend([
            f"### Example {idx} (Game: {app_name} | Score: {score})",
            "",
            "**Before Preprocessing:**",
            "```text",
            orig_disp,
            "```",
            "",
            "**After Preprocessing:**",
            "```text",
            cleaned_disp if cleaned_disp else "*[EMPTY STRING]*",
            "```",
            ""
        ])

    # Ensure parent directory exists
    os.makedirs(os.path.dirname(os.path.abspath(report_filepath)), exist_ok=True)

    with open(report_filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"[+] Saved preprocessing report to: {report_filepath}")


def process_dataset(
    input_filepath: str = "data/processed/steam_reviews_sample.csv",
    output_filepath: str = "data/processed/steam_reviews_cleaned.csv",
    report_filepath: str = "docs/preprocessing_report.md",
    show_progress: bool = True
) -> pd.DataFrame:
    """Execute the full dataset processing pipeline.

    Args:
        input_filepath (str): Path to input CSV dataset.
        output_filepath (str): Path to save processed CSV dataset.
        report_filepath (str): Path to save Markdown summary report.
        show_progress (bool): Whether to display progress bar during processing.

    Returns:
        pd.DataFrame: Processed DataFrame containing original columns and 'cleaned_review'.
    """
    print(f"[*] Starting dataset processing pipeline...")
    print(f"    - Input dataset : {input_filepath}")
    print(f"    - Output dataset: {output_filepath}")

    if not os.path.exists(input_filepath):
        raise FileNotFoundError(f"Input dataset file not found at: {input_filepath}")

    # 1. Load dataset
    print("[*] Loading input CSV dataset...")
    df = pd.read_csv(input_filepath)
    print(f"    - Loaded {len(df):,} rows and {len(df.columns)} columns.")

    # 2. Strip whitespace from column names
    print("[*] Stripping whitespace from column names...")
    df.columns = df.columns.str.strip()

    # 3. Verify required columns exist
    print("[*] Verifying required dataset columns...")
    verify_required_columns(df, REQUIRED_COLUMNS)

    # Pre-ensure NLTK resources once to optimize runtime
    _ensure_nltk_resources()

    # 4 & 5 & 8 & 9. Apply clean_review() safely to review_text with progress display
    print("[*] Preprocessing review texts...")
    if show_progress:
        tqdm.pandas(desc="Cleaning reviews")
        df["cleaned_review"] = df["review_text"].progress_apply(clean_review)
    else:
        df["cleaned_review"] = df["review_text"].apply(clean_review)

    # Ensure output directory exists
    output_dir = os.path.dirname(os.path.abspath(output_filepath))
    os.makedirs(output_dir, exist_ok=True)

    # 10. Save processed dataset
    print(f"[*] Saving processed dataset to {output_filepath}...")
    df.to_csv(output_filepath, index=False, encoding="utf-8")
    print(f"[+] Dataset processing complete. Saved {len(df):,} rows.")

    # Generate Markdown report
    print(f"[*] Generating summary report at {report_filepath}...")
    generate_markdown_report(df, report_filepath)

    return df


if __name__ == "__main__":
    # Ensure UTF-8 stdout encoding on Windows console
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    process_dataset()
