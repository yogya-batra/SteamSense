"""Unit tests for src/sentiment.py module."""

import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

# Ensure parent directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sentiment import (
    verify_required_columns,
    get_sentiment_label,
    compute_single_review_sentiment,
    compute_sentiment_dataset,
    generate_sentiment_report,
    generate_sentiment_visualizations,
    process_sentiment_pipeline
)


class TestSentiment(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_verify_required_columns_success(self):
        df = pd.DataFrame({
            "review_text": ["Great game!"],
            "cleaned_review": ["great game"],
            "app_name": ["Test Game"]
        })
        # Should not raise any exception
        verify_required_columns(df)

    def test_verify_required_columns_missing(self):
        df = pd.DataFrame({
            "review_text": ["Great game!"],
            "cleaned_review": ["great game"]
            # Missing app_name
        })
        with self.assertRaises(ValueError) as ctx:
            verify_required_columns(df)
        self.assertIn("missing required column", str(ctx.exception).lower())

    def test_get_sentiment_label(self):
        # Test boundary and standard values
        self.assertEqual(get_sentiment_label(0.05), "Positive")
        self.assertEqual(get_sentiment_label(0.50), "Positive")
        self.assertEqual(get_sentiment_label(1.00), "Positive")

        self.assertEqual(get_sentiment_label(-0.05), "Negative")
        self.assertEqual(get_sentiment_label(-0.50), "Negative")
        self.assertEqual(get_sentiment_label(-1.00), "Negative")

        self.assertEqual(get_sentiment_label(0.049), "Neutral")
        self.assertEqual(get_sentiment_label(-0.049), "Neutral")
        self.assertEqual(get_sentiment_label(0.00), "Neutral")

    def test_empty_review_handling(self):
        # Empty string, None, and whitespace-only should return default zeros and "Neutral"
        empty_res = compute_single_review_sentiment("")
        self.assertEqual(empty_res["positive_score"], 0.0)
        self.assertEqual(empty_res["neutral_score"], 0.0)
        self.assertEqual(empty_res["negative_score"], 0.0)
        self.assertEqual(empty_res["compound_score"], 0.0)
        self.assertEqual(empty_res["sentiment_label"], "Neutral")

        none_res = compute_single_review_sentiment(None)
        self.assertEqual(none_res["compound_score"], 0.0)
        self.assertEqual(none_res["sentiment_label"], "Neutral")

        ws_res = compute_single_review_sentiment("   \t\n   ")
        self.assertEqual(ws_res["compound_score"], 0.0)
        self.assertEqual(ws_res["sentiment_label"], "Neutral")

    def test_missing_review_handling(self):
        df = pd.DataFrame({
            "review_text": ["Good", None, "Bad"],
            "cleaned_review": ["good", np.nan, "bad"],
            "app_name": ["Game 1", "Game 2", "Game 3"]
        })
        res_df = compute_sentiment_dataset(df, show_progress=False)
        self.assertEqual(res_df.loc[1, "compound_score"], 0.0)
        self.assertEqual(res_df.loc[1, "sentiment_label"], "Neutral")

    def test_score_generation(self):
        pos_res = compute_single_review_sentiment("great amazing wonderful excelent")
        self.assertGreater(pos_res["compound_score"], 0.5)
        self.assertGreater(pos_res["positive_score"], 0.0)
        self.assertEqual(pos_res["sentiment_label"], "Positive")

        neg_res = compute_single_review_sentiment("terrible awful worst horrible trash")
        self.assertLess(neg_res["compound_score"], -0.5)
        self.assertGreater(neg_res["negative_score"], 0.0)
        self.assertEqual(neg_res["sentiment_label"], "Negative")

    def test_output_column_creation(self):
        df = pd.DataFrame({
            "app_id": [100, 200],
            "app_name": ["Portal", "Dota"],
            "review_text": ["Fun game!", "Worst server."],
            "cleaned_review": ["fun game", "worst server"],
            "review_score": [1, -1]
        })

        res_df = compute_sentiment_dataset(df, show_progress=False)

        # Verify original columns preserved
        for col in ["app_id", "app_name", "review_text", "cleaned_review", "review_score"]:
            self.assertIn(col, res_df.columns)

        # Verify new sentiment columns appended
        for col in ["positive_score", "neutral_score", "negative_score", "compound_score", "sentiment_label"]:
            self.assertIn(col, res_df.columns)

        self.assertEqual(len(res_df), 2)

    def test_pipeline_end_to_end(self):
        input_csv = os.path.join(self.temp_dir.name, "test_cleaned.csv")
        output_csv = os.path.join(self.temp_dir.name, "test_sentiment.csv")
        report_md = os.path.join(self.temp_dir.name, "test_report.md")
        charts_dir = os.path.join(self.temp_dir.name, "charts")

        sample_data = {
            "app_id": [10, 20, 30],
            "app_name": ["Game A", "Game A", "Game B"],
            "review_text": ["Awesome game!", "Terrible crash.", "Okay game."],
            "cleaned_review": ["awesome game", "terrible crash", "okay game"]
        }
        pd.DataFrame(sample_data).to_csv(input_csv, index=False)

        res_df = process_sentiment_pipeline(
            input_filepath=input_csv,
            output_filepath=output_csv,
            report_filepath=report_md,
            visualizations_dir=charts_dir,
            show_progress=False
        )

        self.assertTrue(os.path.exists(output_csv))
        self.assertTrue(os.path.exists(report_md))
        self.assertTrue(os.path.exists(charts_dir))

        loaded_df = pd.read_csv(output_csv)
        self.assertEqual(len(loaded_df), 3)
        self.assertIn("compound_score", loaded_df.columns)
        self.assertIn("sentiment_label", loaded_df.columns)


if __name__ == "__main__":
    unittest.main()
