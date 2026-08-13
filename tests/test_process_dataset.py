"""Unit tests for src/process_dataset.py module."""

import os
import sys
import tempfile
import unittest
import pandas as pd

# Ensure parent directory is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.process_dataset import (
    verify_required_columns,
    process_dataset,
    generate_markdown_report
)


class TestProcessDataset(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_verify_required_columns_success(self):
        df = pd.DataFrame({"app_id": [1], "review_text": ["Great game!"], "score": [1]})
        # Should not raise any exception
        verify_required_columns(df, ["review_text"])

    def test_verify_required_columns_missing(self):
        df = pd.DataFrame({"app_id": [1], "score": [1]})
        with self.assertRaises(ValueError) as ctx:
            verify_required_columns(df, ["review_text"])
        self.assertIn("missing required column", str(ctx.exception).lower())

    def test_process_dataset_pipeline(self):
        # Create test CSV input dataframe with leading/trailing spaces in column names
        sample_data = {
            " app_id ": [100, 200, 300, 400],
            "review_text ": [
                "Loved this game! Cyberpunk 2077 runs great for 50 hours.",
                "I do NOT recommend this. Buggy and overpriced.",
                None,  # Missing review_text
                "   "   # Empty review_text
            ],
            "review_score": [1, -1, 1, 0]
        }
        input_df = pd.DataFrame(sample_data)
        input_csv_path = os.path.join(self.temp_dir.name, "sample_input.csv")
        output_csv_path = os.path.join(self.temp_dir.name, "sample_output.csv")
        report_path = os.path.join(self.temp_dir.name, "sample_report.md")

        input_df.to_csv(input_csv_path, index=False)

        # Execute pipeline
        processed_df = process_dataset(
            input_filepath=input_csv_path,
            output_filepath=output_csv_path,
            report_filepath=report_path,
            show_progress=False
        )

        # 1. Check column names are stripped
        self.assertIn("app_id", processed_df.columns)
        self.assertIn("review_text", processed_df.columns)
        self.assertIn("cleaned_review", processed_df.columns)
        self.assertIn("review_score", processed_df.columns)

        # 2. Check original review_text is preserved untouched
        self.assertEqual(
            processed_df.loc[0, "review_text"],
            "Loved this game! Cyberpunk 2077 runs great for 50 hours."
        )

        # 3. Check cleaned_review content
        cleaned_first = processed_df.loc[0, "cleaned_review"]
        self.assertIn("love", cleaned_first)
        self.assertIn("cyberpunk", cleaned_first)

        # Check negations preserved
        cleaned_second = processed_df.loc[1, "cleaned_review"]
        self.assertIn("not", cleaned_second)

        # 4. Check missing/empty handling safely
        self.assertEqual(processed_df.loc[2, "cleaned_review"], "")
        self.assertEqual(processed_df.loc[3, "cleaned_review"], "")

        # 5. Check output CSV exists and can be loaded
        self.assertTrue(os.path.exists(output_csv_path))
        loaded_df = pd.read_csv(output_csv_path)
        self.assertEqual(len(loaded_df), 4)

        # 6. Check markdown report generated
        self.assertTrue(os.path.exists(report_path))
        with open(report_path, "r", encoding="utf-8") as f:
            report_content = f.read()
        self.assertIn("Total Processed Reviews", report_content)
        self.assertIn("Empty Cleaned Reviews", report_content)
        self.assertIn("Average Original Review Length", report_content)


if __name__ == "__main__":
    unittest.main()
