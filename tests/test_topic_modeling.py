"""Unit tests for src/topic_modeling.py module."""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Ensure parent directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.topic_modeling import (
    REQUIRED_COLUMNS,
    STEAM_STOPWORDS,
    append_topic_labels,
    assign_topics,
    compute_topic_analytics,
    create_lda_model,
    create_vectorizer,
    extract_representative_reviews,
    extract_top_keywords,
    generate_enhanced_topic_report,
    generate_topic_label,
    generate_topic_visualizations,
    get_combined_stopwords,
    get_topic_label_map,
    load_sentiment_dataset,
    process_topic_modeling_pipeline,
    train_lda,
    vectorize_text,
    verify_required_columns,
)


class TestTopicModeling(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        # Sample DataFrame with all required columns
        self.valid_df = pd.DataFrame({
            "app_id": [101, 102, 103, 104, 105],
            "app_name": ["Game A", "Game B", "Game C", "Game D", "Game E"],
            "review_text": [
                "Great game with awesome gameplay!",
                "Terrible bug crashed my graphics card.",
                "Fun multiplayer action with friends.",
                "Bad optimization and constant lag.",
                "Amazing story and beautiful soundtrack.",
            ],
            "review_score": [1, 0, 1, 0, 1],
            "review_votes": [5, 2, 10, 0, 1],
            "cleaned_review": [
                "great game awesome gameplay",
                "terrible bug crashed graphic card",
                "fun multiplayer action friend",
                "bad optimization constant lag",
                "amazing story beautiful soundtrack",
            ],
            "positive_score": [0.8, 0.0, 0.7, 0.0, 0.9],
            "neutral_score": [0.2, 0.3, 0.3, 0.4, 0.1],
            "negative_score": [0.0, 0.7, 0.0, 0.6, 0.0],
            "compound_score": [0.8, -0.7, 0.6, -0.5, 0.9],
            "sentiment_label": ["Positive", "Negative", "Positive", "Negative", "Positive"],
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_steam_stopwords_content(self):
        """Test that key domain stopwords are present in STEAM_STOPWORDS."""
        required_stopwords = [
            "game", "games", "play", "played", "player", "players",
            "steam", "review", "reviews", "really", "good", "great", "like"
        ]
        for word in required_stopwords:
            self.assertIn(word, STEAM_STOPWORDS)

    def test_get_combined_stopwords(self):
        """Test combining sklearn English stopwords with Steam custom stopwords."""
        combined = get_combined_stopwords()
        self.assertIsInstance(combined, list)
        self.assertIn("game", combined)
        self.assertIn("the", combined)
        self.assertIn("steam", combined)

    def test_verify_required_columns_success(self):
        """Test column verification when all required columns are present."""
        verify_required_columns(self.valid_df)

    def test_verify_required_columns_missing(self):
        """Test column verification raises ValueError when required column is missing."""
        invalid_df = self.valid_df.drop(columns=["compound_score"])
        with self.assertRaises(ValueError) as ctx:
            verify_required_columns(invalid_df)
        self.assertIn("missing required column", str(ctx.exception).lower())

    def test_load_sentiment_dataset_file_not_found(self):
        """Test load_sentiment_dataset raises FileNotFoundError for invalid path."""
        fake_path = os.path.join(self.temp_dir.name, "non_existent.csv")
        with self.assertRaises(FileNotFoundError):
            load_sentiment_dataset(fake_path)

    def test_load_sentiment_dataset_success(self):
        """Test loading a valid CSV dataset."""
        csv_path = os.path.join(self.temp_dir.name, "test_sentiment.csv")
        self.valid_df.to_csv(csv_path, index=False)

        loaded_df = load_sentiment_dataset(csv_path)
        self.assertEqual(len(loaded_df), 5)
        for col in REQUIRED_COLUMNS:
            self.assertIn(col, loaded_df.columns)

    def test_create_vectorizer(self):
        """Test CountVectorizer instantiation with custom parameters."""
        vec = create_vectorizer(
            max_features=500, min_df=1, max_df=1.0, ngram_range=(1, 2)
        )
        self.assertIsInstance(vec, CountVectorizer)
        self.assertEqual(vec.max_features, 500)
        self.assertEqual(vec.min_df, 1)
        self.assertEqual(vec.max_df, 1.0)
        self.assertEqual(vec.ngram_range, (1, 2))

    def test_vectorize_text(self):
        """Test text vectorization output format and handle NaNs."""
        texts = self.valid_df["cleaned_review"].tolist() + [None, np.nan]
        vec, matrix = vectorize_text(texts, max_features=100, min_df=1, max_df=1.0)

        self.assertIsInstance(vec, CountVectorizer)
        self.assertEqual(matrix.shape[0], len(texts))
        self.assertGreater(matrix.shape[1], 0)

    def test_create_lda_model(self):
        """Test LDA model creation."""
        lda = create_lda_model(num_topics=4, random_state=123)
        self.assertIsInstance(lda, LatentDirichletAllocation)
        self.assertEqual(lda.n_components, 4)
        self.assertEqual(lda.random_state, 123)

    def test_train_lda(self):
        """Test LDA training on a document-term matrix."""
        vec, matrix = vectorize_text(
            self.valid_df["cleaned_review"], max_features=50, min_df=1, max_df=1.0
        )
        lda = train_lda(matrix, num_topics=2, random_state=42)

        self.assertTrue(hasattr(lda, "components_"))
        self.assertEqual(lda.components_.shape[0], 2)
        self.assertEqual(lda.components_.shape[1], matrix.shape[1])

    def test_extract_top_keywords(self):
        """Test extraction of top keywords per topic."""
        vec, matrix = vectorize_text(
            self.valid_df["cleaned_review"], max_features=50, min_df=1, max_df=1.0
        )
        lda = train_lda(matrix, num_topics=2, random_state=42)
        feature_names = vec.get_feature_names_out().tolist()

        keywords_dict = extract_top_keywords(lda, feature_names, top_n=3)

        self.assertIsInstance(keywords_dict, dict)
        self.assertEqual(len(keywords_dict), 2)
        self.assertEqual(len(keywords_dict[0]), 3)
        self.assertEqual(len(keywords_dict[1]), 3)

    def test_generate_topic_label(self):
        """Test dynamic human-readable topic label generation."""
        lbl1 = generate_topic_label(["early access", "beta", "update"], 0)
        self.assertEqual(lbl1, "Early Access & Developer Updates")

        lbl2 = generate_topic_label(["fps", "lag", "crash", "performance"], 1)
        self.assertEqual(lbl2, "Performance, Graphics & Technical Stability")

        lbl3 = generate_topic_label(["multiplayer", "co op", "friends"], 2)
        self.assertEqual(lbl3, "Multiplayer, Online & Co-op")

    def test_get_topic_label_map(self):
        """Test generating label map for multiple topics."""
        topic_kws = {
            0: ["early access", "beta"],
            1: ["fps", "lag"],
        }
        label_map = get_topic_label_map(topic_kws)
        self.assertEqual(label_map[0], "Early Access & Developer Updates")
        self.assertEqual(label_map[1], "Performance, Graphics & Technical Stability")

    def test_assign_topics(self):
        """Test appending dominant_topic, topic_probability, and dominant_topic_label columns."""
        vec, matrix = vectorize_text(
            self.valid_df["cleaned_review"], max_features=50, min_df=1, max_df=1.0
        )
        lda = train_lda(matrix, num_topics=3, random_state=42)

        topic_kws = {0: ["gameplay"], 1: ["bug"], 2: ["multiplayer"]}
        enriched_df = assign_topics(self.valid_df, lda, matrix, topic_keywords=topic_kws)

        # Verify existing columns preserved
        for col in self.valid_df.columns:
            self.assertIn(col, enriched_df.columns)

        # Verify new topic columns
        self.assertIn("dominant_topic", enriched_df.columns)
        self.assertIn("topic_probability", enriched_df.columns)
        self.assertIn("dominant_topic_label", enriched_df.columns)

        self.assertEqual(len(enriched_df), len(self.valid_df))
        self.assertTrue(enriched_df["dominant_topic"].isin(range(3)).all())
        self.assertTrue((enriched_df["topic_probability"] >= 0.0).all())

    def test_append_topic_labels(self):
        """Test appending topic labels when dominant_topic column exists."""
        df_copy = self.valid_df.copy()
        df_copy["dominant_topic"] = [0, 1, 0, 1, 0]
        label_map = {0: "Topic A", 1: "Topic B"}

        res_df = append_topic_labels(df_copy, label_map)
        self.assertIn("dominant_topic_label", res_df.columns)
        self.assertEqual(res_df.loc[0, "dominant_topic_label"], "Topic A")
        self.assertEqual(res_df.loc[1, "dominant_topic_label"], "Topic B")

    def test_compute_topic_analytics(self):
        """Test per-topic statistics calculation."""
        df_copy = self.valid_df.copy()
        df_copy["dominant_topic"] = [0, 1, 0, 1, 0]
        df_copy["topic_probability"] = [0.8, 0.9, 0.7, 0.6, 0.95]

        topic_kws = {0: ["awesome"], 1: ["terrible"]}
        topic_labels = {0: "Topic A", 1: "Topic B"}

        stats_df = compute_topic_analytics(df_copy, topic_kws, topic_labels)

        self.assertEqual(len(stats_df), 2)
        self.assertIn("topic_id", stats_df.columns)
        self.assertIn("review_count", stats_df.columns)
        self.assertIn("percentage", stats_df.columns)
        self.assertIn("avg_compound_score", stats_df.columns)
        self.assertIn("avg_topic_probability", stats_df.columns)

        self.assertEqual(stats_df.loc[stats_df["topic_id"] == 0, "review_count"].values[0], 3)
        self.assertEqual(stats_df.loc[stats_df["topic_id"] == 1, "review_count"].values[0], 2)

    def test_extract_representative_reviews(self):
        """Test representative reviews extraction per topic."""
        df_copy = self.valid_df.copy()
        df_copy["dominant_topic"] = [0, 1, 0, 1, 0]
        df_copy["topic_probability"] = [0.8, 0.9, 0.7, 0.6, 0.95]

        reps = extract_representative_reviews(df_copy, n_reviews=2)
        self.assertIn(0, reps)
        self.assertIn(1, reps)
        self.assertEqual(len(reps[0]), 2)
        self.assertEqual(reps[0][0]["topic_probability"], 0.95)  # Highest prob review first

    def test_generate_topic_visualizations(self):
        """Test Plotly HTML dashboards creation."""
        df_copy = self.valid_df.copy()
        df_copy["dominant_topic"] = [0, 1, 0, 1, 0]
        df_copy["topic_probability"] = [0.8, 0.9, 0.7, 0.6, 0.95]
        df_copy["dominant_topic_label"] = ["Label A", "Label B", "Label A", "Label B", "Label A"]

        topic_kws = {0: ["fun", "game"], 1: ["bug", "lag"]}
        topic_labels = {0: "Label A", 1: "Label B"}
        stats_df = compute_topic_analytics(df_copy, topic_kws, topic_labels)

        viz_dir = os.path.join(self.temp_dir.name, "viz_test")
        created_files = generate_topic_visualizations(df_copy, stats_df, topic_kws, output_dir=viz_dir)

        self.assertEqual(len(created_files), 9)
        for filepath in created_files:
            self.assertTrue(os.path.exists(filepath))

    def test_generate_enhanced_topic_report(self):
        """Test generating enhanced markdown summary report."""
        df_copy = self.valid_df.copy()
        df_copy["dominant_topic"] = [0, 1, 0, 1, 0]
        df_copy["topic_probability"] = [0.8, 0.9, 0.7, 0.6, 0.95]
        df_copy["dominant_topic_label"] = ["Label A", "Label B", "Label A", "Label B", "Label A"]

        topic_kws = {0: ["fun", "game"], 1: ["bug", "lag"]}
        topic_labels = {0: "Label A", 1: "Label B"}
        stats_df = compute_topic_analytics(df_copy, topic_kws, topic_labels)
        reps = extract_representative_reviews(df_copy, n_reviews=1)

        report_md = os.path.join(self.temp_dir.name, "report_test.md")
        content = generate_enhanced_topic_report(df_copy, stats_df, topic_kws, reps, output_filepath=report_md)

        self.assertTrue(os.path.exists(report_md))
        self.assertIn("Steam Review Dataset - Enhanced Topic Analytics", content)
        self.assertIn("Topic Statistics Table", content)
        self.assertIn("Representative Original Reviews", content)

    def test_end_to_end_execution(self):
        """Test complete end-to-end topic modeling & analytics pipeline execution with temp files."""
        input_csv = os.path.join(self.temp_dir.name, "input_sentiment.csv")
        output_csv = os.path.join(self.temp_dir.name, "output_topics.csv")
        report_md = os.path.join(self.temp_dir.name, "report.md")
        viz_dir = os.path.join(self.temp_dir.name, "topics_charts")

        self.valid_df.to_csv(input_csv, index=False)

        res_df = process_topic_modeling_pipeline(
            input_filepath=input_csv,
            output_filepath=output_csv,
            report_filepath=report_md,
            visualizations_dir=viz_dir,
            num_topics=3,
            max_features=50,
            min_df=1,
            max_df=1.0,
            random_state=42,
            generate_visualizations=True,
        )

        # Verify output CSV created
        self.assertTrue(os.path.exists(output_csv))
        self.assertTrue(os.path.exists(report_md))
        self.assertTrue(os.path.exists(viz_dir))

        # Check preserved row count & columns
        saved_df = pd.read_csv(output_csv)
        self.assertEqual(len(saved_df), len(self.valid_df))
        self.assertIn("dominant_topic", saved_df.columns)
        self.assertIn("topic_probability", saved_df.columns)
        self.assertIn("dominant_topic_label", saved_df.columns)

        # Verify report contents
        with open(report_md, "r", encoding="utf-8") as f:
            report_content = f.read()

        self.assertIn("Enhanced Topic Analytics", report_content)
        self.assertIn("Total Processed Reviews", report_content)


if __name__ == "__main__":
    unittest.main()
