"""Unit tests for src/preprocessing.py text preprocessing module."""

import unittest
import sys
import os

# Ensure src directory is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import (
    strip_whitespace,
    lowercase,
    remove_urls,
    remove_html_tags,
    remove_punctuation,
    remove_extra_spaces,
    tokenize,
    normalize_negations,
    remove_stopwords,
    lemmatize,
    clean_review
)


class TestPreprocessing(unittest.TestCase):

    def test_strip_whitespace(self):
        self.assertEqual(strip_whitespace("  hello world  "), "hello world")
        self.assertEqual(strip_whitespace("\n\ttest\n"), "test")
        self.assertEqual(strip_whitespace(None), "")
        self.assertEqual(strip_whitespace(123), "")

    def test_lowercase(self):
        self.assertEqual(lowercase("Steam Review 2077"), "steam review 2077")
        self.assertEqual(lowercase("NOT BAD"), "not bad")
        self.assertEqual(lowercase(None), "")

    def test_remove_urls(self):
        text = "Check out https://steamcommunity.com/app/123 and www.example.com for info"
        cleaned_text = remove_extra_spaces(remove_urls(text))
        self.assertEqual(cleaned_text, "Check out and for info")

    def test_remove_html_tags(self):
        text = "Great game! <br><b>PROS:</b> Graphics &amp; Gameplay."
        clean = remove_html_tags(text)
        self.assertNotIn("<br>", clean)
        self.assertNotIn("<b>", clean)
        self.assertIn("&", clean)

    def test_remove_punctuation(self):
        # Should remove standard punctuation while preserving internal apostrophes, numbers, emojis
        text = "Don't stop playing Cyberpunk 2077! Rating: 10/10 👍"
        cleaned = remove_punctuation(text)
        self.assertIn("Don't", cleaned)
        self.assertIn("Cyberpunk", cleaned)
        self.assertIn("2077", cleaned)
        self.assertIn("10", cleaned)
        self.assertIn("👍", cleaned)
        self.assertNotIn("!", cleaned)
        self.assertNotIn(":", cleaned)

    def test_remove_extra_spaces(self):
        self.assertEqual(remove_extra_spaces("  too   many   spaces  "), "too many spaces")
        self.assertEqual(remove_extra_spaces(None), "")

    def test_tokenize(self):
        tokens = tokenize("cyberpunk 2077 is awesome")
        self.assertEqual(tokens, ["cyberpunk", "2077", "is", "awesome"])
        self.assertEqual(tokenize(""), [])

    def test_normalize_negations(self):
        tokens = ["do", "n't", "is", "n't", "nt", "game"]
        normalized = normalize_negations(tokens)
        self.assertEqual(normalized, ["do", "not", "is", "not", "not", "game"])
        self.assertEqual(normalize_negations(None), [])
        self.assertEqual(normalize_negations([]), [])

    def test_remove_stopwords_preserves_negations(self):
        tokens = ["this", "game", "is", "not", "bad", "and", "don't", "n't", "refund", "never"]
        filtered = remove_stopwords(tokens)
        self.assertIn("not", filtered)
        self.assertIn("don't", filtered)
        self.assertIn("n't", filtered)
        self.assertIn("never", filtered)
        self.assertNotIn("this", filtered)
        self.assertNotIn("is", filtered)
        self.assertNotIn("and", filtered)

    def test_lemmatize(self):
        tokens = ["played", "games", "running", "better"]
        lemmas = lemmatize(tokens)
        self.assertIn("play", lemmas)
        self.assertIn("game", lemmas)
        self.assertIn("run", lemmas)

    def test_contraction_negation_normalization(self):
        # Verify "don't" becomes "not" (after "do" is removed as stopword) and "isn't" becomes "not"
        self.assertEqual(clean_review("don't"), "not")
        self.assertEqual(clean_review("isn't"), "not")
        self.assertEqual(clean_review("wasn't"), "not")
        self.assertEqual(clean_review("didn't"), "not")
        self.assertEqual(clean_review("doesn't"), "not")

    def test_clean_review_pipeline(self):
        # Verify full pipeline
        raw = "   Played Cyberpunk 2077 for 100 hours! It's NOT bad and don't miss it. 10/10! 👍 <br> https://steam.com   "
        result = clean_review(raw)

        # Check key components
        self.assertIn("cyberpunk", result)
        self.assertIn("2077", result)
        self.assertIn("100", result)
        self.assertIn("hour", result)  # lemmatized from hours
        self.assertIn("not", result)   # negation preserved and normalized
        self.assertIn("bad", result)
        self.assertNotIn("n't", result) # normalized to "not"
        self.assertIn("miss", result)
        self.assertIn("10", result)
        self.assertIn("👍", result)    # emoji preserved
        self.assertNotIn("https", result) # URL removed
        self.assertNotIn("br", result)    # HTML tag removed

    def test_clean_review_invalid_input(self):
        self.assertEqual(clean_review(None), "")
        self.assertEqual(clean_review(12345), "")
        self.assertEqual(clean_review(""), "")
        self.assertEqual(clean_review("   "), "")


if __name__ == "__main__":
    unittest.main()
