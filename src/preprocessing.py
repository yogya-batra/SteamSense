"""Steam Review Text Preprocessing Module.

This module provides reusable text cleaning utilities and a complete pipeline
to prepare Steam review text for downstream Natural Language Processing (NLP) tasks
and Sentiment Analysis while preserving sentiment-critical elements (negations, numbers,
emojis, and game names).
"""

import html
import re
import string
import sys
import unicodedata
from typing import List, Optional, Set, Union

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Set of negation words to explicitly preserve during stopword removal
NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "nor", "neither", "none", "nobody", "nothing",
    "nowhere", "don't", "dont", "isn't", "isnt", "wasn't", "wasnt",
    "aren't", "arent", "couldn't", "couldnt", "didn't", "didnt",
    "doesn't", "doesnt", "hadn't", "hadnt", "hasn't", "hasnt",
    "haven't", "havent", "wouldn't", "wouldnt", "shouldn't", "shouldnt",
    "mustn't", "mustnt", "mightn't", "mightnt", "cannot", "can't", "cant",
    "n't", "don", "isn", "wasn", "aren", "couldn", "didn", "doesn",
    "hadn", "hasn", "haven", "wouldn", "shouldn", "mustn", "mightn", "ain"
}

# Non-negation contraction and possessive suffixes to filter out if isolated as tokens
NON_NEGATION_SUFFIXES: Set[str] = {"'s", "'re", "'ve", "'ll", "'d", "'m", "'t", "s"}

# Precompiled Regular Expressions
URL_PATTERN: re.Pattern = re.compile(r'https?://\S+|www\.\S+|ftp://\S+')
HTML_TAG_PATTERN: re.Pattern = re.compile(r'<[^>]+>')
EXTRA_SPACES_PATTERN: re.Pattern = re.compile(r'\s+')


def _ensure_nltk_resources() -> None:
    """Check and download required NLTK resource packages quietly if missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


# Execute NLTK resource check once at module load time
_ensure_nltk_resources()

# Global WordNetLemmatizer instance to reuse across calls
LEMMATIZER: WordNetLemmatizer = WordNetLemmatizer()

# Prebuilt English stopword set preserving sentiment-critical negations
STOPWORDS: Set[str] = (set(stopwords.words("english")) | NON_NEGATION_SUFFIXES) - NEGATION_WORDS


def strip_whitespace(text: str) -> str:
    """Strip leading and trailing whitespace from the input text.

    Args:
        text (str): Input text string.

    Returns:
        str: Text with leading and trailing whitespace removed.
    """
    if not isinstance(text, str):
        return ""
    return text.strip()


def lowercase(text: str) -> str:
    """Convert input text string to lowercase.

    Args:
        text (str): Input text string.

    Returns:
        str: Lowercased text string.
    """
    if not isinstance(text, str):
        return ""
    return text.lower()


def remove_urls(text: str) -> str:
    """Remove URLs and web links from text using regular expressions.

    Args:
        text (str): Input text string.

    Returns:
        str: Text with HTTP, HTTPS, FTP, and WWW web links removed.
    """
    if not isinstance(text, str):
        return ""
    return URL_PATTERN.sub(' ', text)


def remove_html_tags(text: str) -> str:
    """Remove HTML tags and decode HTML entities from text.

    Args:
        text (str): Input text string containing potential HTML markup.

    Returns:
        str: Clean text with HTML entities unescaped and HTML tags removed.
    """
    if not isinstance(text, str):
        return ""
    # Decode HTML entities like &amp;, &lt;, &gt;, &quot;
    clean_text = html.unescape(text)
    # Strip HTML tags like <br>, <div>, <a href=...>, etc.
    return HTML_TAG_PATTERN.sub(' ', clean_text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation marks while preserving internal contraction apostrophes,
    numbers, emojis, and game names.

    Args:
        text (str): Input text string.

    Returns:
        str: Text with general punctuation replaced by spaces while retaining
             internal apostrophes (e.g. don't), digits, and emojis.
    """
    if not isinstance(text, str):
        return ""

    result_chars = []
    n = len(text)

    for i, char in enumerate(text):
        # Preserve apostrophes inside contraction words (e.g., don't, isn't, game's)
        if char == "'":
            is_prev_alphanumeric = i > 0 and text[i - 1].isalnum()
            is_next_alphanumeric = i < n - 1 and text[i + 1].isalnum()
            if is_prev_alphanumeric and is_next_alphanumeric:
                result_chars.append(char)
            else:
                result_chars.append(" ")
        # Replace Unicode punctuation or standard ASCII punctuation with spaces
        elif unicodedata.category(char).startswith("P") or char in string.punctuation:
            result_chars.append(" ")
        else:
            result_chars.append(char)

    return "".join(result_chars)


def remove_extra_spaces(text: str) -> str:
    """Replace multiple consecutive whitespace characters with a single space.

    Args:
        text (str): Input text string.

    Returns:
        str: Text with normalized single spaces and stripped edges.
    """
    if not isinstance(text, str):
        return ""
    return EXTRA_SPACES_PATTERN.sub(' ', text).strip()


def tokenize(text: str) -> List[str]:
    """Tokenize clean text into word tokens using NLTK's word_tokenize.

    Args:
        text (str): Clean text string.

    Returns:
        List[str]: List of token strings.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    return tokens


def normalize_negations(tokens: List[str]) -> List[str]:
    """Normalize standalone contraction negation tokens (e.g., "n't", "nt") into "not".

    Args:
        tokens (List[str]): Input token list.

    Returns:
        List[str]: Token list with standalone negation tokens converted to "not".
    """
    if not isinstance(tokens, list):
        return []

    normalized_tokens = []
    for token in tokens:
        if isinstance(token, str):
            if token.lower() in {"n't", "nt"}:
                normalized_tokens.append("not")
            else:
                normalized_tokens.append(token)
    return normalized_tokens


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove English stopwords from token list while strictly preserving negation words.

    Args:
        tokens (List[str]): Input token list.

    Returns:
        List[str]: Filtered token list excluding standard non-negation stopwords.
    """
    if not isinstance(tokens, list):
        return []

    return [
        token for token in tokens
        if isinstance(token, str) and token.strip() and token.lower() not in STOPWORDS
    ]


def lemmatize(tokens: List[str]) -> List[str]:
    """Lemmatize tokens to base canonical forms using WordNetLemmatizer.

    Args:
        tokens (List[str]): Input token list.

    Returns:
        List[str]: List of lemmatized tokens.
    """
    if not isinstance(tokens, list):
        return []

    lemmatized_tokens = []

    for token in tokens:
        if not isinstance(token, str) or not token:
            continue
        # Attempt verb lemmatization first, fallback to noun lemmatization
        lemma_v = LEMMATIZER.lemmatize(token, pos="v")
        if lemma_v != token:
            lemmatized_tokens.append(lemma_v)
        else:
            lemma_n = LEMMATIZER.lemmatize(token, pos="n")
            lemmatized_tokens.append(lemma_n)

    return lemmatized_tokens


def clean_review(text: Optional[str]) -> str:
    """Execute the full text preprocessing pipeline in correct sequence.

    Pipeline sequence:
    1. Validate input (return "" for None / NaN / non-string / empty input)
    2. Strip leading & trailing whitespace
    3. Remove URLs
    4. Remove HTML tags and decode HTML entities
    5. Convert to lowercase
    6. Remove punctuation (preserving internal apostrophes, numbers, emojis, game names)
    7. Remove extra spaces
    8. Tokenize text into words
    9. Normalize contraction negations (convert standalone "n't" / "nt" to "not")
    10. Remove stopwords (preserving negation words)
    11. Lemmatize tokens
    12. Return space-joined clean string

    Args:
        text (Optional[str]): Raw Steam review text.

    Returns:
        str: Fully preprocessed and cleaned text string.
    """
    if text is None or not isinstance(text, str):
        return ""

    # Step 1 & 2: Strip whitespace
    text = strip_whitespace(text)
    if not text:
        return ""

    # Step 3: Remove URLs
    text = remove_urls(text)

    # Step 4: Remove HTML tags & unescape entities
    text = remove_html_tags(text)

    # Step 5: Convert to lowercase
    text = lowercase(text)

    # Step 6: Remove punctuation
    text = remove_punctuation(text)

    # Step 7: Remove extra spaces
    text = remove_extra_spaces(text)

    if not text:
        return ""

    # Step 8: Tokenize
    tokens = tokenize(text)

    # Step 9: Normalize contraction negations (e.g. "n't" -> "not")
    tokens = normalize_negations(tokens)

    # Step 10: Remove stopwords (preserving negations)
    tokens = remove_stopwords(tokens)

    # Step 11: Lemmatize
    tokens = lemmatize(tokens)

    # Step 12: Rejoin tokens into string
    return " ".join(tokens)



if __name__ == "__main__":
    # Ensure stdout handles UTF-8 encoding on Windows console
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print("Steam Review Text Preprocessing Module - Demonstration & Validation")
    print("=" * 70)

    test_cases = [
        (
            "Standard positive review with game name & number",
            "Played Cyberpunk 2077 for 100 hours! Absolutely amazing graphics and storyline. 10/10!"
        ),
        (
            "Negative review with negations & contractions",
            "I do NOT like this game! It is NOT worth $60. Don't buy it, it isn't finished and never works."
        ),
        (
            "Review with URLs, HTML tags & formatting",
            "Check out my full guide at https://steamcommunity.com/sharedfiles/filedetails/?id=123456 <br><b>PROS:</b> Great combat!<br><b>CONS:</b> Buggy."
        ),
        (
            "Review with Emojis & Ratings",
            "Best game ever! 👍 🎮 Rate: 5/5 Stars! Super fun mechanics 😊🔥"
        ),
        (
            "Steam Game Names with Numbers and Punctuation",
            "Counter-Strike: Global Offensive and Dota 2 are classic competitive games!"
        ),
        (
            "Edge Cases: Invalid / Empty Inputs",
            None
        ),
        (
            "Edge Cases: Numeric non-string input simulated",
            12345  # type: ignore
        ),
        (
            "Edge Cases: Whitespace / HTML entities only",
            "   &amp; &lt;br&gt;   "
        )
    ]

    for label, review in test_cases:
        print(f"\n[Case]: {label}")
        print(f"  Raw Input : {repr(review)}")
        cleaned = clean_review(review)
        print(f"  Cleaned   : {repr(cleaned)}")

    print("\n" + "=" * 70)
    print("Preprocessing demonstration completed successfully.")
    print("=" * 70)
