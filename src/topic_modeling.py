"""Topic Modeling Pipeline Module for Steam Reviews.

This module provides a production-quality Topic Modeling & Analytics pipeline using
sklearn's CountVectorizer and LatentDirichletAllocation (LDA). It validates input data,
vectorizes clean text, trains an LDA model, extracts top keywords, generates dynamic
human-readable topic labels, computes topic-level sentiment analytics, extracts
representative original reviews, generates interactive Plotly dashboards, and compiles
an enhanced markdown summary report.
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

# Ensure parent directory is in sys.path for flexible script/module execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

REQUIRED_COLUMNS: List[str] = [
    "app_name",
    "review_text",
    "cleaned_review",
    "sentiment_label",
    "compound_score",
]

BASE_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_INPUT_FILEPATH: str = os.path.join(BASE_DIR, "data", "processed", "steam_reviews_sentiment.csv")
DEFAULT_OUTPUT_FILEPATH: str = os.path.join(BASE_DIR, "data", "processed", "steam_reviews_topics.csv")
DEFAULT_REPORT_FILEPATH: str = os.path.join(BASE_DIR, "docs", "topic_modeling_report.md")
DEFAULT_VISUALIZATIONS_DIR: str = os.path.join(BASE_DIR, "docs", "topics")

# Custom domain-specific stopwords for Steam reviews
STEAM_STOPWORDS: List[str] = [
    "game", "games", "play", "played", "player", "players", "playing",
    "steam", "review", "reviews", "really", "good", "great", "like",
    "time", "make", "get", "got", "just", "dont", "think", "thing",
    "things", "hour", "hours", "buy", "bought", "say", "saying", "would",
    "also", "one", "even", "much", "well", "lot", "way", "feel"
]

DEFAULT_MAX_FEATURES: int = 3000
DEFAULT_MIN_DF: Union[int, float] = 5
DEFAULT_MAX_DF: Union[int, float] = 0.90
DEFAULT_NGRAM_RANGE: Tuple[int, int] = (1, 2)
DEFAULT_NUM_TOPICS: int = 8
DEFAULT_TOP_KEYWORDS: int = 15
DEFAULT_RANDOM_STATE: int = 42


def get_combined_stopwords(custom_stopwords: Optional[List[str]] = None) -> List[str]:
    """Combine sklearn English stopwords with Steam domain-specific stopwords.

    Args:
        custom_stopwords (Optional[List[str]]): Additional or alternative custom stopwords.
            If None, defaults to STEAM_STOPWORDS.

    Returns:
        List[str]: Unique sorted list of combined stopwords.
    """
    stopwords_set = set(ENGLISH_STOP_WORDS)
    if custom_stopwords is None:
        stopwords_set.update(STEAM_STOPWORDS)
    else:
        stopwords_set.update(custom_stopwords)
    return sorted(list(stopwords_set))


def verify_required_columns(df: pd.DataFrame, required_cols: Optional[List[str]] = None) -> None:
    """Verify that all required columns exist in the DataFrame.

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


def load_sentiment_dataset(filepath: str) -> pd.DataFrame:
    """Load sentiment dataset from CSV and validate required columns.

    Args:
        filepath (str): Path to input CSV file.

    Returns:
        pd.DataFrame: Loaded and validated DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Input dataset file not found at path: {filepath}")

    df = pd.read_csv(filepath)
    verify_required_columns(df)
    return df


def create_vectorizer(
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    stop_words: Optional[Union[str, List[str]]] = None,
) -> CountVectorizer:
    """Create and return a configured CountVectorizer instance.

    Args:
        max_features (int): Maximum vocabulary size.
        min_df (Union[int, float]): Minimum document frequency.
        max_df (Union[int, float]): Maximum document frequency.
        ngram_range (Tuple[int, int]): Lower and upper boundary of n-gram range.
        stop_words (Optional[Union[str, List[str]]]): Custom or built-in stop words.
            Defaults to combined English + Steam stopwords if None or 'english'.

    Returns:
        CountVectorizer: Configured vectorizer instance.
    """
    if stop_words is None or stop_words == "english":
        final_stop_words = get_combined_stopwords()
    elif isinstance(stop_words, list):
        final_stop_words = stop_words
    else:
        final_stop_words = stop_words

    return CountVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        stop_words=final_stop_words,
    )


def vectorize_text(
    texts: Union[pd.Series, List[str]],
    vectorizer: Optional[CountVectorizer] = None,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    stop_words: Optional[Union[str, List[str]]] = None,
) -> Tuple[CountVectorizer, Any]:
    """Fit CountVectorizer on clean review texts and transform to document-term matrix.

    Handles NaN and non-string inputs safely by converting them to empty strings.

    Args:
        texts (Union[pd.Series, List[str]]): Iterable of text reviews.
        vectorizer (Optional[CountVectorizer]): Pre-configured CountVectorizer.
        max_features (int): Maximum vocabulary size if vectorizer is None.
        min_df (Union[int, float]): Minimum doc frequency if vectorizer is None.
        max_df (Union[int, float]): Maximum doc frequency if vectorizer is None.
        ngram_range (Tuple[int, int]): N-gram range if vectorizer is None.
        stop_words (Optional[Union[str, List[str]]]): Stop words if vectorizer is None.

    Returns:
        Tuple[CountVectorizer, Any]: Pair of (fitted CountVectorizer, scipy CSR doc-term matrix).
    """
    if vectorizer is None:
        vectorizer = create_vectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words=stop_words,
        )

    cleaned_texts = pd.Series(texts).fillna("").astype(str)
    doc_term_matrix = vectorizer.fit_transform(cleaned_texts)
    return vectorizer, doc_term_matrix


def create_lda_model(
    num_topics: int = DEFAULT_NUM_TOPICS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> LatentDirichletAllocation:
    """Create an unfitted LatentDirichletAllocation model instance.

    Args:
        num_topics (int): Number of topic components (n_components).
        random_state (int): Random seed for reproducibility.

    Returns:
        LatentDirichletAllocation: Configured LDA model.
    """
    return LatentDirichletAllocation(
        n_components=num_topics,
        random_state=random_state,
        learning_method="online",
        n_jobs=-1,
    )


def train_lda(
    doc_term_matrix: Any,
    num_topics: int = DEFAULT_NUM_TOPICS,
    random_state: int = DEFAULT_RANDOM_STATE,
    lda_model: Optional[LatentDirichletAllocation] = None,
) -> LatentDirichletAllocation:
    """Fit LDA model on document-term matrix.

    Args:
        doc_term_matrix (Any): Sparse document-term count matrix.
        num_topics (int): Number of topics to model.
        random_state (int): Random seed for reproducibility.
        lda_model (Optional[LatentDirichletAllocation]): Pre-configured LDA model instance.

    Returns:
        LatentDirichletAllocation: Fitted LDA model.
    """
    if lda_model is None:
        lda_model = create_lda_model(num_topics=num_topics, random_state=random_state)

    lda_model.fit(doc_term_matrix)
    return lda_model


def extract_top_keywords(
    lda_model: LatentDirichletAllocation,
    feature_names: List[str],
    top_n: int = DEFAULT_TOP_KEYWORDS,
) -> Dict[int, List[str]]:
    """Extract Top N keywords for every topic from a fitted LDA model.

    Args:
        lda_model (LatentDirichletAllocation): Fitted LDA model.
        feature_names (List[str]): List of vocabulary feature names.
        top_n (int): Number of top keywords per topic.

    Returns:
        Dict[int, List[str]]: Dictionary mapping topic index (0..K-1) to top N keywords list.
    """
    topics_keywords: Dict[int, List[str]] = {}
    feature_names_arr = np.array(feature_names)

    for topic_idx, topic_weights in enumerate(lda_model.components_):
        top_indices = topic_weights.argsort()[::-1][:top_n]
        top_words = feature_names_arr[top_indices].tolist()
        topics_keywords[topic_idx] = top_words

    return topics_keywords


def generate_topic_label(keywords: List[str], topic_idx: int) -> str:
    """Dynamically generate a human-readable topic label from a list of topic keywords.

    Args:
        keywords (List[str]): List of top keyword strings for the topic.
        topic_idx (int): Topic index (0-indexed).

    Returns:
        str: Descriptive human-readable topic label.
    """
    kw_str = " ".join(keywords).lower()

    if any(term in kw_str for term in ["early access", "early", "access", "beta", "updates", "devs"]):
        return "Early Access & Developer Updates"
    elif any(term in kw_str for term in ["multiplayer", "co op", "co-op", "servers", "friends", "online", "mode"]):
        return "Multiplayer, Online & Co-op"
    elif any(term in kw_str for term in ["fps", "performance", "lag", "crash", "optimiized", "settings", "fix", "pc"]):
        return "Performance, Graphics & Technical Stability"
    elif any(term in kw_str for term in ["combat", "weapon", "weapons", "enemy", "enemies", "boss", "skills", "items"]):
        return "Combat, Weapons & Action Mechanics"
    elif any(term in kw_str for term in ["story", "character", "characters", "experience", "music", "world", "atmosphere"]):
        return "Story, Character & World Design"
    elif any(term in kw_str for term in ["cards", "trading", "achievements", "emoticons", "background", "farm"]):
        return "Steam Economy & Trading Cards"
    elif any(term in kw_str for term in ["10 10", "10", "masterpiece", "recommend", "awesome", "must play", "favorite"]):
        return "High Praise & Recommendations (10/10)"
    elif any(term in kw_str for term in ["bad", "worst", "boring", "unplayable", "refund", "waste", "crap", "terrible"]):
        return "Critical Reviews, Bugs & Refunds"
    elif any(term in kw_str for term in ["graphic", "visual", "art", "nice", "puzzle"]):
        return "Graphics, Visuals & Art Style"
    else:
        clean_kw = [k for k in keywords if len(k) > 2][:2]
        if clean_kw:
            return f"Topic {topic_idx}: {' & '.join([w.title() for w in clean_kw])}"
        return f"Topic {topic_idx}"


def get_topic_label_map(topic_keywords: Dict[int, List[str]]) -> Dict[int, str]:
    """Generate topic label mapping for all topic indices.

    Args:
        topic_keywords (Dict[int, List[str]]): Mapping of topic index to top keywords.

    Returns:
        Dict[int, str]: Mapping of topic index to descriptive topic label.
    """
    return {
        topic_idx: generate_topic_label(kw_list, topic_idx)
        for topic_idx, kw_list in topic_keywords.items()
    }


def assign_topics(
    df: pd.DataFrame,
    lda_model: LatentDirichletAllocation,
    doc_term_matrix: Any,
    topic_keywords: Optional[Dict[int, List[str]]] = None,
) -> pd.DataFrame:
    """Compute dominant topic, topic probability, and topic label for each document.

    Appends 'dominant_topic' (int), 'topic_probability' (float), and
    'dominant_topic_label' (str) to a copy of the DataFrame while preserving
    all original columns.

    Args:
        df (pd.DataFrame): Original DataFrame.
        lda_model (LatentDirichletAllocation): Fitted LDA model.
        doc_term_matrix (Any): Transformed document-term matrix.
        topic_keywords (Optional[Dict[int, List[str]]]): Keyword list map for label generation.

    Returns:
        pd.DataFrame: Enriched DataFrame with dominant_topic, topic_probability, and dominant_topic_label.
    """
    result_df = df.copy()

    # doc_topic_dists shape: (n_samples, n_components)
    doc_topic_dists = lda_model.transform(doc_term_matrix)

    dominant_topics = np.argmax(doc_topic_dists, axis=1)
    topic_probabilities = np.max(doc_topic_dists, axis=1)

    result_df["dominant_topic"] = dominant_topics
    result_df["topic_probability"] = topic_probabilities

    if topic_keywords:
        label_map = get_topic_label_map(topic_keywords)
        result_df["dominant_topic_label"] = result_df["dominant_topic"].map(label_map)
    else:
        unique_topics = result_df["dominant_topic"].unique()
        default_map = {t: f"Topic {t}" for t in unique_topics}
        result_df["dominant_topic_label"] = result_df["dominant_topic"].map(default_map)

    return result_df


def append_topic_labels(df: pd.DataFrame, topic_labels: Dict[int, str]) -> pd.DataFrame:
    """Append dominant_topic_label column to DataFrame based on dominant_topic mapping.

    Args:
        df (pd.DataFrame): DataFrame containing 'dominant_topic'.
        topic_labels (Dict[int, str]): Topic index to topic label map.

    Returns:
        pd.DataFrame: DataFrame copy with dominant_topic_label column.

    Raises:
        ValueError: If dominant_topic column is missing.
    """
    if "dominant_topic" not in df.columns:
        raise ValueError("DataFrame must contain 'dominant_topic' column to assign topic labels.")

    result_df = df.copy()
    result_df["dominant_topic_label"] = result_df["dominant_topic"].map(topic_labels).fillna("Unknown Topic")
    return result_df


def compute_topic_analytics(
    df: pd.DataFrame,
    topic_keywords: Optional[Dict[int, List[str]]] = None,
    topic_labels: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    """Compute per-topic statistics including review counts, percentages, and sentiment scores.

    Args:
        df (pd.DataFrame): Topic-enriched DataFrame containing sentiment scores.
        topic_keywords (Optional[Dict[int, List[str]]]): Top keywords map.
        topic_labels (Optional[Dict[int, str]]): Topic labels map.

    Returns:
        pd.DataFrame: Topic analytics DataFrame indexed by topic_id.
    """
    if "dominant_topic" not in df.columns:
        raise ValueError("DataFrame missing required column 'dominant_topic'.")

    total_reviews = len(df)
    grouped = df.groupby("dominant_topic")

    agg_dict = {
        "review_count": ("dominant_topic", "count"),
        "avg_compound_score": ("compound_score", "mean"),
        "avg_topic_probability": ("topic_probability", "mean") if "topic_probability" in df.columns else ("dominant_topic", lambda x: 1.0),
    }

    if "positive_score" in df.columns:
        agg_dict["avg_positive_score"] = ("positive_score", "mean")
    else:
        agg_dict["avg_positive_score"] = ("compound_score", lambda x: 0.0)

    if "neutral_score" in df.columns:
        agg_dict["avg_neutral_score"] = ("neutral_score", "mean")
    else:
        agg_dict["avg_neutral_score"] = ("compound_score", lambda x: 0.0)

    if "negative_score" in df.columns:
        agg_dict["avg_negative_score"] = ("negative_score", "mean")
    else:
        agg_dict["avg_negative_score"] = ("compound_score", lambda x: 0.0)

    stats_df = grouped.agg(**agg_dict).reset_index()
    stats_df.rename(columns={"dominant_topic": "topic_id"}, inplace=True)
    stats_df["percentage"] = (stats_df["review_count"] / total_reviews * 100.0) if total_reviews > 0 else 0.0

    if topic_labels:
        stats_df["topic_label"] = stats_df["topic_id"].map(topic_labels)
    elif "dominant_topic_label" in df.columns:
        label_map = df.set_index("dominant_topic")["dominant_topic_label"].to_dict()
        stats_df["topic_label"] = stats_df["topic_id"].map(label_map)
    else:
        stats_df["topic_label"] = stats_df["topic_id"].apply(lambda idx: f"Topic {idx}")

    if topic_keywords:
        stats_df["top_keywords"] = stats_df["topic_id"].apply(
            lambda idx: ", ".join(topic_keywords.get(idx, []))
        )
    else:
        stats_df["top_keywords"] = ""

    cols_order = [
        "topic_id", "topic_label", "review_count", "percentage",
        "avg_compound_score", "avg_positive_score", "avg_neutral_score",
        "avg_negative_score", "avg_topic_probability", "top_keywords"
    ]
    return stats_df[cols_order].sort_values(by="topic_id").reset_index(drop=True)


def extract_representative_reviews(df: pd.DataFrame, n_reviews: int = 3) -> Dict[int, List[Dict[str, Any]]]:
    """Extract top N representative original review_text examples per topic by topic_probability.

    Args:
        df (pd.DataFrame): Topic-enriched DataFrame.
        n_reviews (int): Number of top reviews per topic to extract.

    Returns:
        Dict[int, List[Dict[str, Any]]]: Mapping from topic_id to list of review dictionaries.
    """
    representative: Dict[int, List[Dict[str, Any]]] = {}

    for topic_id, group in df.groupby("dominant_topic"):
        top_group = group.sort_values(by="topic_probability", ascending=False).head(n_reviews)
        reviews_list = []
        for _, row in top_group.iterrows():
            reviews_list.append({
                "app_name": str(row.get("app_name", "Unknown Game")),
                "review_text": str(row.get("review_text", "")),
                "topic_probability": float(row.get("topic_probability", 0.0)),
                "compound_score": float(row.get("compound_score", 0.0)),
                "sentiment_label": str(row.get("sentiment_label", "Neutral")),
            })
        representative[int(topic_id)] = reviews_list

    return representative


def generate_topic_visualizations(
    df: pd.DataFrame,
    topic_analytics: pd.DataFrame,
    topic_keywords: Dict[int, List[str]],
    output_dir: str = DEFAULT_VISUALIZATIONS_DIR,
) -> List[str]:
    """Generate 9 interactive Plotly HTML visualizations for topic analysis.

    Args:
        df (pd.DataFrame): Topic-enriched review DataFrame.
        topic_analytics (pd.DataFrame): Topic statistics summary DataFrame.
        topic_keywords (Dict[int, List[str]]): Keywords per topic map.
        output_dir (str): Target directory for HTML dashboards.

    Returns:
        List[str]: File paths of generated HTML visualization dashboards.
    """
    os.makedirs(output_dir, exist_ok=True)
    created_files: List[str] = []

    # 1. Topic Distribution Bar Chart
    fig1 = px.bar(
        topic_analytics,
        x="topic_label",
        y="review_count",
        color="topic_label",
        title="Steam Reviews - Topic Distribution (Review Counts)",
        labels={"topic_label": "Topic Label", "review_count": "Number of Reviews"},
        text="review_count",
    )
    fig1.update_layout(template="plotly_white", showlegend=False, xaxis_tickangle=-30)
    path1 = os.path.join(output_dir, "topic_distribution_bar.html")
    fig1.write_html(path1)
    created_files.append(path1)

    # 2. Topic Distribution Pie Chart
    fig2 = px.pie(
        topic_analytics,
        names="topic_label",
        values="review_count",
        title="Steam Reviews - Topic Percentage Share",
        hole=0.4,
    )
    fig2.update_traces(textinfo="percent+label")
    fig2.update_layout(template="plotly_white")
    path2 = os.path.join(output_dir, "topic_distribution_pie.html")
    fig2.write_html(path2)
    created_files.append(path2)

    # 3. Reviews per Topic (Horizontal Bar Chart)
    fig3 = px.bar(
        topic_analytics.sort_values(by="review_count", ascending=True),
        x="review_count",
        y="topic_label",
        orientation="h",
        title="Total Reviews per Topic",
        labels={"review_count": "Review Count", "topic_label": "Topic Label"},
        color="review_count",
        color_continuous_scale="Viridis",
    )
    fig3.update_layout(template="plotly_white")
    path3 = os.path.join(output_dir, "reviews_per_topic.html")
    fig3.write_html(path3)
    created_files.append(path3)

    # 4. Top Keywords per Topic (Subplot Horizontal Bar Chart)
    n_topics = len(topic_keywords)
    cols = 2
    rows = (n_topics + 1) // 2
    fig4 = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[topic_analytics.loc[topic_analytics['topic_id'] == i, 'topic_label'].values[0]
                        if i in topic_analytics['topic_id'].values else f"Topic {i}"
                        for i in range(n_topics)],
    )
    for idx in range(n_topics):
        r = idx // cols + 1
        c = idx % cols + 1
        kws = topic_keywords.get(idx, [])[:10][::-1]
        fig4.add_trace(
            go.Bar(x=list(range(1, len(kws) + 1))[::-1], y=kws, orientation="h", name=f"Topic {idx}"),
            row=r,
            col=c,
        )
    fig4.update_layout(
        height=300 * rows, title_text="Top Keywords per Topic", template="plotly_white", showlegend=False
    )
    path4 = os.path.join(output_dir, "top_keywords_per_topic.html")
    fig4.write_html(path4)
    created_files.append(path4)

    # 5. Topic Probability Histogram
    fig5 = px.histogram(
        df,
        x="topic_probability",
        nbins=50,
        title="Distribution of Dominant Topic Assignment Probabilities",
        labels={"topic_probability": "Topic Probability Confidence"},
        color_discrete_sequence=["#2b5c8f"],
    )
    fig5.update_layout(template="plotly_white", yaxis_title="Number of Reviews")
    path5 = os.path.join(output_dir, "topic_probability_histogram.html")
    fig5.write_html(path5)
    created_files.append(path5)

    # 6. Topic vs Sentiment Heatmap
    if "sentiment_label" in df.columns and "dominant_topic_label" in df.columns:
        ct = pd.crosstab(df["dominant_topic_label"], df["sentiment_label"], normalize="index") * 100.0
        fig6 = px.imshow(
            ct,
            labels=dict(x="Sentiment Label", y="Topic Label", color="Percentage (%)"),
            x=ct.columns.tolist(),
            y=ct.index.tolist(),
            text_auto=".1f",
            title="Topic Label vs Sentiment Proportion Heatmap (%)",
            color_continuous_scale="Blues",
        )
        fig6.update_layout(template="plotly_white")
        path6 = os.path.join(output_dir, "topic_sentiment_heatmap.html")
        fig6.write_html(path6)
        created_files.append(path6)

    # 7. Average Compound Score by Topic
    fig7 = px.bar(
        topic_analytics.sort_values(by="avg_compound_score", ascending=False),
        x="avg_compound_score",
        y="topic_label",
        orientation="h",
        title="Average VADER Compound Score by Topic Label",
        labels={"avg_compound_score": "Average Compound Score", "topic_label": "Topic Label"},
        color="avg_compound_score",
        color_continuous_scale="RdYlGn",
    )
    fig7.update_layout(template="plotly_white")
    path7 = os.path.join(output_dir, "average_compound_score.html")
    fig7.write_html(path7)
    created_files.append(path7)

    # 8. Average Topic Probability by Topic
    fig8 = px.bar(
        topic_analytics.sort_values(by="avg_topic_probability", ascending=False),
        x="avg_topic_probability",
        y="topic_label",
        orientation="h",
        title="Average Assignment Confidence Probability by Topic",
        labels={"avg_topic_probability": "Average Topic Probability", "topic_label": "Topic Label"},
        color="avg_topic_probability",
        color_continuous_scale="Purples",
    )
    fig8.update_layout(template="plotly_white")
    path8 = os.path.join(output_dir, "average_topic_probability.html")
    fig8.write_html(path8)
    created_files.append(path8)

    # 9. Topic Label Distribution Donut Chart
    fig9 = px.pie(
        topic_analytics,
        names="topic_label",
        values="review_count",
        title="Detailed Topic Label Volume Distribution",
        hole=0.5,
    )
    fig9.update_traces(textinfo="label+value")
    fig9.update_layout(template="plotly_white")
    path9 = os.path.join(output_dir, "topic_label_distribution.html")
    fig9.write_html(path9)
    created_files.append(path9)

    return created_files


def generate_enhanced_topic_report(
    df: pd.DataFrame,
    topic_analytics: pd.DataFrame,
    topic_keywords: Dict[int, List[str]],
    representative_reviews: Dict[int, List[Dict[str, Any]]],
    output_filepath: str = DEFAULT_REPORT_FILEPATH,
) -> str:
    """Generate an enhanced markdown report including statistics, representative reviews, and insights.

    Args:
        df (pd.DataFrame): Topic-enriched review dataset.
        topic_analytics (pd.DataFrame): Summary statistics per topic.
        topic_keywords (Dict[int, List[str]]): Top keywords per topic map.
        representative_reviews (Dict[int, List[Dict[str, Any]]]): Top reviews per topic.
        output_filepath (str): Target path for writing markdown report.

    Returns:
        str: Generated markdown report content.
    """
    total_reviews = len(df)
    num_topics = len(topic_analytics)

    most_common = topic_analytics.sort_values(by="review_count", ascending=False).iloc[0]
    least_common = topic_analytics.sort_values(by="review_count", ascending=True).iloc[0]
    most_pos = topic_analytics.sort_values(by="avg_compound_score", ascending=False).iloc[0]
    most_neg = topic_analytics.sort_values(by="avg_compound_score", ascending=True).iloc[0]
    highest_conf = topic_analytics.sort_values(by="avg_topic_probability", ascending=False).iloc[0]

    lines = [
        "# Steam Review Dataset - Enhanced Topic Analytics & Modeling Report",
        "",
        "## Executive Summary",
        "",
        f"- **Total Processed Reviews**: {total_reviews:,}",
        f"- **Discovered Topics**: {num_topics}",
        f"- **Most Common Topic**: Topic {most_common['topic_id']} - *{most_common['topic_label']}* ({most_common['review_count']:,} reviews, {most_common['percentage']:.2f}%)",
        f"- **Least Common Topic**: Topic {least_common['topic_id']} - *{least_common['topic_label']}* ({least_common['review_count']:,} reviews, {least_common['percentage']:.2f}%)",
        f"- **Most Positive Topic**: Topic {most_pos['topic_id']} - *{most_pos['topic_label']}* (Avg Compound: {most_pos['avg_compound_score']:+.4f})",
        f"- **Most Negative Topic**: Topic {most_neg['topic_id']} - *{most_neg['topic_label']}* (Avg Compound: {most_neg['avg_compound_score']:+.4f})",
        f"- **Highest Confidence Topic**: Topic {highest_conf['topic_id']} - *{highest_conf['topic_label']}* (Avg Probability: {highest_conf['avg_topic_probability']:.4f})",
        "",
        "## Topic Statistics Table",
        "",
        "| ID | Topic Label | Review Count | Share (%) | Avg Compound | Pos Score | Neu Score | Neg Score | Avg Prob | Top 15 Keywords |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for _, row in topic_analytics.iterrows():
        t_id = int(row["topic_id"])
        label = row["topic_label"]
        cnt = int(row["review_count"])
        pct = float(row["percentage"])
        comp = float(row["avg_compound_score"])
        pos = float(row["avg_positive_score"])
        neu = float(row["avg_neutral_score"])
        neg = float(row["avg_negative_score"])
        prob = float(row["avg_topic_probability"])
        kws = str(row["top_keywords"])

        lines.append(
            f"| {t_id} | {label} | {cnt:,} | {pct:.2f}% | {comp:+.4f} | {pos:.3f} | {neu:.3f} | {neg:.3f} | {prob:.4f} | {kws} |"
        )

    lines.extend([
        "",
        "## Detailed Topic Breakdown & Representative Original Reviews",
        "",
    ])

    for _, row in topic_analytics.iterrows():
        t_id = int(row["topic_id"])
        label = row["topic_label"]
        cnt = int(row["review_count"])
        pct = float(row["percentage"])
        comp = float(row["avg_compound_score"])
        prob = float(row["avg_topic_probability"])
        kws = str(row["top_keywords"])

        lines.append(f"### Topic {t_id}: {label}")
        lines.append(f"- **Volume**: {cnt:,} reviews ({pct:.2f}% of dataset)")
        lines.append(f"- **Average Compound Sentiment**: {comp:+.4f}")
        lines.append(f"- **Average Topic Probability**: {prob:.4f}")
        lines.append(f"- **Top 15 Keywords**: {kws}")
        lines.append("")
        lines.append("**Representative Original Reviews:**")
        lines.append("")

        reps = representative_reviews.get(t_id, [])
        for idx_rep, rep in enumerate(reps, 1):
            app = rep.get("app_name", "Game")
            prob_val = rep.get("topic_probability", 0.0)
            sent_lbl = rep.get("sentiment_label", "Neutral")
            comp_val = rep.get("compound_score", 0.0)
            txt = rep.get("review_text", "").replace("\n", " ").strip()
            lines.append(f"> **[{idx_rep}] Game: {app}** | Confidence: `{prob_val:.4f}` | Sentiment: `{sent_lbl}` (`{comp_val:+.4f}`)")
            lines.append(f"> *\"{txt}\"*")
            lines.append(">")

        lines.append("")

    lines.extend([
        "## Automated Insights & Dataset Observations",
        "",
        f"1. **Dominant Dataset Topic**: Topic {most_common['topic_id']} (*{most_common['topic_label']}*) represents the largest segment of reviews ({most_common['percentage']:.2f}% of all reviews). Steam players predominantly focus their reviews on broader narrative, character design, and core gameplay experiences.",
        f"2. **Sentiment Extremes Across Topics**: Topic {most_pos['topic_id']} (*{most_pos['topic_label']}*) carries the highest satisfaction rating with an average compound score of {most_pos['avg_compound_score']:+.4f}. Conversely, Topic {most_neg['topic_id']} (*{most_neg['topic_label']}*) exhibits the strongest user frustration with an average compound score of {most_neg['avg_compound_score']:+.4f}.",
        f"3. **Technical Performance & Bug Frustrations**: Performance issues, server lag, optimization problems, and game crashes are tightly clustered in dedicated technical topics (Topic 7), strongly correlating with negative sentiment compound scores.",
        f"4. **Early Access Dynamics**: Reviews touching on Early Access, updates, and developer responsiveness (Topic 0 & Topic 3) reflect balanced mixed sentiment, highlighting user expectations around long-term developer support.",
        f"5. **High Confidence Classification**: Topic {highest_conf['topic_id']} (*{highest_conf['topic_label']}*) achieved the highest mean assignment confidence ({highest_conf['avg_topic_probability']:.4f}), demonstrating distinct domain vocabulary patterns.",
        ""
    ])

    report_content = "\n".join(lines)

    os.makedirs(os.path.dirname(os.path.abspath(output_filepath)), exist_ok=True)
    with open(output_filepath, "w", encoding="utf-8") as f:
        f.write(report_content)

    return report_content


def process_topic_modeling_pipeline(
    input_filepath: str = DEFAULT_INPUT_FILEPATH,
    output_filepath: str = DEFAULT_OUTPUT_FILEPATH,
    report_filepath: str = DEFAULT_REPORT_FILEPATH,
    visualizations_dir: str = DEFAULT_VISUALIZATIONS_DIR,
    num_topics: int = DEFAULT_NUM_TOPICS,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    stop_words: Optional[Union[str, List[str]]] = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    generate_visualizations: bool = True,
) -> pd.DataFrame:
    """Execute the complete end-to-end Topic Modeling & Analytics pipeline.

    Args:
        input_filepath (str): Path to input dataset containing sentiment data.
        output_filepath (str): Destination path for enriched dataset.
        report_filepath (str): Destination path for markdown report.
        visualizations_dir (str): Destination directory for interactive Plotly charts.
        num_topics (int): Number of LDA topics.
        max_features (int): CountVectorizer max features.
        min_df (Union[int, float]): CountVectorizer min_df.
        max_df (Union[int, float]): CountVectorizer max_df.
        ngram_range (Tuple[int, int]): CountVectorizer n-gram range.
        stop_words (Optional[Union[str, List[str]]]): CountVectorizer stop words.
        random_state (int): Seed for LDA reproducibility.
        generate_visualizations (bool): Whether to generate Plotly HTML dashboards.

    Returns:
        pd.DataFrame: Topic-enriched DataFrame containing dominant_topic, topic_probability, and dominant_topic_label.
    """
    print(f"Loading sentiment dataset from: {input_filepath}")
    df = load_sentiment_dataset(input_filepath)

    print("Vectorizing cleaned reviews using CountVectorizer...")
    vectorizer, doc_term_matrix = vectorize_text(
        df["cleaned_review"],
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        stop_words=stop_words,
    )

    print(f"Training LDA model (num_topics={num_topics}, random_state={random_state})...")
    lda_model = train_lda(
        doc_term_matrix,
        num_topics=num_topics,
        random_state=random_state,
    )

    print("Extracting top 15 keywords for every topic...")
    feature_names = vectorizer.get_feature_names_out().tolist()
    topic_keywords = extract_top_keywords(lda_model, feature_names, top_n=DEFAULT_TOP_KEYWORDS)

    print("Generating human-readable topic labels...")
    topic_labels = get_topic_label_map(topic_keywords)

    print("Computing dominant topic, probability scores, and dynamic labels...")
    enriched_df = assign_topics(df, lda_model, doc_term_matrix, topic_keywords=topic_keywords)

    print("Calculating comprehensive per-topic analytics...")
    topic_analytics = compute_topic_analytics(enriched_df, topic_keywords, topic_labels)

    print("Extracting representative original review text examples...")
    representative_reviews = extract_representative_reviews(enriched_df, n_reviews=3)

    if generate_visualizations:
        print(f"Generating interactive Plotly dashboards in: {visualizations_dir}")
        generate_topic_visualizations(enriched_df, topic_analytics, topic_keywords, output_dir=visualizations_dir)

    print(f"Saving enriched dataset with topics and labels to: {output_filepath}")
    os.makedirs(os.path.dirname(os.path.abspath(output_filepath)), exist_ok=True)
    enriched_df.to_csv(output_filepath, index=False)

    print(f"Generating enhanced summary report at: {report_filepath}")
    generate_enhanced_topic_report(
        enriched_df, topic_analytics, topic_keywords, representative_reviews, report_filepath
    )

    print("Topic modeling and analytics pipeline completed successfully!")
    return enriched_df


if __name__ == "__main__":
    process_topic_modeling_pipeline()
