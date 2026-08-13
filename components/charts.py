"""Plotly enterprise visualizations component for SteamSense dashboard."""

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.constants import CHART_THEME_TOKENS, SENTIMENT_COLORS


def _tokens() -> Dict[str, str]:
    """Return the Plotly color tokens for the enterprise light theme."""
    return CHART_THEME_TOKENS


def _empty_figure(message: str, t: Dict[str, str]) -> go.Figure:
    """Build a themed placeholder figure for missing/empty data states."""
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=t["muted_color"]))
    fig.update_layout(template=t["template"], paper_bgcolor=t["paper_bg"], plot_bgcolor=t["plot_bg"])
    return fig


def _base_layout(t: Dict[str, str], **overrides: Any) -> Dict[str, Any]:
    """Shared layout scaffold (theme colors, font, hover style) for every chart."""
    layout: Dict[str, Any] = dict(
        template=t["template"],
        paper_bgcolor=t["paper_bg"],
        plot_bgcolor=t["plot_bg"],
        font=dict(family="Inter", color=t["text_color"]),
        title=dict(font=dict(size=15, color=t["title_color"], family="Inter"), x=0.02),
        margin=dict(l=24, r=24, t=44, b=24),
        hoverlabel=dict(bgcolor=t["paper_bg"], font_color=t["title_color"], bordercolor=t["grid_color"]),
    )
    layout.update(overrides)
    return layout


def render_sentiment_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Generate donut chart showing sentiment label distribution.

    Args:
        df: Input DataFrame.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "sentiment_label" not in df.columns:
        return _empty_figure("No Sentiment Data Available", t)

    counts = df["sentiment_label"].value_counts().reset_index()
    counts.columns = ["sentiment_label", "count"]

    fig = px.pie(
        counts,
        names="sentiment_label",
        values="count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        hole=0.55,
        title="<b>Sentiment Distribution</b>",
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        marker=dict(line=dict(color=t["paper_bg"], width=2)),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    )

    fig.update_layout(
        **_base_layout(
            t,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="left", x=0.02, font=dict(color=t["text_color"], size=12)),
            height=350,
        )
    )

    return fig


def render_topic_distribution_chart(df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Generate horizontal bar chart showing top topics by review volume.

    Args:
        df: Input DataFrame.
        top_n: Number of top topics to display.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "dominant_topic_label" not in df.columns:
        return _empty_figure("No Topic Data Available", t)

    counts = (
        df["dominant_topic_label"]
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    counts.columns = ["topic_label", "count"]
    counts = counts.sort_values(by="count", ascending=True)

    fig = px.bar(
        counts,
        x="count",
        y="topic_label",
        orientation="h",
        title=f"<b>Top {top_n} Topic Clusters</b>",
        labels={"count": "Review Count", "topic_label": "Topic Category"},
        color_discrete_sequence=[t["accent"]],
    )

    fig.update_traces(
        marker=dict(line=dict(color=t["paper_bg"], width=1), cornerradius=4),
        hovertemplate="<b>%{y}</b><br>Reviews: %{x:,}<extra></extra>",
    )

    fig.update_layout(
        **_base_layout(
            t,
            xaxis=dict(showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            yaxis=dict(showgrid=False, tickfont=dict(color=t["title_color"], size=12)),
            height=350,
        )
    )

    return fig


def render_compound_score_chart(df: pd.DataFrame) -> go.Figure:
    """Generate histogram of VADER compound scores.

    Args:
        df: Input DataFrame.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "compound_score" not in df.columns:
        return _empty_figure("No Score Data Available", t)

    fig = px.histogram(
        df,
        x="compound_score",
        nbins=40,
        title="<b>VADER Compound Score Distribution</b>",
        labels={"compound_score": "Compound Score", "count": "Review Count"},
        color_discrete_sequence=[t["accent"]],
    )

    fig.add_vline(
        x=0.05,
        line_dash="dash",
        line_color=SENTIMENT_COLORS["Positive"],
        annotation_text="Positive threshold",
        annotation_position="top right",
        annotation_font=dict(color=SENTIMENT_COLORS["Positive"], size=11),
    )
    fig.add_vline(
        x=-0.05,
        line_dash="dash",
        line_color=SENTIMENT_COLORS["Negative"],
        annotation_text="Negative threshold",
        annotation_position="top left",
        annotation_font=dict(color=SENTIMENT_COLORS["Negative"], size=11),
    )

    fig.update_layout(
        **_base_layout(
            t,
            xaxis=dict(range=[-1.05, 1.05], showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            yaxis=dict(showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            height=350,
        )
    )

    return fig


def render_top_games_chart(df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Generate vertical bar chart of top games by review volume.

    Args:
        df: Input DataFrame.
        top_n: Number of top games to display.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "app_name" not in df.columns:
        return _empty_figure("No Game Data Available", t)

    counts = (
        df["app_name"]
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    counts.columns = ["app_name", "count"]

    fig = px.bar(
        counts,
        x="app_name",
        y="count",
        title=f"<b>Top {top_n} Games by Review Volume</b>",
        labels={"app_name": "Game Title", "count": "Total Reviews"},
        color_discrete_sequence=["#5CA8F2"],
    )

    fig.update_traces(
        marker=dict(cornerradius=4),
        hovertemplate="<b>%{x}</b><br>Reviews: %{y:,}<extra></extra>",
    )

    fig.update_layout(
        **_base_layout(
            t,
            margin=dict(l=24, r=24, t=44, b=44),
            xaxis=dict(tickangle=-25, tickfont=dict(color=t["title_color"], size=11)),
            yaxis=dict(showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            height=350,
        )
    )

    return fig


def render_game_sentiment_rankings(df: pd.DataFrame, positive: bool = True, top_n: int = 10, min_reviews: int = 10) -> go.Figure:
    """Generate bar chart ranking top games by positive or negative sentiment percentage.

    Args:
        df: Input DataFrame.
        positive: If True, rank highest positive %; if False, rank highest negative %.
        top_n: Number of games to rank.
        min_reviews: Minimum reviews threshold for a game to qualify.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "app_name" not in df.columns or "sentiment_label" not in df.columns:
        return _empty_figure("Insufficient Data for Rankings", t)

    # Group by app_name and calculate sentiment breakdown
    game_counts = df.groupby("app_name")["sentiment_label"].value_counts().unstack(fill_value=0)
    game_counts["total"] = game_counts.sum(axis=1)

    # Filter by minimum reviews
    qualified = game_counts[game_counts["total"] >= min_reviews].copy()
    if qualified.empty:
        qualified = game_counts.copy()

    target_col = "Positive" if positive else "Negative"
    if target_col not in qualified.columns:
        qualified[target_col] = 0

    qualified["pct"] = (qualified[target_col] / qualified["total"]) * 100.0
    ranked = qualified.sort_values(by="pct", ascending=False).head(top_n).reset_index()

    title_str = f"<b>Top {top_n} Games by Positive Review %</b>" if positive else f"<b>Top {top_n} Games by Negative Review %</b>"
    color_hex = SENTIMENT_COLORS["Positive"] if positive else SENTIMENT_COLORS["Negative"]

    fig = px.bar(
        ranked,
        x="pct",
        y="app_name",
        orientation="h",
        title=title_str,
        labels={"pct": f"{target_col} Review %", "app_name": "Game Title"},
        color_discrete_sequence=[color_hex],
    )

    fig.update_traces(
        marker=dict(cornerradius=4),
        hovertemplate="<b>%{y}</b><br>" + target_col + " Share: %{x:.1f}%<extra></extra>",
    )

    fig.update_layout(
        **_base_layout(
            t,
            xaxis=dict(range=[0, 105], showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            yaxis=dict(autorange="reversed", tickfont=dict(color=t["title_color"], size=11)),
            height=380,
        )
    )

    return fig


def render_topic_sentiment_stacked_bar(df: pd.DataFrame) -> go.Figure:
    """Generate stacked bar chart showing sentiment breakdown across LDA topics.

    Args:
        df: Input DataFrame.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "dominant_topic_label" not in df.columns or "sentiment_label" not in df.columns:
        return _empty_figure("No Topic Sentiment Data Available", t)

    pivot = (
        df.groupby(["dominant_topic_label", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    fig = px.bar(
        pivot,
        y="dominant_topic_label",
        x=["Positive", "Neutral", "Negative"],
        title="<b>Sentiment Breakdown per LDA Topic Cluster</b>",
        labels={"value": "Review Count", "dominant_topic_label": "Topic Category", "variable": "Sentiment"},
        color_discrete_map=SENTIMENT_COLORS,
        orientation="h",
    )

    fig.update_layout(
        **_base_layout(
            t,
            barmode="stack",
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="left", x=0.02, font=dict(color=t["text_color"], size=12)),
            xaxis=dict(showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            yaxis=dict(tickfont=dict(color=t["title_color"], size=11)),
            height=380,
        )
    )

    return fig


def render_topic_confidence_histogram(df: pd.DataFrame) -> go.Figure:
    """Generate histogram of LDA model topic assignment probabilities.

    Args:
        df: Input DataFrame.

    Returns:
        Plotly Figure object.
    """
    t = _tokens()
    if df is None or df.empty or "topic_probability" not in df.columns:
        return _empty_figure("No Topic Probability Data Available", t)

    fig = px.histogram(
        df,
        x="topic_probability",
        nbins=30,
        title="<b>LDA Topic Assignment Confidence Distribution</b>",
        labels={"topic_probability": "Topic Assignment Probability", "count": "Review Count"},
        color_discrete_sequence=[t["accent"]],
    )

    fig.update_layout(
        **_base_layout(
            t,
            xaxis=dict(range=[0, 1.05], showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            yaxis=dict(showgrid=True, gridcolor=t["grid_color"], tickfont=dict(color=t["text_color"])),
            height=350,
        )
    )

    return fig


def render_single_game_sentiment_chart(df: pd.DataFrame, game_name: str) -> go.Figure:
    """Generate sentiment donut chart for a single selected game.

    Args:
        df: Input DataFrame.
        game_name: Selected game title.

    Returns:
        Plotly Figure object.
    """
    game_df = df[df["app_name"] == game_name] if df is not None and not df.empty else None
    return render_sentiment_distribution_chart(game_df)


def render_single_game_topic_chart(df: pd.DataFrame, game_name: str) -> go.Figure:
    """Generate topic bar chart for a single selected game.

    Args:
        df: Input DataFrame.
        game_name: Selected game title.

    Returns:
        Plotly Figure object.
    """
    game_df = df[df["app_name"] == game_name] if df is not None and not df.empty else None
    return render_topic_distribution_chart(game_df, top_n=8)
