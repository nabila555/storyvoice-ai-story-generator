"""Plotly charts in the StoryVoice theme."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import plotly.graph_objects as go

# Two poles with a neutral gray between them; checked for color blindness.
TONE_COLORS = {"Negative": "#d9683f", "Neutral": "#8f8fa8", "Positive": "#2f8fd0"}
_ACCENT = "#8b6cf0"
_TEXT = "#dcd9f5"


def _horizontal_bars(
    labels: Sequence[str],
    values: Sequence[float],
    texts: Sequence[str],
    colors: str | Sequence[str],
    hover: str,
    axis_max: float,
) -> go.Figure:
    """Build a compact bar chart with a direct label on every bar."""
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            text=texts,
            orientation="h",
            marker={"color": colors, "cornerradius": 4},
            textposition="outside",
            textfont={"color": _TEXT},
            cliponaxis=False,
            hovertemplate=hover + "<extra></extra>",
            width=0.55,
        )
    )
    figure.update_layout(
        height=34 * len(labels) + 16,
        margin={"l": 0, "r": 36, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": _TEXT, "size": 14},
        showlegend=False,
    )
    figure.update_xaxes(visible=False, range=[0, axis_max], fixedrange=True)
    figure.update_yaxes(ticksuffix="  ", fixedrange=True)
    return figure


def sentiment_chart(scores: dict[str, float]) -> go.Figure:
    """Show the probability the model assigned to each tone."""
    labels = list(TONE_COLORS)
    values = [scores[label] for label in labels]
    return _horizontal_bars(
        labels,
        values,
        [f"{value:.0%}" for value in values],
        [TONE_COLORS[label] for label in labels],
        "%{y}: %{x:.1%}",
        axis_max=1.0,
    )


def genre_chart(genres: Sequence[str]) -> go.Figure:
    """Show how many stories exist per genre, most frequent on top."""
    ranked = Counter(genres).most_common()[::-1]  # Plotly draws from the bottom up
    labels, counts = zip(*ranked, strict=True)
    return _horizontal_bars(
        labels, counts, [str(count) for count in counts], _ACCENT, "%{y}: %{x}", max(counts)
    )
