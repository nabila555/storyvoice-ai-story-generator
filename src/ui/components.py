"""Reusable pieces of the interface.

Story text and titles come from users and models, so everything that goes into
custom HTML is escaped first.
"""

from __future__ import annotations

from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

from src.database.db import Story
from src.ui.charts import TONE_COLORS, sentiment_chart
from src.utils.helpers import format_timestamp, safe_filename, word_count

_TONE_SYMBOLS = {"Negative": "▼", "Neutral": "●", "Positive": "▲"}
_EXCERPT_CHARS = 180

SENTIMENT_NOTE = (
    "This is an approximate classification of the text. It does not reliably measure "
    "how a person actually feels."
)

_COPY_JS = """
export default function ({ data, parentElement }) {
  const button = parentElement.querySelector("button");
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(data);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    setTimeout(() => { button.textContent = "Copy story"; }, 1800);
  };
}
"""
_COPY_CSS = """
button {
  font: inherit; color: var(--st-text-color); cursor: pointer;
  background: transparent; font-size: 0.875rem;
  border: 1px solid var(--st-border-color); border-radius: var(--st-button-radius);
  min-height: 2.5rem; padding: 0.25rem 0.75rem; white-space: nowrap;
}
button:hover { border-color: var(--st-primary-color); color: var(--st-primary-color); }
button:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
"""


@lru_cache(maxsize=1)
def _stylesheet() -> str:
    return (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")


def apply_styles() -> None:
    """Add the custom stylesheet to the current page."""
    st.html(f"<style>{_stylesheet()}</style>")


def _paragraphs(text: str) -> str:
    """Convert plain text to escaped HTML paragraphs."""
    return "".join(f"<p>{escape(line)}</p>" for line in text.splitlines() if line.strip())


def partial_story_html(text: str) -> str:
    """HTML for a story that is still being written."""
    return f'<div class="sv-story">{_paragraphs(text)}</div>'


def _story_details(story: Story) -> str:
    parts = [story.genre, f"{word_count(story.story)} words", f"{story.sentiment} tone"]
    return " · ".join([*parts, format_timestamp(story.created_at)])


def show_story(story: Story) -> None:
    """Display a complete story."""
    st.html(
        f'<article class="sv-story"><h2>{escape(story.title)}</h2>'
        f'<p class="sv-meta">{escape(_story_details(story))}</p>'
        f"{_paragraphs(story.story)}</article>"
    )


def show_story_entry(story: Story) -> None:
    """Display the summary of a story for the library list."""
    excerpt = " ".join(story.story.split())
    if len(excerpt) > _EXCERPT_CHARS:
        excerpt = excerpt[:_EXCERPT_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:.-") + "…"
    st.html(
        f'<div class="sv-entry"><h3>{escape(story.title)}</h3>'
        f'<p class="sv-meta">{escape(_story_details(story))}</p><p>{escape(excerpt)}</p></div>'
    )


def copy_button(story: Story, key: str) -> None:
    """Button that copies the title and story in the browser."""
    component = st.components.v2.component(
        "storyvoice_copy",
        html="<button type='button'>Copy story</button>",
        css=_COPY_CSS,
        js=_COPY_JS,
    )
    component(data=story_as_text(story), key=key, width="content")


def story_as_text(story: Story) -> str:
    """Plain-text version used for copying and downloading."""
    return f"{story.title}\n\n{story.story}\n"


def download_button(story: Story, key: str) -> None:
    """Button that downloads the story as a TXT file."""
    st.download_button(
        "Download TXT",
        # The byte order mark lets older Windows editors detect UTF-8.
        data=story_as_text(story).encode("utf-8-sig"),
        file_name=safe_filename(story.title),
        mime="text/plain",
        key=key,
        on_click="ignore",
    )


def show_sentiment(result: dict[str, Any]) -> None:
    """Display the detected tone, its confidence and the full distribution."""
    label = result["label"]
    summary, chart = st.columns([1, 1], gap="large", vertical_alignment="center")
    summary.html(
        f'<div class="sv-tone" style="--tone: {TONE_COLORS[label]}">'
        f"<strong>{_TONE_SYMBOLS[label]} {label}</strong>"
        f"<span>{result['confidence']:.0%} confidence</span>"
        f"<p>{escape(result['explanation'])}</p></div>"
    )
    chart.plotly_chart(
        sentiment_chart(result["scores"]), config={"displayModeBar": False}, key="tone_chart"
    )
    st.caption(SENTIMENT_NOTE)


def card_grid(cards: list[tuple[str, str, str]]) -> None:
    """Display cards given as (title, text, small print) tuples."""
    items = "".join(
        f'<div class="sv-card"><h3>{escape(title)}</h3><p>{escape(text)}</p>'
        + (f'<p class="sv-model">{escape(note)}</p>' if note else "")
        + "</div>"
        for title, text, note in cards
    )
    st.html(f'<div class="sv-grid">{items}</div>')
