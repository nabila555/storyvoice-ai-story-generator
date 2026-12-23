"""Session state shared by the pages."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st

import config
from src.database.db import LOCAL_OWNER, StoryRepository

# Session state keys of the widgets on the Create Story page.
DEFAULTS = {
    "idea": "",
    "story_title": "",
    "genre": next(iter(config.GENRES)),
    "length": "Short",
    "style": config.DEFAULT_STYLE,
    "creativity": config.DEFAULT_CREATIVITY,
}


def initialize_state() -> None:
    """Set defaults and keep widget values alive while switching pages.

    Streamlit deletes a widget's state when the widget is not drawn. Assigning
    the value to itself on every run marks it as ours and prevents that.
    """
    for key, default in DEFAULTS.items():
        st.session_state[key] = st.session_state.get(key, default)
    st.session_state.setdefault("transcription", "")
    st.session_state.setdefault("analysis", None)  # {"text": ..., "result": ...}
    st.session_state.setdefault("current_story", None)
    st.session_state.setdefault("generate_requested", False)


def get_repository() -> StoryRepository:
    """Return this session's story repository, creating the database if needed."""
    if "repository" not in st.session_state:
        owner = uuid4().hex if config.ISOLATE_SESSIONS else LOCAL_OWNER
        repository = StoryRepository(config.DATABASE_PATH, owner)
        repository.initialize()
        st.session_state.repository = repository
    return st.session_state.repository
