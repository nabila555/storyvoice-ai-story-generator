"""Streamlit-cached model loaders.

``st.cache_resource`` keeps one copy of each model in memory for the whole
server. Because every loader is only called when its result is needed, opening
the app does not load any model.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

import config
from src.models.sentiment_analysis import load_sentiment_model
from src.models.speech_to_text import load_speech_model
from src.models.text_generation import StoryModel, load_story_model

_FIRST_RUN_NOTE = "The first run downloads it, which can take several minutes."


@st.cache_resource(show_spinner=f"Loading the speech model. {_FIRST_RUN_NOTE}")
def get_speech_model(model_id: str = config.SPEECH_MODEL_ID) -> Any:
    """Return the shared speech recognition pipeline."""
    return load_speech_model(model_id)


@st.cache_resource(show_spinner=f"Loading the sentiment model. {_FIRST_RUN_NOTE}")
def get_sentiment_model(model_id: str = config.SENTIMENT_MODEL_ID) -> Any:
    """Return the shared sentiment pipeline."""
    return load_sentiment_model(model_id)


@st.cache_resource(show_spinner=f"Loading the story model. {_FIRST_RUN_NOTE}")
def get_story_model(model_id: str = config.STORY_MODEL_ID) -> StoryModel:
    """Return the shared story model."""
    return load_story_model(model_id)
