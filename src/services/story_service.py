"""The StoryVoice workflow: audio -> text -> sentiment -> story -> library.

This module knows the order of the steps but nothing about Streamlit, so the
same workflow could be used from a command line tool or a web API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config
from src.database.db import Story, StoryRepository
from src.models.speech_to_text import transcribe_audio
from src.models.text_generation import (
    StoryModel,
    TextCallback,
    generate_story,
    generate_title,
)
from src.services.audio_service import temporary_audio_file
from src.utils.validators import validate_idea


@dataclass(frozen=True)
class StoryRequest:
    """Everything the user chose for one story."""

    idea: str
    genre: str
    length: str
    style: str = config.DEFAULT_STYLE
    creativity: float = config.DEFAULT_CREATIVITY
    title: str = ""  # blank means "let the model name it"
    transcription: str = ""


def transcribe_upload(filename: str, data: bytes, *, model: Any | None = None) -> str:
    """Transcribe uploaded audio bytes without keeping the audio."""
    with temporary_audio_file(filename, data) as path:
        return transcribe_audio(path, model=model)


def create_story(
    request: StoryRequest,
    sentiment: dict[str, Any],
    repository: StoryRepository,
    *,
    model: StoryModel | None = None,
    on_text: TextCallback | None = None,
) -> Story:
    """Generate a story, name it, save it and return the saved version.

    Args:
        request: The user's idea and settings.
        sentiment: Result of ``analyze_sentiment`` for the same idea.
        repository: Where to save the story.
        model: A loaded story model to reuse.
        on_text: Receives the partial story while it is being written.
    """
    idea = validate_idea(request.idea)
    text = generate_story(
        idea,
        request.genre,
        request.length,
        sentiment["label"],
        style=request.style,
        creativity=request.creativity,
        model=model,
        on_text=on_text,
    )
    title = request.title.strip()[: config.MAX_TITLE_CHARS] or generate_title(
        text, request.genre, idea, model=model
    )
    story = Story(
        title=title,
        idea=idea,
        transcription=request.transcription,
        sentiment=sentiment["label"],
        confidence=sentiment["confidence"],
        genre=request.genre,
        length=request.length,
        style=request.style,
        story=text,
    )
    story_id = repository.save(story)
    return repository.get(story_id) or story
