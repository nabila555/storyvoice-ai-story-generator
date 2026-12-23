"""Validation of user input before it reaches a model."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import config
from src.utils.exceptions import ValidationError


def validate_text(text: str) -> str:
    """Return stripped text, or raise if it is empty."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValidationError("Please enter some text first.")
    return cleaned


def validate_idea(text: str) -> str:
    """Return a cleaned story idea that is neither too short nor too long."""
    cleaned = validate_text(text)
    if len(cleaned.split()) < config.MIN_IDEA_WORDS:
        raise ValidationError(
            f"Your idea is very short. Use at least {config.MIN_IDEA_WORDS} words."
        )
    if len(cleaned) > config.MAX_IDEA_CHARS:
        raise ValidationError(
            f"Your idea has {len(cleaned):,} characters. "
            f"Shorten it to {config.MAX_IDEA_CHARS:,} or fewer."
        )
    return cleaned


def validate_choice(value: str, options: Collection[str], name: str) -> str:
    """Return ``value`` if it is one of ``options``."""
    if value not in options:
        raise ValidationError(f"Unknown {name} '{value}'. Choose one of: {', '.join(options)}.")
    return value


def validate_creativity(value: float) -> float:
    """Return the creativity setting if it is within the allowed range."""
    if not config.MIN_CREATIVITY <= value <= config.MAX_CREATIVITY:
        raise ValidationError(
            f"Creativity must be between {config.MIN_CREATIVITY} and {config.MAX_CREATIVITY}."
        )
    return value


def validate_audio_upload(filename: str, data: bytes) -> str:
    """Check an upload's extension and size. Returns the lowercase extension.

    This is a cheap first gate. The content itself is verified when the file is
    decoded, because an extension proves nothing about what is inside.
    """
    extension = Path(filename or "").suffix.lower().lstrip(".")
    if extension not in config.SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(ext.upper() for ext in config.SUPPORTED_AUDIO_EXTENSIONS)
        raise ValidationError(f"This audio format is not supported. Use {supported}.")
    if not data:
        raise ValidationError("The audio file is empty. Record or upload it again.")
    if len(data) > config.MAX_AUDIO_MB * 1024 * 1024:
        raise ValidationError(f"The audio file is larger than {config.MAX_AUDIO_MB} MB.")
    return extension
