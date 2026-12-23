"""Small helpers shared by several modules."""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING

from src.utils.exceptions import ModelLoadError

if TYPE_CHECKING:
    import torch

_SENTENCE_END = re.compile(r"[.!?…][\"'”’)*]*(?=\s|$)")


def resolve_device(preference: str = "auto") -> str:
    """Return the torch device to use: ``cuda``, ``mps`` or ``cpu``.

    An explicit preference is honoured only if that hardware is available, so a
    configuration copied from a GPU machine still works on a CPU-only one.
    """
    import torch

    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if available.get(preference, False):
        return preference
    return next(name for name, usable in available.items() if usable)


def half_precision_dtype(device: str) -> torch.dtype:
    """Return the 16-bit type for large models, halving their memory use.

    Older GPUs lack bfloat16 support and get float16 instead. CPUs run
    bfloat16 but handle float16 poorly.
    """
    import torch

    if device == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def model_load_error(task: str, model_id: str, error: Exception) -> ModelLoadError:
    """Build a consistent, actionable error for a model that failed to load."""
    return ModelLoadError(
        f"The {task} model '{model_id}' could not be loaded. Check your internet "
        "connection (the first run downloads the model), free disk space and memory, "
        f"and the model ID in your configuration. Details: {type(error).__name__}"
    )


def word_count(text: str) -> int:
    """Count whitespace-separated words."""
    return len(text.split())


def trim_to_last_sentence(text: str) -> str:
    """Drop an unfinished final sentence, if at least one complete one exists."""
    text = text.strip()
    matches = list(_SENTENCE_END.finditer(text))
    return text[: matches[-1].end()] if matches else text


def fallback_title(idea: str, max_words: int = 6) -> str:
    """Create a simple title from the first words of the idea."""
    words = idea.split()[:max_words]
    title = " ".join(words).strip(" .,!?;:\"'")
    return title[:1].upper() + title[1:] if title else "Untitled story"


def safe_filename(title: str) -> str:
    """Turn a story title into a portable ``.txt`` file name."""
    slug = re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-_")
    return f"{slug[:60] or 'story'}.txt"


def format_timestamp(iso_timestamp: str) -> str:
    """Format a stored UTC timestamp in the server's local time zone."""
    return datetime.fromisoformat(iso_timestamp).astimezone().strftime("%d %b %Y, %H:%M")
