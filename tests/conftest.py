"""Shared fixtures. Fake models replace every Hugging Face call.

The environment is set before ``config`` is imported, so tests never touch the
real story database or a developer's .env settings, and any accidental attempt
to download a model fails instead of silently using the network.
"""

import io
import os
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["STORYVOICE_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.db")
os.environ["STORYVOICE_ISOLATE_SESSIONS"] = "false"
os.environ["STORYVOICE_SPEECH_LANGUAGE"] = "en"

import av
import numpy as np
import pytest
import soundfile as sf

from src.database.db import Story, StoryRepository

PLAN_TEXT = "Hero: Mara, the lighthouse keeper.\nProblem: She receives a mysterious letter."
STORY_TEXT = "Mara lit the lamp.\n\nThe sea answered her.\n\nShe finally went home."


class FakeStoryModel:
    """Stands in for StoryModel and records what it was asked."""

    def __init__(self, replies=(PLAN_TEXT, STORY_TEXT, "The Last Lamp"), cut_off=False):
        self.replies = list(replies)
        self.cut_off = cut_off
        self.calls = []

    def generate(self, messages, *, on_text=None, **options):
        self.calls.append({"messages": messages, **options})
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if on_text:
            on_text(reply)
        return reply, self.cut_off


class FakePipeline:
    """Stands in for a transformers pipeline and returns a fixed result."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, inputs, **options):
        self.calls.append((inputs, options))
        return self.result


def make_audio(seconds=1.0, rate=16_000, channels=1, amplitude=0.3, fmt="WAV"):
    """Return an encoded sine tone as bytes."""
    time = np.arange(int(seconds * rate)) / rate
    tone = amplitude * np.sin(2 * np.pi * 220 * time)
    buffer = io.BytesIO()
    sf.write(buffer, np.column_stack([tone] * channels), rate, format=fmt)
    return buffer.getvalue()


def make_m4a(seconds=1.0, rate=44_100):
    """Return a sine tone encoded as M4A, like a phone recording."""
    time = np.arange(int(seconds * rate)) / rate
    tone = (0.3 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="ipod") as container:
        stream = container.add_stream("aac", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(tone[np.newaxis], format="fltp", layout="mono")
        frame.sample_rate = rate
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return buffer.getvalue()


@pytest.fixture
def sentiment_pipeline():
    return FakePipeline(
        [
            [
                {"label": "negative", "score": 0.7},
                {"label": "neutral", "score": 0.2},
                {"label": "positive", "score": 0.1},
            ]
        ]
    )


@pytest.fixture
def repository(tmp_path):
    repo = StoryRepository(tmp_path / "nested" / "stories.db")
    repo.initialize()
    return repo


@pytest.fixture
def make_story():
    def _make(**changes):
        values = {
            "title": "The Last Lamp",
            "idea": "a lighthouse keeper gets a letter",
            "transcription": "a light house keeper gets a letter",
            "sentiment": "Neutral",
            "confidence": 0.8,
            "genre": "Mystery",
            "length": "Short",
            "style": "Poetic",
            "story": STORY_TEXT,
        }
        return Story(**{**values, **changes})

    return _make
