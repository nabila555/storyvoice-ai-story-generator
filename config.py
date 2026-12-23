"""Central configuration for StoryVoice.

Every tunable value lives here so that models or limits can be changed without
touching application logic. Values marked "env" can be overridden through
environment variables or a local ``.env`` file (see ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

APP_NAME = "StoryVoice"
APP_SUBTITLE = "AI Story Generator"
TAGLINE = "Speak an idea. Discover a story."


def _env(name: str, default: str) -> str:
    """Return an environment variable, treating blank values as unset."""
    return os.getenv(name, "").strip() or default


def _env_bool(name: str, default: bool) -> bool:
    """Return an environment variable interpreted as a boolean."""
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


# --- Models (env) -----------------------------------------------------------
SPEECH_MODEL_ID = _env("STORYVOICE_SPEECH_MODEL", "openai/whisper-base")
SENTIMENT_MODEL_ID = _env(
    "STORYVOICE_SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"
)
STORY_MODEL_ID = _env("STORYVOICE_STORY_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

# Language spoken in the recordings ("en", "fr", ...) or "auto" to detect it.
# English is the default because the sentiment and story steps expect English.
SPEECH_LANGUAGE = _env("STORYVOICE_SPEECH_LANGUAGE", "en")

# "auto" picks CUDA, then Apple MPS, then CPU.
DEVICE = _env("STORYVOICE_DEVICE", "auto")

# --- Storage (env) ----------------------------------------------------------
DATABASE_PATH = Path(_env("STORYVOICE_DB_PATH", str(PROJECT_ROOT / "data" / "stories.db")))

# On a public deployment all visitors share one server. When enabled, each
# browser session only sees the stories it created itself.
ISOLATE_SESSIONS = _env_bool("STORYVOICE_ISOLATE_SESSIONS", False)

# --- Audio limits -----------------------------------------------------------
SUPPORTED_AUDIO_EXTENSIONS = ("wav", "mp3", "m4a", "flac", "ogg")
MAX_AUDIO_MB = 25  # keep in sync with server.maxUploadSize in .streamlit/config.toml
MIN_AUDIO_SECONDS = 0.5
MAX_AUDIO_SECONDS = 300
SILENCE_RMS_THRESHOLD = 0.001  # below this a recording is treated as silent
WHISPER_SAMPLE_RATE = 16_000

# --- Text limits ------------------------------------------------------------
MIN_IDEA_WORDS = 3
MAX_IDEA_CHARS = 1_500
MAX_TITLE_CHARS = 80


# --- Story options ----------------------------------------------------------
@dataclass(frozen=True)
class LengthPreset:
    """Target size of a story and the token budget that allows for it."""

    word_range: tuple[int, int]
    max_new_tokens: int
    scope: str  # how much plot fits; small models follow this better than a word count

    @property
    def description(self) -> str:
        """Human-readable word range, e.g. ``250-550 words``."""
        return f"{self.word_range[0]}-{self.word_range[1]} words"


# Budgets are generous (roughly 1.4 tokens per English word plus headroom) so
# the model can reach its ending instead of being cut off.
LENGTH_PRESETS: dict[str, LengthPreset] = {
    "Short": LengthPreset((250, 550), 750, "one continuous episode with a quick build-up"),
    "Medium": LengthPreset(
        (450, 700), 1_050, "continuous prose that moves through three connected moments"
    ),
    "Long": LengthPreset(
        (700, 1_000), 1_700, "continuous prose that moves through five connected moments"
    ),
}

# Each genre carries a hint that steers the model toward its conventions.
GENRES: dict[str, str] = {
    "Fantasy": "magic with a cost, vivid places and a sense of wonder",
    "Horror": "slow-building dread, unsettling details and a chilling turn",
    "Mystery": "a puzzling question, fair clues and a satisfying reveal",
    "Romance": "emotional tension, meaningful gestures and genuine connection",
    "Adventure": "a clear goal, physical danger and brave decisions",
    "Science Fiction": "one plausible invention or discovery and its human consequences",
    "Comedy": "escalating misunderstandings, witty dialogue and a funny payoff",
    "Inspirational": "an honest struggle, a turning point and earned hope",
}

DEFAULT_STYLE = "No preference"
WRITING_STYLES: dict[str, str] = {
    DEFAULT_STYLE: "",
    "Fairy tale": "a timeless fairy tale narrator",
    "First person": "first-person narration by the main character",
    "Dialogue-driven": "scenes carried mostly by dialogue",
    "Poetic": "lyrical prose with rich imagery",
    "Minimalist": "short, plain sentences and understatement",
    "Suspenseful": "tight pacing with tension in every scene",
}

# Creativity maps to sampling temperature.
MIN_CREATIVITY = 0.3
MAX_CREATIVITY = 1.2
DEFAULT_CREATIVITY = 0.6  # small models lose the plot at higher values
