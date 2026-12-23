"""Speech-to-text with a Hugging Face Whisper model."""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any

import config
from src.services.audio_service import load_audio
from src.utils.exceptions import InferenceError, ValidationError
from src.utils.helpers import model_load_error, resolve_device

logger = logging.getLogger(__name__)

# One model instance is shared by all browser sessions, so calls take turns.
_inference_lock = Lock()

WHISPER_WINDOW_SECONDS = 30


def load_speech_model(model_id: str = config.SPEECH_MODEL_ID) -> Any:
    """Download (first run only) and load the speech recognition pipeline."""
    try:
        from transformers import pipeline

        return pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=resolve_device(config.DEVICE),
        )
    except Exception as error:
        logger.exception("Could not load speech model %s", model_id)
        raise model_load_error("speech recognition", model_id, error) from error


def transcribe_audio(audio_path: str, *, model: Any | None = None) -> str:
    """Convert the speech in an audio file to text.

    Args:
        audio_path: Path to a WAV, MP3, M4A, FLAC or OGG file.
        model: A pipeline from :func:`load_speech_model`. Pass one to reuse it;
            when omitted, the model is loaded for this call only.

    Raises:
        ValidationError: The audio is unusable or contains no recognizable speech.
        InferenceError: The model failed.
    """
    waveform = load_audio(audio_path)
    recognizer = model or load_speech_model()

    options: dict[str, Any] = {"generate_kwargs": {"task": "transcribe"}}
    if config.SPEECH_LANGUAGE != "auto":
        options["generate_kwargs"]["language"] = config.SPEECH_LANGUAGE
    if len(waveform) > WHISPER_WINDOW_SECONDS * config.WHISPER_SAMPLE_RATE:
        # Whisper sees 30 seconds at a time. Timestamps tell it where to
        # continue, which makes longer recordings work.
        options["return_timestamps"] = True

    try:
        with _inference_lock:
            result = recognizer(
                {"raw": waveform, "sampling_rate": config.WHISPER_SAMPLE_RATE}, **options
            )
    except Exception as error:
        logger.exception("Transcription failed")
        raise InferenceError("The recording could not be transcribed. Please try again.") from error

    text = result["text"].strip()
    if not any(character.isalnum() for character in text):
        raise ValidationError("No speech was recognized. Try again closer to the microphone.")
    return text
