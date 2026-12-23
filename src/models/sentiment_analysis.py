"""Three-class sentiment analysis with a pretrained RoBERTa classifier."""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any

import config
from src.utils.exceptions import InferenceError
from src.utils.helpers import model_load_error, resolve_device
from src.utils.validators import validate_text

logger = logging.getLogger(__name__)
_inference_lock = Lock()

LABELS = ("Negative", "Neutral", "Positive")

# Some checkpoints return generic names instead of words.
_LABEL_ALIASES = {"label_0": "Negative", "label_1": "Neutral", "label_2": "Positive"}

_EXPLANATIONS = {
    "Positive": "The wording leans hopeful, warm or joyful.",
    "Neutral": "The wording is mostly descriptive, without a strong emotional pull.",
    "Negative": "The wording leans dark, sad or tense.",
}

# RoBERTa accepts 512 tokens; longer ideas are truncated.
_MAX_TOKENS = 512


def load_sentiment_model(model_id: str = config.SENTIMENT_MODEL_ID) -> Any:
    """Download (first run only) and load the text classification pipeline."""
    try:
        from transformers import pipeline

        return pipeline("text-classification", model=model_id, device=resolve_device(config.DEVICE))
    except Exception as error:
        logger.exception("Could not load sentiment model %s", model_id)
        raise model_load_error("sentiment analysis", model_id, error) from error


def _normalize_label(raw_label: str) -> str:
    """Map a model-specific label to Positive, Neutral or Negative."""
    label = _LABEL_ALIASES.get(raw_label.lower(), raw_label.capitalize())
    if label not in LABELS:
        raise ValueError(f"Unexpected sentiment label: {raw_label}")
    return label


def _explain(label: str, confidence: float) -> str:
    """Describe the result in one or two plain sentences."""
    explanation = _EXPLANATIONS[label]
    if confidence < 0.6:
        explanation += " The model is not very sure, so the tone may be mixed."
    return explanation


def analyze_sentiment(text: str, *, model: Any | None = None) -> dict[str, Any]:
    """Classify the emotional tone of a text.

    The result describes the *wording*, not how the writer actually feels.

    Args:
        text: The text to classify.
        model: A pipeline from :func:`load_sentiment_model`. Pass one to reuse
            it; when omitted, the model is loaded for this call only.

    Returns:
        ``label`` (str), ``confidence`` (0-1), ``explanation`` (str) and
        ``scores`` (probability of every label).
    """
    cleaned = validate_text(text)
    classifier = model or load_sentiment_model()
    try:
        with _inference_lock:
            # top_k=None returns all classes instead of only the winner. The
            # input is a list, so the output is a list with one entry per text.
            predictions = classifier([cleaned], top_k=None, truncation=True, max_length=_MAX_TOKENS)
        found = {_normalize_label(item["label"]): float(item["score"]) for item in predictions[0]}
        scores = {label: found.get(label, 0.0) for label in LABELS}
        label = max(scores, key=scores.__getitem__)
    except Exception as error:
        logger.exception("Sentiment analysis failed")
        raise InferenceError("The tone of the text could not be analyzed.") from error

    return {
        "label": label,
        "confidence": scores[label],
        "explanation": _explain(label, scores[label]),
        "scores": scores,
    }
