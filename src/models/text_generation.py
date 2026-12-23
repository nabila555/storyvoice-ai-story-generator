"""Story and title generation with an instruction-tuned language model."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any

import config
from src.models.sentiment_analysis import LABELS
from src.utils.exceptions import InferenceError, StoryVoiceError, ValidationError
from src.utils.helpers import (
    fallback_title,
    half_precision_dtype,
    model_load_error,
    resolve_device,
    trim_to_last_sentence,
)
from src.utils.validators import validate_choice, validate_creativity, validate_idea

logger = logging.getLogger(__name__)
_inference_lock = Lock()

Messages = list[dict[str, str]]
TextCallback = Callable[[str], None]

_MIN_STORY_TOKENS = 200
_TITLE_TOKENS = 24
_TITLE_EXCERPT_CHARS = 600  # reading a long prompt is slow on a CPU

_SYSTEM_PROMPT = (
    "You are an award-winning short story writer. You turn rough ideas into original, "
    "complete stories with named characters, concrete sensory details and natural dialogue. "
    "You reply with the story text only: no title, headings, notes or commentary."
)

# Sentiment sets the emotional starting point; the genre still decides the plot.
_TONE_HINTS = {
    "Positive": "warm and hopeful at heart, with a real obstacle to overcome",
    "Neutral": "balanced, letting emotion grow gradually out of events",
    "Negative": "serious and emotionally honest about hardship or fear",
}


@dataclass
class StoryModel:
    """A loaded causal language model together with its tokenizer."""

    model: Any
    tokenizer: Any

    @property
    def context_window(self) -> int:
        """Maximum number of tokens for prompt and output combined."""
        return getattr(self.model.config, "max_position_embeddings", None) or 2_048

    def generate(
        self,
        messages: Messages,
        *,
        max_new_tokens: int,
        temperature: float,
        min_budget: int = 1,
        on_text: TextCallback | None = None,
    ) -> tuple[str, bool]:
        """Generate a reply. Returns the text and whether it hit the token limit."""
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        prompt_length = inputs["input_ids"].shape[-1]

        # Prompt and output share one context window, so shrink the budget if
        # needed and refuse only when no useful story would fit.
        budget = min(max_new_tokens, self.context_window - prompt_length)
        if budget < min_budget:
            raise ValidationError(
                "This idea is too long for the selected story model. Please shorten it."
            )

        with _inference_lock, torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=budget,
                do_sample=True,  # sample, so that regenerating gives a new story
                temperature=temperature,
                top_p=0.92,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                streamer=_make_streamer(self.tokenizer, on_text) if on_text else None,
            )
        new_tokens = output[0][prompt_length:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, len(new_tokens) >= budget


def _make_streamer(tokenizer: Any, on_text: TextCallback) -> Any:
    """Create a streamer that reports the text so far while it is generated."""
    from transformers import TextStreamer

    class CallbackStreamer(TextStreamer):
        """Send accumulated text to a callback instead of printing it."""

        def __init__(self) -> None:
            super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
            self._text = ""

        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            self._text += text
            on_text(self._text)

    return CallbackStreamer()


def load_story_model(model_id: str = config.STORY_MODEL_ID) -> StoryModel:
    """Download (first run only) and load the story model and tokenizer."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = resolve_device(config.DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if not tokenizer.chat_template:
            raise ValueError("The story model must be an instruction-tuned chat model.")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=half_precision_dtype(device))
        return StoryModel(model=model.to(device).eval(), tokenizer=tokenizer)
    except Exception as error:
        logger.exception("Could not load story model %s", model_id)
        raise model_load_error("story generation", model_id, error) from error


def build_story_prompt(
    text: str, genre: str, length: str, sentiment: str, style: str = config.DEFAULT_STYLE
) -> Messages:
    """Combine the idea and all settings into chat messages for the model."""
    low, high = config.LENGTH_PRESETS[length].word_range
    style_line = config.WRITING_STYLES[style] or "whatever suits the genre best"
    request = f"""Write a {genre.lower()} story of {low} to {high} words based on this idea:

<idea>
{text}
</idea>

Genre: {genre} ({config.GENRES[genre]})
Emotional tone of the idea: {sentiment} ({_TONE_HINTS[sentiment]})
Length: {length} ({low} to {high} words)
Writing style: {style_line}

Structure the story in flowing paragraphs:
1. Beginning: open in the middle of a specific moment and introduce the main character.
2. Middle: raise the stakes with a complication that forces a choice.
3. Ending: resolve the conflict with a clear, memorable final scene.

Expand the idea with new events and details. Do not repeat the idea's wording back."""
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": request},
    ]


def _remove_echo(story: str, idea: str) -> str:
    """Drop the first paragraph if the model merely copied the idea."""
    first, separator, rest = story.partition("\n\n")
    if separator and first.strip(" \"'.").casefold() == idea.strip(" \"'.").casefold():
        return rest.strip()
    return story


def generate_story(
    text: str,
    genre: str,
    length: str,
    sentiment: str,
    *,
    style: str = config.DEFAULT_STYLE,
    creativity: float = config.DEFAULT_CREATIVITY,
    model: StoryModel | None = None,
    on_text: TextCallback | None = None,
) -> str:
    """Write a story from an idea.

    Args:
        text: The user's story idea.
        genre: A key of ``config.GENRES``.
        length: A key of ``config.LENGTH_PRESETS``.
        sentiment: ``Positive``, ``Neutral`` or ``Negative``.
        style: A key of ``config.WRITING_STYLES``.
        creativity: Sampling temperature. Higher is more surprising, less coherent.
        model: A model from :func:`load_story_model`. Pass one to reuse it; when
            omitted, the model is loaded for this call only.
        on_text: Called with the story so far each time new text is available.

    Raises:
        ValidationError: An argument is invalid.
        InferenceError: The model failed or returned nothing.
    """
    idea = validate_idea(text)
    validate_choice(genre, config.GENRES, "genre")
    validate_choice(length, config.LENGTH_PRESETS, "length")
    validate_choice(sentiment, LABELS, "sentiment")
    validate_choice(style, config.WRITING_STYLES, "writing style")
    validate_creativity(creativity)

    writer = model or load_story_model()
    try:
        story, was_cut_off = writer.generate(
            build_story_prompt(idea, genre, length, sentiment, style),
            max_new_tokens=config.LENGTH_PRESETS[length].max_new_tokens,
            min_budget=_MIN_STORY_TOKENS,
            temperature=creativity,
            on_text=on_text,
        )
    except StoryVoiceError:
        raise
    except Exception as error:
        logger.exception("Story generation failed")
        raise InferenceError(
            "The story could not be generated. If this keeps happening, choose a "
            "shorter length or a smaller model."
        ) from error

    story = _remove_echo(story, idea)
    if was_cut_off:
        story = trim_to_last_sentence(story)
    if not story:
        raise InferenceError("The model returned an empty story. Please try again.")
    return story


def _clean_title(raw_title: str) -> str:
    """Reduce a model reply to a bare, single-line title."""
    line = next((line for line in raw_title.splitlines() if line.strip()), "")
    line = line.strip(" *#\"'“”")
    if line.lower().startswith("title:"):
        line = line[len("title:") :]
    return line.strip(" *#\"'“”.").strip()


def generate_title(story: str, genre: str, idea: str, *, model: StoryModel | None = None) -> str:
    """Name a finished story, falling back to the idea if the model fails.

    A missing title should never cost the user their story, so this function
    does not raise on generation errors.
    """
    messages = [
        {"role": "system", "content": "You name short stories. Reply with the title only."},
        {
            "role": "user",
            "content": f"Give this {genre.lower()} story an evocative title of two to six words."
            f"\n\n{story[:_TITLE_EXCERPT_CHARS]}",
        },
    ]
    try:
        writer = model or load_story_model()
        raw_title, _ = writer.generate(messages, max_new_tokens=_TITLE_TOKENS, temperature=0.7)
        title = _clean_title(raw_title)
    except Exception:
        logger.exception("Title generation failed; using a fallback title")
        title = ""
    return title if 0 < len(title) <= config.MAX_TITLE_CHARS else fallback_title(idea)
