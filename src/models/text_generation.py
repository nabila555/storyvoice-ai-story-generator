"""Story and title generation with an instruction-tuned language model.

A story is written in two steps. The model first plans the character, conflict
and ending in a few lines, then writes the story from that plan. Small models
lose track of the plot when they have to invent and write at the same time.
"""

from __future__ import annotations

import logging
import re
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
_PLAN_TOKENS = 180
_PLAN_TEMPERATURE = 0.3  # planning needs logic more than surprise
_PLAN_ATTEMPTS = 3
_PLAN_MIN_OVERLAP = 0.6  # share of the idea's key words a plan must contain
_TOKENS_PER_WORD = 1.3  # rough average for English prose
_TITLE_TOKENS = 24
_TITLE_EXCERPT_CHARS = 400  # reading a long prompt is slow on a CPU

_PLAN_SYSTEM_PROMPT = (
    "You are a careful story editor. You plan short stories in which every event has a cause "
    "and the ending follows from the main character's choice."
)
_STORY_SYSTEM_PROMPT = (
    "You are a skilled short story writer. You write clear, natural prose and follow the given "
    "plan faithfully. You reply with the story text only: no title, headings or comments."
)

# Section headings that the model sometimes adds despite the instructions, such as
# "### Scene 1: The Bakery" or "**The Event**" on a line of their own.
_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t].*|\*\*[^*\n]{1,80}\*\*"
    r"|(?:scene|chapter|part)[ \t]+(?:\d+|one|two|three|four|five)\b[^.!?\n]{0,60})[ \t]*$\n*",
    re.IGNORECASE | re.MULTILINE,
)

# Words that say little about the content of an idea.
_COMMON_WORDS = frozenset(
    re.findall(
        r"\w+",
        """about after again also around because before being could does from have having into
        just makes only other should some someone something that their them then there they this
        what when where which while will with without would years your finds discovers""",
    )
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
        min_new_tokens: int = 0,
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
                min_new_tokens=min(min_new_tokens, budget),  # do not stop too early
                do_sample=True,  # sample, so that regenerating gives a new story
                temperature=temperature,
                top_p=0.92,
                min_p=0.05,  # skip words that are far less likely than the best one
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


def _plan_request(text: str, genre: str) -> str:
    """Word the planning task. Also used for the worked example."""
    return f"""Plan a {genre.lower()} short story in six lines:
Hero, Setting, Problem, Reason, Choice, Ending.
The hero is the one the idea is about. Everything the idea says stays true.
Characters who have died cannot make choices.

Idea: {text}"""


# Small models copy an example far more reliably than they follow rules. The
# unusual hero shows that the main character must come from the idea.
_EXAMPLE_REQUEST = _plan_request(
    "A scarecrow is afraid of the crows it has to frighten.", "Fantasy"
)
_EXAMPLE_PLAN = """\
Hero: Barnaby, the scarecrow, who is gentle and afraid of crows.
Setting: a wheat field in the last week before harvest.
Problem: The crows are eating the wheat, and a scarecrow that frightens nobody gets burned.
Reason: Barnaby is stuffed with feathers from an old nest and feels that crows are family.
Choice: Barnaby admits his fear to the crows and offers them the fallen grain.
Ending: The crows guard the field in return, and the farmer keeps Barnaby for good."""


def build_plan_prompt(text: str, genre: str) -> Messages:
    """Ask for a short plan that settles the plot before any prose is written."""
    return [
        {"role": "system", "content": _PLAN_SYSTEM_PROMPT},
        {"role": "user", "content": _EXAMPLE_REQUEST},
        {"role": "assistant", "content": _EXAMPLE_PLAN},
        {"role": "user", "content": _plan_request(text, genre)},
    ]


def build_story_prompt(
    text: str,
    genre: str,
    length: str,
    sentiment: str,
    style: str = config.DEFAULT_STYLE,
    plan: str = "",
) -> Messages:
    """Combine the idea, the plan and all settings into chat messages."""
    preset = config.LENGTH_PRESETS[length]
    # Small models overshoot a range, so ask for its lower end. The minimum is
    # enforced during generation.
    target_words = preset.word_range[0]
    style_line = config.WRITING_STYLES[style] or "whatever suits the genre best"
    plan_block = f"\n\nFollow this plan:\n{plan}" if plan else ""
    # The idea and plan come last because small models remember the end of a
    # prompt best.
    request = f"""Write a complete {genre.lower()} story of about {target_words} words.
Tell it as {preset.scope}.

Genre: {genre} ({config.GENRES[genre]})
Emotional tone: {sentiment} ({_TONE_HINTS[sentiment]})
Writing style: {style_line}

- Beginning: introduce the hero by name, the place, and what the hero wants.
- Middle: the problem grows step by step, and each event causes the next.
- Ending: the hero's choice settles the problem, and nothing is left unexplained.
- Use only the characters in the idea and plan. Characters who have died
  cannot speak or act, unless the idea says so.
- Use natural dialogue and a few fresh, concrete details. Never repeat a description.

The story is about this idea: {text}{plan_block}"""
    return [
        {"role": "system", "content": _STORY_SYSTEM_PROMPT},
        {"role": "user", "content": request},
    ]


def _key_words(text: str) -> set[str]:
    """Return shortened content words, so that "clocks" also matches "clock"."""
    words = re.findall(r"[^\W\d_]{4,}", text.lower())
    return {word[:5].rstrip("s") for word in words if word not in _COMMON_WORDS}


def _overlap(idea: str, plan: str) -> float:
    """Return the share of the idea's key words that the plan mentions."""
    expected = _key_words(idea)
    return len(expected & _key_words(plan)) / len(expected) if expected else 1.0


def _plan_story(writer: StoryModel, idea: str, genre: str) -> str:
    """Return the plan that stays closest to the idea.

    Small models sometimes plan a different story. Counting shared key words is
    a simple check that catches this, and a new attempt usually fixes it.
    """
    best_plan, best_overlap = "", 0.0
    for attempt in range(1, _PLAN_ATTEMPTS + 1):
        plan, was_cut_off = writer.generate(
            build_plan_prompt(idea, genre),
            max_new_tokens=_PLAN_TOKENS,
            temperature=_PLAN_TEMPERATURE * attempt,  # explore more after a miss
        )
        if was_cut_off:
            plan = trim_to_last_sentence(plan)
        overlap = _overlap(idea, plan)
        logger.debug("Plan %d keeps %.0f%% of the idea:\n%s", attempt, overlap * 100, plan)
        if overlap > best_overlap:
            best_plan, best_overlap = plan, overlap
        if best_overlap >= _PLAN_MIN_OVERLAP:
            break
    return best_plan


def _remove_headings(story: str) -> str:
    """Drop section headings, so that the story reads as continuous prose."""
    return _HEADING.sub("", story).strip()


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

    preset = config.LENGTH_PRESETS[length]
    writer = model or load_story_model()
    try:
        plan = _plan_story(writer, idea, genre)
        story, was_cut_off = writer.generate(
            build_story_prompt(idea, genre, length, sentiment, style, plan),
            max_new_tokens=preset.max_new_tokens,
            min_budget=_MIN_STORY_TOKENS,
            min_new_tokens=int(preset.word_range[0] * _TOKENS_PER_WORD),
            temperature=creativity,
            on_text=(lambda partial: on_text(_remove_headings(partial))) if on_text else None,
        )
    except StoryVoiceError:
        raise
    except Exception as error:
        logger.exception("Story generation failed")
        raise InferenceError(
            "The story could not be generated. If this keeps happening, choose a "
            "shorter length or a smaller model."
        ) from error

    story = _remove_echo(_remove_headings(story), idea)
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
    # The opening shows what the story is about, the ending what it means.
    excerpt = story
    if len(story) > 2 * _TITLE_EXCERPT_CHARS:
        excerpt = f"{story[:_TITLE_EXCERPT_CHARS]}\n[...]\n{story[-_TITLE_EXCERPT_CHARS:]}"
    messages = [
        {"role": "system", "content": "You name short stories. Reply with the title only."},
        {
            "role": "user",
            "content": f"Give this {genre.lower()} story a compelling title of two to six words. "
            f"Base it on an important object, place or moment in the story.\n\n{excerpt}",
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
