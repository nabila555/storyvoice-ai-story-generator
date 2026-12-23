import pytest
import torch

import config
from src.models import text_generation
from src.models.text_generation import (
    StoryModel,
    build_plan_prompt,
    build_story_prompt,
    generate_story,
    generate_title,
)
from src.utils.exceptions import InferenceError, ModelLoadError, ValidationError
from tests.conftest import PLAN_TEXT, STORY_TEXT, FakeStoryModel

IDEA = "a lighthouse keeper receives a mysterious letter"


def test_generates_story_with_the_length_budget():
    model = FakeStoryModel()
    story = generate_story(IDEA, "Mystery", "Medium", "Neutral", creativity=0.5, model=model)

    assert story == STORY_TEXT
    assert model.calls[1]["max_new_tokens"] == config.LENGTH_PRESETS["Medium"].max_new_tokens
    assert model.calls[1]["temperature"] == 0.5


def test_story_is_written_from_the_plan():
    model = FakeStoryModel()
    shown = []
    generate_story(IDEA, "Mystery", "Short", "Neutral", model=model, on_text=shown.append)

    plan_call, story_call = model.calls
    assert IDEA in plan_call["messages"][-1]["content"]
    assert PLAN_TEXT in story_call["messages"][-1]["content"]
    assert shown == [STORY_TEXT]  # the plan is internal and never displayed


def test_story_is_still_written_without_a_plan():
    model = FakeStoryModel(["", "", "", STORY_TEXT])
    assert generate_story(IDEA, "Mystery", "Short", "Neutral", model=model) == STORY_TEXT
    assert "Follow this plan" not in model.calls[-1]["messages"][-1]["content"]


def test_plan_that_ignores_the_idea_is_replaced():
    model = FakeStoryModel(["Hero: Bob, who owns a talking parrot.", PLAN_TEXT, STORY_TEXT])
    generate_story(IDEA, "Mystery", "Short", "Neutral", model=model)
    prompt = model.calls[-1]["messages"][-1]["content"]
    assert PLAN_TEXT in prompt
    assert "parrot" not in prompt


@pytest.mark.parametrize("length", config.LENGTH_PRESETS)
def test_story_may_not_stop_before_the_minimum_length(length):
    model = FakeStoryModel()
    generate_story(IDEA, "Mystery", length, "Neutral", model=model)
    options = model.calls[-1]
    assert config.LENGTH_PRESETS[length].word_range[0] <= options["min_new_tokens"]
    assert options["min_new_tokens"] < options["max_new_tokens"]


def test_plan_prompt_shows_an_example_before_the_idea():
    roles = [message["role"] for message in build_plan_prompt(IDEA, "Horror")]
    assert roles == ["system", "user", "assistant", "user"]


def test_prompt_contains_every_setting():
    prompt = build_story_prompt(IDEA, "Horror", "Long", "Negative", "Poetic")[-1]["content"]
    preset = config.LENGTH_PRESETS["Long"]
    settings = (
        f"about {preset.word_range[0]} words",
        preset.scope,
        config.WRITING_STYLES["Poetic"],
    )
    for expected in (IDEA, "Horror", "Negative", *settings):
        assert expected in prompt


@pytest.mark.parametrize(
    ("arguments", "options"),
    [
        (("", "Horror", "Short", "Neutral"), {}),
        (("too short", "Horror", "Short", "Neutral"), {}),
        (("word " * 1_000, "Horror", "Short", "Neutral"), {}),
        ((IDEA, "Western", "Short", "Neutral"), {}),
        ((IDEA, "Horror", "Epic", "Neutral"), {}),
        ((IDEA, "Horror", "Short", "Angry"), {}),
        ((IDEA, "Horror", "Short", "Neutral"), {"style": "Rap"}),
        ((IDEA, "Horror", "Short", "Neutral"), {"creativity": 5.0}),
    ],
)
def test_invalid_input_never_reaches_the_model(arguments, options):
    model = FakeStoryModel()
    with pytest.raises(ValidationError):
        generate_story(*arguments, model=model, **options)
    assert not model.calls


def test_unfinished_last_sentence_is_removed():
    model = FakeStoryModel([PLAN_TEXT, 'She ran. "Stop!" he cried. Then the'], cut_off=True)
    assert generate_story(IDEA, "Horror", "Short", "Neutral", model=model).endswith("he cried.")


def test_section_headings_are_removed():
    raw = (
        "### Scene 1: The Lamp\n\nMara lit the lamp.\n\n**The Sea**\n\nPart of her was afraid.\n\n"
        "Scene 2: Home\nShe went **home**."
    )
    shown = []
    model = FakeStoryModel([PLAN_TEXT, raw])
    story = generate_story(IDEA, "Horror", "Short", "Neutral", model=model, on_text=shown.append)
    assert story == "Mara lit the lamp.\n\nPart of her was afraid.\n\nShe went **home**."
    assert shown == [story]


def test_copied_idea_is_removed():
    model = FakeStoryModel([PLAN_TEXT, f"{IDEA.capitalize()}.\n\n{STORY_TEXT}"])
    assert generate_story(IDEA, "Horror", "Short", "Neutral", model=model) == STORY_TEXT


def test_empty_output_is_an_error():
    with pytest.raises(InferenceError):
        generate_story(IDEA, "Horror", "Short", "Neutral", model=FakeStoryModel([PLAN_TEXT, ""]))


def test_model_failure_is_wrapped():
    class BrokenModel:
        def generate(self, *args, **kwargs):
            raise RuntimeError("out of memory")

    with pytest.raises(InferenceError):
        generate_story(IDEA, "Horror", "Short", "Neutral", model=BrokenModel())
    assert generate_title(STORY_TEXT, "Horror", IDEA, model=BrokenModel()) == (
        "A lighthouse keeper receives a mysterious"
    )


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('"The Last Lamp"', "The Last Lamp"),
        ("**Title: The Last Lamp**\nA story about...", "The Last Lamp"),
        ("", "A lighthouse keeper receives a mysterious"),
        ("x" * 200, "A lighthouse keeper receives a mysterious"),
    ],
)
def test_title_cleanup(reply, expected):
    assert generate_title(STORY_TEXT, "Mystery", IDEA, model=FakeStoryModel([reply])) == expected


def test_load_failure_is_reported(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("no connection")

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fail)
    with pytest.raises(ModelLoadError, match="some/model"):
        text_generation.load_story_model("some/model")


class _Inputs(dict):
    def to(self, device):
        return self


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self, prompt_length):
        self.prompt_length = prompt_length

    def apply_chat_template(self, messages, **options):
        return _Inputs(input_ids=torch.ones(1, self.prompt_length, dtype=torch.long))

    def decode(self, tokens, **options):
        return " ".join(["word"] * len(tokens))


class _TinyModel:
    device = "cpu"

    class config:  # noqa: N801 - mirrors the attribute of a transformers model
        max_position_embeddings = 100

    def generate(self, input_ids, max_new_tokens, **options):
        return torch.ones(1, input_ids.shape[-1] + max_new_tokens, dtype=torch.long)


def test_budget_shrinks_to_fit_the_context_window():
    model = StoryModel(_TinyModel(), _TinyTokenizer(prompt_length=60))
    text, cut_off = model.generate([], max_new_tokens=500, temperature=1.0, min_budget=20)
    assert len(text.split()) == 40
    assert cut_off is True


def test_prompt_that_leaves_no_room_is_rejected():
    model = StoryModel(_TinyModel(), _TinyTokenizer(prompt_length=90))
    with pytest.raises(ValidationError):
        model.generate([], max_new_tokens=500, temperature=1.0, min_budget=20)
