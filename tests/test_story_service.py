from src.services.story_service import StoryRequest, create_story
from src.utils.helpers import safe_filename
from tests.conftest import STORY_TEXT, FakeStoryModel

SENTIMENT = {"label": "Positive", "confidence": 0.9}
REQUEST = {"idea": "  a robot learns to paint  ", "genre": "Comedy", "length": "Short"}


def test_story_is_generated_named_and_saved(repository):
    partial = []
    request = StoryRequest(**REQUEST, transcription="a robot learns to pain")
    model = FakeStoryModel(["Hero: a robot who learns to paint.", STORY_TEXT, "The Last Lamp"])
    story = create_story(request, SENTIMENT, repository, model=model, on_text=partial.append)

    assert repository.search() == [story]
    assert (story.title, story.story) == ("The Last Lamp", STORY_TEXT)
    assert story.idea == "a robot learns to paint"
    assert story.transcription == "a robot learns to pain"
    assert story.sentiment == "Positive"
    assert partial == [STORY_TEXT]


def test_users_own_title_skips_title_generation(repository):
    model = FakeStoryModel()
    story = create_story(
        StoryRequest(**REQUEST, title=" Rusty "), SENTIMENT, repository, model=model
    )
    assert story.title == "Rusty"
    prompts = [call["messages"][0]["content"] for call in model.calls]
    assert not any("name short stories" in prompt for prompt in prompts)


def test_file_names_are_safe():
    assert safe_filename("What/If: A *Tale*?") == "what-if-a-tale.txt"
    assert safe_filename("???") == "story.txt"
