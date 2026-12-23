"""Run the real pages headlessly, with fake models behind them."""

import pytest
from streamlit.testing.v1 import AppTest

import config
from src.database.db import StoryRepository
from src.utils.exceptions import ModelLoadError
from tests.conftest import FakeStoryModel

APP = str(config.PROJECT_ROOT / "app.py")
CREATE = "views/create_story.py"
LIBRARY = "views/story_library.py"


@pytest.fixture
def library():
    """The app's own (temporary) database, emptied before each test."""
    repo = StoryRepository(config.DATABASE_PATH)
    repo.initialize()
    for story in repo.search():
        repo.delete(story.id)
    return repo


@pytest.fixture
def app(library, monkeypatch, sentiment_pipeline):
    monkeypatch.setattr("src.ui.model_cache.get_sentiment_model", lambda: sentiment_pipeline)
    monkeypatch.setattr("src.ui.model_cache.get_story_model", FakeStoryModel)
    return AppTest.from_file(APP, default_timeout=30).run()


def click(app, label):
    next(button for button in app.button if button.label == label).click()
    return app.run()


@pytest.mark.parametrize("page", ["views/home.py", CREATE, LIBRARY, "views/about.py"])
def test_pages_render(app, page):
    app.switch_page(page).run()
    assert not app.exception


def test_story_is_created_and_saved(app, library):
    app.switch_page(CREATE).run()
    app.text_area(key="idea").set_value("a lighthouse keeper receives a letter")
    click(app, "Generate story")

    assert not app.exception
    assert not app.error
    assert [story.title for story in library.search()] == ["The Last Lamp"]
    click(app, "Regenerate")
    assert len(library.search()) == 2


def test_empty_idea_shows_an_error(app, library):
    app.switch_page(CREATE).run()
    click(app, "Generate story")
    assert "enter some text" in app.error[0].value
    assert library.search() == []


def test_model_load_failure_shows_an_error(app, monkeypatch):
    def fail():
        raise ModelLoadError("The story model could not be loaded.")

    monkeypatch.setattr("src.ui.model_cache.get_story_model", fail)
    app.switch_page(CREATE).run()
    app.text_area(key="idea").set_value("a lighthouse keeper receives a letter")
    click(app, "Generate story")
    assert not app.exception
    assert "could not be loaded" in app.error[0].value


def test_idea_survives_switching_pages(app):
    # AppTest forgets widget values when the page changes, unlike a browser, so
    # check the session state that the text area is restored from.
    app.session_state["idea"] = "a dragon afraid of fire"
    app.switch_page(LIBRARY).run()
    assert app.session_state["idea"] == "a dragon afraid of fire"
    app.switch_page(CREATE).run()
    assert app.text_area(key="idea").value == "a dragon afraid of fire"


def test_library_compares_genres(app, library, make_story):
    library.save(make_story())
    library.save(make_story(genre="Comedy"))
    app.switch_page(LIBRARY).run()
    assert not app.exception
    assert "Stories by genre" in [heading.value for heading in app.subheader]


def test_library_deletes_a_story(app, library, make_story):
    library.save(make_story())
    app.switch_page(LIBRARY).run()
    click(app, "Delete story")
    assert not app.exception
    assert library.search() == []
