from dataclasses import replace
from datetime import datetime, timezone

import pytest

from src.database.db import StoryRepository
from src.utils.exceptions import DatabaseError


def test_saved_story_can_be_read_back(repository, make_story):
    story = make_story(title="Ünïcode 'quotes'; DROP TABLE stories;--")
    story_id = repository.save(story)
    assert repository.get(story_id) == replace(story, id=story_id)


def test_created_at_is_utc(make_story):
    created = datetime.fromisoformat(make_story().created_at)
    assert created.tzinfo == timezone.utc


def test_stories_are_listed_newest_first(repository, make_story):
    ids = [repository.save(make_story(title=title)) for title in "ABC"]
    assert [story.id for story in repository.search()] == ids[::-1]


def test_search_by_text_and_genre(repository, make_story):
    repository.save(make_story(title="Moon Garden", genre="Fantasy"))
    repository.save(make_story(title="Red Door", genre="Horror", story="Under the moon."))
    repository.save(make_story(title="Lost Key", genre="Horror"))

    def titles(*args):
        return {story.title for story in repository.search(*args)}

    assert titles("MOON") == {"Moon Garden", "Red Door"}
    assert titles("moon", "Horror") == {"Red Door"}
    assert titles("", "Horror") == {"Red Door", "Lost Key"}
    assert titles("dragon") == set()


def test_search_treats_wildcards_literally(repository, make_story):
    repository.save(make_story(title="100% Magic"))
    repository.save(make_story(title="Plain"))
    assert [story.title for story in repository.search("%")] == ["100% Magic"]
    assert repository.search("_") == []


def test_delete(repository, make_story):
    story_id = repository.save(make_story())
    assert repository.delete(story_id) is True
    assert repository.get(story_id) is None
    assert repository.delete(story_id) is False


def test_owners_cannot_reach_each_others_stories(tmp_path, make_story):
    alice = StoryRepository(tmp_path / "shared.db", owner="alice")
    bob = StoryRepository(tmp_path / "shared.db", owner="bob")
    alice.initialize()
    story_id = alice.save(make_story())

    assert bob.search() == []
    assert bob.get(story_id) is None
    assert bob.delete(story_id) is False
    assert alice.get(story_id) is not None


def test_initialize_keeps_existing_data(repository, make_story):
    repository.save(make_story())
    repository.initialize()
    assert len(repository.search()) == 1


def test_unusable_database_raises_a_friendly_error(tmp_path):
    path = tmp_path / "broken.db"
    path.write_text("this is not a database file, just some text" * 50)
    with pytest.raises(DatabaseError):
        StoryRepository(path).initialize()
