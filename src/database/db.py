"""SQLite storage for generated stories. Audio is never stored."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import config
from src.utils.exceptions import DatabaseError

LOCAL_OWNER = "local"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    owner         TEXT NOT NULL,
    title         TEXT NOT NULL,
    idea          TEXT NOT NULL,
    transcription TEXT NOT NULL,
    sentiment     TEXT NOT NULL,
    confidence    REAL NOT NULL,
    genre         TEXT NOT NULL,
    length        TEXT NOT NULL,
    style         TEXT NOT NULL,
    story         TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stories_owner ON stories (owner, id DESC);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Story:
    """One saved story. ``id`` is ``None`` until the story is stored."""

    title: str
    idea: str
    sentiment: str
    confidence: float
    genre: str
    length: str
    style: str
    story: str
    transcription: str = ""  # raw speech-to-text output; empty for typed ideas
    created_at: str = field(default_factory=_utc_now)
    id: int | None = None


_COLUMNS = (
    "title, idea, transcription, sentiment, confidence, genre, length, style, story, created_at"
)


class StoryRepository:
    """Create, read, search and delete stories belonging to one owner.

    Locally there is a single owner. On a shared deployment every browser
    session gets its own owner ID, which keeps libraries separate.
    """

    def __init__(
        self, database_path: Path | str = config.DATABASE_PATH, owner: str = LOCAL_OWNER
    ) -> None:
        self._path = Path(database_path)
        self._owner = owner

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a short-lived connection: commit on success, always close.

        One connection per operation avoids sharing SQLite objects between
        Streamlit's threads.
        """
        connection = None
        try:
            connection = sqlite3.connect(self._path, timeout=10)
            connection.row_factory = sqlite3.Row
            with connection:  # commits, or rolls back on an exception
                yield connection
        except sqlite3.Error as error:
            raise DatabaseError("The story library could not be accessed.") from error
        finally:
            if connection is not None:
                connection.close()

    def initialize(self) -> None:
        """Create the database file and tables if they do not exist yet."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise DatabaseError("The story library folder could not be created.") from error
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    def save(self, story: Story) -> int:
        """Store a story and return its new ID."""
        values = [getattr(story, name.strip()) for name in _COLUMNS.split(",")]
        placeholders = ", ".join("?" * (len(values) + 1))
        with self._connect() as connection:
            cursor = connection.execute(
                f"INSERT INTO stories (owner, {_COLUMNS}) VALUES ({placeholders})",
                [self._owner, *values],
            )
            return int(cursor.lastrowid)

    def get(self, story_id: int) -> Story | None:
        """Return one story, or ``None`` if it does not exist."""
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT id, {_COLUMNS} FROM stories WHERE id = ? AND owner = ?",
                (story_id, self._owner),
            ).fetchone()
        return Story(**dict(row)) if row else None

    def search(self, query: str = "", genre: str | None = None) -> list[Story]:
        """Return stories, newest first, optionally filtered.

        Args:
            query: Text to find in the title, idea or story (case-insensitive).
            genre: Only return stories of this genre.
        """
        sql = f"SELECT id, {_COLUMNS} FROM stories WHERE owner = ?"
        parameters: list[str] = [self._owner]
        if query.strip():
            # Escape LIKE wildcards so that "100%" is searched for literally.
            escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql += (
                " AND (title LIKE ? ESCAPE '\\' OR idea LIKE ? ESCAPE '\\'"
                " OR story LIKE ? ESCAPE '\\')"
            )
            parameters += [f"%{escaped}%"] * 3
        if genre:
            sql += " AND genre = ?"
            parameters.append(genre)
        with self._connect() as connection:
            rows = connection.execute(f"{sql} ORDER BY id DESC", parameters).fetchall()
        return [Story(**dict(row)) for row in rows]

    def delete(self, story_id: int) -> bool:
        """Delete a story. Returns ``False`` if it did not exist."""
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM stories WHERE id = ? AND owner = ?", (story_id, self._owner)
            )
            return cursor.rowcount > 0
