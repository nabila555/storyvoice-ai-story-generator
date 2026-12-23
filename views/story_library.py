"""Story Library page: search, read, download and delete saved stories."""

import streamlit as st

import config
from src.database.db import Story
from src.ui.charts import genre_chart
from src.ui.components import copy_button, download_button, show_story, show_story_entry
from src.ui.state import get_repository
from src.utils.exceptions import StoryVoiceError

PAGE_SIZE = 10
state = st.session_state


@st.dialog("Story", width="large")
def open_story(story: Story) -> None:
    """Show one story in a dialog."""
    show_story(story)
    with st.container(horizontal=True):
        copy_button(story, key=f"copy_{story.id}")
        download_button(story, key=f"download_{story.id}")
    with st.expander("Original idea"):
        st.text(story.idea)
        if story.transcription and story.transcription != story.idea:
            st.caption("Transcription before editing")
            st.text(story.transcription)


def delete_story(story_id: int) -> None:
    """Button callback: delete a story and forget it on the Create page."""
    try:
        get_repository().delete(story_id)
    except StoryVoiceError as error:
        state.library_error = str(error)
        return
    if state.current_story and state.current_story.id == story_id:
        state.current_story = None


def show_entry(story: Story) -> None:
    """Draw one story in the list with its actions."""
    with st.container(border=True):
        show_story_entry(story)
        with st.container(horizontal=True):
            if st.button("Read", key=f"read_{story.id}", icon=":material/menu_book:"):
                open_story(story)
            with st.popover("Delete", icon=":material/delete:"):
                st.write("Delete this story permanently?")
                st.button(
                    "Delete story",
                    key=f"delete_{story.id}",
                    type="primary",
                    on_click=delete_story,
                    args=(story.id,),
                )


def show_library() -> None:
    """Draw filters, the genre chart and the matching stories."""
    repository = get_repository()
    all_stories = repository.search()
    if not all_stories:
        st.info("No stories yet. Your first one will appear here as soon as it is written.")
        if st.button("Create a story", type="primary"):
            st.switch_page("views/create_story.py")
        return

    search_column, genre_column = st.columns([2, 1])
    query = search_column.text_input(
        "Search", placeholder="Title, idea or story text", icon=":material/search:"
    )
    genre = genre_column.selectbox("Genre", list(config.GENRES), index=None, placeholder="All")

    stories = repository.search(query, genre)
    if not stories:
        st.info("No stories match. Try a different word or genre.")
        return
    st.caption(f"Showing {len(stories)} of {len(all_stories)}")

    visible = state.setdefault("library_visible", PAGE_SIZE)
    for story in stories[:visible]:
        show_entry(story)
    if len(stories) > visible and st.button("Show more"):
        state.library_visible += PAGE_SIZE
        st.rerun()

    genres = [story.genre for story in all_stories]
    if len(set(genres)) > 1:  # a single bar would not tell the reader anything
        st.subheader("Stories by genre")
        st.plotly_chart(genre_chart(genres), config={"displayModeBar": False})


st.title("Story library")
if error_message := state.pop("library_error", None):
    st.error(error_message)
try:
    show_library()
except StoryVoiceError as error:
    st.error(str(error))
