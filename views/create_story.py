"""Create Story page: audio or text in, finished story out."""

import streamlit as st

import config
from src.models.sentiment_analysis import analyze_sentiment
from src.services.story_service import StoryRequest, create_story, transcribe_upload
from src.ui.components import (
    copy_button,
    download_button,
    partial_story_html,
    show_sentiment,
    show_story,
)
from src.ui.model_cache import get_sentiment_model, get_speech_model, get_story_model
from src.ui.state import get_repository
from src.utils.exceptions import StoryVoiceError
from src.utils.validators import validate_idea

state = st.session_state


def request_generation() -> None:
    """Button callback: generate during the next run, once the page is drawn."""
    state.generate_requested = True


def transcribe(name: str, data: bytes) -> None:
    """Transcribe audio into the idea box and report the outcome."""
    try:
        model = get_speech_model()
        with st.spinner("Listening to your recording…"):
            text = transcribe_upload(name, data, model=model)
    except StoryVoiceError as error:
        st.error(str(error))
        return
    state.transcription = text
    # Allowed because the text area below has not been created in this run.
    state.idea = text[: config.MAX_IDEA_CHARS]
    if len(text) > config.MAX_IDEA_CHARS:
        st.warning(
            f"The transcription was longer than {config.MAX_IDEA_CHARS:,} characters, so "
            "only the beginning was kept."
        )
    else:
        st.success("Transcribed. Check the text below and correct anything Whisper misheard.")


def show_audio_input() -> None:
    """Offer recording and uploading side by side, each with its own button."""
    record_column, upload_column = st.columns(2, gap="large")
    with record_column:
        recording = st.audio_input("Record your voice", sample_rate=config.WHISPER_SAMPLE_RATE)
        use_recording = st.button(
            "Transcribe recording", disabled=recording is None, icon=":material/mic:"
        )
    with upload_column:
        upload = st.file_uploader(
            "Upload a sound recording",
            type=list(config.SUPPORTED_AUDIO_EXTENSIONS),
            help=f"Up to {config.MAX_AUDIO_MB} MB and {config.MAX_AUDIO_SECONDS // 60} minutes.",
        )
        if upload:
            st.audio(upload)
        use_upload = st.button(
            "Transcribe file", disabled=upload is None, icon=":material/upload_file:"
        )

    # Outside the columns, so that messages use the full width.
    if use_recording and recording:
        transcribe(recording.name, recording.getvalue())
    elif use_upload and upload:
        transcribe(upload.name, upload.getvalue())


def get_analysis() -> dict:
    """Return the sentiment of the current idea, reusing the last result if valid."""
    idea = validate_idea(state.idea)
    if not state.analysis or state.analysis["text"] != idea:
        model = get_sentiment_model()
        with st.spinner("Reading the tone…"):
            state.analysis = {"text": idea, "result": analyze_sentiment(idea, model=model)}
    return state.analysis["result"]


def generate() -> None:
    """Run the workflow and stream the story into the page."""
    sentiment = get_analysis()
    model = get_story_model()
    preview = st.empty()
    with st.spinner(
        "Planning and writing your story. On a CPU this can take a few minutes…", show_time=True
    ):
        state.current_story = create_story(
            StoryRequest(
                idea=state.idea,
                genre=state.genre,
                length=state.length,
                style=state.style,
                creativity=state.creativity,
                title=state.story_title,
                transcription=state.transcription,
            ),
            sentiment,
            get_repository(),
            model=model,
            on_text=lambda text: preview.html(partial_story_html(text)),
        )


st.title("Create a story")

st.subheader("Your idea")
show_audio_input()
st.text_area(
    "Story idea",
    key="idea",
    height=130,
    max_chars=config.MAX_IDEA_CHARS,
    placeholder="A lighthouse keeper receives a letter from someone who vanished years ago.",
    help="Filled in by the transcription. You can edit it or type an idea directly.",
)

if st.button("Analyze tone", icon=":material/mood:"):
    try:
        get_analysis()
    except StoryVoiceError as error:
        st.error(str(error))
# Only show a result that belongs to the text currently in the box.
if state.analysis and state.analysis["text"] == state.idea.strip():
    show_sentiment(state.analysis["result"])

st.subheader("Your story settings")
left, right = st.columns(2, gap="large")
left.selectbox("Genre", list(config.GENRES), key="genre")
left.segmented_control(
    "Length",
    list(config.LENGTH_PRESETS),
    key="length",
    required=True,
    help="Target: "
    + ", ".join(f"{name} {p.description}" for name, p in config.LENGTH_PRESETS.items())
    + ". Small models often miss it.",
)
right.selectbox("Writing style", list(config.WRITING_STYLES), key="style")
right.slider(
    "Creativity",
    config.MIN_CREATIVITY,
    config.MAX_CREATIVITY,
    step=0.1,
    key="creativity",
    help="Low values are safer and more coherent, high values more surprising.",
)
st.text_input(
    "Title (optional)",
    key="story_title",
    max_chars=config.MAX_TITLE_CHARS,
    placeholder="Leave empty to let the AI choose a title",
)
st.button(
    "Generate story", type="primary", icon=":material/auto_stories:", on_click=request_generation
)

if state.generate_requested:
    state.generate_requested = False
    try:
        generate()
    except StoryVoiceError as error:
        st.error(str(error))
    else:
        st.rerun()  # redraw so the finished story replaces the live preview

if state.current_story:
    show_story(state.current_story)
    with st.container(horizontal=True):
        st.button("Regenerate", icon=":material/refresh:", on_click=request_generation)
        copy_button(state.current_story, key="copy_current")
        download_button(state.current_story, key="download_current")
    st.caption("Saved to your library. Regenerating keeps this version and adds a new one.")
