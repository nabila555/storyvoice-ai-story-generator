"""Home page: what StoryVoice is and where to start."""

import streamlit as st

import config
from src.ui.components import card_grid

introduction, illustration = st.columns([1.1, 1], gap="large", vertical_alignment="center")
with introduction:
    st.html(
        f"""<section class="sv-hero"><h1>{config.TAGLINE}</h1>
        <p>{config.APP_NAME} turns a spoken idea into a finished short story. Say what you have
        in mind, check the text, pick a genre, and watch the story being written.</p></section>"""
    )
    if st.button("Start creating", type="primary", icon=":material/mic:"):
        st.switch_page("views/create_story.py")
illustration.image(str(config.PROJECT_ROOT / "assets" / "hero.svg"), width="stretch")

st.header("What you can do")
card_grid(
    [
        (
            "Speak or type",
            "Record in the browser, upload a WAV, MP3, M4A, FLAC or OGG file, or just type.",
            "",
        ),
        (
            "Shape the story",
            "Choose from eight genres, three lengths and several writing styles, and set how "
            "adventurous the writing should be.",
            "",
        ),
        (
            "Keep what you like",
            "Every story is saved to your library, where you can search, reread, download or "
            "delete it.",
            "",
        ),
    ]
)

st.header("Three AI models, one story")
card_grid(
    [
        (
            "1. Speech to text",
            "Whisper listens to your recording and writes down what you said. You can correct "
            "the text before moving on.",
            config.SPEECH_MODEL_ID,
        ),
        (
            "2. Sentiment analysis",
            "A RoBERTa classifier estimates whether your idea sounds positive, neutral or "
            "negative. That sets the story's emotional starting point.",
            config.SENTIMENT_MODEL_ID,
        ),
        (
            "3. Text generation",
            "A language model receives your idea, its tone and your choices, and writes a story "
            "with a beginning, middle and ending.",
            config.STORY_MODEL_ID,
        ),
    ]
)
