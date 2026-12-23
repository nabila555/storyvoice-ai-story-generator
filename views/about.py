"""About page: purpose, models, workflow and limitations."""

import streamlit as st

import config
from src.ui.components import SENTIMENT_NOTE

st.title("About StoryVoice")
st.markdown(
    "StoryVoice is a learning and portfolio project. It shows how three separate NLP tasks "
    "can be combined into one useful application with pretrained Hugging Face models."
)

st.header("How it works")
st.markdown(
    f"""
1. **Audio preparation.** The recording is decoded, mixed to mono and resampled to 16 kHz.
   The temporary file is deleted right after transcription.
2. **Speech to text.** Whisper turns the sound into text, which you can edit.
3. **Sentiment analysis.** A classifier assigns probabilities to negative, neutral and positive.
4. **Planning.** A language model plans the hero, problem and ending. The app checks that the plan
   follows your idea.
5. **Story generation.** The model writes the story from the plan and your settings, piece by
   piece, so you can read along.
6. **Storage.** The finished story is saved in a SQLite database. Audio is not saved.

**About the tone result:** {SENTIMENT_NOTE}
"""
)

st.header("Models in use")
st.table(
    {
        "Task": ["Speech to text", "Sentiment analysis", "Text generation"],
        "Hugging Face model": [
            f"[{model_id}](https://huggingface.co/{model_id})"
            for model_id in (
                config.SPEECH_MODEL_ID,
                config.SENTIMENT_MODEL_ID,
                config.STORY_MODEL_ID,
            )
        ],
    }
)

st.header("Built with")
st.markdown(
    "Python, Streamlit, Hugging Face Transformers, PyTorch, SQLite, Plotly, SoundFile, PyAV, SciPy "
    "and Pytest."
)

st.header("Limitations")
st.markdown(
    """
- Whisper can mishear names, accents and noisy recordings. Check the text before continuing.
- The sentiment model was trained on English social media posts. Irony, mixed feelings and
  literary language can mislead it.
- The story model is small so that it runs on an ordinary computer. It can lose track of details,
  miss the requested length or fall back on clichés.
- Stories may contain bias or upsetting content. Read them before sharing.
- Without a GPU, a long story can take several minutes.
"""
)
