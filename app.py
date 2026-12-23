"""StoryVoice entry point. Run with: streamlit run app.py.

This file only configures the app and its navigation. Each page lives in
``views/`` and calls the services in ``src/``. The folder is deliberately not called
``pages/``: Streamlit runs files in a folder of that name directly, skipping this setup.
"""

from __future__ import annotations

import logging

import streamlit as st

import config
from src.ui.components import apply_styles
from src.ui.state import initialize_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title=f"{config.APP_NAME} – {config.APP_SUBTITLE}",
    page_icon=str(config.PROJECT_ROOT / "assets" / "icon.svg"),
    layout="wide",
)
st.logo(
    str(config.PROJECT_ROOT / "assets" / "logo.svg"),
    size="large",
)
apply_styles()
initialize_state()

page = st.navigation(
    [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
        st.Page(
            "views/create_story.py", title="Create Story", url_path="create", icon=":material/mic:"
        ),
        st.Page(
            "views/story_library.py",
            title="Story Library",
            url_path="library",
            icon=":material/menu_book:",
        ),
        st.Page("views/about.py", title="About", icon=":material/info:"),
    ],
    position="top",
)
page.run()
