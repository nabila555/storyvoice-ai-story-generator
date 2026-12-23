# Architecture

StoryVoice has four layers. Each layer only calls the ones below it.

```mermaid
flowchart TB
    subgraph UI["Interface (Streamlit)"]
        app[app.py<br/>navigation and setup]
        views[views/<br/>four pages]
        ui[src/ui/<br/>components, charts, state, model cache]
    end
    subgraph Services["Services"]
        story[story_service.py<br/>workflow]
        audio[audio_service.py<br/>temporary files, decoding]
    end
    subgraph Models["Models (Hugging Face)"]
        stt[speech_to_text.py]
        sent[sentiment_analysis.py]
        gen[text_generation.py]
    end
    db[(SQLite<br/>src/database/db.py)]
    support[config.py and src/utils/<br/>settings, validation, errors]

    app --> views --> ui
    views --> story
    views --> sent
    ui -->|loads once| Models
    story --> audio
    story --> stt
    story --> gen
    story --> db
    stt --> audio
    Services -.-> support
    Models -.-> support
```

There is one exception: `speech_to_text.py` calls `audio_service.load_audio`, because
`transcribe_audio` accepts a file path and needs it decoded.

## How the frontend talks to the backend

Streamlit has no separate HTTP API. A page is a Python script that runs from top to bottom after
each interaction and calls backend functions directly:

1. A button click reruns `views/create_story.py`.
2. The page asks `src/ui/model_cache.py` for the model. `st.cache_resource` loads it the first
   time and returns the same object afterwards.
3. The page passes the model and the user's input to a function in `src/services/` or
   `src/models/`.
4. The function returns plain data, or raises a `StoryVoiceError`, which the page shows as text.
5. Values that must survive the next rerun are kept in `st.session_state`.

While a story is generated, the model calls an `on_text` callback for every new piece of text. The
page uses it to update the preview, so the backend never needs to know about Streamlit.

## Design decisions

| Decision | Reason |
|---|---|
| Models are passed in as arguments (`model=`) | Loading stays separate from inference, and tests can pass in fakes. |
| `torch` and `transformers` are imported inside the loaders | The app opens quickly and loads nothing until a model is needed. |
| One lock per model | All browser sessions share a model, and tokenizers are not safe to use from several threads at once. |
| `views/` instead of `pages/` | Streamlit automatically runs files in `pages/`. Opening such a page directly on a freshly started server skips the setup in `app.py`. |
| SoundFile and PyAV instead of a system ffmpeg | Both install with pip. PyAV is only used for M4A, which SoundFile cannot read. |
| A new SQLite connection per operation | Streamlit uses several threads, and SQLite connections should not be shared between them. |
| Stories have an `owner` | It allows separate libraries per session on public servers. |

## Error handling

Expected problems raise a subclass of `StoryVoiceError`: `ValidationError`, `ModelLoadError`,
`InferenceError` or `DatabaseError`. Their messages are written for users. The original exception
is logged with its traceback. Title generation is the one step that never fails: it falls back to
the first words of the idea, so that a finished story is not lost.

## Privacy

- Audio exists on disk only in a temporary directory during transcription.
- Ideas, transcriptions and stories are stored in `data/stories.db`, which Git ignores.
- Models run locally. The network is only used to download them.
- With `STORYVOICE_ISOLATE_SESSIONS=true`, a visitor only sees stories from their own session. The
  stories still remain in the server's database file, and a visitor loses access to them after
  reloading the page.
