"""Exceptions whose messages are safe and helpful to show to users."""


class StoryVoiceError(Exception):
    """Base class for all expected application errors."""


class ValidationError(StoryVoiceError):
    """User input (text or audio) is missing, malformed or out of range."""


class ModelLoadError(StoryVoiceError):
    """A pretrained model could not be downloaded or loaded."""


class InferenceError(StoryVoiceError):
    """A loaded model failed while processing input."""


class DatabaseError(StoryVoiceError):
    """A story could not be read from or written to SQLite."""
