from pathlib import Path

import numpy as np
import pytest

import config
from src.models.speech_to_text import transcribe_audio
from src.services.audio_service import load_audio, temporary_audio_file
from src.services.story_service import transcribe_upload
from src.utils.exceptions import InferenceError, ValidationError
from src.utils.validators import validate_audio_upload
from tests.conftest import FakePipeline, make_audio, make_m4a


@pytest.mark.parametrize("name", ["idea.wav", "IDEA.MP3", "a.b.flac", "x.ogg"])
def test_supported_extensions(name):
    assert validate_audio_upload(name, b"data") in config.SUPPORTED_AUDIO_EXTENSIONS


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("notes.txt", b"data"),
        ("no_extension", b"data"),
        ("", b"data"),
        ("empty.wav", b""),
        ("huge.wav", bytes(config.MAX_AUDIO_MB * 1024 * 1024 + 1)),
    ],
)
def test_bad_uploads_are_rejected(name, data):
    with pytest.raises(ValidationError):
        validate_audio_upload(name, data)


@pytest.mark.parametrize("fmt", ["WAV", "MP3", "FLAC", "OGG"])
def test_every_supported_format_becomes_16khz_mono(fmt):
    data = make_audio(seconds=2, rate=44_100, channels=2, fmt=fmt)
    with temporary_audio_file(f"idea.{fmt.lower()}", data) as path:
        waveform = load_audio(path)
    assert waveform.ndim == 1
    assert waveform.dtype == np.float32
    assert len(waveform) == pytest.approx(2 * config.WHISPER_SAMPLE_RATE, rel=0.05)


def test_m4a_becomes_16khz_mono():
    with temporary_audio_file("voice memo.m4a", make_m4a(seconds=2)) as path:
        waveform = load_audio(path)
    assert waveform.ndim == 1
    assert waveform.dtype == np.float32
    assert len(waveform) == pytest.approx(2 * config.WHISPER_SAMPLE_RATE, rel=0.05)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"this is not audio", "could not be read"),
        (make_m4a(seconds=config.MAX_AUDIO_SECONDS + 1, rate=8_000), "longer than"),
    ],
)
def test_unusable_m4a_is_explained(data, message):
    with (
        temporary_audio_file("idea.m4a", data) as path,
        pytest.raises(ValidationError, match=message),
    ):
        load_audio(path)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"this is not audio", "could not be read"),
        (make_audio(seconds=0.1), "too short"),
        (make_audio(amplitude=0.0), "silent"),
        (make_audio(seconds=config.MAX_AUDIO_SECONDS + 1, rate=8_000), "longer than"),
    ],
)
def test_unusable_audio_is_explained(data, message):
    with (
        temporary_audio_file("idea.wav", data) as path,
        pytest.raises(ValidationError, match=message),
    ):
        load_audio(path)


def test_missing_file_is_rejected():
    with pytest.raises(ValidationError):
        load_audio("does-not-exist.wav")


def test_temporary_file_is_deleted_even_after_an_error():
    with pytest.raises(RuntimeError), temporary_audio_file("a.wav", make_audio()) as path:
        assert Path(path).exists()
        raise RuntimeError
    assert not Path(path).parent.exists()


def test_transcription_is_returned_stripped():
    recognizer = FakePipeline({"text": " A dragon who fears fire. "})
    text = transcribe_upload("idea.wav", make_audio(), model=recognizer)
    assert text == "A dragon who fears fire."
    assert "return_timestamps" not in recognizer.calls[0][1]


def test_long_audio_uses_timestamps():
    recognizer = FakePipeline({"text": "A long idea."})
    transcribe_upload("idea.wav", make_audio(seconds=31), model=recognizer)
    assert recognizer.calls[0][1]["return_timestamps"] is True


@pytest.mark.parametrize("text", ["", "  ", "..."])
def test_no_recognized_speech(text):
    with pytest.raises(ValidationError, match="No speech"):
        transcribe_upload("idea.wav", make_audio(), model=FakePipeline({"text": text}))


def test_recognizer_failure_is_wrapped(tmp_path):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    path = tmp_path / "idea.wav"
    path.write_bytes(make_audio())
    with pytest.raises(InferenceError):
        transcribe_audio(str(path), model=broken)
