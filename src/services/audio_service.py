"""Audio handling: temporary storage, decoding and resampling."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from math import gcd
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import config
from src.utils.exceptions import ValidationError
from src.utils.validators import validate_audio_upload


@contextmanager
def temporary_audio_file(filename: str, data: bytes) -> Iterator[str]:
    """Validate an upload and expose it as a file that is always deleted.

    A temporary *directory* is used because Windows does not allow an open
    ``NamedTemporaryFile`` to be opened a second time by the audio decoder.
    The user's file name is never used on disk.
    """
    extension = validate_audio_upload(filename, data)
    with tempfile.TemporaryDirectory(prefix="storyvoice_") as folder:
        path = Path(folder) / f"audio.{extension}"
        path.write_bytes(data)
        yield str(path)


def _check_duration(seconds: float) -> None:
    """Reject recordings that are too long."""
    if seconds > config.MAX_AUDIO_SECONDS:
        raise ValidationError(
            f"The recording is longer than {config.MAX_AUDIO_SECONDS // 60} minutes. "
            "Please use a shorter one."
        )


def _decode(audio_path: str) -> tuple[np.ndarray, int]:
    """Return mono samples and their sample rate."""
    if Path(audio_path).suffix.lower() == ".m4a":
        return _decode_m4a(audio_path)
    # Read the header first so that a huge file is rejected before decoding.
    _check_duration(sf.info(audio_path).duration)
    samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    return samples.mean(axis=1), sample_rate  # mix all channels down to mono


def _decode_m4a(audio_path: str) -> tuple[np.ndarray, int]:
    """Decode M4A, which SoundFile cannot read, with the FFmpeg inside PyAV."""
    rate = config.WHISPER_SAMPLE_RATE
    resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
    chunks: list[np.ndarray] = []
    length = 0
    with av.open(audio_path) as container:
        if not container.streams.audio:
            raise ValidationError("This file does not contain any sound.")
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                chunks.append(converted.to_ndarray().reshape(-1))
                length += len(chunks[-1])
            _check_duration(length / rate)
        for converted in resampler.resample(None):  # flush what is still buffered
            chunks.append(converted.to_ndarray().reshape(-1))
    return np.concatenate(chunks) if chunks else np.empty(0, np.float32), rate


def load_audio(audio_path: str) -> np.ndarray:
    """Decode audio into the 16 kHz mono float32 waveform Whisper expects.

    Raises:
        ValidationError: The file is missing, corrupt, silent, too short or too long.
    """
    try:
        waveform, sample_rate = _decode(audio_path)
    except (sf.SoundFileError, av.FFmpegError, OSError) as error:
        raise ValidationError(
            "This audio could not be read. The file may be damaged or not really audio."
        ) from error

    if len(waveform) < config.MIN_AUDIO_SECONDS * sample_rate:
        raise ValidationError("The recording is too short. Speak for at least a second.")

    # Whisper tends to invent sentences when given silence, so stop here instead.
    if float(np.sqrt(np.mean(waveform**2))) < config.SILENCE_RMS_THRESHOLD:
        raise ValidationError("The recording seems to be silent. Check your microphone.")

    if sample_rate != config.WHISPER_SAMPLE_RATE:
        divisor = gcd(sample_rate, config.WHISPER_SAMPLE_RATE)
        waveform = resample_poly(
            waveform, config.WHISPER_SAMPLE_RATE // divisor, sample_rate // divisor
        )
    return waveform.astype(np.float32)
