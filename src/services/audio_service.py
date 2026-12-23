"""Audio handling: temporary storage, decoding and resampling."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from math import gcd
from pathlib import Path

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


def load_audio(audio_path: str) -> np.ndarray:
    """Decode audio into the 16 kHz mono float32 waveform Whisper expects.

    Raises:
        ValidationError: The file is missing, corrupt, silent, too short or too long.
    """
    try:
        # Read the header first so that a huge file is rejected before decoding.
        info = sf.info(audio_path)
        if info.duration > config.MAX_AUDIO_SECONDS:
            raise ValidationError(
                f"The recording is longer than {config.MAX_AUDIO_SECONDS // 60} minutes. "
                "Please use a shorter one."
            )
        samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    except (sf.SoundFileError, OSError) as error:
        raise ValidationError(
            "This audio could not be read. The file may be damaged or not really audio."
        ) from error

    waveform = samples.mean(axis=1)  # mix all channels down to mono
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
