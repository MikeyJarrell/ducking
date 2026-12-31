"""Reading and writing audio files, and adding theme music."""

import hashlib
import io
import os
import shutil
import subprocess
import tempfile
from os.path import commonprefix
from pathlib import Path

import numpy as np
import soundfile as sf

from .contracts import AudioMetadata, ThemeAssets
from .engine import apply_gain_db, resample

# Files in these formats keep their format when they are written back.
BITS = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32}
MP3_SAMPLE_RATES = (32_000, 44_100, 48_000)


def load_audio(source, name=None):
    """Read a recording from a path or an uploaded file.

    Returns (sample rate, samples as 32-bit floats, format to save it back in).
    WAV, FLAC, MP3, and Ogg are read directly. M4A and AAC go through FFmpeg,
    which must be installed.
    """
    suffix = Path(name or source).suffix.lower()
    compressed = suffix in (".m4a", ".aac")
    if compressed:
        source = _decode_with_ffmpeg(source, suffix)
    try:
        with sf.SoundFile(source) as recording:
            audio = recording.read(dtype="float32")
            subtype = recording.subtype
            sample_rate = recording.samplerate
    except sf.LibsndfileError:
        raise ValueError(
            "A recording could not be read. The file may be damaged or empty."
        ) from None
    if subtype == "DOUBLE":
        subtype = "FLOAT"
    if compressed or (subtype not in BITS and subtype != "FLOAT"):
        subtype = "PCM_24"
    return sample_rate, audio, subtype


def _decode_with_ffmpeg(source, suffix):
    """Convert a file that soundfile cannot read into an in-memory WAV."""
    with tempfile.TemporaryDirectory() as folder:
        if hasattr(source, "read"):
            path = Path(folder, "input" + suffix)
            path.write_bytes(source.read())
        else:
            path = Path(source)
        decoded = Path(folder, "decoded.wav")
        # A Mac app opened from the Finder is not told where Homebrew is.
        places = os.pathsep.join(
            [os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"]
        )
        try:
            subprocess.run(
                [
                    shutil.which("ffmpeg", path=places) or "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    path,
                    "-vn",
                    "-c:a",
                    "pcm_f32le",
                ]
                + [decoded],
                check=True,
                capture_output=True,
            )
        except FileNotFoundError:
            raise ValueError(
                "Reading M4A and AAC files needs FFmpeg. Install it, or convert "
                "the recording to WAV."
            ) from None
        except subprocess.CalledProcessError:
            raise ValueError("The recording could not be read.") from None
        return io.BytesIO(decoded.read_bytes())


def save_wav(target, sample_rate, audio, subtype):
    """Write a WAV to a path or a file object, in the given sample format."""
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    # An ordinary WAV cannot pass 4 GB. RF64 is the same format without that limit.
    kind = "RF64" if audio.size * 4 > 4_000_000_000 else "WAV"
    with sf.SoundFile(target, "w", sample_rate, channels, subtype, format=kind) as file:
        for start in range(0, len(audio), 1_000_000):
            piece = audio[start : start + 1_000_000]
            if subtype in BITS:
                # Round to the format's steps, then move them to the top bits of
                # a 32-bit integer, which is how soundfile takes every size.
                scale = 2.0 ** (BITS[subtype] - 1)
                steps = np.rint(piece * np.float64(scale))
                steps = np.clip(steps, -scale, scale - 1).astype(np.int32)
                piece = steps << (32 - BITS[subtype])
            file.write(piece)


def save_mp3(target, sample_rate, audio):
    """Write a finished file as a 192 kbps MP3."""
    if sample_rate not in MP3_SAMPLE_RATES:
        audio, sample_rate = resample(audio, sample_rate, 48_000), 48_000
    sf.write(
        target,
        audio,
        sample_rate,
        format="MP3",
        bitrate_mode="CONSTANT",
        compression_level=(320 - 192) / (320 - 32),  # 0 is 320 kbps, 1 is 32.
    )


def output_names(name_a, name_b):
    """Name the two cleaned tracks, and the finished file (without an ending)."""
    stem_a, stem_b = Path(name_a).stem, Path(name_b).stem
    common = commonprefix([stem_a, stem_b]).rstrip(" _-")
    # The same name from two folders: keep the files apart. A Mac also treats
    # "Mic" and "mic" as one name.
    if stem_a.casefold() == stem_b.casefold():
        stem_a, stem_b = stem_a + "_A", stem_b + "_B"
    if len(common) < 3:
        common = "podcast"
    return f"{stem_a}_processed.wav", f"{stem_b}_processed.wav", f"{common}_mastered"


def sha256_file(path: Path) -> str:
    """Return a file's fingerprint, which changes if the file does."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def describe(sample_rate: int, audio: np.ndarray, subtype: str) -> AudioMetadata:
    """Return the facts about a recording that is already in memory."""
    return AudioMetadata(
        sample_rate_hz=int(sample_rate),
        channels=1 if audio.ndim == 1 else audio.shape[1],
        sample_count=len(audio),
        duration_ms=round(len(audio) * 1000 / sample_rate),
        sample_format=subtype,
        finite_samples=bool(np.all(np.isfinite(audio))),
    )


def _load_theme(path: Path, sample_rate: int, gain_db: float) -> np.ndarray:
    """Read a theme as two channels at the program's sample rate and level."""
    try:
        audio, theme_rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        raise ValueError("A theme file is missing or could not be read.") from None
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return apply_gain_db(resample(audio[:, :2], theme_rate, sample_rate), gain_db)


def add_themes(
    speech: np.ndarray,
    sample_rate: int,
    theme: ThemeAssets,
    intro_speech_anchor_ms: int,
    outro_final_word_anchor_ms: int,
) -> np.ndarray:
    """Place the intro and outro so that their markers meet the spoken words.

    `speech` has two channels. The result still needs `engine.finish_master`,
    because adding music changes the loudness and the peaks.
    """
    speech_start_ms = theme.intro_speech_marker_ms - intro_speech_anchor_ms
    if speech_start_ms < 0:
        raise ValueError("The intro speech anchor would place speech before time zero.")
    outro_start_ms = (
        speech_start_ms + outro_final_word_anchor_ms - theme.outro_final_word_marker_ms
    )
    if outro_start_ms < 0:
        raise ValueError("The outro marker would place the outro before time zero.")

    parts = (
        (0, _load_theme(theme.intro_path, sample_rate, theme.music_gain_db)),
        (round(speech_start_ms * sample_rate / 1000), speech),
        (
            round(outro_start_ms * sample_rate / 1000),
            _load_theme(theme.outro_path, sample_rate, theme.music_gain_db),
        ),
    )
    program = np.zeros(
        (max(start + len(part) for start, part in parts), 2), dtype=np.float32
    )
    for start, part in parts:
        program[start : start + len(part)] += part
    return program
