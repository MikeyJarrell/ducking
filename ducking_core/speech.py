"""Find the stretches of a recording that contain speech.

The detector is Silero VAD (MIT License, https://github.com/snakers4/silero-vad).
Its model file, silero_vad.onnx, is included in this package and runs with
ONNX Runtime, so nothing is downloaded and PyTorch is not needed. The model
file is `silero_vad_16k_sequence.onnx` from silero-vad 6.2.3.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime

SPEECH_SAMPLE_RATE = 16_000  # The model hears audio at 16 kHz.
WINDOW = 512  # The model scores one 32-millisecond window at a time...
CONTEXT = 64  # ...and also sees the last 64 samples of the window before it.
WINDOWS_PER_CALL = 8_192  # About four minutes, which keeps memory use small.

MIN_SPEECH = int(0.250 * SPEECH_SAMPLE_RATE)  # Drop speech shorter than this.
MIN_SILENCE = int(0.500 * SPEECH_SAMPLE_RATE)  # Ignore pauses shorter than this.
PADDING = int(0.030 * SPEECH_SAMPLE_RATE)  # Widen each region a little.


@lru_cache(maxsize=1)
def _model():
    """Load the detector once per process. It is safe to share across threads."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(Path(__file__).with_name("silero_vad.onnx")),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def speech_probabilities(audio_16k):
    """Return the probability of speech in each 512-sample window."""
    count = -(-len(audio_16k) // WINDOW)  # Round up, so the last bit is scored.
    padded = np.zeros(CONTEXT + count * WINDOW, dtype=np.float32)
    padded[CONTEXT : CONTEXT + len(audio_16k)] = audio_16k
    # Each row is one window with the 64 samples before it.
    windows = np.lib.stride_tricks.sliding_window_view(padded, CONTEXT + WINDOW)
    windows = windows[::WINDOW]

    # h and c are the model's memory of what it has heard so far.
    h = np.zeros((1, 1, 128), dtype=np.float32)
    c = np.zeros((1, 1, 128), dtype=np.float32)
    scores = []
    for start in range(0, count, WINDOWS_PER_CALL):
        batch = np.ascontiguousarray(windows[start : start + WINDOWS_PER_CALL])
        score, h, c = _model().run(None, {"input": batch, "h": h, "c": c})
        scores.append(score.ravel())
    return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


def find_speech(audio_16k, threshold=0.5):
    """Return the (start, end) sample positions of each stretch of speech.

    Speech starts when the probability reaches the threshold and ends when it
    stays below a slightly lower level for half a second. This is Silero's
    method for turning probabilities into regions.
    """
    total = len(audio_16k)
    exit_threshold = max(threshold - 0.15, 0.01)
    regions = []
    start = None  # Where the current stretch of speech began.
    quiet_since = None  # Where a possible end of that stretch began.

    for index, probability in enumerate(speech_probabilities(audio_16k)):
        position = index * WINDOW
        if probability >= threshold:
            quiet_since = None
            if start is None:
                start = position
        elif probability < exit_threshold and start is not None:
            if quiet_since is None:
                quiet_since = position
            if position - quiet_since >= MIN_SILENCE:
                if quiet_since - start > MIN_SPEECH:
                    regions.append((start, quiet_since))
                start = quiet_since = None
    if start is not None and total - start > MIN_SPEECH:
        regions.append((start, total))

    # Pauses are at least half a second, so padded regions cannot overlap.
    return [
        (max(0, first - PADDING), min(total, last + PADDING)) for first, last in regions
    ]
