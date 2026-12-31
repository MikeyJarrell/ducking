"""A made-up two-microphone conversation, so the tests need no real recording."""

import numpy as np


def conversation(sr=48_000, seconds=8, sensitivity_b=1.0):
    """Return two tracks: A talks for the first half and B for the second.

    Each microphone hears the other person 20 dB quieter. The “voices” are
    tones whose level rises and falls, which is enough for levels and loudness.
    """
    time = np.arange(sr * seconds) / sr
    syllables = 0.6 + 0.4 * np.sin(2 * np.pi * 3 * time)
    voice_a = 0.15 * syllables * np.sin(2 * np.pi * 180 * time)
    voice_b = 0.15 * syllables * np.sin(2 * np.pi * 240 * time)
    voice_a[len(time) // 2 :] = 0
    voice_b[: len(time) // 2] = 0
    mic_a = voice_a + 0.1 * voice_b
    mic_b = sensitivity_b * (voice_b + 0.1 * voice_a)
    return mic_a.astype(np.float32), mic_b.astype(np.float32)


def all_speech(audio_16k, threshold=0.5):
    """Stand in for the speech detector, which does not hear tones as speech."""
    return [(0, len(audio_16k))]
