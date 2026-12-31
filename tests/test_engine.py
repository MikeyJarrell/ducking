"""Tests of the individual processing steps."""

import unittest

import numpy as np

from ducking_core import engine

from .synthetic import conversation

SR = 48_000


def tone(level, seconds=4, pitch=220, sr=SR):
    return (level * np.sin(2 * np.pi * pitch * np.arange(sr * seconds) / sr)).astype(
        np.float32
    )


def envelopes(mic_a, mic_b, **changes):
    speech = [(0, len(mic_a) // 3)]  # Positions are counted at 16 kHz.
    options = {"fade_ms": 20, "duck_db": -12, "dominance_db": 3} | changes
    return engine.build_envelopes(mic_a, mic_b, SR, speech, speech, **options)


class EnvelopeTests(unittest.TestCase):
    def test_a_more_sensitive_microphone_does_not_win_every_time(self):
        # Microphone B is three times as sensitive, so it is louder even when
        # A talks quietly into the other one.
        mic_a, mic_b = conversation(sensitivity_b=3.0)
        gain_a, gain_b, detection = envelopes(mic_a, mic_b)

        half, margin = len(mic_a) // 2, SR // 5
        first, second = slice(margin, half - margin), slice(half + margin, -margin)
        self.assertGreater(gain_a[first].min(), 0.99)
        self.assertLess(gain_b[first].max(), 0.26)
        self.assertLess(gain_a[second].max(), 0.26)
        self.assertGreater(gain_b[second].min(), 0.99)
        self.assertTrue(detection["passed"])

    def test_no_speech_leaves_both_microphones_open(self):
        gain_a, gain_b, detection = engine.build_envelopes(
            tone(0.1), tone(0.05), SR, [], [], fade_ms=20, duck_db=-12, dominance_db=3
        )
        np.testing.assert_allclose(gain_a, 1.0)
        np.testing.assert_allclose(gain_b, 1.0)
        self.assertFalse(detection["passed"])

    def test_fades_have_no_jumps(self):
        gain_a, _, _ = envelopes(*conversation(), fade_ms=150)
        self.assertLess(np.max(np.abs(np.diff(gain_a))), 0.001)

    def test_ducking_is_measured(self):
        mic_a, mic_b = conversation()
        gain_a, gain_b, _ = envelopes(mic_a, mic_b)
        result = engine.check_ducking(mic_a, mic_b, gain_a, gain_b, SR, -12)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["speaker_a_attenuation_db"], -12, delta=0.5)

        wide_open = np.ones(len(mic_a), dtype=np.float32)
        result = engine.check_ducking(mic_a, mic_b, wide_open, gain_b, SR, -12)
        self.assertFalse(result["passed"])


class LevelTests(unittest.TestCase):
    def test_loudness_matches_the_standard(self):
        # BS.1770: a full-scale 997 Hz tone on one channel is -3.01 LUFS.
        reference = tone(1.0, pitch=997)
        for channels, expected in (
            (reference, -3.01),
            (np.stack([reference] * 2, 1), 0),
        ):
            self.assertAlmostEqual(engine.measure_lufs(channels, SR), expected, 1)

    def test_loudness_ignores_silence(self):
        speech = tone(0.05)
        padded = np.concatenate([speech, np.zeros(SR * 4, dtype=np.float32)])
        self.assertAlmostEqual(
            engine.measure_lufs(speech, SR), engine.measure_lufs(padded, SR), delta=0.3
        )

    def test_short_and_silent_recordings_have_a_loudness(self):
        self.assertEqual(engine.measure_lufs(np.zeros(SR, dtype=np.float32), SR), -70)
        self.assertEqual(engine.measure_lufs(np.zeros(0, dtype=np.float32), SR), -70)
        self.assertGreater(engine.measure_lufs(tone(0.5)[: SR // 10], SR), -20)

    def test_limiter_holds_a_single_peak(self):
        audio = np.zeros(SR, dtype=np.float32)
        audio[SR // 2] = 1.0
        limited, report = engine.apply_limiter(audio, SR, ceiling_db=-3)
        self.assertLessEqual(engine.peak_db(limited), -3 + 1e-4)
        self.assertGreater(report["max_limiting_db"], 2.9)

    def test_joins_between_pieces_are_inaudible(self):
        # Compress a 65-second recording in 30-second pieces, then compare the
        # samples around a join with the same stretch processed on its own.
        audio = tone(0.3, seconds=65, sr=8_000) * (1 + 0.5 * tone(1, 65, 0.7, 8_000))
        options = {"threshold_db": -24, "ratio": 2, "attack_ms": 10, "release_ms": 150}
        whole = engine.apply_compressor(audio, 8_000, **options)
        middle = slice(20 * 8_000, 40 * 8_000)
        alone = engine.apply_compressor(audio[middle], 8_000, **options)
        np.testing.assert_allclose(
            whole[middle][8_000:-8_000], alone[8_000:-8_000], atol=1e-5
        )

    def test_normalizing_stops_before_ordinary_peaks_reach_the_ceiling(self):
        audio = tone(0.01)
        result = engine.normalize_speech(
            audio, SR, -5, np.ones(len(audio)), ceiling_db=-6
        )
        self.assertAlmostEqual(engine.peak_db(result), -6, delta=0.1)

    def test_rumble_filter_spares_the_voice(self):
        def change(pitch):
            audio = tone(0.5, pitch=pitch)
            return engine.rms_db(engine.remove_rumble(audio, SR)) - engine.rms_db(audio)

        self.assertLess(change(20), -15)
        self.assertGreater(change(220), -1)


class MasterTests(unittest.TestCase):
    def finish(self, mix, **options):
        half = np.arange(len(mix)) < len(mix) // 2
        return engine.finish_master(mix, SR, -16, -1, half, ~half, **options)

    def test_master_has_two_channels_at_the_target_loudness(self):
        mic_a, mic_b = conversation()
        master, report = self.finish(mic_a + mic_b)
        self.assertEqual(master.shape, (len(mic_a), 2))
        self.assertTrue(report["passed"], report["checks"])
        self.assertAlmostEqual(engine.measure_lufs(master, SR), -16, delta=0.2)
        self.assertLessEqual(engine.measure_true_peak_db(master), -1)

    def test_stereo_program_gets_the_same_target(self):
        mix = np.stack([tone(0.02), tone(0.03, pitch=330)], axis=1)
        master, report = engine.finish_master(mix, SR, -16, -1)
        self.assertTrue(report["passed"], report["checks"])
        self.assertAlmostEqual(engine.measure_lufs(master, SR), -16, delta=0.2)

    def test_unbalanced_speakers_fail(self):
        mix = tone(0.1)
        mix[: len(mix) // 2] *= 0.25
        report = self.finish(mix)[1]
        self.assertFalse(report["checks"]["speakers balanced"])

    def test_heavy_limiting_fails(self):
        # Short bursts far above the average loudness.
        mix = tone(0.01, seconds=8)
        for start in range(0, len(mix), SR // 4):
            mix[start : start + SR // 200] *= 80
        report = self.finish(mix)[1]
        self.assertFalse(report["checks"]["gentle limiting"])

    def test_mix_check_finds_a_missing_speaker(self):
        mic_a, mic_b = conversation()
        gain_a, gain_b, _ = envelopes(mic_a, mic_b)
        self.assertTrue(engine.check_mix(mic_a, mic_b, gain_a, gain_b, SR)[1]["passed"])
        silent = np.zeros_like(mic_b)
        result = engine.check_mix(mic_a, silent, gain_a, gain_b, SR)[1]
        self.assertFalse(result["checks"]["speaker B audible"])


if __name__ == "__main__":
    unittest.main()
