"""Tests of the whole job, the speech detector, and reading and writing files."""

import io
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from ducking_core import NATURAL_CLEANUP, PODCAST_READY, QualityError, clean_pair
from ducking_core import media, speech
from ducking_core.pipeline import report_table, summarize

from .synthetic import all_speech, conversation

SR = 48_000


class DetectorTests(unittest.TestCase):
    def test_model_loads_and_hears_no_speech_in_silence(self):
        self.assertEqual(speech.find_speech(np.zeros(16_000 * 3, dtype=np.float32)), [])

    def test_probabilities_become_padded_regions(self):
        # 1 second of speech, a 0.3-second pause, 1 second, then a long silence,
        # then a blip that is too short to count.
        second = 16_000 / speech.WINDOW
        scores = np.concatenate(
            [np.zeros(10), np.ones(int(second)), np.zeros(int(second * 0.3))]
            + [np.ones(int(second)), np.zeros(40), np.ones(3), np.zeros(40)]
        )
        audio = np.zeros(len(scores) * speech.WINDOW, dtype=np.float32)
        with patch.object(speech, "speech_probabilities", return_value=scores):
            regions = speech.find_speech(audio)
        end = (10 + 2 * int(second) + int(second * 0.3)) * speech.WINDOW
        self.assertEqual(
            regions, [(10 * speech.WINDOW - speech.PADDING, end + speech.PADDING)]
        )


@patch("ducking_core.pipeline.find_speech", all_speech)
class PipelineTests(unittest.TestCase):
    def test_podcast_ready_makes_a_master_that_passes(self):
        result = clean_pair(*conversation(), SR, PODCAST_READY)
        self.assertIsNone(result.problem)
        self.assertEqual(result.master.shape, (len(result.stems[0]), 2))
        self.assertIn("Finished file", report_table(result))
        self.assertIn("identified both speakers", summarize(result))

    def test_natural_cleanup_only_turns_things_down(self):
        mic_a, mic_b = conversation()
        result = clean_pair(mic_a, mic_b, SR, NATURAL_CLEANUP)
        self.assertIsNone(result.master)
        half = slice(SR, len(mic_a) // 2 - SR)
        np.testing.assert_array_equal(result.stems[0][half], mic_a[half])
        self.assertTrue(np.all(np.abs(result.stems[1]) <= np.abs(mic_b)))

    def test_uncertain_detection_leaves_the_tracks_alone(self):
        mic, _ = conversation()
        result = clean_pair(mic, mic, SR, NATURAL_CLEANUP)
        self.assertIsNone(result.ducking)
        np.testing.assert_array_equal(result.stems[1], mic)
        self.assertIn("did not turn either", summarize(result))
        with self.assertRaisesRegex(QualityError, "tell the two speakers apart"):
            clean_pair(mic, mic, SR, PODCAST_READY)

    def test_a_failed_master_keeps_the_cleaned_tracks(self):
        with patch("ducking_core.engine.MASTER_LOUDNESS_TOLERANCE_LU", -1):
            result = clean_pair(*conversation(), SR, PODCAST_READY)
        self.assertIsNone(result.master)
        self.assertEqual(result.problem.stage, "master")
        self.assertEqual(len(result.stems), 2)
        self.assertIn("no finished file", summarize(result))

    def test_stereo_recordings_keep_two_channels(self):
        tracks = [np.stack([mic, mic], axis=1) for mic in conversation()]
        result = clean_pair(*tracks, SR, NATURAL_CLEANUP)
        self.assertEqual(result.stems[0].shape, tracks[0].shape)
        self.assertIsNotNone(clean_pair(*tracks, SR, PODCAST_READY).master)

    def test_every_allowed_duck_level_and_fade_works(self):
        for change in ({"duck_db": -1}, {"duck_db": -6}, {"duck_db": -40}):
            for fade_ms in (10, 1000):
                with self.subTest(**change, fade_ms=fade_ms):
                    settings = replace(PODCAST_READY, fade_ms=fade_ms, **change)
                    result = clean_pair(*conversation(), SR, settings)
                    self.assertTrue(result.passed, summarize(result))

    def test_a_voice_on_one_side_of_a_stereo_file(self):
        mono = conversation()
        tracks = [np.stack([mic, np.zeros_like(mic)], axis=1) for mic in mono]
        one_sided = clean_pair(*tracks, SR, PODCAST_READY)
        self.assertTrue(one_sided.passed, summarize(one_sided))
        np.testing.assert_allclose(
            one_sided.master, clean_pair(*mono, SR, PODCAST_READY).master, atol=1e-4
        )

    def test_a_quieter_target_makes_quieter_tracks(self):
        settings = replace(PODCAST_READY, target_lufs=-20.0)
        for report in clean_pair(*conversation(), SR, settings).stem_reports:
            self.assertAlmostEqual(report["output_lufs"], -23, delta=0.5)

    def test_a_failed_track_check_is_not_a_success(self):
        result = clean_pair(*conversation(), SR, NATURAL_CLEANUP, (40.0, 40.0))
        self.assertIsNone(result.problem)
        self.assertFalse(result.passed)
        self.assertIn("no clipping", summarize(result))

    def test_bad_input_is_explained(self):
        mic_a, mic_b = conversation()
        with self.assertRaisesRegex(QualityError, "differ in length by 1.00 seconds"):
            clean_pair(mic_a, mic_b[SR:], SR)
        with self.assertRaisesRegex(QualityError, "by 5 samples"):
            clean_pair(mic_a, mic_b[5:], SR)
        with self.assertRaisesRegex(ValueError, "could not be read"):
            media.load_audio(io.BytesIO(b"not audio"), "a.wav")
        damaged = mic_a.copy()
        damaged[5] = np.nan
        with self.assertRaisesRegex(QualityError, "damaged"):
            clean_pair(damaged, mic_b, SR)


class FileTests(unittest.TestCase):
    def test_wav_formats_survive_a_round_trip(self):
        audio, _ = conversation(seconds=2)
        for subtype, step in (("PCM_16", 2**-15), ("PCM_24", 2**-23), ("FLOAT", 0)):
            with self.subTest(subtype):
                file = io.BytesIO()
                media.save_wav(file, SR, audio, subtype)
                file.seek(0)
                rate, again, saved_as = media.load_audio(file, "x.WAV")
                self.assertEqual((rate, saved_as), (SR, subtype))
                np.testing.assert_allclose(again, audio, atol=step)

    def test_loud_samples_are_clipped_and_do_not_wrap_around(self):
        file = io.BytesIO()
        media.save_wav(file, SR, np.array([1.5, -1.5], dtype=np.float32), "PCM_16")
        file.seek(0)
        self.assertEqual(sf.read(file, dtype="int16")[0].tolist(), [32767, -32768])

    def test_mp3_is_192_kbps(self):
        audio = np.stack(conversation(seconds=8), axis=1)
        file = io.BytesIO()
        media.save_mp3(file, SR, audio)
        kbps = len(file.getvalue()) * 8 / 8 / 1000
        self.assertAlmostEqual(kbps, 192, delta=5)
        media.save_mp3(io.BytesIO(), 96_000, audio)  # A rate MP3 does not have.

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs FFmpeg")
    def test_m4a_can_be_read(self):
        with tempfile.TemporaryDirectory() as folder:
            wav, m4a = Path(folder, "a.wav"), Path(folder, "a.m4a")
            sf.write(wav, conversation(seconds=2)[0], SR)
            subprocess.run(["ffmpeg", "-v", "error", "-i", wav, m4a], check=True)
            for source in (m4a, io.BytesIO(m4a.read_bytes())):
                rate, audio, subtype = media.load_audio(source, "a.m4a")
                self.assertEqual((rate, subtype), (SR, "PCM_24"))
                self.assertAlmostEqual(len(audio) / SR, 2, delta=0.1)

    def test_output_names(self):
        self.assertEqual(
            media.output_names("lowe_host.WAV", "lowe_guest.WAV"),
            ("lowe_host_processed.wav", "lowe_guest_processed.wav", "lowe_mastered"),
        )
        self.assertEqual(media.output_names("a.wav", "b.wav")[2], "podcast_mastered")
        same = media.output_names("one/mic.wav", "two/mic.wav")
        self.assertEqual(len(set(same)), 3)
        same = media.output_names("one/Mic.wav", "two/mic.wav")
        self.assertEqual(len({name.casefold() for name in same}), 3)


if __name__ == "__main__":
    unittest.main()
