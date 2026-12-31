"""Tests of edit plans, theme music, and the service that Backstory calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from ducking_core import (
    DuckingCore,
    EditInterval,
    OutputTargets,
    RenderRequest,
    SourceAsset,
    SourceRole,
    ThemeAssets,
)
from ducking_core.editing import (
    apply_identical_edits,
    fade_edges,
    kept_sample_intervals,
)
from ducking_core.media import add_themes, sha256_file

from .synthetic import all_speech, conversation


class SynchronizedEditingTests(unittest.TestCase):
    """Protect the shared source-time edit behavior."""

    def test_same_trim_and_cut_are_applied_to_both_tracks(self):
        host = np.arange(1_000, dtype=np.float32)
        guest = host + 10_000
        trim = EditInterval(100, 900)
        cuts = (EditInterval(400, 600),)

        edited_host, edited_guest = apply_identical_edits(
            host,
            guest,
            1_000,
            trim,
            cuts,
            crossfade_ms=10,
        )

        self.assertEqual(len(edited_host), 590)
        self.assertEqual(len(edited_host), len(edited_guest))
        np.testing.assert_allclose(edited_guest - edited_host, 10_000)

    def test_source_time_boundaries_round_once_for_both_tracks(self):
        intervals = kept_sample_intervals(
            44_100,
            44_100,
            EditInterval(100, 900),
            (EditInterval(333, 667),),
        )

        self.assertEqual(intervals, ((4_410, 14_685), (29_415, 39_690)))

    def test_edges_fade_in_and_out(self):
        audio = np.ones(1_000, dtype=np.float32)
        faded = fade_edges(audio, 1_000)
        self.assertEqual((faded[0], faded[-1], faded[500]), (0, 0, 1))
        self.assertEqual(audio[0], 1)  # The original is unchanged.


class ThemeAssemblyTests(unittest.TestCase):
    """Keep the measured theme markers exact to the millisecond."""

    def test_theme_markers_align_with_confirmed_speech_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intro = np.zeros((10_000, 2), dtype=np.float32)
            outro = np.zeros((20_000, 2), dtype=np.float32)
            intro[8_197] = 0.25
            outro[16_196] = 0.5
            sf.write(root / "intro.wav", intro, 1_000, subtype="FLOAT")
            sf.write(root / "outro.wav", outro, 1_000, subtype="FLOAT")
            theme = ThemeAssets(
                version="test",
                intro_path=root / "intro.wav",
                outro_path=root / "outro.wav",
            )
            speech = np.zeros((30_000, 2), dtype=np.float32)
            speech[1_000] = 0.75
            speech[25_000] = 0.75

            program = add_themes(
                speech,
                1_000,
                theme,
                intro_speech_anchor_ms=1_000,
                outro_final_word_anchor_ms=25_000,
            )

            # The intro beat and opening speech sample meet at exactly 8,197 ms.
            self.assertAlmostEqual(float(program[8_197, 0]), 1.0, places=5)
            # The outro marker and confirmed final word meet at 32,197 ms.
            self.assertAlmostEqual(float(program[32_197, 0]), 1.25, places=5)


class ConcreteCoreTests(unittest.TestCase):
    """Exercise the public media-inspection boundary."""

    def test_inspect_verifies_checksum_and_media_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "host.wav"
            wavfile.write(path, 48_000, np.zeros(48_000, dtype=np.float32))
            source = SourceAsset(path, SourceRole.HOST, sha256_file(path))

            metadata = DuckingCore().inspect(source)

            self.assertEqual(metadata.sample_rate_hz, 48_000)
            self.assertEqual(metadata.channels, 1)
            self.assertEqual(metadata.duration_ms, 1_000)
            self.assertTrue(metadata.finite_samples)

    @patch("ducking_core.pipeline.find_speech", all_speech)
    def test_render_edits_the_tracks_and_finishes_the_program(self):
        rate = 48_000
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for role, audio in zip(SourceRole, conversation(rate, seconds=30)):
                path = root / f"{role}.wav"
                wavfile.write(path, rate, audio)
                sources.append(SourceAsset(path, role, sha256_file(path)))
            music = np.random.default_rng(1).normal(0, 0.05, (rate * 5, 2))
            sf.write(root / "theme.wav", music, rate)
            request = RenderRequest(
                idempotency_key="synthetic-render",
                host=sources[0],
                guest=sources[1],
                output=OutputTargets(root / "output", write_program_master=True),
                trim=EditInterval(1_000, 29_000),
                cuts=(EditInterval(5_000, 7_000),),
                theme=ThemeAssets(
                    "test",
                    root / "theme.wav",
                    root / "theme.wav",
                    intro_speech_marker_ms=3_000,
                    outro_final_word_marker_ms=2_000,
                ),
                intro_speech_anchor_ms=100,
                outro_final_word_anchor_ms=25_000,
            )

            result = DuckingCore().render(request)

            self.assertTrue(result.quality.checks_passed, result.quality.checks)
            self.assertIn("program: peaks below the ceiling", result.quality.checks)
            names = [asset.path.name for asset in result.outputs]
            self.assertEqual(
                names,
                ["host_cleaned.wav", "guest_cleaned.wav"]
                + ["speech_master.wav", "program_master.wav"],
            )
            for asset in result.outputs:
                info = sf.info(asset.path)
                self.assertEqual(info.frames, asset.metadata.sample_count)
                self.assertEqual(info.channels, asset.metadata.channels)
                self.assertEqual(info.subtype, asset.metadata.sample_format)
            # 28 seconds, less a 2-second cut and its 10 ms crossfade.
            self.assertEqual(result.outputs[0].metadata.duration_ms, 25_990)
            self.assertAlmostEqual(result.quality.integrated_lufs, -16, delta=0.5)


if __name__ == "__main__":
    unittest.main()
