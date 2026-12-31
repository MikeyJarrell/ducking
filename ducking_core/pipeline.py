"""The whole job: two microphone recordings in, cleaned audio and a report out.

The web app, the Mac app, the episode check, and the Backstory service all call
`clean_pair`, so they give the same result.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import engine
from .contracts import NATURAL_CLEANUP, PODCAST_READY
from .speech import SPEECH_SAMPLE_RATE, find_speech

# The preset names shown in both apps.
PRESETS = {
    "Natural cleanup (recommended)": NATURAL_CLEANUP,
    "Podcast-ready": PODCAST_READY,
}


class QualityError(ValueError):
    """A check failed. `stage` says which one, and the message is for the user."""

    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


@dataclass
class CleanedPair:
    """Everything `clean_pair` made and measured. Each pair is (A, B)."""

    sample_rate: int
    stems: tuple
    envelopes: tuple
    stem_reports: tuple
    detection: dict
    ducking: dict | None  # None when ducking was skipped.
    mix: dict | None = None
    master: np.ndarray | None = None
    master_report: dict | None = None
    # Why there is no master, when one was asked for. The stems are still good
    # to inspect or repair by hand.
    problem: QualityError | None = None

    @property
    def passed(self):
        """Say whether every step ran and every check passed."""
        return (
            self.problem is None
            and self.ducking is not None
            and all(all(report["checks"].values()) for report in self.stem_reports)
        )


def _failed(checks):
    """List the names of the checks that failed."""
    return ", ".join(name for name, passed in checks.items() if not passed)


def _duck(audio, mono, sr, settings):
    """Build both envelopes, and skip ducking when it cannot be done safely."""

    def listen(track):
        audio_16k = engine.resample(track, sr, SPEECH_SAMPLE_RATE)
        return find_speech(audio_16k, settings.vad_threshold)

    with ThreadPoolExecutor() as pool:  # Both microphones at the same time.
        speech = list(pool.map(listen, mono))

    # If the two people are hard to tell apart, try once with a smaller margin.
    for dominance_db in dict.fromkeys(
        (settings.dominance_db, max(1.5, settings.dominance_db / 2))
    ):
        *envelopes, detection = engine.build_envelopes(
            *mono,
            sr,
            *speech,
            fade_ms=settings.fade_ms,
            duck_db=settings.duck_db,
            dominance_db=dominance_db,
        )
        if detection["passed"]:
            break

    ducking = None
    problem = None
    if not detection["passed"]:
        problem = QualityError(
            "detection",
            "The app could not tell the two speakers apart. Check that the two "
            "files are different microphones from the same conversation.",
        )
    else:
        ducking = engine.check_ducking(*audio, *envelopes, sr)
        if not ducking["passed"]:
            problem = QualityError(
                "ducking",
                "With these settings, a microphone was never fully on or never "
                "turned down for a whole second. Try a shorter fade.",
            )
    if problem:
        if settings.make_master:
            raise problem
        # Without a confident answer, leave both microphones as they were.
        envelopes = [np.ones(len(track), dtype=np.float32) for track in mono]
        ducking = None
    return envelopes, detection, ducking


def _process_stem(audio, sr, envelope, settings, gain_db):
    """Run one microphone through the chosen steps, in order."""
    if settings.make_master:
        audio = engine.remove_rumble(engine.to_one_channel(audio), sr)
        # A finished file quieter than usual gets quieter tracks, which need
        # less limiting.
        quieter = min(0.0, settings.target_lufs - PODCAST_READY.target_lufs)
        target = engine.STEM_TARGET_LUFS + quieter
        ceiling = min(settings.true_peak_ceiling_db, engine.STEM_PEAK_CEILING_DB)
    else:
        target = settings.target_lufs - engine.TWO_CHANNEL_LU
        ceiling = settings.true_peak_ceiling_db
    stem = engine.apply_gain_db(engine.apply_envelope(audio, envelope), gain_db)

    if settings.compress:
        if settings.normalize:
            # Bring the voice to a known level, so that the compressor's
            # threshold means the same thing for every recording.
            stem = engine.normalize_speech(stem, sr, target - 3.0, envelope)
        stem = engine.apply_compressor(
            stem,
            sr,
            threshold_db=settings.compressor_threshold_db,
            ratio=settings.compressor_ratio,
            attack_ms=settings.compressor_attack_ms,
            release_ms=settings.compressor_release_ms,
        )
    if settings.normalize:
        stem = engine.normalize_speech(
            stem, sr, target, envelope, ceiling_db=settings.true_peak_ceiling_db
        )
    limiting = {"limited_over_1_pct": 0.0, "max_limiting_db": 0.0}
    if settings.limit:
        stem, limiting = engine.apply_limiter(stem, sr, ceiling)
    return stem, limiting, target if settings.normalize else None


def clean_pair(
    audio_a, audio_b, sr, settings=PODCAST_READY, gains_db=(0.0, 0.0), progress=None
):
    """Clean two synchronized recordings, and make a master if asked to.

    `progress`, if given, is called with a percentage and a short message.
    Raises QualityError when no useful result is possible.
    """
    report = progress or (lambda percent, message: None)
    audio = (audio_a, audio_b)
    if len(audio_a) != len(audio_b):
        samples = abs(len(audio_a) - len(audio_b))
        seconds = samples / sr
        gap = f"{seconds:.2f} seconds" if seconds >= 0.01 else f"{samples} samples"
        raise QualityError(
            "input",
            f"The files differ in length by {gap}. Export both "
            "tracks with the same start and end points.",
        )
    if len(audio_a) == 0:
        raise QualityError("input", "The recordings are empty.")
    if not all(np.all(np.isfinite(track)) for track in audio):
        raise QualityError("input", "A recording has damaged samples.")

    report(10, "Finding who is speaking...")
    mono = [engine.to_mono(track) for track in audio]
    envelopes, detection, ducking = _duck(audio, mono, sr, settings)

    stems, stem_reports = [], []
    for index, name in enumerate("AB"):
        report(35 + 20 * index, f"Cleaning Speaker {name}...")
        stem, limiting, target = _process_stem(
            audio[index], sr, envelopes[index], settings, gains_db[index]
        )
        stems.append(stem)
        stem_reports.append(
            engine.check_stem(
                audio[index], stem, sr, envelopes[index], limiting, target
            )
        )

    result = CleanedPair(
        sr, tuple(stems), tuple(envelopes), tuple(stem_reports), detection, ducking
    )
    if settings.make_master:
        report(75, "Making the finished file...")
        try:
            _add_master(result, settings)
        except QualityError as problem:
            result.problem = problem
    return result


def _add_master(result, settings):
    """Mix the stems into a finished file, stopping at the first failed check."""
    for name, stem_report in zip("AB", result.stem_reports):
        if not all(stem_report["checks"].values()):
            raise QualityError(
                "stem",
                f"The cleaned track for Speaker {name} failed a check: "
                f"{_failed(stem_report['checks'])}.",
            )
    mix, result.mix = engine.check_mix(
        *result.stems, *result.envelopes, result.sample_rate
    )
    if not result.mix["passed"]:
        raise QualityError(
            "mix", f"The mix failed a check: {_failed(result.mix['checks'])}."
        )
    master, result.master_report = engine.finish_master(
        mix,
        result.sample_rate,
        settings.target_lufs,
        settings.true_peak_ceiling_db,
        result.mix["alone_a"],
        result.mix["alone_b"],
    )
    if not result.master_report["passed"]:
        raise QualityError(
            "master",
            "The finished file failed a check: "
            f"{_failed(result.master_report['checks'])}.",
        )
    result.master = master


# ============================================================
# THE REPORT SHOWN IN BOTH APPS
# ============================================================


def summarize(result):
    """Say in one or two sentences what happened."""
    if result.ducking is None and result.detection["passed"]:
        text = (
            "The app identified both speakers, but with these settings it could not "
            "turn the idle microphone down properly, so it left both microphones on. "
            "Try a shorter fade."
        )
    elif result.ducking is None:
        text = (
            "The app could not tell the two speakers apart with confidence, so it "
            "did not turn either microphone down."
        )
    else:
        text = "The app identified both speakers and turned down the idle microphone."
    if result.problem:
        text += f" There is no finished file. {result.problem} The cleaned tracks are "
        text += "still available."
    failed = [
        f"Speaker {name}: {_failed(report['checks'])}"
        for name, report in zip("AB", result.stem_reports)
        if not all(report["checks"].values())
    ]
    if failed and not result.problem:
        text += f" Failed checks: {'; '.join(failed)}."
    return text


def report_table(result):
    """Return the measurements as {column: [one text per row]}."""
    a, b = result.stem_reports
    ducking = result.ducking or {}
    master = result.master_report if result.master is not None else None

    def attenuation(label):
        value = ducking.get(f"speaker_{label}_attenuation_db")
        return "not ducked" if value is None else f"{-value:.1f} dB"

    table = {"": ["Loudness", "Highest peak", "Turned down by", "Limited"]}
    for name, label, stem in (("Speaker A", "a", a), ("Speaker B", "b", b)):
        table[name] = [
            f"{stem['input_lufs']:.1f} → {stem['output_lufs']:.1f} LUFS",
            f"{stem['input_peak_db']:.1f} → {stem['output_peak_db']:.1f} dB",
            attenuation(label),
            f"{stem['limited_over_1_pct']:.1f}% of the time",
        ]
    if master:
        table["Finished file"] = [
            f"{master['integrated_lufs']:.1f} LUFS",
            f"{master['true_peak_db']:.1f} dB",
            "",
            f"{master['limited_over_1_pct']:.1f}% of the time",
        ]
    return table
