"""The service that Backstory calls: a request with an edit plan in, files out."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import engine
from .contracts import (
    CORE_API_VERSION,
    AudioMetadata,
    CoreErrorCode,
    CoreProcessingError,
    CoreWarning,
    OutputAsset,
    OutputKind,
    QualityMeasurements,
    RenderRequest,
    RenderResult,
    SourceAsset,
    TrimSuggestion,
    WarningCode,
)
from .editing import apply_identical_edits, fade_edges
from .media import add_themes, describe, load_audio, save_wav, sha256_file
from .pipeline import QualityError, clean_pair
from .speech import SPEECH_SAMPLE_RATE, find_speech

ENGINE_VERSION = "2.0.0"

# Which error code to report for each stage of the pipeline.
STAGE_CODES = {
    "input": CoreErrorCode.DECODE_FAILED,
    "detection": CoreErrorCode.SPEAKER_DETECTION_FAILED,
    "ducking": CoreErrorCode.DUCKING_GATE_FAILED,
    "stem": CoreErrorCode.STEM_GATE_FAILED,
    "mix": CoreErrorCode.MIX_GATE_FAILED,
    "master": CoreErrorCode.MASTER_GATE_FAILED,
}

OUTPUT_NAMES = {
    OutputKind.CLEANED_HOST: "host_cleaned.wav",
    OutputKind.CLEANED_GUEST: "guest_cleaned.wav",
    OutputKind.SPEECH_MASTER: "speech_master.wav",
    OutputKind.PROGRAM_MASTER: "program_master.wav",
}


def _require(condition: bool, code: CoreErrorCode, message: str) -> None:
    """Stop with a stable error code unless the condition is true."""
    if not condition:
        raise CoreProcessingError(code, message)


class DuckingCore:
    """Run two-track requests. It knows nothing about users or episodes."""

    api_version = CORE_API_VERSION
    engine_version = ENGINE_VERSION

    def _load(self, source: SourceAsset) -> tuple[AudioMetadata, np.ndarray]:
        """Read one source and confirm that it is the file that was registered."""
        _require(
            source.path.is_file(),
            CoreErrorCode.DECODE_FAILED,
            "The source file could not be found.",
        )
        _require(
            source.path.suffix.lower() == ".wav",
            CoreErrorCode.UNSUPPORTED_FORMAT,
            "Each source must be a WAV file.",
        )
        _require(
            sha256_file(source.path) == source.sha256,
            CoreErrorCode.DECODE_FAILED,
            "The source checksum does not match the immutable asset record.",
        )
        try:
            sample_rate, audio, subtype = load_audio(source.path)
        except (OSError, RuntimeError, ValueError) as error:
            raise CoreProcessingError(
                CoreErrorCode.DECODE_FAILED, "The WAV source could not be decoded."
            ) from error
        metadata = describe(sample_rate, audio, subtype)
        _require(
            metadata.sample_count > 0,
            CoreErrorCode.EMPTY_SOURCE,
            "The source recording is empty.",
        )
        _require(
            sample_rate in (44_100, 48_000),
            CoreErrorCode.UNSUPPORTED_FORMAT,
            "The source sample rate must be 44.1 or 48 kHz.",
        )
        _require(
            metadata.channels == 1,
            CoreErrorCode.UNSUPPORTED_FORMAT,
            "Each source must contain one isolated microphone channel.",
        )
        _require(
            metadata.finite_samples,
            CoreErrorCode.DECODE_FAILED,
            "The source contains non-finite audio samples.",
        )
        return metadata, audio

    def _load_pair(self, host: SourceAsset, guest: SourceAsset):
        """Read both sources and confirm that they have the same length and rate."""
        host_facts, host_audio = self._load(host)
        guest_facts, guest_audio = self._load(guest)
        _require(
            host_facts.sample_rate_hz == guest_facts.sample_rate_hz
            and host_facts.sample_count == guest_facts.sample_count,
            CoreErrorCode.SOURCE_MISMATCH,
            "The two microphone recordings are not synchronized.",
        )
        return (host_facts, guest_facts), (host_audio, guest_audio)

    def inspect(self, source: SourceAsset) -> AudioMetadata:
        """Verify one source and return the facts about it."""
        return self._load(source)[0]

    def suggest_trim(self, host: SourceAsset, guest: SourceAsset) -> TrimSuggestion:
        """Suggest where the conversation starts and ends, without cutting."""
        facts, tracks = self._load_pair(host, guest)
        rate = facts[0].sample_rate_hz
        regions = [
            region
            for audio in tracks
            for region in find_speech(engine.resample(audio, rate, SPEECH_SAMPLE_RATE))
        ]
        _require(
            bool(regions),
            CoreErrorCode.SPEAKER_DETECTION_FAILED,
            "No speech was detected, so trim points could not be suggested.",
        )
        samples_per_ms = SPEECH_SAMPLE_RATE / 1000
        first = round(min(start for start, _ in regions) / samples_per_ms)
        last = round(max(end for _, end in regions) / samples_per_ms)
        return TrimSuggestion(
            start_ms=max(0, first - 500),
            end_ms=min(facts[0].duration_ms, last + 500),
            confidence=0.8,
            reason="First and last detected speech on either track, with padding.",
        )

    def render(self, request: RenderRequest) -> RenderResult:
        """Apply the edits, clean and finish the audio, and write the files."""
        try:
            return self._render(request)
        except QualityError as error:
            raise CoreProcessingError(STAGE_CODES[error.stage], str(error)) from error
        except ValueError as error:
            raise CoreProcessingError(
                CoreErrorCode.INVALID_EDIT_PLAN, str(error)
            ) from error
        except OSError as error:
            raise CoreProcessingError(
                CoreErrorCode.OUTPUT_FAILED, "An audio file could not be written."
            ) from error

    def _render(self, request: RenderRequest) -> RenderResult:
        wants_program = request.output.write_program_master
        if wants_program and (
            request.theme is None
            or request.intro_speech_anchor_ms is None
            or request.outro_final_word_anchor_ms is None
        ):
            raise ValueError(
                "A program with music needs the themes and both speech anchors."
            )

        settings = request.settings
        facts, tracks = self._load_pair(request.host, request.guest)
        rate = facts[0].sample_rate_hz
        tracks = apply_identical_edits(*tracks, rate, request.trim, request.cuts)
        if request.trim is not None:
            tracks = tuple(fade_edges(track, rate) for track in tracks)

        cleaned = clean_pair(
            *tracks, rate, settings, (request.host_gain_db, request.guest_gain_db)
        )
        if cleaned.problem:
            raise cleaned.problem

        master, report = cleaned.master, cleaned.master_report
        if master is None:
            # Natural cleanup has no finishing steps, so its speech file is the
            # plain sum of the two tracks with its peaks protected.
            mix = engine.to_mono(cleaned.stems[0]) + engine.to_mono(cleaned.stems[1])
            mix, _ = engine.apply_limiter(mix, rate, settings.true_peak_ceiling_db)
            master = np.repeat(mix[:, np.newaxis], 2, axis=1)
            report = {
                "integrated_lufs": engine.measure_lufs(master, rate),
                "true_peak_db": engine.measure_true_peak_db(master),
                "limited_over_1_pct": 0.0,
                "checks": {},
            }

        checks = {}
        for prefix, stage in (
            ("ducking", cleaned.ducking),
            ("host", cleaned.stem_reports[0]),
            ("guest", cleaned.stem_reports[1]),
            ("mix", cleaned.mix),
            ("speech_master", report),
        ):
            for name, passed in (stage or {"checks": {}})["checks"].items():
                checks[f"{prefix}: {name}"] = bool(passed)

        final, balance = master, report.get("speaker_balance_db", 0.0)
        if wants_program:
            final, report = engine.finish_master(
                add_themes(
                    master,
                    rate,
                    request.theme,
                    request.intro_speech_anchor_ms,
                    request.outro_final_word_anchor_ms,
                ),
                rate,
                settings.target_lufs,
                settings.true_peak_ceiling_db,
            )
            if not report["passed"]:
                failed = [name for name, ok in report["checks"].items() if not ok]
                raise QualityError(
                    "master", f"The program failed a check: {', '.join(failed)}."
                )
            checks.update(
                {f"program: {name}": ok for name, ok in report["checks"].items()}
            )

        files = []
        if request.output.write_cleaned_stems:
            files += [
                (OutputKind.CLEANED_HOST, cleaned.stems[0], facts[0].sample_format),
                (OutputKind.CLEANED_GUEST, cleaned.stems[1], facts[1].sample_format),
            ]
        if request.output.write_speech_master:
            files.append((OutputKind.SPEECH_MASTER, master, "PCM_24"))
        if wants_program:
            files.append((OutputKind.PROGRAM_MASTER, final, "PCM_24"))
        request.output.directory.mkdir(parents=True, exist_ok=True)
        outputs = tuple(
            self._write(request.output.directory, rate, *file) for file in files
        )

        warnings = ()
        if cleaned.ducking is None:
            warnings = (
                CoreWarning(
                    WarningCode.DUCKING_BYPASSED,
                    "Speaker separation was uncertain, so ducking was bypassed.",
                ),
            )
        host, guest = cleaned.stem_reports
        return RenderResult(
            api_version=self.api_version,
            engine_version=self.engine_version,
            idempotency_key=request.idempotency_key,
            sources=facts,
            outputs=outputs,
            quality=QualityMeasurements(
                integrated_lufs=report["integrated_lufs"],
                true_peak_db=report["true_peak_db"],
                clipped_sample_count=int(np.sum(np.abs(final) >= 1.0)),
                host_speech_lufs=host["output_lufs"],
                guest_speech_lufs=guest["output_lufs"],
                host_speech_coverage_pct=host["open_pct"],
                guest_speech_coverage_pct=guest["open_pct"],
                limiter_over_1_db_pct=report["limited_over_1_pct"],
                speaker_balance_db=balance,
                duration_ms=round(len(final) * 1000 / rate),
                checks=checks,
            ),
            warnings=warnings,
        )

    @staticmethod
    def _write(
        directory: Path, rate: int, kind: OutputKind, audio: np.ndarray, subtype: str
    ) -> OutputAsset:
        """Write one WAV and describe it."""
        path = directory / OUTPUT_NAMES[kind]
        save_wav(path, rate, audio, subtype)
        return OutputAsset(
            kind, path, sha256_file(path), describe(rate, audio, subtype)
        )
