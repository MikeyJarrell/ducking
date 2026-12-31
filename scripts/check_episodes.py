#!/usr/bin/env python3
"""Run Podcast-ready on real episodes and check the results with FFmpeg.

The folder has one subfolder per episode, each with one WAV whose name contains
“host” and one whose name contains “guest”. Name episodes to run only those.

    python scripts/check_episodes.py FOLDER [EPISODE ...] [--report FILE.json]
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ducking_core.contracts import PODCAST_READY  # noqa: E402
from ducking_core.media import load_audio, save_mp3, save_wav  # noqa: E402
from ducking_core.pipeline import clean_pair  # noqa: E402


def find_source(folder, role):
    """Find the raw recording of one person, or None."""
    matches = [
        path
        for path in folder.glob("*.[wW][aA][vV]")
        if role in path.stem.lower()
        and not re.search("processed|master", path.stem.lower())
    ]
    return matches[0] if len(matches) == 1 else None


def measure_with_ffmpeg(path):
    """Measure loudness and true peak with a program that is not ours."""
    output = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path]
        + ["-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr.split("Summary:")[-1]
    return {
        "lufs": float(re.search(r"I:\s+(-?[\d.]+) LUFS", output).group(1)),
        "true_peak_db": float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", output).group(1)),
    }


def check_episode(folder):
    """Process one episode in a temporary folder and return its measurements."""
    started = time.monotonic()
    result = {"episode": folder.name, "passed": False}
    try:
        rate, host, _ = load_audio(find_source(folder, "host"))
        guest_rate, guest, _ = load_audio(find_source(folder, "guest"))
        if rate != guest_rate:
            raise ValueError("The two recordings have different sample rates.")
        cleaned = clean_pair(host, guest, rate)
        if cleaned.problem:
            raise cleaned.problem
        with tempfile.TemporaryDirectory() as scratch:
            wav, mp3 = Path(scratch, "master.wav"), Path(scratch, "master.mp3")
            save_wav(wav, rate, cleaned.master, "PCM_24")
            save_mp3(mp3, rate, cleaned.master)
            ffmpeg = {"wav": measure_with_ffmpeg(wav), "mp3": measure_with_ffmpeg(mp3)}
        target, ceiling = PODCAST_READY.target_lufs, PODCAST_READY.true_peak_ceiling_db
        result.update(
            passed=all(
                abs(file["lufs"] - target) <= 1
                and file["true_peak_db"] <= ceiling + 0.1
                for file in ffmpeg.values()
            ),
            minutes=len(host) / rate / 60,
            detection=cleaned.detection,
            ducking=cleaned.ducking,
            stems=cleaned.stem_reports,
            mix={
                name: value
                for name, value in cleaned.mix.items()
                if not isinstance(value, np.ndarray)
            },
            master=cleaned.master_report,
            ffmpeg=ffmpeg,
        )
    except Exception as error:  # One bad episode must not stop the others.
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = time.monotonic() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("episodes", nargs="*")
    parser.add_argument("--report", type=Path, help="save every measurement here")
    parser.add_argument("--jobs", type=int, default=3, help="episodes at a time")
    args = parser.parse_args()

    folders = [args.folder / name for name in args.episodes] or [
        folder
        for folder in sorted(args.folder.iterdir())
        if folder.is_dir()
        and find_source(folder, "host")
        and find_source(folder, "guest")
    ]
    if not folders:
        parser.error("no episode has both a host and a guest recording")

    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(check_episode, folders):
            results.append(result)
            detail = result.get("error") or json.dumps(result["ffmpeg"])
            verdict = "PASS" if result["passed"] else "FAIL"
            print(f"{verdict} {result['episode']}: {detail}", flush=True)
    if args.report:
        # NumPy numbers need turning into ordinary ones first.
        args.report.write_text(
            json.dumps(results, indent=2, default=lambda x: x.item())
        )
    passed = sum(result["passed"] for result in results)
    print(f"{passed} of {len(results)} episodes passed")
    raise SystemExit(passed != len(results))


if __name__ == "__main__":
    main()
