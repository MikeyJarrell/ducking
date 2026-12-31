# Ducking

A podcast microphone cleanup app. It takes the two microphone recordings of a conversation and turns each one down while the other person speaks. [README.md](README.md) says what it does and how to run it, and [PROJECT_INDEX.md](PROJECT_INDEX.md) has its status. The repository is public: no recordings, private names, or keys go into it, and its to-dos are kept elsewhere.

## Where Things Are

| File | What it does |
|---|---|
| `ducking_core/pipeline.py` | The whole job, from two recordings to cleaned audio and a report. The app, the episode check, and the service call it. |
| `ducking_core/engine.py` | Each processing step and each check |
| `ducking_core/speech.py`, `silero_vad.onnx` | The speech detector and its model |
| `ducking_core/media.py` | Reading and writing files, and adding theme music |
| `ducking_core/contracts.py`, `service.py`, `editing.py` | The interface that Backstory uses: requests with cuts and themes |
| `ducking_app.py` | The desktop app. It has no audio code. |
| `scripts/` | Build the Mac app, and check real episodes |

## Rules

- All audio code goes in `ducking_core`, never in the app.
- Every processing step that could spoil a file needs a check in `engine.py` that can stop the finished file.
- Natural cleanup changes nothing but the level of the idle microphone.
- Backstory, a private podcast project, uses this package at a tagged version, which its `docs/audio-core-contract.md` names. After a change to how the audio sounds, raise the version in `pyproject.toml`, `service.py`, and `setup_mac_app.py`, tag it, and update that file.

## How to Check This Project

1. `python -m unittest` runs the tests.
2. After any change to the audio, run `python scripts/check_episodes.py FOLDER --report FILE.json` on the archived episodes that Backstory’s contract lists. All nine must pass.
3. Build the app with `bash scripts/make-app.sh`, open it, and process a pair of recordings.

## History

There was a web app on Hugging Face until December 31, 2026, when Mikey retired it. Its last version is at the tag `ducking-core-v2.0.0`. The address mikeyjarrell.com/ducking now goes to this repository on GitHub, from `static/ducking/index.html` in the repository `MikeyJarrell.github.io`.

`requirements.txt` has exact versions. In December 2026 the newest PyTorch could no longer load the speech model, so an install with open version numbers would have failed. PyTorch is no longer used.
