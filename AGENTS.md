# Ducking

A podcast microphone cleanup app. It takes the two microphone recordings of a conversation and turns each one down while the other person speaks. [README.md](README.md) says what it does and how to run it, and [PROJECT_INDEX.md](PROJECT_INDEX.md) has its status. The repository is public: no recordings, private names, or keys go into it, and its to-dos are kept elsewhere.

## Where Things Are

| File | What it does |
|---|---|
| `ducking_core/pipeline.py` | The whole job, from two recordings to cleaned audio and a report. Both apps, the episode check, and the service call it. |
| `ducking_core/engine.py` | Each processing step and each check |
| `ducking_core/speech.py`, `silero_vad.onnx` | The speech detector and its model |
| `ducking_core/media.py` | Reading and writing files, and adding theme music |
| `ducking_core/contracts.py`, `service.py`, `editing.py` | The interface that Backstory uses: requests with cuts and themes |
| `streamlit_app.py`, `ducking_app.py` | The web app and the desktop app. They have no audio code. |
| `scripts/` | Build the Mac app, deploy the web app, and check real episodes |

## Rules

- All audio code goes in `ducking_core`, never in an app.
- Every processing step that could spoil a file needs a check in `engine.py` that can stop the finished file.
- Natural cleanup changes nothing but the level of the idle microphone.
- Backstory, a private podcast project, uses this package at a tagged version, which its `docs/audio-core-contract.md` names. After a change to how the audio sounds, raise the version in `pyproject.toml`, `service.py`, and `setup_mac_app.py`, tag it, and update that file.

## How to Check This Project

1. `python -m unittest` runs the tests.
2. After any change to the audio, run `python scripts/check_episodes.py FOLDER --report FILE.json` on the archived episodes that Backstory’s contract lists. All nine must pass.
3. Open the web app with `streamlit run streamlit_app.py`, and process a pair of recordings.

## The Web App

Hugging Face hosts it at <https://mikeyjarrell-ducking.hf.space/>. The address mikeyjarrell.com/ducking redirects there, from `static/ducking/index.html` in the repository `MikeyJarrell.github.io`.

`bash scripts/deploy-hf.sh` puts the latest commit online. Nothing deploys by itself, and deploying is public, so ask Mikey first. The script sends one snapshot of the files instead of this repository’s history, because Hugging Face refuses a history that has images stored the ordinary way.

`requirements.txt` has exact versions. In December 2026 the newest PyTorch could no longer load the speech model, so a rebuild with open version numbers would have broken the app. PyTorch is no longer used.
