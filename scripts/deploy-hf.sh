#!/bin/bash
# Put the latest commit online as the Hugging Face web app.
#
# Usage: bash scripts/deploy-hf.sh
# Requires git-lfs, and a Hugging Face key at ~/.cache/huggingface/token.
#
# Hugging Face refuses images and models stored the ordinary way, in any commit.
# So this sends one new snapshot of the files, with those stored through Git
# LFS, and replaces what was there. This repository is not changed.

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SPACE_URL="https://huggingface.co/spaces/MikeyJarrell/ducking"
TOKEN_FILE="$HOME/.cache/huggingface/token"

command -v git-lfs >/dev/null || { echo "git-lfs is not installed (brew install git-lfs)." >&2; exit 1; }
[ -f "$TOKEN_FILE" ] || { echo "There is no Hugging Face key at $TOKEN_FILE." >&2; exit 1; }
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "Commit or set aside these changes first:" >&2
    git -C "$REPO" status --short >&2
    exit 1
fi

COMMIT="$(git -C "$REPO" rev-parse --short HEAD)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Copy only what the web app needs.
git -C "$REPO" archive HEAD README.md streamlit_app.py ducking_core icon.png \
    requirements.txt packages.txt .streamlit docs | tar -x -C "$STAGE"
cd "$STAGE"

# Hugging Face reads its settings from the top of the README.
STREAMLIT="$(sed -n 's/^streamlit==//p' requirements.txt)"
cat - README.md > README.new <<SETTINGS
---
title: Podcast Mic Ducking
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: "$STREAMLIT"
python_version: "3.12"
app_file: streamlit_app.py
short_description: Remove the echo from a two-microphone podcast
---

SETTINGS
mv README.new README.md

git init -q
git lfs install --local >/dev/null
git lfs track "*.png" "*.onnx" >/dev/null
git add -A
git -c user.name="$(git -C "$REPO" config user.name)" \
    -c user.email="$(git -C "$REPO" config user.email)" \
    commit -q -m "Deploy $COMMIT from github.com/MikeyJarrell/ducking"
git -c credential.helper='!f() { echo "username=MikeyJarrell"; echo "password=$(cat '"$TOKEN_FILE"')"; }; f' \
    push --force "$SPACE_URL" HEAD:refs/heads/main

echo "Sent $COMMIT. Hugging Face takes a few minutes to rebuild the app."
