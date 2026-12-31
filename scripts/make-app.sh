#!/bin/bash
# Build Ducking.app and install it in /Applications. The old version goes to the
# Trash. Everything it needs, including Python, is inside the app.
#
# Usage: scripts/make-app.sh
# Requires Python 3.12 from python.org. The build tool (py2app) does not work
# with Anaconda's Python.

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
[ -x "$PYTHON" ] || { echo "Python 3.12 from python.org is not installed." >&2; exit 1; }

# Build in a temporary folder. The repository stays clean, and pyproject.toml,
# which py2app cannot work beside, is left out.
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
cp -R "$REPO/ducking_core" "$REPO/ducking_app.py" "$BUILD/"
cp "$REPO/scripts/setup_mac_app.py" "$BUILD/setup.py"
cd "$BUILD"

echo "Installing the parts..."
"$PYTHON" -m venv venv
grep -v streamlit "$REPO/requirements.txt" > parts.txt
venv/bin/pip install --quiet --disable-pip-version-check py2app setuptools -r parts.txt

echo "Making the icon..."
mkdir Ducking.iconset
for size in 16 32 128 256 512; do
    sips -z $size $size "$REPO/icon.png" --out "Ducking.iconset/icon_${size}x${size}.png" >/dev/null
    sips -z $((size * 2)) $((size * 2)) "$REPO/icon.png" --out "Ducking.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns Ducking.iconset

echo "Building the app..."
venv/bin/python setup.py -q py2app >build.log 2>&1 || { tail -30 build.log >&2; exit 1; }
APP="$BUILD/dist/Ducking.app"
xattr -cr "$APP"
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

if [ -d /Applications/Ducking.app ]; then
    mv /Applications/Ducking.app "$HOME/.Trash/Ducking-$(date +%s).app"
fi
ditto "$APP" /Applications/Ducking.app
echo "Installed /Applications/Ducking.app ($(du -sh /Applications/Ducking.app | cut -f1))"
