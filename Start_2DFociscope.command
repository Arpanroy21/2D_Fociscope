#!/bin/bash
# Double-click to install (first time only) and open the fociscope2d window.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
# The environment lives outside this folder: iCloud hides files in Documents, which stops the window opening.
ENV_DIR="${FOCISCOPE_ENV:-$HOME/.venvs/fociscope2d}"

# Install again if anything is missing, or if the installed copy belongs to a different (older) folder.
CHECK='import sys, pathlib, czifile, imagecodecs, fociscope2d.gui
here = pathlib.Path(sys.argv[1]).resolve() / "src"
sys.exit(here not in pathlib.Path(fociscope2d.__file__).resolve().parents)'
if ! "$ENV_DIR/bin/python" -c "$CHECK" "$HERE" 2>/dev/null; then
    for py in python3.13 python3.12 python3.11 python3; do
        if command -v "$py" >/dev/null && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
            break
        fi
        py=""
    done
    if [ -z "$py" ]; then
        echo "Python 3.11 or newer is needed. Install it from https://www.python.org and try again."
        exit 1
    fi
    echo "Setting up: installing into $ENV_DIR (a few minutes, needs internet)..."
    "$py" -m venv "$ENV_DIR"
    "$ENV_DIR/bin/python" -m pip install --quiet --upgrade pip
    "$ENV_DIR/bin/python" -m pip install --quiet -e "$HERE[gui,czi]"
fi
exec "$ENV_DIR/bin/python" -m fociscope2d.cli gui
