#!/usr/bin/env bash
# Prepare everything the app needs: Python packages in .venv, then the release build.
# Safe to run again at any time; finished steps are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# On Windows (Git Bash), the PowerShell script does the same and creates the .exe (and a .zip with -Zip).
if [[ "${OS:-}" == Windows_NT ]]; then
    exec powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1 "$@"
fi

fail() { echo "Error: $*" >&2; exit 1; }

command -v cargo >/dev/null || fail "Rust was not found. Install it from https://rustup.rs and open a new terminal."

if [[ -n "${STOCK_PREDICTOR_PYTHON:-}" ]]; then
    echo "Using $STOCK_PREDICTOR_PYTHON. Its packages are left to you (see requirements.txt)."
else
    python=.venv/bin/python
    if ! "$python" -m pip --version >/dev/null 2>&1; then
        base=
        for candidate in python3 python; do
            if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
                base=$candidate
                break
            fi
        done
        [[ -n "$base" ]] || fail "Python 3.9 or newer was not found."
        echo "Creating the Python environment in .venv"
        "$base" -m venv .venv || fail "Could not create .venv. On Debian and Ubuntu, install python3-venv."
    fi

    # A copy of the requirements marks what has been installed.
    if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
        echo "Installing Python packages"
        "$python" -m pip install --disable-pip-version-check --quiet -r requirements.txt
        cp requirements.txt .venv/installed-requirements.txt
    fi
fi

echo "Building the app"
cargo build --release --locked
echo "Ready. Start the app with ./run.sh"
