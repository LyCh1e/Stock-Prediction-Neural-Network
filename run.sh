#!/usr/bin/env bash
# Build the app if needed, then start it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

bash build.sh
exec cargo run --release --locked --quiet
