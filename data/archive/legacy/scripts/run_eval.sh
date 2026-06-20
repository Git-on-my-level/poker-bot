#!/usr/bin/env bash
# Run the Scaling Forever poker bot in Eval S1 mode.
# Usage: bash scripts/run_eval.sh [--verbose] [--hands-limit N]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# Activate venv if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Run the bot
python -m src.main --competition eval "$@"
