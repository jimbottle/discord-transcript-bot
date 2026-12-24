#!/usr/bin/env bash
# Run every automated check that doesn't require a live Discord voice
# session. Use before committing non-trivial changes and before running a
# live test against your personal server.
set -euo pipefail

cd "$(dirname "$0")/.."
VENV_PY="./venv/bin/python"
# The Python the bot runs: the requires-python floor (`make preflight` passes
# the Makefile's BOT_PYTHON).
BOT_PYTHON="${BOT_PYTHON:-3.10}"

if [ ! -x "$VENV_PY" ]; then
    echo "FAIL: venv not found at $VENV_PY"
    echo "Set up first: make venv (syncs ./venv from uv.lock)"
    exit 1
fi

echo "=== Phase 1: ./venv is uv.lock's environment ==="
# CI tests uv.lock; if ./venv differs, the bot runs (and this preflight
# tests) other packages than CI did (discord-transcript-bot-owi). --check
# changes nothing.
if ! command -v uv >/dev/null 2>&1; then
    echo "FAIL: uv not found; install it (https://docs.astral.sh/uv/), then: make venv"
    exit 1
fi
if ! UV_PROJECT_ENVIRONMENT=venv uv sync --frozen --check --python "$BOT_PYTHON"; then
    echo "FAIL: ./venv is not uv.lock's environment on Python $BOT_PYTHON; run: make venv"
    exit 1
fi

echo
echo "=== Phase 2: pytest (unit) ==="
"$VENV_PY" -m pytest tests/ -q -m "not integration"

echo
echo "=== Phase 3: health checks (autofix off) ==="
"$VENV_PY" - <<'PY'
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv(dotenv_path=".env")
from src.bot.health import HealthCheck

hc = HealthCheck()
results = hc.run_all(autofix=False, bot=None)
print(hc.summary())

critical_failures = [
    name for name, info in results.items()
    if info["critical"] and not info["ok"]
]
if critical_failures:
    print(f"\nFAIL: critical checks failing: {critical_failures}")
    sys.exit(1)
print("\nOK: all preflight-critical checks pass")
PY

echo
echo "=== Preflight passed ==="
