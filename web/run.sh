#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  echo "Creating Python 3.13 environment with uv…"
  uv venv --python 3.13 .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing the lightweight Core ML studio dependencies…"
uv pip install -r web/requirements.txt
uv pip install -e . --no-deps

echo ""
echo "Starting SHARP Local Studio at http://127.0.0.1:7860"
echo "Backend: Core ML (FP16 quality, CPU + Apple GPU)"
echo ""

exec uvicorn web.app:app --host 127.0.0.1 --port 7860
