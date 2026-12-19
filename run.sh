#!/usr/bin/env bash
# Start the fact-checker at http://localhost:8000 (models load in the background on start).
#   ./run.sh          real local models, offline (no Hugging Face calls)
#   ./run.sh --stub   fake word-overlap models, to try the UI without torch or downloads
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .venv/bin/activate

if [[ "${1:-}" == "--stub" ]]; then
  export FACTCHECK_MODELS=stub
  echo "STUB MODELS: verdicts are placeholders, not fact-checks."
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1

if command -v docker >/dev/null 2>&1; then
  docker compose up -d >/dev/null || echo "Warning: could not start SearXNG (is Docker Desktop open?)" >&2
fi
[[ -d frontend/out ]] || echo "Warning: frontend/out is missing; run ./setup.sh (or: cd frontend && npm ci && npm run build)" >&2

echo "Open http://localhost:8000   (Ctrl+C to stop)"
exec uvicorn backend.main:app --host 127.0.0.1 --port 8000
