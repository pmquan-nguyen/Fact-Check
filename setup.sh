#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon). Safe to rerun: finished steps are skipped or resumed.
#   ./setup.sh               full setup (Python env, models ~5 GB, website, SearXNG)
#   ./setup.sh --no-models   skip the model download (e.g. to try the UI with ./run.sh --stub)
set -euo pipefail
cd "$(dirname "$0")"

SKIP_MODELS=0
[[ "${1:-}" == "--no-models" ]] && SKIP_MODELS=1

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing: $1. Install it with:  $2" >&2
    MISSING=1
  fi
}
MISSING=0
need uv "brew install uv"
need npm "brew install node"
need docker "install Docker Desktop: https://www.docker.com/products/docker-desktop/"
[[ $MISSING == 1 ]] && exit 1

echo "==> Python 3.11 environment (.venv)"
[[ -d .venv ]] || uv venv --python 3.11 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -r requirements.txt

echo "==> Website (frontend/out)"
(cd frontend && npm ci --no-audit --no-fund && NEXT_TELEMETRY_DISABLED=1 npm run build)

if [[ $SKIP_MODELS == 0 ]]; then
  echo "==> Local models into ~/.cache/huggingface (needs internet once)"
  python scripts/download_models.py
fi

echo "==> SearXNG (self-hosted web search)"
if [[ ! -f .env ]]; then
  echo "SEARXNG_SECRET=$(openssl rand -hex 32)" > .env
fi
docker compose up -d

echo
echo "Done. Start the site with:  ./run.sh   then open http://localhost:8000"
