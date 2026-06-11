#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export PORT="${PORT:-49387}"

npm install

if [[ "${SKIP_MODEL_SETUP:-0}" != "1" ]]; then
  bash scripts/setup-model.sh
  if [[ -f "$ROOT_DIR/.runtime.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.runtime.env"
    set +a
  fi
fi

export LLAMA_BINARY="${LLAMA_BINARY:-$ROOT_DIR/vendor/llama.cpp/build/bin/llama-diffusion-cli}"

echo "Starting DiffusionGemma Lab at http://127.0.0.1:$PORT"
npm run dev
