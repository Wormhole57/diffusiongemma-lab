#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="$ROOT_DIR/vendor"
LLAMA_DIR="$VENDOR_DIR/llama.cpp"
MODEL_DIR="$ROOT_DIR/models/diffusiongemma"

mkdir -p "$VENDOR_DIR" "$MODEL_DIR"

need_command() {
  command -v "$1" >/dev/null 2>&1
}

if ! need_command git || ! need_command cmake; then
  if [[ "$(uname -s)" == "Darwin" ]] && need_command brew; then
    brew install git cmake
  else
    echo "Missing required tools. Install git and cmake, then rerun ./start.sh." >&2
    exit 1
  fi
fi

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

cd "$LLAMA_DIR"
git fetch origin pull/24423/head
git checkout -B diffusiongemma FETCH_HEAD

# Local patches on top of the PR branch (e.g. env-controlled visual viewport for piped frontends).
# The checkout above resets to FETCH_HEAD, so re-apply from a clean file each time.
git checkout -- examples/diffusion/diffusion-cli.cpp 2>/dev/null || true
for patch in "$ROOT_DIR"/patches/*.patch; do
  [[ -e "$patch" ]] && git apply "$patch"
done

CMAKE_FLAGS=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  CMAKE_FLAGS+=("-DGGML_METAL=ON")
elif need_command nvidia-smi; then
  CMAKE_FLAGS+=("-DGGML_CUDA=ON")
fi

cmake -B build "${CMAKE_FLAGS[@]}"
cmake --build build -j --config Release --target llama-diffusion-cli

# Models are downloaded from the web UI (Models panel), not here.
cd "$ROOT_DIR"
printf "LLAMA_BINARY=%q\n" "$LLAMA_DIR/build/bin/llama-diffusion-cli" > "$ROOT_DIR/.runtime.env"
echo "LLAMA_BINARY=$LLAMA_DIR/build/bin/llama-diffusion-cli"
