# DiffusionGemma Lab

A local web UI for chatting with **DiffusionGemma** (`diffusiongemma-26B-A4B-it`), a diffusion-based language model — and watching it work. Unlike an autoregressive LLM that streams tokens left to right, a diffusion LLM starts with the whole answer as masked noise and crystallizes tokens out of it, most-confident first. This app makes that visible.

![DiffusionGemma Lab denoising a response](docs/demo.gif)

## Features

- **Live denoising canvas** — the reply materializes out of shimmering noise inside the chat bubble, with per-step progress and block tracking
- **Block streaming** — DiffusionGemma generates block-autoregressively; each committed block's text snaps into the chat while later blocks are still denoising
- **Replay scrubber** — every reply records its denoising frames; scrub or replay the materialization after the fact
- **Settle-order heatmap** — color every character by when the model committed to it (cool = early, hot = last)
- **Thinking fold** — the model's planning scratchpad is split from the answer into a collapsible section
- **In-app model manager** — download (resumable), load, unload, and delete any GGUF quant of the model from the UI; no CLI required

## Quick start

```bash
./start.sh
```

This installs Node dependencies, clones and builds the DiffusionGemma `llama.cpp` PR branch (applying local patches from `patches/`), and serves the app at `http://127.0.0.1:49387`. Then pick a quant in the **Models** panel (Q4_K_M ≈ 17 GB … Q8_0 ≈ 27 GB), download, load, and chat.

Requirements: macOS (Metal) or Linux (CUDA detected via `nvidia-smi`), `git`, `cmake`, Node 18+, and enough RAM/VRAM for your chosen quant.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `49387` | Web UI port |
| `MODEL_PATH` | – | Seed the model selection with an existing GGUF |
| `LLAMA_BINARY` | vendored build | Use an existing `llama-diffusion-cli` |
| `LLAMA_EXTRA_ARGS` | `-ngl 99` | Extra runner args (e.g. `-ngl 0` for CPU) |
| `DIFFUSIONGEMMA_REPO` | `unsloth/diffusiongemma-26B-A4B-it-GGUF` | HF repo for the Models panel |
| `SKIP_MODEL_SETUP=1` | – | Skip clone/build, just start the app |

## Performance

Each denoising step is a full forward pass over `[prefix | canvas]`, so generation speed is
`steps × ms/step`. Every reply shows its metrics (tokens, tok/s, steps, ms/step). The levers:

- **Max steps / block** (Generation panel) — caps the entropy-bound sampler; fewer steps is
  directly faster at some quality cost. Auto (48) usually converges in 12–30 steps anyway.
- **Quant choice** (Models panel) — Q4_K_M moves ~40% fewer bytes per step than Q8_0, which
  speeds up memory-bound inference; pick the largest quant that fits comfortably in memory.
- Flash attention is on by default (`auto`); benchmarked on Metal it converges in fewer
  sampler steps and wins on wall time.

## How it works

An Express + Vite dev server (`server/dev.ts`) spawns `llama-diffusion-cli --diffusion-visual` and speaks to it over stdio. The CLI repaints its denoising canvas inside DEC 2026 synchronized-update markers; the server splits the byte stream on those markers to recover complete frames (step, block, and canvas text), streams them to the React frontend over SSE, and parses the final reply that the CLI prints after the last frame. A small patch (`patches/`) lets the server set the canvas viewport via environment variables, since a piped CLI would otherwise clamp it to 24×80.

The model itself runs entirely on your machine. Nothing leaves localhost.
