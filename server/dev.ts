import express from "express";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createServer as createViteServer } from "vite";

type ChatRole = "user" | "assistant" | "system";

type ChatMessage = {
  id: string;
  role: ChatRole;
  content: string;
  createdAt: number;
  trace?: string;
  traceFrameCount?: number;
  tracePhase?: VisualState["phase"];
  frames?: VisualFrame[];
  thinking?: string;
  metrics?: TurnMetrics;
};

type TurnMetrics = {
  totalMs: number;       // runner-reported generation wall time
  perStepMs: number;
  steps: number;
  blocks: number;
  tokens: number | null; // from the patched timing line; null with an unpatched runner
  tokensPerSec: number | null;
  prefillMs: number | null; // request received -> first canvas frame
};

type VisualFrame = {
  frame: string;
  step: number;
  totalSteps: number;
  percent: number;
  block: number;
};

type StreamEvent =
  | { type: "ready"; status: RuntimeStatus; messages: ChatMessage[]; visual: VisualState }
  | { type: "status"; status: RuntimeStatus }
  | { type: "message"; message: ChatMessage }
  | { type: "assistant_delta"; id: string; delta: string; content: string }
  | { type: "assistant_trace"; id: string; trace: string; frameCount: number; phase: VisualState["phase"] }
  | { type: "assistant_frames"; id: string; frames: VisualFrame[] }
  | { type: "assistant_thinking"; id: string; thinking: string }
  | { type: "assistant_metrics"; id: string; metrics: TurnMetrics }
  | { type: "models"; models: ModelVariant[]; downloading: string | null }
  | { type: "model_progress"; id: string; received: number; total: number }
  | { type: "visual"; visual: VisualState }
  | { type: "terminal"; text: string }
  | { type: "error"; message: string };

type RuntimeStatus = {
  process: "idle" | "starting" | "running" | "exited" | "error";
  modelPath: string;
  modelExists: boolean;
  binaryPath: string;
  binaryExists: boolean;
  lastExitCode: number | null;
  startedAt: number | null;
};

type VisualState = {
  frame: string;
  updatedAt: number | null;
  frameCount: number;
  phase: "waiting" | "prefill" | "denoising" | "complete";
  step: number;
  totalSteps: number;
  percent: number;
  block: number;
};

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const app = express();
const server = http.createServer(app);

const port = Number(process.env.PORT ?? 49387);
const modelDir = path.join(root, "models/diffusiongemma");
const envModelPath = process.env.MODEL_PATH || "";
const binaryPath =
  process.env.LLAMA_BINARY || path.join(root, "vendor/llama.cpp/build/bin/llama-diffusion-cli");
const extraArgs = (process.env.LLAMA_EXTRA_ARGS ?? "-ngl 99")
  .split(/\s+/)
  .map((part) => part.trim())
  .filter(Boolean);

let llama: ChildProcessWithoutNullStreams | null = null;
let currentAssistant: ChatMessage | null = null;
let lastExitCode: number | null = null;
let startedAt: number | null = null;
let processState: RuntimeStatus["process"] = "idle";
let terminalBuffer = "";
let responseBuffer = "";
let messages: ChatMessage[] = [];
const emptyVisual = (): VisualState => ({
  frame: "",
  updatedAt: null,
  frameCount: 0,
  phase: "waiting",
  step: 0,
  totalSteps: 0,
  percent: 0,
  block: 0
});

let visual: VisualState = emptyVisual();

const clients = new Set<express.Response>();

app.use(express.json({ limit: "2mb" }));

function id(prefix: string) {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function stripAnsi(input: string) {
  return input
    .replace(/\x1B\[[0-?]*[ -/]*[@-~]/g, "")
    .replace(/\x1B\][^\x07]*(?:\x07|\x1B\\)/g, "")
    .replace(/\r/g, "\n");
}

function status(): RuntimeStatus {
  const resolvedModel = resolveModelPath();
  return {
    process: processState,
    modelPath: resolvedModel,
    modelExists:
      !!resolvedModel &&
      fs.existsSync(resolvedModel) &&
      fs.statSync(resolvedModel).isFile() &&
      resolvedModel.endsWith(".gguf"),
    binaryPath,
    binaryExists: fs.existsSync(binaryPath),
    lastExitCode,
    startedAt
  };
}

// ---------------------------------------------------------------------------
// Model library
//
// Lists the GGUF quant variants of the HF repo, downloads them directly over
// HTTPS (streaming, resumable via Range on a .part file), and tracks which
// variant is selected ("active", persisted across restarts) and which one the
// runner currently has in memory ("loaded").
// ---------------------------------------------------------------------------

const REPO_ID = process.env.DIFFUSIONGEMMA_REPO || "unsloth/diffusiongemma-26B-A4B-it-GGUF";
const activeModelMarker = path.join(modelDir, ".active-model");

type ModelVariant = {
  id: string;
  label: string;
  files: { name: string; size: number; localSize: number }[];
  totalSize: number;
  downloadedBytes: number;
  downloaded: boolean;
  active: boolean;
  loaded: boolean;
};

let activeModelPath: string | null = null;
let runnerModelPath: string | null = null;

function listLocalGguf(dir = modelDir, prefix = ""): { name: string; size: number }[] {
  if (!fs.existsSync(dir)) {
    return [];
  }
  const out: { name: string; size: number }[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) {
      continue;
    }
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...listLocalGguf(full, `${prefix}${entry.name}/`));
    } else if (entry.name.endsWith(".gguf")) {
      out.push({ name: `${prefix}${entry.name}`, size: fs.statSync(full).size });
    }
  }
  return out;
}

function initActiveModel() {
  if (fs.existsSync(activeModelMarker)) {
    const marked = fs.readFileSync(activeModelMarker, "utf-8").trim();
    if (marked && fs.existsSync(marked)) {
      activeModelPath = marked;
      return;
    }
  }
  if (envModelPath && fs.existsSync(envModelPath) && fs.statSync(envModelPath).isFile()) {
    activeModelPath = envModelPath;
    return;
  }
  const local = listLocalGguf().sort((a, b) => a.name.localeCompare(b.name));
  activeModelPath = local[0] ? path.join(modelDir, local[0].name) : null;
}

function setActiveModel(target: string | null) {
  activeModelPath = target;
  fs.mkdirSync(modelDir, { recursive: true });
  if (target) {
    fs.writeFileSync(activeModelMarker, target);
  } else if (fs.existsSync(activeModelMarker)) {
    fs.rmSync(activeModelMarker);
  }
}

function resolveModelPath() {
  if (activeModelPath && fs.existsSync(activeModelPath) && fs.statSync(activeModelPath).isFile()) {
    return activeModelPath;
  }
  const local = listLocalGguf().sort((a, b) => a.name.localeCompare(b.name));
  return local[0] ? path.join(modelDir, local[0].name) : "";
}

let remoteTree: { path: string; size: number }[] | null = null;
let remoteTreeFetchedAt = 0;

async function fetchRemoteTree() {
  if (remoteTree && Date.now() - remoteTreeFetchedAt < 10 * 60 * 1000) {
    return remoteTree;
  }
  try {
    const res = await fetch(`https://huggingface.co/api/models/${REPO_ID}/tree/main?recursive=true`);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const entries = (await res.json()) as { type: string; path: string; size?: number; lfs?: { size?: number } }[];
    remoteTree = entries
      .filter((entry) => entry.type === "file" && entry.path.endsWith(".gguf"))
      .map((entry) => ({ path: entry.path, size: entry.lfs?.size ?? entry.size ?? 0 }));
    remoteTreeFetchedAt = Date.now();
  } catch {
    // offline or rate-limited: keep whatever we had; local files still list
  }
  return remoteTree;
}

// multi-shard quants ship as name-00001-of-00002.gguf etc.; group them as one variant
function variantKey(filePath: string) {
  return filePath.replace(/-\d{5}-of-\d{5}(?=\.gguf$)/, "");
}

function variantLabel(id: string) {
  const base = path.basename(id, ".gguf");
  const stripped = base.replace(/^diffusiongemma[-_]?26B[-_]?A4B[-_]?(it)?[-_.]?/i, "");
  return stripped || base;
}

async function buildVariants(): Promise<ModelVariant[]> {
  const remote = (await fetchRemoteTree()) ?? [];
  const localByName = new Map(listLocalGguf().map((file) => [file.name, file.size]));

  const groups = new Map<string, { name: string; size: number; localSize: number }[]>();
  for (const file of remote) {
    const key = variantKey(file.path);
    const group = groups.get(key) ?? [];
    group.push({ name: file.path, size: file.size, localSize: localByName.get(file.path) ?? 0 });
    groups.set(key, group);
  }
  for (const [name, size] of localByName) {
    const key = variantKey(name);
    const group = groups.get(key) ?? [];
    if (!group.some((file) => file.name === name)) {
      group.push({ name, size, localSize: size });
    }
    groups.set(key, group);
  }

  const variants: ModelVariant[] = [];
  for (const [id, files] of groups) {
    files.sort((a, b) => a.name.localeCompare(b.name));
    const totalSize = files.reduce((sum, file) => sum + file.size, 0);
    const downloadedBytes = files.reduce((sum, file) => sum + Math.min(file.localSize, file.size), 0);
    const downloaded = files.every((file) => file.localSize > 0 && file.localSize === file.size);
    const firstShard = path.join(modelDir, files[0].name);
    variants.push({
      id,
      label: variantLabel(id),
      files,
      totalSize,
      downloadedBytes,
      downloaded,
      active: activeModelPath === firstShard,
      loaded: runnerModelPath === firstShard && llama !== null && processState === "running"
    });
  }
  return variants.sort((a, b) => a.totalSize - b.totalSize);
}

let activeDownload: { id: string; received: number; total: number; abort: AbortController } | null = null;

async function emitModels() {
  emit({ type: "models", models: await buildVariants(), downloading: activeDownload?.id ?? null });
}

async function downloadVariant(variant: ModelVariant) {
  const abort = new AbortController();
  activeDownload = { id: variant.id, received: variant.downloadedBytes, total: variant.totalSize, abort };
  void emitModels();

  try {
    let completedBytes = variant.files.reduce(
      (sum, file) => sum + (file.localSize === file.size ? file.size : 0),
      0
    );

    for (const file of variant.files) {
      if (file.size > 0 && file.localSize === file.size) {
        continue;
      }

      const target = path.join(modelDir, file.name);
      fs.mkdirSync(path.dirname(target), { recursive: true });
      const part = `${target}.part`;
      let existing = fs.existsSync(part) ? fs.statSync(part).size : 0;

      const res = await fetch(`https://huggingface.co/${REPO_ID}/resolve/main/${file.name}`, {
        headers: existing > 0 ? { Range: `bytes=${existing}-` } : {},
        signal: abort.signal,
        redirect: "follow"
      });
      if (!(res.ok || res.status === 206) || !res.body) {
        throw new Error(`download failed for ${file.name}: HTTP ${res.status}`);
      }
      if (res.status === 200 && existing > 0) {
        fs.rmSync(part); // server ignored the Range request; start the file over
        existing = 0;
      }

      let lastEmit = 0;
      const source = Readable.fromWeb(res.body as never);
      source.on("data", (chunk: Buffer) => {
        existing += chunk.length;
        if (activeDownload) {
          activeDownload.received = completedBytes + existing;
          if (Date.now() - lastEmit > 500) {
            lastEmit = Date.now();
            emit({ type: "model_progress", id: variant.id, received: activeDownload.received, total: variant.totalSize });
          }
        }
      });
      await pipeline(source, fs.createWriteStream(part, { flags: existing > 0 ? "a" : "w" }));
      fs.renameSync(part, target);
      completedBytes += file.size || existing;
    }
  } finally {
    activeDownload = null;
    void emitModels();
  }
}

initActiveModel();

function emit(event: StreamEvent) {
  const payload = `data: ${JSON.stringify(event)}\n\n`;
  for (const client of clients) {
    client.write(payload);
  }
}

function updateStatus(next: RuntimeStatus["process"]) {
  processState = next;
  emit({ type: "status", status: status() });
}

function pushMessage(role: ChatRole, content: string) {
  const message = { id: id(role), role, content, createdAt: Date.now() };
  messages = [...messages, message].slice(-80);
  emit({ type: "message", message });
  return message;
}

function traceText(raw: string) {
  const cleaned = raw
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")
    .trimStart();
  const maxTraceLength = 120000;

  if (cleaned.length <= maxTraceLength) {
    return cleaned;
  }

  return `[earlier diffusion trace trimmed]\n${cleaned.slice(-maxTraceLength)}`;
}

function setAssistantTrace(rawTrace: string, phase: VisualState["phase"]) {
  if (!currentAssistant) {
    return;
  }

  currentAssistant.trace = traceText(rawTrace);
  currentAssistant.traceFrameCount = visual.frameCount;
  currentAssistant.tracePhase = phase;
  emit({
    type: "assistant_trace",
    id: currentAssistant.id,
    trace: currentAssistant.trace,
    frameCount: currentAssistant.traceFrameCount,
    phase: currentAssistant.tracePhase
  });
}

// The diffusion CLI repaints its canvas inside DEC 2026 synchronized-update markers; each
// begin/end pair is one complete frame of the denoising canvas, so split on those instead of
// scraping the ANSI-stripped terminal buffer.
const FRAME_BEGIN = "\x1b[?2026h";
const FRAME_END = "\x1b[?2026l";
let rawFrameBuffer = "";
let lastStep = -1;

// Frame history for the in-flight assistant message, kept so completed messages
// can be replayed in the UI. Downsampled when long, and only the most recent
// assistant messages keep their history to bound memory.
let currentFrames: VisualFrame[] = [];
const MAX_FRAMES_PER_MESSAGE = 480;
const MAX_MESSAGES_WITH_FRAMES = 6;

// Text of the blocks the runner has already committed this turn. A block is
// final once the next block starts denoising (its prefix now contains it), so
// its last frame can be streamed into the chat without waiting for the turn to
// finish. The completion parse still replaces this with the authoritative text.
let committedText = "";
let turnStartedAt: number | null = null;
let firstFrameAt: number | null = null;

function commitBlock(frameText: string) {
  committedText += frameText.replace(/^ /, ""); // the canvas seeds each block with one pad space
  if (!currentAssistant) {
    return;
  }

  const { thinking, answer } = splitThought(committedText, false);
  if (thinking && thinking !== currentAssistant.thinking) {
    currentAssistant.thinking = thinking;
    emit({ type: "assistant_thinking", id: currentAssistant.id, thinking });
  }
  currentAssistant.content = answer;
  emit({
    type: "assistant_delta",
    id: currentAssistant.id,
    delta: answer,
    content: answer
  });
}

function attachFramesToAssistant() {
  if (!currentAssistant || currentFrames.length === 0) {
    return;
  }

  currentAssistant.frames = currentFrames;
  emit({ type: "assistant_frames", id: currentAssistant.id, frames: currentFrames });
  currentFrames = [];

  let kept = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].frames) {
      kept++;
      if (kept > MAX_MESSAGES_WITH_FRAMES) {
        delete messages[i].frames;
      }
    }
  }
}

function cleanFrameText(input: string) {
  return input
    .replace(/\x1B\[[0-?]*[ -/]*[@-~]/g, "")
    .replace(/\x1B\][^\x07]*(?:\x07|\x1B\\)/g, "")
    .replace(/\r/g, "");
}

function handleFrame(content: string) {
  const lines = cleanFrameText(content).split("\n");

  let { step, totalSteps, percent } = visual;
  let canvasLines = lines;
  const progress = lines[0]?.match(/diffusion step:\s*(\d+)\/(\d+).*?(\d+)%/);
  if (progress) {
    step = Number(progress[1]);
    totalSteps = Number(progress[2]);
    percent = Number(progress[3]);
    canvasLines = lines.slice(1);
  }

  // Drop trailing zero-length padding rows only: rows of spaces are still-masked canvas
  // positions and must survive so the client can render them as noise.
  while (canvasLines.length > 0 && canvasLines[canvasLines.length - 1].length === 0) {
    canvasLines.pop();
  }

  const block = step < lastStep ? visual.block + 1 : Math.max(1, visual.block);
  if (step < lastStep && visual.frame) {
    commitBlock(visual.frame); // previous block's final canvas is now committed text
  }
  lastStep = step;

  visual = {
    frame: canvasLines.join("\n"),
    updatedAt: Date.now(),
    frameCount: visual.frameCount + 1,
    phase: "denoising",
    step,
    totalSteps,
    percent,
    block
  };

  if (visual.frameCount === 1 && firstFrameAt === null) {
    firstFrameAt = Date.now();
  }

  currentFrames.push({ frame: visual.frame, step, totalSteps, percent, block });
  if (currentFrames.length > MAX_FRAMES_PER_MESSAGE) {
    currentFrames = currentFrames.filter((_, index) => index % 2 === 0);
  }

  // Anything accumulated before this frame is inter-frame output (progress
  // repaints, cursor moves, load logs) — the final answer is only what the CLI
  // prints after the last frame, so start collecting fresh from here.
  responseBuffer = "";

  emit({ type: "visual", visual });
}

function partialMarkerLength(buffer: string) {
  const max = Math.min(buffer.length, FRAME_BEGIN.length - 1);
  for (let length = max; length > 0; length--) {
    if (buffer.endsWith(FRAME_BEGIN.slice(0, length))) {
      return length;
    }
  }
  return 0;
}

// Consumes frames from the stream and returns the text that lives outside
// frame markers. Text preceding a frame is dropped via the responseBuffer
// reset in handleFrame; text after the last frame is the CLI's real output
// (the final response, timings, the next prompt marker).
function extractFrames(chunk: string) {
  rawFrameBuffer += chunk;
  let residual = "";
  for (;;) {
    const start = rawFrameBuffer.indexOf(FRAME_BEGIN);
    if (start < 0) {
      // hold back only a partial begin marker that may be split across chunks
      const hold = partialMarkerLength(rawFrameBuffer);
      residual += rawFrameBuffer.slice(0, rawFrameBuffer.length - hold);
      rawFrameBuffer = hold > 0 ? rawFrameBuffer.slice(-hold) : "";
      return residual;
    }
    const end = rawFrameBuffer.indexOf(FRAME_END, start + FRAME_BEGIN.length);
    if (end < 0) {
      rawFrameBuffer = rawFrameBuffer.slice(start);
      if (rawFrameBuffer.length > 200000) {
        rawFrameBuffer = "";
      }
      return residual;
    }
    handleFrame(rawFrameBuffer.slice(start + FRAME_BEGIN.length, end));
    residual = "";
    rawFrameBuffer = rawFrameBuffer.slice(end + FRAME_END.length);
  }
}

function setAssistantContent(text: string) {
  const normalized = text.trim();
  if (!normalized) {
    return;
  }

  if (!currentAssistant) {
    currentAssistant = pushMessage("assistant", "");
  }

  currentAssistant.content = normalized;
  emit({
    type: "assistant_delta",
    id: currentAssistant.id,
    delta: normalized,
    content: currentAssistant.content
  });
}

// The CLI prints the complete response verbatim between the final canvas
// frame and the "total time:" line, so after frame stripping the buffer is the
// answer itself plus stray runtime log lines — keep everything that isn't a log.
function parseFinalAnswer(raw: string) {
  const beforeTiming = raw.split(/total time:/i)[0] ?? raw;
  return beforeTiming
    .split("\n")
    .filter((line) => {
      const trimmed = line.trim();
      if (/^\d+\.\d+\.\d+\.\d+\s+[IWE]\s/.test(trimmed)) return false;
      if (/^(llama_|ggml_|gguf_|load_|print_info|common_|system_info|build:|main:)/.test(trimmed)) return false;
      if (/^diffusion(_\w+)?:\s/.test(trimmed) || /^diffusion step:/.test(trimmed)) return false;
      if (/^>$/.test(trimmed)) return false;
      return true;
    })
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

// stdout carries the canvas frames, the final response, the timing line and the
// "> " prompt; stderr carries diagnostics only. Keep them separate so stderr
// can never split a frame in two or leak log lines into the parsed answer.
// The model often prefixes its reply with a planning scratchpad introduced by a
// literal "thought" line. The detokenized stream drops the separator between
// scratchpad and answer, leaving a "glue" seam — a sentence ending fused
// directly onto the answer's first capital ("...help them.Hello!") or onto a
// bold markdown title ("...marked.**The Evolution"). Split there. With
// `final = false` (streaming, text still growing) only the high-confidence
// rules run, and an unsplit scratchpad is reported as thinking-in-progress.
function splitThought(text: string, final = true): { thinking: string; answer: string } {
  if (!/^thought\s*\n/.test(text)) {
    return { thinking: "", answer: text };
  }

  const body = text.replace(/^thought\s*\n/, "");

  const title = body.match(/\*\*[A-Z][^*\n]{2,150}\*\*/);
  if (title && title.index !== undefined && title.index > 40) {
    return {
      thinking: body.slice(0, title.index).trim(),
      answer: body.slice(title.index).trim()
    };
  }

  const glue = body.match(/[a-z][.!?:](?=\*\*|[A-Z])/);
  if (glue && glue.index !== undefined && glue.index > 20) {
    const at = glue.index + 2;
    return {
      thinking: body.slice(0, at).trim(),
      answer: body.slice(at).trim()
    };
  }

  if (!final) {
    return { thinking: body.trim(), answer: "" };
  }

  const lines = body.split("\n");
  let lastIndented = -1;
  lines.forEach((line, index) => {
    if (/^\s{4,}\S/.test(line)) {
      lastIndented = index;
    }
  });
  if (lastIndented >= 0 && lastIndented < lines.length - 1) {
    return {
      thinking: lines.slice(0, lastIndented + 1).join("\n").trim(),
      answer: lines.slice(lastIndented + 1).join("\n").trim()
    };
  }

  return { thinking: "", answer: text };
}

function handleStdout(data: string) {
  const residual = extractFrames(data);
  const clean = stripAnsi(data);
  terminalBuffer = (terminalBuffer + clean).slice(-16000);
  responseBuffer = (responseBuffer + stripAnsi(residual)).slice(-50000);
  emit({ type: "terminal", text: clean });
  setAssistantTrace(responseBuffer, visual.phase);

  if (/(^|\n)>\s*$/.test(responseBuffer) && /total time:/i.test(responseBuffer)) {
    const parsed = parseFinalAnswer(responseBuffer);
    const { thinking, answer } = splitThought(parsed);
    setAssistantContent(answer || parsed);
    if (currentAssistant && thinking) {
      currentAssistant.thinking = thinking;
      emit({ type: "assistant_thinking", id: currentAssistant.id, thinking });
    }

    const timing = responseBuffer.match(
      /total time:\s*([\d.]+)ms, time per step:\s*([\d.]+)ms \((\d+) steps over (\d+) blocks(?:, (\d+) tokens)?/i
    );
    if (timing && currentAssistant) {
      const totalMs = Number(timing[1]);
      const tokens = timing[5] !== undefined ? Number(timing[5]) : null;
      const metrics: TurnMetrics = {
        totalMs,
        perStepMs: Number(timing[2]),
        steps: Number(timing[3]),
        blocks: Number(timing[4]),
        tokens,
        tokensPerSec: tokens !== null && totalMs > 0 ? Math.round((tokens / (totalMs / 1000)) * 10) / 10 : null,
        prefillMs: turnStartedAt !== null && firstFrameAt !== null ? firstFrameAt - turnStartedAt : null
      };
      currentAssistant.metrics = metrics;
      emit({ type: "assistant_metrics", id: currentAssistant.id, metrics });
    }

    committedText = "";
    visual = { ...visual, phase: "complete", percent: visual.totalSteps > 0 ? 100 : visual.percent };
    emit({ type: "visual", visual });
    setAssistantTrace(responseBuffer, "complete");
    attachFramesToAssistant();
    responseBuffer = "";
  }
}

function handleStderr(data: string) {
  const clean = stripAnsi(data);
  terminalBuffer = (terminalBuffer + clean).slice(-16000);
  emit({ type: "terminal", text: clean });
}

let processNPredict: number | null = null;
let processMaxSteps: number | null = null;

function startModel(nPredict = 4096, maxSteps = 0) {
  const resolvedModel = resolveModelPath();
  if (
    llama &&
    processState === "running" &&
    processNPredict === nPredict &&
    processMaxSteps === maxSteps &&
    runnerModelPath === resolvedModel
  ) {
    return;
  }

  // -n and -m fix the token budget, context size and weights for the lifetime
  // of the process, so changing either requires a fresh runner. The CLI keeps
  // its own chat history, which this resets too.
  if (llama) {
    llama.kill();
    llama = null;
  }

  if (!fs.existsSync(binaryPath)) {
    throw new Error(`Missing llama-diffusion-cli at ${binaryPath}. Run ./start.sh without SKIP_MODEL_SETUP.`);
  }

  if (!resolvedModel || !fs.existsSync(resolvedModel)) {
    throw new Error("No model available. Download and load a variant in the Models panel.");
  }

  currentAssistant = null;
  terminalBuffer = "";
  responseBuffer = "";
  rawFrameBuffer = "";
  currentFrames = [];
  committedText = "";
  lastStep = -1;
  visual = emptyVisual();
  startedAt = Date.now();
  updateStatus("starting");

  const args = [
    "-m",
    resolvedModel,
    ...extraArgs,
    "-cnv",
    "-n",
    String(nPredict),
    "--diffusion-visual",
    "--diffusion-visual-progress"
  ];
  if (maxSteps > 0) {
    args.push("--diffusion-eb-max-steps", String(maxSteps));
  }

  const child = spawn(binaryPath, args, {
    cwd: root,
    env: {
      ...process.env,
      TERM: "xterm-256color",
      // canvas viewport for the patched CLI: piped stdout otherwise falls back to
      // 24x80 and silently truncates large answers in every frame
      DIFFUSION_VISUAL_ROWS: process.env.DIFFUSION_VISUAL_ROWS ?? "160",
      // wide enough that no paragraph hits the per-line clamp; the client soft-wraps
      DIFFUSION_VISUAL_COLS: process.env.DIFFUSION_VISUAL_COLS ?? "4096"
    },
    stdio: "pipe"
  });
  llama = child;
  processNPredict = nPredict;
  processMaxSteps = maxSteps;
  runnerModelPath = resolvedModel;

  updateStatus("running");
  void emitModels();
  child.stdout.on("data", (data: Buffer) => {
    if (llama === child) handleStdout(data.toString("utf-8"));
  });
  child.stderr.on("data", (data: Buffer) => {
    if (llama === child) handleStderr(data.toString("utf-8"));
  });
  child.on("error", (error) => {
    if (llama !== child) {
      return; // superseded by a respawn; don't clobber the live process state
    }
    lastExitCode = null;
    llama = null;
    currentAssistant = null;
    updateStatus("error");
    emit({ type: "error", message: error.message });
  });
  child.on("close", (exitCode) => {
    if (llama !== child) {
      return; // superseded by a respawn; don't clobber the live process state
    }
    lastExitCode = exitCode;
    llama = null;
    runnerModelPath = null;
    attachFramesToAssistant();
    currentAssistant = null;
    visual = { ...visual, phase: "complete" };
    updateStatus(exitCode === 0 ? "exited" : "error");
    void emitModels();
  });
}

app.get("/api/status", (_req, res) => {
  res.json({ status: status(), messages, visual });
});

app.get("/api/events", (req, res) => {
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive"
  });
  res.write(`data: ${JSON.stringify({ type: "ready", status: status(), messages, visual })}\n\n`);
  clients.add(res);

  req.on("close", () => {
    clients.delete(res);
  });
});

app.post("/api/chat", (req, res) => {
  const message = String(req.body?.message ?? "").trim();
  const nPredict = Number(req.body?.nPredict ?? 4096);
  const maxSteps = Number(req.body?.maxSteps ?? 0);

  if (!message) {
    res.status(400).json({ error: "Message is required." });
    return;
  }

  try {
    startModel(Number.isFinite(nPredict) ? nPredict : 4096, Number.isFinite(maxSteps) ? maxSteps : 0);
    currentAssistant = null;
    responseBuffer = "";
    currentFrames = [];
    committedText = "";
    turnStartedAt = Date.now();
    firstFrameAt = null;
    lastStep = -1;
    visual = { ...emptyVisual(), phase: "prefill", updatedAt: Date.now() };
    emit({ type: "visual", visual });
    pushMessage("user", message);
    currentAssistant = pushMessage("assistant", "");
    llama?.stdin.write(`${message}\n`);
    res.json({ ok: true });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Failed to start model.";
    updateStatus("error");
    emit({ type: "error", message });
    res.status(500).json({ error: message });
  }
});

app.post("/api/stop", (_req, res) => {
  llama?.kill();
  llama = null;
  runnerModelPath = null;
  updateStatus("idle");
  void emitModels();
  res.json({ ok: true });
});

app.get("/api/models", async (_req, res) => {
  res.json({ models: await buildVariants(), downloading: activeDownload?.id ?? null });
});

app.post("/api/models/download", async (req, res) => {
  const id = String(req.body?.id ?? "");
  if (activeDownload) {
    res.status(409).json({ error: `Already downloading ${activeDownload.id}.` });
    return;
  }
  const variant = (await buildVariants()).find((entry) => entry.id === id);
  if (!variant) {
    res.status(404).json({ error: "Unknown model variant." });
    return;
  }
  if (variant.downloaded) {
    res.json({ ok: true, alreadyDownloaded: true });
    return;
  }
  downloadVariant(variant).catch((error: unknown) => {
    const message =
      error instanceof Error && error.name === "AbortError"
        ? "Download cancelled."
        : error instanceof Error
          ? error.message
          : "Download failed.";
    emit({ type: "error", message });
  });
  res.json({ ok: true });
});

app.post("/api/models/cancel", (_req, res) => {
  activeDownload?.abort.abort();
  res.json({ ok: true });
});

app.post("/api/models/load", async (req, res) => {
  const id = String(req.body?.id ?? "");
  const variant = (await buildVariants()).find((entry) => entry.id === id);
  if (!variant) {
    res.status(404).json({ error: "Unknown model variant." });
    return;
  }
  if (!variant.downloaded) {
    res.status(400).json({ error: "Download this variant first." });
    return;
  }
  try {
    setActiveModel(path.join(modelDir, variant.files[0].name));
    startModel(processNPredict ?? 4096, processMaxSteps ?? 0);
    void emitModels();
    res.json({ ok: true });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Failed to load model.";
    updateStatus("error");
    emit({ type: "error", message });
    res.status(500).json({ error: message });
  }
});

app.post("/api/models/unload", (_req, res) => {
  llama?.kill();
  llama = null;
  runnerModelPath = null;
  updateStatus("idle");
  void emitModels();
  res.json({ ok: true });
});

app.post("/api/models/delete", async (req, res) => {
  const id = String(req.body?.id ?? "");
  const variant = (await buildVariants()).find((entry) => entry.id === id);
  if (!variant) {
    res.status(404).json({ error: "Unknown model variant." });
    return;
  }
  if (activeDownload?.id === id) {
    res.status(409).json({ error: "Cancel the download first." });
    return;
  }
  if (variant.loaded) {
    llama?.kill();
    llama = null;
    runnerModelPath = null;
    updateStatus("idle");
  }
  for (const file of variant.files) {
    const target = path.join(modelDir, file.name);
    for (const candidate of [target, `${target}.part`]) {
      if (fs.existsSync(candidate)) {
        fs.rmSync(candidate);
      }
    }
  }
  if (variant.active) {
    setActiveModel(null);
  }
  void emitModels();
  res.json({ ok: true });
});

const vite = await createViteServer({
  root,
  server: {
    middlewareMode: true,
    hmr: { server }
  },
  appType: "spa"
});

app.use(vite.middlewares);
app.use("*", async (req, res, next) => {
  try {
    const url = req.originalUrl;
    let template = fs.readFileSync(path.resolve(root, "index.html"), "utf-8");
    template = await vite.transformIndexHtml(url, template);
    res.status(200).set({ "Content-Type": "text/html" }).end(template);
  } catch (error) {
    vite.ssrFixStacktrace(error as Error);
    next(error);
  }
});

server.listen(port, "127.0.0.1", () => {
  console.log(`DiffusionGemma Lab: http://127.0.0.1:${port}`);
});
