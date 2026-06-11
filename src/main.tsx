import React, { FormEvent, memo, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Brain,
  CheckCircle2,
  CircleStop,
  Cpu,
  Download,
  Flame,
  HardDrive,
  Loader2,
  MessageSquare,
  Pause,
  Play,
  Power,
  RotateCcw,
  Send,
  Sparkles,
  TerminalSquare,
  Trash2,
  Waves,
  X
} from "lucide-react";
import "./styles.css";

type ChatRole = "user" | "assistant" | "system";

type VisualFrame = {
  frame: string;
  step: number;
  totalSteps: number;
  percent: number;
  block: number;
};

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
  totalMs: number;
  perStepMs: number;
  steps: number;
  blocks: number;
  tokens: number | null;
  tokensPerSec: number | null;
  prefillMs: number | null;
};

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

type ServerEvent =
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

const emptyStatus: RuntimeStatus = {
  process: "idle",
  modelPath: "",
  modelExists: false,
  binaryPath: "",
  binaryExists: false,
  lastExitCode: null,
  startedAt: null
};

const emptyVisual: VisualState = {
  frame: "",
  updatedAt: null,
  frameCount: 0,
  phase: "waiting",
  step: 0,
  totalSteps: 0,
  percent: 0,
  block: 0
};

// ---------------------------------------------------------------------------
// Diffusion canvas rendering
//
// Each frame from the runner is the canvas text where still-masked tokens are
// spaces. Runs of 2+ spaces (and line edges) are treated as masked regions and
// drawn as shimmering noise glyphs; characters that differ from the previous
// frame flash bright as "just sampled" before settling.
//
// The settle map records, for every character cell, the frame index at which
// the model first committed to it — early-settled cells render cool, the ones
// the model kept masked until the end render hot.
// ---------------------------------------------------------------------------

const NOISE_GLYPHS = "·∙:░▒∘⋅+×‥";

function noiseText(row: number, start: number, length: number, tick: number) {
  let out = "";
  for (let k = 0; k < length; k++) {
    const col = start + k;
    out += NOISE_GLYPHS[(row * 31 + col * 17 + tick * 7 + ((col * col) % 5)) % NOISE_GLYPHS.length];
  }
  return out;
}

type SettleMap = { rows: number[][]; total: number };

function computeSettleMap(frames: VisualFrame[]): SettleMap {
  const rows: number[][] = [];
  frames.forEach((entry, frameIndex) => {
    const lines = entry.frame.split("\n");
    lines.forEach((line, rowIndex) => {
      const row = (rows[rowIndex] ??= []);
      for (let col = 0; col < line.length; col++) {
        if (line[col] !== " " && row[col] === undefined) {
          row[col] = frameIndex;
        }
      }
    });
  });
  return { rows, total: Math.max(1, frames.length - 1) };
}

const HEAT_BUCKETS = 12;

function heatColor(bucket: number) {
  const v = bucket / (HEAT_BUCKETS - 1);
  return `hsl(${168 - v * 145}, ${72 + v * 16}%, ${56 + v * 8}%)`;
}

type CellKind = "masked" | "fresh" | "settled";

type Segment = { kind: CellKind; text: string; start: number; bucket?: number };

function segmentLine(line: string, prev: string, heatRow?: number[], heatTotal?: number): Segment[] {
  const segments: Segment[] = [];
  const push = (kind: CellKind, text: string, start: number, bucket?: number) => {
    const last = segments[segments.length - 1];
    if (last && last.kind === kind && last.bucket === bucket) {
      last.text += text;
    } else {
      segments.push({ kind, text, start, bucket });
    }
  };

  const bucketAt = (col: number) => {
    if (!heatRow || heatTotal === undefined) {
      return undefined;
    }
    const settled = heatRow[col];
    if (settled === undefined) {
      return undefined;
    }
    return Math.min(HEAT_BUCKETS - 1, Math.floor((settled / heatTotal) * HEAT_BUCKETS));
  };

  const n = line.length;
  let i = 0;
  while (i < n) {
    if (line[i] === " ") {
      let j = i;
      while (j < n && line[j] === " ") j++;
      const isEdge = i === 0 || j === n;
      push(j - i >= 2 || isEdge ? "masked" : "settled", line.slice(i, j), i, undefined);
      i = j;
    } else {
      const kind = prev[i] === line[i] ? "settled" : "fresh";
      push(kind, line[i], i, bucketAt(i));
      i++;
    }
  }
  return segments;
}

const CanvasLine = memo(function CanvasLine({
  line,
  prev,
  row,
  tick,
  heatRow,
  heatTotal
}: {
  line: string;
  prev: string;
  row: number;
  tick: number;
  heatRow?: number[];
  heatTotal?: number;
}) {
  const segments = segmentLine(line, prev, heatRow, heatTotal);
  return (
    <div className="canvas-line">
      {segments.map((segment) =>
        segment.kind === "masked" ? (
          <span key={segment.start} className="cell-masked">
            {noiseText(row, segment.start, segment.text.length, tick)}
          </span>
        ) : segment.kind === "fresh" ? (
          <span
            key={`${segment.start}:${tick}`}
            className="cell-fresh"
            style={segment.bucket !== undefined ? { color: heatColor(segment.bucket) } : undefined}
          >
            {segment.text}
          </span>
        ) : (
          <span
            key={segment.start}
            style={segment.bucket !== undefined ? { color: heatColor(segment.bucket) } : undefined}
          >
            {segment.text}
          </span>
        )
      )}
      {line.length === 0 ? " " : null}
    </div>
  );
});

function DiffusionCanvas({
  frame,
  prev,
  tick,
  settled,
  heat
}: {
  frame: string;
  prev: string[];
  tick: number;
  settled: boolean;
  heat?: SettleMap | null;
}) {
  const lines = frame ? frame.split("\n") : [];

  return (
    <div className={`diffusion-canvas ${settled ? "settled" : ""}`}>
      {lines.map((line, row) => (
        <CanvasLine
          key={row}
          line={line}
          prev={settled ? line : prev[row] ?? ""}
          row={row}
          tick={settled ? 0 : tick}
          heatRow={heat ? heat.rows[row] : undefined}
          heatTotal={heat ? heat.total : undefined}
        />
      ))}
    </div>
  );
}

function LiveCanvas({ visual }: { visual: VisualState }) {
  const prevRef = useRef<string[]>([]);

  const prev = prevRef.current;

  useEffect(() => {
    prevRef.current = visual.frame ? visual.frame.split("\n") : [];
  }, [visual.frameCount, visual.frame]);

  return (
    <DiffusionCanvas
      frame={visual.frame}
      prev={visual.phase === "complete" ? [] : prev}
      tick={visual.phase === "complete" ? 0 : visual.frameCount}
      settled={visual.phase === "complete"}
    />
  );
}

function PhaseBadge({ phase }: { phase: VisualState["phase"] }) {
  const label =
    phase === "waiting"
      ? "Idle"
      : phase === "prefill"
        ? "Reading prompt"
        : phase === "denoising"
          ? "Denoising"
          : "Complete";

  return (
    <span className={`phase-badge ${phase}`}>
      {phase === "denoising" ? (
        <span className="eq">
          <i />
          <i />
          <i />
        </span>
      ) : phase === "prefill" ? (
        <Loader2 className="spin" size={12} />
      ) : phase === "complete" ? (
        <CheckCircle2 size={12} />
      ) : (
        <span className="phase-dot" />
      )}
      {label}
    </span>
  );
}

function ProgressBar({
  percent,
  step,
  totalSteps,
  block,
  active,
  done
}: {
  percent: number;
  step: number;
  totalSteps: number;
  block: number;
  active: boolean;
  done: boolean;
}) {
  return (
    <div className="progress-row">
      <div className={`progress-track ${active ? "active" : ""} ${done ? "done" : ""}`}>
        <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(0, done ? 100 : percent))}%` }} />
      </div>
      <span className="progress-meta">
        {totalSteps > 0 ? `step ${step}/${totalSteps}` : "—"}
        {block > 1 ? ` · block ${block}` : ""}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Replay player: scrub or play back the recorded denoising frames of a
// completed message, with an optional settle-order heatmap overlay.
// ---------------------------------------------------------------------------

function ReplayPlayer({ frames }: { frames: VisualFrame[] }) {
  const [index, setIndex] = useState(frames.length - 1);
  const [playing, setPlaying] = useState(false);
  const [heat, setHeat] = useState(false);

  const settle = useMemo(() => computeSettleMap(frames), [frames]);

  useEffect(() => {
    setIndex(frames.length - 1);
  }, [frames]);

  useEffect(() => {
    if (!playing) {
      return;
    }
    const timer = setInterval(() => {
      setIndex((current) => {
        if (current + 1 >= frames.length) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 55);
    return () => clearInterval(timer);
  }, [playing, frames.length]);

  const current = frames[Math.min(index, frames.length - 1)];
  const prev = index > 0 ? frames[index - 1].frame.split("\n") : [];
  const atEnd = index >= frames.length - 1;

  function togglePlay() {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (atEnd) {
      setIndex(0);
    }
    setPlaying(true);
  }

  return (
    <div className="replay">
      <div className="replay-controls">
        <button className="icon-button" type="button" onClick={togglePlay} title={playing ? "Pause" : "Replay"}>
          {playing ? <Pause size={15} /> : atEnd ? <RotateCcw size={15} /> : <Play size={15} />}
        </button>
        <input
          aria-label="Replay position"
          type="range"
          min={0}
          max={frames.length - 1}
          value={index}
          onChange={(event) => {
            setPlaying(false);
            setIndex(Number(event.target.value));
          }}
        />
        <button
          className={`icon-button heat-toggle ${heat ? "on" : ""}`}
          type="button"
          onClick={() => setHeat((value) => !value)}
          title="Settle-order heatmap: cool = settled early, hot = settled late"
        >
          <Flame size={15} />
        </button>
      </div>
      <div className="replay-meta">
        frame {index + 1}/{frames.length}
        {current.totalSteps > 0 ? ` · step ${current.step}/${current.totalSteps}` : ""}
        {current.block > 1 ? ` · block ${current.block}` : ""}
        {heat ? <span className="heat-legend">early <i /> late</span> : null}
      </div>
      <DiffusionCanvas
        frame={current.frame}
        prev={prev}
        tick={index}
        settled={!playing && atEnd && !heat}
        heat={heat ? settle : null}
      />
    </div>
  );
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [status, setStatus] = useState<RuntimeStatus>(emptyStatus);
  const [visual, setVisual] = useState<VisualState>(emptyVisual);
  const [input, setInput] = useState("");
  const [nPredict, setNPredict] = useState(4096);
  const [maxSteps, setMaxSteps] = useState(0);
  const firstFrameAtRef = useRef<number | null>(null);
  const [error, setError] = useState("");
  const [terminal, setTerminal] = useState("");
  const [models, setModels] = useState<ModelVariant[]>([]);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ id: string; received: number; total: number } | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const isRunning = status.process === "running" || status.process === "starting";
  const canSend = input.trim().length > 0 && status.binaryExists && status.modelExists;
  const isGenerating = visual.phase === "prefill" || visual.phase === "denoising";

  const liveAssistantId = useMemo(() => {
    if (!isGenerating) {
      return null;
    }
    // committed blocks stream into content while later blocks still denoise,
    // so the live message can have text and remain live
    const lastAssistant = [...messages].reverse().find((message) => message.role === "assistant");
    return lastAssistant ? lastAssistant.id : null;
  }, [messages, isGenerating]);

  const uptime = useMemo(() => {
    if (!status.startedAt || !isRunning) {
      return "0s";
    }
    const seconds = Math.max(0, Math.floor((Date.now() - status.startedAt) / 1000));
    const mins = Math.floor(seconds / 60);
    const rest = seconds % 60;
    return mins > 0 ? `${mins}m ${rest}s` : `${rest}s`;
  }, [status.startedAt, isRunning, visual.frameCount]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, liveAssistantId && visual.frameCount]);

  useEffect(() => {
    const events = new EventSource("/api/events");
    events.onmessage = (message) => {
      const event = JSON.parse(message.data) as ServerEvent;

      if (event.type === "ready") {
        setStatus(event.status);
        setMessages(event.messages);
        setVisual(event.visual);
      }

      if (event.type === "status") {
        setStatus(event.status);
      }

      if (event.type === "message") {
        setMessages((existing) => [...existing.filter((item) => item.id !== event.message.id), event.message]);
      }

      if (event.type === "assistant_delta") {
        setMessages((existing) => {
          const found = existing.some((message) => message.id === event.id);
          if (!found) {
            return [
              ...existing,
              { id: event.id, role: "assistant", content: event.content, createdAt: Date.now() }
            ];
          }
          return existing.map((message) =>
            message.id === event.id ? { ...message, content: event.content } : message
          );
        });
      }

      if (event.type === "assistant_trace") {
        setMessages((existing) =>
          existing.map((message) =>
            message.id === event.id
              ? {
                  ...message,
                  trace: event.trace,
                  traceFrameCount: event.frameCount,
                  tracePhase: event.phase
                }
              : message
          )
        );
      }

      if (event.type === "assistant_frames") {
        setMessages((existing) =>
          existing.map((message) =>
            message.id === event.id ? { ...message, frames: event.frames } : message
          )
        );
      }

      if (event.type === "assistant_thinking") {
        setMessages((existing) =>
          existing.map((message) =>
            message.id === event.id ? { ...message, thinking: event.thinking } : message
          )
        );
      }

      if (event.type === "assistant_metrics") {
        setMessages((existing) =>
          existing.map((message) =>
            message.id === event.id ? { ...message, metrics: event.metrics } : message
          )
        );
      }

      if (event.type === "visual") {
        if (event.visual.frameCount <= 1) {
          firstFrameAtRef.current = event.visual.frameCount === 1 ? Date.now() : null;
        }
        setVisual(event.visual);
      }

      if (event.type === "terminal") {
        setTerminal((existing) => (existing + event.text).slice(-12000));
      }

      if (event.type === "models") {
        setModels(event.models);
        setDownloadingId(event.downloading);
        if (!event.downloading) {
          setProgress(null);
        }
      }

      if (event.type === "model_progress") {
        setProgress({ id: event.id, received: event.received, total: event.total });
      }

      if (event.type === "error") {
        setError(event.message);
      }
    };

    events.onerror = () => {
      setError("Lost connection to the local app server.");
    };

    return () => events.close();
  }, []);

  useEffect(() => {
    fetch("/api/models")
      .then((res) => res.json())
      .then((body) => {
        setModels(body.models ?? []);
        setDownloadingId(body.downloading ?? null);
      })
      .catch(() => {});
  }, []);

  async function modelAction(action: "download" | "cancel" | "load" | "unload" | "delete", id?: string) {
    setError("");
    const res = await fetch(`/api/models/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(id ? { id } : {})
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({ error: `Model ${action} failed.` }));
      setError(body.error ?? `Model ${action} failed.`);
    }
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message) {
      return;
    }

    setInput("");
    setError("");

    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, nPredict, maxSteps })
    });

    if (!response.ok) {
      const body = await response.json().catch(() => ({ error: "Failed to send message." }));
      setError(body.error ?? "Failed to send message.");
    }
  }

  async function stopModel() {
    await fetch("/api/stop", { method: "POST" });
  }

  return (
    <main className="app-shell">
      <section className="topbar">
        <div className="brand">
          <div className={`brand-mark ${visual.phase === "denoising" ? "denoising" : ""}`}>
            <Brain size={21} />
          </div>
          <div>
            <h1>DiffusionGemma Lab</h1>
            <p>Watch answers condense out of noise — a diffusion LLM, locally</p>
          </div>
        </div>

        <div className="topbar-status">
          <PhaseBadge phase={visual.phase} />
          <div className={`status-pill ${status.process}`}>
            <span className="status-dot" />
            {status.process}
          </div>
        </div>
      </section>

      <section className="workspace">
        <aside className="side-panel">
          <div className="panel-block">
            <div className="panel-heading">
              <Cpu size={17} />
              Runtime
            </div>
            <Metric label="Model" value={status.modelExists ? "ready" : "missing"} />
            <Metric label="Runner" value={status.binaryExists ? "ready" : "missing"} />
            <Metric label="Session" value={uptime} />
          </div>

          <ModelsPanel
            models={models}
            downloadingId={downloadingId}
            progress={progress}
            onAction={modelAction}
          />

          <div className="panel-block">
            <div className="panel-heading">
              <Sparkles size={17} />
              Generation
            </div>
            <label className="range-label" htmlFor="tokens">
              Max tokens <span>{nPredict}</span>
            </label>
            <input
              id="tokens"
              min={256}
              max={4096}
              step={256}
              type="range"
              value={nPredict}
              onChange={(event) => setNPredict(Number(event.target.value))}
            />
            <label className="range-label" htmlFor="steps">
              Max steps / block <span>{maxSteps === 0 ? "auto (48)" : maxSteps}</span>
            </label>
            <input
              id="steps"
              min={0}
              max={64}
              step={8}
              type="range"
              value={maxSteps}
              onChange={(event) => setMaxSteps(Number(event.target.value))}
            />
            <p className="range-hint">
              Fewer steps denoise faster at some quality cost. Changing either slider reloads the model.
            </p>
          </div>

          <div className="panel-block paths">
            <div className="panel-heading">
              <TerminalSquare size={17} />
              Paths
            </div>
            <code>{status.modelPath || "Model path pending"}</code>
            <code>{status.binaryPath || "Runner path pending"}</code>
          </div>

          <details className="terminal-details">
            <summary>Raw stream</summary>
            <pre>{terminal || "No terminal output yet."}</pre>
          </details>
        </aside>

        <section className="chat-panel">
          <div className="messages">
            {messages.length === 0 ? (
              <div className="empty-state">
                <MessageSquare size={26} />
                <h2>Start a local conversation</h2>
                <p>
                  Unlike a normal LLM, the whole answer exists at once as noise — ask a question and
                  watch the tokens crystallize out of it, most-confident first.
                </p>
              </div>
            ) : (
              messages.map((message) => (
                <MessageBubble
                  key={message.id}
                  message={message}
                  live={message.id === liveAssistantId}
                  visual={visual}
                  firstFrameAt={firstFrameAtRef.current}
                />
              ))
            )}
            <div ref={chatEndRef} />
          </div>

          {error ? <div className="error-banner">{error}</div> : null}
          {!status.binaryExists ? (
            <div className="setup-banner">
              Run <code>./start.sh</code> without <code>SKIP_MODEL_SETUP</code> to build the runner.
            </div>
          ) : !status.modelExists ? (
            <div className="setup-banner">No model on disk — download a variant in the Models panel.</div>
          ) : null}

          <form className="composer" onSubmit={sendMessage}>
            <textarea
              aria-label="Message"
              placeholder="Message DiffusionGemma..."
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <div className="composer-actions">
              <button className="icon-button secondary" type="button" onClick={stopModel} title="Stop model">
                <CircleStop size={18} />
              </button>
              <button className="send-button" type="submit" disabled={!canSend}>
                {isRunning ? <Loader2 className="spin" size={18} /> : <Send size={18} />}
                Send
              </button>
            </div>
          </form>
        </section>
      </section>
    </main>
  );
}

function gb(bytes: number) {
  return bytes > 0 ? `${(bytes / 1e9).toFixed(1)} GB` : "?";
}

function ModelsPanel({
  models,
  downloadingId,
  progress,
  onAction
}: {
  models: ModelVariant[];
  downloadingId: string | null;
  progress: { id: string; received: number; total: number } | null;
  onAction: (action: "download" | "cancel" | "load" | "unload" | "delete", id?: string) => void;
}) {
  return (
    <div className="panel-block models">
      <div className="panel-heading">
        <HardDrive size={17} />
        Models
      </div>
      {models.length === 0 ? (
        <p className="models-empty">Fetching variants from Hugging Face…</p>
      ) : (
        models.map((variant) => {
          const downloading = downloadingId === variant.id;
          const pct =
            downloading && progress?.id === variant.id && progress.total > 0
              ? Math.min(100, (progress.received / progress.total) * 100)
              : downloading && variant.totalSize > 0
                ? Math.min(100, (variant.downloadedBytes / variant.totalSize) * 100)
                : 0;
          return (
            <div key={variant.id} className={`model-row ${variant.active ? "selected" : ""}`}>
              <div className="model-info">
                <strong>{variant.label}</strong>
                <span>
                  {gb(variant.totalSize)}
                  {variant.loaded ? " · loaded" : variant.active ? " · selected" : variant.downloaded ? " · on disk" : ""}
                </span>
              </div>
              {downloading ? (
                <div className="model-actions downloading">
                  <div className="model-progress">
                    <div style={{ width: `${pct}%` }} />
                  </div>
                  <span className="model-pct">{Math.floor(pct)}%</span>
                  <button className="icon-button mini" title="Cancel download" onClick={() => onAction("cancel")}>
                    <X size={13} />
                  </button>
                </div>
              ) : variant.downloaded ? (
                <div className="model-actions">
                  {variant.loaded ? (
                    <button className="icon-button mini on" title="Unload from memory" onClick={() => onAction("unload")}>
                      <Power size={13} />
                    </button>
                  ) : (
                    <button className="icon-button mini" title="Load into memory" onClick={() => onAction("load", variant.id)}>
                      <Play size={13} />
                    </button>
                  )}
                  <button
                    className="icon-button mini danger"
                    title="Delete from disk"
                    onClick={() => onAction("delete", variant.id)}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ) : (
                <div className="model-actions">
                  <button
                    className="icon-button mini"
                    title={`Download ${gb(variant.totalSize)}`}
                    disabled={downloadingId !== null}
                    onClick={() => onAction("download", variant.id)}
                  >
                    <Download size={13} />
                  </button>
                </div>
              )}
            </div>
          );
        })
      )}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function MessageBubble({
  message,
  live,
  visual,
  firstFrameAt
}: {
  message: ChatMessage;
  live?: boolean;
  visual?: VisualState;
  firstFrameAt?: number | null;
}) {
  const traceLabel =
    message.traceFrameCount && message.traceFrameCount > 0
      ? `Diffusion trace · ${message.traceFrameCount} frames · ${message.tracePhase ?? "running"}`
      : "Diffusion trace";

  const showLiveCanvas = live && visual && visual.phase === "denoising" && visual.frame;
  const showThinking = live && (!visual || visual.phase === "prefill" || !visual.frame);

  const liveStepsPerSec =
    showLiveCanvas && firstFrameAt && visual!.frameCount > 2
      ? (visual!.frameCount / Math.max(0.001, (Date.now() - firstFrameAt) / 1000)).toFixed(1)
      : null;

  return (
    <article className={`message ${message.role} ${showLiveCanvas ? "denoising" : ""}`}>
      <div className="message-label">
        {message.role}
        {showLiveCanvas ? (
          <span className="live-tag">
            denoising · {visual!.percent}%{liveStepsPerSec ? ` · ${liveStepsPerSec} steps/s` : ""}
          </span>
        ) : null}
      </div>
      {showLiveCanvas ? (
        <div className="message-content live">
          <ProgressBar
            percent={visual!.percent}
            step={visual!.step}
            totalSteps={visual!.totalSteps}
            block={visual!.block}
            active
            done={false}
          />
          {message.thinking ? (
            <details className="message-thinking">
              <summary>Thinking</summary>
              <pre>{message.thinking}</pre>
            </details>
          ) : null}
          {message.content ? <div className="live-committed">{message.content}</div> : null}
          <LiveCanvas visual={visual!} />
        </div>
      ) : showThinking ? (
        <div className="message-content thinking">
          <span className="thinking-dots">
            <i />
            <i />
            <i />
          </span>
          reading prompt
          <div className="scan-line" />
        </div>
      ) : (
        <>
          {message.thinking ? (
            <details className="message-thinking">
              <summary>Thinking</summary>
              <pre>{message.thinking}</pre>
            </details>
          ) : null}
          <div className="message-content">{message.content || "..."}</div>
        </>
      )}
      {message.role === "assistant" && message.frames && message.frames.length > 1 && !showLiveCanvas ? (
        <details className="message-replay" open={false}>
          <summary>Replay denoising · {message.frames.length} frames</summary>
          <ReplayPlayer frames={message.frames} />
        </details>
      ) : null}
      {message.role === "assistant" && message.metrics && !showLiveCanvas ? (
        <div className="message-metrics">
          {message.metrics.tokens !== null ? `${message.metrics.tokens} tok` : null}
          {message.metrics.tokensPerSec !== null ? ` · ${message.metrics.tokensPerSec} tok/s` : null}
          {` · ${message.metrics.steps} steps / ${message.metrics.blocks} block${message.metrics.blocks > 1 ? "s" : ""}`}
          {` · ${Math.round(message.metrics.perStepMs)} ms/step`}
          {` · ${(message.metrics.totalMs / 1000).toFixed(1)}s`}
          {message.metrics.prefillMs !== null ? ` (+${(message.metrics.prefillMs / 1000).toFixed(1)}s prefill)` : null}
        </div>
      ) : null}
      {message.role === "assistant" && message.trace ? (
        <details className="message-trace">
          <summary>{traceLabel}</summary>
          <pre>{message.trace}</pre>
        </details>
      ) : null}
    </article>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
