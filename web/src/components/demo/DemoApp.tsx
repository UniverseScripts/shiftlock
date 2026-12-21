"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ConceptLabel, DotMessage } from "@/components/DotMessage";
import { Phone } from "@/components/Phone";
import { TerminalFrame, TerminalLines } from "@/components/Terminal";
import demoRepo from "@/data/demo-repo.json";
import recordingJson from "@/data/recording.json";
import type {
  Alert,
  ApiError,
  DemoFile,
  Health,
  Hit,
  RunResponse,
  RunSummary,
  ScanResult,
  WatchReport,
  WatchResponse,
} from "@/lib/contract";
import { runLines, scanLines, watchLines, when, type TermLine } from "@/lib/format";
import { Editor } from "./Editor";
import { FileTree } from "./FileTree";

const recording = recordingJson as WatchReport;
const INITIAL_FILES: DemoFile[] = demoRepo.files;
const DAYS = 60;
const CMD_BUTTON =
  "rounded border border-line bg-surface-2 px-3 py-1.5 font-mono text-xs text-ink hover:border-green disabled:opacity-40";

type Mode = "live" | "replay";
type HealthState =
  | { status: "checking" }
  | { status: "ok"; live: boolean; version: string }
  | { status: "down"; reason: string };

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function post<T>(path: string, body: unknown): Promise<{ status: number; data: T | ApiError }> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  let data: T | ApiError;
  try {
    data = (await res.json()) as T | ApiError;
  } catch {
    data = { error: `HTTP ${res.status}: response was not JSON` };
  }
  return { status: res.status, data };
}

const isError = (d: unknown): d is ApiError => typeof d === "object" && d !== null && "error" in d;

export function DemoApp() {
  const [files, setFiles] = useState<DemoFile[]>(INITIAL_FILES);
  const [active, setActive] = useState<string>(
    INITIAL_FILES.find((f) => f.path === "app.py")?.path ?? INITIAL_FILES[0]?.path ?? "",
  );
  const [mode, setMode] = useState<Mode>("replay");
  const [health, setHealth] = useState<HealthState>({ status: "checking" });
  const [lines, setLines] = useState<TermLine[]>([
    { kind: "muted", text: "shiftlock demo · pick a command below." },
  ]);
  const [busy, setBusy] = useState(false);
  const [hits, setHits] = useState<Hit[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [run, setRun] = useState<RunSummary | null>(null);
  const [runSource, setRunSource] = useState<string>("");
  const alive = useRef(true);
  const termRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    alive.current = true;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4000);
    fetch("/api/py/health", { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const h = (await res.json()) as Health;
        setHealth({ status: "ok", live: h.live, version: h.version });
        setMode("live");
      })
      .catch((e: unknown) => {
        setHealth({ status: "down", reason: e instanceof Error && e.name !== "AbortError" ? e.message : "no response" });
      })
      .finally(() => clearTimeout(timer));
    return () => {
      alive.current = false;
      controller.abort();
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    const el = termRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines]);

  const print = useCallback(async (more: TermLine[], gap = 35) => {
    for (const line of more) {
      if (!alive.current) return;
      setLines((prev) => [...prev, line]);
      await sleep(gap);
    }
  }, []);

  const typeCommand = useCallback(async (cmd: string) => {
    setLines((prev) => [...prev, { kind: "cmd", text: "" }]);
    for (let i = 1; i <= cmd.length; i++) {
      if (!alive.current) return;
      const text = cmd.slice(0, i);
      setLines((prev) => [...prev.slice(0, -1), { kind: "cmd", text }]);
      await sleep(16);
    }
    await sleep(120);
  }, []);

  const replayNote = useCallback(
    () => print([{ kind: recording.placeholder ? "err" : "info", text: `replay · recorded ${when(recording.generated_at)}${recording.placeholder ? " · PLACEHOLDER DATA" : ""}` }]),
    [print],
  );

  const scan = async () => {
    await typeCommand("shiftlock scan .");
    if (mode === "replay") {
      await replayNote();
      setHits(recording.scan.hits);
      await print(scanLines(recording.scan.files_scanned, recording.scan.hits));
      return;
    }
    const { status, data } = await post<ScanResult>("/api/py/scan", { files });
    if (isError(data)) return print([{ kind: "err", text: `error (${status}): ${data.error}` }]);
    setHits(data.hits);
    await print(scanLines(data.files_scanned, data.hits));
  };

  const watch = async () => {
    await typeCommand(`shiftlock watch . --days ${DAYS}`);
    if (mode === "replay") {
      await replayNote();
      setHits(recording.scan.hits);
      setAlerts(recording.alerts);
      await print(watchLines(recording.alerts, recording.days));
      return;
    }
    const { status, data } = await post<WatchResponse>("/api/py/watch", { files, days: DAYS });
    if (isError(data)) return print([{ kind: "err", text: `error (${status}): ${data.error}` }]);
    setHits(data.scan.hits);
    setAlerts(data.alerts);
    await print([{ kind: "muted", text: `today ${data.today} · ${data.scan.hits.length} model reference(s) scanned` }]);
    await print(watchLines(data.alerts, data.days));
  };

  const runCheck = async () => {
    await typeCommand("shiftlock watch . --run");
    if (mode === "replay") {
      const recorded = recording.runs[0];
      if (!recorded) return print([{ kind: "err", text: "this recording has no run" }]);
      await replayNote();
      setAlerts(recording.alerts);
      await print(runLines(recorded), 60);
      setRun(recorded);
      setRunSource(`replay · recorded ${when(recorded.created_at)}`);
      return;
    }
    if (health.status === "ok" && !health.live) {
      return print([
        { kind: "err", text: "live calls are disabled on this server (no OpenAI key configured)." },
        { kind: "muted", text: "Switch to Replay to see the recorded run." },
      ]);
    }
    const started = Date.now();
    const label = "running gpt-4.1 → gpt-6-luna on the demo suite (live API calls)";
    setLines((prev) => [...prev, { kind: "muted", text: `${label} … 0s` }]);
    const tick = setInterval(() => {
      const s = Math.round((Date.now() - started) / 1000);
      setLines((prev) => [...prev.slice(0, -1), { kind: "muted", text: `${label} … ${s}s` }]);
    }, 1000);
    let result: { status: number; data: RunResponse | ApiError };
    try {
      result = await post<RunResponse>("/api/py/run", {});
    } catch (e) {
      clearInterval(tick);
      return print([{ kind: "err", text: `request failed: ${e instanceof Error ? e.message : String(e)}` }]);
    }
    clearInterval(tick);
    const { status, data } = result;
    if (isError(data)) {
      if (status === 429) {
        return print([
          { kind: "warn", text: `cooldown: another live run just finished. Try again in ${data.retry_after_s ?? "a few"} s.` },
          { kind: "muted", text: "Or switch to Replay to see the recorded run." },
        ]);
      }
      if (status === 503) return print([{ kind: "err", text: `live calls disabled: ${data.error}` }]);
      return print([{ kind: "err", text: `error (${status}): ${data.error}` }]);
    }
    const took = Math.round((Date.now() - started) / 1000);
    await print([
      {
        kind: "muted",
        text: data.cached
          ? `cached result from ${data.cached_at ? when(data.cached_at) : "a recent run"} (live runs are cached briefly to cap spend)`
          : `live run finished in ${took}s`,
      },
    ]);
    await print(runLines(data.run), 60);
    setRun(data.run);
    setRunSource(data.cached ? `live · cached ${data.cached_at ? when(data.cached_at) : ""}` : `live · ${when(data.run.created_at)}`);
  };

  const exec = async (fn: () => Promise<unknown>) => {
    if (busy) return;
    setBusy(true);
    try {
      await fn();
    } finally {
      if (alive.current) setBusy(false);
    }
  };

  const activeFile = files.find((f) => f.path === active);
  const hitCounts = useMemo(() => {
    const m = new Map<string, number>();
    for (const h of hits) m.set(h.path, (m.get(h.path) ?? 0) + 1);
    return m;
  }, [hits]);
  const highlight = useMemo(() => new Set(hits.filter((h) => h.path === active).map((h) => h.line)), [hits, active]);
  const runAlert = run ? (alerts.find((a) => a.model === run.baseline.model) ?? recording.alerts.find((a) => a.model === run.baseline.model)) : undefined;

  const healthText =
    health.status === "checking"
      ? "checking the shiftlock API…"
      : health.status === "down"
        ? `shiftlock API not reachable (${health.reason}) — replay only`
        : health.live
          ? `shiftlock ${health.version} API · live calls on`
          : `shiftlock ${health.version} API · live calls off (no key) — scan and watch still run live`;

  const modeBadge =
    mode === "replay" ? (
      <span className={`font-mono text-[11px] ${recording.placeholder ? "text-red" : "text-blue"}`}>
        replay · recorded {when(recording.generated_at)}
        {recording.placeholder ? " · PLACEHOLDER" : ""}
      </span>
    ) : (
      <span className="font-mono text-[11px] text-green">● live</span>
    );

  return (
    <div className="mx-auto max-w-7xl px-5 py-8">
      <div className="mb-5 flex flex-wrap items-end gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Live demo</h1>
          <p className="mt-1 text-sm text-muted">
            An [ILLUSTRATIVE] support bot that hardcodes <span className="font-mono text-amber">gpt-4.1</span>. Edit the
            code, then run the commands.
          </p>
        </div>
        <div className="ml-auto flex items-center gap-3">
          <span className="text-xs text-muted">{healthText}</span>
          <div role="radiogroup" aria-label="Mode" className="flex overflow-hidden rounded-md border border-line font-mono text-xs">
            {(["live", "replay"] as const).map((m) => (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={mode === m}
                disabled={busy || (m === "live" && health.status !== "ok")}
                onClick={() => setMode(m)}
                className={`px-3 py-1.5 disabled:cursor-not-allowed disabled:opacity-40 ${
                  mode === m ? (m === "live" ? "bg-green/20 text-green" : "bg-blue/20 text-blue") : "text-muted hover:text-ink"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 space-y-4">
          {/* IDE */}
          <div className="overflow-hidden rounded-lg border border-line bg-surface-2">
            <div className="flex h-8 items-center gap-2 border-b border-line bg-surface px-3">
              <span className="h-2.5 w-2.5 rounded-full bg-red/70" />
              <span className="h-2.5 w-2.5 rounded-full bg-amber/70" />
              <span className="h-2.5 w-2.5 rounded-full bg-green/70" />
              <span className="ml-2 rounded-t border-x border-t border-line bg-surface-2 px-3 py-1 font-mono text-xs">{active}</span>
              <button
                type="button"
                className="ml-auto font-mono text-[11px] text-muted hover:text-ink"
                onClick={() => {
                  setFiles(INITIAL_FILES);
                  setHits([]);
                }}
              >
                reset files
              </button>
            </div>
            <div className="grid h-[340px] grid-cols-[170px_minmax(0,1fr)]">
              <div className="border-r border-line bg-surface">
                <FileTree files={files} active={active} onSelect={setActive} hitCounts={hitCounts} root={demoRepo.root} />
              </div>
              {activeFile && (
                <Editor
                  key={active}
                  label={`Edit ${active}`}
                  value={activeFile.content}
                  highlight={highlight}
                  onChange={(content) => setFiles((prev) => prev.map((f) => (f.path === active ? { ...f, content } : f)))}
                />
              )}
            </div>
          </div>

          {/* Terminal */}
          <TerminalFrame title="zsh — demo-repo" right={modeBadge}>
            <div ref={termRef} className="scrollbar-thin h-[300px] overflow-auto p-4" aria-live="polite">
              <TerminalLines lines={lines} />
              {!busy && <span className="caret text-green">▍</span>}
            </div>
            <div className="flex flex-wrap gap-2 border-t border-line bg-surface p-2">
              <button type="button" disabled={busy} onClick={() => void exec(scan)} className={CMD_BUTTON}>
                ❯ shiftlock scan .
              </button>
              <button type="button" disabled={busy} onClick={() => void exec(watch)} className={CMD_BUTTON}>
                ❯ shiftlock watch --days {DAYS}
              </button>
              <button type="button" disabled={busy} onClick={() => void exec(runCheck)} className={CMD_BUTTON}>
                ❯ shiftlock watch --run
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => setLines([])}
                className="ml-auto rounded px-3 py-1.5 font-mono text-xs text-muted hover:text-ink disabled:opacity-40"
              >
                clear
              </button>
            </div>
          </TerminalFrame>
          {mode === "live" && (
            <p className="text-xs text-muted">
              Live mode: scan and watch run shiftlock on the code in the editor. The run makes real API calls on a fixed
              pair (gpt-4.1 → gpt-6-luna) and a fixed test suite, with a cost cap and a short cache.
            </p>
          )}
        </div>

        {/* Device */}
        <div>
          <Phone time="09:00">
            <div className="px-1 pt-6 text-center">
              <p className="text-5xl font-light tabular-nums text-ink">09:00</p>
              <p className="mt-1 text-xs text-ink/60">Monday</p>
            </div>
            <div className="mt-8">
              {run ? (
                <DotMessage run={run} alert={runAlert} />
              ) : (
                <p className="mx-6 rounded-2xl border border-white/10 bg-white/5 p-3 text-center text-[12px] text-ink/60">
                  Dot checks demo-repo every morning. No new messages.
                </p>
              )}
            </div>
            {runSource && <p className="absolute inset-x-0 bottom-6 text-center font-mono text-[10px] text-ink/50">{runSource}</p>}
          </Phone>
          <ConceptLabel />
        </div>
      </div>
    </div>
  );
}
