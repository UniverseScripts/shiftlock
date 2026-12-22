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
  "flex min-h-10 items-center gap-2 rounded-md border border-[#8291a4] bg-[#313943] px-3 text-left font-mono text-xs text-white hover:border-[#a6caff] hover:bg-[#414f60] focus-visible:-outline-offset-3 focus-visible:outline-white disabled:opacity-60 sm:max-xl:gap-1 sm:max-xl:px-2 sm:max-xl:text-[11px]";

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
  const [runSeq, setRunSeq] = useState(0);
  const resetPhone = useCallback(() => {
    setRun(null);
    setRunSource("");
  }, []);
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
    resetPhone();
    await typeCommand("shiftlock watch . --run");
    if (mode === "replay") {
      const recorded = recording.runs[0];
      if (!recorded) return print([{ kind: "err", text: "this recording has no run" }]);
      await replayNote();
      setAlerts(recording.alerts);
      await print(runLines(recorded), 60);
      setRun(recorded);
      setRunSeq((n) => n + 1);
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
    setRunSeq((n) => n + 1);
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
      <span className={`font-mono text-[11px] ${recording.placeholder ? "text-[#ffabb2]" : "text-[#a6caff]"}`}>
        replay · recorded {when(recording.generated_at)}
        {recording.placeholder ? " · PLACEHOLDER" : ""}
      </span>
    ) : (
      <span className="font-mono text-xs text-[#85e3b3]">● live</span>
    );

  return (
    <div className="concourse pt-4 pb-12 sm:pt-5">
      <div className="mb-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-[-0.04em] sm:text-4xl">Live demo</h1>
          <p className="mt-1.5 text-[15px] leading-relaxed text-muted">
            An <span className="text-ink">[ILLUSTRATIVE]</span> support bot that hardcodes{" "}
            <span className="font-mono text-sm font-bold text-ink">gpt-4.1</span>. Edit the code, then run the commands.
          </p>
        </div>
        <div className="flex items-center justify-between gap-3 lg:gap-5">
          <span role="status" className="max-w-sm text-xs leading-relaxed text-muted sm:text-[13px] lg:max-w-[17rem] lg:text-right">
            {healthText}
          </span>
          <div role="radiogroup" aria-label="Mode" className="flex shrink-0 rounded-lg border border-line bg-white p-1 text-sm font-semibold">
            {(["live", "replay"] as const).map((m) => (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={mode === m}
                disabled={busy || (m === "live" && health.status !== "ok")}
                onClick={() => {
                  if (m !== mode) resetPhone();
                  setMode(m);
                }}
                className={`relative rounded-md px-4 py-2 capitalize focus-visible:z-10 disabled:opacity-60 ${
                  mode === m ? "bg-ink text-white" : "text-muted hover:bg-bg hover:text-ink"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_300px] lg:gap-6 xl:gap-10">
        <div className="min-w-0 space-y-4">
          {/* IDE */}
          <div className="overflow-hidden rounded-xl border border-line bg-surface shadow-sm">
            <div className="flex min-h-11 items-center justify-between gap-2 border-b border-line bg-surface-2 pr-3">
              <span className="-mb-px flex min-w-0 items-center gap-2 self-stretch border-t-[3px] border-r border-t-blue border-r-line bg-white px-4 font-mono text-xs font-bold">
                <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor"
                  strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className="shrink-0 text-blue">
                  <path d="m5.5 5-4 5 4 5M14.5 5l4 5-4 5M12 2 8 18" />
                </svg>
                <span className="truncate">{active}</span>
              </span>
              <button
                type="button"
                className="flex min-h-9 shrink-0 items-center gap-1.5 px-1 text-xs font-semibold text-muted hover:text-blue focus-visible:-outline-offset-2"
                onClick={() => {
                  setFiles(INITIAL_FILES);
                  setHits([]);
                  setAlerts([]);
                  resetPhone();
                }}
              >
                <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor"
                  strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M2 6a6 6 0 1 1 0 4m0-8v4h4" />
                </svg>
                reset files
              </button>
            </div>
            <div className="grid grid-rows-[auto_10.25rem] sm:h-[clamp(13.75rem,25vh,20rem)] sm:grid-cols-[178px_minmax(0,1fr)] sm:grid-rows-1">
              <div className="min-h-0 border-b border-line bg-surface-2 sm:border-r sm:border-b-0">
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
            <div ref={termRef} role="log" aria-label="Terminal output" tabIndex={0}
              className="scrollbar-thin min-h-16 max-h-72 overflow-auto px-4 py-3 leading-5 focus-visible:-outline-offset-4 focus-visible:outline-white sm:h-[clamp(7rem,50vh-15rem,14rem)]" aria-live="polite">
              <TerminalLines lines={lines} />
              <span aria-hidden="true" className={`caret text-[#85e3b3] ${busy ? "invisible" : ""}`}>▍</span>
            </div>
            <div className="grid gap-2 border-t border-white/15 bg-[#23282f] p-3 sm:flex sm:flex-wrap sm:max-xl:gap-1.5 sm:max-xl:p-2">
              <button type="button" disabled={busy} onClick={() => void exec(scan)} className={CMD_BUTTON}>
                <span className="text-[#85e3b3]" aria-hidden="true">❯</span> shiftlock scan .
              </button>
              <button type="button" disabled={busy} onClick={() => void exec(watch)} className={CMD_BUTTON}>
                <span className="text-[#85e3b3]" aria-hidden="true">❯</span> shiftlock watch --days {DAYS}
              </button>
              <button type="button" disabled={busy} onClick={() => void exec(runCheck)} className={CMD_BUTTON}>
                <span className="text-[#85e3b3]" aria-hidden="true">❯</span> shiftlock watch --run
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  setLines([]);
                  setAlerts([]);
                  resetPhone();
                }}
                className="ml-auto min-h-8 rounded-md px-3 text-xs text-[#c1cfde] hover:bg-white/10 hover:text-white disabled:opacity-60 sm:max-xl:px-1"
              >
                clear
              </button>
            </div>
          </TerminalFrame>
          {mode === "live" && (
            <p className="text-[13px] leading-relaxed text-muted">
              <strong className="text-ink">Live mode:</strong> scan and watch run shiftlock on the code in the editor. The run makes real API calls on a fixed
              pair (gpt-4.1 → gpt-6-luna) and a fixed test suite, with a cost cap and a short cache.
            </p>
          )}
        </div>

        {/* Device */}
        <aside aria-label="Dot notification concept">
          <Phone time="09:00">
            <div className="px-1 pt-6 text-center">
              <p className="text-[54px] leading-none font-medium tracking-tight tabular-nums text-ink">09:00</p>
              <p className="mt-2 text-sm font-medium text-ink">Monday</p>
            </div>
            <div className="mt-8">
              {run ? (
                <div key={runSeq} className="notif-in">
                  <DotMessage run={run} alert={runAlert} />
                </div>
              ) : (
                <p className="mx-4 rounded-2xl border border-white bg-white/80 px-4 py-5 text-center text-[13px] leading-relaxed text-ink shadow-sm">
                  Dot checks demo-repo every morning. No new messages.
                </p>
              )}
            </div>
            {runSource && <p className="absolute inset-x-0 bottom-6 mx-auto max-w-[21ch] text-center font-mono text-[11px] font-bold text-ink">{runSource}</p>}
          </Phone>
          <ConceptLabel hasRun={!!run} placeholder={recording.placeholder && runSource.startsWith("replay")} />
        </aside>
      </div>
    </div>
  );
}
