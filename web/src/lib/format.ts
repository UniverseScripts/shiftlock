import type { Alert, Hit, RoleStats, RunSummary } from "./contract";

export type LineKind = "cmd" | "out" | "ok" | "warn" | "err" | "muted" | "info";
export interface TermLine {
  kind: LineKind;
  text: string;
}

export const hitLine = (h: Hit) => `${h.path}:${h.line}  ${h.model}  (${h.provider})`;

export const alertLine = (a: Alert) =>
  `${a.model}  shuts down ${a.shutdown_date} (${a.days_left} days)  → ${a.replacement ?? "no replacement listed"}  [${a.source}]`;

export function scanLines(filesScanned: number, hits: Hit[]): TermLine[] {
  if (hits.length === 0) return [{ kind: "muted", text: `No model IDs found in ${filesScanned} file(s).` }];
  return [
    ...hits.map((h): TermLine => ({ kind: "out", text: hitLine(h) })),
    { kind: "muted", text: `${hits.length} model reference(s) in ${filesScanned} file(s).` },
  ];
}

export function watchLines(alerts: Alert[], days: number): TermLine[] {
  if (alerts.length === 0) return [{ kind: "ok", text: `Nothing retires in the next ${days} days.` }];
  return [
    ...alerts.map((a): TermLine => ({ kind: "warn", text: alertLine(a) })),
    { kind: "muted", text: `${alerts.length} model(s) retire within ${days} days.` },
  ];
}

export function verdictKind(decision: string): LineKind {
  if (decision === "go") return "ok";
  if (decision === "no-go") return "err";
  return "warn";
}

export function statsLine(label: string, s: RoleStats): string {
  return `${label.padEnd(9)} ${s.model.padEnd(12)} ${s.calls} calls · ${s.errors} errors · ${s.rejected} rejected · p50 ${ms(s.latency_ms_p50)} · ${usd(s.cost_usd)}`;
}

export function runLines(run: RunSummary): TermLine[] {
  const lines: TermLine[] = [
    { kind: "muted", text: `${run.baseline.model} → ${run.candidate.model} · ${run.cases} case(s)` },
    { kind: "out", text: statsLine("baseline", run.telemetry.by_role.baseline) },
    { kind: "out", text: statsLine("candidate", run.telemetry.by_role.candidate) },
    { kind: verdictKind(run.verdict.decision), text: `Verdict: ${run.verdict.decision.toUpperCase()}` },
    ...run.verdict.reasons.map((r): TermLine => ({ kind: "out", text: `  - ${r}` })),
  ];
  if (run.cost_cap_reached) lines.push({ kind: "warn", text: "  - stopped early: cost cap reached" });
  lines.push({ kind: "muted", text: `Report: ${run.report}` });
  return lines;
}

export function ms(v: number | null | undefined): string {
  if (v === null || v === undefined) return "n/a";
  return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`;
}

export function usd(v: number | null | undefined): string {
  if (v === null || v === undefined) return "n/a";
  return v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(3)}`;
}

export function pct(v: number | null | undefined, signed = false): string {
  if (v === null || v === undefined) return "n/a";
  const s = `${Math.round(v * 100)}%`;
  return signed && v > 0 ? `+${s}` : s;
}

export function tokens(v: number | null | undefined): string {
  if (v === null || v === undefined) return "n/a";
  return v.toLocaleString("en-US");
}

/** "2026-12-21T07:40:12+00:00" → "2026-12-21 07:40 UTC"; anything else is returned as-is. */
export function when(iso: string): string {
  const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/.exec(iso);
  return m ? `${m[1]} ${m[2]} UTC` : iso;
}
