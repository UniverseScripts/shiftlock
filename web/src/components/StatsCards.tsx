import type { RoleStats, Telemetry } from "@/lib/contract";
import { ms, tokens, usd } from "@/lib/format";

function Row({ k, v, tone }: { k: string; v: string; tone?: string }) {
  return (
    <div className="flex justify-between gap-4 border-b border-line/60 py-1.5 last:border-0">
      <dt className="text-muted">{k}</dt>
      <dd className={`font-mono tabular-nums ${tone ?? ""}`}>{v}</dd>
    </div>
  );
}

function Card({ role, s, accent }: { role: string; s: RoleStats; accent: string }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <p className="text-xs uppercase tracking-wider text-muted">{role}</p>
      <p className={`mt-1 font-mono text-lg font-semibold ${accent}`}>{s.model}</p>
      <dl className="mt-3 text-sm">
        <Row k="calls" v={String(s.calls)} />
        <Row k="complete" v={String(s.complete)} />
        <Row k="errors" v={String(s.errors)} tone={s.errors ? "text-red" : ""} />
        <Row k="rejected (400/422)" v={String(s.rejected)} tone={s.rejected ? "text-red" : ""} />
        <Row k="latency p50 / p95" v={`${ms(s.latency_ms_p50)} / ${ms(s.latency_ms_p95)}`} />
        <Row k="latency mean" v={ms(s.latency_ms_mean)} />
        <Row k="tokens in / out" v={`${tokens(s.input_tokens)} / ${tokens(s.output_tokens)}`} />
        <Row k="cost" v={usd(s.cost_usd)} />
      </dl>
    </div>
  );
}

export function StatsCards({ telemetry }: { telemetry: Telemetry }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <Card role="baseline (retiring)" s={telemetry.by_role.baseline} accent="text-blue" />
      <Card role="candidate (replacement)" s={telemetry.by_role.candidate} accent="text-amber" />
    </div>
  );
}
