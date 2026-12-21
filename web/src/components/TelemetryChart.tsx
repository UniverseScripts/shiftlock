import type { Call } from "@/lib/contract";
import { ms } from "@/lib/format";

interface Pair {
  caseId: string;
  baseline?: Call;
  candidate?: Call;
}

function pairs(calls: Call[]): Pair[] {
  const byCase = new Map<string, Pair>();
  for (const c of calls) {
    if (c.sample !== 0) continue;
    const p = byCase.get(c.case_id) ?? { caseId: c.case_id };
    p[c.role] = c;
    byCase.set(c.case_id, p);
  }
  return [...byCase.values()];
}

const failed = (c?: Call) => !!c && c.outcome === "error";

export function TelemetryChart({ calls }: { calls: Call[] }) {
  const data = pairs(calls);
  if (data.length === 0) return <p className="text-sm text-muted">No calls recorded.</p>;
  const W = 760;
  const H = 260;
  const pad = { l: 48, r: 12, t: 16, b: 34 };
  const max = Math.max(1, ...calls.map((c) => c.latency_ms)) * 1.1;
  const gw = (W - pad.l - pad.r) / data.length;
  const bw = Math.max(3, Math.min(14, gw * 0.34));
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - v / max);
  const ticks = [0, max / 2, max / 1.1];
  const rejected = data.filter((p) => failed(p.candidate)).length;

  return (
    <figure>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label={`Latency per test case: ${data.length} cases, ${rejected} candidate call(s) failed.`}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke="#232b36" strokeWidth={1} />
            <text x={pad.l - 6} y={y(t) + 4} textAnchor="end" fontSize={10} fill="#8b98a5" fontFamily="ui-monospace, monospace">
              {ms(t)}
            </text>
          </g>
        ))}
        {data.map((p, i) => {
          const x0 = pad.l + i * gw + gw / 2;
          const b = p.baseline;
          const c = p.candidate;
          return (
            <g key={p.caseId}>
              <title>
                {`${p.caseId}: baseline ${b ? `${ms(b.latency_ms)} ${b.outcome}` : "n/a"}; candidate ${
                  c ? `${ms(c.latency_ms)} ${c.outcome}${c.status_code ? ` (HTTP ${c.status_code})` : ""}` : "n/a"
                }`}
              </title>
              {b && (
                <rect x={x0 - bw - 1} y={y(b.latency_ms)} width={bw} height={y(0) - y(b.latency_ms)} rx={2} fill={failed(b) ? "#f85149" : "#58a6ff"} />
              )}
              {c && (
                <rect x={x0 + 1} y={y(c.latency_ms)} width={bw} height={y(0) - y(c.latency_ms)} rx={2} fill={failed(c) ? "#f85149" : "#f5a524"} />
              )}
              {failed(c) && (
                <text x={x0 + 1 + bw / 2} y={y(c!.latency_ms) - 4} textAnchor="middle" fontSize={11} fontWeight={700} fill="#f85149">
                  ×
                </text>
              )}
              <text x={x0} y={H - pad.b + 14} textAnchor="middle" fontSize={9} fill="#8b98a5" fontFamily="ui-monospace, monospace">
                {i + 1}
              </text>
            </g>
          );
        })}
        <text x={pad.l} y={H - 4} fontSize={10} fill="#8b98a5">
          test case →
        </text>
      </svg>
      <figcaption className="mt-2 flex flex-wrap items-center gap-4 text-xs text-muted">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-blue" /> baseline latency
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-amber" /> candidate latency
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-red" /> failed call (× = candidate rejected or errored)
        </span>
      </figcaption>
      <details className="mt-3 text-xs">
        <summary className="cursor-pointer text-muted hover:text-ink">Show every call</summary>
        <div className="scrollbar-thin mt-2 max-h-72 overflow-auto">
          <table className="w-full font-mono">
            <thead className="text-left text-muted">
              <tr>
                <th className="py-1 pr-3">#</th>
                <th className="pr-3">case</th>
                <th className="pr-3">role</th>
                <th className="pr-3">outcome</th>
                <th className="pr-3">HTTP</th>
                <th className="pr-3">latency</th>
                <th className="pr-3">tokens in/out</th>
                <th>error</th>
              </tr>
            </thead>
            <tbody>
              {data.flatMap((p, i) =>
                [p.baseline, p.candidate].filter(Boolean).map((c) => (
                  <tr key={`${p.caseId}-${c!.role}`} className={failed(c) ? "text-red" : ""}>
                    <td className="py-0.5 pr-3">{i + 1}</td>
                    <td className="pr-3">{p.caseId}</td>
                    <td className="pr-3">{c!.role}</td>
                    <td className="pr-3">{c!.outcome}</td>
                    <td className="pr-3">{c!.status_code ?? "–"}</td>
                    <td className="pr-3">{ms(c!.latency_ms)}</td>
                    <td className="pr-3">
                      {c!.input_tokens ?? "–"}/{c!.output_tokens ?? "–"}
                    </td>
                    <td className="max-w-xs truncate" title={c!.error ?? ""}>
                      {c!.error ?? ""}
                    </td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
