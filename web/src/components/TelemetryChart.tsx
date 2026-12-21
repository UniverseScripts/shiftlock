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
  const H = 248;
  const pad = { t: 14, b: 40 };
  const max = Math.max(1, ...calls.map((c) => c.latency_ms)) * 1.1;
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - v / max);
  const ticks = [0, max / 2, max / 1.1];
  const rejected = data.filter((p) => failed(p.candidate)).length;

  // Percentage widths keep every pair on screen. Text and the time axis stay in pixels.
  const group = 100 / data.length;
  const bar = Math.min(2, group * 0.34);
  const labels = Math.ceil(data.length / 10);

  return (
    <figure className="min-w-0">
      <div className="mx-auto max-w-[62rem] pr-1 pl-16">
        <svg
          width="100%"
          height={H}
          className="overflow-visible font-mono text-[11px] sm:text-xs"
          role="img"
          aria-label={`Latency per test case: ${data.length} cases, ${rejected} candidate call(s) failed.`}
        >
          {ticks.map((t) => (
            <g key={t}>
              <line x1="0" x2="100%" y1={y(t)} y2={y(t)} stroke="var(--color-line)" />
              <text x="-7" y={y(t) + 4} textAnchor="end" fill="var(--color-muted)">{ms(t)}</text>
            </g>
          ))}
          {data.map((p, i) => {
            const center = (i + 0.5) * group;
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
                  <rect x={`${center - bar * 1.1}%`} y={y(b.latency_ms)} width={`${bar}%`}
                    height={y(0) - y(b.latency_ms)} rx={1.5} fill={failed(b) ? "var(--color-red)" : "var(--color-blue)"} />
                )}
                {c && (
                  <rect x={`${center + bar * 0.1}%`} y={y(c.latency_ms)} width={`${bar}%`}
                    height={y(0) - y(c.latency_ms)} rx={1.5} fill={failed(c) ? "var(--color-red)" : "var(--color-teal)"} />
                )}
                {c && failed(c) && (
                  <text x={`${center + bar * 0.6}%`} y={y(c.latency_ms) - 5} textAnchor="middle" fontWeight={700} fill="var(--color-red)">
                    ×
                  </text>
                )}
                <text x={`${center}%`} y={H - pad.b + 16} textAnchor="middle" fill="var(--color-muted)"
                  className={(i + 1) % labels === 0 ? undefined : "hidden sm:block"}>
                  {i + 1}
                </text>
              </g>
            );
          })}
          <text x="0" y={H - 2} fill="var(--color-muted)">test case →</text>
        </svg>
      </div>
      <figcaption className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-[13px] text-muted">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-blue" /> baseline latency
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-teal" /> candidate latency
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-red" /> failed call (× = candidate rejected or errored)
        </span>
      </figcaption>
      <details className="mt-4 border-t border-line pt-4 text-sm">
        <summary className="w-fit font-semibold text-blue hover:underline">Show every call</summary>
        <div className="scrollbar-thin mt-3 max-h-80 overflow-auto" tabIndex={0} role="region" aria-label="Call details">
          <table aria-label="Recorded calls" className="w-full font-mono text-xs leading-loose whitespace-nowrap">
            <thead className="sticky top-0 bg-surface-2 text-left text-muted">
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
            <tbody className="divide-y divide-line">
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
