import type { Alert, RunSummary } from "@/lib/contract";
import { pct } from "@/lib/format";
import { VerdictBadge } from "./VerdictBadge";

/** The Dot notification: a concept, but every value in it comes from a real (or recorded) run. */
export function DotMessage({ run, alert }: { run: RunSummary; alert?: Alert }) {
  const c = run.telemetry.by_role.candidate;
  return (
    <div className="mx-3 rounded-2xl border border-white/10 bg-white/10 p-3 text-[12.5px] leading-snug text-ink shadow-lg backdrop-blur">
      <div className="flex items-center gap-2 text-[11px] text-ink/70">
        <span className="flex h-5 w-5 items-center justify-center rounded-md bg-ink text-[10px] font-bold text-bg">●</span>
        <span className="font-semibold text-ink">Dot</span>
        <span>· ChatGPT · scheduled check</span>
        <span className="ml-auto">now</span>
      </div>
      <p className="mt-2 font-semibold">
        {alert ? `${alert.model} retires in ${alert.days_left} days.` : `${run.baseline.model} is retiring.`}
      </p>
      <p className="mt-1 flex flex-wrap items-center gap-1.5">
        <span className="font-mono">{run.candidate.model}:</span> <VerdictBadge decision={run.verdict.decision} />
      </p>
      <p className="mt-1 text-ink/80">
        {c.rejected} rejected · {c.errors} errors · cost {pct(run.verdict.cost_change, true)} · {run.cases} cases
      </p>
      {run.verdict.reasons[0] && <p className="mt-1 text-ink/70">{run.verdict.reasons[0]}</p>}
      <p className="mt-2 font-semibold text-blue">Open report ›</p>
    </div>
  );
}

export function ConceptLabel() {
  return (
    <p className="mt-3 text-center font-mono text-[11px] text-amber">
      Concept: not a live integration. The verdict inside is real data.
    </p>
  );
}
