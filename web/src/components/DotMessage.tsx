import type { Alert, RunSummary } from "@/lib/contract";
import { pct } from "@/lib/format";
import { VerdictBadge } from "./VerdictBadge";

/** The Dot notification is a concept. Its values come from the supplied run. */
export function DotMessage({ run, alert }: { run: RunSummary; alert?: Alert }) {
    const c = run.telemetry.by_role.candidate;
    return (
        <div className="mx-2.5 rounded-2xl border border-white bg-white/90 p-3 text-[13px] leading-snug wrap-anywhere text-ink shadow-sm">
            <div className="flex items-center gap-1.5 text-[11px] text-muted">
                <span className="flex size-5 items-center justify-center rounded-md bg-ink text-[10px] text-white">●</span>
                <span className="font-bold text-ink">Dot</span>
                <span>· ChatGPT · scheduled check</span>
                <span className="ml-auto">now</span>
            </div>
            <p className="mt-3 font-bold">
                {alert ? `${alert.model} retires in ${alert.days_left} days.` : `${run.baseline.model} is retiring.`}
            </p>
            <p className="mt-2 flex flex-wrap items-center gap-1.5">
                <span className="font-mono">{run.candidate.model}:</span> <VerdictBadge decision={run.verdict.decision} />
            </p>
            <p className="mt-2">
                {c.rejected} rejected · {c.errors} errors · cost {pct(run.verdict.cost_change, true)} · {run.cases} cases
            </p>
            {run.verdict.reasons[0] && <p className="mt-1 text-muted">{run.verdict.reasons[0]}</p>}
            <p className="mt-2 font-semibold text-blue">Open report ›</p>
        </div>
    );
}

export function ConceptLabel({ placeholder, hasRun }: { placeholder?: boolean; hasRun: boolean }) {
    return (
        <p className="mx-auto mt-5 max-w-72 text-center text-[13px] leading-relaxed text-muted">
            <strong className="block font-semibold text-ink">Scheduled alert: a concept.</strong>
            <span className="block">shiftlock&apos;s ChatGPT tools are live; this notification is a mock-up.</span>
            {hasRun && (placeholder
                ? <span className="font-mono text-xs font-bold text-red">PLACEHOLDER DATA</span>
                : "The verdict inside is real data.")}
        </p>
    );
}
