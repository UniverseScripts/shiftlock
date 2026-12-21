import type { Metadata } from "next";
import Link from "next/link";
import { ConceptLabel, DotMessage } from "@/components/DotMessage";
import { FactNote, SourceDirectory } from "@/components/FactNote";
import { Phone } from "@/components/Phone";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { Arrow, formatDate, SiteHeader } from "@/components/Signage";
import { StatsCards } from "@/components/StatsCards";
import { TelemetryChart } from "@/components/TelemetryChart";
import { StaticTerminal } from "@/components/Terminal";
import { VerdictBadge } from "@/components/VerdictBadge";
import { VisualSlot } from "@/components/VisualSlot";
import { daysLeft as daysBetween } from "@/data/board";
import { FACTS, PRICES, SHUTDOWN } from "@/data/facts";
import demoRepo from "@/data/demo-repo.json";
import recordingJson from "@/data/recording.json";
import { VISUALS } from "@/data/visuals";
import type { WatchReport } from "@/lib/contract";
import { pct, runLines, scanLines, usd, watchLines, when, type TermLine } from "@/lib/format";
import styles from "./page.module.css";

export const metadata: Metadata = { title: "shiftlock · the story" };

const recording = recordingJson as WatchReport;

function Section({ n, title, children, id }: { n: number; title: string; children: React.ReactNode; id?: string }) {
    return (
        <section id={id} className={styles.section}>
            <h2>
                <span className={styles.index} aria-hidden="true">
                    {Array.from(String(n).padStart(2, "0"), (digit, i) => <span key={i}>{digit}</span>)}
                </span>
                {title}
            </h2>
            {children}
        </section>
    );
}

function RecordedTag() {
    const run = recording.runs[0];
    const date = run?.created_at ?? recording.generated_at;
    return (
        <p className={`font-mono text-xs leading-relaxed wrap-anywhere ${recording.placeholder ? "text-red" : "text-muted"}`}>
            {recording.placeholder ? <strong>PLACEHOLDER · </strong> : ""}
            {run ? "Recorded run" : "Recorded scan"} ·{" "}
            <time className="whitespace-nowrap" dateTime={date}>{when(date)}</time>
            {run && <> · <span className="inline-block">{run.baseline.model} → {run.candidate.model}</span></>}
        </p>
    );
}

function PriceBars() {
    const rows = [
        { label: "input", a: PRICES["gpt-4.1"].input, b: PRICES["gpt-6-luna"].input },
        { label: "output", a: PRICES["gpt-4.1"].output, b: PRICES["gpt-6-luna"].output },
    ];
    const max = Math.max(...rows.map((r) => r.a));
    return (
        <div className="panel space-y-6">
            <p className="font-semibold">USD per million tokens, standard tier</p>
            {rows.map((r) => (
                <div key={r.label} className="space-y-2.5">
                    <p className="text-xs font-bold tracking-wider text-muted uppercase">{r.label}</p>
                    <div className={styles.bar}>
                        <span className="text-blue">gpt-4.1</span>
                        <span><span className="bg-blue" style={{ width: `${(r.a / max) * 100}%` }} /></span>
                        <span>${r.a.toFixed(2)}</span>
                    </div>
                    <div className={styles.bar}>
                        <span className="text-teal">gpt-6-luna</span>
                        <span><span className="bg-teal" style={{ width: `${(r.b / max) * 100}%` }} /></span>
                        <span>${r.b.toFixed(2)}</span>
                    </div>
                </div>
            ))}
            <p className="text-[13px] text-muted">
                {FACTS.N5.id} · <a className="citation" href={FACTS.N5.sources[0].url}>{FACTS.N5.sources[0].name}</a>
            </p>
        </div>
    );
}

export default function StoryPage() {
    const run = recording.runs[0];
    const alert = recording.alerts.find((a) => a.model === SHUTDOWN.model) ?? recording.alerts[0];
    const daysLeft = alert?.days_left;
    const agents = demoRepo.files.find((f) => f.path === "AGENTS.md");

    const scanTerm: TermLine[] = [
        { kind: "cmd", text: `shiftlock scan ${recording.scan.root ?? "."}` },
        ...scanLines(recording.scan.files_scanned, recording.scan.hits),
        { kind: "out", text: "" },
        { kind: "cmd", text: `shiftlock watch ${recording.scan.root ?? "."} --days ${recording.days}` },
        ...watchLines(recording.alerts, recording.days),
    ];
    const runTerm: TermLine[] = run
        ? [
            { kind: "cmd", text: `shiftlock watch ${recording.scan.root ?? "."} --run --model ${run.baseline.model}` },
            ...runLines(run),
        ]
        : [];
    const cand = run?.telemetry.by_role.candidate;

    const notice = daysBetween(SHUTDOWN.date, SHUTDOWN.announced);
    const savings = pct(1 - PRICES["gpt-6-luna"].input / PRICES["gpt-4.1"].input);

    return (
        <>
            <SiteHeader current="story" />
            <main id="main">
                <PlaceholderBanner show={recording.placeholder} />
                <div className="concourse">
                    <section className={styles.hero}>
                        <div>
                            <p className={styles.countdown}>
                                {daysLeft !== undefined ? `${daysLeft} days left (as of ${recording.today})` : "Retirement notice"}
                            </p>
                            <h1>
                                {SHUTDOWN.model} shuts down on{" "}
                                <time dateTime={SHUTDOWN.date}>{formatDate(SHUTDOWN.date, "long")}</time>.
                            </h1>
                            <p className={styles.lead}>
                                OpenAI gave <a className="citation" href={FACTS.N1.sources[0].url}>{notice} days&apos; notice</a> and
                                names <span className="font-mono text-ink">{SHUTDOWN.replacement}</span> as the replacement.
                                It is about <a className="citation" href={FACTS.N5.sources[0].url}>{savings} cheaper on input</a>.
                                Is it safe for <em>your</em> prompts?
                            </p>
                            <div className="mt-7 flex flex-wrap gap-3">
                                <Link href="/demo" className="action">Try the live demo <Arrow /></Link>
                                <a href="#scan" className="action secondary">See how it works</a>
                            </div>
                        </div>
                        <VisualSlot slot={VISUALS.hero} className={styles.illustration} />
                    </section>

                    <Section n={1} title="The date is fixed. The notice was short.">
                        <div className="grid gap-4 lg:grid-cols-3">
                            <FactNote fact={FACTS.N1} />
                            <FactNote fact={FACTS.N2} />
                            <FactNote fact={FACTS.N3} />
                        </div>
                        <div className="mt-5 grid gap-4 md:grid-cols-2">
                            <VisualSlot slot={VISUALS.countdown} />
                            <VisualSlot slot={VISUALS.notice} />
                        </div>
                    </Section>

                    <Section n={2} title="The replacement is cheaper. That doesn't mean it still works.">
                        <div className="grid gap-5 lg:grid-cols-2">
                            <div className="space-y-4">
                                <PriceBars />
                                <FactNote fact={FACTS.N5} />
                            </div>
                            <div className="space-y-4">
                                {run && cand ? (
                                    <div className="panel">
                                        <RecordedTag />
                                        <p className="mt-5 text-5xl font-bold tracking-tight tabular-nums text-red">
                                            {cand.rejected}
                                            <span className="text-2xl text-muted"> / {cand.calls}</span>
                                        </p>
                                        <p className="mt-2 text-sm text-muted">
                                            requests rejected by {run.candidate.model} that {run.baseline.model} accepted
                                        </p>
                                        <dl className="mt-5 grid grid-cols-3 gap-2 border-t border-line pt-4 text-xs sm:text-sm">
                                            <div>
                                                <dt className="text-muted">error rate</dt>
                                                <dd className="mt-1 font-mono font-bold">{pct(run.verdict.error_rate)}</dd>
                                            </div>
                                            <div>
                                                <dt className="text-muted">cost change</dt>
                                                <dd className="mt-1 font-mono font-bold">{pct(run.verdict.cost_change, true)}</dd>
                                            </div>
                                            <div>
                                                <dt className="text-muted">run cost</dt>
                                                <dd className="mt-1 font-mono font-bold">
                                                    {usd(
                                                        (run.telemetry.by_role.baseline.cost_usd ?? 0) +
                                                        (run.telemetry.by_role.candidate.cost_usd ?? 0),
                                                    )}
                                                </dd>
                                            </div>
                                        </dl>
                                    </div>
                                ) : (
                                    <p className="text-muted">No run in this recording.</p>
                                )}
                                <FactNote fact={FACTS.N17} />
                                <FactNote fact={FACTS.N8} />
                                <FactNote fact={FACTS.N7} />
                            </div>
                        </div>
                    </Section>

                    <Section n={3} id="scan" title="shiftlock scan finds every hardcoded model ID.">
                        <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)] lg:gap-12">
                            <div className="space-y-5 leading-relaxed text-muted">
                                <p>
                                    The demo repo is a tiny <span className="text-ink">[ILLUSTRATIVE]</span> support bot.
                                    It hardcodes <code className="text-sm font-bold text-ink">gpt-4.1</code> in Python, TypeScript,
                                    YAML and <code className="text-sm text-ink">.env.example</code>, the way real apps do.
                                </p>
                                <p>
                                    <code className="text-sm font-bold text-ink">scan</code> finds each one with its file and line.{" "}
                                    <code className="text-sm font-bold text-ink">watch</code> checks them against a hand-kept retirement
                                    list, every entry with its source URL and the date we checked it.
                                </p>
                                <RecordedTag />
                            </div>
                            <StaticTerminal title="zsh — demo-repo" lines={scanTerm} />
                        </div>
                    </Section>

                    <Section n={4} title="watch --run replays the suite on both models and gives a verdict.">
                        {run ? (
                            <div className="space-y-5">
                                <div className="flex flex-wrap items-center gap-4">
                                    <VerdictBadge decision={run.verdict.decision} size="lg" />
                                    <div>
                                        <p className="mb-1 font-mono text-sm font-bold wrap-anywhere">
                                            {run.baseline.model} → {run.candidate.model} · {run.cases} cases · {run.verdict.usable_cases} usable
                                        </p>
                                        <RecordedTag />
                                    </div>
                                </div>
                                <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
                                    <StaticTerminal title="zsh — demo-repo" lines={runTerm} />
                                    <StatsCards telemetry={run.telemetry} />
                                </div>
                                <div className="panel">
                                    <p className="mb-4 font-semibold">Latency of every call in the recorded run (telemetry)</p>
                                    <TelemetryChart calls={run.telemetry.calls} />
                                </div>
                                {run.telemetry.failed_checks.length > 0 && (
                                    <div className="panel">
                                        <p className="mb-3 font-semibold">Failed checks</p>
                                        <ul className="divide-y divide-line font-mono text-xs leading-relaxed">
                                            {run.telemetry.failed_checks.map((f) => (
                                                <li key={`${f.case_id}-${f.role}-${f.check}`}
                                                    className={`py-2 ${f.blocking ? "text-red" : "text-warning"}`}>
                                                    {f.case_id} · {f.role} · {f.check}
                                                    {f.blocking ? " · blocking" : ""}{" "}
                                                    {f.detail && <span className="text-muted">— {f.detail}</span>}
                                                </li>
                                            ))}
                                        </ul>
                                    </div>
                                )}
                            </div>
                        ) : (
                            <p className="text-muted">No run in this recording.</p>
                        )}
                    </Section>

                    <Section n={5} title="A Dot runs the check every morning and tells you first.">
                        <div className="grid items-center gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(20rem,0.6fr)]">
                            <div className="min-w-0 space-y-5 leading-relaxed text-muted">
                                <p>
                                    <strong className="text-ink">Live in ChatGPT.</strong> shiftlock is installed in ChatGPT as a plugin
                                    backed by its own MCP server. On 21 Dec 2026 ChatGPT called both of its tools,{" "}
                                    <code className="text-sm font-bold text-ink">check_retiring_models</code> and{" "}
                                    <code className="text-sm font-bold text-ink">run_migration_check</code>, and answered with the
                                    NO-GO verdict, the failures by cause and the files that use gpt-4.1.
                                </p>
                                <p>
                                    <strong className="text-ink">Still a concept:</strong> a Dot that runs{" "}
                                    <code className="text-sm font-bold text-ink">shiftlock watch --run</code> on a schedule every morning,
                                    using the repo&apos;s <code className="text-sm text-ink">AGENTS.md</code>, and sends you the message on
                                    the phone.{" "}
                                    {run && (recording.placeholder
                                        ? "The message on the phone uses placeholder data."
                                        : "The message on the phone uses the recorded run’s real verdict.")}
                                </p>
                                {agents && (
                                    <StaticTerminal title="demo-repo/AGENTS.md"
                                        lines={agents.content.trimEnd().split("\n").map((text) => ({ kind: "out" as const, text }))} />
                                )}
                            </div>
                            <div>
                                <Phone time="09:00">
                                    <div className="px-1 pt-6 text-center">
                                        <p className="text-[54px] leading-none font-medium tracking-tight tabular-nums text-ink">09:00</p>
                                        <p className="mt-2 text-sm font-medium text-ink">Monday</p>
                                    </div>
                                    <div className="mt-8">{run ? <DotMessage run={run} alert={alert} /> : null}</div>
                                </Phone>
                                <ConceptLabel hasRun={!!run} placeholder={recording.placeholder} />
                            </div>
                        </div>
                    </Section>

                    <Section n={6} title="Why now: everyone has to move, and nobody owns this yet.">
                        <div className="grid gap-4 lg:grid-cols-2">
                            <FactNote fact={FACTS.N10} />
                            <FactNote fact={FACTS.N11} />
                            <FactNote fact={FACTS.N12} />
                            <FactNote fact={FACTS.N15} />
                        </div>
                        <div className="mt-5 grid gap-4 lg:grid-cols-3">
                            <VisualSlot slot={VISUALS.priceLadder} />
                            <VisualSlot slot={VISUALS.survey1} />
                            <VisualSlot slot={VISUALS.survey2} />
                        </div>
                        <div className="mt-8">
                            <Link href="/demo" className="action">Run it yourself <Arrow /></Link>
                        </div>
                    </Section>
                    <SourceDirectory />
                </div>
            </main>
        </>
    );
}
