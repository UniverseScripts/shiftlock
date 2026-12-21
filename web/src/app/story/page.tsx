import type { Metadata } from "next";
import Link from "next/link";
import { ConceptLabel, DotMessage } from "@/components/DotMessage";
import { FactNote } from "@/components/FactNote";
import { Phone } from "@/components/Phone";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { Reveal } from "@/components/Reveal";
import { StatsCards } from "@/components/StatsCards";
import { TelemetryChart } from "@/components/TelemetryChart";
import { StaticTerminal } from "@/components/Terminal";
import { VerdictBadge } from "@/components/VerdictBadge";
import { VisualSlot } from "@/components/VisualSlot";
import { FACTS, PRICES, SHUTDOWN } from "@/data/facts";
import demoRepo from "@/data/demo-repo.json";
import recordingJson from "@/data/recording.json";
import { VISUALS } from "@/data/visuals";
import type { WatchReport } from "@/lib/contract";
import { pct, runLines, scanLines, usd, watchLines, when, type TermLine } from "@/lib/format";

export const metadata: Metadata = { title: "shiftlock · the story" };

const recording = recordingJson as WatchReport;

function Section({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="border-t border-line py-20">
      <Reveal>
        <p className="font-mono text-sm text-amber">{String(n).padStart(2, "0")}</p>
        <h2 className="mt-2 max-w-3xl text-3xl font-semibold tracking-tight sm:text-4xl">{title}</h2>
      </Reveal>
      <div className="mt-8">{children}</div>
    </section>
  );
}

function RecordedTag() {
  const run = recording.runs[0];
  const text = run
    ? `Recorded run · ${when(run.created_at)} · ${run.baseline.model} → ${run.candidate.model}`
    : `Recorded scan · ${when(recording.generated_at)}`;
  return (
    <p className={`font-mono text-xs ${recording.placeholder ? "text-red" : "text-muted"}`}>
      {recording.placeholder ? "PLACEHOLDER · " : ""}
      {text}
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
    <div className="space-y-4 rounded-lg border border-line bg-surface p-5">
      <p className="text-sm text-muted">USD per million tokens, standard tier</p>
      {rows.map((r) => (
        <div key={r.label}>
          <p className="mb-1 text-xs uppercase tracking-wider text-muted">{r.label}</p>
          <div className="flex items-center gap-3">
            <span className="w-24 font-mono text-xs text-blue">gpt-4.1</span>
            <span className="h-3 rounded-sm bg-blue" style={{ width: `${(r.a / max) * 70}%` }} />
            <span className="font-mono text-xs">${r.a.toFixed(2)}</span>
          </div>
          <div className="mt-1 flex items-center gap-3">
            <span className="w-24 font-mono text-xs text-amber">gpt-6-luna</span>
            <span className="h-3 min-w-[3px] rounded-sm bg-amber" style={{ width: `${(r.b / max) * 70}%` }} />
            <span className="font-mono text-xs">${r.b.toFixed(2)}</span>
          </div>
        </div>
      ))}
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

  return (
    <main>
      <PlaceholderBanner show={recording.placeholder} />
      <div className="mx-auto max-w-6xl px-5">
        {/* Hero */}
        <section className="grid items-center gap-10 py-20 lg:grid-cols-[1.2fr_1fr]">
          <Reveal>
            <p className="font-mono text-sm text-amber">
              {daysLeft !== undefined ? `${daysLeft} days left (as of ${recording.today})` : "Retirement notice"}
            </p>
            <h1 className="mt-4 text-4xl font-semibold tracking-tight sm:text-6xl">
              <span className="font-mono text-amber">gpt-4.1</span> shuts down on 14&nbsp;January&nbsp;2027.
            </h1>
            <p className="mt-6 max-w-xl text-lg text-muted">
              OpenAI gave 92 days&apos; notice and names <span className="font-mono text-ink">gpt-6-luna</span> as the
              replacement. It is about 95% cheaper on input. Is it safe for <em>your</em> prompts?
            </p>
            <div className="mt-8 flex gap-3">
              <Link href="/demo" className="rounded-md bg-amber px-4 py-2 text-sm font-semibold text-bg hover:opacity-90">
                Try the live demo
              </Link>
              <a href="#scan" className="rounded-md border border-line px-4 py-2 text-sm hover:border-ink">
                See how it works
              </a>
            </div>
          </Reveal>
          <VisualSlot slot={VISUALS.hero} />
        </section>

        <Section n={1} title="The date is fixed. The notice was short.">
          <div className="grid gap-4 lg:grid-cols-3">
            <FactNote fact={FACTS.N1} />
            <FactNote fact={FACTS.N2} />
            <FactNote fact={FACTS.N3} />
          </div>
          <div className="mt-6 grid gap-4 lg:grid-cols-2">
            <VisualSlot slot={VISUALS.countdown} />
            <VisualSlot slot={VISUALS.notice} />
          </div>
        </Section>

        <Section n={2} title="The replacement is cheaper. That doesn't mean it still works.">
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="space-y-4">
              <PriceBars />
              <FactNote fact={FACTS.N5} />
            </div>
            <div className="space-y-4">
              {run && cand ? (
                <div className="rounded-lg border border-line bg-surface p-5">
                  <RecordedTag />
                  <p className="mt-4 text-5xl font-semibold tabular-nums text-red">
                    {cand.rejected}
                    <span className="text-2xl text-muted"> / {cand.calls}</span>
                  </p>
                  <p className="mt-1 text-sm text-muted">
                    requests rejected by {run.candidate.model} that {run.baseline.model} accepted
                  </p>
                  <div className="mt-4 grid grid-cols-3 gap-3 text-sm">
                    <div>
                      <p className="text-muted">error rate</p>
                      <p className="font-mono">{pct(run.verdict.error_rate)}</p>
                    </div>
                    <div>
                      <p className="text-muted">cost change</p>
                      <p className="font-mono">{pct(run.verdict.cost_change, true)}</p>
                    </div>
                    <div>
                      <p className="text-muted">run cost</p>
                      <p className="font-mono">
                        {usd(
                          (run.telemetry.by_role.baseline.cost_usd ?? 0) + (run.telemetry.by_role.candidate.cost_usd ?? 0),
                        )}
                      </p>
                    </div>
                  </div>
                </div>
              ) : (
                <p className="text-muted">No run in this recording.</p>
              )}
              <FactNote fact={FACTS.N8} />
              <FactNote fact={FACTS.N7} />
            </div>
          </div>
        </Section>

        <div id="scan" />
        <Section n={3} title="shiftlock scan finds every hardcoded model ID.">
          <div className="grid gap-6 lg:grid-cols-[1fr_1.4fr]">
            <div className="space-y-3 text-muted">
              <p>
                The demo repo is a tiny <span className="text-ink">[ILLUSTRATIVE]</span> support bot. It hardcodes{" "}
                <span className="font-mono text-amber">gpt-4.1</span> in Python, TypeScript, YAML and{" "}
                <span className="font-mono">.env.example</span>, the way real apps do.
              </p>
              <p>
                <span className="font-mono text-ink">scan</span> finds each one with its file and line.{" "}
                <span className="font-mono text-ink">watch</span> checks them against a hand-kept retirement list, every
                entry with its source URL and the date we checked it.
              </p>
              <RecordedTag />
            </div>
            <StaticTerminal title="zsh — demo-repo" lines={scanTerm} />
          </div>
        </Section>

        <Section n={4} title="watch --run replays the suite on both models and gives a verdict.">
          {run ? (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center gap-4">
                <VerdictBadge decision={run.verdict.decision} size="lg" />
                <div>
                  <p className="font-mono text-sm">
                    {run.baseline.model} → {run.candidate.model} · {run.cases} cases · {run.verdict.usable_cases} usable
                  </p>
                  <RecordedTag />
                </div>
              </div>
              <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
                <StaticTerminal title="zsh — demo-repo" lines={runTerm} />
                <StatsCards telemetry={run.telemetry} />
              </div>
              <div className="rounded-lg border border-line bg-surface p-5">
                <p className="mb-3 text-sm text-muted">Latency of every call in the recorded run (telemetry)</p>
                <TelemetryChart calls={run.telemetry.calls} />
              </div>
              {run.telemetry.failed_checks.length > 0 && (
                <div className="rounded-lg border border-line bg-surface p-5">
                  <p className="mb-2 text-sm text-muted">Failed checks</p>
                  <ul className="space-y-1 font-mono text-xs">
                    {run.telemetry.failed_checks.map((f) => (
                      <li key={`${f.case_id}-${f.role}-${f.check}`} className={f.blocking ? "text-red" : "text-amber"}>
                        {f.case_id} · {f.role} · {f.check}
                        {f.blocking ? " · blocking" : ""} {f.detail && <span className="text-muted">— {f.detail}</span>}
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
          <div className="grid items-center gap-10 lg:grid-cols-[1fr_auto]">
            <div className="space-y-4 text-muted">
              <p>
                <span className="text-amber">Concept.</span> A ChatGPT assistant (a &ldquo;Dot&rdquo;) runs{" "}
                <span className="font-mono text-ink">shiftlock watch --run</span> through Codex on a schedule, using the
                repo&apos;s <span className="font-mono">AGENTS.md</span>. When a model you use is retiring, it runs your
                suite on the replacement and messages you the verdict.
              </p>
              <p>This is a mock-up: no Dot integration is live. The message on the phone uses the recorded run&apos;s real verdict.</p>
              {agents && <StaticTerminal title="demo-repo/AGENTS.md" lines={agents.content.trimEnd().split("\n").map((text) => ({ kind: "out" as const, text }))} />}
            </div>
            <div>
              <Phone time="09:00">
                <div className="px-1 pt-6 text-center">
                  <p className="text-5xl font-light tabular-nums text-ink">09:00</p>
                  <p className="mt-1 text-xs text-ink/60">Monday</p>
                </div>
                <div className="mt-8">{run ? <DotMessage run={run} alert={alert} /> : null}</div>
              </Phone>
              <ConceptLabel />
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
          <div className="mt-6 grid gap-4 lg:grid-cols-3">
            <VisualSlot slot={VISUALS.priceLadder} />
            <VisualSlot slot={VISUALS.survey1} />
            <VisualSlot slot={VISUALS.survey2} />
          </div>
          <div className="mt-10">
            <Link href="/demo" className="rounded-md bg-amber px-4 py-2 text-sm font-semibold text-bg hover:opacity-90">
              Run it yourself →
            </Link>
          </div>
        </Section>
      </div>
    </main>
  );
}
