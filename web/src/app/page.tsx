import Link from "next/link";

export default function Home() {
  return (
    <main className="mx-auto max-w-6xl px-5 py-20">
      <p className="font-mono text-sm text-amber">gpt-4.1 shuts down on 14 January 2027</p>
      <h1 className="mt-4 max-w-3xl text-4xl font-semibold tracking-tight sm:text-5xl">
        Check your own prompts on the replacement model before the old one shuts down.
      </h1>
      <p className="mt-5 max-w-2xl text-lg text-muted">
        shiftlock finds the model IDs in your code, flags the ones being retired, and replays your own requests on
        the replacement. You get a go / no-go verdict with the run&apos;s telemetry.
      </p>
      <div className="mt-12 grid gap-5 sm:grid-cols-2">
        <Link
          href="/story"
          className="group rounded-xl border border-line bg-surface p-6 transition hover:border-blue"
        >
          <p className="font-mono text-xs text-muted">/story</p>
          <h2 className="mt-2 text-xl font-semibold">The story, from a recorded run</h2>
          <p className="mt-2 text-sm text-muted">
            Deterministic: every number comes from one recorded shiftlock run or a cited source.
          </p>
          <p className="mt-4 text-sm text-blue group-hover:underline">Read the story →</p>
        </Link>
        <Link href="/demo" className="group rounded-xl border border-line bg-surface p-6 transition hover:border-amber">
          <p className="font-mono text-xs text-muted">/demo</p>
          <h2 className="mt-2 text-xl font-semibold">The live demo</h2>
          <p className="mt-2 text-sm text-muted">
            An IDE with a small app that hardcodes gpt-4.1. Run scan, watch and the live check from the terminal.
          </p>
          <p className="mt-4 text-sm text-amber group-hover:underline">Open the demo →</p>
        </Link>
      </div>
    </main>
  );
}
