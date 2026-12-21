import type { Fact } from "@/data/facts";

export function Sources({ fact }: { fact: Fact }) {
  return (
    <span className="text-xs text-muted">
      {fact.id} · {fact.label} · checked {fact.checked} ·{" "}
      {fact.sources.map((s, i) => (
        <span key={s.name}>
          {i > 0 && ", "}
          {s.url ? (
            <a href={s.url} className="underline decoration-line underline-offset-2 hover:text-ink" target="_blank" rel="noreferrer">
              {s.name}
            </a>
          ) : (
            s.name
          )}
        </span>
      ))}
    </span>
  );
}

export function FactNote({ fact }: { fact: Fact }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <p className="text-sm text-ink/90">{fact.text}</p>
      <p className="mt-2">
        <Sources fact={fact} />
      </p>
    </div>
  );
}
