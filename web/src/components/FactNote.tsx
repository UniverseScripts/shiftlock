import { FACTS, type Fact } from "@/data/facts";

function CitationLinks({ fact, directory = false }: { fact: Fact; directory?: boolean }) {
    return (
        <>
            {fact.sources.map((source, i) => (
                <span key={source.name}>
                    {i > 0 && " · "}
                    {directory && !source.url ? (
                        <>{source.name} <span className="text-muted">(internal source)</span></>
                    ) : (
                        <a href={source.url ?? `#source-${fact.id}`} className="citation"
                            target={source.url ? "_blank" : undefined} rel={source.url ? "noreferrer" : undefined}>
                            {source.name}
                        </a>
                    )}
                </span>
            ))}
        </>
    );
}

export function FactNote({ fact }: { fact: Fact }) {
    return (
        <div id={`fact-${fact.id}`} className="panel flex flex-col gap-5">
            <p className="leading-relaxed text-pretty">{fact.text}</p>
            <div className="mt-auto border-t border-line pt-3 text-[13px] leading-relaxed">
                <p className="mb-1 text-muted">
                    <span className="font-mono font-bold text-ink">{fact.id}</span> · {fact.label} · checked {fact.checked}
                </p>
                <CitationLinks fact={fact} />
            </div>
        </div>
    );
}

// Only sources used on this page. Internal attributions have no public URL in facts.ts.
const sources = [
    ["Shutdown dates", FACTS.N1, FACTS.N3],
    ["Token prices", FACTS.N5],
    ["Migration guide", FACTS.N7],
    ["Recorded checks", FACTS.N8],
    ["Public pain reports", FACTS.N10],
    ["Tool pricing", FACTS.N11],
    ["Downloads and traction", FACTS.N12],
    ["Acquisitions", FACTS.N15],
] as const;

export function SourceDirectory() {
    return (
        <aside id="sources" aria-labelledby="source-title" className="border-t border-line py-10 sm:py-14">
            <h2 id="source-title" className="text-2xl font-bold tracking-tight">Sources</h2>
            <dl className="mt-5 divide-y divide-line text-sm leading-relaxed">
                {sources.map(([label, ...facts]) => (
                    <div key={label} className="grid gap-1 py-3 sm:grid-cols-[14rem_1fr]">
                        <dt className="font-semibold">{label}</dt>
                        <dd>
                            {facts.map((fact, index) => (
                                <span id={`source-${fact.id}`} key={fact.id}>
                                    {index > 0 && " · "}
                                    <CitationLinks fact={fact} directory />
                                </span>
                            ))}
                        </dd>
                    </div>
                ))}
            </dl>
        </aside>
    );
}
