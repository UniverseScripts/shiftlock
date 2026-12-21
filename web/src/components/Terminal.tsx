import type { LineKind, TermLine } from "@/lib/format";

const KIND: Record<LineKind, string> = {
    cmd: "font-bold text-white",
    out: "text-flap",
    ok: "text-[#85e3b3]",
    warn: "text-[#ffbb90]",
    err: "text-[#ff929b]",
    muted: "text-[#b9c4d1]",
    info: "text-[#a6caff]",
};

export function TerminalLines({ lines }: { lines: TermLine[] }) {
    return (
        <>
            {lines.map((line, i) => (
                <div key={i} className={`whitespace-pre-wrap wrap-anywhere ${KIND[line.kind]}`}>
                    {line.kind === "cmd" ? (
                        <>
                            <span className="select-none text-[#85e3b3]">❯ </span>
                            {line.text}
                        </>
                    ) : (
                        line.text || " "
                    )}
                </div>
            ))}
        </>
    );
}

export function TerminalFrame({
    title = "terminal",
    right,
    children,
    className = "",
}: {
    title?: string;
    right?: React.ReactNode;
    children: React.ReactNode;
    className?: string;
}) {
    return (
        <div className={`min-w-0 overflow-hidden rounded-xl border border-[#111720] bg-board text-flap shadow-sm ${className}`}>
            <div className="flex min-h-10 flex-wrap items-center gap-x-3 gap-y-1 border-b border-white/10 bg-[#2d333b] px-4 py-2">
                <svg width="18" height="18" viewBox="0 0 20 20" fill="none"
                    stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="m3 5 5 5-5 5m8 0h6" />
                </svg>
                <span className="font-mono text-xs">{title}</span>
                {right && <span className="ml-auto">{right}</span>}
            </div>
            <div className="font-mono text-xs leading-[1.65] sm:text-[13px]">{children}</div>
        </div>
    );
}

export function StaticTerminal({ title, lines }: { title?: string; lines: TermLine[] }) {
    return (
        <TerminalFrame title={title}>
            <div className="scrollbar-thin max-h-[28rem] overflow-auto p-4 focus-visible:-outline-offset-4 focus-visible:outline-white sm:p-5"
                tabIndex={0} role="region" aria-label={title ?? "Terminal output"}>
                <TerminalLines lines={lines} />
            </div>
        </TerminalFrame>
    );
}
