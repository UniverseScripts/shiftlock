import type { LineKind, TermLine } from "@/lib/format";

const KIND: Record<LineKind, string> = {
  cmd: "text-ink",
  out: "text-ink/90",
  ok: "text-green",
  warn: "text-amber",
  err: "text-red",
  muted: "text-muted",
  info: "text-blue",
};

export function TerminalLines({ lines }: { lines: TermLine[] }) {
  return (
    <>
      {lines.map((line, i) => (
        <div key={i} className={`whitespace-pre-wrap break-words ${KIND[line.kind]}`}>
          {line.kind === "cmd" ? (
            <>
              <span className="select-none text-green">❯ </span>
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
    <div className={`overflow-hidden rounded-lg border border-line bg-surface-2 ${className}`}>
      <div className="flex h-8 items-center gap-2 border-b border-line bg-surface px-3">
        <span className="h-2.5 w-2.5 rounded-full bg-red/70" />
        <span className="h-2.5 w-2.5 rounded-full bg-amber/70" />
        <span className="h-2.5 w-2.5 rounded-full bg-green/70" />
        <span className="ml-2 font-mono text-xs text-muted">{title}</span>
        <span className="ml-auto">{right}</span>
      </div>
      <div className="font-mono text-[12.5px] leading-[1.6]">{children}</div>
    </div>
  );
}

export function StaticTerminal({ title, lines }: { title?: string; lines: TermLine[] }) {
  return (
    <TerminalFrame title={title}>
      <div className="scrollbar-thin max-h-[420px] overflow-auto p-4">
        <TerminalLines lines={lines} />
      </div>
    </TerminalFrame>
  );
}
