"use client";

import type { DemoFile } from "@/lib/contract";

interface Group {
  dir: string;
  files: DemoFile[];
}

function groups(files: DemoFile[]): Group[] {
  const map = new Map<string, DemoFile[]>();
  for (const f of files) {
    const i = f.path.lastIndexOf("/");
    const dir = i === -1 ? "" : f.path.slice(0, i);
    map.set(dir, [...(map.get(dir) ?? []), f]);
  }
  return [...map.entries()]
    .sort(([a], [b]) => (a === "" ? 1 : b === "" ? -1 : a.localeCompare(b)))
    .map(([dir, fs]) => ({ dir, files: fs.sort((x, y) => x.path.localeCompare(y.path)) }));
}

const base = (p: string) => p.slice(p.lastIndexOf("/") + 1);

export function FileTree({
  files,
  active,
  onSelect,
  hitCounts,
  root,
}: {
  files: DemoFile[];
  active: string;
  onSelect: (path: string) => void;
  hitCounts: Map<string, number>;
  root: string;
}) {
  return (
    <nav aria-label="Files" className="scrollbar-thin grid h-full grid-cols-2 overflow-auto py-2 font-mono text-[11px] sm:block sm:text-xs">
      <p className="col-span-2 px-3 pb-1 font-sans text-[11px] font-bold tracking-wider text-muted uppercase">{root}</p>
      {groups(files).map((g) => (
        <div key={g.dir || "."} className="contents sm:block">
          {g.dir && <p className="hidden items-center gap-1 px-3 py-1 text-muted sm:flex">▾ {g.dir}/</p>}
          {g.files.map((f) => {
            const count = hitCounts.get(f.path) ?? 0;
            const isActive = f.path === active;
            return (
              <button
                key={f.path}
                type="button"
                onClick={() => onSelect(f.path)}
                aria-current={isActive ? "true" : undefined}
                title={f.path}
                className={`flex min-h-8 w-full min-w-0 items-center gap-1.5 border-l-[3px] pr-2 pl-2 text-left focus-visible:-outline-offset-3 sm:min-h-6 ${g.dir ? "sm:pl-6" : "sm:pl-3"} ${
                  isActive ? "border-blue bg-[#dce8fc] font-bold text-blue" : "border-transparent text-ink hover:bg-bg"
                }`}
              >
                <svg width="13" height="14" viewBox="0 0 14 16" fill="none" stroke="currentColor" strokeWidth="1.3"
                  strokeLinejoin="round" aria-hidden="true" className="hidden shrink-0 sm:block">
                  <path d="M2 1h6l4 4v10H2zM8 1v4h4" />
                </svg>
                <span className="truncate sm:hidden">{f.path}</span>
                <span className="hidden truncate sm:inline">{base(f.path)}</span>
                {count > 0 && (
                  <span className="ml-auto rounded bg-blue px-1 text-[11px] font-bold text-white">{count}</span>
                )}
              </button>
            );
          })}
        </div>
      ))}
    </nav>
  );
}
