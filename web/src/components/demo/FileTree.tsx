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
    <nav aria-label="Files" className="scrollbar-thin h-full overflow-auto py-2 font-mono text-[12px]">
      <p className="px-3 pb-1 text-[10px] uppercase tracking-wider text-muted">{root}</p>
      {groups(files).map((g) => (
        <div key={g.dir || "."}>
          {g.dir && <p className="px-3 pt-1 text-muted">▾ {g.dir}/</p>}
          {g.files.map((f) => {
            const count = hitCounts.get(f.path) ?? 0;
            const isActive = f.path === active;
            return (
              <button
                key={f.path}
                type="button"
                onClick={() => onSelect(f.path)}
                className={`flex w-full items-center gap-2 py-0.5 pr-2 text-left ${g.dir ? "pl-7" : "pl-3"} ${
                  isActive ? "bg-blue/15 text-ink" : "text-ink/80 hover:bg-white/5"
                }`}
              >
                <span className="truncate">{base(f.path)}</span>
                {count > 0 && (
                  <span className="ml-auto rounded bg-amber/20 px-1 text-[10px] font-semibold text-amber">{count}</span>
                )}
              </button>
            );
          })}
        </div>
      ))}
    </nav>
  );
}
