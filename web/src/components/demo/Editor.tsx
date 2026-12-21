"use client";

import { useState } from "react";

/** Plain editable code view: line-number gutter plus amber rows for lines that scan flagged. */
export function Editor({
  value,
  onChange,
  highlight,
  label,
}: {
  value: string;
  onChange: (next: string) => void;
  highlight: Set<number>;
  label: string;
}) {
  const [scroll, setScroll] = useState(0);
  const lines = value.split("\n");
  return (
    <div className="relative flex h-full min-h-0 font-mono text-[12.5px]">
      <div className="w-11 shrink-0 select-none overflow-hidden border-r border-line bg-surface text-right text-muted">
        <div className="py-3 pr-2" style={{ transform: `translateY(${-scroll}px)` }}>
          {lines.map((_, i) => (
            <div key={i} className={`h-5 leading-5 ${highlight.has(i + 1) ? "font-semibold text-amber" : ""}`}>
              {i + 1}
            </div>
          ))}
        </div>
      </div>
      <div className="relative min-w-0 flex-1 overflow-hidden">
        <div aria-hidden className="pointer-events-none absolute inset-x-0 top-0" style={{ transform: `translateY(${-scroll}px)` }}>
          <div className="py-3">
            {lines.map((_, i) => (
              <div key={i} className={`h-5 ${highlight.has(i + 1) ? "border-l-2 border-amber bg-amber/15" : ""}`} />
            ))}
          </div>
        </div>
        <textarea
          aria-label={label}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onScroll={(e) => setScroll(e.currentTarget.scrollTop)}
          spellCheck={false}
          wrap="off"
          className="scrollbar-thin absolute inset-0 h-full w-full resize-none bg-transparent px-3 py-3 leading-5 text-ink caret-amber outline-none"
        />
      </div>
    </div>
  );
}
