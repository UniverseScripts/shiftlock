"use client";

import { useState } from "react";

/** Editable code with a line-number gutter and highlighted scan matches. */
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
    <div className="relative flex h-full min-h-0 min-w-0 font-mono text-xs sm:text-[13px]">
      <div aria-hidden="true" className="w-9 shrink-0 overflow-hidden border-r border-line bg-[#fafbfd] text-right text-muted select-none sm:w-11">
        <div className="py-3 pr-2" style={{ transform: `translateY(${-scroll}px)` }}>
          {lines.map((_, i) => (
            <div key={i} className={`h-5 leading-5 ${highlight.has(i + 1) ? "font-bold text-blue" : ""}`}>
              {i + 1}
            </div>
          ))}
        </div>
      </div>
      <div className="relative min-w-0 flex-1 overflow-hidden">
        <div aria-hidden className="pointer-events-none absolute inset-x-0 top-0" style={{ transform: `translateY(${-scroll}px)` }}>
          <div className="py-3">
            {lines.map((_, i) => (
              <div key={i} className={`h-5 ${highlight.has(i + 1) ? "border-l-[3px] border-blue bg-[#e2edff]" : ""}`} />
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
          className="scrollbar-thin absolute inset-0 h-full w-full resize-none bg-transparent px-3 py-3 leading-5 text-ink caret-blue focus-visible:-outline-offset-2"
        />
      </div>
    </div>
  );
}
