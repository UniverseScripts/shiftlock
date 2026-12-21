/* eslint-disable @next/next/no-img-element */
import type { VisualSlot as Slot } from "@/data/visuals";

export function VisualSlot({ slot, className = "" }: { slot: Slot; className?: string }) {
  if (slot.available) {
    return (
      <figure className={className}>
        <img src={slot.file} alt={slot.alt} className="w-full rounded-lg border border-line" />
      </figure>
    );
  }
  return (
    <div
      className={`flex min-h-40 flex-col items-center justify-center rounded-lg border border-dashed border-line bg-surface/50 p-6 text-center ${className}`}
    >
      <p className="font-mono text-xs text-muted">visual slot · {slot.file}</p>
      <p className="mt-1 text-sm text-muted">{slot.title}</p>
    </div>
  );
}
