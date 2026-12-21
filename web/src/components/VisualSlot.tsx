/* eslint-disable @next/next/no-img-element */
import type { VisualSlot as Slot } from "@/data/visuals";

export function VisualSlot({ slot, className = "" }: { slot: Slot; className?: string }) {
    if (slot.available) {
        return (
            <figure className={className}>
                <img src={slot.file} alt={slot.alt} className="w-full rounded-xl border border-line" />
            </figure>
        );
    }
    return (
        <div className={`visual-slot flex min-h-48 flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-[#92a1b6] p-6 text-center ${className}`}>
            <svg width="36" height="36" viewBox="0 0 32 32" fill="none" stroke="currentColor"
                strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true" className="mb-1 text-muted">
                <rect x="3" y="5" width="26" height="22" rx="3" />
                <path d="m3 23 8-8 6 6 5-5 7 7" />
                <circle cx="21" cy="12" r="2.5" />
            </svg>
            <p className="text-[15px] font-semibold text-ink">{slot.title}</p>
            <p className="font-mono text-xs wrap-anywhere text-muted">visual slot · {slot.file}</p>
        </div>
    );
}
