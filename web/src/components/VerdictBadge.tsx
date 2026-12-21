import type { DecisionValue } from "@/lib/contract";

const STYLES: Record<DecisionValue, string> = {
    go: "bg-green",
    "no-go": "bg-red",
    conditional: "bg-warning",
    inconclusive: "bg-muted",
};

export function VerdictBadge({ decision, size = "md" }: { decision: DecisionValue; size?: "md" | "lg" }) {
    const big = size === "lg" ? "px-4 py-2 text-xl sm:text-2xl" : "px-2 py-1 text-xs";
    return (
        <span className={`inline-block rounded-md font-mono font-bold tracking-wide text-white ${big} ${STYLES[decision]}`}>
            {decision.toUpperCase()}
        </span>
    );
}
