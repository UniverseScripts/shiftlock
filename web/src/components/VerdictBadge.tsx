import type { DecisionValue } from "@/lib/contract";

const STYLES: Record<DecisionValue, string> = {
  go: "border-green/50 bg-green/15 text-green",
  "no-go": "border-red/50 bg-red/15 text-red",
  conditional: "border-amber/50 bg-amber/15 text-amber",
  inconclusive: "border-amber/50 bg-amber/15 text-amber",
};

export function VerdictBadge({ decision, size = "md" }: { decision: DecisionValue; size?: "md" | "lg" }) {
  const big = size === "lg" ? "px-4 py-1.5 text-2xl" : "px-2.5 py-0.5 text-sm";
  return (
    <span className={`inline-block rounded-md border font-mono font-bold tracking-wide ${big} ${STYLES[decision]}`}>
      {decision.toUpperCase()}
    </span>
  );
}
