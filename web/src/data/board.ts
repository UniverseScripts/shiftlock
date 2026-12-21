// Real, sourced shutdown dates for the landing "departure board".
// Mirrors src/shiftlock/data/retirements.yaml + replacements.yaml (checked 2026-12-21).
// Do not add rows without an official source. Status comes from a real run only (see boardStatus).

import recording from "./recording.json";

export type BoardRow = {
  model: string;
  provider: "OpenAI" | "Anthropic";
  shutdownDate: string; // YYYY-MM-DD
  replacement: string;
  source: string;
  checked: string;
};

const OPENAI = "https://developers.openai.com/api/docs/deprecations";
const ANTHROPIC = "https://platform.claude.com/docs/en/about-claude/model-deprecations";

export const BOARD_AS_OF = "2026-12-21";

export const BOARD: BoardRow[] = [
  { model: "gpt-4.1", provider: "OpenAI", shutdownDate: "2027-01-14", replacement: "gpt-6-luna", source: OPENAI, checked: BOARD_AS_OF },
  { model: "gpt-4.1-mini", provider: "OpenAI", shutdownDate: "2027-01-14", replacement: "gpt-6-luna", source: OPENAI, checked: BOARD_AS_OF },
  { model: "gpt-4o", provider: "OpenAI", shutdownDate: "2027-01-14", replacement: "gpt-6-luna", source: OPENAI, checked: BOARD_AS_OF },
  { model: "gpt-4o-mini", provider: "OpenAI", shutdownDate: "2027-01-14", replacement: "gpt-6-luna", source: OPENAI, checked: BOARD_AS_OF },
  { model: "claude-opus-4-5", provider: "Anthropic", shutdownDate: "2027-01-22", replacement: "claude-opus-5-5", source: ANTHROPIC, checked: BOARD_AS_OF },
];

export type BoardStatus = "go" | "conditional" | "no-go" | "inconclusive" | "not tested";

/** Only a real recorded run sets a status; everything else (and a placeholder recording) is "not tested". */
export function boardStatus(model: string): BoardStatus {
  const data = recording as { placeholder?: boolean; runs?: { baseline: { model: string }; verdict: { decision: string } }[] };
  if (data.placeholder) return "not tested";
  const run = data.runs?.find((r) => r.baseline.model === model);
  return (run?.verdict.decision as BoardStatus | undefined) ?? "not tested";
}

export function daysLeft(shutdownDate: string, today: string = BOARD_AS_OF): number {
  return Math.round((Date.parse(shutdownDate) - Date.parse(today)) / 86_400_000);
}
