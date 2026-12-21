// Image slots for the visuals made outside this repo (GPT). Flip `available` to true once the
// file is in public/visuals/. Every chart must carry its own source caption.
export interface VisualSlot {
  file: string;
  title: string;
  alt: string;
  available: boolean;
}

export const VISUALS = {
  hero: { file: "/visuals/hero.svg", title: "gpt-4.1 on the departure board", alt: "A request using gpt-4.1, a departure-board row reading gpt-4.1, 14 Jan 2027, NO-GO, and the verdict: 15 of 20 requests rejected by gpt-6-luna", available: true },
  countdown: { file: "/visuals/chart-countdown.svg", title: "Retirement timeline, Dec 2026 – Apr 2027", alt: "Timeline: gpt-4.1, gpt-4.1-mini, gpt-4o and gpt-4o-mini shut down 14 Jan 2027 (replacement gpt-6-luna); claude-opus-4-5-20251101 shuts down 22 Jan 2027 (replacement claude-opus-5-5)", available: true },
  notice: { file: "/visuals/chart-notice.svg", title: "Notice given before shutdown, in days", alt: "Bar chart: OpenAI gpt-4o and gpt-4.1 family 92 days, against a stated policy of at least 6 months; Anthropic Claude Opus 4.5 60 days, Haiku 3.5 62 days, Haiku 3 60 days", available: true },
  priceLadder: { file: "/visuals/chart-price-ladder.svg", title: "What tools in this space charge", alt: "Public list prices: LLM Status $5 a year; Grafana Cloud $0 or $19 plus usage; Langfuse $29; Regrada $29; EvalShift $49 and $199; Detect Drift $19 and $79, proposed and not on sale", available: true },
  survey1: { file: "/visuals/chart-survey-1.svg", title: "Most AI teams already use more than one provider", alt: "92% of 520 surveyed AI leaders in the US and Canada use more than one model provider in production or pilot (Stacklok, State of AI Architecture 2026)", available: true },
  survey2: { file: "/visuals/chart-survey-2.svg", title: "Most CIOs have already switched models", alt: "55% of 600 surveyed enterprise CIOs say they have already switched LLMs at least once (Dataiku and The Harris Poll, April 2026)", available: true },
} satisfies Record<string, VisualSlot>;
