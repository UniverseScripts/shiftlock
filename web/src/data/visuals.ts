// Image slots for the visuals made outside this repo (GPT). Flip `available` to true once the
// file is in public/visuals/. Every chart must carry its own source caption.
export interface VisualSlot {
  file: string;
  title: string;
  alt: string;
  available: boolean;
}

export const VISUALS = {
  hero: { file: "/visuals/hero.png", title: "Hero illustration", alt: "A countdown to a model shutdown", available: false },
  countdown: { file: "/visuals/chart-countdown.svg", title: "Retirement timeline, Dec 2026 – Apr 2027", alt: "Timeline of upcoming model retirements", available: false },
  notice: { file: "/visuals/chart-notice.svg", title: "Notice given before shutdown, in days", alt: "Bar chart of notice periods", available: false },
  priceLadder: { file: "/visuals/chart-price-ladder.svg", title: "What tools in this space charge", alt: "Dot plot of competitor prices", available: false },
  survey1: { file: "/visuals/chart-survey-1.svg", title: "Published developer survey (1)", alt: "Chart from a published developer survey", available: false },
  survey2: { file: "/visuals/chart-survey-2.svg", title: "Published developer survey (2)", alt: "Chart from a published developer survey", available: false },
} satisfies Record<string, VisualSlot>;
