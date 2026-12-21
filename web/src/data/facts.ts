// Sourced numbers for /story. Copied from planning/research-2026-12/05-handoff-market-research.md
// (ids N1–N16; N9 / OpenRouter is deliberately not used). Do not add numbers without a source.

export type FactLabel = "verified" | "verified + EST." | "reproduced" | "media" | "EST.";

export interface Source {
  name: string;
  url?: string;
}

export interface Fact {
  id: string;
  label: FactLabel;
  text: string;
  checked: string;
  sources: Source[];
}

const OPENAI_DEPRECATIONS: Source = {
  name: "OpenAI deprecations",
  url: "https://developers.openai.com/api/docs/deprecations",
};
const OPENAI_PRICING: Source = { name: "OpenAI pricing", url: "https://developers.openai.com/api/docs/pricing" };
const ANTHROPIC_DEPRECATIONS: Source = {
  name: "Anthropic model deprecations",
  url: "https://platform.claude.com/docs/en/about-claude/model-deprecations",
};
const ANTHROPIC_PRICING: Source = {
  name: "Anthropic pricing",
  url: "https://platform.claude.com/docs/en/about-claude/pricing",
};

export const FACTS = {
  N1: {
    id: "N1",
    label: "verified",
    text: "OpenAI shuts down gpt-4o, gpt-4o-mini, gpt-4.1 and gpt-4.1-mini on 14 Jan 2027. It announced this on 14 Oct 2026: 92 days' notice, against its own stated policy of at least 6 months.",
    checked: "2026-12-21",
    sources: [OPENAI_DEPRECATIONS],
  },
  N2: {
    id: "N2",
    label: "verified",
    text: "The listed replacement for all four is gpt-6-luna.",
    checked: "2026-12-21",
    sources: [OPENAI_DEPRECATIONS],
  },
  N3: {
    id: "N3",
    label: "verified",
    text: "Anthropic retires claude-opus-4-5-20251101 on 22 Jan 2027 (announced 23 Nov 2026, 60 days' notice). Replacement: claude-opus-5-5.",
    checked: "2026-12-21",
    sources: [ANTHROPIC_DEPRECATIONS],
  },
  N4: {
    id: "N4",
    label: "verified",
    text: "Earlier Anthropic notice periods: Haiku 3.5, notified 19 Dec 2025, retired 19 Feb 2026; Haiku 3, notified 19 Feb 2026, retired 20 Apr 2026.",
    checked: "2026-12-17",
    sources: [ANTHROPIC_DEPRECATIONS],
  },
  N5: {
    id: "N5",
    label: "verified + EST.",
    text: "gpt-4.1 costs $2.00 / $8.00 per million input / output tokens; gpt-6-luna costs $0.10 / $0.50 (standard tier, short context up to 272k input tokens). About 95% cheaper on input.",
    checked: "2026-12-21",
    sources: [OPENAI_PRICING],
  },
  N6: {
    id: "N6",
    label: "verified + EST.",
    text: "Claude Opus 4.5 costs $5 / $25 and Opus 5.5 costs $4 / $20 per million tokens: 20% cheaper.",
    checked: "2026-12-21",
    sources: [ANTHROPIC_PRICING],
  },
  N7: {
    id: "N7",
    label: "reproduced",
    text: "Anthropic API version 2026-10-21 (the default in Python SDK 2.x) returns HTTP 400 for temperature, top_p and top_k on every model.",
    checked: "2026-12-17",
    sources: [
      { name: "Anthropic migration guide", url: "https://platform.claude.com/docs/en/api/migration-2026-10-21" },
    ],
  },
  N8: {
    id: "N8",
    label: "reproduced",
    text: "Our own shiftlock run, Claude Haiku 4.5 → Haiku 5.5: the candidate rejected 3 of 4 test requests (HTTP 400, temperature). Verdict: NO-GO.",
    checked: "2026-12-17",
    sources: [{ name: "shiftlock live runs, 2026-10-13 and 2026-12-17" }],
  },
  N17: {
    id: "N17",
    label: "reproduced",
    text: "Our own shiftlock run, gpt-4.1 → gpt-6-luna on 20 [ILLUSTRATIVE] support-bot requests: gpt-6-luna rejected 15 with HTTP 400. 7 set temperature (it accepts only the default, 1). 8 used function tools on /v1/chat/completions (OpenAI's error: use /v1/responses or set reasoning_effort to 'none'). The 5 it answered passed every check. Verdict: NO-GO.",
    checked: "2026-12-21",
    sources: [{ name: "shiftlock live run 20261221-083446-ac44c6" }],
  },
  N10: {
    id: "N10",
    label: "verified",
    text: "We counted 22 distinct public pain reports about the Oct–Dec 2026 model migrations.",
    checked: "2026-12-17",
    sources: [{ name: "shiftlock demand research, Dec 2026 (our count)" }],
  },
  N11: {
    id: "N11",
    label: "verified",
    text: "Price ladder: LLM Status $5/year · Grafana $0 or $19/month + usage · Langfuse and Regrada $29/month · EvalShift $49 and $199/month · Detect Drift $19 / $79 still 'proposed'.",
    checked: "2026-12-17",
    sources: [
      { name: "LLM Status", url: "https://llmstatus.ai/pricing" },
      { name: "Grafana", url: "https://grafana.com/pricing/" },
      { name: "Regrada", url: "https://regrada.com/pricing" },
      { name: "EvalShift", url: "https://www.evalshift.dev/pricing" },
      { name: "Detect Drift", url: "https://www.detectdrift.com" },
    ],
  },
  N12: {
    id: "N12",
    label: "verified",
    text: "Traction is thin: llm-preflight ~4,926 PyPI downloads/month and 3 stars; EvalShift downloads fell from 1,651 (Oct) to 489 (Nov); no launch in the niche got more than 5 HN points.",
    checked: "2026-12-17",
    sources: [
      { name: "pypistats", url: "https://pypistats.org/api/" },
      { name: "llm-preflight", url: "https://github.com/feronovak/llm-preflight" },
      { name: "EvalShift on PyPI", url: "https://pypi.org/pypi/evalshift/json" },
      { name: "HN Algolia", url: "https://hn.algolia.com/api" },
    ],
  },
  N15: {
    id: "N15",
    label: "verified",
    text: "Big observability vendors keep buying LLM-testing tools: Cisco → Galileo, LogicMonitor → Openlayer (Dec 2026), ClickHouse → Langfuse (Jan 2026).",
    checked: "2026-12-17",
    sources: [
      { name: "Cisco", url: "https://blogs.cisco.com/news/cisco-announces-the-intent-to-acquire-galileo" },
      { name: "IT Brief", url: "https://itbrief.com.au/story/logicmonitor-acquires-openlayer-in-ai-observability-push" },
      { name: "Langfuse", url: "https://langfuse.com/blog/joining-clickhouse" },
    ],
  },
} satisfies Record<string, Fact>;

export const PRICES = {
  // N5, per million tokens, standard tier, checked 2026-12-21.
  "gpt-4.1": { input: 2.0, output: 8.0 },
  "gpt-6-luna": { input: 0.1, output: 0.5 },
} as const;

export const SHUTDOWN = { model: "gpt-4.1", date: "2027-01-14", announced: "2026-10-14", replacement: "gpt-6-luna" };
