# shiftlock visual sources

Checked 2026-12-21. The graphics use the hackathon snapshot for dates, prices and the replay. Survey percentages are the publishers’ reported figures. The dates beside them refer to the published findings cited below.

## [chart-countdown.svg](chart-countdown.svg)

| Chart item | Source | Check date |
| --- | --- | --- |
| Dec 2026 through Apr 2027, with today fixed at 21 Dec 2026 | The requested display window and the [shiftlock board snapshot](../../src/data/board.ts), also shown on the [local departure board](http://localhost:3100/). The window sets the scale and does not imply coverage of all retirements. | 2026-12-21 |
| `gpt-4.1`, `gpt-4.1-mini`, `gpt-4o` and `gpt-4o-mini` shut down on 14 Jan 2027. The listed replacement is `gpt-6-luna`. | [OpenAI API deprecations](https://developers.openai.com/api/docs/deprecations) | 2026-12-21 |
| `claude-opus-4-5-20251101` retires on 22 Jan 2027. The listed replacement is `claude-opus-5-5`. | [Anthropic model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | 2026-12-21 |

The axis gives each calendar day equal width. The yellow circle marks the snapshot date. The yellow diamonds mark the shutdowns. Blue arrows point to the recommended replacements.

## [chart-notice.svg](chart-notice.svg)

| Models | Announcement | Shutdown | Notice | Source | Check date |
| --- | --- | --- | --- | --- | --- |
| OpenAI `gpt-4o` and `gpt-4.1` family | 14 Oct 2026 | 14 Jan 2027 | 92 days | [OpenAI API deprecations](https://developers.openai.com/api/docs/deprecations) | 2026-12-21 |
| Anthropic Claude Opus 4.5 | 23 Nov 2026 | 22 Jan 2027 | 60 days | [Anthropic model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | 2026-12-21 |
| Anthropic Claude Haiku 3.5 | 19 Dec 2025 | 19 Feb 2026 | 62 days | [Anthropic model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | 2026-12-21 |
| Anthropic Claude Haiku 3 | 19 Feb 2026 | 20 Apr 2026 | 60 days | [Anthropic model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | 2026-12-21 |

Each bar spans the elapsed calendar days between the dates above. The dashed line uses **at least 6 months**, the generally available model minimum in [OpenAI’s notice policy](https://developers.openai.com/api/docs/deprecations#model-deprecation-notice-periods), checked 2026-12-21. Its position uses 6 calendar months from 14 Oct 2026. OpenAI allows a faster timeline for safety or compliance. The reference applies only to OpenAI.

## [chart-survey-1.svg](chart-survey-1.svg)

| Citation field | Evidence |
| --- | --- |
| Publisher | Stacklok. Dimensional Research conducted the survey. |
| Survey | [State of AI Architecture 2026](https://stacklok.com/resources/state-of-ai-architecture-2026/) |
| Publication date | 13 Oct 2026, the date on [Stacklok’s publication of the survey findings](https://stacklok.com/blog/the-model-is-easy-to-swap-the-agent-layer-isnt/). |
| Sample | n = 520 technical leaders responsible for AI at enterprises in the US and Canada, surveyed in Sep 2026 according to the [study methodology](https://stacklok.com/resources/state-of-ai-architecture-2026/). |
| Exact published metric | **92% use more than one provider** |
| Scope | The survey asked about model providers in production or pilot. The chart includes the full question. The percentage comes directly from the report’s conclusion. |
| Source URL | [Survey results and questionnaire](https://stacklok.com/resources/state-of-ai-architecture-2026/) · checked 2026-12-21 |

## [hero.svg](hero.svg)

| Chart item | Source | Check date |
| --- | --- | --- |
| The request uses `gpt-4.1`. Its 14 Jan 2027 shutdown and the recommended `gpt-6-luna` replacement appear on the provider schedule. | [OpenAI API deprecations](https://developers.openai.com/api/docs/deprecations) | 2026-12-21 |
| On 21 Dec 2026, `gpt-6-luna` rejected 15 of 20 requests accepted by `gpt-4.1`. The recorded verdict was **NO-GO**. | [shiftlock recording](../../src/data/recording.json) · [recorded walkthrough on the local site](http://localhost:3100/story) · [project evidence notes](../../src/data/facts.ts) | 2026-12-21 |

The support-bot inputs are **[ILLUSTRATIVE]**. The outcome is measured. In the recording, the verdict’s `total_cases` supplies the denominator and the `request_rejected` entries in `regressions` supply the numerator. The local references point to the project copy of the run.

## [chart-price-ladder.svg](chart-price-ladder.svg)

Public list prices, checked Dec 2026. Amounts are in USD per month unless the row specifies annual billing. Each point represents a selected price. Usage charges vary.

| Product | Amount shown | Source | Check date |
| --- | --- | --- | --- |
| LLM Status | $5/yr | [LLM Status pricing](https://llmstatus.ai/) · [plan description](https://llmstatus.ai/docs) | 2026-12-21 |
| Grafana Cloud | $0 or $19/month plus usage | [Grafana Cloud pricing](https://grafana.com/pricing/) | 2026-12-21 |
| Langfuse | $29/month | [Langfuse Core](https://langfuse.com/pricing) | 2026-12-21 |
| Regrada | $29/month | [Regrada Team](https://www.regrada.com/pricing) | 2026-12-21 |
| EvalShift | $49 and $199/month | [EvalShift pricing](https://www.evalshift.dev/pricing) | 2026-12-21 |
| Detect Drift | $19 and $79/month, **proposed, not on sale** | Supplied proposal from [shiftlock pricing notes](../../src/data/facts.ts), also in the [local story](http://localhost:3100/story). The [vendor page](https://www.detectdrift.com/) differs from this proposal. | 2026-12-21 |

The LLM Status point divides the annual amount by the months in a year, retaining the exact fraction. The label preserves the annual billing unit. Hollow circles identify the Detect Drift proposal from the brief. The vendor page did not confirm that pair as current public offers.

## [chart-survey-2.svg](chart-survey-2.svg)

| Citation field | Evidence |
| --- | --- |
| Publisher | Dataiku. The Harris Poll conducted the survey. |
| Survey | [7 Career-Making AI Decisions for CIOs in 2026](https://pages.dataiku.com/cio-ai-decisions) |
| Publication date | 16 Apr 2026, the date Dataiku [published the switching finding](https://www.dataiku.com/blog/ai-switching-problem). |
| Sample | n = 600 enterprise CIOs worldwide. See the [survey methodology](https://www.dataiku.com/company/news/7-career-making-ai-decisions-for-cios-in-2026). |
| Published result | **55%** |
| Exact metric wording | CIOs say they have already switched LLMs at least once |
| Scope | This is the share reporting a prior switch. It does not measure switches per year. |
| Source URL | [Dataiku’s analysis of model switching](https://www.dataiku.com/blog/ai-switching-problem) · checked 2026-12-21 |

## Research note

[Datadog’s AI engineering report announcement](https://investors.datadoghq.com/news-releases/news-release-details/ai-hitting-operational-limits-companies-rush-scale-datadog/) describes anonymized usage data and gives no exact survey sample size. The survey graphics therefore use Stacklok and Dataiku.
