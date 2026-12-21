# Redesign brief: shiftlock hackathon site (for GPT Astra 6.3 / Codex)

Deadline: **16:15 on 2026-12-21** (code freeze 17:00). Work only inside `web/`. Don't commit.

## What this is
**shiftlock** is an open-source CLI. It finds hardcoded AI model IDs in a codebase, flags the
ones the provider is shutting down, and replays the team's own test requests on the
replacement model to give a verdict: GO, CONDITIONAL, NO-GO or INCONCLUSIVE.

- **Demo case:** OpenAI shuts down `gpt-4.1` on **14 Jan 2027**, with `gpt-6-luna` as the
  replacement.
- **Audience:** hackathon judges, in 30 seconds, then developers.
- **The site has 3 pages:**
  - `/`, the landing page: one job, to make the problem obvious and send people to one of the
    two pages below;
  - `/story`, the recorded walkthrough;
  - `/demo`, the live IDE, terminal and phone demo.

The current UI is the generic default: a near-black page, one amber accent and GitHub-dark
panels. **Redesign all three pages into one visual system that comes from the product's own
world.**

## Direction: the departure board
Models leave on a fixed date, with a destination (the replacement) and a status (the
verdict). Use that.

- **Signature element, landing hero:** a split-flap departure board, one row per model, built
  from `src/data/board.ts`:

  ```
  MODEL            OPERATOR    DEPARTS        IN     DESTINATION       STATUS
  gpt-4.1          OpenAI      14 JAN 2027    24d    gpt-6-luna        NO-GO      <- from the real run
  gpt-4.1-mini     OpenAI      14 JAN 2027    24d    gpt-6-luna        NOT TESTED
  gpt-4o           OpenAI      14 JAN 2027    24d    gpt-6-luna        NOT TESTED
  gpt-4o-mini      OpenAI      14 JAN 2027    24d    gpt-6-luna        NOT TESTED
  claude-opus-4-5  Anthropic   22 JAN 2027    32d    claude-opus-5-5   NOT TESTED
  ```

  - **Flap animation:** once on load, with the characters settling left to right. Respect
    `prefers-reduced-motion` with a plain fade, or none.
  - **Status comes only from `boardStatus()`,** which returns "not tested" until a real
    recording exists. Never hardcode NO-GO.
  - **Each row links its source** (`row.source`), as a small "source" link or an info dot.
- **Spend the boldness on the board.** Keep everything around it quiet, precise and
  disciplined.
- **Suggested tokens** (change them if you can do better, but don't fall back to black plus
  one acid accent, cream with a serif and terracotta, or a newspaper layout):
  - **Colours:**
    - concourse #E9EDF1 (page), signage navy #13233F (text and headers);
    - board graphite #1B1E22, flap ink #F3F1EA;
    - departure yellow #FFC20E (on the board only), NO-GO red #E5484D, GO green #23A55A.
  - **Type:**
    - B612 / B612 Mono (OFL, designed for cockpit displays) on the board and for data;
    - a calm, legible grotesk for body text (for example Atkinson Hyperlegible or Public Sans);
    - self-host the fonts with `next/font` (no runtime requests to Google).
  - **Layout:** a light "concourse" page holding one dark board. On `/story`, the board's
    vocabulary carries through (rows, flaps, status chips). On `/demo`, the IDE and terminal
    stay IDE-like but use the same palette and type.

## Landing page (`/`) content
Use this order, and edit the copy if you can make it plainer:

1. **Small header:** `shiftlock` wordmark · "Shutdowns as of 21 Dec 2026" · GitHub link
   (`https://github.com/UniverseScripts/shiftlock`).
2. **Hero:** the board.
3. **Headline**, next to or under the board:
   - "gpt-4.1 shuts down on 14 January. Does your code still work on gpt-6-luna?"
   - Subline: "shiftlock finds the model IDs in your code, checks their shutdown dates, and
     replays your own requests on the replacement before you switch."
4. **Two equal choices,** each saying what happens:
   - **Read the story** → `/story` ("4-minute walkthrough of a recorded run");
   - **Run it live** → `/demo` ("scan, watch and test in the browser, with real API calls").
5. **How it works:** three real commands, each with a one-line result. This is a true
   sequence, so numbering is fine:
   - `shiftlock scan .`: lists every model ID, with file and line;
   - `shiftlock watch --days 60`: flags the ones shutting down soon, with the official source;
   - `shiftlock watch --run`: replays your test cases on the replacement and gives a verdict.
6. **Footer:**
   - "Open-source CLI · built at the Codex hackathon, 21 Dec 2026";
   - "The Dot (ChatGPT assistant) is a concept, not a live integration";
   - a link to the sources.

## Hard rules (don't break these)
- **Don't edit:**
  - `src/lib/contract.ts`;
  - anything in `src/data/` (`recording.json` gets replaced with the real run; `board.ts`,
    `facts.ts`, `visuals.ts` and `demo-repo.json` are data);
  - `scripts/`, `next.config.ts`;
  - the `/api/py/*` fetch logic and handlers in `src/components/demo/DemoApp.tsx`. Restyle
    the markup only.
- **Keep every honesty label:**
  - the red "PLACEHOLDER DATA" banner logic;
  - "Recorded run · <date> · gpt-4.1 → gpt-6-luna" tags;
  - "replay · recorded <date>";
  - "Concept: not a live integration" on the Dot;
  - a source link on every market number.
- **Don't add:**
  - invented numbers, testimonials, user counts or logos (no OpenAI, ChatGPT or Anthropic
    logos; model names as plain text are fine);
  - analytics, or runtime requests to any third party.
- **Dependencies:** exact versions only, at least 7 days old. Prefer none beyond the font
  packages `next/font` needs.
- **Quality floor:**
  - works from 375 px wide up;
  - visible keyboard focus;
  - AA contrast;
  - `prefers-reduced-motion` respected.

## Done means
- `npm run lint` and `npm run build` pass.
- Screenshots of `/`, `/story` and `/demo` at 1440 px and 390 px.
- `/demo` still runs: with the local API on :8787 (`uv run python -m shiftlock.web --port 8787`
  from the repo root) and `npm run dev`:
  1. click "shiftlock scan ." and get 6 references;
  2. click "watch --days 60" and get 2 models flagged.
- A short list of the files you changed.
