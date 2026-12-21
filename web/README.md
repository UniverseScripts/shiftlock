# shiftlock hackathon web app

Next.js app for the Codex hackathon (2026-12-21). It follows the contract in `../HACKATHON.md`.

| Page | What it shows |
|---|---|
| `/` | A short hub linking to the two pages below. |
| `/story` | A scroll story built only from `src/data/recording.json` (a real `shiftlock watch --run --json` recording) plus the sourced facts in `src/data/facts.ts`. Same output every time; no network. |
| `/demo` | An IDE panel (file tree plus editable code from `../demo-repo`), a terminal and a simulated phone. **Live** mode calls the Python API; **Replay** mode types out the recording. |

## Run locally

Use two terminals.

```bash
# 1. Python API (from the worktree root; the OpenAI key is needed only for the live run)
uv run python -m shiftlock.web --port 8787

# 2. Web app (from web/)
npm ci
npm run dev        # http://localhost:3000; /api/py/* is proxied to 127.0.0.1:8787 in dev only
```

When the API isn't reachable, `/demo` falls back to Replay and says why.

Other scripts:
- `npm run lint`
- `npm run build`
- `npm run sync-demo`: regenerates `src/data/demo-repo.json` from `../demo-repo`. It also runs before `dev` and
  `build`, and keeps the committed JSON when `../demo-repo` is missing. It never copies `.env` files, only
  `.env.example`.

## Data files

| File | What it is | How to update it |
|---|---|---|
| `src/data/recording.json` | The recorded run. | Replace it with real output from `shiftlock watch demo-repo --run --model gpt-4.1 --suite examples/support-bot.jsonl --json`. While it holds `"placeholder": true`, both pages show a red **PLACEHOLDER DATA** banner. |
| `src/data/facts.ts` | Market and deprecation numbers N1–N16 from `planning/research-2026-12/05-handoff-market-research.md`. N9 (OpenRouter) is left out on purpose. | Each number carries its source and check date. Add no number without a source. |
| `src/data/visuals.ts` | Image slots for the externally made visuals in `public/visuals/`. | Set `available: true` once the file is in place. Until then, a labelled empty box shows. |

## Honesty rules

- The terminal prints only real output, recorded or live. Replay is labelled with the recording date.
- The Dot (ChatGPT assistant) notification is a concept and is labelled "Concept: not a live integration". The
  verdict inside it comes from the real recorded or live run.
- The demo repo and its test cases are `[ILLUSTRATIVE]`.

## Pre-existing assets

- The phone frame idea comes from the owner's earlier project, Alodi (`alodi/web/src/components/demo/phone.tsx`).
  It was rebuilt here for this palette.
- The shiftlock CLI engine (import, replay, checks, verdict, report) predates the hackathon. The new parts are
  `scan`, `watch` and this web app.

## Stack

All versions are pinned exactly and were at least 7 days old on 2026-12-21:
- next 16.5.1
- react and react-dom 19.3.1
- tailwindcss and @tailwindcss/postcss 4.3.5
- motion 15.0.2
- eslint 10.17.0 and eslint-config-next 16.5.1
- typescript **6.0.3**: TypeScript 7.0.2 was rejected by eslint-config-next 16.5.1, whose peer range is `>=4.8.4 <6.1.0`.

The app loads no external fonts and has no analytics or third-party requests.
