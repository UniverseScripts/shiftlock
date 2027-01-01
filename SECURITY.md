# Security

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository. Do not open a public issue.

## How shiftlock handles your data

- **API keys** are read only from `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`. They are never
  accepted as command-line arguments or written to disk. Logs and errors redact anything that
  looks like a key.
- **Prompts and outputs** go only to the providers you configure, using your own keys. Nothing
  is sent anywhere else: there is no telemetry and no update check.
- **AI assistants** that you connect with `shiftlock mcp` get what shiftlock would print in the terminal:
  model names, file names, case names, verdicts, costs and the provider's error messages. shiftlock
  doesn't hand over your prompts or the models' answers. They stay in the report on your computer,
  which an assistant that may read your project's files can also open.
- **Local files** under `.shiftlock/` (suites, saved answers, raw results, reports) contain your
  prompts and the models' answers. They are created owner-only (`0700`/`0600` on POSIX systems),
  and the directory carries its own `.gitignore` so they are not committed by accident. On Windows,
  rely on your user profile's permissions.
- **Your app's saved data**, which `shiftlock health` compares, is only read. Nothing is sent or stored; short values
  from it appear in the terminal.
- **The logs of your jobs,** which `shiftlock health --log` and `--github` read, are not stored. Only error messages that
  shiftlock knows and the names of the variables for your keys appear in the terminal, never a key or the rest of a line.
  For `--github`, shiftlock runs GitHub's own program `gh api`, only to read, and never sees your login.
- **The map of your AI steps** (`shiftlock-map.yaml`) is written by the coding assistant that you choose. `shiftlock map`
  only reads your code to check it. It refuses files outside the project folder and never opens `.env` files.
- **Import** flags cases that look like they contain emails or phone numbers and asks before
  keeping them. This is a simple pattern check, not a guarantee; review your data before
  importing it.
