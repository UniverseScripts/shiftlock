# shiftlock

Check your app before you switch AI models. shiftlock finds the models in your code and the day each one ends, sends your
own requests to the old and the new model, and gives one of four verdicts: **go**, **conditional**, **no-go** or
**inconclusive**. The HTML report groups repeated failures and lists the requests that got worse.

OpenAI [switches off](https://developers.openai.com/api/docs/deprecations) `gpt-4o` and `gpt-4.1` on 14 January 2027. In
[our recorded test](https://github.com/UniverseScripts/shiftlock/blob/7c86e63e15a6823b091af6e60e0eb6241277655b/recordings/gpt-4.1-run.json),
the replacement `gpt-6-luna` refused 15 of 20 requests that `gpt-4.1` had answered. We wrote those requests ourselves, so
try it with yours.

> Early version (0.1). It finds models of OpenAI, Anthropic and Google, and compares those of OpenAI and Anthropic.

## Try it in a minute, without a key

Run these with [uv](https://docs.astral.sh/uv/) from your project folder.

```bash
uvx shiftlock scan                    # your project: which AI models end when, and what the new ones refuse
uvx shiftlock health --github me/app  # your GitHub Actions: is the AI refused while the job says "success"?
```

Both commands only read. For `health --github`, sign in with [gh](https://cli.github.com) and replace `me/app` with your
repository. Here is what `scan` printed for a small demo project on 1 January 2027.

```text
Shutting down within 90 days:
  gpt-4.1  2027-01-14 (13 days left)  ->  gpt-6-luna
    .env.example:3, app.py:6, config/models.yaml:2, config/models.yaml:3, web/summarize.ts:8
  gpt-4o-mini  2027-01-14 (13 days left)  ->  gpt-6-luna
    config/models.yaml:4

Settings in your calls that gpt-6-luna refuses:
  max_tokens
    web/summarize.ts:9
  temperature other than 1
    app.py:12
  What helps: rename max_tokens to max_completion_tokens, set reasoning_effort=none
```

## Check a switch

```bash
uv tool install shiftlock        # or: pip install shiftlock (Python 3.12 or newer)
shiftlock init --from gpt-4o     # creates shiftlock.yaml with the old and the new model
shiftlock import requests.jsonl  # your own requests; nothing leaves your machine
shiftlock estimate               # calls, tokens and worst-case cost, no API calls
export OPENAI_API_KEY=...        # and/or ANTHROPIC_API_KEY
shiftlock run                    # asks before spending, then prints the verdict
```

In `shiftlock.yaml`, `old` names the model you use now and `new` names the one you want to try.

If your Anthropic key isn't scoped to a workspace, set `ANTHROPIC_WORKSPACE_ID` as well. To try it without your own data,
import [20 invented requests to a support bot](https://github.com/UniverseScripts/shiftlock/blob/main/examples/support-bot.jsonl).

| More commands | What they do |
|---|---|
| `shiftlock report` | Shows the latest verdict again |
| `shiftlock save` | No time to test yet? Keeps the old model's answers before it is gone |
| `shiftlock map` | Shows what depends on each model. Your coding assistant draws it, shiftlock checks it |
| `shiftlock health DATA` | Did your app break without an error? Compares what it saved before and after the switch |
| `shiftlock mcp` | Lets Claude Code, Codex or ChatGPT run the checks |

## Find your models

`shiftlock scan` reads your code and settings files and sorts every OpenAI, Anthropic and Google model
it finds. It also names the settings in your calls that the new model refuses:

```text
Already shut down (these calls fail):
  gpt-4-turbo  2026-10-23  ->  gpt-5.6-sol
    jobs/summary.py:14

Answered by another model, without an error:
  gemini-2.5-flash  2026-12-01  ->  gemini-3.5-flash-lite
    bot/reply.ts:8

Shutting down within 90 days:
  gpt-4o  2027-01-14 (20 days left)  ->  gpt-6-luna
    app/llm.py:13, config/models.yaml:3

Settings in your calls that gpt-6-luna refuses:
  max_tokens
    app/llm.py:8
  temperature other than 1
    app/llm.py:8
  What helps: rename max_tokens to max_completion_tokens, set reasoning_effort=none

The code leaves the model, the host or some settings of 1 call open: app/llm.py:18
```

- It makes no API calls. The exit code is `1` if a model needs your attention and `0` if not, so it can
  run in CI. `--days` changes how far ahead it looks, and `--json` prints a report for scripts.
- Dates and replacements come from the providers' own pages ([OpenAI](https://developers.openai.com/api/docs/deprecations),
  [Anthropic](https://platform.claude.com/docs/en/about-claude/model-deprecations),
  [Google](https://ai.google.dev/gemini-api/docs/deprecations)). The output says when they were last checked.
- It finds names in quotes and in settings, and the constants of the Go, Java, Kotlin and Ruby libraries, such as
  `ChatModel.GPT_4O`.
- Azure, Bedrock, Vertex, OpenRouter and other hosts set their own dates, so it lists those models without one. It
  knows the host by the model's name (`azure/gpt-4o`), the setting (`AZURE_OPENAI_DEPLOYMENT`) or the call
  (`AzureChatOpenAI(...)`). If your code names the host somewhere else, you see the provider's own date.
- For the refused settings it reads calls to OpenAI's Chat Completions and Anthropic's Messages: plain web requests, and
  calls through their libraries for Python, JavaScript, Go, PHP and Ruby. It follows the names in a file, such as
  `**SETTINGS`, but runs nothing. It knows [these refusals](https://github.com/UniverseScripts/shiftlock#retest-with-a-fix), which alone don't change the exit code.
- Calls to other hosts are left out. If the code leaves the host, the model or a setting open, for example because it
  comes from another file, shiftlock says which call that is. It can't read the libraries for Java and C#, others such
  as LangChain, notebooks, and calls to the Responses API.
- It can't see everything. It opens code and settings files and says which other types it left closed, such as
  documents and data. It never opens `.env` files, and it can't know a model name that your code builds while it runs.
- Finding a model works for all three providers. Testing one works for OpenAI and Anthropic.

## Use it from your AI assistant

`shiftlock mcp` lets Claude Code, Codex and the ChatGPT desktop app use shiftlock. Then you can ask "Which of our
AI models are shutting down?" or "Can we switch safely?". It runs on your computer and opens no network port.

**Claude Code:** run this in your project's folder.

```bash
claude mcp add shiftlock -- shiftlock mcp
```

**Codex and the ChatGPT desktop app:** add this to `~/.codex/config.toml`, then restart the app. Codex passes on
only the variables that you name.

```toml
[mcp_servers.shiftlock]
command = "shiftlock"
args = ["mcp", "--project", "/path/to/your/project"]
env_vars = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
```

| Tool | What it does | Cost |
|---|---|---|
| `find_retiring_models` | Lists your models, their shutdown dates and every place in the code | Free |
| `check_ai_map` | Tells the assistant how to map what depends on your models, then checks every line of the map | Free |
| `estimate_check` | Shows the number of calls and the worst-case cost | Free |
| `run_check` | Runs the comparison, gives the verdict and keeps the old model's answers | Your API credit, up to the amount you agree to |
| `get_check`, `stop_check` | Shows the result or the progress, or stops a running check | Free |

- A check needs the setup from the quick start: `shiftlock init` and `shiftlock import`.
- The assistant has to name a cost limit for every check. If `shiftlock.yaml` has a lower `max_cost_usd`, that one
  counts.
- The tools work only in the project you connected. The assistant can't pass them another folder or model.
- Set your API key in the shell that starts the assistant, and never paste it into the chat.
- Interrupting the assistant while it waits for a check stops the check, and so does closing it. `get_check` shows what
  was tested until then.
- ChatGPT on the web can't start a program on your computer, so it can't use this.

## See what depends on a model

`shiftlock map` shows what a changed or failed answer would hit:

```text
Sorts support tickets (app/triage.py:10)
  Model: gpt-4o (app/config.py:1), ends on 2027-01-14 (20 days left); the provider names gpt-6-luna
  If the call fails: the app carries on without an error and files every ticket as normal (app/triage.py:13)
  priority (app/triage.py:4), saved as ticket_priority
    app/queue.py:2  decides which ticket comes first
    app/queue.py:6  saved with the ticket
```

Following a value through your code takes reading, so your coding assistant does that part:

1. Run `shiftlock map` and give the instructions that it prints to your assistant. If you connected shiftlock to it, just
   ask: "Map what depends on our AI models."
2. The assistant writes `shiftlock-map.yaml`, a small file that you can read, correct and commit.
3. Run `shiftlock map` again. It looks up every line that the map names, refuses the ones that are wrong, and adds the
   shutdown dates. It also draws the map as `.shiftlock/map.html`.

It exits with 0 if every line is right and with 1 if one is wrong. shiftlock checks that the lines exist and hold the words
that the map gives, not whether the assistant explained them well. Read the map before you rely on it.

## Input

The input is a JSONL file in one of two OpenAI chat-completions shapes:

- **Batch API:** `{"custom_id": ..., "body": {"messages": [...], "tools": [...], "response_format": {...}}}`.
  Every other setting in `body` (`temperature`, `stop`, `reasoning_effort` and so on) is sent
  exactly as logged. The exceptions are `stream`, `stream_options`, `n`, `service_tier`, `store`
  and `metadata`, which shiftlock can't replay. If your log uses them, the import and the verdict
  say "not tested" and name them.
- **Fine-tuning:** `{"messages": [...], "tools": [...]}`. A final assistant message becomes the
  expected answer, and its tool calls are compared exactly.

Apps from before `tools` send `functions` and `function_call`. shiftlock sends those as logged too, and compares the
calls in the answers like any other tool call.

If your log also has the old model's answers, import them too. shiftlock needs them once that model is shut down:

- put the answer next to the request, as `{"body": {...}, "response": ...}`. That can be the API's reply, the same reply
  as a JSON text, or only the model's words;
- or name the result file of a finished batch: `shiftlock import requests.jsonl --answers results.jsonl`.

The import tells you what it leaves out: every line and every answer that it can't read, copies of a request, and the
requests that look like they contain emails or phone numbers, if you don't want to keep those. A request that stands in
the log eight times counts once, because asking the same again proves nothing more.

It also names the models in the log. A run compares one old model with one new one. If your log says that a request went
to another model, the verdict says so, and that answer doesn't count as the old model's.

Claude gets the same requests in its own notation: messages, pictures, PDF files, JSON schemas, tools and how the model
may call them, `stop` and `top_p`. What Claude has no equivalent for is named:

- **Sent without it, and "not tested":** other settings, JSON mode, the `name` of a message's author, and the `detail` of
  a picture.
- **Not sent at all:** requests with audio, with a file that is only stored at OpenAI (`file_id`), or with an earlier tool
  call whose arguments aren't a JSON object. The verdict is then "conditional" at best.

**JSON mode** (`"response_format": {"type": "json_object"}`) needs a second look: Claude only has
[JSON with a schema](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). In our test
(25 Dec 2026, invented requests), `claude-haiku-5-5` put 14 of 18 answers to JSON-mode requests into a code fence,
which breaks code that parses the answer directly. With a schema, none of 84 answers had one.

## When the old model is shut down

A comparison needs the old model's answers, and after its shutdown nobody can ask for them. So shiftlock keeps them.

- **`shiftlock run` saves every answer of the old model** in `.shiftlock/answers/` and uses it again later. A second
  run calls only the new model, so it also costs less.
- **`shiftlock save` asks only the old model.** Use it when the shutdown is close and you can't test yet.
- **Keep that folder.** Git ignores it, because it holds your data, and after the shutdown it can't be made again.
- **No saved answers?** Then shiftlock takes them from your log (see [Input](https://github.com/UniverseScripts/shiftlock#input)).
- **No old answer at all?** The format and your own rules are still checked, so a broken request is still a
  **no-go**. But the verdict is **conditional** at best, because there is nothing to compare with.

A request that you change counts as a new one. To ask the old model again for all of them, delete the folder. A request
that the old model refused is asked again in every run, as long as the model still answers.

## Is your AI step still working?

Some apps carry on after their model has ended, and every run looks fine. `shiftlock health` looks for the signs in the
log of your job or in what your app saved. It calls no model.

### What the log says

Many apps catch the error, print it and go on, so the job ends as successful and nobody reads its log. `--github` reads
the newest runs of each of your GitHub Actions workflows. This example is invented:

```text
$ shiftlock health --github me/app
Digest: the AI is refused
  "The model `gpt-4-turbo` has been deprecated" (2 times)
    Shut down on 2026-10-23. The provider names gpt-5.6-sol
  Refused since 2026-10-23. The 5 runs before, up to 2026-10-22, had no refusal
  GitHub shows the run of 2026-12-31 as successful: https://github.com/me/app/actions/runs/3

Weekly report: the log doesn't say whether the AI answered. The job has a key for it (GEMINI_API_KEY)
  GitHub shows the run of 2026-12-28 as successful: https://github.com/me/app/actions/runs/2

No sign of an AI in the last run: Tests, Lint

Next: shiftlock init --from gpt-4-turbo
Let your app print its errors, or compare what it saves: shiftlock health DATA
Let a job fail when its AI is refused. Then GitHub shows it as failed
```

- **`--github OWNER/REPOSITORY`** needs GitHub's own program [`gh`](https://cli.github.com) and your login there, which
  shiftlock never sees. It only reads. GitHub deletes old logs, by default
  [after 90 days](https://docs.github.com/en/organizations/managing-organization-settings/configuring-the-retention-period-for-github-actions-artifacts-and-logs-in-your-organization).
- **Which runs:** the newest one of each kind, such as a schedule, a push or a pull request, until one shows how the call
  to the AI ended. The default branch comes first. Runs that GitHub starts
  [without your keys](https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-on-actions),
  for a fork or for Dependabot, don't count.
- **`--log FILE`** reads the log of one run from anywhere: a text file, or the zip that GitHub lets you download.
- **What counts as refused:** the words with which OpenAI, Anthropic, Google and some others turn down a model, a setting
  or a key, or say that there are no credits left. A provider that is only busy doesn't count.
- **Nothing else of the log is repeated,** because a log can hold anything. You see only the words that shiftlock knows,
  the name of the model or setting, the names of the variables for your keys (never a key) and the number of the line.
- **Exit code:** 1 if the AI is refused, 0 if it answered and no call was refused, and 3 if nobody can tell, for example
  because your app prints no errors.

### What your app saved

A fallback writes the same label every time, or a field stays empty, and the log says nothing. `shiftlock health DATA`
compares what your app saved before and after the day on which its model ended. This example uses invented support
tickets:

```text
$ shiftlock health tickets.json
The 60 days before and after 2026-12-11, the day on which gpt-5-mini ended:

116 records before and 30 after, up to 2026-12-25, by `created_at`
  category: "other" in 24% -> 100%
  summary: empty in 0% -> 63%

A new version of your app can do this too. Look at a few records from before and after that day.
If your model doesn't write that field, name the ones it writes with --field, or let your coding assistant map them: shiftlock map
```

- **The data:** a JSON, JSONL, CSV or TSV file, or a folder of them, such as an export from your database. Each record
  needs a date, or each file a date in its name. Dates can look like 2026-12-25, 12/25/2026 or 25.12.2026, or be Unix
  time. Records without a date and lines that can't be read are left out, and shiftlock says how many.
- **The time:** the 60 days before that day and the 60 days after it, or up to a year if your app saves only now and then.
  Each side needs at least 14 records. If your app keeps adding records and writes all of them again in every new file,
  each one counts once, even if a number in it, such as a counter, has changed since.
- **The day** comes from the models in your code and in `shiftlock.yaml` that have been shut down. You can also name the
  old model (`--model gpt-5-mini`) or the day of any other change (`--since 2026-12-11`). For a model on another host, such
  as Azure, name the day: these hosts set their own dates.
- **The fields:** if the folder has a [map](https://github.com/UniverseScripts/shiftlock#see-what-depends-on-a-model), only the fields on it are compared. You can also
  name them, such as `--field category --field summary`. The name of a list or an object stands for every field in it.
  If you name nothing, every field is compared, and one that has nothing to do with your model can cause a false alarm. In
  a field that holds dates, only missing ones are noticed.
- **An alarm** (exit code 1) means that a field, a list or an object went empty, one value took over, or nearly all
  labels or texts are new or repeat. Words such as "unknown", "none" and "failed" count as empty. Smaller changes, from
  30 points on, are shown without an alarm (0), and so are fields that only some records had and none has any more.
- **No answer** (exit code 3) means that nobody can tell: too few records, too many that had to be left out, or less than
  half as many a day as before. An app that skips the answers that it can't read saves only the good ones.
- **What it can't tell you:** whether the texts are still good, and whether the model or a new version of your app
  caused the change.

This sends nothing. The values that it prints come from your data.

## Checks

| Check | When it runs | Effect |
|---|---|---|
| `answered` | Always, except for JSON answers: no refusal and no empty answer | Blocking |
| `json_valid`, `schema_match` | The request had a JSON schema or JSON mode | Blocking |
| `json_valid` | Only the prompt asks for JSON, and the old model answered with it | Advisory |
| `tool_calls_valid` | The request offered tools; arguments must match the tool's schema | Blocking |
| `tool_call_match` | The request has an expected tool call | Blocking |
| `same_tools_as_before` | The request offered tools, with no expected call | Advisory |
| `same_values_as_before` | The answer is JSON or a tool call | Advisory |
| `same_label_as_before` | The old model answered with a label, such as "Positive" | Advisory |
| `same_structure_as_before` | The old model answered with JSON, and parts that were always there are missing | Blocking if it is a total loss or happens often, otherwise advisory |
| `code_fence_as_before` | The old model always put its JSON into a code fence, or always began it with `` ```json ``: your code may look for that | Advisory |
| `whole_numbers_as_before` | The new model writes 48.0 in a field in which the old one only wrote numbers like 48 | Advisory |
| `stop_words_as_before` | A fix removes your stop words, and the new text goes on after one of them | Advisory |
| `logprobs_as_before` | The request asks for `logprobs`, but a fix removes them or the provider has none | Advisory |
| `contains`, `not_contains`, `regex`, `max_latency_ms`, `max_cost_usd` | You add them in `shiftlock.yaml` | Advisory unless `blocking: true` |

**Every value counts.** The three `same_…` checks compare each new answer with all answers that the old model gave to the
same request, and find every value that is new. "Positive" and "positive" are two values, because code that compares the
word breaks. The report shows the old and the new one. Which of them is right, shiftlock can't say.

**JSON has to be built as before.** A new model can answer `{"error": "I can't help with that"}` where the old one always
gave `{"papers": [...]}`. That is JSON too, but your code finds nothing in it.
- **A total loss** is no JSON at all, a list in place of an object or the other way round, or none of the fields that the
  old model filled in for this request. It blocks if it happens in every one of several tries.
- **A part is missing** if the new answer lacks a field that the old model never left out, or has null in place of a list.
- Both block if they happen in more than one request and over 10 points more often than with the old model. Otherwise they
  are advisory, because the old model slips now and then as well.
- If the old model gave such an excuse in some requests, and the new one gives there what other requests with the same
  instructions got, nothing got worse.
- A form that your prompt itself shows is fine. The check needs at least 3 requests whose old answers share most of their
  fields.

**Longer texts are not compared,** also inside JSON or beside a tool call. Whether a reply still sounds right is your
call, so shiftlock doesn't guess. The verdict says how many answers this concerns, and the report shows the old and the
new text side by side. A text is longer if it has more than 3 words, unless the old model gave the same one to several
requests: "Billing and payment problems" is then a label like any other. If something must or must not be in the texts,
add a rule:

```yaml
checks:
  - {kind: not_contains, value: "As an AI", blocking: true}
```

Put the text of a rule in quotes: without them, YAML reads `12:30` as 750 and `yes` as true. shiftlock checks your rules
before the first call and names the ones that it can't use.

**A schema that shiftlock can't read** costs that one check, not the run. It needs a pattern that Python understands (not
`\p{L}`) and a `$ref` that points into the same schema. The verdict says "not tested" and names the request.

## Retest with a fix

If the new model refuses your requests, name the change you plan to make in `shiftlock.yaml`:

```yaml
fix:
  set: {reasoning_effort: none}
  remove: [max_tokens]
```

The next `shiftlock run` gives two verdicts: one for your requests as you send them now, and one with
the change. shiftlock doesn't edit your code.
- Only the new model gets the change, in an extra round of calls. The old model's answers are reused.
- The exit code follows the first verdict, so CI doesn't pass on a change you haven't made yet.
- A fix can change request settings, but not the model, messages, tools, tool choice or response
  format.
- Removing `max_tokens` sends the same number as `max_completion_tokens`, because shiftlock always
  sends a limit. A new limit under `set` replaces the one in your requests. A request without a limit stays without one.
- If you remove `stop`, the new model's text goes on where the old one's was cut off. The verdict counts these answers,
  because your code then has to cut the text itself. It also says so if your requests ask for `logprobs`.
- `run` suggests the whole change by itself if it knows the refusal, and says so when no setting helps. The
  example above is what `gpt-6-luna` needs for typical `gpt-4o` requests.
- If your token limit cuts off answers of the new model but not of the old one, `run` suggests a higher limit.
  Models count tokens differently: in our test, 4 of 8 one-word answers of `claude-haiku-5-5` didn't fit into a
  limit of 5 that was enough for `gpt-4o`.

It knows what we have tried on the real API. This is what OpenAI's newer models did with old Chat
Completions requests on 25 December 2026, one short request per setting and model:

| In your request | `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra`, `gpt-5.6-*` | `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.2-*`, `gpt-6.3-astra` |
|---|---|---|
| `max_tokens`, `stop`, `logit_bias` | refused | refused |
| `temperature`, `top_p`, `logprobs` or a penalty that isn't the default | works only with `reasoning_effort: none` | refused |
| function tools, also as `functions` | work only with `reasoning_effort: none` | refused; they need the Responses API |
| a message with the role `function` | refused; your app has to send `tools` and the role `tool` | refused |

- `gpt-5.4-mini` and `gpt-5.4-nano` refuse only the first and the last row.
- With `reasoning_effort: none`, `gpt-6-luna` answers a request with a penalty with HTTP 500. That looks like an
  outage, but it comes back every time until the penalty is gone.
- OpenAI documents most of this in its [GPT-6 guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra).
- Claude models since 4.7 refuse `temperature`, `top_p` and `top_k` if they aren't the default
  ([Anthropic's migration guide](https://platform.claude.com/docs/en/api/migration-2026-10-21)).
- Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, Fable 5.1 and 5.2 and Mythos 5.1 and 5.2 refuse a forced tool call
  (`tool_choice` set to `required` or to one tool), and Claude models since 4.6 refuse a conversation that ends with an
  assistant message ([Anthropic's list of errors](https://platform.claude.com/docs/en/api/errors)). No setting helps, so
  your app has to change. We saw the first with Sonnet 5.6, Opus 5.5 and Opus 5.6, the second with Haiku 5.5.

## Verdict rules (v1, strict)

1. **no-go:** a blocking check fails more often with the new model than with the old one. One request is enough, and
   with several tries per request (`samples_per_case`, 3 in new configs) one failed try more than the old model had.
   - A request that the new model refuses and an answer that it cuts off at your token limit count as failed too.
   - If the old model is gone and left no answer, a failed blocking check counts on its own.
2. **inconclusive:**
   - fewer than `min_cases` requests can be compared (default 20). Both models have to answer a request for that, and
     the replies must not name one and the same model: then a gateway or the provider has redirected one of the two names;
   - or more than `max_error_rate` of the calls to one of the two models failed (default 10%);
   - or nothing was compared: no request has a format, tools, or a `contains` or `regex` rule, and no answer is JSON or a
     label. A `not_contains` rule alone isn't enough, because nearly any text passes it.
3. **conditional:** none of these, but something for you to look at:
   - a value, a label or a tool call is new, or another advisory check fails more often;
   - cost or median latency rose by more than 20%;
   - a request has no answer from one of the two models, for example because every try ended in a server error, or one
     model answered it for both;
   - a request sets no token limit, and its answer hit the one that shiftlock uses (`max_tokens` in `shiftlock.yaml`).
4. **go:** none of the above. Every request was compared, except those that never worked: the old model refused them,
   or always hit your token limit before it had said anything useful. They are only listed. Longer texts are for you to
   read, and the verdict counts them.

**A small token limit on purpose,** such as `max_tokens: 1` for "yes" or "no", cuts off every answer. If the old model's
answers were always cut off and had text, shiftlock compares them as they are. JSON that is cut off counts as broken.

Exit codes:
- `0` go
- `1` no-go
- `2` conditional
- `3` inconclusive
- `4` cost cap reached
- `10` and above: errors, or nothing was tested

`--fail-on` chooses which verdicts fail CI. There, nobody can answer the question about the cost: use `--yes`.
Output that goes to a file or another program is UTF-8.

## Cost

You use your own keys, so every run spends credit on your provider account.
- **`shiftlock estimate` shows two figures** and calls no API. The likely one takes an average number of tokens for your
  requests. The worst case takes one token for every byte, and both take every answer at its token limit.
- **No run costs more than the worst case that you agreed to,** or than `max_cost_usd` in `shiftlock.yaml` if you set
  it. shiftlock stops before a call that could pass the limit, and judges the answers that it has.
- **A failed try counts at its worst case,** because a provider may bill an answer that shiftlock no longer waits for.
  Only a try that was turned away before the model started (HTTP 429 or 529) counts as free.
- **Pictures** count at the highest number of tokens in the provider's guide. Nobody can tell beforehand what a request
  with a file, audio, web search or predicted output costs, so a run with one shows "unknown" and can't have a limit.
- **Ctrl+C stops a run.** You get a verdict on the answers until then, and it says what wasn't tested. A run also stops
  when the provider turns your account away: your credit is used up, a spend limit is reached, or your key doesn't work.
- **Prices** come from `src/shiftlock/data/prices.yaml`, which is maintained by hand. Every entry has a source and the
  date when it was checked. Higher rates for long prompts and for writing to a cache are counted, discounts aren't.
- If a model isn't listed, cost shows as "unknown" rather than being guessed, and a run with a cost limit doesn't
  start. To add a price, write an entry like the ones in that file into your own YAML file and name your file under
  `prices:` in `shiftlock.yaml`.

## Privacy

There is no telemetry. Keys are read only from environment variables and are redacted from all
output. `shiftlock health --github` asks GitHub through your own `gh`. See [SECURITY.md](https://github.com/UniverseScripts/shiftlock/blob/main/SECURITY.md).

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest            # offline; `-m live` runs the opt-in tests that spend API credit
```

`uv run python scripts/update_retirements.py` rebuilds the shutdown list from the providers' pages. Run it
before each release and read the diff.

## License

MIT
