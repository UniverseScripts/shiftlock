import importlib.util
from datetime import date
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "update_retirements.py"
spec = importlib.util.spec_from_file_location("update_retirements", SCRIPT)
assert spec and spec.loader
update = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update)

OPENAI = """
| Shutdown date    | Affected model | Status | Recommended replacement | Notice date |
| ---------------- | --- | --- | --- | --- |
| **Jan 14, 2027** | <a id="x"></a>`gpt-4o`, `gpt-4o-2024-08-06` | Deprecated | `gpt-6-luna` | Oct 14, 2026 |

| Shutdown date | Affected feature or endpoint | Status |
| --- | --- | --- |
| **Feb 26, 2027** | `/v1/audio/translations` | Deprecated |

| Shutdown date | Affected model or feature | Listed replacement | Notice date |
| --- | --- | --- | --- |
| **Dec 11, 2026** | `o3-pro` | `gpt-6.2-sol` (`reasoning.mode: pro`) in the Responses API | Jun 11, 2026 |
| **Nov 30, 2026** | `/v1/prompts` and reusable prompt objects | [Move prompts](https://x.test) | Jun 3, 2026 |
| **Sep 24, 2026** | `sora-2` | No one-to-one replacement | Mar 24, 2026 |
| **Jan 4, 2024** | `ada`, `text-ada-001` | `gpt-3.5-turbo-instruct` | Jul 6, 2023 |
"""

ANTHROPIC = """
| API model name | Current state | Deprecated | Tentative retirement date |
| :---- | :---- | :---- | :---- |
| claude-opus-5-6 | Active | N/A | Not sooner than December 21, 2027 |

| Retirement date | Deprecated model | Recommended replacement |
| ----- | ----- | ----- |
| January 22, 2027 | `claude-opus-4-5-20251101` | `claude-opus-5-6` or `claude-opus-5-5` |

This retirement includes `claude-opus-4-5`, the same model\u2019s ID without a date.
"""

GOOGLE = """
<tr><th>Model</th><th>Release date</th><th>Shutdown date</th><th>Recommended replacement</th></tr>
<tr><td><code>`gemini-2.5-flash`</code></td><td>June 17, 2025</td><td>December 1, 2026</td>
<td>`gemini-3.5-flash-lite` (the endpoint automatically routes API requests to `gemini-3.5-flash-lite`.)</td></tr>
<tr><th>`gemini-3.5-flash`</th><th>May 19, 2026</th><th>N/A</th>
<th>`gemini-3.6-flash` (the endpoint is not shutting down and automatically routes API requests)</th></tr>
<tr><td>`lyria-realtime-exp`</td><td>May 20, 2025</td><td>December 15, 2026</td>
<td>None (shut down, with no automatic rerouting. See [`lyria-4`](/docs))</td></tr>
<tr><td>`gemini-4-carbon`</td><td>November 10, 2026</td><td>No shutdown date announced</td><td></td></tr>
"""


def test_reads_openai_tables() -> None:
    assert update.parse_openai(OPENAI) == [
        {"date": date(2027, 1, 14), "replacement": "gpt-6-luna", "models": ["gpt-4o", "gpt-4o-2024-08-06"]},
        {
            "date": date(2026, 12, 11),
            "replacement": "gpt-6.2-sol (reasoning.mode: pro) in the Responses API",
            "models": ["o3-pro"],
        },
        {"date": date(2026, 9, 24), "models": ["sora-2"]},
        # "ada" alone is an ordinary word, so scanning for it would flag innocent code.
        {"date": date(2024, 1, 4), "replacement": "gpt-3.5-turbo-instruct", "models": ["text-ada-001"]},
    ]


def test_reads_anthropic_tables_with_undated_ids() -> None:
    assert update.parse_anthropic(ANTHROPIC) == [
        {
            "date": date(2027, 1, 22),
            "replacement": "claude-opus-5-6 or claude-opus-5-5",
            "models": ["claude-opus-4-5-20251101", "claude-opus-4-5"],
        }
    ]


def test_reads_google_table_with_silent_rerouting() -> None:
    assert update.parse_google(GOOGLE) == [
        {
            "date": date(2026, 12, 1),
            "replacement": "gemini-3.5-flash-lite",
            "rerouted": True,
            "models": ["gemini-2.5-flash"],
        },
        {"replacement": "gemini-3.6-flash", "rerouted": True, "models": ["gemini-3.5-flash"]},
        {"date": date(2026, 12, 15), "models": ["lyria-realtime-exp"]},
    ]


def test_merges_rows_with_the_same_date_and_replacement() -> None:
    day = date(2027, 1, 6)
    rows = [{"date": day, "replacement": "b-2", "models": [name]} for name in ("a-1", "a-1-hd")]
    assert update.merge([*rows, {"date": day, "models": ["c-1"]}]) == [
        {"date": day, "replacement": "b-2", "models": ["a-1", "a-1-hd"]},
        {"date": day, "models": ["c-1"]},
    ]
