"""Reads the logs of GitHub Actions through GitHub's own program `gh`, so that shiftlock never sees your login."""

import datetime as dt
import io
import json
import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import chain, count, dropwhile, takewhile
from pathlib import Path
from typing import Any
from urllib.parse import quote

from shiftlock.errors import ConfigError
from shiftlock.joblog import UNREADABLE, LogReport, State, report_on_pack

REPOSITORY = re.compile(r"(?:https://github\.com/)?([\w-]+/(?!\.\.?/?$)[\w.-]+)/?")
SECONDS_TO_ANSWER = 300  # the log of a long job can have hundreds of megabytes
QUESTIONS_AT_ONCE = 6
PAGE = 100
PAGES = 10  # GitHub shows at most 1,000 runs of one kind
MOST_LOGS = 90  # for the day on which it began
RUNS_TO_BE_SURE = 7  # a daily job may ask its AI only once a week
ENDED_BY_ITSELF = ("success", "failure", "timed_out")
# GitHub gives a run of these kinds no keys if a fork or Dependabot is behind it:
# https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-on-actions
WITHOUT_KEYS = (
    "pull_request",
    "pull_request_review",
    "pull_request_review_comment",
    "push",
    "create",
    "deployment",
    "deployment_status",
)


class NotOnGitHub(ConfigError):
    """No such page. GitHub says the same about a log that it has deleted and about what this login may not see."""


@dataclass(frozen=True)
class Run:
    id: int
    event: str  # what started it, such as "schedule"
    day: dt.date
    succeeded: bool
    url: str


@dataclass(frozen=True)
class LastRun:
    """The newest run of a workflow that shows how its call to the AI ended, or else simply the newest."""

    workflow: str
    is_off: bool = False
    run: Run | None = None  # None if no run has ended with your keys, or if you have switched the workflow off
    report: LogReport | None = None  # None if GitHub has deleted the log
    problem: str | None = None  # why it couldn't be read
    runs_like_it: str = ""  # the address of their list
    first_refused: Run | None = None
    before: list[tuple[Run, LogReport]] = field(default_factory=list)  # the last one that tells more, or quiet ones
    skips: bool = False  # since then, the app didn't ask its AI in every run


def last_runs(repository: str) -> list[LastRun]:
    """For each workflow, and since when the AI is refused in it."""
    named = REPOSITORY.fullmatch(repository)
    if not named:
        raise ConfigError(f"{repository!r} isn't the name of a repository. Write it as OWNER/REPOSITORY")
    name = named[1].removesuffix(".git")
    home = f"repos/{name}"
    try:
        branch = json.loads(ask(home))["default_branch"]
        workflows = list(workflows_of(home))
    except NotOnGitHub:
        raise ConfigError(f"GitHub doesn't know {name}, or your login (see gh auth status) may not read it") from None
    with ThreadPoolExecutor(QUESTIONS_AT_ONCE) as pool:
        found = list(pool.map(partial(last_run, home, branch), workflows))
        return [since_when(pool, home, item) if is_refused(item.report) else item for item in found]


def workflows_of(home: str) -> Iterator[dict[str, Any]]:
    """Without GitHub's own, such as its code scanning."""
    for page in count(1):
        shown = json.loads(ask(f"{home}/actions/workflows?per_page={PAGE}&page={page}"))["workflows"]
        yield from (flow for flow in shown if flow["state"] != "deleted" and not flow["path"].startswith("dynamic/"))
        if len(shown) < PAGE:
            return


def is_refused(report: LogReport | None) -> bool:
    return report is not None and report.state is State.REFUSED


def is_quiet(report: LogReport) -> bool:
    """Nobody can tell from it how a call to the AI ended, or whether there was one."""
    return report.state in (State.SILENT, State.NO_AI)


def last_run(home: str, branch: str, workflow: dict[str, Any]) -> LastRun:
    nothing = LastRun(workflow["name"], is_off=workflow["state"] != "active")
    if nothing.is_off and workflow["state"] != "disabled_inactivity":
        return nothing
    try:
        runs = newest_of_each_kind(f"{home}/actions/workflows/{workflow['id']}/runs?status=completed", branch)
    except ConfigError as error:
        return replace(nothing, problem=str(error))
    found = []
    for run, runs_like_it in runs:
        item = replace(nothing, run=run, runs_like_it=runs_like_it)
        try:
            item = replace(item, report=report_of(home, run))
        except ConfigError as error:
            item = replace(item, problem=str(error))
        if item.report and not is_quiet(item.report):
            return item
        found.append(item)
    return max(found, key=how_telling, default=nothing)


def how_telling(item: LastRun) -> int:
    if item.problem:
        return 3
    return 0 if not item.report else 2 if item.report.state is State.SILENT else 1


def newest_of_each_kind(address: str, branch: str) -> list[tuple[Run, str]]:
    """A push often skips the step that asks the AI. The default branch comes first, as people try things on others.
    But a pull request or a release never runs there."""
    found: dict[str, tuple[Run, str]] = {}
    for where in (f"{address}&branch={quote(branch, safe='')}", address):
        for run in newest(where):
            found.setdefault(run.event, (run, f"{where}&event={run.event}"))
    return list(found.values())


def newest(address: str) -> list[Run]:
    """From the first page that has any: a bot that waits for its name has hundreds of skipped runs on top."""
    for page in range(1, PAGES + 1):
        shown = page_of(address, page)
        if (runs := telling(shown)) or len(shown) < PAGE:
            return runs
    return []


def page_of(address: str, page: int) -> list[dict[str, Any]]:
    """Newest first."""
    runs: list[dict[str, Any]] = json.loads(ask(f"{address}&per_page={PAGE}&page={page}"))["workflow_runs"]
    return runs


def telling(shown: Iterable[dict[str, Any]]) -> list[Run]:
    return [
        Run(
            id=run["id"],
            event=run["event"],
            day=dt.date.fromisoformat(run["created_at"][:10]),
            succeeded=run["conclusion"] == "success",
            url=run["html_url"],
        )
        for run in shown
        if run["conclusion"] in ENDED_BY_ITSELF and has_keys(run)
    ]


def has_keys(run: dict[str, Any]) -> bool:
    is_own = (run["head_repository"] or {}).get("full_name") == run["repository"]["full_name"]
    by_dependabot = (run["actor"] or {}).get("login") == "dependabot[bot]"
    return run["event"] not in WITHOUT_KEYS or (is_own and not by_dependabot)


def since_when(pool: Executor, home: str, item: LastRun) -> LastRun:
    """Finds the oldest refusal and what came before. Reads only some of the logs: each round divides the time again."""
    try:
        pages = list(pool.map(partial(page_of, item.runs_like_it), range(1, PAGES + 1)))
    except ConfigError:
        return item
    # A newer run may have ended in the meantime.
    runs = list(dropwhile(lambda run: run != item.run, telling(chain.from_iterable(pages))))
    read: dict[int, LogReport | None] = {0: item.report}
    refused = 0
    while len(read) < MOST_LOGS and (places := next_to_read(read, refused, len(runs))):
        reports = pool.map(partial(report_if_any, home), [runs[place] for place in places])
        read.update(zip(places, reports, strict=True))
        refused = max(place for place, report in read.items() if is_refused(report))
    known = takewhile(lambda place: read.get(place), range(refused + 1, len(runs)))
    before = [(runs[place], report) for place in known if (report := read[place])]
    return replace(
        item,
        first_refused=runs[refused] if runs else item.run,
        before=[pair for pair in before if not is_quiet(pair[1])][:1] or before[:RUNS_TO_BE_SURE],
        skips=any(place < refused for place in quiet_ones(read)),
    )


def quiet_ones(read: dict[int, LogReport | None]) -> set[int]:
    return {place for place, report in read.items() if report and is_quiet(report)}


def next_to_read(read: dict[int, LogReport | None], refused: int, end: int) -> list[int]:
    """Some between the oldest refusal and the next run without one. If that one is quiet, a few more before it: the app
    may not have asked its AI that time. As soon as an older refusal proves that, quiet runs no longer count."""
    quiet = quiet_ones(read)
    skips = any(place < refused for place in quiet)
    before = min((place for place in read if place > refused and not (skips and place in quiet)), default=end)
    unread = [place for place in range(refused + 1, before) if place not in read]
    if not unread and before in quiet:
        unread = [place for place in range(before, min(before + RUNS_TO_BE_SURE, end)) if place not in read]
    parts = min(QUESTIONS_AT_ONCE, len(unread)) + 1
    return [unread[len(unread) * part // parts] for part in range(1, parts)]


def report_if_any(home: str, run: Run) -> LogReport | None:
    try:
        return report_of(home, run)
    except ConfigError:
        return None


def report_of(home: str, run: Run) -> LogReport | None:
    """None if GitHub has deleted the log."""
    try:
        return report_on_pack(io.BytesIO(ask(f"{home}/actions/runs/{run.id}/logs")))
    except NotOnGitHub:
        return None
    except UNREADABLE as error:
        raise ConfigError("GitHub sent no log that shiftlock can read") from error


def ask(path: str) -> bytes:
    try:
        done = subprocess.run(  # noqa: S603  (a fixed program, no shell, and the path holds only checked names)
            [*gh_program(), "api", path], capture_output=True, stdin=subprocess.DEVNULL, timeout=SECONDS_TO_ANSWER
        )
    except subprocess.TimeoutExpired:
        raise ConfigError(f"GitHub didn't answer within {SECONDS_TO_ANSWER} seconds") from None
    if done.returncode == 0:
        return done.stdout
    said = done.stderr.decode("utf-8", "replace").strip()
    if re.search(r"HTTP (404|410)", said):
        raise NotOnGitHub(f"GitHub has no such page: {path}")
    raise ConfigError(f"GitHub's program gh says: {said[:300]}")


def gh_program() -> list[str]:
    """Only from the folders on the PATH. Windows would look into the current folder first, which can hold anything."""
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        program = Path(folder) / ("gh.exe" if os.name == "nt" else "gh")
        if Path(folder).is_absolute() and program.is_file() and os.access(program, os.X_OK):
            return [str(program)]
    raise ConfigError(
        "--github needs gh, GitHub's own program (https://cli.github.com), and a login with `gh auth login`. "
        "Without it, save the log yourself and name the file with --log"
    )
