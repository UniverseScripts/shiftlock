"""Reads the logs of GitHub Actions through GitHub's own program `gh`, so that shiftlock never sees your login."""

import datetime as dt
import io
import json
import os
import re
import subprocess
import zipfile
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain, dropwhile
from pathlib import Path
from typing import Any

from shiftlock.errors import ConfigError
from shiftlock.joblog import LogReport, State, lines_of_pack, report_on

REPOSITORY = re.compile(r"(?:https://github\.com/)?([\w-]+/(?!\.\.?/?$)[\w.-]+)/?")
SECONDS_TO_ANSWER = 300  # the log of a long job can have hundreds of megabytes
QUESTIONS_AT_ONCE = 6
PAGE = 100
PAGES = 10  # GitHub shows at most 1,000 runs of one workflow
ENDED_BY_ITSELF = ("success", "failure", "timed_out")
WITHOUT_SECRETS = ("pull_request", "pull_request_target")


class NotOnGitHub(ConfigError):
    """No such page. GitHub says the same about a log that it has deleted and about what this login may not see."""


@dataclass(frozen=True)
class Run:
    id: int
    workflow: str
    workflow_id: int
    day: dt.date
    succeeded: bool
    url: str


@dataclass(frozen=True)
class LastRun:
    run: Run
    report: LogReport | None  # None if GitHub has deleted the log
    first_refused: Run | None = None
    last_without: Run | None = None  # the run before that, if its log is still there


def last_runs(repository: str) -> list[LastRun]:
    """The last run of each workflow on the default branch, and since when the AI is refused in it."""
    named = REPOSITORY.fullmatch(repository)
    if not named:
        raise ConfigError(f"{repository!r} isn't the name of a repository. Write it as OWNER/REPOSITORY")
    name = named[1].removesuffix(".git")
    home = f"repos/{name}"
    try:
        branch = json.loads(ask(home))["default_branch"]
        workflows = json.loads(ask(f"{home}/actions/workflows?per_page={PAGE}"))["workflows"]
    except NotOnGitHub:
        raise ConfigError(f"GitHub doesn't know {name}, or your login (see gh auth status) may not read it") from None
    own = [flow for flow in workflows if flow["state"] == "active" and not flow["path"].startswith("dynamic/")]
    with ThreadPoolExecutor(QUESTIONS_AT_ONCE) as pool:
        found = [item for item in pool.map(partial(last_run, home, branch), own) if item]
        return [since_when(pool, home, branch, item) if is_refused(item.report) else item for item in found]


def is_refused(report: LogReport | None) -> bool:
    return report is not None and report.state is State.REFUSED


def last_run(home: str, branch: str, workflow: dict[str, Any]) -> LastRun | None:
    """Most often the newest one. Asking for more than a few takes GitHub a while."""
    runs = runs_of(home, branch, workflow["id"], workflow["name"], page=1)
    return LastRun(runs[0], report_of(home, runs[0])) if runs else None


def runs_of(home: str, branch: str, workflow: int, name: str, page: int) -> list[Run]:
    """Newest first. Only runs that tell something about the app: a pull request from outside gets no keys."""
    wanted = f"branch={branch}&status=completed&per_page={PAGE}&page={page}"
    return [
        Run(
            id=run["id"],
            workflow=name,
            workflow_id=workflow,
            day=dt.date.fromisoformat(run["created_at"][:10]),
            succeeded=run["conclusion"] == "success",
            url=run["html_url"],
        )
        for run in json.loads(ask(f"{home}/actions/workflows/{workflow}/runs?{wanted}"))["workflow_runs"]
        if run["conclusion"] in ENDED_BY_ITSELF and run["event"] not in WITHOUT_SECRETS
    ]


def since_when(pool: Executor, home: str, branch: str, item: LastRun) -> LastRun:
    """Finds the first refused run and the one before it. Reads only a few logs: each round divides the time again."""
    pages = pool.map(partial(runs_of, home, branch, item.run.workflow_id, item.run.workflow), range(1, PAGES + 1))
    # A newer run may have ended since then.
    runs = list(dropwhile(lambda run: run != item.run, chain.from_iterable(pages))) or [item.run]
    refused, other, before = 0, len(runs), None
    while other - refused > 1:
        parts = min(QUESTIONS_AT_ONCE + 1, other - refused)
        places = [refused + (other - refused) * part // parts for part in range(1, parts)]
        reports = pool.map(partial(report_of, home), [runs[place] for place in places])
        for place, report in zip(places, reports, strict=True):
            if not report or not report.refusals:
                other, before = place, runs[place] if report else None
                break
            refused = place
    return replace(item, first_refused=runs[refused], last_without=before)


def report_of(home: str, run: Run) -> LogReport | None:
    try:
        with zipfile.ZipFile(io.BytesIO(ask(f"{home}/actions/runs/{run.id}/logs"))) as pack:
            return report_on(lines_of_pack(pack))
    except (NotOnGitHub, zipfile.BadZipFile):
        return None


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
        raise NotOnGitHub(path)
    raise ConfigError(f"gh, GitHub's own program, couldn't read this: {said[:300]}")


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
