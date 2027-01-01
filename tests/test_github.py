import datetime as dt
import io
import json
import re
import sys
import threading
import time
import zipfile
from urllib.parse import parse_qs, urlsplit

import pytest
from typer.testing import CliRunner

from shiftlock import cli, github
from shiftlock.errors import ConfigError, ExitCode
from shiftlock.joblog import State

GONE = "The model `gpt-4-turbo` has been deprecated"
TODAY = dt.date(2026, 12, 31)


class FakeGitHub:
    """Answers the few questions that shiftlock asks, as GitHub's API does."""

    def __init__(self):
        self.workflows, self.runs, self.logs, self.asked = [], [], {}, []
        self.seconds_to_answer = 0
        self.open_questions = self.most_at_once = 0
        self.lock = threading.Lock()

    def workflow(self, number, name, state="active", path=".github/workflows/x.yml"):
        self.workflows.append({"id": number, "name": name, "state": state, "path": path})

    def run(self, workflow, days_ago, log, conclusion="success", branch="main", event="schedule", status="completed"):
        number = len(self.runs) + 1
        day = TODAY - dt.timedelta(days=days_ago)
        url = f"https://github.com/me/app/actions/runs/{number}"
        about = {"id": number, "created_at": f"{day}T06:00:00Z", "conclusion": conclusion, "html_url": url}
        self.runs.append(about | {"workflow": workflow, "head_branch": branch, "event": event, "status": status})
        self.logs[number] = log
        return number

    def ask(self, path):
        with self.lock:
            self.asked.append(path)
            self.open_questions += 1
            self.most_at_once = max(self.most_at_once, self.open_questions)
        time.sleep(self.seconds_to_answer)
        try:
            return self.answer(path)
        finally:
            with self.lock:
                self.open_questions -= 1

    def answer(self, path):
        address = urlsplit(path)
        wanted = {name: values[0] for name, values in parse_qs(address.query).items()}
        if address.path == "repos/me/app":
            return json.dumps({"default_branch": "main"}).encode()
        if address.path == "repos/me/app/actions/workflows":
            return json.dumps({"workflows": self.workflows}).encode()
        if found := re.fullmatch(r"repos/me/app/actions/workflows/(\d+)/runs", address.path):
            runs = [run for run in self.runs if run["workflow"] == int(found[1])]
            runs = [run for run in runs if run["head_branch"] == wanted.get("branch", run["head_branch"])]
            runs = [run for run in runs if run["status"] == wanted.get("status", run["status"])]
            runs.sort(key=lambda run: run["created_at"], reverse=True)
            size, page = int(wanted["per_page"]), int(wanted.get("page", 1))
            shown = runs[size * (page - 1) : size * page]
            return json.dumps({"total_count": len(runs), "workflow_runs": shown}).encode()
        if (found := re.fullmatch(r"repos/me/app/actions/runs/(\d+)/logs", address.path)) and self.logs[int(found[1])]:
            packed = io.BytesIO()
            with zipfile.ZipFile(packed, "w") as pack:
                pack.writestr("0_job.txt", self.logs[int(found[1])])
            return packed.getvalue()
        raise github.NotOnGitHub(path)


@pytest.fixture
def fake(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(github, "ask", fake.ask)
    return fake


def test_the_last_run_of_each_workflow(fake):
    fake.workflow(1, "Digest")
    fake.workflow(2, "Tests")
    fake.run(1, 1, "Saved 3 articles")
    fake.run(1, 0, GONE)
    fake.run(2, 0, "All tests passed")
    digest, tests = github.last_runs("me/app")
    assert (digest.run.workflow, digest.run.day, digest.run.succeeded) == ("Digest", TODAY, True)
    assert (digest.report.state, tests.report.state) == (State.REFUSED, State.NO_AI)


def test_since_when(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(80):
        fake.run(1, days_ago, GONE if days_ago <= 69 else "Saved 3 articles")
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=69)
    assert digest.last_without.day == TODAY - dt.timedelta(days=70)
    assert len([path for path in fake.asked if path.endswith("/logs")]) <= 20


def test_since_when_if_older_logs_are_gone(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(60):
        fake.run(1, days_ago, GONE if days_ago <= 30 else None)
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=30)
    assert digest.last_without is None


def test_since_when_if_it_never_worked(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(5):
        fake.run(1, days_ago, GONE)
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=4)
    assert digest.last_without is None


def test_a_single_run(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE)
    (digest,) = github.last_runs("me/app")
    assert (digest.first_refused.day, digest.last_without) == (TODAY, None)


def test_more_than_one_page_of_runs(fake):
    fake.workflow(1, "Digest")
    for number in range(250):
        fake.run(1, number / 24, GONE if number < 220 else "Saved 3 articles")
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.id == 220


def test_several_questions_at_once(fake):
    fake.seconds_to_answer = 0.02
    for number in range(1, 4):
        fake.workflow(number, f"Digest {number}")
        for run in range(150):
            fake.run(number, run / 24, GONE if run < 100 + number else "Saved 3 articles")
    assert [item.first_refused.id for item in github.last_runs("me/app")] == [101, 252, 403]
    assert 4 <= fake.most_at_once <= 6


@pytest.mark.parametrize("refused", [1, 2, 7, 8, 49, 50])
def test_each_place_where_it_can_begin(fake, refused):
    fake.workflow(1, "Digest")
    for days_ago in range(50):
        fake.run(1, days_ago, GONE if days_ago < refused else "Saved 3 articles")
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.id == refused
    assert (digest.last_without.id if digest.last_without else None) == (refused + 1 if refused < 50 else None)


def test_runs_that_end_in_the_meantime(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(1, 9):
        fake.run(1, days_ago, GONE if days_ago < 5 else "Saved 3 articles")
    answer = fake.answer

    def one_more_run(path):
        found = answer(path)
        if path.endswith("/logs") and len(fake.runs) == 8:
            fake.run(1, 0, "Saved 3 articles")
            fake.run(1, 0, "Saved 3 articles")
        return found

    fake.answer = one_more_run
    (digest,) = github.last_runs("me/app")
    assert (digest.run.id, digest.first_refused.id, digest.last_without.id) == (1, 4, 5)


def test_runs_that_say_nothing_about_the_app(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 3, GONE)
    fake.run(1, 2, "x", branch="try-something")
    fake.run(1, 1, "x", event="pull_request")
    fake.run(1, 0, "x", conclusion="cancelled")
    fake.run(1, 0, "x", conclusion=None, status="in_progress")
    (digest,) = github.last_runs("me/app")
    assert digest.run.day == TODAY - dt.timedelta(days=3)


def test_a_run_that_failed_is_read_too(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE, conclusion="failure")
    (digest,) = github.last_runs("me/app")
    assert (digest.run.succeeded, digest.report.state) == (False, State.REFUSED)


def test_workflows_that_are_off_or_githubs_own(fake):
    fake.workflow(1, "Old digest", state="disabled_manually")
    fake.workflow(2, "CodeQL", path="dynamic/github-code-scanning/codeql")
    fake.workflow(3, "Never ran")
    fake.run(1, 0, GONE)
    fake.run(2, 0, GONE)
    assert github.last_runs("me/app") == []


def test_a_log_that_github_has_deleted(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 100, None)
    (digest,) = github.last_runs("me/app")
    assert digest.report is None


@pytest.mark.parametrize("name", ["me/app", "https://github.com/me/app", "https://github.com/me/app.git", "me/app/"])
def test_ways_to_name_a_repository(fake, name):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE)
    assert len(github.last_runs(name)) == 1


@pytest.mark.parametrize(
    "name", ["app", "me/app/actions", "../../user", "me/..", "me/app?x=1", "", "https://x.com/me/app"]
)
def test_names_that_are_no_repository(fake, name):
    with pytest.raises(ConfigError, match="OWNER/REPOSITORY"):
        github.last_runs(name)
    assert fake.asked == []


def test_a_repository_that_github_doesn_t_know(monkeypatch):
    def ask(path):
        raise github.NotOnGitHub(path)

    monkeypatch.setattr(github, "ask", ask)
    with pytest.raises(ConfigError, match="you/app"):
        github.last_runs("you/app")


def health():
    return CliRunner().invoke(cli.app, ["health", "--github", "me/app"])


def test_what_the_command_says(fake):
    for number, name in enumerate(["Tests", "Weekly report", "Digest", "Lint", "Old digest"], 1):
        fake.workflow(number, name)
    fake.run(1, 0, "All tests passed")
    fake.run(2, 3, "  GEMINI_API_KEY: ***")
    for days_ago in range(75):
        fake.run(3, days_ago, f"{GONE}\n{GONE}" if days_ago <= 69 else "Saved 3 articles")
    fake.run(4, 0, "Checked 12 files")
    fake.run(5, 200, None, conclusion="failure")
    result = health()
    assert result.exit_code == ExitCode.NO_GO
    assert "Reading the last runs" in result.stderr
    assert (
        result.stdout
        == """\
Digest: the AI is refused
  "The model `gpt-4-turbo` has been deprecated" (2 times)
    Shut down on 2026-10-23. The provider names gpt-5.6-sol
  Refused since 2026-10-23. The run before, on 2026-10-22, had no refusal
  GitHub shows the last run as successful: 2026-12-31, https://github.com/me/app/actions/runs/3

Weekly report: the log doesn't say whether the AI answered. The job has a key for it (GEMINI_API_KEY)
  GitHub shows the last run as successful: 2026-12-28, https://github.com/me/app/actions/runs/2

No sign of an AI in the last run: Tests, Lint
No log any more: Old digest (last run on 2026-06-14)

Next: shiftlock init --from gpt-4-turbo
Let your app print its errors, or compare what it saves: shiftlock health DATA
Let a job fail when its AI is refused. Then GitHub shows it as failed
"""
    )


def test_what_the_command_says_if_it_began_on_the_same_day(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE)
    fake.run(1, 0, "Saved 3 articles")
    fake.runs[1]["created_at"] = f"{TODAY}T05:00:00Z"
    assert (
        health().stdout
        == """\
Digest: the AI is refused
  "The model `gpt-4-turbo` has been deprecated"
    Shut down on 2026-10-23. The provider names gpt-5.6-sol
  Refused since 2026-12-31. The run before, on the same day, had no refusal
  GitHub shows the last run as successful: 2026-12-31, https://github.com/me/app/actions/runs/1

Next: shiftlock init --from gpt-4-turbo
Let a job fail when its AI is refused. Then GitHub shows it as failed
"""
    )


def test_what_the_command_says_if_older_logs_are_gone(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(40):
        fake.run(1, days_ago, GONE if days_ago <= 30 else None, conclusion="failure")
    output = health().output
    assert "Refused since 2026-12-01 at the latest. There is no older log" in output
    assert "GitHub shows the last run as failed" in output
    assert "Let a job fail" not in output


def test_what_the_command_says_if_it_never_worked(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(4):
        fake.run(1, days_ago, GONE)
    assert "Refused since 2026-12-28 at the latest. There is no older log" in health().output


@pytest.mark.parametrize(
    ("logs", "code"),
    [
        (["the AI answered"], ExitCode.GO),
        (["the AI answered", "All tests passed"], ExitCode.GO),
        (["the AI answered", "  OPENAI_API_KEY: ***"], ExitCode.INCONCLUSIVE),
        (["the AI answered", None], ExitCode.INCONCLUSIVE),
        (["All tests passed"], ExitCode.INCONCLUSIVE),
        (["the AI answered", GONE], ExitCode.NO_GO),
        ([], ExitCode.INCONCLUSIVE),
    ],
)
def test_exit_codes(fake, logs, code):
    answered = 'HTTP Request: POST https://api.openai.com/v1/responses "HTTP/1.1 200 OK"'
    for number, log in enumerate(logs, 1):
        fake.workflow(number, f"Job {number}")
        fake.run(number, 0, answered if log == "the AI answered" else log)
    assert health().exit_code == code


def test_a_repository_without_runs(fake):
    assert "no runs" in health().output


PROGRAM = """
import sys
path = sys.argv[2]
if sys.argv[1] != "api": sys.exit("only api")
if path == "zip": sys.stdout.buffer.write(bytes(range(256)))
elif path == "gone": sys.exit("gh: Gone (HTTP 410)")
elif path == "missing": sys.exit("gh: Not Found (HTTP 404)")
elif path == "busy": sys.exit("gh: API rate limit exceeded for user ID 1. (HTTP 403)")
elif path == "login": print("To get started with GitHub CLI, please run:  gh auth login", file=sys.stderr); sys.exit(4)
"""


@pytest.fixture
def program(monkeypatch, tmp_path):
    (tmp_path / "gh.py").write_text(PROGRAM, encoding="utf-8")
    monkeypatch.setattr(github, "gh_program", lambda: [sys.executable, str(tmp_path / "gh.py")])


def test_what_gh_answers(program):
    assert github.ask("zip") == bytes(range(256))
    for path in ("gone", "missing"):
        with pytest.raises(github.NotOnGitHub):
            github.ask(path)
    with pytest.raises(ConfigError, match="rate limit"):
        github.ask("busy")
    with pytest.raises(ConfigError, match="gh auth login"):
        github.ask("login")


def test_gh_comes_from_the_path_and_never_from_the_current_folder(monkeypatch, tmp_path):
    name = "gh.exe" if sys.platform == "win32" else "gh"
    (tmp_path / "here").mkdir()
    (tmp_path / "bin").mkdir()
    for folder in ("here", "bin"):
        (tmp_path / folder / name).write_bytes(b"x")
        (tmp_path / folder / name).chmod(0o755)
    monkeypatch.chdir(tmp_path / "here")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ConfigError, match="--log"):
        github.gh_program()
    monkeypatch.setenv("PATH", github.os.pathsep.join([".", "", str(tmp_path / "bin")]))
    assert github.gh_program() == [str(tmp_path / "bin" / name)]
