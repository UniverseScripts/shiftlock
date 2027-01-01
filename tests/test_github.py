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

    def run(
        self,
        workflow,
        days_ago,
        log,
        conclusion="success",
        branch="main",
        event="schedule",
        status="completed",
        by="me",
        source="me/app",
    ):
        number = len(self.runs) + 1
        day = TODAY - dt.timedelta(days=days_ago)
        url = f"https://github.com/me/app/actions/runs/{number}"
        about = {"id": number, "created_at": f"{day}T06:00:00Z", "conclusion": conclusion, "html_url": url}
        about |= {"workflow": workflow, "head_branch": branch, "event": event, "status": status}
        about |= {"actor": {"login": by}, "head_repository": source and {"full_name": source}}
        self.runs.append(about | {"repository": {"full_name": "me/app"}})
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
        size, page = int(wanted.get("per_page", 30)), int(wanted.get("page", 1))
        here = slice(size * (page - 1), size * page)
        if address.path == "repos/me/app/actions/workflows":
            return json.dumps({"total_count": len(self.workflows), "workflows": self.workflows[here]}).encode()
        if found := re.fullmatch(r"repos/me/app/actions/workflows/(\d+)/runs", address.path):
            runs = [run for run in self.runs if run["workflow"] == int(found[1])]
            for filtered, name in {"branch": "head_branch", "status": "status", "event": "event"}.items():
                runs = [run for run in runs if run[name] == wanted.get(filtered, run[name])]
            runs.sort(key=lambda run: run["created_at"], reverse=True)
            # GitHub shows no more than the newest 1,000.
            return json.dumps({"total_count": len(runs), "workflow_runs": runs[:1000][here]}).encode()
        if (found := re.fullmatch(r"repos/me/app/actions/runs/(\d+)/logs", address.path)) and self.logs[int(found[1])]:
            if isinstance(self.logs[int(found[1])], Exception):
                raise self.logs[int(found[1])]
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
    assert (digest.workflow, digest.run.day, digest.run.succeeded) == ("Digest", TODAY, True)
    assert (digest.report.state, tests.report.state) == (State.REFUSED, State.NO_AI)


def test_since_when(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(80):
        fake.run(1, days_ago, GONE if days_ago <= 69 else "Saved 3 articles")
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=69)
    assert [run.day for run, _ in digest.before] == [TODAY - dt.timedelta(days=day) for day in range(70, 77)]
    assert len([path for path in fake.asked if path.endswith("/logs")]) <= 22


def test_since_when_if_older_logs_are_gone(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(60):
        fake.run(1, days_ago, GONE if days_ago <= 30 else None)
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=30)
    assert digest.before == []


def test_since_when_if_it_never_worked(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(5):
        fake.run(1, days_ago, GONE)
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=4)
    assert digest.before == []


def test_a_single_run(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE)
    (digest,) = github.last_runs("me/app")
    assert (digest.first_refused.day, digest.before) == (TODAY, [])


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
    assert [run.id for run, _ in digest.before] == list(range(refused + 1, min(refused + 8, 51)))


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
    assert (digest.run.id, digest.first_refused.id, digest.before[0][0].id) == (1, 4, 5)


def test_runs_that_say_nothing_about_the_app(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 3, GONE)
    fake.run(1, 2, "x", branch="try-something")
    fake.run(1, 1, "x", event="pull_request")
    fake.run(1, 0, "x", conclusion="cancelled")
    fake.run(1, 0, "x", conclusion=None, status="in_progress")
    (digest,) = github.last_runs("me/app")
    assert digest.run.day == TODAY - dt.timedelta(days=3)


ANSWERED = 'HTTP Request: POST https://api.openai.com/v1/responses "HTTP/1.1 200 OK"'
NO_KEY = "##[group]Run python digest.py\nenv:\n  OPENAI_API_KEY: \n##[endgroup]"


@pytest.mark.parametrize(
    ("event", "branch"), [("pull_request", "better-digest"), ("release", "v1.0"), ("push", "v1.0"), ("issues", "main")]
)
def test_what_starts_a_workflow_that_never_runs_on_the_default_branch(fake, event, branch):
    fake.workflow(1, "Review")
    fake.run(1, 0, GONE, event=event, branch=branch)
    fake.run(1, 1, GONE, event=event, branch=branch)
    fake.run(1, 2, ANSWERED, event=event, branch=branch)
    (review,) = github.last_runs("me/app")
    assert (review.run.id, review.report.state) == (1, State.REFUSED)
    assert (review.first_refused.id, review.before[0][0].id) == (2, 3)


@pytest.mark.parametrize("event", ["pull_request", "pull_request_review", "pull_request_review_comment"])
@pytest.mark.parametrize("who", [{"source": "you/app"}, {"source": None}, {"by": "dependabot[bot]"}])
def test_runs_that_github_starts_without_your_keys(fake, event, who):
    fake.workflow(1, "Review")
    fake.workflow(2, "Only from outside")
    fake.run(1, 0, NO_KEY, event=event, branch="x", **who)
    fake.run(1, 1, ANSWERED, event=event, branch="better-digest")
    fake.run(2, 0, NO_KEY, event=event, branch="x", **who)
    review, outside = github.last_runs("me/app")
    assert (review.run.id, review.report.state) == (2, State.ANSWERED)
    assert outside.run is None


def test_a_push_by_dependabot_has_no_keys_but_its_schedule_has(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, NO_KEY, event="push", by="dependabot[bot]")
    fake.run(1, 1, GONE, event="schedule", by="dependabot[bot]")
    (digest,) = github.last_runs("me/app")
    assert (digest.run.id, digest.report.state) == (2, State.REFUSED)


def test_a_pull_request_from_outside_that_gets_the_keys(fake):
    fake.workflow(1, "Review")
    fake.run(1, 0, GONE, event="pull_request_target", branch="x", source="you/app")
    (review,) = github.last_runs("me/app")
    assert review.report.state is State.REFUSED


def test_a_newer_run_that_skips_the_ai(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, "Deployed", event="push")
    fake.run(1, 1, GONE)
    fake.run(1, 2, "Deployed", event="push")
    fake.run(1, 3, GONE)
    fake.run(1, 4, ANSWERED)
    (digest,) = github.last_runs("me/app")
    assert (digest.run.id, digest.report.state) == (2, State.REFUSED)
    assert (digest.first_refused.id, digest.before[0][0].id) == (4, 5)


def test_a_key_in_the_newest_run_and_the_refusal_in_another(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, "env:\n  OPENAI_API_KEY: ***", event="push")
    fake.run(1, 1, GONE)
    (digest,) = github.last_runs("me/app")
    assert digest.report.state is State.REFUSED


def test_the_default_branch_counts_more_than_an_attempt_on_another(fake):
    fake.workflow(1, "Tests")
    fake.run(1, 0, GONE, event="pull_request", branch="try-something")
    fake.run(1, 3, ANSWERED, event="push")
    (tests,) = github.last_runs("me/app")
    assert (tests.run.id, tests.report.state) == (2, State.ANSWERED)


def test_hundreds_of_skipped_runs_on_top(fake):
    fake.workflow(1, "Answer if somebody writes @bot")
    for number in range(350):
        fake.run(1, number / 24, None, event="issue_comment", conclusion="skipped")
    fake.run(1, 20, GONE, event="issue_comment")
    (bot,) = github.last_runs("me/app")
    assert bot.report.state is State.REFUSED


def test_more_than_a_hundred_workflows(fake):
    for number in range(1, 121):
        fake.workflow(number, f"Job {number}")
    fake.run(115, 0, GONE)
    runs = github.last_runs("me/app")
    assert len(runs) == 120
    assert [item.workflow for item in runs if item.report] == ["Job 115"]


def test_a_workflow_that_github_has_switched_off(fake):
    fake.workflow(1, "Digest", state="disabled_inactivity")
    fake.run(1, 12, ANSWERED)
    (digest,) = github.last_runs("me/app")
    assert (digest.report.state, digest.is_off) == (State.ANSWERED, True)


def test_an_ai_that_is_asked_only_in_some_runs(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(85):
        fake.run(1, days_ago, "Nothing new today" if days_ago % 7 else GONE if days_ago <= 63 else ANSWERED)
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=63)
    assert [(TODAY - run.day).days for run, _ in digest.before] == [70]


@pytest.mark.parametrize("others", ["Nothing new today", "env:\n  OPENAI_API_KEY: ***"])
def test_an_ai_that_is_asked_only_in_some_runs_and_no_word_about_its_answers(fake, others):
    fake.workflow(1, "Digest")
    for days_ago in range(85):
        fake.run(1, days_ago, GONE if days_ago % 4 == 0 and days_ago <= 60 else others)
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=60)
    said = "  Refused since 2026-11-01 or earlier. Not every run asks the AI, so the ones before don't tell\n"
    assert said in health().output


def test_a_job_that_runs_four_times_a_day_and_asks_its_ai_once(fake):
    fake.workflow(1, "Digest")
    for number in range(360):
        fake.run(1, number / 4, "Nothing new" if number % 4 else GONE if number <= 276 else ANSWERED)
    (digest,) = github.last_runs("me/app")
    assert (digest.first_refused.id, [run.id for run, _ in digest.before]) == (277, [281])


def test_the_number_of_logs_has_a_limit(fake):
    fake.workflow(1, "Every hour")
    for number in range(900):
        fake.run(1, number / 24, "Nothing new" if number % 7 else GONE)
    assert "or earlier. Not every run asks the AI" in health().output
    assert len([path for path in fake.asked if path.endswith("/logs")]) < 100


def test_a_second_ai_that_still_answered(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(70):
        fake.run(1, days_ago, GONE if days_ago <= 11 else f"{GONE}\n{ANSWERED}")
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=11)
    assert [(run.id, report.state) for run, report in digest.before] == [(13, State.UNCLEAR)]


def test_runs_of_another_kind_don_t_count_for_the_date(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(30):
        fake.run(1, days_ago, GONE if days_ago <= 20 else ANSWERED)
        fake.run(1, days_ago, ANSWERED, event="pull_request", branch="x")
    (digest,) = github.last_runs("me/app")
    assert digest.first_refused.day == TODAY - dt.timedelta(days=20)


def test_a_log_that_github_can_t_give(fake):
    fake.workflow(1, "Digest")
    fake.workflow(2, "Weekly report")
    fake.run(1, 0, GONE)
    fake.run(2, 0, ConfigError("Server Error (HTTP 502)"))
    digest, weekly = github.last_runs("me/app")
    assert digest.report.state is State.REFUSED
    assert (weekly.report, weekly.problem) == (None, "Server Error (HTTP 502)")


def test_a_list_of_runs_that_github_can_t_give(fake):
    fake.workflow(1, "Digest")
    fake.workflow(2, "Weekly report")
    fake.run(1, 0, GONE)
    answer = fake.answer

    def with_trouble(path):
        if "workflows/2/runs" in path or "event=" in path:
            raise ConfigError("Server Error (HTTP 502)")
        return answer(path)

    fake.answer = with_trouble
    digest, weekly = github.last_runs("me/app")
    assert (digest.report.state, digest.first_refused) == (State.REFUSED, None)
    assert (weekly.run, weekly.problem) == (None, "Server Error (HTTP 502)")


def test_older_logs_that_github_can_t_give(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(20):
        fake.run(1, days_ago, GONE if days_ago <= 9 else ConfigError("Server Error (HTTP 502)"))
    (digest,) = github.last_runs("me/app")
    assert (digest.first_refused.day, digest.before) == (TODAY - dt.timedelta(days=9), [])


def test_an_answer_that_is_no_log(monkeypatch, fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE)
    answer = fake.answer
    monkeypatch.setattr(github, "ask", lambda path: b"PK" if path.endswith("/logs") else answer(path))
    (digest,) = github.last_runs("me/app")
    assert "no log" in digest.problem


def test_the_name_of_the_default_branch_can_hold_anything(monkeypatch, fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, ANSWERED, branch="x")
    fake.run(1, 1, GONE, branch="main&event=push#1+2")
    answer = fake.answer
    branch = json.dumps({"default_branch": "main&event=push#1+2"}).encode()
    monkeypatch.setattr(github, "ask", lambda path: branch if path == "repos/me/app" else answer(path))
    (digest,) = github.last_runs("me/app")
    assert (digest.run.id, digest.report.state) == (2, State.REFUSED)


def test_a_run_that_failed_is_read_too(fake):
    fake.workflow(1, "Digest")
    fake.run(1, 0, GONE, conclusion="failure")
    (digest,) = github.last_runs("me/app")
    assert (digest.run.succeeded, digest.report.state) == (False, State.REFUSED)


def test_workflows_without_a_run_that_counts(fake):
    fake.workflow(1, "Old digest", state="disabled_manually")
    fake.workflow(2, "CodeQL", path="dynamic/github-code-scanning/codeql")
    fake.workflow(3, "Never ran")
    fake.workflow(4, "Removed", state="deleted")
    fake.workflow(5, "Copied", state="disabled_fork")
    for number in (1, 2, 4, 5):
        fake.run(number, 0, GONE)
    off, never, copied = github.last_runs("me/app")
    assert (off.workflow, off.run, off.is_off) == ("Old digest", None, True)
    assert (never.workflow, never.run, never.is_off) == ("Never ran", None, False)
    assert (copied.workflow, copied.run, copied.is_off) == ("Copied", None, True)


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
  Refused since 2026-10-23. The 5 runs before, up to 2026-10-22, had no refusal
  GitHub shows the run of 2026-12-31 as successful: https://github.com/me/app/actions/runs/3

Weekly report: the log doesn't say whether the AI answered. The job has a key for it (GEMINI_API_KEY)
  GitHub shows the run of 2026-12-28 as successful: https://github.com/me/app/actions/runs/2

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
  GitHub shows the run of 2026-12-31 as successful: https://github.com/me/app/actions/runs/1

Next: shiftlock init --from gpt-4-turbo
Let a job fail when its AI is refused. Then GitHub shows it as failed
"""
    )


def test_what_the_command_says_if_older_logs_are_gone(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(40):
        fake.run(1, days_ago, GONE if days_ago <= 30 else None, conclusion="failure")
    output = health().output
    assert "Refused since 2026-12-01 or earlier. shiftlock read no older log" in output
    assert "GitHub shows the run of 2026-12-31 as failed" in output
    assert "Let a job fail" not in output


def test_what_the_command_says_if_it_never_worked(fake):
    fake.workflow(1, "Digest")
    for days_ago in range(4):
        fake.run(1, days_ago, GONE)
    assert "Refused since 2026-12-28 or earlier. shiftlock read no older log" in health().output


def test_what_the_command_says_if_github_shows_only_the_newest_runs(fake):
    fake.workflow(1, "Every 15 minutes")
    for number in range(1100):
        fake.run(1, number / 96, GONE)
    assert "Refused since 2026-12-21 or earlier. shiftlock read no older log" in health().output


@pytest.mark.parametrize(
    ("before", "said"),
    [
        (ANSWERED, "the AI answered once, and no call was refused"),
        (f"{GONE}\n{ANSWERED}", "some calls are refused, and the AI answered once"),
        (NO_KEY, "the key for the AI is empty (OPENAI_API_KEY). If the job needs it, its AI step doesn't work"),
    ],
)
def test_what_the_command_says_about_the_run_before(fake, before, said):
    fake.workflow(1, "Digest")
    for days_ago in range(20):
        fake.run(1, days_ago, GONE if days_ago <= 9 else before)
    assert f"  Refused since 2026-12-22. Before that, on 2026-12-21: {said}\n" in health().output


def test_what_the_command_says_about_workflows_that_it_can_t_judge(fake):
    fake.workflow(1, "Digest", state="disabled_inactivity")
    fake.workflow(2, "Weekly report")
    fake.workflow(3, "Release")
    fake.workflow(4, "Old digest", state="disabled_manually")
    fake.workflow(5, "Monthly report")
    fake.workflow(6, "Yearly report", state="disabled_inactivity")
    fake.run(1, 12, ANSWERED)
    fake.run(2, 0, ConfigError("GitHub's program gh says: Server Error (HTTP 502)"))
    fake.run(5, 0, ConfigError("GitHub's program gh says: Server Error (HTTP 502)"))
    fake.run(6, 200, None)
    result = health()
    assert result.exit_code == ExitCode.INCONCLUSIVE
    assert (
        result.stdout
        == """\
Digest: the AI answered once, and no call was refused
  GitHub shows the run of 2026-12-19 as successful: https://github.com/me/app/actions/runs/1
  GitHub has switched this workflow off since then, as it does if nothing happens in a repository for 60 days

Couldn't be read: Weekly report, Monthly report. GitHub's program gh says: Server Error (HTTP 502)
No log any more: Yearly report (last run on 2026-06-14, then switched off by GitHub)
No run to read: Release
Switched off: Old digest

To switch a workflow on again: gh workflow enable
"""
    )


@pytest.mark.parametrize(
    ("log", "others", "code"),
    [
        (ANSWERED, [], ExitCode.INCONCLUSIVE),
        (GONE, [ANSWERED], ExitCode.NO_GO),
        ("All tests passed", [ANSWERED], ExitCode.GO),
    ],
)
def test_exit_codes_if_github_has_switched_a_workflow_off(fake, log, others, code):
    fake.workflow(1, "Digest", state="disabled_inactivity")
    fake.run(1, 12, log)
    for number, other in enumerate(others, 2):
        fake.workflow(number, f"Job {number}")
        fake.run(number, 0, other)
    assert health().exit_code == code


@pytest.mark.parametrize(
    ("logs", "code"),
    [
        (["the AI answered"], ExitCode.GO),
        (["the AI answered", "never ran"], ExitCode.GO),
        (["the AI answered", ConfigError("HTTP 502")], ExitCode.INCONCLUSIVE),
        ([GONE, ConfigError("HTTP 502")], ExitCode.NO_GO),
        ([ConfigError("HTTP 502")], ExitCode.INCONCLUSIVE),
        (["the AI answered", "All tests passed"], ExitCode.GO),
        (["the AI answered", "  OPENAI_API_KEY: ***"], ExitCode.INCONCLUSIVE),
        (["the AI answered", None], ExitCode.INCONCLUSIVE),
        (["All tests passed"], ExitCode.INCONCLUSIVE),
        (["the AI answered", GONE], ExitCode.NO_GO),
        ([], ExitCode.INCONCLUSIVE),
    ],
)
def test_exit_codes(fake, logs, code):
    for number, log in enumerate(logs, 1):
        fake.workflow(number, f"Job {number}")
        if log != "never ran":
            fake.run(number, 0, ANSWERED if log == "the AI answered" else log)
    assert health().exit_code == code


def test_a_repository_without_workflows(fake):
    assert "no workflow" in health().output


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
    with pytest.raises(ConfigError, match=r"^GitHub's program gh says: To get started .* gh auth login$"):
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
