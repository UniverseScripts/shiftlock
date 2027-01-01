"""The tools that shiftlock offers to AI assistants such as Claude Code, Codex and the ChatGPT desktop app.

An assistant works in the one project folder that was chosen when the server started. No tool takes a path, and no
tool can spend more than the amount that the user agreed to.
"""

from datetime import date
from pathlib import Path
from threading import Lock, Thread

from shiftlock.ai_map import HOW_TO, check_map, load_map
from shiftlock.command import shiftlock
from shiftlock.compare import Plan, compare, make_plan
from shiftlock.config import CONFIG_FILE, MAP_FILE, load_config
from shiftlock.errors import ConfigError, MissingKeyError
from shiftlock.mcp import Server, Tool
from shiftlock.report import RUNS, load_decision
from shiftlock.runner import Progress
from shiftlock.scan import find_models, scan_path
from shiftlock.summary import decision_summary, estimate_summary, map_summary, scan_summary

# Codex and the ChatGPT desktop app give up on a tool after 60 seconds: https://learn.chatgpt.com/docs/extend/mcp
WAIT_SECONDS = 45.0
SECONDS_TO_FINISH = 10.0
PLACES_SHOWN = 40

INSTRUCTIONS = (
    "shiftlock checks whether an app still works when an AI model that it uses is shut down or replaced. "
    "Start with find_retiring_models: it is free and makes no network calls. "
    "To see what depends on a model, call check_ai_map: it tells you how to write the map, then checks it. "
    "run_check sends the app's own logged requests to the model providers with the user's keys and costs money, so "
    "call estimate_check first, tell the user the worst-case cost and wait until they agree to an amount. "
    "When you report a check, give the verdict first, then what broke, then the change that shiftlock suggests."
)
SETUP = (
    "This project isn't set up for a check yet: {folder} has no shiftlock.yaml. In a terminal, in that folder:\n"
    f"  1. {shiftlock('init')} --from <current model>\n"
    f"  2. {shiftlock('import')} <requests.jsonl>, a file of logged requests in OpenAI's Batch or fine-tuning format"
)


class BackgroundCheck:
    """A check that goes on while the assistant does something else."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.progress = Progress()
        self.run_id: str | None = None
        self.error: Exception | None = None
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    @property
    def running(self) -> bool:
        return self.thread.is_alive()

    def _run(self) -> None:
        try:
            self.run_id = compare(self.plan, self.progress).run_id
        except Exception as error:
            self.error = error

    def answer(self) -> str:
        self.thread.join(WAIT_SECONDS)
        if self.running:
            calls = f"{self.progress.done} of {self.plan.estimate.calls} calls"
            return f"Still running: {calls} are done. Call get_check for the result, or stop_check to end it."
        if isinstance(self.error, MissingKeyError):
            raise MissingKeyError(
                f"{self.error}\nThe key belongs in this MCP server's settings or in the shell that starts the "
                "assistant, never in the chat."
            )
        if self.error:
            raise self.error
        return stored_check(self.run_id)


def stored_check(run_id: str | None = None) -> str:
    found_id, decision = load_decision(run_id)
    models = f"{decision['baseline']['model']} -> {decision['candidate']['model']}"
    when = decision["created_at"][:16].replace("T", " ")
    report = (RUNS / found_id / "report.html").resolve()
    return f"{models}, checked {when} UTC\n{decision_summary(decision)}\nReport: {report}"


def project_folder() -> Path:
    folder = Path.cwd()
    if Path.home().is_relative_to(folder) or folder == Path(folder.anchor):
        raise ConfigError(f"{folder} is not a project. Add --project <folder> to shiftlock's MCP settings.")
    return folder


class Assistant:
    def __init__(self) -> None:
        self._check: BackgroundCheck | None = None
        self._starting = Lock()
        self._closed = False

    @property
    def check(self) -> BackgroundCheck | None:
        """The latest one. If the next is being set up, this waits for it."""
        with self._starting:
            return self._check

    def find_retiring_models(self, days: int = 90) -> str:
        folder = project_folder()
        today = date.today()
        result = scan_path(Path())
        models = find_models(result.hits, today, days)
        return f"In {folder}:\n{scan_summary(result, models, today, days, PLACES_SHOWN)}"

    def check_ai_map(self) -> str:
        folder = project_folder()
        return map_summary(check_map(load_map(), folder)) if MAP_FILE.exists() else HOW_TO

    def estimate_check(self) -> str:
        plan = self._plan()
        config = plan.config
        limit = f"${config.max_cost_usd:g}" if config.max_cost_usd is not None else "none"
        return (
            f"{config.baseline.model} -> {config.candidate.model}\n{estimate_summary(plan)}\n"
            f"Cost limit in shiftlock.yaml: {limit}\n"
            "Ask the user which amount they agree to, then pass it to run_check."
        )

    def run_check(self, max_cost_usd: float) -> str:
        with self._starting:
            if not (self._check and self._check.running):
                plan = self._plan(max_cost_usd)
                plan.require_prices()
                if self._closed:
                    raise ConfigError("The assistant has gone, so no check starts.")
                self._check = BackgroundCheck(plan)
            check = self._check
        return check.answer()

    def get_check(self) -> str:
        if check := self.check:
            return check.answer()
        try:
            return stored_check()
        except FileNotFoundError:
            raise ConfigError("There is no check yet. Use estimate_check, then run_check.") from None

    def stop_check(self) -> str:
        check = self.check
        if not (check and check.running):
            return "No check is running."
        check.progress.stop = True
        return "Stopping. Calls that are already under way still finish; nothing more is sent. Then call get_check."

    def close(self) -> None:
        """The client has gone. Calls that are already under way get a moment, so that their answers are kept."""
        self._closed = True
        if check := self.check:
            check.progress.stop = True
            check.thread.join(SECONDS_TO_FINISH)

    def _plan(self, agreed_usd: float | None = None) -> Plan:
        if not CONFIG_FILE.exists():
            raise ConfigError(SETUP.format(folder=Path.cwd()))
        config = load_config(CONFIG_FILE)
        limits = [limit for limit in (agreed_usd, config.max_cost_usd) if limit is not None]
        return make_plan(config.model_copy(update={"max_cost_usd": min(limits, default=None)}))

    def tools(self) -> list[Tool]:
        return [
            Tool(
                "find_retiring_models",
                "Find retiring AI models",
                "Search this project's code for AI model names and show which ones are shut down, soon to be shut down "
                "or quietly answered by another model, with the date, the provider's replacement and every place in "
                "the code. Also names settings in the calls that the new model refuses, and what helps. Free, works "
                "offline.",
                self.find_retiring_models,
                {"days": {"type": "integer", "minimum": 1, "maximum": 730, "description": "Days ahead. Default 90."}},
            ),
            Tool(
                "check_ai_map",
                "Map what depends on the models",
                "Show every step in this project that asks an AI model for something, the fields that come back and "
                "what depends on each of them. You write the map as shiftlock-map.yaml: call this first to get the "
                "instructions, then again to have every line checked against the code. Free, works offline.",
                self.check_ai_map,
            ),
            Tool(
                "estimate_check",
                "Estimate a check",
                "Show what run_check would do in this project: both models, the number of calls and the worst-case "
                "cost. Free, works offline.",
                self.estimate_check,
            ),
            Tool(
                "run_check",
                "Check the new model",
                "Send this project's own logged requests to the old and the new model, compare the answers and return "
                "a go or no-go verdict with what broke. Costs money on the user's API keys: call estimate_check first "
                "and get the user's agreement to an amount. The old model's answers are kept on disk, so later checks "
                "still work after its shutdown. A long check goes on in the background: see get_check.",
                self.run_check,
                {
                    "max_cost_usd": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "The most this check may cost in US dollars, as agreed with the user.",
                    }
                },
                required=("max_cost_usd",),
                read_only=False,
                open_world=True,
                on_cancel=self.stop_check,
            ),
            Tool(
                "get_check",
                "Get the result",
                "Show the verdict of the latest check, or how far a running one is. Free.",
                self.get_check,
                on_cancel=self.stop_check,
            ),
            Tool(
                "stop_check",
                "Stop the check",
                "Stop the running check so that it sends and spends nothing more.",
                self.stop_check,
                read_only=False,
            ),
        ]


def assistant_server() -> Server:
    helper = Assistant()
    return Server(helper.tools(), INSTRUCTIONS, helper.close)
