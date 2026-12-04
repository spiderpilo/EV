"""Spoken-command layer for the coding subsystem.

Parsing is deterministic phrase matching (like EV's search/image triggers), so it never
depends on the small local LLM emitting a particular format. Everything EV says is built
from the validated report, not free-form model output.

    "create a new python project called telemetry dashboard and add a login page"
    "open the robot project"
    "have Claude add object tracking"
    "what exactly did Claude change?"      /   "why did you implement it this way?" (after a task)
"""
from __future__ import annotations

import difflib
import re
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

from ev.coding.models import TaskResult
from ev.coding.registry import RegistryError, slugify
from ev.coding.service import CodingError, CodingService

# Whisper sometimes hears "Claude" as one of these; only trusted in imperative phrasing.
_CLAUDE_LOOSE = r"(?:claude|cloud|claud|clawed)"
_QUESTION_WORDS = ("why", "what", "how", "which", "where", "when", "who", "is", "does", "did", "can", "could", "would")

_TYPE_WORDS = {
    "python": "python", "react": "react", "node": "node", "javascript": "node", "typescript": "node",
    "rust": "rust", "go": "go", "golang": "go", "cpp": "cpp", "c++": "cpp", "ros": "ros2", "ros2": "ros2",
}

_TYPES_RE = "|".join(re.escape(t) for t in sorted(_TYPE_WORDS, key=len, reverse=True))
# Flexible: "make a new project in my documents called my website", "start a new project", ...
_CREATE = re.compile(
    r"\b(?:create|make|start|set up|build|begin|get started on|kick off)\b.*?"
    rf"\b(?P<new>new\s+)?(?:(?:{_TYPES_RE})\s+)?(?:project|folder|directory|app|application|website)\b",
    re.I,
)
_NAME = re.compile(
    r"\b(?:called|named)\s+(?P<name>[\w\- .]+?)"
    r"(?:\s*(?:,|and|then|to|that|which|so|using|with)\s+(?P<task>.+))?\s*$",
    re.I,
)
# "I'd like to create a personal website using React": no "project"/"called", but clearly a build request.
_BUILD_THING = re.compile(
    r"\b(?:create|make|build)\s+(?:me\s+)?(?:a|an)\s+(?:[\w-]+\s+){0,3}?(?:website|web app|app|application|site)\b", re.I)
_LOCATION = re.compile(r"\b(?:in|inside|under|within)\s+(?:my\s+|the\s+)?documents?(?:\s+(?:folder|directory))?\b", re.I)
_TYPE_ANYWHERE = re.compile(rf"\b(?P<type>{_TYPES_RE})\b", re.I)
_QUESTION_START = re.compile(r"^(?:how|what|why|which|where|when|who|should|is|are|does|do)\b", re.I)
_NAME_PREFIX = re.compile(
    r"^(?:(?:let's|lets|just)\s+)?(?:call it|it's called|its called|name it|the name is|call the project|"
    r"it should be called|how about)\s+", re.I)
_CANCEL = {"cancel", "nevermind", "stop", "nothing", "no", "nope", "forget"}
_SELECT = re.compile(
    r"^(?P<verb>open|select|use|switch to|work on)\s+(?:the\s+)?(?P<name>[\w\- .]+?)\s+project$", re.I,
)
_TASK = re.compile(
    rf"^(?:hey\s+)?(?:(?:can|could) you\s+|please\s+)?(?:have|tell|ask|get|let|make)\s+{_CLAUDE_LOOSE}\s+(?:to\s+)?(?P<rest>.+)$",
    re.I,
)
_ASK_CLAUDE = re.compile(r"^(?:why|how|what|which|where|when|who)\b.*\bclaude\b", re.I)
_FOLLOWUP = re.compile(
    r"^(?:why did you|why'd you|why do you|what (?:exactly )?did you|what (?:exactly )?(?:changed|was changed)"
    r"|which files|how did you|how does (?:it|that) work|explain (?:what|why|how) you|walk me through)",
    re.I,
)

# "open my project" etc. belong to EV's existing project picker (ev/projects.py), not a project named "my".
_NOT_A_NAME = {"my", "a", "an", "the", "this", "that", "another", "new", "one", "your", "our", "some"}

_YES = {"yes", "yeah", "yep", "yup", "sure", "approve", "approved", "confirm", "confirmed", "proceed",
        "ok", "okay", "affirmative"}
_NO = {"no", "nope", "cancel", "stop", "don't", "dont", "negative", "deny", "denied", "abort"}


@dataclass
class CodingIntent:
    kind: str                     # create | select | task | question
    text: str = ""                # task or question text
    name: str = ""                # project name (create / select)
    project_type: str = "generic"
    open_editor: bool = False
    location: str = ""            # "documents" => create directly in ~/Documents


def is_affirmative(text: str) -> bool:
    """True only for a clear yes; any 'no'-ish word wins, and silence/noise is a no."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & _NO:
        return False
    return bool(words & _YES) or "go ahead" in text.lower() or "do it" in text.lower()


def name_from_speech(spoken: str) -> str:
    """'call it my website.' -> 'my-website'; '' if nothing usable."""
    cleaned = _NAME_PREFIX.sub("", spoken.strip().rstrip(".?!, "))
    try:
        return slugify(cleaned)
    except RegistryError:
        return ""


def is_cancel(text: str) -> bool:
    words = set(re.findall(r"[a-z']+", text.lower().replace("never mind", "nevermind")))
    return bool(words & _CANCEL)


def parse_coding_intent(text: str, followup: bool = False) -> CodingIntent | None:
    """Map an utterance to a coding intent, or None if it isn't one.

    `followup=True` means a coding task just ran, so "why did you..." refers to it.
    """
    cleaned = text.strip().rstrip(".?!, ")
    if not cleaned:
        return None

    if not _QUESTION_START.match(cleaned):
        m = _CREATE.search(cleaned)
        if m:
            stripped = " ".join(_LOCATION.sub("", cleaned).split())
            in_documents = stripped != " ".join(cleaned.split())
            nm = _NAME.search(stripped)
            if m.group("new") or nm:
                name, task = "", ""
                if nm:
                    task = (nm.group("task") or "").strip()
                    name = name_from_speech(nm.group("name"))
                tm = _TYPE_ANYWHERE.search(cleaned)
                ptype = _TYPE_WORDS.get(tm.group("type").lower(), "generic") if tm else "generic"
                return CodingIntent("create", text=task, name=name, project_type=ptype,
                                    location="documents" if in_documents else "")

        if _BUILD_THING.search(cleaned):
            tm = _TYPE_ANYWHERE.search(cleaned)
            ptype = _TYPE_WORDS.get(tm.group("type").lower(), "generic") if tm else "generic"
            in_documents = _LOCATION.search(cleaned) is not None
            # The whole request becomes the task; EV only needs to ask what to call the project.
            return CodingIntent("create", text=cleaned, project_type=ptype,
                                location="documents" if in_documents else "")

    m = _SELECT.match(cleaned)
    if m and m.group("name").strip().lower() not in _NOT_A_NAME:
        return CodingIntent("select", name=m.group("name").strip(),
                            open_editor=m.group("verb").lower() == "open")

    m = _TASK.match(cleaned)
    if m:
        rest = m.group("rest").strip()
        first = rest.split(None, 1)[0].lower()
        kind = "question" if first in _QUESTION_WORDS else "task"
        return CodingIntent(kind, text=rest)

    if _ASK_CLAUDE.match(cleaned):
        return CodingIntent("question", text=cleaned)

    if followup and _FOLLOWUP.match(cleaned):
        return CodingIntent("question", text=cleaned)
    return None


# --------------------------------------------------------------------------- #
#  Spoken summaries (deterministic, built from the validated report)           #
# --------------------------------------------------------------------------- #

def _clip(text: str, limit: int = 350) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > limit * 0.4 else cut.rsplit(" ", 1)[0] + "..."


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def spoken_task_summary(result: TaskResult) -> str:
    r = result.report
    lead = {"success": "Done.", "partial": "Claude finished part of it.",
            "failed": "Claude couldn't complete it."}[r.status]
    parts = [lead, _clip(r.summary)]

    counts = [_n(len(x), label) for x, label in
              ((r.files_created, "file created"), (r.files_modified, "file modified"),
               (r.files_deleted, "file deleted")) if x]
    if counts:
        parts.append(", ".join(counts).capitalize() + ".")
    parts.append({"passed": "Tests passed.", "failed": "Tests failed.", "partial": "Some tests failed.",
                  "not_run": "No tests were run."}[r.tests.status])
    if r.warnings or r.errors:
        parts.append(f"There {'is' if len(r.warnings) + len(r.errors) == 1 else 'are'} "
                     f"{_n(len(r.warnings) + len(r.errors), 'warning')} in the full report.")
    parts.append("The full report is in the terminal. Ask what changed or why for details.")
    return " ".join(parts)


def spoken_answer(result: TaskResult) -> str:
    return _clip(result.answer.answer, 600) + " The full explanation is in the terminal."


def spoken_failure(result: TaskResult) -> str:
    kind = result.error_kind
    if kind == "blocked":
        return "I can't do that. " + _clip("; ".join(result.violations) or result.error or "", 200)
    if kind == "timeout":
        return "Claude took too long, so I stopped it. Some files may be partly changed."
    if kind == "cli_missing":
        return "I can't find the Claude command line tool on this computer."
    if kind == "malformed":
        return "Claude's answer wasn't in the format I expected. I saved the raw output for debugging."
    if kind == "policy_violation":
        return "It finished, but something looks off: " + _clip(result.violations[0] if result.violations else "", 200) \
            + " Please review the changes."
    return "Claude ran into a problem. " + _clip(result.error or "", 200)


# --------------------------------------------------------------------------- #
#  Handler                                                                     #
# --------------------------------------------------------------------------- #

class CodingVoice:
    def __init__(
        self,
        service: CodingService,
        speak: Callable[[str], None],
        confirm: Callable[[str], bool],
        show: Callable[[str], None] = print,
        open_editor: Callable[[str], None] | None = None,
        listen: Callable[[str], str] | None = None,
        followup_window_sec: float = 900,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.service = service
        self._speak = speak
        self._confirm = confirm
        self._show = show
        self._open_editor = open_editor
        self._listen = listen          # speak a prompt, return the owner's transcribed reply ("" if none)
        self._window = followup_window_sec
        self._clock = clock
        self._last_task_at: float | None = None

    @property
    def followup_active(self) -> bool:
        return self._last_task_at is not None and self._clock() - self._last_task_at < self._window

    def handle(self, intent: CodingIntent) -> str:
        """Run an intent, speaking as it goes. Returns the final spoken line (for logging)."""
        try:
            if intent.kind == "create":
                return self._create(intent)
            if intent.kind == "select":
                return self._select(intent)
            if intent.kind == "task":
                return self._task(intent.text)
            return self._question(intent.text)
        except (CodingError, RegistryError) as e:
            return self._say(str(e))

    def confirm_task(self, text: str) -> CodingIntent | None:
        """For requests that only sound like project work: check before letting Claude edit files."""
        project = self.service.selected_project_or_none()
        if project is None:
            self._say("That sounds like work on one of your projects. Say open, then the project's name, and ask again.")
            return None
        if not self._confirm(f"Should I have Claude do that in {project.name}?"):
            self._say("Okay. To switch, say open, then the project's name.")
            return None
        return CodingIntent("task", text=text)

    def _say(self, text: str) -> str:
        self._speak(text)
        return text

    # -- intents ----------------------------------------------------------- #

    def _create(self, intent: CodingIntent) -> str:
        name = intent.name
        if not name:
            answer = self._ask("Sure. What should I call the project?")
            if answer is None:
                return self._say("Tell me a name, for example: create a project called my website.")
            name = "" if is_cancel(answer) else name_from_speech(answer)
            if not name:
                return self._say("Okay, never mind.")

        root = Path.home() / "Documents" if intent.location == "documents" else None
        project, _ = self.service.create_project(
            name, project_type=intent.project_type, description="Created by voice through EV", root=root,
        )
        self._show(f"[CODING] Created {project.key} at {project.path}")

        task = intent.text
        if not task:
            prompt = f"Created the project {project.name}. What would you like Claude to build?"
            answer = self._ask(prompt)
            if answer is None:
                return self._say(f"Created the project {project.name}. Tell me what you want Claude to build.")
            if not answer or is_cancel(answer):
                return self._say("Okay, it's ready whenever you are.")
            task = answer
        else:
            self._say(f"Created the project {project.name}.")
        return self._task(task)

    def _ask(self, prompt: str) -> str | None:
        """Speak a question and return the reply; None if voice dialogue isn't available."""
        if self._listen is None:
            return None
        return self._listen(prompt).strip()

    def _select(self, intent: CodingIntent) -> str:
        project = self._find_project(intent.name)
        if project is None:
            names = ", ".join(p.key for p in self.service.list_projects()) or "none registered"
            return self._say(f"I couldn't find a project called {intent.name}. I know: {names}.")
        self.service.select_project(project.key)
        if intent.open_editor and self._open_editor:
            self._open_editor(project.path)
        return self._say(f"Selected {project.name}.")

    def _task(self, text: str) -> str:
        project = self.service.selected_project()
        if project is None:
            return self._say("No project is selected. Say open, then a project name, or ask me to create one.")

        self._say(f"On it. I'm handing this to Claude in {project.name}. That can take a few minutes.")
        result = self.service.run_task(text)

        if result.error_kind == "needs_approval":
            wants = ", ".join(self._describe(a) for a in result.approvals_needed)
            if not self._confirm(f"This needs your approval: {wants}. Say yes to allow it, or no to cancel."):
                return self._say("Okay, cancelled.")
            self._say("Approved. Working on it.")
            result = self.service.run_task(text, approvals=result.approvals_needed)

        return self._finish(result)

    def _question(self, text: str) -> str:
        if self.service.selected_project() is None:
            return self._say("No project is selected, so I don't know which one you mean.")
        self._say("Let me ask Claude to look into that.")
        return self._finish(self.service.ask_question(text))

    # -- helpers ----------------------------------------------------------- #

    def _finish(self, result: TaskResult) -> str:
        from ev.coding.render import render_result
        self._show(render_result(result))
        if result.error_kind and result.report is None and result.answer is None:
            return self._say(spoken_failure(result))
        if result.kind == "task":
            self._last_task_at = self._clock()
        if result.error_kind == "policy_violation":
            return self._say(spoken_failure(result))
        return self._say(spoken_task_summary(result) if result.report else spoken_answer(result))

    def _find_project(self, spoken: str):
        for attempt in (0, 1):
            try:
                return self.service.registry.get_project(spoken)
            except RegistryError:
                pass
            keys = [p.key for p in self.service.list_projects()]
            close = difflib.get_close_matches(slugify_safe(spoken), keys, n=1, cutoff=0.6)
            if close:
                return self.service.registry.get_project(close[0])
            if attempt == 0:  # registry may simply be empty on first use
                _try_discover(self.service)
        return None

    def _describe(self, category_id: str) -> str:
        policy = getattr(self.service.agent, "policy", None)
        for c in getattr(policy, "categories", ()):
            if c.id == category_id:
                return c.description.lower()
        return category_id


def slugify_safe(text: str) -> str:
    try:
        return slugify(text)
    except RegistryError:
        return text.lower()


def _try_discover(service: CodingService) -> None:
    try:
        service.discover_projects()
    except RegistryError:
        pass
