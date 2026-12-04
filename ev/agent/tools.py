"""EV's hands: everything the model can do besides talk."""
from __future__ import annotations

import difflib
import os
import re
import shlex
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from ev import config as cfg
from ev.agent.safety import SAFE_BIN, SHELL_SAFETY, only_looks, why_confirm_command, why_confirm_read, why_confirm_write
from ev.codex import CodexError
from ev.coding.registry import RegistryError, slugify
from ev.coding.render import render_result
from ev.coding.runner import SubprocessRunner
from ev.coding.service import CodingError, CodingService
from ev.coding.snippet import SnippetError, write_code
from ev.coding.voice import spoken_failure
from ev.image.generator import ImageGenerator
from ev.search.chatgpt import ask_chatgpt
from ev.shell.executor import is_gui_command, run_command as launch

_MAX_OUTPUT = 6000          # characters of a result the model gets to see
_CODE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".c", ".h", ".cpp", ".hpp", ".cc", ".ino", ".rs", ".go", ".java",
                  ".kt", ".swift", ".rb", ".php", ".cs", ".sh", ".bash", ".sql", ".html", ".css", ".vue", ".lua", ".m"}
_APPS = {"chrome": "google-chrome", "google chrome": "google-chrome", "browser": "google-chrome", "vs code": "code",
         "vscode": "code", "visual studio code": "code", "files": "nautilus", "file manager": "nautilus"}


@dataclass
class Frontend:
    """How tools reach Piolo. Voice mode and EV-terminal each provide their own."""
    note: Callable[[str], None]                 # progress detail, printed
    say: Callable[[str], None]                  # something EV says before a slow tool
    confirm: Callable[[str], bool]
    show_code: Callable[[str], None]
    show_image: Callable[[str], None]
    local_display: bool = True


class ToolError(Exception):
    """Told to the model so it can try something else."""


class Declined(Exception):
    """Piolo said no. EV has to stop and talk to him instead of looking for another way."""


@dataclass
class Tool:
    """What the model is told about a tool. The work is done by Toolbox._do_<name>."""
    name: str
    description: str
    required: dict[str, str]
    optional: dict[str, str] = field(default_factory=dict)


TOOLS = [
    Tool("run_command", "Run a bash command on this computer and get its output. Use it to look around (ls, find, "
          "grep, df, ps), to move, copy or delete files, for git, and to install things. Keep commands simple: use "
          "wildcards (mv ~/a/*.pdf ~/b/) rather than find -exec.",
          {"command": "The bash command"}, {"folder": "Folder to run it in"}),
    Tool("read_file", "Read a text file.", {"path": "File path"},
          {"start_line": "Line to start from, for long files"}),
    Tool("write_file", "Create a text file, or replace everything in one. For notes, lists and documents, not code.",
          {"path": "File path", "content": "The complete contents"}),
    Tool("edit_file", "Replace one piece of text in a file. Read the file first.",
          {"path": "File path", "old_text": "Text exactly as it is in the file now", "new_text": "What to put there"}),
    Tool("open_on_screen", "Open a website, app, file or folder on this computer's screen.",
          {"target": "A URL, app name, file, folder or project",
           "app": "The app he wants it opened with (VS Code is code). Empty for the usual one"}),
    Tool("ask_chatgpt", "Ask ChatGPT, which searches the live web, for anything factual or current.",
          {"question": "A complete question that makes sense without this conversation"}),
    Tool("draw_image", "Have ChatGPT draw a picture and show it to Piolo.", {"description": "What to draw"}),
    Tool("ask_claude_to_code", "Have Claude write or change a script, sketch or piece of code. Piolo sees it directly.",
          {"request": "Everything Claude needs to know about what the code should do",
           "save_to": "The file to save it in, if he wants a file. Empty to only show it"}),
    Tool("claude_work_on_project", "Have the Claude coding agent work inside a project folder: build features, fix "
          "bugs, run tests, or answer questions about the code. Takes a few minutes.",
          {"project": "Project name or folder", "task": "What to do, in detail"},
          {"mode": "change (default), question (read-only), or create (make a new project first)"}),
]


def describe_tools() -> str:
    lines = []
    for t in TOOLS:
        lines.append(f"- {t.name}: {t.description}")
        lines += [f"    {k}: {v}" for k, v in t.required.items()]
        lines += [f"    {k} (optional): {v}" for k, v in t.optional.items()]
    return "\n".join(lines)


class Toolbox:
    def __init__(self, frontend: Frontend, coding: CodingService, *, image_gen: ImageGenerator | None = None,
                 cwd: Path | None = None, runner=None, backup_dir: Path | None = None, confirm: str | None = None):
        self._front = frontend
        self._coding = coding
        self._image_gen = image_gen or ImageGenerator()
        self.cwd = cwd or Path.home()
        self._runner = runner or SubprocessRunner()
        self._backup_dir = backup_dir or cfg.BACKUP_DIR
        self._confirm_mode = confirm or cfg.CONFIRM_ACTIONS
        self._last_code = ""
        self._web_text = False

    def note(self, text: str) -> None:
        self._front.note(text)

    def say(self, text: str) -> None:
        self._front.say(text)

    def start_turn(self) -> None:
        self._web_text = False

    def call(self, name: str, arguments: dict) -> tuple[bool, str]:
        """Run one tool. Returns whether it worked and text for the model. Raises Declined if Piolo says no."""
        method = getattr(self, f"_do_{name}", None)
        if method is None:
            return False, f"There is no tool called {name}."
        try:
            result = method(**{k: v if isinstance(v, str) else str(v) for k, v in arguments.items() if v is not None})
        except ToolError as e:
            return False, str(e)
        except TypeError as e:
            return False, f"Wrong arguments for {name}: {str(e).split(') ', 1)[-1]}"
        except (OSError, UnicodeError, ValueError, CodingError, RegistryError) as e:
            return False, str(e)
        if len(result) > _MAX_OUTPUT:
            result = result[:_MAX_OUTPUT] + f"\n... (cut off, {len(result) - _MAX_OUTPUT} more characters)"
        return True, result

    # -- computer ----------------------------------------------------------- #

    def _do_run_command(self, command: str, folder: str = "") -> str:
        where = self._path(folder) if folder else self.cwd
        if not where.is_dir():
            raise ToolError(f"{where} is not a folder")
        why = why_confirm_command(command)
        if why is None and self._web_text and not only_looks(command):
            why = "it comes right after reading something from the internet"
        self._check(f"run `{command}`", why, looks_only=only_looks(command))
        self._front.note(f"running: {command}")
        if is_gui_command(command):
            self._need_screen()
            return launch(command)[1]
        result = self._runner.run(["bash", "-c", SHELL_SAFETY + command], cwd=str(where), env=_shell_env(), stdin="",
                                  timeout=cfg.COMMAND_TIMEOUT_SEC)
        if result.timed_out:
            raise ToolError(f"stopped after {cfg.COMMAND_TIMEOUT_SEC} seconds. Output so far:\n{result.stdout}")
        output = "\n".join(s.strip("\n") for s in (result.stdout, result.stderr) if s.strip())
        if result.exit_code:
            raise ToolError(f"exit code {result.exit_code}. {output or 'No output.'}")
        return output or "(it worked; there was no output)"

    def _do_read_file(self, path: str, start_line: str = "1") -> str:
        p = self._path(path)
        if p.is_dir():
            return "\n".join(sorted(c.name + ("/" if c.is_dir() else "") for c in p.iterdir())) or "(empty folder)"
        self._must_exist(p)
        self._check(f"read {p}", why_confirm_read(p.resolve()), looks_only=True)
        self._front.note(f"reading: {p}")
        data = p.read_bytes()
        if b"\0" in data[:4096]:
            raise ToolError(f"{p.name} isn't a text file ({len(data)} bytes). Try run_command with a suitable program, "
                            "such as pdftotext for a PDF")
        lines = data.decode("utf-8", errors="replace").splitlines()
        first = max(int(float(start_line or 1)), 1)
        text = "\n".join(lines[first - 1:])
        if len(text) > _MAX_OUTPUT:
            shown = text[:_MAX_OUTPUT - 200].rsplit("\n", 1)[0]
            return f"{shown}\n... ({len(lines)} lines in total; continue with start_line {first + shown.count(chr(10)) + 1})"
        return text or "(empty file)"

    def _do_write_file(self, path: str, content: str) -> str:
        p = self._path(path)
        self._no_code(p)
        self._write(p, content)
        return f"Saved {p}. It now contains:\n{p.read_text()[:500]}"

    def _do_edit_file(self, path: str, old_text: str, new_text: str) -> str:
        p = self._path(path)
        self._must_exist(p)
        self._no_code(p)
        text = p.read_text()
        found = text.count(old_text) if old_text else 0
        if found != 1:
            raise ToolError(f"old_text appears {found} times in {p.name}; it must match exactly once. Read the file again")
        self._write(p, text.replace(old_text, new_text))
        return f"Changed {p}. Around the change it now says:\n{_around(p.read_text(), new_text)}"

    def _do_open_on_screen(self, target: str, app: str = "") -> str:
        self._need_screen()
        target, app = target.strip(), app.strip()
        path = self._path(target)
        program = _APPS.get(app.lower(), app)
        if program and not shutil.which(program):
            raise ToolError(f"there is no program called {program}")
        as_app = _APPS.get(target.lower(), target.lower().replace(" ", "-"))
        if re.match(r"https?://", target):
            command = [program or "google-chrome", target]
        elif path.exists():
            command = [program or "xdg-open", str(path)]
        elif shutil.which(as_app):
            command = [as_app]
        elif re.fullmatch(r"[\w-]+(\.[\w-]+)+(/\S*)?", target):
            command = [program or "google-chrome", f"https://{target}"]
        elif folder := self._project_folder(target):
            command = [program or "xdg-open", folder]
        else:
            raise ToolError(f"can't find an app, file or website called {target!r}. For a website give the full URL")
        self._check(f"open {target}", why_confirm_command(shlex.join(command)))
        self._front.note(f"opening: {target}")
        ok, message = launch(shlex.join(command) + " &")
        if not ok:
            raise ToolError(message)
        return f"Opened {target}" + (f" with {command[0]}" if len(command) > 1 else "")

    # -- the other AIs ------------------------------------------------------- #

    def _do_ask_chatgpt(self, question: str) -> str:
        self._front.note(f"asking ChatGPT: {question}")
        try:
            answer = ask_chatgpt(question)
        except CodexError as e:
            raise ToolError(f"ChatGPT couldn't be reached ({e}). Tell Piolo that, and that anything you add is from memory")
        self._web_text = True
        return answer

    def _do_draw_image(self, description: str) -> str:
        self._front.note(f"drawing: {description}")
        try:
            path = self._image_gen.generate(description)
        except CodexError as e:
            raise ToolError(f"ChatGPT couldn't draw it ({e})")
        self._front.show_image(path)
        return f"Done. Piolo has been shown where it is. Saved at {path}"

    def _do_ask_claude_to_code(self, request: str, save_to: str = "") -> str:
        target = self._path(save_to) if save_to.strip() else None
        if target and (target.is_dir() or not target.suffix):
            raise ToolError(f"save_to must be a file name with an extension, inside {target}")
        if target:
            self._can_write(target)             # find out before spending time on Claude
        previous = target.read_text() if target and target.is_file() else self._last_code
        self._front.note(f"asking Claude to code: {request}")
        try:
            reply = write_code(request, previous)
        except SnippetError as e:
            raise ToolError(f"Claude couldn't do it ({e}). Tell Piolo; don't write the code yourself")
        block = re.search(r"```[^\n]*\n(.*?)```", reply, re.S)
        if not block:
            return f"Claude replied without code: {reply}"
        self._last_code = block.group(1)
        self._front.show_code(reply)
        saved = " It is NOT saved in any file."
        if target:
            self._write(target, self._last_code)
            saved = f" It is saved at {target}."
        return (f"Claude wrote it and Piolo can already see the code, so don't repeat it.{saved} "
                f"Claude's note: {reply[:block.start()].strip()[:500]}")

    def _do_claude_work_on_project(self, project: str, task: str, mode: str = "change") -> str:
        mode = mode.strip().lower() or "change"
        if mode == "create":
            found, _ = self._coding.create_project(project, description="Created through EV")
        else:
            found = self._find_project(project)
        self._coding.select_project(found.key)
        self._front.note(f"Claude is working in {found.path}: {task}")
        if mode == "question":
            result = self._coding.ask_question(task, project=found.key)
        else:
            result = self._coding.run_task(task, project=found.key)
            if result.error_kind == "needs_approval":
                wants = ", ".join(result.approvals_needed).replace("_", " ")
                if not self._front.confirm(f"Claude needs your OK for: {wants}. Allow it?"):
                    raise Declined(f"have Claude do this in {found.name}")
                result = self._coding.run_task(task, project=found.key, approvals=result.approvals_needed)
        report = render_result(result)
        self._front.note(report)
        if not result.ok:
            raise ToolError(f"{spoken_failure(result)}\n{report}")
        return report

    # -- helpers -------------------------------------------------------------- #

    def _path(self, path: str) -> Path:
        # Small models sometimes wrap paths in quotes or backticks.
        p = Path(path.strip().strip("`'\"")).expanduser()
        return p if p.is_absolute() else self.cwd / p

    def _check(self, action: str, why: str | None, looks_only: bool = False) -> None:
        if self._confirm_mode == "never" or (why is None and (self._confirm_mode != "always" or looks_only)):
            return
        reason = f" I'm checking because {why}." if why else ""
        if not self._front.confirm(f"Should I {action}?{reason}"):
            raise Declined(action)

    def _need_screen(self) -> None:
        if not self._front.local_display:
            raise ToolError("Piolo is connected from another computer and wouldn't see it. Give him the link or path instead")

    @staticmethod
    def _must_exist(p: Path) -> None:
        if p.is_file():
            return
        names = [c.name for c in p.parent.iterdir()] if p.parent.is_dir() else []
        close = difflib.get_close_matches(p.name, names, n=3, cutoff=0.5)
        raise ToolError(f"{p} doesn't exist." + (f" Similar files there: {', '.join(close)}" if close else ""))

    @staticmethod
    def _no_code(p: Path) -> None:
        if p.suffix.lower() in _CODE_SUFFIXES:
            raise ToolError(f"{p.name} is code, and Claude writes all code. Use ask_claude_to_code with save_to {p}")

    @staticmethod
    def _can_write(p: Path) -> None:
        if p.is_dir():
            raise ToolError(f"{p} is a folder")
        existing = next(x for x in (p, *p.parents) if x.exists())
        if len(p.parents) > 1 and not p.parent.parent.exists():     # more likely a mistyped path than a wish
            raise ToolError(f"{p.parent} doesn't exist; the path is right up to {existing}. Check it, or give just the "
                            "file name for the current folder")
        if not os.access(existing, os.W_OK):
            raise ToolError(f"there's no permission to write to {existing}. Tell Piolo, or use another folder if he agrees")

    def _write(self, p: Path, content: str) -> None:
        self._can_write(p)
        self._check(f"write {p}", why_confirm_write(p.resolve()))
        if p.exists():
            self._backup_dir.mkdir(parents=True, exist_ok=True)
            copy = self._backup_dir / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{p.name}"
            shutil.copy2(p, copy)
            self._front.note(f"old version kept at {copy}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content if content.endswith("\n") else content + "\n")
        self._front.note(f"wrote: {p}")

    def _project_folder(self, name: str) -> str | None:
        try:
            return self._find_project(name).path
        except (ToolError, RegistryError):
            return None

    def _find_project(self, name: str):
        path = self._path(name)
        if path.is_dir() and ("/" in name or name.startswith("~")):
            for p in self._coding.list_projects():
                if Path(p.path) == path.resolve():
                    return p
            return self._coding.register_project(slugify(path.name), str(path))
        for attempt in (0, 1):
            keys = [p.key for p in self._coding.list_projects()]
            wanted = re.sub(r"\b(my|the|project|repo|repository|app|folder)\b", " ", name, flags=re.I).strip() or name
            for candidate in (name, wanted):
                try:
                    return self._coding.registry.get_project(candidate)
                except RegistryError:
                    pass
            close = difflib.get_close_matches(wanted.lower().replace(" ", "-"), keys, n=1, cutoff=0.6)
            if close:
                return self._coding.registry.get_project(close[0])
            if attempt == 0:            # folders that aren't registered yet
                self._coding.discover_projects()
        raise ToolError(f"no project called {name!r}. Known projects: {', '.join(keys) or 'none'}. "
                        "Use one of those, give a folder path, or use mode create for a new one")


def _around(text: str, part: str) -> str:
    at = max(text.find(part), 0)
    return text[max(at - 200, 0):at + len(part[:400]) + 200]


def _shell_env() -> dict[str, str]:
    env = dict(os.environ)
    venv = env.pop("VIRTUAL_ENV", None)         # EV's own Python must not stand in for the system's
    if venv:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p != os.path.join(venv, "bin"))
    env["PATH"] = f"{SAFE_BIN}{os.pathsep}{env.get('PATH', '')}"
    return env
