"""EV-terminal — chat with EV by typing, e.g. over SSH from another computer.

Uses the same brain, web search, image generation and coding agent as voice mode, but never
touches the microphone, speakers, webcam or desktop pet. There is no face/voice check here:
whoever can log in to this account can use it, so SSH is the authentication.
"""
from __future__ import annotations

import os
import shlex
import signal
import sys
import warnings
from pathlib import Path

from ev.brain import load_brain
from ev.brain.ollama import BrainError
from ev.brain.router import CODE, PROJECT, SEARCH, route
from ev.codex import CodexError
from ev.coding.service import CodingService
from ev.coding.snippet import SnippetError, write_code
from ev.coding.voice import CodingIntent, CodingVoice, is_affirmative, parse_coding_intent
from ev.config import (
    CHAT_MAX_NEW_TOKENS, CHAT_SYSTEM_PROMPT, INTRO_SCRIPT, INTRO_TRIGGERS, TERMINAL_SYSTEM_PROMPT,
)
from ev.image.generator import ImageGenerator, is_image_query
from ev.logger import ConversationLogger
from ev.projects import PROJECT_TRIGGERS
from ev.search.chatgpt import ask_chatgpt
from ev.shell.executor import CMD_PATTERN, is_dangerous, is_gui_command, run_command
from ev.shell.shortcuts import exact_shortcut

MAX_HISTORY_TURNS = 10
EXIT_WORDS = ("exit", "quit", "bye", "goodbye", "/exit", "/quit")

HELP = """\
  Just type to talk to EV. Things she can do:
    look things up   just ask; ChatGPT searches the web
    write code       just ask; Claude writes it
    projects         "open the robot project", then "have Claude add ..."
    images           "draw ..." (made by ChatGPT, saved on EV's computer)
  Commands:
    /run <request>   turn a request into a shell command (asks before running)
    /projects        list coding projects
    /clear           forget this conversation
    /help            show this
    /exit            leave (or Ctrl+D). Ctrl+C stops a reply."""


def has_local_display() -> bool:
    """True only when a window we open would appear in front of the person typing."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class TerminalChat:
    def __init__(self, brain, coding_service, logger, image_gen, *,
                 ask=input, out=print, stream=None, local_display: bool = False):
        self._brain = brain
        self._logger = logger
        self._image_gen = image_gen
        self._ask_raw = ask
        self._out = out
        self._stream = stream or (lambda s: print(s, end="", flush=True))
        self._local_display = local_display
        self._history: list[dict] = []
        self._coding = CodingVoice(
            coding_service,
            speak=self._say,
            confirm=self._confirm,
            show=out,
            open_editor=self._open_editor,
            listen=self._ask,
        )

    # -- I/O ---------------------------------------------------------------- #

    def _say(self, text: str) -> None:
        self._out(f"EV: {text}")

    def _ask(self, prompt: str) -> str:
        self._say(prompt)
        return self._ask_raw("> ").strip()

    def _confirm(self, prompt: str) -> bool:
        answer = self._ask(prompt)
        return answer.lower() == "y" or is_affirmative(answer)

    def _think(self, message: str, **kwargs) -> str:
        """Generate a reply, printing it as it is written."""
        self._stream("EV: ")
        try:
            return self._brain.think(message, on_text=self._stream,
                                     max_new_tokens=CHAT_MAX_NEW_TOKENS, **kwargs)
        finally:
            self._stream("\n")

    def _remember(self, user: str, assistant: str) -> None:
        self._history += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        self._history = self._history[-MAX_HISTORY_TURNS * 2:]

    def _open_editor(self, path: str) -> None:
        if self._local_display:
            run_command(f"code {shlex.quote(path)}")
        else:
            self._out(f"  Project folder: {path}")

    # -- routing ------------------------------------------------------------ #

    def handle(self, text: str) -> bool:
        """Answer one message. Returns False when the user wants to leave."""
        text = text.strip()
        if not text:
            return True
        lowered = text.lower().rstrip(".?!")

        if lowered in EXIT_WORDS:
            return False
        if text.startswith("/"):
            self._slash(text)
            return True

        if lowered in INTRO_TRIGGERS:
            self._say(INTRO_SCRIPT)
            self._logger.log(text, INTRO_SCRIPT)
            return True

        shortcut = exact_shortcut(text)
        if shortcut:
            self._shortcut(text, *shortcut)
            return True

        intent = parse_coding_intent(text, followup=self._coding.followup_active)
        if intent is None and lowered.startswith(PROJECT_TRIGGERS):
            self._list_projects()
            name = self._ask("Which project?")
            if not name:
                return True
            intent = CodingIntent("select", name=name, open_editor=True)

        destination = None
        if intent is None and not is_image_query(text):
            destination = route(self._brain, text, self._history)
            if destination == PROJECT:
                intent = self._coding.confirm_task(text)
                if intent is None:
                    return True

        if intent:
            reply = self._coding.handle(intent)
        elif destination is None:
            reply = self._draw(text)
        elif destination == SEARCH:
            reply = self._search(text)
        elif destination == CODE:
            reply = self._write_code(text)
        else:
            reply = self._think(text, system_prompt=CHAT_SYSTEM_PROMPT, history=self._history)
            reply = self._offer_command(reply)
        self._logger.log(text, reply)
        self._remember(text, reply)
        return True

    def _slash(self, text: str) -> None:
        command, _, rest = text.partition(" ")
        rest = rest.strip()
        if command == "/help":
            self._out(HELP)
        elif command == "/clear":
            self._history = []
            self._say("Okay, starting fresh.")
        elif command == "/projects":
            self._list_projects()
        elif command == "/run" and rest:
            reply = self._think(rest, system_prompt=TERMINAL_SYSTEM_PROMPT)
            self._remember(rest, self._offer_command(reply))
        elif command == "/run":
            self._out("  Usage: /run <what you want done>, e.g. /run show the biggest files here")
        else:
            self._out(f"  Unknown command {command}. Try /help.")

    # -- actions ------------------------------------------------------------ #

    def _shortcut(self, text: str, command: str, reply: str | None) -> None:
        if is_gui_command(command):
            if self._local_display:
                run_command(command)
            else:
                url = next((p for p in command.split() if p.startswith("http")), None)
                reply = f"Here's the link: {url}" if url else \
                    "That opens a window on my computer, so you wouldn't see it from here."
        else:
            _, reply = run_command(command)
        self._say(reply or "Done.")
        self._logger.log(text, reply or "Done.")

    def _offer_command(self, reply: str) -> str:
        """If the reply asks to run a command, confirm and run it. Returns the text to remember."""
        match = CMD_PATTERN.search(reply)
        if not match:
            return reply
        command = match.group(1).strip()
        if is_dangerous(command):
            self._say("That command looks dangerous. I won't run it.")
            return f"{reply}\n(Refused: looks dangerous.)"
        if is_gui_command(command) and not self._local_display:
            self._say("That opens a window on my computer, so you wouldn't see it from here.")
            return f"{reply}\n(Not run: needs a screen.)"
        if not self._confirm(f"Run `{command}`? [y/N]"):
            self._say("Okay, I won't.")
            return f"{reply}\n(Piolo said no.)"
        _, output = run_command(command)
        self._out(output)
        return f"{reply}\nOutput:\n{output}"

    def _search(self, text: str) -> str:
        self._out("  (asking ChatGPT...)")
        try:
            reply = ask_chatgpt(text, self._history)
        except CodexError as e:
            self._out(f"  (couldn't reach ChatGPT: {e}\n   answering from memory instead)")
            return self._think(text, system_prompt=CHAT_SYSTEM_PROMPT, history=self._history)
        self._say(reply)
        return reply

    def _write_code(self, text: str) -> str:
        self._out("  (asking Claude...)")
        try:
            reply = write_code(text, self._history)
        except SnippetError as e:
            reply = f"Sorry, Claude couldn't write that: {e}"
        self._say(reply)
        return reply

    def _draw(self, text: str) -> str:
        self._say("Let me get ChatGPT to draw that. It takes about half a minute.")
        try:
            path = self._image_gen.generate(text.rstrip("?.!"))
        except Exception as e:
            self._out(f"  Image generation failed: {e}")
            reply = "Sorry, I couldn't generate that image."
        else:
            reply = f"Here you go. I saved it on my computer at {path}"
        self._say(reply)
        return reply

    def _list_projects(self) -> None:
        from ev.coding.render import render_projects
        service = self._coding.service
        projects = service.list_projects() or service.discover_projects()
        selected = service.selected_project_or_none()
        self._out(render_projects(projects, selected.key if selected else None))

    # -- loop --------------------------------------------------------------- #

    def run(self) -> None:
        while True:
            try:
                text = self._ask_raw("\nYou: ")
            except (EOFError, KeyboardInterrupt):
                break
            try:
                if not self.handle(text):
                    break
            except KeyboardInterrupt:
                self._out("\n  (stopped)")
            except EOFError:
                break
            except Exception as e:     # one bad turn shouldn't end the chat
                self._out(f"  Something went wrong: {e}")
        self._out("\nEV: Bye, Piolo.")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("EV-terminal — chat with EV by typing (works over SSH).\n\n" + HELP)
        return 0

    # `ssh host .local/bin/EV-terminal` skips the login profile, so `claude` may not be on PATH.
    os.environ["PATH"] = f"{os.environ.get('PATH', '')}{os.pathsep}{Path.home() / '.local' / 'bin'}"
    # A dropped connection should unwind normally, which also stops any running coding agent.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    try:
        import readline  # noqa: F401 — gives input() line editing and history
    except ImportError:
        pass

    print("Waking EV up...", flush=True)
    # Not filterwarnings(): duckduckgo_search resets the filters, which floods the chat.
    warnings.showwarning = lambda *args, **kwargs: None
    try:
        brain = load_brain()
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130
    except BrainError as e:
        print(f"  {e}")
        return 1

    chat = TerminalChat(brain, CodingService.default(), ConversationLogger(), ImageGenerator(),
                        local_display=has_local_display())
    print("\nEV: Hello Piolo. (/help for what I can do, /exit to leave)")
    chat.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
