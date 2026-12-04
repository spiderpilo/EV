"""
Hard-coded shortcuts, checked before the LLM so the most common requests are instant.
Add new entries to SHORTCUTS.
"""
import random


def _r(*lines: str) -> str:
    return random.choice(lines)


# (phrase tuple) -> (command, reply)
# reply can be a lambda for random variety or None to read output directly
SHORTCUTS: dict[tuple, tuple[str, object]] = {
    # Chrome — exact sites
    ("open youtube", "go to youtube", "open youtube.com"): (
        "google-chrome https://youtube.com",
        lambda: _r("Sure thing Piolo, enjoy!", "You got it!", "Opening YouTube for you."),
    ),
    ("open gmail", "go to gmail", "open gmail.com", "check my email", "open my email"): (
        "google-chrome https://gmail.com",
        lambda: _r("Opening your inbox, Piolo.", "Here's your email.", "You got it!"),
    ),
    ("open google", "go to google", "open google.com"): (
        "google-chrome https://google.com",
        lambda: _r("Opening Google.", "Sure thing!"),
    ),
    ("open github", "go to github", "open github.com"): (
        "google-chrome https://github.com",
        lambda: _r("Opening GitHub. Time to build something.", "You got it, Piolo.", "Here's your GitHub."),
    ),
    ("open reddit", "go to reddit", "open reddit.com"): (
        "google-chrome https://reddit.com",
        lambda: _r("Opening Reddit. Don't get too lost in there.", "Sure thing!", "Here you go."),
    ),
    ("open twitter", "go to twitter", "open x.com", "open x"): (
        "google-chrome https://x.com",
        lambda: _r("Opening X.", "Sure thing, Piolo.", "You got it!"),
    ),
    ("open netflix", "go to netflix", "open netflix.com"): (
        "google-chrome https://netflix.com",
        lambda: _r("Sure thing Piolo, enjoy your movie!", "You got it! Enjoy!", "Netflix it is. Relax, you deserve it."),
    ),
    ("open spotify", "go to spotify", "open spotify.com"): (
        "google-chrome https://open.spotify.com",
        lambda: _r("Opening Spotify. Good vibes incoming.", "You got it! Enjoy the music.", "Sure thing, Piolo!"),
    ),
    ("open discord", "go to discord", "open discord.com"): (
        "google-chrome https://discord.com/app",
        lambda: _r("Opening Discord. Go say hi.", "Sure thing!", "You got it, Piolo."),
    ),
    ("open chatgpt", "go to chatgpt", "open chat gpt"): (
        "google-chrome https://chat.openai.com",
        lambda: _r("Opening ChatGPT. You know you have me though, right?", "Sure thing!", "Here you go."),
    ),
    ("open maps", "go to maps", "open google maps"): (
        "google-chrome https://maps.google.com",
        lambda: _r("Opening Maps. Where are we headed?", "Sure thing, Piolo!", "You got it!"),
    ),

    # Chrome — generic
    ("open chrome", "launch chrome", "open google chrome", "launch google chrome"): (
        "google-chrome",
        lambda: _r("Sure thing!", "You got it!", "Opening Chrome."),
    ),

    # Apps
    ("open discord app", "launch discord"): (
        "discord",
        lambda: _r("Launching Discord. Go say hi.", "Sure thing!", "You got it!"),
    ),
    ("open spotify app", "launch spotify"): (
        "spotify",
        lambda: _r("Launching Spotify. Enjoy the music, Piolo.", "Sure thing!", "You got it!"),
    ),
    ("open vs code", "open vscode", "launch vs code", "launch vscode", "open code"): (
        "code",
        lambda: _r("Opening VS Code. Let's build something.", "You got it, Piolo. Time to code.", "Sure thing!"),
    ),
    ("open files", "open file manager", "open nautilus"): (
        "nautilus",
        lambda: _r("Opening file manager.", "Sure thing!", "You got it!"),
    ),

    # System
    ("what time is it", "what's the time", "tell me the time"): ("date '+%I:%M %p'", None),
    ("what's the date", "what is today", "what day is it"): ("date '+%A, %B %d %Y'", None),
    ("how much space do i have", "check disk space", "check storage"): ("df -h --output=avail,pcent / | tail -1", None),
    ("what's my ip", "what is my ip", "show my ip"): ("hostname -I | awk '{print $1}'", None),
    ("show running apps", "what's running", "list processes"): ("ps aux --sort=-%mem | head -10 | awk '{print $11}' | tail -9", None),
}


# Flatten to simple dicts: phrase -> (command, reply)
_FLAT: dict[str, tuple[str, object]] = {}
for phrases, entry in SHORTCUTS.items():
    for phrase in phrases:
        _FLAT[phrase.lower().strip()] = entry


def _normalize(text: str) -> str:
    return text.lower().strip().rstrip("?.!")


def _resolve(entry: tuple[str, object]) -> tuple[str, str | None]:
    """Resolve a (command, reply) entry — call lambda if needed."""
    command, reply = entry
    if callable(reply):
        return command, reply()
    return command, reply


def exact_shortcut(text: str) -> tuple[str, str | None] | None:
    """Return (command, reply) if the message is exactly a known phrase. EV handles every other wording."""
    entry = _FLAT.get(_normalize(text))
    return _resolve(entry) if entry else None
