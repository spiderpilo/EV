# EV's reasoning loop

EV is one local model in charge of several helpers. Voice mode and `EV-terminal` run the same loop.

```
message ─▶ decide (one line of reasoning + an action, as JSON) ─▶ run the tool ─▶ decide again ... ─▶ reply
```

| Piece | File | Role |
|---|---|---|
| Loop | `ev/agent/loop.py` | Decide, act, look at the result, repeat; then talk |
| Tools | `ev/agent/tools.py` | `TOOLS` describes them to the model, `Toolbox._do_<name>` does the work |
| Safety | `ev/agent/safety.py` | Which actions EV checks with you first |
| Self-description | `ev/agent/prompt.py` | What EV knows about her own parts and this computer, built from `ev/config.py` |

**Why decide and reply are separate.** When the model could talk and call tools in the same output, it often said
"I'll do that" and did nothing. Now a decision is forced into a JSON schema, so it is always a real action, and she
only talks after choosing `reply`. Failed and declined actions are marked as such right before she talks.

## Who does what

| Need | Goes to |
|---|---|
| Conversation, opinions, deciding | Gemma 4 12B, on this computer |
| Facts, news, prices, weather, pictures | ChatGPT, through the Codex CLI with its shell disabled |
| All code | Claude, through the Claude CLI. EV's file tools refuse code files, so this can't be skipped |
| Files, commands, opening things | EV's own tools |

Only the question, picture description or coding request EV writes is sent out, plus the previous code when changing it.

## Access and safety

EV can do what your account can do. `CONFIRM_ACTIONS` in `ev/config.py` sets when she asks:

- `"risky"` (default): asks before deleting, sudo, killing programs, git push/reset, uninstalling, sending data out,
  touching keys and passwords, settings files, and anything outside your home folder. Everything else just runs.
- `"always"`: asks before every change. `"never"`: never asks.

Also, in every mode:

- Files she edits are copied to `data/backups/` first. `mv` and `cp` keep what they replace as `name.~1~`, and
  `> file` can't overwrite an existing file.
- She can't type a sudo password, so sudo only works where it needs none.

And in `"risky"` mode, after reading something from the internet, commands that change anything need a yes until your
next message, so a web page can't steer her.

These checks match patterns to catch accidents and misheard words. They are **not a sandbox**: a script she runs can do
anything you can.

## Adding a tool

Add a `Tool(...)` to `TOOLS` and a `_do_<name>` method to `Toolbox` that returns text for the model. Raise `ToolError`
for something the model should know about and react to.
