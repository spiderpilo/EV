# EV coding-agent subsystem

EV delegates software-engineering work to the locally installed, already-authenticated
`claude` CLI and gets back a **validated, structured report** it can explain to you.

```
User ──▶ EV ──▶ CodingService ──▶ ClaudeCodingAgent ──▶ claude CLI ──▶ project files
                 (registry,         (policy, prompt,       (runs in the
                  logging)           subprocess, parsing)   project directory)
User ◀── EV ◀── TaskResult / EVReport ◀────────────────────────┘
```

Code lives in [`ev/coding/`](../ev/coding). The core (registry, agent, service, CLI) does not import
torch, audio or vision code; only [`voice.py`](../ev/coding/voice.py) plus a small hook in
[`ev/main.py`](../ev/main.py) connect it to EV's voice loop (see *Voice commands*).

## Responsibilities

| EV (this repo)                                  | Claude (the worker)                         |
|-------------------------------------------------|---------------------------------------------|
| Conversation and intent interpretation          | Repository inspection                       |
| Deciding *when* to delegate, and to which project | Coding and debugging                      |
| Permissions: what the agent may/may not do      | Running tests, lint, builds                 |
| Verifying claims against disk                   | Reasoning about the implementation          |
| Explaining results and answers to you           | Producing the structured `EV_RESPONSE`      |

## Module map

| Module | Role |
|---|---|
| `registry.py` | Persistent project registry (`list/register/unregister/get/select/create/discover`) |
| `agent.py` | `CodingAgent` — the two-method interface (`run_task`, `ask_question`) |
| `claude_agent.py` | `ClaudeCodingAgent` — builds the CLI command, runs it, parses/validates/audits the result |
| `safety.py` | `Policy` + `Category` — permission categories, Claude Code rules, text screening, audits |
| `prompts.py` | Worker prompt (task mode) and the READ-ONLY ANALYSIS prompt (question mode) |
| `schema.py` | `EV_RESPONSE` and answer JSON schemas plus strict validation |
| `snapshot.py` | Before/after file snapshot so EV sees what *really* changed |
| `activity_log.py` | Redacted JSONL log |
| `runner.py` | `subprocess` wrapper: argv lists, stdin prompt, timeout kills the process group |
| `service.py` | `CodingService` — what EV calls; ties everything together |
| `tools.py` | `coding.*` action table for a future intent router |
| `cli.py` | `python -m ev coding ...` harness |

To add another agent, subclass `CodingAgent` and hand it to `CodingService`.

## Usage

Data lives in `data/coding/` (git-ignored): `projects.json`, `logs/`, `last_results/`.

```bash
# see and register projects
python -m ev coding discover                     # register project-looking folders under ~/Documents/projects
python -m ev coding projects                     # '*' marks the selected project
python -m ev coding register robot ~/code/robot --type ros2 --description "Autonomous robot"
python -m ev coding select robot
python -m ev coding unregister robot             # forgets it; files are never touched

# create a project (directory + README + git init, registered and selected)
python -m ev coding create telemetry-dashboard --type react
python -m ev coding create telemetry-dashboard --type react --task "Scaffold a Vite + React + TypeScript app"

# send a task (runs `claude` inside the selected project's directory)
python -m ev coding task "Inspect this project and explain its architecture"
python -m ev coding task "Add object tracking" --project robot
python -m ev coding task "..." --json            # full result incl. raw output, for debugging

# ask a READ-ONLY follow-up (resumes a fork of the last task's session; cannot edit)
python -m ev coding ask "Why did you implement it this way?"

python -m ev coding status                       # selected project, CLI found?, last task, log path
python -m ev coding policy                       # permission categories
```

Exit code is `0` on success, `1` otherwise.

### Approvals

Requests touching an *approval* category (see below) are refused with `needs_approval` and
nothing is sent to Claude. Re-run with the category id to grant it for that one call:

```bash
python -m ev coding task "commit this and git push to origin"
#  → Status: needs_approval ... To proceed, approve: git_push
python -m ev coding task "commit this and git push to origin" --approve git_push
```

### From Python / a future intent router

```python
from ev.coding import CodingService
from ev.coding.tools import dispatch

svc = CodingService.default()
dispatch(svc, "coding.select_project", project="ev")
out = dispatch(svc, "coding.run_task", task="add a health-check script")
out["text"]     # readable report; out["result"] is the full structured dict
dispatch(svc, "coding.ask_question", question="Why a script and not a module?")
```

Actions: `coding.list_projects`, `coding.select_project`, `coding.create_project`,
`coding.run_task`, `coding.ask_question`, `coding.status`. Failures return
`{"ok": False, "error": ...}` instead of raising.

## Voice commands

Wired into `conversation_session` in [ev/main.py](../ev/main.py) via [ev/coding/voice.py](../ev/coding/voice.py).
These phrases are matched deterministically, before anything else looks at the message. Say the wake word first
as usual.

Anything that doesn't match is sorted by the local LLM ([ev/brain/router.py](../ev/brain/router.py)) into:

- **CODE** — code that isn't for a project ("write me a blink sketch", "switch it to pin 2"). Claude writes it with
  no tools, so it can only reply with text ([ev/coding/snippet.py](../ev/coding/snippet.py)).
- **PROJECT** — sounds like a change to a project ("add a login page to my site"). EV asks before handing it to
  Claude in the selected project.
- **SEARCH** — needs the internet; ChatGPT answers it through the Codex CLI.
- **CHAT** — EV answers herself.

| You say | EV does |
|---|---|
| "Create a new Python project called telemetry dashboard" | Creates `~/Documents/projects/telemetry-dashboard`, registers and selects it |
| "…called telemetry dashboard **and** add a login page" | Same, then hands the rest to Claude as the first task |
| "Open the robot project" / "select the robot project" | Selects it (`open` also launches VS Code). Unknown names are fuzzy-matched; an empty registry auto-discovers first |
| "Have Claude add object tracking" (also "tell / ask / get / let Claude …") | Runs a task in the selected project |
| "What exactly did Claude change?" / "Why did Claude use FastAPI?" | Read-only question |
| "Why did you implement it this way?" | Read-only question — only within 15 minutes after a task, so it doesn't hijack normal chat |

What EV says back is built from the validated report (status, summary, file counts, test result,
warning count), not from free-form model text. The full report prints to the terminal and is logged.
Tasks block the conversation while Claude works (typically 15 s–several min); the pet shows "thinking".

**Approvals by voice.** If a request touches an approval category (e.g. "commit and git push"), EV says what
it needs and asks for a yes/no. Only the **voice-verified owner's** clear "yes" counts; any "no"/"cancel", silence,
or an unverified voice cancels. Blocked categories (sudo, SSH keys, …) are refused outright.

Creation phrases are flexible ("make a new project in my documents called my website", "I'd like to create a personal website using React", or just "start a new project"); anything missing (name, what to build) EV asks for by voice. "in my documents" creates it directly in `~/Documents`, otherwise in `~/Documents/projects`.

Limits: "Claude" misheard as "cloud" is tolerated only in imperative phrasing ("have cloud add…"); questions
need the literal word. Project names come from speech-to-text, so odd names are best created from the CLI.
Terminal mode is not wired in.

## What EV gets back

`TaskResult.report` is an `EVReport`: `status` (`success|partial|failed`), `summary`, files
created/modified/deleted, `implementation_details` (file, what, key symbols, why),
`commands_run`, `tests` and `checks`, `architectural_decisions` (with alternatives),
`assumptions`, `risks`, `warnings`, `errors`, `recommended_next_steps`.

Beyond what the agent *says*, `TaskResult` also carries what EV *observed*:
`observed_changes` (file snapshot diff), `permission_denials` (things Claude Code refused),
`violations`, `cost_usd`, `duration_s`, `session_id`. Disagreements between claim and disk
are appended to `report.warnings`.

Error kinds: `blocked`, `needs_approval`, `cli_missing`, `timeout`, `cli_error`,
`agent_error`, `malformed`, `policy_violation`. A malformed reply never raises: EV gets a
controlled error, and the redacted raw output is saved to `data/coding/logs/raw/`.

## Safety model — read this

**These are application-level controls, not an OS sandbox.**

| Control | Layer | What it actually does |
|---|---|---|
| Runs with `cwd` = project; no `--add-dir` | Claude Code | Edits are allowed only under `./**`; reads only under `./**` |
| `--permission-mode dontAsk` + allow-list | Claude Code | Anything not allow-listed is denied, never prompted |
| `--disallowedTools` deny rules | Claude Code | `sudo`, `git push`, `rm -r`, `~/.ssh`, `~/.aws`, browser profiles, `.env`, cloud CLIs, DB CLIs, … |
| Read-only mode: `--tools Read,Glob,Grep,Bash` | Claude Code | No `Edit`/`Write` tools exist at all; Bash limited to `git status/diff/log/show`, `ls`, … |
| Scrubbed environment | EV | Subprocess sees only PATH/HOME/locale/proxy/`ANTHROPIC_*`/`CLAUDE_*` — not `AWS_*`, `GITHUB_TOKEN`, etc. EV's own venv is removed from `PATH` |
| Pre-flight text screen | EV | Regex screen of the request; *block* categories are refused, *approval* categories need `--approve` |
| Post-hoc audit | EV | Reported commands checked against policy; reported paths checked to be inside the project; read-only runs that changed disk are flagged `policy_violation` |
| Snapshot diff | EV | Detects unreported changes / phantom claims inside the project tree |
| Timeout + budget | EV / CLI | Process group is killed on timeout; `--max-budget-usd` (default $5) caps spend |

Categories — **block** (never, cannot be approved): `sudo`, `ssh_keys`, `credentials`,
`browser_data`, `os_config`, `force_push`. **Approval** (deny by default, `--approve <id>`):
`git_push`, `deploy`, `cloud_infra`, `database`, `bulk_delete`, `secrets`.

### Limits you should understand

- **Allowed commands run arbitrary code.** `python`, `npm run`, `make` etc. execute project code with
  *your* user's privileges. A malicious or buggy repo (or a prompt-injected agent) can do anything your
  account can do through them: write outside the project, read your files, use the network. The deny
  rules are prefix patterns and are bypassable by indirection (`python -c "..."`).
- **Text screening is heuristic.** Regexes will miss rephrasings and occasionally block benign requests
  (e.g. a task that merely mentions "deploy").
- **Audits are after the fact.** They flag problems; they cannot undo them. Changes *outside* the
  project directory are only detectable if the agent reports them.
- **Network is not restricted.** Claude itself needs it, and so can commands it runs.
- **Secrets in the project tree** are guarded by deny rules for `.env`/`*.pem`/`*.key` only.
- Approving a category removes its deny rules for that call; it does not add any sandboxing.

For real isolation run EV's coding agent inside a container/VM or under a dedicated unprivileged
account with only the project mounted. Extending the policy: add a `Category` via
`Policy.with_category(...)` or extra allowed commands via `with_allowed_bash(...)`, and pass the
policy to `ClaudeCodingAgent(policy=...)`.

## Logging

`data/coding/logs/coding_agent.jsonl`, one line per invocation: timestamp, project, request,
ok/error kind, agent status, summary, exit code, duration, cost, session id, files reported *and*
observed, tests/checks, violations, permission denials. Every string is redacted first (API keys,
`sk-…`, GitHub/AWS/Slack tokens, JWTs, `Authorization`/`Bearer` values, `*_KEY/TOKEN/SECRET/PASSWORD=…`
assignments, private-key blocks). The subprocess environment is never logged. Redaction is
pattern-based and best-effort.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest tests/coding -q                  # 126 tests, Claude mocked, no network
```

**Manual integration test** (real CLI, spends a few cents, ~1 min; works in a throwaway pytest
temp project, not in this repo):

```bash
EV_CODING_INTEGRATION=1 python -m pytest tests/coding/test_integration_manual.py -s
```

It creates a project, has Claude write and run a small script, validates the report, then asks a
read-only follow-up and asserts the repo did not change.

To try the "definition of done" flow on this repo itself:

```bash
python -m ev coding discover
python -m ev coding select ev
python -m ev coding task "Create a simple test file demonstrating the coding-agent integration."
python -m ev coding ask "Why did you implement it this way?"
git status        # review what Claude changed; nothing is committed for you
```

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `cli_missing` | `claude` not on `PATH` for the process running EV. Set `CODING_CLAUDE_BIN` in `ev/config.py` to an absolute path |
| `cli_error` … "Not logged in" / auth text | Run `claude` once interactively to authenticate. Note the subprocess only inherits `ANTHROPIC_*`/`CLAUDE_*` env vars and `HOME` |
| `timeout` | Raise `CODING_TASK_TIMEOUT_SEC`; or split the task. The process group was killed |
| `agent_error` … budget | Raise `CODING_MAX_BUDGET_USD` |
| `malformed` | Look at `data/coding/logs/raw/`, or run with `--json` (includes `raw_stdout`/`raw_stderr`) |
| Report says a step was `not_run` and `permission_denials` lists a command | The command isn't on the allow-list (`safety.DEFAULT_ALLOWED_BASH`). Add it with `Policy.with_allowed_bash(...)` |
| `needs_approval` for a harmless request | The text screen matched a keyword (e.g. "secret", "deploy"). Rephrase, or `--approve <category>` |
| Follow-up answers lack context | The saved session expired; EV retries fresh and passes the last report summary as context |
| `policy_violation` | Read the message: a read-only run changed files, or the report listed a forbidden command / outside path. Review `git status` |
