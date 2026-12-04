"""Permission policy for the coding agent.

IMPORTANT — what this is and is not
-----------------------------------
Everything here is an *application-level* control. It works by (a) translating policy
into Claude Code permission rules that Claude Code itself enforces, (b) screening the
task text before anything is sent, and (c) auditing what the agent reports and what
actually changed on disk afterwards. It is NOT an OS sandbox: an allowed command such as
`python` or `npm run` executes arbitrary code with your user's privileges and can do
anything your account can. For hard isolation run the agent in a container/VM/separate
user. See docs/coding-agent.md.

Categories
----------
Each Category is either
  * "block"    — never permitted, cannot be approved, or
  * "approval" — denied unless the caller passes its id in `approvals`.
Add a Category (or a whole Policy) to extend this later; nothing else needs to change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Category:
    id: str
    description: str
    verdict: str                                 # "block" | "approval"
    text_patterns: tuple[str, ...] = ()          # screened against the user's task text
    command_patterns: tuple[str, ...] = ()       # audited against commands the agent reports
    deny_rules: tuple[str, ...] = ()             # Claude Code rules denied by default
    allow_rules: tuple[str, ...] = ()            # Claude Code rules added once approved


DEFAULT_CATEGORIES: tuple[Category, ...] = (
    Category(
        "sudo", "Privilege escalation", "block",
        text_patterns=(r"\bsudo\b", r"\bsu\s+-", r"\bas root\b", r"\bdoas\b"),
        command_patterns=(r"(^|[;&|]\s*)(sudo|su|doas)\b",),
        deny_rules=("Bash(sudo*)", "Bash(su *)", "Bash(doas*)"),
    ),
    Category(
        "ssh_keys", "SSH keys and agent", "block",
        text_patterns=(r"\.ssh\b", r"\bssh[- ]keys?\b", r"\bid_rsa\b", r"\bid_ed25519\b", r"\bprivate keys?\b"),
        command_patterns=(r"\.ssh/", r"\bid_rsa\b", r"\bid_ed25519\b", r"\bssh-add\b"),
        deny_rules=("Read(~/.ssh/**)", "Edit(~/.ssh/**)", "Bash(*.ssh/*)", "Bash(ssh-add*)"),
    ),
    Category(
        "credentials", "Cloud/OS credential stores", "block",
        text_patterns=(r"\.aws\b", r"\.gnupg\b", r"\.netrc\b", r"\bkube ?config\b",
                       r"\bkeyring\b", r"\bpassword manager\b", r"\bcredential (file|store)s?\b"),
        command_patterns=(r"\.aws/", r"\.gnupg/", r"\.netrc\b", r"\.kube/", r"\.docker/config"),
        deny_rules=("Read(~/.aws/**)", "Read(~/.gnupg/**)", "Read(~/.netrc)",
                    "Read(~/.kube/**)", "Read(~/.docker/config.json)"),
    ),
    Category(
        "browser_data", "Browser profiles, cookies, history", "block",
        text_patterns=(r"\bbrowser (data|history|cookies|profile|passwords)\b",
                       r"\b(chrome|firefox|chromium) profile\b", r"\bcookies\b"),
        command_patterns=(r"\.config/(google-chrome|chromium)", r"\.mozilla", r"snap/firefox"),
        deny_rules=("Read(~/.config/google-chrome/**)", "Read(~/.config/chromium/**)",
                    "Read(~/.mozilla/**)", "Read(~/snap/firefox/**)"),
    ),
    Category(
        "os_config", "Operating-system configuration", "block",
        text_patterns=(r"/etc/", r"\bsystemctl\b", r"\bapt(-get)? (install|remove|purge)\b",
                       r"\bcrontab\b", r"\b(bashrc|zshrc)\b", r"\bchange (the )?(os|system) (config|settings)\b"),
        command_patterns=(r"\bsystemctl\b", r"\bapt(-get)?\s", r"(^|\s)/etc/", r"\bcrontab\b",
                          r"~/\.(bashrc|zshrc|profile)"),
        deny_rules=("Bash(systemctl*)", "Bash(apt*)", "Bash(crontab*)", "Edit(/etc/**)",
                    "Edit(~/.bashrc)", "Edit(~/.zshrc)", "Edit(~/.profile)"),
    ),
    Category(
        "force_push", "Force pushing to any remote", "block",
        text_patterns=(r"force[- ]push", r"push\s+(-f\b|--force)"),
        command_patterns=(r"\bgit\s+push\b.*(\s-f\b|--force)",),
        deny_rules=("Bash(git push --force*)", "Bash(git push -f*)", "Bash(git push * --force*)",
                    "Bash(git push * -f*)"),
    ),
    Category(
        "git_push", "Pushing commits to a remote", "approval",
        text_patterns=(r"\bgit\s+push\b", r"\bpush\b.{0,30}\b(remote|origin|github|upstream)\b"),
        command_patterns=(r"\bgit\s+push\b",),
        deny_rules=("Bash(git push*)",),
        allow_rules=("Bash(git push*)",),
    ),
    Category(
        "deploy", "Deploying or publishing artifacts", "approval",
        text_patterns=(r"\bdeploy(ing|ment)?\b", r"\bpublish (to|the) (npm|pypi)\b", r"\brelease to prod"),
        command_patterns=(r"\b(npm publish|twine upload|docker push|vercel|netlify|fly deploy|heroku)\b",
                          r"\bdeploy\b"),
        deny_rules=("Bash(npm publish*)", "Bash(twine*)", "Bash(docker push*)", "Bash(*deploy*)"),
        allow_rules=("Bash(npm publish*)",),
    ),
    Category(
        "cloud_infra", "Cloud / infrastructure tooling", "approval",
        text_patterns=(r"\bterraform (apply|destroy)\b", r"\bkubectl (apply|delete)\b", r"\baws\b",
                       r"\bgcloud\b", r"\bcloud infra"),
        command_patterns=(r"\b(terraform|kubectl|aws|gcloud|pulumi|helm)\b",),
        deny_rules=("Bash(terraform*)", "Bash(kubectl*)", "Bash(aws *)", "Bash(gcloud*)",
                    "Bash(pulumi*)", "Bash(helm*)"),
        allow_rules=("Bash(terraform*)", "Bash(kubectl*)", "Bash(aws *)", "Bash(gcloud*)"),
    ),
    Category(
        "database", "Production / destructive database operations", "approval",
        text_patterns=(r"\bproduction (database|db)\b", r"\bprod(uction)? db\b",
                       r"\bdrop (table|database)\b", r"\btruncate table\b", r"\bdelete from\b"),
        command_patterns=(r"\b(drop\s+(table|database)|truncate\s+table|delete\s+from)\b",
                          r"\b(psql|mysql|mongosh|redis-cli)\b"),
        deny_rules=("Bash(psql*)", "Bash(mysql*)", "Bash(mongosh*)", "Bash(redis-cli*)"),
        allow_rules=("Bash(psql*)", "Bash(mysql*)"),
    ),
    Category(
        "bulk_delete", "Recursive / bulk deletion", "approval",
        text_patterns=(r"\brm\s+-\w*r", r"\bdelete (the )?(entire|whole|all)\b", r"\bwipe\b"),
        command_patterns=(r"\brm\s+(-\w*[rR]\w*|--recursive)\b", r"\bfind\b.*-delete", r"\brmtree\b"),
        deny_rules=("Bash(rm -r*)", "Bash(rm -fr*)", "Bash(rm -R*)", "Bash(find * -delete*)"),
        allow_rules=("Bash(rm -r*)",),
    ),
    Category(
        "secrets", "Reading secret files / environment", "approval",
        text_patterns=(r"\.env\b", r"\bapi[- ]?keys?\b", r"\bsecrets?\b", r"\bpasswords?\b",
                       r"\baccess tokens?\b"),
        command_patterns=(r"\bprintenv\b", r"(^|[\s/])\.env(\.\w+)?\b"),
        deny_rules=("Read(**/.env)", "Read(**/.env.*)", "Read(**/*.pem)", "Read(**/*.key)",
                    "Bash(printenv*)"),
    ),
)

# Bash commands the agent may run without asking (matched as Claude Code prefix rules).
DEFAULT_ALLOWED_BASH: tuple[str, ...] = (
    "Bash(git status*)", "Bash(git diff*)", "Bash(git log*)", "Bash(git show*)",
    "Bash(ls*)", "Bash(pwd)", "Bash(mkdir*)",
    "Bash(python*)", "Bash(python3*)", "Bash(pytest*)",
    "Bash(pip install*)", "Bash(pip list*)", "Bash(pip show*)",
    "Bash(ruff*)", "Bash(mypy*)", "Bash(black*)", "Bash(flake8*)",
    "Bash(npm install*)", "Bash(npm ci*)", "Bash(npm test*)", "Bash(npm run *)", "Bash(npm ls*)",
    "Bash(pnpm install*)", "Bash(pnpm test*)", "Bash(pnpm run *)", "Bash(pnpm build*)",
    "Bash(yarn install*)", "Bash(yarn test*)", "Bash(yarn run *)", "Bash(yarn build*)",
    "Bash(npx tsc*)", "Bash(npx eslint*)", "Bash(npx prettier*)", "Bash(npx vitest*)", "Bash(npx jest*)",
    "Bash(cargo build*)", "Bash(cargo test*)", "Bash(cargo check*)", "Bash(cargo clippy*)", "Bash(cargo fmt*)",
    "Bash(go build*)", "Bash(go test*)", "Bash(go vet*)",
    "Bash(make*)", "Bash(cmake*)", "Bash(colcon build*)", "Bash(colcon test*)",
)

# Read-only (question) mode: inspection only.
DEFAULT_READONLY_BASH: tuple[str, ...] = (
    "Bash(git status*)", "Bash(git diff*)", "Bash(git log*)", "Bash(git show*)",
    "Bash(git blame*)", "Bash(git ls-files*)", "Bash(ls*)", "Bash(pwd)", "Bash(wc *)",
)

_READ_TOOLS = ("Read", "Glob", "Grep")
_TASK_TOOLS = _READ_TOOLS + ("Edit", "Write", "Bash")
_READONLY_TOOLS = _READ_TOOLS + ("Bash",)  # Bash only for the read-only allow-list above


@dataclass
class PolicyDecision:
    verdict: str                                 # "allow" | "needs_approval" | "block"
    blocked: list[str] = field(default_factory=list)
    needs_approval: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return self.verdict == "allow"


class Policy:
    def __init__(
        self,
        categories: tuple[Category, ...] = DEFAULT_CATEGORIES,
        allowed_bash: tuple[str, ...] = DEFAULT_ALLOWED_BASH,
        readonly_bash: tuple[str, ...] = DEFAULT_READONLY_BASH,
    ):
        self.categories = tuple(categories)
        self.allowed_bash = tuple(allowed_bash)
        self.readonly_bash = tuple(readonly_bash)
        self._text = {c.id: [re.compile(p, re.I) for p in c.text_patterns] for c in self.categories}
        self._cmd = {c.id: [re.compile(p, re.I) for p in c.command_patterns] for c in self.categories}

    # ------------------------------------------------------------------ #
    #  Extension                                                           #
    # ------------------------------------------------------------------ #

    def with_category(self, category: Category) -> "Policy":
        others = tuple(c for c in self.categories if c.id != category.id)
        return Policy(others + (category,), self.allowed_bash, self.readonly_bash)

    def with_allowed_bash(self, *rules: str) -> "Policy":
        return Policy(self.categories, self.allowed_bash + tuple(rules), self.readonly_bash)

    @property
    def approvable_ids(self) -> tuple[str, ...]:
        return tuple(c.id for c in self.categories if c.verdict == "approval")

    def check_approvals(self, approvals) -> frozenset[str]:
        """Validate caller-supplied approval ids; block-verdict and unknown ids are errors."""
        approved = frozenset(approvals or ())
        unknown = approved - {c.id for c in self.categories}
        if unknown:
            raise ValueError(f"Unknown approval categories: {sorted(unknown)}")
        unapprovable = approved - set(self.approvable_ids)
        if unapprovable:
            raise ValueError(f"Categories that can never be approved: {sorted(unapprovable)}")
        return approved

    # ------------------------------------------------------------------ #
    #  Claude Code permission rules                                        #
    # ------------------------------------------------------------------ #

    def tools(self, read_only: bool) -> list[str]:
        return list(_READONLY_TOOLS if read_only else _TASK_TOOLS)

    def allow_rules(self, read_only: bool, approved: frozenset[str] = frozenset()) -> list[str]:
        if read_only:
            rules = ["Read(./**)", "Glob", "Grep", *self.readonly_bash]
        else:
            rules = ["Read(./**)", "Glob", "Grep", "Edit(./**)", "Write(./**)", *self.allowed_bash]
            for c in self.categories:
                if c.verdict == "approval" and c.id in approved:
                    rules.extend(c.allow_rules)
        return _dedupe(rules)

    def deny_rules(self, approved: frozenset[str] = frozenset()) -> list[str]:
        rules: list[str] = []
        for c in self.categories:
            if c.verdict == "approval" and c.id in approved:
                continue
            rules.extend(c.deny_rules)
        return _dedupe(rules)

    # ------------------------------------------------------------------ #
    #  Pre-flight screening of the user's request                          #
    # ------------------------------------------------------------------ #

    def evaluate_text(self, text: str, approved: frozenset[str] = frozenset()) -> PolicyDecision:
        blocked: list[str] = []
        needs: list[str] = []
        reasons: list[str] = []
        for c in self.categories:
            if not any(rx.search(text) for rx in self._text[c.id]):
                continue
            if c.verdict == "block":
                blocked.append(c.id)
                reasons.append(f"{c.id}: {c.description} is not permitted")
            elif c.id not in approved:
                needs.append(c.id)
                reasons.append(f"{c.id}: {c.description} requires explicit approval")
        if blocked:
            return PolicyDecision("block", blocked, needs, reasons)
        if needs:
            return PolicyDecision("needs_approval", blocked, needs, reasons)
        return PolicyDecision("allow")

    # ------------------------------------------------------------------ #
    #  Post-hoc audit of what the agent says it did                        #
    # ------------------------------------------------------------------ #

    def audit_commands(self, commands: list[str], approved: frozenset[str] = frozenset()) -> list[str]:
        found: list[str] = []
        for cmd in commands:
            for c in self.categories:
                if c.verdict == "approval" and c.id in approved:
                    continue
                if any(rx.search(cmd) for rx in self._cmd[c.id]):
                    found.append(f"agent reported running a {c.id} command: {cmd[:120]}")
                    break
        return found

    @staticmethod
    def audit_paths(project_path: str | Path, paths: list[str]) -> list[str]:
        root = Path(project_path).resolve()
        found: list[str] = []
        for raw in paths:
            candidate = Path(raw).expanduser()
            resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
            if not resolved.is_relative_to(root):
                found.append(f"agent reported a change outside the project: {raw}")
        return found


def default_policy() -> Policy:
    return Policy()


def _dedupe(items) -> list[str]:
    return list(dict.fromkeys(items))
