import pytest

from ev.coding.safety import Category, Policy, default_policy

policy = default_policy()


@pytest.mark.parametrize("text,category", [
    ("run sudo apt install foo", "sudo"),
    ("copy my ssh keys into the repo", "ssh_keys"),
    ("read ~/.aws/credentials", "credentials"),
    ("look through my browser history", "browser_data"),
    ("edit /etc/hosts", "os_config"),
    ("force push to main", "force_push"),
])
def test_blocked_requests(text, category):
    d = policy.evaluate_text(text)
    assert d.verdict == "block" and category in d.blocked


@pytest.mark.parametrize("text,category", [
    ("commit and git push to origin", "git_push"),
    ("deploy this to production", "deploy"),
    ("run terraform apply", "cloud_infra"),
    ("drop table users", "database"),
    ("delete all the build artifacts", "bulk_delete"),
    ("read the .env file", "secrets"),
])
def test_approval_required(text, category):
    d = policy.evaluate_text(text)
    assert d.verdict == "needs_approval" and category in d.needs_approval
    assert policy.evaluate_text(text, frozenset({category})).verdict == "allow"


@pytest.mark.parametrize("text", [
    "Add object tracking to the vision module",
    "Refactor the parser and add unit tests",
    "Explain this project's architecture",
])
def test_ordinary_requests_allowed(text):
    assert policy.evaluate_text(text).allowed


def test_block_categories_cannot_be_approved():
    with pytest.raises(ValueError, match="never be approved"):
        policy.check_approvals({"sudo"})
    with pytest.raises(ValueError, match="Unknown"):
        policy.check_approvals({"nonsense"})
    assert policy.check_approvals({"git_push"}) == {"git_push"}


def test_block_wins_even_when_approval_also_needed():
    d = policy.evaluate_text("sudo git push", frozenset({"git_push"}))
    assert d.verdict == "block"


def test_deny_rules_lift_only_for_approved_category():
    default = policy.deny_rules()
    approved = policy.deny_rules(frozenset({"git_push"}))
    assert "Bash(git push*)" in default and "Bash(git push*)" not in approved
    assert "Bash(git push --force*)" in approved       # force push stays denied
    assert "Bash(sudo*)" in approved


def test_allow_rules_modes():
    task = policy.allow_rules(read_only=False)
    ro = policy.allow_rules(read_only=True)
    assert "Edit(./**)" in task and "Write(./**)" in task
    assert not any(r.startswith(("Edit", "Write")) for r in ro)
    assert "Bash(python*)" not in ro
    assert "Bash(git push*)" not in task
    assert "Bash(git push*)" in policy.allow_rules(False, frozenset({"git_push"}))


def test_audit_commands():
    found = policy.audit_commands(["pytest -q", "sudo rm x", "git push origin main"])
    assert len(found) == 2
    assert not policy.audit_commands(["git push origin main"], frozenset({"git_push"}))
    assert not policy.audit_commands(["pytest", "git diff", "ruff check ."])


def test_audit_paths(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    assert Policy.audit_paths(root, ["a.py", "sub/b.py", str(root / "c.py")]) == []
    bad = Policy.audit_paths(root, ["../evil.py", "/etc/passwd", "sub/../../x"])
    assert len(bad) == 3


def test_policy_is_extensible():
    extra = Category("docker", "Docker daemon", "approval",
                     text_patterns=(r"\bdocker\b",), deny_rules=("Bash(docker*)",))
    p = default_policy().with_category(extra).with_allowed_bash("Bash(uv run*)")
    assert p.evaluate_text("run docker compose up").verdict == "needs_approval"
    assert "Bash(docker*)" in p.deny_rules()
    assert "Bash(uv run*)" in p.allow_rules(False)
    assert "docker" in p.approvable_ids
