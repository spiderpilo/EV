"""Persistent registry of software projects EV may delegate coding work to.

State lives in one JSON file:
    {"version": 1, "selected": "<key>|null",
     "projects": {"<key>": {"name", "path", "type", "description"}},
     "sessions": {"<key>": "<last agent session id>"}}
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from ev.coding.models import Project

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
DIR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Never allowed as a project root (exact match) ...
_FORBIDDEN_EXACT = ("/", "/home", "/root", "/etc", "/usr", "/bin", "/sbin", "/lib", "/var",
                    "/boot", "/dev", "/proc", "/sys", "/opt", "/tmp")
# ... or anything inside these trees.
_FORBIDDEN_TREES = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/boot", "/dev", "/proc", "/sys")
_SENSITIVE_HOME_DIRS = (".ssh", ".gnupg", ".aws", ".kube", ".config", ".mozilla", ".docker")

_MANIFESTS = ("package.json", "pyproject.toml", "requirements.txt", "setup.py", "Cargo.toml",
              "package.xml", "CMakeLists.txt", "go.mod", "Makefile")


class RegistryError(Exception):
    """A registry operation was rejected (bad path, unknown key, name clash...)."""


def slugify(name: str) -> str:
    key = re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-._")
    if not KEY_RE.match(key):
        raise RegistryError(f"Cannot derive a valid project key from {name!r}")
    return key


def validate_project_path(path: str | os.PathLike) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise RegistryError(f"Path does not exist: {p}")
    if not p.is_dir():
        raise RegistryError(f"Path is not a directory: {p}")

    home = Path.home().resolve()
    if str(p) in _FORBIDDEN_EXACT or p == home:
        raise RegistryError(f"Refusing to use {p} as a project root")
    if any(p.is_relative_to(t) for t in _FORBIDDEN_TREES):
        raise RegistryError(f"Refusing to use a system directory as a project: {p}")
    if any(p.is_relative_to(home / d) for d in _SENSITIVE_HOME_DIRS):
        raise RegistryError(f"Refusing to use a credentials/config directory as a project: {p}")
    return p


def detect_project_type(path: Path) -> str:
    def has(name: str) -> bool:
        return (path / name).exists()

    if has("package.json"):
        try:
            pkg = json.loads((path / "package.json").read_text())
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            if "react" in deps:
                return "react"
        except (OSError, ValueError, AttributeError):
            pass
        return "node"
    if has("package.xml") or has("colcon.meta"):
        return "ros2"
    if has("pyproject.toml") or has("requirements.txt") or has("setup.py"):
        return "python"
    if has("Cargo.toml"):
        return "rust"
    if has("CMakeLists.txt"):
        return "cpp"
    if has("go.mod"):
        return "go"
    return "generic"


class ProjectRegistry:
    def __init__(self, path: str | os.PathLike, projects_root: str | os.PathLike | None = None):
        self._path = Path(path)
        self._projects_root = Path(projects_root) if projects_root else None

    # ------------------------------------------------------------------ #
    #  Storage                                                             #
    # ------------------------------------------------------------------ #

    def _load(self) -> dict:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError) as e:
            raise RegistryError(f"Project registry {self._path} is unreadable: {e}") from e
        if not isinstance(data, dict):
            raise RegistryError(f"Project registry {self._path} is malformed")
        data.setdefault("version", 1)
        data.setdefault("selected", None)
        data.setdefault("projects", {})
        data.setdefault("sessions", {})
        return data

    def _save(self, data: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".projects-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(tmp, self._path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @staticmethod
    def _to_project(key: str, entry: dict) -> Project:
        return Project(
            key=key,
            name=entry.get("name", key),
            path=entry["path"],
            type=entry.get("type", "generic"),
            description=entry.get("description", ""),
        )

    # ------------------------------------------------------------------ #
    #  Registry operations                                                 #
    # ------------------------------------------------------------------ #

    def list_projects(self) -> list[Project]:
        data = self._load()
        return [self._to_project(k, v) for k, v in sorted(data["projects"].items())]

    def register_project(
        self,
        key: str,
        path: str | os.PathLike,
        *,
        name: str | None = None,
        project_type: str | None = None,
        description: str = "",
        replace: bool = False,
    ) -> Project:
        key = key.strip().lower()
        if not KEY_RE.match(key):
            raise RegistryError(
                f"Invalid project key {key!r}: use lowercase letters, digits, '.', '_' or '-'"
            )
        resolved = validate_project_path(path)
        data = self._load()
        existing = data["projects"].get(key)
        if existing and not replace and existing["path"] != str(resolved):
            raise RegistryError(
                f"Project key {key!r} is already registered for {existing['path']}"
            )
        data["projects"][key] = {
            "name": name or key,
            "path": str(resolved),
            "type": (project_type or detect_project_type(resolved)).lower(),
            "description": description,
        }
        self._save(data)
        return self._to_project(key, data["projects"][key])

    def unregister_project(self, key: str) -> None:
        data = self._load()
        if key not in data["projects"]:
            raise RegistryError(f"Unknown project: {key!r}")
        del data["projects"][key]
        data["sessions"].pop(key, None)
        if data["selected"] == key:
            data["selected"] = None
        self._save(data)

    def get_project(self, name: str) -> Project:
        """Resolve by key, then case-insensitive key/name, then unique substring."""
        data = self._load()
        projects = data["projects"]
        needle = name.strip().lower()

        candidates = [k for k in projects if k == needle]
        if not candidates:
            candidates = [k for k, v in projects.items()
                          if k.lower() == needle or v.get("name", "").lower() == needle]
        if not candidates:
            candidates = [k for k, v in projects.items()
                          if needle and (needle in k or needle in v.get("name", "").lower())]
        if not candidates:
            raise RegistryError(f"Unknown project: {name!r}")
        if len(candidates) > 1:
            raise RegistryError(f"{name!r} is ambiguous: matches {', '.join(sorted(candidates))}")

        project = self._to_project(candidates[0], projects[candidates[0]])
        # Re-validate on every use: the directory may have moved since registration.
        try:
            validate_project_path(project.path)
        except RegistryError as e:
            raise RegistryError(f"Project {project.key!r} is no longer usable: {e}") from e
        return project

    def select_project(self, name: str) -> Project:
        project = self.get_project(name)
        data = self._load()
        data["selected"] = project.key
        self._save(data)
        return project

    def selected_project(self) -> Project | None:
        key = self._load()["selected"]
        return self.get_project(key) if key else None

    # ------------------------------------------------------------------ #
    #  Agent session bookkeeping (lets follow-up questions resume context)  #
    # ------------------------------------------------------------------ #

    def set_session(self, key: str, session_id: str | None) -> None:
        data = self._load()
        if session_id:
            data["sessions"][key] = session_id
        else:
            data["sessions"].pop(key, None)
        self._save(data)

    def get_session(self, key: str) -> str | None:
        return self._load()["sessions"].get(key)

    # ------------------------------------------------------------------ #
    #  Discovery and creation                                              #
    # ------------------------------------------------------------------ #

    def discover(self, root: str | os.PathLike | None = None) -> list[Project]:
        """Register project-looking directories directly under `root`."""
        base = Path(root) if root else self._projects_root
        if base is None or not base.is_dir():
            raise RegistryError(f"Discovery root does not exist: {base}")
        known_paths = {p.path for p in self.list_projects()}
        known_keys = {p.key for p in self.list_projects()}
        added: list[Project] = []
        for child in sorted(base.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            looks_like_project = (child / ".git").exists() or any((child / m).exists() for m in _MANIFESTS)
            if not looks_like_project or str(child.resolve()) in known_paths:
                continue
            try:
                key = slugify(child.name)
            except RegistryError:
                continue
            if key in known_keys:
                continue
            try:
                added.append(self.register_project(key, child, name=child.name))
            except RegistryError:
                continue
            known_keys.add(key)
        return added

    def create_project(
        self,
        name: str,
        *,
        project_type: str = "generic",
        description: str = "",
        root: str | os.PathLike | None = None,
        git_init: bool = True,
    ) -> Project:
        """Create an empty project directory (README + git init) and register + select it."""
        if not DIR_NAME_RE.match(name):
            raise RegistryError(
                f"Invalid project name {name!r}: use letters, digits, '.', '_' or '-' "
                "(no spaces or path separators)"
            )
        base = Path(root) if root else self._projects_root
        if base is None:
            raise RegistryError("No projects root configured")
        base = base.expanduser().resolve()
        target = base / name
        if target.parent != base:  # belt and braces against traversal
            raise RegistryError(f"Refusing to create {target}: outside {base}")
        if target.exists():
            raise RegistryError(f"{target} already exists")
        if name.lower() in {p.key for p in self.list_projects()}:
            raise RegistryError(f"A project with key {name.lower()!r} is already registered")

        base.mkdir(parents=True, exist_ok=True)
        target.mkdir()
        readme = f"# {name}\n\n{description}\n" if description else f"# {name}\n"
        (target / "README.md").write_text(readme)
        if git_init:
            try:
                subprocess.run(["git", "init", "-q"], cwd=target, check=False,
                               capture_output=True, timeout=15)
            except (OSError, subprocess.SubprocessError):
                pass  # git missing/broken is not fatal for scaffolding

        project = self.register_project(name.lower(), target, name=name,
                                        project_type=project_type, description=description)
        self.select_project(project.key)
        return project
