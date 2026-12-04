from pathlib import Path

import pytest

from ev.coding.registry import ProjectRegistry, RegistryError, detect_project_type, slugify


def test_register_and_list(registry, project_dir):
    p = registry.register_project("demo", project_dir, description="a demo")
    assert p.key == "demo" and p.path == str(project_dir.resolve())
    assert [x.key for x in registry.list_projects()] == ["demo"]


def test_registry_persists_across_instances(registry, project_dir, tmp_path):
    registry.register_project("demo", project_dir)
    registry.select_project("demo")
    again = ProjectRegistry(tmp_path / "data" / "projects.json")
    assert again.selected_project().key == "demo"


def test_unregister_clears_selection_and_session(registry, project_dir):
    registry.register_project("demo", project_dir)
    registry.select_project("demo")
    registry.set_session("demo", "sess-1")
    registry.unregister_project("demo")
    assert registry.list_projects() == []
    assert registry.selected_project() is None
    assert registry.get_session("demo") is None


def test_unregister_unknown(registry):
    with pytest.raises(RegistryError):
        registry.unregister_project("nope")


@pytest.mark.parametrize("bad", ["", "Has Space", "-lead", "a/b", "x" * 80])
def test_invalid_key(registry, project_dir, bad):
    with pytest.raises(RegistryError):
        registry.register_project(bad, project_dir)


def test_invalid_paths(registry, tmp_path):
    with pytest.raises(RegistryError, match="does not exist"):
        registry.register_project("a", tmp_path / "missing")
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(RegistryError, match="not a directory"):
        registry.register_project("b", f)
    for forbidden in ("/", "/etc", str(Path.home())):
        with pytest.raises(RegistryError, match="Refusing"):
            registry.register_project("c", forbidden)


def test_refuses_credential_directories(registry, monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".ssh").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    with pytest.raises(RegistryError, match="credentials"):
        registry.register_project("ssh", fake_home / ".ssh")


def test_key_clash_requires_replace(registry, project_dir, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    registry.register_project("demo", project_dir)
    with pytest.raises(RegistryError, match="already registered"):
        registry.register_project("demo", other)
    registry.register_project("demo", other, replace=True)
    assert registry.get_project("demo").path == str(other.resolve())


def test_select_and_lookup_forms(registry, project_dir, tmp_path):
    other = tmp_path / "robot-arm"
    other.mkdir()
    registry.register_project("demo", project_dir, name="Demo App")
    registry.register_project("robot-arm", other)
    assert registry.select_project("DEMO APP").key == "demo"       # case-insensitive name
    assert registry.get_project("robot").key == "robot-arm"         # unique substring
    with pytest.raises(RegistryError, match="Unknown"):
        registry.select_project("nothing")


def test_ambiguous_lookup(registry, tmp_path):
    for n in ("app-one", "app-two"):
        d = tmp_path / n
        d.mkdir()
        registry.register_project(n, d)
    with pytest.raises(RegistryError, match="ambiguous"):
        registry.get_project("app")


def test_project_that_moved_is_rejected_on_use(registry, tmp_path):
    d = tmp_path / "gone"
    d.mkdir()
    registry.register_project("gone", d)
    d.rmdir()
    with pytest.raises(RegistryError, match="no longer usable"):
        registry.get_project("gone")


def test_create_project(registry, tmp_path):
    p = registry.create_project("telemetry-dashboard", project_type="react", description="dash",
                                root=tmp_path / "projects")
    path = Path(p.path)
    assert path.parent == (tmp_path / "projects").resolve()
    assert (path / "README.md").read_text().startswith("# telemetry-dashboard")
    assert p.type == "react"
    assert registry.selected_project().key == "telemetry-dashboard"


@pytest.mark.parametrize("bad", ["../escape", "a/b", "has space", "", ".hidden", "..", "x" * 100])
def test_create_project_rejects_bad_names(registry, tmp_path, bad):
    with pytest.raises(RegistryError):
        registry.create_project(bad, root=tmp_path / "projects")
    assert not (tmp_path / "escape").exists()


def test_create_project_refuses_existing_directory(registry, tmp_path):
    (tmp_path / "projects" / "taken").mkdir(parents=True)
    with pytest.raises(RegistryError, match="already exists"):
        registry.create_project("taken", root=tmp_path / "projects")


def test_discover(registry, tmp_path):
    root = tmp_path / "projects"
    (root / "alpha" / ".git").mkdir(parents=True)
    (root / "beta").mkdir()
    (root / "beta" / "pyproject.toml").write_text("")
    (root / "notes").mkdir()
    (root / ".hidden").mkdir()
    added = registry.discover(root)
    assert sorted(p.key for p in added) == ["alpha", "beta"]
    assert registry.discover(root) == []  # idempotent


def test_detect_project_type(tmp_path):
    (tmp_path / "package.json").write_text('{"dependencies": {"react": "18"}}')
    assert detect_project_type(tmp_path) == "react"
    (tmp_path / "package.json").write_text("{}")
    assert detect_project_type(tmp_path) == "node"
    (tmp_path / "package.json").unlink()
    (tmp_path / "package.xml").write_text("")
    assert detect_project_type(tmp_path) == "ros2"


def test_slugify():
    assert slugify("My Cool_App!") == "my-cool_app"
    with pytest.raises(RegistryError):
        slugify("!!!")
