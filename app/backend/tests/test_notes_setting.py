"""Night 2026-12-12 (D198): the tools that read the author's private research notes take the
notes' folder from a setting. There is no default location. ``HUGIN_NOTES_DIR`` names the
folder, ``--notes`` (the vocabulary build) or ``--research`` (``check_refs``) wins over it, and
a tool that needs the notes and has none stops with one sentence that says what to set.
``check_all`` does not need them: it must pass with the variable unset and an empty HOME.
The other-stack guard of ``scripts/check-supabase-offline.sh`` follows the same rule for
``OTHER_SUPABASE_PROJECT_ID``: unset or empty is red at once, never a skipped check.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

SCRIPTS = REPO_ROOT / "scripts"
BUILDER = SCRIPTS / "build-vocabularies.py"
CASEBUILD = SCRIPTS / "casebuild"
BASH = shutil.which("bash") or "/bin/bash"
ENV = "HUGIN_NOTES_DIR"
OLD_WORD = "va" + "ult"  # the word of the old default location, split so that no file spells it


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {ENV, "OTHER_SUPABASE_PROJECT_ID"}}
    env.update(extra)
    return env


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    return load("build_vocabularies_notes", BUILDER)


@pytest.fixture(scope="module")
def paths() -> ModuleType:
    return load("casebuild_paths_notes", CASEBUILD / "paths.py")


# --- the vocabulary build ------------------------------------------------------------------


def test_the_build_has_no_default_notes_folder(builder):
    assert not hasattr(builder, "DEFAULT_" + OLD_WORD.upper())
    assert OLD_WORD not in BUILDER.read_text(encoding="utf-8").lower()
    with pytest.raises(builder.BuildError, match=ENV):
        builder.notes_root(None, {})


def test_an_empty_variable_is_no_variable(builder):
    with pytest.raises(builder.BuildError, match=ENV):
        builder.notes_root(None, {ENV: ""})


def test_the_message_names_the_variable_and_the_argument(builder):
    with pytest.raises(builder.BuildError) as raised:
        builder.notes_root(None, {})
    assert str(raised.value) == (f"no research notes folder: set {ENV} to it or pass --notes DIR")


def test_the_variable_gives_the_folder(builder, tmp_path):
    assert builder.notes_root(None, {ENV: str(tmp_path)}) == tmp_path


def test_the_argument_wins_over_the_variable(builder, tmp_path):
    other = tmp_path / "other"
    assert builder.notes_root(other, {ENV: str(tmp_path)}) == other


def test_the_build_command_ends_with_the_message_when_nothing_is_set(tmp_path):
    out = tmp_path / "out.yaml"
    done = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(BUILDER), "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=clean_env(HOME=str(tmp_path)),
    )
    assert done.returncode == 1
    assert f"set {ENV}" in done.stderr
    assert not out.exists()


def test_the_build_command_reads_the_notes_from_the_variable(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    done = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(BUILDER), "--out", str(tmp_path / "out.yaml")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=clean_env(**{ENV: str(notes)}),
    )
    # The folder is empty: the build looks for its first note there, and says which.
    assert done.returncode == 1
    assert "D-ABCFG.md" in done.stderr
    assert str(notes) in done.stderr


# --- the case-building tools ---------------------------------------------------------------


def test_no_casebuild_path_points_into_a_home_folder(paths):
    assert not hasattr(paths, "RESEARCH")
    for source in CASEBUILD.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert "Path.home()" not in text, source
        assert OLD_WORD + "/projects" not in text, source


def test_research_dir_is_none_without_argument_or_variable(paths, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert paths.research_dir(None) is None
    monkeypatch.setenv(ENV, "")
    assert paths.research_dir(None) is None


def test_research_dir_takes_the_variable_and_the_argument_wins(paths, monkeypatch, tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    monkeypatch.setenv(ENV, str(here))
    assert paths.research_dir(None) == here
    assert paths.research_dir(there) == there


def test_a_research_folder_that_does_not_exist_ends_the_tool_with_the_message(
    paths, monkeypatch, tmp_path
):
    monkeypatch.setenv(ENV, str(tmp_path / "missing"))
    with pytest.raises(SystemExit) as raised:
        paths.research_dir(None)
    assert ENV in str(raised.value)


@pytest.mark.parametrize("case", ["case-01", "case-06"])
def test_check_all_passes_without_the_variable_and_with_an_empty_home(case, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    done = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / "check_all.py"), case],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env=clean_env(HOME=str(home)),
    )
    assert done.returncode == 0, done.stdout[-600:]
    assert "failed: 0" in done.stdout
    assert (
        "skipped (no research notes)"
        in subprocess.run(  # noqa: S603
            [sys.executable, str(CASEBUILD / "check_refs.py"), case],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            env=clean_env(HOME=str(home)),
        ).stdout
    )


def test_check_all_says_when_check_refs_skipped_its_notes_checks(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    cmd = [sys.executable, str(CASEBUILD / "check_all.py"), "case-06"]
    unset = subprocess.run(  # noqa: S603 (our script, fixed argv)
        cmd, capture_output=True, text=True, timeout=600, check=False, env=clean_env(HOME=str(home))
    )
    line = next(x for x in unset.stdout.splitlines() if " check_refs " in x)
    assert line.startswith("ok   check_refs")
    assert line.endswith("(2 checks skipped: HUGIN_NOTES_DIR is not set)")
    assert unset.returncode == 0
    assert "checks: 8; failed: 0" in unset.stdout


def test_check_all_does_not_claim_a_skip_when_the_notes_are_given(tmp_path):
    notes = tmp_path / "notes"
    (notes / "_evidence3").mkdir(parents=True)
    (notes / "extract").mkdir()
    done = subprocess.run(  # noqa: S603 (our script, fixed argv)
        [sys.executable, str(CASEBUILD / "check_all.py"), "case-06"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env=clean_env(**{ENV: str(notes)}),
    )
    line = next(x for x in done.stdout.splitlines() if " check_refs " in x)
    assert "skipped" not in line


# --- the guard of the boundary test --------------------------------------------------------


def run_guard(tmp_path: Path, project_id: str | None, docker_prints: str = ""):
    """Run a copy of the boundary test with its lib/ present, so that a guard without its
    ``exit`` would go on: make var/, print its first line, call the stack. Fake commands on
    PATH record every call; the fake docker prints ``docker_prints`` to every call."""
    scripts = tmp_path / "scripts"
    (scripts / "lib").mkdir(parents=True)
    shutil.copy(SCRIPTS / "check-supabase-offline.sh", scripts)
    shutil.copy(SCRIPTS / "lib" / "private-var.sh", scripts / "lib")
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    calls = tmp_path / "calls"
    for name in ("docker", "journalctl", "ip", "ss"):
        fake = fakes / name
        body = f'echo "{name} $*" >> "{calls}"\n'
        if name == "docker" and docker_prints:
            body += f"printf '%s\\n' '{docker_prints}'\n"
        fake.write_text("#!/bin/sh\n" + body)
        fake.chmod(0o755)
    extra = {} if project_id is None else {"OTHER_SUPABASE_PROJECT_ID": project_id}
    done = subprocess.run(  # noqa: S603 (a copy of our script, fixed argv)
        [BASH, str(scripts / "check-supabase-offline.sh")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=clean_env(PATH=f"{fakes}:{os.environ['PATH']}", **extra),
    )
    return done, calls


@pytest.mark.parametrize("value", [None, "", " ", " \t "])
def test_the_boundary_test_is_red_at_once_without_the_other_stack_id(tmp_path, value):
    """The guard ends the script on its first line: exactly one message on stderr, nothing on
    stdout, no var/, no call. A guard that prints the message and goes on fails every part."""
    done, calls = run_guard(tmp_path, value)
    assert done.returncode == 1
    assert done.stderr.startswith("FAIL  OTHER_SUPABASE_PROJECT_ID is not set")
    assert len(done.stderr.splitlines()) == 1
    assert done.stdout == ""
    assert not calls.exists()
    assert not (tmp_path / "var").exists()


def test_a_stack_id_that_matches_no_container_is_red_before_the_stack_is_touched(tmp_path):
    done, calls = run_guard(tmp_path, "mistyped_id")
    assert done.returncode == 1
    assert "FAIL  no container of the other stack" in done.stdout
    assert "cannot see the stack it protects" in done.stdout
    assert "== stop" not in done.stdout
    docker_calls = [c for c in calls.read_text().splitlines() if c.startswith("docker")]
    assert docker_calls == ["docker ps --filter name=_mistyped_id --format {{.Names}} {{.ID}}"]


def test_a_stack_id_that_matches_a_container_passes_the_guard(tmp_path):
    """The control: with a container in the first snapshot the script goes on to the stop
    step (and then ends there, because the copy has no CLI)."""
    done, calls = run_guard(tmp_path, "other_id", docker_prints="supabase_db_other_id abc123")
    assert "== stop" in done.stdout
    assert "no container of the other stack" not in done.stdout
    assert "docker ps --filter name=_other_id --format" in calls.read_text()


def test_the_boundary_test_filters_on_the_variable_not_on_a_literal():
    text = (SCRIPTS / "check-supabase-offline.sh").read_text(encoding="utf-8")
    assert '--filter "name=_${OTHER_SUPABASE_PROJECT_ID}"' in text
