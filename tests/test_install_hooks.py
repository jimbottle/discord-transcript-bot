"""scripts/install_hooks.sh in a bd checkout (discord-transcript-bot-a9c).

bd points core.hooksPath at .beads/hooks, where `pre-commit install`
refuses to run, so the script appends its own block to those hooks. Run in
a throwaway repository with the developer's own git config shut out; the
uvx path (no core.hooksPath) is not exercised.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "install_hooks.sh"
BEADS_HOOK = (
    "#!/usr/bin/env sh\n"
    "# --- BEGIN BEADS INTEGRATION v1.0.4 ---\n"
    'bd hooks run pre-commit "$@"\n'
    "# --- END BEADS INTEGRATION v1.0.4 ---\n"
)
BEGIN = "# --- BEGIN PRE-COMMIT CHAIN (scripts/install_hooks.sh) ---"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def env(tmp_path):
    """Git sees only the throwaway repo's config, never the developer's."""
    global_cfg = tmp_path / "global.gitconfig"
    global_cfg.write_text("")
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": str(global_cfg),
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def _git(repo, *args, env):
    subprocess.run(["git", "-C", str(repo), *args], check=True, env=env)


def _repo(tmp_path, env, *, hooks_path=None):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
    hooks = repo / ".beads" / "hooks"
    hooks.mkdir(parents=True)
    (hooks / "pre-commit").write_text(BEADS_HOOK)
    _git(repo, "config", "core.hooksPath", hooks_path or str(hooks), env=env)
    return repo, hooks


def _install(repo, env):
    return subprocess.run(
        ["sh", str(SCRIPT)], cwd=repo, capture_output=True, text=True, env=env
    )


def test_it_chains_pre_commit_after_the_beads_hooks_once(tmp_path, env):
    repo, hooks = _repo(tmp_path, env)
    out = _install(repo, env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("now runs pre-commit") == 2

    pre = (hooks / "pre-commit").read_text()
    assert pre.startswith(BEADS_HOOK), "bd's own block is kept, and runs first"
    assert pre.count(BEGIN) == 1
    assert "--hook-type=pre-commit" in pre and "|| exit $?" in pre

    msg = (hooks / "commit-msg").read_text()
    assert msg.startswith("#!/usr/bin/env sh\n")
    assert "--hook-type=commit-msg" in msg
    for hook in ("pre-commit", "commit-msg"):
        assert os.access(hooks / hook, os.X_OK)
        subprocess.run(["sh", "-n", str(hooks / hook)], check=True)

    # a second run changes nothing
    assert _install(repo, env).stdout.count("already runs pre-commit") == 2
    assert (hooks / "pre-commit").read_text() == pre
    assert (hooks / "commit-msg").read_text() == msg


def test_a_relative_hooks_path_is_resolved_in_the_repo(tmp_path, env):
    repo, hooks = _repo(tmp_path, env, hooks_path=".beads/hooks")
    assert _install(repo, env).returncode == 0
    assert BEGIN in (hooks / "commit-msg").read_text()


def test_without_uvx_the_hook_refuses_the_commit(tmp_path, env):
    """The checks never fail open: no uvx, no commit."""
    repo, hooks = _repo(tmp_path, env)
    _install(repo, env)
    msg = tmp_path / "MSG"
    msg.write_text("fix: x\n")
    bare = {**env, "PATH": "/usr/bin:/bin"}  # neither uvx nor bd
    run = subprocess.run(
        ["sh", str(hooks / "commit-msg"), str(msg)],
        cwd=repo,
        capture_output=True,
        text=True,
        env=bare,
    )
    assert run.returncode == 1
    assert "uvx not found" in run.stderr


def test_a_shared_hooks_path_is_never_edited(tmp_path, env):
    """A global core.hooksPath serves every repository: a block there would
    run this repo's hook command in all of them."""
    shared = tmp_path / "shared-hooks"
    shared.mkdir()
    (shared / "pre-commit").write_text("#!/bin/sh\n")
    Path(env["GIT_CONFIG_GLOBAL"]).write_text(f"[core]\n\thooksPath = {shared}\n")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)

    out = _install(repo, env)
    assert out.returncode == 1
    assert "outside this repository" in out.stderr
    assert (shared / "pre-commit").read_text() == "#!/bin/sh\n"
    assert not (shared / "commit-msg").exists()


def test_a_local_hooks_path_outside_the_checkout_is_never_edited(tmp_path, env):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    repo, _ = _repo(tmp_path, env, hooks_path=str(elsewhere))
    out = _install(repo, env)
    assert out.returncode == 1
    assert "outside this checkout" in out.stderr
    assert list(elsewhere.iterdir()) == []
