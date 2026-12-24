"""scripts/release.sh releases through a pull request (discord-transcript-bot-wg5).

main only accepts pull requests (ruleset: PR required, strict status checks,
no bypass), so the script bumps on a release/vX.Y.Z branch and opens a PR,
and `--tag` later tags the squash-merged release commit and pushes only the
tag. Each test runs the script in a throwaway repository whose bare "origin"
refuses pushes to main the way the ruleset does. gh, git-cliff and uv are stub
executables on PATH that record their arguments, so nothing reaches the
network or GitHub, and the developer's own git config is shut out.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "release.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git and bash",
)

RECORD = """#!/bin/sh
{{ printf '%s' {name}; printf '\\t%s' "$@"; printf '\\n'; }} >> "$CALLS"
"""

STUBS = {
    "gh": """
case "$1" in
  run) echo success ;;
  pr) echo https://github.com/example/demo/pull/12 ;;
esac
""",
    # `git cliff ...` runs this; it writes the entry the real one would.
    "git-cliff": """
tag=; file=
while [ $# -gt 0 ]; do
  case "$1" in --tag) tag=$2; shift ;; --prepend) file=$2; shift ;; esac
  shift
done
entry="## [${tag#v}] - 2026-12-23"
if [ -n "$file" ]; then
  { echo "$entry"; cat "$file"; } > "$file.new" && mv "$file.new" "$file"
else
  echo "$entry"
fi
""",
    # `uv lock` copies pyproject's version into the lock's own entry.
    "uv": """
if [ "$1" = lock ]; then
  v=$(sed -nE 's/^version = "([^"]+)".*/\\1/p' pyproject.toml | head -1)
  sed -E "s/^version = \\"[^\\"]+\\"/version = \\"$v\\"/" uv.lock > uv.lock.new
  mv uv.lock.new uv.lock
fi
""",
    # Asked to sign: say so, then fail the way a missing key does.
    "fake-gpg": """
exit 1
""",
}

PYPROJECT = '[project]\nname = "demo"\nversion = "{v}"\n'
UV_LOCK = (
    'version = 1\nrevision = 3\n\n[[package]]\nname = "demo"\nversion = "1.0.0"\n'
    'source = { virtual = "." }\n'
)
CHANGELOG = "# Changelog\n\n## [1.0.0] - 2026-11-04\n"

PRE_RECEIVE = """#!/bin/sh
while read old new ref; do
  echo "$ref" >> "{log}"
  if [ "$ref" = refs/heads/main ] && [ -f "{marker}" ]; then
    echo "main only accepts pull requests" >&2
    exit 1
  fi
done
"""


class Release:
    """The throwaway repository, its origin, and what the stubs saw."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.repo = tmp_path / "repo"
        self.origin = tmp_path / "origin.git"
        self.calls = tmp_path / "calls.log"
        self.pushes = tmp_path / "pushes.log"
        self.marker = tmp_path / "main-protected"
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name, body in STUBS.items():
            stub = bin_dir / name
            stub.write_text(RECORD.format(name=name) + body)
            stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        self.gpg = bin_dir / "fake-gpg"
        global_cfg = tmp_path / "global.gitconfig"
        global_cfg.write_text("")
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "GIT_CONFIG_GLOBAL": str(global_cfg),
            "GIT_CONFIG_NOSYSTEM": "1",
            "CALLS": str(self.calls),
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        }

        self.git(tmp_path, "init", "-q", "--bare", "-b", "main", str(self.origin))
        hook = self.origin / "hooks" / "pre-receive"
        hook.write_text(PRE_RECEIVE.format(log=self.pushes, marker=self.marker))
        hook.chmod(0o755)

        self.git(tmp_path, "init", "-q", "-b", "main", str(self.repo))
        for key, value in (
            ("user.name", "Test"),
            ("user.email", "test@example.com"),
            ("commit.gpgsign", "false"),
            ("tag.gpgsign", "false"),
        ):
            self.git(self.repo, "config", key, value)
        (self.repo / "pyproject.toml").write_text(PYPROJECT.format(v="1.0.0"))
        (self.repo / "uv.lock").write_text(UV_LOCK)
        (self.repo / "CHANGELOG.md").write_text(CHANGELOG)
        ci = self.repo / ".github" / "workflows" / "ci.yml"
        ci.parent.mkdir(parents=True)
        ci.write_text("name: ci\n")
        self.git(self.repo, "add", ".")
        self.git(self.repo, "commit", "-q", "-m", "feat: first")
        self.git(self.repo, "remote", "add", "origin", str(self.origin))
        self.git(self.repo, "push", "-q", "-u", "origin", "main")
        self.protect_main()

    def git(self, cwd, *args):
        out = subprocess.run(
            ["git", *args], cwd=cwd, env=self.env, capture_output=True, text=True
        )
        assert out.returncode == 0, out.stderr
        return out.stdout.strip()

    def protect_main(self):
        self.marker.write_text("")
        self.pushes.unlink(missing_ok=True)

    def merge_release(self, subject, version):
        """What a squash-merged release PR leaves on main."""
        (self.repo / "pyproject.toml").write_text(PYPROJECT.format(v=version))
        self.git(self.repo, "commit", "-q", "--allow-empty", "-am", subject)
        self.marker.unlink()
        self.git(self.repo, "push", "-q", "origin", "main")
        self.protect_main()

    def run(self, *args):
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            cwd=self.repo,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def pushed(self):
        return self.pushes.read_text().split() if self.pushes.exists() else []

    def stub_calls(self, name):
        if not self.calls.exists():
            return []
        lines = self.calls.read_text().splitlines()
        return [line.split("\t")[1:] for line in lines if line.split("\t")[0] == name]

    def origin_ref(self, ref):
        out = subprocess.run(
            ["git", "--git-dir", str(self.origin), "rev-parse", "-q", "--verify", ref],
            env=self.env,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() or None


@pytest.fixture
def rel(tmp_path):
    return Release(tmp_path)


def test_bump_pushes_a_release_branch_and_never_main(rel):
    main_before = rel.origin_ref("refs/heads/main")
    out = rel.run("1.1.0")
    assert out.returncode == 0, out.stderr

    assert rel.pushed() == ["refs/heads/release/v1.1.0"]
    assert rel.origin_ref("refs/heads/main") == main_before
    assert rel.origin_ref("refs/tags/v1.1.0") is None
    assert subprocess.run(
        ["git", "rev-parse", "-q", "--verify", "refs/tags/v1.1.0"],
        cwd=rel.repo,
        env=rel.env,
        capture_output=True,
    ).returncode, "the bump step creates no tag"

    branch = "origin/release/v1.1.0"
    assert rel.git(rel.repo, "log", "-1", "--format=%s", branch) == (
        "chore(release): v1.1.0"
    )
    assert "Source: VC Standard §7" in rel.git(
        rel.repo, "log", "-1", "--format=%b", branch
    )
    assert 'version = "1.1.0"' in rel.git(rel.repo, "show", f"{branch}:pyproject.toml")
    assert "## [1.1.0]" in rel.git(rel.repo, "show", f"{branch}:CHANGELOG.md")

    (pr,) = [c for c in rel.stub_calls("gh") if c[:2] == ["pr", "create"]]
    assert pr[pr.index("--title") + 1] == "chore(release): v1.1.0"
    assert pr[pr.index("--base") + 1] == "main"
    assert pr[pr.index("--head") + 1] == "release/v1.1.0"

    # back on an untouched main, ready for the --tag step after the merge
    assert rel.git(rel.repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert rel.git(rel.repo, "rev-parse", "main") == main_before
    assert "--tag 1.1.0" in out.stdout


def test_bump_runs_uv_lock_and_commits_the_lock(rel):
    out = rel.run("1.1.0")
    assert out.returncode == 0, out.stderr
    assert ["lock"] in rel.stub_calls("uv")
    branch = "origin/release/v1.1.0"
    changed = rel.git(rel.repo, "show", "--name-only", "--format=", branch).split()
    assert sorted(changed) == ["CHANGELOG.md", "pyproject.toml", "uv.lock"]
    assert 'version = "1.1.0"' in rel.git(rel.repo, "show", f"{branch}:uv.lock")


def test_bump_refuses_off_main(rel):
    rel.git(rel.repo, "switch", "-q", "-c", "feature")
    out = rel.run("1.1.0")
    assert out.returncode == 1
    assert "not on main" in out.stderr
    assert rel.pushed() == []


def test_tag_refuses_unless_head_is_the_release_commit(rel):
    out = rel.run("--tag", "1.1.0")
    assert out.returncode == 1
    assert "chore(release): v1.1.0" in out.stderr
    assert rel.pushed() == []
    assert rel.origin_ref("refs/tags/v1.1.0") is None


def test_tag_refuses_when_pyproject_has_another_version(rel):
    rel.merge_release("chore(release): v1.1.0 (#12)", version="1.0.0")
    out = rel.run("--tag", "1.1.0")
    assert out.returncode == 1
    assert "1.0.0" in out.stderr
    assert rel.pushed() == []


@pytest.mark.parametrize("suffix", [" (#12)", ""])
def test_tag_tags_the_merged_release_commit_and_pushes_only_the_tag(rel, suffix):
    rel.merge_release(f"chore(release): v1.1.0{suffix}", version="1.1.0")
    out = rel.run("--tag", "1.1.0")
    assert out.returncode == 0, out.stderr

    assert rel.pushed() == ["refs/tags/v1.1.0"]
    assert rel.git(rel.repo, "cat-file", "-t", "v1.1.0") == "tag", "annotated"
    head = rel.git(rel.repo, "rev-parse", "HEAD")
    assert rel.git(rel.repo, "rev-parse", "v1.1.0^{commit}") == head
    assert rel.origin_ref("refs/tags/v1.1.0") == rel.git(
        rel.repo, "rev-parse", "v1.1.0"
    )
    assert rel.stub_calls("gh") == [], "the tag step opens nothing on GitHub"


def test_tag_is_signed_unless_git_config_turns_signing_off(rel):
    """Real releases stay signed: only an explicit tag.gpgSign=false (as in
    this throwaway repo) gives an unsigned tag."""
    rel.merge_release("chore(release): v1.1.0 (#12)", version="1.1.0")
    rel.git(rel.repo, "config", "--unset", "tag.gpgsign")
    rel.git(rel.repo, "config", "gpg.program", str(rel.gpg))
    out = rel.run("--tag", "1.1.0")
    assert out.returncode != 0
    assert rel.stub_calls("fake-gpg"), "git was asked to sign the tag"
    assert rel.pushed() == []
    assert rel.origin_ref("refs/tags/v1.1.0") is None
