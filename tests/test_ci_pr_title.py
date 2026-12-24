"""CI's pr-title check must leave room for the " (#NN)" the squash adds.

The regex bounds only the description (60 characters), so a title of up to
about 80 characters passed, and #32, #37 and #43 landed with 73- and
74-character subjects against the 72 rule (discord-transcript-bot-3u4).
"""

import os
import shutil
import subprocess

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _check(title: str, author: str = "jimbottle") -> bool:
    with open(os.path.join(ROOT, ".github", "workflows", "ci.yml")) as fh:
        workflow = yaml.safe_load(fh)
    script = workflow["jobs"]["pr-title"]["steps"][0]["run"]
    env = {**os.environ, "TITLE": title, "AUTHOR": author}
    done = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True
    )
    return done.returncode == 0


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_title_must_fit_the_squash_subject():
    head = "fix(llm): "
    assert _check(head + "x" * (65 - len(head)))
    assert not _check(head + "x" * (66 - len(head)))
    # the #43 title: its squash subject was 74 characters
    assert not _check(
        "fix(llm): answer a non-ASCII session id as unknown, not with a crash"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_conventional_commit_pattern_still_applies():
    assert _check("refactor: remove dead code and correct stale docs")
    assert not _check("Remove dead code")
    assert not _check("fix(LLM): upper-case scope")


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_dependabot_titles_are_held_to_the_pattern_only():
    """Dependabot's group titles run to 66 characters and cannot be
    changed here; a red check on every one would only be noise."""
    title = "build(deps): bump the deps group across 1 directory with 5 updates"
    assert len(title) == 66
    assert _check(title, author="dependabot[bot]")
    assert not _check(title)
    assert not _check("Bump the deps group", author="dependabot[bot]")
