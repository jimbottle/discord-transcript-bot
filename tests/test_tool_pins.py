"""The commit hook and CI's pre-commit job must lint with the same ruff as
`uv run ruff` (discord-transcript-bot-3x2).

Dependabot moves the pyproject pin but does not watch .pre-commit-config.yaml,
so without this check the two drift apart silently and one ruff can reformat
what the other accepts.
"""

import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pyproject_ruff() -> str:
    # A regex, not tomllib: the bot's ./venv runs Python 3.10, which has none.
    with open(os.path.join(ROOT, "pyproject.toml")) as fh:
        pins = re.findall(r'"ruff\s*([^"]*)"', fh.read())
    assert len(pins) == 1, f"expected one ruff pin in pyproject.toml, found {pins}"
    match = re.fullmatch(r"==\s*([\w.]+)", pins[0].strip())
    assert match, f"ruff must be pinned exactly in pyproject.toml, got {pins[0]!r}"
    return match.group(1)


def _pre_commit_ruff() -> str:
    with open(os.path.join(ROOT, ".pre-commit-config.yaml")) as fh:
        config = yaml.safe_load(fh)
    revs = [
        repo["rev"]
        for repo in config["repos"]
        if repo["repo"].rstrip("/").endswith("astral-sh/ruff-pre-commit")
    ]
    assert len(revs) == 1, f"expected one ruff-pre-commit repo, found {revs}"
    return revs[0].removeprefix("v")


def test_pre_commit_ruff_matches_the_project_pin():
    assert _pre_commit_ruff() == _pyproject_ruff(), (
        "bump the astral-sh/ruff-pre-commit rev in .pre-commit-config.yaml "
        "to the ruff version pinned in pyproject.toml"
    )


def test_requirements_txt_pins_the_same_ruff():
    """The ./venv and the Docker image install from requirements.txt, which
    listed black and pylint long after ruff replaced them (3u4)."""
    with open(os.path.join(ROOT, "requirements.txt")) as fh:
        lines = [line.split("#")[0].strip() for line in fh]
    assert not {"black", "pylint"} & set(lines), "ruff replaced black and pylint"
    pins = [line for line in lines if re.match(r"ruff\b", line)]
    assert pins == [f"ruff=={_pyproject_ruff()}"], pins
