"""CI must test on the Python the bot runs (discord-transcript-bot-acp).

The bot runs on Python 3.10 (./venv on the owner's Mac, the Dockerfile's
python:3.10 image), while .python-version gives uv 3.12. If the required
`test` job used 3.12, code that needs 3.11+ would pass CI and fail at import
on game night. These read the files, so they run anywhere.
"""

import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name)) as fh:
        return fh.read()


def _floor() -> str:
    match = re.search(
        r'^requires-python\s*=\s*">=\s*(\d+\.\d+)"', _read("pyproject.toml"), re.M
    )
    assert match, "pyproject.toml must declare requires-python as >=X.Y"
    return match.group(1)


def test_docker_image_runs_the_requires_python_floor():
    match = re.search(r"^FROM python:(\d+\.\d+)", _read("Dockerfile"), re.M)
    assert match, "Dockerfile must build FROM python:X.Y"
    assert match.group(1) == _floor()


def test_ci_test_job_runs_the_requires_python_floor():
    workflow = yaml.safe_load(_read(".github/workflows/ci.yml"))
    steps = workflow["jobs"]["test"]["steps"]
    versions = [
        str(step.get("with", {}).get("python-version"))
        for step in steps
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    ]
    assert versions == [_floor()], (
        "the required test job must set setup-uv's python-version to the "
        f"requires-python floor {_floor()}, got {versions}"
    )
