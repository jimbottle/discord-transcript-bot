"""The bot runs the packages CI tests (discord-transcript-bot-owi).

uv.lock is the one source of the bot's packages: `make venv` syncs ./venv to
it on the requires-python floor, the Makefile's run targets use that ./venv
(creating it from the lock only when it is missing, never re-syncing it),
preflight fails when ./venv has drifted from the lock, and the Docker image
installs from it. Before this, ./venv and the image were pip installs of
requirements.txt, which pinned only Pycord, so the live bot ran anthropic 1.x
and openai 2.x while CI tested 2.x and 3.x.

These read the files and ask `make -n` what it would run, so they are fast,
offline and never touch a real environment.
"""

import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAKEFILE = os.path.join(ROOT, "Makefile")

# Every Makefile target that runs Python, and the command it ends with.
RUN_TARGETS = {
    "help": "./venv/bin/python main.py --help",
    "start": "./venv/bin/python main.py",
    "web": "cd web && ../venv/bin/python app.py",
    "test": './venv/bin/python -m pytest tests/ -v -m "not integration"',
    "test-integration": "./venv/bin/python -m pytest tests/ -v -m integration",
    "prewarm": "./venv/bin/python scripts/prewarm_models.py",
    "recaps": "./venv/bin/python scripts/recap_sessions.py --generate",
    "capture-session": "CAPTURE_SESSION_AUDIO=1 ./venv/bin/python main.py",
}

needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="no make")


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name)) as fh:
        return fh.read()


def _floor() -> str:
    match = re.search(
        r'^requires-python\s*=\s*">=\s*(\d+\.\d+)"', _read("pyproject.toml"), re.M
    )
    assert match, "pyproject.toml must declare requires-python as >=X.Y"
    return match.group(1)


def _sync_line() -> str:
    return f"UV_PROJECT_ENVIRONMENT=venv uv sync --frozen --python {_floor()}"


def _make_n(target: str, cwd) -> list[str]:
    """The commands `make <target>` would run from `cwd` (no op.env there, so
    no `op run` prefix), without running them."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAKE")}
    env.pop("BOT_PYTHON", None)
    result = subprocess.run(
        ["make", "-n", "-f", MAKEFILE, target],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    # An empty $(RUN) leaves extra spaces; compare commands word by word.
    return [" ".join(line.split()) for line in result.stdout.splitlines() if line]


@needs_make
def test_make_venv_syncs_the_lock_into_venv_on_the_floor_python(tmp_path):
    # Exact sync (no --inexact) with the dev group, so ./venv is the lock's
    # environment and `make test`/preflight find pytest in it.
    os.makedirs(tmp_path / "venv" / "bin")
    (tmp_path / "venv" / "bin" / "python").touch()
    assert _make_n("venv", tmp_path) == [_sync_line()]


@needs_make
def test_run_targets_run_the_venv_python_and_never_resync_it(tmp_path):
    os.makedirs(tmp_path / "venv" / "bin")
    (tmp_path / "venv" / "bin" / "python").touch()
    for target, command in RUN_TARGETS.items():
        assert _make_n(target, tmp_path) == [command], target


@needs_make
def test_run_targets_create_a_missing_venv_from_the_lock(tmp_path):
    for target, command in RUN_TARGETS.items():
        assert _make_n(target, tmp_path) == [_sync_line(), command], target


def test_makefile_names_the_floor_python():
    match = re.search(r"^BOT_PYTHON\s*\?=\s*(\S+)", _read("Makefile"), re.M)
    assert match, "Makefile must set BOT_PYTHON ?= <requires-python floor>"
    assert match.group(1) == _floor()


def test_preflight_fails_when_venv_is_not_the_lock():
    script = _read("scripts/preflight.sh")
    assert re.search(r'^BOT_PYTHON="\$\{BOT_PYTHON:-(\d+\.\d+)\}"', script, re.M)
    assert re.search(
        r'^BOT_PYTHON="\$\{BOT_PYTHON:-' + re.escape(_floor()) + r'\}"', script, re.M
    ), "preflight.sh's default BOT_PYTHON must be the requires-python floor"
    assert (
        'UV_PROJECT_ENVIRONMENT=venv uv sync --frozen --check --python "$BOT_PYTHON"'
        in script
    )
    # The check comes before the tests, so a drifted ./venv fails fast.
    assert script.index("uv sync --frozen --check") < script.index("-m pytest")
    # `make preflight` hands the Makefile's BOT_PYTHON on.
    assert re.search(
        r"^preflight:.*\n\tBOT_PYTHON=\$\(BOT_PYTHON\) \./scripts/preflight\.sh$",
        _read("Makefile"),
        re.M,
    )


def _dockerfile_instructions() -> list[str]:
    text = re.sub(r"\\\n", " ", _read("Dockerfile"))
    return [
        " ".join(line.split())
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_docker_image_installs_from_the_lock():
    steps = _dockerfile_instructions()
    assert not [s for s in steps if "pip install" in s], (
        "the image must install uv.lock's packages, not pip-install "
        "requirements.txt (unpinned)"
    )
    uv_images = [
        s for s in steps if re.match(r"COPY --from=ghcr\.io/astral-sh/uv:\S+ /uv ", s)
    ]
    assert len(uv_images) == 1, steps
    tag = re.match(r"COPY --from=ghcr\.io/astral-sh/uv:(\S+)", uv_images[0]).group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+", tag), f"pin uv's image to a version: {tag}"

    lock_copy = [s for s in steps if s.startswith("COPY ") and " uv.lock " in s]
    assert lock_copy == ["COPY pyproject.toml uv.lock ./"]
    syncs = [s for s in steps if s.startswith("RUN ") and " uv sync " in s]
    assert len(syncs) == 1, steps
    sync = syncs[0]
    for flag in ("--frozen", "--no-dev", "--no-install-project"):
        assert flag in sync.split(), f"uv sync in the image needs {flag}"
    # The image's own interpreter (FROM python:<floor>), never a downloaded
    # one: .python-version says 3.12.
    assert "--python /usr/local/bin/python3" in sync
    assert "UV_PYTHON_DOWNLOADS=never" in sync
    # Installed before the source is copied, so a code change reuses the layer.
    assert steps.index(lock_copy[0]) < steps.index(sync) < steps.index("COPY . .")
    # `python` (the CMD, compose's `python main.py`, the dashboard's bot) is
    # the synced environment's.
    venv = re.search(r"UV_PROJECT_ENVIRONMENT=(\S+)", sync).group(1)
    assert any(
        s.startswith("ENV ") and f"PATH={venv}/bin:" in s.replace('"', "")
        for s in steps
    ), f"put {venv}/bin first on PATH"


def _names(requirements: list[str]) -> set[str]:
    names = set()
    for req in requirements:
        match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", req)
        assert match, req
        names.add(match.group(0).lower().replace("_", "-"))
    return names


def _pyproject_dependencies() -> list[str]:
    block = re.search(
        r"^dependencies\s*=\s*\[(.*?)^\]", _read("pyproject.toml"), re.M | re.S
    )
    assert block, "pyproject.toml must list [project] dependencies"
    return re.findall(r'^\s*"([^"]+)"', block.group(1), re.M)


def test_requirements_txt_is_a_fallback_that_names_the_lock():
    text = _read("requirements.txt")
    header = "\n".join(line for line in text.splitlines()[:6] if line.startswith("#"))
    assert "uv.lock" in header and "make venv" in header, (
        "requirements.txt must say up front that uv.lock is what the bot runs "
        "and `make venv` installs it"
    )
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "-"))
    ]
    deps = _pyproject_dependencies()
    # The Pycord pin is the one that matters for voice receive (DAVE).
    pycord = [d for d in deps if d.startswith("py-cord")]
    assert len(pycord) == 1 and pycord[0] in lines
    assert _names(deps) <= _names(lines), (
        "requirements.txt must list every runtime dependency in pyproject.toml"
    )
