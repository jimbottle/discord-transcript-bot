"""Unit tests for BotManager status / external-bot detection.

BotManager() has no side effects at construction. We exercise status()
with _find_bot_pid and _read_health monkeypatched so the tests never
shell out to pgrep or read the real health file.

Regression guard: the dashboard used to report "stopped" for any bot
it didn't spawn itself (`make start`, a detached run), so it was blind
to the bot it's supposed to monitor.
"""

import os

import pytest

import bot_manager as bm_mod
from bot_manager import BotManager


def _bm(monkeypatch, *, pid, health):
    bm = BotManager()
    monkeypatch.setattr(bm, "_find_bot_pid", lambda health=None: pid)
    monkeypatch.setattr(bm, "_read_health", lambda: health)
    return bm


def test_not_spawned_no_external_process_is_stopped(monkeypatch):
    bm = _bm(monkeypatch, pid=None, health={"phase": "ready"})
    assert bm.status() == {"status": "stopped", "pid": None, "external": False}


def test_stale_health_without_process_is_stopped(monkeypatch):
    # health file present but no live process -> still stopped (don't
    # let a crashed run's leftover file read as running).
    bm = _bm(monkeypatch, pid=None, health={"phase": "ready"})
    assert bm.status()["status"] == "stopped"


def test_process_without_health_is_stopped(monkeypatch):
    bm = _bm(monkeypatch, pid=4321, health=None)
    assert bm.status() == {"status": "stopped", "pid": None, "external": False}


def test_external_ready_detected(monkeypatch):
    bm = _bm(
        monkeypatch,
        pid=4321,
        health={"phase": "ready", "checks": {"x": {"ok": True}}},
    )
    s = bm.status()
    assert s["status"] == "ready"
    assert s["pid"] == 4321
    assert s["external"] is True
    assert s["checks"] == {"x": {"ok": True}}


def test_external_failed_maps_to_unhealthy(monkeypatch):
    bm = _bm(monkeypatch, pid=99, health={"phase": "failed"})
    s = bm.status()
    assert s["status"] == "unhealthy"
    assert s["external"] is True


def test_external_initializing_carries_current_check(monkeypatch):
    bm = _bm(
        monkeypatch,
        pid=7,
        health={"phase": "initializing", "current_check": "whisper_model"},
    )
    s = bm.status()
    assert s["status"] == "initializing"
    assert s["current_check"] == "whisper_model"
    assert s["external"] is True


def test_status_from_health_unknown_phase_is_starting():
    bm = BotManager()
    assert (
        bm._status_from_health({"phase": "weird"}, 1, external=False)["status"]
        == "starting"
    )


def test_status_from_health_missing_file_is_starting():
    bm = BotManager()
    out = bm._status_from_health(None, 1, external=True)
    assert out == {"status": "starting", "pid": 1, "checks": {}, "external": True}


# ── _find_bot_pid: which process is the bot (roborev #797, -93b) ───────

PY = "/usr/bin/python3"
DECOY = "/Users/x/mcp-servers/google_workspace_mcp/main.py --tool-tier extended"


class _FakeRun:
    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode


def _procs(monkeypatch, bm, procs, pgrep="", returncode=0):
    """procs: pid -> (command, cwd). pgrep: what the scan returns."""
    monkeypatch.setattr(
        bm_mod.subprocess, "run", lambda *a, **k: _FakeRun(pgrep, returncode)
    )
    monkeypatch.setattr(bm, "_proc_command", lambda pid: procs.get(pid, (None,))[0])
    monkeypatch.setattr(bm, "_proc_cwd", lambda pid: procs.get(pid, (None, None))[1])


def test_runs_project_main_accepts_the_ways_the_bot_is_started():
    root = bm_mod.PROJECT_ROOT
    ok = bm_mod.BotManager._runs_project_main
    assert ok(f"{PY} main.py", root)
    assert ok(f"{PY} main.py -v", root)
    assert ok(f"{PY} ./main.py", root)
    assert ok(f"{PY} {os.path.join(root, 'main.py')}", "/somewhere/else")


def test_runs_project_main_rejects_other_main_py():
    root = bm_mod.PROJECT_ROOT
    ok = bm_mod.BotManager._runs_project_main
    # The 2026-11-10 case: an MCP server started from this directory.
    assert not ok(f"{PY} {DECOY}", root)
    assert not ok(f"{PY} /a b/Claude Extensions/workspace-mcp/main.py", root)
    assert not ok(f"{PY} main.py", "/somewhere/else")
    assert not ok(f"{PY} {os.path.join(root, 'main.py')}.bak", root)
    assert not ok(None, root)
    assert not ok(f"{PY} main.py", None)


def test_scan_skips_a_decoy_main_py_in_the_project_directory(monkeypatch):
    root = bm_mod.PROJECT_ROOT
    bm = BotManager()
    procs = {
        999: (f"{PY} main.py", "/somewhere/else"),
        44875: (f"{PY} {DECOY}", root),
        49074: (f"{PY} main.py", root),
    }
    _procs(monkeypatch, bm, procs, pgrep="999\n44875\nnope\n49074\n")
    assert bm._find_bot_pid() == 49074
    assert bm._find_bot_pid({"phase": "ready"}) == 49074


def test_scan_finds_nothing_when_only_the_decoy_runs(monkeypatch):
    bm = BotManager()
    _procs(
        monkeypatch,
        bm,
        {44875: (f"{PY} {DECOY}", bm_mod.PROJECT_ROOT)},
        pgrep="44875\n",
    )
    assert bm._find_bot_pid() is None


def test_recorded_pid_wins_over_the_scan(monkeypatch):
    root = bm_mod.PROJECT_ROOT
    bm = BotManager()
    procs = {44875: (f"{PY} main.py", root), 49074: (f"{PY} main.py", root)}
    _procs(monkeypatch, bm, procs, pgrep="44875\n49074\n")
    assert bm._find_bot_pid({"phase": "ready", "pid": 49074}) == 49074


def test_recorded_pid_that_died_is_not_replaced_by_a_scan(monkeypatch):
    # The bot crashed and left its health file; nothing else may stand
    # in for it, least of all the decoy.
    root = bm_mod.PROJECT_ROOT
    bm = BotManager()
    _procs(monkeypatch, bm, {44875: (f"{PY} {DECOY}", root)}, pgrep="44875\n")
    assert bm._find_bot_pid({"phase": "ready", "pid": 49074}) is None


def test_recorded_pid_reused_by_another_program_is_not_the_bot(monkeypatch):
    bm = BotManager()
    _procs(monkeypatch, bm, {49074: ("/usr/bin/vim notes.txt", "/tmp")})
    assert bm._find_bot_pid({"phase": "ready", "pid": 49074}) is None


def test_crashed_bot_with_stale_health_and_decoy_reads_stopped(monkeypatch):
    bm = BotManager()
    _procs(
        monkeypatch,
        bm,
        {44875: (f"{PY} {DECOY}", bm_mod.PROJECT_ROOT)},
        pgrep="44875\n",
    )
    monkeypatch.setattr(bm, "_read_health", lambda: {"phase": "ready", "pid": 49074})
    assert bm.status() == {"status": "stopped", "pid": None, "external": False}


def test_find_bot_pid_swallows_subprocess_error(monkeypatch):
    bm = BotManager()

    def boom(*a, **k):
        raise OSError("pgrep not found")

    monkeypatch.setattr(bm_mod.subprocess, "run", boom)
    assert bm._find_bot_pid() is None


def test_real_decoy_process_is_not_the_bot(tmp_path):
    """End to end with real ps/lsof: a live `python <elsewhere>/main.py`
    whose cwd is this project is not the bot."""
    import subprocess
    import sys
    import time

    decoy = tmp_path / "main.py"
    decoy.write_text("import time\ntime.sleep(30)\n")
    proc = subprocess.Popen([sys.executable, str(decoy)], cwd=bm_mod.PROJECT_ROOT)
    try:
        bm = BotManager()
        deadline = time.time() + 5
        while bm._proc_cwd(proc.pid) is None and time.time() < deadline:
            time.sleep(0.05)
        assert os.path.realpath(bm._proc_cwd(proc.pid)) == os.path.realpath(
            bm_mod.PROJECT_ROOT
        )
        assert "main.py" in bm._proc_command(proc.pid)
        assert bm._is_bot(proc.pid) is False
        assert bm._find_bot_pid({"phase": "ready", "pid": proc.pid}) is None
    finally:
        proc.kill()
        proc.wait()


# ── stop() on a bot the dashboard did not start (discord-transcript-bot-vc7) ──


def _external(monkeypatch, tmp_path, *, pid, is_bot=True, exited=True):
    """A BotManager that sees an external bot at `pid`, with the signal and
    the exit check recorded instead of touching a real process."""
    health = tmp_path / "health_status.json"
    state = tmp_path / "bot_state.json"
    health.write_text('{"phase": "ready"}')
    state.write_text("{}")
    monkeypatch.setattr(bm_mod, "HEALTH_STATUS_FILE", str(health))
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(state))
    monkeypatch.setattr(bm_mod, "EXTERNAL_STOP_WAIT_S", 0.2)
    monkeypatch.setattr(bm_mod, "EXTERNAL_STOP_POLL_S", 0.01)
    bm = BotManager()
    signals = []
    monkeypatch.setattr(bm, "_find_bot_pid", lambda health=None: pid)
    monkeypatch.setattr(bm, "_is_bot", lambda p: is_bot)
    monkeypatch.setattr(bm, "_signal", lambda p, sig: signals.append((p, sig)))
    monkeypatch.setattr(bm, "_exited", lambda p: exited)
    return bm, signals, health, state


def test_stop_external_sends_sigint_and_clears_state_files(monkeypatch, tmp_path):
    import signal

    bm, signals, health, state = _external(monkeypatch, tmp_path, pid=4321)
    assert bm.stop() is True
    assert signals == [(4321, signal.SIGINT)]
    assert not health.exists() and not state.exists()
    assert bm._stopping_pid is None


def test_stop_external_rechecks_the_pid_before_signalling(monkeypatch, tmp_path):
    """The pid comes from a file and can be reused: no signal unless it is
    still this project's main.py right before sending."""
    bm, signals, health, _ = _external(monkeypatch, tmp_path, pid=4321, is_bot=False)
    assert bm.stop() is False
    assert signals == []
    assert health.exists()


def test_stop_external_without_health_or_bot_does_nothing(monkeypatch, tmp_path):
    bm, signals, health, _ = _external(monkeypatch, tmp_path, pid=None)
    assert bm.stop() is False
    health.unlink()
    monkeypatch.setattr(bm, "_find_bot_pid", lambda health=None: 4321)
    assert bm.stop() is False
    assert signals == []


def test_stop_external_slow_exit_is_stopping_and_never_signalled_twice(
    monkeypatch, tmp_path
):
    """A bot still draining its transcriptions keeps its files, reads as
    "stopping", and a second Stop does not send another SIGINT (that would
    cut its cleanup short). Once it is gone, status() forgets it."""
    bm, signals, health, _ = _external(monkeypatch, tmp_path, pid=4321, exited=False)
    assert bm.stop() is True
    assert len(signals) == 1 and health.exists()
    s = bm.status()
    assert s["external"] is True and s["stopping"] is True
    assert bm.stop() is False
    assert len(signals) == 1
    # a failed lookup while it drains does not forget it (no second SIGINT)
    monkeypatch.setattr(bm, "_find_bot_pid", lambda health=None: None)
    assert bm.status()["status"] == "stopped"
    assert bm.stop() is False and len(signals) == 1
    # once the process has exited, status() forgets it and clears the
    # files that still name it (jyd)
    monkeypatch.setattr(bm, "_exited", lambda p: True)
    bm.status()
    assert bm._stopping_pid is None
    assert not health.exists()


def test_a_late_exit_keeps_the_files_of_a_bot_started_since(monkeypatch, tmp_path):
    bm, signals, health, state = _external(
        monkeypatch, tmp_path, pid=4321, exited=False
    )
    assert bm.stop() is True
    health.write_text('{"phase": "ready", "pid": 5555}')  # a new `make start`
    monkeypatch.setattr(bm, "_exited", lambda p: True)
    bm.status()
    assert bm._stopping_pid is None
    assert health.exists() and state.exists()


def test_status_reads_the_stopping_pid_once(monkeypatch, tmp_path):
    """Stop's wait loop clears _stopping_pid from another thread the moment
    the bot exits. Landing between two reads in status(), it made the
    second read None and os.kill(None, 0) raised: a 500 on the poll."""

    class ClearedAfterEachRead(BotManager):
        pending = None

        @property
        def _stopping_pid(self):
            value, self.pending = self.pending, None
            return value

        @_stopping_pid.setter
        def _stopping_pid(self, value):
            self.pending = value

    monkeypatch.setattr(bm_mod, "HEALTH_STATUS_FILE", str(tmp_path / "h.json"))
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(tmp_path / "s.json"))
    bm = ClearedAfterEachRead()
    bm._stopping_pid = 4321
    asked = []
    monkeypatch.setattr(bm, "_exited", lambda p: asked.append(p) or True)
    assert bm.status() == {"status": "stopped", "pid": None, "external": False}
    assert asked == [4321]


def test_each_start_gets_a_fresh_stderr_log(monkeypatch, tmp_path):
    """bot_stderr.log was appended to forever, and a crash showed the last
    run's output along with this one's. Each start keeps the previous
    run's as bot_stderr.log.1 and reports only its own."""
    monkeypatch.setattr(bm_mod, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(bm_mod, "HEALTH_STATUS_FILE", str(tmp_path / "h.json"))
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(tmp_path / "s.json"))
    log = tmp_path / ".logs" / "bot_stderr.log"
    log.parent.mkdir()
    log.write_text("Traceback: the last run\n")

    class Crashed:
        pid = 999

        def poll(self):
            return 1

    def popen(cmd, stderr=None, **k):
        stderr.write("ModuleNotFoundError: this run\n")
        stderr.flush()
        return Crashed()

    bm = BotManager()
    _procs(monkeypatch, bm, {})  # no other bot, if start() looks for one
    monkeypatch.setattr(bm_mod.subprocess, "Popen", popen)
    try:
        assert bm.start() is True
        s = bm.status()
    finally:
        bm._close_stderr_fh()
    assert s["status"] == "crashed"
    assert s["error"] == "ModuleNotFoundError: this run\n"
    assert (log.parent / "bot_stderr.log.1").read_text() == "Traceback: the last run\n"


def test_stderr_tail_is_read_from_the_end_of_the_file(tmp_path):
    log = tmp_path / "bot_stderr.log"
    log.write_bytes(b"x" * 1_000_000 + "\nlast line \u2713\n".encode())
    bm = BotManager()
    bm._stderr_log = str(log)
    tail = bm._read_stderr()
    assert len(tail) == 2000 and tail.endswith("\nlast line \u2713\n")
    log.write_text("short\n")
    assert bm._read_stderr() == "short\n"
    log.unlink()
    assert bm._read_stderr() is None


def test_stop_external_concurrent_requests_signal_once(monkeypatch, tmp_path):
    """Two Stop requests at once (two tabs): one SIGINT."""
    import threading

    bm, signals, _, _ = _external(monkeypatch, tmp_path, pid=4321, exited=False)
    gate = threading.Barrier(2)
    real_find = bm._find_bot_pid

    def slow_find(health=None):
        try:
            gate.wait(timeout=0.5)
        except threading.BrokenBarrierError:
            pass
        return real_find(health)

    monkeypatch.setattr(bm, "_find_bot_pid", slow_find)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(bm.stop())) for _ in range(2)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert sorted(results) == [False, True]
    assert len(signals) == 1


def test_external_status_is_not_stopping_before_stop(monkeypatch):
    bm = _bm(monkeypatch, pid=4321, health={"phase": "ready"})
    assert bm.status()["stopping"] is False


def test_real_external_bot_stops_on_sigint(tmp_path, monkeypatch):
    """End to end with a real process named main.py: SIGINT, the wait
    notices the exit even before the parent reaps it (a zombie), and the
    state files are removed."""
    import subprocess
    import sys
    import time

    script = tmp_path / "main.py"
    ready = tmp_path / "running"
    script.write_text(
        f"import pathlib, time\npathlib.Path({str(ready)!r}).touch()\ntime.sleep(30)\n"
    )
    proc = subprocess.Popen([sys.executable, str(script)], cwd=tmp_path)
    # A SIGINT that lands while the interpreter is still starting up is
    # printed and swallowed (KeyboardInterrupt while it checks argv[0] as
    # an import path), and the script then runs on (discord-transcript-bot-4b2).
    deadline = time.monotonic() + 20
    while not ready.exists() and proc.poll() is None:
        assert time.monotonic() < deadline, "the child never started its script"
        time.sleep(0.02)
    health = tmp_path / "health_status.json"
    health.write_text('{"phase": "ready"}')
    monkeypatch.setattr(bm_mod, "HEALTH_STATUS_FILE", str(health))
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    bm = BotManager()
    monkeypatch.setattr(bm, "_find_bot_pid", lambda health=None: proc.pid)
    monkeypatch.setattr(bm, "_is_bot", lambda p: p == proc.pid)
    try:
        assert bm._exited(proc.pid) is False
        assert bm.stop() is True
        assert not health.exists()
        # never reaped by stop(): it only signalled a process it did not start
        assert proc.wait(timeout=5) != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ── stop() on the bot the dashboard started (discord-transcript-bot-2r7) ──


def test_own_stop_waits_out_the_transcription_drain_before_killing(
    monkeypatch, tmp_path
):
    """SIGINT runs the bot's stop_and_cleanup, which waits up to
    DRAIN_TIMEOUT_S for transcriptions in flight. Stop must not kill it
    inside that window, or the last utterances are lost."""
    import signal
    import subprocess

    from src.sinks.whisper_sink import WhisperSink

    assert bm_mod.OWN_STOP_WAIT_S > WhisperSink.DRAIN_TIMEOUT_S

    class FakeProc:
        pid = 777
        killed = False

        def __init__(self, exits):
            self.exits = exits
            self.calls = []

        def poll(self):
            return None

        def send_signal(self, sig):
            self.calls.append(("signal", sig))

        def wait(self, timeout=None):
            self.calls.append(("wait", timeout))
            if not self.exits:
                raise subprocess.TimeoutExpired("main.py", timeout)
            return 0

        def kill(self):
            self.killed = True

    monkeypatch.setattr(bm_mod, "HEALTH_STATUS_FILE", str(tmp_path / "h.json"))
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(tmp_path / "s.json"))
    for exits in (True, False):
        bm = BotManager()
        bm._process = proc = FakeProc(exits)
        assert bm.stop() is True
        assert proc.calls == [
            ("signal", signal.SIGINT),
            ("wait", bm_mod.OWN_STOP_WAIT_S),
        ]
        # killed only when it outlives the whole wait
        assert proc.killed is (not exits)
        assert bm._process is None


def test_own_stop_is_signalled_once_and_reads_as_stopping(monkeypatch, tmp_path):
    """roborev #8397: while stop() waits out the drain, the bot the dashboard
    started must read as "stopping" (so the poll keeps Stop disabled) and a
    second Stop must not send another SIGINT, which would cut the drain."""
    import signal
    import subprocess
    import threading
    import time

    class SlowProc:
        pid = 778

        def __init__(self):
            self.exit = threading.Event()
            self.signals = []
            self.killed = False

        def poll(self):
            return 0 if self.exit.is_set() else None

        def send_signal(self, sig):
            self.signals.append(sig)

        def wait(self, timeout=None):
            if not self.exit.wait(timeout):
                raise subprocess.TimeoutExpired("main.py", timeout)
            return 0

        def kill(self):
            self.killed = True
            self.exit.set()

    health = tmp_path / "h.json"
    health.write_text('{"phase": "ready"}')
    monkeypatch.setattr(bm_mod, "HEALTH_STATUS_FILE", str(health))
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(tmp_path / "s.json"))
    monkeypatch.setattr(bm_mod, "OWN_STOP_WAIT_S", 2)
    bm = BotManager()
    bm._process = proc = SlowProc()
    results = []
    first = threading.Thread(target=lambda: results.append(bm.stop()))
    first.start()
    deadline = time.monotonic() + 2
    while not proc.signals and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        assert proc.signals == [signal.SIGINT]
        assert bm.status().get("stopping") is True
        assert bm.stop() is False
        assert proc.signals == [signal.SIGINT]
    finally:
        proc.exit.set()
        first.join(timeout=5)
    assert results == [True]
    assert not proc.killed and bm._process is None
    assert bm.status()["status"] == "stopped"


# ── start() never launches a second bot (discord-transcript-bot-c96) ──


class _Alive:
    pid = 999

    def poll(self):
        return None


def _starter(monkeypatch, tmp_path, procs=None, pgrep="", returncode=0):
    """A BotManager rooted in tmp_path (state files, stderr log) whose
    process scan sees `procs` and whose spawn is recorded, never run."""
    monkeypatch.setattr(bm_mod, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        bm_mod, "HEALTH_STATUS_FILE", str(tmp_path / "health_status.json")
    )
    monkeypatch.setattr(bm_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    bm = BotManager()
    _procs(monkeypatch, bm, procs or {}, pgrep=pgrep, returncode=returncode)
    spawned = []
    monkeypatch.setattr(
        bm_mod.subprocess, "Popen", lambda cmd, **k: spawned.append(cmd) or _Alive()
    )
    return bm, spawned


def test_start_refuses_while_an_external_bot_is_starting(monkeypatch, tmp_path):
    """`make start` writes its health file only once its checks run, after
    the model imports and the Discord login, so status() reads "stopped"
    meanwhile. Start must still see the process and leave its files."""
    state = tmp_path / "bot_state.json"
    state.write_text("{}")
    bm, spawned = _starter(
        monkeypatch,
        tmp_path,
        {4321: (f"{PY} main.py", str(tmp_path))},
        pgrep="4321\n",
    )
    assert bm.status()["status"] == "stopped"
    with pytest.raises(bm_mod.StartRefused, match="already running or starting"):
        bm.start()
    assert spawned == []
    assert state.exists()


def test_start_refuses_while_a_signalled_bot_is_still_stopping(monkeypatch, tmp_path):
    """A bot Stop sent SIGINT to counts until it has exited, even when the
    scan misses it, and start() no longer forgets it."""
    bm, spawned = _starter(monkeypatch, tmp_path, pgrep="", returncode=1)
    bm._stopping_pid = 4321
    monkeypatch.setattr(bm, "_exited", lambda p: False)
    with pytest.raises(bm_mod.StartRefused, match="still stopping"):
        bm.start()
    assert spawned == [] and bm._stopping_pid == 4321
    monkeypatch.setattr(bm, "_exited", lambda p: True)
    try:
        assert bm.start() is True
        assert len(spawned) == 1 and bm._stopping_pid is None
    finally:
        bm._close_stderr_fh()


def test_start_refuses_when_it_cannot_look_for_a_bot(monkeypatch, tmp_path):
    bm, spawned = _starter(monkeypatch, tmp_path, returncode=3)
    with pytest.raises(bm_mod.StartRefused, match="Could not check"):
        bm.start()

    def no_pgrep(*a, **k):
        raise OSError("pgrep not found")

    monkeypatch.setattr(bm_mod.subprocess, "run", no_pgrep)
    with pytest.raises(bm_mod.StartRefused, match="Could not check"):
        bm.start()
    assert spawned == []


def test_start_refuses_when_a_possible_bots_directory_cannot_be_read(
    monkeypatch, tmp_path
):
    """`make start` runs `python main.py`, a relative path: without its
    working directory (lsof failed or timed out) it cannot be told from a
    decoy, so Start refuses rather than launch a second bot on the same
    token (roborev #9090). A main.py elsewhere by absolute path is still
    not ours, and our own absolute path needs no directory."""
    bm, spawned = _starter(
        monkeypatch, tmp_path, {4321: ("./venv/bin/python main.py", None)}, "4321\n"
    )
    with pytest.raises(bm_mod.StartRefused, match="Could not check"):
        bm.start()
    assert spawned == []
    ours = f"{PY} {os.path.join(str(tmp_path), 'main.py')}"
    _procs(monkeypatch, bm, {4321: (ours, None)}, pgrep="4321\n")
    with pytest.raises(bm_mod.StartRefused, match="already running"):
        bm.start()
    _procs(monkeypatch, bm, {4321: (f"{PY} {DECOY}", None)}, pgrep="4321\n")
    try:
        assert bm.start() is True
    finally:
        bm._close_stderr_fh()


def test_an_unreadable_process_does_not_hide_the_bot_behind_it(monkeypatch, tmp_path):
    """The scan looks at every match before it refuses: one unreadable
    `python main.py` ahead of the real bot made Start say "Could not check"
    and the status path report the bot as stopped (roborev #9176). Only
    this user's processes are scanned: another user's cwd cannot be read,
    and the dashboard could not signal their process anyway."""
    bm, spawned = _starter(
        monkeypatch,
        tmp_path,
        {
            111: ("./venv/bin/python main.py", None),
            4321: (f"{PY} main.py", str(tmp_path)),
        },
        "111\n4321\n",
    )
    with pytest.raises(
        bm_mod.StartRefused, match=r"already running or starting \(pid 4321"
    ):
        bm.start()
    assert bm._find_bot_pid() == 4321
    calls = []
    monkeypatch.setattr(
        bm_mod.subprocess, "run", lambda cmd, **k: calls.append(cmd) or _FakeRun("", 1)
    )
    assert bm._scan_for_bot() is None
    assert calls == [["pgrep", "-u", str(os.getuid()), "-f", "main.py"]]
    assert spawned == []


def test_the_refusal_says_what_can_be_done_while_the_bot_starts(monkeypatch, tmp_path):
    """While a `make start` bot has no health file the dashboard's Stop is
    off, so "Stop it first" was advice the page could not follow
    (roborev #9094)."""
    bm, _ = _starter(
        monkeypatch, tmp_path, {4321: (f"{PY} main.py", str(tmp_path))}, "4321\n"
    )
    with pytest.raises(bm_mod.StartRefused) as e:
        bm.start()
    assert "pid 4321" in str(e.value) and "Ctrl-C" in str(e.value)


def test_start_ignores_a_decoy_and_refuses_its_own_running_bot(monkeypatch, tmp_path):
    bm, spawned = _starter(
        monkeypatch,
        tmp_path,
        {44875: (f"{PY} {DECOY}", str(tmp_path))},
        pgrep="44875\n",
    )
    try:
        assert bm.start() is True
        assert [cmd[1:] for cmd in spawned] == [["main.py"]]
        with pytest.raises(bm_mod.StartRefused, match="already running"):
            bm.start()
        assert len(spawned) == 1
    finally:
        bm._close_stderr_fh()


def test_concurrent_starts_launch_one_bot(monkeypatch, tmp_path):
    """Two Start requests at once (two tabs): one bot."""
    import threading

    bm, spawned = _starter(monkeypatch, tmp_path, pgrep="", returncode=1)
    gate = threading.Barrier(2)
    real_scan = bm._scan_for_bot

    def slow_scan():
        try:
            gate.wait(timeout=0.5)
        except threading.BrokenBarrierError:
            pass
        return real_scan()

    monkeypatch.setattr(bm, "_scan_for_bot", slow_scan)
    results = []

    def start():
        try:
            results.append(bm.start())
        except bm_mod.StartRefused:
            results.append(False)

    threads = [threading.Thread(target=start) for _ in range(2)]
    try:
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    finally:
        bm._close_stderr_fh()
    assert sorted(results) == [False, True]
    assert len(spawned) == 1
