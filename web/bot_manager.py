import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(PROJECT_ROOT, "venv", "bin", "python")
HEALTH_STATUS_FILE = os.path.join(PROJECT_ROOT, ".logs", "health_status.json")
BOT_STATE_FILE = os.path.join(PROJECT_ROOT, ".logs", "bot_state.json")

# How long stop() waits for the bot it started to exit after SIGINT before
# killing it. On SIGINT the bot runs stop_and_cleanup, which flushes every
# buffered speaker and waits up to WhisperSink.DRAIN_TIMEOUT_S (60 s) for the
# transcriptions in flight; a kill inside that window loses the last
# utterances (discord-transcript-bot-2r7). A normal stop takes a second or
# two; only a backlog uses the margin. The dashboard is threaded, so the
# status poll keeps running while a Stop request waits.
OWN_STOP_WAIT_S = 90

# How long stop() waits for a bot it did not start to exit after SIGINT.
# The bot treats SIGINT as KeyboardInterrupt and runs stop_and_cleanup,
# which can wait up to DRAIN_TIMEOUT_S (60 s) for in-flight transcriptions,
# so it may still be running when this runs out; status() then reports it
# as "stopping" until it is gone.
EXTERNAL_STOP_WAIT_S = 10
EXTERNAL_STOP_POLL_S = 0.25


class StartRefused(Exception):
    """start() did not launch a bot; the message says why, for the
    dashboard to show."""


class BotManager:
    def __init__(self):
        self._process = None
        self._stderr_log = None
        self._stderr_fh = None
        # pid of a bot we did not start that stop() has sent SIGINT to, and
        # whether the bot we started has been sent it. The lock makes
        # check-and-signal one step, so two Stop requests (two tabs, or a
        # click after the poll re-enabled the button) cannot both send it:
        # a second SIGINT cuts the bot's drain short.
        self._stopping_pid = None
        self._own_stopping = False
        self._stop_lock = threading.Lock()
        # Makes start()'s checks and the spawn one step, so two Start
        # requests at once cannot both launch a bot.
        self._start_lock = threading.Lock()

    def _close_stderr_fh(self):
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None

    def _fresh_stderr_log(self):
        """Open self._stderr_log empty for a new run, keeping the previous
        run's as bot_stderr.log.1 instead of appending to it forever, so a
        crash shows only this run's output. The bot holds the file open
        while it runs, so it cannot be rotated under it the way
        .logs/bot.log is (src/utils/bot_log.py, which has the full log)."""
        try:
            os.replace(self._stderr_log, self._stderr_log + ".1")
        except FileNotFoundError:
            pass
        return open(self._stderr_log, "w")

    @property
    def running(self):
        proc = self._process
        return proc is not None and proc.poll() is None

    def _python_executable(self):
        if os.path.isfile(VENV_PYTHON):
            return VENV_PYTHON
        return sys.executable

    def _read_health(self):
        """Read the health status file written by the bot process."""
        try:
            with open(HEALTH_STATUS_FILE, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    def _proc_cwd(self, pid):
        """The working directory of `pid`, or None. lsof is on macOS &
        Linux; -Fn makes the cwd line machine-parseable."""
        try:
            out = subprocess.run(
                ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        for line in out.stdout.splitlines():
            if line.startswith("n"):
                return line[1:]
        return None

    def _proc_command(self, pid):
        """The full command line of `pid`, or None. -ww: without it
        Linux ps cuts the line at 80 columns, which loses the script
        path after a long interpreter path."""
        try:
            out = subprocess.run(
                ["ps", "-ww", "-o", "command=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() or None

    @staticmethod
    def _runs_project_main(command, cwd):
        """True when `command`, started in `cwd`, runs THIS project's
        main.py.

        An MCP server started from this directory as
        `python /elsewhere/google_workspace_mcp/main.py` has "main.py"
        in its command line and this project as its cwd, and used to be
        reported as the bot (discord-transcript-bot-93b). So the script
        argument itself must resolve to PROJECT_ROOT/main.py.
        """
        if not command:
            return False
        ours = os.path.realpath(os.path.join(PROJECT_ROOT, "main.py"))
        # An absolute path survives even when it contains spaces, which
        # the token split below would break apart. It needs no cwd.
        if re.search(re.escape(ours) + r"(\s|$)", command):
            return True
        if not cwd:
            return False
        for tok in command.split()[1:]:
            if os.path.basename(tok) != "main.py":
                continue
            if os.path.realpath(os.path.join(cwd, tok)) == ours:
                return True
        return False

    def _is_bot(self, pid):
        """`pid` is a live process running this project's main.py."""
        return self._runs_project_main(self._proc_command(pid), self._proc_cwd(pid))

    def _find_bot_pid(self, health=None):
        """PID of a `main.py` bot we did NOT spawn (make start / detached),
        or None.

        The bot records its own pid in the health file, so that pid is
        checked first; it only counts while it is still a process
        running this project's main.py (a crashed run leaves the file
        behind, and the pid can be reused). A health file without a pid
        (written by an older bot) falls back to scanning for one.
        """
        recorded = (health or {}).get("pid")
        if isinstance(recorded, int) and not isinstance(recorded, bool):
            return recorded if self._is_bot(recorded) else None
        try:
            return self._scan_for_bot()
        except (OSError, subprocess.SubprocessError):
            return None

    def _scan_for_bot(self):
        """PID of a live process of this user running this project's
        main.py, or None. Raises OSError or SubprocessError when pgrep
        cannot run or reports an error (exit 1 only means no match), or
        when no bot was found but a match could not be checked, so start()
        can tell "no bot" from "could not look". Only this user's processes:
        another user's cwd cannot be read, and the dashboard could not
        signal their process anyway (roborev #9176)."""
        out = subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-f", "main.py"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode not in (0, 1):
            raise subprocess.SubprocessError(f"pgrep exited {out.returncode}")
        unreadable = None
        for tok in out.stdout.split():
            try:
                pid = int(tok)
            except ValueError:
                continue
            command = self._proc_command(pid)
            cwd = self._proc_cwd(pid)
            if self._runs_project_main(command, cwd):
                return pid
            if command and cwd is None and self._relative_main(command):
                # `python main.py` with no readable cwd may be ours: a
                # second bot on the same token is worse than a refusal
                # (roborev #9090). Keep looking: a bot further on is the
                # better answer (roborev #9176).
                unreadable = pid
        if unreadable is not None:
            raise subprocess.SubprocessError(
                f"could not read the working directory of pid {unreadable}"
            )
        return None

    @staticmethod
    def _relative_main(command):
        """`command` runs a main.py by a relative path."""
        return any(
            os.path.basename(tok) == "main.py" and not os.path.isabs(tok)
            for tok in command.split()[1:]
        )

    def _status_from_health(self, health, pid, external):
        if health is None:
            return {
                "status": "starting",
                "pid": pid,
                "checks": {},
                "external": external,
            }
        phase = health.get("phase", "starting")
        combined = {
            "ready": "ready",
            "failed": "unhealthy",
            "initializing": "initializing",
        }.get(phase, "starting")
        result = {
            "status": combined,
            "pid": pid,
            "checks": health.get("checks", {}),
            "external": external,
        }
        if combined == "initializing" and health.get("current_check"):
            result["current_check"] = health["current_check"]
        return result

    def status(self):
        # One read: stop() may clear self._process from another thread.
        proc = self._process
        if proc is None:
            # We didn't spawn it — but it may be running externally
            # (`make start`, a detached run). Require BOTH a health file
            # AND a live process running this project's main.py (see
            # _find_bot_pid). Read health once and reuse it (no
            # double-read / TOCTOU). Skip the process lookups entirely
            # when there's no health file.
            # One read: Stop's wait loop clears it from another thread, and
            # a second read could see None (os.kill(None, 0) raises).
            stopping = self._stopping_pid
            if stopping is not None and self._exited(stopping):
                # The bot we signalled is gone. Asked of the process itself,
                # not of _find_bot_pid, so a failed lookup cannot clear it
                # and let Stop send a second SIGINT.
                self._stopping_pid = None
                # It outlived stop()'s wait, so its files still name it
                # (discord-transcript-bot-jyd). Clear them, unless a bot
                # started since has written its own.
                if (self._read_health() or {}).get("pid") in (None, stopping):
                    self._clear_state_files()
                stopping = None
            health = self._read_health()
            pid = self._find_bot_pid(health) if health is not None else None
            if pid is not None:
                result = self._status_from_health(health, pid, external=True)
                result["stopping"] = pid == stopping
                return result
            return {"status": "stopped", "pid": None, "external": False}
        rc = proc.poll()
        if rc is None:
            result = self._status_from_health(
                self._read_health(), proc.pid, external=False
            )
            result["stopping"] = self._own_stopping
            return result
        error = self._read_stderr()
        return {
            "status": "crashed",
            "pid": None,
            "exit_code": rc,
            "error": error,
            "external": False,
        }

    def _read_stderr(self):
        """The last 2000 characters of the bot's stderr, or None. Reads only
        the end of the file: status() runs on every 3 s poll while the bot
        reads as crashed."""
        if not self._stderr_log:
            return None
        try:
            with open(self._stderr_log, "rb") as f:
                f.seek(0, os.SEEK_END)
                # 4 bytes per character at most in UTF-8
                f.seek(max(0, f.tell() - 8000))
                return f.read().decode("utf-8", errors="replace")[-2000:]
        except OSError:
            return None

    def start(self):
        """Launch the bot. Raises StartRefused when a bot is already
        running, starting or stopping, or when that cannot be checked:
        main.py has no single-instance lock, so a second bot would log in
        on the same token (discord-transcript-bot-c96)."""
        with self._start_lock:
            if self.running:
                raise StartRefused("The bot is already running.")
            self._refuse_if_another_bot()
            return self._spawn()

    def _spawn(self):
        # Close any leftover stderr handle from a prior run
        self._close_stderr_fh()
        # Clear stale health file from any previous run
        self._clear_state_files()
        self._stderr_log = os.path.join(PROJECT_ROOT, ".logs", "bot_stderr.log")
        os.makedirs(os.path.dirname(self._stderr_log), exist_ok=True)
        self._stderr_fh = self._fresh_stderr_log()
        self._process = subprocess.Popen(
            [self._python_executable(), "main.py"],
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_fh,
        )
        return True

    def _refuse_if_another_bot(self):
        """Raise StartRefused if a bot this dashboard did not start is
        running. Asked of the processes, not of the health file: a bot
        started with `make start` writes that file only once its checks
        run, after the model imports and the Discord login, so status()
        reads "stopped" while it starts. A bot that Stop signalled counts
        until it has exited, and a failed process scan refuses."""
        stopping = self._stopping_pid
        if stopping is not None:
            if not self._exited(stopping):
                raise StartRefused(
                    f"The bot (pid {stopping}) is still stopping. "
                    "Start it again once it has exited."
                )
            self._stopping_pid = None
        try:
            pid = self._scan_for_bot()
        except (OSError, subprocess.SubprocessError) as e:
            raise StartRefused(
                f"Could not check whether a bot is already running ({e}), "
                "so none was started."
            ) from e
        if pid is not None:
            raise StartRefused(
                f"A bot is already running or starting (pid {pid}), launched "
                "outside the dashboard (e.g. make start). Once it is up, stop "
                "it here, or press Ctrl-C in its terminal."
            )

    @staticmethod
    def _clear_state_files():
        for _stale in (HEALTH_STATUS_FILE, BOT_STATE_FILE):
            try:
                os.remove(_stale)
            except FileNotFoundError:
                pass

    def stop(self):
        with self._stop_lock:
            proc = self._process
            if proc is None or proc.poll() is not None:
                proc = None
            elif self._own_stopping:
                return False
            else:
                self._own_stopping = True
                proc.send_signal(signal.SIGINT)
        if proc is None:
            return self._stop_external()
        try:
            proc.wait(timeout=OWN_STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
        with self._stop_lock:
            if self._process is proc:
                self._process = None
                self._close_stderr_fh()
                self._clear_state_files()
            self._own_stopping = False
        return True

    def _signal(self, pid, sig):
        os.kill(pid, sig)

    def _exited(self, pid):
        """`pid` has exited. A zombie (exited, not yet reaped by its
        parent) is still in the process table, but ps no longer shows
        its command line. A failed ps counts as still running."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        command = self._proc_command(pid)
        return command is not None and "main.py" not in command

    def _stop_external(self):
        """SIGINT a bot we did not start (`make start`, a detached run),
        so it shuts down the way Ctrl-C does (discord-transcript-bot-vc7).

        Only the pid status() would report: one the health file names,
        or found by _find_bot_pid, and checked again right before the
        signal because a pid can be reused. It is never killed, and never
        sent SIGINT twice: a second one interrupts the bot's own cleanup,
        which is what writes the last utterances to the transcript.
        Returns True when the signal was sent.
        """
        with self._stop_lock:
            if self._stopping_pid is not None:
                return False
            health = self._read_health()
            if health is None:
                return False
            pid = self._find_bot_pid(health)
            if pid is None or not self._is_bot(pid):
                return False
            try:
                self._signal(pid, signal.SIGINT)
            except OSError:
                return False
            self._stopping_pid = pid
        deadline = time.monotonic() + EXTERNAL_STOP_WAIT_S
        while time.monotonic() < deadline:
            if self._exited(pid):
                self._stopping_pid = None
                self._clear_state_files()
                break
            time.sleep(EXTERNAL_STOP_POLL_S)
        return True
