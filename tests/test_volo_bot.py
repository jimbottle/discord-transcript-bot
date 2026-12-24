"""Unit tests for VoloBot.end_recording_session.

VoloBot is a discord.Bot subclass and can't be cheaply constructed in a
unit test, but end_recording_session only touches guild_is_recording and
delegates to stop_recording / cleanup_sink — so we exercise the real
method as an unbound function with a lightweight fake `self`.

Regression guard for the live-test bug (2026-05-18): /disconnect while
recording left guild_is_recording stuck True, so a reconnect + /scribe
failed with "Already recording" and the sink leaked.
"""

import asyncio
import json
import logging
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from discord.sinks.errors import RecordingException

from src.bot import volo_bot as vb_mod
from src.bot.volo_bot import VoloBot


class _FakeVC:
    def __init__(self, recording=True, raise_on_stop=None):
        self._recording = recording
        self._raise = raise_on_stop
        self.stopped = False

    def is_recording(self):
        return self._recording

    def stop_recording(self):
        if self._raise:
            raise self._raise
        self.stopped = True


def _ctx_with_vc(guild_id, vc):
    return SimpleNamespace(
        guild_id=guild_id,
        guild=SimpleNamespace(voice_client=vc),
    )


def _fake_self(recording_map):
    return SimpleNamespace(
        guild_is_recording=recording_map,
        stop_recording=MagicMock(),
        cleanup_sink=MagicMock(),
        # end_recording_session writes runtime state at the end; stub it
        # (real VoloBot has the internally-guarded method).
        _write_runtime_state=MagicMock(),
    )


def test_end_recording_session_tears_down_when_recording():
    fake = _fake_self({42: True})
    ctx = SimpleNamespace(guild_id=42)

    asyncio.run(VoloBot.end_recording_session(fake, ctx))

    fake.stop_recording.assert_called_once_with(ctx)
    fake.cleanup_sink.assert_called_once_with(ctx)
    assert fake.guild_is_recording[42] is False, (
        "recording flag must be cleared so a later /scribe doesn't see 'Already recording'"
    )


def test_end_recording_session_is_noop_when_not_recording():
    fake = _fake_self({})
    ctx = SimpleNamespace(guild_id=99)

    asyncio.run(VoloBot.end_recording_session(fake, ctx))

    fake.stop_recording.assert_not_called()
    fake.cleanup_sink.assert_not_called()
    assert fake.guild_is_recording == {}


def test_end_recording_session_noop_when_flag_explicitly_false():
    fake = _fake_self({7: False})
    ctx = SimpleNamespace(guild_id=7)

    asyncio.run(VoloBot.end_recording_session(fake, ctx))

    fake.stop_recording.assert_not_called()
    fake.cleanup_sink.assert_not_called()


# ── teardown resilience (roborev #784 + live /stop|/disconnect bugs) ───


def test_stop_recording_swallows_recording_exception():
    """vc exists but isn't actually recording -> Pycord raises
    RecordingException; stop_recording must swallow it and continue."""
    vc = _FakeVC(
        recording=True, raise_on_stop=RecordingException("You are not recording")
    )
    fake = SimpleNamespace(guild_is_recording={5: True})
    VoloBot.stop_recording(fake, _ctx_with_vc(5, vc))
    assert fake.guild_is_recording[5] is False


def test_stop_recording_skips_when_not_recording():
    vc = _FakeVC(recording=False)
    fake = SimpleNamespace(guild_is_recording={5: True})
    VoloBot.stop_recording(fake, _ctx_with_vc(5, vc))
    assert vc.stopped is False  # stop_recording() not invoked
    assert fake.guild_is_recording[5] is False


def test_stop_recording_no_vc_is_safe():
    fake = SimpleNamespace(guild_is_recording={})
    VoloBot.stop_recording(fake, _ctx_with_vc(5, None))  # must not raise


def test_end_recording_session_resilient_when_stop_raises():
    """A failing stop_recording must not leave the guild stuck recording
    or propagate into the /stop|/disconnect command (interaction 404)."""
    fake = SimpleNamespace(
        guild_is_recording={9: True},
        stop_recording=MagicMock(side_effect=RuntimeError("boom")),
        cleanup_sink=MagicMock(),
        _write_runtime_state=MagicMock(),
    )
    ctx = SimpleNamespace(guild_id=9)
    asyncio.run(VoloBot.end_recording_session(fake, ctx))  # must not raise
    assert fake.guild_is_recording[9] is False
    fake.cleanup_sink.assert_called_once_with(ctx)


def test_close_and_clean_sink_robust_when_stop_thread_raises():
    sink = SimpleNamespace(
        stop_voice_thread=MagicMock(side_effect=RuntimeError("thread boom")),
        close=MagicMock(),
    )
    fake = SimpleNamespace(guild_whisper_sinks={3: sink})
    VoloBot._close_and_clean_sink_for_guild(fake, 3)  # must not raise
    assert 3 not in fake.guild_whisper_sinks, "sink popped even on failure"
    sink.close.assert_called_once()  # close still attempted


# ── _write_runtime_state: dashboard runtime-state file (bot-state) ─────
# Best-effort snapshot written on lifecycle transitions, including the
# hardened /stop|/disconnect teardown path — it must NEVER raise.


def _vc(channel_name, members=None):
    return SimpleNamespace(
        channel=SimpleNamespace(name=channel_name, members=members or [])
    )


def _write_self(**kw):
    base = dict(
        guild_to_helper={},
        guild_whisper_sinks={},
        guild_is_recording={},
        _started_at=1000.0,
        get_guild=lambda gid: SimpleNamespace(name="personal"),
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_write_runtime_state_connected_and_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    fake = _write_self(
        guild_to_helper={123: SimpleNamespace(vc=_vc("voice-1"))},
        guild_whisper_sinks={123: SimpleNamespace(session_file="/x/2026-05-18_18.txt")},
        guild_is_recording={123: True},
    )
    VoloBot._write_runtime_state(fake)
    state = json.loads((tmp_path / "bot_state.json").read_text())
    assert state["started_at"] == 1000.0
    assert "updated_at" in state
    assert state["cpu_pct"] is None  # first write: no window to measure yet
    assert state["guilds"] == [
        {
            "guild_id": 123,
            "guild": "personal",
            "channel": "voice-1",
            "recording": True,
            "session_file": "2026-05-18_18.txt",
            "output_age": None,  # fake sink has no last_result_at
            "queue_depth": 0,  # fake sink has no voice_queue
            "inflight": 0,  # nor pending_work
            "stalled": False,
            "members": [],
        }
    ]


class _FakeQueue:
    def __init__(self, depth):
        self._depth = depth

    def qsize(self):
        return self._depth


def _fake_sink(session_file, queue_depth, result_age=None):
    return SimpleNamespace(
        session_file=session_file,
        voice_queue=_FakeQueue(queue_depth),
        last_result_at=None if result_age is None else time.time() - result_age,
    )


def _aged_session(tmp_path, age_seconds):
    f = tmp_path / "session.txt"
    f.write_text("x", encoding="utf-8")
    t = time.time() - age_seconds
    os.utime(f, (t, t))
    return str(f)


def test_write_runtime_state_detects_stall(tmp_path, monkeypatch):
    # Recording + a backed-up queue + a session file that stopped growing =
    # the wedged-pipeline case the heartbeat must flag (today's silent death).
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    sess = _aged_session(tmp_path, vb_mod.STALL_OUTPUT_AGE_S + 60)
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        guild_whisper_sinks={
            5: _fake_sink(
                sess, vb_mod.STALL_QUEUE_DEPTH + 5, vb_mod.STALL_OUTPUT_AGE_S + 60
            )
        },
        guild_is_recording={5: True},
    )
    stalled = VoloBot._write_runtime_state(fake)
    assert stalled == [5]
    g = json.loads((tmp_path / "bot_state.json").read_text())["guilds"][0]
    assert g["stalled"] is True
    assert g["queue_depth"] >= vb_mod.STALL_QUEUE_DEPTH
    assert g["output_age"] > vb_mod.STALL_OUTPUT_AGE_S


def test_write_runtime_state_quiet_room_not_stalled(tmp_path, monkeypatch):
    # Old session file but a shallow queue = nobody's talking, not a stall.
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    sess = _aged_session(tmp_path, vb_mod.STALL_OUTPUT_AGE_S + 60)
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        guild_whisper_sinks={5: _fake_sink(sess, 0, vb_mod.STALL_OUTPUT_AGE_S + 60)},
        guild_is_recording={5: True},
    )
    assert VoloBot._write_runtime_state(fake) == []
    g = json.loads((tmp_path / "bot_state.json").read_text())["guilds"][0]
    assert g["stalled"] is False


def test_a_noisy_quiet_room_is_not_stalled(tmp_path, monkeypatch):
    """v8i (2026-12-17 and 2026-12-22): room noise kept the queue deep and
    every clip was dropped as noise, so the transcript did not grow for
    minutes, yet results kept finishing. That is a healthy pipeline."""
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    sess = _aged_session(tmp_path, 583)  # the 2026-12-22 reading
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        guild_whisper_sinks={5: _fake_sink(sess, 34, result_age=4)},
        guild_is_recording={5: True},
    )
    assert VoloBot._write_runtime_state(fake) == []
    g = json.loads((tmp_path / "bot_state.json").read_text())["guilds"][0]
    assert g["stalled"] is False and g["output_age"] < 10


def _pending_sink(session_file, inflight, waiting_age, result_age):
    now = time.time()
    return SimpleNamespace(
        session_file=session_file,
        voice_queue=_FakeQueue(0),
        last_result_at=now - result_age,
        pending_work=lambda: (inflight, now - waiting_age if inflight else None),
    )


def test_a_hung_decode_is_a_stall_though_the_queue_is_empty(tmp_path, monkeypatch):
    """insert_voice hands clips to the executor without blocking, so a hung
    decode leaves the voice queue empty: depth alone never flagged it
    (discord-transcript-bot-aw7)."""
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    sess = _aged_session(tmp_path, 10)
    age = vb_mod.STALL_OUTPUT_AGE_S + 30
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        guild_whisper_sinks={5: _pending_sink(sess, 11, age, age)},
        guild_is_recording={5: True},
    )
    assert VoloBot._write_runtime_state(fake) == [5]
    g = json.loads((tmp_path / "bot_state.json").read_text())["guilds"][0]
    assert g["stalled"] is True and g["queue_depth"] == 0 and g["inflight"] == 11


def test_work_that_just_started_after_a_quiet_spell_is_not_a_stall(
    tmp_path, monkeypatch
):
    """The last result can be ten minutes old in a quiet room; the wait is
    measured from when the pipeline went busy."""
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    sess = _aged_session(tmp_path, 600)
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        guild_whisper_sinks={5: _pending_sink(sess, 2, 5, 600)},
        guild_is_recording={5: True},
    )
    assert VoloBot._write_runtime_state(fake) == []


def test_write_runtime_state_not_recording_never_stalls(tmp_path, monkeypatch):
    # A deep queue + old file but recording False (e.g. just /stopped) is
    # not a stall — there's no active session to wedge.
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    sess = _aged_session(tmp_path, vb_mod.STALL_OUTPUT_AGE_S + 60)
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        guild_whisper_sinks={
            5: _fake_sink(
                sess, vb_mod.STALL_QUEUE_DEPTH + 5, vb_mod.STALL_OUTPUT_AGE_S + 60
            )
        },
        guild_is_recording={5: False},
    )
    assert VoloBot._write_runtime_state(fake) == []


# ── _heartbeat_loop: cadence, per-gid warning, error-swallow, clean cancel ──


def test_heartbeat_loop_warns_per_stalled_guild_and_cancels_cleanly(
    monkeypatch, caplog
):
    """One WARNING per stalled gid returned by _write_runtime_state, and a
    task.cancel() (the stop_and_cleanup teardown path) stops it cleanly by
    re-raising CancelledError."""
    real_sleep = asyncio.sleep  # capture before patching the module's sleep

    iterations = {"n": 0}

    async def fast_sleep(_seconds):
        iterations["n"] += 1
        await real_sleep(0)  # yield so a cancel can land between iterations

    monkeypatch.setattr(vb_mod.asyncio, "sleep", fast_sleep)
    fake = SimpleNamespace(_write_runtime_state=lambda: [42, 99])

    async def drive():
        task = asyncio.ensure_future(VoloBot._heartbeat_loop(fake))
        for _ in range(4):
            await real_sleep(0)  # let a few iterations run
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.WARNING, logger="src.bot.volo_bot"):
        asyncio.run(drive())

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("STALLED" in w and "42" in w for w in warnings)
    assert any("STALLED" in w and "99" in w for w in warnings)
    assert iterations["n"] >= 1


def test_a_stall_before_any_decode_returned_names_the_cold_model(monkeypatch, caplog):
    """A first decode on a cold model downloads its weights (minutes): the
    warning says so instead of calling the sink wedged (roborev #9098)."""
    real_sleep = asyncio.sleep

    async def fast_sleep(_seconds):
        await real_sleep(0)

    monkeypatch.setattr(vb_mod.asyncio, "sleep", fast_sleep)
    fake = SimpleNamespace(_write_runtime_state=lambda: [42])

    def warnings_with(returned):
        monkeypatch.setattr(vb_mod, "decode_returned", lambda: returned)
        caplog.clear()

        async def drive():
            task = asyncio.ensure_future(VoloBot._heartbeat_loop(fake))
            for _ in range(3):
                await real_sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        with caplog.at_level(logging.WARNING, logger="src.bot.volo_bot"):
            asyncio.run(drive())
        return [r.getMessage() for r in caplog.records if "STALLED" in r.getMessage()]

    first = warnings_with(False)
    assert first and all("make prewarm" in w for w in first)
    later = warnings_with(True)
    assert later and all("wedged" in w and "prewarm" not in w for w in later)


def test_heartbeat_loop_swallows_write_errors_and_keeps_running(monkeypatch):
    """A _write_runtime_state failure is swallowed (non-cancel) so one bad
    write never kills the heartbeat; the loop keeps beating until cancelled."""
    real_sleep = asyncio.sleep
    iterations = {"n": 0}

    async def fast_sleep(_seconds):
        iterations["n"] += 1
        await real_sleep(0)

    def boom():
        raise RuntimeError("state write blew up")

    monkeypatch.setattr(vb_mod.asyncio, "sleep", fast_sleep)
    fake = SimpleNamespace(_write_runtime_state=boom)

    async def drive():
        task = asyncio.ensure_future(VoloBot._heartbeat_loop(fake))
        for _ in range(4):
            await real_sleep(0)
        assert not task.done()  # survived repeated write errors
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(drive())
    assert iterations["n"] >= 2


def test_write_runtime_state_includes_voice_members(tmp_path, monkeypatch):
    # The dashboard's roster editor reads `members` to offer naming people
    # who are present on the call (even if they haven't spoken).
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    members = [
        SimpleNamespace(id=7, name="ed", display_name="Ed"),
        SimpleNamespace(id=8, name="cody", display_name="Cody B"),
    ]
    fake = _write_self(
        guild_to_helper={123: SimpleNamespace(vc=_vc("voice-1", members=members))},
        guild_is_recording={123: True},
    )
    VoloBot._write_runtime_state(fake)
    state = json.loads((tmp_path / "bot_state.json").read_text())
    assert state["guilds"][0]["members"] == [
        {"id": 7, "name": "ed", "display_name": "Ed"},
        {"id": 8, "name": "cody", "display_name": "Cody B"},
    ]


def test_write_runtime_state_no_guilds(tmp_path, monkeypatch):
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    VoloBot._write_runtime_state(_write_self())  # must not raise
    state = json.loads((tmp_path / "bot_state.json").read_text())
    assert state["guilds"] == []
    assert state["started_at"] == 1000.0


def test_write_runtime_state_skips_bad_guild_keeps_good(tmp_path, monkeypatch):
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))

    class _Boom:
        @property
        def vc(self):
            raise RuntimeError("stale helper")

    fake = _write_self(
        guild_to_helper={1: _Boom(), 2: SimpleNamespace(vc=_vc("ok"))},
        guild_is_recording={2: False},
    )
    VoloBot._write_runtime_state(fake)  # must not raise
    state = json.loads((tmp_path / "bot_state.json").read_text())
    gids = [g["guild_id"] for g in state["guilds"]]
    assert gids == [2]  # bad guild skipped, good one kept


def test_write_runtime_state_swallows_write_failure(tmp_path, monkeypatch):
    # Outer guard: a serialization/IO failure must be swallowed (this
    # runs in the hardened teardown path).
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    monkeypatch.setattr(
        vb_mod.json, "dump", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    )
    VoloBot._write_runtime_state(_write_self())  # must not raise
    assert not (tmp_path / "bot_state.json").exists()
    # roborev #812: a failed write must not leave an orphaned .tmp.
    assert not (tmp_path / "bot_state.json.tmp").exists()


# ── upsert_player_entry: name someone on the call (add/update mapping) ─


def test_upsert_player_entry_in_memory_only_when_no_file(monkeypatch):
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", None)
    shared = {}  # the dict a running WhisperSink would hold
    fake = SimpleNamespace(player_map=shared)
    persisted = VoloBot.upsert_player_entry(fake, 42, "Ed", "Volo")
    assert persisted is False
    # mutated IN PLACE (int key) so the live session sees it
    assert shared is fake.player_map
    assert shared[42] == {"player": "Ed", "character": "Volo"}


def test_upsert_player_entry_persists_and_preserves_others(tmp_path, monkeypatch):
    pm = tmp_path / "player_map.yml"
    pm.write_text(
        yaml.dump({999: {"player": "Existing", "character": "Keep"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", str(pm))
    fake = SimpleNamespace(player_map={})
    persisted = VoloBot.upsert_player_entry(fake, 7, "Cody", "Jim")
    assert persisted is True
    on_disk = yaml.safe_load(pm.read_text())
    assert on_disk[7] == {"player": "Cody", "character": "Jim"}
    assert on_disk[999] == {"player": "Existing", "character": "Keep"}  # preserved
    assert fake.player_map[7] == {"player": "Cody", "character": "Jim"}


def test_upsert_player_entry_updates_existing(tmp_path, monkeypatch):
    pm = tmp_path / "player_map.yml"
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", str(pm))
    fake = SimpleNamespace(player_map={7: {"player": "old", "character": "old"}})
    VoloBot.upsert_player_entry(fake, "7", "New", "NewChar")  # str id coerced
    assert fake.player_map[7] == {"player": "New", "character": "NewChar"}
    assert yaml.safe_load(pm.read_text())[7] == {
        "player": "New",
        "character": "NewChar",
    }


def test_upsert_player_entry_refuses_non_dict_yaml(tmp_path, monkeypatch):
    """roborev #824: valid-but-non-mapping roster YAML must not be
    clobbered; the in-memory change still applies for the session."""
    pm = tmp_path / "player_map.yml"
    pm.write_text(yaml.dump(["not", "a", "mapping"]), encoding="utf-8")
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", str(pm))
    fake = SimpleNamespace(player_map={})
    with pytest.raises(ValueError):
        VoloBot.upsert_player_entry(fake, 7, "A", "B")
    assert fake.player_map[7] == {"player": "A", "character": "B"}  # live
    assert yaml.safe_load(pm.read_text()) == ["not", "a", "mapping"]  # untouched


def test_upsert_player_entry_atomic_no_orphan_on_write_failure(tmp_path, monkeypatch):
    """roborev #824: a mid-write failure must not corrupt the roster or
    leave a .tmp orphan (atomic tmp + os.replace)."""
    pm = tmp_path / "player_map.yml"
    pm.write_text(
        yaml.dump({1: {"player": "Keep", "character": "Keep"}}), encoding="utf-8"
    )
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", str(pm))
    # player_map_store does the writing and uses this same yaml module.
    monkeypatch.setattr(
        yaml, "dump", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    )
    fake = SimpleNamespace(player_map={})
    with pytest.raises(OSError):
        VoloBot.upsert_player_entry(fake, 7, "X", "Y")
    assert not (tmp_path / "player_map.yml.tmp").exists()  # no orphan
    # original roster intact — os.replace never happened
    assert yaml.safe_load(pm.read_text()) == {
        1: {"player": "Keep", "character": "Keep"}
    }
    assert fake.player_map[7] == {"player": "X", "character": "Y"}  # in-memory applied


# ── cpu_pct + hot-and-idle spin alert (discord-transcript-bot-309) ─────────


class _Clock:
    """Controllable process_time / monotonic pair."""

    def __init__(self):
        self.cpu = 100.0
        self.wall = 5000.0

    def advance(self, wall, cpu):
        self.wall += wall
        self.cpu += cpu


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(vb_mod.time, "process_time", lambda: c.cpu)
    monkeypatch.setattr(vb_mod.time, "monotonic", lambda: c.wall)
    return c


def _state(tmp_path):
    return json.loads((tmp_path / "bot_state.json").read_text())


def test_cpu_pct_is_measured_between_writes_and_alerts_when_idle(
    tmp_path, monkeypatch, clock
):
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    fake = _write_self()  # no guilds at all == idle
    VoloBot._write_runtime_state(fake)
    assert _state(tmp_path)["cpu_pct"] is None
    assert fake._cpu_alert is None

    clock.advance(wall=30.0, cpu=28.5)  # one core pegged for a heartbeat
    VoloBot._write_runtime_state(fake)
    assert _state(tmp_path)["cpu_pct"] == 95.0
    assert "kill -USR1" in fake._cpu_alert and "thread_dump" in fake._cpu_alert

    # A rapid follow-up write (lifecycle transition) reuses the reading and
    # keeps the baseline instead of producing a noisy sub-second sample.
    clock.advance(wall=0.2, cpu=0.0)
    VoloBot._write_runtime_state(fake)
    assert _state(tmp_path)["cpu_pct"] == 95.0

    clock.advance(wall=30.0, cpu=0.3)  # calmed down
    VoloBot._write_runtime_state(fake)
    assert _state(tmp_path)["cpu_pct"] == 1.0
    assert fake._cpu_alert is None


def test_hot_cpu_while_transcribing_is_not_an_alert(tmp_path, monkeypatch, clock):
    """The CPU backend legitimately uses every core mid-game; only hot AND
    idle (nothing queued, nothing produced recently) means a spin."""
    monkeypatch.setattr(vb_mod, "BOT_STATE_FILE", str(tmp_path / "bot_state.json"))
    fresh = _aged_session(tmp_path, 5)
    fake = _write_self(
        guild_to_helper={5: SimpleNamespace(vc=_vc("voice"))},
        # a transcription finished 5 s ago
        guild_whisper_sinks={5: _fake_sink(fresh, 0, result_age=5)},
        guild_is_recording={5: True},
    )
    VoloBot._write_runtime_state(fake)
    clock.advance(wall=30.0, cpu=120.0)  # 400%: four cores decoding
    VoloBot._write_runtime_state(fake)
    assert _state(tmp_path)["cpu_pct"] == 400.0
    assert fake._cpu_alert is None

    # Same load, but the room went quiet an hour ago and nothing is queued:
    # that is the discord-transcript-bot-309 signature.
    fake.guild_whisper_sinks[5] = _fake_sink(
        _aged_session(tmp_path, 3600), 0, result_age=3600
    )
    clock.advance(wall=30.0, cpu=30.0)
    VoloBot._write_runtime_state(fake)
    assert fake._cpu_alert is not None

    # ...unless audio is actually queued (busy, just slow).
    fake.guild_whisper_sinks[5] = _fake_sink(
        _aged_session(tmp_path, 3600), 3, result_age=3600
    )
    clock.advance(wall=30.0, cpu=30.0)
    VoloBot._write_runtime_state(fake)
    assert fake._cpu_alert is None


def test_heartbeat_loop_logs_the_cpu_alert(monkeypatch, caplog):
    real_sleep = asyncio.sleep

    async def fast_sleep(_seconds):
        await real_sleep(0)

    monkeypatch.setattr(vb_mod.asyncio, "sleep", fast_sleep)
    fake = SimpleNamespace(
        _write_runtime_state=lambda: [],
        _cpu_alert="Process CPU at 99% while transcription is idle — kill -USR1 1",
    )

    async def drive():
        task = asyncio.ensure_future(VoloBot._heartbeat_loop(fake))
        for _ in range(4):
            await real_sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.WARNING, logger="src.bot.volo_bot"):
        asyncio.run(drive())
    assert any("kill -USR1" in r.getMessage() for r in caplog.records)


# ── start_recording reports failure (discord-transcript-bot-vjm) ───────
# /scribe used to say "Recording." no matter what; now it only does when
# start_recording returns True.


def _rec_self(start_sink):
    return SimpleNamespace(
        guild_is_recording={},
        guild_whisper_sinks={},
        start_whisper_sink=start_sink,
        stop_recording=MagicMock(),
        _close_and_clean_sink_for_guild=MagicMock(),
        _write_runtime_state=MagicMock(),
    )


def test_start_recording_returns_true_and_sets_flag_on_success():
    fake = _rec_self(MagicMock())
    ctx = SimpleNamespace(guild_id=5)
    assert VoloBot.start_recording(fake, ctx) is True
    assert fake.guild_is_recording[5] is True
    fake._write_runtime_state.assert_called_once()


def test_start_recording_returns_false_and_cleans_up_when_sink_fails():
    fake = _rec_self(MagicMock(side_effect=RecordingException("already recording")))
    ctx = SimpleNamespace(guild_id=5)
    assert VoloBot.start_recording(fake, ctx) is False
    assert 5 not in fake.guild_is_recording, "no recording flag for a failed start"
    # Pycord's recorder may already be running (vc.start_recording succeeded
    # before the voice thread failed): it must be stopped, not orphaned.
    fake.stop_recording.assert_called_once_with(ctx)
    fake._close_and_clean_sink_for_guild.assert_called_once_with(5)
    fake._write_runtime_state.assert_called_once()


def test_start_recording_failure_cleanup_survives_a_stop_error():
    fake = _rec_self(MagicMock(side_effect=RuntimeError("thread start failed")))
    fake.stop_recording = MagicMock(side_effect=RecordingException("not recording"))
    ctx = SimpleNamespace(guild_id=5)
    assert VoloBot.start_recording(fake, ctx) is False  # must not raise
    fake._close_and_clean_sink_for_guild.assert_called_once_with(5)


# ── process shutdown drains before it leaves voice (discord-transcript-bot-jyd)


def test_shutdown_drains_every_sink_before_leaving_voice(caplog):
    """Leaving voice first handed the drain to an unawaited thread, so
    "Shutdown cleanup finished" came before the last transcriptions."""
    events = []

    class _Sink:
        def stop_voice_thread(self):
            events.append("drain")

        def close(self):
            events.append("close")

    class _VC:
        def is_recording(self):
            return True

        def stop_recording(self):
            # Pycord then schedules recorder_stopped, which tears down
            # whatever sink is still registered: shutdown must have taken
            # it first, or that unawaited teardown races its own (8899).
            events.append(
                "stop_recording, sink registered"
                if 7 in fake.guild_whisper_sinks
                else "stop_recording"
            )

        async def disconnect(self, force=False):
            events.append("disconnect")

    vc = _VC()
    fake = SimpleNamespace(
        _heartbeat_task=None,
        guild_whisper_sinks={7: _Sink()},
        guild_to_helper={7: SimpleNamespace(vc=vc)},
        guild_is_recording={7: True},
        voice_clients=[vc],
    )
    with caplog.at_level(logging.INFO, logger=vb_mod.logger.name):
        asyncio.run(VoloBot.stop_and_cleanup(fake))
    assert events == ["stop_recording", "drain", "close", "disconnect"]
    assert fake.guild_whisper_sinks == {} and fake.guild_to_helper == {}
    assert fake.guild_is_recording == {7: False}
    assert caplog.records[-1].getMessage() == "Shutdown cleanup finished."


def test_shutdown_stops_every_recorder_then_drains_the_sinks_together():
    """Guild by guild, the second guild kept recording through the first
    one's drain, and two slow drains added up past the dashboard's stop
    wait (discord-transcript-bot-brg)."""
    import threading

    events = []
    both_draining = threading.Barrier(2, timeout=5)

    class _Sink:
        def __init__(self, gid):
            self.gid = gid

        def stop_voice_thread(self):
            events.append(f"drain {self.gid}")
            # Each drain waits for the other: they only pass if they run
            # at the same time (run one after the other, the first times
            # out and the barrier ends broken).
            both_draining.wait()

        def close(self):
            events.append(f"close {self.gid}")

    class _VC:
        def __init__(self, gid):
            self.gid = gid

        def is_recording(self):
            return True

        def stop_recording(self):
            events.append(f"stop {self.gid}")

        async def disconnect(self, force=False):
            events.append(f"disconnect {self.gid}")

    vcs = {g: _VC(g) for g in (7, 8)}
    fake = SimpleNamespace(
        _heartbeat_task=None,
        guild_whisper_sinks={g: _Sink(g) for g in (7, 8)},
        guild_to_helper={g: SimpleNamespace(vc=vcs[g]) for g in (7, 8)},
        guild_is_recording={7: True, 8: True},
        voice_clients=list(vcs.values()),
    )
    asyncio.run(VoloBot.stop_and_cleanup(fake))
    assert events[:2] == ["stop 7", "stop 8"]
    assert set(events[2:6]) == {"drain 7", "drain 8", "close 7", "close 8"}
    assert events[6:] == ["disconnect 7", "disconnect 8"]
    assert not both_draining.broken
    assert fake.guild_whisper_sinks == {} and fake.guild_to_helper == {}


# ── on_voice_state_update owns the bot-left cleanup (discord-transcript-bot-xnj)


def _vs_self(**kw):
    base = dict(
        user=SimpleNamespace(id=100),
        guild_to_helper={},
        guild_is_recording={},
        guild_whisper_sinks={},
        _close_and_clean_sink_for_guild=MagicMock(),
        _write_runtime_state=MagicMock(),
        _on_bot_left_voice=None,
    )
    base.update(kw)
    fake = SimpleNamespace(**base)
    # Bind the real helper so the event path exercises it.
    fake._on_bot_left_voice = lambda gid: VoloBot._on_bot_left_voice(fake, gid)
    return fake


class _Chan:
    """Hashable stand-in for a voice channel (SimpleNamespace is not
    hashable, and the handler builds a set of connected channels)."""

    def __init__(self, guild_id, name):
        self.guild = SimpleNamespace(id=guild_id)
        self.name = name
        self.members = []


def _vstate(channel):
    return SimpleNamespace(channel=channel)


def test_bot_leaving_voice_tears_down_guild_vstate():
    chan = _Chan(9, "table")
    helper = SimpleNamespace(vc=SimpleNamespace(channel=chan), set_vc=MagicMock())
    fake = _vs_self(guild_to_helper={9: helper}, guild_is_recording={9: True})
    asyncio.run(
        VoloBot.on_voice_state_update(
            fake, SimpleNamespace(id=100), _vstate(chan), _vstate(None)
        )
    )
    assert 9 not in fake.guild_to_helper
    assert 9 not in fake.guild_is_recording, "a kicked bot must not stay 'recording'"
    helper.set_vc.assert_called_once_with(None)
    fake._close_and_clean_sink_for_guild.assert_called_once_with(9)
    assert fake._write_runtime_state.called


def test_other_member_leaving_connected_channel_refreshes_roster_only():
    chan = _Chan(9, "table")
    helper = SimpleNamespace(vc=SimpleNamespace(channel=chan), set_vc=MagicMock())
    fake = _vs_self(guild_to_helper={9: helper}, guild_is_recording={9: True})
    asyncio.run(
        VoloBot.on_voice_state_update(
            fake, SimpleNamespace(id=42), _vstate(chan), _vstate(None)
        )
    )
    assert fake.guild_to_helper == {9: helper}
    assert fake.guild_is_recording == {9: True}
    fake._close_and_clean_sink_for_guild.assert_not_called()
    fake._write_runtime_state.assert_called_once()


def test_voice_churn_elsewhere_does_not_touch_vstate():
    chan = _Chan(9, "table")
    other = _Chan(9, "afk")
    helper = SimpleNamespace(vc=SimpleNamespace(channel=chan), set_vc=MagicMock())
    fake = _vs_self(guild_to_helper={9: helper})
    asyncio.run(
        VoloBot.on_voice_state_update(
            fake, SimpleNamespace(id=42), _vstate(other), _vstate(None)
        )
    )
    fake._write_runtime_state.assert_not_called()
    fake._close_and_clean_sink_for_guild.assert_not_called()


# ── voice thread recovery (discord-transcript-bot-7g8) ────────────────


def _recovery_self(sink, connected=True):
    fake = SimpleNamespace(
        VOICE_RESTART_DELAY_S=0,
        guild_whisper_sinks={1: sink},
        guild_to_helper={1: object()} if connected else {},
        guild_is_recording={1: True},
        start_recording=MagicMock(return_value=True),
        _voice_recovery={},
    )

    async def end(ctx):
        fake.guild_whisper_sinks.pop(1, None)
        fake.guild_is_recording[1] = False

    fake.end_recording_session = MagicMock(side_effect=end)
    return fake


def _recovery_ctx():
    sent = []

    async def send(msg):
        sent.append(msg)

    return SimpleNamespace(guild_id=1, channel=SimpleNamespace(send=send)), sent


def test_recover_restarts_and_tells_the_channel():
    sink = object()
    fake = _recovery_self(sink)
    ctx, sent = _recovery_ctx()
    ok = asyncio.run(VoloBot._recover_voice_thread(fake, ctx, sink, RuntimeError()))
    assert ok is True
    fake.end_recording_session.assert_called_once_with(ctx)
    fake.start_recording.assert_called_once_with(ctx)
    assert sent and "restarted" in sent[0]


def test_recover_reports_a_failed_restart():
    sink = object()
    fake = _recovery_self(sink)
    fake.start_recording.return_value = False
    ctx, sent = _recovery_ctx()
    assert asyncio.run(VoloBot._recover_voice_thread(fake, ctx, sink, None)) is False
    assert "could not restart" in sent[0]


def test_recover_ignores_a_sink_that_was_already_replaced():
    fake = _recovery_self(object())
    ctx, sent = _recovery_ctx()
    assert (
        asyncio.run(VoloBot._recover_voice_thread(fake, ctx, object(), None)) is False
    )
    fake.end_recording_session.assert_not_called()
    assert sent == []


def test_recover_does_not_restart_after_a_disconnect():
    sink = object()
    fake = _recovery_self(sink, connected=False)
    ctx, sent = _recovery_ctx()
    assert asyncio.run(VoloBot._recover_voice_thread(fake, ctx, sink, None)) is False
    fake.start_recording.assert_not_called()


def test_stop_during_the_restart_window_wins():
    """roborev #6513: a /stop between the recovery's teardown and its
    restart was answered 'Not recording' and then overridden."""
    sink = object()
    fake = _recovery_self(sink)
    fake.VOICE_RESTART_DELAY_S = 0.05
    ctx, sent = _recovery_ctx()

    async def scenario():
        task = asyncio.ensure_future(
            VoloBot._recover_voice_thread(fake, ctx, sink, None)
        )
        await asyncio.sleep(0.01)  # teardown done, now sleeping
        assert VoloBot.cancel_voice_recovery(fake, 1) is True
        return await task

    assert asyncio.run(scenario()) is False
    fake.start_recording.assert_not_called()
    assert sent == []
    assert VoloBot.cancel_voice_recovery(fake, 1) is False


# ── settings read from the environment and the roster sync ──────────────


def test_transcriber_from_env_defaults_to_local():
    assert vb_mod.transcriber_from_env(None) == "local"
    assert vb_mod.transcriber_from_env("") == "local"
    assert vb_mod.transcriber_from_env("whatever") == "local"
    assert vb_mod.transcriber_from_env(" OpenAI ") == "openai"


def test_load_player_map_handles_unset_and_missing(tmp_path):
    assert vb_mod.load_player_map(None) == {}
    assert vb_mod.load_player_map(str(tmp_path / "nope.yml")) == {}
    pm = tmp_path / "player_map.yml"
    pm.write_text(yaml.dump({1: {"player": "A", "character": "B"}}), encoding="utf-8")
    assert vb_mod.load_player_map(str(pm)) == {1: {"player": "A", "character": "B"}}


def test_update_player_map_adds_missing_members_and_keeps_edits(tmp_path, monkeypatch):
    pm = tmp_path / "player_map.yml"
    pm.write_text(
        yaml.dump({1: {"player": "Hand", "character": "Edited"}}), encoding="utf-8"
    )
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", str(pm))
    members = [
        SimpleNamespace(id=1, name="one", display_name="One"),
        SimpleNamespace(id=2, name="two", display_name="Two"),
    ]
    fake = SimpleNamespace(player_map={})
    ctx = SimpleNamespace(guild=SimpleNamespace(members=members))
    added = asyncio.run(VoloBot.update_player_map(fake, ctx))
    assert added == 1
    assert fake.player_map == {
        1: {"player": "Hand", "character": "Edited"},
        2: {"player": "two", "character": "Two"},
    }
    assert yaml.safe_load(pm.read_text()) == fake.player_map
    assert not (tmp_path / "player_map.yml.tmp").exists()


def test_update_player_map_without_a_file_is_in_memory_only(monkeypatch):
    monkeypatch.setattr(vb_mod, "PLAYER_MAP_FILE_PATH", None)
    fake = SimpleNamespace(player_map={})
    ctx = SimpleNamespace(
        guild=SimpleNamespace(
            members=[SimpleNamespace(id=5, name="n", display_name="d")]
        )
    )
    assert asyncio.run(VoloBot.update_player_map(fake, ctx)) == 1
    assert fake.player_map == {5: {"player": "n", "character": "d"}}


# ── Pycord stopping the recorder on its own (discord-transcript-bot-7ox) ──


class _RecorderSink:
    """Stands in for WhisperSink in start_whisper_sink."""

    def __init__(self, *args, **kwargs):
        self.session_file = "transcripts/2026-12-23_20-00-00.txt"
        self.closed = False

    def start_voice_thread(self, on_exception=None):
        pass

    def stop_voice_thread(self):
        pass

    def close(self):
        self.closed = True


def _recording_bot(monkeypatch):
    """A fake VoloBot that runs the real start_recording/start_whisper_sink
    and keeps the callback it hands Pycord's recorder."""
    from unittest.mock import AsyncMock

    monkeypatch.setattr(vb_mod, "WhisperSink", _RecorderSink)
    captured = {}

    class _VC:
        connected = True

        def start_recording(self, sink, callback, *args):
            captured.update(sink=sink, callback=callback, args=args)

        def is_connected(self):
            return self.connected

    fake = SimpleNamespace(
        loop=None,
        transcriber_type="local",
        player_map={},
        guild_whisper_sinks={},
        guild_last_session_file={},
        guild_is_recording={},
        guild_to_helper={5: SimpleNamespace(vc=_VC())},
        _tag_session=lambda ctx, sink: None,
        _write_runtime_state=MagicMock(),
        SINK_DATA_LENGTH=50000,
        SINK_MAX_SPEAKERS=10,
    )
    fake._close_and_clean_sink_for_guild = lambda gid: (
        VoloBot._close_and_clean_sink_for_guild(fake, gid)
    )
    fake.start_whisper_sink = lambda ctx: VoloBot.start_whisper_sink(fake, ctx)
    ctx = SimpleNamespace(guild_id=5, channel=SimpleNamespace(send=AsyncMock()))
    assert VoloBot.start_recording(fake, ctx) is True
    return fake, ctx, captured


def test_recorder_stopping_on_its_own_clears_recording_and_says_so(monkeypatch):
    """Pycord's packet or event router stops the recorder when it raises.
    The guild was left 'recording' with no sink: /scribe said 'Already
    recording', the dashboard showed a recording and the watchdog saw
    nothing, while nothing was transcribed."""
    fake, ctx, captured = _recording_bot(monkeypatch)
    sink = captured["sink"]
    fake._write_runtime_state.reset_mock()

    asyncio.run(captured["callback"](sink, *captured["args"]))

    assert fake.guild_is_recording == {5: False}
    assert fake.guild_whisper_sinks == {}
    assert sink.closed
    fake._write_runtime_state.assert_called()
    ctx.channel.send.assert_awaited_once()
    notice = ctx.channel.send.await_args.args[0]
    assert "/scribe" in notice and "stopped" in notice


def test_a_recorder_stopped_by_a_dropped_voice_connection_says_so(monkeypatch):
    """Pycord also stops the recorder when it disconnects from voice on its
    own (a failed reconnect, close code 4014/4021...). That is not a router
    error, and /scribe cannot restart it: the bot is no longer connected
    (roborev #8989)."""
    fake, ctx, captured = _recording_bot(monkeypatch)
    sink = captured["sink"]
    fake.guild_to_helper[5].vc.connected = False

    asyncio.run(captured["callback"](sink, *captured["args"]))

    assert fake.guild_is_recording == {5: False}
    assert fake.guild_whisper_sinks == {} and sink.closed
    notice = ctx.channel.send.await_args.args[0]
    assert "/connect" in notice and "voice receiver" not in notice
    # the bot-left cleanup may already have dropped the voice client
    fake, ctx, captured = _recording_bot(monkeypatch)
    fake.guild_to_helper.clear()
    asyncio.run(captured["callback"](captured["sink"], *captured["args"]))
    assert "/connect" in ctx.channel.send.await_args.args[0]


def test_a_deliberate_stop_posts_no_notice(monkeypatch):
    """/stop, /disconnect, shutdown and a restart clear the flag before they
    stop the recorder; the callback then only tears the sink down."""
    fake, ctx, captured = _recording_bot(monkeypatch)
    sink = captured["sink"]
    fake.guild_is_recording[5] = False  # what VoloBot.stop_recording does first

    asyncio.run(captured["callback"](sink, *captured["args"]))

    assert fake.guild_whisper_sinks == {}
    assert sink.closed
    ctx.channel.send.assert_not_awaited()


def test_a_stop_for_a_replaced_sink_posts_no_notice(monkeypatch):
    """A late callback for an older sink must not end a newer recording."""
    fake, ctx, captured = _recording_bot(monkeypatch)
    newer = _RecorderSink()
    fake.guild_whisper_sinks[5] = newer

    asyncio.run(captured["callback"](captured["sink"], *captured["args"]))

    assert fake.guild_is_recording == {5: True}
    assert fake.guild_whisper_sinks == {5: newer} and not newer.closed
    ctx.channel.send.assert_not_awaited()
