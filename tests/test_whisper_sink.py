"""Tests for WhisperSink file-handle lifecycle.

These cover the roborev #514 fixes: lazy file open, race-safe close, and
no empty file created when a sink is constructed but never used.
"""

import io
import json
import os
import threading
import time
import wave
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import src.sinks.whisper_sink as ws
from src.asr.base import NormalizedSegment, TranscribeResult
from src.sinks.whisper_sink import DEFAULT_INITIAL_PROMPT, Speaker, WhisperSink


def _fake_backend(segments):
    """A stand-in transcription backend whose transcribe() returns the given
    segments wrapped in a TranscribeResult — replaces sink._backend so the
    sink's accuracy filters can be exercised without loading a model."""
    return SimpleNamespace(
        transcribe=lambda *a, **k: TranscribeResult(segments=list(segments), info=None)
    )


def _wav_bytesio(seconds=0.5):
    """A valid Discord-format (48kHz/16-bit/stereo) silent WAV in memory,
    long enough to pass transcribe_audio's >0.1s length guard."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(b"\x00\x00\x00\x00" * int(48000 * seconds))
    buf.seek(0)
    return buf


def _done_future(value=None, exc=None):
    """A pre-completed Future, as add_done_callback would hand to the
    commit callback."""
    f = Future()
    if exc is not None:
        f.set_exception(exc)
    else:
        f.set_result(value)
    return f


def _make_sink(tmp_path, monkeypatch, player_map=None):
    """Construct a WhisperSink with cwd pointed at a temp dir so the
    transcripts/ side effect lands there."""
    monkeypatch.chdir(tmp_path)
    sink = WhisperSink(
        data_length=50000,
        max_speakers=10,
        transcriber_type="local",
        player_map=player_map or {},
    )
    return sink


def test_constructed_sink_does_not_create_file(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    assert not os.path.exists(sink.session_file), (
        "session file should not exist until first write"
    )
    sink.close()


def test_lazy_open_creates_file_on_first_write(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    fh = sink._get_session_fh()
    assert fh is not None
    fh.write("hello\n")
    fh.flush()
    assert os.path.exists(sink.session_file)
    sink.close()


def test_get_session_fh_returns_none_after_close(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink._get_session_fh()  # open it
    sink.close()
    assert sink._get_session_fh() is None, (
        "after close, lazy-open must refuse to re-open the file"
    )


def test_session_fh_writable_during_stop_drain(tmp_path, monkeypatch):
    """Drain-on-stop fix: a transcription that finishes during /stop
    teardown (running already False because stop_voice_thread ran, but
    the sink not yet close()d) must still open/write the per-session
    .txt. Previously _get_session_fh() returned None whenever
    `running` was False, so a session whose only speech transcribed
    just after /stop got NO .txt file (the JSON log still had it)."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.running = False  # what stop_voice_thread() sets; close() not called yet
    fh = sink._get_session_fh()
    assert fh is not None, "drain-window write must still get a file handle"
    fh.write("drained line\n")
    fh.flush()
    assert os.path.exists(sink.session_file)
    sink.close()
    assert sink._get_session_fh() is None, (
        "once close() finalizes the file, further writes are refused"
    )


def test_close_is_idempotent(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink._get_session_fh()
    sink.close()
    # Second close must not raise. running is already False, fh is None.
    sink.close()


# ── write() normalization for the DAVE voice-receive API ──────────────
# Pycord's fix/voice-rec-2 (DAVE) branch delivers a VoiceData object
# (decrypted+decoded) and passes the User/Member, not raw bytes + int.
# Live test on 2026-05-18 hit `TypeError: object of type 'VoiceData'
# has no len()`. These guard the normalization back to (bytes, int-id).


class _FakeUser:
    def __init__(self, uid):
        self.id = uid


class _FakeVoiceData:
    def __init__(self, pcm, source):
        self.pcm = pcm
        self.source = source


def test_write_normalizes_voicedata_and_user(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    vd = _FakeVoiceData(pcm=b"\x01\x02\x03\x04", source=_FakeUser(4242))
    sink.write(vd, vd.source)
    item = sink.voice_queue.get_nowait()
    assert item[0] == 4242, "user must be the int id, not the User object"
    assert item[1] == b"\x01\x02\x03\x04", "must queue the decoded PCM bytes"
    assert isinstance(item[2], float)
    sink.close()


def test_write_backward_compatible_with_bytes_and_int(tmp_path, monkeypatch):
    """getattr fallbacks keep the old (bytes, int) contract working."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.write(b"\xaa\xbb", 999)
    item = sink.voice_queue.get_nowait()
    assert item[0] == 999
    assert item[1] == b"\xaa\xbb"
    sink.close()


def test_write_drops_unattributed_or_empty(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.write(_FakeVoiceData(pcm=b"abc", source=None), None)
    sink.write(_FakeVoiceData(pcm=b"", source=_FakeUser(1)), _FakeUser(1))
    assert sink.voice_queue.empty(), "frames with no source or no audio must be dropped"
    sink.close()


def test_write_trims_to_data_length(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.data_length = 4
    vd = _FakeVoiceData(pcm=b"0123456789", source=_FakeUser(7))
    sink.write(vd, vd.source)
    item = sink.voice_queue.get_nowait()
    assert item[1] == b"6789", "oversized buffer keeps only the last data_length bytes"
    sink.close()


def test_transcribe_writes_discord_pcm_wav_header(tmp_path, monkeypatch):
    """roborev #782 (LOW): transcribe() now sources the PCM format from
    discord.opus.Decoder instead of the removed self.vc.decoder. Assert
    the emitted WAV header is Discord's fixed 48kHz / 16-bit / stereo so
    the value-equivalence of the swap is guarded (no whisper model
    loaded — transcribe_audio is stubbed to capture the header)."""
    sink = _make_sink(tmp_path, monkeypatch)
    captured = {}

    def _capture(wav_io):
        wav_io.seek(0)
        with wave.open(wav_io, "rb") as w:
            captured["channels"] = w.getnchannels()
            captured["sampwidth"] = w.getsampwidth()
            captured["framerate"] = w.getframerate()
        return ""

    monkeypatch.setattr(sink, "transcribe_audio", _capture)
    spk = Speaker(user=1, player="p", character="c", data=b"\x00\x01" * 480)
    sink.transcribe(spk)

    assert captured == {"channels": 2, "sampwidth": 2, "framerate": 48000}
    sink.close()


def test_stop_voice_thread_safe_when_vc_none(tmp_path, monkeypatch):
    """roborev #784 / live bug: stop_voice_thread's finally referenced
    self.vc.channel.guild.id, which AttributeErrors after /disconnect
    (self.vc is None, no voice_thread started) and crashed
    /stop|/disconnect via cleanup_sink. Must be no-op-safe."""
    sink = _make_sink(tmp_path, monkeypatch)
    assert sink.vc is None  # _make_sink never starts recording
    sink.stop_voice_thread()  # must not raise
    sink.close()


def test_stop_voice_thread_uses_bounded_join(tmp_path, monkeypatch):
    """Regression: an unbounded voice_thread.join() blocked the asyncio
    event loop during /stop teardown, so a concurrent interaction (an
    impatient second /stop) got 'The application did not respond'. The
    join must be time-bounded so teardown can't wedge the loop forever."""
    sink = _make_sink(tmp_path, monkeypatch)

    class _FakeThread:
        def __init__(self):
            self.join_timeout = "NOT CALLED"

        def join(self, timeout=None):
            self.join_timeout = timeout

        def is_alive(self):
            return False

    ft = _FakeThread()
    sink.voice_thread = ft
    sink.stop_voice_thread()  # must not raise / hang
    assert ft.join_timeout == sink.JOIN_TIMEOUT_S, (
        "join() must be called with a finite timeout, not unbounded"
    )
    sink.close()


def test_stop_voice_thread_warns_and_returns_when_thread_wont_die(
    tmp_path, monkeypatch, caplog
):
    """roborev #788 (LOW): cover the is_alive()==True branch — a thread
    that doesn't exit within the timeout must be abandoned (logged
    warning) and stop_voice_thread() must still return promptly, not
    hang. The thread is a daemon so abandoning it is safe."""
    import logging

    sink = _make_sink(tmp_path, monkeypatch)

    class _StuckThread:
        def join(self, timeout=None):
            return  # returns immediately (timeout elapsed) but...

        def is_alive(self):
            return True  # ...still alive

    sink.voice_thread = _StuckThread()
    with caplog.at_level(logging.WARNING):
        sink.stop_voice_thread()  # must return, not hang
    assert any("did not exit" in r.message for r in caplog.records), (
        "a non-exiting voice thread must log a warning"
    )
    sink.close()


def test_concurrent_lazy_open_only_opens_once(tmp_path, monkeypatch):
    """Multiple executor workers may race to first-write. The lock must
    ensure exactly one file handle is opened."""
    sink = _make_sink(tmp_path, monkeypatch)
    handles = []

    def grab():
        handles.append(sink._get_session_fh())

    threads = [threading.Thread(target=grab) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # All threads got the same handle (the one stored on the sink).
    assert all(h is sink._session_fh for h in handles)
    assert len({id(h) for h in handles}) == 1
    sink.close()


# ── Roster -> initial_prompt proper-noun biasing (discord-transcript-bot-cul) ──


def test_initial_prompt_includes_roster_names(tmp_path, monkeypatch):
    pm = {
        1: {"player": "Reiko Tanaka", "character": "Gus"},
        2: {"player": "Steve Calderon", "character": "Johan"},
    }
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    p = sink.initial_prompt
    assert p.startswith(DEFAULT_INITIAL_PROMPT)
    for name in ("Gus", "Johan", "Reiko Tanaka", "Steve Calderon"):
        assert name in p, f"{name} should be biased into the prompt"
    # ALL character names precede ALL player names (global, not per-entry):
    # a later entry's character must outrank an earlier entry's player so
    # the char-budget truncation keeps the higher-value (spoken-most) names.
    assert max(p.index("Gus"), p.index("Johan")) < min(
        p.index("Reiko Tanaka"), p.index("Steve Calderon")
    )
    sink.close()


def test_initial_prompt_defaults_without_roster(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    assert sink.initial_prompt == DEFAULT_INITIAL_PROMPT
    sink.close()


def test_initial_prompt_dedupes_case_insensitively(tmp_path, monkeypatch):
    pm = {
        1: {"player": "Sam", "character": "Gus"},
        2: {"player": "sam", "character": "Gus"},  # both dup of entry 1
    }
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    assert sink.initial_prompt.count("Gus") == 1
    assert sink.initial_prompt.lower().count("sam") == 1
    sink.close()


def test_initial_prompt_skips_malformed_and_empty_entries(tmp_path, monkeypatch):
    pm = {
        1: "not-a-dict",
        2: {"player": "", "character": None},
        3: {"character": "Noah"},
    }
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    assert "Noah" in sink.initial_prompt
    sink.close()


def test_initial_prompt_respects_char_budget(tmp_path, monkeypatch):
    pm = {
        i: {
            "player": f"PlayerNameNumber{i:03d}",
            "character": f"CharacterNameNumber{i:03d}",
        }
        for i in range(200)
    }
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    assert len(sink.initial_prompt) <= sink.MAX_INITIAL_PROMPT_CHARS
    assert sink.initial_prompt.startswith(DEFAULT_INITIAL_PROMPT)
    # Truncated whole-name: ends cleanly with a period, no dangling comma.
    assert sink.initial_prompt.endswith(".")
    assert not sink.initial_prompt.rstrip(".").endswith(",")
    sink.close()


# ── Prompt-echo hallucination guard ──────────────────────────────────────
# Whisper regurgitates the roster names from initial_prompt on near-silent
# audio (an 85ms clip transcribed as "Sovereign Lord GM says,"). These guard
# the drop-the-echo filter that kills that leak while keeping real speech.


def test_prompt_echo_drops_bare_and_filler_suffixed_name(tmp_path, monkeypatch):
    pm = {1: {"player": "Sovereign Lord GM", "character": "Noah"}}
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    assert "Sovereign Lord GM" in sink._prompt_names
    assert sink._drop_if_prompt_echo(" Sovereign Lord GM") == ""
    assert sink._drop_if_prompt_echo("Sovereign Lord GM says,") == ""
    assert sink._is_prompt_echo("sovereign lord gm SAID.") is True
    sink.close()


def test_prompt_echo_keeps_real_speech(tmp_path, monkeypatch):
    pm = {1: {"player": "Sovereign Lord GM", "character": "Noah"}}
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    # A name embedded in a real sentence (or with real trailing content) is
    # kept — only a whole-utterance echo is dropped.
    for keep in (
        "Noah, watch out!",
        "I cast fireball",
        "Sovereign Lord GM says we should go now",
    ):
        assert sink._drop_if_prompt_echo(keep) == keep
    sink.close()


def test_prompt_echo_noop_without_roster(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    assert sink._prompt_names == []
    assert sink._is_prompt_echo("Sovereign Lord GM says,") is False
    assert (
        sink._drop_if_prompt_echo("Sovereign Lord GM says,")
        == "Sovereign Lord GM says,"
    )
    sink.close()


def test_transcribe_audio_drops_prompt_echo_end_to_end(tmp_path, monkeypatch):
    pm = {1: {"player": "Sovereign Lord GM", "character": "Noah"}}
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    monkeypatch.setattr(ws, "wav_seconds", lambda _f: 1.0)  # pass the length gate
    seg = SimpleNamespace(text=" Sovereign Lord GM says,")
    sink._backend = _fake_backend([seg])
    assert sink.transcribe_audio(io.BytesIO()) == ""
    sink.close()


def test_prompt_echo_drops_multiple_concatenated_names(tmp_path, monkeypatch):
    """The leak isn't only single names: "Sovereign Lord GM, Rahul Patch
    Sarker." is several prompt names run together and must also drop."""
    pm = {
        1: {"player": "Sovereign Lord GM", "character": "Noah"},
        2: {"player": "Rahul Patch Sarker", "character": "William"},
    }
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    assert sink._drop_if_prompt_echo("Sovereign Lord GM, Rahul Patch Sarker.") == ""
    # comma-separated names (how the prompt lists them) drop via punctuation
    # normalization — no article/conjunction filler needed
    assert sink._is_prompt_echo("Noah, William.") is True
    # a real sentence that happens to contain names (with an article between
    # them) is kept — "and"/"the" are NOT fillers, so this survives
    assert sink._drop_if_prompt_echo("Noah and William") != ""
    assert sink._drop_if_prompt_echo("Noah hands William the gun") != ""
    sink.close()


def test_known_whisper_artifact_dropped(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    assert sink._drop_if_prompt_echo("Subtitles by the Amara.org community") == ""
    assert sink._drop_if_prompt_echo("Thank you for watching!") == ""
    assert sink._is_hallucination_phrase("please subscribe") is True
    # a real sentence that merely contains "thank you" is kept (exact-match only)
    assert (
        sink._drop_if_prompt_echo("thank you for the potion")
        == "thank you for the potion"
    )
    sink.close()


class _Seg:
    """Minimal stand-in for a faster-whisper Segment with the quality
    metrics the hallucination filter inspects."""

    def __init__(
        self, text, no_speech_prob=0.0, avg_logprob=0.0, compression_ratio=1.0
    ):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob
        self.compression_ratio = compression_ratio


def test_accept_segment_filters_by_metrics(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    keep = _Seg("real speech here", no_speech_prob=0.1, avg_logprob=-0.3)
    assert sink._accept_segment(keep) is True
    assert sink._accept_segment(_Seg("   ")) is False  # empty
    assert sink._accept_segment(_Seg("x", no_speech_prob=0.95)) is False  # silence
    assert sink._accept_segment(_Seg("x", avg_logprob=-1.5)) is False  # low confidence
    assert sink._accept_segment(_Seg("la la la", compression_ratio=3.0)) is False  # rep
    assert (
        sink._accept_segment(_Seg("Subtitles by the Amara.org community")) is False
    )  # known artifact
    sink.close()


def test_transcribe_audio_keeps_only_good_segments(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    monkeypatch.setattr(ws, "wav_seconds", lambda _f: 1.0)
    segs = [
        _Seg(" Real line.", no_speech_prob=0.1, avg_logprob=-0.3),
        _Seg(" Subtitles by the Amara.org community", avg_logprob=-0.3),
        _Seg(" la la la la", compression_ratio=3.5),
        _Seg(" Another real bit.", no_speech_prob=0.1, avg_logprob=-0.2),
    ]
    sink._backend = _fake_backend(segs)
    assert sink.transcribe_audio(io.BytesIO()) == " Real line. Another real bit."
    sink.close()


def test_biasing_disabled_via_env(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "BIAS_PROMPT_WITH_ROSTER", False)
    pm = {1: {"player": "Sovereign Lord GM", "character": "Noah"}}
    sink = _make_sink(tmp_path, monkeypatch, player_map=pm)
    assert sink.initial_prompt == DEFAULT_INITIAL_PROMPT
    assert sink._prompt_names == []
    sink.close()


def test_env_flag_parsing():
    # unset -> default truthy; explicit falsy tokens (any case) -> False
    assert ws._env_flag(None) is True
    assert ws._env_flag("1") is True
    assert ws._env_flag("true") is True
    assert ws._env_flag("yes") is True
    assert ws._env_flag("anything") is True
    for falsy in ("", "0", "false", "FALSE", "No", " no "):
        assert ws._env_flag(falsy) is False, falsy


# ── Words before a repetition loop are kept (discord-transcript-bot-2jb) ──


@pytest.mark.parametrize(
    "text,before",
    [
        # 2026-11-10: the loop ran to the token limit, cut mid-word
        ("Oh, wait race race race race race race rac", "Oh, wait"),
        ("They have race race race race", "They have"),
        ("Okay so the plan is go go go go", "Okay so the plan is"),
        ("Reiko does a b a b a b a b a b", "Reiko does"),  # a two-word unit
        # the whole segment is the loop: nothing to keep
        ("race race race race race", ""),
        ("Yeah. Yeah. Yeah. Yeah. Yeah.", ""),
        ("We go in, we go in, we go in, we go in", ""),
        # one word before the loop is as likely noise as speech
        ("Gosh race race race race", ""),
        # real loops run to the token limit, far past four repeats: the
        # loop's own first words are not speech (roborev #8897)
        (" ".join(["race"] * 20), ""),
        ("Gosh " + " ".join(["race"] * 20), ""),
        (" ".join(["a b"] * 10), ""),
        (" ".join(["Thank you."] * 12), ""),
        ("Oh, wait " + " ".join(["race"] * 50), "Oh, wait"),
        # repeats that stop before the end are speech, not a loop
        ("I said no no no no that is wrong", ""),
        ("hello world", ""),
        ("", ""),
    ],
)
def test_text_before_loop(text, before):
    assert ws.text_before_loop(text) == before


def test_a_repetitive_segment_keeps_the_words_before_its_loop(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    loop = _Seg(" Oh, wait race race race race race race", compression_ratio=20.0)
    assert sink._segment_text(loop) == " Oh, wait"
    assert sink._accept_segment(loop) is True
    # all loop, or one word before it: dropped whole, as before
    assert (
        sink._segment_text(_Seg(" race race race race", compression_ratio=20.0)) == ""
    )
    assert (
        sink._segment_text(_Seg(" Ext Ext Ext Ext Ext", compression_ratio=18.7)) == ""
    )
    # the other checks still apply to what is kept
    unsure = _Seg(
        " Oh, wait race race race race", compression_ratio=20.0, avg_logprob=-1.5
    )
    assert sink._segment_text(unsure) == ""
    sink.close()


def test_transcribe_audio_keeps_speech_before_a_loop(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    sink._backend = _fake_backend(
        [
            NormalizedSegment(text=" We hit the van."),
            NormalizedSegment(
                text=" Then Reiko race race race race race", compression_ratio=24.0
            ),
        ]
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == " We hit the van. Then Reiko"
    sink.close()


def test_mlx_speech_in_its_own_segment_ahead_of_a_loop_is_kept(tmp_path, monkeypatch):
    """mlx_whisper gives every segment of a window the window's metrics, so
    a clean segment ahead of a loop segment carries the loop's compression
    ratio (discord-transcript-bot-x5i). Built through _normalize_mlx from
    the shape mlx_whisper returns."""
    from src.asr.mlx_backend import _normalize_mlx

    window = {"no_speech_prob": 0.01, "avg_logprob": -0.4, "compression_ratio": 3.1}
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    sink._backend = _fake_backend(
        _normalize_mlx(
            [
                {"text": " I swing at the goblin,", **window},
                {"text": " wait wait wait wait wait wait wait", **window},
            ]
        )
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == " I swing at the goblin,"
    sink.close()


def test_a_segment_after_the_loop_does_not_cost_the_words_before_it(
    tmp_path, monkeypatch
):
    """Joining a whole repetitive window hid a loop that a later segment
    followed: the join had no loop at its end, so everything was dropped,
    where judging the segments one by one kept the words before the loop
    (roborev #9121). A join closes where a loop ends, and what follows is
    judged on its own; two loops each keep their own words."""
    window = {"no_speech_prob": 0.01, "avg_logprob": -0.4, "compression_ratio": 3.1}
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    sink._backend = _fake_backend(
        [
            NormalizedSegment(
                text=" I swing at the goblin goblin goblin goblin", **window
            ),
            NormalizedSegment(text=" Okay.", **window),
        ]
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == " I swing at the"
    sink._backend = _fake_backend(
        [
            NormalizedSegment(text=" I cast fire fire fire fire", **window),
            NormalizedSegment(text=" then we run run run run", **window),
        ]
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == " I cast then we"
    # a segment that is all repetition does not close the join early: the
    # words before the loop that ends the window are kept (roborev #9185)
    sink._backend = _fake_backend(
        [
            NormalizedSegment(text=" No, no, no, no.", **window),
            NormalizedSegment(
                text=" Wait, I swing at the goblin goblin goblin goblin", **window
            ),
        ]
    )
    assert (
        sink.transcribe_audio(_wav_bytesio(0.5))
        == " No, no, no, no. Wait, I swing at the"
    )
    # a loop split over two segments still keeps the words ahead of it
    sink._backend = _fake_backend(
        [
            NormalizedSegment(text=" I swing at the", **window),
            NormalizedSegment(text=" goblin goblin", **window),
            NormalizedSegment(text=" goblin goblin goblin", **window),
        ]
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == " I swing at the"
    sink.close()


def test_a_window_that_is_all_loop_is_still_dropped(tmp_path, monkeypatch):
    window = {"compression_ratio": 6.0, "avg_logprob": -0.3, "no_speech_prob": 0.1}
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    sink._backend = _fake_backend(
        [
            NormalizedSegment(text=" race race race race", **window),
            NormalizedSegment(text=" race race race race", **window),
        ]
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == ""
    sink.close()


def test_clean_segments_of_one_window_are_judged_one_by_one(tmp_path, monkeypatch):
    """Below the repetition threshold nothing is joined, so the per-segment
    artifact check still drops a lone artifact segment."""
    window = {"compression_ratio": 1.2, "avg_logprob": -0.2, "no_speech_prob": 0.05}
    sink = _make_sink(tmp_path, monkeypatch, player_map={})
    seen = []
    monkeypatch.setattr(
        sink, "_segment_text", lambda seg: seen.append(seg.text) or seg.text
    )
    sink._backend = _fake_backend(
        [
            NormalizedSegment(text=" We hit the van.", **window),
            NormalizedSegment(text=" Then we ran.", **window),
        ]
    )
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == " We hit the van. Then we ran."
    assert seen == [" We hit the van.", " Then we ran."]
    sink.close()


# ── Decode params + batched CPU inference reach the model
#    (discord-transcript-bot-std / discord-transcript-bot-ob3) ──


def test_transcribe_audio_forwards_configured_params_to_backend(tmp_path, monkeypatch):
    """beam_size/best_of are read from module-level config (not hardcoded) and,
    with the biased initial_prompt and VAD settings, forwarded to the selected
    backend. (batch_size is a faster-whisper-only knob and is covered in the
    backend's own test.)"""
    sink = _make_sink(
        tmp_path, monkeypatch, player_map={1: {"player": "Sam", "character": "Gus"}}
    )
    captured = {}

    def fake_transcribe(audio, **kwargs):
        captured.update(kwargs)
        return TranscribeResult(
            segments=[NormalizedSegment(text="hello there")], info=None
        )

    sink._backend = SimpleNamespace(transcribe=fake_transcribe)
    monkeypatch.setattr(ws, "WHISPER_BEAM_SIZE", 7)
    monkeypatch.setattr(ws, "WHISPER_BEST_OF", 9)

    out = sink.transcribe_audio(_wav_bytesio(0.5))
    assert out == "hello there"
    assert captured["beam_size"] == 7
    assert captured["best_of"] == 9
    assert captured["initial_prompt"] == sink.initial_prompt
    assert captured["vad_filter"] is True
    assert captured["no_speech_threshold"] == 0.6
    sink.close()


def test_capture_info_records_the_decode_settings_the_backend_uses(
    tmp_path, monkeypatch
):
    """3u4: MLX decodes in one greedy pass at temperature 0 and ignores
    beam_size, best_of and VAD, so its capture info records that, not them."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink._backend = SimpleNamespace(name="mlx-whisper", model_id="repo")
    mlx = sink._capture_session_info("s")
    assert mlx["backend"] == "mlx-whisper" and mlx["temperature"] == 0.0
    assert not {"beam_size", "best_of", "vad_parameters"} & set(mlx)
    sink._backend = SimpleNamespace(name="faster-whisper", model_id="large-v3")
    fw = sink._capture_session_info("s")
    assert (fw["beam_size"], fw["best_of"]) == (
        ws.WHISPER_BEAM_SIZE,
        ws.WHISPER_BEST_OF,
    )
    assert fw["vad_parameters"] == {"min_silence_duration_ms": 150, "threshold": 0.8}
    assert "temperature" not in fw
    sink.close()


# ── Parallel transcription with in-order commit (discord-transcript-bot-hin) ──
# Transcriptions run concurrently on the executor, but results must be
# WRITTEN in the order their segments were submitted: a chunk that finishes
# early waits behind earlier, still-running chunks so the transcript never
# posts out of chronological order.


def _spk(uid):
    return Speaker(user=uid, player=f"p{uid}", character=f"c{uid}", data=b"\x00")


def test_results_commit_in_submission_order(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    written = []
    monkeypatch.setattr(
        sink,
        "write_transcription_log",
        lambda spk, text: written.append((spk.user, text)),
    )
    s0, s1, s2 = _spk(0), _spk(1), _spk(2)

    # seq 2 finishes FIRST — it must not post while 0 and 1 are outstanding.
    sink._on_transcribed(2, s2, _done_future("two"))
    assert written == [], "a later segment must wait for earlier ones"

    # seq 0 arrives — commits, but seq 1 still blocks seq 2.
    sink._on_transcribed(0, s0, _done_future("zero"))
    assert written == [(0, "zero")]

    # seq 1 arrives — now 1 then the buffered 2 flush in order.
    sink._on_transcribed(1, s1, _done_future("one"))
    assert written == [(0, "zero"), (1, "one"), (2, "two")]
    sink.close()


def test_a_dropped_result_still_counts_as_finished(tmp_path, monkeypatch):
    """The stall watchdog reads last_result_at (v8i): a clip dropped as noise
    commits empty text but is still a transcription that finished, while one
    waiting behind an earlier clip has not committed yet."""
    sink = _make_sink(tmp_path, monkeypatch)
    monkeypatch.setattr(sink, "write_transcription_log", lambda spk, text: None)
    sink.last_result_at = 0.0
    sink._on_transcribed(1, _spk(1), _done_future("later"))
    assert sink.last_result_at == 0.0, "held behind seq 0, not committed"
    before = time.time()
    sink._on_transcribed(0, _spk(0), _done_future(""))
    assert sink.last_result_at >= before
    sink.close()


def test_failed_future_still_advances_commit_pointer(tmp_path, monkeypatch):
    """A segment whose transcription raised must commit as empty text and
    advance the pointer, so one bad chunk can't wedge every later result."""
    sink = _make_sink(tmp_path, monkeypatch)
    written = []
    monkeypatch.setattr(
        sink,
        "write_transcription_log",
        lambda spk, text: written.append((spk.user, text)),
    )
    sink._on_transcribed(0, _spk(0), _done_future(exc=RuntimeError("boom")))
    assert written == [(0, "")], "failed future commits empty, doesn't wedge"
    sink._on_transcribed(1, _spk(1), _done_future("one"))
    assert written == [(0, ""), (1, "one")]
    sink.close()


def test_submit_failure_does_not_wedge_commit_pointer(tmp_path, monkeypatch):
    """If executor.submit raises after a seq is allocated, that seq must be
    committed empty so _next_commit doesn't wedge — otherwise every later
    result silently stops posting (total commit loss)."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000
    sink.MAX_SEGMENT_S = 0.0
    written = []
    monkeypatch.setattr(
        sink,
        "write_transcription_log",
        lambda spk, text: written.append((spk.user, text)),
    )

    class _BoomExecutor:
        def submit(self, *a, **k):
            raise RuntimeError("executor is shut down")

    monkeypatch.setattr(sink, "executor", _BoomExecutor())

    t = time.time()
    sink.voice_queue.put_nowait([9, b"aa", t])
    sink.voice_queue.put_nowait([9, b"bb", t])  # chunk_count > 1

    _run_insert_voice(sink, until=lambda: bool(written))
    assert written == [(9, "")], "a failed submit must commit its seq empty"
    assert sink._next_commit == 1, "commit pointer must advance past the failed seq"

    # A later normal result still commits — the pointer was not wedged.
    sink._on_transcribed(1, _spk(1), _done_future("ok"))
    assert written == [(9, ""), (1, "ok")]
    sink.close()


def _run_insert_voice(sink, until, timeout=2.0):
    """Run insert_voice in a thread until `until()` is true (or timeout),
    then stop it and join."""
    sink.running = True
    th = threading.Thread(target=sink.insert_voice, daemon=True)
    th.start()
    deadline = time.time() + timeout
    while not until() and time.time() < deadline:
        time.sleep(0.02)
    sink.running = False
    th.join(timeout=2)
    return th


def test_buffer_force_flushed_past_duration_cap(tmp_path, monkeypatch):
    """A speaker who never pauses (silence gap never fires) must still be
    flushed once the buffer spans MAX_SEGMENT_S, bounding latency."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000  # silence-based flush effectively disabled
    sink.MAX_SEGMENT_S = 0.0  # any buffered speaker is immediately "too long"
    submitted = []
    monkeypatch.setattr(
        sink, "transcribe", lambda spk: submitted.append(spk.user) or ""
    )

    t = time.time()
    sink.voice_queue.put_nowait([5, b"aa", t])
    sink.voice_queue.put_nowait([5, b"bb", t])  # chunk_count > 1

    _run_insert_voice(sink, until=lambda: bool(submitted))
    assert submitted == [5], (
        "buffer must be force-flushed by the duration cap, not only on silence"
    )
    sink.close()


def test_drain_continues_while_a_transcription_is_in_flight(tmp_path, monkeypatch):
    """The snowball fix: the drain loop must NOT block on future.result().
    While one transcription is stuck running, freshly-arriving audio must
    still be drained off voice_queue (bounded depth)."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000
    sink.MAX_SEGMENT_S = 0.0
    started = threading.Event()
    release = threading.Event()

    def slow_transcribe(spk):
        started.set()
        release.wait(5)
        return ""

    monkeypatch.setattr(sink, "transcribe", slow_transcribe)

    t = time.time()
    sink.voice_queue.put_nowait([1, b"aa", t])
    sink.voice_queue.put_nowait([1, b"bb", t])  # submitted, then blocks

    sink.running = True
    th = threading.Thread(target=sink.insert_voice, daemon=True)
    th.start()
    try:
        assert started.wait(2), "first transcription should have started"
        # Pour in more audio while that transcription is blocked.
        for _ in range(50):
            sink.voice_queue.put_nowait([2, b"xx", time.time()])
        deadline = time.time() + 2
        while not sink.voice_queue.empty() and time.time() < deadline:
            time.sleep(0.02)
        assert sink.voice_queue.empty(), (
            "voice_queue must keep draining while a transcription is in flight"
        )
    finally:
        release.set()
        sink.running = False
        th.join(timeout=2)
    sink.close()


# --- reference-audio capture wiring (discord-transcript-bot-h7j) ----------
#
# The capture module itself is covered in tests/test_session_capture.py;
# these cover the SINK's side of it: that it stays off unless asked, and
# that when on, a transcribed segment produces a paired clip + manifest
# line without disturbing the transcription path.


def _capture_sink(tmp_path, monkeypatch):
    """A sink with capture enabled, as CAPTURE_SESSION_AUDIO=1 would."""
    monkeypatch.setattr(ws, "CAPTURE_SESSION_AUDIO", True)
    return _make_sink(tmp_path, monkeypatch)


def test_capture_is_off_by_default(tmp_path, monkeypatch):
    """Normal sessions must not silently start writing GBs of audio."""
    sink = _make_sink(tmp_path, monkeypatch)
    assert sink.capture is None
    sink.close()
    assert not os.path.exists(os.path.join(tmp_path, "captures"))


def test_capture_writes_clip_and_manifest_for_a_transcribed_segment(
    tmp_path, monkeypatch
):
    """End-to-end through the sink: transcribe() saves the exact bytes it
    feeds the backend, and the commit path pairs them with the text."""
    sink = _capture_sink(tmp_path, monkeypatch)
    sink._backend = _fake_backend(
        [
            NormalizedSegment(
                text="I cast fireball",
                no_speech_prob=0.0,
                avg_logprob=-0.1,
                compression_ratio=1.2,
            )
        ]
    )
    speaker = _spk(7)
    speaker.seq = 3
    speaker.data = [b"\x00\x00" * 48000]  # ~0.5s of 48k stereo

    text = sink.transcribe(speaker)
    sink.write_transcription_log(speaker, text)
    sink.close()

    session_dir = os.path.join(
        tmp_path, "captures", os.listdir(os.path.join(tmp_path, "captures"))[0]
    )
    clips = [f for f in os.listdir(session_dir) if f.endswith(".wav")]
    assert clips == ["0003_p7.wav"], "clip named by submission order + player"

    manifest = os.path.join(session_dir, "manifest.draft.jsonl")
    entry = json.loads(open(manifest).read().splitlines()[0])
    assert entry["audio"] == "0003_p7.wav"
    assert entry["reference"] == "I cast fireball"
    assert entry["user_id"] == 7


def test_capture_failure_does_not_break_transcription(tmp_path, monkeypatch):
    """The live-session guarantee: if capture blows up mid-game, the
    transcription still comes back."""
    sink = _capture_sink(tmp_path, monkeypatch)
    sink._backend = _fake_backend(
        [
            NormalizedSegment(
                text="still transcribing",
                no_speech_prob=0.0,
                avg_logprob=-0.1,
                compression_ratio=1.2,
            )
        ]
    )
    monkeypatch.setattr(
        sink.capture, "save_clip", MagicMock(side_effect=OSError("disk gone"))
    )
    speaker = _spk(1)
    speaker.data = [b"\x00\x00" * 48000]

    with pytest.raises(OSError):
        sink.capture.save_clip(b"", 0, speaker)  # confirm the mock really raises

    # ...and yet the sink's own path swallows it and still returns text.
    assert sink.transcribe(speaker) == "still transcribing"
    sink.close()


def test_insert_voice_sleeps_even_when_the_loop_body_raises(tmp_path, monkeypatch):
    """discord-transcript-bot-309 hardening: the idle sleep lives in `finally`,
    so an exception raised every pass cannot hot-loop a core while flooding the
    log. Without it this loop would spin as fast as the CPU allows."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.IDLE_SLEEP_S = 0.02
    calls = []

    class _Boom:
        def empty(self):
            calls.append(1)
            raise RuntimeError("queue exploded")

    monkeypatch.setattr(sink, "voice_queue", _Boom())

    sink.running = True
    th = threading.Thread(target=sink.insert_voice, daemon=True)
    th.start()
    time.sleep(0.3)
    sink.running = False
    th.join(timeout=2)

    # ~0.3s at 0.02s/iteration is ~15 passes. Without the finally-sleep this
    # would be many thousands. Generous bound — asserting "not spinning".
    assert 0 < len(calls) < 200, f"loop ran {len(calls)} times — it is spinning"
    sink.close()


def test_capture_logs_that_it_is_armed_at_construction(tmp_path, monkeypatch, caplog):
    """discord-transcript-bot-tr2: the capture dir is created lazily on the
    first clip, so without this the operator has no confirmation capture is on
    until someone speaks — and a session recorded with it silently OFF is only
    discovered afterwards, when the reference data isn't there."""
    import logging

    monkeypatch.setattr(ws, "CAPTURE_SESSION_AUDIO", True)
    with caplog.at_level(logging.INFO, logger=ws.__name__):
        sink = _make_sink(tmp_path, monkeypatch)
    assert any("capture ENABLED" in r.message for r in caplog.records), (
        "enabling capture must announce itself at startup"
    )
    sink.close()


def test_no_capture_announcement_when_disabled(tmp_path, monkeypatch, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=ws.__name__):
        sink = _make_sink(tmp_path, monkeypatch)
    assert not any("capture ENABLED" in r.message for r in caplog.records)
    sink.close()


# ── Teardown must not lose the trailing utterance (discord-transcript-bot-abh)
# Two ways /stop used to drop the last thing said: a speaker still buffered
# (never reached SILENCE_GAP_S) was never submitted when the loop exited, and
# a detached future still running when close() finalized the .txt had its
# text refused by _get_session_fh.


def test_loop_exit_flushes_buffered_speakers(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000  # nobody ever counts as silent
    sink.MAX_SEGMENT_S = 1000  # ...or as too long
    submitted = []
    monkeypatch.setattr(
        sink, "transcribe", lambda spk: submitted.append(spk.user) or ""
    )

    t = time.time()
    sink.voice_queue.put_nowait([7, b"aa", t])
    sink.voice_queue.put_nowait([7, b"bb", t])  # chunk_count > 1

    # Run one pass so the speaker is buffered, then stop.
    _run_insert_voice(sink, until=lambda: bool(sink.speakers))
    deadline = time.time() + 2
    while not submitted and time.time() < deadline:
        time.sleep(0.02)
    assert submitted == [7], "a speaker mid-sentence at /stop must still be transcribed"
    assert sink.speakers == [], "flushed speakers leave the active list"
    sink.close()


def test_loop_exit_flushes_audio_still_in_the_queue(tmp_path, monkeypatch):
    """Pycord drains its decoders into write() during stop_recording(), so
    audio can land in voice_queue after the loop's last drain pass."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000
    sink.MAX_SEGMENT_S = 1000
    submitted = []
    monkeypatch.setattr(
        sink, "transcribe", lambda spk: submitted.append(spk.user) or ""
    )
    sink.running = False  # loop body never runs; only the exit flush does
    t = time.time()
    sink.voice_queue.put_nowait([4, b"aa", t])
    sink.voice_queue.put_nowait([4, b"bb", t])
    sink.insert_voice()
    deadline = time.time() + 2
    while not submitted and time.time() < deadline:
        time.sleep(0.02)
    assert submitted == [4]
    sink.close()


def test_stop_voice_thread_waits_for_inflight_transcription(tmp_path, monkeypatch):
    """A future submitted before /stop must have its text in the .txt: the
    teardown waits for it (bounded) before close() finalizes the file."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000
    sink.MAX_SEGMENT_S = 0.0
    release = threading.Event()

    def slow_transcribe(spk):
        release.wait(5)
        return "the last words"

    monkeypatch.setattr(sink, "transcribe", slow_transcribe)
    t = time.time()
    sink.voice_queue.put_nowait([1, b"aa", t])
    sink.voice_queue.put_nowait([1, b"bb", t])

    sink.running = True
    th = threading.Thread(target=sink.insert_voice, daemon=True)
    th.start()
    deadline = time.time() + 2
    while not sink._inflight and time.time() < deadline:
        time.sleep(0.02)
    assert sink._inflight, "the transcription should be in flight"
    sink.voice_thread = th

    # Release the transcription shortly after teardown starts, from another
    # thread, so stop_voice_thread is genuinely blocked waiting on it.
    threading.Timer(0.2, release.set).start()
    sink.stop_voice_thread()
    assert not sink._inflight, "teardown returns only once the future is done"
    sink.close()
    with open(sink.session_file, encoding="utf-8") as fh:
        assert "the last words" in fh.read()


def test_stop_voice_thread_bounded_when_transcription_wedged(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.DRAIN_TIMEOUT_S = 0.1
    never = threading.Event()
    sink.executor.submit(never.wait, 5)
    with sink._inflight_cv:
        sink._inflight += 1  # as _submit_speaker would; never released
    t0 = time.time()
    sink.stop_voice_thread()  # must return promptly, not hang
    assert time.time() - t0 < 2
    never.set()
    sink.close()


def test_close_shuts_down_executor(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.close()
    with pytest.raises(RuntimeError):
        sink.executor.submit(lambda: None)


def test_stop_voice_thread_waits_for_the_commit_not_just_the_future(
    tmp_path, monkeypatch
):
    """roborev #6410: CPython wakes concurrent.futures.wait() BEFORE the
    done-callbacks run, so waiting on the future alone can return while
    _on_transcribed is still writing — and close() then refuses the write.
    Teardown must wait for the callback to finish."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000
    sink.MAX_SEGMENT_S = 0.0
    monkeypatch.setattr(sink, "transcribe", lambda spk: "committed late")
    real_write = sink.write_transcription_log
    written = []

    def slow_write(spk, text):
        time.sleep(0.3)  # the callback is still running after the future finished
        real_write(spk, text)
        written.append(text)

    monkeypatch.setattr(sink, "write_transcription_log", slow_write)
    t = time.time()
    sink.voice_queue.put_nowait([1, b"aa", t])
    sink.voice_queue.put_nowait([1, b"bb", t])
    sink.running = True
    th = threading.Thread(target=sink.insert_voice, daemon=True)
    th.start()
    deadline = time.time() + 2
    while not sink._inflight and time.time() < deadline:
        time.sleep(0.01)
    sink.voice_thread = th
    sink.stop_voice_thread()
    assert written == ["committed late"], "teardown returned before the commit"
    sink.close()
    with open(sink.session_file, encoding="utf-8") as fh:
        assert "committed late" in fh.read()


def test_failed_submit_releases_the_inflight_count(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 1000
    sink.MAX_SEGMENT_S = 0.0
    monkeypatch.setattr(sink, "write_transcription_log", lambda spk, text: None)

    class _BoomExecutor:
        def submit(self, *a, **k):
            raise RuntimeError("executor is shut down")

    monkeypatch.setattr(sink, "executor", _BoomExecutor())
    t = time.time()
    sink.voice_queue.put_nowait([9, b"aa", t])
    sink.voice_queue.put_nowait([9, b"bb", t])
    _run_insert_voice(sink, until=lambda: sink._submit_seq > 0)
    assert sink._inflight == 0
    sink.DRAIN_TIMEOUT_S = 0.2
    t0 = time.time()
    sink._wait_for_inflight()  # must not wait on a count that was never released
    assert time.time() - t0 < 0.15
    sink.close()


def test_voice_thread_failure_goes_to_its_own_handler_not_the_global_hook(
    tmp_path, monkeypatch
):
    """discord-transcript-bot-7g8: start_voice_thread used to replace the
    process-wide threading.excepthook (last sink wins, never restored)."""
    import threading

    sink = _make_sink(tmp_path, monkeypatch)
    sink.vc = SimpleNamespace(channel=SimpleNamespace(guild=SimpleNamespace(id=1)))
    boom = RuntimeError("voice loop exploded")
    monkeypatch.setattr(sink, "insert_voice", MagicMock(side_effect=boom))
    before = threading.excepthook
    seen = []

    sink.start_voice_thread(on_exception=seen.append)
    sink.voice_thread.join(timeout=5)

    assert threading.excepthook is before
    assert seen == [boom]
    sink.close()


def test_voice_thread_survives_a_failing_handler(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.vc = SimpleNamespace(channel=SimpleNamespace(guild=SimpleNamespace(id=1)))
    monkeypatch.setattr(sink, "insert_voice", MagicMock(side_effect=ValueError("x")))
    sink.start_voice_thread(on_exception=MagicMock(side_effect=OSError("handler")))
    sink.voice_thread.join(timeout=5)
    assert not sink.voice_thread.is_alive()
    sink.close()


@pytest.mark.parametrize(
    "raw, expected", [("1", 1), ("4", 4), ("0", 2), ("-3", 2), ("lots", 2), ("", 2)]
)
def test_transcribe_workers_parses_and_falls_back(raw, expected):
    from src.sinks.whisper_sink import transcribe_workers

    assert transcribe_workers(raw) == expected


def test_sink_uses_the_configured_worker_count(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_WORKERS", "3")
    sink = _make_sink(tmp_path, monkeypatch)
    assert sink.executor._max_workers == 3
    sink.close()


# ── WAV framing and the Speaker buffer ───────────────────────────────────


def test_pcm_to_wav_round_trips_discord_pcm():
    import wave

    pcm = b"\x01\x02" * 48000  # 0.5 s of 48 kHz 16-bit stereo
    buf = ws.pcm_to_wav(pcm)
    assert buf.tell() == 0, "rewound for the next reader"
    with wave.open(buf, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (2, 2, 48000)
        assert w.readframes(w.getnframes()) == pcm
    assert ws.wav_seconds(buf) == pytest.approx(0.5)
    assert buf.tell() == 0


def test_transcribe_audio_skips_clips_shorter_than_min(tmp_path, monkeypatch):
    sink = _make_sink(tmp_path, monkeypatch)
    sink._backend = _fake_backend([SimpleNamespace(text="never called")])
    tiny = ws.pcm_to_wav(b"\x00\x00" * 100)  # ~1 ms
    assert sink.transcribe_audio(tiny) == ""
    sink.close()


def test_speaker_accumulates_chunks_and_span():
    spk = Speaker(user=1, player="p", character="c", data=b"aa", time=10.0)
    assert spk.chunk_count == 1 and spk.span_s == 0.0 and spk.data == [b"aa"]
    spk.add_chunk(b"bb", 12.5)
    assert spk.chunk_count == 2 and spk.span_s == 2.5 and spk.data == [b"aa", b"bb"]
    assert spk.first_word == 10.0 and spk.last_word == 12.5


# ── results held behind a hung decode (discord-transcript-bot-6d0) ──


def test_results_held_behind_a_hung_decode_are_written_at_the_drain_timeout(
    tmp_path, monkeypatch
):
    """Clip 0 never returns; clips 1 and 2 finish and wait behind it. At
    the drain timeout they must be written, not dropped with the .txt."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.DRAIN_TIMEOUT_S = 0.1
    written = []
    monkeypatch.setattr(
        sink,
        "write_transcription_log",
        lambda spk, text: written.append((spk.user, text)),
    )
    with sink._inflight_cv:
        sink._inflight += 3  # as _submit_speaker would for seqs 0, 1, 2
    sink._on_transcribed(1, _spk(1), _done_future("one"))
    sink._on_transcribed(2, _spk(2), _done_future("two"))
    assert written == [], "held behind seq 0"
    sink._wait_for_inflight()
    assert written == [(1, "one"), (2, "two")]
    # the hung decode finishes later: written as it comes, not held forever
    sink._on_transcribed(0, _spk(0), _done_future("zero"))
    assert written == [(1, "one"), (2, "two"), (0, "zero")]
    # and later work still commits in order
    sink._on_transcribed(3, _spk(3), _done_future("three"))
    assert written[-1] == (3, "three")
    sink.close()


# ── a lone chunk is dropped, not kept (discord-transcript-bot-kt4) ──


def test_a_lone_chunk_does_not_glue_onto_the_next_utterance(tmp_path, monkeypatch):
    """One packet, then a pause, then real speech: the speech must be one
    segment stamped with its own time, not the packet's."""
    sink = _make_sink(tmp_path, monkeypatch)
    sink.SILENCE_GAP_S = 0.2
    submitted = []
    monkeypatch.setattr(
        sink,
        "transcribe",
        lambda spk: submitted.append((spk.user, spk.first_word, spk.chunk_count)) or "",
    )
    old = time.time() - 600
    sink.voice_queue.put_nowait([1, b"aa", old])  # a lone click, long ago
    sink.running = True
    th = threading.Thread(target=sink.insert_voice, daemon=True)
    th.start()
    deadline = time.time() + 2
    while sink.speakers and time.time() < deadline:
        time.sleep(0.02)
    assert sink.speakers == [], "a paused lone chunk must leave the buffer"
    start = time.time()
    for _ in range(10):
        sink.voice_queue.put_nowait([1, b"bb", time.time()])
    deadline = time.time() + 3
    while not submitted and time.time() < deadline:
        time.sleep(0.02)
    sink.running = False
    th.join(timeout=2)
    assert len(submitted) == 1
    user, first_word, chunks = submitted[0]
    assert user == 1 and chunks == 10
    assert first_word >= start - 0.01
    sink.close()


def test_max_speakers_is_a_cap_and_a_dropped_speaker_is_logged_once(
    tmp_path, monkeypatch, caplog
):
    sink = _make_sink(tmp_path, monkeypatch)
    sink.max_speakers = 2
    t = time.time()
    for uid in (1, 2, 3, 3):
        sink.voice_queue.put_nowait([uid, b"aa", t])
    with caplog.at_level("WARNING", logger=ws.logger.name):
        sink._drain_voice_queue()
    assert [s.user for s in sink.speakers] == [1, 2]
    drops = [
        r for r in caplog.records if "Dropping audio from user 3" in r.getMessage()
    ]
    assert len(drops) == 1
    sink.close()


# ── pending work for the stall watchdog (discord-transcript-bot-aw7) ──


def test_pending_work_reports_a_decode_that_never_returns(tmp_path, monkeypatch):
    """A hung decode keeps the voice queue empty; the sink must still say
    that work is waiting and since when."""
    sink = _make_sink(tmp_path, monkeypatch)
    assert sink.pending_work() == (0, None)
    release = threading.Event()
    monkeypatch.setattr(sink, "transcribe", lambda speaker: release.wait(5) and "")
    sink.last_result_at = time.time() - 600  # a quiet spell before it
    before = time.time()
    spk = _spk(1)
    spk.chunk_count = 5
    sink.speakers.append(spk)
    sink._submit_speaker(spk)
    count, since = sink.pending_work()
    assert count == 1
    assert since >= before  # from when it went busy, not the old result
    assert sink.voice_queue.qsize() == 0
    release.set()
    deadline = time.time() + 5
    while sink.pending_work()[0] and time.time() < deadline:
        time.sleep(0.01)
    assert sink.pending_work() == (0, None)
    sink.close()


def test_the_first_returned_decode_is_noted_for_the_process(tmp_path, monkeypatch):
    """The stall warning needs to know whether the engine has answered in
    this run: until then a long first decode is a cold model downloading
    its weights, not a wedged sink (roborev #9098). A clip too short to
    decode never reaches the engine, so it does not count (roborev #9181);
    a failed engine call does, the model answered."""
    sink = _make_sink(tmp_path, monkeypatch)
    monkeypatch.setattr(ws, "_FIRST_DECODE", threading.Event())
    calls = []
    sink._backend = SimpleNamespace(transcribe=lambda *a, **k: calls.append(1))
    assert sink.transcribe_audio(_wav_bytesio(0.05)) == ""
    assert calls == [] and not ws.decode_returned()
    # its empty result still comes back through the done-callback
    monkeypatch.setattr(sink, "write_transcription_log", lambda spk, text: None)
    sink._on_transcribed(0, _spk(0), _done_future(""))
    assert not ws.decode_returned()

    def boom(*a, **k):
        raise RuntimeError("engine failed")

    sink._backend = SimpleNamespace(transcribe=boom)
    assert sink.transcribe_audio(_wav_bytesio(0.5)) == ""
    assert ws.decode_returned()
    sink.close()
