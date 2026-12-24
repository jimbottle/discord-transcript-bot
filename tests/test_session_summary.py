"""Session ids and Discord session summaries (discord-transcript-bot-qef)."""

import re

import pytest

from src import recaps, session_summary, sessions
from src.llm.common import AskFailed, AskResult
from tests import test_library_sessions as _base
from tests.test_library_sessions import _earlier_fixture, _rec

lib = _base.lib  # the same library fixture, under its usual name

ANSWER = (
    "TOPICS: Fixie, Militech\n\nSUMMARY:\nThe deal went bad, choom. They ran.\n\n"
    "RECAP:\nAt 7:01 PM the deal went bad.\nThen they ran."
)


def _fake_ask(seen=None, answer=ANSWER):
    def ask(transcript, question, *, header="", **context):
        if seen is not None:
            seen.append(transcript)
        return AskResult(answer=answer, model="test-model")

    return ask


def _night_13(t):
    return [t / "2026-10-13_19-00-00.txt", t / "2026-10-13_21-00-00.txt"]


# ── session ids ───────────────────────────────────────────────────────


def test_a_session_id_is_random_typeable_and_shared_by_the_session(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    assert sessions.read_meta(first).session_id is None  # tagged before ids
    sid = sessions.ensure_session_id(late)
    assert re.fullmatch(r"[A-HJKMNP-Z2-9]{4}-[A-HJKMNP-Z2-9]{4}", sid)
    assert sessions.read_meta(first).session_id == sid
    assert sessions.read_meta(late).session_id == sid
    assert sessions.ensure_session_id(first) == sid  # stable
    # another night gets its own
    other = sessions.ensure_session_id(tmp_path / "2026-10-06_19-00-00.txt")
    assert other != sid
    assert len({sessions.new_session_id() for _ in range(200)}) == 200


def test_ensure_session_id_is_none_for_an_untagged_recording(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    assert sessions.ensure_session_id(tmp_path / "2026-10-01_19-00-00.txt") is None
    assert sessions.ensure_session_id(tmp_path / "missing.txt") is None


def test_a_restarted_recording_joins_the_sessions_id_before_anyone_speaks(
    lib, tmp_path
):
    """/scribe tags the recording before its .txt exists."""
    _earlier_fixture(lib, tmp_path)
    sid = sessions.ensure_session_id(_night_13(tmp_path)[0])
    restart = tmp_path / "2026-10-13_22-30-00.txt"  # not created yet
    meta = sessions.build_meta(
        lib, guild_id=111, started_at=sessions.started_at_from_name(restart)
    )
    sessions.write_meta(restart, meta)
    assert sessions.ensure_session_id(restart) == sid


def test_find_by_session_id_ignores_case_dashes_and_spaces(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    sid = sessions.ensure_session_id(first)
    for typed in (sid, sid.lower(), sid.replace("-", ""), f"  {sid[:4]} {sid[5:]} "):
        assert sessions.find_by_session_id(tmp_path, typed) == late  # newest
    for wrong in ("", None, "AAAA-AAAA", sid[:-1], sid + "X", "2026-10-13"):
        assert sessions.find_by_session_id(tmp_path, wrong) is None


def test_find_by_session_id_handles_non_ascii_input(lib, tmp_path):
    """Non-ASCII made hmac.compare_digest raise TypeError, which /summary and
    /scribe reported as a generic error (discord-transcript-bot-yj6)."""
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    sid = sessions.ensure_session_id(first)
    full_width = "".join(chr(ord(c) + 0xFEE0) if c != "-" else c for c in sid)
    assert sessions.find_by_session_id(tmp_path, full_width) == late
    for wrong in (
        "ÄBCD-EFGH",
        "Ä" + sid,
        sid[:4] + "é" + sid[5:-1],
        "ＡＡＡＡ-ＡＡＡＡ",
    ):
        assert sessions.find_by_session_id(tmp_path, wrong) is None


def test_retagging_one_recording_away_does_not_carry_the_id_along(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    sid = sessions.ensure_session_id(first)
    sessions.retag(late, lib, campaign="", whole_session=False)
    moved = sessions.read_meta(late)
    assert moved.key != sessions.read_meta(first).key
    assert moved.session_id and moved.session_id != sid
    assert sessions.read_meta(first).session_id == sid
    # retagging the whole session keeps its id
    sessions.retag(first, lib, campaign="return-to-night-city")
    assert sessions.read_meta(first).session_id == sid


def test_the_id_survives_the_tag_round_trip_and_reaches_describe(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    sid = sessions.ensure_session_id(first)
    assert sessions.describe(lib, sessions.read_meta(first))["session_id"] == sid


# ── summaries ─────────────────────────────────────────────────────────


def test_find_needs_the_right_id_and_the_right_server(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    sid = sessions.ensure_session_id(first)
    assert session_summary.find(tmp_path, sid, guild_id=111) == late
    for args in ((tmp_path, "AAAA-AAAA", 111), (tmp_path, sid, 222)):
        with pytest.raises(session_summary.SummaryError) as e:
            session_summary.find(*args)
        # another server's session reads exactly like an unknown id
        assert e.value.user_message == session_summary.NOT_FOUND
    assert sid not in session_summary.NOT_FOUND


def test_summarise_writes_the_recap_once_then_reuses_it(lib, tmp_path):
    now = _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    seen = []
    s = session_summary.summarise(late, lib, ask=_fake_ask(seen))
    assert s.generated and s.files == [first, late]
    assert "the deal went bad" in seen[0] and "we ran" in seen[0]
    # saved where /ask looks for it
    assert recaps.load([first, late]) == s.recap
    assert "recap-2026-10-13" in [n.id for n in sessions.earlier_session_notes(now)]
    again = session_summary.summarise(first, lib, ask=_fake_ask(seen))
    assert not again.generated and again.recap == s.recap and len(seen) == 1
    fresh = session_summary.summarise(first, lib, refresh=True, ask=_fake_ask(seen))
    assert fresh.generated and len(seen) == 2


def test_a_session_still_being_recorded_is_refused(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(
            first, lib, recording=[None, f"transcripts/{late.name}"], ask=_fake_ask()
        )
    assert e.value.user_message == session_summary.STILL_RECORDING
    # some other recording being live does not block it
    session_summary.summarise(
        first, lib, recording=["transcripts/2026-11-10_20-04-24.txt"], ask=_fake_ask()
    )


def test_a_restarted_recording_no_one_has_spoken_in_yet_is_refused(lib, tmp_path):
    """After /stop then /scribe the new recording is tagged but has no .txt
    until someone speaks; the session is still being recorded
    (discord-transcript-bot-zpz)."""
    _earlier_fixture(lib, tmp_path)
    first, _ = _night_13(tmp_path)
    restart = tmp_path / "2026-10-13_22-30-00.txt"  # tagged, no .txt yet
    sessions.write_meta(
        restart,
        sessions.build_meta(
            lib, guild_id=111, started_at=sessions.started_at_from_name(restart)
        ),
    )
    seen = []
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(
            first, lib, recording=[f"transcripts/{restart.name}"], ask=_fake_ask(seen)
        )
    assert e.value.user_message == session_summary.STILL_RECORDING
    assert seen == []
    # a tagged recording on another night does not block it
    later = tmp_path / "2026-11-10_20-00-00.txt"
    sessions.write_meta(
        later,
        sessions.build_meta(
            lib, guild_id=111, started_at=sessions.started_at_from_name(later)
        ),
    )
    session_summary.summarise(
        first, lib, recording=[f"transcripts/{later.name}"], ask=_fake_ask()
    )


def test_silent_and_untagged_sessions_have_no_summary(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    silent = tmp_path / "2026-10-27_19-00-00.txt"  # tagged, nobody spoke
    sessions.write_meta(
        silent,
        sessions.build_meta(
            lib, guild_id=111, started_at=sessions.started_at_from_name(silent)
        ),
    )
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(silent, lib, ask=_fake_ask())
    assert e.value.user_message == session_summary.NOTHING_SAID
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(tmp_path / "2026-10-01_19-00-00.txt", lib)
    assert e.value.user_message == session_summary.NOTHING_RECORDED


def test_an_empty_answer_is_not_reported_as_a_silent_session(lib, tmp_path):
    """3u4: an empty model answer was reported as 'Nothing was transcribed'."""
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(first, lib, ask=_fake_ask(answer=""))
    assert e.value.user_message == session_summary.EMPTY_ANSWER


def test_a_failed_save_is_not_reported_as_a_silent_session(lib, tmp_path, monkeypatch):
    """3u4: an error writing the recap file was reported as 'Nothing was
    transcribed'. It now reaches main.py's catch-all, which logs it."""
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]

    def gone(*args, **kwargs):
        raise FileNotFoundError("transcripts folder removed")

    with monkeypatch.context() as m:
        m.setattr(recaps, "save", gone)
        with pytest.raises(FileNotFoundError):
            session_summary.summarise(first, lib, ask=_fake_ask())
    # and the session is not left locked as 'already being written'
    assert session_summary.summarise(first, lib, ask=_fake_ask()).generated


def test_a_failed_model_call_leaves_no_lock_behind(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]

    def down(transcript, question, *, header="", **context):
        raise AskFailed("The model server is down.")

    with pytest.raises(AskFailed):
        session_summary.summarise(first, lib, ask=down)
    assert session_summary.summarise(first, lib, ask=_fake_ask()).generated


def test_a_second_request_for_the_same_session_does_not_pay_twice(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    inner = {}

    def slow(transcript, question, *, header="", **context):
        with pytest.raises(session_summary.SummaryError) as e:
            session_summary.summarise(first, lib, ask=_fake_ask())
        inner["msg"] = e.value.user_message
        return AskResult(answer=ANSWER, model="m")

    session_summary.summarise(first, lib, ask=slow)
    assert inner["msg"] == session_summary.ALREADY_RUNNING


def test_the_post_is_one_message_with_the_short_summary(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    sid = sessions.ensure_session_id(first)
    s = session_summary.summarise(first, lib, ask=_fake_ask())
    parts = session_summary.messages(lib, s)
    assert parts == [
        "**Session summary: Return to Night City, Tuesday, October 13, 2026**\n\n"
        "The deal went bad, choom. They ran."
    ]
    assert "7:01 PM" not in parts[0]  # the reference recap is not posted
    assert sid not in parts[0] and sid.replace("-", "") not in parts[0]


# ── /summary with no id: this server's most recent session (cpc) ──────


def test_latest_notice_names_the_session_and_how_to_pick_another(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    late = _night_13(tmp_path)[1]
    sid = sessions.ensure_session_id(late)
    notice = session_summary.latest_notice(lib, late)
    assert "No session id given" in notice and "most recent session" in notice
    assert "**Return to Night City, Tuesday, October 13, 2026**" in notice
    assert "`/summary` with its id from the dashboard" in notice
    assert sid not in notice and sid.replace("-", "") not in notice


def test_latest_notice_without_a_campaign_names_the_day(lib, tmp_path):
    txt = tmp_path / "2026-10-20_19-00-00.txt"
    txt.write_text("[19:01:00] A (B) [1]: hi\n", encoding="utf-8")
    sessions.write_meta(
        txt, sessions.SessionMeta(session_day="2026-10-20", guild_id=555)
    )
    assert "**Tuesday, October 20, 2026**" in session_summary.latest_notice(lib, txt)
    # an untagged file still gets a plain notice, never a crash
    bare = tmp_path / "2026-10-21_19-00-00.txt"
    bare.write_text("x\n", encoding="utf-8")
    assert "the newest recording" in session_summary.latest_notice(lib, bare)


def _summary_command_ast():
    import ast

    tree = ast.parse(_main_source())
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "summary":
            return node
    raise AssertionError("no summary command in main.py")


def test_summary_says_an_empty_id_means_the_most_recent_session():
    """Discord shows these texts while the command is typed, so the
    default is clear before it runs. Discord caps both at 100 characters."""
    import ast

    fn = _summary_command_ast()
    (deco,) = [d for d in fn.decorator_list if isinstance(d, ast.Call)]
    kw = {k.arg: k.value for k in deco.keywords}
    command_text = ast.literal_eval(kw["description"])
    option = next(a for a in fn.args.args if a.arg == "session_id").annotation
    okw = {k.arg: k.value for k in option.keywords}
    option_text = ast.literal_eval(okw["description"])
    assert ast.literal_eval(okw["required"]) is False
    assert ast.literal_eval(okw["default"]) is None
    for text in (command_text, option_text):
        assert "most recent" in text and len(text) <= 100, text


def test_summary_without_an_id_takes_the_servers_most_recent_session():
    src = _main_source()
    cmd = src[src.index('name="summary"') : src.index('name="disconnect"')]
    with_id = cmd[cmd.index("if session_id and session_id.strip():") :]
    with_id = with_id[: with_id.index("else:")]
    assert "session_summary.find" in with_id  # an id is still checked, fail closed
    no_id = cmd[cmd.index("# No id:") :]
    no_id = no_id[: no_id.index("await _deliver_summary(")]
    # the same session /ask, /recap and /transcript use
    # (on the caller's table when several share the server, 5p3)
    assert "bot.session_file_for_export(ctx.guild_id, _caller_channel_id(ctx))" in no_id
    assert "session_summary.NO_SESSION_YET" in no_id
    assert "session_summary.latest_notice(" in no_id
    # the notice leads the first reply, before the summary is written
    first_reply = no_id[no_id.index("await ctx.followup.send(\n            notice") :]
    assert "ephemeral=True" in first_reply


def test_a_summary_that_runs_long_is_still_one_message(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    long = "SUMMARY:\n" + " ".join(f"Sentence number {i} happened." for i in range(200))
    s = session_summary.summarise(
        first, lib, ask=_fake_ask(answer=long + "\n\nRECAP:\nfacts")
    )
    parts = session_summary.messages(lib, s)
    assert len(parts) == 1 and 1500 < len(parts[0]) <= 2000
    assert parts[0].endswith("happened.")  # cut at a sentence, not mid-word
    assert session_summary.fit("word " * 1000, 100).endswith("…")
    assert len(session_summary.fit("word " * 1000, 100)) <= 100
    assert session_summary.fit("short", 100) == "short"


# ── rewards: XP/IP, money, items (discord-transcript-bot-9zp) ─────────

REWARDS = "Reiko: 500 eb and a Militech pistol; everyone: 180 IP"


def test_split_rewards_takes_only_a_closing_rewards_line():
    story = "They hit the convoy.\n\nThey got away."
    assert session_summary.split_rewards(f"{story}\n\nRewards: {REWARDS}") == (
        story,
        REWARDS,
    )
    assert session_summary.split_rewards(f"{story}\n**Rewards:** {REWARDS}\n") == (
        story,
        REWARDS,
    )
    # no line, or a sentence that merely mentions rewards: nothing split off
    assert session_summary.split_rewards(story) == (story, "")
    mid = f"Rewards: {REWARDS}\n\nThen they ran."
    assert session_summary.split_rewards(mid) == (mid, "")
    assert session_summary.split_rewards("Rewards were scarce.") == (
        "Rewards were scarce.",
        "",
    )
    # only the one line the prompt asks for: a heading with a list under it
    # stays in the story
    block = f"{story}\n\n**Rewards:**\n\n- Reiko: 500 eb\n- everyone: 180 IP"
    assert session_summary.split_rewards(block) == (block, "")


def test_the_rewards_line_is_posted_in_bold_after_the_story(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    answer = f"SUMMARY:\nThe deal went bad.\n\nRewards: {REWARDS}\n\nRECAP:\nfacts"
    s = session_summary.summarise(first, lib, ask=_fake_ask(answer=answer))
    (post,) = session_summary.messages(lib, s)
    assert post.endswith(f"The deal went bad.\n\n**Rewards:** {REWARDS}")


def test_a_long_summary_is_trimmed_in_the_story_never_the_rewards(lib, tmp_path):
    """The rewards are what the players need to remember, so a model that
    overruns loses story sentences, not the line at the end."""
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    long = " ".join(f"Sentence number {i} happened." for i in range(200))
    answer = f"SUMMARY:\n{long}\n\nRewards: {REWARDS}\n\nRECAP:\nfacts"
    s = session_summary.summarise(first, lib, ask=_fake_ask(answer=answer))
    (post,) = session_summary.messages(lib, s)
    assert len(post) <= 2000
    assert post.endswith(f"happened.\n\n**Rewards:** {REWARDS}")


def test_a_rule_before_the_recap_does_not_hide_the_rewards(lib, tmp_path):
    """A '---' between SUMMARY and RECAP ended the summary, so the Rewards
    line was not found and was trimmed with the story
    (discord-transcript-bot-buh)."""
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    long = " ".join(f"Sentence number {i} happened." for i in range(200))
    answer = f"SUMMARY:\n{long}\n\nRewards: {REWARDS}\n\n---\n\nRECAP:\nfacts"
    s = session_summary.summarise(first, lib, ask=_fake_ask(answer=answer))
    (post,) = session_summary.messages(lib, s)
    assert len(post) <= 2000
    assert post.endswith(f"happened.\n\n**Rewards:** {REWARDS}")


def test_a_recap_cached_with_a_rule_still_posts_its_rewards(lib, tmp_path):
    """A recap saved before the rule fix keeps '---' at the end of its
    summary; posted from the cache (no model call), the Rewards line must
    still be found and the post must not end in the rule (roborev #9037)."""
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    cached = recaps.Recap(
        text="plain facts",
        topics="a",
        summary=f"The deal went bad.\n\nRewards: {REWARDS}\n\n---",
        model="m",
    )
    recaps.save([first, late], cached)
    s = session_summary.summarise(first, lib, ask=_fake_ask(answer="unused"))
    assert not s.generated
    (post,) = session_summary.messages(lib, s)
    assert post.endswith(f"The deal went bad.\n\n**Rewards:** {REWARDS}")


def test_an_old_recap_without_a_summary_is_written_again(lib, tmp_path):
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    old = recaps.Recap(text="plain facts", topics="a", model="m")
    recaps.save([first, late], old)
    seen = []
    s = session_summary.summarise(first, lib, ask=_fake_ask(seen))
    assert s.generated and len(seen) == 1 and s.recap.summary
    # and a model that leaves the summary out is reported, not posted empty
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(
            first, lib, refresh=True, ask=_fake_ask(answer="TOPICS: a\n\njust facts")
        )
    assert e.value.user_message == session_summary.NO_SUMMARY


# ── the Discord commands (no slash-command harness: source checks) ────


def _main_source():
    import main

    with open(main.__file__, encoding="utf-8") as f:
        return f.read()


def test_summary_command_hides_the_id_and_works_off_the_event_loop():
    src = _main_source()
    body = src[src.index('name="summary"') : src.index('name="disconnect"')]
    assert "ctx.defer(ephemeral=True)" in body
    assert "asyncio.to_thread" in body and "session_summary.find" in body
    assert "InteractionContextType.guild}" in body  # no DMs: needs a server
    deliver = src[src.index("async def _deliver_summary") : src.index('name="summary"')]
    assert "asyncio.to_thread" in deliver and "session_summary.summarise" in deliver


def test_disconnect_summarises_only_what_this_process_recorded():
    src = _main_source()
    body = src[src.index('name="disconnect"') :]
    body = body[: body.index("@bot.slash_command", 10)]
    assert "summary: discord.Option(" in body and "default=False" in body
    assert "bot.guild_last_session_file.get(guild_id)" in body
    assert "session_file_for_export" not in body  # never an older night from disk


def _session_id_reads(source: str) -> list:
    """Line numbers where ``source`` reads a stored session id: the string
    ``"session_id"`` anywhere (``d["session_id"]``, ``d.get("session_id")``,
    ``getattr``), a ``.session_id`` that is not being assigned, or a
    ``describe()`` dict (it carries the id) used other than one named field
    at a time (``str(d)``, ``f"{d}"``, ``**d``, ``d.items()``)."""
    import ast

    tree = ast.parse(source)
    parent, scope = {}, {}

    def visit(node, func):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
            scope[child] = func
            inner = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            visit(child, child if inner else func)

    visit(tree, None)
    reads, described = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "session_id":
            reads.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "session_id":
            if not isinstance(node.ctx, ast.Store):
                reads.append(node.lineno)
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "describe"
        ):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    described.add((scope.get(node), t.id))
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and (scope.get(node), node.id) in described
        ):
            continue
        up = parent[node]
        field = isinstance(up, ast.Subscript) and isinstance(up.slice, ast.Constant)
        get = (
            isinstance(up, ast.Attribute)
            and up.attr == "get"
            and isinstance(parent[up], ast.Call)
            and bool(parent[up].args)
            and isinstance(parent[up].args[0], ast.Constant)
        )
        if not (field or get):
            reads.append(node.lineno)
    return sorted(reads)


def test_discord_never_prints_the_session_id():
    """Knowing the id is what allows /summary, so only the dashboard shows
    it: main.py and src/bot/ may pass a typed id along and write one into a
    tag, but never read a stored one out (tightened in 3u4: the old text
    search missed ``.get("session_id")`` and a whole ``describe()`` dict)."""
    import pathlib

    import main

    root = pathlib.Path(main.__file__).parent
    for path in [root / "main.py", *sorted((root / "src" / "bot").glob("*.py"))]:
        assert _session_id_reads(path.read_text(encoding="utf-8")) == [], path


def test_the_session_id_check_catches_every_way_of_reading_it():
    for leak in (
        'x = d["session_id"]',
        'x = d.get("session_id")',
        'x = getattr(meta, "session_id")',
        "send(meta.session_id)",
        "def f():\n    d = model.describe(p)\n    send(str(d))",
        'def f():\n    d = model.describe(p)\n    send(f"{d}")',
        "def f():\n    d = model.describe(p)\n    send(**d)",
        "def f():\n    d = model.describe(p)\n    send(list(d.items()))",
    ):
        assert _session_id_reads(leak), leak
    for fine in (
        "meta.session_id = sessions.ensure_session_id(path)",
        "find(path, session_id, guild)",
        'def f():\n    d = model.describe(p)\n    send(d["game"], d.get("gm"))',
        "def f():\n    d = model.describe(p)\ndef g(d):\n    send(str(d))",
    ):
        assert _session_id_reads(fine) == [], fine


def test_summary_failures_are_reported_even_after_the_token_expires():
    """roborev #7151: every error reply goes through the helper that falls
    back to the channel, not a bare follow-up that can raise."""
    src = _main_source()
    deliver = src[src.index("async def _deliver_summary") : src.index('name="summary"')]
    errors = deliver[deliver.index("except session_summary.SummaryError") :]
    errors = errors[: errors.index("parts = session_summary.messages")]
    assert errors.count("await _tell(") == 3 and "ctx.followup.send" not in errors
    tell = deliver[deliver.index("async def _tell") : deliver.index("# Blocking")]
    assert "ctx.followup.send(text, ephemeral=True)" in tell
    # roborev #7157: a private request's late error goes to the caller by
    # direct message, never to the channel
    assert "(ctx.channel if public else ctx.author).send(text)" in tell
    assert "ctx.channel.send(text)" not in tell


def test_the_tag_script_keeps_a_sessions_id(lib, tmp_path, monkeypatch):
    """roborev #7151: retagging by script used to drop the id, so the one
    the GM had copied for /summary stopped working."""
    import importlib.util
    from pathlib import Path

    from src import library

    spec = importlib.util.spec_from_file_location(
        "tag_session", Path(library.PROJECT_ROOT) / "scripts" / "tag_session.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _earlier_fixture(lib, tmp_path)
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path))
    first, late = _night_13(tmp_path)
    sid = sessions.ensure_session_id(first)
    args = [str(first), str(late), "--campaign", "return-to-night-city"]
    assert mod.main(args) == 0
    assert sessions.read_meta(first).session_id == sid
    assert sessions.read_meta(late).session_id == sid
    assert sessions.find_by_session_id(tmp_path, sid) == late
    # moved to another session: it does not take the old id with it
    assert mod.main([str(late), "--game", "dnd-5e", "--group", "side-table"]) == 0
    moved = sessions.read_meta(late)
    assert moved.campaign is None and moved.session_id and moved.session_id != sid


def test_find_fails_closed_when_the_sessions_server_is_unknown(lib, tmp_path):
    """Security review: a session with no server on its tag used to be
    summarisable from any server. Now its group's servers decide, and
    with neither it is not found."""
    _earlier_fixture(lib, tmp_path)
    # tagged by hand: a campaign (group noah-gm, bound to server 111), no guild
    manual = _rec(
        tmp_path,
        "2026-09-08_19-00-00",
        "[19:01:00] Jim (Jill) [371]: by hand\n",
        lib,
        campaign="return-to-night-city",
    )
    assert sessions.read_meta(manual).guild_id is None
    sid = sessions.ensure_session_id(manual)
    assert session_summary.owner_guilds(sessions.read_meta(manual), lib) == {111}
    assert session_summary.find(tmp_path, sid, 111, lib) == manual
    for guild in (222, None):
        with pytest.raises(session_summary.SummaryError) as e:
            session_summary.find(tmp_path, sid, guild, lib)
        assert e.value.user_message == session_summary.NOT_FOUND
    # no server and no group that names one: nobody may summarise it
    loose = tmp_path / "2026-09-09_19-00-00.txt"
    loose.write_text("[19:01:00] E (F) [3]: nobody's table\n")
    sessions.retag(loose, lib, game="cyberpunk-red", whole_session=False)
    loose_id = sessions.ensure_session_id(loose)
    assert (
        loose_id
        and session_summary.owner_guilds(sessions.read_meta(loose), lib) == set()
    )
    with pytest.raises(session_summary.SummaryError):
        session_summary.find(tmp_path, loose_id, 111, lib)


def test_the_tag_script_keeps_the_id_when_a_whole_night_changes_campaign(
    lib, tmp_path, monkeypatch
):
    """roborev #7152: the documented usage, on a night that had no
    campaign, changes every file's key; the id must survive that."""
    import importlib.util
    from pathlib import Path

    from src import library

    spec = importlib.util.spec_from_file_location(
        "tag_session", Path(library.PROJECT_ROOT) / "scripts" / "tag_session.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _earlier_fixture(lib, tmp_path)
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path))
    first, late = _night_13(tmp_path)
    sessions.retag(first, lib, campaign="")  # the whole night: no campaign
    before = sessions.read_meta(first).key
    sid = sessions.ensure_session_id(first)
    assert mod.main([str(first), str(late), "--campaign", "return-to-night-city"]) == 0
    assert sessions.read_meta(first).key != before
    assert sessions.read_meta(first).session_id == sid
    assert sessions.read_meta(late).session_id == sid
    # one recording moved into a night that has its own id takes that id
    other = tmp_path / "2026-10-06_19-00-00.txt"
    other_id = sessions.ensure_session_id(other)
    stray = tmp_path / "2026-10-06_23-00-00.txt"
    stray.write_text("x")
    sessions.retag(stray, lib, game="cyberpunk-red", group="noah-gm")
    stray_id = sessions.ensure_session_id(stray)
    assert stray_id not in (None, other_id)
    assert mod.main([str(stray), "--campaign", "return-to-night-city"]) == 0
    assert sessions.read_meta(stray).session_id == other_id
    assert sessions.read_meta(other).session_id == other_id


def test_summary_is_private_unless_public_is_asked_for():
    """The owner reviews a summary before the table sees it."""
    src = _main_source()
    cmd = src[src.index('name="summary"') : src.index('name="disconnect"')]
    option = cmd[cmd.index("public: discord.Option(") :]
    assert "default=False" in option[: option.index("),")]
    assert "refresh=refresh, public=public, hide_command=True" in cmd
    deliver = src[src.index("async def _deliver_summary") : src.index('name="summary"')]
    assert "ctx.followup.send(part, ephemeral=not public)" in deliver
    # a private summary never falls back to the channel
    assert "target = ctx.channel if public else ctx.author" in deliver


# ── continuing a session: /scribe session_id:<id> ─────────────────────


def test_a_continued_recording_is_part_of_the_earlier_session(lib, tmp_path):
    """Carrying a session on the next evening (past the 6am cutoff): by
    default that is a new session; with the id it is the same one."""
    _earlier_fixture(lib, tmp_path)
    first, late = _night_13(tmp_path)
    sid = sessions.ensure_session_id(first)
    nxt = tmp_path / "2026-10-14_19-30-00.txt"
    nxt.write_text("[19:31:00] Jim (Jill) [371]: picking it back up\n")
    fresh = sessions.build_meta(
        lib, guild_id=111, started_at=sessions.started_at_from_name(nxt)
    )
    assert fresh.key != sessions.read_meta(first).key  # a new session by default
    meta = sessions.continued_meta(fresh, sessions.read_meta(first))
    sessions.write_meta(nxt, meta)
    assert meta.key == sessions.read_meta(first).key
    assert (meta.session_id, meta.session_day, meta.source) == (
        sid,
        "2026-10-13",
        "continued",
    )
    assert meta.started_at.startswith("2026-10-14T19:30")  # its own start is kept
    assert sessions.session_files(first) == [first, late, nxt]
    assert sessions.ensure_session_id(nxt) == sid
    assert sessions.find_by_session_id(tmp_path, sid) == nxt
    # /ask and /summary read all three as one night
    s = session_summary.summarise(first, lib, ask=_fake_ask())
    assert s.files == [first, late, nxt]


def test_tagging_continues_the_session_scribe_was_given(lib, tmp_path, monkeypatch):
    """VoloBot._tag_session with guild_continue_from set, on a recording
    whose .txt does not exist yet (the sink creates it on the first line)."""
    from types import SimpleNamespace

    from src.bot.volo_bot import VoloBot

    _earlier_fixture(lib, tmp_path)
    monkeypatch.setenv("LIBRARY_DIR", str(lib.root))
    first = _night_13(tmp_path)[0]
    sid = sessions.ensure_session_id(first)
    new = tmp_path / "2026-11-02_20-00-00.txt"
    sink = SimpleNamespace(session_file=str(new), session_meta=None)
    ctx = SimpleNamespace(guild_id=111, guild=SimpleNamespace(name="personal"))
    bot = SimpleNamespace(guild_to_helper={}, guild_continue_from={111: str(first)})
    VoloBot._tag_session(bot, ctx, sink)
    meta = sessions.read_meta(new)
    assert meta.session_id == sid and meta.session_day == "2026-10-13"
    assert meta.campaign == "return-to-night-city" and meta.source == "continued"
    assert sink.session_meta.session_id == sid
    # without it: a session of its own, with its own id
    other = tmp_path / "2026-11-03_20-00-00.txt"
    sink2 = SimpleNamespace(session_file=str(other), session_meta=None)
    VoloBot._tag_session(SimpleNamespace(guild_to_helper={}), ctx, sink2)
    plain = sessions.read_meta(other)
    assert plain.session_id and plain.session_id != sid
    assert plain.source == "auto"


def test_scribe_with_a_session_id_never_shows_the_id():
    src = _main_source()
    cmd = src[src.index('name="scribe"') : src.index('name="stop"')]
    assert "session_id: discord.Option(" in cmd and "default=None" in cmd
    assert "ctx.defer(ephemeral=True)" in cmd
    assert "session_summary.find" in cmd  # same fail-closed server check
    # a bad id does not start a recording
    bad = cmd[cmd.index("except session_summary.SummaryError") :]
    assert bad.index("return") < bad.index("bot.start_recording(ctx)")
    # the public notice is a plain channel message, not a reply to the command
    tail = cmd[cmd.index("if not continuing:") :]
    assert "ctx.channel.send(message)" in tail
    assert tail.count("ephemeral=False") == 1  # only the no-id path replies publicly


def test_public_summary_is_posted_as_plain_channel_messages():
    src = _main_source()
    deliver = src[src.index("async def _deliver_summary") : src.index('name="summary"')]
    block = deliver[deliver.index("if public and hide_command:") :]
    block = block[: block.index("for i, part in enumerate(parts):")]
    assert "ctx.channel.send(part)" in block and "followup" not in block.replace(
        "follow-up", ""
    )


def test_a_failed_fallback_delivery_is_caught_not_raised():
    """roborev #7157: the caller may block direct messages; that must not
    raise out of the command, and must not reroute to the channel."""
    src = _main_source()
    deliver = src[src.index("async def _deliver_summary") : src.index('name="summary"')]
    fallback = deliver[
        deliver.index("target = ctx.channel if public else ctx.author") :
    ]
    assert fallback.index("try:") < fallback.index("await target.send(rest)")
    assert "except Exception as e2:" in fallback and "return False" in fallback
    assert "ctx.channel.send" not in fallback


def test_continuing_a_session_whose_key_cannot_match_is_not_claimed(
    lib, tmp_path, monkeypatch
):
    """roborev #7158: an earlier recording tagged by hand with no campaign,
    no group and no server has a key no new recording can share. Carrying
    it on would leave two sessions with one id, so it is not joined. (One
    with a group can be carried on since 5p3: its key is the group.)"""
    from types import SimpleNamespace

    from src.bot.volo_bot import VoloBot

    _earlier_fixture(lib, tmp_path)
    monkeypatch.setenv("LIBRARY_DIR", str(lib.root))
    old = tmp_path / "2026-09-01_19-00-00.txt"
    old.write_text("[19:00:00] Jim (Jill) [371]: session zero\n")
    sessions.retag(old, lib, game="cyberpunk-red", whole_session=False)
    meta = sessions.read_meta(old)
    meta.group = None
    sessions.write_meta(old, meta)
    sid = sessions.ensure_session_id(old)
    assert sessions.read_meta(old).guild_id is None

    new = tmp_path / "2026-11-02_20-00-00.txt"
    sink = SimpleNamespace(session_file=str(new), session_meta=None)
    ctx = SimpleNamespace(guild_id=111, guild=SimpleNamespace(name="personal"))
    bot = SimpleNamespace(guild_to_helper={}, guild_continue_from={111: str(old)})
    VoloBot._tag_session(bot, ctx, sink)
    meta = sessions.read_meta(new)
    assert meta.source != "continued"  # /scribe then says it was not joined
    assert meta.session_id and meta.session_id != sid
    assert sessions.find_by_session_id(tmp_path, sid) == old  # the id still means it


def test_an_answer_missing_its_recap_section_is_not_blamed_on_the_transcript(
    lib, tmp_path
):
    """roborev #7158: the model wrote TOPICS and SUMMARY but no RECAP."""
    _earlier_fixture(lib, tmp_path)
    first = _night_13(tmp_path)[0]
    answer = "TOPICS: a, b\n\nSUMMARY:\nThe deal went bad.\n\nReference: plain facts"
    with pytest.raises(session_summary.SummaryError) as e:
        session_summary.summarise(first, lib, ask=_fake_ask(answer=answer))
    assert e.value.user_message == session_summary.NO_SUMMARY
    assert not recaps.recap_path(_night_13(tmp_path)).exists()  # nothing saved


def test_the_callers_channel_is_their_voice_channel_on_this_server():
    """Which table /summary, /ask, /recap, /transcript and /generate_pdf
    mean without an id (5p3; roborev #9132)."""
    from types import SimpleNamespace

    import main

    def ctx(voice_channel=None, voice_guild=None):
        voice = None
        if voice_channel is not None:
            channel = SimpleNamespace(
                id=voice_channel, guild=SimpleNamespace(id=voice_guild)
            )
            voice = SimpleNamespace(channel=channel)
        return SimpleNamespace(
            author=SimpleNamespace(voice=voice), guild_id=111, channel_id=7
        )

    assert main._caller_channel_id(ctx(999, 111)) == 999
    assert main._caller_channel_id(ctx(999, 222)) == 7  # in voice elsewhere
    assert main._caller_channel_id(ctx()) == 7
    assert main._caller_channel_id(SimpleNamespace(channel_id=7)) == 7
