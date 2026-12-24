"""Library (games/groups/campaigns) and session tagging
(src/library.py, src/sessions.py; discord-transcript-bot-157)."""

import json
from datetime import datetime

import pytest

from src import campaigns, library, sessions

LIB = """
games:
  cyberpunk-red: {name: Cyberpunk RED}
  dnd-5e: {name: D&D 5e}
groups:
  noah-gm:
    name: Noah's group
    gm: Noah
    discord_guilds: [111]
    active_campaign: return-to-night-city
  side-table:
    name: Side table
    discord_guilds: ["111"]
    discord_channels: [999]
    active_campaign: lost-mine
campaigns:
  return-to-night-city: {name: Return to Night City, group: noah-gm, game: cyberpunk-red}
  lost-mine: {name: Lost Mine, group: side-table, game: dnd-5e}
"""


@pytest.fixture
def lib(tmp_path):
    (tmp_path / "library.yml").write_text(LIB, encoding="utf-8")
    for d in (
        "games/cyberpunk-red/notes",
        "groups/noah-gm/notes",
        "campaigns/return-to-night-city/notes",
    ):
        (tmp_path / d).mkdir(parents=True)
    return library.load(tmp_path)


# ── library ───────────────────────────────────────────────────────────


def test_load_reads_games_groups_campaigns(lib):
    assert set(lib.games) == {"cyberpunk-red", "dnd-5e"}
    assert lib.groups["noah-gm"].discord_guilds == [111]
    assert lib.campaigns["return-to-night-city"].game == "cyberpunk-red"


def test_resolve_by_guild(lib):
    assert lib.resolve(guild_id=111) == ("noah-gm", "return-to-night-city")


def test_channel_binding_beats_guild_binding(lib):
    # side-table also lists guild 111 but claims channel 999 specifically
    assert lib.resolve(guild_id=111, channel_id=999) == ("side-table", "lost-mine")
    assert lib.resolve(guild_id=111, channel_id=5) == (
        "noah-gm",
        "return-to-night-city",
    )


def test_unknown_guild_resolves_to_nothing(lib):
    assert lib.resolve(guild_id=222) == (None, None)


def test_note_dirs_general_to_specific_and_only_existing(lib, tmp_path):
    dirs = lib.note_dirs("cyberpunk-red", "noah-gm", "return-to-night-city")
    assert [d.relative_to(tmp_path).parts[0] for d in dirs] == [
        "games",
        "groups",
        "campaigns",
    ]
    assert lib.note_dirs("dnd-5e", "side-table", "lost-mine") == []


def test_missing_or_broken_library_is_empty_not_an_error(tmp_path):
    assert library.load(tmp_path).campaigns == {}
    (tmp_path / "library.yml").write_text(
        "games: [not, a, mapping]\n: :", encoding="utf-8"
    )
    assert library.load(tmp_path).campaigns == {}


def test_non_utf8_library_is_empty_not_an_error(tmp_path):
    # roborev #6450: a cp1252-saved library.yml raised UnicodeDecodeError.
    (tmp_path / "library.yml").write_bytes(b"games:\n  x: {name: Caf\xe9}\n")
    assert library.load(tmp_path).games == {}


def test_health_check_survives_a_library_that_raises(monkeypatch):
    from src.bot.health import HealthCheck

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    def boom(*a, **k):
        raise RuntimeError("library exploded")

    monkeypatch.setattr(library, "load", boom)
    hc = HealthCheck()
    hc._check_ask_provider()
    check = hc.checks["ask_provider"]
    assert check["ok"] is True and check["critical"] is False
    assert "0 campaigns" in check["message"]


def test_game_voice_defaults_override_and_off(tmp_path):
    (tmp_path / "library.yml").write_text(
        "games:\n"
        "  cyberpunk-red: {name: Cyberpunk RED}\n"
        "  dnd-5e: {name: D&D 5e, voice: ''}\n"
        "  nulled: {name: Nulled, voice: }\n"
        "  custom: {name: Custom, voice: Speak like a ship's log.}\n"
        "  unknown: {name: Unknown}\n"
    )
    games = library.load(tmp_path).games
    assert games["cyberpunk-red"].voice == library.DEFAULT_VOICES["cyberpunk-red"]
    assert games["dnd-5e"].voice == ""
    assert games["nulled"].voice == ""  # roborev #6459: was the string "None"
    assert games["custom"].voice == "Speak like a ship's log."
    assert games["unknown"].voice == ""


def test_name_falls_back_to_the_id_for_a_removed_item(lib):
    assert lib.name("campaign", "return-to-night-city") == "Return to Night City"
    assert lib.name("campaign", "gone") == "gone"
    assert lib.name("game", None) is None


# ── session day ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "when, day",
    [
        (datetime(2026, 10, 20, 19, 38), "2026-10-20"),
        (datetime(2026, 10, 21, 0, 40), "2026-10-20"),  # after midnight, same night
        (datetime(2026, 10, 21, 6, 0), "2026-10-21"),
    ],
)
def test_session_day_has_a_morning_cutoff(when, day, monkeypatch):
    monkeypatch.delenv("SESSION_DAY_CUTOFF_HOUR", raising=False)
    assert sessions.session_day(when) == day


# ── tagging + grouping recordings into sessions ──────────────────────


def _rec(dirpath, stamp, text, lib, **kw):
    txt = dirpath / f"{stamp}.txt"
    txt.write_text(text, encoding="utf-8")
    meta = sessions.build_meta(lib, started_at=sessions.started_at_from_name(txt), **kw)
    sessions.write_meta(txt, meta)
    return txt


def test_build_meta_resolves_from_guild(lib):
    m = sessions.build_meta(
        lib,
        guild_id=111,
        guild="personal",
        channel_id=5,
        channel="General",
        started_at=datetime(2026, 10, 20, 19, 38, 38),
    )
    assert (m.group, m.game, m.campaign, m.session_day) == (
        "noah-gm",
        "cyberpunk-red",
        "return-to-night-city",
        "2026-10-20",
    )
    assert m.key == "return-to-night-city/2026-10-20"
    assert m.started_at == "2026-10-20T19:38:38"


def test_explicit_campaign_fills_in_its_group(lib):
    m = sessions.build_meta(
        lib, campaign="lost-mine", started_at=datetime(2026, 1, 1, 20)
    )
    assert (m.group, m.game) == ("side-table", "dnd-5e")


def test_meta_round_trips_and_ignores_unknown_fields(lib, tmp_path):
    txt = tmp_path / "2026-10-20_19-38-38.txt"
    m = sessions.build_meta(
        lib, guild_id=111, started_at=datetime(2026, 10, 20, 19, 38)
    )
    p = sessions.write_meta(txt, m)
    assert p.name == "2026-10-20_19-38-38.meta.json"
    data = json.loads(p.read_text())
    data["future_field"] = 1
    p.write_text(json.dumps(data))
    assert sessions.read_meta(txt) == m


def test_restart_joins_recordings_of_the_same_session(lib, tmp_path):
    a = _rec(
        tmp_path,
        "2026-10-20_19-38-38",
        "[19:40:00] A (B) [1]: first\n",
        lib,
        guild_id=111,
    )
    b = _rec(
        tmp_path,
        "2026-10-20_20-15-26",
        "[20:16:00] A (B) [1]: second\n",
        lib,
        guild_id=111,
    )
    # different night, same campaign: not part of it
    _rec(
        tmp_path,
        "2026-10-13_19-00-00",
        "[19:01:00] A (B) [1]: last week\n",
        lib,
        guild_id=111,
    )
    # same night, other group: not part of it
    _rec(
        tmp_path,
        "2026-10-20_19-50-00",
        "[19:51:00] C (D) [2]: other table\n",
        lib,
        guild_id=111,
        channel_id=999,
    )
    assert sessions.session_files(b) == [a, b]
    text, meta, files = sessions.session_transcript(b)
    assert text == (
        "[19:40:00] A (B) [1]: first\n"
        "--- recording resumed at 20:15:26 ---\n"
        "[20:16:00] A (B) [1]: second\n"
    )
    assert meta.key == "return-to-night-city/2026-10-20"


def test_untagged_recording_is_a_session_of_one(tmp_path):
    txt = tmp_path / "2026-05-18_17-39-56.txt"
    txt.write_text("[17:40:00] A (B) [1]: hi\n", encoding="utf-8")
    text, meta, files = sessions.session_transcript(txt)
    assert meta is None and files == [txt]
    assert text == "[17:40:00] A (B) [1]: hi\n"


def test_header_text_names_game_campaign_group_and_restart(lib):
    m = sessions.build_meta(
        lib, guild_id=111, started_at=datetime(2026, 10, 20, 19, 38)
    )
    h = sessions.header_text(lib, m, recordings=2)
    h, note, style = h.split("\n")
    assert style.startswith("STYLE: ") and "Night City" in style
    assert h == (
        "SESSION: Game: Cyberpunk RED · Campaign: Return to Night City · "
        "Group: Noah's group (GM: Noah) · Session: 2026-10-20 · "
        "2 recordings joined"
    )
    assert note == (
        "RECORDING: A '--- recording resumed at ---' line marks where the "
        "recording stopped and started again (a break, a /stop or a "
        "restart), not something that happened in the game."
    )
    # A planned /stop then /scribe session_id is not a crash (3ob): the
    # header must not tell the model the bot failed.
    assert "restarted mid-session" not in h and "crash" not in h
    # The GM check reads only the first line. With the note in it, the
    # classifier blocked the fixed summary question 5 runs of 5.
    assert "recording resumed" not in h
    assert sessions.header_text(lib, None) == ""


def test_ask_context_returns_session_text_header_and_note_dirs(lib, tmp_path):
    t = tmp_path / "t"
    t.mkdir()
    a = _rec(t, "2026-10-20_19-38-38", "x\n", lib, guild_id=111)
    asked = campaigns.for_recording(a, lib).ask_context(a)
    assert asked.transcript == "x\n"
    assert asked.header.startswith("SESSION: Game: Cyberpunk RED")
    assert [d.parent.name for d in asked.note_dirs] == [
        "cyberpunk-red",
        "noah-gm",
        "return-to-night-city",
    ]


# ── the retag script ─────────────────────────────────────────────────


def test_tag_session_script_tags_files(lib, tmp_path, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "tag_session", Path(library.PROJECT_ROOT) / "scripts" / "tag_session.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path))
    txt = tmp_path / "2026-10-21_00-30-00.txt"
    txt.write_text("x", encoding="utf-8")
    assert mod.main([str(txt), "--campaign", "return-to-night-city"]) == 0
    m = sessions.read_meta(txt)
    assert m.key == "return-to-night-city/2026-10-20"  # past midnight, same night
    assert m.source == "manual" and m.game == "cyberpunk-red"
    with pytest.raises(SystemExit):
        mod.main([str(txt), "--campaign", "nope"])


def test_ask_context_gives_the_model_12_hour_times(lib, tmp_path):
    t = tmp_path / "t12"
    t.mkdir()
    a = _rec(
        t, "2026-10-20_19-38-38", "[19:40:00] A (B) [1]: first\n", lib, guild_id=111
    )
    _rec(t, "2026-10-20_20-15-26", "[20:16:00] A (B) [1]: second\n", lib, guild_id=111)
    text = campaigns.for_recording(a, lib).ask_context(a).transcript
    assert "[7:40 PM] A (B): first" in text  # 12-hour, no Discord id
    assert "--- recording resumed at 8:15 PM ---" in text
    assert "19:40" not in text and "20:15" not in text
    # the files themselves keep 24-hour stamps and ids
    assert a.read_text().startswith("[19:40:00] A (B) [1]:")


# ── retag (dashboard tag editor) ─────────────────────────────────────


def test_retag_whole_session_moves_every_recording(lib, tmp_path):
    t = tmp_path / "rt"
    t.mkdir()
    a = _rec(t, "2026-10-20_19-38-38", "x\n", lib, guild_id=111)
    b = _rec(t, "2026-10-20_20-15-26", "y\n", lib, guild_id=111)
    written = sessions.retag(b, lib, campaign="lost-mine")
    assert written == [a, b]
    for f in (a, b):
        m = sessions.read_meta(f)
        assert (m.campaign, m.group, m.game) == ("lost-mine", "side-table", "dnd-5e")
        assert m.source == "manual" and m.guild_id == 111  # Discord fields kept
        assert m.session_day == "2026-10-20"


def test_retag_one_recording_only(lib, tmp_path):
    t = tmp_path / "rt1"
    t.mkdir()
    a = _rec(t, "2026-10-20_19-38-38", "x\n", lib, guild_id=111)
    b = _rec(t, "2026-10-20_20-15-26", "y\n", lib, guild_id=111)
    sessions.retag(b, lib, campaign="lost-mine", whole_session=False)
    assert sessions.read_meta(a).campaign == "return-to-night-city"
    assert sessions.read_meta(b).campaign == "lost-mine"


def test_retag_explicit_game_and_group_override_the_campaigns(lib, tmp_path):
    t = tmp_path / "rt2"
    t.mkdir()
    a = _rec(t, "2026-10-20_19-38-38", "x\n", lib, guild_id=111)
    sessions.retag(
        a, lib, campaign="return-to-night-city", game="dnd-5e", group="side-table"
    )
    m = sessions.read_meta(a)
    assert (m.campaign, m.game, m.group) == (
        "return-to-night-city",
        "dnd-5e",
        "side-table",
    )


def test_retag_clears_with_empty_and_tags_an_untagged_file(lib, tmp_path):
    txt = tmp_path / "2026-10-21_00-30-00.txt"
    txt.write_text("x")
    sessions.retag(txt, lib, campaign="return-to-night-city")
    m = sessions.read_meta(txt)
    assert m.key == "return-to-night-city/2026-10-20"  # 6am cutoff
    sessions.retag(txt, lib, campaign="", group="", game="")
    m = sessions.read_meta(txt)
    assert (m.campaign, m.group, m.game) == (None, None, None)


def test_retag_rejects_unknown_ids(lib, tmp_path):
    t = tmp_path / "rt3"
    t.mkdir()
    a = _rec(t, "2026-10-20_19-38-38", "x\n", lib, guild_id=111)
    for kw in ({"campaign": "nope"}, {"group": "nope"}, {"game": "nope"}):
        with pytest.raises(sessions.TagError):
            sessions.retag(a, lib, **kw)
    assert sessions.read_meta(a).campaign == "return-to-night-city"  # untouched


def test_latest_for_guild_picks_the_newest_tagged_recording(lib, tmp_path):
    """/generate_pdf finds the last session after /stop or a restart (fwv)."""
    _rec(
        tmp_path, "2026-10-13_19-00-00", "[19:01:00] A (B) [1]: x\n", lib, guild_id=111
    )
    newest = _rec(
        tmp_path, "2026-10-20_20-53-37", "[20:54:00] A (B) [1]: y\n", lib, guild_id=111
    )
    _rec(
        tmp_path, "2026-10-21_19-00-00", "[19:01:00] C (D) [2]: z\n", lib, guild_id=222
    )
    (tmp_path / "2026-10-22_19-00-00.txt").write_text("untagged\n")
    assert sessions.latest_for_guild(111, tmp_path) == newest
    assert sessions.latest_for_guild(333, tmp_path) is None
    assert sessions.latest_for_guild(None, tmp_path) is None
    assert sessions.latest_for_guild(111, tmp_path / "missing") is None


def test_model_text_drops_discord_ids_and_uses_12_hour_times():
    t = (
        "[21:12:05] Reiko Tanaka (Gus) [254468368969629697]: I'll call Fixie [later].\n"
        "--- recording resumed at 20:15:26 ---\n"
        "an unrecognised line [123]: kept as is\n"
    )
    assert sessions.model_text(t) == (
        "[9:12 PM] Reiko Tanaka (Gus): I'll call Fixie [later].\n"
        "--- recording resumed at 8:15 PM ---\n"
        "an unrecognised line [123]: kept as is\n"
    )


def test_model_text_drops_the_id_when_a_name_has_brackets():
    # discord-transcript-bot-dsq: a character name with its own brackets.
    t = "[21:12:05] Cody (Ed (D. Biggs Bizznuts)) [421900550829768715]: Hoy.\n"
    assert sessions.model_text(t) == "[9:12 PM] Cody (Ed (D. Biggs Bizznuts)): Hoy.\n"


# ── earlier sessions (discord-transcript-bot-ij0) ─────────────────────


def _earlier_fixture(lib, t):
    _rec(
        t,
        "2026-10-06_19-00-00",
        "[19:01:00] Jim (Jill) [371]: we met the fixer\n",
        lib,
        guild_id=111,
    )
    _rec(
        t,
        "2026-10-13_19-00-00",
        "[19:01:00] Noah (GM) [420]: the deal went bad\n",
        lib,
        guild_id=111,
    )
    _rec(
        t,
        "2026-10-13_21-00-00",
        "[21:01:00] Jim (Jill) [371]: we ran\n",
        lib,
        guild_id=111,
    )
    # another campaign and game: never offered
    _rec(
        t,
        "2026-10-12_19-00-00",
        "[19:01:00] C (D) [2]: goblins\n",
        lib,
        guild_id=111,
        channel_id=999,
    )
    # untagged: never offered
    (t / "2026-10-01_19-00-00.txt").write_text("[19:00:00] X (Y) [9]: test\n")
    return _rec(
        t,
        "2026-10-20_19-38-38",
        "[19:40:00] Jim (Jill) [371]: tonight\n",
        lib,
        guild_id=111,
    )


def test_earlier_sessions_are_the_same_campaigns_previous_nights(lib, tmp_path):
    now = _earlier_fixture(lib, tmp_path)
    found = sessions.earlier_sessions(now)
    assert [(day, [f.name for f in files]) for day, files in found] == [
        ("2026-10-06", ["2026-10-06_19-00-00.txt"]),
        ("2026-10-13", ["2026-10-13_19-00-00.txt", "2026-10-13_21-00-00.txt"]),
    ]
    # the first session has nothing before it; an untagged file has none
    assert sessions.earlier_sessions(tmp_path / "2026-10-06_19-00-00.txt") == []
    assert sessions.earlier_sessions(tmp_path / "2026-10-01_19-00-00.txt") == []


def test_earlier_session_notes_hold_the_model_facing_transcript(lib, tmp_path):
    now = _earlier_fixture(lib, tmp_path)
    notes = sessions.earlier_session_notes(now)
    assert [n.id for n in notes] == ["session-2026-10-06", "session-2026-10-13"]
    last = notes[-1]
    assert last.title == "Earlier session, Tuesday, October 13, 2026"
    assert "speakers: Noah (GM), Jim (Jill)" in last.summary
    # joined across the restart, 12-hour times, no Discord ids
    assert last.body == (
        "[7:01 PM] Noah (GM): the deal went bad\n"
        "--- recording resumed at 9:00 PM ---\n"
        "[9:01 PM] Jim (Jill): we ran"
    )
    assert "tonight" not in "".join(n.body for n in notes)
    assert last.index_line().startswith("- session-2026-10-13 — Earlier session")


def test_a_game_and_group_tag_connects_without_a_campaign(lib, tmp_path):
    now = _earlier_fixture(lib, tmp_path)
    old = tmp_path / "2026-09-01_19-00-00.txt"
    old.write_text("[19:00:00] Jim (Jill) [371]: session zero\n")
    sessions.retag(old, lib, game="cyberpunk-red", group="noah-gm", whole_session=False)
    days = [day for day, _ in sessions.earlier_sessions(now)]
    assert days == ["2026-09-01", "2026-10-06", "2026-10-13"]


def test_another_groups_recordings_of_the_same_game_are_never_offered(lib, tmp_path):
    now = _earlier_fixture(lib, tmp_path)
    # same game, other table; and same game with no group at all
    other = tmp_path / "2026-09-02_19-00-00.txt"
    other.write_text("[19:00:00] C (D) [2]: their secret heist\n")
    sessions.retag(
        other, lib, game="cyberpunk-red", group="side-table", whole_session=False
    )
    loose = tmp_path / "2026-09-03_19-00-00.txt"
    loose.write_text("[19:00:00] E (F) [3]: nobody's table\n")
    sessions.retag(loose, lib, game="cyberpunk-red", whole_session=False)
    days = [day for day, _ in sessions.earlier_sessions(now)]
    assert days == ["2026-10-06", "2026-10-13"]
    assert "secret heist" not in "".join(
        n.body for n in sessions.earlier_session_notes(now)
    )


def test_an_oversized_earlier_session_keeps_its_most_recent_part(
    lib, tmp_path, monkeypatch
):
    now = _earlier_fixture(lib, tmp_path)
    monkeypatch.setenv("EARLIER_SESSION_MAX_CHARS", "30")
    body = sessions.earlier_session_notes(now)[-1].body
    assert body == sessions.EARLIER_TRIM_MARK + "\n[9:01 PM] Jim (Jill): we ran"


# ── campaign defaults and dashboard-made campaigns (discord-transcript-bot-5bd) ──


def _tagged(t, stamp, lib, **kw):
    return _rec(t, stamp, "[19:00:00] A (B) [1]: x\n", lib, **kw)


def test_default_tag_is_the_library_binding_until_something_is_recorded(lib, tmp_path):
    assert sessions.default_tag(lib, 111, 5, tmp_path) == (
        "noah-gm",
        "return-to-night-city",
    )
    assert sessions.default_tag(lib, 222, 5, tmp_path) == (None, None)


def test_default_tag_follows_the_campaign_used_last_in_the_server(lib, tmp_path):
    new = library.add_campaign(
        "Second Arc", game="cyberpunk-red", group="noah-gm", root=lib.root
    )
    lib = library.load(lib.root)
    _tagged(tmp_path, "2026-10-13_19-00-00", lib, guild_id=111, channel_id=5)
    last = _tagged(tmp_path, "2026-10-20_19-00-00", lib, guild_id=111, channel_id=5)
    sessions.retag(last, lib, campaign=new.id)
    assert sessions.default_tag(lib, 111, 5, tmp_path) == ("noah-gm", "second-arc")
    # an older recording being retagged does not change the default
    sessions.retag(tmp_path / "2026-10-13_19-00-00.txt", lib, campaign="lost-mine")
    assert sessions.default_tag(lib, 111, 5, tmp_path) == ("noah-gm", "second-arc")


def test_default_tag_never_borrows_another_tables_campaign(lib, tmp_path):
    # the side table shares the server through its own voice channel
    _tagged(tmp_path, "2026-10-20_19-00-00", lib, guild_id=111, channel_id=999)
    assert sessions.default_tag(lib, 111, 5, tmp_path) == (
        "noah-gm",
        "return-to-night-city",
    )
    assert sessions.default_tag(lib, 111, 999, tmp_path) == ("side-table", "lost-mine")
    # another server's recordings never count
    _tagged(tmp_path, "2026-10-21_19-00-00", lib, guild_id=333, campaign="lost-mine")
    assert sessions.default_tag(lib, 111, 5, tmp_path)[1] == "return-to-night-city"


def test_default_tag_for_an_unbound_server_needs_the_same_channel(lib, tmp_path):
    f = tmp_path / "2026-10-20_19-00-00.txt"
    f.write_text("x\n")
    sessions.write_meta(
        f,
        sessions.build_meta(
            lib,
            guild_id=222,
            channel_id=7,
            started_at=datetime(2026, 10, 20, 19),
            campaign="return-to-night-city",
        ),
    )
    assert sessions.default_tag(lib, 222, 7, tmp_path) == (
        "noah-gm",
        "return-to-night-city",
    )
    assert sessions.default_tag(lib, 222, 8, tmp_path) == (None, None)
    # a campaign the library no longer has is not a default
    sessions.write_meta(
        f,
        sessions.SessionMeta(
            session_day="2026-10-20", campaign="gone", guild_id=222, channel_id=7
        ),
    )
    assert sessions.default_tag(lib, 222, 7, tmp_path) == (None, None)


def test_add_campaign_writes_the_dashboard_file_and_a_notes_folder(lib):
    before = (lib.root / "library.yml").read_text()
    c = library.add_campaign(
        "  The  Night Market! ", game="cyberpunk-red", group="noah-gm", root=lib.root
    )
    assert (c.id, c.name, c.game, c.group) == (
        "the-night-market",
        "The Night Market!",
        "cyberpunk-red",
        "noah-gm",
    )
    assert (lib.root / "campaigns" / "the-night-market" / "notes").is_dir()
    assert (
        lib.root / "library.yml"
    ).read_text() == before  # hand-written file untouched
    again = library.load(lib.root)
    assert again.campaigns["the-night-market"].name == "The Night Market!"
    assert again.game_for("the-night-market") == "cyberpunk-red"
    assert "return-to-night-city" in again.campaigns
    library.add_campaign("Another", root=lib.root)
    assert {"the-night-market", "another"} <= set(library.load(lib.root).campaigns)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": "   "}, "name is required"),
        ({"name": "x" * 81}, "too long"),
        ({"name": "!!!"}, "at least one letter"),
        ({"name": "Ok", "game": "nope"}, "unknown game"),
        ({"name": "Ok", "group": "nope"}, "unknown group"),
        ({"name": "return to night city"}, "already exists"),
        ({"name": "Lost Mine"}, "already exists"),
    ],
)
def test_add_campaign_refuses_bad_input(lib, kwargs, message):
    with pytest.raises(library.LibraryError, match=message):
        library.add_campaign(root=lib.root, **kwargs)
    assert not (lib.root / library.DASHBOARD_FILE).exists()


def test_library_yml_wins_over_a_dashboard_entry_and_bad_files_are_ignored(lib):
    (lib.root / library.DASHBOARD_FILE).write_text(
        "campaigns:\n  lost-mine: {name: Hijacked}\n  extra: {name: Extra}\n"
    )
    loaded = library.load(lib.root)
    assert loaded.campaigns["lost-mine"].name == "Lost Mine"
    assert loaded.campaigns["extra"].name == "Extra"
    (lib.root / library.DASHBOARD_FILE).write_text("campaigns: [not, a, mapping")
    assert "lost-mine" in library.load(lib.root).campaigns


def test_scribe_line_names_the_campaign_or_says_there_is_none(lib):
    m = sessions.build_meta(lib, guild_id=111, started_at=datetime(2026, 10, 20, 19))
    assert sessions.scribe_line(lib, m).startswith(
        "\nCampaign: **Return to Night City** (Cyberpunk RED)."
    )
    assert "No campaign is set" in sessions.scribe_line(lib, None)
    untagged = sessions.build_meta(lib, guild_id=222, started_at=datetime(2026, 10, 20))
    assert "No campaign is set" in sessions.scribe_line(lib, untagged)


# ── roborev #7125 ─────────────────────────────────────────────────────


def test_retag_to_a_campaign_with_no_group_keeps_the_sessions_group(lib, tmp_path):
    loose = library.add_campaign("One Shot", game="cyberpunk-red", root=lib.root)
    lib = library.load(lib.root)
    f = _tagged(tmp_path, "2026-10-20_19-00-00", lib, guild_id=111, channel_id=5)
    # what the Live picker sends: the campaign alone
    sessions.retag(f, lib, campaign=loose.id)
    meta = sessions.read_meta(f)
    assert (meta.campaign, meta.group, meta.game) == (
        "one-shot",
        "noah-gm",
        "cyberpunk-red",
    )
    # the group's notes and GM are still part of the question
    assert "Noah" in sessions.header_text(lib, meta)
    # an explicit empty group still clears it (the tag editor)
    sessions.retag(f, lib, campaign=loose.id, group="")
    assert sessions.read_meta(f).group is None


def test_retag_to_a_campaign_with_no_game_keeps_the_sessions_game(lib, tmp_path):
    # roborev #7135: "New campaign…" with the game left empty
    bare = library.add_campaign("Side Job", group="noah-gm", root=lib.root)
    lib = library.load(lib.root)
    f = _tagged(tmp_path, "2026-10-20_19-00-00", lib, guild_id=111, channel_id=5)
    sessions.retag(f, lib, campaign=bare.id)
    meta = sessions.read_meta(f)
    assert (meta.campaign, meta.group, meta.game) == (
        "side-job",
        "noah-gm",
        "cyberpunk-red",
    )
    assert "Cyberpunk RED" in sessions.header_text(lib, meta)
    # an explicit empty game still clears it (the tag editor)
    sessions.retag(f, lib, campaign=bare.id, game="")
    assert sessions.read_meta(f).game is None


def test_default_tag_skips_a_groupless_campaign_from_another_tables_channel(
    lib, tmp_path
):
    loose = library.add_campaign("One Shot", root=lib.root)
    lib = library.load(lib.root)
    f = tmp_path / "2026-10-20_19-00-00.txt"
    f.write_text("x\n")
    # recorded in the side table's channel, with no group on the tag
    sessions.write_meta(
        f,
        sessions.SessionMeta(
            session_day="2026-10-20", campaign=loose.id, guild_id=111, channel_id=999
        ),
    )
    assert sessions.default_tag(lib, 111, 5, tmp_path) == (
        "noah-gm",
        "return-to-night-city",
    )
    assert sessions.default_tag(lib, 111, 999, tmp_path) == ("side-table", "one-shot")
    # the same groupless campaign played in this table's own channel counts
    g = tmp_path / "2026-10-21_19-00-00.txt"
    g.write_text("x\n")
    sessions.write_meta(
        g,
        sessions.SessionMeta(
            session_day="2026-10-21", campaign=loose.id, guild_id=111, channel_id=5
        ),
    )
    assert sessions.default_tag(lib, 111, 5, tmp_path) == ("noah-gm", "one-shot")


def test_add_campaign_at_the_same_moment_keeps_every_campaign(lib):
    import threading

    names = [f"Arc {i}" for i in range(12)]
    errors = []
    go = threading.Barrier(len(names))

    def create(name):
        go.wait()
        try:
            library.add_campaign(name, root=lib.root)
        except Exception as e:  # noqa: BLE001 - any failure fails the test
            errors.append(e)

    threads = [threading.Thread(target=create, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert {f"arc-{i}" for i in range(12)} <= set(library.load(lib.root).campaigns)
    assert not list(lib.root.glob("*.tmp"))


def test_a_night_with_no_campaign_is_read_whole(tmp_path):
    """Recordings tagged only with their server (an unbound server, or a
    group without an active campaign) share a key, so /ask reads them as
    one session; /summary read only one of them
    (discord-transcript-bot-60n)."""
    first = tmp_path / "2026-12-01_20-00-00.txt"
    late = tmp_path / "2026-12-01_21-30-00.txt"
    other_day = tmp_path / "2026-12-02_20-00-00.txt"
    for path, day in (
        (first, "2026-12-01"),
        (late, "2026-12-01"),
        (other_day, "2026-12-02"),
    ):
        path.write_text("[2026-12-01 20:00:00] [1] A: hi\n")
        sessions.write_meta(path, sessions.SessionMeta(session_day=day, guild_id=42))
    assert sessions.session_files(late) == [first, late]
    assert sessions.story_night_files(late) == [first, late]
    assert sessions.story_night_files(first) == [first, late]


# ── campaign-less sessions are one table's (discord-transcript-bot-5p3) ──


def _table_rec(t, stamp, text="[20:00:00] A (B) [1]: hi\n", **kw):
    txt = t / f"{stamp}.txt"
    txt.write_text(text, encoding="utf-8")
    sessions.write_meta(txt, sessions.SessionMeta(session_day=stamp[:10], **kw))
    return txt


def test_two_tables_of_one_server_without_a_campaign_are_two_sessions(tmp_path):
    a = _table_rec(tmp_path, "2026-12-01_19-00-00", guild_id=111, group="noah-gm")
    b = _table_rec(tmp_path, "2026-12-01_19-30-00", guild_id=111, group="side-table")
    c = _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=111, channel_id=5)
    d = _table_rec(tmp_path, "2026-12-01_20-30-00", guild_id=111, channel_id=6)
    assert len({sessions.read_meta(p).key for p in (a, b, c, d)}) == 4
    ids = {sessions.ensure_session_id(p) for p in (a, b, c, d)}
    assert len(ids) == 4
    assert sessions.session_files(b) == [b]
    assert sessions.story_night_files(c) == [c]
    # a hand-tagged recording with only the server keeps the old key
    e = _table_rec(tmp_path, "2026-12-01_21-00-00", guild_id=111)
    assert sessions.read_meta(e).key == "guild-111/2026-12-01"
    # a campaign still decides alone
    f = _table_rec(
        tmp_path, "2026-12-01_21-30-00", guild_id=111, channel_id=6, campaign="x"
    )
    assert sessions.read_meta(f).key == "x/2026-12-01"


def test_ids_shared_by_sessions_once_grouped_as_one_are_split(tmp_path):
    """Recordings keyed by server before 5p3 share the id of what was one
    session; the oldest session keeps it, the other gets a new one."""
    a1 = _table_rec(
        tmp_path,
        "2026-12-01_19-00-00",
        guild_id=111,
        channel_id=5,
        session_id="AAAA-AAAA",
    )
    b1 = _table_rec(
        tmp_path,
        "2026-12-01_19-30-00",
        guild_id=111,
        channel_id=6,
        session_id="AAAA-AAAA",
    )
    a2 = _table_rec(
        tmp_path,
        "2026-12-01_20-00-00",
        guild_id=111,
        channel_id=5,
        session_id="AAAA-AAAA",
    )
    b2 = _table_rec(
        tmp_path,
        "2026-12-01_20-30-00",
        guild_id=111,
        channel_id=6,
        session_id="AAAA-AAAA",
    )
    sessions.split_shared_ids(tmp_path)
    ids = {p: sessions.read_meta(p).session_id for p in (a1, a2, b1, b2)}
    assert ids[a1] == ids[a2] == "AAAA-AAAA"
    assert ids[b1] == ids[b2] != "AAAA-AAAA"
    assert sessions.find_by_session_id(tmp_path, "AAAA-AAAA") == a2
    sessions.split_shared_ids(tmp_path)  # settled: nothing changes
    assert {p: sessions.read_meta(p).session_id for p in ids} == ids


def test_ensure_session_id_gives_up_an_id_an_older_session_holds(tmp_path):
    _table_rec(
        tmp_path,
        "2026-12-01_19-00-00",
        guild_id=111,
        channel_id=5,
        session_id="AAAA-AAAA",
    )
    b = _table_rec(
        tmp_path,
        "2026-12-01_19-30-00",
        guild_id=111,
        channel_id=6,
        session_id="AAAA-AAAA",
    )
    sid = sessions.ensure_session_id(b)
    assert sid and sid != "AAAA-AAAA"
    assert sessions.read_meta(b).session_id == sid


def test_carrying_on_a_channel_keyed_session_from_another_channel(tmp_path):
    earlier = sessions.SessionMeta(
        session_day="2026-12-01",
        guild_id=111,
        channel_id=5,
        channel="Table A",
        session_id="AAAA-AAAA",
    )
    new = sessions.SessionMeta(session_day="2026-12-02", guild_id=111, channel_id=6)
    sessions.continued_meta(new, earlier)
    assert new.key == earlier.key and new.session_id == "AAAA-AAAA"


def test_latest_for_guild_can_be_held_to_one_table(tmp_path):
    a = _table_rec(tmp_path, "2026-12-01_19-00-00", guild_id=111, group="noah-gm")
    b = _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=111, group="side-table")
    assert sessions.latest_for_guild(111, tmp_path) == b
    assert sessions.latest_for_guild(111, tmp_path, ("group", "noah-gm")) == a
    assert sessions.latest_for_guild(111, tmp_path, ("group", "nobody")) is None
    # no library to tell them apart: several tables in the server fail closed
    assert sessions.caller_table(111, 999, tmp_path) is None
    assert sessions.caller_table(111, None, tmp_path) is None


def test_with_no_library_a_one_table_server_still_finds_its_session(tmp_path):
    _table_rec(tmp_path, "2026-12-01_19-00-00", guild_id=111, group="noah-gm")
    b = _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=111, group="noah-gm")
    table = sessions.caller_table(111, 999, tmp_path)
    assert table == ("group", "noah-gm")
    assert sessions.latest_for_guild(111, tmp_path, table) == b


def test_channel_group_counts_only_channel_bindings(lib):
    assert lib.channel_group(999) == "side-table"
    assert lib.channel_group(5) is None  # noah-gm is bound to the server
    assert lib.channel_group(None) is None


def test_the_latest_session_is_the_callers_tables(lib, tmp_path, monkeypatch):
    """/summary, /ask, /recap, /transcript and /generate_pdf with no id: in
    a channel bound to a group, never another table's session."""
    from types import SimpleNamespace

    from src.bot.volo_bot import VoloBot

    monkeypatch.setenv("LIBRARY_DIR", str(lib.root))
    monkeypatch.chdir(tmp_path)
    t = tmp_path / "transcripts"
    t.mkdir()
    side = _table_rec(t, "2026-12-01_19-00-00", guild_id=111, group="side-table")
    main_table = _table_rec(t, "2026-12-01_20-00-00", guild_id=111, group="noah-gm")
    bot = SimpleNamespace(guild_last_session_file={111: str(main_table)})
    assert VoloBot.session_file_for_export(bot, 111, 999) == str(side)
    # a channel no group lists, or a DM: the server-wide table's session,
    # never the channel-bound side table's
    assert VoloBot.session_file_for_export(bot, 111, 5) == str(main_table)
    assert VoloBot.session_file_for_export(bot, 111) == str(main_table)
    newer_side = _table_rec(t, "2026-12-01_21-00-00", guild_id=111, group="side-table")
    bot = SimpleNamespace(guild_last_session_file={111: str(newer_side)})
    assert VoloBot.session_file_for_export(bot, 111, 5) == str(main_table)
    assert VoloBot.session_file_for_export(bot, 111, 999) == str(newer_side)


def test_with_no_readable_library_several_tables_fail_closed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.bot.volo_bot import VoloBot

    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path / "no-library"))
    monkeypatch.chdir(tmp_path)
    t = tmp_path / "transcripts"
    t.mkdir()
    _table_rec(t, "2026-12-01_19-00-00", guild_id=111, group="side-table")
    _table_rec(t, "2026-12-01_20-00-00", guild_id=111, group="noah-gm")
    bot = SimpleNamespace(guild_last_session_file={})
    assert VoloBot.session_file_for_export(bot, 111, 999) is None


def test_a_group_less_recording_in_a_bound_channel_is_that_tables(lib, tmp_path):
    """A recording made in side-table's channel before the group was set
    up carries no group, but it is still that table's."""
    a = _table_rec(tmp_path, "2026-12-01_19-00-00", guild_id=111, group="noah-gm")
    b = _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=111, channel_id=999)
    assert sessions.table_of(sessions.read_meta(b), lib) == ("group", "side-table")
    elsewhere = sessions.caller_table(111, 5, tmp_path, lib)
    assert elsewhere == ("group", "noah-gm")
    assert sessions.latest_for_guild(111, tmp_path, elsewhere, lib) == a
    own = sessions.caller_table(111, 999, tmp_path, lib)
    assert sessions.latest_for_guild(111, tmp_path, own, lib) == b


def test_tables_without_a_group_are_told_apart_by_channel(tmp_path):
    _table_rec(tmp_path, "2026-12-01_19-00-00", guild_id=111, channel_id=5)
    _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=111, channel_id=6)
    assert len(sessions.guild_tables(111, tmp_path)) == 2
    assert sessions.caller_table(111, 5, tmp_path) == ("channel", 5)
    assert sessions.caller_table(111, 7, tmp_path) is None


def test_in_an_unbound_server_a_group_tagged_table_is_found_by_its_channel(
    lib, tmp_path
):
    """Server 222 binds no group. Table 1 picked a noah-gm campaign on the
    Live page in voice channel 5; table 2 records untagged in channel 6
    (roborev #9158). Each gets its own channel's session, and from a text
    channel which table is meant cannot be told."""
    b = _table_rec(
        tmp_path, "2026-12-01_19-30-00", guild_id=222, channel_id=5, group="noah-gm"
    )
    c = _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=222, channel_id=6)
    mine = sessions.caller_table(222, 5, tmp_path, lib)
    assert mine == ("group", "noah-gm")
    assert sessions.latest_for_guild(222, tmp_path, mine, lib) == b
    theirs = sessions.caller_table(222, 6, tmp_path, lib)
    assert sessions.latest_for_guild(222, tmp_path, theirs, lib) == c
    assert sessions.caller_table(222, 7, tmp_path, lib) is None
    # with no readable library which groups are bound to their own
    # channels cannot be told, so a group's tag is not trusted by channel:
    # several tables fail closed, as everywhere else without one
    assert sessions.caller_table(222, 5, tmp_path) is None
    assert sessions.caller_table(222, 7, tmp_path) is None
    assert sessions.latest_for_guild(222, tmp_path, ("channel", 6)) == c
    assert sessions.caller_table(222, 6, tmp_path) == ("channel", 6)


def test_a_group_bound_to_its_own_channels_is_never_reached_from_another(lib, tmp_path):
    """side-table is bound to channel 999. Its recordings made in channel 5
    of server 222, which binds nothing, are not the session of whoever sits
    in channel 5 or types in a text channel there, and they are not left
    out of the count: channel 6's table is no longer the server's only one
    (roborev #9158)."""
    _table_rec(
        tmp_path, "2026-12-01_19-00-00", guild_id=222, channel_id=5, group="side-table"
    )
    c = _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=222, channel_id=6)
    assert sessions.caller_table(222, 5, tmp_path, lib) is None
    assert sessions.caller_table(222, 7, tmp_path, lib) is None
    own = sessions.caller_table(222, 6, tmp_path, lib)
    assert sessions.latest_for_guild(222, tmp_path, own, lib) == c
    # its only table, but bound to channels it is not in: still nothing
    assert sessions.caller_table(333, 7, tmp_path, lib) is None
    _table_rec(
        tmp_path, "2026-12-01_21-00-00", guild_id=333, channel_id=5, group="side-table"
    )
    assert sessions.caller_table(333, 7, tmp_path, lib) is None
    # a group bound to the whole server elsewhere is an ordinary table here
    _table_rec(
        tmp_path, "2026-12-01_21-30-00", guild_id=444, channel_id=5, group="noah-gm"
    )
    assert sessions.caller_table(444, 7, tmp_path, lib) == ("group", "noah-gm")
    # and alone in its server with no readable library, still that server's
    assert sessions.caller_table(444, 5, tmp_path) == ("group", "noah-gm")


def test_a_recording_that_cannot_be_placed_counts_as_another_table(lib, tmp_path):
    """Made in side-table's channel 999 but tagged noah-gm by the bot, so
    whose it is cannot be told: the server is not taken to have only
    channel 6's table."""
    _table_rec(
        tmp_path, "2026-12-01_19-00-00", guild_id=555, channel_id=999, group="noah-gm"
    )
    _table_rec(tmp_path, "2026-12-01_20-00-00", guild_id=555, channel_id=6)
    assert sessions.caller_table(555, 7, tmp_path, lib) is None
    assert sessions.caller_table(555, 6, tmp_path, lib) == ("channel", 6)


def test_a_cached_recording_that_cannot_be_placed_is_skipped(
    lib, tmp_path, monkeypatch
):
    """This process's last recording, its tag unreadable: in a scoped
    lookup it is not trusted, and with no library a two-table server is
    refused even when that recording is cached."""
    from types import SimpleNamespace

    from src.bot.volo_bot import VoloBot

    monkeypatch.setenv("LIBRARY_DIR", str(lib.root))
    monkeypatch.chdir(tmp_path)
    t = tmp_path / "transcripts"
    t.mkdir()
    side = _table_rec(t, "2026-12-01_19-00-00", guild_id=111, group="side-table")
    lost = t / "2026-12-01_21-00-00.txt"
    lost.write_text("[21:00:00] A (B) [1]: hi\n", encoding="utf-8")  # no tag
    bot = SimpleNamespace(guild_last_session_file={111: str(lost)})
    assert VoloBot.session_file_for_export(bot, 111, 999) == str(side)
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path / "no-library"))
    _table_rec(t, "2026-12-01_20-00-00", guild_id=111, group="noah-gm")
    bot = SimpleNamespace(guild_last_session_file={111: str(side)})
    assert VoloBot.session_file_for_export(bot, 111, 999) is None


def _export(monkeypatch, root, library_dir, cache=None):
    """``VoloBot.session_file_for_export`` run in ``root`` (its transcripts
    under ``root/transcripts``) with the library in ``library_dir``."""
    from types import SimpleNamespace

    from src.bot.volo_bot import VoloBot

    monkeypatch.setenv("LIBRARY_DIR", str(library_dir))
    monkeypatch.chdir(root)
    bot = SimpleNamespace(guild_last_session_file=dict(cache or {}))
    return lambda guild, channel=None: VoloBot.session_file_for_export(
        bot, guild, channel
    )


def test_a_malformed_library_trusts_no_group_tag_by_channel(tmp_path, monkeypatch):
    """library.load never raises, so a library.yml that does not parse
    loads as an empty library, not None. side-table's binding to channel
    999 is then unknown: its recording in channel 5 is not handed to
    whoever sits there while channel 6's table also recorded."""
    broken = tmp_path / "broken-library"
    broken.mkdir()
    (broken / "library.yml").write_text("groups: [unclosed\n", encoding="utf-8")
    t = tmp_path / "transcripts"
    t.mkdir()
    _table_rec(
        t, "2026-12-01_19-00-00", guild_id=222, channel_id=999, group="side-table"
    )
    side = _table_rec(
        t, "2026-12-01_19-30-00", guild_id=222, channel_id=5, group="side-table"
    )
    other = _table_rec(t, "2026-12-01_20-00-00", guild_id=222, channel_id=6)
    export = _export(monkeypatch, tmp_path, broken, {222: str(side)})
    assert export(222, 5) is None
    assert export(222, 6) == str(other)
    # nor with no library.yml at all, which loads empty too
    lib = library.load(tmp_path / "no-library")
    assert sessions.caller_table(222, 5, t, lib) is None


def test_where_no_group_is_bound_each_table_gets_its_own_channels_session(
    lib, tmp_path, monkeypatch
):
    """Server 222 has no group in the library: its tables are its voice
    channels. Sitting in one, never the other's newer session; from a
    channel no table recorded in, fail closed while there are two."""
    t = tmp_path / "transcripts"
    t.mkdir()
    a = _table_rec(t, "2026-12-01_19-00-00", guild_id=222, channel_id=5)
    b = _table_rec(t, "2026-12-01_20-00-00", guild_id=222, channel_id=6)
    export = _export(monkeypatch, tmp_path, lib.root, {222: str(b)})
    assert export(222, 5) == str(a)
    assert export(222, 6) == str(b)
    assert export(222, 7) is None  # a text channel: which table is meant?
    assert export(222) is None
    # one table on the server: found from anywhere
    c = _table_rec(t, "2026-12-01_21-00-00", guild_id=333, channel_id=8)
    assert export(333, 7) == str(c)
    assert export(333) == str(c)


def test_a_live_recording_nobody_has_spoken_in_counts_as_its_tables(
    lib, tmp_path, monkeypatch
):
    t = tmp_path / "transcripts"
    t.mkdir()
    _table_rec(t, "2026-12-01_19-00-00", guild_id=222, channel_id=6)
    fresh = t / "2026-12-01_20-00-00.txt"  # only its .meta.json so far
    sessions.write_meta(
        fresh,
        sessions.SessionMeta(session_day="2026-12-01", guild_id=222, channel_id=5),
    )
    export = _export(monkeypatch, tmp_path, lib.root, {222: str(fresh)})
    assert export(222, 5) == str(fresh)
    assert export(222, 7) is None  # two tables now, not the live one by default


def test_a_recording_in_a_bound_channel_tagged_for_another_group(
    lib, tmp_path, monkeypatch
):
    """Made in side-table's channel 999 but auto-tagged noah-gm (before the
    channel was bound): it cannot be placed, so neither table gets it as
    its latest. Retagged on the dashboard, the tag is the owner's choice."""
    t = tmp_path / "transcripts"
    t.mkdir()
    own = _table_rec(t, "2026-12-01_19-00-00", guild_id=111, group="noah-gm")
    stray = _table_rec(
        t, "2026-12-01_20-00-00", guild_id=111, channel_id=999, group="noah-gm"
    )
    export = _export(monkeypatch, tmp_path, lib.root, {111: str(stray)})
    assert export(111, 5) == str(own)
    assert export(111) == str(own)
    assert export(111, 999) is None
    meta = sessions.read_meta(stray)
    meta.source = "manual"
    sessions.write_meta(stray, meta)
    assert export(111, 5) == str(stray)
    assert export(111, 999) is None


def test_a_dropped_group_in_a_bound_channel_is_that_channels(
    lib, tmp_path, monkeypatch
):
    t = tmp_path / "transcripts"
    t.mkdir()
    own = _table_rec(t, "2026-12-01_19-00-00", guild_id=111, group="noah-gm")
    old = _table_rec(
        t, "2026-12-01_20-00-00", guild_id=111, channel_id=999, group="retired"
    )
    export = _export(monkeypatch, tmp_path, lib.root)
    assert export(111, 5) == str(own)  # not the side table's, whatever it says
    assert export(111, 999) == str(old)  # made in its channel: the side table's


def test_a_session_carried_on_from_another_channel_before_5p3_stays_one(tmp_path):
    """/scribe session_id: used to copy only campaign, group, game, day and
    id, so a recording carried on from another voice channel kept its own
    channel. Keyed by channel since 5p3, it would be split from the session
    the GM joined it to; it takes that session's channel back instead
    (roborev #9132). The transcript page settles one recording on its own,
    so both paths do it."""
    for settle in ("split", "ensure"):
        d = tmp_path / settle
        d.mkdir()
        first = _table_rec(
            d,
            "2026-12-01_19-00-00",
            guild_id=111,
            channel_id=5,
            channel="Table",
            session_id="AAAA-AAAA",
        )
        carried = _table_rec(
            d,
            "2026-12-01_21-00-00",
            guild_id=111,
            channel_id=6,
            channel="Overflow",
            session_id="AAAA-AAAA",
            source="continued",
        )
        if settle == "split":
            sessions.split_shared_ids(d)
        else:
            assert sessions.ensure_session_id(carried) == "AAAA-AAAA"
        meta = sessions.read_meta(carried)
        assert meta.session_id == "AAAA-AAAA", settle
        assert meta.key == sessions.read_meta(first).key, settle
        assert sessions.session_files(first) == [first, carried], settle


def test_a_carried_on_recording_stays_when_its_table_cannot_be_told(tmp_path):
    """Tables A (channel 5) and B (channel 6) once shared an id as one
    server-keyed session; B then carried its session on from channel 6.
    Moving that recording to the oldest recording's channel would put B's
    talk in A's session: when its own channel already holds the id, or the
    id spans several tables, it stays where it was recorded."""
    _table_rec(
        tmp_path,
        "2026-12-01_19-00-00",
        guild_id=111,
        channel_id=5,
        session_id="AAAA-AAAA",
    )
    b = _table_rec(
        tmp_path,
        "2026-12-01_19-30-00",
        guild_id=111,
        channel_id=6,
        session_id="AAAA-AAAA",
    )
    carried = _table_rec(
        tmp_path,
        "2026-12-01_21-00-00",
        guild_id=111,
        channel_id=6,
        session_id="AAAA-AAAA",
        source="continued",
    )
    sessions.split_shared_ids(tmp_path)
    assert sessions.read_meta(carried).channel_id == 6
    assert sessions.read_meta(carried).session_id == sessions.read_meta(b).session_id
    assert sessions.session_files(b) == [b, carried]
    # an id held by two other tables: no way to tell which, so it stays
    d = tmp_path / "two"
    d.mkdir()
    for stamp, ch in (("2026-12-01_19-00-00", 5), ("2026-12-01_19-30-00", 7)):
        _table_rec(d, stamp, guild_id=111, channel_id=ch, session_id="BBBB-BBBB")
    lone = _table_rec(
        d,
        "2026-12-01_21-00-00",
        guild_id=111,
        channel_id=6,
        session_id="BBBB-BBBB",
        source="continued",
    )
    sessions.split_shared_ids(d)
    assert sessions.read_meta(lone).channel_id == 6
