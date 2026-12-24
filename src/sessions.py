"""Session tagging: which group, game, campaign and game night a recording
belongs to (discord-transcript-bot-157).

Each transcript ``transcripts/<ts>.txt`` gets a sidecar
``transcripts/<ts>.meta.json`` written when /scribe starts. Recordings that
share a campaign and a *session day* are one session, so restarting the
bot mid-game splits the transcript into files but not the session: /ask
and the dashboard read them back as one.

The session day is the local date with a cutoff (``SESSION_DAY_CUTOFF_HOUR``,
default 6): a restart at 00:40 still belongs to the night it started.
"""

import json
import logging
import hmac
import os
import re
import secrets
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SCHEMA = 1
_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$")
# Between two recordings of one session. Neutral on purpose: a planned /stop
# and /scribe session_id, a break at the table and a crash all look the same,
# and "restarted" made summaries report a crash (discord-transcript-bot-3ob).
RESTART_MARK = "--- recording resumed at {time} ---"
# The header's explanation of that line, for the answering model only (its
# own header line, which the GM check does not read).
BREAK_NOTE = (
    "a '--- recording resumed at ---' line marks where the recording stopped "
    "and started again (a break, a /stop or a restart), not something that "
    "happened in the game"
)


def cutoff_hour() -> int:
    try:
        return max(0, min(23, int(os.getenv("SESSION_DAY_CUTOFF_HOUR", "6"))))
    except ValueError:
        return 6


def session_day(when: datetime) -> str:
    """Local date of the game night ``when`` falls in (cutoff-aware)."""
    if when.hour < cutoff_hour():
        when = when - timedelta(days=1)
    return when.strftime("%Y-%m-%d")


def started_at_from_name(path) -> Optional[datetime]:
    m = _STAMP.match(Path(path).stem)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S")


@dataclass
class SessionMeta:
    session_day: str
    group: Optional[str] = None
    game: Optional[str] = None
    campaign: Optional[str] = None
    guild_id: Optional[int] = None
    guild: Optional[str] = None
    channel_id: Optional[int] = None
    channel: Optional[str] = None
    started_at: Optional[str] = None
    # "auto" = resolved from library.yml at /scribe; "manual" = set by
    # scripts/tag_session.py. Informational only.
    source: str = "auto"
    # A random code shared by every recording of the session, shown only on
    # the dashboard. Discord's /summary asks for it, so only someone with
    # dashboard access can run that command (discord-transcript-bot-qef).
    session_id: Optional[str] = None
    schema: int = SCHEMA

    @property
    def key(self) -> str:
        """Recordings with equal keys are one session. Without a campaign,
        the table is the group, else the voice channel, else the server:
        keyed by server alone, two tables of one server that recorded on
        the same day without a campaign became one session, with one id
        and joined transcripts (discord-transcript-bot-5p3)."""
        if self.campaign:
            owner = self.campaign
        elif self.group:
            owner = f"group-{self.group}"
        elif self.guild_id and self.channel_id:
            owner = f"guild-{self.guild_id}-channel-{self.channel_id}"
        elif self.guild_id:
            owner = f"guild-{self.guild_id}"
        else:
            owner = "untagged"
        return f"{owner}/{self.session_day}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SessionMeta":
        known = {k: data.get(k) for k in cls.__dataclass_fields__ if k in data}
        if not known.get("session_day"):
            raise ValueError("session_day missing")
        return cls(**known)


def meta_path(transcript_path) -> Path:
    p = Path(transcript_path)
    return p.with_name(p.stem + ".meta.json")


def build_meta(
    lib,
    *,
    guild_id=None,
    guild=None,
    channel_id=None,
    channel=None,
    started_at: Optional[datetime] = None,
    group=None,
    campaign=None,
    source="auto",
) -> SessionMeta:
    """Tag a recording. ``group``/``campaign`` override the library's
    resolution (used by the retag script)."""
    started_at = started_at or datetime.now()
    if campaign and not group:
        c = lib.campaigns.get(campaign)
        group = c.group if c else None
    if not (group or campaign):
        group, campaign = lib.resolve(guild_id, channel_id)
    return SessionMeta(
        session_day=session_day(started_at),
        group=group,
        game=lib.game_for(campaign),
        campaign=campaign,
        guild_id=int(guild_id) if guild_id is not None else None,
        guild=guild,
        channel_id=int(channel_id) if channel_id is not None else None,
        channel=channel,
        started_at=started_at.isoformat(timespec="seconds"),
        source=source,
    )


def default_tag(lib, guild_id=None, channel_id=None, transcripts_dir=None):
    """``(group_id, campaign_id)`` a new recording should start with
    (discord-transcript-bot-5bd): the campaign most recently used in this
    Discord server, so picking a campaign once (dashboard, retag) carries
    forward, else the library's binding (the group's ``active_campaign``).

    "Most recently used" is the newest recording here with a campaign the
    library still has. It must be this table's: when the library binds the
    server or channel to a group, another group's campaign is skipped (two
    tables can share a server by channel); when it binds nothing, only a
    recording made in the same voice channel counts. Never raises."""
    group, campaign = lib.resolve(guild_id, channel_id)
    if guild_id is None or transcripts_dir is None:
        return group, campaign
    try:
        recordings = sorted(Path(transcripts_dir).glob("*.txt"), reverse=True)
    except OSError:
        return group, campaign
    for txt in recordings:
        m = read_meta(txt)
        if m is None or m.guild_id != int(guild_id) or not m.campaign:
            continue
        c = lib.campaigns.get(m.campaign)
        if c is None:
            continue
        owner = c.group or m.group
        if group:
            if owner and owner != group:
                continue
            # No group on the campaign or the recording: go by where it
            # was recorded, so a table bound to the server does not pick
            # up one played in another table's channel (roborev #7125).
            if not owner and lib.resolve(guild_id, m.channel_id)[0] != group:
                continue
        elif channel_id is None or m.channel_id != int(channel_id):
            continue
        return owner or group, m.campaign
    return group, campaign


def write_meta(transcript_path, meta: SessionMeta) -> Path:
    path = meta_path(transcript_path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_meta(transcript_path) -> Optional[SessionMeta]:
    path = meta_path(transcript_path)
    try:
        return SessionMeta.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError) as e:
        logger.warning("unreadable session metadata %s: %s", path, e)
        return None


# No 0/O, 1/I/L: the id is read off the dashboard and typed into Discord.
_ID_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
SESSION_ID_LENGTH = 8


def new_session_id() -> str:
    raw = "".join(secrets.choice(_ID_ALPHABET) for _ in range(SESSION_ID_LENGTH))
    return raw[:4] + "-" + raw[4:]


def normalize_session_id(value) -> str:
    """The id as compared: upper case, letters and digits only. NFKC
    first, so full-width characters a phone keyboard may produce become
    ASCII. Any other non-ASCII letter or digit makes it no id at all (''):
    an id never has one, and hmac.compare_digest refuses non-ASCII text,
    which made a typed 'Ä' crash /summary instead of reporting an unknown
    id (discord-transcript-bot-yj6)."""
    text = unicodedata.normalize("NFKC", str(value or "")).upper()
    kept = [c for c in text if c.isalnum()]
    if not all(c.isascii() for c in kept):
        return ""
    return "".join(kept)


def ensure_session_id(transcript_path) -> Optional[str]:
    """The session's id, made on first use and written to every recording
    of the session (the oldest recording's id wins when they differ, e.g.
    after two sessions were merged by retagging). None for an untagged
    recording or when the tag cannot be written. Never raises."""
    target = Path(transcript_path)
    try:
        own = read_meta(target)
        if own is None:
            return None
        own = _rejoin_carried_on(target, own)
        # The sink creates the .txt on the first spoken line, so a brand-new
        # recording has only its tag and session_files does not list it.
        files = [f for f in session_files(target) if f != target] + [target]
        metas = [(f, read_meta(f)) for f in sorted(files)]
        metas = [(f, m) for f, m in metas if m is not None]
        chosen = next((m.session_id for _, m in metas if m.session_id), None)
        if chosen and _id_taken_earlier(target.parent, chosen, own.key, metas[0][0]):
            chosen = None
        chosen = chosen or new_session_id()
        for f, m in metas:
            if m.session_id != chosen:
                m.session_id = chosen
                write_meta(f, m)
        return chosen
    except OSError as e:
        logger.warning("could not store a session id for %s: %s", target, e)
        return None


def _rejoin_carried_on(txt, meta: SessionMeta) -> SessionMeta:
    """A recording ``/scribe session_id:`` carried on from a session with
    no campaign and no group, made in another voice channel before
    :func:`continued_meta` took the channel too (5p3), has a key of its own
    though the GM joined it to that session. It takes back that session's
    channel, so the two stay one session rather than being split (roborev
    #9132), but only when that session can be told: every earlier
    recording with its id is one other table of the same server. When its
    own channel already holds the id, or the id spans several tables (one
    server-keyed session of two tables before 5p3), it stays where it was
    recorded, since moving it could put one table's talk in another's
    session. Returns ``meta``, rewritten when it moved."""
    if meta.source != "continued" or meta.campaign or meta.group:
        return meta
    if not meta.session_id:
        return meta
    earlier = []
    for other_txt in sorted(Path(txt).parent.glob("*.txt")):
        if other_txt.name >= Path(txt).name:
            break
        other = read_meta(other_txt)
        if other is not None and other.session_id == meta.session_id:
            earlier.append(other)
    if len({m.key for m in earlier}) != 1:
        return meta
    other = earlier[0]
    if (
        other.key == meta.key
        or other.campaign
        or other.group
        or other.guild_id != meta.guild_id
    ):
        return meta
    meta.channel_id, meta.channel = other.channel_id, other.channel
    write_meta(txt, meta)
    return meta


def _id_taken_earlier(directory, sid, key, oldest) -> bool:
    """Whether a session other than ``key`` carries ``sid`` and began
    before ``oldest``: two sessions once grouped as one share their id
    until it is settled, and the older one keeps it."""
    for txt in sorted(Path(directory).glob("*.txt")):
        if txt.name >= Path(oldest).name:
            break
        m = read_meta(txt)
        if m is not None and m.session_id == sid and m.key != key:
            return True
    return False


def split_shared_ids(transcripts_dir) -> None:
    """Give each session its own id. Recordings once grouped as one session
    can share an id after the grouping changed (a session without a
    campaign is now told apart by group or voice channel,
    discord-transcript-bot-5p3); the session with the oldest recording
    keeps the id and every other session gets a new one, so an id names
    one table's session again. One pass; never raises."""
    try:
        by_id = {}
        for txt in sorted(Path(transcripts_dir).glob("*.txt")):
            m = read_meta(txt)
            if m is not None and m.session_id:
                m = _rejoin_carried_on(txt, m)
                by_id.setdefault(m.session_id, {}).setdefault(m.key, []).append(txt)
        for keys in by_id.values():
            if len(keys) < 2:
                continue
            ordered = sorted(keys.values(), key=lambda paths: paths[0].name)
            for paths in ordered[1:]:
                fresh = new_session_id()
                for txt in paths:
                    m = read_meta(txt)
                    if m is not None:
                        m.session_id = fresh
                        write_meta(txt, m)
    except OSError as e:
        logger.warning("could not split shared session ids: %s", e)


def continued_meta(meta: SessionMeta, earlier: SessionMeta) -> SessionMeta:
    """``meta`` (a recording that is just starting) made part of the
    session ``earlier`` belongs to: same campaign, group, game, session day
    and session id, so the two have one key and everything that works per
    session (/ask, /summary, the PDF) reads them as one. When it was
    recorded stays its own, and so does where, except when the earlier
    session has no campaign and no group: the voice channel then names the
    table, so it is taken from the earlier session. Used by ``/scribe session_id:``
    to carry on a session after a crash or an update, also past the
    6am cutoff or after the server's default campaign changed
    (discord-transcript-bot-qef)."""
    meta.campaign = earlier.campaign
    meta.group = earlier.group
    meta.game = earlier.game
    meta.session_day = earlier.session_day
    meta.session_id = earlier.session_id
    if not earlier.campaign and not earlier.group:
        # Then the voice channel names the table (SessionMeta.key): carrying
        # the session on from another channel must not split it.
        meta.channel_id = earlier.channel_id
        meta.channel = earlier.channel
    meta.source = "continued"
    return meta


def settle_session_ids(paths, old_ids) -> None:
    """Give recordings that were just re-tagged from scratch (``paths``,
    by scripts/tag_session.py) their session ids back. ``old_ids`` maps a
    path to the id it had. A recording keeps its id, also across a change
    of campaign, so a whole night that is re-tagged keeps the id a GM
    already copied for /summary (roborev #7151, #7152). It gives the id
    up, and takes its new session's, when that session already has one
    from recordings outside ``paths``, or when recordings it left behind
    in its old session still carry the id. Never raises."""
    paths = [Path(p) for p in paths]
    moved = set(paths)
    try:
        everything = (
            [(f, read_meta(f)) for f in sorted(paths[0].parent.glob("*.txt"))]
            if paths
            else []
        )
        for txt in paths:
            meta = read_meta(txt)
            if meta is None:
                continue
            sid = old_ids.get(txt)
            keep = bool(sid)
            for other, m in everything:
                if m is None or other in moved or not m.session_id:
                    continue
                if m.key == meta.key or m.session_id == sid:
                    keep = False  # joined a session with an id / left its own
                    break
            wanted = sid if keep else None
            if meta.session_id != wanted:
                meta.session_id = wanted
                write_meta(txt, meta)
    except OSError as e:
        logger.warning("could not settle session ids: %s", e)
    for txt in paths:
        ensure_session_id(txt)


def find_by_session_id(transcripts_dir, session_id) -> Optional[Path]:
    """The newest recording whose session id is ``session_id`` (dashes,
    spaces and case ignored), or None."""
    wanted = normalize_session_id(session_id)
    if len(wanted) != SESSION_ID_LENGTH:
        return None
    try:
        paths = sorted(Path(transcripts_dir).glob("*.txt"), reverse=True)
    except OSError:
        return None
    for txt in paths:
        meta = read_meta(txt)
        if (
            meta is not None
            and meta.session_id
            and hmac.compare_digest(normalize_session_id(meta.session_id), wanted)
        ):
            return txt
    return None


def session_files(transcript_path) -> list:
    """Every transcript of the same session, oldest first. An untagged
    transcript is a session of one."""
    target = Path(transcript_path)
    meta = read_meta(target)
    if meta is None:
        return [target]
    files = []
    for txt in sorted(target.parent.glob("*.txt")):
        other = read_meta(txt)
        if other is not None and other.key == meta.key:
            files.append(txt)
    return files or [target]


# A tag someone chose on purpose: a retag on the dashboard or by
# scripts/tag_session.py, or a session carried on with /scribe session_id.
DELIBERATE_SOURCES = ("manual", "continued")


def _int_or_none(value):
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def table_of(meta: "SessionMeta", lib=None):
    """The table that made a recording, or None when that cannot be told
    (discord-transcript-bot-5p3). Without a library: its group, else its
    voice channel, else its server (as :attr:`SessionMeta.key` tells
    sessions apart without a campaign; a table keeps its group across
    campaigns). With one, as the library binds tables now: a voice channel
    bound to a group makes the recording that group's when its tag names
    no group or one the library no longer has; a tag naming another group
    of the library settles it only when deliberate (``DELIBERATE_SOURCES``),
    since an automatic one predates the binding, so the recording cannot be
    placed. Made anywhere else with no group, it takes the one group bound
    to its whole server (:meth:`Library.server_group`). A group the library
    does not know is kept there: with no library every tag stays its own
    table, so a server with several still fails closed."""
    channel = _int_or_none(meta.channel_id)
    if meta.channel_id is not None and channel is None:
        return None  # a hand-edited tag with a channel that is not an id
    group = meta.group
    if lib is not None:
        bound = lib.channel_group(channel)
        if bound is not None and group != bound:
            if group not in lib.groups:  # none, or one the library dropped
                group = bound
            elif meta.source not in DELIBERATE_SOURCES:
                return None
        elif group is None:
            group = lib.server_group(_int_or_none(meta.guild_id))
    if group:
        return ("group", group)
    if channel is not None:
        return ("channel", channel)
    return ("server", meta.guild_id)


def _guild_recordings(guild_id, transcripts_dir) -> list:
    """The tags of every recording made in ``guild_id``, oldest first,
    counting one nobody has spoken in yet (it has only its .meta.json)."""
    d = Path(transcripts_dir)
    if guild_id is None or not d.is_dir():
        return []
    out = []
    for m in sorted(d.glob("*.meta.json")):
        meta = read_meta(m.with_name(m.name[: -len(".meta.json")] + ".txt"))
        if meta is not None and meta.guild_id == int(guild_id):
            out.append(meta)
    return out


def guild_tables(guild_id, transcripts_dir, lib=None) -> set:
    """The tables (:func:`table_of`) that recorded in ``guild_id``, counting
    a recording nobody has spoken in yet (it has only its .meta.json); one
    that cannot be placed counts as none."""
    out = {table_of(m, lib) for m in _guild_recordings(guild_id, transcripts_dir)}
    out.discard(None)
    return out


def caller_table(guild_id, channel_id, transcripts_dir, lib=None):
    """The table a command from ``channel_id`` (the caller's voice channel,
    else the channel it was typed in; None from a DM) in ``guild_id``
    means, or None when that cannot be told (discord-transcript-bot-5p3):
    the group bound to that channel, else the one bound to the whole server;
    else, when a table recorded in that channel, the table of the newest
    recording made there, whatever group of the library its tag names
    (roborev #9158);
    else the server's only table. A group bound to its own channels is
    reached only from them: met anywhere else it is counted, so it is
    never mistaken for the server having one table, and never returned
    (one table never gets another's session). With two, which one the
    caller means cannot be told, so it fails closed; a recording that
    cannot be placed counts as a table of its own. A voice channel gives a
    group's table only when the library knows that group; ``lib`` None
    (unreadable): tables are told apart by their tags alone."""
    if guild_id is None:
        return None
    if lib is not None:
        group = lib.channel_group(channel_id) or lib.server_group(guild_id)
        if group:
            return ("group", group)
    private = (
        {("group", g.id) for g in lib.groups.values() if g.discord_channels}
        if lib
        else set()
    )
    known = set(lib.groups) if lib else set()
    recordings = _guild_recordings(guild_id, transcripts_dir)
    channel = _int_or_none(channel_id)
    here = [m for m in recordings if channel and _int_or_none(m.channel_id) == channel]
    if here:
        table = table_of(here[-1], lib)
        if table in private:
            return None
        # A group's tag is taken from the channel only when the library
        # knows the group: unread, empty or dropping it, its binding
        # cannot be checked (library.load never raises).
        if table == ("channel", channel) or (
            table is not None and table[0] == "group" and table[1] in known
        ):
            return table
    # One that cannot be placed counts as another table (None).
    tables = {table_of(m, lib) for m in recordings}
    if len(tables) != 1 or None in tables or tables & private:
        return None
    return tables.pop()


def latest_for_guild(guild_id, transcripts_dir, table=None, lib=None) -> Optional[Path]:
    """The newest recording tagged with ``guild_id`` in ``transcripts_dir``,
    or None; with ``table``, the newest that table made (:func:`table_of`
    with ``lib``). Recording names are timestamps, so name order is time
    order. Lets /generate_pdf find the last session after /stop,
    /disconnect or a bot restart, when no sink is left to ask."""
    d = Path(transcripts_dir)
    if guild_id is None or not d.is_dir():
        return None
    for txt in sorted(d.glob("*.txt"), reverse=True):
        meta = read_meta(txt)
        if meta is None or meta.guild_id != int(guild_id):
            continue
        if table is None or table_of(meta, lib) == table:
            return txt
    return None


def join(files) -> str:
    """Recordings joined oldest first with a ``RESTART_MARK`` line between
    them."""
    parts = []
    for i, f in enumerate(files):
        try:
            body = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not body.strip():
            continue
        if i and parts:
            start = started_at_from_name(f)
            parts.append(
                RESTART_MARK.format(
                    time=start.strftime("%H:%M:%S") if start else f.stem
                )
            )
        parts.append(body.rstrip("\n"))
    return "\n".join(parts) + ("\n" if parts else "")


def session_transcript(transcript_path):
    """``(text, meta, files)``: all of a session's recordings joined in
    order with a ``RESTART_MARK`` line between them. ``meta`` is the target
    file's tag (None when untagged)."""
    files = session_files(transcript_path)
    return join(files), read_meta(transcript_path), files


def describe(lib, meta: Optional[SessionMeta], recordings: int = 1) -> dict:
    """Display fields for one session (names resolved from the library)."""
    if meta is None:
        return {"tagged": False, "recordings": recordings}
    group = lib.groups.get(meta.group) if meta.group else None
    return {
        "tagged": True,
        "key": meta.key,
        "session_day": meta.session_day,
        "game": lib.name("game", meta.game),
        "game_id": meta.game,
        "campaign": lib.name("campaign", meta.campaign),
        "campaign_id": meta.campaign,
        "group": lib.name("group", meta.group),
        "group_id": meta.group,
        "gm": group.gm if group else None,
        "channel": meta.channel,
        "recordings": recordings,
        # Dashboard only: never show it in Discord (it gates /summary).
        "session_id": meta.session_id,
    }


def scribe_line(lib, meta: Optional[SessionMeta]) -> str:
    """What /scribe adds to its reply about the tag (5bd). The campaign
    decides which notes and earlier sessions /ask can read, so a wrong or
    missing one should be seen when recording starts, not at the first
    question."""
    d = describe(lib, meta)
    if not d["tagged"] or not d.get("campaign"):
        return (
            "\nNo campaign is set for this recording, so questions get no "
            "campaign notes or earlier sessions. Pick one on the dashboard's "
            "Live page."
        )
    game = f" ({d['game']})" if d.get("game") else ""
    return (
        f"\nCampaign: **{d['campaign']}**{game}. If that's wrong, change it on "
        "the dashboard's Live page."
    )


def header_text(lib, meta: Optional[SessionMeta], recordings: int = 1) -> str:
    """One line of session context for the /ask prompt; '' when untagged."""
    d = describe(lib, meta, recordings)
    if not d["tagged"]:
        return ""
    bits = []
    if d["game"]:
        bits.append(f"Game: {d['game']}")
    if d["campaign"]:
        bits.append(f"Campaign: {d['campaign']}")
    if d["group"]:
        bits.append(f"Group: {d['group']}" + (f" (GM: {d['gm']})" if d["gm"] else ""))
    bits.append(f"Session: {d['session_day']}")
    if recordings > 1:
        bits.append(f"{recordings} recordings joined")
    line = "SESSION: " + " · ".join(bits)
    if recordings > 1:
        # On its own line, never in the SESSION line: the GM check reads only
        # the first line, and with this note in it the classifier took the
        # fixed summary question for a request about a transcript it could
        # not see and blocked it, 5 runs of 5 (live check, 2026-12-23).
        line += "\nRECORDING: " + BREAK_NOTE[0].upper() + BREAK_NOTE[1:] + "."
    game = lib.games.get(meta.game) if meta.game else None
    if game and game.voice:
        line += "\nSTYLE: " + game.voice
    return line


# "[8:26 PM] Player (Character) [254468368969629697]: text": the Discord id
# is noise to a model and, measured on the 2026-10-20 session, 44% of a
# line's tokens (12,000 characters: 5,805 tokens with ids, 3,225 without).
# The character may hold one level of brackets (discord-transcript-bot-dsq).
_SPEAKER_ID = re.compile(
    r"^(\[[^\]\n]+\] [^\n]*?\((?:[^()\n]|\([^()\n]*\))*\)) \[\d+\]:", re.M
)


def model_text(transcript: str) -> str:
    """The transcript as a model reads it: 12-hour times and no Discord ids.
    The files keep both; only what is sent changes."""
    from src.utils.timefmt import for_model

    return _SPEAKER_ID.sub(r"\1:", for_model(transcript))


# ── earlier sessions (discord-transcript-bot-ij0) ─────────────────────

EARLIER_PREFIX = "session-"
# One earlier session is read whole when the model asks for it. The cap
# (characters, most recent kept) only guards against a runaway file.
EARLIER_MAX_CHARS_ENV = "EARLIER_SESSION_MAX_CHARS"
EARLIER_MAX_CHARS = 400_000
EARLIER_TRIM_MARK = "[... the start of this session is not included ...]"
_SPEAKER = re.compile(r"^\[[^\]\n]+\] ([^\[\n:]+?)(?: \[\d+\])?:", re.M)


def earlier_max_chars() -> int:
    try:
        return max(0, int(os.getenv(EARLIER_MAX_CHARS_ENV, "") or EARLIER_MAX_CHARS))
    except ValueError:
        return EARLIER_MAX_CHARS


def _same_story(a: SessionMeta, b: SessionMeta) -> bool:
    """Whether two recordings belong to the same ongoing game. The same
    campaign when both name one; otherwise the same game *and* the same
    group, so a recording tagged without a campaign still connects but
    never to another table that happens to play the same game: one bot
    serves several groups, and an earlier transcript is that group's."""
    if a.campaign and b.campaign:
        return a.campaign == b.campaign
    return bool(a.game and a.group) and a.game == b.game and a.group == b.group


def earlier_sessions(transcript_path) -> list:
    """``[(session_day, [files])]`` for every session before the one
    ``transcript_path`` belongs to, in the same campaign (or game), oldest
    first. Empty for an untagged recording."""
    target = Path(transcript_path)
    meta = read_meta(target)
    if meta is None:
        return []
    by_day = {}
    for txt in sorted(target.parent.glob("*.txt")):
        other = read_meta(txt)
        if (
            other is not None
            and other.session_day < meta.session_day
            and _same_story(meta, other)
        ):
            by_day.setdefault(other.session_day, []).append(txt)
    return sorted(by_day.items())


def story_night_files(transcript_path) -> list:
    """Every recording of the game night ``transcript_path`` belongs to,
    grouped the way :func:`earlier_sessions` groups it for a later
    recording with the same tag: same session day and ``_same_story``.
    That can be wider than ``session_files`` (same key), e.g. a night
    where one recording names the campaign and another only the game and
    group. Whoever caches something per earlier session (src/recaps.py)
    must use this set, or /ask will not find it (roborev #7146). It always
    includes the recordings with the same key, which matters when none
    names a campaign or a game and group: ``_same_story`` is then False
    even for a recording with itself, and /summary read one recording of
    the session (discord-transcript-bot-60n)."""
    target = Path(transcript_path)
    meta = read_meta(target)
    if meta is None:
        return [target]
    out = []
    for txt in sorted(target.parent.glob("*.txt")):
        other = read_meta(txt)
        if other is not None and same_night(meta, other):
            out.append(txt)
    return out or [target]


def same_night(a: SessionMeta, b: SessionMeta) -> bool:
    """Whether two tagged recordings are one game night, as
    :func:`story_night_files` groups them: the same key, or the same
    session day and ``_same_story``."""
    return a.key == b.key or (a.session_day == b.session_day and _same_story(a, b))


def earlier_session_notes(transcript_path) -> list:
    """Each earlier session as a note the model can read on demand through
    ``read_campaign_notes`` (id ``session-YYYY-MM-DD``, body = that night's
    transcript as the model reads it), preceded by ``recap-YYYY-MM-DD`` when
    a recap of it is cached (discord-transcript-bot-fkj). Only the one-line index entry rides
    along with a question. Never raises: /ask must work without them."""
    try:
        sessions_ = earlier_sessions(transcript_path)
    except OSError as e:
        logger.warning("could not list earlier sessions: %s", e)
        return []
    return session_notes(sessions_)


def campaign_sessions(transcripts_dir, campaign_id) -> list:
    """``[(session_day, [files])]`` for every session of ``campaign_id``,
    oldest first, each night grouped the way /ask groups it
    (:func:`story_night_files`), so its cached recap is found."""
    if not campaign_id:
        return []
    by_day = {}
    try:
        paths = sorted(Path(transcripts_dir).glob("*.txt"))
    except OSError as e:
        logger.warning("could not list the campaign's sessions: %s", e)
        return []
    for txt in paths:
        meta = read_meta(txt)
        if meta is None or meta.campaign != campaign_id:
            continue
        if meta.session_day not in by_day:
            by_day[meta.session_day] = story_night_files(txt)
    return sorted(by_day.items())


def campaign_session_notes(transcripts_dir, campaign_id) -> list:
    """Every session of a campaign as on-demand notes (recap first, then
    the transcript), for questions asked about the campaign as a whole:
    the dashboard's Lore page (discord-transcript-bot-3bx). Only their
    index lines go with a question. Never raises."""
    return session_notes(
        campaign_sessions(transcripts_dir, campaign_id), label="Session"
    )


def session_notes(sessions_, label: str = "Earlier session") -> list:
    """``[(day, files)]`` as notes: ``recap-<day>`` when a recap is cached,
    then ``session-<day>`` with the transcript as the model reads it."""
    from src import recaps
    from src.llm.campaign import RECAP_PREFIX, Note

    notes = []
    cap = earlier_max_chars()
    for day, files in sessions_:
        body = model_text(join(files)).strip()
        if not body:
            continue
        lines = body.count("\n") + 1
        # Recordings from before the roster carry bare Discord ids: not names.
        speakers = dedupe_keep_order(
            s for s in _SPEAKER.findall(body) if not s.strip().isdigit()
        )[:8]
        if cap and len(body) > cap:
            cut = body.find("\n", len(body) - cap)
            body = EARLIER_TRIM_MARK + "\n" + body[cut + 1 :]
        try:
            nice = datetime.strptime(day, "%Y-%m-%d").strftime("%A, %B %-d, %Y")
        except ValueError:
            nice = day
        # A cached recap (src/recaps.py) goes first and is what the model
        # reads first; without one the transcript is the only entry.
        recap = recaps.load(files)
        if recap is not None:
            notes.append(recaps.note(day, nice, recap))
        notes.append(
            Note(
                id=EARLIER_PREFIX + day,
                title=f"{label}, {nice}",
                summary=(
                    f"full transcript of the session played on {nice} "
                    f"(about {lines} lines"
                    + (f"; speakers: {', '.join(speakers)}" if speakers else "")
                    + ")"
                    + (
                        f"; long, read {RECAP_PREFIX}{day} first"
                        if recap is not None
                        else ""
                    )
                ),
                body=body,
                keywords=["earlier session", "last time", "previously"],
            )
        )
    return notes


def dedupe_keep_order(items) -> list:
    seen = set()
    return [i for i in items if not (i in seen or seen.add(i))]


def campaign_header(lib, campaign_id: str) -> str:
    """CAMPAIGN line (+ STYLE) for a notes-only question; '' if unknown."""
    c = lib.campaigns.get(campaign_id)
    if c is None:
        return ""
    group = lib.groups.get(c.group) if c.group else None
    bits = []
    if c.game:
        bits.append(f"Game: {lib.name('game', c.game)}")
    bits.append(f"Campaign: {c.name}")
    if group:
        bits.append(f"Group: {group.name}" + (f" (GM: {group.gm})" if group.gm else ""))
    line = "CAMPAIGN: " + " · ".join(bits)
    game = lib.games.get(c.game) if c.game else None
    if game and game.voice:
        line += "\nSTYLE: " + game.voice
    return line


class TagError(ValueError):
    """A retag request names an id the library does not have."""


def retag(
    transcript_path, lib, *, campaign=None, group=None, game=None, whole_session=True
):
    """Set a recording's (or its whole session's) campaign/group/game.

    A newly chosen id must exist in the library (one the recording already
    carries is kept even if the library has since dropped it); ``None``/""
    clears a field.
    Choosing a campaign fills in its group and game unless those are given
    explicitly; a campaign that names no group, or no game, leaves each
    recording's as it was (the Live picker sends only the campaign, and
    losing them would drop their notes, the GM and the game's voice from
    /ask; roborev #7125, #7135).
    Discord fields and the session day are kept; ``source``
    becomes "manual". Returns the rewritten paths (oldest first)."""
    # An id the recording already carries is not checked: it may have left
    # the hand-edited library since, and refusing it would make every save
    # of the row fail while two fields are stale (roborev #7167). Only a
    # newly chosen id has to exist.
    current = read_meta(transcript_path)
    for kind, value, table in (
        ("campaign", campaign, lib.campaigns),
        ("group", group, lib.groups),
        ("game", game, lib.games),
    ):
        if value and value not in table and value != getattr(current, kind, None):
            raise TagError(f"unknown {kind} '{value}'")
    keep_group = keep_game = False
    c = lib.campaigns.get(campaign) if campaign else None
    if c is not None:
        keep_group = group is None and not c.group
        keep_game = game is None and not c.game
        group = group if group is not None else c.group
        game = game if game is not None else c.game
    targets = (
        session_files(transcript_path) if whole_session else [Path(transcript_path)]
    )
    written = []
    for txt in targets:
        old = read_meta(txt)
        started = started_at_from_name(txt)
        if old is not None:
            meta = old
        else:
            if started is None:
                raise TagError(f"{Path(txt).name} has no timestamp to date it by")
            meta = SessionMeta(
                session_day=session_day(started),
                started_at=started.isoformat(timespec="seconds"),
            )
        before = meta.key
        meta.campaign = campaign or None
        if meta.key != before and not whole_session:
            # One recording moved to another session: it takes that
            # session's id below instead of carrying this one along.
            meta.session_id = None
        if not keep_group:
            meta.group = group or None
        if not keep_game:
            meta.game = game or None
        meta.source = "manual"
        write_meta(txt, meta)
        written.append(Path(txt))
    if written:
        ensure_session_id(written[0])
    return written
