"""Session summaries posted in Discord (discord-transcript-bot-qef).

Two ways in, one path through:

* ``/summary session_id:<id>``: the id is a random code on the session's
  tag that only the dashboard shows (``sessions.ensure_session_id``), so
  only someone with dashboard access can pick an arbitrary session.
* ``/summary`` with no id: this server's most recent session, resolved
  like ``/ask``, ``/recap`` and ``/transcript`` (discord-transcript-bot-cpc).
  The reply names the session it picked (:func:`latest_notice`), so nobody
  mistakes it for another night.
* ``/disconnect summary:True``: summarises the session the bot just
  recorded in that server.

Either way one model call (src/recaps.py) writes three parts into the
session's recap file: TOPICS, a short in-world SUMMARY in the game's voice,
and the plain RECAP. Discord gets only the summary, always as one message:
private to the caller of ``/summary`` unless ``public: True``, public for
``/disconnect``. ``/ask`` reads only the plain recap, before the transcript.
A session whose saved recap has a summary is answered from the cache, with
no model call, unless a refresh is asked for.

Everything here is plain, blocking Python with no Discord objects, so it is
unit-tested; main.py only defers, calls :func:`summarise` in a thread and
posts :func:`messages`.
"""

import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src import recaps, sessions

NOT_FOUND = (
    "No session with that id on this server. The id is on the dashboard's "
    "Transcripts page."
)
STILL_RECORDING = (
    "That session is still being recorded. Use `/stop` (or `/disconnect`) first."
)
NOTHING_RECORDED = "Nothing was recorded this time, so there is no summary to write."
NO_SESSION_YET = (
    "This server has no recorded session yet, so there is no summary to write."
)
NOTHING_SAID = "Nothing was transcribed in that session, so there is no summary."
EMPTY_ANSWER = "The model returned an empty answer, so there is no summary. Try again."
ALREADY_RUNNING = "A summary of that session is already being written."
NO_SUMMARY = (
    "The model's answer was missing a section, so there is no summary to "
    "show. Try again with `refresh: True`."
)


class SummaryError(Exception):
    """The summary cannot be made; ``user_message`` is ready for Discord."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


@dataclass
class Summary:
    recap: recaps.Recap
    files: list
    meta: object  # sessions.SessionMeta
    # False when an existing recap was reused (no model call).
    generated: bool = True


# One summary per session at a time in this process: a second request
# while the first is still reading the transcript would pay for it twice.
_running = set()
_running_lock = threading.Lock()


def owner_guilds(meta, lib) -> set:
    """The Discord servers a session belongs to: the one it was recorded
    in, or, for a recording tagged by hand with no server on it, the
    servers its group is bound to in library.yml. Empty when neither is
    known."""
    if meta.guild_id is not None:
        return {int(meta.guild_id)}
    group = lib.groups.get(meta.group) if (lib and meta.group) else None
    out = set()
    for g in getattr(group, "discord_guilds", None) or []:
        try:
            out.add(int(g))
        except (TypeError, ValueError):
            continue
    return out


def find(transcripts_dir, session_id, guild_id, lib=None) -> Path:
    """The recording ``session_id`` names, for a command run in
    ``guild_id``. Fails closed: the session must be known to belong to
    that server (:func:`owner_guilds`), and one that belongs to another
    server, or to none we can tell, is reported exactly like an unknown
    id. The bot serves several tables, and one must not post another's
    summary."""
    path = sessions.find_by_session_id(transcripts_dir, session_id)
    meta = sessions.read_meta(path) if path else None
    if meta is None or guild_id is None:
        raise SummaryError(NOT_FOUND)
    if lib is None:
        from src import library

        lib = library.load()
    if int(guild_id) not in owner_guilds(meta, lib):
        raise SummaryError(NOT_FOUND)
    return path


def _includes_live(meta, files, recording) -> bool:
    """Whether a recording being written now belongs to this session. A
    live recording has no .txt until its first line is transcribed (after
    /stop then /scribe, or a voice-recovery restart), so it is matched by
    the tag /scribe wrote for it, not only by name
    (discord-transcript-bot-zpz)."""
    names = {f.name for f in files}
    for live in recording:
        if not live:
            continue
        live = Path(live)
        if live.name in names:
            return True
        # recording paths may be relative to the bot's working directory
        tag = sessions.read_meta(files[0].parent / live.name)
        if tag is not None and sessions.same_night(meta, tag):
            return True
    return False


def summarise(path, lib, *, recording=(), refresh=False, ask=None) -> Summary:
    """The summary of the session ``path`` belongs to. Blocking: one model
    call unless a recap is cached. ``recording`` is the files being written
    right now; a session that includes one is refused. Raises
    :class:`SummaryError`, the provider's ``AskFailed``/``AskBlocked``, or
    ``OSError`` when the recap file cannot be written."""
    meta = sessions.read_meta(path)
    if meta is None:
        raise SummaryError(NOTHING_RECORDED)
    # The night as /ask groups it, which is what the recap is checked against.
    files = sessions.story_night_files(path)
    if _includes_live(meta, files, recording):
        raise SummaryError(STILL_RECORDING)
    if not refresh:
        cached = recaps.load(files)
        # A recap from before summaries existed has nothing to post.
        if cached is not None and cached.summary:
            return Summary(cached, files, meta, generated=False)
    key = str(recaps.recap_path(files))
    with _running_lock:
        if key in _running:
            raise SummaryError(ALREADY_RUNNING)
        _running.add(key)
    try:
        recap = recaps.generate(
            files,
            header=sessions.header_text(lib, meta, len(files)),
            style=recaps.summary_style(lib, meta),
            lib=lib,
            ask=ask,
        )
        if not recap.summary:
            raise SummaryError(NO_SUMMARY)
    except recaps.NoRecapSection as e:
        raise SummaryError(NO_SUMMARY) from e
    except recaps.NothingTranscribed as e:  # also a tag with no .txt
        raise SummaryError(NOTHING_SAID) from e
    except recaps.RecapError as e:
        raise SummaryError(EMPTY_ANSWER) from e
    finally:
        with _running_lock:
            _running.discard(key)
    return Summary(recap, files, meta, generated=True)


def session_label(lib, meta) -> str:
    """``"Return to Night City, Tuesday, October 13, 2026"``, or just the
    day for a session with no campaign. Never the session id."""
    try:
        day = datetime.strptime(meta.session_day, "%Y-%m-%d").strftime("%A, %B %-d, %Y")
    except (TypeError, ValueError):
        day = str(meta.session_day)
    campaign = lib.name("campaign", meta.campaign) if meta.campaign else None
    return f"{campaign}, {day}" if campaign else day


def title(lib, meta) -> str:
    return f"**Session summary: {session_label(lib, meta)}**"


def latest_notice(lib, path) -> str:
    """What ``/summary`` with no id says first: that it took this server's
    most recent session, which one that is, and how to pick another. The
    session id is never in it (only the dashboard shows it)."""
    meta = sessions.read_meta(path)
    which = f"**{session_label(lib, meta)}**" if meta else "the newest recording"
    return (
        f"No session id given, so this is this server's most recent session: "
        f"{which}. For a different session, run `/summary` with its id from "
        f"the dashboard."
    )


def fit(text: str, limit: int) -> str:
    """``text`` within ``limit`` characters, cut at the end of a sentence
    (else a word) when it runs over. The model is told the budget; this is
    the guarantee that the post is one Discord message."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = max(head.rfind(". "), head.rfind(".\n"), head.rfind("! "), head.rfind("? "))
    if cut >= limit // 2:
        return head[: cut + 1].rstrip()
    cut = head.rfind(" ", 0, limit - 1)
    return head[: cut if cut > 0 else limit - 1].rstrip() + "…"


def split_rewards(text: str):
    """``(story, rewards)``: the summary without its closing
    ``Rewards:`` line, and that line's content ('' when there is none).
    Markdown dressing such as ``**Rewards:**`` is allowed. Only that one
    line counts, as the prompt asks: rewards laid out any other way (a
    heading with a list under it) stay in the story, unbolded
    (discord-transcript-bot-9zp)."""
    lines = (text or "").strip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if not lines[i].strip():
            continue
        found = recaps.rewards_in(lines[i])
        if found:
            return "\n".join(lines[:i]).strip(), found.strip()
        break
    return (text or "").strip(), ""


def messages(lib, summary: Summary, limit: int = 2000) -> list:
    """What to post: always exactly one Discord message, the title and the
    short in-world summary. A closing Rewards line is kept whole and in
    bold, and the story is what gets trimmed when the model overruns: the
    rewards are what the players need to remember. The session id is
    never in it."""
    head = title(lib, summary.meta)
    story, rewards = split_rewards(summary.recap.summary)
    room = limit - len(head) - 2
    if rewards:
        line = f"**{recaps.REWARDS_LABEL}** {rewards}"
        # A rewards line that would crowd out the story is trimmed with it.
        if len(line) <= room // 2:
            return [head + "\n\n" + fit(story, room - len(line) - 2) + "\n\n" + line]
    return [head + "\n\n" + fit(summary.recap.summary, room)]
