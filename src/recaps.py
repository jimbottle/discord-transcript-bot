"""Cached recaps of finished sessions (discord-transcript-bot-fkj).

`/ask` offers each earlier session of the campaign as a whole transcript
(``sessions.earlier_session_notes``), tens of thousands of tokens a night,
and its index line says only the date, so the model has to read a night to
learn what happened in it. A recap is written once per session, kept beside
the transcripts, and offered as a short note (``recap-YYYY-MM-DD``) whose
index line lists the night's topics; the transcript stays available as the
second step for exact detail.

Storage: ``transcripts/<first recording's stamp>.recap.json`` with the
recap, its topics line, the model that wrote it and a fingerprint (name and
size of every recording of the session). A recap whose fingerprint no
longer matches (a recording was added, deleted, moved to another session
or grew) is ignored. Retagging a whole night changes no file or size, so
its recap still matches and is served, written under the old tag (a
summary in the old game's voice, for example), until it is written again
with ``refresh``. Reading never raises; :func:`generate` is the
one function that calls a model, and nothing calls it on its own
(``scripts/recap_sessions.py`` does).
"""

import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from src import sessions
from src.llm.campaign import RECAP_PREFIX, Note

logger = logging.getLogger(__name__)

SCHEMA = 1
SUFFIX = ".recap.json"
# The topics ride along with every question (the index), so they stay short.
TOPICS_MAX_CHARS = 300
TOPICS_LABEL = "TOPICS:"

SUMMARY_LABEL = "SUMMARY:"
RECAP_LABEL = "RECAP:"
# The summary is posted to Discord as ONE message (2000 characters with its
# title). Models overshoot a stated count by up to a third, so the target
# is well under the ceiling; session_summary trims anything still over.
SUMMARY_TARGET_CHARS = 1200
SUMMARY_MAX_CHARS = 1700
# The summary's last line, when the session gave or took anything that
# matters for character growth (owner's direction, 2026-12-22,
# discord-transcript-bot-9zp). session_summary keeps it whole when a long
# summary is trimmed.
REWARDS_LABEL = "Rewards:"
# What counts, shared by the SUMMARY line, the RECAP list and the rules.
# Injuries count when the game gives them a mechanical effect; story events
# do not (owner's direction, 2026-12-23: the first live run listed an NPC
# being carried off as a reward).
REWARDS_WHAT = (
    "experience in whatever form the game uses (XP, IP or Improvement "
    "Points, levels, milestones), money with its exact amount and currency "
    "(earned, paid out, found, spent or lost), items and gear gained or "
    "lost, injuries and conditions that carry a game effect until they are "
    "healed or treated (in Cyberpunk RED, critical injuries such as a "
    "broken leg; in D&D, exhaustion, a curse or a lingering wound), and "
    "other lasting changes to a character such as new cyberware, skills, "
    "contacts, favours owed or reputation"
)
REWARDS_NOT = (
    "Story events are not rewards: leave out a capture, a kidnapping, a "
    "death or anything else that happened to a character or to anyone "
    "else, unless it left a character with one of those things, such as an "
    "injury with a game effect"
)

QUESTION = (
    "Write up this whole session in three parts, in exactly this layout.\n\n"
    "TOPICS: the people, places, factions, items and events that came up, "
    "comma-separated, most important first, at most 25 entries.\n\n"
    "SUMMARY:\n"
    "For the players, posted to the table's Discord as a single message: aim "
    f"for about {SUMMARY_TARGET_CHARS} characters and never more than "
    f"{SUMMARY_MAX_CHARS}. Only what happened in the game world: what the "
    "characters did, the choices they made, who they dealt with, fights, "
    "deals and discoveries, what they gained or lost, and what happened as "
    "a result. Use character names. Leave out table talk, rules "
    "and dice discussion, clock times, and anything said out of character, "
    "except rewards. "
    "Two or three short paragraphs of prose, no headings, no bullet lists. "
    "Then, if this session gave or took anything that matters for the "
    f"characters' growth, end with one more line that starts with exactly "
    f"'{REWARDS_LABEL}' and lists, for each character (or 'everyone'), "
    f"what they got or lost: {REWARDS_WHAT}. {REWARDS_NOT}. "
    "Include rewards even when the "
    "GM announced them out of character. Give every amount exactly as the "
    "transcript states it; when an amount is unclear, name the reward "
    "without a number rather than guess. Only what was actually given, "
    "paid, found or lost this session, not what might come later. Leave "
    "the line out when nothing like that happened. "
    "Follow the SUMMARY RULES given with the session, and write it in the "
    "SUMMARY STYLE given there, if there is one.\n\n"
    "RECAP:\n"
    "A reference record for answering questions weeks from now, in plain "
    "language with no style: what happened in order, with the time of each "
    "major event, the decisions the party made, who they dealt with, what "
    "they gained or paid, and what was left unresolved. About 300 to 500 "
    "words, no introduction. End it with a list headed REWARDS AND "
    f"CHARACTER CHANGES of everything each character got or lost: "
    f"{REWARDS_WHAT}, with the time each was given and amounts exactly as "
    "stated, including awards the GM announced out of character; write "
    f"'none mentioned' when there were none. {REWARDS_NOT}."
)

# What the SUMMARY may contain, whatever the game. Sent in the system
# prompt with the session, ahead of the style. The players read this at the
# table: it retells the night and must not steer the next one (owner's
# direction, 2026-11-11).
SUMMARY_RULES = (
    "SUMMARY RULES: The SUMMARY is a retelling of what happened in this "
    "session and nothing else. Tell what the characters did and what "
    "happened in response. Do not suggest, hint at or list what the party "
    "should or could do next, and do not point out open threads, unfinished "
    "business or opportunities. Do not analyse, explain or evaluate: no "
    "judging whether a choice was wise, no lessons, no commentary on how "
    "well things went, no speculation about why anyone acted or what an "
    "NPC intends, wants or is planning. Report only actions, events and "
    "words as they occurred, including plans and intentions only where a "
    "character stated them aloud. When something went especially badly, "
    "say that it happened, with relish if the style allows, but without "
    "assessing it. Rewards are the one exception to leaving out what was "
    "said out of character: what the characters got or lost "
    f"({REWARDS_WHAT}) always goes in the final '{REWARDS_LABEL}' line, "
    "with each reward given to the character who got it and every amount "
    "kept exact, whatever the style. Listing rewards is not a hint about "
    "what to do with them: never suggest how to spend or use them. A "
    "'--- recording resumed at ---' line is a break in the recording, not "
    "an event: never mention a break, a restart or the bot itself."
)

# How the SUMMARY should sound, per game: sent in the system prompt, under
# the SESSION line. Stronger than the light ``voice`` /ask answers use,
# because a summary is a piece of the game's fiction, not a lookup. A game
# whose ``voice`` is switched off in library.yml (``voice: ""``) gets none.
SUMMARY_STYLES = {
    "cyberpunk-red": (
        "Write the SUMMARY the way a Night City fixer or a street-level "
        "screamsheet would tell it: Cyberpunk RED slang used naturally "
        "(chooms, eddies, corpos, flatlined, preem, nova, delta), clipped, "
        "gritty and neon-noir. Every name, deal, payment and outcome stays "
        "exactly as it happened."
    ),
    "dnd-5e": (
        "Write the SUMMARY the way a tavern chronicler or travelling bard "
        "would tell the tale: high-fantasy diction, a little flourish, the "
        "party as heroes of a saga. Every name, deed, treasure and outcome "
        "stays exactly as it happened."
    ),
}


def summary_style(lib, meta) -> str:
    """The ``SUMMARY STYLE:`` line for the session's game, or ''."""
    game_id = getattr(meta, "game", None)
    game = lib.games.get(game_id) if (lib is not None and game_id) else None
    if game is None or not game.voice:
        return ""
    style = SUMMARY_STYLES.get(game_id) or (
        f"Write the SUMMARY in the voice, vocabulary and mood of {game.name}, "
        "as someone inside that world would tell it. Every name, event and "
        "outcome stays exactly as it happened."
    )
    return "SUMMARY STYLE: " + style


class RecapError(Exception):
    """A recap could not be made (nothing transcribed, or an empty answer)."""


class NothingTranscribed(RecapError):
    """The session's recordings hold no text, so no model was called."""


class NoRecapSection(RecapError):
    """The model answered, but without a usable RECAP part (for example it
    dropped the ``RECAP:`` label, so everything landed in the summary)."""


@dataclass
class Recap:
    text: str
    topics: str = ""
    # The short, in-world, themed version posted in Discord ('' on recaps
    # written before it existed).
    summary: str = ""
    model: str = ""
    generated_at: str = ""


def recap_path(files) -> Optional[Path]:
    """Where the recap of the session made of ``files`` is kept."""
    files = sorted(Path(f) for f in files)
    if not files:
        return None
    return files[0].with_name(files[0].stem + SUFFIX)


def fingerprint(files) -> list:
    out = []
    for f in sorted(Path(f) for f in files):
        try:
            out.append([f.name, f.stat().st_size])
        except OSError:
            out.append([f.name, -1])
    return out


def load(files) -> Optional[Recap]:
    """The session's cached recap, or None when there is none, it cannot be
    read, or the recordings changed since it was written."""
    path = recap_path(files)
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("files") != fingerprint(files):
        return None
    text = str(data.get("recap") or "").strip()
    if not text:
        return None
    return Recap(
        text=text,
        topics=str(data.get("topics") or "").strip(),
        # a summary cached before _section existed can end in a rule line
        summary=_section(str(data.get("summary") or "").splitlines()),
        model=str(data.get("model") or ""),
        generated_at=str(data.get("generated_at") or ""),
    )


def save(files, recap: Recap, prints: Optional[list] = None) -> Path:
    """Cache ``recap`` beside the session's first recording. ``prints`` is
    the :func:`fingerprint` the recap was written from; taken now when
    omitted, which is right only if the files cannot have changed since."""
    path = recap_path(files)
    payload = {
        "schema": SCHEMA,
        "files": prints if prints is not None else fingerprint(files),
        "generated_at": recap.generated_at,
        "model": recap.model,
        "topics": recap.topics,
        "summary": recap.summary,
        "recap": recap.text,
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _label(line: str, label: str):
    """The text after ``label`` when ``line`` starts with it (markdown
    dressing such as ``**SUMMARY:**`` or ``## Recap`` allowed), else None."""
    bare = line.strip().lstrip("*# ").replace("**", "")
    name = label.rstrip(":")
    if not bare.upper().startswith(name):
        return None
    rest = bare[len(name) :]
    # "SUMMARY:" or a bare heading line, never a sentence that happens to
    # begin with the word ("Summary of the heist ...").
    if rest.strip() and not rest.lstrip().startswith(":"):
        return None
    return rest.lstrip(": \t")


def rewards_in(line: str) -> Optional[str]:
    """What a ``Rewards:`` line lists (markdown dressing allowed), else
    None. Case-insensitive, and never a sentence that merely starts with
    the word ("Rewards were scarce")."""
    return _label(line, REWARDS_LABEL.upper())


def parse(answer: str):
    """``(topics, summary, recap text)`` from the model's answer. Every
    label is optional: an answer without them is all recap, so a model that
    ignores the layout still yields a usable reference."""
    topics = ""
    parts = {"recap": [], "summary": []}
    where = "recap"
    seen_section = False
    for i, line in enumerate((answer or "").strip().splitlines()):
        if not seen_section and not topics and i < 3:
            found = _label(line, TOPICS_LABEL)
            if found is not None:
                topics = " ".join(found.split())
                continue
        for name, label in (("summary", SUMMARY_LABEL), ("recap", RECAP_LABEL)):
            found = _label(line, label)
            if found is not None and not (name == where and seen_section):
                where, seen_section = name, True
                line = found
                break
        parts[where].append(line)
    if len(topics) > TOPICS_MAX_CHARS:
        cut = topics.rfind(",", 0, TOPICS_MAX_CHARS)
        topics = topics[: cut if cut > 0 else TOPICS_MAX_CHARS].rstrip(", ")
    return (
        topics,
        _section(parts["summary"]),
        _section(parts["recap"]),
    )


# A line that is only a horizontal rule: ---, ***, ___ or ===, spaced or not.
_RULE_LINE = re.compile(r"\s*([-*_=])(\s*\1){2,}\s*")


def _section(lines: list) -> str:
    """A section's text without the blank and horizontal-rule lines at its
    edges. Models often put a rule between SUMMARY and RECAP; left in, it
    became the summary's last line, so the closing Rewards line was not
    found, was trimmed with the story and the post ended in '---'
    (discord-transcript-bot-buh)."""
    lines = list(lines)
    while lines and (not lines[-1].strip() or _RULE_LINE.fullmatch(lines[-1])):
        lines.pop()
    while lines and (not lines[0].strip() or _RULE_LINE.fullmatch(lines[0])):
        lines.pop(0)
    return "\n".join(lines).strip()


# How the summary generator may use the campaign's notes and earlier
# sessions (discord-transcript-bot-3bx). They are offered on demand, like
# /ask's: only the index is sent, and this tells the model what a lookup is
# for, so a summary of tonight never turns into a summary of the campaign.
CONTEXT_RULES = (
    "CONTEXT: The CAMPAIGN NOTES INDEX, when there is one, lists the "
    "campaign's reference notes and its earlier sessions (recap- and "
    "session- ids). The transcript is speech-to-text and often garbles "
    "names. Use the index, and read a note or an earlier session's recap "
    "when you need to, only to get a name or its spelling right and to "
    "know who or what something already established is. Do not read an "
    "earlier session's full transcript. Everything you write is about this "
    "session's events alone: bring in nothing from the notes or earlier "
    "sessions beyond a correct name or a few words saying who someone is."
)


def context_for(files, lib):
    """``(note_dirs, extra_notes)`` the generator may look things up in:
    the session's game, group and campaign note folders, and the campaign's
    earlier sessions as on-demand notes. Empty for an untagged session or
    without a library. Never raises."""
    files = sorted(Path(f) for f in files)
    meta = sessions.read_meta(files[0]) if files else None
    if meta is None or lib is None:
        return [], []
    try:
        dirs = list(
            lib.note_dirs(game=meta.game, group=meta.group, campaign=meta.campaign)
        )
    except Exception as e:  # noqa: BLE001 - a recap must not fail on notes
        logger.warning("recap: could not resolve note folders: %s", e)
        dirs = []
    return dirs, sessions.earlier_session_notes(files[0])


def generate(files, *, header: str = "", style: str = "", lib=None, ask=None) -> Recap:
    """Write and cache the recap of the session made of ``files``. One
    blocking model call through ``provider.ask`` (so the GM check and the
    backend's limits apply); raises its ``AskFailed``/``AskBlocked``, or
    :class:`RecapError`. ``header`` is the session's ``SESSION:`` line. Its
    ``STYLE:`` line (the light voice of /ask answers) is replaced by
    ``SUMMARY_RULES`` and ``style`` (:func:`summary_style`), which go into
    the system prompt and govern the SUMMARY part only; the RECAP part
    stays plain. With ``lib``, the campaign's notes and earlier sessions
    are offered to the model on demand (:func:`context_for`): index lines
    only, read through ``read_campaign_notes`` when a name needs checking."""
    if ask is None:
        from src.llm import provider

        ask = provider.ask
    # Before the transcript is read: a recording that grows during the
    # model call must not look covered by this recap. Taken after, the
    # grown file's size matched and load() served the recap as current
    # (discord-transcript-bot-hms). A line landing between this and the
    # read only makes the recap look stale, which is safe.
    prints = fingerprint(files)
    body = sessions.model_text(sessions.join(files)).strip()
    if not body:
        raise NothingTranscribed("nothing was transcribed in this session")
    plain = "\n".join(
        line for line in header.splitlines() if not line.startswith("STYLE:")
    )
    plain = (plain + "\n" if plain else "") + SUMMARY_RULES
    if style:
        plain += "\n" + style
    note_dirs, earlier = context_for(files, lib)
    if note_dirs or earlier:
        plain += "\n" + CONTEXT_RULES
    result = ask(body, QUESTION, header=plain, note_dirs=note_dirs, extra_notes=earlier)
    topics, summary, text = parse(result.answer)
    if not text:
        if summary:
            raise NoRecapSection("the model's answer had no RECAP section")
        raise RecapError("the model returned an empty recap")
    recap = Recap(
        text=text,
        topics=topics,
        summary=summary,
        model=result.model,
        generated_at=datetime.now().isoformat(timespec="seconds"),
    )
    save(files, recap, prints)
    return recap


def note(day: str, nice: str, recap: Recap) -> Note:
    """The recap as an on-demand note, listed ahead of the transcript."""
    return Note(
        id=RECAP_PREFIX + day,
        title=f"Recap of the session on {nice}",
        summary=(
            "short recap of that session"
            + (f"; topics: {recap.topics}" if recap.topics else "")
        ),
        body=(
            recap.text
            + f"\n\n(A recap, not the full record. For exact words or a detail "
            f"it leaves out, read {sessions.EARLIER_PREFIX}{day}.)"
        ),
    )
