import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "transcripts"
LOGS_DIR = PROJECT_ROOT / ".logs" / "transcripts"
# Runtime state the bot writes (volo_bot.BOT_STATE_FILE) — true
# connected-guild / recording / uptime, vs. the file-freshness guess.
BOT_STATE_FILE = PROJECT_ROOT / ".logs" / "bot_state.json"
# Reference-audio captures, one folder per recording (src/session_capture.py).
CAPTURES_DIR = PROJECT_ROOT / "captures"

# A session .txt modified within this many seconds is treated as "live"
# (the bot writes a line per finished utterance, so a brief silence gap
# is normal — keep this comfortably above the ~1.5s speech-gap + Whisper
# latency without claiming a long-idle session is still recording).
LIVE_FRESH_SECONDS = 30

# The line parser is shared with the bot's /generate_pdf. roster_service (or
# conftest) has put the project root on sys.path by the time this is imported.
from src.transcript_lines import (  # noqa: E402,F401
    _LINE_RE,
    parse_transcript_line,
    parse_transcript_text,
)


def get_live_session():
    """The newest session .txt is the current/most-recent session.

    Returns its filename, parsed entries, mtime, age in seconds, and a
    `live` flag (modified within LIVE_FRESH_SECONDS). Decoupled from the
    bot process on purpose — works whether the bot was launched by the
    dashboard or externally.
    """
    empty = {
        "filename": None,
        "entries": [],
        "modified": None,
        "age_seconds": None,
        "live": False,
    }
    if not TRANSCRIPTS_DIR.is_dir():
        return empty
    files = sorted(TRANSCRIPTS_DIR.glob("*.txt"), reverse=True)
    if not files:
        return empty
    f = files[0]
    try:
        raw = f.read_text(encoding="utf-8", errors="replace")
        mtime = f.stat().st_mtime
    except OSError:
        return empty
    entries = parse_transcript_text(raw)
    age = time.time() - mtime
    return {
        "filename": f.name,
        "entries": entries,
        "modified": mtime,
        "age_seconds": age,
        "live": age <= LIVE_FRESH_SECONDS,
    }


def _library():
    from src import library  # project root is on sys.path (roster_service/conftest)

    return library.load()


def session_info(filename, lib=None):
    """Display fields for the session ``filename`` belongs to (group, game,
    campaign, session day, how many recordings), or ``{"tagged": False}``."""

    path = _safe_path(TRANSCRIPTS_DIR, filename) if filename else None
    if path is None:
        return {"tagged": False, "recordings": 0}
    from src import campaigns, sessions

    # Recordings tagged before session ids existed get theirs here, the
    # first time the dashboard shows them (discord-transcript-bot-qef).
    sessions.ensure_session_id(path)
    return campaigns.Model(TRANSCRIPTS_DIR, lib or _library()).describe(path)


def list_transcripts():
    """Return transcript .txt files sorted newest first, each with its
    session tag (``session``: see session_info)."""
    if not TRANSCRIPTS_DIR.is_dir():
        return []
    from src import sessions

    lib = _library()
    files = sorted(TRANSCRIPTS_DIR.glob("*.txt"), reverse=True)
    # One id per session: recordings once grouped as one session (by server,
    # before a campaign-less session was told apart by group or channel)
    # can share an id until settled (discord-transcript-bot-5p3).
    sessions.split_shared_ids(TRANSCRIPTS_DIR)
    metas = {f: sessions.read_meta(f) for f in files}
    # Give sessions tagged before ids existed their id (written once).
    for f, m in metas.items():
        if m is not None and not m.session_id:
            sessions.ensure_session_id(f)
            metas[f] = sessions.read_meta(f)
    # Real session sizes (one pass, not session_files per row), so each
    # row's tag editor offers "Apply to all N recordings" like the
    # transcript page does (roborev #6491).
    sizes = {}
    for m in metas.values():
        if m is not None:
            sizes[m.key] = sizes.get(m.key, 0) + 1
    results = []
    for f in files:
        meta = metas[f]
        results.append(
            {
                "filename": f.name,
                "size": f.stat().st_size,
                "modified": f.stat().st_mtime,
                "session": sessions.describe(
                    lib, meta, sizes.get(meta.key, 1) if meta else 1
                ),
            }
        )
    return results


def transcript_path(filename):
    """Validated path of a transcript, or None (same guard as get_transcript)."""
    return _safe_path(TRANSCRIPTS_DIR, filename)


def _safe_path(directory, filename):
    """Resolve `filename` strictly inside `directory`, or return None.

    Single source of truth for the path-traversal guard so transcripts
    and JSON logs can't be coaxed out of their directories.
    """
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None
    path = directory / filename
    if not path.is_file() or path.resolve().parent != directory.resolve():
        return None
    return path


def get_transcript(filename):
    """Read a single transcript file. Returns None if not found or path traversal."""
    path = _safe_path(TRANSCRIPTS_DIR, filename)
    if path is None:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def get_transcript_entries(filename):
    """Parsed per-speaker entries for a session .txt, or None if invalid.

    Reuses parse_transcript_line so the file viewer and the live view
    render identically.
    """
    raw = get_transcript(filename)
    if raw is None:
        return None
    return parse_transcript_text(raw)


def get_log_entries(filename):
    """Parsed entries for a JSON transcription .log, or None if invalid.

    Each line is one JSON object written by write_transcription_log.
    Silence rows (empty `data`) and malformed lines are skipped so the
    viewer matches the human-readable .txt (which also omits silence).
    """
    path = _safe_path(LOGS_DIR, filename)
    if path is None:
        return None
    entries = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        data = (row.get("data") or "").strip()
        if not data:
            continue
        entries.append(
            {
                "date": row.get("date"),
                "begin": row.get("begin"),
                "end": row.get("end"),
                "user_id": row.get("user_id"),
                "player": row.get("player"),
                "character": row.get("character"),
                "source": row.get("event_source"),
                "text": data,
            }
        )
    return entries


def get_bot_state():
    """Parsed bot runtime state (volo_bot writes it on lifecycle
    transitions), or None if absent/unreadable/corrupt. The dashboard
    treats None as 'no authoritative state — fall back to the
    file-freshness heuristic'.
    """
    try:
        data = json.loads(BOT_STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
        return None
    # Valid JSON that isn't an object (truncated/hand-edited to a list
    # or scalar) would later AttributeError on state.get(...) and 500
    # the index page — treat anything non-dict as "no state".
    return data if isinstance(data, dict) else None


# The bot rewrites bot_state.json every ~30s (HEARTBEAT_INTERVAL_S). If the
# newest write is older than this, the dashboard treats the bot as not
# responding rather than trusting a possibly-stale "recording: true" — the
# failure mode that once showed a dead bot as recording for ~2 hours.
STATE_STALE_SECONDS = 90


def format_duration(seconds):
    """Human 'Xh Ym' / 'Ym Zs' / 'Zs' from a raw seconds count, or None.

    None-safe and clamps negatives (clock skew between the bot and the
    dashboard process must not render a nonsense negative duration).
    """
    if seconds is None:
        return None
    secs = int(seconds)
    if secs < 0:
        secs = 0
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def format_uptime(started_at):
    """Human uptime from an epoch start, or None (falsy start -> None)."""
    if not started_at:
        return None
    return format_duration(time.time() - started_at)


def heartbeat_age(state):
    """Seconds since the bot last wrote runtime state, or None.

    Lets the dashboard distinguish a live-but-quiet bot from a dead one:
    the bot refreshes bot_state.json on a fixed heartbeat, so a large age
    means the process is gone or wedged even if the last-written flags say
    'recording'. Clamps negatives (clock skew)."""
    if not state or not state.get("updated_at"):
        return None
    age = time.time() - state["updated_at"]
    return age if age >= 0 else 0.0


def list_logs():
    """Return .log JSON files sorted newest first."""
    if not LOGS_DIR.is_dir():
        return []
    files = sorted(LOGS_DIR.glob("*.log"), reverse=True)
    return [{"filename": f.name, "size": f.stat().st_size} for f in files]


def search_logs(query):
    """Search all JSON log files for a case-insensitive substring in the data field."""
    if not query or not LOGS_DIR.is_dir():
        return []
    query_lower = query.lower()
    results = []
    for log_file in sorted(LOGS_DIR.glob("*.log"), reverse=True):
        for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            data = entry.get("data", "")
            if query_lower in data.lower():
                results.append(
                    {
                        "source": log_file.name,
                        "player": entry.get("player"),
                        "character": entry.get("character"),
                        "date": entry.get("date"),
                        "time": entry.get("begin"),
                        "text": data,
                    }
                )
    return results


class DeleteRefused(Exception):
    """The transcript must not be deleted (it is being recorded right now)."""


def is_being_recorded(filename) -> bool:
    """True if the bot reports this file as a guild's live session file, or
    the file was written within LIVE_FRESH_SECONDS (a bot running without a
    state file is still caught)."""
    state = get_bot_state() or {}
    # A dead bot leaves "recording: true" behind; only trust a state file
    # that is still being refreshed (roborev #6491).
    hb = heartbeat_age(state)
    if hb is None or hb > STATE_STALE_SECONDS:
        state = {}
    for g in state.get("guilds") or []:
        if not isinstance(g, dict):
            continue
        live = g.get("session_file")
        if g.get("recording") and live and Path(str(live)).name == filename:
            return True
    path = _safe_path(TRANSCRIPTS_DIR, filename)
    if path is not None:
        try:
            return time.time() - path.stat().st_mtime <= LIVE_FRESH_SECONDS
        except OSError:
            return False
    return False


def delete_transcript(filename, *, include_audio=False) -> list:
    """Permanently delete a recording's transcript and its session tag, and
    optionally its captured audio folder. The shared per-day JSON log and
    the question history are left alone. Returns what was removed
    (paths relative to the project). Raises DeleteRefused for a live
    recording; returns [] for an unknown or unsafe filename."""
    import shutil

    path = _safe_path(TRANSCRIPTS_DIR, filename)
    if path is None or path.suffix != ".txt":
        return []
    if is_being_recorded(filename):
        raise DeleteRefused(
            "That recording is still being written. Stop recording first, then delete it."
        )
    removed = []
    meta = path.with_name(path.stem + ".meta.json")
    # A session's recap (src/recaps.py) is named after its first recording.
    # Deleting a later recording leaves it; its fingerprint then no longer
    # matches, so it is ignored until it is written again.
    recap = path.with_name(path.stem + ".recap.json")
    for f in (path, meta, recap):
        try:
            f.unlink()
            removed.append(f"{f.parent.name}/{f.name}")
        except FileNotFoundError:
            pass
    if include_audio:
        cap = CAPTURES_DIR / path.stem
        if cap.is_dir() and cap.resolve().parent == CAPTURES_DIR.resolve():
            shutil.rmtree(cap)
            removed.append(f"{cap.parent.name}/{cap.name}/")
    return removed


def has_captured_audio(filename) -> bool:
    return (CAPTURES_DIR / Path(filename).stem).is_dir()
