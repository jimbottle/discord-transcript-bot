import os

from flask import Flask, abort, jsonify, render_template, request

import answer_markdown
from bot_manager import BotManager, StartRefused
from roster_service import get_roster, get_unmapped_speakers, roster_path
from transcript_service import (
    STATE_STALE_SECONDS,
    format_duration,
    format_uptime,
    get_bot_state,
    get_live_session,
    get_log_entries,
    get_transcript,
    heartbeat_age,
    list_logs,
    list_transcripts,
    parse_transcript_text,
    search_logs,
    session_info,
    transcript_path,
    DeleteRefused,
    delete_transcript,
    has_captured_audio,
    is_being_recorded,
)

# roster_service put the project root on sys.path so the shared store
# (the bot's own roster writer) is importable from web/.
from src import player_map_store  # noqa: E402

# The Live page's ask box goes through the very module the bot's /ask uses,
# so the prompt, the transcript cache and the error messages are identical
# whether the question comes from Discord or from the dashboard.
from src.llm import provider  # noqa: E402
from src import campaigns, library, question_log, sessions  # noqa: E402
from src.utils import timefmt  # noqa: E402
import time  # noqa: E402

# Upper bound on a posted question; the transcript is the real payload.
MAX_QUESTION_CHARS = 2000

# Load .env so a custom PLAYER_MAP_FILE_PATH (or other config) is honoured
# by the dashboard process too — the bot already loads it. Best-effort:
# a missing python-dotenv or .env just falls back to the defaults.
try:
    from dotenv import load_dotenv

    load_dotenv(
        dotenv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    )
except ImportError:
    pass

app = Flask(__name__)
bot = BotManager()
# Format a raw seconds count in templates, e.g. a guild's stalled output age.
app.jinja_env.filters["duration"] = format_duration
# Model answers are Markdown; render the safe subset (escaped first).
app.jinja_env.filters["answer_md"] = answer_markdown.render
# 12-hour times for people; the files keep 24-hour stamps.
app.jinja_env.filters["clock"] = lambda v: timefmt.clock(v)
app.jinja_env.filters["when"] = lambda v: timefmt.when(v)

# The dashboard only ever listens on loopback. Requests must also *address*
# it as loopback: a DNS-rebinding page (attacker.example resolving to
# 127.0.0.1 after first load) arrives with Host/Origin set to the attacker's
# name, and that is what the Host check and the Origin check below reject.
# Both compare against these fixed values, never against the request's own
# Host header, which is attacker-controlled in exactly that scenario.
# compose.yaml sets 0.0.0.0, next to its 127.0.0.1-only port mapping; the
# image itself binds loopback. The Host/Origin check below still applies.
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
DASHBOARD_PORT = 5001
_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")


def _allowed_hosts():
    port = app.config.get("DASHBOARD_PORT", DASHBOARD_PORT)
    bare = set(_LOOPBACK_NAMES)
    return bare | {f"{name}:{port}" for name in bare}


def _allowed_origins():
    return {f"http://{host}" for host in _allowed_hosts()}


@app.before_request
def _reject_foreign_host():
    if request.host not in _allowed_hosts():
        abort(403)


def _require_csrf_header():
    # CSRF defense for state-changing endpoints. Cross-origin <form> submissions
    # cannot set custom headers, so requiring X-Requested-With blocks the classic
    # form-CSRF attack. Additionally reject any request whose Origin is set and
    # isn't one of the loopback origins — defense in depth against a browser
    # extension or other same-machine actor that can set arbitrary headers.
    if request.headers.get("X-Requested-With") != "XMLHttpRequest":
        abort(403)
    origin = request.headers.get("Origin")
    if origin and origin not in _allowed_origins():
        abort(403)


def _json_object(form=False):
    """The posted JSON object; {} (or the form fields, with form=True)
    when the body is not JSON. A JSON body that is not an object (a list,
    a string) is answered 400 here: every caller reads it with .get, which
    failed with a 500."""
    data = request.get_json(silent=True)
    if data is None:
        return request.form if form else {}
    if not isinstance(data, dict):
        response = jsonify({"error": "the request body must be a JSON object"})
        response.status_code = 400
        abort(response)
    return data


@app.route("/")
def index():
    transcripts = list_transcripts()[:5]
    state = get_bot_state()
    hb = heartbeat_age(state)
    return render_template(
        "index.html",
        transcripts=transcripts,
        bot_status=bot.status(),
        live=get_live_session(),
        bot_state=state,
        uptime=format_uptime(state.get("started_at")) if state else None,
        heartbeat_label=format_duration(hb),
        # True when the bot hasn't refreshed its state within the heartbeat
        # window — the flags below may be stale (e.g. a dead-but-"recording"
        # bot). The card warns instead of trusting them.
        state_stale=(hb is not None and hb > STATE_STALE_SECONDS),
    )


@app.route("/transcripts")
def transcripts():
    txt_files = list_transcripts()
    log_files = list_logs()
    return render_template(
        "transcripts.html",
        txt_files=txt_files,
        log_files=log_files,
        tag_choices=_tag_choices(),
        has_audio=has_captured_audio,
        is_live=is_being_recorded,
    )


def _tag_choices():
    """Campaigns (with their group and game), groups and games from
    library.yml, for the tag editor's dropdowns."""
    model = campaign_model()
    lib = model.lib
    return {
        "campaigns": [c.choice() for c in model.campaigns()],
        "groups": sorted(
            ({"id": g.id, "name": g.name} for g in lib.groups.values()),
            key=lambda g: g["name"].lower(),
        ),
        "games": sorted(
            ({"id": g.id, "name": g.name} for g in lib.games.values()),
            key=lambda g: g["name"].lower(),
        ),
    }


@app.route("/transcripts/<filename>/delete", methods=["POST"])
def delete_transcript_route(filename):
    """Permanently delete a recording. JSON ``{"confirm": true,
    "include_audio"?: bool}``; without an explicit ``confirm: true`` nothing
    is deleted (the page's Yes button sends it). Refuses (409) while the
    bot is still writing the file."""
    _require_csrf_header()
    data = _json_object()
    if data.get("confirm") is not True:
        return jsonify({"error": "confirmation required"}), 400
    if transcript_path(filename) is None:
        return jsonify({"error": "transcript not found"}), 404
    try:
        removed = delete_transcript(
            filename, include_audio=data.get("include_audio") is True
        )
    except DeleteRefused as e:
        return jsonify({"error": str(e)}), 409
    if not removed:
        return jsonify({"error": "transcript not found"}), 404
    app.logger.warning("deleted from the dashboard: %s", ", ".join(removed))
    return jsonify({"deleted": removed})


@app.route("/transcripts/<filename>/tag", methods=["POST"])
def retag_transcript(filename):
    """JSON ``{"campaign", "group", "game", "whole_session"}`` -> rewrite the
    recording's session tag (``.meta.json``). A newly chosen id must exist
    in the library; one the recording already carries is kept even if the
    library has dropped it; empty clears. ``whole_session`` (default true)
    applies the change to every recording of the session."""
    _require_csrf_header()
    path = transcript_path(filename)
    if path is None:
        return jsonify({"error": "transcript not found"}), 404
    data = _json_object()
    fields = {}
    for key in ("campaign", "group", "game"):
        v = data.get(key)
        if v is not None and not isinstance(v, str):
            return jsonify({"error": f"{key} must be a string"}), 400
        if key in data:
            fields[key] = (v or "").strip()
    try:
        written = sessions.retag(
            path,
            sessions_library(),
            whole_session=data.get("whole_session", True) is not False,
            **fields,
        )
    except sessions.TagError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(
        {
            "updated": [p.name for p in written],
            "session": session_info(filename),
        }
    )


@app.route("/transcripts/<filename>")
def view_transcript(filename):
    # Read the file once: get raw, then parse locally (raw is also kept
    # for the client-side Raw toggle, so no second read).
    raw = get_transcript(filename)
    if raw is None:
        return "Not found", 404
    entries = parse_transcript_text(raw)
    return render_template(
        "transcript.html",
        filename=filename,
        entries=entries,
        raw=raw,
        ask_configured=provider.configured(),
        session=session_info(filename),
        tag_choices=_tag_choices(),
        has_audio=has_captured_audio(filename),
        is_live=is_being_recorded(filename),
    )


@app.route("/logs/<filename>")
def view_log(filename):
    entries = get_log_entries(filename)
    if entries is None:
        return "Not found", 404
    return render_template("log.html", filename=filename, entries=entries)


@app.route("/live")
def live():
    return render_template("live.html", tag_choices=_tag_choices())


@app.route("/library/campaigns", methods=["POST"])
def create_campaign():
    """JSON ``{"name", "game", "group"}`` -> a new campaign the pickers can
    use at once (``library/dashboard.yml`` plus an empty notes folder).
    201 with the campaign; 400 with why not (empty or taken name, unknown
    game or group)."""
    _require_csrf_header()
    data = _json_object()
    fields = {}
    for key in ("name", "game", "group"):
        v = data.get(key)
        if v is not None and not isinstance(v, str):
            return jsonify({"error": f"{key} must be a string"}), 400
        fields[key] = (v or "").strip()
    try:
        c = library.add_campaign(
            fields["name"], game=fields["game"] or None, group=fields["group"] or None
        )
    except library.LibraryError as e:
        return jsonify({"error": str(e)}), 400
    app.logger.info("campaign created from the dashboard: %s", c.id)
    return (
        jsonify(
            {"id": c.id, "name": c.name, "game": c.game or "", "group": c.group or ""}
        ),
        201,
    )


@app.route("/live/data")
def live_data():
    data = get_live_session()
    # Lets the Live page disable its ask box, with the reason, instead of
    # finding out on the first question.
    data["ask_configured"] = provider.configured()
    data["session"] = session_info(data["filename"])
    return jsonify(data)


@app.route("/ask", methods=["POST"])
def ask_session():
    """Answer a question about a session transcript with Claude.

    JSON body: ``{"question": str, "filename": optional str}``. Without
    ``filename`` the newest session file (the live one) is used.
    Blocking for the length of the API call (tens of seconds at most);
    Flask's threaded dev server keeps serving the live poll meanwhile.
    Errors come back as ``{"error": msg}`` with a status that says why:
    400 bad question, 404 unknown transcript, 409 nothing transcribed
    yet, 502 Anthropic said no (``AskFailed.user_message``), 503 no key.
    """
    _require_csrf_header()
    data = _json_object()
    question = str(data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    if len(question) > MAX_QUESTION_CHARS:
        return (
            jsonify(
                {"error": f"question is too long (max {MAX_QUESTION_CHARS} characters)"}
            ),
            400,
        )
    filename = data.get("filename")
    if filename is not None and not isinstance(filename, str):
        # _safe_path does substring tests on it; anything but a string is
        # an unknown transcript, not a 500.
        return jsonify({"error": "transcript not found"}), 404
    filename = filename or get_live_session()["filename"]
    path = transcript_path(filename) if filename else None
    if filename and path is None:
        return jsonify({"error": "transcript not found"}), 404

    def _log(status, started=None, **kw):
        question_log.record(
            source="dashboard",
            question=question,
            status=status,
            asker="dashboard",
            transcript_path=path,
            latency_s=(time.perf_counter() - started) if started else None,
            **kw,
        )

    if not provider.configured():
        _log(question_log.REJECTED, error=provider.not_configured_message())
        return jsonify({"error": provider.not_configured_message()}), 503

    # The whole session the file belongs to (every recording of that
    # campaign night), its header line and its note folders.
    asked = campaign_model().ask_context(path) if path else campaigns.AskContext()
    transcript, header, note_dirs, files = (
        asked.transcript,
        asked.header,
        asked.note_dirs,
        asked.files,
    )
    if not transcript or not transcript.strip():
        no_data = "No transcript data in the current session yet."
        _log(question_log.REJECTED, error=no_data)
        return jsonify({"error": no_data}), 409

    started = time.perf_counter()
    try:
        result = provider.ask(
            transcript,
            question,
            header=header,
            note_dirs=note_dirs,
            # Earlier sessions of the campaign, readable on demand (ij0).
            extra_notes=asked.earlier_notes(),
        )
    except provider.AskBlocked as e:
        _log(question_log.BLOCKED, started, error=e.user_message, verdict=e.verdict)
        return jsonify(_blocked_body(question, e))
    except provider.AskFailed as e:
        app.logger.error("ask failed: %s (%r)", e.user_message, e.__cause__)
        _log(question_log.FAILED, started, error=e.user_message)
        return jsonify({"error": e.user_message}), 502
    answer = result.answer.strip()
    if not answer:
        _log(question_log.FAILED, started, error=provider.EMPTY_MSG, result=result)
        return jsonify({"error": provider.EMPTY_MSG}), 502
    _log(question_log.ANSWERED, started, answer=answer, result=result)
    app.logger.info(
        "ask answered by %s (input=%s, cached=%s, output=%s, notes=%s)",
        result.model,
        result.input_tokens,
        result.cached_tokens,
        result.output_tokens,
        result.notes_used,
    )
    return jsonify(
        {
            "filename": filename,
            "question": question,
            "answer": answer,
            "model": result.model,
            "input_tokens": result.input_tokens,
            "cached_tokens": result.cached_tokens,
            "output_tokens": result.output_tokens,
            "notes_used": list(result.notes_used),
            "recordings": len(files),
        }
    )


def _history_filters():
    def arg(name):
        v = request.args.get(name, "").strip()
        return v or None

    gm = arg("include_gm")
    return {
        "session_key": arg("session"),
        "campaign": arg("campaign"),
        "source": arg("source"),
        "status": arg("status"),
        "include_gm": (False if gm and gm.lower() in ("0", "false", "no") else None),
    }


@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    results = search_logs(query) if query else []
    return render_template("search.html", query=query, results=results)


@app.route("/bot/start", methods=["POST"])
def bot_start():
    """409 with the reason when a bot is already running, starting or
    stopping, or when that cannot be checked (discord-transcript-bot-c96)."""
    _require_csrf_header()
    try:
        bot.start()
    except StartRefused as e:
        return jsonify({**bot.status(), "error": str(e)}), 409
    return jsonify(bot.status())


@app.route("/bot/stop", methods=["POST"])
def bot_stop():
    _require_csrf_header()
    bot.stop()
    return jsonify(bot.status())


@app.route("/bot/status")
def bot_status():
    return jsonify(bot.status())


def _blocked_body(question, e):
    """200, not an error: the request worked and the GM check said no. The
    ask box shows it as a refusal, not in error red."""
    return {
        "question": question,
        "blocked": True,
        "answer": e.user_message,
        "category": e.verdict.category,
    }


@app.route("/lore")
def lore():
    """Campaign Q&A from library notes only. Dashboard-only on purpose: no
    Discord command reaches provider.ask_lore."""
    model = campaign_model()
    lib = model.lib
    all_campaigns = model.campaigns()
    chosen = request.args.get("campaign") or next(
        (g.active_campaign for g in lib.groups.values() if g.active_campaign), None
    )
    c = model.campaign(chosen) or (all_campaigns[0] if all_campaigns else None)
    from src.llm import campaign as notes_mod

    dirs = list(c.note_dirs) if c else []
    table_notes = notes_mod.load_notes(dirs, include_gm=False)
    all_notes = notes_mod.load_notes(dirs, include_gm=True)
    return render_template(
        "lore.html",
        campaigns=all_campaigns,
        chosen=c,
        game_name=lib.name("game", c.game_id) if c else None,
        group_name=lib.name("group", c.group_id) if c else None,
        notes=all_notes,
        table_count=len(table_notes),
        # Sessions on record are askable too (their recaps and transcripts
        # are fetched on demand). The count comes from the tags, not from
        # reading the transcripts.
        session_count=len(c.sessions) if c else 0,
        ask_configured=provider.configured(),
    )


@app.route("/lore/ask", methods=["POST"])
def lore_ask():
    """JSON ``{"question", "campaign", "include_gm"?}`` -> answer from that
    campaign's notes. Same status codes as /ask; recorded in the question
    history as source ``dashboard-lore``."""
    _require_csrf_header()
    data = _json_object()
    question = str(data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    if len(question) > MAX_QUESTION_CHARS:
        return (
            jsonify(
                {"error": f"question is too long (max {MAX_QUESTION_CHARS} characters)"}
            ),
            400,
        )
    campaign_id = data.get("campaign")
    model = campaign_model()
    c = model.campaign(campaign_id) if isinstance(campaign_id, str) else None
    if c is None:
        return jsonify({"error": "unknown campaign"}), 404
    include_gm = data.get("include_gm") is True

    def _log(status, started=None, **kw):
        question_log.record(
            source="dashboard-lore",
            question=question,
            status=status,
            asker="dashboard",
            campaign=campaign_id,
            include_gm=include_gm,
            latency_s=(time.perf_counter() - started) if started else None,
            **kw,
        )

    if not provider.configured():
        _log(question_log.REJECTED, error=provider.not_configured_message())
        return jsonify({"error": provider.not_configured_message()}), 503
    started = time.perf_counter()
    try:
        result = provider.ask_lore(
            question,
            header=model.campaign_header(c.id),
            note_dirs=list(c.note_dirs),
            include_gm=include_gm,
            # The campaign's sessions, on demand: index lines only, a recap
            # or transcript is fetched when the question needs it (3bx).
            extra_notes=c.session_notes(),
        )
    except provider.AskBlocked as e:
        _log(question_log.BLOCKED, started, error=e.user_message, verdict=e.verdict)
        return jsonify(_blocked_body(question, e))
    except provider.AskFailed as e:
        status = (
            question_log.REJECTED
            if e.user_message in (provider.NO_NOTES_MSG, provider.ONLY_GM_NOTES_MSG)
            else question_log.FAILED
        )
        _log(status, started, error=e.user_message)
        return jsonify({"error": e.user_message}), (
            409 if status == question_log.REJECTED else 502
        )
    answer = result.answer.strip()
    if not answer:
        _log(question_log.FAILED, started, error=provider.EMPTY_MSG, result=result)
        return jsonify({"error": provider.EMPTY_MSG}), 502
    _log(question_log.ANSWERED, started, answer=answer, result=result)
    return jsonify(
        {
            "campaign": campaign_id,
            "question": question,
            "answer": answer,
            "model": result.model,
            "input_tokens": result.input_tokens,
            "cached_tokens": result.cached_tokens,
            "output_tokens": result.output_tokens,
            "notes_used": list(result.notes_used),
        }
    )


@app.route("/questions")
def questions():
    filters = _history_filters()
    entries = question_log.read(**filters, limit=500)
    everything = question_log.read()
    lib = sessions_library()
    return render_template(
        "questions.html",
        entries=entries,
        filters=filters,
        campaigns=sorted({e["campaign"] for e in everything if e.get("campaign")}),
        session_keys=sorted(
            {e["session_key"] for e in everything if e.get("session_key")}, reverse=True
        ),
        campaign_name=lambda cid: lib.name("campaign", cid),
        sources=question_log.SOURCES,
        total=len(everything),
    )


@app.route("/questions/data")
def questions_data():
    try:
        limit = max(1, min(500, int(request.args.get("limit", "100"))))
    except ValueError:
        limit = 100
    return jsonify(question_log.read(**_history_filters(), limit=limit))


def campaign_model():
    """The campaign data model for this request (src/campaigns.py)."""
    import transcript_service

    return campaigns.Model(transcript_service.TRANSCRIPTS_DIR, sessions_library())


def sessions_library():
    from src import library

    return library.load()


@app.route("/roster")
def roster():
    return render_template(
        "roster.html",
        roster=get_roster(),
        unmapped=get_unmapped_speakers(),
    )


def _parse_user_id(raw):
    """Coerce a posted user_id to a positive int, or None if invalid.

    Discord snowflakes are positive ints; reject anything else so a bad
    value never becomes a roster key.
    """
    try:
        uid = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return uid if uid > 0 else None


@app.route("/roster/entry", methods=["POST"])
def roster_upsert():
    _require_csrf_header()
    data = _json_object(form=True)
    uid = _parse_user_id(data.get("user_id"))
    if uid is None:
        return jsonify({"error": "user_id must be a positive integer"}), 400
    player = (data.get("player") or "").strip()
    character = (data.get("character") or "").strip()
    if not player or not character:
        return jsonify({"error": "player and character are required"}), 400
    try:
        player_map_store.upsert(roster_path(), uid, player, character)
    except ValueError as e:
        # File is valid YAML but not a mapping — refuse rather than clobber.
        return jsonify({"error": str(e)}), 400
    # user_id as a string: Discord snowflakes exceed JS's safe-integer range,
    # so a JSON number would lose precision on the client (Discord's own API
    # returns snowflakes as strings for the same reason).
    return jsonify({"user_id": str(uid), "player": player, "character": character})


@app.route("/roster/entry/delete", methods=["POST"])
def roster_delete():
    _require_csrf_header()
    data = _json_object(form=True)
    uid = _parse_user_id(data.get("user_id"))
    if uid is None:
        return jsonify({"error": "user_id must be a positive integer"}), 400
    try:
        deleted = player_map_store.delete(roster_path(), uid)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"user_id": str(uid), "deleted": deleted})


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    if DASHBOARD_HOST not in ("127.0.0.1", "localhost", "::1"):
        # The Host/Origin check stops browser DNS rebinding, not a client
        # that sets its own Host header: whatever can reach this address
        # can drive the dashboard.
        app.logger.warning(
            "Dashboard listening on %s with no login. Only expose it behind "
            "a loopback-only port mapping (compose.yaml).",
            DASHBOARD_HOST,
        )
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=debug)
