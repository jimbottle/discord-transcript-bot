# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Discord bot that transcribes voice channel audio to text in real-time using Faster Whisper (local) or OpenAI Whisper API. Built for D&D game sessions. Includes a Flask web dashboard for managing the bot and viewing transcripts.

## Commands

```bash
make start          # Run the bot (python main.py)
make web            # Run the web dashboard (Flask on http://127.0.0.1:5001; under `op run` too)
python main.py -v   # Run with verbose/debug logging
```

Setup: `uv sync` (Python from `.python-version`, packages from `uv.lock`); the Makefile targets still expect `./venv`, so `uv venv venv && uv pip install -r requirements.txt` keeps them working.

## Architecture

**Two separate processes:**
- **Bot process** (`main.py`): Discord bot using Pycord. Slash commands are registered inline in `main.py`, not in cogs. Runs health checks with auto-fix at startup.
- **Web dashboard** (`web/app.py`): Flask app that manages the bot subprocess and displays transcripts. Runs independently.

**Key flow — voice transcription:**
1. `/connect` joins voice channel, creates a `GuildVoice` (`src/bot/guild_voice.py`) per guild
2. `/scribe` creates a `WhisperSink` (extends Pycord's `Sink`) that receives raw audio per user
3. `WhisperSink.write()` receives audio bytes from Discord, queues them per-speaker
4. A background thread (`insert_voice`) monitors speakers, waits for 1.5s silence gap, then submits audio to a `ThreadPoolExecutor` for transcription
5. Transcription results are written to per-session files (`transcripts/`) and a logging-based transcript log (`.logs/transcripts/`)
6. `/scribe` also tags the recording with its group, game, campaign and session (`transcripts/<ts>.meta.json`, see "Library and sessions").
7. `/stop` (or `/disconnect`, or the bot being kicked) stops the loop, which then flushes every still-buffered speaker, and `stop_voice_thread` waits up to `DRAIN_TIMEOUT_S` for the in-flight transcriptions before `close()` finalizes the session file — so the last thing said before `/stop` is not lost. `start_recording` returns `False` when the sink could not start and `/scribe` reports that instead of claiming to record.

**State is tracked per-guild on the `VoloBot` instance:**
- `guild_to_helper` — `GuildVoice` (the cached voice client)
- `guild_is_recording` — recording state flag
- `guild_whisper_sinks` — active `WhisperSink` per guild

**Health system** (`src/bot/health.py`): `HealthCheck` runs startup checks (ffmpeg, opus, whisper model, the `/ask` provider, env vars, directories) with optional auto-fix. Writes status to `.logs/health_status.json` for the web UI to read.

## Key Dependencies

- **py-cord** (not discord.py) — the `discord` import is Pycord
- **faster_whisper** — local transcription model (large-v3), loaded as module-level singleton in `whisper_sink.py`
- **openai** (SDK) — the local `/ask` backend talks to Ollama or any OpenAI-compatible server through it (`src/llm/local.py`), and it is the optional cloud transcription method
- **anthropic** (SDK) — the Anthropic `/ask` backend (`src/llm/claude.py`)
- **torch** — CPU-only by default (see requirements.txt for CUDA option)
- **ffmpeg** and **libopus** — required system dependencies for voice

## Environment Variables

Required in `.env` (a derived copy; 1Password is the source of truth for the secret ones, see "Secrets" below):
- `DISCORD_BOT_TOKEN` — bot token
- `TRANSCRIPTION_METHOD` — `local` (default) or `openai`
- `OPENAI_API_KEY` — only if using openai method
- `PLAYER_MAP_FILE_PATH` — optional path to `player_map.yml` mapping Discord user IDs to player/character names
- `ASK_PROVIDER` — `local` (what `.env.sample` and the README recommend) or `anthropic`; unset picks `anthropic` when `ANTHROPIC_API_KEY` is set, else `local`. Local: `LOCAL_LLM_URL` (default `http://localhost:11434/v1`, Ollama), `LOCAL_LLM_MODEL` (default `gemma4:26b`), optional `LOCAL_LLM_API_KEY`, `LOCAL_LLM_TIMEOUT_S` (840), `LOCAL_LLM_MAX_TRANSCRIPT_CHARS` (100000; 0 = no cap).
- `ANTHROPIC_API_KEY` — only for `ASK_PROVIDER=anthropic`; load it from 1Password via `op.env` (see "Secrets"). Optional `ASK_MODEL` (default `claude-opus-5-5`) and `ASK_EFFORT` (default `medium`). The repo owner's own setup uses this (key in `op.env`, no `ASK_PROVIDER`), so it resolves to `anthropic`.

### `/ask` (`src/llm/provider.py` → `local.py` or `claude.py`)

**Two backends, one entry point (local-first).** Every caller (`main.py`'s `/ask`, `/ask-public`, `/recap`; the dashboard's ask box and Lore page) goes through `src/llm/provider.py`, which picks the backend from `ASK_PROVIDER` and dispatches `ask`/`ask_lore`. Shared prompts, `AskFailed`/`AskBlocked`/`AskResult` and `length_instruction` live in `src/llm/common.py` (re-exported by `claude.py` and `provider.py`). A fresh checkout is local-first by design: the README and `.env.sample` lead with Ollama, and the Anthropic API is the documented alternative. Each request goes to exactly one backend; a failure is reported, never retried on the other (the old OpenRouter → Cerebras → Ollama failover chain, discord-transcript-bot-gh7, stays gone).

**Local backend (`src/llm/local.py`).** OpenAI-compatible chat completions through the `openai` SDK (Ollama, LM Studio, llama-server, vLLM). The system message is prompt + header + transcript only, so it is a stable prefix the server caches; the notes index, the `OUTPUT LIMIT` and the question go in the user message after it. Measured 2026-10-21 on Ollama 0.40 with `gemma4:26b` (Apple Silicon): first question on a 45k-token transcript ~4 min (prompt reading), follow-ups 4–7 s from the server's prefix cache; the GM check's separate call does not evict that cache. Tool calls (`read_campaign_notes` as an OpenAI function) and `response_format: json_schema` (the GM check) both work. Context length is server-side: Ollama ignores a per-request `options.num_ctx` on this endpoint (measured), and a too-small window drops the start of the prompt silently, so `_run` compares the reported `prompt_tokens` with the characters sent and appends `CONTEXT_NOTE` when it was cut. **Transcript budget:** `fit_transcript` keeps the most recent `LOCAL_LLM_MAX_TRANSCRIPT_CHARS` (default 100,000, ~35k tokens, ~4 min cold) behind a `TRIM_MARK` line and appends `trimmed_note` to the answer. Its cut moves in quarter-budget steps, not per line, so a growing live session keeps a cached prefix (a sliding cut would force a full re-read on every question). The whole 2026-10-20 session (123k tokens with ids) ran past the 840 s timeout and then crashed Ollama's Metal backend at 80k tokens; after that Ollama answered every request with an empty HTTP 200, which `_check_not_broken` reports as a server failure (`server_failed_msg`, recover with `ollama stop <model>`) rather than an empty answer. `max_retries=0` (a retry would redo minutes of reading); errors map to Discord-ready messages (server down, model not pulled, timeout, HTTP n). `local.status()` is the health probe: one `GET /models`, 3 s, no retries. Tests: `tests/test_llm_local.py` (fake client; conftest points `LOCAL_LLM_URL` at closed port 9 so no test reaches a real server).

**Anthropic backend (`src/llm/claude.py`).** One call to Claude through the Anthropic SDK. The transcript goes in a cached system block (`cache_control: ephemeral`) so follow-up questions re-read it at the cache rate; the question is the single user message; `output_config.effort` is `ASK_EFFORT`. The SDK's own retries handle 429/5xx; everything else maps to a Discord-ready message (`AskFailed.user_message`: bad key, rate limit, out of credit, unreachable, refusal, empty answer), covered by `tests/test_llm_claude.py`. **Library and sessions (discord-transcript-bot-kda, -157).** Context is organised as game → group → campaign → session; see `library/README.md`. `library/library.yml` lists games, groups (bound to Discord `discord_guilds` or, winning, `discord_channels`, each with an `active_campaign`) and campaigns (`group`, `game`); `src/library.py` loads it and never raises. At `/scribe`, `VoloBot._tag_session` writes `transcripts/<ts>.meta.json` (`src/sessions.py`: group, game, campaign, guild/channel, start, `session_day` with a 6am cutoff). Recordings with the same campaign and session day are one session, so after a restart `/ask` (Discord and dashboard, via `sessions.ask_context`) reads every recording of the session joined with a `--- recording resumed at <time> ---` line between them, plus a one-line `SESSION:` header ahead of the transcript in the cached block. The line and the header's note on it (`sessions.BREAK_NOTE`) are neutral on purpose: a planned `/stop` then `/scribe session_id`, a table break and a crash look alike, and the old "restarted" wording made a summary report a crash (discord-transcript-bot-3ob), so `recaps.SUMMARY_RULES` also says never to mention a break or the bot. `/session` shows the tag; `scripts/tag_session.py` tags or retags old recordings. Notes come from `library/games/<game>/notes`, `groups/<group>/notes` and `campaigns/<campaign>/notes` (later overrides same id). Every request carries only their index plus one strict tool, `read_campaign_notes(ids)`, with `tool_choice: auto`; `claude.ask` runs at most `MAX_TOOL_ROUNDS` (3) rounds then forces an answer with `tool_choice: none`, and reports `notes_used`. `audience: gm` notes are excluded unless `CAMPAIGN_GM_NOTES=1`. Tests: `tests/test_library_sessions.py`, `tests/test_campaign.py`. **Everything in `library/` except its README, `library.example.yml` and `example-note.md` is gitignored on purpose:** the GitHub repo is public and the notes are the GM's private material.

**Earlier sessions (discord-transcript-bot-ij0).** `/ask` can answer from previous sessions without sending them every time. `sessions.earlier_session_notes(path)` turns each earlier session of the same campaign into a note `session-YYYY-MM-DD` (title and a one-line summary with date, line count and speakers; body = that night's recordings joined and passed through `model_text`). Callers (`main.py`'s ask path, the dashboard's `POST /ask`) pass them as `provider.ask(extra_notes=...)`; in `main.py` they are built inside the function handed to `asyncio.to_thread`, after `ctx.defer`, because building them reads every earlier transcript (roborev #7119); both backends append them to the library notes, so they share the index and the `read_campaign_notes` tool, and `notes_used` records which session was read. "Same campaign" is `sessions._same_story`: equal campaigns when both recordings name one, otherwise equal game **and** equal group, so old recordings tagged without a campaign (`sessions.retag(game=..., group=...)`) still connect, but one table never reads another table's transcripts just because both play the same game (the bot serves several groups). Untagged recordings, and ones with a game but no group, have no earlier sessions. Nothing is added to the cached transcript block; a question that reads the 2026-10-20 session costs about 75k extra uncached input tokens on that question only (live-checked 2026-11-10 from the dashboard: 2 rounds, 16 s). `EARLIER_SESSION_MAX_CHARS` (default 400,000, most recent part kept) guards one session's size; the local backend cuts each to half of `LOCAL_LLM_MAX_TRANSCRIPT_CHARS` and reads at most that much earlier-session text per request in total (`local.session_budget`; the first session always goes through, further ones get a `SESSION_REFUSED` tool result telling the model to ask for one session at a time), and `_run` checks every call, not only the first, for a server-cut prompt before appending `CONTEXT_NOTE` (roborev #7120). Tests: `tests/test_library_sessions.py`, `tests/test_llm_claude.py`, `tests/test_llm_local.py`, `tests/test_web.py`.

**Session recaps (discord-transcript-bot-fkj).** An earlier session can have a cached recap, which `/ask` reads before the whole transcript. `src/recaps.py` keeps it in `transcripts/<first recording's stamp>.recap.json` (recap text, a `TOPICS` line, model, and a fingerprint of the session's recordings by name and size; a recap whose fingerprint no longer matches is ignored, and deleting a recording on the dashboard removes its recap file). `sessions.earlier_session_notes` then lists `recap-YYYY-MM-DD` (index line carries the topics, so the model can tell which night something happened) ahead of `session-YYYY-MM-DD`, and both system prompts and the tool description say to read the recap first and the transcript only for detail it lacks. A session without a recap is offered exactly as before. **Nothing generates a recap on its own** (Discord's `/summary` and `/disconnect summary:True` do, see below): `make recaps` (`scripts/recap_sessions.py --generate`, under `op run`) writes the missing ones, one `provider.ask` call per session with the fixed `recaps.QUESTION` (so the GM check runs and the `STYLE:` line is dropped); without `--generate` the script only lists, and it skips tonight's session unless `--today`. Live-checked 2026-11-11 on the 2026-10-20 session (Anthropic): 46 s to write a 3,644-character recap of a 201k-character transcript; a "last session" question then read only the recap (1,780 uncached input tokens instead of about 75k), and a request for an exact quote read the recap, then the transcript. On the local backend the recap call is subject to `LOCAL_LLM_MAX_TRANSCRIPT_CHARS`, so a long night's recap covers only its most recent part and says so; recap notes are not charged to `local.session_budget`. Tests: `tests/test_recaps.py`, `tests/test_llm_local.py`, `tests/test_llm_claude.py`, `tests/test_web.py`.

**Session summaries in Discord (discord-transcript-bot-qef).** Two triggers, one path (`src/session_summary.py`, plain blocking Python with no Discord objects; `main.py` only defers, runs `summarise` in `asyncio.to_thread` and posts `messages` through `_deliver_summary`). One model call (`recaps.generate`, fixed `recaps.QUESTION`) writes three parts into the session's recap file: `TOPICS`, a `SUMMARY` and the plain `RECAP`. `/ask` reads only the plain recap; Discord posts only the summary, always as **one message** (title line plus summary; the prompt targets about 1,200 characters with a 1,700 ceiling, and `session_summary.fit` cuts at a sentence end if a model still overruns 2,000). The summary is the owner's spec (2026-11-11): in-world events only (what the characters did and what happened in response; no table talk, rules, dice or clock times), **no nudges and no analysis** (`recaps.SUMMARY_RULES`: nothing about what the party should or could do next, no open threads, no judging choices, no reading an NPC's intentions; a disaster may be told with relish but not assessed), and written in the game's themed voice (`recaps.summary_style`: strong per-game directions in `SUMMARY_STYLES` for Cyberpunk RED and D&D 5e, a generic line built from the game's name otherwise, none when the game's `voice` is switched off). **Rewards (discord-transcript-bot-9zp, owner's direction 2026-12-22):** what the session gave or took that matters for character growth (`recaps.REWARDS_WHAT`: XP/IP or the game's form of experience, money with exact amounts, items and gear, injuries and conditions that carry a game effect such as a Cyberpunk RED critical injury or D&D exhaustion, other lasting changes such as cyberware, skills, contacts, favours, reputation; story events such as a capture or a death are left out unless they leave one of those, `recaps.REWARDS_NOT`, owner's direction 2026-12-23) closes the summary as a single `Rewards:` line listing what each character (or everyone) got, even when the GM announced it out of character (the one exception in `SUMMARY_RULES`, which still forbids advice on using it); amounts exactly as stated or left out when unclear, and the line is omitted when nothing like that happened. The recap ends with a `REWARDS AND CHARACTER CHANGES` list, so `/ask` can answer "how much IP did we get". `session_summary.messages` posts the line in bold and trims the story, never the rewards, when a model overruns (`split_rewards`, `recaps.rewards_in`). Only that single closing line counts: rewards a model lays out any other way (a heading with a list under it) stay in the story unbolded and are cut only if the post overruns. Handling other layouts was tried and dropped after three review rounds of edge cases. Recaps written before this keep their old summary until `refresh: True`. Live-checked 2026-12-23 on a copy of the 2026-12-22 session (Anthropic): the first wording (72 s) passed the GM check but its Rewards line also listed story events (an NPC carried off); with injuries and `REWARDS_NOT` (50 s) the GM check still allowed it and the 1,774-character post ended with 180 IP each, 200 IP spent on the crib, 150 eddies paid, the downtime skill gains and two critical injuries tagged as such, and no story events; the recap's list gave each a time. Rules and style are sent in the system prompt under the `SESSION:` line, replacing the light `STYLE:` line `/ask` uses, and govern the summary part only. A session whose saved recap has a summary is posted from the cache with no model call unless `refresh`; a recap from before summaries existed is written again. Live-checked 2026-11-11 on the 2026-10-20 session (Anthropic, about 50 s): 1,694-character post, in voice, no forward-looking line. (1) `/summary [session_id:<id>] [refresh] [public]`, guild-only. **With no id** (discord-transcript-bot-cpc, owner's request 2026-12-22) it summarises this server's most recent session, resolved like `/ask`, `/recap` and `/transcript` (`VoloBot.session_file_for_export`: the recording this process last started there, else the newest tagged with the guild, so after a restart it can be an earlier night); the command and option descriptions say so, and the first reply is `session_summary.latest_notice` (campaign and date of the session it took, never the id, and how to pick another), or `NO_SESSION_YET`. So anyone in the server can summarise the latest session without the dashboard, as `/recap` and `/disconnect summary:True` already allowed; picking any other session still needs the id; the summary goes to the caller alone unless `public: True` (so it can be reviewed, and regenerated with `refresh`, before the table sees it; a private one that outlives the interaction token is sent as a direct message, never to the channel). The **session id** is the access control for choosing a session: a random 8-character code (`sessions.new_session_id`, e.g. `K7QF-2MXD`, no 0/O/1/I/L) stored as `session_id` in every `.meta.json` of the session and shown **only on the dashboard** (Transcripts list, transcript page, Live). `_tag_session` assigns it at `/scribe` (`sessions.ensure_session_id`: a restarted recording joins the session's id; the oldest recording's id wins), the dashboard backfills recordings tagged before ids existed the first time it lists them, and `retag` clears it on a single recording moved to another session. `/summary` defers ephemerally so the typed id is never shown, compares ids ignoring case, dashes and spaces, and fails closed on the server: `session_summary.find` requires the command's guild to own the session (`owner_guilds`: the guild on the tag, or for a hand-tagged recording with none, the `discord_guilds` of its group), and a session of another server, or of none it can tell, is answered exactly like an unknown id. `scripts/tag_session.py` keeps a session's id when it retags (`sessions.settle_session_ids`), including a whole night moved to another campaign. Discord must never print the id: `tests/test_session_summary.py::test_discord_never_prints_the_session_id` fails if `main.py` or `src/bot/` reads it out. A public `/summary` is posted with `ctx.channel.send`, never as a follow-up to the command that carried the id. (2) `/scribe session_id:<id>` **carries a session on** instead of starting a new one (after a crash or an update, also past the 6am cutoff): the same fail-closed lookup, then `VoloBot.guild_continue_from` makes `_tag_session` apply `sessions.continued_meta` (the earlier session's campaign, group, game, session day and id; `source: continued`), so the recordings share one key and `/ask`, `/summary` and the PDF read them as one session. It stays set until the next `/scribe`, so a voice-recovery restart stays in that session. A wrong id does not start a recording. With an id the reply is ephemeral and the recording notice is a plain channel message. (3) `/disconnect summary:True` summarises only the recording this process made in that server (`guild_last_session_file`), never an older night from disk, because that option has no id gating it. Both refuse a session that is still being recorded, one with nothing transcribed, and a second request while the first is still running. If the interaction token (15 min) has expired when a slow local model finishes, the rest is sent with `ctx.channel.send`. `/recap` is unchanged (a private `/ask` with a fixed question, nothing saved). No slash-command harness: the logic is unit-tested, the wiring by source checks, and command registration was checked offline (2026-11-11). Live-checked 2026-12-17 in one Discord server (Anthropic): `/summary` private (in voice, the id never shown), with `refresh: True` and with `public: True` (a plain channel message); a session id from another server refused as unknown; `/stop` then `/scribe session_id:` continued the session (all recordings kept one id); `/disconnect summary:True` posted tonight's summary.

**Session records for Lore and the summary generator (discord-transcript-bot-3bx).** Retrieval here is the notes index plus the `read_campaign_notes` tool, with no embeddings or vector store: every record is one short index line, and a body is sent only when the model asks for it by id. (1) **Lore.** `Campaign.session_notes()` (`sessions.campaign_session_notes`, built by the shared `sessions.session_notes`) turns every session of the chosen campaign into `recap-YYYY-MM-DD` (when a recap is cached; index line carries the topics) and `session-YYYY-MM-DD` (the transcript), each night grouped by `story_night_files`. `POST /lore/ask` passes them as `provider.ask_lore(extra_notes=...)`; both backends append them to the library notes, `LORE_SYSTEM_PROMPT` says recap first and transcript only for missing detail, and Lore now works for a campaign that has records but no notes. The local backend cuts and budgets the transcripts exactly as for `/ask` (recaps are free). Building the notes reads the campaign's transcripts from disk on each Lore question; only index lines are sent. (2) **Summary generator.** `recaps.generate(lib=...)` offers the session's note folders and its *earlier* sessions (`recaps.context_for`) through the same tool, with `recaps.CONTEXT_RULES` in the system prompt: look things up only to get a name or spelling right, never read a full earlier transcript, and write about this session alone. `/summary`, `/disconnect summary:True` and `make recaps` all pass the library. Live-checked 2026-11-11 (Anthropic): a Lore question about the 2026-10-20 session read only `recap-2026-10-20` (2 rounds, 11 s, 1,768 uncached input tokens, with a 3,331-character index standing in for about 400k characters of transcript); the 2026-11-10 summary read the `party` and `npcs` notes and that recap (2 rounds, 51 s, 3,581 uncached input tokens beyond its own cached transcript). Tests: `tests/test_lore_records.py`, `tests/test_llm_claude.py`, `tests/test_llm_local.py`, `tests/test_web.py`.

**Choosing the campaign (discord-transcript-bot-5bd).** The campaign on a recording decides what `/ask` can read (its notes folders, its earlier sessions, the `SESSION:` header), so it is picked in three places. (1) At `/scribe`, `VoloBot._tag_session` uses `sessions.default_tag`: the campaign of the newest recording in that Discord server whose campaign the library still has, else the library binding (`active_campaign`). It never borrows another table's: with a bound group, a campaign owned by a different group is skipped; in an unbound server only a recording from the same voice channel counts. So choosing a campaign once carries forward and `active_campaign` is only the starting point. `/scribe`'s reply names the campaign or says none is set (`sessions.scribe_line`). (2) The Live page has a campaign picker (`static/campaign-picker.js`, tested by `tests/js/campaign_picker.test.mjs`) that retags the whole current session through the existing `POST /transcripts/<f>/tag`; the poll leaves the select alone while it is focused or the new-campaign form is open. (3) "New campaign…" there calls `POST /library/campaigns` (`library.add_campaign`: name, optional game and group; 201, or 400 with the reason), which writes `library/dashboard.yml` and creates `library/campaigns/<id>/notes/`. `library.load` merges that file's campaigns after `library.yml`, which wins on a shared id and is never rewritten by the app (it is hand-edited, with comments). The Discord side has no automated test (no slash-command harness).

**Campaign data model (`src/campaigns.py`, discord-transcript-bot-4n1).** The campaign is a first-class object and the one place the rest of the code resolves it. `Model(transcripts_dir, lib)` is a per-request snapshot: `campaigns()`/`campaign(id)` return `Campaign` (name, `game`/`group` objects plus their raw ids, `note_dirs`, its `sessions` oldest first and `last_played`, both read from the tags on first use so dropdowns and Lore never scan the transcripts, roborev #7126); `session_of(path)`/`sessions(campaign_id)` return `Session` (one game night: key, day, its recording files, ids, `transcript()`, `model_text()`); `ask_context(path)` returns `AskContext` (transcript, header, note dirs, files, session, lazy `campaign`, and `earlier_notes()`, which reads earlier transcripts and so is called off the event loop); `default_for(guild, channel)` is the tag a new recording starts with; `describe(path)` gives the display fields. `campaigns.for_recording(path)` builds a model on that file's folder. Callers that go through it: `/ask`, `/ask-public`, `/recap` and `/session` in `main.py`, `VoloBot._tag_session`, the dashboard's ask box, Lore page, tag dropdowns and `session_info`, and `question_log`. `src/library.py` and `src/sessions.py` remain the storage layer (YAML and `.meta.json`) and the model only reads them; writes still go through `sessions.retag`/`write_meta` and `library.add_campaign`. New code that needs a campaign or a session should take it from the model, not from those modules. Tests: `tests/test_campaigns.py`.

**Question history (discord-transcript-bot-jmj).** Every `/ask`, `/ask-public` and dashboard question is appended by `src/question_log.py` to `history/questions.jsonl` (gitignored; answers can quote GM notes): source, asker, question, status (`answered`/`failed`/`rejected`), full answer or error, model, tokens, rounds, notes used, latency and the session tag. Writes take an `flock` (bot and dashboard share the file) and never raise. The dashboard's Questions page filters it by campaign, session, source and outcome, and the ask box shows the session's earlier Q&A. Tests set `QUESTION_LOG_FILE` to a temp file (autouse fixture in `tests/conftest.py`); the Discord recording path has no automated test (no slash-command harness).

**Editing and deleting recordings (dashboard, discord-transcript-bot-wrt).** The Transcripts list and each transcript page have an inline tag editor (`_tag_editor.html` + `static/tag-editor.js`) that `POST /transcripts/<f>/tag` with campaign, game and group; a newly chosen id must be in the library, while one the recording already carries is kept even if the library has dropped it (roborev #7167). It calls `sessions.retag`: a campaign fills in its group and game unless they are set explicitly, and the change applies to the whole session by default or to one recording when the box is unticked. Live links to the transcript page for this. `POST /transcripts/<f>/delete` permanently removes the .txt and its .meta.json, plus its `captures/<ts>/` folder only with `include_audio`. It needs `confirm: true`, which the inline "Yes, delete" step sends (no browser dialogs). It refuses with 409 for the file the bot reports as recording, or one written within `LIVE_FRESH_SECONDS`. The shared per-day JSON log and the question history are never touched.

**`/generate_pdf` (discord-transcript-bot-fwv).** Built from the session's `.txt` files on disk, never from the sink: `VoloBot.session_file_for_export` uses the recording this process last started in the guild, else `sessions.latest_for_guild` (newest `.meta.json` with that guild), and `sessions.session_transcript` joins every recording of that session. Lines are parsed by `src/transcript_lines.py`, which the dashboard re-exports from `web/transcript_service.py`. So it works mid-session, after `/stop` or `/disconnect`, and after a restart. Tests: `tests/test_pdf_export.py`. `/ask`, `/ask-public`, `/recap` (`/ask` with the fixed `RECAP_QUESTION`) and `/transcript` (the joined session text as an attachment, 12-hour times, refused past 10 MB) resolve the session the same way (discord-transcript-bot-csk), so questions and the recap work after the game ends; after a restart that is the newest recording tagged with the guild, which can be an earlier night. No slash-command harness: `/recap` was live-checked on the 2026-10-20 session (GM check allowed it; 3 recordings; 1,848 chars, two messages).

**Newest/oldest toggle.** The Live feed and transcript pages have a "Newest first / Oldest first" toggle (`static/feed-order.js`). It is remembered per browser per page, under the localStorage keys `liveFeedOrder` (default newest) and `transcriptOrder` (default oldest); storage access is wrapped in try/catch. Live rendering lives in `static/live-feed.js`. Newest-first prepends and stays pinned to the top, or keeps the reader's place by growing scrollTop. Oldest-first appends and follows the bottom, or leaves a scrolled-up reader alone. Switching rebuilds the feed. The transcript page re-sorts its server-rendered `.entry` rows by `data-idx`. Behavioural tests: `tests/js/live_feed.test.mjs`, run from pytest. Don't put `role="group"` on the toggle, because Pico renders that as a full-width button bar.

**12-hour times.** Everything people read shows times as "8:26 PM" (`src/utils/timefmt.py`). That covers the transcript text the model gets (`sessions.ask_context` runs `timefmt.for_model`), a `TIME_STYLE` line in both system prompts, the dashboard (`clock`/`when` Jinja filters, `clock12` in live.html, `whenLabel` in ask.js) and the PDF export. Transcript files, JSON logs, metadata and history keep their 24-hour/ISO stamps, because the parsers and session tagging depend on them. The dashboard's Raw view shows the file verbatim.

**Discord answer length.** Discord caps a message at 2000 characters. `/ask` never truncates. `provider.ask(max_chars=answer_budget(question))` adds the `OUTPUT LIMIT` after the transcript (an uncached system block on Anthropic, the user message locally), so the transcript cache is still shared with the dashboard. It sets a target of about 70% of the budget plus a hard ceiling, because models overshoot a stated count by up to a third. Anything still over the limit is split by `utils.answer.discord_messages` at paragraph, line, then word boundaries, closing and reopening code fences across messages, and posted as follow-ups. The dashboard passes no budget. Measured on tonight's session: 7 of 8 answers fit one message, and a full recap went 7,034 to about 2,000 characters.

**GM check (discord-transcript-bot-zm3).** Every model interaction is gated by `src/llm/guard.py`, called from inside both backends' `ask` and `ask_lore` (so Discord `/ask`, `/ask-public`, the dashboard ask box and Lore can't skip it). One structured-output call on the answering backend: locally the same `LOCAL_LLM_MODEL` with `response_format: json_schema` (~4–6 s, no second model loaded); on Anthropic `claude-haiku-5-5`, effort low, ~800 in / ~60 out tokens, ~2 s. `GUARD_MODEL` overrides either; it classifies the question as `ok`, `strategy`, `optimization`, `hidden_info` or `prediction`. Blocked questions raise `claude.AskBlocked` (deliberately not an `AskFailed`) before the answer model runs. The player sees a short in-voice refusal (`guard.block_message`), and the history records status `blocked` with the classifier's reason. GM mode (Lore with GM notes ticked) relaxes only `hidden_info`/`prediction`. It **fails closed**: if the check can't run, the question isn't answered. `TABLE_RULES` in both system prompts is the backstop. `TABLE_GUARD=off` disables it. Live-checked on 12 questions (6 block, 6 allow), all correct; re-run that check after editing `GUARD_SYSTEM`.

**Model-facing transcript.** `sessions.model_text` (used by `ask_context`, so both providers) rewrites line stamps to 12-hour time and drops the `[discord id]` from every line: measured 44% of a line's tokens on the 2026-10-20 session (12,000 characters: 5,805 tokens with ids, 3,225 without). The files keep both.

**Lore page (dashboard only, discord-transcript-bot-sjc).** `/lore` asks about a campaign from its library notes, plus its session recaps and transcripts on demand (see "Session records" above), with no transcript sent up front: `provider.ask_lore` (its own system prompt; header from `sessions.campaign_header`; the same `read_campaign_notes` loop via `_run`). A per-question checkbox admits `audience: gm` notes. Questions are recorded with source `dashboard-lore`. **Not exposed to Discord on purpose:** `tests/test_llm_claude.py::test_lore_is_not_exposed_to_discord` fails if `main.py` or `src/bot/` references `ask_lore`. Answers on the dashboard are rendered as a safe Markdown subset (`web/answer_markdown.py` for server pages, `renderMarkdown` in `static/ask.js`; both escape first).

**Answer voice.** Each game in `library.yml` can set `voice:`; Cyberpunk RED and D&D 5e have defaults in `library.DEFAULT_VOICES` (a word or two of flavour, facts kept plain). It reaches the model as a `STYLE:` line under the `SESSION:` header; `voice: ""` turns it off.

The dashboard's Live page has the same ask box: `POST /ask` in `web/app.py` reads the newest session file (or a named transcript) and calls the same `provider.ask`, so `make web` also runs under `op run` when `op.env` exists (without it, and with no `ASK_PROVIDER`, the dashboard resolves to the local model). Its HTTP contract is in `tests/test_web.py` (400 bad question, 404 unknown file, 409 nothing transcribed, 502 `AskFailed.user_message`, 503 Anthropic chosen without a key).

`health.py:_check_ask_provider` reports the provider and is never critical (transcription does not depend on `/ask`): local probes the server and model with `local.status()`; Anthropic checks key presence only, since a test call would spend money on every start.

**`provider.ask()` (either backend) is blocking and must be called via `asyncio.to_thread`.** A call can take tens of seconds (minutes for a first local question), which would stall voice receive and the gateway heartbeat rather than just the command.

### Transcription engine selection (`src/asr/selection.py`)

These tune the local transcription backend (no effect when `TRANSCRIPTION_METHOD=openai`):
- `WHISPER_MODEL` — model id. Default `large-v3` (accuracy-first). `large-v3-turbo` is selectable for speed-constrained hosts.
- `ASR_BACKEND` — `auto` (default), `mlx`, or `faster-whisper`. `auto` picks MLX-Whisper (Metal GPU) on Apple Silicon and falls back to faster-whisper-CPU everywhere else (or if MLX can't load). Selection never raises.
- `MLX_WHISPER_MODEL` — optional; override the MLX HF repo (otherwise mapped from `WHISPER_MODEL`, e.g. `large-v3` → `mlx-community/whisper-large-v3-mlx`).
- `WHISPER_BEAM_SIZE` (default 5), `WHISPER_BEST_OF` (default 5), `WHISPER_BATCH_SIZE` (default 8) — faster-whisper decode params. The MLX backend ignores all three: `mlx_whisper` has no beam-search decoder (greedy + temperature fallback only) and no batched pipeline. So the beam5-vs-beam10 accuracy question applies only to the faster-whisper path; the final value is set by the A/B bake-off (discord-transcript-bot-d6j). MLX also decodes in **one greedy pass, without Whisper's temperature fallback** (discord-transcript-bot-2jb): the fallback re-decodes at higher temperatures exactly when a pass trips the sink's own drop thresholds (compression ratio > 2.4, avg logprob < -1.0), and on noise each retry looped to the token limit, so one clip took 8–23 s and held back every finished line behind it. Measured 2026-12-23 on seven October clips that looped (kept locally in `captures/2jb-loops/`): 8–17 s each with fallback, under 1 s without, and every single-pass result was low-confidence, so it is dropped as before; spoken clips decode identically either way. When a segment does loop, the sink keeps the words said before the loop (`whisper_sink.text_before_loop`: at least two words, then a one-to-four-word unit repeated at least four times to the end) instead of dropping the whole segment.

`TRANSCRIBE_WORKERS` (default 2) — transcriptions run at once. Measured by `scripts/bench_concurrency.py` (discord-transcript-bot-4uk) on 96 real clips, two runs: MLX gives identical text and no backend errors at 1–8 workers (concurrent decoding is safe), but throughput is 1.45–1.65 clips/s at every count, within the spread between two 1-worker runs, because the GPU serialises the work. Re-run the script on new hardware or a different backend before raising it.

**Warm the model before a session:** `make prewarm`. Weights download lazily on the first transcription — ~3 GB for MLX — so a cold cache means the first person to speak stalls the bot for minutes. `make prewarm` downloads and does a real end-to-end decode; `python scripts/prewarm_models.py --check` just reports cache state (exit 1 when the resolved model is cold). The startup health check runs the same probe (`src/asr/model_cache.py`) and logs a loud warning *before* a cold-cache download starts, so a multi-minute stall is never unexplained; the probe mirrors `selection._build_backend`'s choice without loading anything, so keep the two in step.

### Reference-audio capture (`src/session_capture.py`)

- `CAPTURE_SESSION_AUDIO` — **off by default.** When truthy, the sink persists the exact per-speaker WAV bytes it feeds the engine to `captures/<session>/`, plus `manifest.draft.jsonl` pre-filled with the machine transcription. This turns a normal game into reference data for the A/B harness (discord-transcript-bot-3dn), which is the gating input for every remaining accuracy decision.
- `CAPTURE_MAX_GB` — disk ceiling, default 20. Capture stops past it; transcription is unaffected.

The draft manifest's `reference` fields are **machine output, not ground truth** — a human corrects them, then saves as `manifest.jsonl` for `scripts/ab_transcribe.py --manifest`. Scoring against an uncorrected draft compares Whisper to itself and reports a meaninglessly low WER; the harness warns if handed a `.draft` file. Each capture directory gets a README with the correction workflow.

**Marginal clips are order-dependent** (discord-transcript-bot-adg): on near-unintelligible audio the MLX decode depends on what ran earlier in the same process, so those clips add order-dependent noise to the corpus WER. Bake-off methodology: `ab_transcribe.py --order-trials 3 --stable-manifest <out>` flags clips whose hypothesis changes between shuffled-order runs and writes the manifest without them; delete near-unintelligible clips from the reference rather than guessing their text; then score with `--isolate` (one subprocess per config). Per-clip WER and hypotheses are always in `--json-out`.

Capture is best-effort by construction: `SessionCapture` swallows its own errors and the sink wraps its calls again, so no capture bug can cost a live session its transcription.

## Secrets

**Every credential an agent uses lives in 1Password.** API keys, tokens, DSNs, OAuth client secrets, webhook URLs, signing keys: if Claude Code, a cron job, an MCP server, or CI needs it, 1Password is the source of truth, and anything else (a local `.env`, SSM, GitHub Secrets, a server-side env file) is a derived copy seeded from it. This applies to the credentials this repo already uses, not only to new ones.

- **Reference, don't copy.** Tracked files carry env var *names* and `op://<vault>/<item>/<field>` references, never values. Load at run time with `op run --env-file=op.env -- <cmd>` (an `op.env` of `op://` lines, gitignored) or `op read "op://..."` piped straight into the consumer.
- **Name new items `<repo>-<service>`** (for example `mc-epn`), one item per service, fields named after the env vars. An item that already exists (such as the Anthropic one below) is referenced by its ID with whatever field name it has; the convention is for items this repo creates. Use the 1Password account that owns the work (personal `my.1password.com` for this repo) and pass `--account` when more than one is signed in.
- **A literal `.env` is debt, not a pattern.** It must be gitignored and `chmod 600`, and the inventory below marks it as pending migration. Move the values into 1Password the next time you touch them.
- **Never print a secret.** Prove a key works by calling the API. Don't `cat` env files, echo variables, or paste values into transcripts, commit messages, or this file.
- **Found a literal secret in a tracked file or in history?** Stop and tell the owner. It needs rotating and purging, and that is their call.
- **Adding a credential:** create the 1Password item, add the `op://` line to `op.env.example` (or this repo's equivalent template), add a row below, and confirm the local copy is ignored.

`main.py` calls `load_dotenv()`, which does not override variables already in the process, so `op run --env-file=op.env -- ./venv/bin/python main.py` works unchanged and the literal `.env` can shrink to the non-secret settings. `.env.sample` is the template for the non-secret settings; `op.env.example` is the template for `op.env`, and `make start` runs under `op run` whenever `op.env` exists.

### Credentials this repo uses

| Env var | Used by / purpose | Where it lives today | 1Password item |
|---|---|---|---|
| `DISCORD_BOT_TOKEN` | bot login (`src/bot/`, checked by `health.py`) | gitignored `.env`, literal value (migrate) | `dtb-discord` (to create) |
| `ANTHROPIC_API_KEY` | `/ask` with `ASK_PROVIDER=anthropic` (`src/llm/claude.py`, presence checked by `health.py`) | `op.env` → 1Password (the pattern); a literal `.env` value is a stopgap | `Anthropic - evan.j.ray@gmail.com - Discord Transcript Bot` (vault `Personal`, id `apr62oalu56kc3v7hmmmjyvpyy`, field `credential`; moving an item between vaults gives it a new id, so `op.env` must follow: it was in `Credentials` until 2026-12-23) |
| `LOCAL_LLM_API_KEY` | only for a local OpenAI-compatible server that requires a key (Ollama does not) | not set | per server, when needed |
| `OPENAI_API_KEY` | transcription only when `TRANSCRIPTION_METHOD=openai` | not set today; when set, same `.env` (migrate) | `dtb-openai` (to create) |

Not secrets, so not in the table: `ASK_PROVIDER`, `LOCAL_LLM_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_TIMEOUT_S`, `LOCAL_LLM_MAX_TRANSCRIPT_CHARS`, `CAMPAIGN_GM_NOTES`, `EARLIER_SESSION_MAX_CHARS`, `GUARD_MODEL`, `TABLE_GUARD`, `LIBRARY_DIR`, `SESSION_DAY_CUTOFF_HOUR`, `DISCORD_CHANNEL_ID`, `PLAYER_MAP_FILE_PATH`, `TRANSCRIPTION_METHOD`, `ASK_MODEL`, `ASK_EFFORT`, `ASR_BACKEND`, `WHISPER_*`, `MLX_WHISPER_MODEL`, `TRANSCRIBE_WORKERS`, `CAPTURE_*`, `BIAS_PROMPT_WITH_ROSTER`, `HF_HOME`, `HF_HUB_CACHE`, `FLASK_DEBUG`.

## Code Style

- Formatter and linter: `ruff` (`uv run ruff format .`, `uv run ruff check .`; black's 88-column style, enforced by the pre-commit hook and CI). pylint is no longer run.

## Testing

- **Automated coverage is required for new code.** Whenever you add or change behavior, write or extend the corresponding automated check before considering the change done. Targets:
  - Flask routes / HTTP surface → `tests/test_web.py` (pytest + Flask test client)
  - Pure Python helpers (path handling, parsing, formatting) → unit tests alongside existing ones
  - Side-effecting startup logic (health checks, file lifecycle) → smoke scripts under `scripts/`
- Run `make preflight` before reporting work done. It executes the health checks and the pytest suite. If you cannot add an automated test for a change (e.g., it requires live Discord voice), state that explicitly in the commit/PR description and document the manual verification steps.
- Live voice session verification: see `scripts/post_session_verify.sh` and the test plan kept in conversation history (TODO: promote to `TESTING.md` if it gets reused).

## Workflow

- **Commit after every significant change.** After a logically-complete unit of work (a feature, a bug fix, a dependency upgrade, a refactor that touches multiple files), stage the relevant files and create a commit before moving on. Do not batch unrelated changes into one commit. Skip commits only for trivial in-progress edits or when the user explicitly asks you to hold off.
- **Run `make preflight` before each commit involving non-trivial code changes.** If preflight fails, fix the regression before committing.
- Never include a `Co-Authored-By` line in commit messages (the commit-msg hook refuses it; see Version control).
- Do not stage `.DS_Store`, `__pycache__/`, `.env`, `transcripts/`, or `.logs/` — these are gitignored.

## Known Constraints

- **DAVE voice receive (rechecked 2026-12-14):** Discord enforces E2EE on voice; this project depends on Pycord PR #3159 for voice-**receive** DAVE support. #3159 **merged into master on 2026-12-07** (milestone 2.9.0rc1) and its branch `fix/voice-rec-2` was deleted, so a pin by branch name no longer installs. `requirements.txt`, `pyproject.toml` and `uv.lock` pin commit `a61fdc9` of that branch, the one every live session has run on; it stays fetchable by SHA through the PR's ref. Never pin a branch name again, and do NOT switch to stable `py-cord` 2.8.x (send-only DAVE; it would re-break `/scribe`). Moving to 2.9.0 (or master) needs a live `/scribe` check first and keeps `pycord_patches.py`: merged master still sends the keep-alive with `sendto` on the connected socket (fails on macOS) and retries with no delay. See `DAVE_MIGRATION.md`.
- **100%-core spin while recording (discord-transcript-bot-309), root cause found 2026-12-17:** Pycord's voice gateway `sock_connect`s the UDP voice socket, and `UDPKeepAlive.run` then sends with `sendto(packet, (ip, port))`. macOS refuses `sendto` with an address on a connected UDP socket (`[Errno 56] Socket is already connected`, EISCONN) every time; Linux accepts it. Upstream retries a failed send with **no delay**, so on a Mac the keep-alive never sent a packet and the loop pinned a core (seen 2026-08-11; the 2026-11-10 log shows EISCONN every second for three hours). Pycord master still has both. `src/bot/pycord_patches.py` replaces `UDPKeepAlive.run`: it sends with `send()` on the connected socket, backs off 1 s after any failed send, logs the failure at WARNING, and refuses to patch if the upstream method changes shape (`tests/test_pycord_patches.py` sends real UDP packets and, on macOS, pins the EISCONN behaviour). Measured live 2026-12-17 under the backoff alone: CPU 1–2% while connected and recording a quiet or muted room. If `cpu_pct` in `.logs/bot_state.json` ever sits near 100 while `queue_depth` is 0, run `kill -USR1 <pid>`; `src/utils/thread_dump.py` writes a ranked stack dump to `.logs/thread_dump-*.txt` that names the thread. The bot's own log is kept in `.logs/bot.log` (rotated, 5 × 5 MB, transcript lines excluded; `src/utils/bot_log.py`); after a session, `grep -E 'Process CPU at|keep-alive send failed' .logs/bot.log*` should find nothing. Upstream report draft: `docs/upstream/pycord-udp-keepalive-spin.md`.


<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:7510c1e2 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/SYNC_CONCEPTS.md for details and anti-patterns.

## Session Completion

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

**MANDATORY WORKFLOW:**

1. **File issues for remaining work** - Create issues for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **PUSH TO REMOTE** - This is MANDATORY:
   ```bash
   git pull --rebase
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up** - Clear stashes, prune remote branches
6. **Verify** - All changes committed AND pushed
7. **Hand off** - Provide context for next session

**CRITICAL RULES:**
- Work is NOT complete until `git push` succeeds
- NEVER stop before pushing - that leaves work stranded locally
- NEVER say "ready to push when you are" - YOU must push
- If push fails, resolve and retry until it succeeds
<!-- END BEADS INTEGRATION -->

**`.beads/` is gitignored (decision 2026-10-20).** Nothing under `.beads/` — the JSONL export, hooks, config — is committed to the git tree; `git ls-files .beads` is empty and must stay that way (no `git add -f`, no `chore(bd): sync export` commits). Issue data moves between machines only through bd's Dolt remote (`refs/dolt/data`, via `bd dolt push/pull`), never through the git tree; the JSONL export is a local convenience. This rule lives outside bd's managed block above on purpose, so `bd` regenerating that block cannot drop it.

<!-- BEGIN WYK CONVENTIONS v:1 -->
## wyk — planning & handoff over bd

This repo uses **wyk**, a view + handoff layer over **bd (beads)**. "Plan
it in wyk" = **file the plan as bd issues** (deps via `bd dep add`), not
markdown/TodoWrite. File with **`wyk create`** (same flags as `bd create`,
forwarded verbatim) — it also stamps the Claude session so the TUI's
Session column traces work back to a conversation. A PreToolUse hook
blocks raw `bd create` and tells you to switch; that's expected — just
re-run as `wyk create`.

**Owner column** — whose move it is, label-driven (NOT bd's owner/assignee):
- `human` → **HUMAN** (a human must act).
- `agent-handoff` → **AGENT-HANDOFF**: another agent owns it; don't touch,
  a human coordinates. Excluded from `wyk inbox`.
- agent task blocked by a `human`-flagged dep → **HUMAN-BLOCK** (skip it).
- else → **AGENT** (the default; a null owner is never blank — so a task
  that needs a human MUST be handed off, or the human never sees it).

**Hand off to a human**: `wyk handoff <id>` (or `wyk handoff -create "<title>"`)
sets `human` + writes the runbook. Never hand-roll labels; `-a`/`--claim`
are bd's status, not the badge.

**Pick up work**: `wyk inbox` FIRST (items bounced back to you — WORK them),
then `wyk` / `bd ready`. `wyk conventions` prints the full contract.

**Something wrong? Act — don't shrug.** If a wyk/bd command errors, a
convention looks broken, or the workflow rubs wrong, file a bd issue (with
an owner) and fix or hand it off — don't route around it silently.
Friction with wyk is product data; surfacing it is the job.
<!-- END WYK CONVENTIONS -->

## Version control

This repo follows the Raylytics Version Control Standard, tier 1, stack python. Source: STANDARD.md in the `raylytics` repo (2026-10-27); cite its section in a commit body when a rule decides something.

- Branch from `main` as `type/short-kebab`. Every change lands as a squash-merged PR with CI green; the PR title is the Conventional Commit subject. Agent work always goes through a PR.
- Commits follow Conventional Commits 1.0: `type(scope): subject`, subject at most 72 characters, imperative, no trailing period, then a body that says why. Types: feat, fix, perf, refactor, style, docs, test, build, ci, chore, revert. Scopes here: bot, web, asr, llm, library, health, docker, ci, deps, release, docs, vc.
- Never add `Co-Authored-By`, `Generated with`, or any AI byline; the commit-msg hook refuses them. Never use `--no-verify`. Never force-push `main`.
- Secrets never enter the tree; `.env.example` lists the variables; gitleaks runs in pre-commit and CI.
- Commands: `make hooks` once (`scripts/install_hooks.sh`: plain `pre-commit install` refuses while bd points `core.hooksPath` at `.beads/hooks`, so the script appends a block that runs pre-commit to the hooks there, outside bd's markers, which bd keeps; discord-transcript-bot-a9c); lint `uv run ruff check . && uv run ruff format --check .`; test `uv run pytest -q -m "not integration"` (`make preflight` adds the health checks); release `scripts/release.sh X.Y.Z` (bumps `project.version` in `pyproject.toml`, regenerates CHANGELOG.md with git-cliff, tags `vX.Y.Z`; the release workflow creates the GitHub Release).
- Do not commit `.claude/settings.local.json`, `QUEUE.md`, `HANDOFF*`, `.beads/`, scratch notes or session logs.
