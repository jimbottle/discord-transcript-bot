import asyncio
import json
import logging
import os
import time
from dataclasses import replace
from typing import Optional

import discord
from discord.sinks.errors import RecordingException

from src import campaigns, player_map_store, sessions
from src.bot import command_errors
from src.bot.health import HealthCheck
from src.sinks.whisper_sink import WhisperSink, decode_returned

# "openai" sends audio to the Whisper API; anything else means the local
# engine chosen in src/asr/selection.py.
TRANSCRIPTION_METHOD = os.environ.get("TRANSCRIPTION_METHOD")
PLAYER_MAP_FILE_PATH = os.environ.get("PLAYER_MAP_FILE_PATH")

# Runtime state the web dashboard reads for true connected-guild /
# recording / uptime (vs. its file-freshness heuristic). Written
# best-effort on lifecycle transitions; a write failure must never
# affect the bot. Same .logs dir + cwd convention as health_status.json.
BOT_STATE_FILE = os.path.join(os.getcwd(), ".logs", "bot_state.json")

# Liveness heartbeat / stall watchdog. _write_runtime_state only fires on
# lifecycle transitions, so without a periodic write the dashboard can't
# tell a live-but-quiet bot from a dead one — a wedged sink once left
# bot_state.json 115 min stale during a real session while it showed
# "recording: true". The heartbeat rewrites state on a fixed cadence (so
# `updated_at` is a real liveness signal) and flags a recording guild whose
# transcript output has stalled while audio keeps backing up in the queue.
HEARTBEAT_INTERVAL_S = 30
# A recording guild is "stalled" when transcriptions are pending and none
# has finished in this long (a hung decode: the voice thread keeps the
# queue empty, so queue depth never shows it, discord-transcript-bot-aw7),
# or when audio piles up in the sink's queue with nothing finishing (the
# voice thread itself has stopped). A quiet room has nothing pending and a
# shallow queue. "Finished" counts results the sink dropped as noise: a
# quiet room with a noisy mic grows no transcript but is healthy
# (discord-transcript-bot-v8i).
STALL_OUTPUT_AGE_S = 120
STALL_QUEUE_DEPTH = 25
# CPU spin detector (discord-transcript-bot-309): process CPU% is sampled
# between state writes and published as `cpu_pct`. High CPU while
# transcription is legitimately busy is normal (the CPU backend uses every
# core), so the heartbeat only warns when the process is hot AND idle: no
# audio queued and no transcript output for IDLE_OUTPUT_AGE_S.
HIGH_CPU_PCT = 90
IDLE_OUTPUT_AGE_S = 60
# Minimum window for a CPU% sample; state writes on rapid lifecycle
# transitions would otherwise produce noisy sub-second readings.
CPU_SAMPLE_MIN_WINDOW_S = 1.0
# Posted in the /scribe channel when Pycord's recorder stops on its own
# (discord-transcript-bot-7ox). The next /scribe the same night joins the
# same session, so nothing already transcribed is lost.
RECORDER_STOPPED_NOTICE = (
    "Recording stopped on its own (Discord's voice receiver hit an error), "
    "so nothing is being transcribed now. Run `/scribe` to start again."
)
# Posted instead when the recorder stopped because Pycord dropped the voice
# connection itself: /scribe alone cannot restart that (roborev #8989).
VOICE_LOST_NOTICE = (
    "Recording stopped: the bot lost its voice connection, so nothing is "
    "being transcribed now. Run `/connect`, then `/scribe`, to start again."
)

logger = logging.getLogger(__name__)


def transcriber_from_env(method=TRANSCRIPTION_METHOD) -> str:
    """``"openai"`` or ``"local"``; unknown or unset values mean local."""
    return "openai" if (method or "").strip().lower() == "openai" else "local"


def load_player_map(path=PLAYER_MAP_FILE_PATH) -> dict:
    """The roster file as a dict keyed by Discord user id.

    ``{}`` when no path is configured or the file does not exist yet
    (``/update_player_map`` creates it). A file that is not a mapping raises,
    so a hand-edit gone wrong is reported rather than silently ignored."""
    return player_map_store.load(path)


def _sample_cpu_pct(obj):
    """Process CPU% since ``obj``'s previous sample, or None until a window
    of at least CPU_SAMPLE_MIN_WINDOW_S has elapsed. Shorter gaps return the
    previous reading and keep the baseline, so a burst of lifecycle writes
    can't reset the measurement. Module-level (not a method) so it works on
    any object that can hold two attributes — the bot, or a test stand-in."""
    now_cpu, now_wall = time.process_time(), time.monotonic()
    prev = getattr(obj, "_cpu_sample", None)
    if prev is None:
        obj._cpu_sample = (now_cpu, now_wall)
        return None
    window = now_wall - prev[1]
    if window < CPU_SAMPLE_MIN_WINDOW_S:
        return getattr(obj, "_last_cpu_pct", None)
    pct = round((now_cpu - prev[0]) / window * 100.0, 1)
    obj._cpu_sample = (now_cpu, now_wall)
    obj._last_cpu_pct = pct
    return pct


def _stall_warning(gid) -> str:
    """The heartbeat's warning for a stalled recording. Before any decode
    has returned in this run, a long wait is usually a cold model cache
    downloading its weights (minutes), which /stop cannot speed up
    (roborev #9098)."""
    if not decode_returned():
        return (
            f"Recording STALLED for guild {gid}: the first transcription of "
            f"this run has taken >{STALL_OUTPUT_AGE_S}s. If the startup check "
            "warned that the model cache was cold, it is still downloading "
            "the weights (make prewarm avoids this); otherwise the sink may "
            "be stuck: try /stop then /scribe, or restart the bot."
        )
    return (
        f"Recording STALLED for guild {gid}: audio is waiting but no "
        f"transcription has finished in >{STALL_OUTPUT_AGE_S}s — the sink "
        "may be wedged. Try /stop then /scribe, or restart the bot."
    )


def _library():
    """The library, or None when it cannot be read: tables are then told
    apart by their tags alone, so a server with several fails closed
    (discord-transcript-bot-5p3)."""
    try:
        from src import library

        return library.load()
    except Exception as e:  # noqa: BLE001 - cannot tell the tables apart
        logger.warning(f"library unreadable, table lookup by tag only: {e}")
        return None


def _drain_and_close(sink, guild_id: int):
    """Stop a sink's voice thread (draining its transcriptions), then
    close it; each step guarded. The caller has already taken it out of
    ``guild_whisper_sinks``."""
    logger.debug(f"Tearing down the sink for guild {guild_id}.")
    for label, step in (
        ("stop_voice_thread", sink.stop_voice_thread),
        ("close", sink.close),
    ):
        try:
            step()
        except Exception as e:  # noqa: BLE001 - teardown continues
            logger.error(f"Sink {label} failed for guild {guild_id}: {e}")


class VoloBot(discord.Bot):
    """The Discord client plus everything tracked per guild.

    The per-guild registries below are keyed by guild id. A guild appears in
    ``guild_to_helper`` while the bot is in one of its voice channels, in
    ``guild_whisper_sinks`` while a recording is active, and in
    ``guild_is_recording`` with ``True`` for the same span (the flag is what
    the slash commands consult; the sink is what does the work).
    """

    def __init__(self, loop):
        super().__init__(
            command_prefix="!",
            loop=loop,
            activity=discord.CustomActivity(name="Monitoring voice subnets"),
        )
        self.guild_to_helper = {}  # guild_id -> GuildVoice
        self.guild_is_recording = {}  # guild_id -> bool
        self.guild_whisper_sinks = {}  # guild_id -> WhisperSink
        # guild_id -> the .txt of the guild's latest recording; outlives the
        # sink so /generate_pdf works after /stop and /disconnect.
        self.guild_last_session_file = {}
        # guild_id -> a recording of the session /scribe was asked to carry
        # on (its session id was given). Kept until the next /scribe, so a
        # voice-recovery restart stays in that session too.
        self.guild_continue_from = {}
        # guild_id -> token of a pending voice-thread restart; /stop and
        # /disconnect cancel it (cancel_voice_recovery).
        self._voice_recovery = {}
        self._is_ready = False
        self._heartbeat_task = None
        self._gateway_latency = None
        self._last_interaction_time = None
        # Process start, set once at construction (NOT in on_ready —
        # on_ready re-fires on every gateway reconnect, which would make
        # the dashboard uptime jump). Accurate from the first snapshot.
        self._started_at = time.time()
        self._connecting_guilds = set()
        self.health = HealthCheck()
        self.transcriber_type = transcriber_from_env()
        # Discord user id -> {"player", "character"}. Shared by reference
        # with every sink, so /add_player takes effect mid-session.
        self.player_map = load_player_map()

    async def on_ready(self):
        logger.info(f"Discord session open as {self.user}.")

        # on_ready can fire multiple times (Discord reconnection).
        # Only skip if the bot previously passed all health checks.
        if self._is_ready:
            logger.info("Reconnected — skipping health checks (already passed).")
            return

        # Unconditionally send a voice-state disconnect for every guild.
        # After a hard kill, Discord's voice servers may still hold a ghost
        # session, but the NEW gateway session won't populate guild.me.voice
        # with the old state — so we can't rely on checking me.voice.channel.
        # Sending channel=None is a no-op if we're not in voice, but clears
        # any ghost if we are. Run concurrently so N guilds don't serialize
        # the bot's readiness behind N×sleep.
        async def _ghost_cleanup(guild):
            logger.debug(
                f"Sending voice-state disconnect for guild {guild.name} (ghost cleanup)"
            )
            try:
                await guild.change_voice_state(channel=None)
            except Exception as e:
                logger.error(
                    f"Failed to send voice-state disconnect for {guild.name}: {e}"
                )

        if self.guilds:
            await asyncio.gather(
                *(_ghost_cleanup(g) for g in self.guilds), return_exceptions=True
            )

        # Run startup health checks in a thread so the blocking parts (the
        # whisper model load and its test decode) don't freeze the event loop.
        await asyncio.to_thread(self.health.run_all, autofix=True, bot=self)
        for line in self.health.summary().splitlines():
            logger.info(f"Health: {line}")
        if not self.health.all_ok():
            logger.error(
                "Critical health checks failed — bot will not accept commands until resolved."
            )
            return

        self._gateway_latency = self.latency
        self._is_ready = True
        self._write_runtime_state()  # ready, not yet connected

        # Sync slash commands ONCE, globally. Command definitions only
        # change when the code changes — not on every restart — and
        # global commands persist on Discord's side between runs, so a
        # restart does not require re-registering them.
        #
        # The previous per-guild sync loop re-registered commands for
        # every guild on every startup. With frequent restarts that
        # exhausts Discord's command-sync rate limit, and because
        # interaction ACKs share the same REST client, the global 429
        # backoff makes the bot miss the 3-second ACK deadline —
        # surfacing to the user as "The application did not respond" on
        # commands like /connect. One global sync is sufficient and
        # cheap; guild-scoped re-sync is not worth that failure mode.
        await self.sync_commands()
        logger.info("Synced global commands.")

        # Start the liveness heartbeat once the bot is ready. The _is_ready
        # short-circuit at the top of on_ready keeps a gateway reconnect
        # from spawning a second loop.
        self._start_heartbeat()

    def _start_heartbeat(self):
        if self._heartbeat_task and not self._heartbeat_task.done():
            return
        self._heartbeat_task = self.loop.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self):
        """Refresh bot_state.json on a fixed cadence so the dashboard can
        tell a live-but-quiet bot from a dead one, and log a loud warning
        when a recording guild's pipeline has stalled (audio waiting but
        nothing transcribed). Fully guarded — a heartbeat failure is a
        dashboard nicety and must never crash the bot.
        """
        while True:
            try:
                await asyncio.sleep(HEARTBEAT_INTERVAL_S)
                for gid in self._write_runtime_state():
                    logger.warning(_stall_warning(gid))
                cpu_alert = getattr(self, "_cpu_alert", None)
                if cpu_alert:
                    logger.warning(cpu_alert)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - heartbeat must not die loudly
                logger.debug(f"heartbeat iteration failed (ignored): {e}")

    async def on_application_command(self, ctx):
        self._last_interaction_time = time.time()

    async def on_application_command_error(self, ctx, error):
        """Any exception a slash command doesn't handle itself: log it and
        tell the user, instead of leaving Discord's "did not respond"."""
        await command_errors.report(ctx, error)

    async def on_voice_state_update(self, member, before, after):
        """Two jobs. (1) If the BOT itself left a channel (kicked, moved
        out, or a reconnect that failed), tear down that guild's helper,
        sink and recording flag so a later /connect + /scribe starts clean
        instead of failing with "Already recording". (2) Refresh the
        dashboard's live voice roster when someone joins or leaves a
        channel the bot is connected to.

        This is the ONLY handler for the event: registering another with
        ``@bot.event`` in main.py replaces this method outright (that is
        how discord.Client.event works), which is how the roster refresh
        silently stopped running (discord-transcript-bot-xnj). Add more
        handlers with ``@bot.listen()``.

        Best-effort and fully guarded — a failure here must never affect
        voice. The roster part only rewrites the small state JSON (same
        atomic path as every other transition) and only when the change
        actually touches one of our connected channels, so unrelated
        server-wide voice churn doesn't thrash the file.
        """
        try:
            if (
                self.user is not None
                and member.id == self.user.id
                and after.channel is None
                and before.channel is not None
            ):
                await self._on_bot_left_voice(before.channel.guild.id)
        except Exception as e:  # noqa: BLE001 - never fatal
            logger.error(f"on_voice_state_update: bot-left cleanup failed: {e}")
        try:
            connected = {
                getattr(getattr(h, "vc", None), "channel", None)
                for h in dict(self.guild_to_helper).values()
            }
            connected.discard(None)
            if before.channel in connected or after.channel in connected:
                self._write_runtime_state()
        except Exception as e:  # noqa: BLE001 - dashboard nicety, never fatal
            logger.debug(f"on_voice_state_update state refresh skipped: {e}")

    async def _on_bot_left_voice(self, guild_id):
        """Forget the guild's voice client and tear down its sink after the
        bot left a channel by any route other than /disconnect (which does
        this itself). The sink teardown joins the voice thread and waits
        for in-flight transcriptions, so it is offloaded off the loop."""
        helper = self.guild_to_helper.pop(guild_id, None)
        if helper:
            helper.set_vc(None)
        self.guild_is_recording.pop(guild_id, None)
        await asyncio.to_thread(self._close_and_clean_sink_for_guild, guild_id)
        self._write_runtime_state()

    def _write_runtime_state(self):
        """Best-effort snapshot of connected guilds / recording / uptime
        for the web dashboard. ENTIRELY guarded: this runs on lifecycle
        transitions including the hardened /stop|/disconnect teardown
        path, so a failure here must never propagate. Written atomically
        (tmp + os.replace) so the 3s dashboard poll never sees a torn
        file. Each guild is extracted independently — one bad guild
        can't blank the whole file.

        Returns the list of guild ids detected as STALLED this write (a
        recording guild whose output has stopped while audio backs up) so
        the heartbeat caller can log/alert. Always returns a list, even on
        the guarded failure path.
        """
        stalled_gids = []
        try:
            now = time.time()
            guilds = []
            for gid, helper in dict(self.guild_to_helper).items():
                try:
                    g = self.get_guild(gid)
                    vc = getattr(helper, "vc", None)
                    channel_obj = getattr(vc, "channel", None)
                    channel = getattr(channel_obj, "name", None)
                    sink = self.guild_whisper_sinks.get(gid)
                    session = getattr(sink, "session_file", None)
                    recording = bool(self.guild_is_recording.get(gid, False))
                    # Stall signals, both read-only off the sink: how long
                    # since a transcription last finished (kept or dropped;
                    # the transcript file's age was wrong for a noisy, quiet
                    # room, v8i), and how much audio is waiting in the
                    # sink's queue. A deep queue with nothing finishing is
                    # the wedged-pipeline case (the silent 45-min death); a
                    # quiet room keeps the queue shallow.
                    last_result = getattr(sink, "last_result_at", None)
                    output_age = (
                        now - last_result
                        if isinstance(last_result, (int, float))
                        else None
                    )
                    queue_depth = 0
                    vq = getattr(sink, "voice_queue", None)
                    if vq is not None:
                        try:
                            queue_depth = vq.qsize()
                        except Exception:  # noqa: BLE001
                            queue_depth = 0
                    # Transcriptions submitted and not finished, and how
                    # long they have gone without a result (aw7).
                    inflight, waiting_since = 0, None
                    pending = getattr(sink, "pending_work", None)
                    if callable(pending):
                        try:
                            inflight, waiting_since = pending()
                        except Exception:  # noqa: BLE001
                            inflight, waiting_since = 0, None
                    work_age = (
                        now - waiting_since
                        if isinstance(waiting_since, (int, float))
                        else None
                    )
                    stalled = bool(
                        recording
                        and (
                            (work_age is not None and work_age > STALL_OUTPUT_AGE_S)
                            or (
                                queue_depth >= STALL_QUEUE_DEPTH
                                and output_age is not None
                                and output_age > STALL_OUTPUT_AGE_S
                            )
                        )
                    )
                    if stalled:
                        stalled_gids.append(gid)
                    guilds.append(
                        {
                            "guild_id": gid,
                            "guild": getattr(g, "name", None),
                            "channel": channel,
                            "recording": recording,
                            "session_file": (
                                os.path.basename(session) if session else None
                            ),
                            "output_age": (
                                round(output_age, 1) if output_age is not None else None
                            ),
                            "queue_depth": queue_depth,
                            "inflight": inflight,
                            "stalled": stalled,
                            # Current voice-channel roster so the dashboard
                            # can offer to name people who are present but
                            # haven't spoken yet (read-only; bot is never
                            # signalled by the resulting edit).
                            "members": [
                                {
                                    "id": getattr(m, "id", None),
                                    "name": getattr(m, "name", None),
                                    "display_name": getattr(m, "display_name", None),
                                }
                                for m in (getattr(channel_obj, "members", None) or [])
                            ],
                        }
                    )
                except Exception as e:  # noqa: BLE001 - never fail a write
                    logger.debug(f"runtime-state: skipped guild {gid}: {e}")
            # Hot-and-idle detection (discord-transcript-bot-309): a core
            # pegged while nothing is queued and nothing has been produced
            # for a while is a spinning thread, not work. Busy rooms keep
            # output_age small, so a CPU backend at 400% mid-game never trips.
            cpu_pct = _sample_cpu_pct(self)
            idle = all(
                g["queue_depth"] == 0
                and (g["output_age"] is None or g["output_age"] >= IDLE_OUTPUT_AGE_S)
                for g in guilds
            )
            self._cpu_alert = None
            if cpu_pct is not None and cpu_pct >= HIGH_CPU_PCT and idle:
                self._cpu_alert = (
                    f"Process CPU at {cpu_pct:.0f}% while transcription is idle "
                    f"(nothing queued, no output for ≥{IDLE_OUTPUT_AGE_S}s) — a "
                    f"thread is spinning. Run `kill -USR1 {os.getpid()}` to write "
                    "a ranked stack dump to .logs/thread_dump-*.txt "
                    "(discord-transcript-bot-309)."
                )
            state = {
                "updated_at": time.time(),
                "started_at": self._started_at,
                "cpu_pct": cpu_pct,
                "guilds": guilds,
            }
            os.makedirs(os.path.dirname(BOT_STATE_FILE), exist_ok=True)
            tmp = BOT_STATE_FILE + ".tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(state, f)
                os.replace(tmp, BOT_STATE_FILE)
            except Exception:
                # Don't leave an orphaned .tmp behind if json.dump or
                # replace fails — re-raise to the outer guard after.
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
        except Exception as e:  # noqa: BLE001 - dashboard nicety, never fatal
            logger.debug(f"runtime-state write failed (ignored): {e}")
        return stalled_gids

    def _close_and_clean_sink_for_guild(self, guild_id: int):
        """Untrack and tear down the guild's sink: stop its voice thread
        (which drains the in-flight transcriptions), then close it.

        The sink is popped from the registry before anything else so that a
        failing step cannot leak it or leave a stale entry for the next
        /scribe to trip over. Each step is guarded on its own, so one
        failure neither skips the next nor reaches the /stop or /disconnect
        command."""
        sink: Optional[WhisperSink] = self.guild_whisper_sinks.pop(guild_id, None)
        if sink is None:
            return
        _drain_and_close(sink, guild_id)

    def start_recording(self, ctx: discord.context.ApplicationContext) -> bool:
        """Begin transcribing the guild's voice channel.

        Returns True when recording is on, False when the sink could not be
        started — the caller must tell the user, because nothing is being
        transcribed (discord-transcript-bot-vjm). Never raises.
        """
        ok = False
        try:
            self.start_whisper_sink(ctx)
            self.guild_is_recording[ctx.guild_id] = True
            ok = True
        except Exception as e:  # noqa: BLE001 - reported via the return value
            logger.error(f"Could not start the sink: {e}")
            # Undo whatever got started. If vc.start_recording succeeded and
            # the voice thread then failed to start, Pycord's recorder would
            # keep feeding a sink nobody drains, and every later /scribe
            # would hit "Already recording" until a /disconnect
            # (roborev #6411). stop_recording guards the not-recording case.
            try:
                self.stop_recording(ctx)
            except Exception as stop_err:  # noqa: BLE001 - best-effort undo
                logger.error(f"Error undoing a failed recording start: {stop_err}")
            # A half-built sink (constructed but vc.start_recording raised)
            # must not linger as "already active" for the next /scribe.
            self._close_and_clean_sink_for_guild(ctx.guild_id)
        self._write_runtime_state()  # recording state changed
        return ok

    # Per-speaker buffer cap handed to the sink: the most recent bytes kept
    # when Discord delivers one large block after a silence.
    SINK_DATA_LENGTH = 50000
    # How many people the sink buffers at once; a table never nears it.
    SINK_MAX_SPEAKERS = 10

    def start_whisper_sink(self, ctx: discord.context.ApplicationContext):
        """Build the guild's sink, tag the session, and hand the sink to
        Pycord's recorder; then start the sink's own voice thread."""
        guild_id = ctx.guild_id
        if guild_id in self.guild_whisper_sinks:
            logger.debug(f"Guild {guild_id} already has a sink; not starting another.")
            return

        sink = WhisperSink(
            data_length=self.SINK_DATA_LENGTH,
            max_speakers=self.SINK_MAX_SPEAKERS,
            transcriber_type=self.transcriber_type,
            player_map=self.player_map,
        )
        self._tag_session(ctx, sink)
        self.guild_last_session_file[guild_id] = sink.session_file

        async def recorder_stopped(stopped: WhisperSink, ctx):
            # Pycord schedules this on the loop when the recorder stops.
            # The teardown joins the voice thread, so it runs off-loop;
            # pop-first makes it idempotent with end_recording_session.
            # A late call for a sink that has since been replaced leaves
            # the newer recording alone.
            gid = ctx.guild_id
            if self.guild_whisper_sinks.get(gid) is not stopped:
                logger.debug(f"Guild {gid}: recorder stopped (already torn down).")
                return
            # Every deliberate stop (/stop, /disconnect, shutdown, a failed
            # start, a voice-thread restart, the bot leaving voice) clears
            # the flag before the recorder stops. Still set means Pycord
            # stopped it on its own: its packet or event router raised, or
            # it dropped the voice connection itself (a failed reconnect,
            # close code 4014/4021...; roborev #8989). Left set, /scribe
            # said "Already recording" and the watchdog saw no sink while
            # nothing was transcribed (7ox).
            unexpected = bool(self.guild_is_recording.get(gid))
            notice = RECORDER_STOPPED_NOTICE
            if unexpected:
                vc = getattr(self.guild_to_helper.get(gid), "vc", None)
                if vc is not None and vc.is_connected():
                    logger.warning(
                        f"Guild {gid}: Pycord stopped the recorder on its own "
                        "(see its 'Error in' log line above); recording has "
                        "ended."
                    )
                else:
                    logger.warning(
                        f"Guild {gid}: the voice connection dropped and "
                        "stopped the recorder; recording has ended."
                    )
                    notice = VOICE_LOST_NOTICE
                self.guild_is_recording[gid] = False
            else:
                logger.debug(f"Guild {gid}: recorder stopped.")
            await asyncio.to_thread(self._close_and_clean_sink_for_guild, gid)
            if not unexpected:
                return
            self._write_runtime_state()
            try:
                await ctx.channel.send(notice)
            except Exception as e:  # noqa: BLE001 - the log line stands
                logger.warning(f"Could not post the recorder-stopped notice: {e}")

        def voice_thread_died(exc):
            # Runs on the dying voice thread. Everything else (the teardown,
            # which joins this very thread, and the restart) belongs on the
            # loop, and only run_coroutine_threadsafe may hand it there.
            asyncio.run_coroutine_threadsafe(
                self._recover_voice_thread(ctx, sink, exc), self.loop
            )

        # Registered before vc.start_recording so a failure there (e.g.
        # RecordingException) leaves a sink start_recording can find and
        # close, rather than an orphaned executor + open capture.
        self.guild_whisper_sinks[guild_id] = sink
        self.guild_to_helper[guild_id].vc.start_recording(sink, recorder_stopped, ctx)
        sink.start_voice_thread(on_exception=voice_thread_died)

    VOICE_RESTART_DELAY_S = 5

    def cancel_voice_recovery(self, guild_id) -> bool:
        """Cancel a pending voice-thread restart; True if there was one.
        Between its teardown and its restart the guild looks not-recording,
        so without this a /stop there was answered "Not recording" and then
        overridden 5s later (roborev #6513)."""
        return self._voice_recovery.pop(guild_id, None) is not None

    async def _recover_voice_thread(self, ctx, sink, error) -> bool:
        """The voice thread died: end that recording, wait, start a new one,
        and say so in the channel either way. Returns whether recording
        restarted. Does nothing if the recording was already stopped or
        replaced, since then nobody is waiting on this sink."""
        guild_id = ctx.guild_id
        if self.guild_whisper_sinks.get(guild_id) is not sink:
            return False
        logger.warning(
            f"Voice thread for guild {guild_id} died ({error}); restarting "
            f"the recording in {self.VOICE_RESTART_DELAY_S}s."
        )
        token = object()
        self._voice_recovery[guild_id] = token
        try:
            await self.end_recording_session(ctx)
        except Exception as e:  # noqa: BLE001 - still try to restart
            logger.error(f"Teardown after a voice thread failure failed: {e}")
        await asyncio.sleep(self.VOICE_RESTART_DELAY_S)
        # /stop, /disconnect or a new /scribe in the meantime: leave it alone.
        if self._voice_recovery.get(guild_id) is not token:
            return False
        self._voice_recovery.pop(guild_id, None)
        if guild_id not in self.guild_to_helper or self.guild_is_recording.get(
            guild_id
        ):
            return False
        ok = self.start_recording(ctx)
        notice = (
            "Transcription hit an error and restarted. A few seconds may be missing."
            if ok
            else "Transcription hit an error and could not restart. Run `/scribe` again."
        )
        try:
            await ctx.channel.send(notice)
        except Exception as e:  # noqa: BLE001 - the restart matters more
            logger.warning(f"Could not post the restart notice: {e}")
        return ok

    def _tag_session(self, ctx, whisper_sink) -> None:
        """Write the recording's group/game/campaign/session sidecar
        (src/sessions.py) next to its transcript. Best-effort: a missing or
        broken library.yml leaves the recording untagged, never unrecorded."""
        try:
            helper = self.guild_to_helper.get(ctx.guild_id)
            channel = getattr(getattr(helper, "vc", None), "channel", None)
            model = campaigns.for_recording(os.path.abspath(whisper_sink.session_file))
            # The campaign last used here, else the library's binding (5bd).
            group, campaign = model.default_for(
                ctx.guild_id, getattr(channel, "id", None)
            )
            meta = sessions.build_meta(
                model.lib,
                guild_id=ctx.guild_id,
                guild=getattr(ctx.guild, "name", None),
                channel_id=getattr(channel, "id", None),
                channel=getattr(channel, "name", None),
                group=group,
                campaign=campaign,
            )
            earlier = getattr(self, "guild_continue_from", {}).get(ctx.guild_id)
            earlier_meta = sessions.read_meta(earlier) if earlier else None
            if earlier_meta is not None:
                # /scribe session_id:<id>: carry that session on.
                sessions.ensure_session_id(earlier)
                earlier_meta = sessions.read_meta(earlier) or earlier_meta
                joined = sessions.continued_meta(replace(meta), earlier_meta)
                if joined.key == earlier_meta.key:
                    meta = joined
                else:
                    # An earlier recording with no campaign and no server on
                    # its tag has a key nothing recorded here can share;
                    # joining would leave two sessions with one id
                    # (roborev #7158). /scribe reports it was not joined.
                    logger.warning(
                        f"Cannot continue session {earlier_meta.key}: a new "
                        f"recording here would be {joined.key}. Starting a "
                        "new session; give the old one a campaign to join it."
                    )
            sessions.write_meta(whisper_sink.session_file, meta)
            # Joins the session's existing id after a restart, else a new one.
            meta.session_id = sessions.ensure_session_id(whisper_sink.session_file)
            whisper_sink.session_meta = meta
            if meta.campaign:
                logger.info(
                    f"Session tagged {meta.key} (group={meta.group}, game={meta.game})"
                )
            else:
                logger.warning(
                    f"Recording in guild {ctx.guild_id} matches no group in "
                    "library/library.yml; it is untagged (scripts/tag_session.py "
                    "can tag it later)."
                )
        except Exception as e:  # noqa: BLE001 - tagging must never block /scribe
            logger.warning(f"Could not tag session: {e}")

    def stop_recording(self, ctx: discord.context.ApplicationContext):
        """Ask Pycord's recorder to stop and clear the recording flag.
        Without a voice client there is nothing to do and nothing changes."""
        vc = ctx.guild.voice_client
        if vc is None:
            return
        self.guild_is_recording[ctx.guild_id] = False
        # vc can exist without an active recorder: a stale-True flag, or
        # Pycord recreated the reader after a voice reconnect.
        # vc.stop_recording() raises RecordingException then; guard and
        # swallow so teardown (and the /stop|/disconnect command) continues
        # instead of aborting mid-cleanup.
        try:
            if vc.is_recording():
                vc.stop_recording()
        except RecordingException as e:
            logger.debug(f"stop_recording: nothing to stop ({e}); continuing.")

    def cleanup_sink(self, ctx: discord.context.ApplicationContext):
        self._close_and_clean_sink_for_guild(ctx.guild_id)

    async def end_recording_session(self, ctx: discord.context.ApplicationContext):
        """Tear down an active recording for ctx's guild: stop the voice
        recording, clear the recording flag, and close/remove the sink.

        Shared by /stop and /disconnect. Before this existed, /disconnect
        skipped the teardown, so disconnecting while recording left
        guild_is_recording stuck True — a later /scribe (even after
        reconnecting) failed with "Already recording" — and leaked the
        sink's file handle + voice thread. No-op if not recording.

        Must be awaited on the event loop. stop_recording() runs
        vc.stop_recording(), which schedules the async stop callback via
        loop.create_task() — that scheduling is NOT thread-safe off the
        loop, so stop_recording() stays on the loop thread.

        TRADEOFF (not a full offload): Pycord's AudioReader._stop() also
        runs packet_router.join(timeout=5) + _drain_all_decoders()
        synchronously before that create_task. So a bounded blocking
        segment stays on the loop here — typically ~ms (PacketRouter.stop
        sets the end flag and notifies the waiter, and the drain just
        queues buffered packets via WhisperSink.write), worst case 5s if
        the router thread is wedged. This is deliberate: moving it off
        the loop reintroduces the non-thread-safe create_task. The
        genuinely long part (cleanup_sink → voice-thread join, ~Whisper
        latency, can be 10s+) IS offloaded via asyncio.to_thread so a
        concurrent interaction can still be ACKed during normal teardown.
        """
        guild_id = ctx.guild_id
        if not self.guild_is_recording.get(guild_id, False):
            return
        # Each step is independently guarded and the flag is always
        # cleared, so a failure in one step can't leave the guild stuck
        # "recording" or propagate into the /stop|/disconnect command
        # (which would 404 the interaction and look like the bot died).
        try:
            # On the loop thread: safe create_task scheduling, but also a
            # bounded (~ms, ≤5s worst-case) packet_router join — see the
            # method docstring's TRADEOFF note.
            self.stop_recording(ctx)
        except Exception as e:
            logger.error(f"end_recording_session: stop_recording failed: {e}")
        self.guild_is_recording[guild_id] = False
        try:
            await asyncio.to_thread(self.cleanup_sink, ctx)
        except Exception as e:
            logger.error(f"end_recording_session: cleanup_sink failed: {e}")
        self._write_runtime_state()  # recording stopped (still connected)

    def session_file_for_export(self, guild_id, channel_id=None) -> Optional[str]:
        """The recording /generate_pdf exports for ``guild_id``: the one
        this process last started there, else (after a restart) the newest
        tagged with the guild on disk. None when there is none.

        ``channel_id`` is where the caller is (their voice channel, else
        the channel the command was typed in; None from a DM). Only the
        caller's table's recordings count (``sessions.caller_table``: the
        group bound to that channel or to the whole server, else the table
        that last recorded in that voice channel, else the server's only
        table; never a group bound to other channels), so one
        table of a shared server never gets another's session; when which
        table is meant cannot be told, None (discord-transcript-bot-5p3)."""
        lib = _library()
        transcripts = os.path.join(os.getcwd(), "transcripts")
        table = sessions.caller_table(guild_id, channel_id, transcripts, lib)
        if table is None:
            return None
        path = self.guild_last_session_file.get(guild_id)
        if path:
            meta = sessions.read_meta(path)
            # Another table's, or a tag that cannot be read: not the caller's.
            if meta is None or sessions.table_of(meta, lib) != table:
                path = None
        if path:
            if os.path.exists(path):
                return path
            # The sink creates the .txt on the first line, so a recording
            # nobody has spoken in yet has only its .meta.json. Keep it: its
            # session's earlier recordings (a restart mid-game) are joined by
            # sessions.session_transcript, and a session with no text yet
            # reads as empty to every caller, rather than as the previous
            # session (roborev #6511, #6521). With neither file the
            # recording was deleted: fall back to disk.
            if sessions.meta_path(path).exists():
                return path
        found = sessions.latest_for_guild(guild_id, transcripts, table=table, lib=lib)
        return str(found) if found else None

    async def update_player_map(self, ctx: discord.context.ApplicationContext) -> int:
        """Add every guild member missing from the roster, keeping the
        entries that exist (other guilds' and hand-edited ones). Returns the
        number of members added. Starts from the file on disk when one is
        configured, so edits made since startup are not undone."""
        roster = load_player_map(PLAYER_MAP_FILE_PATH)
        added = 0
        for member in ctx.guild.members:
            if member.id in roster:
                continue
            roster[member.id] = {
                "player": member.name,
                "character": member.display_name,
            }
            added += 1
        self.player_map = roster
        logger.info(f"Roster synced: {added} added, {len(roster)} entries in all.")
        if PLAYER_MAP_FILE_PATH:
            player_map_store.save(PLAYER_MAP_FILE_PATH, roster)
        return added

    def upsert_player_entry(self, user_id, player, character):
        """Add or update one Discord-user → player/character mapping.

        Mutates self.player_map IN PLACE — an already-running
        WhisperSink holds that same dict, so a person added mid-call is
        attributed correctly for the rest of the session immediately
        (this is the whole point: name someone who's on the call now).
        Persists by merging into the on-disk file so other guilds' and
        hand-edited entries are preserved.

        Returns True if saved to disk, False if no PLAYER_MAP_FILE_PATH
        is configured (in-memory only — lost on restart). Raises only on
        a real file IO/parse error so the caller can report it.
        """
        user_id = int(user_id)
        self.player_map[user_id] = {
            "player": player,
            "character": character,
        }  # live for the running session
        if not PLAYER_MAP_FILE_PATH:
            return False
        # Disk read / non-dict guard / atomic merge-write lives in the
        # shared player_map_store so the web dashboard's roster editor
        # persists identically. A non-mapping file raises ValueError (the
        # in-memory entry above still applies); the /add_player caller
        # surfaces it. Mid-call writes can race a live session — the store
        # writes atomically (tmp + os.replace) so the roster is never torn.
        player_map_store.upsert(PLAYER_MAP_FILE_PATH, user_id, player, character)
        return True

    async def stop_and_cleanup(self):
        """Process shutdown: stop every recording and drain and close its
        sink, then leave every voice channel. Never raises; a failure is
        logged and the rest of the teardown still runs.

        Drain first, leave second, the order /disconnect uses
        (discord-transcript-bot-jyd). Leaving voice first fired
        on_voice_state_update, whose sink teardown ran in a thread nobody
        awaited: "Shutdown cleanup finished" was logged with transcriptions
        still in flight, and they reached the file only because Python
        joins executor threads at exit.

        Every recorder is stopped before any sink drains, and the sinks
        drain at the same time: one guild after another let a second guild
        keep recording through the first one's drain, and two busy guilds
        needed up to twice DRAIN_TIMEOUT_S, past the dashboard's
        OWN_STOP_WAIT_S (discord-transcript-bot-brg)."""
        try:
            # Stop the liveness heartbeat so it doesn't rewrite state mid-
            # teardown or outlive the shutdown.
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
            draining = []
            for guild_id in list(self.guild_whisper_sinks):
                self.guild_is_recording[guild_id] = False
                # Taken out of the registry before the recorder stops:
                # Pycord then schedules recorder_stopped, which tears down
                # whatever sink is still registered, in a thread this
                # shutdown would not await (roborev #8899).
                sink = self.guild_whisper_sinks.pop(guild_id, None)
                vc = getattr(self.guild_to_helper.get(guild_id), "vc", None)
                # On the loop thread: Pycord's stop schedules a task (see
                # end_recording_session).
                try:
                    if vc is not None and vc.is_recording():
                        vc.stop_recording()
                except Exception as e:  # noqa: BLE001 - teardown continues
                    logger.debug(f"Shutdown: stop_recording for {guild_id}: {e}")
                if sink is not None:
                    draining.append((guild_id, sink))
            # Each joins its voice thread (which flushes every buffered
            # speaker), waits up to DRAIN_TIMEOUT_S for the in-flight
            # transcriptions, then closes the file; off the loop, together.
            # _drain_and_close guards its own steps and never raises.
            await asyncio.gather(
                *(
                    asyncio.to_thread(_drain_and_close, sink, guild_id)
                    for guild_id, sink in draining
                )
            )
            if draining:
                logger.debug(f"Sinks closed at shutdown: {[g for g, _ in draining]}")
            for vc in list(self.voice_clients):
                try:
                    await vc.disconnect(force=True)
                except Exception:  # noqa: BLE001 - best effort on the way out
                    pass
            self.guild_to_helper.clear()
        except Exception as e:  # noqa: BLE001
            logger.error(f"Shutdown cleanup hit an error: {e}")
        finally:
            logger.info("Shutdown cleanup finished.")
