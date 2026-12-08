"""CallSession: runs one phone call from first ring to hang-up.

Three things happen *at the same time* during a call, each as an asyncio task:

  1. Twilio reader (the `run` loop): receives 20 ms audio frames, forwards them
     to Deepgram, feeds the VAD, and records them.
  2. STT reader (`_read_stt`): receives transcripts from Deepgram and decides
     when the caller has finished their turn.
  3. Responder (`_respond`): streams the LLM reply, turns each sentence into
     speech, and sends audio to Twilio.

Barge-in, i.e. the caller talking over the agent:
  VAD hears speech while the responder is active or audio is still playing
  -> cancel the responder task (stops the LLM and TTS streams mid-flight)
  -> send Twilio `clear` (drops audio it buffered but hasn't played)
  -> the caller's new words become the next turn.

Pipelining for latency: the reply is split into sentences. TTS for sentence 1
starts the moment it's written, while the LLM is still writing sentence 2,
so audio reaches the caller long before the full reply exists.

Which business the agent answers for is decided by the number the caller
dialled (passed by Twilio as a custom parameter). One server, many businesses.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from frontdesk.audio.recorder import CallRecorder
from frontdesk.audio.vad import SAMPLE_RATE, VadSegmenter
from frontdesk.business import Business, BusinessDirectory
from frontdesk.config import Settings
from frontdesk.db.repo import CustomerProfile, Repo
from frontdesk.llm.agent import Agent, ChatClient
from frontdesk.llm.prompts import VOICEMAIL_LINE, build_system_prompt, greeting
from frontdesk.llm.tools import BookingHook, ToolContext
from frontdesk.phone import normalize_phone
from frontdesk.pipeline.costs import CallCost
from frontdesk.pipeline.latency import TurnTimer
from frontdesk.state.session_store import CallState, SessionStore
from frontdesk.stt.deepgram import STTStream
from frontdesk.telephony import twilio_stream as ts
from frontdesk.telephony.actions import CallActions
from frontdesk.timeutil import now_local
from frontdesk.tts.aura import TTSClient

log = logging.getLogger(__name__)

MAX_STT_RECONNECTS = 1
FALSE_START_WAIT_S = 1.0  # after a false start, how long to wait for new words before answering
STT_START_TIMEOUT_S = 3.0
STT_CLOSE_TIMEOUT_S = 3.0


async def _close_quietly(stt: STTStream) -> None:
    """Close a speech-to-text connection, giving up after a few seconds.

    Deepgram's own close is already time-limited; this guard covers any STT
    implementation, because cleanup must never be able to hang a call.
    """
    with contextlib.suppress(Exception):
        await asyncio.wait_for(stt.close(), STT_CLOSE_TIMEOUT_S)


STT_FAILURE_LINE = {
    "en": "Sorry, we're having technical trouble. Please leave a message after the tone.",
    "es": "Lo sentimos, tenemos un problema técnico. Por favor deje un mensaje después del tono.",
}


@dataclass
class CallSummary:
    """Handed to the end-of-call hook (notifications, logging)."""

    call_sid: str
    business_id: str
    from_number: str
    outcome: str
    language: str
    transcript_text: str
    appointment_id: int | None


@dataclass
class Services:
    """Everything a call needs. services.py builds real ones; tests build fakes."""

    settings: Settings
    repo: Repo
    store: SessionStore
    businesses: BusinessDirectory
    llm_client: ChatClient
    tts: TTSClient
    stt_factory: Callable[[], STTStream]
    vad_factory: Callable[[], VadSegmenter]
    actions: CallActions | None = None
    on_booking: BookingHook | None = None
    on_call_end: Callable[[CallSummary], Awaitable[None]] | None = None
    # Local wall-clock time. None = the real time (in the business's timezone).
    # Tests and evals set a fixed time so "tomorrow at 3" means the same thing every run.
    clock: Callable[[], datetime] | None = None


@dataclass
class BargeIn:
    caller_started: float  # loop time the caller started speaking
    cleared: float  # loop time we sent Twilio `clear`

    @property
    def reaction_ms(self) -> float:
        return round((self.cleared - self.caller_started) * 1000, 1)


@dataclass
class CallMetrics:
    """Collected during the call; tests and evals read these directly."""

    turns: list[dict[str, Any]] = field(default_factory=list)
    barge_ins: list[BargeIn] = field(default_factory=list)
    tts_chars: int = 0
    cost: CallCost | None = None


class CallSession:
    def __init__(self, services: Services, send: Callable[[str], Awaitable[None]]) -> None:
        self.s = services
        self.cfg = services.settings
        self.send = send
        self.loop = asyncio.get_running_loop()
        self.recorder = CallRecorder()
        self.vad = services.vad_factory()
        self.metrics = CallMetrics()

        self.stream_sid = ""
        self.business: Business = services.businesses.default
        self.state = CallState(call_sid="")
        self.profile = CustomerProfile()
        self.ctx: ToolContext | None = None
        self.agent: Agent | None = None
        self.stt: STTStream | None = None
        self.stt_task: asyncio.Task[None] | None = None
        self.false_starts = 0  # replies taken back because the caller was still talking
        self.awaiting_more_words = False
        self.reply_stopped = False  # set by barge-in so the cancelled reply sends no more audio
        self.stt_reconnects = 0  # fresh Deepgram connections opened after a mid-call failure
        self.response_task: asyncio.Task[None] | None = None
        self.caller_line_saved: asyncio.Task[None] | None = None  # latest caller transcript write
        self.awaiting_mark: str | None = None  # final mark of the last reply, not yet echoed
        self.mark_counter = 0
        # One mark per sentence: Twilio echoes a mark once the audio before it has
        # PLAYED, so these tell us exactly which sentences the caller really heard.
        self.sentence_marks: list[tuple[str, str]] = []  # (mark name, sentence) for the current reply
        self.played_marks: set[str] = set()
        self.turn_index = 0
        self.current_timer: TurnTimer | None = None
        self.last_turn: dict[str, Any] | None = None  # latency record of the latest reply
        self.last_turn_id: int | None = None
        self.side_tasks: set[asyncio.Task[None]] = set()  # background cleanup work
        self.finished = False

        # Turn-taking state
        self.pending_parts: list[str] = []  # final transcript pieces of the current caller turn
        self.has_interim = False  # Deepgram is still refining words not yet final
        self.utterance_language = ""
        self.speech_end_at: float | None = None
        self.finalized_this_pause = False
        self.last_final_at: float | None = None

    # ------------------------------------------------------------------ main loop

    async def run(self, receive: Callable[[], Awaitable[str]]) -> None:
        """Process Twilio messages until the stream stops or the socket closes."""
        try:
            while True:
                event = ts.parse_message(await receive())
                if isinstance(event, ts.StartEvent):
                    await self.on_start(event)
                elif isinstance(event, ts.MediaEvent):
                    await self.on_media(event)
                elif isinstance(event, ts.MarkEvent):
                    await self.on_mark(event.name)
                elif isinstance(event, ts.DtmfEvent):
                    await self.on_dtmf(event.digit)
                elif isinstance(event, ts.StopEvent):
                    break
        finally:
            await self.finish()

    def now(self) -> float:
        return self.loop.time()

    def wall_clock(self) -> datetime:
        """Local date and time where the business is, as the caller would read it off a clock."""
        return self.s.clock() if self.s.clock is not None else now_local(self.business.timezone)

    # ------------------------------------------------------------------ call start

    async def on_start(self, ev: ts.StartEvent) -> None:
        self.stream_sid = ev.stream_sid
        phone = normalize_phone(ev.from_number)
        self.business = self.s.businesses.for_number(ev.to_number)
        repo = self.s.repo
        await repo.start_call(ev.call_sid, phone, self.business.id)
        profile = await repo.lookup_customer(self.business.id, phone, now=self.wall_clock())

        self.state = CallState(call_sid=ev.call_sid, business_id=self.business.id, from_number=phone)
        greet = greeting(self.business, profile, "en")
        system = build_system_prompt(self.business, self.wall_clock(), profile, "en", phone)
        self.profile = profile
        self.state.messages = [{"role": "system", "content": system}, {"role": "assistant", "content": greet}]
        self.ctx = ToolContext(
            repo=repo, state=self.state, business=self.business, on_booking=self.s.on_booking, now=self.wall_clock,
        )
        self.agent = Agent(self.s.llm_client, self.cfg.llm_model, self.ctx)
        await self.s.store.save(self.state)

        try:
            self.stt = self.s.stt_factory()
            await self.stt.start()
        except Exception:
            # Without speech recognition we can't converse; don't leave the caller in silence.
            log.exception("STT failed to start for %s", ev.call_sid)
            self.stt = None
            self.ctx.pending_action = "voicemail"
            self.state.outcome = "voicemail"
            self._start_response(self._fixed([STT_FAILURE_LINE["en"]]), timer=None, log_text=True)
            return
        self.stt_task = asyncio.create_task(self._read_stt())
        await repo.add_transcript(ev.call_sid, "agent", greet)
        self._start_response(self._fixed([greet]), timer=None, log_text=False)

    # ------------------------------------------------------------------ inbound audio

    async def on_media(self, ev: ts.MediaEvent) -> None:
        self.recorder.add_inbound(ev.payload)
        if self.stt is not None:
            stt = self.stt
            try:
                await stt.send(ev.payload)
            except Exception:
                log.warning("STT send failed", exc_info=True)
                await self._stt_lost(stt)
        processed_ms = self.vad.samples_seen * 1000 // SAMPLE_RATE
        for vad_event in self.vad.push_mulaw(ev.payload):
            processed_ms = self.vad.samples_seen * 1000 // SAMPLE_RATE
            # Convert "position in the audio stream" into a wall-clock time:
            # the event happened (processed - event position) ms before now.
            happened_at = self.now() - (processed_ms - vad_event.stream_ms) / 1000
            if vad_event.kind == "speech_start":
                self.speech_end_at = None  # a new utterance: any earlier end time is stale
                if self.agent_busy():
                    await self.barge_in(caller_started=happened_at)
            elif vad_event.kind == "speech_pause":
                # Don't wait for Deepgram's own (slower) endpointing. At the first short
                # pause, ask it to finalise what it has heard. That round trip then
                # overlaps with the rest of our end-of-turn silence wait, so the final
                # transcript is usually already here when we decide the caller is done.
                await self._finalize_stt()
                self.finalized_this_pause = True
            else:
                self.speech_end_at = happened_at
                if not self.finalized_this_pause:  # e.g. pause and end thresholds configured equal
                    await self._finalize_stt()
                self.finalized_this_pause = False
                await self.maybe_trigger(source="vad")

    async def _finalize_stt(self) -> None:
        # Always sent, even if nothing is pending: for a short "yes" Deepgram may not
        # have sent an interim result yet, and Finalize costs nothing when there's nothing to flush.
        if self.stt is not None:
            stt = self.stt
            try:
                await stt.finalize()
            except Exception:
                log.warning("STT finalize failed", exc_info=True)
                await self._stt_lost(stt)

    async def _stt_lost(self, failed: STTStream) -> None:
        """Speech-to-text broke mid-call (e.g. Deepgram stopped accepting audio).

        Try one fresh connection: the caller may lose a few words but the call
        goes on. If that fails too, say so and take a voicemail, so the caller is
        never left talking to silence.
        """
        if self.stt is not failed:
            return  # this failure was already handled (e.g. by the reader and the sender both)
        old, self.stt = self.stt, None
        if self.stt_task is not None:
            self.stt_task.cancel()  # its connection is gone; the new one gets a new reader
        if old is not None:
            # Closing a stuck connection takes a while; don't make the caller wait for it.
            self._background(_close_quietly(old))
        if self.finished:
            return
        if self.stt_reconnects < MAX_STT_RECONNECTS:
            self.stt_reconnects += 1
            try:
                new = self.s.stt_factory()
                await asyncio.wait_for(new.start(), STT_START_TIMEOUT_S)
            except Exception:
                log.warning("STT reconnect failed", exc_info=True)
            else:
                log.info("STT reconnected for %s", self.state.call_sid)
                self.stt = new
                self.stt_task = asyncio.create_task(self._read_stt())
                return
        if self.ctx is None or self.ctx.pending_action:
            return  # already ending the call (transfer, voicemail or hang-up)
        await self._cancel_response()
        self.ctx.pending_action = "voicemail"
        self.state.outcome = "voicemail"
        line = STT_FAILURE_LINE.get(self.state.language, STT_FAILURE_LINE["en"])  # in the caller's language
        self._start_response(self._fixed([line]), timer=None, log_text=True)

    def _background(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run cleanup work without waiting for it; finish() still waits (briefly) for it."""
        task = asyncio.create_task(coro)
        self.side_tasks.add(task)
        task.add_done_callback(self.side_tasks.discard)

    def agent_busy(self) -> bool:
        """Is the agent thinking or talking (including audio still queued at Twilio)?"""
        responding = self.response_task is not None and not self.response_task.done()
        return responding or self.awaiting_mark is not None

    async def barge_in(self, caller_started: float) -> None:
        # Had any of this reply's audio gone out yet? If not, the caller never heard
        # us start: they just paused mid-sentence and carried on (a "false start").
        false_start = self.current_timer is not None and self.current_timer.t_first_audio is None
        if self.current_timer is not None:
            self.current_timer.interrupted = True
        if self.ctx is not None:
            if self.ctx.pending_action and self.ctx.outcome_before_action is not None:
                # The transfer or voicemail is called off, so the call record mustn't say it happened.
                self.state.outcome = self.ctx.outcome_before_action
                self.ctx.outcome_before_action = None
                self._background(self.s.repo.update_call(self.state.call_sid, outcome=self.state.outcome or "no_action"))
            self.ctx.pending_action = ""  # caller has more to say; don't hang up or transfer yet
        # Stop the audio FIRST: no more chunks from the reply, and Twilio drops what
        # it has queued. The reply's bookkeeping (database writes) can finish after.
        self.reply_stopped = True
        if self.response_task is not None and not self.response_task.done():
            self.response_task.cancel()
        if not false_start:
            await self.send(ts.clear_message(self.stream_sid))
        await self._cancel_response()
        if false_start and await self._undo_unheard_turn():
            # Nothing reached Twilio, so there was nothing to clear and, from the
            # caller's side, no interruption happened at all.
            self.sentence_marks = []
            return
        if false_start:
            await self.send(ts.clear_message(self.stream_sid))
        self.metrics.barge_ins.append(BargeIn(caller_started, self.now()))
        self.recorder.clear()
        self.awaiting_mark = None
        await self._note_what_was_heard()
        log.info("barge-in on %s", self.state.call_sid)

    async def _undo_unheard_turn(self) -> bool:
        """Take back a turn the caller never heard, so their words stay together.

        We start replying after 224 ms of silence, which keeps answers fast but
        fires during ordinary mid-sentence pauses ("It's Tuesday... the ninth").
        Without this, the model's history fills with caller fragments and empty
        "[interrupted]" replies, which garbles details.

        So the unheard reply and the caller's fragment are removed, and the fragment
        goes back in front of whatever the caller says next: the model then sees one
        message, exactly as the caller said it. Not done if a tool already ran during
        the reply, because a tool may have saved something.
        Returns True if the turn was undone.
        """
        msgs = self.state.messages
        last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=None)
        if last_user is None:
            return False
        if any(m["role"] == "tool" or m.get("tool_calls") for m in msgs[last_user + 1:]):
            return False
        fragment = msgs[last_user]["content"]
        del msgs[last_user:]
        self.pending_parts.insert(0, fragment)
        self.awaiting_more_words = True  # don't reply to the fragment alone; see maybe_trigger
        self.false_starts += 1
        if self.caller_line_saved is not None:
            # start_turn saves the caller's line while the reply is already running.
            # Wait for that write, or we could delete the line before this one.
            await asyncio.wait({self.caller_line_saved})
        await self.s.repo.drop_last_caller_line(self.state.call_sid)
        log.info("false start on %s: caller kept talking, turn merged", self.state.call_sid)
        return True

    async def _note_what_was_heard(self) -> None:
        """Tell the LLM how much of its last reply the caller actually heard.

        The LLM usually finishes writing long before the audio finishes playing,
        so its history claims it said everything. If the caller cut in after one
        sentence, the model must know the rest was never heard.
        """
        heard = [text for name, text in self.sentence_marks if name in self.played_marks]
        unheard = [text for name, text in self.sentence_marks if name not in self.played_marks]
        self.sentence_marks = []
        if not unheard:
            return
        note = "The caller interrupted you. "
        note += f'They only heard: "{" ".join(heard)}". ' if heard else "They heard none of your last reply. "
        note += f'They did NOT hear: "{" ".join(unheard)}".'
        self.state.messages.append({"role": "system", "content": note})
        # If the reply had already finished, its latency row was saved as uninterrupted; correct it.
        if self.last_turn is not None and not self.last_turn["interrupted"]:
            self.last_turn["interrupted"] = True
            if self.last_turn_id is not None:
                await self.s.repo.mark_turn_interrupted(self.last_turn_id)

    async def _cancel_response(self) -> None:
        task = self.response_task
        if task is not None and not task.done():
            task.cancel()
            # Wait for its cleanup (partial transcript, latency row) to finish.
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ------------------------------------------------------------------ transcripts / turn-taking

    async def _read_stt(self) -> None:
        assert self.stt is not None
        stt = self.stt
        try:
            async for t in stt.events():
                if t.text and t.is_final:
                    self.pending_parts.append(t.text)
                    self.awaiting_more_words = False
                    self.last_final_at = self.now()
                    self.has_interim = False
                    if t.language:
                        self.utterance_language = t.language
                elif t.text:
                    self.has_interim = True
                if t.utterance_end:
                    # Deepgram's word-gap backup: works even when constant background noise
                    # keeps our VAD from ever hearing silence.
                    await self.maybe_trigger(source="utterance_end")
                elif (t.speech_final or (t.from_finalize and t.is_final)) and not self.vad.in_speech:
                    # The words are final AND our VAD already heard the end of speech.
                    await self.maybe_trigger(source="stt")
        except asyncio.CancelledError:
            raise
        except Exception:
            # e.g. Deepgram closed the stream from its side. Without a working stream
            # the agent is deaf, so recover the same way as when a send fails. Run it
            # as a separate task: _stt_lost cancels this reader task.
            log.warning("STT stream ended with error", exc_info=True)
            if not self.finished:
                self._background(self._stt_lost(stt))

    async def maybe_trigger(self, source: str) -> None:
        """Start the agent's turn if the caller has said something and has stopped.

        Our VAD is the authority on "the caller has stopped" (224 ms of silence);
        Deepgram supplies the words. The turn starts when BOTH hold:
          - VAD heard the end of speech (source="vad"), and every word is final;
          - or a final transcript arrives after the VAD already heard the end (source="stt").
        Backup: Deepgram's UtteranceEnd (source="utterance_end") for noisy rooms
        where the VAD may never hear real silence.
        """
        text = " ".join(self.pending_parts).strip()
        if not text:
            return
        if source == "vad" and self.has_interim:
            return
        if self.awaiting_more_words and source == "vad":
            # Just after a false start, the only words waiting are the old fragment;
            # what the caller went on to say isn't transcribed yet. Wait for it. If
            # nothing comes (they only coughed), answer the fragment after a moment.
            self._background(self._answer_fragment_later())
            return
        self.awaiting_more_words = False
        self.pending_parts = []
        await self.start_turn(text)

    async def _answer_fragment_later(self) -> None:
        await asyncio.sleep(FALSE_START_WAIT_S)
        if self.awaiting_more_words and not self.vad.in_speech and not self.finished:
            self.awaiting_more_words = False
            await self.maybe_trigger(source="false_start_timeout")

    async def start_turn(self, text: str) -> None:
        assert self.agent is not None
        if self.agent_busy():
            # Caller kept talking and VAD didn't catch it as a barge-in; treat it as one.
            await self.barge_in(caller_started=self.now())
        self.turn_index += 1
        timer = TurnTimer(
            turn_index=self.turn_index,
            t_speech_end=self.speech_end_at,
            t_transcript=self.last_final_at,
            t_trigger=self.now(),
        )
        self.speech_end_at = None
        if self.pending_parts:
            # The barge-in above undid an unheard turn and handed its words back:
            # they come first, then what the caller just said.
            text = " ".join([*self.pending_parts, text])
            self.pending_parts = []
        self._update_language(text)
        self.state.messages.append({"role": "user", "content": text})
        # Start the reply BEFORE saving the caller's line to the database: the write
        # no longer delays the LLM request, and there is no gap in which agent_busy()
        # is False while a turn is really under way.
        self._start_response(self.agent.respond(self.state.messages), timer=timer, log_text=True)
        self.caller_line_saved = asyncio.create_task(
            self.s.repo.add_transcript(self.state.call_sid, "caller", text))
        await self.caller_line_saved

    def _update_language(self, text: str) -> None:
        """Switch to Spanish (or back) when a full utterance is detected in it,
        but only for businesses that chose to be served in Spanish too."""
        lang = "es" if self.utterance_language.startswith("es") else "en" if self.utterance_language else ""
        self.utterance_language = ""
        if not lang or lang == self.state.language or lang not in self.business.languages:
            return
        if self.turn_index > 1 and len(text.split()) < 3:
            return  # a lone "sí" or "okay" isn't enough to switch mid-call
        self.state.language = lang
        self.state.messages[0]["content"] = build_system_prompt(
            self.business, self.wall_clock(), self.profile, lang, self.state.from_number
        )

    # ------------------------------------------------------------------ outbound speech

    @staticmethod
    async def _fixed(texts: list[str]) -> AsyncIterator[str]:
        for t in texts:
            yield t

    def _start_response(self, pieces: AsyncIterator[str], timer: TurnTimer | None, log_text: bool) -> None:
        self.current_timer = timer
        self.reply_stopped = False
        self.sentence_marks = []
        self.last_turn = None
        self.last_turn_id = None
        self.response_task = asyncio.create_task(self._respond(pieces, timer, log_text))

    def _synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        # A business may pick its own voice; otherwise the server default for the language.
        if self.business.voice:
            return self.s.tts.synthesize(text, language, voice=self.business.voice)
        return self.s.tts.synthesize(text, language)

    async def _respond(self, pieces: AsyncIterator[str], timer: TurnTimer | None, log_text: bool) -> None:
        """Speak a stream of text pieces, pipelining LLM -> TTS -> Twilio."""
        spoken: list[str] = []
        language = self.state.language

        async def tts_into(text: str, out: asyncio.Queue[bytes | None]) -> None:
            try:
                async for chunk in self._synthesize(text, language):
                    await out.put(chunk)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("TTS failed for %r", text, exc_info=True)
            finally:
                await out.put(None)  # end-of-sentence marker, even on failure

        async def produce() -> None:
            try:
                # aclosing() guarantees the LLM generator is closed even if we're
                # cancelled between sentences, so it records what was said.
                async with contextlib.aclosing(pieces):  # type: ignore[type-var]
                    async for piece in pieces:
                        if timer is not None and timer.t_first_token is None and self.agent is not None:
                            timer.t_first_token = self.agent.first_token_at
                        if timer is not None and timer.t_tts_request is None:
                            timer.t_tts_request = self.now()
                        spoken.append(piece)
                        self.metrics.tts_chars += len(piece)
                        q: asyncio.Queue[bytes | None] = asyncio.Queue()
                        tg.create_task(tts_into(piece, q))
                        await sentence_queues.put((piece, q))
            finally:
                await sentence_queues.put(None)

        async def consume() -> None:
            while (item := await sentence_queues.get()) is not None:
                piece, q = item
                # Register the sentence before sending audio, so a barge-in
                # mid-sentence knows this sentence was cut off.
                self.mark_counter += 1
                name = f"m{self.mark_counter}"
                self.sentence_marks.append((name, piece))
                sent_audio = False
                while (chunk := await q.get()) is not None:
                    if self.reply_stopped:
                        return  # barge-in: a cancelled reply must not send audio after the clear
                    if timer is not None and timer.t_first_audio is None:
                        timer.t_first_audio = self.now()
                    await self.send(ts.media_message(self.stream_sid, chunk))
                    self.recorder.add_outbound(chunk)
                    sent_audio = True
                if not sent_audio:
                    # TTS produced nothing (it failed): nothing was heard and there is
                    # nothing to bookmark, so don't wait on a mark for it.
                    self.sentence_marks.remove((name, piece))
                    continue
                # Bookmark the end of this sentence; Twilio echoes it once played.
                await self.send(ts.mark_message(self.stream_sid, name))

        sentence_queues: asyncio.Queue[tuple[str, asyncio.Queue[bytes | None]] | None] = asyncio.Queue()
        try:
            # TaskGroup: if this task is cancelled (barge-in), every child task
            # (the LLM stream, each TTS request, the sender) is cancelled with it.
            async with asyncio.TaskGroup() as tg:
                tg.create_task(produce())
                tg.create_task(consume())
            # The reply is fully sent. It's still "playing" until Twilio echoes
            # the last sentence's mark (which may already have happened).
            last = self.sentence_marks[-1][0] if self.sentence_marks else None
            self.awaiting_mark = last if last and last not in self.played_marks else None
        finally:
            text = " ".join(spoken)
            if timer is not None and timer.interrupted:
                text += " [interrupted]"
            # Shield the bookkeeping so a cancellation can't leave it half-written.
            await asyncio.shield(self._after_reply(text if log_text else "", timer))

    async def _after_reply(self, text: str, timer: TurnTimer | None) -> None:
        try:
            if text.strip():
                if self.caller_line_saved is not None:
                    await asyncio.wait({self.caller_line_saved})  # keep caller, then agent order
                await self.s.repo.add_transcript(self.state.call_sid, "agent", text)
            if timer is not None:
                breakdown = timer.breakdown()
                self.last_turn = {"turn_index": timer.turn_index, **breakdown}
                self.metrics.turns.append(self.last_turn)
                row = await self.s.repo.add_turn(self.state.call_sid, timer.turn_index, **breakdown)
                self.last_turn_id = row.id
                log.info("turn %s latency %s", timer.turn_index, breakdown)
            await self.s.store.save(self.state)
            # Nothing left to play (no audio, or it all played already): act now
            # instead of waiting for a mark that will never come.
            if self.awaiting_mark is None and not self.finished and self.ctx and self.ctx.pending_action:
                await self.perform_action()
        except Exception:
            log.warning("post-reply bookkeeping failed", exc_info=True)

    async def on_mark(self, name: str) -> None:
        self.played_marks.add(name)
        if name != self.awaiting_mark:
            return  # a sentence mark mid-reply, or one from a reply cleared by barge-in
        self.awaiting_mark = None
        if self.ctx is not None and self.ctx.pending_action:
            await self.perform_action()

    async def on_dtmf(self, digit: str) -> None:
        """Pressing 0 at any time reaches a person (a classic phone-menu habit)."""
        if digit == "0" and self.ctx is not None:
            if self.agent_busy():
                await self.barge_in(caller_started=self.now())
            self.ctx.pending_action = "transferred"
            self.state.outcome = "transferred"
            await self.perform_action()

    async def perform_action(self) -> None:
        """Carry out transfer / voicemail / hang-up after the agent finished speaking."""
        assert self.ctx is not None
        action, self.ctx.pending_action = self.ctx.pending_action, ""
        actions, sid = self.s.actions, self.state.call_sid
        if actions is None:
            log.warning("no CallActions configured; cannot %s", action)
            return
        lang = self.state.language
        if action == "transferred" and not self.business.transfer_number:
            action = "voicemail"  # nobody to transfer to: take a recorded message instead
            self.state.outcome = "voicemail"
        try:
            if action == "transferred":
                await actions.transfer(sid, self.business.transfer_number, "")
            elif action == "voicemail":
                await actions.voicemail(sid, VOICEMAIL_LINE.get(lang, VOICEMAIL_LINE["en"]), self.cfg.public_base_url + "/voicemail")
            elif action == "end_call":
                await actions.hangup(sid)
        except Exception:
            log.exception("call action %s failed", action)

    # ------------------------------------------------------------------ call end

    async def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        await self._cancel_response()
        if self.stt_task is not None:
            self.stt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.stt_task
        if self.stt is not None:
            await _close_quietly(self.stt)
        if not self.state.call_sid:
            return
        if self.side_tasks:
            _done, still_running = await asyncio.wait(list(self.side_tasks), timeout=5)
            for task in still_running:
                task.cancel()
            await asyncio.gather(*still_running, return_exceptions=True)

        sid = self.state.call_sid
        audio_path = ""
        if self.recorder.duration_s > 0:
            try:
                audio_path = str(self.recorder.save(Path(self.cfg.recordings_dir) / f"{sid}.wav"))
            except OSError:
                log.exception("could not save recording for %s", sid)
        llm_usd = self.agent.usage.cost_usd(self.cfg.llm_model) if self.agent else 0.0
        self.metrics.cost = CallCost(self.recorder.duration_s / 60, self.metrics.tts_chars, llm_usd)
        call = await self.s.repo.get_call(sid)
        outcome = self.state.outcome or (call.outcome if call else "") or ("answered" if self.turn_index else "no_action")
        await self.s.repo.update_call(
            sid,
            ended_at=self.wall_clock(),
            language=self.state.language,
            outcome=outcome,
            audio_path=audio_path,
            cost_usd=self.metrics.cost.total,
        )
        if self.s.on_call_end is not None:
            transcript = " | ".join(f"{t['role']}: {t['text']}" for t in (call.transcript if call else []))
            summary = CallSummary(
                sid, self.business.id, self.state.from_number, outcome, self.state.language, transcript,
                self.state.appointment_id,
            )
            try:
                await self.s.on_call_end(summary)
            except Exception:
                log.exception("on_call_end hook failed")
        await self.s.store.delete(sid)
