"""End-to-end tests of one call through CallSession, with every external service faked."""

import asyncio
import json
import wave
from pathlib import Path

import pytest

from frontdesk.business import Business, BusinessDirectory
from frontdesk.config import Settings
from frontdesk.db.repo import Repo
from frontdesk.pipeline import call_session
from frontdesk.pipeline.call_session import CallSession, CallSummary, Services
from frontdesk.state.session_store import SessionStore, make_redis
from frontdesk.stt.deepgram import STTStalled, Transcript
from tests.conftest import NOW, make_business
from tests.fakes import (
    LOUD, QUIET, FakeActions, FakeOpenAI, FakeSTT, FakeTTS, loudness_vad, text_chunks, tool_chunks, until,
)

BOOKING = {"customer_name": "Sam Lee", "service": "cleaning", "date": "2026-12-08", "start": "10:00",
           "notes": None, "confirmed_by_caller": True}


class Harness:
    """Plays Twilio's side of the WebSocket."""

    def __init__(self, repo: Repo, tmp_path: Path, scripts: list, businesses: BusinessDirectory,
                 tts: FakeTTS | None = None, stt_fails: bool = False, **settings) -> None:
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.out: list[dict] = []
        self.stt = FakeSTT()
        self.tts = tts or FakeTTS()
        self.actions = FakeActions()
        self.llm = FakeOpenAI(scripts)
        self.summaries: list[CallSummary] = []
        self.booked: list[tuple[int, str]] = []
        self.store = SessionStore(make_redis(""))
        cfg = Settings(_env_file=None, recordings_dir=str(tmp_path / "rec"), **settings)

        def stt_factory():
            if stt_fails:
                raise ConnectionError("deepgram down")
            return self.stt

        async def on_end(s: CallSummary) -> None:
            self.summaries.append(s)

        async def on_booking(appointment_id: int, kind: str) -> None:
            self.booked.append((appointment_id, kind))

        self.services = Services(cfg, repo, self.store, businesses, self.llm, self.tts, stt_factory, loudness_vad,
                                 actions=self.actions, on_booking=on_booking, on_call_end=on_end, clock=lambda: NOW)

    async def start(self, phone: str = "+12125550100", to: str = "+18555550100") -> None:
        async def send(msg: str) -> None:
            self.out.append(json.loads(msg))

        self.session = CallSession(self.services, send)
        self.task = asyncio.create_task(self.session.run(self.inbox.get))
        self.push({"event": "start", "streamSid": "MZ1",
                   "start": {"callSid": "CA1", "customParameters": {"from": phone, "to": to}}})

    def push(self, msg: dict) -> None:
        self.inbox.put_nowait(json.dumps(msg))

    def audio(self, frame: bytes, n: int) -> None:
        import base64
        for _ in range(n):
            self.push({"event": "media", "media": {"payload": base64.b64encode(frame).decode(), "timestamp": "0"}})

    def kinds(self) -> list[str]:
        return [m["event"] for m in self.out]

    def marks(self) -> list[str]:
        return [m["mark"]["name"] for m in self.out if m["event"] == "mark"]

    async def reply_done(self) -> None:
        """Wait until the agent has finished sending its reply to the CURRENT turn."""
        def done() -> bool:
            s = self.session
            if s.response_task is None or not s.response_task.done():
                return False
            if s.turn_index == 0:
                return True  # greeting: no caller turn yet
            return s.current_timer is not None and s.current_timer.turn_index == s.turn_index

        await until(done)

    def echo_marks(self, limit: int | None = None) -> None:
        """Twilio echoes a mark once the audio before it has played."""
        pending = [m for m in self.marks() if m not in self.session.played_marks]
        for name in pending[:limit]:
            self.push({"event": "mark", "mark": {"name": name}})

    async def play_out(self) -> None:
        """Pretend the caller's phone finished playing everything."""
        await self.reply_done()
        self.echo_marks()
        await until(lambda: self.session.awaiting_mark is None)

    async def caller_says(self, text: str, language: str = "") -> None:
        """Speech audio, then silence (VAD end), then Deepgram's final transcript."""
        self.audio(LOUD, 15)
        self.audio(QUIET, 15)
        await until(lambda: self.session.speech_end_at is not None or self.session.turn_index > 0)
        self.stt.say(text, language)

    async def hang_up(self) -> None:
        self.push({"event": "stop"})
        await asyncio.wait_for(self.task, 3)


async def test_greeting_turn_and_hangup(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [text_chunks("Sure, what day works for you? ")], businesses)
    await h.start()
    await h.reply_done()
    assert h.tts.requests[0][0] == "Thanks for calling Demo Dental. How can I help?"
    await h.play_out()

    await h.caller_says("I need a cleaning")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert h.llm.requests[0]["messages"][-1] == {"role": "user", "content": "I need a cleaning"}
    assert "You are the phone receptionist for Demo Dental." in h.llm.requests[0]["messages"][0]["content"]
    assert ("Sure, what day works for you?", "en") in h.tts.requests

    turn = h.session.metrics.turns[0]
    assert turn["v2v_ms"] is not None and turn["v2v_ms"] >= turn["llm_first_token_ms"] >= 0
    await h.hang_up()

    call = await repo.get_call("CA1")
    assert [t["role"] for t in call.transcript] == ["agent", "caller", "agent"]
    assert call.business_id == "demo-dental" and call.ended_at == NOW
    assert call.outcome == "answered" and call.cost_usd > 0
    with wave.open(call.audio_path) as w:
        assert w.getnchannels() == 2 and w.getframerate() == 8000
    assert h.summaries[0].call_sid == "CA1" and h.summaries[0].business_id == "demo-dental" and h.stt.closed
    assert await h.store.load("CA1") is None
    rows = await repo.turns_for_call("CA1")
    assert len(rows) == 1 and rows[0].v2v_ms == turn["v2v_ms"]


async def test_routes_by_dialled_number_and_uses_its_voice(repo: Repo, tmp_path: Path) -> None:
    dental = make_business()
    salon = make_business(id="salon", name="Shear Joy", phone_numbers=["+18555550200"],
                          greeting="Shear Joy salon, how can I help?", voice="aura-2-orion-en")
    h = Harness(repo, tmp_path, [], BusinessDirectory([dental, salon]))
    await h.start(to="(855) 555-0200")
    await h.reply_done()
    assert h.tts.requests[0][0] == "Shear Joy salon, how can I help?" and h.tts.voices[0] == "aura-2-orion-en"
    assert h.session.business.id == "salon"
    await h.hang_up()
    assert (await repo.get_call("CA1")).business_id == "salon"


async def test_unknown_number_falls_back_to_default(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [], businesses)
    await h.start(to="+10000000000")
    await h.reply_done()
    assert h.session.business.id == "demo-dental" and h.tts.voices[0] == ""
    await h.hang_up()


async def test_booking_tool_runs_hook_and_outcome(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [tool_chunks("book_appointment", BOOKING), text_chunks("You're booked. ")], businesses)
    await h.start()
    await h.play_out()
    await h.caller_says("yes book it")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert ("One moment.", "en") in h.tts.requests and ("You're booked.", "en") in h.tts.requests
    assert h.booked and h.booked[0][1] == "booked"
    await h.hang_up()
    call = await repo.get_call("CA1")
    assert call.outcome == "booked" and h.summaries[0].appointment_id == h.booked[0][0]


async def test_barge_in_clears_audio_and_cancels_reply(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    long_reply = "".join(f"Sentence number {i} is here. " for i in range(20))
    h = Harness(repo, tmp_path, [text_chunks(long_reply), text_chunks("Sure, go ahead. ")], businesses,
                tts=FakeTTS(delay=0.02))
    await h.start()
    await h.play_out()
    await h.caller_says("tell me everything")
    await until(lambda: h.kinds().count("media") >= 4)  # agent has started talking
    h.audio(LOUD, 10)  # caller talks over the agent
    await until(lambda: "clear" in h.kinds())
    assert len(h.session.metrics.barge_ins) == 1
    assert h.session.metrics.barge_ins[0].reaction_ms >= 0
    await until(lambda: h.session.metrics.turns and h.session.metrics.turns[0]["interrupted"])
    # The history records what was cut off, so the LLM knows the caller didn't hear it all.
    notes = [m["content"] for m in h.session.state.messages if m["role"] == "system"][1:]
    assert notes and "did NOT hear" in notes[0]
    sent_before = h.kinds().count("media")
    await asyncio.sleep(0.15)
    assert h.kinds().count("media") == sent_before  # no more audio after the clear
    await h.hang_up()


async def test_end_call_hangs_up_after_playback(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    scripts = [tool_chunks("end_call", {"reason": "done"}), text_chunks("Thanks, goodbye! ")]
    h = Harness(repo, tmp_path, scripts, businesses)
    await h.start()
    await h.play_out()
    await h.caller_says("that's all, bye")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert h.actions.log == []  # not until the goodbye has actually played
    await h.play_out()
    assert h.actions.log == [("hangup", "CA1")]
    await h.hang_up()


async def test_spanish_detected_only_if_the_business_allows_it(repo: Repo, tmp_path: Path) -> None:
    bilingual = make_business(greeting_es="Hola.")
    h = Harness(repo, tmp_path, [text_chunks("Claro, ¿qué día le conviene? ")], BusinessDirectory([bilingual]))
    await h.start()
    await h.play_out()
    await h.caller_says("hola necesito una limpieza", language="es")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert h.session.state.language == "es"
    assert "Caller language: Spanish" in h.llm.requests[0]["messages"][0]["content"]
    assert h.tts.requests[-1][1] == "es"
    await h.hang_up()
    assert (await repo.get_call("CA1")).language == "es"

    english_only = make_business(languages=["en"])
    h = Harness(repo, tmp_path, [text_chunks("Sorry, English only. ")], BusinessDirectory([english_only]))
    await h.start()
    await h.play_out()
    await h.caller_says("hola necesito una limpieza", language="es")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert h.session.state.language == "en"
    await h.hang_up()


async def test_stt_failure_goes_to_voicemail(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [], businesses, stt_fails=True)
    await h.start()
    await h.reply_done()
    assert "technical trouble" in h.tts.requests[0][0]
    await h.play_out()
    assert h.actions.log == [("voicemail", "CA1")]
    await h.hang_up()
    assert (await repo.get_call("CA1")).outcome == "voicemail"


@pytest.mark.parametrize("transfer,expected", [("+12125550199", "transfer"), ("", "voicemail")])
async def test_press_zero_for_a_person(repo: Repo, tmp_path: Path, transfer: str, expected: str) -> None:
    h = Harness(repo, tmp_path, [], BusinessDirectory([make_business(transfer_number=transfer)]))
    await h.start()
    await h.reply_done()
    h.push({"event": "dtmf", "dtmf": {"digit": "0"}})
    await until(lambda: h.actions.log)
    assert h.actions.log[0][0] == expected
    if expected == "transfer":
        assert h.actions.log[0][2] == "+12125550199"  # the business's own number, not a server setting
    await h.hang_up()


async def test_returning_customer_is_greeted_by_name(repo: Repo, tmp_path: Path, businesses: BusinessDirectory, business: Business) -> None:
    await repo.upsert_customer(business.id, "+12125550100", name="Sam Lee")
    h = Harness(repo, tmp_path, [], businesses)
    await h.start()
    await until(lambda: h.tts.requests)
    assert h.tts.requests[0][0] == "Hi Sam, thanks for calling Demo Dental. How can I help today?"
    assert "RETURNING CUSTOMER" in h.session.state.messages[0]["content"]
    await h.hang_up()


async def test_interrupt_after_reply_written_but_still_playing(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    """The common real case: the LLM finished writing, the audio is still playing."""
    h = Harness(repo, tmp_path, [text_chunks("First part here. Second part here. Third part here. ")], businesses)
    await h.start()
    await h.play_out()
    await h.caller_says("what are the steps")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()  # everything sent to Twilio...
    assert h.session.metrics.turns[0]["interrupted"] is False
    h.echo_marks(limit=1)  # ...but only the first sentence has played
    await until(lambda: len(h.session.played_marks) == 2)  # greeting + first sentence
    h.audio(LOUD, 10)
    await until(lambda: "clear" in h.kinds())
    note = h.session.state.messages[-1]["content"]
    assert 'They only heard: "First part here."' in note and "Third part here." in note
    assert h.session.metrics.turns[0]["interrupted"] is True
    assert (await repo.turns_for_call("CA1"))[0].interrupted  # database row corrected too
    await h.hang_up()


async def test_action_runs_immediately_when_nothing_to_play(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    # TTS produces no audio (e.g. it failed), so no mark will ever come back:
    # the hang-up must still happen instead of waiting forever.
    h = Harness(repo, tmp_path, [tool_chunks("end_call", {"reason": "silence"})], businesses, tts=FakeTTS(chunks_per_text=0))
    await h.start()
    await h.reply_done()
    await h.caller_says("...")
    await until(lambda: h.actions.log == [("hangup", "CA1")])
    await h.hang_up()


async def test_agent_recovers_after_tts_timeout(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [text_chunks("Sure, what day works? ")], businesses, tts=FakeTTS(fail_first=1))
    await h.start()
    await h.reply_done()
    assert h.session.awaiting_mark is None  # nothing played, so nothing to wait for
    assert "media" not in h.kinds()
    await h.caller_says("I need a cleaning")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert "media" in h.kinds() and h.marks(), "the agent never spoke after the TTS timeout"
    await h.hang_up()


async def test_vad_end_sends_finalize_and_forced_final_starts_turn(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [text_chunks("Sure. ")], businesses)
    await h.start()
    await h.play_out()
    h.stt.queue.put_nowait(Transcript("I need a", is_final=False, speech_final=False))  # interim only
    h.audio(LOUD, 15)
    h.audio(QUIET, 15)
    await until(lambda: h.stt.finalize_calls >= 1)  # VAD heard the end: we asked Deepgram to finalise
    assert h.session.turn_index == 0  # not yet: the words weren't final
    h.stt.queue.put_nowait(Transcript("I need a cleaning", is_final=True, speech_final=False, from_finalize=True))
    await until(lambda: h.session.turn_index == 1)  # the forced final starts the turn right away
    await h.hang_up()


async def test_forced_final_at_a_pause_waits_for_vad_end(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    """A mid-sentence pause must not end the caller's turn, even with final words in hand."""
    h = Harness(repo, tmp_path, [text_chunks("Okay. ")], businesses)
    await h.start()
    await h.play_out()
    h.audio(LOUD, 15)
    h.audio(QUIET, 6)  # 120 ms: a pause (96 ms) but not an end of turn (224 ms)
    await until(lambda: h.stt.finalize_calls >= 1)
    h.stt.queue.put_nowait(Transcript("Tuesday the", is_final=True, speech_final=False, from_finalize=True))
    await asyncio.sleep(0.2)
    assert h.session.turn_index == 0 and h.session.vad.in_speech  # still the caller's turn
    h.audio(QUIET, 15)  # now they've really stopped
    await until(lambda: h.session.turn_index == 1)
    await h.hang_up()


class StallingSTT(FakeSTT):
    """Accepts `ok_frames` audio frames, then every send fails like a stalled Deepgram."""

    def __init__(self, ok_frames: int = 0, close_hangs: bool = False) -> None:
        super().__init__()
        self.ok_frames = ok_frames
        self.close_hangs = close_hangs

    async def send(self, audio: bytes) -> None:
        if self.frames >= self.ok_frames:
            raise STTStalled("stalled")
        self.frames += 1

    async def close(self) -> None:
        if self.close_hangs:
            await asyncio.sleep(3600)
        await super().close()


async def test_stalled_stt_reconnects_and_the_call_goes_on(repo: Repo, tmp_path: Path, businesses: BusinessDirectory, monkeypatch) -> None:
    monkeypatch.setattr(call_session, "STT_CLOSE_TIMEOUT_S", 0.1)
    h = Harness(repo, tmp_path, [text_chunks("Sure, what day works? ")], businesses)
    stalled, fresh = StallingSTT(ok_frames=5, close_hangs=True), FakeSTT()
    connections = iter([stalled, fresh])
    h.services.stt_factory = lambda: next(connections)
    h.stt = fresh  # caller_says() "transcribes" through the connection that works
    await h.start()
    await h.play_out()
    await h.caller_says("I need a cleaning")
    await until(lambda: h.session.turn_index == 1)
    await h.reply_done()
    assert h.session.stt is fresh and h.session.stt_reconnects == 1
    assert ("Sure, what day works?", "en") in h.tts.requests
    await h.hang_up()  # also proves the stuck close of the old connection doesn't block the end


async def test_stt_failing_twice_takes_a_voicemail(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [], businesses)
    connections = iter([StallingSTT(ok_frames=5), StallingSTT(ok_frames=0)])
    h.services.stt_factory = lambda: next(connections)
    await h.start()
    await h.play_out()
    h.audio(LOUD, 10)  # caller talks; the stalled sends trigger the fallback
    await until(lambda: any(text.startswith("Sorry, we're having technical trouble") for text, _ in h.tts.requests))
    await h.play_out()
    await until(lambda: h.actions.log == [("voicemail", "CA1")])
    await h.hang_up()


async def test_call_ends_even_if_stt_close_hangs(repo: Repo, tmp_path: Path, businesses: BusinessDirectory, monkeypatch) -> None:
    monkeypatch.setattr(call_session, "STT_CLOSE_TIMEOUT_S", 0.1)
    h = Harness(repo, tmp_path, [], businesses)
    h.stt = StallingSTT(ok_frames=10**6, close_hangs=True)
    h.services.stt_factory = lambda: h.stt
    await h.start()
    await h.reply_done()
    await h.hang_up()  # waits at most 3 s; used to wait forever
    assert (await repo.get_call("CA1")).ended_at is not None


async def test_caller_pausing_mid_sentence_is_merged_into_one_turn(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [text_chunks("Sorry, which day? "), text_chunks("Got it, Tuesday the ninth. ")], businesses,
                tts=FakeTTS(delay=0.3))  # slow TTS: the caller resumes before any audio goes out
    await h.start()
    await h.play_out()
    await h.caller_says("Tuesday the")
    await until(lambda: h.session.turn_index == 1)
    h.audio(LOUD, 15)  # caller carries on talking before hearing anything
    await until(lambda: h.session.false_starts == 1)
    h.audio(QUIET, 15)
    h.stt.say("ninth please")
    await until(lambda: h.session.turn_index == 2)
    await h.reply_done()

    users = [m["content"] for m in h.session.state.messages if m["role"] == "user"]
    assert users == ["Tuesday the ninth please"]
    assert not any("[interrupted" in (m.get("content") or "") for m in h.session.state.messages)
    assert "clear" not in h.kinds()  # nothing was playing, so nothing to clear
    await h.hang_up()
    call = await repo.get_call("CA1")
    assert [t["text"] for t in call.transcript if t["role"] == "caller"] == ["Tuesday the ninth please"]


async def test_turn_is_kept_if_a_tool_already_ran(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [tool_chunks("find_appointments", {}), text_chunks("You have nothing booked. "),
                                 text_chunks("Okay. ")], businesses, tts=FakeTTS(delay=0.3))
    await h.start()
    await h.play_out()
    await h.caller_says("do I have an appointment")
    await until(lambda: any(m["role"] == "tool" for m in h.session.state.messages))
    h.audio(LOUD, 15)
    await until(lambda: h.session.response_task is not None and h.session.response_task.done())
    assert h.session.false_starts == 0
    assert [m["content"] for m in h.session.state.messages if m["role"] == "user"] == ["do I have an appointment"]
    await h.hang_up()


async def test_false_start_with_no_new_words_still_gets_an_answer(repo: Repo, tmp_path: Path, businesses: BusinessDirectory, monkeypatch) -> None:
    monkeypatch.setattr(call_session, "FALSE_START_WAIT_S", 0.2)
    h = Harness(repo, tmp_path, [text_chunks("Sorry, which day? "), text_chunks("And what time? ")], businesses,
                tts=FakeTTS(delay=0.3))
    await h.start()
    await h.play_out()
    await h.caller_says("Tuesday")
    await until(lambda: h.session.turn_index == 1)
    h.audio(LOUD, 15)  # a cough: sound, but Deepgram hears no words
    await until(lambda: h.session.false_starts == 1)
    h.audio(QUIET, 15)
    await until(lambda: h.session.turn_index == 2)  # answered after the short wait
    await h.reply_done()
    assert [m["content"] for m in h.session.state.messages if m["role"] == "user"] == ["Tuesday"]
    await h.hang_up()


class ClosingSTT(FakeSTT):
    """Deepgram closes the stream from its side (e.g. its 10 s no-audio timeout)."""

    async def events(self):
        raise ConnectionError("received 1011 (internal error)")
        yield  # makes this an async generator


async def test_stt_closed_by_deepgram_reconnects(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    h = Harness(repo, tmp_path, [text_chunks("Sure. ")], businesses)
    fresh = FakeSTT()
    connections = iter([ClosingSTT(), fresh])
    h.services.stt_factory = lambda: next(connections)
    h.stt = fresh
    await h.start()
    await until(lambda: h.session.stt is fresh)
    assert h.session.stt_reconnects == 1
    await h.play_out()
    await h.caller_says("I need a cleaning")
    await until(lambda: h.session.turn_index == 1)
    await h.hang_up()


async def test_agent_is_busy_from_the_moment_a_turn_starts(repo: Repo, tmp_path: Path, businesses: BusinessDirectory, monkeypatch) -> None:
    real_add = repo.add_transcript

    async def slow_add(call_sid: str, role: str, text: str) -> None:
        await asyncio.sleep(0.2)  # a slow database, e.g. Postgres over the network
        await real_add(call_sid, role, text)

    monkeypatch.setattr(repo, "add_transcript", slow_add)
    h = Harness(repo, tmp_path, [text_chunks("Sure, what day works? ")], businesses)
    await h.start()
    await h.play_out()
    await h.caller_says("I need a cleaning")
    await until(lambda: h.session.turn_index == 1, timeout=5)
    assert h.session.agent_busy()  # the reply is already running while the write is in flight
    await h.reply_done()
    await h.hang_up()
    call = await repo.get_call("CA1")
    assert [t["role"] for t in call.transcript][-2:] == ["caller", "agent"]  # order kept


async def test_talking_over_a_transfer_cancels_it_and_the_record_says_so(repo: Repo, tmp_path: Path, businesses: BusinessDirectory) -> None:
    long_reply = "".join(f"Let me connect you now, part {i}. " for i in range(20))
    h = Harness(repo, tmp_path, [tool_chunks("transfer_to_human", {"reason": "caller upset"}),
                                 text_chunks(long_reply), text_chunks("Sure, what do you need? ")], businesses,
                tts=FakeTTS(delay=0.02))
    await h.start()
    await h.play_out()
    await h.caller_says("this is ridiculous")
    await until(lambda: h.session.ctx.pending_action == "transferred")
    await until(lambda: h.kinds().count("media") >= 4)  # agent is mid-sentence
    h.audio(LOUD, 10)  # caller talks over it
    await until(lambda: "clear" in h.kinds())
    assert h.session.ctx.pending_action == "" and h.session.state.outcome != "transferred"
    await h.hang_up()
    assert h.actions.log == []  # nobody was dialled
    assert (await repo.get_call("CA1")).outcome != "transferred"
