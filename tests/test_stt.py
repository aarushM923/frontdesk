"""Deepgram STT tests with a fake WebSocket (no network, no key)."""

import asyncio
import json
from urllib.parse import parse_qs, urlparse

import pytest

from frontdesk.stt import deepgram
from frontdesk.stt.deepgram import DeepgramSTT, STTStalled, Transcript, build_listen_url, parse_message


def results(text: str, is_final: bool = True, speech_final: bool = False, langs: list | None = None) -> str:
    alt = {"transcript": text}
    if langs:
        alt["languages"] = langs
    return json.dumps({"type": "Results", "is_final": is_final, "speech_final": speech_final,
                       "channel": {"alternatives": [alt]}})


def test_url_has_phone_audio_settings() -> None:
    q = parse_qs(urlparse(build_listen_url("nova-3", 250)).query)
    assert q["encoding"] == ["mulaw"] and q["sample_rate"] == ["8000"]
    assert q["endpointing"] == ["250"] and q["interim_results"] == ["true"] and q["language"] == ["multi"]


def test_parse_messages() -> None:
    assert parse_message(results(" hola ", True, True, ["es"])) == Transcript("hola", True, True, "es")
    assert parse_message(results("I have", False)) == Transcript("I have", False, False, "")
    assert parse_message('{"type":"UtteranceEnd"}').utterance_end
    assert parse_message('{"type":"Metadata"}') is None
    forced = json.loads(results("done", True, False))
    forced["from_finalize"] = True
    assert parse_message(json.dumps(forced)).from_finalize
    assert parse_message('{"type":"Results","channel":{"alternatives":[]}}') is None


class FakeWS:
    def __init__(self, incoming: list[str]) -> None:
        self.incoming, self.sent, self.closed = incoming, [], False

    async def send(self, m: object) -> None:
        self.sent.append(m)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self):
        async def gen():
            for m in self.incoming:
                yield m
        return gen()


async def test_stream_round_trip() -> None:
    fake = FakeWS([results("hi", False), '{"type":"Metadata"}', results("hi there", True, True)])
    seen = {}

    async def connect(url: str, headers: dict) -> FakeWS:
        seen.update(url=url, headers=headers)
        return fake

    stt = DeepgramSTT("KEY", connect=connect)
    await stt.send(b"ignored before start")
    await stt.start()
    assert seen["headers"] == {"Authorization": "Token KEY"}
    await stt.send(b"\xff" * 160)
    got = [t async for t in stt.events()]
    assert [t.text for t in got] == ["hi", "hi there"] and got[-1].speech_final
    await stt.finalize()
    await stt.close()
    assert fake.sent == [b"\xff" * 160, '{"type": "Finalize"}', '{"type": "CloseStream"}'] and fake.closed


class StuckWS:
    """A WebSocket whose send never finishes: Deepgram (or the network) stopped reading."""

    def __init__(self) -> None:
        self.aborted = False

        class Transport:
            def abort(inner) -> None:
                self.aborted = True

        self.transport = Transport()

    async def send(self, data) -> None:
        await asyncio.sleep(3600)

    async def close(self) -> None:
        await asyncio.sleep(3600)


async def stuck_stt(monkeypatch) -> tuple[DeepgramSTT, StuckWS]:
    monkeypatch.setattr(deepgram, "SEND_TIMEOUT_S", 0.05)  # short limits keep the test fast
    monkeypatch.setattr(deepgram, "CLOSE_TIMEOUT_S", 0.05)
    ws = StuckWS()

    async def connect(url: str, headers: dict) -> StuckWS:
        return ws

    stt = DeepgramSTT("KEY", connect=connect)
    await stt.start()
    return stt, ws


async def test_stalled_send_raises_instead_of_hanging(monkeypatch) -> None:
    # Regression for the Dec 5 2026 smoke eval: a stalled send froze a whole call.
    stt, _ = await stuck_stt(monkeypatch)
    with pytest.raises(STTStalled):
        await asyncio.wait_for(stt.send(b"\xff" * 160), 2)
    with pytest.raises(STTStalled):
        await asyncio.wait_for(stt.finalize(), 2)


async def test_close_on_a_stalled_connection_gives_up_and_drops_it(monkeypatch) -> None:
    stt, ws = await stuck_stt(monkeypatch)
    await asyncio.wait_for(stt.close(), 2)  # used to hang forever
    assert ws.aborted and stt.ws is None
    await stt.close()  # closing twice is harmless
