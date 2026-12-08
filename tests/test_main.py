"""Tests for the FastAPI entry points and app wiring."""

import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from frontdesk.business import BusinessConfigError
from frontdesk.config import Settings
from frontdesk.main import create_app
from frontdesk.pipeline.call_session import Services
from frontdesk.services import build_container, missing_call_keys
from tests.conftest import NOW
from tests.fakes import FakeOpenAI, FakeSTT, FakeTTS, loudness_vad, text_chunks

BUSINESSES = str(Path(__file__).parent.parent / "businesses")
DEMO_NUMBER = "+18554634568"


def settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = dict(public_base_url="https://fd.example", twilio_auth_token="tok",
                                     database_url=f"sqlite+aiosqlite:///{tmp_path / 'app.db'}", businesses_dir=BUSINESSES,
                                     recordings_dir=str(tmp_path / "rec"))
    values.update(overrides)
    return Settings(_env_file=None, **values)


def signed(path: str, params: dict) -> dict:
    return {"X-Twilio-Signature": RequestValidator("tok").compute_signature(f"https://fd.example{path}", params)}


def test_healthz_and_home(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as c:
        assert c.get("/healthz").json() == {"ok": True}
        home = c.get("/")
        assert home.status_code == 200 and "(855) 463-4568" in home.text and "Northstar Family Dental" in home.text


def test_voice_rejects_unsigned_request(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as c:
        assert c.post("/voice", data={"From": "+1", "To": DEMO_NUMBER}).status_code == 403


def test_voice_returns_stream_twiml_for_the_dialled_business(tmp_path: Path) -> None:
    params = {"From": "+12125550100", "To": DEMO_NUMBER, "CallSid": "CA1"}
    with TestClient(create_app(settings(tmp_path))) as c:
        r = c.post("/voice", data=params, headers=signed("/voice", params))
    assert r.status_code == 200
    assert '<Stream url="wss://fd.example/media">' in r.text
    assert '<Parameter name="from" value="+12125550100"/>' in r.text
    assert f'<Parameter name="to" value="{DEMO_NUMBER}"/>' in r.text
    assert "Thanks for calling Northstar Family Dental. This call may be recorded" in r.text


def test_media_echoes_without_keys(tmp_path: Path) -> None:
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.app.state.container.call_services is None
        with client.websocket_connect("/media") as ws:
            ws.send_text(json.dumps({"event": "start", "streamSid": "MZ1", "start": {"callSid": "CA1"}}))
            payload = base64.b64encode(b"\x10\x20").decode()
            ws.send_text(json.dumps({"event": "media", "media": {"payload": payload, "timestamp": "0"}}))
            echoed = json.loads(ws.receive_text())
            assert echoed["media"]["payload"] == payload and echoed["streamSid"] == "MZ1"
            ws.send_text(json.dumps({"event": "stop"}))


def test_voicemail_callback_saves_recording(tmp_path: Path) -> None:
    params = {"CallSid": "CA9", "RecordingUrl": "https://api.twilio.com/rec/RE1"}
    with TestClient(create_app(settings(tmp_path))) as c:
        repo = c.app.state.container.repo
        c.portal.call(repo.start_call, "CA9", "+12125550100", "northstar-dental")  # run async code from a sync test
        assert c.post("/voicemail", data=params, headers=signed("/voicemail", params)).status_code == 200
        call = c.portal.call(repo.get_call, "CA9")
    assert call.voicemail_url.endswith("RE1") and call.outcome == "voicemail"


def test_media_runs_real_call_session_with_services(tmp_path: Path) -> None:
    """The full /media route with fake AI services: the demo greeting comes back as audio."""
    cfg = settings(tmp_path)

    async def builder(s: Settings):
        c = await build_container(s)
        c.call_services = Services(s, c.repo, c.store, c.businesses, FakeOpenAI([text_chunks("Hi. ")]), FakeTTS(),
                                   FakeSTT, loudness_vad, clock=lambda: NOW)
        return c

    with TestClient(create_app(cfg, builder)) as client:
        with client.websocket_connect("/media") as ws:
            ws.send_text(json.dumps({"event": "start", "streamSid": "MZ1",
                                     "start": {"callSid": "CA1", "customParameters": {"from": "+12125550100", "to": DEMO_NUMBER}}}))
            first = json.loads(ws.receive_text())
            assert first["event"] == "media" and first["streamSid"] == "MZ1"
            ws.send_text(json.dumps({"event": "stop"}))
        call = client.portal.call(client.app.state.container.repo.get_call, "CA1")
        assert call.transcript[0]["text"].startswith("Thanks for calling Northstar Family Dental")
        assert call.business_id == "northstar-dental"


async def test_build_container_with_keys_creates_services(tmp_path: Path) -> None:
    s = settings(tmp_path, openai_api_key="sk-test", deepgram_api_key="dg-test")
    assert missing_call_keys(s) == []
    c = await build_container(s)
    assert c.call_services is not None and c.call_services.actions is None  # no Twilio creds given
    assert c.call_services.on_booking is not None
    vad = c.call_services.vad_factory()
    assert vad.prob_fn.session is not None
    await c.close()
    assert missing_call_keys(settings(tmp_path)) == ["OPENAI_API_KEY", "DEEPGRAM_API_KEY"]


async def test_booking_hook_logs_a_confirmation_text(tmp_path: Path) -> None:
    c = await build_container(settings(tmp_path, openai_api_key="sk", deepgram_api_key="dg"))
    try:
        cust = await c.repo.upsert_customer("northstar-dental", "+12125550100", name="Sam")
        a = await c.repo.create_appointment("northstar-dental", cust.id, service="Cleaning and checkup",
                                            start=NOW, end=NOW)
        await c.call_services.on_booking(a.id, "booked")
        await c.call_services.on_booking(999, "booked")  # unknown appointment: ignored
        sms = await c.repo.recent_sms(10, "northstar-dental")
        assert len(sms) == 1 and sms[0].status == "pending_verification"  # SMS off by default
        assert sms[0].body.startswith("Northstar Family Dental: your Cleaning and checkup is booked")
    finally:
        await c.close()


async def test_startup_fails_loudly_without_business_files(tmp_path: Path) -> None:
    with pytest.raises(BusinessConfigError):
        await build_container(settings(tmp_path, businesses_dir=str(tmp_path / "empty")))


def test_sms_webhook_logs_inbound_text(tmp_path: Path) -> None:
    params = {"From": "+15550000100", "To": DEMO_NUMBER, "Body": "Running 10 min late"}
    with TestClient(create_app(settings(tmp_path))) as c:
        r = c.post("/sms", data=params, headers=signed("/sms", params))
        assert r.status_code == 200
        msgs = c.portal.call(c.app.state.container.repo.recent_sms, 10, "northstar-dental")
    assert [(m.direction, m.status, m.body) for m in msgs] == [("inbound", "received", "Running 10 min late")]
