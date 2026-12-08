"""Dashboard tests: access control, pages, audio, consent, messages, appointments, chart data."""

from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from frontdesk.config import Settings
from frontdesk.dashboard.routes import latency_rows, latency_stats
from frontdesk.db.models import Turn
from frontdesk.main import create_app
from frontdesk.timeutil import now_local

AUTH = ("owner", "s3cret")
SAME_ORIGIN = {"origin": "http://testserver"}
BUSINESSES = str(Path(__file__).parent.parent / "businesses")
B = "northstar-dental"


def client(tmp_path: Path, **kw) -> TestClient:
    s = Settings(_env_file=None, database_url=f"sqlite+aiosqlite:///{tmp_path / 'd.db'}", businesses_dir=BUSINESSES,
                 recordings_dir=str(tmp_path / "rec"), dashboard_password=kw.pop("password", "s3cret"), **kw)
    return TestClient(create_app(s))


def test_disabled_without_password(tmp_path: Path) -> None:
    with client(tmp_path, password="") as c:
        assert c.get("/dashboard", auth=AUTH).status_code == 404


def test_requires_correct_login(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        r = c.get("/dashboard")
        assert r.status_code == 401 and "Basic" in r.headers["www-authenticate"]
        assert c.get("/dashboard", auth=("owner", "wrong")).status_code == 401
        assert c.get("/dashboard", auth=("someone", "s3cret")).status_code == 401
        assert c.get("/dashboard", auth=AUTH).status_code == 200
        assert c.get("/dashboard?business=nope", auth=AUTH).status_code == 404


def test_index_shows_appointments_messages_sms_and_chart(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        repo = c.app.state.container.repo
        today = now_local().replace(hour=15, minute=0, second=0)

        async def seed():
            cust = await repo.upsert_customer(B, "+15550000200", name="Sam <Lee>")
            await repo.create_appointment(B, cust.id, service="Cleaning and checkup", start=today,
                                          end=today + timedelta(minutes=45), notes="first visit")
            await repo.create_message(B, caller_name="Pat", callback_phone="+15550000201", body="Call about invoice")
            await repo.start_call("CA1", "+15550000200", B)
            await repo.update_call("CA1", outcome="booked")
            await repo.add_turn("CA1", 1, stt_ms=100, endpoint_ms=20, llm_first_token_ms=300, tts_first_byte_ms=150, v2v_ms=650)
            await repo.log_sms(B, "outbound", "+15550000200", "hello", kind="confirmation_booked", status="pending_verification")

        c.portal.call(seed)
        html = c.get("/dashboard", auth=AUTH).text
    assert "Sam &lt;Lee&gt;" in html  # escaped: names come from callers
    assert "first visit" in html and "Call about invoice" in html and "pending verification" in html
    assert "Texting is not switched on yet" in html and "Booked" in html
    assert "650 ms" in html and "✓ under" in html and '"v2v_ms": 650' in html


def test_bad_day_param(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        assert c.get("/dashboard?day=tomorrow", auth=AUTH).status_code == 400
        assert c.get("/dashboard?day=2026-12-09", auth=AUTH).status_code == 200


def test_message_handled_and_appointment_status_forms(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        repo = c.app.state.container.repo

        async def seed():
            cust = await repo.upsert_customer(B, "+15550000200", name="Sam")
            a = await repo.create_appointment(B, cust.id, service="Filling", start=datetime(2026, 12, 9, 10, 0),
                                              end=datetime(2026, 12, 9, 10, 45))
            m = await repo.create_message(B, caller_name="Pat", callback_phone="+1", body="hi")
            return a.id, m.id

        appt_id, msg_id = c.portal.call(seed)
        # Cross-site posts are refused; same-origin ones work.
        assert c.post(f"/dashboard/messages/{msg_id}/handled", auth=AUTH).status_code == 403
        r = c.post(f"/dashboard/messages/{msg_id}/handled", auth=AUTH, headers=SAME_ORIGIN, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == f"/dashboard?business={B}#messages"
        assert c.portal.call(repo.recent_messages, B)[0].handled
        assert c.post("/dashboard/messages/999/handled", auth=AUTH, headers=SAME_ORIGIN).status_code == 404

        r = c.post(f"/dashboard/appointments/{appt_id}/status", data={"status": "completed"}, auth=AUTH,
                   headers=SAME_ORIGIN, follow_redirects=False)
        assert r.status_code == 303 and "day=2026-12-09" in r.headers["location"]
        assert c.portal.call(repo.get_appointment, appt_id).status == "completed"
        assert c.post(f"/dashboard/appointments/{appt_id}/status", data={"status": "lost"}, auth=AUTH,
                      headers=SAME_ORIGIN).status_code == 400


def test_call_page_audio_and_consent(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        repo = c.app.state.container.repo
        rec_dir = tmp_path / "rec"
        rec_dir.mkdir()
        (rec_dir / "CA1.wav").write_bytes(b"RIFF....WAVE")
        outside = tmp_path / "secret.wav"
        outside.write_bytes(b"nope")

        async def seed():
            await repo.start_call("CA1", "+15550000200", B)
            await repo.add_transcript("CA1", "caller", "hello <b>there</b>")
            await repo.update_call("CA1", audio_path=str(rec_dir / "CA1.wav"), outcome="message_taken")
            await repo.start_call("CA2", "+15550000201", B)
            await repo.update_call("CA2", audio_path=str(outside))

        c.portal.call(seed)
        page = c.get("/dashboard/calls/CA1", auth=AUTH)
        assert page.status_code == 200 and "hello &lt;b&gt;there&lt;/b&gt;" in page.text
        assert "Message taken" in page.text and "Northstar Family Dental" in page.text
        audio = c.get("/dashboard/calls/CA1/audio", auth=AUTH)
        assert audio.status_code == 200 and audio.content == b"RIFF....WAVE"
        assert audio.headers["cache-control"] == "private, no-store"
        assert c.get("/dashboard/calls/CA2/audio", auth=AUTH).status_code == 404  # outside the recordings folder
        assert c.get("/dashboard/calls/NOPE", auth=AUTH).status_code == 404
        assert c.get("/dashboard/calls/CA1/audio").status_code == 401

        assert c.post("/dashboard/calls/CA1/keep-audio", auth=AUTH).status_code == 403  # no Origin header
        r = c.post("/dashboard/calls/CA1/keep-audio", auth=AUTH, headers=SAME_ORIGIN, follow_redirects=False)
        assert r.status_code == 303
        assert c.portal.call(repo.get_call, "CA1").keep_audio is True
        assert "Withdraw consent" in c.get("/dashboard/calls/CA1", auth=AUTH).text


def test_latency_helpers() -> None:
    t1 = Turn(call_sid="CA1234", turn_index=1, stt_ms=100, endpoint_ms=50, llm_first_token_ms=300,
              tts_first_byte_ms=100, v2v_ms=700, created_at=datetime(2026, 12, 8, 9, 0))
    t2 = Turn(call_sid="CA1234", turn_index=2, v2v_ms=None, created_at=datetime(2026, 12, 8, 9, 1))
    t3 = Turn(call_sid="CA1234", turn_index=3, stt_ms=None, v2v_ms=1600, interrupted=True,
              created_at=datetime(2026, 12, 8, 9, 2))
    rows = latency_rows([t1, t2, t3])
    assert [r["label"] for r in rows] == ["1234#1", "1234#3"]
    assert rows[0]["other_ms"] == 150 and sum(rows[0][k] for k in ("stt_ms", "endpoint_ms", "llm_first_token_ms", "tts_first_byte_ms", "other_ms")) == 700
    assert rows[1]["other_ms"] == 1600 and rows[1]["interrupted"]
    stats = latency_stats([t1, t2, t3])
    assert stats == {"count": 2, "p50": 700, "p95": 1600, "target_p50": 800, "target_p95": 1500}
    assert latency_stats([])["p50"] is None
