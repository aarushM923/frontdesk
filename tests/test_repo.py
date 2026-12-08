"""Database layer: customers, appointments, messages, calls, texts."""

from datetime import datetime, timedelta

from frontdesk.db.repo import Repo
from tests.conftest import NOW

B = "demo-dental"


async def test_customer_lookup_and_upsert(repo: Repo) -> None:
    assert not (await repo.lookup_customer(B, "+12125550100", NOW)).known
    c = await repo.upsert_customer(B, "+12125550100", name="Sam")
    await repo.upsert_customer(B, "+12125550100", name=None, language="es")  # None leaves the name alone
    again = await repo.get_customer(c.id)
    assert again.name == "Sam" and again.language == "es"
    other = await repo.upsert_customer("other-biz", "+12125550100", name="Different")
    assert other.id != c.id  # the same phone is a separate customer per business
    a = await repo.create_appointment(B, c.id, service="Cleaning", start=NOW + timedelta(days=1),
                                      end=NOW + timedelta(days=1, minutes=45))
    prof = await repo.lookup_customer(B, "+12125550100", NOW)
    assert prof.known and prof.name == "Sam" and [x.id for x in prof.upcoming] == [a.id]
    assert "Cleaning on Wednesday December 09 at 09:00" in prof.summary
    assert not (await repo.lookup_customer(B, "", NOW)).known


async def test_appointments_queries(repo: Repo) -> None:
    c = await repo.upsert_customer(B, "+12125550100", name="Sam")
    t = datetime(2026, 12, 9, 10, 0)
    a1 = await repo.create_appointment(B, c.id, service="A", start=t, end=t + timedelta(minutes=30))
    a2 = await repo.create_appointment(B, c.id, service="B", start=t + timedelta(hours=2), end=t + timedelta(hours=3))
    await repo.update_appointment(a2.id, status="cancelled")
    day = await repo.appointments_between(B, t.replace(hour=0), t.replace(hour=0) + timedelta(days=1))
    assert [a.id for a in day] == [a1.id, a2.id] and day[0].customer.name == "Sam"
    busy = await repo.booked_intervals(B, t.replace(hour=0), t.replace(hour=23))
    assert busy == [(t, t + timedelta(minutes=30))]  # cancelled ones don't block slots
    up = await repo.upcoming_appointments(B, "+12125550100", NOW)
    assert [a.id for a in up] == [a1.id]
    assert await repo.upcoming_appointments(B, "+12125550100", t + timedelta(days=1)) == []
    assert await repo.update_appointment(999, status="x") is None
    assert await repo.get_appointment(999) is None


async def test_messages(repo: Repo) -> None:
    m1 = await repo.create_message(B, caller_name="A", callback_phone="+1", body="first")
    m2 = await repo.create_message(B, caller_name="B", callback_phone="+1", body="second")
    await repo.update_message(m2.id, handled=True)
    msgs = await repo.recent_messages(B)
    assert [m.id for m in msgs] == [m1.id, m2.id]  # unhandled first
    assert await repo.update_message(999, handled=True) is None
    assert await repo.recent_messages("other") == []


async def test_calls_transcripts_turns_and_sms(repo: Repo) -> None:
    await repo.start_call("CA1", "+12125550100", B)
    await repo.start_call("CA1", "+12125550100", B)  # idempotent
    await repo.start_call("CA2", "+12125550101", "other")
    await repo.add_transcript("CA1", "agent", "Hi")
    await repo.add_transcript("CA1", "caller", "one sixty")
    await repo.add_transcript("CA1", "agent", "Sorry?")
    await repo.drop_last_caller_line("CA1")
    call = await repo.get_call("CA1")
    assert [t["text"] for t in call.transcript] == ["Hi"] and call.business_id == B
    await repo.update_call("CA1", outcome="booked")
    assert [c.call_sid for c in await repo.recent_calls(10, B)] == ["CA1"]
    assert len(await repo.recent_calls(10)) == 2
    t = await repo.add_turn("CA1", 1, v2v_ms=700, stt_ms=100)
    await repo.add_turn("CA2", 1, v2v_ms=900)
    await repo.mark_turn_interrupted(t.id)
    assert [x.v2v_ms for x in await repo.recent_turns(10)] == [700, 900]
    assert [x.v2v_ms for x in await repo.recent_turns(10, B)] == [700]
    assert (await repo.turns_for_call("CA1"))[0].interrupted
    await repo.log_sms(B, "outbound", "+12125550100", "hello", kind="confirmation_booked", status="pending_verification")
    sms = await repo.recent_sms(10, B)
    assert sms[0].status == "pending_verification" and sms[0].business_id == B
    assert await repo.recent_sms(10, "other") == []
    old = NOW - timedelta(days=40)
    await repo.update_call("CA1", audio_path="/tmp/x.wav", started_at=old)
    assert [c.call_sid for c in await repo.calls_with_audio_before(NOW - timedelta(days=30))] == ["CA1"]
