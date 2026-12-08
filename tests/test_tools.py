"""Tool handlers: the rules that keep bookings true."""

import json
from datetime import datetime

from frontdesk.business import Business
from frontdesk.db.repo import Repo
from frontdesk.llm.tools import TOOL_SCHEMAS, ToolContext, run_tool
from frontdesk.state.session_store import CallState
from tests.conftest import NOW

PHONE = "+12125550100"


def ctx_for(repo: Repo, business: Business, phone: str = PHONE) -> ToolContext:
    return ToolContext(repo=repo, state=CallState(call_sid="CA1", business_id=business.id, from_number=phone),
                       business=business, now=lambda: NOW)


async def call(ctx: ToolContext, name: str, **args) -> dict:
    return json.loads(await run_tool(ctx, name, json.dumps(args)))


def test_schemas_are_strict_and_complete() -> None:
    names = [t["function"]["name"] for t in TOOL_SCHEMAS]
    assert names == ["check_availability", "book_appointment", "find_appointments", "reschedule_appointment",
                     "cancel_appointment", "take_message", "transfer_to_human", "take_voicemail", "end_call"]
    for t in TOOL_SCHEMAS:
        p = t["function"]["parameters"]
        assert t["function"]["strict"] and p["additionalProperties"] is False
        assert set(p["required"]) == set(p["properties"])


async def test_check_availability_offers_real_slots(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    r = await call(ctx, "check_availability", service="cleaning", date="2026-12-08", time_preference="any")
    assert r["ok"] and r["service"] == "Cleaning and checkup" and r["minutes"] == 45
    assert [s["start"] for s in r["slots"]] == ["10:00", "10:15", "10:30"]
    assert r["slots"][0]["say"] == "Tuesday, December 8 at 10 AM"


async def test_check_availability_closed_day_points_to_next_openings(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    r = await call(ctx, "check_availability", service="Whitening", date="2026-12-13", time_preference="any")
    assert r["ok"] and "Closed on Sundays" in r["note"]
    assert r["slots"][0]["date"] == "2026-12-14"
    r = await call(ctx, "check_availability", service="Whitening", date="2026-12-12", time_preference="afternoon")
    assert "Nothing afternoon on Saturday" in r["note"] and r["slots"]


async def test_check_availability_errors(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    r = await call(ctx, "check_availability", service="haircut", date="2026-12-08", time_preference="any")
    assert not r["ok"] and "Cleaning and checkup" in r["error"]
    r = await call(ctx, "check_availability", service="cleaning", date="yesterday", time_preference="any")
    assert not r["ok"] and "YYYY-MM-DD" in r["error"]
    r = await call(ctx, "check_availability", service="cleaning", date="2026-12-01", time_preference="any")
    assert not r["ok"] and "in the past" in r["error"]


async def test_booking_needs_confirmation_name_and_a_free_slot(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    await repo.start_call("CA1", PHONE, business.id)
    base = dict(customer_name="Sam Lee", service="cleaning", date="2026-12-08", start="10:00", notes=None)
    r = await call(ctx, "book_appointment", **base, confirmed_by_caller=False)
    assert not r["ok"] and "clear yes" in r["error"]
    r = await call(ctx, "book_appointment", **{**base, "customer_name": ""}, confirmed_by_caller=True)
    assert not r["ok"] and "name" in r["error"]
    r = await call(ctx, "book_appointment", **{**base, "start": "09:15"}, confirmed_by_caller=True)
    assert not r["ok"] and "not available" in r["error"]  # within the 60-minute notice
    r = await call(ctx, "book_appointment", **{**base, "service": "haircut"}, confirmed_by_caller=True)
    assert not r["ok"] and "Unknown service" in r["error"]

    booked: list[tuple[int, str]] = []

    async def hook(appointment_id: int, kind: str) -> None:
        booked.append((appointment_id, kind))

    ctx.on_booking = hook
    r = await call(ctx, "book_appointment", **base, confirmed_by_caller=True)
    assert r["ok"] and r["say"] == "Cleaning and checkup on Tuesday, December 8 at 10 AM"
    assert "text confirmation" in r["next"]
    appt = await repo.get_appointment(r["appointment_id"])
    assert appt.customer.phone == PHONE and appt.customer.name == "Sam Lee"
    assert appt.end == datetime(2026, 12, 8, 10, 45) and appt.call_sid == "CA1"
    assert ctx.state.outcome == "booked" and ctx.state.appointment_id == appt.id
    assert (await repo.get_call("CA1")).outcome == "booked"
    assert booked == [(appt.id, "booked")]

    # The same slot is now gone for the next caller (capacity 1).
    other = ctx_for(repo, business, phone="+12125550199")
    r = await call(other, "book_appointment", **base, confirmed_by_caller=True)
    assert not r["ok"] and "not available" in r["error"]
    r = await call(other, "check_availability", service="cleaning", date="2026-12-08", time_preference="any")
    assert [s["start"] for s in r["slots"]] == ["10:45", "11:00", "11:15"]


async def test_find_reschedule_and_cancel_only_own_appointments(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    r = await call(ctx, "find_appointments")
    assert r["ok"] and r["appointments"] == [] and "different phone" in r["note"]
    r = await call(ctx, "book_appointment", customer_name="Sam", service="Toothache visit", date="2026-12-09",
                   start="11:00", notes="upper left", confirmed_by_caller=True)
    appt_id = r["appointment_id"]
    r = await call(ctx, "find_appointments")
    assert [a["appointment_id"] for a in r["appointments"]] == [appt_id]
    assert r["appointments"][0]["say"] == "Toothache visit on Wednesday, December 9 at 11 AM"

    stranger = ctx_for(repo, business, phone="+12125550199")
    r = await call(stranger, "cancel_appointment", appointment_id=appt_id, confirmed_by_caller=True)
    assert not r["ok"] and "different number" in r["error"]
    r = await call(stranger, "reschedule_appointment", appointment_id=appt_id, date="2026-12-09", start="12:00",
                   confirmed_by_caller=True)
    assert not r["ok"] and "different number" in r["error"]

    r = await call(ctx, "reschedule_appointment", appointment_id=appt_id, date="2026-12-09", start="11:00",
                   confirmed_by_caller=True)
    assert r["ok"]  # moving onto its own current slot is allowed (own interval is ignored)
    r = await call(ctx, "reschedule_appointment", appointment_id=appt_id, date="2026-12-09", start="12:00",
                   confirmed_by_caller=True)
    assert r["ok"] and r["start"] == "12:00" and ctx.state.outcome == "rescheduled"
    assert (await repo.get_appointment(appt_id)).end == datetime(2026, 12, 9, 12, 30)
    r = await call(ctx, "cancel_appointment", appointment_id=appt_id, confirmed_by_caller=False)
    assert not r["ok"]
    r = await call(ctx, "cancel_appointment", appointment_id=appt_id, confirmed_by_caller=True)
    assert r["ok"] and (await repo.get_appointment(appt_id)).status == "cancelled"
    r = await call(ctx, "cancel_appointment", appointment_id=appt_id, confirmed_by_caller=True)
    assert not r["ok"] and "No such active appointment" in r["error"]
    r = await call(ctx, "find_appointments")
    assert r["appointments"] == []


async def test_hidden_caller_id_cannot_look_up_or_leave_message_without_number(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business, phone="")
    r = await call(ctx, "find_appointments")
    assert not r["ok"] and "hidden" in r["error"]
    r = await call(ctx, "take_message", caller_name="Pat", callback_number=None, message="call me")
    assert not r["ok"] and "callback number" in r["error"]
    r = await call(ctx, "take_message", caller_name="Pat", callback_number="212 555 0177", message="call me")
    assert r["ok"]
    msgs = await repo.recent_messages(business.id)
    assert msgs[0].callback_phone == "+12125550177" and msgs[0].caller_name == "Pat"
    # Booking still works for a hidden number; the customer is keyed to the call.
    r = await call(ctx, "book_appointment", customer_name="Pat", service="Whitening", date="2026-12-08", start="11:00",
                   notes=None, confirmed_by_caller=True)
    assert r["ok"] and "text confirmation" not in r["next"]
    assert (await repo.get_appointment(r["appointment_id"])).customer.phone == "unknown:CA1"


async def test_take_message_keeps_a_booking_outcome(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    await repo.start_call("CA1", PHONE, business.id)
    r = await call(ctx, "take_message", caller_name="Sam", callback_number=None, message="")
    assert not r["ok"]
    r = await call(ctx, "take_message", caller_name="Sam", callback_number=None, message="Is the lot open Sundays?")
    assert r["ok"] and ctx.state.outcome == "message_taken"
    await call(ctx, "book_appointment", customer_name="Sam", service="cleaning", date="2026-12-08", start="10:00",
               notes=None, confirmed_by_caller=True)
    await call(ctx, "take_message", caller_name="Sam", callback_number=None, message="also, invoices?")
    assert ctx.state.outcome == "booked"  # a message after a booking doesn't hide the booking


async def test_actions_and_unknown_tool(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    await repo.start_call("CA1", PHONE, business.id)
    r = await call(ctx, "transfer_to_human", reason="angry")
    assert r["ok"] and ctx.pending_action == "transferred" and ctx.state.outcome == "transferred"
    assert ctx.outcome_before_action == ""
    r = await call(ctx, "end_call", reason="bye")
    assert ctx.pending_action == "end_call" and ctx.state.outcome == "transferred"  # end_call doesn't change outcome
    r = json.loads(await run_tool(ctx, "nope", "{}"))
    assert not r["ok"] and "unknown tool" in r["error"]
    r = json.loads(await run_tool(ctx, "book_appointment", "not json"))
    assert not r["ok"] and "internal error" in r["error"]
    assert ctx.calls[:2] == ["transfer_to_human", "end_call"]
