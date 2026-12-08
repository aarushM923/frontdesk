"""Tools the LLM can call, and the code that runs them.

"Tool calling" means the model, instead of only writing text, can output a
structured request like book_appointment(service="Cleaning", date="2026-12-09",
...). We run the matching Python function and send the result back, and the
model then tells the caller what happened. Each schema below is what the model
sees.

Everything that must be TRUE (the slot is really free, the caller really
confirmed, the appointment really belongs to this caller) is checked here in
code, not left to the prompt. The model is good at conversation and bad at
arithmetic on dates, so the tools are strict and their error messages tell the
model exactly what to do next.

We use OpenAI "strict" schemas: the model's arguments are guaranteed to match
the JSON schema exactly. Strict mode requires every property to be listed as
required, so optional fields are typed as e.g. ["string", "null"].
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from frontdesk.business import PREFERENCES, Business, say_time
from frontdesk.db.models import Appointment
from frontdesk.db.repo import Repo
from frontdesk.phone import normalize_phone
from frontdesk.scheduling import Slot, find_slots, slot_is_free
from frontdesk.state.session_store import CallState
from frontdesk.timeutil import now_local, parse_hhmm

log = logging.getLogger(__name__)

# Called after a booking changes, with (appointment_id, "booked" | "rescheduled" | "cancelled").
BookingHook = Callable[[int, str], Awaitable[None]]


def _fn(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    """Wrap a property dict into the OpenAI tool schema format (strict mode)."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


S = {"type": "string"}
S_NULL = {"type": ["string", "null"]}
DATE = {"type": "string", "description": "Calendar date YYYY-MM-DD"}
HHMM = {"type": "string", "description": "24-hour local time HH:MM"}
CONFIRMED = {"type": "boolean", "description": "True only if the caller clearly said yes to the read-back"}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    _fn("check_availability", "List real open appointment times. Call this before offering any time.", {
        "service": {"type": "string", "description": "The service name, matching the list in BUSINESS INFO"},
        "date": DATE,
        "time_preference": {"type": "string", "enum": list(PREFERENCES),
                            "description": "Part of day the caller prefers; 'any' if they didn't say"},
    }),
    _fn("book_appointment", "Book an appointment. Only after reading the details back and a clear yes.", {
        "customer_name": S,
        "service": S,
        "date": DATE,
        "start": HHMM,
        "notes": {**S_NULL, "description": "Anything the business should know, e.g. 'tooth pain upper left'"},
        "confirmed_by_caller": CONFIRMED,
    }),
    _fn("find_appointments", "The caller's upcoming appointments, found by their phone number.", {}),
    _fn("reschedule_appointment", "Move an existing appointment to a new time. Only after a clear yes.", {
        "appointment_id": {"type": "integer"},
        "date": DATE,
        "start": HHMM,
        "confirmed_by_caller": CONFIRMED,
    }),
    _fn("cancel_appointment", "Cancel an existing appointment. Only after a clear yes.", {
        "appointment_id": {"type": "integer"},
        "confirmed_by_caller": CONFIRMED,
    }),
    _fn("take_message", "Save a message for the business to call back about.", {
        "caller_name": S,
        "callback_number": {**S_NULL, "description": "Digits as the caller said them, or null to use their caller ID"},
        "message": {"type": "string", "description": "What it's about, in the caller's words"},
    }),
    _fn("transfer_to_human", "Transfer the call to a person at the business.", {"reason": S}),
    _fn("take_voicemail", "Let the caller leave a recorded voicemail.", {"reason": S}),
    _fn("end_call", "Hang up after saying goodbye.", {"reason": S}),
]


@dataclass
class ToolContext:
    """Everything a tool needs, injected so tests can supply fakes."""

    repo: Repo
    state: CallState
    business: Business
    on_booking: BookingHook | None = None  # confirmation texts etc., run after a successful write
    # Set by transfer/voicemail/end tools; the call orchestrator acts on it after speaking.
    pending_action: str = ""
    # The call's outcome before transfer_to_human / take_voicemail changed it; put back
    # if the caller talks over the agent and the transfer never happens. None = unset.
    outcome_before_action: str | None = None
    calls: list[str] = field(default_factory=list)  # tool names called, for tests and evals
    # Current local time. None = real time; the call session passes its own clock.
    now: Callable[[], datetime] | None = None

    def clock(self) -> datetime:
        return self.now() if self.now is not None else now_local(self.business.timezone)

    def caller_phone(self) -> str:
        return normalize_phone(self.state.from_number)


def _parse_when(date_text: str, start_text: str) -> datetime | None:
    try:
        day = datetime.strptime(date_text, "%Y-%m-%d")
        h, m = parse_hhmm(start_text)
    except (ValueError, TypeError):
        return None
    return day.replace(hour=h, minute=m)


def _slot_json(slot: Slot) -> dict[str, str]:
    return {"date": slot.start.strftime("%Y-%m-%d"), "start": slot.hhmm(), "say": slot.say()}


def _appt_json(a: Appointment) -> dict[str, Any]:
    return {
        "appointment_id": a.id,
        "service": a.service,
        "date": a.start.strftime("%Y-%m-%d"),
        "start": a.start.strftime("%H:%M"),
        "say": f"{a.service} on {a.start:%A, %B} {a.start.day} at {say_time(a.start.time())}",
    }


async def _record_outcome(ctx: ToolContext, outcome: str) -> None:
    ctx.state.outcome = outcome
    await ctx.repo.update_call(ctx.state.call_sid, outcome=outcome)


async def _booked_around(ctx: ToolContext, day: datetime, days: int = 15) -> list[tuple[datetime, datetime]]:
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    return await ctx.repo.booked_intervals(ctx.business.id, start, start + timedelta(days=days))


# ------------------------------------------------------------------ the tools

async def check_availability(ctx: ToolContext, **a: Any) -> dict[str, Any]:
    service = ctx.business.service_named(a.get("service", ""))
    if service is None:
        names = ", ".join(s.name for s in ctx.business.services) or "none"
        return {"ok": False, "error": f"Unknown service. Ask which of these they want: {names}."}
    try:
        day = datetime.strptime(a.get("date", ""), "%Y-%m-%d")
    except (ValueError, TypeError):
        return {"ok": False, "error": "Date must be YYYY-MM-DD. Ask which day they'd like."}
    now = ctx.clock()
    if day.date() < now.date():
        return {"ok": False, "error": f"That date is in the past (today is {now:%Y-%m-%d}). Ask which day they mean."}
    preference = a.get("time_preference") if a.get("time_preference") in PREFERENCES else "any"
    booked = await _booked_around(ctx, day)
    on_day = find_slots(ctx.business, service.minutes, booked, now, day.date(), preference, limit=3, days=1)
    result: dict[str, Any] = {"ok": True, "service": service.name, "minutes": service.minutes}
    if on_day:
        result["slots"] = [_slot_json(s) for s in on_day]
        result["note"] = "Offer two or three of these, don't read the whole list."
        return result
    later = find_slots(ctx.business, service.minutes, booked, now, day.date() + timedelta(days=1), preference, limit=3, days=14)
    if ctx.business.hours_on(day.date()) is None:
        why = f"Closed on {day:%A}s."
    elif preference != "any":
        why = f"Nothing {preference} on {day:%A, %B} {day.day}."
    else:
        why = f"Nothing open on {day:%A, %B} {day.day}."
    result["slots"] = [_slot_json(s) for s in later]
    result["note"] = why + (" Next openings are listed; offer them." if later else
                            " No openings in the next two weeks either; offer to take a message.")
    return result


async def book_appointment(ctx: ToolContext, **a: Any) -> dict[str, Any]:
    if not a.get("confirmed_by_caller"):
        return {"ok": False, "error": "NOT SAVED. Read the service, day, time and name back and get a clear yes first."}
    service = ctx.business.service_named(a.get("service", ""))
    if service is None:
        return {"ok": False, "error": "NOT SAVED. Unknown service; ask which service they want."}
    start = _parse_when(a.get("date", ""), a.get("start", ""))
    if start is None:
        return {"ok": False, "error": "NOT SAVED. Date must be YYYY-MM-DD and start HH:MM. Ask again."}
    name = (a.get("customer_name") or "").strip()
    if not name:
        return {"ok": False, "error": "NOT SAVED. Ask for the caller's name, read back, then call book_appointment again."}
    now = ctx.clock()
    booked = await _booked_around(ctx, start, days=2)
    if not slot_is_free(ctx.business, start, service.minutes, booked, now):
        return {"ok": False, "error": "NOT SAVED. That time is not available (taken, outside hours, or too soon). "
                                      "Call check_availability again and offer what it returns."}
    phone = ctx.caller_phone() or f"unknown:{ctx.state.call_sid}"
    customer = await ctx.repo.upsert_customer(ctx.business.id, phone, name=name, language=ctx.state.language)
    appt = await ctx.repo.create_appointment(
        ctx.business.id, customer.id, service=service.name, start=start,
        end=start + timedelta(minutes=service.minutes), notes=a.get("notes") or "", call_sid=ctx.state.call_sid,
    )
    ctx.state.appointment_id = appt.id
    await _record_outcome(ctx, "booked")
    if ctx.on_booking:
        await ctx.on_booking(appt.id, "booked")
    text = "They'll get a text confirmation." if ctx.business.sms_confirmations and ctx.caller_phone() else ""
    return {"ok": True, **_appt_json(appt), "next": f"Confirm it's booked. {text}".strip()}


async def find_appointments(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    phone = ctx.caller_phone()
    if not phone:
        return {"ok": False, "error": "Caller ID is hidden, so their appointments can't be looked up. "
                                      "Offer to take a message so the business can call them back."}
    upcoming = await ctx.repo.upcoming_appointments(ctx.business.id, phone, ctx.clock())
    if not upcoming:
        return {"ok": True, "appointments": [], "note": "No upcoming appointments under this number. "
                                                         "Ask if they booked from a different phone; if so, take a message."}
    return {"ok": True, "appointments": [_appt_json(x) for x in upcoming]}


async def _owned_appointment(ctx: ToolContext, appointment_id: Any) -> Appointment | dict[str, Any]:
    """The appointment, if it exists, is still booked, and belongs to this caller."""
    try:
        appt = await ctx.repo.get_appointment(int(appointment_id))
    except (TypeError, ValueError):
        appt = None
    if appt is None or appt.business_id != ctx.business.id or appt.status != "booked":
        return {"ok": False, "error": "NOT SAVED. No such active appointment. Call find_appointments and use an id from it."}
    if appt.customer.phone != ctx.caller_phone():
        return {"ok": False, "error": "NOT SAVED. That appointment was booked from a different number. For their "
                                      "security, offer to take a message so the business can call them back."}
    return appt


async def reschedule_appointment(ctx: ToolContext, **a: Any) -> dict[str, Any]:
    if not a.get("confirmed_by_caller"):
        return {"ok": False, "error": "NOT SAVED. Read the new day and time back and get a clear yes first."}
    found = await _owned_appointment(ctx, a.get("appointment_id"))
    if isinstance(found, dict):
        return found
    start = _parse_when(a.get("date", ""), a.get("start", ""))
    if start is None:
        return {"ok": False, "error": "NOT SAVED. Date must be YYYY-MM-DD and start HH:MM. Ask again."}
    minutes = int((found.end - found.start).total_seconds() // 60)
    booked = [b for b in await _booked_around(ctx, start, days=2) if b != (found.start, found.end)]
    if not slot_is_free(ctx.business, start, minutes, booked, ctx.clock()):
        return {"ok": False, "error": "NOT SAVED. That time is not available. Call check_availability again."}
    appt = await ctx.repo.update_appointment(found.id, start=start, end=start + timedelta(minutes=minutes))
    assert appt is not None
    ctx.state.appointment_id = appt.id
    await _record_outcome(ctx, "rescheduled")
    if ctx.on_booking:
        await ctx.on_booking(appt.id, "rescheduled")
    return {"ok": True, **_appt_json(appt), "next": "Confirm the new time."}


async def cancel_appointment(ctx: ToolContext, **a: Any) -> dict[str, Any]:
    if not a.get("confirmed_by_caller"):
        return {"ok": False, "error": "NOT SAVED. Confirm which appointment to cancel and get a clear yes first."}
    found = await _owned_appointment(ctx, a.get("appointment_id"))
    if isinstance(found, dict):
        return found
    appt = await ctx.repo.update_appointment(found.id, status="cancelled")
    assert appt is not None
    ctx.state.appointment_id = appt.id
    await _record_outcome(ctx, "cancelled")
    if ctx.on_booking:
        await ctx.on_booking(appt.id, "cancelled")
    return {"ok": True, **_appt_json(appt), "next": "Confirm it's cancelled and offer to rebook."}


async def take_message(ctx: ToolContext, **a: Any) -> dict[str, Any]:
    body = (a.get("message") or "").strip()
    if not body:
        return {"ok": False, "error": "NOT SAVED. Ask what the message is about."}
    callback = normalize_phone(a.get("callback_number") or "") or ctx.caller_phone()
    if not callback:
        return {"ok": False, "error": "NOT SAVED. Caller ID is hidden; ask for a callback number, digit by digit."}
    name = (a.get("caller_name") or "").strip()
    msg = await ctx.repo.create_message(
        ctx.business.id, caller_name=name, callback_phone=callback, body=body, call_sid=ctx.state.call_sid,
    )
    if ctx.state.outcome not in ("booked", "rescheduled", "cancelled"):
        await _record_outcome(ctx, "message_taken")
    return {"ok": True, "message_id": msg.id, "next": "Tell them someone will call back, and ask if there's anything else."}


async def _set_action(ctx: ToolContext, action: str, reason: str) -> dict[str, Any]:
    ctx.pending_action = action
    ctx.outcome_before_action = ctx.state.outcome
    if action != "end_call":
        ctx.state.outcome = action
        await ctx.repo.update_call(ctx.state.call_sid, outcome=action)
    log.info("%s requested: %s", action, reason)
    return {"ok": True, "next": "Say one short sentence; the system handles the rest."}


HANDLERS: dict[str, Callable[..., Awaitable[dict[str, Any]]]] = {
    "check_availability": check_availability,
    "book_appointment": book_appointment,
    "find_appointments": find_appointments,
    "reschedule_appointment": reschedule_appointment,
    "cancel_appointment": cancel_appointment,
    "take_message": take_message,
    "transfer_to_human": lambda ctx, reason: _set_action(ctx, "transferred", reason),
    "take_voicemail": lambda ctx, reason: _set_action(ctx, "voicemail", reason),
    "end_call": lambda ctx, reason: _set_action(ctx, "end_call", reason),
}


async def run_tool(ctx: ToolContext, name: str, arguments_json: str) -> str:
    """Execute one tool call from the model; always returns a JSON string for the model."""
    ctx.calls.append(name)
    handler = HANDLERS.get(name)
    if handler is None:
        return json.dumps({"ok": False, "error": f"unknown tool {name}"})
    try:
        args = json.loads(arguments_json or "{}")
        result = await handler(ctx, **args)
    except Exception as e:  # report the failure to the model so it can recover gracefully
        log.exception("tool %s failed", name)
        result = {"ok": False, "error": f"internal error: {type(e).__name__}. Offer to take a message."}
    return json.dumps(result)
