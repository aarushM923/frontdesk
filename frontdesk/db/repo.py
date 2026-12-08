"""Repository: every database read/write the app performs, in one place.

Keeping SQL out of the call pipeline, tools and dashboard means each of those
can be tested with a throwaway SQLite database, and switching to Postgres
changes nothing here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from frontdesk.db.models import Appointment, Call, Customer, Message, SmsMessage, Turn
from frontdesk.db.session import Database
from frontdesk.timeutil import now_local

Interval = tuple[datetime, datetime]


@dataclass
class CustomerProfile:
    """What we know about a phone number before the caller says a word."""

    customer_id: int | None = None
    name: str = ""
    upcoming: list[Appointment] = field(default_factory=list)
    summary: str = ""  # one line the LLM can use to greet a returning caller

    @property
    def known(self) -> bool:
        return self.customer_id is not None


class Repo:
    def __init__(self, db: Database) -> None:
        self.db = db

    # ---------- customers ----------

    async def lookup_customer(self, business_id: str, phone: str, now: datetime | None = None) -> CustomerProfile:
        """Recognise a returning caller by number, with their upcoming appointments."""
        if not phone:
            return CustomerProfile()
        now = now or now_local()
        async with self.db.session() as s:
            c = await s.scalar(select(Customer).where(Customer.business_id == business_id, Customer.phone == phone))
            if c is None:
                return CustomerProfile()
            upcoming = list(await s.scalars(
                select(Appointment)
                .where(Appointment.customer_id == c.id, Appointment.status == "booked", Appointment.start >= now)
                .order_by(Appointment.start)
            ))
        summary = f"Returning customer{' ' + c.name if c.name else ''}."
        if upcoming:
            a = upcoming[0]
            summary += f" Has an appointment: {a.service} on {a.start:%A %B %d} at {a.start:%H:%M} (id {a.id})."
            if len(upcoming) > 1:
                summary += f" Plus {len(upcoming) - 1} more upcoming."
        else:
            summary += " No upcoming appointments."
        return CustomerProfile(c.id, c.name, upcoming, summary)

    async def upsert_customer(self, business_id: str, phone: str, **fields: Any) -> Customer:
        """Insert or update by phone. Fields set to None are left unchanged."""
        async with self.db.session() as s:
            row = await s.scalar(select(Customer).where(Customer.business_id == business_id, Customer.phone == phone))
            if row is None:
                row = Customer(business_id=business_id, phone=phone)
                s.add(row)
            for key, value in fields.items():
                if value is not None:
                    setattr(row, key, value)
            await s.flush()  # assigns row.id without ending the transaction
            return row

    async def get_customer(self, customer_id: int) -> Customer | None:
        async with self.db.session() as s:
            return await s.get(Customer, customer_id)

    # ---------- appointments ----------

    async def booked_intervals(self, business_id: str, start: datetime, end: datetime) -> list[Interval]:
        """(start, end) of every booked appointment overlapping the window, for slot finding."""
        async with self.db.session() as s:
            rows = await s.scalars(
                select(Appointment).where(
                    Appointment.business_id == business_id,
                    Appointment.status == "booked",
                    Appointment.start < end,
                    Appointment.end > start,
                )
            )
            return [(a.start, a.end) for a in rows]

    async def appointments_between(self, business_id: str, start: datetime, end: datetime) -> list[Appointment]:
        async with self.db.session() as s:
            rows = await s.scalars(
                select(Appointment)
                .where(Appointment.business_id == business_id, Appointment.start >= start, Appointment.start < end)
                .options(selectinload(Appointment.customer))
                .order_by(Appointment.start)
            )
            return list(rows)

    async def create_appointment(self, business_id: str, customer_id: int, **fields: Any) -> Appointment:
        async with self.db.session() as s:
            a = Appointment(business_id=business_id, customer_id=customer_id, **fields)
            s.add(a)
            await s.flush()
            return a

    async def get_appointment(self, appointment_id: int) -> Appointment | None:
        """Load an appointment with its customer (async SQLAlchemy can't lazy-load later)."""
        async with self.db.session() as s:
            return await s.scalar(
                select(Appointment).where(Appointment.id == appointment_id).options(selectinload(Appointment.customer))
            )

    async def update_appointment(self, appointment_id: int, **fields: Any) -> Appointment | None:
        async with self.db.session() as s:
            a = await s.get(Appointment, appointment_id)
            if a is None:
                return None
            for key, value in fields.items():
                setattr(a, key, value)
            return a

    async def upcoming_appointments(self, business_id: str, phone: str, now: datetime) -> list[Appointment]:
        async with self.db.session() as s:
            rows = await s.scalars(
                select(Appointment)
                .join(Customer)
                .where(
                    Appointment.business_id == business_id,
                    Customer.phone == phone,
                    Appointment.status == "booked",
                    Appointment.start >= now,
                )
                .options(selectinload(Appointment.customer))
                .order_by(Appointment.start)
            )
            return list(rows)

    # ---------- messages ----------

    async def create_message(self, business_id: str, **fields: Any) -> Message:
        async with self.db.session() as s:
            m = Message(business_id=business_id, **fields)
            s.add(m)
            await s.flush()
            return m

    async def recent_messages(self, business_id: str, limit: int = 50) -> list[Message]:
        """Newest first, with unhandled ones ahead of handled ones."""
        async with self.db.session() as s:
            rows = await s.scalars(
                select(Message)
                .where(Message.business_id == business_id)
                .order_by(Message.handled, Message.created_at.desc())
                .limit(limit)
            )
            return list(rows)

    async def update_message(self, message_id: int, **fields: Any) -> Message | None:
        async with self.db.session() as s:
            m = await s.get(Message, message_id)
            if m is None:
                return None
            for key, value in fields.items():
                setattr(m, key, value)
            return m

    # ---------- calls, transcripts and latency ----------

    async def start_call(self, call_sid: str, from_number: str, business_id: str = "") -> Call:
        async with self.db.session() as s:
            existing = await s.scalar(select(Call).where(Call.call_sid == call_sid))
            if existing:
                return existing
            c = Call(call_sid=call_sid, from_number=from_number, business_id=business_id)
            s.add(c)
            await s.flush()
            return c

    async def add_transcript(self, call_sid: str, role: str, text: str) -> None:
        async with self.db.session() as s:
            c = await s.scalar(select(Call).where(Call.call_sid == call_sid))
            if c is None:
                return
            # Assign a *new* list: SQLAlchemy only notices JSON changes on reassignment.
            c.transcript = [*c.transcript, {"role": role, "text": text, "at": now_local().isoformat()}]

    async def drop_last_caller_line(self, call_sid: str) -> None:
        """Remove the caller's last transcript line and anything after it.

        Used when the caller turned out not to be finished (see CallSession's
        false-start handling): their words come back as part of one longer line.
        """
        async with self.db.session() as s:
            c = await s.scalar(select(Call).where(Call.call_sid == call_sid))
            if c is None:
                return
            lines = list(c.transcript)
            last = max((i for i, line in enumerate(lines) if line["role"] == "caller"), default=None)
            if last is not None:
                c.transcript = lines[:last]

    async def update_call(self, call_sid: str, **fields: Any) -> None:
        async with self.db.session() as s:
            c = await s.scalar(select(Call).where(Call.call_sid == call_sid))
            if c is None:
                return
            for key, value in fields.items():
                setattr(c, key, value)

    async def get_call(self, call_sid: str) -> Call | None:
        async with self.db.session() as s:
            return await s.scalar(select(Call).where(Call.call_sid == call_sid))

    async def recent_calls(self, limit: int = 50, business_id: str = "") -> list[Call]:
        async with self.db.session() as s:
            q = select(Call).order_by(Call.started_at.desc()).limit(limit)
            if business_id:
                q = q.where(Call.business_id == business_id)
            return list(await s.scalars(q))

    async def calls_with_audio_before(self, cutoff: datetime) -> list[Call]:
        """Calls older than cutoff that still hold raw audio (ours or a Twilio voicemail)
        and whose caller did NOT agree to longer retention."""
        async with self.db.session() as s:
            rows = await s.scalars(
                select(Call).where(
                    (Call.audio_path != "") | (Call.voicemail_url != ""),
                    Call.keep_audio.is_(False),
                    Call.started_at < cutoff,
                )
            )
            return list(rows)

    async def add_turn(self, call_sid: str, turn_index: int, **timings: Any) -> Turn:
        async with self.db.session() as s:
            t = Turn(call_sid=call_sid, turn_index=turn_index, **timings)
            s.add(t)
            await s.flush()
            return t

    async def mark_turn_interrupted(self, turn_id: int) -> None:
        async with self.db.session() as s:
            t = await s.get(Turn, turn_id)
            if t is not None:
                t.interrupted = True

    async def recent_turns(self, limit: int = 40, business_id: str = "") -> list[Turn]:
        """Latest completed turns, oldest first (for the latency chart)."""
        async with self.db.session() as s:
            q = select(Turn).order_by(Turn.id.desc()).limit(limit)
            if business_id:
                q = q.join(Call, Call.call_sid == Turn.call_sid).where(Call.business_id == business_id)
            rows = list(await s.scalars(q))
            return rows[::-1]

    async def turns_for_call(self, call_sid: str) -> list[Turn]:
        async with self.db.session() as s:
            rows = await s.scalars(select(Turn).where(Turn.call_sid == call_sid).order_by(Turn.turn_index))
            return list(rows)

    # ---------- SMS log ----------

    async def log_sms(
        self, business_id: str, direction: str, phone: str, body: str,
        kind: str = "", appointment_id: int | None = None, status: str = "sent",
    ) -> None:
        async with self.db.session() as s:
            s.add(SmsMessage(business_id=business_id, direction=direction, phone=phone, body=body,
                             kind=kind, appointment_id=appointment_id, status=status))

    async def recent_sms(self, limit: int = 50, business_id: str = "") -> list[SmsMessage]:
        async with self.db.session() as s:
            q = select(SmsMessage).order_by(SmsMessage.id.desc()).limit(limit)
            if business_id:
                q = q.where(SmsMessage.business_id == business_id)
            return list(await s.scalars(q))
