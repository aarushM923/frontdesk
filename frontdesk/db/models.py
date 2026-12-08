"""Database tables (SQLAlchemy 2 ORM).

Each class is one table. `Mapped[...]` type hints tell SQLAlchemy the column
type, so the same models work on SQLite (local/tests) and Postgres (production).

Every row belongs to one business (`business_id`, the id from its YAML file),
because one server answers for many businesses. Businesses themselves are not
in the database: they are config files, edited by hand and kept in git.

Time convention: every timestamp is a *naive local time* in the business's
timezone. Appointments are local events ("Tuesday at 2:30"), and owners read
local times on the dashboard, so storing local time avoids off-by-hours bugs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from frontdesk.timeutil import now_local


class Base(DeclarativeBase):
    """Parent class that collects every table definition for create_all()."""


class Customer(Base):
    """A caller we've seen before, per business. Lets the agent greet by name."""

    __tablename__ = "customers"
    __table_args__ = (UniqueConstraint("business_id", "phone", name="uq_customer_business_phone"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[str] = mapped_column(String(60), index=True)
    phone: Mapped[str] = mapped_column(String(20), index=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    notes: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(5), default="en")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now_local)

    appointments: Mapped[list[Appointment]] = relationship(back_populates="customer")


class Appointment(Base):
    """One booking. Status: booked -> completed | cancelled | no_show."""

    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[str] = mapped_column(String(60), index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    service: Mapped[str] = mapped_column(String(200), default="")
    start: Mapped[datetime] = mapped_column(DateTime, index=True)
    end: Mapped[datetime] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(20), default="booked", index=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    call_sid: Mapped[str] = mapped_column(String(64), default="")  # the call that booked it ("" = dashboard)
    reminder_sent: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now_local)

    customer: Mapped[Customer] = relationship(back_populates="appointments")


class Message(Base):
    """A message the agent took for the business ("please call me back about...")."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[str] = mapped_column(String(60), index=True)
    caller_name: Mapped[str] = mapped_column(String(200), default="")
    callback_phone: Mapped[str] = mapped_column(String(20), default="")
    body: Mapped[str] = mapped_column(Text, default="")
    call_sid: Mapped[str] = mapped_column(String(64), default="")
    handled: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now_local)


class Call(Base):
    __tablename__ = "calls"

    id: Mapped[int] = mapped_column(primary_key=True)
    call_sid: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    business_id: Mapped[str] = mapped_column(String(60), default="", index=True)
    from_number: Mapped[str] = mapped_column(String(20), default="")
    language: Mapped[str] = mapped_column(String(5), default="en")
    started_at: Mapped[datetime] = mapped_column(DateTime, default=now_local)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # List of {"role": "caller"|"agent", "text": str, "at": iso time}.
    transcript: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # booked, rescheduled, cancelled, message_taken, answered, transferred, voicemail, no_action
    outcome: Mapped[str] = mapped_column(String(30), default="")
    audio_path: Mapped[str] = mapped_column(String(300), default="")
    voicemail_url: Mapped[str] = mapped_column(String(300), default="")  # Twilio recording, if left
    keep_audio: Mapped[bool] = mapped_column(Boolean, default=False)  # caller agreed to longer retention
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


class Turn(Base):
    """Latency breakdown for one agent reply, so we can show where time goes."""

    __tablename__ = "turns"

    id: Mapped[int] = mapped_column(primary_key=True)
    call_sid: Mapped[str] = mapped_column(String(64), index=True)
    turn_index: Mapped[int] = mapped_column(Integer)
    endpoint_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    stt_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    llm_first_token_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    tts_first_byte_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    v2v_ms: Mapped[float | None] = mapped_column(Float, nullable=True)  # voice-to-voice total
    interrupted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now_local)


class SmsMessage(Base):
    """Log of every text sent or received, for the dashboard and debugging."""

    __tablename__ = "sms_messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[str] = mapped_column(String(60), default="", index=True)
    direction: Mapped[str] = mapped_column(String(10))  # outbound | inbound
    phone: Mapped[str] = mapped_column(String(20), index=True)
    body: Mapped[str] = mapped_column(Text)
    appointment_id: Mapped[int | None] = mapped_column(ForeignKey("appointments.id"), nullable=True)
    kind: Mapped[str] = mapped_column(String(30), default="")  # confirmation, reminder, inbound
    # sent | pending_verification (SMS disabled until the number is approved) | failed | received
    status: Mapped[str] = mapped_column(String(30), default="sent")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now_local)
