"""Sending text messages.

Every text goes through `Texter.send`, which ALWAYS logs it to the database
(so the owner sees it on the dashboard) and only actually sends it through
Twilio when SMS_ENABLED is on. US carriers block business texting until the
number is approved (toll-free verification, or A2P 10DLC for local numbers),
so until then messages are saved with status "pending_verification".
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from twilio.rest import Client

from frontdesk.business import Business, say_time
from frontdesk.db.models import Appointment
from frontdesk.db.repo import Repo

log = logging.getLogger(__name__)


class SmsGateway(Protocol):
    async def send(self, to: str, body: str) -> None: ...


class TwilioSms:
    def __init__(self, account_sid: str, auth_token: str, from_number: str) -> None:
        self.client = Client(account_sid, auth_token)
        self.from_number = from_number

    async def send(self, to: str, body: str) -> None:
        # Twilio's library blocks while waiting for the HTTP reply; run it in a thread.
        await asyncio.to_thread(lambda: self.client.messages.create(to=to, from_=self.from_number, body=body))


class Texter:
    def __init__(self, repo: Repo, gateway: SmsGateway | None, enabled: bool) -> None:
        self.repo = repo
        self.gateway = gateway
        self.enabled = enabled and gateway is not None

    async def send(self, business_id: str, to: str, body: str, kind: str, appointment_id: int | None = None) -> str:
        """Send (or queue as pending) one text. Returns the status recorded."""
        if not to or to.startswith("unknown:"):
            status = "failed"
            log.warning("no phone number for %s text (appointment %s)", kind, appointment_id)
        elif not self.enabled:
            status = "pending_verification"
            log.info("SMS disabled, logged only -> %s: %s", to, body)
        else:
            try:
                assert self.gateway is not None
                await self.gateway.send(to, body)
                status = "sent"
            except Exception:
                log.exception("SMS to %s failed", to)
                status = "failed"
        await self.repo.log_sms(business_id, "outbound", to, body, kind=kind, appointment_id=appointment_id, status=status)
        return status


def confirmation_text(business: Business, appt: Appointment, kind: str = "booked") -> str:
    """The text a customer gets after booking, rescheduling or cancelling."""
    when = f"{appt.start:%a %b} {appt.start.day} at {say_time(appt.start.time())}"
    if kind == "cancelled":
        return f"{business.name}: your {appt.service} on {when} is cancelled. Call us any time to rebook."
    verb = "is booked" if kind == "booked" else "is moved to"
    where = f" {business.address}." if business.address else ""
    return f"{business.name}: your {appt.service} {verb} {when}.{where} Reply or call to change it."
