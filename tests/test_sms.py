"""Texts are always logged, only sent when enabled."""

from datetime import datetime, timedelta

from frontdesk.business import Business
from frontdesk.db.repo import Repo
from frontdesk.notify.sms import Texter, confirmation_text


class Gateway:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[tuple[str, str]] = []
        self.fail = fail

    async def send(self, to: str, body: str) -> None:
        if self.fail:
            raise RuntimeError("carrier error")
        self.sent.append((to, body))


async def test_disabled_logs_as_pending(repo: Repo) -> None:
    t = Texter(repo, Gateway(), enabled=False)
    assert await t.send("b", "+12125550100", "hi", kind="confirmation_booked") == "pending_verification"
    assert await t.send("b", "unknown:CA1", "hi", kind="confirmation_booked") == "failed"
    assert [m.status for m in await repo.recent_sms(10, "b")] == ["failed", "pending_verification"]


async def test_enabled_sends_and_records_failures(repo: Repo) -> None:
    g = Gateway()
    assert await Texter(repo, g, enabled=True).send("b", "+12125550100", "hi", kind="x", appointment_id=None) == "sent"
    assert g.sent == [("+12125550100", "hi")]
    assert await Texter(repo, Gateway(fail=True), enabled=True).send("b", "+12125550100", "hi", kind="x") == "failed"
    assert Texter(repo, None, enabled=True).enabled is False  # no Twilio credentials: nothing can be sent


async def test_confirmation_text(repo: Repo, business: Business) -> None:
    c = await repo.upsert_customer(business.id, "+12125550100", name="Sam")
    start = datetime(2026, 12, 9, 14, 30)
    a = await repo.create_appointment(business.id, c.id, service="Cleaning and checkup", start=start,
                                      end=start + timedelta(minutes=45))
    assert confirmation_text(business, a) == ("Demo Dental: your Cleaning and checkup is booked Wed Dec 9 at 2:30 PM. "
                                              "1 Main Street, Edison, New Jersey. Reply or call to change it.")
    assert "is moved to Wed Dec 9" in confirmation_text(business, a, "rescheduled")
    assert confirmation_text(business, a, "cancelled").startswith("Demo Dental: your Cleaning and checkup on Wed Dec 9 at 2:30 PM is cancelled.")
