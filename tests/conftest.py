"""Shared pytest fixtures."""

from collections.abc import AsyncIterator
from datetime import datetime, time
from pathlib import Path

import pytest

from frontdesk.business import Booking, Business, BusinessDirectory, DayHours, Service
from frontdesk.db.repo import Repo
from frontdesk.db.session import Database

# A fixed "now" for every test that reasons about dates: Tuesday Dec 8 2026, 9:00 AM.
NOW = datetime(2026, 12, 8, 9, 0)


def make_business(**overrides) -> Business:
    """A small dental practice open weekdays 9 to 5 (Wednesday to 7), Saturday mornings."""
    nine_five = DayHours(time(9, 0), time(17, 0))
    fields = dict(
        id="demo-dental",
        name="Demo Dental",
        phone_numbers=["+18555550100"],
        greeting="Thanks for calling Demo Dental. How can I help?",
        address="1 Main Street, Edison, New Jersey",
        description="A family dental practice.",
        hours={"mon": nine_five, "tue": nine_five, "wed": DayHours(time(9, 0), time(19, 0)), "thu": nine_five,
               "fri": nine_five, "sat": DayHours(time(9, 0), time(12, 0)), "sun": None},
        services=[Service("Cleaning and checkup", 45, "$120"), Service("Toothache visit", 30, "$95"),
                  Service("Whitening", 60, "$350")],
        booking=Booking(slot_minutes=15, buffer_minutes=0, min_notice_minutes=60, max_days_ahead=30, capacity=1),
        faq=[("Do you take insurance?", "Yes, most major plans."), ("Where do I park?", "Behind the building.")],
        transfer_number="+12125550199",
        languages=["en", "es"],
    )
    fields.update(overrides)
    return Business(**fields)


@pytest.fixture
def business() -> Business:
    return make_business()


@pytest.fixture
def businesses(business: Business) -> BusinessDirectory:
    return BusinessDirectory([business])


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    """A brand-new SQLite database file per test, deleted afterwards by pytest."""
    database = Database(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await database.create_tables()
    yield database
    await database.close()


@pytest.fixture
def repo(db: Database) -> Repo:
    return Repo(db)
