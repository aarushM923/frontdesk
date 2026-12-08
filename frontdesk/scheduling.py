"""Finding open appointment slots.

Pure functions, no database: the caller passes in the appointments already
booked, and gets back the slots that are still free. That keeps the rules in
one place and makes them easy to test with made-up dates.

A slot is free when:
- the business is open for the whole appointment that day,
- it starts on a slot boundary (every `slot_minutes` from opening time),
- it starts at least `min_notice_minutes` from now and within `max_days_ahead`,
- fewer than `capacity` existing appointments overlap it (plus the buffer).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from frontdesk.business import Business, say_time

Interval = tuple[datetime, datetime]


@dataclass(frozen=True)
class Slot:
    start: datetime
    end: datetime

    def say(self) -> str:
        """'Tuesday, December 9 at 2:30 PM', the way the agent reads it out."""
        return f"{self.start:%A, %B} {self.start.day} at {say_time(self.start.time())}"

    def hhmm(self) -> str:
        return self.start.strftime("%H:%M")


def _overlaps(a: Interval, b: Interval) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def day_slots(
    business: Business, day: date, minutes: int, booked: list[Interval], now: datetime
) -> list[Slot]:
    """Every free slot on one day for an appointment of `minutes`."""
    rules = business.booking
    hours = business.hours_on(day)
    if hours is None:
        return []
    if day > (now + timedelta(days=rules.max_days_ahead)).date():
        return []
    earliest = now + timedelta(minutes=rules.min_notice_minutes)
    opening = datetime.combine(day, hours.open)
    closing = datetime.combine(day, hours.close)
    step = timedelta(minutes=rules.slot_minutes)
    length = timedelta(minutes=minutes)
    buffer = timedelta(minutes=rules.buffer_minutes)
    slots = []
    start = opening
    while start + length <= closing:
        if start >= earliest:
            # The buffer applies on both sides: a new appointment can't start inside
            # another's buffer, and its own buffer can't run into the next one.
            busy = (start - buffer, start + length + buffer)
            overlapping = sum(1 for b in booked if _overlaps(busy, b))
            if overlapping < rules.capacity:
                slots.append(Slot(start, start + length))
        start += step
    return slots


def _preferred(slots: list[Slot], preference: str) -> list[Slot]:
    if preference == "morning":
        return [s for s in slots if s.start.hour < 12]
    if preference == "afternoon":
        return [s for s in slots if 12 <= s.start.hour < 17]
    if preference == "evening":
        return [s for s in slots if s.start.hour >= 17]
    return slots


def find_slots(
    business: Business,
    minutes: int,
    booked: list[Interval],
    now: datetime,
    from_day: date,
    preference: str = "any",
    limit: int = 4,
    days: int = 14,
) -> list[Slot]:
    """Up to `limit` free slots starting on `from_day`, searching forward up to `days`.

    `preference` narrows to morning / afternoon / evening; if that leaves nothing
    on a day, the day's other slots are NOT substituted (the agent should say
    "nothing in the morning, but I have 2:30" itself, using a second call).
    """
    found: list[Slot] = []
    for offset in range(days):
        day = from_day + timedelta(days=offset)
        for slot in _preferred(day_slots(business, day, minutes, booked, now), preference):
            found.append(slot)
            if len(found) >= limit:
                return found
    return found


def slot_is_free(business: Business, start: datetime, minutes: int, booked: list[Interval], now: datetime) -> bool:
    """Is this exact start time one of the free slots? (Used right before booking.)"""
    return any(s.start == start for s in day_slots(business, start.date(), minutes, booked, now))
