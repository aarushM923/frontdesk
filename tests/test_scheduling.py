"""Slot finding: hours, boundaries, notice, capacity, buffers."""

from datetime import date, datetime, timedelta

from frontdesk.business import Booking
from frontdesk.scheduling import Slot, day_slots, find_slots, slot_is_free
from tests.conftest import NOW, make_business

TUE = date(2026, 12, 8)


def starts(slots: list[Slot]) -> list[str]:
    return [s.start.strftime("%a %H:%M") for s in slots]


def test_slots_respect_hours_notice_and_length() -> None:
    b = make_business()  # Tue 9-5, 15-minute boundaries, 60 min notice; NOW is Tue 9:00
    slots = day_slots(b, TUE, 45, [], NOW)
    assert starts(slots)[0] == "Tue 10:00"  # 9:00-9:45 are too soon (within 60 min notice)
    assert starts(slots)[-1] == "Tue 16:15"  # 16:15 + 45 = 17:00 closing; 16:30 would run past
    assert all(s.end - s.start == timedelta(minutes=45) for s in slots)


def test_closed_day_and_too_far_ahead_give_nothing() -> None:
    b = make_business()
    assert day_slots(b, date(2026, 12, 13), 30, [], NOW) == []  # Sunday
    assert day_slots(b, TUE + timedelta(days=31), 30, [], NOW) == []  # beyond max_days_ahead=30
    assert day_slots(b, TUE + timedelta(days=30), 30, [], NOW) != []


def test_capacity_and_overlap() -> None:
    b = make_business()
    taken = [(datetime(2026, 12, 8, 10, 0), datetime(2026, 12, 8, 10, 45))]
    free = starts(day_slots(b, TUE, 30, taken, NOW))
    # Anything overlapping 10:00-10:45 is gone (capacity 1); 10:45 is the first after it.
    assert "Tue 10:00" not in free and "Tue 10:30" not in free and "Tue 09:45" not in free
    assert "Tue 10:45" in free
    b2 = make_business(booking=Booking(slot_minutes=15, capacity=2, min_notice_minutes=60))
    assert "Tue 10:00" in starts(day_slots(b2, TUE, 30, taken, NOW))  # a second chair is free
    assert "Tue 10:00" not in starts(day_slots(b2, TUE, 30, taken * 2, NOW))  # both chairs taken


def test_buffer_keeps_a_gap() -> None:
    b = make_business(booking=Booking(slot_minutes=15, buffer_minutes=15, min_notice_minutes=60))
    taken = [(datetime(2026, 12, 8, 10, 0), datetime(2026, 12, 8, 10, 30))]
    free = starts(day_slots(b, TUE, 30, taken, NOW))
    assert "Tue 10:30" not in free and "Tue 10:45" in free  # 15 minutes kept free after 10:30
    assert "Tue 09:15" not in free and "Tue 09:00" not in free  # 9:15-9:45 would run into the 10:00's buffer


def test_find_slots_searches_forward_with_preference() -> None:
    b = make_business()
    sat = date(2026, 12, 12)
    morning = find_slots(b, 30, [], NOW, sat, "morning", limit=2)
    assert starts(morning) == ["Sat 09:00", "Sat 09:15"]
    assert find_slots(b, 30, [], NOW, sat, "afternoon", limit=2, days=1) == []  # Saturday closes at noon
    nxt = find_slots(b, 30, [], NOW, date(2026, 12, 13), "evening", limit=1)  # Sunday closed, evening = Wed only
    assert starts(nxt) == ["Wed 17:00"]
    assert len(find_slots(b, 30, [], NOW, TUE, "any", limit=4)) == 4


def test_slot_is_free_matches_exact_boundaries() -> None:
    b = make_business()
    assert slot_is_free(b, datetime(2026, 12, 8, 10, 0), 45, [], NOW)
    assert not slot_is_free(b, datetime(2026, 12, 8, 10, 5), 45, [], NOW)  # not on a 15-minute boundary
    assert not slot_is_free(b, datetime(2026, 12, 8, 9, 30), 45, [], NOW)  # too soon
    assert not slot_is_free(b, datetime(2026, 12, 8, 16, 30), 45, [], NOW)  # runs past closing


def test_slot_speech() -> None:
    s = Slot(datetime(2026, 12, 9, 14, 30), datetime(2026, 12, 9, 15, 0))
    assert s.say() == "Wednesday, December 9 at 2:30 PM" and s.hhmm() == "14:30"
