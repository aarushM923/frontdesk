"""Loading and validating business YAML files."""

from datetime import date, datetime, time
from pathlib import Path

import pytest

from frontdesk.business import BusinessConfigError, BusinessDirectory, business_from_dict, load_business, say_time
from tests.conftest import make_business

GOOD = {
    "id": "x", "name": "X Clinic", "phone_numbers": ["(212) 555-0100"], "greeting": "Hi.",
    "hours": {"mon": {"open": "09:00", "close": "17:00"}, "sun": "closed"},
    "services": [{"name": "Visit", "minutes": 30, "price": "$50"}],
    "faq": [{"q": "Parking?", "a": "Out back."}],
}


def test_minimal_file_loads_with_defaults() -> None:
    b = business_from_dict(GOOD)
    assert b.phone_numbers == ["+12125550100"]  # normalised to E.164
    assert b.hours["mon"].open == time(9, 0) and b.hours["sun"] is None and b.hours["tue"] is None
    assert b.booking.slot_minutes == 30 and b.booking.capacity == 1
    assert b.languages == ["en"] and b.transfer_number == ""
    assert b.services[0].price == "$50" and b.faq == [("Parking?", "Out back.")]


@pytest.mark.parametrize("field,value,words", [
    ("id", "", "'id' is required"),
    ("phone_numbers", ["12"], "valid number"),
    ("hours", {"funday": {"open": "09:00", "close": "17:00"}}, "unknown day"),
    ("hours", {"mon": {"open": "17:00", "close": "09:00"}}, "closes before it opens"),
    ("hours", {"mon": {"open": "9am", "close": "17:00"}}, "expected HH:MM"),
    ("services", [{"name": "Visit"}], "needs a 'name' and 'minutes'"),
    ("faq", [{"q": "Parking?"}], "needs 'q' and 'a'"),
    ("transfer_number", "call me", "not a valid phone number"),
    ("languages", ["fr"], "only contain en and es"),
    ("booking", {"slot_minutes": 0}, "must be positive"),
])
def test_bad_values_name_the_field(field: str, value: object, words: str) -> None:
    with pytest.raises(BusinessConfigError, match=words):
        business_from_dict({**GOOD, field: value}, where="x.yaml")


def test_load_from_file_and_directory(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("id: a\nname: A\nphone_numbers: ['+12125550101']\ngreeting: Hi\n")
    (tmp_path / "b.yml").write_text("id: b\nname: B\nphone_numbers: ['+12125550102']\ngreeting: Hey\n")
    (tmp_path / "notes.txt").write_text("ignored")
    d = BusinessDirectory.load_dir(tmp_path)
    assert [b.id for b in d.all()] == ["a", "b"] and d.default.id == "a"
    assert d.for_number("212-555-0102").id == "b"
    assert d.for_number("+19999999999").id == "a"  # unknown number -> default
    assert BusinessDirectory.load_dir(tmp_path, "b").default.id == "b"
    assert load_business(tmp_path / "a.yaml").greeting == "Hi"


def test_directory_rejects_duplicates_and_bad_default() -> None:
    a, b = make_business(id="a"), make_business(id="b")
    with pytest.raises(BusinessConfigError, match="two businesses"):
        BusinessDirectory([a, b])  # same phone number
    b.phone_numbers = ["+18555550101"]
    with pytest.raises(BusinessConfigError, match="matches no business"):
        BusinessDirectory([a, b], "zzz")
    with pytest.raises(BusinessConfigError, match="no businesses"):
        BusinessDirectory([])


def test_hours_text_groups_identical_days() -> None:
    b = make_business()
    assert b.hours_text() == ("Monday to Tuesday: 9 AM to 5 PM; Wednesday: 9 AM to 7 PM; Thursday to Friday: 9 AM to 5 PM; "
                              "Saturday: 9 AM to 12 PM; Sunday: closed.")
    assert b.is_open_at(datetime(2026, 12, 8, 10, 0)) and not b.is_open_at(datetime(2026, 12, 13, 10, 0))
    assert b.hours_on(date(2026, 12, 13)) is None  # a Sunday


def test_service_lookup_is_forgiving() -> None:
    b = make_business()
    assert b.service_named("cleaning and checkup").minutes == 45
    assert b.service_named("a cleaning").name == "Cleaning and checkup"
    assert b.service_named("Whitening").minutes == 60
    assert b.service_named("haircut") is None and b.service_named("") is None


def test_text_helpers() -> None:
    b = make_business()
    assert "- Cleaning and checkup (45 minutes, $120)" in b.services_text()
    assert "Q: Where do I park?\nA: Behind the building." in b.faq_text()
    assert b.default_recording_notice() == "Thanks for calling Demo Dental. This call may be recorded for quality."
    assert say_time(time(8, 0)) == "8 AM" and say_time(time(14, 30)) == "2:30 PM" and say_time(time(0, 0)) == "12 AM"


def test_shipped_demo_file_is_valid() -> None:
    d = BusinessDirectory.load_dir(Path(__file__).parent.parent / "businesses")
    assert d.default.id == "northstar-dental" and len(d.default.services) >= 3
