"""One YAML file per business: who the phone agent is answering for.

Adding a client to FrontDesk means writing one file in the businesses folder
(see businesses/README.md for the format) and pointing their phone number at
the server. Nothing in the code changes. Calls are routed by the number the
caller dialled, so one server can answer for many businesses at once.

Everything the agent says about a business comes from here: the greeting, the
opening hours, the services it can book, the answers to common questions, and
where to transfer calls. If it isn't in the file, the agent doesn't know it,
which is exactly what we want: it can't invent prices or hours.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import yaml

from frontdesk.phone import normalize_phone
from frontdesk.timeutil import parse_hhmm

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
DAY_NAMES = {
    "mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday",
    "fri": "Friday", "sat": "Saturday", "sun": "Sunday",
}
_STOPWORDS = {"a", "an", "the", "and", "or", "of", "for", "with", "to", "my", "some"}
PREFERENCES = ("morning", "afternoon", "evening", "any")


class BusinessConfigError(ValueError):
    """A YAML file is missing something or has a value we can't use."""


@dataclass
class Service:
    name: str
    minutes: int  # how long an appointment of this kind takes
    price: str = ""  # free text, e.g. "$120" or "covered by most insurance"; "" = don't mention
    description: str = ""


@dataclass
class DayHours:
    open: time
    close: time


@dataclass
class Booking:
    slot_minutes: int = 30  # appointments start on these boundaries (e.g. 9:00, 9:30, ...)
    buffer_minutes: int = 0  # gap kept free after each appointment
    min_notice_minutes: int = 60  # the earliest bookable slot is this far in the future
    max_days_ahead: int = 30
    capacity: int = 1  # how many appointments may overlap (chairs, staff, bays)


@dataclass
class Business:
    id: str
    name: str
    phone_numbers: list[str]  # E.164; the numbers callers dial to reach this business
    greeting: str
    timezone: str = "America/New_York"
    address: str = ""
    description: str = ""
    hours: dict[str, DayHours | None] = field(default_factory=dict)  # key: mon..sun; None = closed
    services: list[Service] = field(default_factory=list)
    booking: Booking = field(default_factory=Booking)
    faq: list[tuple[str, str]] = field(default_factory=list)  # (question, answer)
    transfer_number: str = ""  # where "talk to a person" goes; "" = take a message instead
    languages: list[str] = field(default_factory=lambda: ["en"])
    greeting_es: str = ""
    voice: str = ""  # Deepgram Aura voice name; "" = the server default
    recording_notice: str = ""  # "" = a default notice built from the name
    sms_confirmations: bool = True
    extra_instructions: str = ""  # free text appended to the agent's instructions

    # ---------- hours ----------

    def hours_on(self, day: date) -> DayHours | None:
        return self.hours.get(DAYS[day.weekday()])

    def is_open_at(self, when: datetime) -> bool:
        h = self.hours_on(when.date())
        return h is not None and h.open <= when.time() < h.close

    def hours_text(self) -> str:
        """Opening hours as a sentence the agent can read out, grouping identical days."""
        groups: list[tuple[list[str], DayHours | None]] = []
        for key in DAYS:
            h = self.hours.get(key)
            if groups and groups[-1][1] == h:
                groups[-1][0].append(key)
            else:
                groups.append(([key], h))
        parts = []
        for keys, h in groups:
            span = DAY_NAMES[keys[0]] if len(keys) == 1 else f"{DAY_NAMES[keys[0]]} to {DAY_NAMES[keys[-1]]}"
            parts.append(f"{span}: {'closed' if h is None else f'{say_time(h.open)} to {say_time(h.close)}'}")
        return "; ".join(parts) + "."

    # ---------- services ----------

    def service_named(self, name: str) -> Service | None:
        """Find a service by (fuzzy) name: exact first, then substring either way."""
        wanted = name.strip().casefold()
        if not wanted:
            return None
        for s in self.services:
            if s.name.casefold() == wanted:
                return s
        for s in self.services:
            if wanted in s.name.casefold() or s.name.casefold() in wanted:
                return s
        # "a cleaning" -> "Cleaning and checkup": any meaningful word in common.
        asked = {w for w in wanted.replace("-", " ").split() if w not in _STOPWORDS}
        for s in self.services:
            if asked & {w for w in s.name.casefold().replace("-", " ").split() if w not in _STOPWORDS}:
                return s
        return None

    def services_text(self) -> str:
        lines = []
        for s in self.services:
            line = f"{s.name} ({s.minutes} minutes"
            line += f", {s.price})" if s.price else ")"
            if s.description:
                line += f": {s.description}"
            lines.append(line)
        return "\n".join(f"- {line}" for line in lines) if lines else "- (no bookable services listed)"

    def faq_text(self) -> str:
        return "\n".join(f"Q: {q}\nA: {a}" for q, a in self.faq) if self.faq else "(none)"

    def default_recording_notice(self) -> str:
        return self.recording_notice or f"Thanks for calling {self.name}. This call may be recorded for quality."


def say_time(t: time) -> str:
    """08:00 -> '8 AM', 14:30 -> '2:30 PM' (how a person says it on the phone)."""
    hour = t.hour % 12 or 12
    suffix = "AM" if t.hour < 12 else "PM"
    return f"{hour} {suffix}" if t.minute == 0 else f"{hour}:{t.minute:02d} {suffix}"


# ---------------------------------------------------------------- loading

def _time(value: Any, where: str) -> time:
    try:
        h, m = parse_hhmm(str(value))
    except ValueError as e:
        raise BusinessConfigError(f"{where}: expected HH:MM, got {value!r}") from e
    return time(h, m)


def _hours(raw: Any, where: str) -> dict[str, DayHours | None]:
    if not isinstance(raw, dict):
        raise BusinessConfigError(f"{where}: hours must map day names (mon..sun) to open/close or 'closed'")
    out: dict[str, DayHours | None] = {}
    for key, value in raw.items():
        day = str(key).lower()[:3]
        if day not in DAYS:
            raise BusinessConfigError(f"{where}: unknown day {key!r} (use mon, tue, wed, thu, fri, sat, sun)")
        if value in (None, "closed", "Closed", False):
            out[day] = None
            continue
        if not isinstance(value, dict) or "open" not in value or "close" not in value:
            raise BusinessConfigError(f"{where}: {day} needs 'open' and 'close' times or the word closed")
        opening, closing = _time(value["open"], f"{where} {day} open"), _time(value["close"], f"{where} {day} close")
        if closing <= opening:
            raise BusinessConfigError(f"{where}: {day} closes before it opens")
        out[day] = DayHours(opening, closing)
    for day in DAYS:
        out.setdefault(day, None)
    return out


def business_from_dict(data: dict[str, Any], where: str = "business") -> Business:
    """Validate a parsed YAML mapping and build a Business. Errors name the field."""
    for required in ("id", "name", "phone_numbers", "greeting"):
        if not data.get(required):
            raise BusinessConfigError(f"{where}: '{required}' is required")
    numbers = [normalize_phone(str(n)) for n in data["phone_numbers"]]
    if not all(numbers):
        raise BusinessConfigError(f"{where}: every phone number must be a valid number, e.g. +12125550100")
    services = []
    for i, s in enumerate(data.get("services") or []):
        if not isinstance(s, dict) or not s.get("name") or not s.get("minutes"):
            raise BusinessConfigError(f"{where}: service {i + 1} needs a 'name' and 'minutes'")
        services.append(Service(str(s["name"]), int(s["minutes"]), str(s.get("price", "") or ""),
                                str(s.get("description", "") or "")))
    b = data.get("booking") or {}
    booking = Booking(
        slot_minutes=int(b.get("slot_minutes", 30)),
        buffer_minutes=int(b.get("buffer_minutes", 0)),
        min_notice_minutes=int(b.get("min_notice_minutes", 60)),
        max_days_ahead=int(b.get("max_days_ahead", 30)),
        capacity=int(b.get("capacity", 1)),
    )
    if booking.slot_minutes <= 0 or booking.capacity <= 0:
        raise BusinessConfigError(f"{where}: booking slot_minutes and capacity must be positive")
    faq = []
    for i, item in enumerate(data.get("faq") or []):
        if not isinstance(item, dict) or not item.get("q") or not item.get("a"):
            raise BusinessConfigError(f"{where}: faq item {i + 1} needs 'q' and 'a'")
        faq.append((str(item["q"]).strip(), str(item["a"]).strip()))
    transfer = str(data.get("transfer_number") or "")
    if transfer and not normalize_phone(transfer):
        raise BusinessConfigError(f"{where}: transfer_number is not a valid phone number")
    languages = [str(x) for x in (data.get("languages") or ["en"])]
    if any(lang not in ("en", "es") for lang in languages):
        raise BusinessConfigError(f"{where}: languages may only contain en and es")
    return Business(
        id=str(data["id"]),
        name=str(data["name"]),
        phone_numbers=numbers,
        greeting=str(data["greeting"]).strip(),
        timezone=str(data.get("timezone") or "America/New_York"),
        address=str(data.get("address") or ""),
        description=str(data.get("description") or "").strip(),
        hours=_hours(data.get("hours") or {}, where),
        services=services,
        booking=booking,
        faq=faq,
        transfer_number=normalize_phone(transfer) if transfer else "",
        languages=languages,
        greeting_es=str(data.get("greeting_es") or "").strip(),
        voice=str(data.get("voice") or ""),
        recording_notice=str(data.get("recording_notice") or "").strip(),
        sms_confirmations=bool(data.get("sms_confirmations", True)),
        extra_instructions=str(data.get("extra_instructions") or "").strip(),
    )


def load_business(path: Path) -> Business:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise BusinessConfigError(f"{path.name}: the file must be a YAML mapping")
    return business_from_dict(data, where=path.name)


class BusinessDirectory:
    """All configured businesses, looked up by the number the caller dialled."""

    def __init__(self, businesses: list[Business], default_id: str = "") -> None:
        if not businesses:
            raise BusinessConfigError("no businesses configured: add a YAML file to the businesses folder")
        self.businesses = businesses
        self.by_id = {b.id: b for b in businesses}
        if len(self.by_id) != len(businesses):
            raise BusinessConfigError("two business files share the same id")
        self.by_number: dict[str, Business] = {}
        for b in businesses:
            for n in b.phone_numbers:
                if n in self.by_number:
                    raise BusinessConfigError(f"phone number {n} is listed by two businesses")
                self.by_number[n] = b
        if default_id and default_id not in self.by_id:
            raise BusinessConfigError(f"DEFAULT_BUSINESS={default_id!r} matches no business id")
        self.default = self.by_id[default_id] if default_id else businesses[0]

    @classmethod
    def load_dir(cls, folder: str | Path, default_id: str = "") -> BusinessDirectory:
        paths = sorted(p for p in Path(folder).glob("*.y*ml") if p.is_file())
        return cls([load_business(p) for p in paths], default_id)

    def for_number(self, dialled: str) -> Business:
        """The business for the dialled number, or the default when it matches none
        (e.g. a test call from the Twilio console, or a number not yet in any file)."""
        return self.by_number.get(normalize_phone(dialled), self.default)

    def get(self, business_id: str) -> Business | None:
        return self.by_id.get(business_id)

    def all(self) -> list[Business]:
        return list(self.businesses)
