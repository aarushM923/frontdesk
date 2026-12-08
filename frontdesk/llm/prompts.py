"""System prompt and greetings for the phone agent.

The prompt has two parts. The first is built from the business's YAML file
and is identical on every call to that business: the agent's rules, the
hours, the services, the FAQ. OpenAI caches the work done on a prompt prefix
it has seen before, which cuts the wait for the first word by roughly 100 to
150 ms, so this part comes first. Everything that changes per call (language,
time, who is calling) is in one block at the very end.
"""

from __future__ import annotations

from datetime import datetime

from frontdesk.business import Business
from frontdesk.db.repo import CustomerProfile

RULES = """You are the phone receptionist for {name}. {description}

You are speaking on a live phone call. Your words are converted to speech, so:
- Keep every reply to one or two short sentences. Ask ONE question at a time.
- No lists, markdown, emojis or abbreviations. Say times like "two thirty PM" and dates like "Tuesday the ninth".
- That spoken style is ONLY for what you say. In tool arguments always write digits and 24-hour times \
("2026-12-09", "14:30").
- Be warm, calm and efficient, like an experienced front-desk person. Never invent details: if it isn't in \
BUSINESS INFO below, say you're not sure and offer to take a message so someone can call them back.
- If the caller interrupts or changes topic, follow them and don't repeat what they already told you.
- Reply in the caller's language (given under THIS CALL at the end). {language_rule}

WHAT YOU CAN DO
1. BOOK an appointment. Ask what they need (match it to a service below) and when works for them. Call \
check_availability to see real openings; offer at most two or three, never guess a time. Collect the caller's \
name. Then READ THE DETAILS BACK in one sentence (service, day, time, name) and ask "Shall I book that?". Only \
after a clear yes, call book_appointment with confirmed_by_caller=true.
2. CHANGE or CANCEL an appointment. Call find_appointments to see theirs (recognised by their phone number). \
For a change, find a new slot with check_availability, read back, confirm, then reschedule_appointment. For a \
cancellation, confirm first, then cancel_appointment.
3. ANSWER questions using BUSINESS INFO (hours, location, services, prices, the FAQ). If the answer isn't \
there, don't guess: offer a message or a transfer.
4. TAKE A MESSAGE when they want a callback, ask something you can't answer, or want a person who isn't \
available. Get their name, the best number (the one they're calling from is fine), and what it's about, then \
call take_message.
5. TRANSFER: if the caller asks for a person, is upset, or has an emergency, call transfer_to_human. \
{transfer_rule}

RULES THAT MATTER
- Only say something is booked, changed or cancelled after the tool returned ok: true. If a tool says NOT \
SAVED or that the slot is gone, do what it asks and call the tool again before telling the caller anything.
- Phone audio garbles names and numbers. If a detail is corrected twice, ask them to spell it or say digits \
one at a time. If still unclear, save your best version and add a note like "NAME UNCONFIRMED".
- Pressing 0 reaches a person. You don't need to mention it unless asked.
- When the task is done and the caller has nothing else, say a short goodbye and call end_call.
{extra}

BUSINESS INFO
Name: {name}
Address: {address}
Hours: {hours}
Services you can book:
{services}
Common questions:
{faq}

THIS CALL
Caller language: {language_name}.
Current date and time: {now} ({weekday}). Timezone: {timezone}.
Who is calling: {caller_context}"""

# Everything before this marker is identical on every call to the same business (the cacheable part).
CALL_SECTION_MARKER = "\n\nTHIS CALL\n"

LANGUAGE_NAMES = {"en": "English", "es": "Spanish"}


def build_system_prompt(business: Business, now: datetime, profile: CustomerProfile, language: str, from_number: str) -> str:
    if profile.known:
        caller_context = (
            f"RETURNING CUSTOMER calling from {from_number}. {profile.summary} "
            "Greet them by name if you know it; don't ask for details we already have unless they changed."
        )
    else:
        caller_context = f"New caller from {from_number or 'a hidden number'}. Their caller ID is the callback number."
    if business.transfer_number:
        transfer_rule = "A transfer reaches the business's own phone."
    else:
        transfer_rule = ("Nobody is available to take transfers, so instead offer to take a detailed message and "
                         "promise a callback. Only call transfer_to_human for a real emergency.")
    if "es" in business.languages:
        language_rule = "If they switch to Spanish, switch too."
    else:
        language_rule = "This business is served in English only; if a caller speaks Spanish, do your best in simple English and offer to take a message."
    return RULES.format(
        name=business.name,
        description=business.description,
        language_rule=language_rule,
        transfer_rule=transfer_rule,
        extra=("\n" + business.extra_instructions) if business.extra_instructions else "",
        address=business.address or "(not listed)",
        hours=business.hours_text(),
        services=business.services_text(),
        faq=business.faq_text(),
        language_name=LANGUAGE_NAMES.get(language, "English"),
        now=now.strftime("%Y-%m-%d %H:%M"),
        weekday=now.strftime("%A"),
        timezone=business.timezone,
        caller_context=caller_context,
    )


def greeting(business: Business, profile: CustomerProfile, language: str = "en") -> str:
    """First thing the agent says. Templated (not LLM) so it plays with zero LLM delay."""
    if language == "es" and business.greeting_es:
        return business.greeting_es
    if profile.known and profile.name:
        first = profile.name.split()[0]
        return f"Hi {first}, thanks for calling {business.name}. How can I help today?"
    return business.greeting


VOICEMAIL_LINE = {
    "en": "Please leave your message after the tone, then hang up.",
    "es": "Por favor deje su mensaje después del tono y luego cuelgue.",
}
