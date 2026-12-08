"""The system prompt and greeting are built from the business file."""

from frontdesk.business import Business
from frontdesk.db.repo import CustomerProfile
from frontdesk.llm.prompts import CALL_SECTION_MARKER, build_system_prompt, greeting
from tests.conftest import NOW, make_business


def test_prompt_contains_business_facts_and_call_block_last(business: Business) -> None:
    p = build_system_prompt(business, NOW, CustomerProfile(), "en", "+12125550100")
    assert p.startswith("You are the phone receptionist for Demo Dental.")
    assert "Monday to Tuesday: 9 AM to 5 PM" in p and "- Whitening (60 minutes, $350)" in p
    assert "Q: Where do I park?" in p and "1 Main Street" in p
    assert "A transfer reaches the business's own phone." in p and "If they switch to Spanish, switch too." in p
    static, call = p.split(CALL_SECTION_MARKER)
    assert "Current date and time: 2026-12-08 09:00 (Tuesday)" in call and "New caller from +12125550100" in call
    assert "2026-12-08" not in static  # nothing per-call leaks into the cacheable part


def test_prompt_varies_with_options() -> None:
    b = make_business(transfer_number="", languages=["en"], extra_instructions="Always mention the Oak Lane entrance.")
    p = build_system_prompt(b, NOW, CustomerProfile(), "en", "")
    assert "Nobody is available to take transfers" in p and "served in English only" in p
    assert "Always mention the Oak Lane entrance." in p and "a hidden number" in p


def test_returning_customer_context_and_greeting(business: Business) -> None:
    prof = CustomerProfile(customer_id=3, name="Sam Lee", summary="Returning customer Sam Lee. Has an appointment: Cleaning on Tuesday.")
    p = build_system_prompt(business, NOW, prof, "es", "+12125550100")
    assert "RETURNING CUSTOMER" in p and "Sam Lee" in p and "Caller language: Spanish" in p
    assert greeting(business, prof) == "Hi Sam, thanks for calling Demo Dental. How can I help today?"
    assert greeting(business, CustomerProfile()) == business.greeting
    b = make_business(greeting_es="Hola, gracias por llamar.")
    assert greeting(b, CustomerProfile(), "es") == "Hola, gracias por llamar."
    assert greeting(business, CustomerProfile(), "es") == business.greeting  # no Spanish greeting written
