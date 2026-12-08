"""Public page at /: what this is, with the demo number to call.

Nothing private is shown here. It exists so a prospective client (or anyone
reading the portfolio) can land on the server, read what it does, and call the
demo line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

from frontdesk.config import Settings

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def pretty_phone(e164: str) -> str:
    """+18554634568 -> (855) 463-4568"""
    digits = e164.lstrip("+")
    if len(digits) == 11 and digits.startswith("1"):
        return f"({digits[1:4]}) {digits[4:7]}-{digits[7:]}"
    return e164


def build_public_router(settings: Settings) -> APIRouter:
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> Response:
        container: Any = request.app.state.container
        demo = container.businesses.default
        number = demo.phone_numbers[0] if demo.phone_numbers else ""
        return TEMPLATES.TemplateResponse(request, "home.html", {
            "demo": demo, "number": number, "pretty": pretty_phone(number),
        })

    return router
