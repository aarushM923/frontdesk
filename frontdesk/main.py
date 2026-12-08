"""FastAPI application: the HTTP and WebSocket entry points.

Run locally with:  .venv/bin/uvicorn frontdesk.main:app --reload

Why FastAPI: a phone call is a long-lived WebSocket where we must listen,
transcribe, think and speak at the same time. FastAPI runs on asyncio, so one
process can juggle many of those concurrent tasks without a thread per call.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from frontdesk.config import Settings, get_settings
from frontdesk.dashboard.routes import build_router
from frontdesk.phone import normalize_phone
from frontdesk.pipeline.call_session import CallSession
from frontdesk.services import AppContainer, build_container
from frontdesk.telephony import twilio_stream as ts
from frontdesk.web.routes import build_public_router

log = logging.getLogger("frontdesk")
# uvicorn only configures its own loggers, so without this the app's INFO lines (which business
# answered, call started, per-turn latency) never reach the server logs.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response/>'

ContainerBuilder = Callable[[Settings], Awaitable[AppContainer]]


def ws_url_for(settings: Settings, request: Request) -> str:
    """The wss:// URL Twilio should open for the media stream."""
    base = settings.public_base_url or str(request.base_url).rstrip("/")
    # Twilio requires a secure WebSocket, so http(s) becomes ws(s).
    return base.replace("https://", "wss://").replace("http://", "ws://") + "/media"


async def verify_twilio(request: Request, settings: Settings) -> dict[str, str]:
    """Read the form body and reject the request if Twilio's signature is wrong."""
    form = {k: str(v) for k, v in (await request.form()).items()}
    if settings.validate_twilio_signature:
        # Behind a proxy (Fly, cloudflared) request.url may say http://, so we
        # rebuild the URL Twilio actually called from our public base URL.
        url = str(request.url)
        if settings.public_base_url:
            url = settings.public_base_url + request.url.path
            if request.url.query:
                url += "?" + request.url.query
        sig = request.headers.get("X-Twilio-Signature", "")
        if not ts.is_valid_twilio_request(settings.twilio_auth_token, url, form, sig):
            raise HTTPException(status_code=403, detail="invalid Twilio signature")
    return form


def create_app(settings: Settings | None = None, builder: ContainerBuilder = build_container) -> FastAPI:
    """Build the app. Tests pass their own Settings (and fake services)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once at startup (before the first request) and once at shutdown.
        container = await builder(settings)
        app.state.container = container
        container.start_background()
        yield
        await container.close()

    app = FastAPI(title="FrontDesk", lifespan=lifespan)
    app.state.settings = settings
    app.include_router(build_router(settings))  # /dashboard (password protected)
    app.include_router(build_public_router(settings))  # / public page

    def container_of(request: Request | WebSocket) -> AppContainer:
        return request.app.state.container  # type: ignore[no-any-return]

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/voice")
    async def voice(request: Request) -> Response:
        """Twilio calls this when a phone rings. We answer with streaming TwiML."""
        form = await verify_twilio(request, settings)
        business = container_of(request).businesses.for_number(form.get("To", ""))
        twiml = ts.stream_twiml(
            ws_url_for(settings, request), form.get("From", ""), business.default_recording_notice(),
            to_number=normalize_phone(form.get("To", "")),
        )
        return Response(content=twiml, media_type="text/xml")

    @app.post("/voicemail")
    async def voicemail(request: Request) -> Response:
        """Twilio posts here when a caller finishes leaving a voicemail."""
        form = await verify_twilio(request, settings)
        sid, url = form.get("CallSid", ""), form.get("RecordingUrl", "")
        if sid and url:
            await container_of(request).repo.update_call(sid, voicemail_url=url, outcome="voicemail")
        return Response(content=EMPTY_TWIML, media_type="text/xml")

    @app.post("/sms")
    async def sms(request: Request) -> Response:
        """Twilio posts here when someone texts a business's number. We log it for the dashboard."""
        form = await verify_twilio(request, settings)
        c = container_of(request)
        business = c.businesses.for_number(form.get("To", ""))
        await c.repo.log_sms(business.id, "inbound", normalize_phone(form.get("From", "")), form.get("Body", ""),
                             kind="inbound", status="received")
        return Response(content=EMPTY_TWIML, media_type="text/xml")

    @app.websocket("/media")
    async def media(websocket: WebSocket) -> None:
        """Twilio's live audio stream for one call."""
        await websocket.accept()
        services = container_of(websocket).call_services
        try:
            if settings.echo_mode or services is None:
                await echo_loop(websocket)
            else:
                session = CallSession(services, websocket.send_text)
                await session.run(websocket.receive_text)
        except WebSocketDisconnect:
            log.info("media stream disconnected")

    return app


async def echo_loop(websocket: WebSocket) -> None:
    """Fallback when AI keys aren't configured: send every inbound audio chunk straight back.

    Proves the Twilio round trip works and measures transport-only latency.
    """
    stream_sid = ""
    while True:
        event = ts.parse_message(await websocket.receive_text())
        if isinstance(event, ts.StartEvent):
            stream_sid = event.stream_sid
            log.info("call started (echo mode): %s", event.call_sid)
        elif isinstance(event, ts.MediaEvent) and stream_sid:
            await websocket.send_text(ts.media_message(stream_sid, event.payload))
        elif isinstance(event, ts.StopEvent):
            return


app = create_app()
