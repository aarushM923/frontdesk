"""Builds the real services the app uses (the "wiring" in one place).

Each external dependency (OpenAI, Deepgram, Twilio) is only created if its
credentials are configured, so the server can start (and the tests and
dashboard can run) without every key in place.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from frontdesk.audio.vad import SileroVAD, VadSegmenter, load_session
from frontdesk.business import BusinessDirectory
from frontdesk.config import Settings
from frontdesk.db.repo import Repo
from frontdesk.db.session import Database
from frontdesk.notify.sms import Texter, TwilioSms, confirmation_text
from frontdesk.pipeline.call_session import Services
from frontdesk.privacy.retention import RecordingDeleter, run_retention, twilio_recording_deleter
from frontdesk.state.session_store import SessionStore, make_redis
from frontdesk.stt.deepgram import DeepgramSTT
from frontdesk.telephony.actions import TwilioCallActions
from frontdesk.tts.aura import AuraTTS

log = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """Long-lived objects shared by every request, created once at startup."""

    settings: Settings
    db: Database
    repo: Repo
    store: SessionStore
    businesses: BusinessDirectory
    texter: Texter
    recording_deleter: RecordingDeleter | None = None  # deletes Twilio voicemails after 30 days
    call_services: Services | None = None  # None until AI keys are configured
    background: list[asyncio.Task[None]] = field(default_factory=list)

    def start_background(self) -> None:
        self.background.append(
            asyncio.create_task(run_retention(self.repo, self.settings.audio_retention_days, self.recording_deleter))
        )

    async def close(self) -> None:
        # Cancel background tasks AND wait for them before closing the database, so a
        # task cancelled mid-query can't be left waiting on a connection we've disposed.
        for task in self.background:
            task.cancel()
        await asyncio.gather(*self.background, return_exceptions=True)
        self.background.clear()
        tts = getattr(self.call_services, "tts", None) if self.call_services else None
        if isinstance(tts, AuraTTS):
            await tts.aclose()
        await self.db.close()


def missing_call_keys(settings: Settings) -> list[str]:
    """Which env vars a real (non-echo) call still needs."""
    needed = {"OPENAI_API_KEY": settings.openai_api_key, "DEEPGRAM_API_KEY": settings.deepgram_api_key}
    return [name for name, value in needed.items() if not value]


def booking_notifier(repo: Repo, texter: Texter, businesses: BusinessDirectory):
    """After a booking changes, text the customer a confirmation (logged even while SMS is off)."""

    async def hook(appointment_id: int, kind: str) -> None:
        appt = await repo.get_appointment(appointment_id)
        if appt is None:
            return
        business = businesses.get(appt.business_id)
        if business is None or not business.sms_confirmations:
            return
        await texter.send(business.id, appt.customer.phone, confirmation_text(business, appt, kind),
                          kind=f"confirmation_{kind}", appointment_id=appt.id)

    return hook


async def build_container(settings: Settings) -> AppContainer:
    db = Database(settings.database_url)
    await db.create_tables()
    repo = Repo(db)
    store = SessionStore(make_redis(settings.redis_url))
    businesses = BusinessDirectory.load_dir(settings.businesses_dir, settings.default_business)
    log.info("answering for %d business(es): %s", len(businesses.all()), ", ".join(b.id for b in businesses.all()))
    has_twilio = bool(settings.twilio_account_sid and settings.twilio_auth_token)
    gateway = (
        TwilioSms(settings.twilio_account_sid, settings.twilio_auth_token, settings.twilio_phone_number)
        if has_twilio
        else None
    )
    texter = Texter(repo, gateway, enabled=settings.sms_enabled)
    container = AppContainer(
        settings=settings, db=db, repo=repo, store=store, businesses=businesses, texter=texter,
        recording_deleter=(
            twilio_recording_deleter(settings.twilio_account_sid, settings.twilio_auth_token) if has_twilio else None
        ),
    )

    missing = missing_call_keys(settings)
    if missing:
        log.warning("AI keys missing (%s): calls will run in echo mode", ", ".join(missing))
        return container

    from openai import AsyncOpenAI  # imported lazily: only needed once keys exist

    vad_session = load_session()  # load the ONNX model once for all calls
    actions = TwilioCallActions(settings.twilio_account_sid, settings.twilio_auth_token) if has_twilio else None
    container.call_services = Services(
        settings=settings,
        repo=repo,
        store=store,
        businesses=businesses,
        llm_client=AsyncOpenAI(api_key=settings.openai_api_key),
        tts=AuraTTS(settings.deepgram_api_key, settings.tts_voice_en, settings.tts_voice_es),
        stt_factory=lambda: DeepgramSTT(
            settings.deepgram_api_key, settings.stt_model, endpointing_ms=settings.stt_endpointing_ms
        ),
        vad_factory=lambda: VadSegmenter(
            SileroVAD(session=vad_session),
            min_speech_ms=settings.vad_min_speech_ms,
            min_silence_ms=settings.vad_min_silence_ms,
        ),
        actions=actions,
        on_booking=booking_notifier(repo, texter, businesses),
    )
    return container
