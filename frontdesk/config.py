"""Central configuration.

Every setting is read from environment variables (or the .env file) by
pydantic-settings. Field names map to upper-case env vars, e.g.
`openai_api_key` <- OPENAI_API_KEY. Keeping all settings in one typed class
means a typo in a setting name fails loudly at startup instead of silently
returning None deep inside a phone call.

Per-business settings (name, hours, services, greeting) are NOT here: they
live in one YAML file per business under BUSINESSES_DIR (see business.py).
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Server ---
    public_base_url: str = ""  # e.g. https://frontdesk.fly.dev (no trailing slash)
    port: int = 8000

    # --- Twilio ---
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = "+18554634568"  # the number confirmation texts are sent from
    # Texting needs carrier approval (toll-free verification, or A2P 10DLC for local
    # numbers). Until then texts are logged as "pending_verification" and not sent.
    sms_enabled: bool = False
    validate_twilio_signature: bool = True  # reject webhook requests not signed by Twilio

    # --- AI providers ---
    openai_api_key: str = ""
    llm_model: str = "gpt-4.1-mini"
    deepgram_api_key: str = ""
    stt_model: str = "nova-3"
    tts_voice_en: str = "aura-2-thalia-en"  # default voices; a business can pick its own in YAML
    tts_voice_es: str = "aura-2-celeste-es"

    # --- Storage ---
    # SQLite for local dev and tests; set to postgresql+asyncpg://... in production.
    database_url: str = "sqlite+aiosqlite:///./frontdesk.db"
    # Empty means "use an in-memory fake Redis" (fine for dev and tests, not for production).
    redis_url: str = ""
    recordings_dir: str = "recordings"
    audio_retention_days: int = 30

    # --- Businesses ---
    businesses_dir: str = "businesses"
    default_business: str = ""  # id to use when the dialled number matches no file; empty = first file

    # --- Dashboard ---
    dashboard_user: str = "owner"
    dashboard_password: str = ""  # empty disables the dashboard entirely (safe default)

    # --- Call behaviour ---
    echo_mode: bool = False  # test mode: play the caller's audio straight back
    # Endpointing: how long a pause counts as "the caller finished". Shorter = faster
    # replies but more risk of cutting people off mid-thought.
    stt_endpointing_ms: int = 200
    vad_min_silence_ms: int = 224
    vad_min_speech_ms: int = 96  # speech needed before a barge-in counts (ignores coughs, clicks)
    timezone: str = "America/New_York"  # fallback; each business sets its own


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object (lru_cache makes it a cheap singleton)."""
    return Settings()
