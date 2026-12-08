# FrontDesk

An AI phone receptionist for small businesses. It answers the phone, books, moves and cancels
appointments, answers questions from the business's own FAQ, takes messages, and hands the call to a
person when asked. Every client is one YAML file and one phone number; nothing about a client lives in
code.

**Try it:** call **+1 (855) 463-4568** and talk to the receptionist for Northstar Family Dental, a
fictional dentist in Edison, NJ. Ask for a cleaning next week, change your mind about the time, ask
where to park, or switch to Spanish mid-call.

Built with Python 3.11, FastAPI, Twilio Media Streams, Deepgram (speech in and out) and OpenAI. 140 tests,
every external service faked. The call engine is the one built and measured in
[HungerCue](https://github.com/aarushM923/hungercue) (100 simulated calls through the real pipeline:
936 ms median voice-to-voice latency, 92% field accuracy; 5 live phone calls, all saved correctly).

## What a call looks like

1. Twilio receives the call and asks `/voice` what to do. The server looks up the business by the number
   dialled, plays that business's recording notice, and opens a WebSocket back to `/media`.
2. Caller audio arrives as 20 ms mu-law frames. A voice-activity model (Silero) decides when the caller
   has started and stopped talking; Deepgram Nova-3 transcribes the speech as it happens.
3. The moment the caller stops, the transcript goes to GPT-4.1-mini with the business's prompt (hours,
   services, FAQ, booking rules) and a set of strict tools: check availability, book, find, reschedule,
   cancel, take a message, transfer, end the call.
4. The reply is streamed sentence by sentence through Deepgram Aura and back to the caller. The first
   audio usually starts within a second.
5. If the caller talks over the agent, playback is cut within a few frames and the conversation history
   records exactly which words the caller heard.
6. Every booking, message and turn is saved. The owner sees it all on a password-protected dashboard:
   the day's appointments, messages to return, each call's transcript and stereo recording (caller on the
   left, agent on the right), and a latency chart that splits every reply into speech-to-text, LLM and
   text-to-speech time.

## Adding a client

Copy `businesses/northstar-dental.yaml`, change the fields, point a Twilio number's voice webhook at
`https://<your-app>/voice`, restart. See [businesses/README.md](businesses/README.md) for every field.
A typical file:

```yaml
id: shear-joy
name: Shear Joy Salon
phone_numbers: ["+18555550123"]
timezone: America/New_York
hours:
  tue: {open: "10:00", close: "19:00"}
  sat: {open: "09:00", close: "15:00"}
services:
  - {name: Women's haircut, minutes: 45, price: 65}
  - {name: Color, minutes: 120, price: 140}
booking: {slot_minutes: 15, min_notice_minutes: 120, capacity: 2}
faq:
  - {q: Do you take walk-ins?, a: Yes when a chair is free, but booking is safer on Saturdays.}
transfer_number: "+12125550199"
languages: [en, es]
```

## Running it locally

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env            # fill in Twilio, OpenAI and Deepgram keys
.venv/bin/python -m pytest -q   # 140 tests, no keys needed
.venv/bin/uvicorn frontdesk.main:app --reload
```

For real calls Twilio must reach the server over HTTPS, so run a tunnel (for example `cloudflared tunnel
--url http://localhost:8000`), set `PUBLIC_BASE_URL` to the tunnel URL, and point the number's voice
webhook at `<PUBLIC_BASE_URL>/voice`. Without keys the server still starts and `/media` echoes audio
back, which is enough to prove the Twilio plumbing works.

## Deploying

The repo ships a `Dockerfile` and a `fly.toml` for [Fly.io](https://fly.io): one small machine in New
Jersey, SQLite on a persistent volume, call recordings on the same volume and deleted after 30 days.

```bash
fly launch --no-deploy --copy-config
fly volumes create frontdesk_data --size 1
fly secrets set TWILIO_ACCOUNT_SID=... TWILIO_AUTH_TOKEN=... OPENAI_API_KEY=... DEEPGRAM_API_KEY=... DASHBOARD_PASSWORD=...
fly deploy
```

Then set `PUBLIC_BASE_URL` to the app's `https://` address and point each client's number at `/voice`.

## Layout

```
frontdesk/
  main.py              FastAPI app: /voice, /media, /sms, /voicemail, /healthz
  business.py          one YAML -> Business (hours, services, booking rules, FAQ)
  scheduling.py        free-slot search: hours, notice, capacity, buffers
  pipeline/            CallSession: the per-call orchestrator, latency and cost tracking
  audio/               mu-law codec, Silero VAD, stereo WAV recorder
  stt/, tts/           Deepgram streaming speech-to-text and text-to-speech
  llm/                 system prompt, tool schemas, tool handlers, streaming agent
  telephony/           Twilio Media Streams protocol, hang-up/transfer/voicemail actions
  db/                  SQLAlchemy models and repository (customers, appointments, messages, calls, turns)
  dashboard/, web/     owner dashboard and the public landing page
  notify/              SMS confirmations (logged until the number is approved for texting)
  privacy/             recording retention
businesses/            one YAML per client
tests/                 140 tests; every external service is faked
```

## Privacy and safety

- Callers hear a recording notice before anything is recorded; the wording is per business.
- Recordings are deleted after 30 days unless the owner marks one to keep, and are only ever served
  through the authenticated dashboard.
- The agent can only book, change or cancel appointments that belong to the phone number calling.
- Nothing is saved until the caller has confirmed the details out loud.
- Twilio webhooks are signature-checked; dashboard forms reject cross-site posts.
- SMS is off by default (`SMS_ENABLED=0`) and every text that would have been sent is logged instead,
  so nothing goes out before the number is approved for texting.
