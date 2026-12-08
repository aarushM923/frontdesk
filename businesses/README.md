# Adding a business

One YAML file per business in this folder. The server reads them all at startup and
routes each call by the number the caller dialled, so one server answers for many
businesses. To add a client:

1. Copy `northstar-dental.yaml` to `<their-id>.yaml` and fill it in.
2. Buy or port a Twilio number for them and list it under `phone_numbers`.
3. Point that number's voice webhook at `https://<server>/voice` (POST) and its
   messaging webhook at `https://<server>/sms`.
4. Restart the server. Call the number.

## Fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Short slug used in the database and dashboard URL. Never change it after launch. |
| `name` | yes | How the agent names the business out loud. |
| `phone_numbers` | yes | The Twilio numbers callers dial, in `+1XXXXXXXXXX` form. |
| `greeting` | yes | The first sentence the caller hears. Written, not generated, so it plays instantly. |
| `greeting_es` | no | Spanish greeting, used once a caller is heard speaking Spanish (needs `es` in `languages`). |
| `languages` | no | `[en]` (default) or `[en, es]`. |
| `timezone` | no | IANA name, default `America/New_York`. All times in the file are local. |
| `address` | no | Read out when asked. |
| `description` | no | One or two sentences the agent knows about the business. |
| `hours` | no | `mon`..`sun`, each `{open: "HH:MM", close: "HH:MM"}` or `closed`. Missing days are closed. |
| `services` | no | What can be booked: `name`, `minutes` (required), `price`, `description`. The agent only books from this list. |
| `booking.slot_minutes` | no | Appointments start every N minutes from opening (default 30). |
| `booking.buffer_minutes` | no | Gap kept free after each appointment (default 0). |
| `booking.min_notice_minutes` | no | Earliest bookable slot is this far ahead (default 60). |
| `booking.max_days_ahead` | no | How far out callers may book (default 30). |
| `booking.capacity` | no | How many appointments may overlap: chairs, staff, bays (default 1). |
| `faq` | no | List of `q` / `a`. The agent answers from these and from the fields above, and nothing else. |
| `transfer_number` | no | Where "talk to a person" goes. Empty means take a message instead. |
| `sms_confirmations` | no | Text the customer after booking (default true; sent only once the number is approved for texting). |
| `voice` | no | A Deepgram Aura voice name, e.g. `aura-2-thalia-en`, `aura-2-orion-en`. |
| `recording_notice` | no | Played before the agent picks up. Default: "Thanks for calling <name>. This call may be recorded for quality." |
| `extra_instructions` | no | Anything else the agent should know or do, in plain English. |

## Writing good answers

Write the FAQ the way the owner would say it on the phone, in full sentences. The
agent reads these out almost word for word. Prices belong here or on the service,
never anywhere else, because the agent will say "I'm not sure" about anything that
isn't in this file. That is on purpose.
