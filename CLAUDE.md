# Project rules
- FrontDesk is an AI phone receptionist for small businesses, built from the HungerCue v2 call pipeline. Each client is one YAML file in `businesses/` plus a Twilio number. Keep it that way: client-specific behaviour goes in the YAML, not in code.
- The demo number is +1 (855) 463-4568 (toll-free). The HungerCue number +1 (888) 958-3920 belongs to the other project: never touch its settings from here.
- Never deploy, change a Twilio number's webhooks, buy numbers, or spend money (calls, texts, paid APIs) without asking me first.
- SMS stays disabled (`SMS_ENABLED=0`) until I confirm the number is approved for texting.
- Python 3.11, type hints, pytest tests for every module. Run all tests before saying you're done.
- Use the virtual environment in .venv. Secrets live in .env, never committed. Free downloads and package installs are fine.
- Commit after each major piece works, with clear plain-English messages, and push to GitHub.
- Never add Claude as a co-author or mention Claude, Anthropic or AI in commit messages or pull requests. No emoji or symbols in commit messages.
- I am new to programming tools. Explain each command before running it, and explain non-obvious code in comments. I need to be able to explain every part in an interview.
