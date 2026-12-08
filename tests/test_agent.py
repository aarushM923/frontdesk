"""Agent loop tests with a scripted fake OpenAI client."""

import asyncio

from frontdesk.business import Business
from frontdesk.db.repo import Repo
from frontdesk.llm.agent import Agent, SentenceChunker, Usage
from frontdesk.llm.tools import ToolContext
from frontdesk.state.session_store import CallState
from tests.conftest import NOW
from tests.fakes import FakeOpenAI, text_chunks, tool_chunks, usage_chunk

BOOKING = {"customer_name": "Sam Lee", "service": "cleaning", "date": "2026-12-08", "start": "10:00",
           "notes": None, "confirmed_by_caller": True}


def ctx_for(repo: Repo, business: Business) -> ToolContext:
    return ToolContext(repo=repo, state=CallState(call_sid="CA1", business_id=business.id, from_number="+12125550100"),
                       business=business, now=lambda: NOW)


def test_chunker_first_clause_then_sentences() -> None:
    c = SentenceChunker()
    out = c.push("Great, thanks so much for calling us, ") + c.push("we can help. When works for you? ") + c.push("Ok")
    assert out == ["Great, thanks so much for calling us,", "we can help.", "When works for you?"]
    assert c.flush() == ["Ok"] and c.flush() == []


def test_chunker_short_first_clause_waits() -> None:
    c = SentenceChunker()
    assert c.push("Hi, ") == []  # too short to send alone
    assert c.push("how are you? ") == ["Hi, how are you?"]


def test_usage_cost() -> None:
    u = Usage(input_tokens=1_000_000, cached_tokens=500_000, output_tokens=100_000)
    assert abs(u.cost_usd("gpt-4.1-mini") - (0.20 + 0.05 + 0.16)) < 1e-9


async def test_text_reply_streams_pieces(repo: Repo, business: Business) -> None:
    fake = FakeOpenAI([text_chunks("Sure thing. What day works for you? ") + [usage_chunk(120, 15, 100)]])
    agent = Agent(fake, "gpt-4.1-mini", ctx_for(repo, business))
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "I need a cleaning"}]
    pieces = [p async for p in agent.respond(messages)]
    assert pieces == ["Sure thing.", "What day works for you?"]
    assert messages[-1] == {"role": "assistant", "content": "Sure thing. What day works for you?"}
    assert agent.usage.input_tokens == 120 and agent.usage.cached_tokens == 100
    assert agent.first_token_at is not None
    req = fake.requests[0]
    assert req["stream"] and req["model"] == "gpt-4.1-mini" and len(req["tools"]) == 9


async def test_tool_call_books_then_speaks(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    await repo.start_call("CA1", "+12125550100", business.id)
    fake = FakeOpenAI([tool_chunks("book_appointment", BOOKING), text_chunks("You're all set! ")])
    agent = Agent(fake, "gpt-4.1-mini", ctx)
    messages = [{"role": "user", "content": "yes please book it"}]
    pieces = [p async for p in agent.respond(messages)]
    # The model called the tool before saying anything, so a filler plays at once
    # instead of two LLM round trips of silence.
    assert pieces == ["One moment.", "You're all set!"]
    roles = [m["role"] for m in messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["function"]["name"] == "book_appointment"
    assert messages[1]["content"] == "One moment."  # history matches what was heard
    assert '"ok": true' in messages[2]["content"]
    appt = await repo.get_appointment(ctx.state.appointment_id)
    assert appt.service == "Cleaning and checkup" and appt.customer.name == "Sam Lee"
    assert (await repo.get_call("CA1")).outcome == "booked"
    # The second request must include the tool result so the model can respond to it.
    assert fake.requests[1]["messages"][-1]["role"] == "tool"


async def test_lookup_tool_gets_its_own_filler(repo: Repo, business: Business) -> None:
    fake = FakeOpenAI([tool_chunks("check_availability", {"service": "cleaning", "date": "2026-12-08", "time_preference": "any"}),
                       text_chunks("I have ten or ten fifteen. ")])
    pieces = [p async for p in Agent(fake, "gpt-4.1-mini", ctx_for(repo, business)).respond([{"role": "user", "content": "tuesday?"}])]
    assert pieces == ["Let me check.", "I have ten or ten fifteen."]


async def test_barge_in_records_partial_reply(repo: Repo, business: Business) -> None:
    fake = FakeOpenAI([text_chunks("First sentence here. Second sentence that never plays. ")])
    agent = Agent(fake, "gpt-4.1-mini", ctx_for(repo, business))
    messages: list = [{"role": "user", "content": "hi"}]
    gen = agent.respond(messages)
    assert await gen.__anext__() == "First sentence here."
    await gen.aclose()  # what cancellation does to the generator
    assert messages[-1]["content"] == "First sentence here. [interrupted by caller]"


async def test_cancel_during_tool_still_finishes_write(repo: Repo, business: Business) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    ctx = ctx_for(repo, business)

    async def slow_hook(appointment_id: int, kind: str) -> None:
        started.set()
        await release.wait()

    ctx.on_booking = slow_hook
    fake = FakeOpenAI([tool_chunks("book_appointment", BOOKING), text_chunks("Done. ")])
    agent = Agent(fake, "gpt-4.1-mini", ctx)
    messages: list = [{"role": "user", "content": "yes"}]

    async def consume() -> None:
        async for _ in agent.respond(messages):
            pass

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]  # history stays consistent
    assert ctx.state.appointment_id is not None


async def test_runaway_tool_loop_falls_back_to_a_message(repo: Repo, business: Business) -> None:
    scripts = [tool_chunks("no_such_tool", {}, f"c{i}") for i in range(5)]
    agent = Agent(FakeOpenAI(scripts), "gpt-4.1-mini", ctx_for(repo, business))
    pieces = [p async for p in agent.respond([{"role": "user", "content": "hi"}])]
    assert "take a message" in pieces[-1]


async def test_no_filler_when_model_already_spoke(repo: Repo, business: Business) -> None:
    fake = FakeOpenAI([text_chunks("Booking that now. ") + tool_chunks("book_appointment", BOOKING), text_chunks("Done! ")])
    agent = Agent(fake, "gpt-4.1-mini", ctx_for(repo, business))
    pieces = [p async for p in agent.respond([{"role": "user", "content": "yes"}])]
    assert pieces == ["Booking that now.", "Done!"]


async def test_ending_action_speaks_closing_line_in_callers_language(repo: Repo, business: Business) -> None:
    ctx = ctx_for(repo, business)
    ctx.state.language = "es"
    fake = FakeOpenAI([tool_chunks("end_call", {"reason": "done"}), text_chunks("never used ")])
    agent = Agent(fake, "gpt-4.1-mini", ctx)
    pieces = [p async for p in agent.respond([{"role": "user", "content": "eso es todo"}])]
    assert pieces == ["Gracias por llamar a Demo Dental. ¡Adiós!"]
    assert len(fake.requests) == 1 and ctx.pending_action == "end_call"  # no second LLM round
