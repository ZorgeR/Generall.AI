"""The money side of a turn in the agent core (app/bot/spend.py gives it a ``TurnSpend``).

The loop asks before every further model call whether the money is used up and then answers from what
it has; an expensive tool is only started when its expected cost is left, set aside until the call has
really ended; a subagent spends from the same purse; and the paid calls around the loop (classifier,
quick answer, topic, summary, judge, web searches) are part of the turn's usage.
"""
import asyncio
import contextlib
import copy
import importlib
import threading
import json
import os
from dataclasses import replace
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

import models
from agents.trace import ToolTrace

USER = "1001"
WHY = "the user's budget of $25.00 for 30 days is used up"
VIDEO = "video_generator"


@pytest.fixture
def agents_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.setdefault(name, "x")
    module = importlib.import_module("agents.main")
    monkeypatch.setattr(module, "_thinking_binding_refused", False)
    monkeypatch.setattr(module, "streaming_enabled", False)
    return module


@pytest.fixture
def used(agents_main, monkeypatch):
    """The tool calls that counted against the action quota."""
    calls = []
    monkeypatch.setattr(agents_main, "stats_tracker", SimpleNamespace(track_tool_used=lambda uid, name: calls.append(name)))
    return calls


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    """The real spend module on its own database, with a budget of $5 per user."""
    monkeypatch.chdir(tmp_path)
    import stats as stats_module

    from bot import spend
    from bot.auth import auth
    from bot.config import config

    importlib.reload(stats_module)
    monkeypatch.setattr(auth, "admin_id", "1")
    monkeypatch.setattr(spend, "config", replace(config, user_budget_usd=5.0, daily_budget_usd=0.0))
    spend.reset()
    yield stats_module.stats_tracker
    spend.reset()


# ---- fakes -----------------------------------------------------------------------------------------
class FakeSpend:
    """``exhausted`` answers from a list (the last one stays); ``hold`` records and never refuses."""

    def __init__(self, *answers):
        self.answers = list(answers) or [None]
        self.asked = 0
        self.held, self.released = [], []

    async def exhausted(self):
        self.asked += 1
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    @contextlib.contextmanager
    def _holding(self, name):
        try:
            yield
        finally:
            self.released.append(name)

    def hold(self, name, args):
        self.held.append(name)
        return self._holding(name)


class Tools:
    def __init__(self, *names, delay=0.0):
        self.tools_schema = [{"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}} for n in names]
        self.delay, self.ran, self.during = delay, [], None

    async def execute_tool(self, name, args):
        self.ran.append(name)
        if self.during is not None:
            self.during()
        await asyncio.sleep(self.delay)
        if name == "boom":
            raise RuntimeError("broken")
        return f"{name} ok"


def text(value):
    return SimpleNamespace(type="text", text=value)


def call(tool_id, name, **args):
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=args)


def reply(*blocks, stop="end_turn"):
    return SimpleNamespace(
        content=list(blocks), stop_reason=stop, input_transformations=[],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )


def tool_reply(*calls):
    return reply(text("on it"), *calls, stop="tool_use")


class FakeStream:
    def __init__(self, outcome):
        self.outcome = outcome

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_final_message(self):
        return self.outcome


class FakeClient:
    def __init__(self, script, created=()):
        self.script, self.answers, self.requests = list(script), list(created), []
        self.messages = SimpleNamespace(stream=self._stream, create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        return FakeStream(self.script.pop(0))

    async def _create(self, **kwargs):
        return self.answers.pop(0)


def settings(**changes):
    from bot.settings import DEFAULT_SETTINGS

    s = copy.deepcopy(DEFAULT_SETTINGS)
    for category, values in changes.items():
        s[category].update(values)
    return s


def make_agent(module, script, spend=None, tools=None, created=()):
    agent = module.AgentAnthropic(user_id=USER)
    agent.client = FakeClient(script, created)
    agent.user_interactions = tools or Tools("look")
    agent.spend = spend
    return agent


async def run_loop(agent, user_settings=None, trace=None):
    return await agent.generate_response(
        messages=[{"role": "user", "content": "do it"}], system_role="sys", question="do it",
        user_settings=user_settings or settings(), trace=trace,
    )


def notice(request):
    return request["messages"][-1]["content"][0]["text"]


# ---- the loop ----------------------------------------------------------------------------------------
async def test_the_turn_ends_with_an_answer_once_the_money_is_used_up(agents_main, used):
    spend = FakeSpend(None, WHY)
    agent = make_agent(agents_main, [tool_reply(call("t1", "look")), tool_reply(call("t2", "look")), reply(text("so far: 42"))], spend)
    answer, messages = await run_loop(agent)
    assert answer == "so far: 42" and agent.budget_reached and not agent.limit_reached
    assert spend.asked == 2 and used == ["look", "look"]  # not before the first call, then before each one
    first, second, last = agent.client.requests
    assert last["tool_choice"] == {"type": "none"} and last["tools"] == second["tools"] == first["tools"] != []
    assert last["messages"][: len(second["messages"])] == second["messages"]  # append-only
    assert WHY in notice(last) and "/usage" in notice(last) and "maximum iteration" not in notice(last)
    results = [b for m in last["messages"] if m["role"] == "user" for b in m["content"] if b["type"] == "tool_result"]
    assert [b["tool_use_id"] for b in results] == ["t1", "t2"]  # the last batch is there to answer from
    assert messages[-1]["content"] == [{"type": "text", "text": "so far: 42"}]


async def test_a_new_turn_starts_without_the_old_flag(agents_main, used):
    agent = make_agent(agents_main, [tool_reply(call("t1", "look")), reply(text("cut")), reply(text("whole"))], FakeSpend(WHY))
    await run_loop(agent)
    assert agent.budget_reached
    assert (await run_loop(agent))[0] == "whole" and not agent.budget_reached and not agent.limit_reached


@pytest.mark.parametrize("why, limit_reached", [(None, True), (WHY, False)])
async def test_out_of_tool_calls_and_maybe_out_of_money(agents_main, used, why, limit_reached):
    """Continue would be refused when the money is gone too, so then that is the reason given."""
    agent = make_agent(agents_main, [tool_reply(call("t1", "look")), reply(text("half"))], FakeSpend(why))
    await run_loop(agent, settings(tools={"max_iteration": 1}))
    assert (agent.limit_reached, agent.budget_reached) == (limit_reached, not limit_reached)
    assert ("maximum iteration" in notice(agent.client.requests[-1])) is limit_reached


async def test_a_finished_answer_is_not_checked_or_rewritten_without_money(agents_main, monkeypatch):
    agent = make_agent(agents_main, [reply(text("the answer"))], FakeSpend(WHY))

    async def never(*args, **kwargs):
        raise AssertionError("a paid check ran")

    agent.judge_response = agent.critique_response = never
    answer, _ = await run_loop(agent, settings(judge={"enabled": True}, critique={"enabled": True}))
    assert answer == "the answer" and len(agent.client.requests) == 1
    assert not agent.budget_reached  # nothing was cut short


async def test_the_money_can_run_out_while_the_judge_asks_for_more(agents_main):
    agent = make_agent(agents_main, [reply(text("draft")), reply(text("last word"))], FakeSpend(None, WHY), created=[reply(text("No"))])
    answer, _ = await run_loop(agent, settings(judge={"enabled": True}))
    assert answer == "last word" and agent.budget_reached
    assert agent.client.requests[-1]["tool_choice"] == {"type": "none"} and WHY in notice(agent.client.requests[-1])


async def test_without_a_spend_nothing_changes(agents_main, used):
    agent = make_agent(agents_main, [tool_reply(call("t1", "look")), reply(text("done"))])
    assert (await run_loop(agent))[0] == "done" and not agent.budget_reached


# ---- expensive tools ---------------------------------------------------------------------------------
async def test_an_expensive_tool_is_refused_with_the_reason(agents_main, used, tracker):
    from bot.spend import TurnSpend

    tracker.track_usage(USER, model="m", api_calls=1, input_tokens=0, output_tokens=0, cost_usd=3.0)
    tools = Tools(VIDEO, "look")
    trace = ToolTrace()
    agent = make_agent(agents_main, [tool_reply(call("t1", VIDEO), call("t2", "look")), reply(text("no money for a video"))],
                       TurnSpend(USER, trace), tools)
    answer, _ = await run_loop(agent, trace=trace)
    assert answer == "no money for a video" and not agent.budget_reached
    assert tools.ran == ["look"] and used == ["look"]  # what never started is no action either
    refused, fine = agent.client.requests[-1]["messages"][-1]["content"]
    assert refused["content"].startswith("Error: not started.") and "$2.00 of the user's 30-day budget" in refused["content"]
    assert fine["content"] == "look ok" and [c.ok for c in trace.calls] == [False, True]


async def test_two_expensive_calls_of_one_message_share_what_is_left(agents_main, used, tracker):
    from bot import spend

    tools = Tools(VIDEO, delay=0.02)
    agent = make_agent(agents_main, [], spend.TurnSpend(USER, ToolTrace()), tools)
    first, second = await agent.run_tool_batch([call("t1", VIDEO), call("t2", VIDEO)])
    assert first["content"] == f"{VIDEO} ok" and second["content"].startswith("Error: not started.") and tools.ran == [VIDEO]
    assert spend.pending(USER) == 0  # nothing stays set aside


async def test_the_money_is_set_aside_while_the_call_runs(agents_main, used, tracker):
    from bot import spend

    tools, seen = Tools(VIDEO, "boom"), []
    tools.during = lambda: seen.append(spend.pending(USER))
    agent = make_agent(agents_main, [], spend.TurnSpend(USER, ToolTrace()), tools)
    await agent.execute_tool(VIDEO, {})
    assert seen == [pytest.approx(models.estimate_tool_cost(VIDEO))] and seen[0] > 1 and spend.pending(USER) == 0


@pytest.mark.parametrize("name", ["look", "boom"])
async def test_the_hold_ends_with_the_call(agents_main, used, name):
    spend = FakeSpend()
    agent = make_agent(agents_main, [], spend, Tools("look", "boom"))
    (result,) = await agent.run_tool_batch([call("t1", name)])
    assert ("is_error" in result) is (name == "boom") and spend.held == spend.released == [name]


async def test_the_hold_ends_when_the_call_is_cancelled(agents_main, used):
    spend = FakeSpend()
    agent = make_agent(agents_main, [], spend, Tools("look", delay=30))
    task = asyncio.create_task(agent.run_tool_batch([call("t1", "look")]))
    await asyncio.sleep(0.02)
    assert spend.held == ["look"] and spend.released == []
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert spend.released == ["look"]


async def test_a_call_in_the_background_keeps_its_money_until_it_ends(agents_main, used, monkeypatch):
    monkeypatch.setattr(agents_main, "TOOL_BACKGROUND_AFTER_SECONDS", 0.05)
    adopted = []

    class Host:
        def can_adopt(self):
            return True

        def adopt(self, task, **kwargs):
            adopted.append(task)
            return "t1"

    spend = FakeSpend()
    agent = make_agent(agents_main, [], spend, Tools("look", delay=0.2))
    agent.background = Host()
    (result,) = await agent.run_tool_batch([call("c1", "look")])
    assert "in the background as task t1" in result["content"] and spend.released == []
    assert await adopted[0] == "look ok" and spend.released == ["look"]


# ---- subagents ---------------------------------------------------------------------------------------
async def test_a_subagent_spends_from_the_same_purse_and_stops_too(agents_main, used, monkeypatch):
    from agents.subagent import SubagentTools

    spend = FakeSpend(None, WHY)  # asked before it starts, then before its second model call
    parent = make_agent(agents_main, [], spend)
    client = FakeClient([tool_reply(call("t1", "look")), reply(text("what I found"))])
    children = []
    plain_init = agents_main.AgentAnthropic.__init__

    def init(self, *args, **kwargs):
        plain_init(self, *args, **kwargs)
        self.client = client
        children.append(self)

    monkeypatch.setattr(agents_main.AgentAnthropic, "__init__", init)
    sub = SubagentTools(parent, settings())
    sub.trace = ToolTrace()
    assert await sub.run({"task": "find it"}) == "what I found"
    (child,) = children
    assert child.spend is spend and child.budget_reached and spend.held == spend.released == ["look"]
    assert WHY in notice(client.requests[-1]) and sub.trace.api_calls == 2

    report = await sub.run({"task": "another one"})  # nothing left: it does not even start
    assert report.startswith("Error: the subagent was not started") and WHY in report and len(children) == 1


# ---- everything that is paid counts ----------------------------------------------------------------------
def chain(module, monkeypatch, user_settings, script=(), created=(), spend=None):
    """A whole-turn agent; the side calls of the fast model answer by their prompt."""
    async def create(**kwargs):
        prompt = str(kwargs["messages"])
        return reply(text("simple" if "just say hi" in prompt and "Classify" in prompt else "complex" if "Classify" in prompt else "some words"))

    monkeypatch.setattr(module, "anthropic_client", SimpleNamespace(messages=SimpleNamespace(create=create)))
    agent = module.ChainOfThoughtAgent(user_id=USER, user_settings=user_settings, spend=spend)
    agent.agent.client = FakeClient(script, created)
    agent.conversation_embeddings = SimpleNamespace(search_conversations=lambda query, k: [], add_conversation=lambda **kw: None)
    return agent


@pytest.mark.parametrize("transcript", [True, False], ids=["transcript", "legacy"])
async def test_the_calls_around_the_loop_are_in_the_turns_usage(agents_main, monkeypatch, transcript):
    trace = ToolTrace()
    user_settings = settings(transcript={"enabled": transcript}, judge={"enabled": True})
    agent = chain(agents_main, monkeypatch, user_settings, [reply(text("done"))], created=[reply(text("Yes"))])
    await agent.generate_response("find something", trace=trace)
    calls = {model: usage["api_calls"] for model, usage in trace.usage_by_model.items()}
    # the answer and the judge; the classifier, the topic and the summary
    assert calls == {models.ANTHROPIC_MODEL: 2, models.ANTHROPIC_MODEL_FAST: 3}
    assert trace.input_tokens == 50 and trace.cost_usd > 0
    assert agent.subagents.trace is agent.search_tools.trace is agent.image_tools.trace is trace


async def test_a_quick_answer_is_counted(agents_main, monkeypatch):
    trace = ToolTrace()
    agent = chain(agents_main, monkeypatch, settings())
    await agent.generate_response("just say hi", trace=trace)
    assert {m: u["api_calls"] for m, u in trace.usage_by_model.items()} == {models.ANTHROPIC_MODEL_FAST: 4}


async def test_the_summary_of_a_pruned_transcript_is_counted(agents_main, monkeypatch):
    agent = chain(agents_main, monkeypatch, settings())
    agent.trace = ToolTrace()
    assert await agent._summarize_messages([{"role": "user", "content": "old"}]) == "some words"
    assert agent.trace.usage_by_model[models.ANTHROPIC_MODEL_FAST]["api_calls"] == 1


async def test_the_spend_reaches_the_loop(agents_main, monkeypatch, used):
    spend = FakeSpend(WHY)
    agent = chain(agents_main, monkeypatch, settings(), [tool_reply(call("t1", "get_time_in_timezone", timezone="UTC")), reply(text("cut"))], spend=spend)
    answer, _ = await agent.generate_response("find something", trace=ToolTrace())
    assert answer == "cut" and agent.agent.spend is spend and agent.agent.budget_reached and spend.held == ["get_time_in_timezone"]


# ---- web searches -------------------------------------------------------------------------------------------
@pytest.fixture
def search(agents_main):
    from agents.search_tools import SearchTools

    tools = SearchTools(USER)
    tools.trace = ToolTrace()
    return tools


@pytest.mark.parametrize("depth, credits", [("basic", 1), ("advanced", 2), ("nonsense", 1)])
def test_a_web_search_costs_its_credits(search, depth, credits):
    search.client = SimpleNamespace(search=lambda **kw: {"results": []})
    search.execute_tool("search_web", {"query": "q", "search_depth": depth})
    assert search.trace.usage_by_model["tavily"]["cost_usd"] == pytest.approx(credits * models.TAVILY_USD_PER_CREDIT)


def test_a_failed_search_costs_nothing(search):
    def fail(**kwargs):
        raise RuntimeError("down")

    search.client = SimpleNamespace(search=fail)
    assert search.execute_tool("search_web", {"query": "q"}).startswith("Error") and search.trace.usage_by_model == {}


@pytest.mark.parametrize("usage, cost", [
    ({"prompt_tokens": 7, "completion_tokens": 9, "cost": {"total_cost": 0.0123}}, 0.0123),
    ({"prompt_tokens": 7, "completion_tokens": 9}, models.PERPLEXITY_USD_PER_CALL),
    (None, models.PERPLEXITY_USD_PER_CALL),
])
def test_deep_research_costs_what_the_provider_says(search, monkeypatch, usage, cost):
    body = {"choices": [{"message": {"content": "found"}}]} | ({"usage": usage} if usage is not None else {})
    waits = []
    monkeypatch.setattr("agents.search_tools.requests.post", lambda *a, **kw: waits.append(kw["timeout"]) or SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: body))
    assert "found" in search.execute_tool("deep_research", {"query": "q", "model": "sonar-pro"}) and waits == [(10, 300)]
    bucket = search.trace.usage_by_model["sonar-pro"]
    assert bucket["cost_usd"] == pytest.approx(cost) and bucket["output_tokens"] == (9 if usage else 0)


async def test_searches_of_one_message_are_all_counted(search):
    """They run in worker threads and add to the same trace."""
    search.client = SimpleNamespace(search=lambda **kw: {"results": []})
    await asyncio.gather(*(asyncio.to_thread(search.execute_tool, "search_web", {"query": "q"}) for _ in range(200)))
    assert search.trace.api_calls == search.trace.usage_by_model["tavily"]["api_calls"] == 200


# ---- a call stopped while it streams -----------------------------------------------------------------
def _sse(event, **data):
    return f"event: {event}\ndata: {json.dumps({'type': event, **data})}\n\n".encode()


class HangingAnswer(httpx2.AsyncByteStream):
    """The API's stream up to the middle of an answer; then nothing more comes."""

    def __init__(self, words):
        self.words, self.sent = words, asyncio.Event()

    async def __aiter__(self):
        usage = {"input_tokens": 1000, "output_tokens": 1, "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 200}
        yield _sse("message_start", message={"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
                                             "stop_reason": None, "stop_sequence": None, "usage": usage})
        yield _sse("content_block_start", index=0, content_block={"type": "text", "text": ""})
        yield _sse("content_block_delta", index=0, delta={"type": "text_delta", "text": self.words})
        self.sent.set()
        await asyncio.sleep(60)


@pytest.mark.parametrize("watched", [True, False], ids=["with drafts", "without"])
async def test_a_call_stopped_while_it_streams_is_paid_for(agents_main, used, watched):
    """Through the real SDK: the usage of a message comes with its end, which a stopped one never reaches."""
    body = HangingAnswer("word " * 700)
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(
        lambda request: httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)))
    agent = agents_main.AgentAnthropic(user_id=USER)
    agent.client = anthropic.AsyncAnthropic(api_key="x", http_client=http)
    agent.trace = ToolTrace()

    async def on_event(event):
        pass

    kwargs = {"model": agent.model, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}
    task = asyncio.create_task(agent._stream_message(kwargs, on_event if watched else None))
    await asyncio.wait_for(body.sent.wait(), 5)
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (counted,) = agent.trace.usage_by_model.values()
    assert (counted["api_calls"], counted["input_tokens"], counted["cache_read_tokens"], counted["cache_write_tokens"]) == (1, 1000, 5000, 200)
    assert 500 < counted["output_tokens"] < 2000 and agent.trace.model_cost(agent.model) > 0


async def test_a_call_stopped_before_anything_came_costs_nothing(agents_main, used):
    agent = make_agent(agents_main, [])
    agent.trace = ToolTrace()

    class Silent(FakeStream):
        async def get_final_message(self):
            await asyncio.sleep(60)

    task = asyncio.create_task(agent._consume_stream(Silent(None)))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert agent.trace.usage_by_model == {}


async def test_a_critique_that_was_stopped_is_paid_for(agents_main, monkeypatch):
    """Stop ends the wait, not the request: its usage arrives when the answer does."""
    started, answered = threading.Event(), threading.Event()

    def parse(**kw):
        started.set()
        answered.wait(5)
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100), choices=[])

    client = SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))))
    monkeypatch.setattr(agents_main, "openai_client", client)
    trace, late = ToolTrace(), []
    running = asyncio.create_task(agents_main.AgentAnthropic(user_id=USER).critique_response("q", "a", trace=trace))
    await asyncio.to_thread(started.wait, 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert trace.settle(lambda model, counts, cost: late.append((model, counts["input_tokens"]))) == {}
    answered.set()
    for _ in range(200):
        if late:
            break
        await asyncio.sleep(0.01)
    assert late == [(agents_main.OPENAI_MODEL, 1000)]
