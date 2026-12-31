"""deep_research on Perplexity's Agent API (agents/perplexity.py), against a small server that speaks it."""
import json
import socket
import threading
import time
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import models
from agents import perplexity
from agents.search_tools import SearchTools
from agents.trace import ToolTrace

KEY = "pplx-secret"
RESULTS = [
    {"id": 1, "title": "Bridges of\nLisbon", "url": "https://a.example/1", "snippet": "…"},
    {"id": 2, "title": "Not used", "url": "https://b.example/2", "snippet": "…"},
    {"id": 3, "title": "", "url": "https://c.example/3", "snippet": "…"},
]


def response(status="completed", text="Two bridges [1], one tunnel [1, 3].", results=RESULTS, cost=0.0123, **more):
    """A response object as the API sends it."""
    output = [{"type": "search_results", "queries": ["lisbon bridges"], "results": results}] if results else []
    if text:
        output.append({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": text, "annotations": []}]})
    usage = {"input_tokens": 700, "output_tokens": 90, "total_tokens": 790}
    if cost is not None:
        usage["cost"] = {"currency": "USD", "input_cost": 0.001, "output_cost": 0.002, "total_cost": cost}
    return {"id": "resp_1", "created_at": 1798000000, "model": "perplexity/sonar", "object": "response",
            "status": status, "output": output, "usage": usage} | more


def running(status="in_progress"):
    return {"id": "resp_1", "created_at": 1798000000, "model": "perplexity/sonar", "object": "response", "status": status, "output": []}


CANCELLING = {"response_id": "resp_1", "status": "cancelling"}  # what a cancel request answers


class Api:
    """Answers each request with the next of its ``answers``: a body, or (HTTP status, body[, Retry-After]).
    The last one repeats."""

    def __init__(self):
        self.answers, self.seen = [], []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                api.seen.append((self.command, self.path, self.headers.get("Authorization"), body))
                answer = api.answers.pop(0) if len(api.answers) > 1 else api.answers[0]
                status, payload, *wait = answer if isinstance(answer, tuple) else (200, answer)
                raw = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                if wait:
                    self.send_header("Retry-After", wait[0])
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = answer

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/agent"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def calls(self):
        return [f"{method} {path.removeprefix('/v1/agent')}".strip() for method, path, _, _ in self.seen]


@pytest.fixture
def waits(monkeypatch):
    """The waits of the client, which do not happen; ``random`` adds 0.5."""
    done, closing = [], threading.Event()
    monkeypatch.setattr(perplexity, "time", SimpleNamespace(sleep=done.append, monotonic=time.monotonic))
    monkeypatch.setattr(perplexity, "random", SimpleNamespace(random=lambda: 0.5))
    monkeypatch.setattr(perplexity, "_closing", SimpleNamespace(
        set=closing.set, is_set=closing.is_set, wait=lambda seconds: done.append(seconds) or closing.is_set()))
    return done


@pytest.fixture
def api(monkeypatch, waits):
    server = Api()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(perplexity, "API_URL", server.url)
    yield server
    server.server.shutdown()
    server.server.server_close()


@pytest.fixture
def search(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setenv("PERPLEXITY_API_KEY", KEY)
    tools = SearchTools("100")
    tools.trace = ToolTrace()
    return tools


def research(search, **args):
    return search.execute_tool("deep_research", {"query": "Bridges?", **args})


def cost(search, effort=models.PERPLEXITY_EFFORT):
    return search.trace.usage_by_model.get(f"perplexity/{effort}", {}).get("cost_usd")


# ---- a run ------------------------------------------------------------------------------------------------
def test_a_run_is_started_in_the_background_and_asked_about_until_it_ends(api, search, waits):
    api.answers = [running("queued"), *[running()] * 5, response()]
    result = research(search, effort="medium")
    assert api.calls == ["POST"] + ["GET /resp_1"] * 6 and waits == [2.5, 3.5, 5.0, 7.25, 10.5, 10.5]
    assert api.seen[0][3] == {"effort": "medium", "input": "Bridges?", "background": True}
    assert {authorization for _, _, authorization, _ in api.seen} == {f"Bearer {KEY}"}
    assert result == ("Research by Perplexity (effort: medium)\n\nSources:\n[1] Bridges of Lisbon: https://a.example/1\n"
                      "[3] https://c.example/3\n\nAnswer:\nTwo bridges [1], one tunnel [1, 3].")
    bucket = search.trace.usage_by_model["perplexity/medium"]
    assert (bucket["cost_usd"], bucket["input_tokens"], bucket["output_tokens"], bucket["api_calls"]) == (0.0123, 700, 90, 1)


def test_an_answer_that_is_ready_at_once_is_not_asked_about(api, search):
    api.answers = [response()]
    assert "Two bridges" in research(search) and api.calls == ["POST"]


@pytest.mark.parametrize("args, effort, added", [
    ({}, models.PERPLEXITY_EFFORT, ""),
    ({"mode": "copilot", "focus": "analysis"}, models.PERPLEXITY_EFFORT, ""),
    ({"model": "sonar-reasoning-pro", "mode": "concise"}, "low", "Keep the answer short"),  # as in an old transcript
    ({"effort": "high", "mode": "academic", "focus": "coding"}, "high@2026-11-11.0", "Focus on the code"),
    ({"effort": "xhigh", "mode": 7}, models.PERPLEXITY_EFFORT, ""),
])
def test_what_is_asked(api, search, args, effort, added):
    api.answers = [response()]
    research(search, **args)
    body = api.seen[0][3]
    assert body["effort"] == effort and body["input"].startswith("Bridges?") and added in body["input"]
    assert added or body["input"] == "Bridges?"


def test_the_tool_offers_the_efforts():
    schema = next(t for t in SearchTools.tools_schema.fget(None) if t["name"] == "deep_research")["input_schema"]
    assert schema["properties"]["effort"]["enum"] == ["fast", "low", "medium", "high"] and "model" not in schema["properties"]


# ---- what goes wrong ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("answer, said", [
    ((401, {"error": {"message": f"Invalid API key {KEY}", "type": "invalid_api_key", "code": 401}}), "HTTP 401: Invalid API key …"),
    ((422, {"detail": "effort: unknown value"}), "HTTP 422: effort: unknown value"),
    ((502, "<html>Bad gateway</html>"), "HTTP 502"),
])
def test_a_refused_run_costs_nothing(api, search, answer, said):
    api.answers = [answer]
    assert research(search) == f"Error performing deep research: {said}" and api.calls == ["POST"]
    assert search.trace.usage_by_model == {}


def test_without_a_key_nothing_is_sent(api, search):
    search.perplexity_api_key = " "
    assert research(search) == "Error performing deep research: PERPLEXITY_API_KEY is not set" and api.seen == []


def test_nobody_there(api, search, monkeypatch):
    monkeypatch.setattr(perplexity, "API_URL", "http://127.0.0.1:1/v1/agent")
    assert "could not be reached" in research(search) and search.trace.usage_by_model == {}


@pytest.mark.parametrize("reply", [b"", b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{", None, b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{..."])
def test_a_connection_lost_after_the_start_may_have_cost_something(api, search, monkeypatch, reply):
    """Closed at once, closed in the middle, silent, silent in the middle: the run goes on without us."""
    silent = reply is None or reply.endswith(b"...")
    monkeypatch.setattr(perplexity, "REQUEST_TIMEOUT", (5, 0.2))
    with socket.create_server(("127.0.0.1", 0)) as server:
        monkeypatch.setattr(perplexity, "API_URL", f"http://127.0.0.1:{server.getsockname()[1]}/v1/agent")
        done = threading.Event()

        def serve():
            connection, _ = server.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(reply or b"")
                if silent:
                    done.wait(5)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        result = research(search, effort="high")
        done.set()
        thread.join(5)
    assert "may have started" in result and cost(search, "high") == models.PERPLEXITY_HOLD_USD["high"]


@pytest.mark.parametrize("odd", ["not json", {"status": "queued"}])
def test_a_start_that_answers_oddly_may_have_cost_something(api, search, odd):
    api.answers = [odd]
    assert research(search).startswith("Error performing deep research:") and cost(search) == models.PERPLEXITY_HOLD_USD["medium"]


@pytest.mark.parametrize("ended, said, usd", [
    (running("failed") | {"error": {"message": "No model\nwas free", "code": "overloaded"}}, "No model was free", None),
    (response("failed", text="", cost=0.02), "it ended as failed", 0.02),
    (response("incomplete", text="", cost=0.03), "it ended as incomplete", 0.03),
    (response(text="", cost=0.01), "the answer is empty", 0.01),
    (running("completed"), "the answer is empty", models.PERPLEXITY_HOLD_USD["medium"]),
])
def test_a_run_without_an_answer(api, search, ended, said, usd):
    api.answers = [running(), ended]
    assert research(search) == f"Error performing deep research: {said}" and cost(search) == usd


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_a_cut_answer_says_so(api, search, status):
    api.answers = [response(status, incomplete_details={"reason": "max_output_tokens"})]
    result = research(search)
    assert "Note: the answer is not complete: it was cut off (max_output_tokens)" in result and "Two bridges" in result


def test_too_many_requests_at_once_wait_for_their_turn(api, search, waits):
    busy = (429, {"error": {"message": "Request rate limit exceeded", "type": "request_rate_limit_exceeded", "code": 429}})
    api.answers = [(*busy, "2"), (*busy, "900"), (*busy, "soon"), response()]
    assert "Two bridges" in research(search) and waits == [2.5, 31.0, 3.0]
    api.seen.clear()
    search.trace.usage_by_model.clear()
    api.answers = [busy]
    assert research(search) == "Error performing deep research: HTTP 429: Request rate limit exceeded"
    assert api.calls == ["POST"] * perplexity.BUSY_TRIES and search.trace.usage_by_model == {}


class OnePerSecond(Api):
    """The request limit of a new account, on the clock of the waits."""

    def __init__(self, waits):
        super().__init__()
        self.waits, self.last, self.refused = waits, None, []
        self.answers = self

    def __len__(self):
        return 2

    def pop(self, _):
        method, path = self.seen[-1][:2]
        now = sum(self.waits) + 0.1 * len(self.seen)
        if self.last is not None and now - self.last < 1:
            self.refused.append(path)
            return 429, {"error": {"message": "Request rate limit exceeded"}}, "1"
        self.last = now
        if method == "POST" and path.endswith("/cancel"):
            self.cancelled = True
            return CANCELLING
        return response("cancelled", text="", cost=0.21) if getattr(self, "cancelled", False) else running()


def test_a_cancel_is_repeated_until_it_is_accepted(waits, search, monkeypatch):
    """It follows the last question at once, so an account with one request per second refuses it."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(perplexity, "RUN_TIMEOUT", 0.0)
    server = OnePerSecond(waits)
    monkeypatch.setattr(perplexity, "API_URL", server.url)
    try:
        assert research(search).endswith("so it was cancelled") and cost(search) == 0.21
        assert server.cancelled and "/v1/agent/resp_1/cancel" in server.refused
    finally:
        server.server.shutdown()
        server.server.server_close()


def test_questions_refused_for_too_many_requests_do_not_lose_the_run(api, search):
    api.answers = [running()] + [(429, {}, "1")] * (perplexity.BUSY_TRIES * 3 + 5) + [response()]
    assert "Two bridges" in research(search) and cost(search) == 0.0123


def test_a_restart_of_the_bot_cancels_the_run(api, search):
    """The threads outlive the tasks of the turn; nothing new starts either."""
    from bot import app

    real = perplexity._send

    def send(*args):
        answer = real(*args)
        if len(api.seen) == 3:
            app.sys.modules["agents.perplexity"].shutdown()
        return answer

    api.answers = [running(), running(), running(), CANCELLING, response("cancelled", text="", cost=0.02)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(perplexity, "_send", send)
        assert research(search).endswith("the bot is restarting, so it was cancelled") and cost(search) == 0.02
    assert api.calls == ["POST", "GET /resp_1", "GET /resp_1", "POST /resp_1/cancel", "GET /resp_1"]
    api.seen.clear()
    assert research(search).endswith("the bot is restarting") and api.seen == []


def test_a_restart_while_a_start_waits_for_its_turn_starts_nothing(api, search, monkeypatch):
    monkeypatch.setattr(perplexity._closing, "wait", lambda seconds: perplexity.shutdown() or True)
    api.answers = [(429, {"error": "busy"}, "30"), running()]
    assert research(search).endswith("HTTP 429: busy") and api.calls == ["POST"] and search.trace.usage_by_model == {}


def test_a_restart_while_a_question_waits_for_its_turn_cancels_at_once(api, search, waits, monkeypatch):
    stops = iter([False, True])  # the wait before the question, then the one after its refusal
    monkeypatch.setattr(perplexity._closing, "wait", lambda seconds: next(stops, True))
    api.answers = [running(), (429, {}, "30"), (429, {}, "30"), CANCELLING, response("cancelled", text="", cost=0.02)]
    assert research(search).endswith("the bot is restarting, so it was cancelled") and cost(search) == 0.02
    assert api.calls == ["POST", "GET /resp_1", "POST /resp_1/cancel", "POST /resp_1/cancel", "GET /resp_1"]
    assert waits == [1.0]  # not the 30 seconds it was asked to wait


def test_a_start_that_waits_for_its_turn_does_not_outlive_its_call(api, search, monkeypatch):
    """After Stop the worker thread goes on: a run started then would be paid for by nobody's wish."""
    from bot import spend

    spend.reset()
    try:
        hold = spend.Hold("100", 0.10)
        monkeypatch.setattr(perplexity._closing, "wait", lambda seconds: hold.release())
        api.answers = [(429, {"error": "busy"}, "5"), response()]
        with hold:
            assert research(search).endswith("HTTP 429: busy")
        assert api.calls == ["POST"] and spend.pending("100") == 0
    finally:
        spend.reset()


def test_a_cancel_that_takes_its_time_counts_as_expected(api, search, monkeypatch):
    monkeypatch.setattr(perplexity, "RUN_TIMEOUT", 0.0)
    api.answers = [running(), running(), CANCELLING, running("cancelling")]
    assert research(search).endswith("so it was cancelled") and cost(search) == models.PERPLEXITY_HOLD_USD["medium"]
    assert api.calls.count("POST /resp_1/cancel") == 1  # accepted: not asked for again


def test_stop_ends_a_run_and_its_bill(api, search, monkeypatch):
    from bot import spend

    spend.reset()
    try:
        search.trace.on_cost = spend._billed
        hold, waited = spend.Hold("100", 0.10), []
        monkeypatch.setattr(perplexity._closing, "wait", lambda seconds: waited.append(1) or (len(waited) == 2 and hold.release()))
        api.answers = [running(), running(), CANCELLING, response("cancelled", text="", cost=0.02)]
        with hold:
            assert research(search).endswith("so it was cancelled")
        assert api.calls == ["POST", "GET /resp_1", "POST /resp_1/cancel", "GET /resp_1"]
        assert cost(search) == 0.02 and spend.pending("100") == 0
    finally:
        spend.reset()


def test_a_cancel_whose_answer_was_lost(api, search, monkeypatch):
    monkeypatch.setattr(perplexity, "RUN_TIMEOUT", 0.0)
    api.answers = [running(), running(), (504, {}), response("cancelled", text="", cost=0.02)]
    assert research(search).endswith("so it was cancelled") and cost(search) == 0.02


async def test_the_bot_tells_it_when_it_stops(monkeypatch, waits):
    from bot import app

    monkeypatch.setattr(app.runtime, "background_tasks", [])
    for module, name in ((app.oauth_flow, "shutdown"), (app.background, "shutdown"), (app.runtime.queue, "shutdown"), (app.sandbox_ui, "shutdown_sessions")):
        async def nothing(after=perplexity._closing.is_set):
            assert after()  # the research first: its threads need the time

        monkeypatch.setattr(module, name, nothing)
    await app.on_shutdown(None)
    assert perplexity._closing.is_set()


def test_a_version_that_is_gone_gives_way_to_the_newest_one(api, search):
    gone = (400, {"error": {"message": "unknown effort"}})
    api.answers = [gone, response()]
    assert "Two bridges" in research(search, effort="high")
    assert [body["effort"] for _, _, _, body in api.seen] == ["high@2026-11-11.0", "high"]
    api.seen.clear()
    api.answers = [gone]  # refused for another reason: said once more, then told
    assert research(search, effort="high").endswith("HTTP 400: unknown effort") and len(api.seen) == 2
    api.seen.clear()
    assert research(search, effort="low").endswith("HTTP 400: unknown effort") and len(api.seen) == 1


def test_a_bad_moment_does_not_lose_the_run(api, search):
    api.answers = [running(), (503, {"error": "busy"}), (429, {}), "not json", running(), (500, {}), response()]
    assert "Two bridges" in research(search) and cost(search) == 0.0123


def test_many_bad_moments_that_are_not_in_a_row(api, search):
    api.answers = [running()] + [(503, {}), running()] * perplexity.MAX_FAILED_POLLS + [response()]
    assert "Two bridges" in research(search) and "POST /resp_1/cancel" not in api.calls


def test_a_run_nobody_can_ask_about_is_cancelled(api, search):
    api.answers = [running()] + [(503, {})] * perplexity.MAX_FAILED_POLLS + [CANCELLING, running("cancelling"), response("cancelled", text="", cost=0.4)]
    assert research(search) == "Error performing deep research: Perplexity stopped answering while it ran, so it was cancelled"
    assert api.calls[-3:] == ["POST /resp_1/cancel", "GET /resp_1", "GET /resp_1"] and cost(search) == 0.4


def test_a_run_that_takes_too_long_is_cancelled_and_costs_what_it_did_until_then(api, search, monkeypatch):
    monkeypatch.setattr(perplexity, "RUN_TIMEOUT", 0.0)
    api.answers = [running(), running(), CANCELLING, response("cancelled", text="A part [1].", cost=0.25)]
    result = research(search)
    assert api.calls == ["POST", "GET /resp_1", "POST /resp_1/cancel", "GET /resp_1"] and cost(search) == 0.25
    assert "not complete: it took longer than 0 minutes, so it was cancelled" in result and "A part [1]." in result


def test_a_run_that_cannot_be_cancelled_counts_as_expected(api, search, monkeypatch):
    monkeypatch.setattr(perplexity, "RUN_TIMEOUT", 0.0)
    api.answers = [running(), running() | {"usage": {"cost": {"total_cost": 0.01}}}, (500, {})]  # not its last word
    assert research(search, effort="high").endswith("and it could not be cancelled") and cost(search, "high") == models.PERPLEXITY_HOLD_USD["high"]
    assert api.calls == ["POST", "GET /resp_1"] + ["POST /resp_1/cancel", "GET /resp_1"] * perplexity.CANCEL_TRIES


def test_a_run_that_ends_while_it_is_cancelled_is_an_answer(api, search, monkeypatch):
    monkeypatch.setattr(perplexity, "RUN_TIMEOUT", 0.0)
    api.answers = [running(), running(), (400, {"error": {"message": "already completed"}}), response()]
    result = research(search)
    assert "Two bridges" in result and "Note:" not in result


def test_the_money_stays_set_aside_while_it_runs(api, search):
    """Stop does not end the worker thread: the hold goes once the cost is known (bot.spend.paid_request)."""
    from bot import spend

    spend.reset()
    try:
        search.trace.on_cost = spend._billed
        hold, during = spend.Hold("100", 0.10), []
        real = perplexity.run
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(perplexity, "run", lambda *a: (hold.release(), during.append(spend.pending("100")), real(*a))[-1])
            api.answers = [response(cost=0.04)]
            with hold:
                research(search)
        assert during == [pytest.approx(0.10)] and spend.pending("100") == 0
    finally:
        spend.reset()


def test_the_log_holds_neither_the_question_nor_the_providers_words(api, search, caplog):
    refused = (500, {"error": {"message": "cannot search for Bridges?"}})
    with caplog.at_level("DEBUG"):
        api.answers = [running(), refused, response()]
        research(search)
        api.answers = [refused]
        assert "Bridges" in research(search)  # the agent is told
        api.answers = [running(), refused]
        research(search)
    assert "HTTP 500" in caplog.text and "Could not cancel" in caplog.text and "about a cancelled" in caplog.text
    assert "Bridges" not in caplog.text and KEY not in caplog.text


# ---- sources --------------------------------------------------------------------------------------------------
def test_without_markers_every_page_is_named_once():
    result = response(text="No markers.", results=RESULTS[:2] + [dict(RESULTS[0])])
    result["output"].insert(0, {"type": "fetch_url_results", "contents": [{"title": "Read", "url": "https://d.example/", "snippet": ""}]})
    result["output"][-1]["content"][0]["annotations"] = [{"type": "url_citation", "url": "https://b.example/2"}]
    assert perplexity.sources(result, "No markers.") == [
        "- Not used: https://b.example/2", "- Bridges of Lisbon: https://a.example/1", "- Read: https://d.example/"]


def test_a_number_that_means_two_pages_numbers_nothing():
    result = response(results=RESULTS + [{"id": 1, "title": "Other", "url": "https://z.example/"}])
    assert all(line.startswith("- ") for line in perplexity.sources(result, perplexity.answer(result)))


@pytest.mark.parametrize("text, markers", [
    ("a [2][3]", ["[2]", "[3]"]), ("a [web:3, web:1]", ["[web:1]", "[web:3]"]), ("x[0] and [99] of [2]", ["[2]"]),
    ("a [web:2] b [file:1]", ["[web:2]"]),
])
def test_markers(text, markers):
    assert [line.split(" ")[0] for line in perplexity.sources(response(text=text), text)] == markers


def test_every_search_and_the_pages_it_opened():
    """As in the documentation: one item per search, one numbering for all; an opened page has no number."""
    text = "a [web:3] b [page:1][page:2]"
    result = response(text=text, results=RESULTS[:1])
    opened = [{"title": "Opened", "url": "https://d.example/", "snippet": ""}, {"title": "Opened", "url": "https://d.example/", "snippet": ""}]
    result["output"][1:1] = [{"type": "fetch_url_results", "contents": opened}, {"type": "search_results", "results": RESULTS[2:]}]
    assert perplexity.sources(result, text) == ["[web:3] https://c.example/3", "- Opened: https://d.example/"]
    assert perplexity.sources(result, "only [web:3]") == ["[web:3] https://c.example/3"]


def test_an_answer_without_a_source_list_says_so(api, search):
    """What the newest "high" sends: its searches run in programs, and their pages are not in the response."""
    result = response(text="Two bridges [web:1].", results=())
    result["output"].insert(0, {"type": "program_output", "id": "o", "call_id": "c", "status": "completed", "result": "{}"})
    api.answers = [result]
    assert "Perplexity named no sources" in research(search)


@pytest.mark.parametrize("junk", [{}, {"output": None}, {"output": ["x", {"type": "message"}, {"type": "search_results", "results": [None, {"id": 1}]}], "usage": []}])
def test_an_odd_response_object_is_read_without_failing(junk):
    assert (perplexity.answer(junk), perplexity.sources(junk, "[1]"), perplexity.cost_usd(junk)) == ("", [], None)
