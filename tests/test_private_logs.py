"""The server log never holds a conversation (app/content_log.py).

Whole turns on a fake client, with a recognisable secret in everything a user, the model, a tool or a
side call says: none may reach stdout, stderr or a log record, in transcript and in legacy mode, and
with LOG_CONTENT=true the text is there again for local debugging. And no module prints.
"""
import ast
import copy
import importlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest

import content_log
from agents.trace import ToolTrace

APP = Path(__file__).resolve().parent.parent / "app"

SECRETS = {name: f"zz-{name}-{i}73" for i, name in enumerate((
    "question", "answer", "thinking", "argument", "result", "exception", "critique", "summary", "class", "topic", "hit", "judge", "history",
))}
S = SimpleNamespace(**{name.replace("class", "class_"): value for name, value in SECRETS.items()})
# What LOG_CONTENT brings back (the judge's own words and the topic are never logged).
SHOWN = ("question", "answer", "thinking", "argument", "result", "exception", "critique", "summary", "class")


@pytest.fixture
def agents_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.setdefault(name, "x")
    module = importlib.import_module("agents.main")
    monkeypatch.setattr(module, "_thinking_binding_refused", False)
    monkeypatch.setattr(module, "streaming_enabled", False)
    monkeypatch.setattr(module, "STREAM_RETRY_DELAYS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(module, "stats_tracker", SimpleNamespace(track_tool_used=lambda uid, name: None))
    monkeypatch.delenv("LOG_CONTENT", raising=False)
    return module


# ---- fakes -----------------------------------------------------------------------------------------
def text(value):
    return SimpleNamespace(type="text", text=value)


def thinking(value):
    return SimpleNamespace(type="thinking", thinking=value, signature="sig")


def call(tool_id, name, **args):
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=args)


def reply(*blocks, stop="end_turn"):
    return SimpleNamespace(
        content=list(blocks), stop_reason=stop, input_transformations=[],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )


class FakeStream:
    def __init__(self, outcome):
        self.outcome = outcome

    async def __aenter__(self):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_final_message(self):
        return self.outcome


class FakeClient:
    """The loop's stream, scripted; ``create`` answers the judge."""

    def __init__(self, script, verdicts=()):
        self.script, self.verdicts = list(script), list(verdicts)
        self.messages = SimpleNamespace(stream=self._stream, create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        return FakeStream(self.script.pop(0))

    async def _create(self, **kwargs):
        return reply(text(self.verdicts.pop(0)))


def side_calls(classified):
    """The fast model around the loop: told apart by their prompts."""
    async def create(**kwargs):
        prompt = json.dumps(kwargs["messages"], ensure_ascii=False)
        if "Classify if this user message" in prompt:
            return reply(text(classified))
        if "word topic" in prompt:
            return reply(text(f"{S.topic}/../x"))
        if "Summarize this conversation" in prompt:
            return reply(text(S.summary))
        return reply(text(f"quick {S.answer}"))

    return SimpleNamespace(messages=SimpleNamespace(create=create))


def critic(*args, **kwargs):
    content = json.dumps({"critique_details": S.critique, "need_rewrite_answer": True})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)


class Tools:
    tools_schema = [{"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}} for n in ("look", "broken")]

    async def execute_tool(self, name, args):
        if name == "broken":
            raise RuntimeError(f"could not open {S.exception}")
        return f"found {S.result}"


async def whole_turn(module, monkeypatch, *, transcript=True, classified=None):
    from bot.settings import DEFAULT_SETTINGS

    user_settings = copy.deepcopy(DEFAULT_SETTINGS)
    user_settings["transcript"]["enabled"] = transcript
    for check in ("critique", "judge"):
        user_settings[check].update(enabled=True, max_iteration=1)
    folder = Path("data/42/short_term_memory")
    folder.mkdir(parents=True, exist_ok=True)
    history = [{"role": "user", "content": S.history}, {"role": "assistant", "content": S.history}]
    for name in ("dialog_history.json", "short_term_memory.json"):
        (folder / name).write_text(json.dumps(history))
    (Path("data/42") / "conversations").mkdir(exist_ok=True)
    (Path("data/42/conversations") / f"conversation_20260101_000000_{S.topic}.json").write_text("{ broken")

    agent = module.ChainOfThoughtAgent(user_id="42", user_settings=user_settings)
    agent.agent.register_provider(Tools())
    agent.agent.client = FakeClient([
        reply(thinking(S.thinking), text("let me see"), call("t1", "look", query=S.argument), call("t2", "broken", path=S.argument), stop="tool_use"),
        anthropic.APIConnectionError(message=S.exception, request=httpx.Request("POST", "https://example.com")),  # retried
        reply(text(f"draft {S.answer}")),   # the critique wants it rewritten
        reply(text(f"second {S.answer}")),  # the judge is not content
        reply(text(f"final {S.answer}")),
    ], verdicts=[f"No, {S.judge}"])
    agent.conversation_embeddings = SimpleNamespace(
        search_conversations=lambda query, k: [{"question": S.hit, "answer": S.hit, "timestamp": "2026-01-01"}],
        add_conversation=lambda **kw: None,
    )
    monkeypatch.setattr(module, "anthropic_client", side_calls(classified or f"complex, {S.class_}"))
    monkeypatch.setattr(module.openai_client.beta.chat.completions, "parse", critic)
    response, _ = await agent.generate_response(f"tell me about {S.question}", trace=ToolTrace())
    assert S.answer in response
    return agent, response


def logged(caplog, capfd):
    formatter = logging.Formatter("%(message)s")
    captured = capfd.readouterr()
    return "\n".join([captured.out, captured.err, *(formatter.format(r) for r in caplog.records), *(repr(r.args) for r in caplog.records)])


# ---- whole turns -------------------------------------------------------------------------------------
@pytest.mark.parametrize("transcript", [True, False], ids=["transcript", "legacy"])
async def test_a_turn_leaves_nothing_of_the_conversation_in_the_log(agents_main, monkeypatch, caplog, capfd, transcript):
    caplog.set_level(logging.DEBUG)
    _, response = await whole_turn(agents_main, monkeypatch, transcript=transcript)
    assert response.startswith("final")  # tools, a retry, the critique and the judge all ran
    log = logged(caplog, capfd)
    assert [name for name, secret in SECRETS.items() if secret in log] == []
    # what an operator needs is there: who, which tools, how it went, how big
    for expected in ("Turn of 42 starts", "Tool look for 42 finished", "Tool broken for 42 raised RuntimeError", "APIConnectionError",
                     "stop_reason=tool_use", "tokens in 10", "chars>", "Judge for 42: not complete", "Critique for 42: rewrite=True"):
        assert expected in log, expected


@pytest.mark.parametrize("transcript", [True, False], ids=["transcript", "legacy"])
async def test_log_content_brings_the_text_back(agents_main, monkeypatch, caplog, capfd, transcript):
    monkeypatch.setenv("LOG_CONTENT", "true")
    caplog.set_level(logging.DEBUG)
    await whole_turn(agents_main, monkeypatch, transcript=transcript)
    log = logged(caplog, capfd)
    assert [name for name in SHOWN if SECRETS[name] not in log] == []


async def test_the_quick_answer_is_not_logged_either(agents_main, monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    _, response = await whole_turn(agents_main, monkeypatch, classified="simple")
    assert response.startswith("quick")
    log = logged(caplog, capfd)
    assert [name for name, secret in SECRETS.items() if secret in log] == [] and "Complexity of the message of 42: simple" in log


async def test_a_subagents_task_and_report_are_not_logged(agents_main, monkeypatch, caplog, capfd):
    from agents.subagent import SubagentTools

    async def report(self, **kwargs):
        return S.answer, []

    monkeypatch.setattr(agents_main.AgentAnthropic, "generate_response", report)
    caplog.set_level(logging.DEBUG)
    assert await SubagentTools(agents_main.AgentAnthropic(user_id="42"), {}).run({"task": f"find {S.question}"}) == S.answer
    log = logged(caplog, capfd)
    assert S.question not in log and S.answer not in log and "Subagent start for 42" in log


# ---- the rule ------------------------------------------------------------------------------------------
def modules():
    """Everything the bot process runs; secure_container/scripts talk to it by printing one JSON line."""
    return [p.relative_to(APP).as_posix() for p in sorted(APP.rglob("*.py"))
            if "__pycache__" not in p.parts and not p.relative_to(APP).as_posix().startswith("secure_container/scripts/")]


@pytest.mark.parametrize("module", modules())
def test_no_module_prints(module):
    """print() bypasses the log levels, and it is how whole answers once ended up in the server log."""
    tree = ast.parse((APP / module).read_text(encoding="utf-8"))
    lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"]
    assert lines == [], f"use a logger, and content_log for what people or the model wrote: app/{module}:{lines}"


def test_an_error_is_logged_by_its_class(monkeypatch):
    monkeypatch.delenv("LOG_CONTENT", raising=False)
    assert content_log.error(ValueError(S.question)) == "ValueError"
    monkeypatch.setenv("LOG_CONTENT", "1")
    assert S.question in content_log.error(ValueError(S.question))
