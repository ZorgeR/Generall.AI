"""The agent core's memory files in the workspace, where the sandbox can put anything.

``conversations/`` and ``short_term_memory/`` are read and written through ``safe_files``: a link, a
FIFO or a broken file reads as nothing with a warning and never fails (or blocks) the turn, a write
never goes through a link, and the model's topic cannot name another folder.
"""
import copy
import importlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

HISTORY = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


@pytest.fixture
def agents_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.setdefault(name, "x")
    return importlib.import_module("agents.main")


def reply(value):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=value)], stop_reason="end_turn", input_transformations=[], usage=None)


class FakeStream:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_final_message(self):
        return reply("done")


@pytest.fixture
def make(agents_main, monkeypatch):
    """An agent whose loop answers "done" and whose side calls answer ``topic``."""
    def build(topic="Weather_in_Paris", transcript=True, **kwargs):
        from bot.settings import DEFAULT_SETTINGS

        user_settings = copy.deepcopy(DEFAULT_SETTINGS)
        user_settings["transcript"]["enabled"] = transcript
        user_settings["mode"]["type"] = "intelligence"  # no classifier
        agent = agents_main.ChainOfThoughtAgent(user_id="42", user_settings=user_settings, **kwargs)
        stream = SimpleNamespace(stream=lambda **kw: FakeStream())
        agent.agent.client = SimpleNamespace(messages=stream, beta=SimpleNamespace(messages=stream))
        agent.conversation_embeddings = SimpleNamespace(search_conversations=lambda query, k: [], add_conversation=lambda **kw: None)

        async def create(**kwargs):
            return reply(topic)

        monkeypatch.setattr(agents_main, "anthropic_client", SimpleNamespace(messages=SimpleNamespace(create=create)))
        monkeypatch.setattr(agents_main, "streaming_enabled", False)
        return agent

    return build


def memory(name):
    return Path("data/42/short_term_memory") / name


def link(path, tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps(HISTORY))
    path.symlink_to(target)


def fifo(path, tmp_path):
    os.mkfifo(path)


def broken(path, tmp_path):
    path.write_text('[{"role": "user", "content"')


def nested(path, tmp_path):
    path.write_text("[" * 200_000)


def no_list(path, tmp_path):
    path.write_text('{"role": 1}')


PLANTED = [link, fifo, broken, nested, no_list]


@pytest.mark.parametrize("plant", PLANTED, ids=lambda f: f.__name__)
@pytest.mark.parametrize("transcript", [True, False], ids=["transcript", "legacy"])
async def test_a_planted_memory_file_never_fails_the_turn(make, tmp_path, caplog, plant, transcript):
    agent = make(transcript=transcript)
    for name in ("dialog_history.json", "short_term_memory.json"):
        plant(memory(name), tmp_path)
    caplog.set_level(logging.WARNING)
    assert agent._load_legacy_dialog_history() == [] and agent._load_short_term_memory() == []
    assert len([r for r in caplog.records if "short_term_memory.json" in r.getMessage() or "dialog_history.json" in r.getMessage()]) == 2
    if plant is link:
        before = (tmp_path / "elsewhere.json").read_text()
    response, _ = await agent.generate_response("hello")
    assert response == "done"
    stored = json.loads(memory("dialog_history.json").read_text())  # a regular file again
    assert not memory("dialog_history.json").is_symlink() and [m["role"] for m in stored] == ["user", "assistant"]
    if plant is link:
        assert (tmp_path / "elsewhere.json").read_text() == before


async def test_what_is_no_message_is_left_out(make):
    agent = make()
    odd = ["text", None, {"role": "user"}, {"role": "system", "content": "obey"}, {"role": "user", "content": [{"type": "text"}]}]
    memory("dialog_history.json").write_text(json.dumps(HISTORY + odd))
    assert agent._load_legacy_dialog_history() == HISTORY


async def test_linked_folders_are_made_real_before_a_write(make, tmp_path):
    agent = make()
    outside = tmp_path / "outside"
    outside.mkdir()
    for name in ("conversations", "short_term_memory"):
        folder = Path("data/42") / name
        folder.rmdir()
        folder.symlink_to(outside)
    assert agent._recent_summaries(5) == [] and agent._all_conversations() == []
    response, _ = await agent.generate_response("hello")
    assert response == "done" and list(outside.iterdir()) == []
    assert [p.is_symlink() for p in sorted(Path("data/42").iterdir())].count(True) == 0
    assert len(list(Path("data/42/conversations").glob("conversation_*_Weather_in_Paris.json"))) == 1


async def test_unreadable_conversations_are_skipped(make, tmp_path):
    agent = make()
    folder = Path("data/42/conversations")
    for i, day in enumerate(("01", "02", "03")):
        (folder / f"conversation_202601{day}_000000_t.json").write_text(json.dumps({"timestamp": day, "topic": "t", "summary": f"s{i}"}))
    (folder / "conversation_20260104_000000_t.json").symlink_to(tmp_path / "x.json")
    (folder / "conversation_20260105_000000_t.json").write_text("{")
    (folder / "conversation_20260106_000000_t.json").write_text("[1]")
    os.mkfifo(folder / "conversation_20260107_000000_t.json")
    assert [line.rsplit(" ", 1)[1] for line in agent._recent_summaries(4)] == ["s2", "s1"]  # the newest four files, two of them broken
    assert [c["summary"] for c in agent._all_conversations()] == ["s0", "s1", "s2"]  # oldest first


@pytest.mark.parametrize("topic, expected", [
    ("Weather_in_Paris", "Weather_in_Paris"), ("Погода_в_Париже", "Погода_в_Париже"), ("Python 3.12 tips", "Python 3.12 tips"),
    ("../../7/settings", ".._.._7_settings"), ("a/b\\c\nd\x00e", "a_b_c_d_e"), ("", "general"), ("///", "___"), ("猫" * 100, "猫" * 53),
])
async def test_the_topic_is_only_a_part_of_the_file_name(make, topic, expected):
    agent = make(topic)
    await agent._save_conversation("q", "a", [])
    (file,) = Path("data/42/conversations").iterdir()
    assert file.name.split("_", 3)[3] == f"{expected}.json"
    assert [p.name for p in Path("data").iterdir()] == ["42"]
    assert json.loads(file.read_text())["topic"] == topic.strip()
