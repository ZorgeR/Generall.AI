"""Veo videos add their estimated cost (per generated second) to the turn's trace."""
import asyncio
import importlib
import os
import threading
from types import SimpleNamespace

import pytest

import models
from agents.trace import ToolTrace


@pytest.fixture
def video_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.environ.setdefault("GOOGLE_API_KEY", "x")  # the module builds its genai client at import
    module = importlib.import_module("agents.video_tools")
    done = SimpleNamespace(done=True, result=SimpleNamespace(generated_videos=[SimpleNamespace(video="v")]))
    calls = []

    def generate_videos(**kw):
        calls.append(kw)
        return done

    monkeypatch.setattr(module, "genai_client", SimpleNamespace(models=SimpleNamespace(generate_videos=generate_videos)))
    tools = module.VideoTools("7", sender=None)
    tools.trace = ToolTrace()
    return module, tools, calls


async def test_new_video_is_priced_at_the_default_length(video_tools):
    module, tools, calls = video_tools
    video = await tools._generate_and_wait(prompt="a cat", config=module.types.GenerateVideosConfig(resolution="720p"))
    assert video.video == "v" and calls[0]["model"] == models.VEO_MODEL
    assert abs(tools.trace.model_cost(models.VEO_MODEL) - models.VEO_DEFAULT_SECONDS * 0.40) < 1e-9


async def test_extension_and_explicit_duration(video_tools):
    module, tools, _ = video_tools
    await tools._generate_and_wait(video="source", prompt="more", config=module.types.GenerateVideosConfig(number_of_videos=1))
    await tools._generate_and_wait(prompt="short", config=module.types.GenerateVideosConfig(duration_seconds=4))
    bucket = tools.trace.usage_by_model[models.VEO_MODEL]
    assert bucket["api_calls"] == 2
    assert abs(bucket["cost_usd"] - (models.VEO_EXTENSION_SECONDS + 4) * 0.40) < 1e-9


async def test_no_trace_records_nothing(video_tools):
    module, tools, _ = video_tools
    tools.trace = None
    assert (await tools._generate_and_wait(prompt="a cat")).video == "v"


# ---- what is billed although nobody gets a video -------------------------------------------------
def running():
    return SimpleNamespace(done=False, result=None)


def client(start, poll=None):
    return SimpleNamespace(models=SimpleNamespace(generate_videos=start), operations=SimpleNamespace(get=poll))


def cost(tools):
    return tools.trace.model_cost(models.VEO_MODEL)


FULL = models.VEO_DEFAULT_SECONDS * 0.40


async def test_a_video_we_stop_waiting_for_is_still_counted(video_tools, monkeypatch):
    """Google finishes and bills an operation it accepted: past the time limit, after a failed poll, after Stop."""
    module, tools, _ = video_tools
    config = module.types.GenerateVideosConfig()
    monkeypatch.setattr(module, "POLL_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(module, "genai_client", client(lambda **kw: running(), lambda op: op))
    monkeypatch.setattr(module, "MAX_WAIT_SECONDS", -1)
    assert await tools._generate_and_wait(prompt="a cat", config=config) is None
    assert cost(tools) == pytest.approx(FULL)

    monkeypatch.setattr(module, "MAX_WAIT_SECONDS", 300)

    def broken_poll(operation):
        raise ConnectionError("reset")

    monkeypatch.setattr(module, "genai_client", client(lambda **kw: running(), broken_poll))
    with pytest.raises(ConnectionError):
        await tools._generate_and_wait(prompt="a cat", config=config)
    assert cost(tools) == pytest.approx(2 * FULL)

    monkeypatch.setattr(module, "POLL_INTERVAL_SECONDS", 60)
    started = threading.Event()
    monkeypatch.setattr(module, "genai_client", client(lambda **kw: started.set() or running()))
    task = asyncio.create_task(tools._generate_and_wait(prompt="a cat", config=config))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cost(tools) == pytest.approx(3 * FULL)


async def test_a_refused_start_and_a_run_without_a_video_cost_nothing(video_tools, monkeypatch):
    module, tools, _ = video_tools
    config = module.types.GenerateVideosConfig()

    def refuse(**kw):
        raise ValueError("400 content policy")

    monkeypatch.setattr(module, "genai_client", client(refuse))
    with pytest.raises(ValueError):
        await tools._generate_and_wait(prompt="a cat", config=config)
    monkeypatch.setattr(module, "genai_client", client(lambda **kw: SimpleNamespace(done=True, result=None)))
    assert await tools._generate_and_wait(prompt="a cat", config=config) is False
    assert not tools.trace.usage_by_model


async def test_the_cost_is_counted_before_the_video_is_saved(video_tools, monkeypatch):
    """A download or a send that fails afterwards does not make the video free."""
    module, tools, _ = video_tools

    async def fail(*args):
        raise OSError("disk full")

    async def quiet(text):
        pass

    monkeypatch.setattr(module, "VIDEO_TOOLS_ENABLED", True)
    monkeypatch.setattr(tools, "_save_and_send", fail)
    monkeypatch.setattr(tools, "_notify", quiet)
    result = await tools.execute_tool("video_generator", {"prompt": "a cat"})
    assert result.startswith("Error generating video: disk full")
    assert cost(tools) == pytest.approx(FULL)


@pytest.mark.parametrize("accepted", [True, False], ids=["taken", "refused"])
async def test_a_stop_during_the_start_costs_what_google_made_of_it(video_tools, monkeypatch, accepted):
    """The start request goes on in its thread; only its answer says whether there will be a video."""
    module, tools, _ = video_tools
    started, answered, ended = threading.Event(), threading.Event(), threading.Event()

    def start(**kw):
        started.set()
        answered.wait(5)
        ended.set()
        if not accepted:
            raise ValueError("429 quota")
        return running()

    monkeypatch.setattr(module, "genai_client", client(start))
    task = asyncio.create_task(tools._generate_and_wait(prompt="a cat", config=module.types.GenerateVideosConfig()))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not tools.trace.usage_by_model  # not known yet
    answered.set()
    await asyncio.to_thread(ended.wait, 5)
    await asyncio.sleep(0.05)
    assert (tools.trace.usage_by_model and cost(tools)) == (pytest.approx(FULL) if accepted else {})


async def test_the_money_of_a_stopped_start_stays_aside_until_it_is_answered(video_tools, monkeypatch):
    from bot import spend

    module, tools, _ = video_tools
    started, answered = threading.Event(), threading.Event()
    monkeypatch.setattr(module, "genai_client", client(lambda **kw: started.set() or answered.wait(5) and running()))
    spend.reset()
    turn = spend.TurnSpend("7", tools.trace)

    async def call():
        with turn.hold("video_generator", {}):
            await tools._generate_and_wait(prompt="a cat", config=module.types.GenerateVideosConfig())

    task = asyncio.create_task(call())
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert spend.pending("7") == pytest.approx(3.2) and not tools.trace.usage_by_model
    answered.set()
    for _ in range(200):
        if tools.trace.usage_by_model:
            break
        await asyncio.sleep(0.01)
    assert spend.pending("7") == pytest.approx(FULL)  # spent now, and counted once
    turn.close()
    spend.reset()


def test_no_request_to_google_waits_forever(video_tools, monkeypatch):
    """A dead connection would keep its worker thread, and the money set aside for the call, until a restart."""
    module, _, _ = video_tools
    from agents import image_tools

    for name in ("GOOGLE_VERTEX_API_KEY", "GOOGLE_VERTEX_CREDENTIALS", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    clients = [module.build_client()[0]]
    monkeypatch.setenv("GOOGLE_VERTEX_API_KEY", "x")
    clients.append(module.build_client()[0])
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    clients.append(module.build_client()[0])
    image_tools.genai_client.cache_clear()
    clients.append(image_tools.genai_client())
    image_tools.genai_client.cache_clear()
    assert [c._api_client._http_options.timeout for c in clients] == [600_000] * 4
