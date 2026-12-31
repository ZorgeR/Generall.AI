"""OpenAI photo / video-frame descriptions record their token usage and estimated cost."""
import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot import media


class FakeTracker:
    def __init__(self):
        self.rows = []

    def track_usage(self, user_id, **kwargs):
        self.rows.append((user_id, kwargs))


@pytest.fixture
def tracker(monkeypatch):
    fake = FakeTracker()
    monkeypatch.setitem(sys.modules, "stats", SimpleNamespace(stats_tracker=fake))
    return fake


def _client(usage):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="a cat"))],
        usage=usage,
    )
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))


async def test_photo_description_records_usage(tracker, monkeypatch, tmp_path):
    image = tmp_path / "x.jpg"
    image.write_bytes(b"\xff\xd8\xff")
    monkeypatch.setattr(media, "openai_client", lambda: _client(SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=200_000)))

    assert await media.describe_image_openai("what is it?", str(image), user_id="42") == "a cat"

    [(user_id, row)] = tracker.rows
    assert user_id == "42" and row["model"] == media.OPENAI_MODEL and row["api_calls"] == 1
    assert row["input_tokens"] == 1_000_000 and row["output_tokens"] == 200_000
    assert abs(row["cost_usd"] - (2.0 + 2.0)) < 1e-9  # gpt-6.2-sol: $2 in, $10 out per 1M


async def test_video_frames_record_usage(tracker, monkeypatch, tmp_path):
    frame = tmp_path / "f.jpg"
    frame.write_bytes(b"\xff\xd8\xff")
    monkeypatch.setattr(media, "openai_client", lambda: _client(SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000)))

    assert await media.describe_video_screenshots([str(frame)], user_id="7") == "a cat"

    [(user_id, row)] = tracker.rows
    assert user_id == "7" and row["model"] == media.VIDEO_FRAMES_MODEL
    assert abs(row["cost_usd"] - (0.1 + 0.5)) < 1e-9  # gpt-6-luna: $0.1 in, $0.5 out per 1M


async def test_no_user_or_no_usage_records_nothing(tracker, monkeypatch, tmp_path):
    image = tmp_path / "x.jpg"
    image.write_bytes(b"\xff\xd8\xff")
    monkeypatch.setattr(media, "openai_client", lambda: _client(SimpleNamespace(prompt_tokens=10, completion_tokens=5)))
    await media.describe_image_openai("q", str(image))
    monkeypatch.setattr(media, "openai_client", lambda: _client(None))
    await media.describe_image_openai("q", str(image), user_id="42")
    assert tracker.rows == []


# ---- Claude, transcription, ElevenLabs ------------------------------------------------------------
def _claude(monkeypatch, usage):
    calls = []

    async def create(**kw):
        calls.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="a summary")], usage=usage)

    monkeypatch.setattr(media, "anthropic_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    return calls


async def test_claude_descriptions_record_usage(tracker, monkeypatch, tmp_path):
    _claude(monkeypatch, SimpleNamespace(input_tokens=2000, output_tokens=500))
    (tmp_path / "x.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "x.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "x.txt").write_text("hello")
    assert await media.describe_image_anthropic("q", str(tmp_path / "x.jpg"), user_id="42") == "a summary"
    assert await media.describe_document("q", str(tmp_path / "x.pdf"), user_id="42") == "a summary"
    assert await media.describe_document("q", str(tmp_path / "x.txt"), user_id="42") == "a summary"
    cost = media.estimate_cost(media.ANTHROPIC_MODEL, 2000, 500)
    assert cost > 0 and len(tracker.rows) == 3
    for user_id, row in tracker.rows:
        assert user_id == "42" and row["model"] == media.ANTHROPIC_MODEL and row["cost_usd"] == cost
        assert (row["api_calls"], row["input_tokens"], row["output_tokens"]) == (1, 2000, 500)

    await media.describe_document("q", str(tmp_path / "x.txt"))  # nobody to charge
    assert len(tracker.rows) == 3


@pytest.mark.parametrize("name, content", [("x.txt", "word " * 24_000), ("x.json", '"' + "word " * 24_000 + '"')])
async def test_every_part_of_a_long_document_is_recorded(tracker, monkeypatch, tmp_path, name, content):
    calls = _claude(monkeypatch, SimpleNamespace(input_tokens=10, output_tokens=5))
    (tmp_path / name).write_text(content)
    await media.describe_document("q", str(tmp_path / name), user_id="42")
    assert len(calls) == 4 and len(tracker.rows) == 4  # three parts and the answer


async def test_a_long_document_stops_with_the_budget(tracker, monkeypatch, tmp_path):
    """Nothing else asks before the turn has started, and one file can be hundreds of paid calls."""
    calls = _claude(monkeypatch, SimpleNamespace(input_tokens=10, output_tokens=5))

    async def exhausted(user_id):
        return "the user's budget is used up" if len(calls) >= 2 else None

    monkeypatch.setattr(media.spend, "exhausted", exhausted)
    (tmp_path / "x.txt").write_text("word " * 24_000)
    answer = await media.describe_document("q", str(tmp_path / "x.txt"), user_id="42")
    assert len(calls) == 2
    assert answer.startswith("Only 2 of 3 parts of this") and "the user's budget is used up" in answer and answer.count("a summary") == 2


def _speech(create):
    """The OpenAI client, with ``create`` returning the transcribed text."""
    return SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=lambda **kw: SimpleNamespace(text=create(**kw)))))


async def test_a_transcription_costs_its_minutes(tracker, monkeypatch, tmp_path):
    audio = tmp_path / "v.mp3"
    audio.write_bytes(b"m" * 480_000)
    monkeypatch.setattr(media, "whisper_client", lambda: _speech(lambda **kw: "call mom"))
    monkeypatch.setattr(media, "_media_seconds", lambda path: 90.0)
    assert await media.transcribe_audio(str(audio), user_id="42") == "call mom"

    def no_ffprobe(path):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(media, "_media_seconds", no_ffprobe)
    assert await media.transcribe_audio(str(audio), user_id="42") == "call mom"  # 480 kB at 64 kbit/s: 60 s
    assert await media.transcribe_audio(str(audio)) == "call mom"
    assert [(user_id, row["model"]) for user_id, row in tracker.rows] == [("42", media.WHISPER_MODEL)] * 2
    assert [row["cost_usd"] for _, row in tracker.rows] == pytest.approx([1.5 * 0.0045, 1.0 * 0.0045])


async def test_a_spoken_answer_costs_its_characters(tracker, monkeypatch):
    def client(**kw):
        return SimpleNamespace(text_to_speech=SimpleNamespace(convert=lambda **kw: iter([b"mp", b"3"])))

    monkeypatch.setitem(sys.modules, "elevenlabs.client", SimpleNamespace(ElevenLabs=client))
    monkeypatch.setattr(media, "config", SimpleNamespace(elevenlabs_api_key="k"))
    assert await media.synthesize_speech("a" * 500, "voice", user_id="42") == b"mp3"
    assert await media.synthesize_speech("a" * 500, "voice") == b"mp3"
    [(user_id, row)] = tracker.rows
    assert user_id == "42" and row["model"] == media.TTS_MODEL and row["cost_usd"] == pytest.approx(0.5 * media.TTS_USD_PER_1K_CHARS)


async def test_failed_paid_calls_are_not_recorded_and_not_quoted_in_the_log(tracker, monkeypatch, caplog):
    def client(**kw):
        raise RuntimeError("refused: my secret text")

    monkeypatch.setitem(sys.modules, "elevenlabs.client", SimpleNamespace(ElevenLabs=client))
    monkeypatch.setattr(media, "config", SimpleNamespace(elevenlabs_api_key="k"))
    assert await media.synthesize_speech("my secret text", "voice", user_id="42") is None
    assert tracker.rows == [] and "RuntimeError" in caplog.text and "my secret text" not in caplog.text


# ---- stopped while the provider works ---------------------------------------------------------
async def stop_midway(tracker, started, answered, call, cleanup=lambda: None):
    """Stop ends the wait, not the request: the row is there once the provider has answered."""
    running = asyncio.create_task(call)
    await asyncio.to_thread(started.wait, 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    cleanup()
    assert tracker.rows == []
    answered.set()
    for _ in range(200):
        if tracker.rows:
            break
        await asyncio.sleep(0.01)
    [(user_id, row)] = tracker.rows
    return user_id, row["model"], row["cost_usd"]


async def test_a_stopped_transcription_is_paid_for(tracker, monkeypatch, tmp_path):
    """Its file is removed the moment the message is stopped, while the model still works on it."""
    monkeypatch.chdir(tmp_path)
    voice = Path("voice.mp3")
    voice.write_bytes(b"x" * 8_000 * 60)  # no real MP3: a minute by its size
    started, answered = threading.Event(), threading.Event()

    def create(**kw):
        started.set()
        answered.wait(5)
        return "words"

    monkeypatch.setattr(media, "whisper_client", lambda: _speech(create))
    row = await stop_midway(tracker, started, answered, media.transcribe_audio(str(voice), user_id="42"), voice.unlink)
    assert row == ("42", media.WHISPER_MODEL, pytest.approx(0.0045))


@pytest.mark.parametrize("ask, model", [
    (lambda path: media.describe_image_openai("q", path, user_id="42"), "OPENAI_MODEL"),
    (lambda path: media.describe_video_screenshots([path], user_id="42"), "VIDEO_FRAMES_MODEL"),
])
async def test_a_stopped_description_is_paid_for(tracker, monkeypatch, tmp_path, ask, model):
    image = tmp_path / "x.jpg"
    image.write_bytes(b"\xff\xd8\xff")
    started, answered = threading.Event(), threading.Event()
    real = _client(SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0)).chat.completions.create

    def create(**kw):
        started.set()
        answered.wait(5)
        return real(**kw)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(media, "openai_client", lambda: client)
    user_id, used, cost = await stop_midway(tracker, started, answered, ask(str(image)))
    assert (user_id, used) == ("42", getattr(media, model)) and cost > 0
