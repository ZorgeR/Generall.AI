"""Transcription as OpenAI gets it: the real SDK against a fake server, real MP3s, long recordings in parts."""
import array
import asyncio
import re
import shutil
import subprocess
import threading
from pathlib import Path

import httpx
import openai
import pytest

from bot import media

ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed")
SOUND_FROM = 1190  # seconds: silence before


class Server:
    """Answers /audio/transcriptions like the documented API and keeps what was sent."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        fields, boundary = {}, request.headers["content-type"].split("boundary=")[1].encode()
        for part in request.read().split(b"--" + boundary)[1:-1]:
            head, _, value = part.strip(b"\r\n").partition(b"\r\n\r\n")
            name = re.search(rb'name="([^"]+)"(?:; filename="([^"]+)")?', head)
            fields[name[1].decode()] = (name[2].decode(), value) if name[2] else value.decode()
        self.requests.append(fields)
        answer = self.answers.pop(0)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": "refused: my secret words"}})
        return httpx.Response(200, json={"text": answer, "languages": [{"code": "en"}], "usage": {"type": "duration", "seconds": 90}})

    def sounds(self, index: int, folder: Path) -> array.array:
        """The samples of the file of one request, one per millisecond."""
        path = folder / f"sent_{index}.mp3"
        path.write_bytes(self.requests[index]["file"][1])
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "1000", "-f", "s16le", "-"], capture_output=True, check=True)
        return array.array("h", pcm.stdout)


@pytest.fixture
def serve(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    media.ensure_temp_dirs()
    rows = []
    monkeypatch.setattr(media.spend, "record", lambda user_id, model, cost, **kw: rows.append((user_id, model, cost)))

    def start(*answers) -> Server:
        server = Server(*answers)
        server.rows = rows
        client = openai.OpenAI(api_key="k", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(server)))
        monkeypatch.setattr(media, "whisper_client", lambda: client)
        return server

    return start


def record(seconds: int) -> str:
    """A small recording: silence, and a tone from SOUND_FROM on."""
    path = "temp_audio/voice.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='if(gte(t,{SOUND_FROM}),sin(200*2*PI*t),0)':s=8000:d={seconds}",
                    "-b:a", "8k", path], check=True, timeout=60)
    return path


def left_over() -> list[str]:
    return sorted(p.name for p in Path("temp_audio").iterdir())


async def test_a_voice_message_is_one_json_request(serve, monkeypatch):
    server = serve("  Call mom tonight. ", "")
    monkeypatch.setattr(media, "_media_seconds", lambda path: 90.0)
    Path("temp_audio/voice.mp3").write_bytes(b"mp3")
    assert await media.transcribe_audio("temp_audio/voice.mp3", user_id="42") == "Call mom tonight."
    # no `language` (gpt-transcribe takes `languages` instead) and no other answer format (it documents only this one)
    assert server.requests == [{"model": "gpt-transcribe", "response_format": "json", "file": ("voice.mp3", b"mp3")}]
    assert server.rows == [("42", "gpt-transcribe", pytest.approx(1.5 * 0.0045))]
    assert await media.transcribe_audio("temp_audio/voice.mp3") is None  # nothing was said


@pytest.mark.parametrize("seconds, starts", [
    (0, [0]), (600, [0]), (601, [0, 590]), (1190, [0, 590]), (1191, [0, 590, 1180]), (1260.4, [0, 590, 1180]),
])
def test_where_the_parts_begin(seconds, starts):
    assert media.part_starts(seconds) == starts
    assert starts[-1] + media.PART_SECONDS >= seconds  # nothing at the end is lost


@ffmpeg
async def test_a_long_recording_goes_in_parts(serve, tmp_path):
    """21 minutes are far from 25 MB, and still too long for one request."""
    voice = record(1260)
    server = serve(" ".join(f"w{i}" for i in range(20)), "", "the end")
    assert await media.transcribe_audio(voice, user_id="42") == " ".join(f"w{i}" for i in range(20)) + " the end"

    tail = " ".join(f"w{i}" for i in range(5, 20))
    assert [r.get("prompt") for r in server.requests] == [None, tail, tail]
    assert all(r["model"] == "gpt-transcribe" and r["response_format"] == "json" and r["file"][0].endswith(".mp3") for r in server.requests)
    first, second, third = (server.sounds(i, tmp_path) for i in range(3))
    assert [len(s) / 1000 for s in (first, second, third)] == pytest.approx([600, 600, 80], abs=0.5)
    assert max(map(abs, first)) < 500 and max(map(abs, second)) < 500  # up to second 1190: silence
    assert next(i for i, s in enumerate(third) if abs(s) > 500) / 1000 == pytest.approx(SOUND_FROM - 1180, abs=0.5)
    assert sum(cost for _, _, cost in server.rows) == pytest.approx(1280 / 60 * 0.0045, rel=0.01)
    assert left_over() == ["voice.mp3"]


@ffmpeg
async def test_a_big_file_goes_in_parts_too(serve, monkeypatch):
    voice = record(700)
    monkeypatch.setattr(media, "TRANSCRIBE_MAX_BYTES", 1000)
    server = serve("one", "two")
    assert await media.transcribe_audio(voice) == "one two" and len(server.requests) == 2


@ffmpeg
async def test_twenty_minutes_are_still_one_request(serve):
    server = serve("all of it")
    assert await media.transcribe_audio(record(1199)) == "all of it" and len(server.requests) == 1


@ffmpeg
async def test_a_refused_part_fails_the_recording(serve):
    """Half a transcription would pass for all of it, and None for a video without speech."""
    server = serve("one", 400)
    with pytest.raises(openai.BadRequestError):
        await media.transcribe_audio(record(1260), user_id="42")
    assert len(server.requests) == 2 and len(server.rows) == 1
    assert left_over() == ["voice.mp3"]


@ffmpeg
async def test_the_prompt_stays_short_without_spaces(serve):
    """One "word" of Chinese can be all of a part, and a prompt over the limit refuses the request."""
    server = serve("我们今天讨论计划" * 300, "好", "再见")
    await media.transcribe_audio(record(1260))
    assert server.requests[1]["prompt"] == ("我们今天讨论计划" * 300)[-200:] and server.requests[2]["prompt"] == "好"


def test_the_length_comes_from_the_configured_ffprobe(monkeypatch):
    """Not from the PATH (FFMPEG_DIR): a guessed length would cut a long recording in the wrong places."""
    from pydub import utils

    asked = []
    monkeypatch.setattr(utils, "get_prober_name", lambda: "/opt/ffmpeg/ffprobe")
    monkeypatch.setattr(media, "_ffmpeg", lambda program, *args, timeout: asked.append(program) or "12.5\n")
    assert media._media_seconds("temp_audio/v.mp3") == 12.5 and asked == ["/opt/ffmpeg/ffprobe"]


@ffmpeg
async def test_a_stopped_long_recording_leaves_nothing_behind(serve, monkeypatch):
    voice, sent, go_on = record(1260), threading.Event(), threading.Event()
    server = serve("one", "two", "three")
    answer = media._transcribe

    def slow(*args):
        sent.set()
        go_on.wait(10)
        return answer(*args)

    monkeypatch.setattr(media, "_transcribe", slow)
    running = asyncio.create_task(media.transcribe_audio(voice, user_id="42"))
    await asyncio.to_thread(sent.wait, 30)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    media.remove_files([voice])  # what the message handlers do
    go_on.set()
    for _ in range(300):
        if server.rows and not left_over():
            break
        await asyncio.sleep(0.01)
    assert left_over() == [] and len(server.requests) == 1 and len(server.rows) == 1  # sent already: paid, then no more
