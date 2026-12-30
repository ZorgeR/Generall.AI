"""ffmpeg and ffprobe on uploads: real media works, a playlist or a script named like media opens nothing."""
import shutil
import subprocess
from pathlib import Path

import pytest

from bot import media

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed")

CONCAT = "ffconcat version 1.0\nfile 'other.ts'\nduration 2\n"
PLAYLIST = "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\nother.ts\n#EXT-X-ENDLIST\n"
MANIFEST = """<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT2S" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">
<Period><AdaptationSet mimeType="video/mp4"><Representation id="1" bandwidth="100000" codecs="avc1.42E01E">
<BaseURL>other.mp4</BaseURL><SegmentBase indexRange="0-100"/></Representation></AdaptationSet></Period></MPD>
"""


def ffmpeg(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)


def make(path: str, seconds: int = 2, *options: str) -> str:
    """A real clip: a test picture and a tone."""
    done = ffmpeg("-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=64x48:rate=5",
                  "-f", "lavfi", "-i", f"sine=duration={seconds}", *options, "-shortest", path)
    assert done.returncode == 0, done.stderr
    return path


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    media.ensure_temp_dirs()


async def test_real_uploads_are_converted_and_pictured():
    video = make("temp_audio/v.mp4", 4)
    await media.convert_audio(video, "temp_audio/v.mp3", "mp4")
    assert media._media_seconds("temp_audio/v.mp3") == pytest.approx(4, abs=0.2)
    assert len(await media.extract_video_screenshots(video)) == 4
    assert len(await media.extract_video_screenshots(make("temp_audio/w.webm", 2, "-c:v", "libvpx"))) == 4
    assert ffmpeg("-i", video, "-vn", "-c:a", "libopus", "temp_audio/n.oga").returncode == 0
    await media.convert_audio("temp_audio/n.oga", "temp_audio/n.mp3", "ogg")
    assert Path("temp_audio/n.mp3").stat().st_size > 1000


async def test_a_video_without_sound_is_an_error():
    assert ffmpeg("-f", "lavfi", "-i", "testsrc=duration=1:size=64x48:rate=5", "temp_audio/v.mp4").returncode == 0
    with pytest.raises(RuntimeError):
        await media.convert_audio("temp_audio/v.mp4", "temp_audio/v.mp3", "mp4")


def opens_the_other_file(path: str) -> bool:
    """Whether ffmpeg left to itself gets sound out of ``path``, which holds none of its own."""
    return ffmpeg("-i", path, "-vn", "temp_audio/plain.mp3").returncode == 0 and Path("temp_audio/plain.mp3").stat().st_size > 1000


@pytest.mark.parametrize("script", [CONCAT, PLAYLIST, MANIFEST])
@pytest.mark.parametrize("name, forced", [("upload.mp4", "mp4"), ("upload.ogg", "ogg")])
async def test_a_list_of_other_files_opens_none_of_them(script, name, forced):
    make("temp_audio/other.ts")
    make("temp_audio/other.mp4")
    path = f"temp_audio/{name}"
    Path(path).write_text(script)
    if script == CONCAT:  # newer ffmpeg versions already refuse a playlist by its file name
        assert opens_the_other_file(path)

    with pytest.raises(RuntimeError):
        await media.convert_audio(path, "temp_audio/out.mp3", forced)
    with pytest.raises(RuntimeError):
        media._media_seconds(path)
    assert await media.extract_video_screenshots(path) == []
    assert not Path("temp_audio/out.mp3").exists() and not list(Path("temp_audio").glob("screenshot_*"))


@pytest.mark.parametrize("script", [CONCAT, PLAYLIST, MANIFEST])
async def test_frames_are_refused_by_the_format_too(script, monkeypatch):
    """The frame grabs do not rely on the duration probe having refused the file first."""
    make("temp_audio/other.ts")
    make("temp_audio/other.mp4")
    Path("temp_audio/upload.mp4").write_text(script)
    monkeypatch.setattr(media, "_media_seconds", lambda path: 2.0)
    assert await media.extract_video_screenshots("temp_audio/upload.mp4") == []
