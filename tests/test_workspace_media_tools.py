"""The image and video tools never follow a link, open a FIFO or leave the workspace.

``data/<uid>`` is the sandbox's workspace: any file or folder in it may have been replaced by a link or
a FIFO, also between the tools' check of a path and its use. What the tools hand to a provider or to
ffmpeg, and what they write, must come from and go to the workspace itself.
"""
import asyncio
import base64
import io
import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import httpx
import PIL.Image
import pytest

os.environ.setdefault("GOOGLE_API_KEY", "x")  # video_tools builds its client at import

from agents import animation as anim  # noqa: E402
from agents import image_tools as it  # noqa: E402
from agents import video_tools as vt  # noqa: E402

ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
pytestmark = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX links and FIFOs")

SECRET_COLOR = (1, 2, 3)
VIDEO = b"\x00\x00\x00\x18ftypmp42" + b"0" * 16


def png(size=(64, 48), color=(200, 100, 50)) -> bytes:
    buffer = io.BytesIO()
    PIL.Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def gif(color=(200, 100, 50), count=4) -> bytes:
    frames = [PIL.Image.new("RGB", (64, 48), (color[0], color[1], (color[2] + 40 * i) % 256)) for i in range(count)]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buffer.getvalue()


class Sender:
    def __init__(self):
        self.files, self.texts = [], []

    async def send_document(self, path, caption=None, **kw):
        self.files.append(path)

    send_animation = send_video = send_document

    async def send_text(self, text):
        self.texts.append(text)

    send_markdown = send_text


class Providers:
    """The OpenAI, Gemini and Veo calls: records what was uploaded, answers with canned results."""

    def __init__(self):
        self.uploads: list[bytes] = []
        self.calls = 0
        self.openai_result = png()
        self.during = lambda: None  # runs inside every call

    def _called(self, uploads=()):
        self.calls += 1
        self.uploads += uploads
        self.during()

    def _openai(self):
        return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(self.openai_result).decode())])

    def generate(self, **kw):
        self._called()
        return self._openai()

    def edit(self, **kw):
        image = kw["image"] if isinstance(kw["image"], list) else [kw["image"]]
        self._called([f.read() for f in [*image, *([kw["markup"]] if "markup" in kw else [])]])
        return self._openai()

    def generate_content(self, *, model, contents, config):
        found = []
        for item in contents if isinstance(contents, list) else []:
            if isinstance(item, PIL.Image.Image):
                buffer = io.BytesIO()
                item.save(buffer, format="PNG")
                found.append(buffer.getvalue())
            elif getattr(item, "inline_data", None):
                found.append(item.inline_data.data)
        self._called(found)
        parts = [SimpleNamespace(inline_data=SimpleNamespace(data=png()), text=None, thought=False) for _ in range(2)]
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason="STOP")],
                               usage_metadata=None, prompt_feedback=None)

    def generate_videos(self, *, model, prompt, config, image=None, video=None):
        inputs = [image, getattr(config, "last_frame", None)] + [r.image for r in getattr(config, "reference_images", None) or []]
        self._called([i.image_bytes for i in inputs if i is not None] + ([video.video_bytes] if video is not None else []))
        done = SimpleNamespace(video=vt.types.Video(video_bytes=VIDEO, mime_type="video/mp4"))
        return SimpleNamespace(done=True, result=SimpleNamespace(generated_videos=[done]))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """User 7's workspace, user 8's files, a folder outside, and the fake providers."""
    monkeypatch.chdir(tmp_path)
    for name in ("data/7/images", "data/7/videos", "data/8/images", "outside", "tmp"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "data/7/images/cat.png").write_bytes(png())
    (tmp_path / "data/7/images/loop.gif").write_bytes(gif())
    (tmp_path / "data/8/images/secret.png").write_bytes(png(color=SECRET_COLOR))
    (tmp_path / "data/8/images/secret.gif").write_bytes(gif(color=SECRET_COLOR))
    (tmp_path / "data/8/images/secret.mp4").write_bytes(b"secret video")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    providers = Providers()
    monkeypatch.setattr(it, "openai_client", lambda: SimpleNamespace(images=providers))
    monkeypatch.setattr(it, "genai_client", lambda: SimpleNamespace(models=providers))
    monkeypatch.setattr(it, "_UNSUPPORTED", {})
    monkeypatch.setattr(vt, "genai_client", SimpleNamespace(models=providers))
    monkeypatch.setattr(vt, "ON_AGENT_PLATFORM", True)
    monkeypatch.setattr(vt, "VIDEO_TOOLS_ENABLED", True)
    sender = Sender()
    return SimpleNamespace(root=tmp_path, images=tmp_path / "data/7/images", videos=tmp_path / "data/7/videos", outside=tmp_path / "outside",
                           providers=providers, sender=sender, image=it.ImageTools("7", sender), video=vt.VideoTools("7", sender))


async def call(world, tool, args):
    tools = world.video if "video" in tool else world.image
    return await asyncio.wait_for(tools.execute_tool(tool, args), 30)  # a FIFO opened by path would block for ever


# Every argument that names a workspace file: (tool, the arguments with that file, its extension).
INPUTS = [
    ("generate_image", lambda p: {"prompt": "x", "images": [p]}, ".png"),
    ("generate_image", lambda p: {"prompt": "x", "images": ["images/cat.png", p]}, ".png"),
    ("generate_image", lambda p: {"prompt": "x", "images": ["images/cat.png"], "markup": p}, ".png"),
    ("generate_image", lambda p: {"prompt": "x", "images": [p], "engine": "story"}, ".png"),
    ("generate_animation", lambda p: {"prompt": "x", "images": [p]}, ".png"),
    ("split_image_layers", lambda p: {"image": p}, ".png"),
    ("cut_out_objects", lambda p: {"image": p, "objects": ["cat"], "regions": [{"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}]}, ".png"),
    ("edit_animation", lambda p: {"path": p, "reverse": True}, ".gif"),
    ("edit_animation", lambda p: {"path": p, "output": "mp4"}, ".gif"),
    pytest.param("edit_animation", lambda p: {"path": p}, ".mp4", marks=ffmpeg),
    ("image_to_video_generator", lambda p: {"prompt": "x", "image_path": p}, ".png"),
    ("video_from_reference_images", lambda p: {"prompt": "x", "reference_image_paths": ["images/cat.png", p]}, ".png"),
    ("video_interpolation_generator", lambda p: {"prompt": "x", "first_frame_path": "images/cat.png", "last_frame_path": p}, ".png"),
    ("video_extension_generator", lambda p: {"prompt": "x", "source_video_path": p}, ".mp4"),
]


@pytest.mark.parametrize("tool, args, suffix", INPUTS)
async def test_a_planted_input_is_refused(world, tool, args, suffix):
    os.symlink(world.root / f"data/8/images/secret{suffix}", world.images / f"link{suffix}")
    os.mkfifo(world.images / f"pipe{suffix}")
    for name in ("link", "pipe"):
        result = await call(world, tool, args(f"images/{name}{suffix}"))
        assert result.startswith("Error"), (name, result)
    assert world.providers.calls == 0 and not world.sender.files


@pytest.mark.parametrize("kind", ["link", "fifo"])
@pytest.mark.parametrize("tool, args, suffix", INPUTS)
async def test_an_input_swapped_after_the_check_is_not_opened(world, monkeypatch, tool, args, suffix, kind):
    """The path was fine when it was resolved; by the time it is read it is a link to another user's file, or a FIFO."""
    swapped = world.images / f"swapped{suffix}"
    if kind == "link":
        os.symlink(world.root / f"data/8/images/secret{suffix}", swapped)
    else:
        os.mkfifo(swapped)
    real_resolve, real_check = world.image._resolve_input, vt.safe_files.is_file
    monkeypatch.setattr(world.image, "_resolve_input", lambda p, **kw: swapped if "swapped" in p else real_resolve(p, **kw))
    monkeypatch.setattr(world.video, "_resolve_path", lambda p: swapped if "swapped" in p else world.images / "cat.png")
    monkeypatch.setattr(vt.safe_files, "is_file", lambda p, *a: "swapped" in str(p) or real_check(p, *a))

    result = await call(world, tool, args(f"images/swapped{suffix}"))
    assert "rror" in result.split("\n")[0], result
    assert world.providers.calls == 0 and not world.sender.files


OUTPUTS = [
    ("generate_image", {"prompt": "x"}),
    ("generate_image", {"prompt": "x", "engine": "story"}),
    ("generate_story_images", {"prompt": "x"}),
    ("generate_animation", {"prompt": "x"}),
    ("split_image_layers", {"image": "documents/cat.png"}),
    ("cut_out_objects", {"image": "documents/cat.png", "objects": ["a", "b"]}),
    ("edit_animation", {"path": "documents/loop.gif", "speed": 2}),
    pytest.param("edit_animation", {"path": "documents/loop.gif", "output": "mp4"}, marks=ffmpeg),
    ("video_generator", {"prompt": "x"}),
]


@pytest.mark.parametrize("tool, args", OUTPUTS)
async def test_results_are_not_written_through_a_linked_folder(world, tool, args):
    (world.root / "data/7/documents").mkdir()
    for name in ("cat.png", "loop.gif"):
        shutil.copy(world.images / name, world.root / "data/7/documents" / name)
    for folder in (world.images, world.videos):  # after the tools were built, i.e. during the turn
        shutil.rmtree(folder)
        os.symlink(world.outside, folder)
    if tool == "generate_animation":
        world.providers.openai_result = gif()

    result = await call(world, tool, args)
    assert not result.startswith("Error"), result
    assert not list(world.outside.iterdir())
    assert world.sender.files
    for path in world.sender.files:
        assert os.path.realpath(path).startswith(os.path.realpath(world.root / "data/7") + os.sep) and os.path.getsize(path) > 0


async def test_a_link_at_the_result_is_replaced_not_followed(world):
    victim = world.outside / "victim"
    victim.write_bytes(b"untouched")
    animation = anim.read_gif(world.images / "loop.gif")
    for name, write in (("a.gif", lambda p: anim.write_gif(animation, p)), ("a.png", lambda p: anim.frame_sheet(animation, p)),
                        ("b.png", lambda p: it.layer_sheet([world.images / "cat.png"], ["cat"], p, stacked=False))):
        os.symlink(victim, world.images / name)
        write(world.images / name)
        assert not (world.images / name).is_symlink() and PIL.Image.open(world.images / name).size
    assert victim.read_bytes() == b"untouched"


async def test_converted_uploads_and_marks_stay_out_of_the_workspace(world, monkeypatch):
    """The sandbox could swap a temporary file in its own folder between writing and uploading it."""
    monkeypatch.setenv("MAX_IMAGE_RESOLUTION_EDIT", "32")
    before = {p.name for p in world.images.iterdir()}
    seen = []

    def during():
        seen.append(({p.name for p in world.images.iterdir()}, len(list((world.root / "tmp").iterdir()))))

    world.providers.during = during
    region = [{"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.3}]
    result = await call(world, "generate_image", {"prompt": "x", "images": ["images/cat.png"], "regions": region})
    assert result.startswith("Edited"), result
    result = await call(world, "cut_out_objects", {"image": "images/cat.png", "objects": ["cat"], "regions": region})
    assert result.startswith("Cut"), result
    result = await call(world, "edit_animation", {"path": "images/loop.gif", "edit_frame": 1, "edit_prompt": "x"})
    assert result.startswith("Changed"), result

    new = [names - before for names, _ in seen]
    assert not new[0] and not any(name.startswith(("edit_input", "markup", "marked", "frame_input")) for names in new for name in names)
    assert all(count for _, count in seen)  # they exist while the provider is called ...
    assert not list((world.root / "tmp").iterdir())  # ... and are gone afterwards


def multipart_files(body: bytes) -> list[tuple[str, str, str]]:
    """(field, file name, MIME type) of each file part."""
    import email

    message = email.message_from_bytes(body)
    return [(part.get_param("name", header="content-disposition"), part.get_filename(), part.get_content_type())
            for part in message.get_payload() if part.get_filename()]


async def test_uploads_keep_their_file_name_and_type_through_the_real_sdk(world, monkeypatch):
    openai = pytest.importorskip("openai")
    seen = []

    def handler(request):
        seen.append(multipart_files(b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.read()))
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": base64.b64encode(png()).decode()}]})

    client = openai.OpenAI(api_key="x", base_url="https://api.test/v1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(it, "openai_client", lambda: client)
    PIL.Image.new("RGB", (64, 48)).save(world.images / "dog.jpg")
    result = await call(world, "generate_image", {
        "prompt": "x", "images": ["images/cat.png", "images/dog.jpg"], "regions": [{"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.3}],
    })
    assert result.startswith("Composed"), result
    (first, second, markup), = seen
    assert first[1:] == ("cat.png", "image/png") and second[1:] == ("dog.jpg", "image/jpeg")
    assert markup[0] == "markup" and markup[2] == "image/png"


MANIFEST = """<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT1S" minBufferTime="PT1S"
 profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">
<Period><AdaptationSet mimeType="video/mp4" contentType="video"><Representation id="0" bandwidth="1000" width="64" height="48" codecs="avc1.42c00a">
<BaseURL>{path}</BaseURL></Representation></AdaptationSet></Period></MPD>"""


@ffmpeg
def test_ffmpeg_reads_media_not_lists_of_other_files(world):
    """ffmpeg goes by content: a manifest, playlist or script named .mp4 would make it open the files it names."""
    whole, other = anim.gif_to_mp4(world.images / "loop.gif", world.outside / "whole.mp4"), world.outside / "other.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", whole, "-c", "copy", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", other],
                   check=True, timeout=30)  # fragmented, as a manifest wants it
    out = world.images / "out.gif"
    assert len(anim.read_gif(anim.video_to_gif(other, out)).frames) >= 2
    out.unlink()
    listing = world.videos / "clip.mp4"
    for text in (MANIFEST.format(path=other), f"ffconcat version 1.0\nfile '{other}'\n",
                 f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{other}\n#EXT-X-ENDLIST\n"):
        listing.write_text(text)
        with pytest.raises(anim.AnimationError):
            anim.video_to_gif(listing, out)
        assert not out.exists()
    assert not list((world.root / "tmp").iterdir())


# ---- the log ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tool, args", [
    ("generate_image", {"prompt": "my private prompt"}),
    ("generate_image", {"prompt": "my private prompt", "engine": "story"}),
    ("generate_image", {"prompt": "my private prompt", "images": ["images/cat.png"]}),
    ("generate_story_images", {"prompt": "my private prompt"}),
    ("generate_animation", {"prompt": "my private prompt"}),
    ("edit_animation", {"path": "images/loop.gif", "edit_frame": 1, "edit_prompt": "my private prompt"}),
    ("split_image_layers", {"image": "images/cat.png", "elements": ["my private prompt"]}),
    ("cut_out_objects", {"image": "images/cat.png", "objects": ["my private prompt"]}),
    ("video_generator", {"prompt": "my private prompt"}),
    ("image_to_video_generator", {"prompt": "my private prompt", "image_path": "images/cat.png"}),
    ("video_from_reference_images", {"prompt": "my private prompt", "reference_image_paths": ["images/cat.png"]}),
    ("video_interpolation_generator", {"prompt": "my private prompt", "first_frame_path": "images/cat.png", "last_frame_path": "images/cat.png"}),
])
async def test_prompts_and_provider_messages_stay_out_of_the_log(world, monkeypatch, caplog, capfd, tool, args):
    monkeypatch.delenv("LOG_CONTENT", raising=False)
    caplog.set_level("DEBUG")

    def refuse():
        raise RuntimeError("size, quality and safety: 'my private prompt' was refused")

    world.providers.during = refuse
    result = await call(world, tool, args)
    assert "'my private prompt' was refused" in result  # the agent is told in full
    logged = caplog.text + "".join(capfd.readouterr())
    assert "RuntimeError" in logged and "private" not in logged and "cat.png" not in logged

    monkeypatch.setenv("LOG_CONTENT", "true")
    await call(world, tool, args)
    assert "'my private prompt' was refused" in caplog.text
