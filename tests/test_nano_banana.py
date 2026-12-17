"""Nano Banana 3 (gemini-nano-banana-3): the model upgrade and the layer / cut-out tools.

The request shapes follow the Gemini API image guide (generateContent version, December 2026):
``imageConfig.background`` / ``task`` and ``Part.imageMetadata`` exist on v1beta only, layer 0 of
a decomposition is the opaque background, thought images are drafts and never results.
"""
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import PIL.Image
import PIL.ImageDraw
import pytest

import models
from agents import image_tools
from agents.image_tools import (
    ImageTools,
    alpha_summary,
    cutout_prompt,
    describe_alpha,
    layer_prompt,
    no_image_reason,
    response_parts,
)


def picture(size=(64, 48), color=(200, 180, 160), alpha: str | None = None, fmt="PNG") -> bytes:
    """An image as bytes: opaque, or with alpha 'half' (left half clear) or 'empty' (all clear)."""
    if alpha is None:
        img = PIL.Image.new("RGB", size, color)
    else:
        img = PIL.Image.new("RGBA", size, (*color, 255) if alpha == "half" else (0, 0, 0, 0))
        if alpha == "half":
            img.paste((0, 0, 0, 0), (0, 0, size[0] // 2, size[1]))
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    return buffer.getvalue()


JPEG = picture(fmt="JPEG")
CLEAR_HALF = picture(color=(255, 0, 0), alpha="half")
EMPTY = picture(alpha="empty")


def part(data=None, text=None, thought=False):
    return SimpleNamespace(
        inline_data=SimpleNamespace(data=data, mime_type="image/png") if data else None, text=text, thought=thought
    )


def response(*parts, finish="STOP", usage=None, blocked=None):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)), finish_reason=finish)] if parts or finish else [],
        usage_metadata=usage,
        prompt_feedback=SimpleNamespace(block_reason=blocked) if blocked else None,
    )


class FakeSender:
    def __init__(self):
        self.documents = []
        self.texts = []

    async def send_document(self, path, caption=None, **kw):
        self.documents.append((Path(path).name, caption))

    async def send_markdown(self, text):
        self.texts.append(text)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images = tmp_path / "data" / "7" / "images"
    images.mkdir(parents=True)
    (images / "poster.jpg").write_bytes(picture((300, 400), fmt="JPEG"))
    return tmp_path


@pytest.fixture
def gemini(monkeypatch):
    """A fake Gemini client: records each generate_content call, answers with the queued responses."""
    calls, queue = [], []

    def generate_content(**kw):
        calls.append(kw)
        item = queue.pop(0) if queue else response(part(JPEG))
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(image_tools, "genai_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    return SimpleNamespace(calls=calls, queue=queue)


def tools_for(settings=None):
    sender = FakeSender()
    return ImageTools("7", sender, settings), sender


# ---- the real SDK: what goes over the wire ------------------------------------
async def test_layer_split_request_through_the_real_sdk(workspace, monkeypatch):
    from google import genai
    from google.genai import types

    from agents.trace import ToolTrace

    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        b64 = lambda data: base64.b64encode(data).decode()  # noqa: E731
        parts = [
            {"text": "planning the layers", "thought": True},
            {"inlineData": {"mimeType": "image/png", "data": b64(picture(color=(9, 9, 9), alpha="half"))}, "thought": True},
            {"inlineData": {"mimeType": "image/jpeg", "data": b64(JPEG)}},
            {"inlineData": {"mimeType": "image/png", "data": b64(CLEAR_HALF)}},
            {"inlineData": {"mimeType": "image/png", "data": b64(CLEAR_HALF)}},
        ]
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 1300, "candidatesTokenCount": 3400, "thoughtsTokenCount": 500,
                "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 3360}, {"modality": "TEXT", "tokenCount": 40}],
            },
        })

    real_client = genai.Client

    def client(**kw):
        options = kw["http_options"]
        assert options.api_version == "v1beta"  # google-genai 3.x would default the Gemini API to v1
        kw["http_options"] = types.HttpOptions(api_version="v1beta", client_args={"transport": httpx.MockTransport(handler)})
        return real_client(**kw)

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(image_tools.genai, "Client", client)
    image_tools.genai_client.cache_clear()
    try:
        tools, sender = tools_for()
        tools.trace = ToolTrace()
        result = await tools.execute_tool(
            "split_image_layers", {"image": "images/poster.jpg", "elements": ["the gate", "the cat"], "size": "4K", "thinking": "medium"}
        )
    finally:
        image_tools.genai_client.cache_clear()

    path, body = seen[0]
    assert path == "/v1beta/models/gemini-nano-banana-3:generateContent"
    config = body["generationConfig"]
    assert config["imageConfig"] == {"aspectRatio": "3:4", "imageSize": "4K", "background": "AUTO"}
    assert config["responseModalities"] == ["TEXT", "IMAGE"]
    assert "MEDIUM" in json.dumps(config["thinkingConfig"])
    sent = body["contents"][0]["parts"]
    inline = sent[0]["inlineData"]
    assert inline.get("mimeType", inline.get("mime_type")) == "image/jpeg", inline.keys()
    assert sent[1]["text"].startswith("Decompose this image into 3 separate full-canvas registered layers")

    # the thought image is not a layer: three layers, background first
    assert [name.rsplit("_", 1)[1] for name, _ in sender.documents] == ["0.jpg", "1.png", "2.png"]
    assert sender.documents[0][1] == "Layer 0 · background\ngemini-nano-banana-3 · 4K"
    assert sender.documents[2][1].startswith("Layer 2 · the cat")
    assert "into 3 layers with gemini-nano-banana-3 (4K, 3:4, thinking medium)" in result
    assert "Layer 0 · background (opaque JPEG 64x48)" in result
    assert "Layer 1 · the gate (transparent PNG 64x48, content covers 50% of the canvas at x 50%-100%, y 0%-100%)" in result
    # $1.50 input, $30 image output, $7.50 text + thinking output per 1M tokens
    expected = (1300 * 1.5 + 3360 * 30.0 + (40 + 500) * 7.5) / 1_000_000
    assert abs(tools.trace.model_cost(models.GEMINI_LAYER_MODEL) - expected) < 1e-12
    assert tools.trace.usage_by_model[models.GEMINI_LAYER_MODEL]["output_tokens"] == 3900


def test_the_image_client_is_built_for_v1beta(monkeypatch):
    built = []
    monkeypatch.setattr(image_tools.genai, "Client", lambda **kw: built.append(kw) or "client")
    image_tools.genai_client.cache_clear()
    try:
        assert image_tools.genai_client() == "client"
    finally:
        image_tools.genai_client.cache_clear()
    assert built[0]["http_options"].api_version == "v1beta"


# ---- split_image_layers --------------------------------------------------------
async def test_layers_are_saved_previewed_and_sent_in_z_order(workspace, gemini):
    gemini.queue.append(response(part(JPEG), part(CLEAR_HALF), part(CLEAR_HALF), part(CLEAR_HALF)))
    tools, sender = tools_for()
    result = await tools.execute_tool(
        "split_image_layers", {"image": "images/poster.jpg", "elements": ["the gate", "the cat", "the title"]}
    )
    call = gemini.calls[0]
    assert call["model"] == "gemini-nano-banana-3"
    config = call["config"]
    assert config.image_config.background == "AUTO" and config.image_config.image_size == "2K"
    assert config.image_config.aspect_ratio == "3:4"  # the input is 300x400
    assert config.thinking_config.thinking_level == "HIGH"  # the default for layers
    assert config.http_options.timeout >= 300_000  # the guide: "300 seconds or higher"
    prompt = call["contents"][1]
    assert prompt == layer_prompt(["the gate", "the cat", "the title"], 4)

    assert len(sender.documents) == 4
    files = sorted(p.name for p in (workspace / "data" / "7" / "images").glob("layers_*"))
    assert len(files) == 5 and files[-1].endswith("_sheet.png")
    sheet = next(p for p in (workspace / "data" / "7" / "images").glob("layers_*_sheet.png"))
    with PIL.Image.open(sheet) as img:
        assert img.size[0] == 4 * image_tools.SHEET_TILE  # four layers + "all stacked" → 4 columns, 2 rows
    assert "Look at it with view_image" in result and "all layers stacked" in result
    assert "Stack order: layer 0 at the bottom" in result


async def test_layer_count_without_elements_and_the_limits(workspace, gemini):
    tools, _ = tools_for()
    await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg"})
    assert "into 4 separate" in gemini.calls[-1]["contents"][1]
    await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg", "layers": 12})
    assert "into 6 separate" in gemini.calls[-1]["contents"][1]
    await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg", "layers": 1})
    assert "into 3 separate" in gemini.calls[-1]["contents"][1]
    # one named element: background + that element
    await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg", "elements": ["the woman"], "layers": 5})
    assert "into 2 separate" in gemini.calls[-1]["contents"][1]

    result = await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg", "elements": [f"e{i}" for i in range(6)]})
    assert result.startswith("Error:") and "at most 5 elements" in result
    assert (await tools.execute_tool("split_image_layers", {})).startswith("Error: 'image' is required")
    result = await tools.execute_tool("split_image_layers", {"image": "images/missing.png"})
    assert result.startswith("Error:") and "not an image in your workspace" in result
    assert len(gemini.calls) == 4


async def test_layer_problems_are_reported(workspace, gemini):
    # asked for 3, got 4; layer 1 opaque, layer 2 empty, layer 3 another size
    odd = picture(size=(32, 32), color=(1, 2, 3), alpha="half")
    gemini.queue.append(response(part(JPEG), part(JPEG), part(EMPTY), part(odd)))
    tools, sender = tools_for()
    result = await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg", "elements": ["a", "b"]})
    assert "3 layers were asked for and 4 came back, so the layers are not named." in result
    assert "Layer 1 came back without transparency." in result
    assert "Layer 2 is empty." in result
    assert "Layer 3 is 32x32, not the background's size." in result
    assert [c.split("\n")[0] for _, c in sender.documents] == [
        "Layer 0 · background", "Layer 1 · element 1", "Layer 2 · element 2", "Layer 3 · element 3",
    ]


async def test_no_layers_explains_why(workspace, gemini):
    gemini.queue.append(response(part(text="I can't separate this picture."), finish="STOP"))
    tools, sender = tools_for()
    result = await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg"})
    assert result == "No layers came back from gemini-nano-banana-3: the model answered in text: I can't separate this picture.."
    assert not sender.documents


async def test_api_errors_become_results_with_a_hint(workspace, gemini):
    gemini.queue.append(RuntimeError("404 NOT_FOUND. models/gemini-nano-banana-3 is not found for API version v1beta"))
    tools, _ = tools_for()
    result = await tools.execute_tool("split_image_layers", {"image": "images/poster.jpg"})
    assert result.startswith("Error: could not split the picture with gemini-nano-banana-3")
    assert "GEMINI_LAYER_MODEL" in result
    gemini.queue.append(ValueError("1 validation error for ImageConfig\nbackground\n  Extra inputs are not permitted"))
    result = await tools.execute_tool("cut_out_objects", {"image": "images/poster.jpg", "objects": ["the cat"]})
    assert result.startswith("Error: could not cut out the objects") and "google-genai>=3.8.0" in result


# ---- cut_out_objects -------------------------------------------------------------
async def test_one_object_cut_out(workspace, gemini):
    gemini.queue.append(response(part(CLEAR_HALF)))
    tools, sender = tools_for({"metadata": False})
    result = await tools.execute_tool(
        "cut_out_objects", {"image": "images/poster.jpg", "objects": ["the red espresso machine"], "placement": "original", "size": "1K"}
    )
    call = gemini.calls[0]
    config = call["config"]
    assert config.image_config.background == "TRANSPARENT" and config.image_config.image_size == "1K"
    assert config.image_config.aspect_ratio is None  # the output follows the input's shape
    assert config.thinking_config is None  # one unmarked object: the model's default thinking
    assert len(call["contents"]) == 2
    assert call["contents"][1] == cutout_prompt(["the red espresso machine"], "original", marked=False)
    assert sender.documents == [(sender.documents[0][0], "Cut-out · the red espresso machine")]
    assert sender.documents[0][0].startswith("cutout_") and sender.documents[0][0].endswith("_1.png")
    assert "placement original" in result and "Cut-out 1 · the red espresso machine (transparent PNG" in result


async def test_marked_regions_send_a_second_picture_with_red_outlines(workspace, gemini):
    gemini.queue.append(response(part(CLEAR_HALF), part(CLEAR_HALF)))
    tools, sender = tools_for()
    result = await tools.execute_tool("cut_out_objects", {
        "image": "images/poster.jpg",
        "objects": ["the left bottle", "the right bottle"],
        "regions": [{"x": 0.1, "y": 0.2, "width": 0.2, "height": 0.5}, {"x": 0.6, "y": 0.2, "width": 0.2, "height": 0.5, "shape": "circle"}],
    })
    call = gemini.calls[0]
    clean, marked, prompt = call["contents"]
    assert call["config"].thinking_config.thinking_level == "HIGH"
    assert prompt.startswith("Image 1 is the clean original photo. Image 2 is the same photo with red outlines")
    assert "(1) the left bottle and (2) the right bottle" in prompt
    with PIL.Image.open(io.BytesIO(marked.inline_data.data)) as img:
        assert img.size == (300, 400)
        r, g, b = img.convert("RGB").getpixel((31, 180))  # on the left box's left edge (x = 0.1 * 300, stroke 3)
        assert r > 180 and g < 80 and b < 80
    with PIL.Image.open(io.BytesIO(clean.inline_data.data)) as img:
        assert img.convert("RGB").getpixel((31, 180))[1] > 150  # the clean copy has no outline
    assert [c.split("\n")[0] for _, c in sender.documents] == ["Cut-out 1/2 · the left bottle", "Cut-out 2/2 · the right bottle"]
    assert "marked regions" in result
    # the temporary marked copy is gone
    assert not list((workspace / "data" / "7" / "images").glob("marked_input_*"))
    assert not list((workspace / "data" / "7" / "images").glob("markup_*"))


async def test_cut_out_arguments_are_checked(workspace, gemini):
    tools, _ = tools_for()
    assert (await tools.execute_tool("cut_out_objects", {"image": "images/poster.jpg"})).startswith("Error: 'objects' is required")
    result = await tools.execute_tool("cut_out_objects", {"image": "images/poster.jpg", "objects": [f"o{i}" for i in range(7)]})
    assert "at most 6 objects" in result
    result = await tools.execute_tool("cut_out_objects", {"image": "images/poster.jpg", "objects": ["x"], "regions": [{"x": 1}]})
    assert result.startswith("Error:") and "numeric x, y, width and height" in result
    assert not gemini.calls


async def test_a_cut_out_without_transparency_is_flagged(workspace, gemini):
    gemini.queue.append(response(part(JPEG)))
    tools, _ = tools_for()
    result = await tools.execute_tool("cut_out_objects", {"image": "images/poster.jpg", "objects": ["the cat", "the dog"]})
    assert "2 cut-outs were asked for and 1 came back, so they are not named." in result
    assert "Cut-out 1 came back without transparency." in result


# ---- the story engine on Nano Banana 3 ---------------------------------------------
async def test_story_engine_skips_thought_images_and_explains_an_empty_answer(workspace, gemini):
    gemini.queue.append(response(part(CLEAR_HALF, thought=True), part(text="thinking", thought=True), part(JPEG)))
    gemini.queue.append(response(part(text="That violates the policy."), finish="IMAGE_SAFETY"))
    tools, sender = tools_for()
    result = await tools.execute_tool("generate_image", {"prompt": "a dragon", "engine": "story", "variants": 2})
    assert gemini.calls[0]["model"] == models.GEMINI_IMAGE_MODEL_FLASH == "gemini-nano-banana-3"
    assert len(sender.documents) == 1 and sender.documents[0][0].endswith(".jpg")
    assert "1 call(s) returned no image: the model stopped (IMAGE_SAFETY): That violates the policy.." in result


def test_response_parts_and_reasons():
    assert response_parts(SimpleNamespace(candidates=[])) == []
    assert no_image_reason(response(blocked=SimpleNamespace(value="PROHIBITED_CONTENT"))) == "the request was blocked (PROHIBITED_CONTENT)"
    assert no_image_reason(SimpleNamespace(candidates=[], prompt_feedback=None)) == "the model returned nothing"
    assert no_image_reason(response(part(text="x", thought=True))) == "the model returned no image"


def test_usage_without_details_prices_candidates_as_images():
    from agents.trace import ToolTrace

    tools = ImageTools.__new__(ImageTools)
    tools.trace = ToolTrace()
    usage = SimpleNamespace(
        prompt_token_count=1000, candidates_token_count=2000, thoughts_token_count=0,
        candidates_tokens_details=[SimpleNamespace(modality=SimpleNamespace(value="IMAGE"), token_count=1500),
                                   SimpleNamespace(modality=SimpleNamespace(value="TEXT"), token_count=500)],
    )
    tools._record_gemini_usage("gemini-3-pro-image", SimpleNamespace(usage_metadata=usage))
    assert abs(tools.trace.model_cost("gemini-3-pro-image") - (1000 * 2.0 + 1500 * 120.0 + 500 * 12.0) / 1e6) < 1e-12


# ---- pure helpers ----------------------------------------------------------------------
def test_prompts_follow_the_guide():
    assert layer_prompt(["the torii gate", "the cat"], 3) == (
        "Decompose this image into 3 separate full-canvas registered layers, keeping every element at its EXACT "
        "original pixel coordinates and scale (do not re-center, enlarge, or crop any layer): (1) the clean, fully "
        "inpainted background with all foreground subjects and text removed, (2) the torii gate isolated at the exact "
        "original position and size on a transparent background, and (3) the cat isolated at the exact original "
        "position and size on a transparent background."
    )
    assert "(2) to (5) the main foreground subjects" in layer_prompt([], 5)
    assert cutout_prompt(["the lamp"], "centered", marked=False) == (
        "Segment and extract only the lamp onto a transparent background. Center the isolated object on the canvas "
        "with even transparent margins and preserve all fine details. Remove all other objects, shadows on surfaces, "
        "and the background."
    )
    marked = cutout_prompt(["the bottle"], "original", marked=True)
    assert "one specific object" in marked and "Extract ONLY the bottle, marked by the red outline, from Image 1" in marked
    assert marked.endswith("Do not include the red outlines or any neighbouring objects.")


def test_describe_alpha(tmp_path):
    opaque, half, empty = tmp_path / "o.jpg", tmp_path / "h.png", tmp_path / "e.png"
    opaque.write_bytes(JPEG)
    half.write_bytes(CLEAR_HALF)
    empty.write_bytes(EMPTY)
    assert alpha_summary(describe_alpha(opaque)) == "opaque JPEG 64x48"
    info = describe_alpha(half)
    assert info["transparent"] and info["box"] == (0.5, 0.0, 1.0, 1.0) and abs(info["coverage"] - 0.5) < 1e-9
    assert alpha_summary(describe_alpha(empty)) == "transparent PNG 64x48, EMPTY: nothing visible"
    # trace pixels below alpha 16 count as empty (the guide's threshold)
    faint = PIL.Image.new("RGBA", (10, 10), (255, 255, 255, 5))
    faint.save(tmp_path / "f.png")
    assert describe_alpha(tmp_path / "f.png")["box"] is None


def test_nano_banana_ratios_include_the_tall_and_wide_ones(tmp_path):
    tall = tmp_path / "tall.png"
    PIL.Image.new("RGB", (100, 400)).save(tall)
    assert image_tools._closest_ratio(tall, image_tools.NB3_ASPECT_RATIOS) == "1:4"
    assert image_tools._closest_ratio(tall) == "9:16"  # the shared list (OpenAI engines) has no 1:4


def test_the_patcher_never_names_the_layer_tools():
    source = (Path(__file__).resolve().parents[1] / "app" / "secure_container" / "tool_integrator.py").read_text()
    for name in ("split_image_layers", "cut_out_objects", "_split_image_layers", "_cut_out_objects"):
        assert name not in source
