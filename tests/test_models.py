"""app/models.py: defaults, environment overrides and the request-option helpers."""
import importlib

import pytest

import models

OVERRIDE_VARS = [
    "ANTHROPIC_MODEL", "ANTHROPIC_EFFORT", "ANTHROPIC_EFFORT_LIGHT", "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_MAX_TOKENS_LIGHT", "ANTHROPIC_MODEL_FAST",
    "ANTHROPIC_MAX_TOKENS_FAST_SHORT",
    "OPENAI_MODEL", "VIDEO_FRAMES_MODEL", "OPENAI_REASONING_EFFORT",
    "WHISPER_MODEL", "EMBEDDING_MODEL", "EMBEDDING_DIMENSION",
    "GEMINI_IMAGE_MODEL_FLASH", "GEMINI_IMAGE_MODEL_PRO", "GEMINI_LAYER_MODEL", "GPT_IMAGE_MODEL", "GPT_IMAGE_MODEL_FAST",
    "GPT_ANIMATION_MODEL", "GPT_ANIMATION_MODEL_FAST",
    "VEO_MODEL", "VIDEO_TOOLS", "VEO_GENERATE_AUDIO", "GOOGLE_VERTEX_API_KEY", "GOOGLE_VERTEX_CREDENTIALS",
    "PERPLEXITY_EFFORT", "PERPLEXITY_MODEL", "TTS_MODEL",
]


@pytest.fixture
def clean_models(monkeypatch):
    """`models` reloaded with no overrides in the environment; reloaded again afterwards."""
    for name in OVERRIDE_VARS:
        monkeypatch.delenv(name, raising=False)
    yield importlib.reload(models)
    monkeypatch.undo()          # restore the real environment first ...
    importlib.reload(models)    # ... then put the module back the way other tests expect it


def test_defaults(clean_models):
    m = clean_models
    assert m.ANTHROPIC_MODEL == "claude-sonnet-5-6"
    assert m.ANTHROPIC_EFFORT == "high"
    assert m.ANTHROPIC_EFFORT_LIGHT == "low"
    assert (m.ANTHROPIC_MAX_TOKENS, m.ANTHROPIC_MAX_TOKENS_LIGHT) == (64000, 16000)
    assert m.ANTHROPIC_MODEL_FAST == "claude-haiku-5-5"
    assert m.ANTHROPIC_MAX_TOKENS_FAST_SHORT == 2048
    assert m.request_options_for(m.ANTHROPIC_MODEL_FAST, True) == {}  # fast-model calls stay plain
    assert m.OPENAI_MODEL == "gpt-6.2-sol"
    assert m.VIDEO_FRAMES_MODEL == "gpt-6-luna"
    assert m.OPENAI_REASONING_EFFORT == "high"
    assert m.OPENAI_REASONING_MODELS == {"gpt-6.2-sol", "gpt-6-luna"}
    assert m.WHISPER_MODEL == "gpt-transcribe"  # whisper-1 is shut down on 2027-02-26
    assert m.EMBEDDING_MODEL == "text-embedding-3-small"
    assert m.EMBEDDING_DIMENSION == 1536
    # the -preview ids were shut down on 2026-06-25: Nano Banana 3 and the GA Pro image model replace them
    assert m.GEMINI_IMAGE_MODEL_FLASH == "gemini-nano-banana-3"
    assert m.GEMINI_IMAGE_MODEL_PRO == "gemini-3-pro-image"
    assert m.GEMINI_LAYER_MODEL == "gemini-nano-banana-3"
    assert m.IMAGE_BACKENDS["story"].max_input_images == 14
    assert m.GPT_IMAGE_MODEL == "gpt-image-2.6-sunburst"
    assert m.GPT_IMAGE_MODEL_FAST == "gpt-image-2.6-flare"
    assert m.GPT_ANIMATION_MODEL == "gpt-image-2.6-sunburst"
    assert m.GPT_ANIMATION_MODEL_FAST == "gpt-image-2.6-flare"
    assert m.VEO_MODEL == "veo-3.1-generate-001"  # GA on Google Cloud's Agent Platform
    assert m.VIDEO_BACKEND == "gemini" and m.VIDEO_TOOLS_ENABLED is False  # no Agent Platform credentials: no Veo
    assert m.VEO_GENERATE_AUDIO is True
    assert m.PERPLEXITY_EFFORT == "medium" and m.PERPLEXITY_EFFORTS == ("fast", "low", "medium", "high")
    assert set(m.PERPLEXITY_HOLD_USD) == set(m.PERPLEXITY_EFFORTS) >= set(m.PERPLEXITY_VERSIONS)
    assert m.TTS_MODEL == "eleven_multilingual_v2"


def test_env_override_is_honoured(clean_models, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5")
    monkeypatch.setenv("ANTHROPIC_EFFORT", "xhigh")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.6-nova")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "3072")
    monkeypatch.setenv("VEO_MODEL", "   ")  # blank means "use the default"
    m = importlib.reload(clean_models)

    assert m.ANTHROPIC_MODEL == "claude-opus-5"
    assert m.anthropic_request_options() == {"output_config": {"effort": "xhigh"}}
    assert m.OPENAI_MODEL == "gpt-5.6-nova"
    assert m.openai_reasoning_options("gpt-5.6-nova") == {"reasoning_effort": "low"}
    assert m.openai_reasoning_options("gpt-6.2-sol") == {}  # no longer a configured model
    assert m.EMBEDDING_DIMENSION == 3072
    assert m.VEO_MODEL == "veo-3.1-generate-001"
    assert m.ANTHROPIC_MODEL_FAST == "claude-haiku-5-5"  # untouched


def test_anthropic_request_options(clean_models):
    m = clean_models
    high = {"output_config": {"effort": "high"}}
    assert m.anthropic_request_options() == high
    assert m.anthropic_request_options(thinking=None) == high
    # thinking on: full effort, summarized display for the streaming block / reasoning file
    assert m.anthropic_request_options(thinking=True) == {
        **high, "thinking": {"type": "adaptive", "display": "summarized"},
    }
    # thinking off: still adaptive (never "disabled"), lighter effort, nothing displayed
    assert m.anthropic_request_options(thinking=False) == {
        "output_config": {"effort": "low"}, "thinking": {"type": "adaptive", "display": "omitted"},
    }
    assert m.anthropic_request_options(thinking=False, effort="medium")["output_config"] == {"effort": "medium"}
    # Sonnet 5 rejects the old fixed budget and the effort must not be top-level.
    for opts in (m.anthropic_request_options(True), m.anthropic_request_options(False)):
        assert "budget_tokens" not in opts["thinking"] and opts["thinking"]["type"] == "adaptive"
        assert "effort" not in opts
    # helpers hand out fresh dicts, so a caller mutating one cannot leak into the next call
    m.anthropic_request_options()["output_config"]["effort"] = "low"
    assert m.anthropic_request_options() == high


def test_anthropic_max_tokens_leave_room_for_thinking(clean_models):
    m = clean_models
    assert m.anthropic_max_tokens(True) == 64000
    assert m.anthropic_max_tokens(None) == 64000
    assert m.anthropic_max_tokens(False) == 16000
    assert m.ANTHROPIC_MAX_TOKENS_LIGHT <= 21000  # the SDK's non-streaming ceiling (media calls do not stream)


def test_anthropic_text_skips_thinking_blocks(clean_models):
    from types import SimpleNamespace as NS

    message = NS(content=[NS(type="thinking", thinking="hmm"), NS(type="text", text="Yes"), NS(type="text", text=".")])
    assert clean_models.anthropic_text(message) == "Yes."
    assert clean_models.anthropic_text(NS(content=[])) == ""


def test_openai_reasoning_options(clean_models):
    m = clean_models
    assert m.openai_reasoning_options(m.OPENAI_MODEL) == {"reasoning_effort": "high"}
    assert m.openai_reasoning_options(m.VIDEO_FRAMES_MODEL) == {"reasoning_effort": "high"}
    assert m.openai_reasoning_options(m.WHISPER_MODEL) == {}
    assert m.openai_reasoning_options(m.EMBEDDING_MODEL) == {}
    assert m.openai_reasoning_options(m.GPT_IMAGE_MODEL) == {}


def test_estimate_cost(clean_models):
    m = clean_models
    # 1M input at $2 + 1M cache reads at 5% + 1M cache writes at 125% + 1M output at $10
    for model in ("claude-sonnet-5-6", "claude-sonnet-5-5"):
        assert m.estimate_cost(model, 1_000_000, 1_000_000, 1_000_000, 1_000_000) == pytest.approx(2.0 + 0.1 + 2.5 + 10.0)
    assert m.estimate_cost("claude-opus-5-6", 1_000_000, 1_000_000, 1_000_000) == pytest.approx(4.0 + 20.0 + 0.2)
    assert m.estimate_cost("claude-haiku-5-5", 0, 0, 1_000_000) == pytest.approx(0.01)  # the usual 10%
    assert m.estimate_cost("claude-haiku-4-5", 1000, 0) == 0.001  # kept for older usage rows
    assert m.estimate_cost(m.ANTHROPIC_MODEL_FAST, 1_000_000, 1_000_000) == 0.10 + 0.50
    assert m.estimate_cost("some-unknown-model", 1000, 1000) is None
    # OpenAI rates per 1M tokens: gpt-6.2-sol $2 / $10, gpt-6-luna $0.1 / $0.5
    assert m.estimate_cost(m.OPENAI_MODEL, 1_000_000, 1_000_000) == 2.0 + 10.0
    assert m.estimate_cost(m.VIDEO_FRAMES_MODEL, 1_000_000, 1_000_000) == 0.1 + 0.5


def test_estimate_image_cost(clean_models):
    m = clean_models
    # per 1M tokens: text input $5, image input $8, image output $30 (GPT Image 2.5 and 2.6 alike)
    for model in (m.GPT_IMAGE_MODEL, m.GPT_IMAGE_MODEL_FAST, m.GPT_ANIMATION_MODEL, m.GPT_ANIMATION_MODEL_FAST,
                  "gpt-image-2.5-sunburst", "gpt-image-2.5-flare"):
        assert m.estimate_image_cost(model, 1_000_000, 1_000_000, 1_000_000) == 5.0 + 8.0 + 30.0
    # Nano Banana (model pages, December 2026): one input rate, image output, text + thinking output
    assert m.estimate_image_cost("gemini-nano-banana-3", 1_000_000, 1_000_000, 1_000_000, 1_000_000) == 1.5 + 1.5 + 30.0 + 7.5
    assert m.estimate_image_cost("gemini-3.1-flash-image", 1_000_000, 0, 1_000_000, 1_000_000) == 0.5 + 60.0 + 3.0
    assert m.estimate_image_cost("gemini-3-pro-image", 0, 1_000_000, 1_000_000, 1_000_000) == 2.0 + 120.0 + 12.0
    # a 2K Nano Banana 3 image is 1,680 output tokens: $0.0504
    assert abs(m.estimate_image_cost(m.GEMINI_LAYER_MODEL, 0, 0, 1680) - 0.0504) < 1e-9
    # text output of a model without its own rate is billed at the image output rate (OpenAI reports none)
    assert m.estimate_image_cost(m.GPT_IMAGE_MODEL, 0, 0, 0, 1_000_000) == 30.0
    assert m.estimate_image_cost("gemini-unknown-image", 1000, 0, 1000) is None


def test_estimate_video_cost(clean_models):
    m = clean_models
    assert m.estimate_video_cost(m.VEO_MODEL, m.VEO_DEFAULT_SECONDS) == 8 * 0.40
    assert m.estimate_video_cost("some-unknown-video-model", 8) is None


def test_video_tools_follow_the_agent_platform_credentials(clean_models, monkeypatch):
    """Veo answers only on Google Cloud's Agent Platform since the Gemini API shut it down (2026-10-22)."""
    assert clean_models.VIDEO_TOOLS_ENABLED is False
    monkeypatch.setenv("GOOGLE_VERTEX_API_KEY", "AQ.key")
    m = importlib.reload(clean_models)
    assert m.VIDEO_BACKEND == "agent_platform" and m.VIDEO_TOOLS_ENABLED is True  # VIDEO_TOOLS=auto

    monkeypatch.setenv("VIDEO_TOOLS", "off")
    assert importlib.reload(m).VIDEO_TOOLS_ENABLED is False  # forced off

    monkeypatch.delenv("GOOGLE_VERTEX_API_KEY")
    monkeypatch.setenv("GOOGLE_VERTEX_CREDENTIALS", "{...}")
    monkeypatch.setenv("VIDEO_TOOLS", "auto")
    assert importlib.reload(m).VIDEO_TOOLS_ENABLED is True

    monkeypatch.delenv("GOOGLE_VERTEX_CREDENTIALS")
    monkeypatch.setenv("VIDEO_TOOLS", "on")
    assert importlib.reload(m).VIDEO_TOOLS_ENABLED is True  # forced on, whatever answers


@pytest.mark.parametrize("env, effort", [
    ({"PERPLEXITY_EFFORT": "High"}, "high"),
    ({"PERPLEXITY_MODEL": "sonar-reasoning-pro"}, "low"),  # the old setting of a server that was not changed
    ({"PERPLEXITY_EFFORT": "fast", "PERPLEXITY_MODEL": "sonar-pro"}, "fast"),
    ({"PERPLEXITY_EFFORT": "xhigh"}, "medium"),
    ({"PERPLEXITY_MODEL": "sonar-next"}, "medium"),
])
def test_the_research_effort_reads_the_old_model_setting_too(clean_models, monkeypatch, env, effort):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert importlib.reload(clean_models).PERPLEXITY_EFFORT == effort


def test_every_default_model_has_a_price(monkeypatch):
    """The dollar budgets (bot/spend.py) see an unpriced model as free, so the defaults must all be priced."""
    monkeypatch.setattr(models, "VIDEO_TOOLS_ENABLED", True)
    assert models.unpriced_models() == []
    monkeypatch.setattr(models, "ANTHROPIC_MODEL", "claude-next")
    monkeypatch.setattr(models, "WHISPER_MODEL", "gpt-transcribe-next")
    assert models.unpriced_models() == ["claude-next", "gpt-transcribe-next"]


def test_a_transcription_is_priced_by_the_minute():
    assert models.estimate_transcription_cost("gpt-transcribe", 90) == pytest.approx(0.00675)
    assert models.estimate_transcription_cost("whisper-1", 90) == pytest.approx(0.009)
    assert models.estimate_transcription_cost("gpt-transcribe-next", 90) == 0


@pytest.mark.parametrize("tool, args, usd", [
    ("generate_image", {}, 0.20), ("generate_image", {"variants": "3"}, 0.60), ("generate_image", {"variants": 99}, 0.80),
    ("generate_story_images", {}, 0.40), ("generate_animation", {}, 0.20), ("edit_animation", {"reverse": True}, 0),
    ("split_image_layers", {"elements": list("abcde"), "size": "4K"}, 0.678), ("split_image_layers", {"layers": 4}, 0.20),
    ("cut_out_objects", {"objects": ["a cat"], "size": "1K"}, 0.034), ("deep_research", {}, 0.15),
    ("deep_research", {"effort": "high"}, 0.60), ("deep_research", {"model": "sonar"}, 0.01), ("deep_research", {"effort": ["x"]}, 0.15),
    ("read_file", {"path": "a"}, 0), ("no_such_tool", None, 0),
])
def test_money_set_aside_for_a_call(tool, args, usd):
    assert models.estimate_tool_cost(tool, args) == pytest.approx(usd)


def test_a_video_sets_aside_its_whole_length(monkeypatch):
    monkeypatch.setattr(models, "VEO_MODEL", "veo-3.1-generate-001")
    assert models.estimate_tool_cost("video_generator") == pytest.approx(3.2)
    assert models.estimate_tool_cost("video_extension_generator") == pytest.approx(2.8)
    monkeypatch.setattr(models, "VEO_MODEL", "veo-next")
    assert models.estimate_tool_cost("video_generator") == pytest.approx(3.2)  # unknown: the dearest known one
