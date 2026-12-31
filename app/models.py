"""Single source of truth for every model / provider setting.

Every consumer (``bot/*`` and ``agents/*``) imports its model name from here
instead of defining its own constant. Each value is read from the environment
once, at import time, so it can be overridden through ``.env`` (``load_dotenv()``
runs in ``main_bot.py`` before anything else is imported); the default is the
model the code was written and tested against.

The request options that belong to a model (Anthropic ``effort``, OpenAI
``reasoning_effort``) live next to it and are handed to callers by the helper
functions at the bottom, so a model change never has to touch a call site.
"""
from __future__ import annotations

import os

from dataclasses import dataclass, replace

from dotenv import load_dotenv

load_dotenv()  # harmless when main_bot.py already did it; makes overrides work for bare imports


def _env(name: str, default: str) -> str:
    """Environment override for a model setting; blank values fall back to the default."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


# ---------------------------------------------------------------------------
# Anthropic - agent loop, judge, final compile (agents/main.py); document and
# image description (bot/media.py)
# ---------------------------------------------------------------------------
ANTHROPIC_MODEL = _env("ANTHROPIC_MODEL", "claude-sonnet-5-6")
# Passed as ``output_config={"effort": ...}`` on every call to ANTHROPIC_MODEL.
# Sonnet 5.6 accepts low | medium | high | xhigh | max (its own default is medium, so
# the level is always sent). ANTHROPIC_EFFORT is the
# level for the user's "thinking on" mode; ANTHROPIC_EFFORT_LIGHT for "thinking
# off" and for internal calls (judge, image/document descriptions). Thinking is
# adaptive in both cases: Sonnet 5.6 rejects ``thinking: disabled`` (400), and
# Anthropic's guidance is to lower effort rather than turn thinking off.
ANTHROPIC_EFFORT = _env("ANTHROPIC_EFFORT", "high")
ANTHROPIC_EFFORT_LIGHT = _env("ANTHROPIC_EFFORT_LIGHT", "low")
# max_tokens ceilings. There is no separate thinking budget any more: thinking
# tokens count against max_tokens, so the ceiling must leave room for the
# reasoning AND the answer (Sonnet 5.6 allows up to 128k). The agent loop always
# streams, which is what makes the large value safe: the SDK refuses roughly
# > 21k tokens on non-streaming calls because they could exceed its 10-minute
# request timeout.
ANTHROPIC_MAX_TOKENS = int(_env("ANTHROPIC_MAX_TOKENS", "64000"))
ANTHROPIC_MAX_TOKENS_LIGHT = int(_env("ANTHROPIC_MAX_TOKENS_LIGHT", "16000"))

# ---------------------------------------------------------------------------
# Anthropic fast - topic/summary, complexity classifier, "simple" answers
# (agents/main.py), fast subagents. Its calls stay plain: no ``effort`` and no
# ``thinking`` parameter, which every model accepts (Haiku 4.5 rejected both).
# A newer model may still think by default, so callers read the answer with
# anthropic_text() (the first block can be thinking) and short answers get
# ANTHROPIC_MAX_TOKENS_FAST_SHORT, which leaves room for that reasoning.
# ---------------------------------------------------------------------------
ANTHROPIC_MODEL_FAST = _env("ANTHROPIC_MODEL_FAST", "claude-haiku-5-5")
ANTHROPIC_MAX_TOKENS_FAST_SHORT = int(_env("ANTHROPIC_MAX_TOKENS_FAST_SHORT", "2048"))

# ---------------------------------------------------------------------------
# OpenAI reasoning models - critique (agents/main.py) and GPT vision on photos
# (bot/media.py); video frame description (bot/media.py)
# ---------------------------------------------------------------------------
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-6.2-sol")
VIDEO_FRAMES_MODEL = _env("VIDEO_FRAMES_MODEL", "gpt-6-luna")
# ``reasoning_effort`` for both models above (low | medium | high). Reasoning
# models reject ``temperature`` / ``top_p`` and take ``max_completion_tokens``
# instead of ``max_tokens``; that cap covers the hidden reasoning AND the
# visible answer, so the calls leave it unset and let the model's own output
# limit apply. openai_reasoning_options() below adds the effort.
OPENAI_REASONING_EFFORT = _env("OPENAI_REASONING_EFFORT", "high")
OPENAI_REASONING_MODELS = frozenset({OPENAI_MODEL, VIDEO_FRAMES_MODEL})

# ---------------------------------------------------------------------------
# Transcription (bot/media.py) - OpenAI, no request options. The name is older than the model:
# OpenAI shuts whisper-1 and the gpt-4o transcription models down by 2027-02-26.
# ---------------------------------------------------------------------------
WHISPER_MODEL = _env("WHISPER_MODEL", "gpt-transcribe")

# ---------------------------------------------------------------------------
# Embeddings (agents/embeddings.py) - semantic memory over past conversations.
# metadata.json records the model an index was built with; a different model
# here makes the index stale (vectors of two models are not comparable) and it
# is rebuilt from conversations/*.json in the background. The dimension must
# match the model (text-embedding-3-small and ada-002 are both 1536).
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = int(_env("EMBEDDING_DIMENSION", "1536"))

# ---------------------------------------------------------------------------
# Image generation / editing / composition (agents/image_tools.py)
#
# The tool speaks purpose words ("auto", "fast", "best", "story"); the table
# below is the only place that knows which model each maps to and which knobs
# that provider actually takes. Add a backend here, not in the tool.
# ---------------------------------------------------------------------------
GPT_IMAGE_MODEL = _env("GPT_IMAGE_MODEL", "gpt-image-2.6-sunburst")  # most capable: generation + editing
GPT_IMAGE_MODEL_FAST = _env("GPT_IMAGE_MODEL_FAST", "gpt-image-2.6-flare")  # faster, lower quality, same price
# Animated GIFs (generate_animation) have their own pair, so the still-image models can be
# rolled back to 2.5 without losing GIFs, which only GPT Image 2.6 can make.
GPT_ANIMATION_MODEL = _env("GPT_ANIMATION_MODEL", "gpt-image-2.6-sunburst")
GPT_ANIMATION_MODEL_FAST = _env("GPT_ANIMATION_MODEL_FAST", "gpt-image-2.6-flare")
# Nano Banana. The preview ids the bot used before (gemini-3.1-flash-image-preview,
# gemini-3-pro-image-preview) were shut down on 2026-06-25; Google names Nano Banana 3 as
# the replacement of the first and the GA gemini-3-pro-image of the second.
GEMINI_IMAGE_MODEL_FLASH = _env("GEMINI_IMAGE_MODEL_FLASH", "gemini-nano-banana-3")
GEMINI_IMAGE_MODEL_PRO = _env("GEMINI_IMAGE_MODEL_PRO", "gemini-3-pro-image")
# split_image_layers / cut_out_objects: layer decomposition, object segmentation and native
# alpha are Nano Banana 3 only, so these tools have their own id (the story engine can be
# rolled back without losing them).
GEMINI_LAYER_MODEL = _env("GEMINI_LAYER_MODEL", "gemini-nano-banana-3")

IMAGE_QUALITIES = ("auto", "low", "medium", "high", "xhigh", "max")
# "xhigh"/"max" appear in no published SDK type for images (they exist there only as
# ReasoningEffort for text models), so they are sent as given and the call is retried
# once at this value if the provider refuses them. See agents/image_tools.py.
IMAGE_QUALITY_FALLBACK = "high"
IMAGE_ASPECT_RATIOS = ("1:1", "3:2", "2:3", "16:9", "9:16", "4:3", "3:4", "21:9", "5:4", "4:5")
IMAGE_SIZES = ("1K", "2K", "4K")
IMAGE_MAX_VARIANTS = 4
IMAGE_COMPLEXITIES = ("low", "medium", "high")

# Animated GIF output (GPT Image 2.6). The model draws every frame on one sheet within one
# image budget, so frames are small: 1:1 comes back 512x512 and 16:9 896x512. The frame
# range is the API reference's (2..16, default 9); the guide's "64" is refused live.
GIF_FRAMES_MIN, GIF_FRAMES_MAX, GIF_FRAMES_DEFAULT = 2, 16, 9
GIF_FRAME_MS_MIN, GIF_FRAME_MS_MAX, GIF_FRAME_MS_DEFAULT = 20, 2000, 200
GIF_SHORT_EDGE = 512

# What an OpenAI image model takes beyond the basics, by model id prefix (dated snapshots
# inherit their family's entry). From the parameter docs of openai-python 3.46.0:
# GIF and SVG output and `complexity` are GPT Image 2.6; markup-guided edits exist since
# 2.5; `input_fidelity` belongs to the models before gpt-image-2 ("for gpt-image-2, omit
# this parameter"), and is still sent to 2.5 and unknown models only because the tool
# drops and remembers a refused knob (agents/image_tools.py). Gemini models have none.
IMAGE_MODEL_FEATURES: tuple[tuple[str, frozenset[str]], ...] = (
    ("gpt-image-2.6", frozenset({"gif", "svg", "complexity", "markup"})),
    ("gpt-image-2.5", frozenset({"markup", "input_fidelity"})),
)
OPENAI_IMAGE_DEFAULT_FEATURES = frozenset({"input_fidelity"})


def image_model_features(provider: str, model: str) -> frozenset[str]:
    if provider != "openai":
        return frozenset()
    name = (model or "").strip().lower()
    for prefix, features in IMAGE_MODEL_FEATURES:
        if name.startswith(prefix):
            return features
    return OPENAI_IMAGE_DEFAULT_FEATURES


@dataclass(frozen=True)
class ImageBackend:
    """One image engine as the tool sees it."""

    engine: str  # the purpose word the model passes
    provider: str  # "openai" | "gemini"
    model: str
    prefix: str  # file-name prefix, so provenance survives in the path
    supports_quality: bool
    max_input_images: int  # 0 = text-to-image only
    batch_variants: bool  # True: one call with n=; False: one call per variant
    interleaved_text: bool = False  # returns prose between images (story mode)

    def supports(self, feature: str) -> bool:
        """``gif`` | ``svg`` | ``complexity`` | ``markup`` | ``input_fidelity`` (IMAGE_MODEL_FEATURES)."""
        return feature in image_model_features(self.provider, self.model)


IMAGE_BACKENDS: dict[str, ImageBackend] = {
    "auto": ImageBackend("auto", "openai", GPT_IMAGE_MODEL, "sunburst", True, 16, True),
    "best": ImageBackend("best", "openai", GPT_IMAGE_MODEL, "sunburst", True, 16, True),
    "fast": ImageBackend("fast", "openai", GPT_IMAGE_MODEL_FAST, "flare", True, 16, True),
    # Nano Banana 3 and 3 Pro Image mix up to 14 reference images.
    "story": ImageBackend("story", "gemini", GEMINI_IMAGE_MODEL_FLASH, "story", False, 14, False, interleaved_text=True),
}
DEFAULT_IMAGE_ENGINE = "auto"

# generate_animation: one GIF per call (n=1), from a prompt or from input pictures (edits).
ANIMATION_BACKENDS: dict[str, ImageBackend] = {
    "auto": ImageBackend("auto", "openai", GPT_ANIMATION_MODEL, "sunburst_anim", True, 16, False),
    "best": ImageBackend("best", "openai", GPT_ANIMATION_MODEL, "sunburst_anim", True, 16, False),
    "fast": ImageBackend("fast", "openai", GPT_ANIMATION_MODEL_FAST, "flare_anim", True, 16, False),
}


def resolve_image_backend(engine: str | None, quality: str | None = None) -> ImageBackend:
    """The backend for a purpose word. Unknown words fall back to the default engine.

    Gemini has no quality parameter, so a request above "high" selects the Pro model
    instead — the only way to spend more effort on that provider.
    """
    backend = IMAGE_BACKENDS.get((engine or "").strip().lower()) or IMAGE_BACKENDS[DEFAULT_IMAGE_ENGINE]
    if backend.provider == "gemini" and (quality or "").lower() in ("xhigh", "max"):
        backend = replace(backend, model=GEMINI_IMAGE_MODEL_PRO, prefix=f"{backend.prefix}_pro")
    return backend


def resolve_animation_backend(engine: str | None) -> ImageBackend:
    """The GIF backend for a purpose word; anything else (``story`` included) is the default."""
    return ANIMATION_BACKENDS.get((engine or "").strip().lower()) or ANIMATION_BACKENDS[DEFAULT_IMAGE_ENGINE]

# ---------------------------------------------------------------------------
# Video generation (agents/video_tools.py) - Google Veo, all five tools
# ---------------------------------------------------------------------------
#
# Google shut every Veo model on the Gemini API (generativelanguage.googleapis.com) down on
# 2026-10-22. Veo 3.1 GA lives on Google Cloud's Gemini Enterprise Agent Platform (formerly
# Vertex AI: aiplatform.googleapis.com, `vertexai=True` in the SDK): veo-3.1-generate-001,
# veo-3.1-fast-generate-001. agents/video_tools.py talks to it with GOOGLE_VERTEX_CREDENTIALS
# (a service-account key, which every Agent Platform method accepts) or GOOGLE_VERTEX_API_KEY
# (an Agent Platform API key, "express mode"); with neither it falls back to the Gemini API,
# where no Veo model answers any more.
VEO_MODEL = _env("VEO_MODEL", "veo-3.1-generate-001")
VIDEO_BACKEND = (
    "agent_platform"
    if (os.getenv("GOOGLE_VERTEX_CREDENTIALS") or "").strip() or (os.getenv("GOOGLE_VERTEX_API_KEY") or "").strip()
    else "gemini"
)
# Listed dead tools were still called (a 404 plus two chat messages each), so the video tools are
# shown only when they can work: VIDEO_TOOLS=auto (default) = on with Agent Platform credentials,
# on / off force it.
_VIDEO_TOOLS = _env("VIDEO_TOOLS", "auto").strip().lower()
VIDEO_TOOLS_ENABLED = _VIDEO_TOOLS in ("1", "true", "yes", "on") or (_VIDEO_TOOLS == "auto" and VIDEO_BACKEND == "agent_platform")
# Veo 3 on the Agent Platform makes audio with the video when asked (and bills it: about $0.40/s
# with audio vs $0.20/s without at standard quality).
VEO_GENERATE_AUDIO = _env("VEO_GENERATE_AUDIO", "true").strip().lower() in ("1", "true", "yes", "on")

# Search (agents/search_tools.py) - deep_research on Perplexity's Agent API, which picks the
# model, the tools and the number of steps by an effort level. The Sonar model names are gone
# since 2026-09-27; Perplexity's migration guide replaces them like this. They are still read,
# from the old PERPLEXITY_MODEL setting and from an agent that finds one in its transcript.
# ---------------------------------------------------------------------------
PERPLEXITY_EFFORTS = ("fast", "low", "medium", "high")  # xhigh and ultra exist too, for open-ended work of 300 steps
_SONAR_EFFORTS = {"sonar": "fast", "sonar-pro": "fast", "sonar-reasoning": "low", "sonar-reasoning-pro": "low", "sonar-deep-research": "high"}
# The released version of a level to ask for instead of its newest one. Since 2026-12-01 "high" searches from
# programs, and its answer then cites [web:3] without saying which page that is; this version still says it.
PERPLEXITY_VERSIONS = {"high": "high@2026-11-11.0"}


def _known_effort(name) -> str | None:
    name = str(name or "").strip().lower()
    return name if name in PERPLEXITY_EFFORTS else _SONAR_EFFORTS.get(name)


PERPLEXITY_EFFORT = _known_effort(_env("PERPLEXITY_EFFORT", "")) or _known_effort(_env("PERPLEXITY_MODEL", "")) or "medium"


def perplexity_effort(args: dict | None = None) -> str:
    """The effort level a ``deep_research`` call asks for, by its ``effort`` or an old ``model`` name."""
    args = args if isinstance(args, dict) else {}
    return _known_effort(args.get("effort")) or _known_effort(args.get("model")) or PERPLEXITY_EFFORT

# ---------------------------------------------------------------------------
# Text to speech (bot/media.py voice replies, agents/user_interactions.py)
# ---------------------------------------------------------------------------
TTS_MODEL = _env("TTS_MODEL", "eleven_multilingual_v2")


# ---------------------------------------------------------------------------
# Request options
# ---------------------------------------------------------------------------
def anthropic_request_options(thinking: bool | None = None, *, effort: str | None = None) -> dict:
    """kwargs for ``messages.create`` / ``messages.stream`` on ANTHROPIC_MODEL.

    Adaptive thinking is the thinking mode used on Sonnet 5.6 (a fixed
    ``budget_tokens`` and ``disabled`` are rejected) and it runs whether the
    parameter is present or omitted, so the user's thinking switch selects
    *how much*:

    * ``True``  -> effort ANTHROPIC_EFFORT, ``display: "summarized"`` (feeds the
      streaming thinking block and the reasoning file)
    * ``False`` -> effort ANTHROPIC_EFFORT_LIGHT, ``display: "omitted"`` (faster
      and cheaper; the model still reasons briefly when it must)
    * ``None``  -> effort only, thinking left to the API default (adaptive)

    ``effort`` overrides the level. Not for ANTHROPIC_MODEL_FAST: Haiku rejects
    ``effort``.
    """
    if effort is None:
        effort = ANTHROPIC_EFFORT_LIGHT if thinking is False else ANTHROPIC_EFFORT
    options: dict = {"output_config": {"effort": effort}}
    if thinking is True:
        options["thinking"] = {"type": "adaptive", "display": "summarized"}
    elif thinking is False:
        options["thinking"] = {"type": "adaptive", "display": "omitted"}
    return options


def anthropic_max_tokens(thinking: bool | None = None) -> int:
    """The max_tokens ceiling matching :func:`anthropic_request_options`."""
    return ANTHROPIC_MAX_TOKENS_LIGHT if thinking is False else ANTHROPIC_MAX_TOKENS


ANTHROPIC_MAX_TOKENS_FAST = int(_env("ANTHROPIC_MAX_TOKENS_FAST", "16000"))


def request_options_for(model: str, thinking: bool | None = None) -> dict:
    """Request options for any Anthropic model: nothing for the fast model (its calls stay
    plain, see ANTHROPIC_MODEL_FAST), :func:`anthropic_request_options` otherwise."""
    if model == ANTHROPIC_MODEL_FAST:
        return {}
    return anthropic_request_options(thinking)


def max_tokens_for(model: str, thinking: bool | None = None) -> int:
    if model == ANTHROPIC_MODEL_FAST:
        return ANTHROPIC_MAX_TOKENS_FAST
    return anthropic_max_tokens(thinking)


# ---------------------------------------------------------------------------
# Prompt caching (agents/main.py): the static system prompt gets an explicit
# breakpoint with this TTL; the conversation tail uses the API's automatic
# breakpoint. PROMPT_CACHING=false turns both off (debugging only).
# ---------------------------------------------------------------------------
PROMPT_CACHING = _env("PROMPT_CACHING", "true").strip().lower() in ("1", "true", "yes", "on")
SYSTEM_CACHE_TTL = _env("SYSTEM_CACHE_TTL", "1h")  # "5m" | "1h"

# ---------------------------------------------------------------------------
# Preserved thinking (agents/main.py). Since Sonnet 5.5 a thinking block is bound
# to the conversation that produced it: if the system prompt, the tools or any
# earlier message changed since, the API rejects the request (400): on Sonnet 5.6 and
# Opus 5.6 for every account, on the 5.5 models for some (always for newer ones). The
# transcript is append-only so nothing should ever mismatch; this policy is the
# safety net for what still slips through (sent with the beta below):
#   drop_block - drop the stale blocks and answer anyway (default)
#   error      - fail the request (useful to find history edits while testing)
#   off        - send no policy and no beta header (the account's own default)
# ---------------------------------------------------------------------------
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
THINKING_PREFIX_MISMATCH = _env("THINKING_PREFIX_MISMATCH", "drop_block").lower()


def thinking_binding(kwargs: dict) -> dict | None:
    """``kwargs`` for ``client.beta.messages.stream`` with the mismatch policy added, or None
    when it does not apply: the setting is off, or the request has no adaptive thinking
    (the API accepts ``block_binding`` only next to ``{"type": "adaptive"}``)."""
    if THINKING_PREFIX_MISMATCH not in ("drop_block", "error"):
        return None
    thinking = kwargs.get("thinking")
    if not isinstance(thinking, dict) or thinking.get("type") != "adaptive":
        return None
    bound = dict(kwargs)
    bound["thinking"] = {**thinking, "block_binding": {"prefix_mismatch_behavior": THINKING_PREFIX_MISMATCH}}
    bound["betas"] = [*kwargs.get("betas", []), THINKING_BINDING_BETA]
    return bound


def anthropic_text(message) -> str:
    """The concatenated text blocks of a Messages API response.

    With adaptive thinking the first content block can be a ``thinking`` block,
    so ``message.content[0].text`` is not safe any more.
    """
    return "".join(
        getattr(block, "text", "") or ""
        for block in getattr(message, "content", []) or []
        if getattr(block, "type", None) == "text"
    )


# Models that take a ``{"role": "system", ...}`` message inside ``messages`` (no beta header):
# the bot's notices (a background task finished) go there, apart from the user's words. Any
# other model gets them as a marked text block in the user message instead. Prefixes, so a
# newer snapshot of the same family matches; Claude Sonnet 5 is not one of them.
SYSTEM_MESSAGE_MODEL_PREFIXES = (
    "claude-opus-5", "claude-opus-4-8", "claude-fable-5", "claude-mythos-5", "claude-sonnet-5-5", "claude-sonnet-5-6",
    "claude-haiku-5-5",
)


def supports_system_messages(model: str | None) -> bool:
    """The model accepts mid-conversation ``system`` messages (a provider prefix such as
    ``anthropic.`` or ``us.anthropic.`` on Bedrock, or a path, is ignored)."""
    name = str(model or "").strip().lower().rsplit("/", 1)[-1]
    name = name.rpartition("anthropic.")[2]
    return name.startswith(SYSTEM_MESSAGE_MODEL_PREFIXES)


def openai_reasoning_options(model: str) -> dict:
    """kwargs for ``chat.completions.create`` / ``.parse`` on an OpenAI model.

    Returns ``{"reasoning_effort": ...}`` for the reasoning models (OPENAI_MODEL,
    VIDEO_FRAMES_MODEL) and nothing for everything else (transcription, embeddings,
    image models), so callers can splat it unconditionally.
    """
    if model in OPENAI_REASONING_MODELS:
        return {"reasoning_effort": OPENAI_REASONING_EFFORT}
    return {}


# ---------------------------------------------------------------------------
# Pricing (USD per million tokens: input, output) for the token accounting shown
# in the status summary and the admin /stats view. Cache reads cost 10% of the
# input price (5% on the models in CACHE_READ_MULTIPLIERS), cache writes 125% (5-minute entries; the hourly system block is
# written rarely). Unknown models get no cost estimate, only token counts.
# OpenAI usage is recorded without a cache split (no cached-input rate is
# configured), so its prompt tokens are all priced as input; reasoning tokens
# are part of completion_tokens and priced as output.
# ---------------------------------------------------------------------------
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6-luna": (0.1, 0.5),
}
CACHE_READ_MULTIPLIER = 0.1
# Models whose cache reads are cheaper than that.
CACHE_READ_MULTIPLIERS: dict[str, float] = {
    "claude-sonnet-5-6": 0.05,
    "claude-sonnet-5-5": 0.05,
    "claude-opus-5-6": 0.05,
    "claude-opus-5-5": 0.05,
}
CACHE_WRITE_MULTIPLIER = 1.25


def estimate_cost(model: str, input_tokens: int = 0, output_tokens: int = 0, cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float | None:
    """USD estimate for one model's usage, or None when the model is not in MODEL_PRICES."""
    prices = MODEL_PRICES.get(model)
    if prices is None:
        return None
    price_in, price_out = prices
    return (
        input_tokens * price_in
        + cache_read_tokens * price_in * CACHE_READ_MULTIPLIERS.get(model, CACHE_READ_MULTIPLIER)
        + cache_write_tokens * price_in * CACHE_WRITE_MULTIPLIER
        + output_tokens * price_out
    ) / 1_000_000


# Image models bill tokens by modality (USD per million tokens): text input, image
# input, image output. GPT Image 2.5 and 2.6 share the rates: text output is not
# billed, and the cached-input rates ($1.25 text / $2 image) are not applied because
# the images API reports no cached share. 2.6 spends more output tokens per image at
# low (~4x) and medium (~3x) quality; GIFs bill the output tokens of all their frames.
# SVG output adds the SVG author's tokens (``svg_usage``, priced via MODEL_PRICES when
# that model is listed). Nano Banana models (Gemini API model pages, December 2026): one
# input rate for text and images, image output at the third rate, text and thinking output
# at their own lower rate (IMAGE_TEXT_OUTPUT_PRICES). Models missing here get token counts
# but no cost.
IMAGE_TOKEN_PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-image-2.6-sunburst": (5.0, 8.0, 30.0),
    "gpt-image-2.6-flare": (5.0, 8.0, 30.0),
    "gpt-image-2.5-sunburst": (5.0, 8.0, 30.0),
    "gpt-image-2.5-flare": (5.0, 8.0, 30.0),
    "gemini-nano-banana-3": (1.5, 1.5, 30.0),  # 1K image ≈ $0.034, 2K ≈ $0.050, 4K ≈ $0.113
    "gemini-3.1-flash-image": (0.5, 0.5, 60.0),
    "gemini-3-pro-image": (2.0, 2.0, 120.0),  # 1K/2K image ≈ $0.134, 4K ≈ $0.24
}
# Text and thinking output of the Gemini image models (USD per 1M). A model missing here
# bills those tokens at its image output rate (the images APIs of OpenAI report none).
IMAGE_TEXT_OUTPUT_PRICES: dict[str, float] = {
    "gemini-nano-banana-3": 7.5,
    "gemini-3.1-flash-image": 3.0,
    "gemini-3-pro-image": 12.0,
}


def estimate_image_cost(
    model: str,
    text_input_tokens: int = 0,
    image_input_tokens: int = 0,
    image_output_tokens: int = 0,
    text_output_tokens: int = 0,
) -> float | None:
    """USD estimate for one images API call, or None when the model is not in IMAGE_TOKEN_PRICES."""
    prices = IMAGE_TOKEN_PRICES.get(model)
    if prices is None:
        return None
    text_in, image_in, image_out = prices
    text_out = IMAGE_TEXT_OUTPUT_PRICES.get(model, image_out)
    return (
        text_input_tokens * text_in + image_input_tokens * image_in
        + image_output_tokens * image_out + text_output_tokens * text_out
    ) / 1_000_000


# Video generation (USD per generated second). Veo 3.1 starts at $0.40/s; higher
# resolutions may cost more, so the estimate is a floor. The video tools never set
# duration_seconds, so Veo's default length is what gets billed: 8 s for a new
# video, 7 s for an extension.
VIDEO_PRICES_PER_SECOND: dict[str, float] = {
    "veo-3.1-generate-001": 0.40,  # with audio; third-party figures, check the Agent Platform pricing page
    "veo-3.1-fast-generate-001": 0.10,
    "veo-3.1-lite-generate-001": 0.05,
    "veo-3.1-generate-preview": 0.40,
}
VEO_DEFAULT_SECONDS = 8
VEO_EXTENSION_SECONDS = 7


def estimate_video_cost(model: str, seconds: float) -> float | None:
    """USD estimate for ``seconds`` of generated video, or None when the model has no price."""
    price = VIDEO_PRICES_PER_SECOND.get(model)
    return None if price is None else seconds * price


# ---------------------------------------------------------------------------
# Other paid services, in USD (list prices, December 2026), so that the spending limits
# (bot/spend.py) see them too. Not covered: SMS (the price depends on the country),
# embeddings (fractions of a cent a month), S3 storage and the server itself.
# ---------------------------------------------------------------------------
TRANSCRIPTION_USD_PER_MINUTE = {"gpt-transcribe": 0.0045, "whisper-1": 0.006}
TTS_USD_PER_1K_CHARS = 0.10  # ElevenLabs Multilingual v2, pay as you go
TAVILY_USD_PER_CREDIT = 0.008  # a basic search is one credit, an advanced one two
# What a deep_research run may cost, by effort: set aside before it starts, and counted when Perplexity
# does not say what it cost (it does: usage.cost.total_cost). About four times the average of Perplexity's
# own benchmark runs ($0.002, $0.012, $0.031 and $0.136).
PERPLEXITY_HOLD_USD = {"fast": 0.01, "low": 0.05, "medium": 0.15, "high": 0.60}

# What a single call of an expensive tool may cost, set aside before it starts: with less than
# this left in the budget it is refused. The real cost is recorded afterwards.
IMAGE_HOLD_USD = 0.20  # one picture at a high quality, or one GIF
STORY_HOLD_USD = 0.40  # as many pictures as the story takes
SUBAGENT_HOLD_USD = {"main": 0.10, "fast": 0.02}  # the two model calls a subagent makes before it can be ended
LAYER_HOLD_USD = {"1K": 0.034, "2K": 0.050, "4K": 0.113}  # per picture of GEMINI_LAYER_MODEL
_VIDEO_TOOLS = ("video_generator", "image_to_video_generator", "video_from_reference_images",
                "video_interpolation_generator", "video_extension_generator")


def _count(value, default: int, most: int) -> int:
    """How many pictures a tool argument asks for: a number, a numeric string or a list of names."""
    if isinstance(value, (list, tuple)):
        value = len(value)
    try:
        return min(most, max(1, int(value)))
    except (TypeError, ValueError):
        return default


def estimate_tool_cost(tool_name: str, tool_args: dict | None = None) -> float:
    """USD to set aside for one call of ``tool_name``; 0 for tools that cost nothing worth holding."""
    args = tool_args if isinstance(tool_args, dict) else {}
    if tool_name in _VIDEO_TOOLS:
        seconds = VEO_EXTENSION_SECONDS if tool_name == "video_extension_generator" else VEO_DEFAULT_SECONDS
        return seconds * VIDEO_PRICES_PER_SECOND.get(VEO_MODEL, max(VIDEO_PRICES_PER_SECOND.values()))
    if tool_name == "generate_image":
        return IMAGE_HOLD_USD * _count(args.get("variants"), 1, IMAGE_MAX_VARIANTS)
    if tool_name == "generate_animation" or (tool_name == "edit_animation" and args.get("edit_prompt")):
        return IMAGE_HOLD_USD  # other GIF edits only reorder frames and call no model
    if tool_name == "generate_story_images":
        return STORY_HOLD_USD
    if tool_name in ("split_image_layers", "cut_out_objects"):
        each = LAYER_HOLD_USD.get(str(args.get("size") or "2K").strip().upper(), LAYER_HOLD_USD["2K"])
        if tool_name == "split_image_layers":
            elements = args.get("elements")
            return each * (_count(elements, 5, 5) + 1 if elements else _count(args.get("layers"), 4, 6))
        return each * _count(args.get("objects"), 1, 6)
    if tool_name == "deep_research":
        return PERPLEXITY_HOLD_USD[perplexity_effort(args)]
    if tool_name == "send_voice_message":
        return len(str(args.get("text") or "")) / 1000 * TTS_USD_PER_1K_CHARS
    if tool_name == "run_subagent":
        return SUBAGENT_HOLD_USD["fast" if args.get("model") == "fast" else "main"]
    return 0.0


def estimate_transcription_cost(model: str, seconds: float) -> float:
    """USD estimate for ``seconds`` of transcribed audio, 0 when the model has no price."""
    return seconds / 60 * TRANSCRIPTION_USD_PER_MINUTE.get(model, 0.0)


def unpriced_models() -> list[str]:
    """Configured models without a price above: their use is recorded, but costs $0 for the budgets."""
    images = {b.model for b in (*IMAGE_BACKENDS.values(), *ANIMATION_BACKENDS.values())} | {GEMINI_IMAGE_MODEL_PRO, GEMINI_LAYER_MODEL}
    tokens = {ANTHROPIC_MODEL, ANTHROPIC_MODEL_FAST, OPENAI_MODEL, VIDEO_FRAMES_MODEL}
    videos = {VEO_MODEL} if VIDEO_TOOLS_ENABLED else set()
    speech = {WHISPER_MODEL} - set(TRANSCRIPTION_USD_PER_MINUTE)
    return sorted((tokens - set(MODEL_PRICES)) | (images - set(IMAGE_TOKEN_PRICES)) | (videos - set(VIDEO_PRICES_PER_SECOND)) | speech)
