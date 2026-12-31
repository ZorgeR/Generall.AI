"""Media pre-processing: transcription, image/document/video description.

Everything that blocks (pydub, ffmpeg, OpenAI sync client, pandas) is run in
a worker thread so one user's media never stalls the event loop.

A file of the user's workspace is only opened through ``safe_files`` (the sandbox can put a link in
its place). ffmpeg and ffprobe insist on a path: they get the bot's own copies in ``temp_audio/``, and
open them as real media containers only (``ONLY_MEDIA``).

Paid calls made here are no part of a turn's usage: with a ``user_id`` each leaves a usage row of its
own (``bot.spend.record``), which is what the dollar budgets count.
"""
from __future__ import annotations

import asyncio
import base64
import codecs
import io
import json
import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from PIL import Image, ImageOps

import content_log
import safe_files
from bot import spend
from bot.clients import anthropic_client, openai_client, whisper_client
from models import (
    ANTHROPIC_MODEL,
    OPENAI_MODEL,
    TTS_MODEL,
    TTS_USD_PER_1K_CHARS,
    VIDEO_FRAMES_MODEL,
    WHISPER_MODEL,
    anthropic_request_options,
    anthropic_text,
    estimate_cost,
    estimate_transcription_cost,
    openai_reasoning_options,
)
from bot.config import config
from image_utils import flatten_to_rgb, is_jpeg_image, save_image_as_jpeg

logger = logging.getLogger(__name__)

TEMP_AUDIO = "temp_audio"
TEMP_PHOTOS = "temp_photos"
TEMP_DOCS = "temp_docs"

TEXT_EXTENSIONS = [
    ".txt", ".csv", ".py", ".sh", ".bat", ".md", ".ps1", ".js", ".css", ".html", ".php", ".sql",
    ".xml", ".yaml", ".yml", ".toml", ".ini", ".conf", ".log", ".jsonl",
]
OFFICE_EXTENSIONS = [".json", ".docx", ".xlsx", ".xls"]  # extracted to text before the agent sees them
DOCUMENT_EXTENSIONS = [".pdf"] + OFFICE_EXTENSIONS + TEXT_EXTENSIONS
VIDEO_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"]
LARGE_TEXT_THRESHOLD = 100_000

# A PDF reaches the agent as a real document block when it is within these limits; larger
# ones are extracted to text.
PDF_MAX_BYTES = 20 * 1024 * 1024
PDF_MAX_PAGES = 100

# Picture formats the Messages API takes as image blocks (PIL format name -> media type);
# anything else (BMP, HEIC, TIFF ...) is re-encoded as JPEG before it is sent.
VISION_MEDIA_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "GIF": "image/gif", "WEBP": "image/webp"}
_JPEG_QUALITIES = (90, 80, 70, 60, 50)


# What ffmpeg and ffprobe may take an upload for. They go by content, not by name: a playlist, a
# manifest or a concat script named .mp4 would make them open every file or address it lists.
# pydub's ``from_file`` cannot pass these (its ``parameters`` go after the output, and it probes the
# file first), so nothing here is opened with it.
MEDIA_FORMATS = "mov,matroska,avi,mpegts,mpeg,flv,asf,ogg,mp3,wav,aac,flac,amr"
ONLY_MEDIA = ("-protocol_whitelist", "file,pipe", "-format_whitelist", MEDIA_FORMATS)  # goes before -i
CONVERT_TIMEOUT = 900  # seconds for one audio conversion (a long video)

# One transcription request: OpenAI takes files up to 25 MB. It names no length limit for gpt-transcribe, but
# its gpt-4o models refused audio past about 23 minutes, which a voice message reaches at half that size.
# Longer recordings go in parts, each starting a little before the last one ended.
TRANSCRIBE_MAX_BYTES = 24 * 1024 * 1024
TRANSCRIBE_MAX_SECONDS = 20 * 60
PART_SECONDS, PART_OVERLAP_SECONDS = 10 * 60, 10
PROMPT_CHARS = 200  # of the part before; too long a prompt is refused, and some languages have no spaces to count words by


def describe_type_for(extension: str) -> str:
    if extension == ".pdf":
        return "pdf"
    if extension == ".json":
        return "json"
    if extension == ".docx":
        return "docx"
    if extension in (".xlsx", ".xls"):
        return "xlsx"
    return "txt"


# ---------------------------------------------------------------------------
# ffmpeg / pydub
# ---------------------------------------------------------------------------
def configure_ffmpeg() -> None:
    """Point pydub at ffmpeg/ffprobe (system binaries in Docker or on PATH)."""
    from pydub import AudioSegment, utils

    in_docker = os.path.exists("/.dockerenv")
    if in_docker or shutil.which("ffmpeg"):
        ffmpeg_bin, prober = "ffmpeg", "ffprobe"
    elif os.name == "posix":
        ffmpeg_bin, prober = "./ffmpeg/ffmpeg/ffmpeg", "./ffmpeg/ffmpeg/ffprobe"
    else:
        base = os.getenv("FFMPEG_DIR", r"C:\ffmpeg\bin")
        ffmpeg_bin, prober = os.path.join(base, "ffmpeg.exe"), os.path.join(base, "ffprobe.exe")
    AudioSegment.converter = ffmpeg_bin
    utils.get_prober_name = lambda: prober  # type: ignore[assignment]


def ensure_temp_dirs() -> None:
    for d in (TEMP_AUDIO, TEMP_PHOTOS, TEMP_DOCS):
        os.makedirs(d, exist_ok=True)  # trusted path: the bot's own temp folders


def remove_files(paths) -> None:
    for p in paths:
        try:
            if p:
                safe_files.unlink(p)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not remove %s: %s", p, e)


def _ffmpeg(program: str, *args: str, timeout: float) -> str:
    """Run ffmpeg or ffprobe and return its output; ``RuntimeError`` with its last words when it fails."""
    done = subprocess.run(
        [program, "-v", "error", *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=timeout,
    )
    if done.returncode != 0:
        raise RuntimeError((done.stderr.strip().splitlines() or [f"{program} failed"])[-1])
    return done.stdout


async def convert_audio(source: str, target: str, source_format: str, target_format: str = "mp3") -> None:
    """The audio of ``source`` as ``target``. Both files are in ``temp_audio/``, never in a workspace."""
    from pydub import AudioSegment

    await asyncio.to_thread(
        _ffmpeg, AudioSegment.converter, "-y", *ONLY_MEDIA, "-f", source_format, "-i", source, "-vn", "-f", target_format, target,
        timeout=CONVERT_TIMEOUT,
    )


# ---------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------
def encode_image(image_path: str) -> str:
    image_bytes = b""
    max_res = config.max_image_resolution_vision
    try:
        with safe_files.open_read(image_path) as f, Image.open(f) as img:
            needs_resizing = max(img.size) > max_res
            is_jpeg = (img.format or "").upper() in ("JPEG", "JPG")
            if needs_resizing or not is_jpeg:
                if needs_resizing:
                    resample = getattr(Image, "Resampling", Image).LANCZOS
                    img.thumbnail((max_res, max_res), resample)
                buffer = io.BytesIO()
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.save(buffer, format="JPEG", quality=85)
                image_bytes = buffer.getvalue()
    except Exception as e:  # noqa: BLE001
        logger.warning("Error compressing image: %s. Falling back to original size.", content_log.error(e))
    if not image_bytes:
        image_bytes = safe_files.read_bytes(image_path)
    return base64.b64encode(image_bytes).decode("utf-8")


def prepare_downloaded_image_for_vision(source_path: str, target_path: str) -> None:
    """A full-resolution JPEG copy of an uploaded picture (JPEG copied as is; PNG, WebP, GIF, BMP,
    HEIC and anything else PIL opens are converted). This is the permanent workspace file, so it
    is never downscaled: the agent edits and re-sends it later. ``save_vision_copy`` makes the
    smaller copy the model looks at."""
    if is_jpeg_image(source_path):
        with safe_files.open_read(source_path) as src, safe_files.open_write(target_path) as dst:
            shutil.copyfileobj(src, dst)
        return
    save_image_as_jpeg(source_path, target_path, quality=90)


def _max_vision_bytes() -> int:
    """The largest image file the API takes: its limit is on the base64 data, 4/3 of the file."""
    from agents.content import max_image_file_bytes  # no agents import at module level in bot/

    return max_image_file_bytes()


def _fit_jpeg(img: Image.Image, max_px: int, max_bytes: int) -> tuple[bytes, tuple[int, int]]:
    """JPEG bytes of ``img`` at most ``max_px`` on the long side and under ``max_bytes``: the
    quality drops first, then the picture is halved until it fits. Returns (data, size)."""
    img = ImageOps.exif_transpose(img)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    if max_px > 0 and max(img.size) > max_px:
        img.thumbnail((max_px, max_px), resample)
    img = flatten_to_rgb(img)
    while True:
        data = b""
        for quality in _JPEG_QUALITIES:
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=quality, optimize=True)
            data = buffer.getvalue()
            if len(data) <= max_bytes:
                return data, img.size
        if max(img.size) <= 256:
            return data, img.size  # cannot shrink any further; the API will say so
        img.thumbnail((max(1, img.size[0] // 2), max(1, img.size[1] // 2)), resample)


def save_vision_copy(source_path: str, target_path: str, max_px: int | None = None) -> tuple[int, int]:
    """Write the copy the model looks at: a JPEG at most ``max_px`` (default
    ``MAX_IMAGE_RESOLUTION_VISION``) on the long side and under the API's size limit. Returns
    the copy's (width, height). Blocking: run in a worker thread."""
    max_px = max_px or config.max_image_resolution_vision
    with safe_files.open_read(source_path) as f, Image.open(f) as img:
        data, size = _fit_jpeg(img, max_px, _max_vision_bytes())
    safe_files.write_bytes(target_path, data)
    return size


def image_for_vision(source_path: str, max_px: int | None = None) -> tuple[bytes, str, tuple[int, int], tuple[int, int]]:
    """The bytes of an image as the model should see it, in memory (``view_image``).

    A JPEG/PNG/GIF/WebP file already within ``max_px`` and the size limit is passed through
    unchanged (no second lossy encoding of a screenshot); anything else is re-encoded with
    ``_fit_jpeg``. Returns (data, media_type, original (w, h), sent (w, h)). Blocking.
    """
    max_px = max_px or config.max_image_resolution_vision
    max_bytes = _max_vision_bytes()
    with safe_files.open_read(source_path) as f, Image.open(f) as img:
        original = ImageOps.exif_transpose(img).size
        media_type = VISION_MEDIA_TYPES.get((img.format or "").upper())
        size = os.fstat(f.fileno()).st_size
        # A camera JPEG kept byte for byte may carry an EXIF orientation: pass it through only
        # when it is already upright, otherwise re-encode so the model sees it the right way up.
        upright = _exif_orientation(img) in (None, 1)
        if media_type and upright and max(original) <= max_px and size <= max_bytes and getattr(img, "n_frames", 1) == 1:
            f.seek(0)
            return f.read(), media_type, original, original
        data, sent = _fit_jpeg(img, max_px, max_bytes)
    return data, "image/jpeg", original, sent


def _exif_orientation(img) -> int | None:
    try:
        return img.getexif().get(0x0112)
    except Exception:  # noqa: BLE001 - a broken EXIF block is not a reason to fail
        return None


async def _record_anthropic_usage(user_id: str | None, message) -> None:
    """One usage_events row for a Claude call made outside an agent turn."""
    usage = getattr(message, "usage", None)
    if not user_id or usage is None:
        return
    input_tokens, output_tokens = (int(getattr(usage, name, 0) or 0) for name in ("input_tokens", "output_tokens"))
    cost = estimate_cost(ANTHROPIC_MODEL, input_tokens, output_tokens) or 0.0
    await asyncio.to_thread(spend.record, user_id, ANTHROPIC_MODEL, cost, input_tokens=input_tokens, output_tokens=output_tokens)


async def describe_image_anthropic(question: str, image_path: str, user_id: str | None = None) -> str:
    base64_image = await asyncio.to_thread(encode_image, image_path)
    message = await anthropic_client().messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=4096,  # adaptive thinking counts against this
        **anthropic_request_options(thinking=False),
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64_image}},
                {"type": "text", "text": question},
            ],
        }],
    )
    await _record_anthropic_usage(user_id, message)
    return anthropic_text(message)


def _record_openai_usage(user_id: str | None, model: str, response) -> None:
    """One usage_events row for an OpenAI call made outside an agent turn (never raises).

    The prompt tokens (cached share included) are priced as input, completion tokens
    (reasoning included) as output; see models.MODEL_PRICES.
    """
    usage = getattr(response, "usage", None)
    if not user_id or usage is None:
        return
    try:
        from stats import stats_tracker

        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        stats_tracker.track_usage(
            user_id,
            model=model,
            api_calls=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=estimate_cost(model, input_tokens, output_tokens),
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not record token usage for %s: %s", user_id, e)


def _ask_openai(user_id: str | None, model: str, content: list[dict]) -> str | None:
    """One question to an OpenAI model. Blocking; its cost is counted in the same worker thread, which
    runs to its end (and is billed) also when nobody waits for the answer any more."""
    response = openai_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        # no max_completion_tokens: it would cap hidden reasoning + answer together
        **openai_reasoning_options(model),
    )
    _record_openai_usage(user_id, model, response)
    return response.choices[0].message.content


async def describe_image_openai(question: str, image_path: str, user_id: str | None = None) -> str:
    base64_image = await asyncio.to_thread(encode_image, image_path)
    return await asyncio.to_thread(_ask_openai, user_id, OPENAI_MODEL, [
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
    ])


# ---------------------------------------------------------------------------
# documents
# ---------------------------------------------------------------------------
async def _ask_anthropic(system: str, text: str, max_tokens: int = 8192, user_id: str | None = None) -> str:
    message = await anthropic_client().messages.create(
        model=ANTHROPIC_MODEL,
        messages=[{"role": "user", "content": [{"type": "text", "text": text}]}],
        system=system,
        max_tokens=max_tokens,
        **anthropic_request_options(thinking=False),
    )
    await _record_anthropic_usage(user_id, message)
    return anthropic_text(message)


async def describe_document_anthropic(
    question: str, file_path: str, document_type: str, mime_type: str, user_id: str | None = None,
) -> str:
    try:
        data = await asyncio.to_thread(safe_files.read_bytes, file_path)
    except FileNotFoundError:
        return "Error: Document file not found"
    document_b64 = base64.b64encode(data).decode("utf-8")
    message = await anthropic_client().messages.create(
        model=ANTHROPIC_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": document_type, "source": {"type": "base64", "media_type": mime_type, "data": document_b64}},
                {"type": "text", "text": question},
            ],
        }],
        system="You are a very professional document analyze specialist. Analyze the given document in a detailed way, to answer user's question.",
        max_tokens=16000,  # adaptive thinking counts against this; still under the non-streaming limit
        **anthropic_request_options(thinking=False),
    )
    await _record_anthropic_usage(user_id, message)
    return anthropic_text(message)


async def process_large_text(content: str, question: str, content_type: str, user_id: str | None = None) -> str:
    chunk_size = 50_000
    chunks = [content[i:i + chunk_size] for i in range(0, len(content), chunk_size)]
    summaries = []
    used_up = None
    for i, chunk in enumerate(chunks):
        if i and user_id and (used_up := await spend.exhausted(user_id)):
            break  # each part is a paid call, and nothing else asks before the turn has started
        summaries.append(await _ask_anthropic(
            "You are a very professional document analyst. Summarize this part of the document concisely.",
            f"Here is part {i + 1} of {len(chunks)} of a {content_type}:\n\n{chunk}\n\nSummarize this part of the document concisely.",
            max_tokens=1000,
            user_id=user_id,
        ))
    combined = "\n\n".join(f"Part {i + 1} summary: {s}" for i, s in enumerate(summaries))
    if used_up:
        return f"Only {len(summaries)} of {len(chunks)} parts of this {content_type} were read, because {used_up}.\n\n{combined}"
    return await _ask_anthropic(
        "You are a very professional document analyst. Based on the provided summaries, answer the user's question thoroughly.",
        f"I have analyzed a large {content_type} in parts. Here are the summaries of each part:\n\n{combined}\n\nBased on these summaries, please answer the following question: {question}",
        user_id=user_id,
    )


def _read_text(path: str) -> str:
    try:
        return safe_files.read_text(path)
    except UnicodeDecodeError:
        return safe_files.read_text(path, encoding="latin-1")


def text_start(path: str, chars: int) -> str:
    """The first ``chars`` characters of a text file that is too large to be read whole."""
    with safe_files.open_read(path) as f:
        data = f.read(4 * chars)
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(data)  # a character cut at the end is left out
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text[:chars]


async def describe_txt(question: str, path: str, user_id: str | None = None) -> str:
    try:
        content = await asyncio.to_thread(_read_text, path)
    except FileNotFoundError:
        return "Error: TXT file not found"
    except Exception as e:  # noqa: BLE001
        return f"Error reading TXT file: {e}"
    if len(content) > LARGE_TEXT_THRESHOLD:
        return await process_large_text(content, question, "text document", user_id=user_id)
    return await _ask_anthropic(
        "You are a very professional document analyze specialist. Analyze the given text document in a detailed way, to answer user's question.",
        f"Here is the content of a text document:\n\n<document>\n{content}\n</document>\n\n<user_question>\n{question}\n</user_question>",
        user_id=user_id,
    )


async def describe_json(question: str, path: str, user_id: str | None = None) -> str:
    try:
        content = await asyncio.to_thread(_read_json, path)
    except FileNotFoundError:
        return "Error: JSON file not found"
    except json.JSONDecodeError:
        return "Error: Invalid JSON format"
    except Exception as e:  # noqa: BLE001
        return f"Error reading JSON file: {e}"
    if len(content) > LARGE_TEXT_THRESHOLD:
        return await process_large_text(content, question, "JSON document", user_id=user_id)
    return await _ask_anthropic(
        "You are a very professional data analyst specializing in JSON. Analyze the given JSON document in a detailed way, to answer user's question. Format your insights clearly.",
        f"Here is the content of a JSON document:\n\n<json_document>\n{content}\n</json_document>\n\n<user_question>\n{question}\n</user_question>",
        user_id=user_id,
    )


def _read_docx(path: str) -> str:
    import docx2txt

    with safe_files.open_read(path) as f:
        return docx2txt.process(f)


async def describe_docx(question: str, path: str, user_id: str | None = None) -> str:
    try:
        content = await asyncio.to_thread(_read_docx, path)
    except ImportError:
        return "Error: docx2txt library not installed."
    except FileNotFoundError:
        return "Error: DOCX file not found"
    except Exception as e:  # noqa: BLE001
        return f"Error reading DOCX file: {e}"
    if len(content) > LARGE_TEXT_THRESHOLD:
        return await process_large_text(content, question, "Word document", user_id=user_id)
    return await _ask_anthropic(
        "You are a very professional document analyst specializing in Word documents. Analyze the given document in a detailed way, to answer user's question.",
        f"Here is the content of a Word document:\n\n{content}\n\n{question}",
        user_id=user_id,
    )


def _read_xlsx(path: str) -> str:
    import pandas as pd

    content = ""
    with safe_files.open_read(path) as f, pd.ExcelFile(f) as excel_file:
        for sheet in excel_file.sheet_names:
            df = excel_file.parse(sheet_name=sheet)
            content += f"\n\nSheet: {sheet}\n" + df.to_string(index=True) + "\n"
    return content


async def describe_xlsx(question: str, path: str, user_id: str | None = None) -> str:
    try:
        content = await asyncio.to_thread(_read_xlsx, path)
    except ImportError:
        return "Error: pandas library not installed."
    except FileNotFoundError:
        return "Error: XLSX file not found"
    except Exception as e:  # noqa: BLE001
        return f"Error reading XLSX file: {e}"
    if len(content) > LARGE_TEXT_THRESHOLD:
        return await process_large_text(content, question, "Excel spreadsheet", user_id=user_id)
    return await _ask_anthropic(
        "You are a very professional data analyst specializing in Excel spreadsheets. Analyze the given spreadsheet in a detailed way, to answer user's question. Format numeric insights clearly.",
        f"Here is the content of an Excel spreadsheet:\n\n{content}\n\n{question}",
        user_id=user_id,
    )


def _read_json(path: str) -> str:
    """The JSON file's text, validated (``json.JSONDecodeError`` when it is not JSON)."""
    content = _read_text(path)
    json.loads(content)
    return content


def _read_pdf_text(path: str) -> str:
    from pypdf import PdfReader

    pages = []
    with safe_files.open_read(path) as f:
        for i, page in enumerate(PdfReader(f).pages, 1):
            text = (page.extract_text() or "").strip()
            pages.append(f"--- page {i} ---\n{text}" if text else f"--- page {i} --- (no extractable text)")
    return "\n\n".join(pages)


def pdf_page_count(path: str) -> int:
    """Number of pages (pypdf; raises when the file is not a readable PDF). Blocking."""
    from pypdf import PdfReader

    with safe_files.open_read(path) as f:
        return len(PdfReader(f).pages)


def pdf_fits_as_block(path: str, pages: int) -> bool:
    """True when the PDF may go to the model as a document block (size and page limits)."""
    return safe_files.stat(path).st_size <= PDF_MAX_BYTES and pages <= PDF_MAX_PAGES


def extract_document_text(path: str) -> str:
    """The plain text of a document the agent should read: txt/code as is, JSON validated,
    DOCX via docx2txt, XLSX/XLS as pandas tables per sheet, PDF via pypdf. The same readers
    the ``describe_*`` functions use. ``ValueError`` for an unsupported extension; the reader's
    own exception when the file cannot be read. Blocking: run in a worker thread."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _read_pdf_text(path)
    if ext in TEXT_EXTENSIONS:
        return _read_text(path)
    if ext == ".json":
        return _read_json(path)
    if ext == ".docx":
        return _read_docx(path)
    if ext in (".xlsx", ".xls"):
        return _read_xlsx(path)
    raise ValueError(f"Unsupported document type {ext}")


async def describe_document(question: str, file_path: str, user_id: str | None = None) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return await describe_document_anthropic(question, file_path, "document", "application/pdf", user_id=user_id)
    if ext in TEXT_EXTENSIONS:
        return await describe_txt(question, file_path, user_id=user_id)
    if ext == ".json":
        return await describe_json(question, file_path, user_id=user_id)
    if ext == ".docx":
        return await describe_docx(question, file_path, user_id=user_id)
    if ext in (".xlsx", ".xls"):
        return await describe_xlsx(question, file_path, user_id=user_id)
    return f"Error: Unsupported file type {ext}"


# ---------------------------------------------------------------------------
# audio / video
# ---------------------------------------------------------------------------
def _media_seconds(path: str) -> float:
    """The duration ffprobe reports (of a file in ``temp_audio/``)."""
    from pydub import utils

    return float(_ffmpeg(
        utils.get_prober_name(), *ONLY_MEDIA, "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", "-i", path, timeout=30,
    ))


def _audio_seconds(path: str) -> float:
    try:
        return _media_seconds(path)
    except Exception:  # noqa: BLE001 - no ffprobe: from the size, as a mono MP3 of 64 kbit/s
        return os.path.getsize(path) / 8_000


def _transcribe(path: str, seconds: float, user_id: str | None, prompt: str = "") -> str:
    with open(path, "rb") as audio:  # trusted path: temp_audio/
        kwargs = {"model": WHISPER_MODEL, "file": audio, "response_format": "json"}  # gpt-transcribe documents no other
        if prompt:
            kwargs["prompt"] = prompt
        text = whisper_client().audio.transcriptions.create(**kwargs).text
    if user_id:
        spend.record(user_id, WHISPER_MODEL, estimate_transcription_cost(WHISPER_MODEL, seconds))
    return (text or "").strip()


def _transcribe_part(path: str, start: int, user_id: str | None, prompt: str) -> str:
    """Cut one part out and transcribe it, in one worker thread: a stopped message leaves no file behind."""
    from pydub import AudioSegment

    ensure_temp_dirs()
    part = os.path.join(TEMP_AUDIO, f"part_{uuid.uuid4()}.mp3")
    try:
        _ffmpeg(
            AudioSegment.converter, "-y", "-ss", str(start), *ONLY_MEDIA, "-i", path, "-t", str(PART_SECONDS), "-q:a", "5", part,
            timeout=CONVERT_TIMEOUT,
        )
        return _transcribe(part, _audio_seconds(part), user_id, prompt)
    finally:
        remove_files([part])


def part_starts(seconds: float) -> list[int]:
    """Where the parts of a long recording begin (seconds)."""
    starts = [0]
    while starts[-1] + PART_SECONDS < seconds:
        starts.append(starts[-1] + PART_SECONDS - PART_OVERLAP_SECONDS)
    return starts


async def transcribe_audio(audio_file_path: str, user_id: str | None = None) -> str | None:
    """Transcribe an MP3 in ``temp_audio/``; one too big or too long for a single request goes in overlapping
    parts. None when nothing was said; a failed request is raised, also that of a single part."""
    # Measured before the request: a stopped message has its file removed while the model still works, and bills.
    seconds = await asyncio.to_thread(_audio_seconds, audio_file_path)
    size = os.path.getsize(audio_file_path)
    if size <= TRANSCRIBE_MAX_BYTES and seconds <= TRANSCRIBE_MAX_SECONDS:
        return await asyncio.to_thread(_transcribe, audio_file_path, seconds, user_id) or None

    logger.info("Transcribing %.0f minutes of audio (%.1f MB) in parts", seconds / 60, size / 1024 / 1024)
    texts: list[str] = []
    for start in part_starts(seconds):
        prompt = " ".join(texts[-1].split()[-15:])[-PROMPT_CHARS:] if texts else ""
        text = await asyncio.to_thread(_transcribe_part, audio_file_path, start, user_id, prompt)
        if text:
            texts.append(text)
    return " ".join(texts) or None


async def extract_video_screenshots(video_path: str) -> list[str]:
    """Grab frames at 10%, 40%, 60%, 85% of a video in ``temp_audio/`` into temp files."""
    try:
        duration = await asyncio.to_thread(_media_seconds, video_path)
    except Exception as e:  # noqa: BLE001
        logger.warning("Error getting video duration: %s", content_log.error(e))
        return []
    ensure_temp_dirs()
    paths: list[str] = []
    for pos in (0.10, 0.40, 0.60, 0.85):
        output = os.path.join(TEMP_AUDIO, f"screenshot_{uuid.uuid4()}.jpg")
        try:
            await asyncio.to_thread(
                _ffmpeg, "ffmpeg", "-y", "-ss", str(duration * pos), *ONLY_MEDIA, "-i", video_path, "-vframes", "1", "-q:v", "2", output,
                timeout=30,
            )
            if os.path.exists(output) and os.path.getsize(output) > 0:
                paths.append(output)
        except Exception as e:  # noqa: BLE001
            logger.warning("Error extracting screenshot at %d%%: %s", int(pos * 100), content_log.error(e))
    return paths


FRAME_LABELS = ["10%", "40%", "60%", "85%"]


async def describe_video_screenshots(screenshot_paths: list[str], transcription: str = "", caption: str = "", user_id: str | None = None) -> str:
    if not screenshot_paths:
        return ""
    prompt = (
        "Describe what's happening in this video based on these 4 screenshots taken at different moments "
        "(10%, 40%, 60%, 85% of the video). Give a brief visual summary for each screenshot and then a overall "
        "summary of the video content. If user provided a caption, use it to better understand what's happening "
        "in the video or answer to the user's question."
    )
    if transcription or caption:
        prompt += "\n\nAdditional context from the video:"
        if caption:
            prompt += f"\nUser's caption: {caption}"
        if transcription:
            prompt += f"\nAudio transcription: {transcription}"
        prompt += "\n\nUse this context to better understand what's shown in the screenshots and what the user is asking about."
    content: list[dict] = [{"type": "text", "text": prompt}]
    for i, path in enumerate(screenshot_paths):
        b64 = await asyncio.to_thread(encode_image, path)
        label = FRAME_LABELS[i] if i < len(FRAME_LABELS) else f"frame {i + 1}"
        content.append({"type": "text", "text": f"Frame at {label}:"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    try:
        return await asyncio.to_thread(_ask_openai, user_id, VIDEO_FRAMES_MODEL, content) or ""
    except Exception as e:  # noqa: BLE001
        logger.error("Error describing video screenshots: %s", content_log.error(e))
        return ""


async def synthesize_speech(text: str, voice_id: str, user_id: str | None = None) -> bytes | None:
    """ElevenLabs TTS in a worker thread; returns MP3 bytes or None on failure."""
    if not config.elevenlabs_api_key:
        return None

    def _tts() -> bytes:
        from elevenlabs.client import ElevenLabs

        client = ElevenLabs(api_key=config.elevenlabs_api_key)
        with spend.paid_request():
            stream = client.text_to_speech.convert(text=text, voice_id=voice_id, model_id=TTS_MODEL)
            audio = b"".join(stream)
            if user_id:
                spend.record(user_id, TTS_MODEL, len(text) / 1000 * TTS_USD_PER_1K_CHARS)
        return audio

    try:
        return await asyncio.to_thread(_tts)
    except Exception as e:  # noqa: BLE001
        logger.error("Error generating audio: %s", content_log.error(e))
        return None


def user_dir(user_id: str, *parts: str) -> Path:
    """``data/<uid>/<parts>`` as real folders (a link in the place of one is removed)."""
    return safe_files.ensure_dir(Path(config.data_dir, str(user_id), *parts), root=config.data_dir)
