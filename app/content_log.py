"""What the server log may say about a conversation: its size, not its words.

Questions, answers, tool arguments and tool results are the users' private data. Log lines name the
tool, the user id, sizes and times, and pass everything a user or the model wrote through ``show``,
which gives ``<1,234 chars>``. An exception goes through ``error``: its text can quote the request.
``Formatter`` does the same for every exception that reaches the log another way (a library's
logger, ``logger.exception``). Setting ``LOG_CONTENT=true`` puts the text itself into the log, for
debugging on one's own machine; leave it off wherever other people use the bot.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import sqlite3
import traceback
import warnings
from typing import Any

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return os.getenv("LOG_CONTENT", "").strip().lower() in ("1", "true", "yes", "on")


def show(value: Any) -> str:
    """``value`` for a log line: its length, or with LOG_CONTENT the text itself."""
    if value is None:
        return "nothing"
    if isinstance(value, str):
        text = value
    elif isinstance(value, (bytes, bytearray)):
        return f"<{len(value):,} bytes>"
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    return text if enabled() else f"<{len(text):,} chars>"


_IDENTIFIER = re.compile(r"[a-z][a-z0-9_.-]{0,60}")
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{5,80}")


def _provider_reason(e: BaseException) -> str:
    """What Anthropic's and OpenAI's errors say in fixed words: the type and code, an empty account and
    the request id, under which the provider's console shows the rest."""
    body = getattr(e, "body", None)
    body = body if isinstance(body, dict) else {}
    inner = body["error"] if isinstance(body.get("error"), dict) else body
    found = [getattr(e, "type", None), getattr(e, "error_code", None), getattr(e, "code", None), inner.get("type"), inner.get("code")]
    words = list(dict.fromkeys(v for v in found if isinstance(v, str) and _IDENTIFIER.fullmatch(v)))
    if "credit balance is too low" in str(e).lower():  # Anthropic's type for it is that of any malformed request
        words.append("(credit balance too low)")
    request_id = getattr(e, "request_id", None)
    if isinstance(request_id, str) and _REQUEST_ID.fullmatch(request_id):
        words.append(f"[{request_id}]")
    return "".join(f" {word}" for word in words)


def error(e: BaseException) -> str:
    """An exception for a log line: its class, plus what cannot hold anybody's words (an HTTP status, a
    provider's error code and request id, the system's text of an errno, SQLite's and the JSON parser's
    reason, Telegram's up to the first quote). With LOG_CONTENT in full."""
    name = type(e).__name__
    for status in (getattr(e, "status_code", None), getattr(e, "code", None)):  # google-genai has it in ``code``
        if isinstance(status, int):
            name += f" {status}"
            break
    if enabled():
        return f"{name}: {e}"
    if isinstance(e, OSError) and isinstance(e.errno, int) and e.errno > 0:
        return f"{name}: {os.strerror(e.errno)}"
    if isinstance(e, (sqlite3.Error, json.JSONDecodeError)):
        return f"{name}: {e}"  # a table, a line and column, never a value
    if type(e).__module__.split(".")[0] in ("anthropic", "openai"):
        return name + _provider_reason(e)
    if type(e).__module__.startswith("aiogram.") and isinstance(getattr(e, "message", None), str):
        # "can't parse entities: Unsupported start tag "x"": quotes hold the user's text, a URL the bot token
        reason = re.split(r"(?<!\w)['\"`]|\w+://|\n", e.message)[0].strip(" :")[:160]
        return f"{name}: {reason}" if reason else name
    return name


def trace(e: BaseException) -> str:
    """The traceback of an exception without the messages: files, lines, functions and ``error``."""
    if enabled():
        return "".join(traceback.format_exception(e)).rstrip()
    parts, seen = [], set()
    current: BaseException | None = e
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        frames = "".join(f'  File "{f.filename}", line {f.lineno}, in {f.name}\n' for f in traceback.extract_tb(current.__traceback__))
        grouped = "".join(f"\n  + {error(sub)}" for sub in getattr(current, "exceptions", ()) if isinstance(sub, BaseException))
        parts.append(f"Traceback (most recent call last):\n{frames}{error(current)}{grouped}")
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return "\n\n".join(reversed(parts))


def _without_text(value: Any) -> Any:
    """``value`` with every exception in it, also inside plain containers, as its ``error`` line."""
    if isinstance(value, BaseException):
        return error(value)
    if type(value) is dict:
        return {k: _without_text(v) for k, v in value.items()}
    if type(value) in (list, tuple, set, frozenset):
        return type(value)(_without_text(v) for v in value)
    return value


class Formatter(logging.Formatter):
    """The log format of the process: an exception is written as ``error`` / ``trace``, never with its text
    (a call that knows the text is harmless and needed passes ``str(e)``)."""

    def format(self, record: logging.LogRecord) -> str:
        if not enabled():
            record = copy.copy(record)
            if isinstance(record.msg, BaseException):  # logger.error(e)
                record.msg, record.args = error(record.msg), None
            record.args = _without_text(record.args)
        return super().format(record)

    def formatException(self, ei) -> str:
        return trace(ei[1]) if ei and ei[1] is not None else super().formatException(ei)


def warn_if_enabled() -> None:
    """One line at startup, so nobody leaves it on by accident."""
    if enabled():
        logger.warning("LOG_CONTENT is on: the users' questions and answers are written to this log")


# Libraries that put a chat's content into finished text, which ``Formatter`` cannot take out again,
# and the lowest level at which they do not.
_LIBRARIES = {
    "httpx": logging.WARNING,  # every address they call: a user's MCP server, its session id
    "httpx2": logging.WARNING,
    "mcp": logging.CRITICAL,  # the address again, with a redirect or an error
    "urllib3": logging.ERROR,  # the address of a download whose server sends a broken header
    "pypdf": logging.CRITICAL,  # the text around a fault in a user's PDF
}


def setup() -> None:
    """The process's logging: INFO to stderr through ``Formatter``, and the libraries that would write
    addresses or pieces of documents quieter than that."""
    handler = logging.StreamHandler()
    handler.setFormatter(Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logging.basicConfig(handlers=[handler], level=logging.INFO)
    if not enabled():
        for name, level in _LIBRARIES.items():
            logging.getLogger(name).setLevel(level)
        warnings.filterwarnings("ignore", module="openpyxl")  # quotes cells of a user's workbook, straight to stderr
