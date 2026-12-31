"""Small helpers for static UI text sent with legacy Markdown and a plain fallback."""
from __future__ import annotations

import logging
import re

from aiogram.exceptions import TelegramBadRequest
from aiogram.types import InlineKeyboardMarkup, Message

import content_log

logger = logging.getLogger(__name__)

LEGACY_MARKDOWN = "Markdown"
_MD_CHARS = re.compile(r"[*_`]")


def strip_markdown(text: str) -> str:
    return _MD_CHARS.sub("", text)


def escape_markdown(text: str) -> str:
    """Escape user-provided text for legacy Markdown v1."""
    return re.sub(r"([_*`\[])", r"\\\1", text)


def is_not_modified(error: BaseException) -> bool:
    """Telegram's "nothing changed" reply, in either of its phrasings.

    Concurrent tool calls finish at once and each refreshes the status, so the same
    content is often submitted twice; that is a success, not a formatting problem.
    """
    text = str(error).lower()
    return "not modified" in text or "message_not_modified" in text


_is_not_modified = is_not_modified  # backwards-compatible alias


async def answer_md(message: Message, text: str, reply_markup: InlineKeyboardMarkup | None = None) -> Message:
    try:
        return await message.answer(text, parse_mode=LEGACY_MARKDOWN, reply_markup=reply_markup)
    except TelegramBadRequest:
        return await message.answer(strip_markdown(text), reply_markup=reply_markup)


async def edit_md(message: Message, text: str, reply_markup: InlineKeyboardMarkup | None = None) -> Message | None:
    try:
        return await message.edit_text(text, parse_mode=LEGACY_MARKDOWN, reply_markup=reply_markup)
    except TelegramBadRequest as e:
        if _is_not_modified(e):
            return None
        try:
            return await message.edit_text(strip_markdown(text), reply_markup=reply_markup)
        except TelegramBadRequest as e2:
            if _is_not_modified(e2):
                return None
            logger.warning("edit_md failed: %s", content_log.error(e2))
            return None


async def delete_quietly(message: Message | None) -> None:
    if message is None:
        return
    try:
        await message.delete()
    except Exception:  # noqa: BLE001
        pass
