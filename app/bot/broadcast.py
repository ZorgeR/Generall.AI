"""Notifications outside a conversation: a bonus or a limit notice (one user, ``deliver``) and limit
resets (one user or everyone).

Telegram's limits (https://core.telegram.org/bots/faq, "My bot is hitting limits"): about 30 bulk
messages per second for the whole bot, one per second in a chat, 20 per minute in a group. Past
them every call of the bot fails with a 429 that says how long to wait, the answers to other users
included. So there is ONE sender for all bulk notifications: it sends one message at a time, at
most ``PER_SECOND`` a second (the rest is left to normal traffic), and on a 429 the whole run waits
as long as Telegram says before it goes on with the same user. 100 users take about 5 seconds.

The outbox is in stats.db (``reset_tickets.notice``), written in the same transaction that gives
the resets: a restart goes on where it stopped (``kick`` at startup; the one user whose message was
on its way may get it twice). A user who blocked the bot is marked and not tried again. Whoever
could not be told still has the resets and sees them in ``/usage``.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any

from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, MessageEntity

import content_log
from bot import runtime, timezones
from bot.auth import auth
from bot.jobs import user_zone
from bot.limits import plural
from bot.ui import LEGACY_MARKDOWN, escape_markdown, is_not_modified

logger = logging.getLogger(__name__)

PER_SECOND = 20
RETRY_DELAYS = (1.0, 5.0)  # seconds before trying again after a network or server error
PROGRESS_EVERY = 3.0  # seconds between edits of the admin's progress message

SENT, BLOCKED, FAILED = "sent", "blocked", "failed"
LIMITS_BUTTON = InlineKeyboardMarkup(
    inline_keyboard=[[InlineKeyboardButton(text="📊 My limits", callback_data="usage_show")]]
)

_task: asyncio.Task | None = None
_more = False  # something was queued while the sender was working


def valid_until(expires_at: datetime | None, zone) -> str:
    return f"valid until {timezones.format_local(expires_at, zone)}" if expires_at else "no expiry date"


def reset_notice(text: str, resets: int, expires_at: datetime | None, zone) -> str:
    """The admin's message exactly as written (its entities keep their offsets), then the facts."""
    return (
        f"{text}\n\n🎟 {plural(resets, 'limit reset')}, {valid_until(expires_at, zone)}\n"
        "A reset sets your used actions back to 0. Use it whenever you like in /usage."
    )


async def deliver(bot: Bot, user_id: str, text: str, *, entities: list[MessageEntity] | None = None,
                  reply_markup: InlineKeyboardMarkup | None = LIMITS_BUTTON) -> str:
    """Send one notification; returns ``sent``, ``blocked`` or ``failed``. Raises only when cancelled."""
    retries = iter(RETRY_DELAYS)
    while True:
        try:
            await bot.send_message(chat_id=int(user_id), text=text, entities=entities or None, reply_markup=reply_markup)
            return SENT
        except TelegramRetryAfter as e:
            logger.warning("Telegram asks to slow down: notifications wait %s s", e.retry_after)
            await asyncio.sleep(e.retry_after + 1)
        except TelegramForbiddenError:
            return BLOCKED
        except (TelegramNetworkError, TelegramServerError) as e:
            delay = next(retries, None)
            if delay is None:
                logger.warning("Could not notify %s: %s", user_id, content_log.error(e))
                return FAILED
            await asyncio.sleep(delay)
        except TelegramAPIError as e:
            if entities and isinstance(e, TelegramBadRequest) and "entit" in str(e).lower():
                entities = None  # formatting this bot may not send: the words matter more
                continue
            logger.warning("Could not notify %s: %s", user_id, content_log.error(e))
            return FAILED
        except Exception as e:  # noqa: BLE001 - one user must not stop the others
            logger.error("Could not notify %s: %s", user_id, content_log.error(e))
            return FAILED


def report(campaign: dict[str, Any]) -> tuple[str, InlineKeyboardMarkup]:
    """The admin's message about a campaign: progress while it runs, then the result (legacy Markdown)."""
    total = campaign["pending"] + campaign[SENT] + campaign[BLOCKED] + campaign[FAILED]
    expires_at = datetime.fromisoformat(campaign["expires_at"]) if campaign["expires_at"] else None
    until = escape_markdown(valid_until(expires_at, user_zone(str(campaign["report_chat_id"]))))
    title = "📨 *Limit resets given, notifying…*" if campaign["pending"] else "✅ *Limit resets given*"
    lines = [
        title,
        f"{plural(total, 'user')} · {plural(campaign['resets'], 'reset')} each · {until}",
        "",
        f"Notified: {campaign[SENT]:,} of {total:,}",
    ]
    if campaign[BLOCKED]:
        lines.append(f"Blocked the bot: {campaign[BLOCKED]:,}")
    if campaign[FAILED]:
        lines.append(f"Not delivered: {campaign[FAILED]:,}")
    if campaign[BLOCKED] or campaign[FAILED]:
        lines.append("_They still have their resets and see them in /usage._")
    if campaign["audience"] == "all":
        back = InlineKeyboardButton(text="📊 Back to Stats", callback_data="stats_back_main")
    else:
        back = InlineKeyboardButton(text="⬅️ Back to User", callback_data=f"stats_user_{campaign['audience']}")
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=[[back]])


async def show_report(bot: Bot, campaign_id: int) -> None:
    from stats import stats_tracker

    campaign = await asyncio.to_thread(stats_tracker.get_reset_campaign, campaign_id)
    text, keyboard = report(campaign)
    try:
        await bot.edit_message_text(
            chat_id=campaign["report_chat_id"], message_id=campaign["report_message_id"], text=text,
            parse_mode=LEGACY_MARKDOWN, reply_markup=keyboard,
        )
    except TelegramAPIError as e:
        if not is_not_modified(e):
            logger.warning("Could not update the report of campaign %s: %s", campaign_id, content_log.error(e))


async def _notify(bot: Bot, notice: dict[str, Any]) -> str:
    user_id = notice["user_id"]
    if not auth.is_authorized(user_id):
        return FAILED  # blocked by the admin since
    expires_at = datetime.fromisoformat(notice["expires_at"]) if notice["expires_at"] else None
    zone = await asyncio.to_thread(user_zone, user_id)
    return await deliver(
        bot, user_id, reset_notice(notice["text"], notice["resets"], expires_at, zone),
        entities=[MessageEntity.model_validate(e) for e in notice["entities"]],
    )


async def _send_pending(bot: Bot) -> None:
    from stats import stats_tracker  # lazy: importing stats creates data/stats.db

    campaign_id, shown_at = None, 0.0
    while True:
        notice = await asyncio.to_thread(stats_tracker.next_reset_notice)
        if campaign_id is not None and (notice is None or notice["campaign_id"] != campaign_id):
            await show_report(bot, campaign_id)  # that one is done
        if notice is None:
            return
        if notice["campaign_id"] != campaign_id:
            campaign_id, shown_at = notice["campaign_id"], time.monotonic()
        elif time.monotonic() - shown_at >= PROGRESS_EVERY:
            await show_report(bot, campaign_id)
            shown_at = time.monotonic()
        started = time.monotonic()
        outcome = await _notify(bot, notice)
        await asyncio.to_thread(stats_tracker.set_reset_notice, notice["id"], outcome)
        await asyncio.sleep(max(0.0, 1 / PER_SECOND - (time.monotonic() - started)))


async def _run(bot: Bot) -> None:
    global _more
    try:
        while _more:
            _more = False
            await _send_pending(bot)
    except Exception as e:  # noqa: BLE001 - what is left stays in the outbox for the next kick or start
        logger.error("Sending the notifications stopped: %s", content_log.error(e))


def kick(bot: Bot) -> None:
    """Send what waits in the outbox. Called after a campaign was stored and at startup."""
    global _task, _more
    _more = True
    if _task is not None and not _task.done():
        return
    _task = asyncio.create_task(_run(bot), name="broadcast")
    runtime.background_tasks.append(_task)  # cancelled at shutdown; the outbox keeps the rest
    _task.add_done_callback(_forget)


def _forget(task: asyncio.Task) -> None:
    if task in runtime.background_tasks:
        runtime.background_tasks.remove(task)
