"""What the bot says, unasked, when a limit holds something back: to the user, and to the admin.

``limit_message`` is the answer to a message over a limit (``bot.limits``) with the buttons that help:
"🎟 Use a limit reset" and "🙋 Ask for more" (both handled in ``handlers/usage_ui.py``). The other
turns nobody is waiting for tell the user in their own words, with the same buttons: paused scheduled
tasks (once per pause, however many tasks and runs it holds back), a single task that was switched off
instead of being run, a background task whose result waits.

``watch_day_budget`` tells the admin when today's spending passes 80% and 100% of the budget for
everyone, with buttons to raise it for today (``handlers/grants_ui.py``). It runs after every recorded
turn and whenever that budget holds someone back; each level is said once.
"""
from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any

from aiogram import Bot
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

import content_log
from bot import spend, timezones
from bot.auth import auth
from bot.limits import Quota, limit_reached_text, limit_reason

logger = logging.getLogger(__name__)

RESET_BUTTON = InlineKeyboardButton(text="🎟 Use a limit reset", callback_data="usage_reset")
ASK_BUTTON = InlineKeyboardButton(text="🙋 Ask for more", callback_data="usage_ask")
TOTAL_BUTTON = InlineKeyboardButton(text="💵 Bot budget", callback_data="grant_total")  # the admin's (grants_ui)
TASK_PREVIEW = 200  # characters of a task's text in a notice
DAY_BUDGETS = (10, 25, 35, 50, 75, 100, 250, 500)  # USD for one day, everyone together: what the admin's buttons offer

_running: set[asyncio.Task] = set()


def _tracker():
    from stats import stats_tracker  # lazy: importing stats creates data/stats.db

    return stats_tracker


async def _deliver(bot: Bot, user_id: str, text: str, markup: InlineKeyboardMarkup | None) -> bool:
    """False when it did not arrive but may another time (a user who blocked the bot is done with)."""
    from bot import broadcast  # imports bot.jobs, which imports this module

    return await broadcast.deliver(bot, user_id, text, reply_markup=markup) != broadcast.FAILED


async def zone_of(user_id: str) -> Any:
    from bot.jobs import user_zone

    return await asyncio.to_thread(user_zone, user_id)


# ---- to the user ------------------------------------------------------------------------------------
def can_ask(user_id: str, quota: Quota) -> bool:
    """The admin can do something about it: the user's own limit is used up (about the bot's budget
    for today the admin is told anyway)."""
    return quota.blocked_by in ("actions", "budget") and bool(auth.admin_id) and not auth.is_admin(user_id)


def limit_buttons(user_id: str, quota: Quota) -> list[InlineKeyboardButton]:
    buttons = [RESET_BUTTON] if quota.blocked_by == "actions" and quota.can_reset else []
    return buttons + ([ASK_BUTTON] if can_ask(user_id, quota) else [])


def limit_keyboard(user_id: str, quota: Quota) -> InlineKeyboardMarkup | None:
    buttons = limit_buttons(user_id, quota)
    return InlineKeyboardMarkup(inline_keyboard=[[b] for b in buttons]) if buttons else None


async def limit_message(user_id: str, quota: Quota) -> tuple[str, InlineKeyboardMarkup | None]:
    """The answer to a message or a button press the limits hold back."""
    return limit_reached_text(quota, await zone_of(user_id)), limit_keyboard(user_id, quota)


def _paused_key(user_id: str) -> str:
    return f"paused:{user_id}"


async def tasks_resumed(user_id: str) -> None:
    """A scheduled task runs again: the next pause is a new one and is announced, but not before tomorrow. At
    the limit one run gets through each time old usage leaves the 30 days, and the next one waits again."""
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
    try:
        await asyncio.to_thread(_tracker().shorten_notice, _paused_key(user_id), tomorrow)
    except Exception as e:  # noqa: BLE001 - SQLite busy; it must not cost the user the run
        logger.warning("Could not end the pause of %s: %s", user_id, content_log.error(e))


async def tasks_paused(bot: Bot, user_id: str, quota: Quota) -> None:
    """The repeating tasks wait for the limit: said once until one of them runs again, or the announced
    time has passed and they still wait (another limit was used up meanwhile). At most once a day."""
    key = _paused_key(user_id)
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
    if not await asyncio.to_thread(partial(_tracker().claim_notice, key, until=max(quota.frees_at or tomorrow, tomorrow))):
        return
    when = "after that"
    if quota.frees_at is not None:
        when = f"from {timezones.format_local(quota.frees_at, await zone_of(user_id))}"
    text = f"⏸ Your scheduled tasks are paused: {limit_reason(quota)}. They go on by themselves {when}."
    if not await _deliver(bot, user_id, text, limit_keyboard(user_id, quota)):
        await asyncio.to_thread(_tracker().clear_notice, key)  # the next run held back tries again


async def task_switched_off(bot: Bot, user_id: str, quota: Quota, task_text: str) -> None:
    """A task that was to run once: it is kept, switched off, and the user decides when it runs."""
    task = " ".join(str(task_text).split())
    task = task if len(task) <= TASK_PREVIEW else task[: TASK_PREVIEW - 1].rstrip() + "…"
    until = ""
    if quota.frees_at is not None:
        until = f" You can go on from {timezones.format_local(quota.frees_at, await zone_of(user_id))}."
    text = (
        f"⏸ I could not run this scheduled task: {limit_reason(quota)}.{until}\n\n“{task}”\n\n"
        "It is switched off in /reminders. Enable it there and it runs."
    )
    await _deliver(bot, user_id, text, limit_keyboard(user_id, quota))


async def result_waits(user_id: str, quota: Quota, tools: list[str]) -> tuple[str, InlineKeyboardMarkup | None]:
    """A background task ended, but reading its result would take a turn the limits do not allow."""
    what = f"The background task {tools[0]} has" if len(tools) == 1 else f"The background tasks {', '.join(tools)} have"
    go_on = "Write to me when you can go on"
    if auth.is_admin(user_id):
        go_on = "Write to me"  # the admin's own messages are never held back
    elif quota.frees_at is not None:
        go_on = f"Write to me from {timezones.format_local(quota.frees_at, await zone_of(user_id))}"
    text = f"🔔 {what} finished, but I can't go through the result yet: {limit_reason(quota)}. {go_on} and I will."
    return text, limit_keyboard(user_id, quota)


# ---- to the admin -----------------------------------------------------------------------------------
def _larger_amounts(budget: float, spent: float) -> list[int]:
    """The next two of ``DAY_BUDGETS`` above the budget and what is spent; past the last one, hundreds."""
    amounts = [n for n in DAY_BUDGETS if n > max(budget, spent)][:2]
    while len(amounts) < 2:
        amounts.append(math.ceil(max(budget, spent, *amounts) * 1.5 / 100) * 100)
    return amounts


def day_buttons(budget: float, spent: float, action: str) -> list[list[InlineKeyboardButton]]:
    """Raise today's budget to an amount above what is spent (never "by" one: a second tap changes
    nothing) or remove it. ``action``: the ``grant_*`` callback that does it."""
    day = spend.today()
    raises = [InlineKeyboardButton(text=f"Today ${amount}", callback_data=f"grant_{action}_{day}_{amount}")
              for amount in _larger_amounts(budget, spent)]
    return [raises, [InlineKeyboardButton(text="♾ No limit today", callback_data=f"grant_{action}_{day}_0")]]


def day_keyboard(budget: float, spent: float = 0.0) -> InlineKeyboardMarkup:
    """Under an alert: for today with one tap, or the page that changes it for good."""
    return InlineKeyboardMarkup(inline_keyboard=[*day_buttons(budget, spent, "day"), [TOTAL_BUTTON]])


async def _alert_day_budget(bot: Bot) -> None:
    try:
        if not auth.admin_id:
            return
        due = await asyncio.to_thread(spend.due_alert)
        if due is None:
            return
        percent, spent, budget = due
        if percent >= 100:
            text = (f"💸 Today's budget is used up: {spend.usd(spent)} of {spend.usd(budget)}.\n\n"
                    "Users and scheduled tasks wait until 00:00 UTC. Your own messages still work.")
        else:
            text = f"💸 Over {percent}% of today's budget is used: {spend.usd(spent)} of {spend.usd(budget)}."
        if not await _deliver(bot, str(auth.admin_id), text, day_keyboard(budget, spent)):
            await asyncio.to_thread(spend.forget_alert, percent, budget)
    except Exception as e:  # noqa: BLE001 - never at the expense of the turn it was checked after
        logger.warning("Could not check today's budget: %s", content_log.error(e))


def watch_day_budget(bot: Bot) -> None:
    """Tell the admin if today's spending passed a level. Returns at once; needs a running event loop."""
    task = asyncio.get_running_loop().create_task(_alert_day_budget(bot), name="day-budget-alert")
    _running.add(task)
    task.add_done_callback(_running.discard)


async def settled() -> None:
    """Wait for the alerts under way (tests)."""
    while _running:
        await asyncio.gather(*_running)
        await asyncio.sleep(0)  # the callback that takes a finished one out of the set comes after it
