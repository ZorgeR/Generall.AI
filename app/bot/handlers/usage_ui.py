"""``/usage``: the user's own usage. Router on ``ui`` (auth, no quota).

One legacy-Markdown message (``bot.ui.answer_md``, plain fallback): a header, a monospace block
whose lines stay within ``stats_report.LINE_WIDTH`` so a phone does not wrap them, how long the
user's limit resets are valid, and a hint that the Fast preset lowers cost. "🔄 Refresh"
(``usage_refresh``) collects again and edits the message in place. The admin sees their own numbers
like everyone else.

"🎟 Use a limit reset" (``usage_reset``, also under the "limit reached" answer; only while it helps,
``Quota.can_reset``) asks first;
``usage_resetyes_<left>`` spends one, but only while the user still has exactly ``<left>``, so a
double tap costs one. ``usage_show`` (under the admin's notifications) sends the page as a new message.

"🙋 Ask for more" (``usage_ask``, also under the "limit reached" answer) sends the admin one request
with buttons that give it (``grants_ui.send_request``), at most one a day per user.

The numbers: ``StatsTracker.get_user_usage_summary`` (requests, answers, tool calls, media
described, tokens, cost) and ``get_user_workspace_size`` (a directory walk), both blocking and run
in worker threads; ``bot.limits.get_quota`` for the limit, bonus and limit resets (SQLite too);
``reminders_store`` for the active reminders. ``stats`` is imported lazily, like everywhere in
``bot/``, so importing this module does not create ``data/stats.db``. Nothing user-written is
shown, so the only escaping needed is the code block's own (``stats_report.code_block``) and that
of zone names, which may hold a ``_``.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

import content_log
from bot import notices, timezones
from bot import stats_report as sr
from bot.config import config
from bot.jobs import user_zone
from bot.limits import LIMIT_WINDOW_DAYS, Quota, get_quota, limit_reached_text, plural
from bot.ui import answer_md, edit_md, escape_markdown
from reminders_store import reminders_store

logger = logging.getLogger(__name__)

router = Router(name="usage")

DAYS = LIMIT_WINDOW_DAYS  # the quota window; the usage is shown for the same period
REFRESH = "usage_refresh"
SHOW = "usage_show"
RESET = "usage_reset"
RESET_YES = "usage_resetyes_"
ASK = "usage_ask"
ASK_HOURS = 24  # one request per user in this time
ACTIVE_STATUSES = ("pending", "processing")  # as /reminders counts them
HINT = "💡 _/settings → Fast preset lowers cost_"
ERROR_TEXT = "❌ Could not load your usage right now. Try again in a moment."


@dataclass
class UsageView:
    summary: dict  # StatsTracker.get_user_usage_summary
    quota: Quota
    active_reminders: int
    workspace: dict  # {"files", "bytes"}
    generated_at: datetime
    zone: ZoneInfo | None = None  # of the user, for the dates


def _tracker():
    from stats import stats_tracker  # lazy: importing stats creates data/stats.db

    return stats_tracker


async def collect(user_id: str) -> UsageView:
    """Gather one view; the blocking parts run in worker threads."""
    user_id = str(user_id)
    tracker = _tracker()
    summary = await asyncio.to_thread(tracker.get_user_usage_summary, user_id, DAYS)
    quota = await asyncio.to_thread(get_quota, user_id)
    workspace = await asyncio.to_thread(tracker.get_user_workspace_size, user_id, config.data_dir)
    reminders = await reminders_store.load(user_id)
    active = sum(1 for r in reminders if r.get("status") in ACTIVE_STATUSES and r.get("enabled", True))
    zone = await asyncio.to_thread(user_zone, user_id)
    return UsageView(summary, quota, active, workspace, datetime.now(timezone.utc), zone)


# ---- formatting ---------------------------------------------------------------
def fmt_cost(x: float) -> str:
    """$12.34 from a dollar up, four decimals below it (a single turn is often fractions of a cent)."""
    x = float(x or 0)
    if x <= 0:
        return "$0.00"
    return f"${x:,.2f}" if x >= 1 else f"${x:.4f}"


def fmt_size(n_bytes: int) -> str:
    mb = int(n_bytes or 0) / (1024 * 1024)
    if mb >= 1000:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.1f} MB"


def quota_line(view: UsageView) -> str:
    q = view.quota
    if not q.limit:
        return f"Actions {sr.fmt_int(view.summary['actions'])} · unlimited"
    return f"Actions {sr.meter(q.used, q.limit)} {sr.fmt_int(q.used)}/{sr.fmt_int(q.limit)}"


def budget_lines(quota: Quota) -> list[str]:
    return [] if quota.budget_usd is None else [f"Budget {sr.fmt_money(quota.spent_usd)} of {sr.fmt_money(quota.budget_usd)}"]


def grant_lines(view: UsageView) -> list[str]:
    """What the admin gave, in words, below the numbers (legacy Markdown)."""
    q = view.quota
    lines = []
    if q.bonus_left:
        lines.append(f"🎁 *Bonus:* {sr.fmt_int(q.bonus_left)} of {sr.fmt_int(q.bonus_total)} extra actions left, "
                     "used once your limit is used up")
    for ticket in q.tickets:
        until = (f"until {escape_markdown(timezones.format_local(ticket.expires_at, view.zone))}"
                 if ticket.expires_at else "no expiry date")
        lines.append(f"🎟 *{plural(ticket.left, 'limit reset')}:* {until}")
    if q.tickets and q.blocked_by in ("budget", "total"):  # why there is no button for them now
        lines.append("_A limit reset brings back actions, not budget: it only helps once there is budget again._")
    return lines


def render(view: UsageView) -> str:
    """Legacy Markdown: header, one code block of ``LINE_WIDTH`` lines, the hint."""
    s = view.summary
    groups: list[list[list[str]]] = [[
        ["Bonus left", sr.fmt_int(view.quota.bonus_left) if view.quota.bonus_left else "none"],
        ["Limit resets", sr.fmt_int(view.quota.resets) if view.quota.resets else "none"],
    ]] if view.quota.limit else []
    groups.append([
        ["Requests", sr.fmt_int(s["requests"])],
        ["Answers", sr.fmt_int(s["answers"])],
        ["Tool calls", sr.fmt_int(s["tool_calls"])],
        ["Media described", sr.fmt_int(s["media_described"])],
    ])
    if s["api_calls"]:
        prompt = s["input_tokens"] + s["cache_read_tokens"] + s["cache_write_tokens"]
        tokens = [
            ["Tokens in", sr.fmt_compact(prompt)],
            ["Cached", sr.pct(s["cache_read_tokens"], prompt) or "0%"],
            ["Tokens out", sr.fmt_compact(s["output_tokens"])],
            ["Est. cost", fmt_cost(s["cost_usd"])],
        ]
        daily = [d["cost_usd"] for d in s.get("daily", [])]
        if any(daily):
            tokens.append([f"Cost, {len(daily)} days", sr.sparkline(daily)])
        groups.append(tokens)
    else:
        groups.append([["Tokens", "none yet"]])
    groups.append([
        ["Reminders", sr.fmt_int(view.active_reminders)],
        ["Files", sr.fmt_int(view.workspace["files"])],
        ["Disk", fmt_size(view.workspace["bytes"])],
    ])
    # One table per group keeps the value column aligned across the whole block.
    rows = [row for group in groups for row in group + [["", ""]]][:-1]
    lines = [quota_line(view), *budget_lines(view.quota), ""] + sr.table(rows, "lr")
    lines = [sr.trim(line, sr.LINE_WIDTH) for line in lines]
    header = f"📊 *Your usage* · last {s['days']} days · {view.generated_at:%H:%M} UTC"
    blocked = [] if view.quota.allowed else [escape_markdown(limit_reached_text(view.quota, view.zone, reset_hint=False))]
    return "\n".join([header, sr.code_block(lines), *blocked, *grant_lines(view), HINT])


def keyboard(user_id: str, quota: Quota | None = None) -> InlineKeyboardMarkup:
    buttons = [InlineKeyboardButton(text="🔄 Refresh", callback_data=REFRESH)]
    if quota is not None and notices.can_ask(user_id, quota):
        buttons.insert(0, notices.ASK_BUTTON)
    if quota is not None and quota.can_reset:
        buttons.insert(0, notices.RESET_BUTTON)
    return InlineKeyboardMarkup(inline_keyboard=[[b] for b in buttons])


async def usage_page(user_id: str) -> tuple[str, InlineKeyboardMarkup]:
    try:
        view = await collect(user_id)
        return render(view), keyboard(user_id, view.quota)
    except Exception as e:  # noqa: BLE001 - the Refresh button stays, so this is not a dead end
        logger.error("Collecting the usage of %s failed: %s", user_id, content_log.error(e))
        return ERROR_TEXT, keyboard(user_id)


# ---- limit resets ---------------------------------------------------------------
async def ask_reset(message: Message, user_id: str) -> None:
    """The question before a limit reset is spent; the usage page when there is nothing to reset."""
    quota = await asyncio.to_thread(get_quota, user_id)
    if not quota.can_reset:
        await edit_md(message, *await usage_page(user_id))
        return
    left = quota.resets - 1
    await edit_md(
        message,
        "🎟 *Use a limit reset?*\n\n"
        f"Your used actions go from *{quota.used:,}* of {quota.limit:,} back to *0*. "
        f"You will have {plural(left, 'limit reset') if left else 'no limit resets'} left.",
        InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="✅ Reset my limit", callback_data=f"{RESET_YES}{quota.resets}"),
            InlineKeyboardButton(text="✖️ Not now", callback_data=REFRESH),
        ]]),
    )


async def use_reset(message: Message, user_id: str, expected_left: int) -> None:
    quota = await asyncio.to_thread(get_quota, user_id)  # a budget may be used up since the question was asked
    done = quota.can_reset and await asyncio.to_thread(_tracker().use_reset, user_id, expected_left, LIMIT_WINDOW_DAYS)
    if done:
        logger.info("%s used a limit reset", user_id)
    text, markup = await usage_page(user_id)
    await edit_md(message, f"✅ *Your limit was reset.*\n\n{text}" if done else text, markup)


# ---- asking for more --------------------------------------------------------------
async def ask_for_more(bot: Bot, user_id: str) -> str:
    """Send the admin the user's request; returns what to tell the user (an alert, 200 characters)."""
    from bot.handlers import grants_ui  # imports stats

    quota = await asyncio.to_thread(get_quota, user_id)
    if quota.allowed:
        return "Nothing is used up right now. You can go on."
    if not notices.can_ask(user_id, quota):
        return limit_reached_text(quota, await asyncio.to_thread(user_zone, user_id))
    key = f"ask:{user_id}"
    if not await asyncio.to_thread(_tracker().claim_notice, key, ASK_HOURS):
        return "You have already asked. The admin gets one request a day from you."
    sent = False
    try:
        sent = await grants_ui.send_request(bot, user_id, quota)
    finally:
        if not sent:
            await asyncio.to_thread(_tracker().clear_notice, key)
    if not sent:
        return "❌ Your request did not reach the admin. Try again later."
    logger.info("%s asked the admin for more: %s used up", user_id, quota.blocked_by)
    return "🙋 The admin got your request. You'll get a message with the answer."


# ---- handlers -----------------------------------------------------------------
@router.message(F.text, Command("usage"))
async def usage_command(message: Message, user_id: str) -> None:
    await answer_md(message, *await usage_page(user_id))


@router.callback_query(F.data.startswith("usage_"))
async def usage_button(callback: CallbackQuery, user_id: str) -> None:
    """🔄 Refresh and the limit-reset buttons edit the message they are on; 📊 My limits (under a
    notification, which stays) sends the page as a new message; 🙋 Ask for more answers with an alert."""
    data = callback.data or ""
    asked = await ask_for_more(callback.bot, user_id) if data == ASK and callback.bot is not None else None
    try:
        await callback.answer(asked, show_alert=bool(asked))
    except Exception as e:  # noqa: BLE001 - an old query; the rest still happens
        logger.debug("Could not answer the usage button: %s", content_log.error(e))
        if asked and isinstance(callback.message, Message):
            await callback.message.answer(asked)
    if data == ASK or not isinstance(callback.message, Message):
        return
    message = callback.message
    if data == REFRESH:
        await edit_md(message, *await usage_page(user_id))
    elif data == SHOW:
        await answer_md(message, *await usage_page(user_id))
    elif data == RESET:
        await ask_reset(message, user_id)
    elif data.startswith(RESET_YES) and data[len(RESET_YES):].isdigit():
        await use_reset(message, user_id, int(data[len(RESET_YES):]))
    else:
        logger.warning("Unknown usage callback from %s: %r", user_id, data)
