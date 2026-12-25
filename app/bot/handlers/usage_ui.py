"""``/usage``: the user's own usage. Router on ``ui`` (auth, no quota).

One legacy-Markdown message (``bot.ui.answer_md``, plain fallback): a header, a monospace block
whose lines stay within ``stats_report.LINE_WIDTH`` so a phone does not wrap them, how long the
user's limit resets are valid, and a hint that the Fast preset lowers cost. "🔄 Refresh"
(``usage_refresh``) collects again and edits the message in place. The admin sees their own numbers
like everyone else.

"🎟 Use a limit reset" (``usage_reset``, also under the "limit reached" answer) asks first;
``usage_resetyes_<left>`` spends one, but only while the user still has exactly ``<left>``, so a
double tap costs one. ``usage_show`` (under the admin's notifications) sends the page as a new message.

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

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot import stats_report as sr
from bot import timezones
from bot.config import config
from bot.jobs import user_zone
from bot.limits import LIMIT_WINDOW_DAYS, Quota, get_quota, plural
from bot.ui import answer_md, edit_md, escape_markdown
from reminders_store import reminders_store

logger = logging.getLogger(__name__)

router = Router(name="usage")

DAYS = LIMIT_WINDOW_DAYS  # the quota window; the usage is shown for the same period
REFRESH = "usage_refresh"
SHOW = "usage_show"
RESET = "usage_reset"
RESET_YES = "usage_resetyes_"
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
    lines = [quota_line(view), ""] + sr.table(rows, "lr")
    lines = [sr.trim(line, sr.LINE_WIDTH) for line in lines]
    header = f"📊 *Your usage* · last {s['days']} days · {view.generated_at:%H:%M} UTC"
    return "\n".join([header, sr.code_block(lines), *grant_lines(view), HINT])


def keyboard(quota: Quota | None = None) -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(text="🔄 Refresh", callback_data=REFRESH)]]
    if quota is not None and quota.can_reset:
        rows.insert(0, [InlineKeyboardButton(text="🎟 Use a limit reset", callback_data=RESET)])
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def usage_page(user_id: str) -> tuple[str, InlineKeyboardMarkup]:
    try:
        view = await collect(user_id)
        return render(view), keyboard(view.quota)
    except Exception:  # noqa: BLE001 - the Refresh button stays, so this is not a dead end
        logger.exception("Collecting the usage of %s failed", user_id)
        return ERROR_TEXT, keyboard()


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
    done = await asyncio.to_thread(_tracker().use_reset, user_id, expected_left, LIMIT_WINDOW_DAYS)
    if done:
        logger.info("%s used a limit reset", user_id)
    text, markup = await usage_page(user_id)
    await edit_md(message, f"✅ *Your limit was reset.*\n\n{text}" if done else text, markup)


# ---- handlers -----------------------------------------------------------------
@router.message(F.text, Command("usage"))
async def usage_command(message: Message, user_id: str) -> None:
    await answer_md(message, *await usage_page(user_id))


@router.callback_query(F.data.startswith("usage_"))
async def usage_button(callback: CallbackQuery, user_id: str) -> None:
    """🔄 Refresh and the limit-reset buttons edit the message they are on; 📊 My limits (under a
    notification, which stays) sends the page as a new message."""
    try:
        await callback.answer()
    except Exception as e:  # noqa: BLE001 - an old query; the refresh still happens
        logger.debug("Could not answer the usage button: %s", e)
    if not isinstance(callback.message, Message):
        return
    message, data = callback.message, callback.data or ""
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
