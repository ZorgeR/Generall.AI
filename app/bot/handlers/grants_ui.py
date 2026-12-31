"""What the admin gives users on top of their limits (bonus actions, limit resets, a larger budget) and the
budget of the whole bot (``grant_*`` buttons).

Reached from ``/stats``: "🎁 Add Bonus", "🎟 Limit Resets" and "💵 Budget" on a user's page, "💵 Bot budget"
and "🎟 Limit resets for everyone" on the main page. Admin-only through the router's middleware, like
``stats_ui``.

A bonus is one tap on an amount: the user gets it and is told at once. Limit resets are a short
form edited in place: how many, valid until when (a preset or a typed date), the message for the
users (the admin's next text, sent on exactly as written, formatting included), then a preview of
what users will read and a last confirmation. ``bot.broadcast`` does the sending.

Callback data: ``grant_bonus_<uid>``, ``grant_resets_<uid|all>`` and ``grant_budget_<uid>`` open a page;
``grant_setbudget_<uid>_<usd|default>`` sets an amount (0 = unlimited);
``grant_total`` opens the bot's budget, ``grant_total_<day|user>`` the amounts for every day or each user,
``grant_settotal_<day|user>_<usd|default>`` sets one for good (``bot.spend``: no deploy needed) and
``grant_today_<YYYY-MM-DD>_<usd|usual>`` today's only;
``grant_<action>_<token>[_<value>]`` acts on it. Every page gets a new token, so a second tap on the
same button or a button of an older page does nothing. The form lives in memory: a restart or a
newly opened form ends it, and nothing was given before the confirmation.

Two messages reach the admin unasked, and their buttons keep working after a restart: a user's
request for more (``send_request``: ``grant_askadd_<uid>_<n>``, ``grant_askbudget_<uid>_<usd>``,
``grant_askno_<uid>``; each answer counts once per message, whatever is tapped twice, through
``stats_tracker.claim_notice``) and the warning that today's budget is nearly or all used up
(``bot.notices``: ``grant_day_<YYYY-MM-DD>_<usd>``, good for that UTC day only, 0 = no limit). A
budget is always an amount, never "more by", and the button of such a message never lowers one.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from aiogram import Bot, F, Router
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, MessageEntity

import content_log
from bot import broadcast, notices, spend, stats_report, timezones
from bot.auth import auth
from bot.handlers import stats_ui
from bot.jobs import user_zone
from bot.limits import LIMIT_WINDOW_DAYS, Quota, get_quota, plural
from bot.ui import answer_md, edit_md, escape_markdown
from stats import stats_tracker

logger = logging.getLogger(__name__)

router = Router(name="grants")

ALL = "all"
BONUS_AMOUNTS = (100, 250, 500, 1000)
REQUEST_AMOUNTS = (100, 250)  # on a user's request for more
BUDGETS = (5, 10, 25, 35, 50, 75, 100, 250)  # USD for 30 days, one user
RESET_COUNTS = (1, 2, 3, 5)
VALID_DAYS = (7, 14, 30, 90)
MAX_TEXT = 3500  # UTF-16 units, as Telegram counts; leaves room for the lines added below the message
INPUT_TIMEOUT = 600.0  # seconds the admin's next text goes to the form instead of the agent
STANDARD_TEXT = "🎁 A gift for you: your action limit can start over!"

EXPIRED = "This button is no longer active. Open the page again from /stats."
ASK_DATE = (
    "📅 *Valid until which date?*\n\n"
    "Send it as `2027-01-07` (until the end of that day) or `2027-01-07 18:00`, in {zone} time."
)
ASK_TEXT = (
    "✏️ *Send me the message for the users.*\n\n"
    "They get it exactly as you write it, formatting included. The number of resets and the date "
    "are added below it."
)


@dataclass
class Form:
    chat_id: int
    audience: str  # ALL or one user's id
    users: list[str]
    left_out: int = 0  # users without a limit: a reset would do nothing for them
    resets: int = 0
    expires_at: datetime | None = None
    text: str = ""
    entities: list[dict[str, Any]] = field(default_factory=list)
    token: str = ""
    waiting: str | None = None  # "date" or "text": what the admin's next text is
    deadline: float = 0.0  # time.monotonic()

    def wait_for(self, what: str) -> None:
        self.waiting, self.deadline = what, time.monotonic() + INPUT_TIMEOUT


_form: Form | None = None
_bonus_page: tuple[str, str] | None = None  # (token, user id) of the open bonus page


def reset() -> None:
    """Forget the open pages (tests)."""
    global _form, _bonus_page
    _form = _bonus_page = None


def _button(text: str, data: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text=text, callback_data=data)


def _back(audience: str) -> InlineKeyboardButton:
    if audience == ALL:
        return _button("📊 Back to Stats", "stats_back_main")
    return _button("⬅️ Back to User", f"stats_user_{audience}")


def _new_token() -> str:
    return uuid.uuid4().hex[:8]


def _form_keyboard(form: Form, rows: list[list[tuple[str, str, Any]]]) -> InlineKeyboardMarkup:
    """Rows of (label, action, value) for the form's next page, plus Cancel; older pages go dead."""
    form.token = _new_token()
    keyboard = [
        [_button(label, f"grant_{action}_{form.token}" + (f"_{value}" if value is not None else ""))
         for label, action, value in row]
        for row in rows
    ]
    keyboard.append([_button("✖️ Cancel", f"grant_cancel_{form.token}")])
    return InlineKeyboardMarkup(inline_keyboard=keyboard)


# ---- who gets something ---------------------------------------------------------
async def everyone() -> tuple[list[str], int]:
    """Every authorized user with a limit, and how many were left out because they have none.
    (With TELEGRAM_ALLOWED_ALL_USERS the allow-list does not know everyone; the stats do.)"""
    known = await asyncio.to_thread(stats_tracker.get_known_users)
    users = {
        uid for uid in auth.authorized | set(known)
        if auth.is_authorized(uid) and not auth.is_admin(uid) and uid.lstrip("-").isdigit()
    }
    unlimited = {uid for uid in users if known.get(uid) == 0}
    return sorted(users - unlimited), len(unlimited)


def _no_use(user_id: str, quota: Quota) -> str | None:
    """Why giving this user something would do nothing, or None."""
    if not auth.is_authorized(user_id):
        return "🚫 This user has no access to the bot."
    if not quota.limit:
        return "♾ This user has no limit, so there is nothing to add."
    return None


# ---- bonus ------------------------------------------------------------------------
async def show_bonus(message: Message, bot: Bot, user_id: str) -> None:
    global _bonus_page
    name = escape_markdown(await stats_ui.get_telegram_user_display_name(bot, user_id))
    quota = await asyncio.to_thread(get_quota, user_id)
    title = f"🎁 *Bonus* for {name}\n\n"  # the name outside the bold span: no escapes work inside one
    problem = _no_use(user_id, quota)
    if problem:
        await edit_md(message, title + problem, InlineKeyboardMarkup(inline_keyboard=[[_back(user_id)]]))
        return
    token = _new_token()
    _bonus_page = (token, user_id)
    buttons = [_button(f"+{n:,}", f"grant_give_{token}_{n}") for n in BONUS_AMOUNTS]
    await edit_md(
        message,
        f"{title}Used (30d): *{quota.used:,}* of *{quota.limit:,}*\nBonus left: *{quota.bonus_left:,}*\n\n"
        "Extra actions, used once the limit is used up. They do not expire. The user is told at once.",
        InlineKeyboardMarkup(inline_keyboard=[buttons[:2], buttons[2:], [_back(user_id)]]),
    )


def bonus_notice(amount: int, limit: int | None) -> str:
    return (
        f"🎁 You got a bonus: {amount:,} extra actions!\n\n"
        f"They are used once your limit ({limit:,} actions in {LIMIT_WINDOW_DAYS} days) is used up, "
        "and they do not expire."
    )


async def _tell(bot: Bot, user_id: str, text: str) -> str:
    """Send the user the good (or bad) news; returns what the admin reads about that."""
    outcome = await broadcast.deliver(bot, user_id, text)
    return {
        broadcast.SENT: "The user was notified.",
        broadcast.BLOCKED: "⚠️ The user blocked the bot and was not notified.",
    }.get(outcome, "⚠️ The notification could not be delivered; /usage shows it.")


async def _add_bonus(bot: Bot, user_id: str, amount: int, quota: Quota) -> str:
    await asyncio.to_thread(stats_tracker.add_bonus, user_id, amount)
    logger.info("Admin gave %s a bonus of %s actions", user_id, amount)
    return await _tell(bot, user_id, bonus_notice(amount, quota.limit))


async def give_bonus(message: Message, bot: Bot, user_id: str, amount: int) -> None:
    quota = await asyncio.to_thread(get_quota, user_id)
    if _no_use(user_id, quota):  # blocked or made unlimited while the page was open
        await show_bonus(message, bot, user_id)
        return
    told = await _add_bonus(bot, user_id, amount, quota)
    name = escape_markdown(await stats_ui.get_telegram_user_display_name(bot, user_id))
    await edit_md(message, f"✅ *+{amount:,} actions* for {name}\n{told}",
                  InlineKeyboardMarkup(inline_keyboard=[[_back(user_id)]]))


# ---- the budget in dollars ------------------------------------------------------------------
def _amount(budget: float | None, none: str = "no limit") -> str:
    return none if budget is None else spend.usd(budget)


def _presets(amounts: tuple[int, ...], prefix: str) -> list[list[InlineKeyboardButton]]:
    buttons = [_button(f"${n}", f"{prefix}_{n}") for n in amounts]
    return [buttons[i:i + 4] for i in range(0, len(buttons), 4)]


async def show_budget(message: Message, bot: Bot, user_id: str) -> None:
    name = escape_markdown(await stats_ui.get_telegram_user_display_name(bot, user_id))
    quota = await asyncio.to_thread(get_quota, user_id)
    title = f"💵 *Budget* for {name}\n\n"
    if auth.is_admin(user_id):
        await edit_md(message, f"{title}♾ The admin has no budget.", InlineKeyboardMarkup(inline_keyboard=[[_back(user_id)]]))
        return
    now = "Unlimited" if quota.budget_usd is None else spend.usd(quota.budget_usd)
    if quota.budget_is_default:
        now += " (default)"
    default = _amount(await asyncio.to_thread(spend.default_budget, spend.USER), "unlimited")
    await edit_md(
        message,
        f"{title}Current budget: *{now}*\nSpent ({LIMIT_WINDOW_DAYS}d): *{spend.usd(quota.spent_usd)}*\n\n"
        f"What this user's messages and tools may cost in {LIMIT_WINDOW_DAYS} days:",
        InlineKeyboardMarkup(inline_keyboard=[
            *_presets(BUDGETS, f"grant_setbudget_{user_id}"),
            [_button("♾ Unlimited", f"grant_setbudget_{user_id}_0"), _button(f"Default ({default})", f"grant_setbudget_{user_id}_default")],
            [_back(user_id)],
        ]),
    )


async def set_budget(message: Message, bot: Bot, user_id: str, value: str) -> None:
    """A preset of the budget page. A user who was waiting for it is told that they can go on."""
    before = await asyncio.to_thread(get_quota, user_id)
    changed = await asyncio.to_thread(stats_tracker.set_user_budget, user_id, None if value == "default" else float(value))
    logger.info("Admin set the budget of %s to %s", user_id, value)
    after = await asyncio.to_thread(get_quota, user_id)
    if changed and before.budget_reached and not after.budget_reached and auth.is_authorized(user_id):
        await broadcast.deliver(bot, user_id, budget_notice(after))
    await stats_ui.show_user_stats(message, bot, user_id)


# ---- a user asks for more ---------------------------------------------------------------
def _larger_budget(quota: Quota) -> float:
    """Twice the budget, or as many times that as it takes to be above what is spent already."""
    amount = (quota.budget_usd or 0) * 2
    while 0 < amount <= quota.spent_usd:
        amount *= 2
    return round(amount, 2)


def _request_keyboard(user_id: str, quota: Quota, *, answered: bool = False) -> InlineKeyboardMarkup:
    """Only what helps this user: actions do not help someone whose budget is used up."""
    rows = []
    if quota.limit and not quota.actions_left:
        rows.append([_button(f"+{n:,} actions", f"grant_askadd_{user_id}_{n}") for n in REQUEST_AMOUNTS])
    if quota.budget_reached:
        amount = _larger_budget(quota)
        rows.append([_button(f"💵 Budget {spend.usd(amount)}", f"grant_askbudget_{user_id}_{amount:g}")])
    rows.append([_button("👤 Open", f"stats_user_{user_id}")])
    if not answered:
        rows[-1].append(_button("✖️ Not now", f"grant_askno_{user_id}"))
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def send_request(bot: Bot, user_id: str, quota: Quota) -> bool:
    """"🙋 Ask for more" (``usage_ui``): one message to the admin with buttons that give it."""
    name = await stats_ui.get_telegram_user_display_name(bot, user_id)
    used_up = [what for what, reached in (("actions", quota.limit and not quota.actions_left), ("budget", quota.budget_reached)) if reached]
    lines = [
        f"🙋 {name} asks for more" + ("" if name == user_id else f" (id {user_id})"),
        "",
        f"Actions: {quota.used:,} of {quota.limit:,} in {LIMIT_WINDOW_DAYS} days" if quota.limit else "Actions: no limit",
        f"Spent: {spend.usd(quota.spent_usd)}" + (f" of {spend.usd(quota.budget_usd)}" if quota.budget_usd is not None else ", no limit"),
        f"Used up: {' and '.join(used_up)}",
    ]
    if quota.frees_at is not None:
        zone = await asyncio.to_thread(user_zone, str(auth.admin_id))
        lines.append(f"Without help they can go on from {timezones.format_local(quota.frees_at, zone)}")
    outcome = await broadcast.deliver(bot, str(auth.admin_id), "\n".join(lines), reply_markup=_request_keyboard(user_id, quota))
    return outcome == broadcast.SENT


async def _show_result(message: Message, result: str, markup: InlineKeyboardMarkup | None) -> None:
    """The message keeps what it said (plain text) and gets the outcome below."""
    await edit_md(message, escape_markdown(f"{message.text or ''}\n\n{result}".strip()), markup)


def budget_notice(quota: Quota) -> str:
    text = "💵 Your budget is now unlimited."
    if quota.budget_usd is not None:
        text = (f"💵 Your budget is now {spend.usd(quota.budget_usd)} for {LIMIT_WINDOW_DAYS} days, "
                f"{spend.usd(quota.spent_usd)} of it used.")
    return text + (" You can go on." if quota.allowed else "")


async def _give_budget(bot: Bot, user_id: str, amount: float, quota: Quota) -> str:
    if quota.budget_usd is None or quota.budget_usd >= amount:  # changed meanwhile
        result = f"The budget is already {'unlimited' if quota.budget_usd is None else spend.usd(quota.budget_usd)}."
        # on the user's page: they were told then. For each user: nobody was, and this one is waiting for an answer
        return f"{result} {await _tell(bot, user_id, budget_notice(quota))}" if quota.budget_is_default else result
    await asyncio.to_thread(stats_tracker.set_user_budget, user_id, amount)
    logger.info("Admin set the budget of %s to %s", user_id, spend.usd(amount))
    return f"✅ Budget {spend.usd(amount)}. {await _tell(bot, user_id, budget_notice(await asyncio.to_thread(get_quota, user_id)))}"


async def _refuse(bot: Bot, user_id: str, quota: Quota) -> str:
    text = "🙋 The admin can't give you more right now."
    if quota.frees_at is not None:
        text += f" You can go on from {timezones.format_local(quota.frees_at, await asyncio.to_thread(user_zone, user_id))}."
    return f"✖️ Not now. {await _tell(bot, user_id, text)}"


async def answer_request(callback: CallbackQuery, message: Message, bot: Bot, action: str, user_id: str, value: str) -> None:
    kinds = {"askadd": ("actions",), "askbudget": ("budget",)}.get(action, ("actions", "budget"))
    keys = [f"answered:{message.chat.id}:{message.message_id}:{kind}" for kind in kinds]
    claimed = [key for key in keys if await asyncio.to_thread(stats_tracker.claim_notice, key)]
    if len(claimed) < len(keys):
        for key in claimed:
            await asyncio.to_thread(stats_tracker.clear_notice, key)
        await _answer(callback, "You have already answered this request.")
        return
    await _answer(callback)
    try:
        quota = await asyncio.to_thread(get_quota, user_id)
        if not auth.is_authorized(user_id):
            result = "🚫 This user has no access to the bot."
        elif action == "askno":
            result = await _refuse(bot, user_id, quota)
        elif action == "askbudget":
            result = await _give_budget(bot, user_id, float(value), quota)
        elif not quota.limit:
            result = "♾ This user has no action limit any more."
        else:
            result = f"✅ +{int(value):,} actions. {await _add_bonus(bot, user_id, int(value), quota)}"
    except Exception as e:  # noqa: BLE001
        logger.error("Could not answer the request of %s: %s", user_id, content_log.error(e))
        for key in claimed:
            await asyncio.to_thread(stats_tracker.clear_notice, key)
        await message.answer("❌ That did not work. Please try again.")
        return
    if action != "askno":
        quota = await asyncio.to_thread(get_quota, user_id)
        if action == "askbudget" and quota.budget_reached:  # more was spent meanwhile: the larger budget offered now counts
            await asyncio.to_thread(stats_tracker.clear_notice, keys[0])
    markup = InlineKeyboardMarkup(inline_keyboard=[[_button("👤 Open", f"stats_user_{user_id}")]])
    await _show_result(message, result, markup if action == "askno" else _request_keyboard(user_id, quota, answered=True))


# ---- the bot's budget: everyone together ------------------------------------------------------
def _raise_today(day: str, amount: float) -> str:
    """Give today more (0 = no limit), never less; what to say about it. Blocking."""
    now = spend.day_budget()
    if now is None or 0 < amount <= now:
        return f"Today's budget is already {'without a limit' if now is None else spend.usd(now)}."
    stats_tracker.set_day_budget(day, amount)
    logger.info("Admin set the budget of %s to %s", day, _amount(amount or None))
    result = f"✅ Today's budget is now {spend.usd(amount)}." if amount else "✅ No limit today."
    return f"{result} Tomorrow the usual one applies again."


async def _is_over(callback: CallbackQuery, day: str) -> bool:
    if day == spend.today():
        return False
    await _answer(callback, f"This was for {day} (UTC). A new day has begun, with its own budget.")
    return True


async def set_day_budget(callback: CallbackQuery, message: Message, bot: Bot, day: str, amount: float) -> None:
    """A button under an alert (``bot.notices``)."""
    if await _is_over(callback, day):
        return
    await _answer(callback)
    result = await asyncio.to_thread(_raise_today, day, amount)
    await _show_result(message, result, InlineKeyboardMarkup(inline_keyboard=[[notices.TOTAL_BUTTON]]))
    notices.watch_day_budget(bot)  # already spent more than the new amount: say so, with larger ones to choose from


def _total_page() -> tuple[str, InlineKeyboardMarkup]:
    """What the bot may cost, now and for good. Blocking."""
    today, usual, each = spend.day_budget(), spend.default_budget(spend.DAY), spend.default_budget(spend.USER)
    spent = stats_tracker.get_spend_today() + spend.pending()
    today_only = today != usual

    def note(kind: str) -> str:
        return " (default)" if stats_tracker.get_default_budget(kind) is None else ""

    lines = [
        "💵 *Bot budget*",
        "",
        f"Today: *{spend.usd(spent)}* of *{_amount(today)}*" + (" (today only)" if today_only else ""),
    ]
    if today is not None:
        lines.append(f"`{stats_report.meter(spent, today)}`" + (" ⛔ used up" if spent >= today else ""))
    lines += [
        f"Every day: *{_amount(usual)}*{note(spend.DAY)}",
        f"Each user: *{_amount(each)}*" + (f" for {LIMIT_WINDOW_DAYS} days" if each is not None else "") + note(spend.USER),
        "",
        "Today and every day count everyone together, you included. A day begins at 00:00 UTC. "
        "Changes work at once and stay after a deploy.",
    ]
    rows = [] if today is None else notices.day_buttons(today, spent, "today")
    if today_only:
        rows.append([_button(f"↩️ Today as every day ({_amount(usual)})", f"grant_today_{spend.today()}_usual")])
    rows += [
        [_button("📅 Every day", f"grant_total_{spend.DAY}"), _button("👤 Each user", f"grant_total_{spend.USER}")],
        [_back(ALL)],
    ]
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


async def show_total(message: Message, result: str = "") -> None:
    text, markup = await asyncio.to_thread(_total_page)
    await edit_md(message, f"{result}\n\n{text}" if result else text, markup)


async def show_total_amounts(message: Message, kind: str) -> None:
    """The amounts to choose from, for every day or each user."""
    now, server = await asyncio.to_thread(spend.default_budget, kind), spend.server_budget(kind)
    if kind == spend.DAY:
        title, amounts, name = "📅 *Budget for every day*", notices.DAY_BUDGETS, "DAILY_BUDGET_USD"
        what = "What everyone together may cost in one day (UTC), from today on. If you gave today a larger amount, today keeps it."
    else:
        title, amounts, name = "👤 *Budget for each user*", BUDGETS, "USER_BUDGET_USD"
        what = f"What one user may cost in {LIMIT_WINDOW_DAYS} days. Users with a budget of their own keep it."
    await edit_md(
        message,
        f"{title}\n\nNow: *{_amount(now)}*\n\n{what}\n\nThe default is `{name}` from the server. It counts until you choose an amount here.",
        InlineKeyboardMarkup(inline_keyboard=[
            *_presets(amounts, f"grant_settotal_{kind}"),
            [_button("♾ No limit", f"grant_settotal_{kind}_0"), _button(f"Default ({_amount(server)})", f"grant_settotal_{kind}_default")],
            [_button("⬅️ Back", "grant_total")],
        ]),
    )


async def set_total(message: Message, bot: Bot, kind: str, value: str) -> None:
    """An amount for good: it is in ``stats.db`` and counts from this moment on."""
    await asyncio.to_thread(stats_tracker.set_default_budget, kind, None if value == "default" else float(value))
    now = _amount(await asyncio.to_thread(spend.default_budget, kind))
    logger.info("Admin set the budget of %s to %s", "every day" if kind == spend.DAY else "each user", now)
    await show_total(message, f"✅ {'Every day' if kind == spend.DAY else 'Each user'}: {now}.")
    if kind == spend.DAY:
        notices.watch_day_budget(bot)


async def set_today(callback: CallbackQuery, message: Message, bot: Bot, day: str, value: str) -> None:
    """Today's buttons of the page: more for today only, or back to the budget of every day."""
    over = await _is_over(callback, day)
    result = ""
    if not over:
        await _answer(callback)
        if value == "usual":
            await asyncio.to_thread(stats_tracker.set_day_budget, day, None)
            logger.info("Admin set the budget of %s back to that of every day", day)
        else:
            result = await asyncio.to_thread(_raise_today, day, float(value))
    await show_total(message, result)
    notices.watch_day_budget(bot)


# ---- limit resets: the form ---------------------------------------------------------
async def start_form(message: Message, bot: Bot, audience: str) -> None:
    global _form
    if audience == ALL:
        users, left_out = await everyone()
        title = "🎟 *Limit resets for everyone*"
        problem = None if users else "There is no user with a limit yet."
        who = f"{plural(len(users), 'user')} will get them"
        who += f" ({left_out:,} without a limit left out)." if left_out else "."
    else:
        name = escape_markdown(await stats_ui.get_telegram_user_display_name(bot, audience))
        users, left_out = [audience], 0
        title = f"🎟 *Limit resets* for {name}"
        quota = await asyncio.to_thread(get_quota, audience)
        problem = _no_use(audience, quota)
        who = f"Used (30d): *{quota.used:,}* of *{quota.limit or 0:,}*\nResets left: *{quota.resets:,}*"
    if problem:
        await edit_md(message, f"{title}\n\n{problem}", InlineKeyboardMarkup(inline_keyboard=[[_back(audience)]]))
        return
    _form = form = Form(chat_id=message.chat.id, audience=audience, users=users, left_out=left_out)
    await edit_md(
        message,
        f"{title}\n\n{who}\n\nA reset sets a user's used actions back to 0. They use it when they need it.\n\n"
        "How many per user?",
        _form_keyboard(form, [[(str(n), "count", n) for n in RESET_COUNTS]]),
    )


async def ask_expiry(message: Message, form: Form) -> None:
    form.waiting = None
    await edit_md(message, f"🎟 {plural(form.resets, 'reset')} per user.\n\n*How long are they valid?*", _form_keyboard(form, [
        [(f"{d} days", "days", d) for d in VALID_DAYS[:2]],
        [(f"{d} days", "days", d) for d in VALID_DAYS[2:]],
        [("📅 Pick a date", "date", None), ("♾ No expiry", "days", 0)],
    ]))


def end_of_day(days: int, zone) -> datetime:
    """23:59 of the day ``days`` days from today in ``zone``, as UTC."""
    day = (timezones.now_local(zone) + timedelta(days=days)).date()
    return timezones.to_utc(f"{day.isoformat()} 23:59", zone)


def parse_date(text: str, zone) -> datetime:
    """The typed expiry as UTC; a date without a time means the end of that day. ValueError with
    a message for the admin when it is not a date or already over."""
    text = text.strip()
    try:
        moment = timezones.to_utc(text if ":" in text else f"{text} 23:59", zone)
    except (ValueError, OverflowError):
        raise ValueError("That is not a date I understand. Send it like 2027-01-07 or 2027-01-07 18:00.") from None
    if moment <= datetime.now(timezone.utc):
        raise ValueError("That is already over. Send a date in the future.")
    return moment


def _text_page(form: Form) -> tuple[str, InlineKeyboardMarkup]:
    form.wait_for("text")
    until = escape_markdown(broadcast.valid_until(form.expires_at, user_zone(str(form.chat_id))))
    return (
        f"🎟 {plural(form.resets, 'reset')} per user, {until}.\n\n{ASK_TEXT}",
        _form_keyboard(form, [[("Use the standard text", "standard", None)]]),
    )


async def show_preview(message: Message, bot: Bot, form: Form) -> None:
    """The notification as the users will read it, then the confirmation below it."""
    form.waiting = None
    zone = user_zone(str(form.chat_id))
    keyboard = _form_keyboard(form, [
        [(f"✅ Give and notify {plural(len(form.users), 'user')}", "send", None)],
        [("✏️ Change the text", "retext", None)],
    ])
    preview = broadcast.reset_notice(form.text, form.resets, form.expires_at, zone)
    entities = [MessageEntity.model_validate(e) for e in form.entities]
    if await broadcast.deliver(bot, str(form.chat_id), preview, entities=entities, reply_markup=None) != broadcast.SENT:
        await answer_md(message, "❌ Telegram refused this message.")
        await answer_md(message, *_text_page(form))
        return
    lines = ["☝️ *This is what they will read.* The date is shown in each user's own time zone."]
    if form.audience == ALL:
        lines.append(f"\nMessages go out one by one, at most {broadcast.PER_SECOND} per second, to stay within Telegram's limits.")
        last = await asyncio.to_thread(stats_tracker.last_campaign_to_all)
        if last:
            at = escape_markdown(timezones.format_local(datetime.fromisoformat(last), zone))
            lines.append(f"\n⚠️ Everyone last got limit resets on {at}.")
    await answer_md(message, "\n".join(lines), keyboard)


async def send(message: Message, bot: Bot, form: Form) -> None:
    """Give the resets and start the notifications; the page becomes their progress report."""
    users = [uid for uid in form.users if auth.is_authorized(uid)]
    try:
        campaign_id = await asyncio.to_thread(
            stats_tracker.create_reset_campaign, users, audience=form.audience, resets=form.resets,
            expires_at=form.expires_at.isoformat() if form.expires_at else None, text=form.text,
            entities=form.entities, report_chat_id=message.chat.id, report_message_id=message.message_id,
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Could not store the limit resets: %s", content_log.error(e))
        await edit_md(message, "❌ Could not save the limit resets. Nobody got anything; please try again.",
                      InlineKeyboardMarkup(inline_keyboard=[[_back(form.audience)]]))
        return
    logger.info("Admin gave %s limit reset(s) to %s user(s), campaign %s", form.resets, len(users), campaign_id)
    await broadcast.show_report(bot, campaign_id)
    broadcast.kick(bot)


# ---- handlers -----------------------------------------------------------------------
async def _form_waits(message: Message) -> bool:
    """The admin's text belongs to the open form. Async on purpose: it reads state of the event loop."""
    return bool(_form and _form.waiting and message.chat.id == _form.chat_id and time.monotonic() < _form.deadline)


@router.message(F.text & ~F.text.startswith("/"), _form_waits)
async def form_text(message: Message, bot: Bot) -> None:
    form = _form
    if form is None or message.text is None:
        return
    if form.waiting == "date":
        try:
            form.expires_at = parse_date(message.text, user_zone(str(form.chat_id)))
        except ValueError as e:
            await message.answer(f"❌ {e}")
            return
        await answer_md(message, *_text_page(form))
        return
    length = len(message.text.encode("utf-16-le")) // 2
    if length > MAX_TEXT:
        await message.answer(f"❌ That is {length:,} characters; at most {MAX_TEXT:,} fit. Send a shorter text.")
        return
    form.text = message.text
    form.entities = [e.model_dump(mode="json", exclude_none=True) for e in message.entities or []]
    await show_preview(message, bot, form)


async def _answer(callback: CallbackQuery, text: str | None = None) -> None:
    try:
        await callback.answer(text, show_alert=bool(text))
    except Exception as e:  # noqa: BLE001 - the query may have expired
        logger.debug("Could not answer a grant button: %s", content_log.error(e))


@router.callback_query(F.data.startswith("grant_"))
async def grant_button(callback: CallbackQuery, bot: Bot) -> None:
    global _form, _bonus_page
    message = callback.message
    _, action, target, value = ((callback.data or "").split("_") + ["", "", ""])[:4]
    if not isinstance(message, Message):
        await _answer(callback, EXPIRED)
        return

    if action == "bonus":
        await _answer(callback)
        await show_bonus(message, bot, target)
        return
    if action == "resets":
        await _answer(callback)
        await start_form(message, bot, target)
        return
    if action == "budget":
        await _answer(callback)
        await show_budget(message, bot, target)
        return
    if action == "setbudget":
        await _answer(callback)
        await set_budget(message, bot, target, value)
        return
    if action in ("askadd", "askbudget", "askno"):
        await answer_request(callback, message, bot, action, target, value)
        return
    if action == "day":
        await set_day_budget(callback, message, bot, target, float(value))
        return
    if action == "today":
        await set_today(callback, message, bot, target, value)
        return
    if action == "total":
        await _answer(callback)
        await (show_total_amounts(message, target) if target else show_total(message))
        return
    if action == "settotal":
        await _answer(callback)
        await set_total(message, bot, target, value)
        return

    # From here on the button belongs to one page. Its token is taken before the first await, so
    # of two quick taps only one counts.
    if action == "give" and _bonus_page is not None and _bonus_page[0] == target:
        user_id, _bonus_page = _bonus_page[1], None
        await _answer(callback)
        await give_bonus(message, bot, user_id, int(value))
        return
    form = _form
    if action == "give" or form is None or form.token != target:
        await _answer(callback, EXPIRED)
        return
    form.token = ""
    if action in ("send", "cancel"):
        _form = None
    await _answer(callback)

    if action == "count":
        form.resets = int(value)
        await ask_expiry(message, form)
    elif action == "days":
        form.expires_at = end_of_day(int(value), user_zone(str(form.chat_id))) if int(value) else None
        await edit_md(message, *_text_page(form))
    elif action == "date":
        form.wait_for("date")
        zone = escape_markdown(timezones.zone_name(user_zone(str(form.chat_id))))
        await edit_md(message, ASK_DATE.format(zone=zone), _form_keyboard(form, []))
    elif action == "retext":
        await edit_md(message, *_text_page(form))
    elif action == "standard":
        form.text, form.entities = STANDARD_TEXT, []
        await edit_md(message, "✏️ Standard text chosen.")
        await show_preview(message, bot, form)
    elif action == "send":
        await send(message, bot, form)
    elif action == "cancel":
        if form.audience == ALL:
            await stats_ui.show_main_stats(message, bot)
        else:
            await stats_ui.show_user_stats(message, bot, form.audience)
