"""What the admin gives users on top of their limit: bonus actions and limit resets (``grant_*`` buttons).

Reached from ``/stats``: "🎁 Add Bonus" and "🎟 Limit Resets" on a user's page, "🎟 Limit resets for
everyone" on the main page. Admin-only through the router's middleware, like ``stats_ui``.

A bonus is one tap on an amount: the user gets it and is told at once. Limit resets are a short
form edited in place: how many, valid until when (a preset or a typed date), the message for the
users (the admin's next text, sent on exactly as written, formatting included), then a preview of
what users will read and a last confirmation. ``bot.broadcast`` does the sending.

Callback data: ``grant_bonus_<uid>`` and ``grant_resets_<uid|all>`` open a page;
``grant_<action>_<token>[_<value>]`` acts on it. Every page gets a new token, so a second tap on the
same button or a button of an older page does nothing. The form lives in memory: a restart or a
newly opened form ends it, and nothing was given before the confirmation.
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

from bot import broadcast, timezones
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


async def give_bonus(message: Message, bot: Bot, user_id: str, amount: int) -> None:
    quota = await asyncio.to_thread(get_quota, user_id)
    if _no_use(user_id, quota):  # blocked or made unlimited while the page was open
        await show_bonus(message, bot, user_id)
        return
    await asyncio.to_thread(stats_tracker.add_bonus, user_id, amount)
    logger.info("Admin gave %s a bonus of %s actions", user_id, amount)
    outcome = await broadcast.deliver(bot, user_id, bonus_notice(amount, quota.limit))
    told = {
        broadcast.SENT: "The user was notified.",
        broadcast.BLOCKED: "⚠️ The user blocked the bot and was not notified.",
    }.get(outcome, "⚠️ The notification could not be delivered; /usage shows the bonus.")
    name = escape_markdown(await stats_ui.get_telegram_user_display_name(bot, user_id))
    await edit_md(message, f"✅ *+{amount:,} actions* for {name}\n{told}",
                  InlineKeyboardMarkup(inline_keyboard=[[_back(user_id)]]))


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
        f"{title}\n\n{who}\n\nA reset sets a user's used actions back to 0. They use it when they want.\n\n"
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
    except Exception:  # noqa: BLE001
        logger.exception("Could not store the limit resets")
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
        logger.debug("Could not answer a grant button: %s", e)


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
