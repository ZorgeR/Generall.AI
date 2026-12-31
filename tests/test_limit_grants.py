"""What the admin gives on top of the action limit: bonus actions and limit resets.

``stats.py`` (what counts against the limit), ``bot/limits.py``, ``bot/broadcast.py`` (the paced
sender and its outbox), ``bot/handlers/grants_ui.py`` (the admin's buttons and form), the user's
side in ``usage_ui`` and the "limit reached" answer of the middleware. Real SQLite in tmp_path.
"""
import asyncio
import importlib
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramNetworkError, TelegramRetryAfter
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, MessageEntity

from bot import broadcast, limits, runtime
from bot.auth import auth
from bot.handlers import grants_ui, middleware, stats_ui, usage_ui
from bot.limits import get_quota
from bot.settings import UserSettings

ADMIN, USER = "1", "42"


def iso(**delta) -> str:
    return (datetime.now(timezone.utc) + timedelta(**delta)).isoformat()


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """A fresh stats.db, an admin and one user; no real waiting between messages."""
    monkeypatch.chdir(tmp_path)
    import stats as stats_module

    importlib.reload(stats_module)
    monkeypatch.setattr(auth, "admin_id", ADMIN)
    monkeypatch.setattr(auth, "allow_all", False)
    monkeypatch.setattr(auth, "authorized", {USER})
    monkeypatch.setattr(auth, "blocked", set())
    monkeypatch.setattr(broadcast, "PER_SECOND", 100_000)
    monkeypatch.setattr(broadcast, "_task", None)
    grants_ui.reset()
    stats_ui._names.clear()
    yield
    grants_ui.reset()


@pytest.fixture
def tracker():
    import stats

    return stats.stats_tracker


def act(tracker, n, user_id=USER, **ago):
    """``n`` actions of the user, now or some time ago."""
    ts = (datetime.now(timezone.utc) - timedelta(**ago)).isoformat()
    with tracker._get_connection() as conn:
        conn.executemany("INSERT INTO stats_events (user_id, event_type, timestamp) VALUES (?, 'tool_used', ?)", [(user_id, ts)] * n)
        conn.commit()


def give_resets(tracker, users=(USER,), resets=1, expires_at=None, audience="all", text="Hi", entities=()):
    return tracker.create_reset_campaign(
        list(users), audience=audience, resets=resets, expires_at=expires_at, text=text, entities=list(entities),
        report_chat_id=int(ADMIN), report_message_id=5)


# ---- the quota --------------------------------------------------------------------
def test_an_existing_database_gets_the_new_column_and_keeps_its_rows(tmp_path, monkeypatch):
    (tmp_path / "old" / "data").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "old")
    with sqlite3.connect("data/stats.db") as conn:
        conn.execute("CREATE TABLE stats_events (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, "
                     "event_type TEXT NOT NULL, event_subtype TEXT, extra_data TEXT, timestamp TEXT NOT NULL)")
        conn.execute("INSERT INTO stats_events (user_id, event_type, timestamp) VALUES (?, 'tool_used', ?)", (USER, iso()))
    import stats as stats_module

    importlib.reload(stats_module)
    importlib.reload(stats_module)  # a second start changes nothing
    assert get_quota(USER).used == 1


def test_limit_without_extras(tracker):
    act(tracker, 49)
    act(tracker, 30, days=31)  # outside the window
    quota = limits.admit(USER)
    assert (quota.allowed, quota.used, quota.limit) == (True, 49, 50)
    act(tracker, 1)
    quota = get_quota(USER)
    assert not quota.allowed and quota.used == quota.limit == 50 and (quota.bonus_left, quota.resets) == (0, 0)
    assert "50/50" in limits.limit_reached_text(quota) and "go on from" in limits.limit_reached_text(quota)


def test_a_bonus_is_spent_after_the_limit_and_never_counts_again(tracker):
    tracker.add_bonus(USER, 100)
    act(tracker, 50)
    quota = get_quota(USER)
    assert quota.allowed and (quota.used, quota.bonus_left, quota.bonus_total) == (50, 100, 100)  # untouched so far
    act(tracker, 30)
    quota = get_quota(USER)
    assert quota.allowed and (quota.used, quota.bonus_left) == (50, 70)
    assert get_quota(USER) == quota  # looking again charges nothing
    assert "bonus 70 left" in limits.usage_line(USER, 50)
    act(tracker, 75)  # a long turn may end past the bonus, like past the limit
    quota = get_quota(USER)
    assert not quota.allowed and (quota.used, quota.bonus_left, quota.bonus_total) == (55, 0, 0)


def test_a_bonus_is_whole_however_far_over_the_limit_the_user_was(tracker):
    act(tracker, 80, minutes=1)
    assert not get_quota(USER).allowed
    tracker.add_bonus(USER, 100)
    assert get_quota(USER).bonus_left == 100 and get_quota(USER).allowed
    act(tracker, 5)
    quota = get_quota(USER)
    assert (quota.used, quota.bonus_left) == (80, 95)


def test_bonuses_add_up_and_the_oldest_is_spent_first(tracker):
    tracker.add_bonus(USER, 100)
    tracker.add_bonus(USER, 250)
    act(tracker, 50 + 120)
    quota = get_quota(USER)
    assert (quota.used, quota.bonus_left, quota.bonus_total) == (50, 230, 250)


def test_a_reset_starts_the_count_over_and_keeps_the_bonus(tracker):
    act(tracker, 60, minutes=1)
    tracker.add_bonus(USER, 100)
    give_resets(tracker, resets=2)
    quota = get_quota(USER)
    assert quota.resets == 2 and quota.can_reset
    assert tracker.use_reset(USER, 2) is True
    quota = get_quota(USER)
    assert (quota.used, quota.resets, quota.bonus_left) == (0, 1, 100) and quota.allowed and not quota.can_reset
    act(tracker, 3)
    assert get_quota(USER).used == 3
    assert get_quota("7").used == 0


def test_a_reset_is_never_wasted(tracker):
    give_resets(tracker, resets=2)
    assert tracker.use_reset(USER, 2) is False  # nothing used yet
    act(tracker, 10, minutes=1)
    assert tracker.use_reset(USER, 2) is True
    act(tracker, 1)  # a running turn goes on
    assert tracker.use_reset(USER, 2) is False  # the second tap of a double tap still says 2
    assert get_quota(USER).resets == 1
    assert tracker.use_reset("7", 0) is False


def test_expired_resets_are_gone_and_the_soonest_is_spent_first(tracker):
    act(tracker, 10, minutes=1)
    give_resets(tracker, expires_at=None)
    give_resets(tracker, expires_at=iso(days=9))
    give_resets(tracker, expires_at=iso(days=2))
    give_resets(tracker, expires_at=iso(seconds=-1), resets=5)
    quota = get_quota(USER)
    assert [t.left for t in quota.tickets] == [1, 1, 1]
    assert quota.tickets[0].expires_at < quota.tickets[1].expires_at and quota.tickets[2].expires_at is None
    assert tracker.use_reset(USER, 3) is True
    left = get_quota(USER).tickets
    assert len(left) == 2 and left[0].expires_at == quota.tickets[1].expires_at


def test_the_admin_and_unlimited_users_are_never_blocked(tracker):
    act(tracker, 500)
    tracker.set_user_limit(USER, 0)
    for user_id, used in ((USER, 500), (ADMIN, 0)):
        quota = limits.admit(user_id)
        assert (quota.allowed, quota.used, quota.limit) == (True, used, None)


# ---- sending ----------------------------------------------------------------------
class FakeBot:
    """send_message per chat id: an exception, a list of outcomes for the tries in order, or fine."""

    def __init__(self, outcomes=None):
        self.outcomes = {k: list(v) if isinstance(v, list) else [v] for k, v in (outcomes or {}).items()}
        self.sent: list[dict] = []
        self.edits: list[dict] = []
        self.get_chat = AsyncMock(return_value=SimpleNamespace(username="bob_b", first_name=None, last_name=None, title=None))

    async def send_message(self, **kw):
        waiting = self.outcomes.get(kw["chat_id"])
        outcome = waiting.pop(0) if waiting else None
        if outcome is not None:
            raise outcome
        self.sent.append(kw)

    async def edit_message_text(self, **kw):
        self.edits.append(kw)

    def to(self, user_id):
        return [m["text"] for m in self.sent if m["chat_id"] == int(user_id)]


def error(cls, text="Bad Request", **kw):
    return cls(method=SendMessage(chat_id=1, text="x"), message=text, **kw)


@pytest.fixture
def slept(monkeypatch):
    """Sleeps of the sender, recorded instead of waited."""
    seconds: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(delay):
        seconds.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(broadcast, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": sleep}))
    return seconds


async def finish():
    if broadcast._task is not None:
        await asyncio.wait_for(asyncio.shield(broadcast._task), 20)


async def test_everyone_is_told_once_and_the_admin_gets_the_result(tracker, monkeypatch, slept):
    users = [str(n) for n in range(100, 220)]
    monkeypatch.setattr(auth, "authorized", set(users))
    give_resets(tracker, users, resets=2, expires_at="2099-01-07T22:59:00+00:00", text="Happy New Year!")
    UserSettings("100").set("timezone", "America/New_York", "name")
    bot = FakeBot({101: error(TelegramForbiddenError), 102: error(TelegramBadRequest, "Bad Request: chat not found")})
    broadcast.kick(bot)
    broadcast.kick(bot)  # never a second sender next to the first
    await finish()
    assert len(bot.sent) == 118 and len({m["chat_id"] for m in bot.sent}) == 118
    assert bot.to("103") == [
        "Happy New Year!\n\n🎟 2 limit resets, valid until 2099-01-07 22:59 (UTC)\n"
        "A reset sets your used actions back to 0. Use it whenever you like in /usage."]
    assert "2099-01-07 17:59 (America/New_York, UTC-5)" in bot.to("100")[0]  # their own time
    assert bot.sent[0]["reply_markup"].inline_keyboard[0][0].callback_data == "usage_show"
    report = bot.edits[-1]
    assert (report["chat_id"], report["message_id"]) == (1, 5)
    assert "✅" in report["text"] and "120 users · 2 resets each" in report["text"]
    assert "Notified: 118 of 120" in report["text"] and "Blocked the bot: 1" in report["text"] and "Not delivered: 1" in report["text"]
    assert get_quota("101").resets == 2  # not told, but not robbed either
    assert broadcast._task not in runtime.background_tasks


async def test_the_sender_keeps_the_pace(tracker, monkeypatch, slept):
    users = ["100", "101", "102", "103"]
    monkeypatch.setattr(auth, "authorized", set(users))
    monkeypatch.setattr(broadcast, "PER_SECOND", 20)
    give_resets(tracker, users)
    broadcast.kick(FakeBot())
    await finish()
    assert len(slept) == 4 and all(0 < s <= 1 / 20 for s in slept)
    assert broadcast.PER_SECOND < 30  # Telegram's limit for bulk messages, shared with all other traffic


async def test_flood_control_pauses_the_whole_run_and_loses_nobody(tracker, monkeypatch, slept):
    monkeypatch.setattr(auth, "authorized", {"100", "101"})
    give_resets(tracker, ["100", "101"])
    flood = error(TelegramRetryAfter, "Too Many Requests", retry_after=17)
    bot = FakeBot({100: [flood, flood, flood, flood]})
    broadcast.kick(bot)
    await finish()
    assert [s for s in slept if s > 1] == [18, 18, 18, 18]  # what Telegram asked for, as often as it asks
    assert [m["chat_id"] for m in bot.sent] == [100, 101]


async def test_network_errors_are_retried_a_few_times(slept):
    down = error(TelegramNetworkError, "timeout")
    assert await broadcast.deliver(FakeBot({42: [down, down]}), USER, "x") == broadcast.SENT
    assert await broadcast.deliver(FakeBot({42: [down] * 3}), USER, "x") == broadcast.FAILED
    assert slept == [*broadcast.RETRY_DELAYS] * 2


async def test_refused_formatting_does_not_cost_the_message(slept):
    bot = FakeBot({42: [error(TelegramBadRequest, "Bad Request: can't parse entities")]})
    bold = [MessageEntity(type="bold", offset=0, length=1)]
    assert await broadcast.deliver(bot, USER, "x", entities=bold) == broadcast.SENT
    assert bot.sent[0]["entities"] is None


async def test_a_restart_goes_on_where_it_stopped(tracker, monkeypatch, slept):
    users = ["100", "101", "102"]
    monkeypatch.setattr(auth, "authorized", set(users))
    campaign = give_resets(tracker, users)
    gate = asyncio.Event()

    class Stuck(FakeBot):
        async def send_message(self, **kw):
            if kw["chat_id"] == 101:
                await gate.wait()
            await super().send_message(**kw)

    first = Stuck()
    broadcast.kick(first)
    task = broadcast._task
    for _ in range(500):
        if tracker.get_reset_campaign(campaign)["sent"]:  # sent and noted, not only sent
            break
        await asyncio.sleep(0.01)
    task.cancel()  # what on_shutdown does with runtime.background_tasks
    await asyncio.gather(task, return_exceptions=True)
    assert [m["chat_id"] for m in first.sent] == [100]
    monkeypatch.setattr(auth, "authorized", {"100", "101"})  # 102 lost access meanwhile
    second = FakeBot()
    broadcast.kick(second)
    await finish()
    assert [m["chat_id"] for m in second.sent] == [101]
    assert "Notified: 2 of 3" in second.edits[-1]["text"]


async def test_a_campaign_added_while_sending_is_sent_too(tracker, monkeypatch, slept):
    monkeypatch.setattr(auth, "authorized", {"100", "101"})
    give_resets(tracker, ["100"], text="first")
    bot = FakeBot()
    real = bot.send_message

    async def send(**kw):
        if kw["chat_id"] == 100:
            give_resets(tracker, ["101"], text="second")
            broadcast.kick(bot)
        await real(**kw)

    bot.send_message = send
    broadcast.kick(bot)
    await finish()
    assert bot.to("100") and bot.to("101")[0].startswith("second")
    assert len(bot.edits) == 2  # a result for each


# ---- the admin's buttons --------------------------------------------------------------
def make_message(text=None, chat_id=int(ADMIN), entities=None):
    """A real aiogram Message (handlers check the type) that records what is answered and edited."""
    msg = Message(message_id=5, date=datetime.now(timezone.utc), chat=Chat(id=chat_id, type="private"), text=text, entities=entities)
    for name in ("answer", "edit_text"):
        object.__setattr__(msg, name, AsyncMock(return_value=msg))
    return msg


def last(mock) -> tuple[str, dict[str, str]]:
    """(text, {button label: callback data}) of the last call."""
    call = mock.await_args
    markup = call.kwargs.get("reply_markup")
    return call.args[0], {b.text: b.callback_data for row in markup.inline_keyboard for b in row} if markup else {}


async def tap(data, message, bot):
    callback = SimpleNamespace(data=data, message=message, answer=AsyncMock(), bot=bot)
    handler = stats_ui.stats_button(callback) if data.startswith("stats_") else grants_ui.grant_button(callback, bot)
    await handler
    return callback


async def test_limit_presets_and_the_user_page_buttons(tracker):
    bot, page = FakeBot(), make_message()
    await tap(f"stats_user_{USER}", page, bot)
    _, buttons = last(page.edit_text)
    assert buttons["🎁 Add Bonus"] == "grant_bonus_42" and buttons["🎟 Limit Resets"] == "grant_resets_42"
    await tap(buttons["⚙️ Set Limit"], page, bot)
    text, buttons = last(page.edit_text)
    assert "50 (default)" in text
    assert [b for b in buttons if b.isdigit()] == ["50", "100", "250", "500", "750", "1000", "1500", "2000", "5000"]
    await tap(buttons["5000"], page, bot)
    assert get_quota(USER).limit == 5000
    await tap("stats_back_main", page, bot)
    assert last(page.edit_text)[1]["🎟 Limit resets for everyone"] == "grant_resets_all"


async def test_a_bonus_is_given_once_and_the_user_is_told(tracker):
    bot, page = FakeBot(), make_message()
    await tap("grant_bonus_42", page, bot)
    text, buttons = last(page.edit_text)
    assert "*Bonus* for @bob\\_b" in text and [b for b in buttons if b.startswith("+")] == ["+100", "+250", "+500", "+1,000"]
    first, second = await asyncio.gather(tap(buttons["+250"], page, bot), tap(buttons["+250"], page, bot))
    assert second.answer.await_args.args == (grants_ui.EXPIRED,) and first.answer.await_args.args == (None,)
    assert get_quota(USER).bonus_left == 250
    assert len(bot.sent) == 1 and "250 extra actions" in bot.to(USER)[0] and "50 actions in 30 days" in bot.to(USER)[0]
    text, buttons = last(page.edit_text)
    assert "+250 actions" in text and "was notified" in text and buttons == {"⬅️ Back to User": "stats_user_42"}


async def test_a_bonus_says_when_the_user_could_not_be_told_or_needs_none(tracker):
    page = make_message()
    bot = FakeBot({42: error(TelegramForbiddenError)})
    await tap("grant_bonus_42", page, bot)
    await tap(last(page.edit_text)[1]["+100"], page, bot)
    assert "blocked the bot" in last(page.edit_text)[0] and get_quota(USER).bonus_left == 100
    tracker.set_user_limit(USER, 0)
    for data in ("grant_bonus_42", "grant_resets_42"):
        await tap(data, page, bot)
        text, buttons = last(page.edit_text)
        assert "no limit" in text and list(buttons) == ["⬅️ Back to User"]


async def test_resets_for_everyone_from_the_first_tap_to_the_messages(tracker, monkeypatch, slept):
    monkeypatch.setattr(auth, "authorized", {"100", "101", "102", ADMIN})
    monkeypatch.setattr(auth, "blocked", {"103"})
    act(tracker, 1, "103")
    tracker.set_user_limit("102", 0)
    UserSettings(ADMIN).set("timezone", "Europe/Berlin", "name")
    bot, page = FakeBot(), make_message()

    await tap("grant_resets_all", page, bot)
    text, buttons = last(page.edit_text)
    assert "2 users will get them (1 without a limit left out)" in text
    await tap(buttons["2"], page, bot)
    _, buttons = last(page.edit_text)
    assert {"7 days", "14 days", "30 days", "90 days", "📅 Pick a date", "♾ No expiry"} < set(buttons)
    await tap(buttons["📅 Pick a date"], page, bot)
    assert "Europe/Berlin" in last(page.edit_text)[0]

    for wrong in ("next week", "2020-01-01"):
        reply = make_message(wrong)
        assert await grants_ui._form_waits(reply)
        await grants_ui.form_text(reply, bot)
        assert last(reply.answer)[0].startswith("❌")
    reply = make_message("2099-01-07")
    await grants_ui.form_text(reply, bot)
    text, _ = last(reply.answer)
    assert "until 2099-01-07 23:59" in text and "exactly as you write it" in text

    words = "🎉 Happy_New *Year*, dear users!"  # not Markdown: sent as typed, with the formatting Telegram reports
    bold = MessageEntity(type="bold", offset=3, length=9)
    reply = make_message(words, entities=[bold])
    await grants_ui.form_text(reply, bot)
    assert bot.to(ADMIN)[0].startswith(words + "\n\n🎟 2 limit resets, valid until 2099-01-07 23:59 (Europe/Berlin")
    text, buttons = last(reply.answer)
    assert "what they will read" in text and "✅ Give and notify 2 users" in buttons
    assert not await grants_ui._form_waits(make_message("hello"))  # the admin talks to the agent again
    assert get_quota("100").resets == 0  # nothing given before the confirmation

    confirm = make_message()
    await asyncio.gather(*(tap(buttons["✅ Give and notify 2 users"], confirm, bot) for _ in range(2)))
    await finish()
    for user_id in ("100", "101"):
        assert len(bot.to(user_id)) == 1 and bot.to(user_id)[0].startswith(words)
        assert "2099-01-07 22:59 (UTC)" in bot.to(user_id)[0]
        quota = get_quota(user_id)
        assert quota.resets == 2 and quota.tickets[0].expires_at == datetime(2099, 1, 7, 22, 59, tzinfo=timezone.utc)
    assert bot.sent[-1]["entities"] == [bold]
    assert not bot.to("102") and not bot.to("103")
    assert "Notified: 2 of 2" in bot.edits[-1]["text"]

    await tap("grant_resets_all", page, bot)  # the next time the admin is reminded of this one
    await tap(last(page.edit_text)[1]["1"], page, bot)
    await tap(last(page.edit_text)[1]["♾ No expiry"], page, bot)
    await tap(last(page.edit_text)[1]["Use the standard text"], page, bot)
    assert "no expiry date" in bot.to(ADMIN)[-1] and "Everyone last got limit resets on" in last(page.answer)[0]


async def test_buttons_of_an_older_form_do_nothing(tracker, slept):
    bot, old, new = FakeBot(), make_message(), make_message()
    await tap("grant_resets_42", old, bot)
    await tap(last(old.edit_text)[1]["1"], old, bot)
    await tap(last(old.edit_text)[1]["7 days"], old, bot)
    await tap(last(old.edit_text)[1]["Use the standard text"], old, bot)
    confirm = last(old.answer)[1]["✅ Give and notify 1 user"]
    await tap("grant_resets_all", new, bot)  # e.g. on another /stats message
    callback = await tap(confirm, old, bot)
    assert callback.answer.await_args.args == (grants_ui.EXPIRED,)
    assert get_quota(USER).resets == 0 and broadcast._task is None
    await tap(last(new.edit_text)[1]["✖️ Cancel"], new, bot)
    assert grants_ui._form is None and "all users" in last(new.edit_text)[0]


async def test_a_text_that_does_not_fit_or_is_refused_can_be_sent_again(tracker, slept):
    bot, page = FakeBot(), make_message()
    await tap("grant_resets_42", page, bot)
    await tap(last(page.edit_text)[1]["1"], page, bot)
    await tap(last(page.edit_text)[1]["7 days"], page, bot)
    reply = make_message("🎉" * 1800)  # 3600 UTF-16 units
    await grants_ui.form_text(reply, bot)
    assert "at most 3,500" in last(reply.answer)[0] and not bot.sent
    bot.outcomes[int(ADMIN)] = [error(TelegramBadRequest, "Bad Request: text is wrong")]
    reply = make_message("x")
    await grants_ui.form_text(reply, bot)
    assert "Use the standard text" in last(reply.answer)[1] and await grants_ui._form_waits(make_message("y"))


def test_the_longest_text_still_fits_a_telegram_message():
    notice = broadcast.reset_notice("x" * grants_ui.MAX_TEXT, 5, datetime(2099, 1, 7, tzinfo=timezone.utc), None)
    assert len(notice) + 100 < 4096


def test_an_expiry_in_days_ends_with_the_day(monkeypatch):
    from bot import timezones

    zone = timezones.zone_named("Asia/Tokyo")
    monkeypatch.setattr(timezones, "now_local", lambda z: datetime(2026, 12, 25, 1, 0, tzinfo=z))
    assert grants_ui.end_of_day(7, zone) == datetime(2027, 1, 1, 14, 59, tzinfo=timezone.utc)
    assert grants_ui.parse_date("2099-01-07 18:00", zone) == datetime(2099, 1, 7, 9, 0, tzinfo=timezone.utc)


async def test_with_open_access_everyone_who_used_the_bot_counts(tracker, monkeypatch):
    monkeypatch.setattr(auth, "allow_all", True)
    act(tracker, 1, "500")
    act(tracker, 1, "-100200")  # a group
    act(tracker, 1, ADMIN)
    assert await grants_ui.everyone() == (["-100200", USER, "500"], 0)


# ---- the user's side ------------------------------------------------------------------
async def press(data, message, user_id=USER):
    await usage_ui.usage_button(SimpleNamespace(data=data, message=message, answer=AsyncMock()), user_id=user_id)


async def test_the_user_sees_and_uses_what_they_have(tracker):
    UserSettings(USER).set("timezone", "America/New_York", "name")
    page = make_message(chat_id=42)
    await usage_ui.usage_command(page, user_id=USER)
    text, buttons = last(page.answer)
    assert re.search(r"Bonus left +none\nLimit resets +none\n", text) and list(buttons) == ["🔄 Refresh"]

    act(tracker, 60, minutes=1)
    tracker.add_bonus(USER, 250)
    give_resets(tracker, resets=2, expires_at="2099-01-07T22:59:00+00:00")
    give_resets(tracker)
    await press("usage_show", page)  # the button under a notification: a new message, the notification stays
    page.edit_text.assert_not_awaited()
    text, buttons = last(page.answer)
    assert "60/50" in text and re.search(r"Bonus left +250\nLimit resets +3\n", text)
    assert "🎁 *Bonus:* 250 of 250 extra actions left" in text
    assert "🎟 *2 limit resets:* until 2099-01-07 17:59 (America/New\\_York, UTC-5)" in text
    assert "🎟 *1 limit reset:* no expiry date" in text

    await press(buttons["🎟 Use a limit reset"], page)
    text, buttons = last(page.edit_text)
    assert "from *60* of 50 back to *0*" in text and "2 limit resets left" in text and get_quota(USER).resets == 3
    await press(buttons["✅ Reset my limit"], page)
    text, _ = last(page.edit_text)
    assert text.startswith("✅ *Your limit was reset.*") and " 0/50" in text
    await press(buttons["✅ Reset my limit"], page)  # the second tap
    assert get_quota(USER).resets == 2 and not last(page.edit_text)[0].startswith("✅")
    await press("usage_reset", page)  # nothing used: nothing to ask
    assert "Your usage" in last(page.edit_text)[0]


async def test_the_limit_reached_answer_offers_the_reset(tracker):
    check = middleware.AuthMiddleware(check_limits=True)
    handler = AsyncMock()
    act(tracker, 50, minutes=1)
    message = make_message("hi", chat_id=42)
    await check(handler, message, {})
    text, buttons = last(message.answer)
    assert "50/50 for 30 days" in text and "go on from" in text and buttons == {"🙋 Ask for more": "usage_ask"}
    give_resets(tracker, resets=2)
    await check(handler, message, {})
    text, buttons = last(message.answer)
    assert "2 limit resets" in text and buttons == {"🎟 Use a limit reset": "usage_reset", "🙋 Ask for more": "usage_ask"} and len(text) <= 200
    handler.assert_not_awaited()
    assert tracker.use_reset(USER, 2)
    data = {}
    await check(handler, message, data)
    handler.assert_awaited_once()
    assert data == {"user_id": USER, "limit": 50}
