"""The dollar budgets as people meet them: the answer over a limit, /usage, "Ask for more" and the
admin's answer to it, the warning about today's budget, the budget page in /stats, and ``run_turn``
recording what a turn cost however it ends. Real SQLite in tmp_path."""
import asyncio
import importlib
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.types import CallbackQuery, Chat, Message, User
from test_limit_grants import FakeBot, act, error, give_resets, last, make_message, tap
from test_spend import pay
from test_stop import FakeBot as ChatBot
from test_stop import fake_agents

from agents.trace import ToolTrace
from bot import agent_runner, limits, notices, spend, stats_report, timezones, turn_actions
from bot.auth import auth
from bot.config import config
from bot.handlers import grants_ui, middleware, stats_ui, usage_ui
from bot.limits import get_quota
from bot.queue import Job, JobContext
from bot.settings import UserSettings

ADMIN, USER = "1", "42"


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import stats as stats_module

    importlib.reload(stats_module)
    monkeypatch.setattr(auth, "admin_id", ADMIN)
    monkeypatch.setattr(auth, "allow_all", False)
    monkeypatch.setattr(auth, "authorized", {USER})
    monkeypatch.setattr(auth, "blocked", set())
    budgets = replace(config, user_budget_usd=25.0, daily_budget_usd=50.0)
    monkeypatch.setattr(spend, "config", budgets)
    monkeypatch.setattr(grants_ui, "config", budgets)
    spend.reset()
    grants_ui.reset()
    stats_ui._names.clear()
    yield
    spend.reset()


@pytest.fixture
def tracker():
    import stats

    return stats.stats_tracker


async def press(data, bot, user_id=USER):
    """A button of the user's; returns the alert they see."""
    callback = SimpleNamespace(data=data, message=make_message(chat_id=int(user_id)), answer=AsyncMock(), bot=bot)
    await usage_ui.usage_button(callback, user_id=user_id)
    return callback.answer.await_args.args[0]


def sent_message(sent: dict):
    """A message the bot sent, as the callback of its buttons brings it back, and its buttons."""
    message = make_message(sent["text"], chat_id=sent["chat_id"])
    return message, {b.text: b.callback_data for row in sent["reply_markup"].inline_keyboard for b in row}


# ---- over a limit --------------------------------------------------------------------------------
async def test_the_answer_over_the_budget_names_it_and_offers_to_ask(tracker):
    UserSettings(USER).set("timezone", "America/New_York", "name")
    pay(tracker, 25.1, user_id=USER, days=10)
    act(tracker, 50)
    give_resets(tracker, resets=1)
    handler, message = AsyncMock(), make_message("hi", chat_id=42)
    check = middleware.AuthMiddleware(check_limits=True)
    await check(handler, message, {})
    text, buttons = last(message.answer)
    assert text.startswith("⚠️ You've used your budget ($25.10 of $25.00 for 30 days). You can go on from ")
    assert "(America/New_York" in text and buttons == {"🙋 Ask for more": "usage_ask"}  # a reset does not bring money back
    callback = CallbackQuery(id="1", from_user=User(id=42, is_bot=False, first_name="B"), chat_instance="1", message=message, data="turn_retry_x")
    object.__setattr__(callback, "answer", AsyncMock())
    await check(handler, callback, {})
    alert = callback.answer.await_args
    assert alert.args == (text,) and alert.kwargs == {"show_alert": True} and len(text) <= 200
    handler.assert_not_awaited()


async def test_the_days_budget_holds_users_back_and_the_admin_hears_it_once(tracker):
    pay(tracker, 60, user_id="7")
    bot, handler = FakeBot(), AsyncMock()
    for _ in range(3):
        message = make_message("hi", chat_id=42)
        await middleware.AuthMiddleware(check_limits=True)(handler, message, {"bot": bot})
        await notices.settled()
    text, buttons = last(message.answer)
    assert text.startswith("⚠️ The bot has used its budget for today. You can go on from ") and buttons == {}
    handler.assert_not_awaited()
    assert len(bot.sent) == 1 and "Today's budget is used up: $60.00 of $50.00." in bot.to(ADMIN)[0]


async def test_a_reset_is_not_said_to_help_before_the_bot_has_money_again(tracker):
    UserSettings(USER).set("timezone", "America/Argentina/ComodRivadavia", "name")
    act(tracker, 50)
    give_resets(tracker, resets=1)
    pay(tracker, 60, user_id="7")
    text, markup = await notices.limit_message(USER, get_quota(USER))
    midnight = timezones.format_local(spend.next_day(), ZoneInfo("America/Argentina/ComodRivadavia"))
    assert text == f"⚠️ You've reached your action limit (50/50 for 30 days). Use a limit reset in /usage, then write again from {midnight}."
    assert len(text) <= 200 and markup.inline_keyboard[0][0].callback_data == notices.RESET_BUTTON.callback_data


async def test_what_was_let_in_before_hears_about_the_money_only(tracker):
    """A queued message and 🔊 Listen are held back by money alone: a limit reset would not help them."""
    act(tracker, 50)
    give_resets(tracker, resets=1)
    assert await limits.out_of_money(USER) is None
    pay(tracker, 60, user_id="7")
    quota = await limits.out_of_money(USER)
    text, markup = await notices.limit_message(USER, quota)
    assert text.startswith("⚠️ The bot has used its budget for today. You can go on from ") and markup is None
    assert quota.frees_at == spend.next_day()


async def test_no_date_is_named_while_it_is_not_known(tracker):
    """The user's budget is used up by what the running turn has spent so far, which no row says yet."""
    pay(tracker, 24, user_id=USER, days=1)
    pay(tracker, 60, user_id="7")
    trace = ToolTrace()
    turn = spend.TurnSpend(USER, trace)
    trace.add_usage({"input_tokens": 0}, model="m", cost_usd=1.5)
    quota = get_quota(USER)
    assert quota.blocked_by == "budget" and quota.frees_at is None
    assert limits.limit_reached_text(quota) == "⚠️ You've used your budget ($25.50 of $25.00 for 30 days)."
    turn.close()
    pay(tracker, 1.5, user_id=USER)
    assert get_quota(USER).frees_at > datetime.now(timezone.utc) + timedelta(days=28)


async def test_usage_shows_the_budget_and_the_way_out(tracker):
    pay(tracker, 12.34, user_id=USER)
    page = make_message(chat_id=42)
    await usage_ui.usage_command(page, user_id=USER)
    text, buttons = last(page.answer)
    lines = text.split("```")[1].strip().splitlines()
    assert lines[0].startswith("Actions ") and lines[1] == "Budget $12.34 of $25.00" and list(buttons) == ["🔄 Refresh"]
    pay(tracker, 13, user_id=USER)
    await usage_ui.usage_command(page, user_id=USER)
    text, buttons = last(page.answer)
    assert "⚠️ You've used your budget ($25.34 of $25.00 for 30 days). You can go on from " in text
    assert list(buttons) == ["🙋 Ask for more", "🔄 Refresh"]
    tracker.set_user_budget(USER, 1234)
    await usage_ui.usage_command(page, user_id=USER)
    text, _ = last(page.answer)
    assert "Budget $25.34 of $1,234.00" in text and all(len(line) <= stats_report.LINE_WIDTH for line in text.split("```")[1].splitlines())
    tracker.set_user_budget(USER, 0)
    await usage_ui.usage_command(page, user_id=USER)
    assert "Budget" not in last(page.answer)[0]


# ---- asking for more -----------------------------------------------------------------------------
async def test_ask_for_more_from_the_tap_to_the_answer(tracker):
    act(tracker, 50, days=3)
    pay(tracker, 3.2, user_id=USER)
    bot = FakeBot()
    first, second = await asyncio.gather(press("usage_ask", bot), press("usage_ask", bot))
    assert sorted([first, second]) == sorted([
        "🙋 The admin got your request. You'll get a message with the answer.",
        "You have already asked. The admin gets one request a day from you."])
    (request,) = bot.sent
    assert request["chat_id"] == 1 and request["text"].startswith("🙋 @bob_b asks for more (id 42)")
    assert "Actions: 50 of 50 in 30 days\nSpent: $3.20 of $25.00\nUsed up: actions" in request["text"]
    message, buttons = sent_message(request)
    assert buttons == {"+100 actions": "grant_askadd_42_100", "+250 actions": "grant_askadd_42_250",
                       "👤 Open": "stats_user_42", "✖️ Not now": "grant_askno_42"}

    importlib.reload(sys.modules["stats"])  # a restart: nothing about the request was in memory only
    grants_ui.reset()
    a, b = await asyncio.gather(tap(buttons["+250 actions"], message, bot), tap(buttons["+250 actions"], message, bot))
    assert [c.answer.await_args.args[0] for c in (a, b)].count("You have already answered this request.") == 1
    assert get_quota(USER).bonus_left == 250 and get_quota(USER).allowed
    assert len(bot.to(USER)) == 1 and "250 extra actions" in bot.to(USER)[0]
    message.edit_text.assert_awaited_once()
    text, buttons = last(message.edit_text)
    assert "Used up: actions" in text and "✅ +250 actions. The user was notified." in text and list(buttons) == ["👤 Open"]
    await tap("grant_askno_42", message, bot)  # an old button of the same message
    assert len(bot.to(USER)) == 1 and get_quota(USER).bonus_left == 250
    assert await press("usage_ask", bot) == "Nothing is used up right now. You can go on."


async def test_a_larger_budget_is_an_amount_not_an_addition(tracker):
    pay(tracker, 60, user_id=USER, days=2)
    bot = FakeBot()
    await press("usage_ask", bot)
    message, buttons = sent_message(bot.sent[0])
    assert buttons == {"💵 Budget $100.00": "grant_askbudget_42_100", "👤 Open": "stats_user_42", "✖️ Not now": "grant_askno_42"}
    await asyncio.gather(*(tap(buttons["💵 Budget $100.00"], message, bot) for _ in range(2)))
    assert get_quota(USER).budget_usd == 100 and get_quota(USER).allowed
    assert bot.to(USER) == ["💵 Your budget is now $100.00 for 30 days, $60.00 of it used. You can go on."]

    tracker.set_user_budget(USER, 250)
    other = make_message("again")
    object.__setattr__(other, "message_id", 99)
    await tap(buttons["💵 Budget $100.00"], other, bot)
    assert get_quota(USER).budget_usd == 250 and "already $250.00" in last(other.edit_text)[0]  # never lowered


async def test_a_larger_budget_offered_with_the_answer_can_be_given(tracker):
    """More was spent since the user asked, so the amount on the button is used up already."""
    pay(tracker, 30, user_id=USER, days=3)
    bot = FakeBot()
    await press("usage_ask", bot)
    message, buttons = sent_message(bot.sent[0])
    pay(tracker, 25, user_id=USER, days=2)
    await tap(buttons["💵 Budget $50.00"], message, bot)
    assert not get_quota(USER).allowed
    _, buttons = last(message.edit_text)
    taps = await asyncio.gather(*(tap(buttons["💵 Budget $100.00"], message, bot) for _ in range(2)))
    assert get_quota(USER).budget_usd == 100 and get_quota(USER).allowed
    assert [c.answer.await_args.args for c in taps].count(("You have already answered this request.",)) == 1


async def test_when_both_are_used_up_each_can_be_given(tracker):
    act(tracker, 50)
    pay(tracker, 25, user_id=USER)
    bot = FakeBot()
    await press("usage_ask", bot)
    message, buttons = sent_message(bot.sent[0])
    assert "Used up: actions and budget" in message.text and {"+100 actions", "💵 Budget $50.00"} <= set(buttons)
    await tap(buttons["+100 actions"], message, bot)
    text, buttons = last(message.edit_text)
    assert list(buttons) == ["💵 Budget $50.00", "👤 Open"]
    await tap(buttons["💵 Budget $50.00"], message, bot)
    assert get_quota(USER).allowed and "You can go on." in bot.to(USER)[-1]


async def test_not_now_is_told_kindly_and_ends_the_request(tracker):
    pay(tracker, 25, user_id=USER, days=10)
    bot = FakeBot()
    await press("usage_ask", bot)
    message, buttons = sent_message(bot.sent[0])
    await tap(buttons["✖️ Not now"], message, bot)
    assert bot.to(USER)[0].startswith("🙋 The admin can't give you more right now. You can go on from ")
    text, left = last(message.edit_text)
    assert "✖️ Not now. The user was notified." in text and list(left) == ["👤 Open"]
    late = await tap(buttons["💵 Budget $50.00"], message, bot)
    assert late.answer.await_args.args == ("You have already answered this request.",) and get_quota(USER).budget_usd == 25


async def test_a_request_that_did_not_arrive_can_be_sent_again(tracker, monkeypatch):
    act(tracker, 50)
    bot = FakeBot({1: [error(TelegramBadRequest, "Bad Request: chat not found"), error(TelegramForbiddenError)]})
    for _ in range(2):
        assert "did not reach the admin" in await press("usage_ask", bot)
    assert "got your request" in await press("usage_ask", bot)
    monkeypatch.setattr(auth, "admin_id", None)
    assert notices.limit_keyboard(USER, get_quota(USER)) is None  # nobody to ask
    assert "action limit" in await press("usage_ask", bot)


async def test_a_day_later_the_user_may_ask_again(tracker):
    act(tracker, 50)
    bot = FakeBot()
    await press("usage_ask", bot)
    with tracker._get_connection() as conn:
        conn.execute("UPDATE notices SET at = ?", ((datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(),))
        conn.commit()
    assert "got your request" in await press("usage_ask", bot)


async def test_an_expired_tap_still_gets_its_answer(tracker):
    act(tracker, 50)
    message = make_message(chat_id=42)
    callback = SimpleNamespace(data="usage_ask", message=message, bot=FakeBot(),
                               answer=AsyncMock(side_effect=error(TelegramBadRequest, "Bad Request: query is too old")))
    await usage_ui.usage_button(callback, user_id=USER)
    assert "got your request" in message.answer.await_args.args[0]


async def test_a_failing_grant_can_be_tapped_again(tracker, monkeypatch):
    act(tracker, 50)
    bot = FakeBot()
    await press("usage_ask", bot)
    message, buttons = sent_message(bot.sent[0])
    real = grants_ui.stats_tracker.add_bonus
    monkeypatch.setattr(grants_ui.stats_tracker, "add_bonus", lambda *a: (_ for _ in ()).throw(RuntimeError("locked")))
    await tap(buttons["+100 actions"], message, bot)
    assert "try again" in message.answer.await_args.args[0] and get_quota(USER).bonus_left == 0
    monkeypatch.setattr(grants_ui.stats_tracker, "add_bonus", real)
    await tap(buttons["+100 actions"], message, bot)
    assert get_quota(USER).bonus_left == 100


async def test_a_request_can_be_answered_after_a_database_error(tracker, monkeypatch):
    act(tracker, 50)
    bot = FakeBot()
    await press("usage_ask", bot)
    message, buttons = sent_message(bot.sent[0])
    monkeypatch.setattr(grants_ui, "get_quota", lambda *a: (_ for _ in ()).throw(RuntimeError("locked")))
    await tap(buttons["+100 actions"], message, bot)
    monkeypatch.setattr(grants_ui, "get_quota", get_quota)
    await tap(buttons["+100 actions"], message, bot)
    assert get_quota(USER).bonus_left == 100


# ---- 🔊 Listen, queued messages -------------------------------------------------------------------
@pytest.fixture
def listen(tracker, monkeypatch):
    """Presses 🔊 under a stored answer; what was said aloud, and what the user saw."""
    from bot.handlers import turn_actions_ui

    spoken = []

    async def synthesize(text, voice_id, user_id=None):
        spoken.append((len(text), spend.pending(USER)))
        return b"mp3"

    monkeypatch.setattr(turn_actions, "tts_available", lambda: True)
    monkeypatch.setattr(turn_actions_ui.media, "synthesize_speech", synthesize)
    monkeypatch.setattr(turn_actions_ui.ChatSender, "send_voice", AsyncMock())

    async def press_listen(text):
        record = turn_actions.TurnRecord(id=turn_actions.new_turn_id(), prompt="p", response=text)
        await turn_actions.save(USER, record, None)
        message = Message(message_id=5, date=datetime.now(timezone.utc), chat=Chat(id=42, type="private"))
        callback = SimpleNamespace(data=f"turn_listen_{record.id}", message=message, answer=AsyncMock())
        await turn_actions_ui.on_listen(callback, bot=FakeBot(), user_id=USER)
        assert callback.answer.await_count == 1  # Telegram takes one answer per press
        return callback.answer.await_args.args[0]

    return SimpleNamespace(press=press_listen, spoken=spoken)


async def test_listen_asks_the_budget(tracker, listen):
    act(tracker, 50)  # reading aloud is no action
    assert "Preparing audio" in await listen.press("x" * 2000)
    assert listen.spoken == [(2000, pytest.approx(0.2))] and spend.pending(USER) == 0  # set aside meanwhile
    pay(tracker, 24.9, user_id=USER)
    alert = await listen.press("x" * 2000)
    assert "costs about $0.20" in alert and "$0.10 of your budget is left" in alert and len(alert) <= 200
    pay(tracker, 0.1, user_id=USER)
    assert "$25.00 of $25.00" in await listen.press("x")
    assert len(listen.spoken) == 1 and spend.pending(USER) == 0


async def test_a_message_that_waited_past_the_budget_is_not_run(tracker):
    from bot import app

    app._told.clear()
    bot = FakeBot()
    job = Job(user_id=USER, label="text", run=None, from_user=True, thread_id=7)
    act(tracker, 50)
    assert await app._may_start(bot, job) and bot.sent == []  # it was one of the 50 actions itself
    pay(tracker, 25, user_id=USER)
    assert not await app._may_start(bot, job) and not await app._may_start(bot, job)
    [sent] = bot.sent  # one answer for everything that waited
    assert "$25.00 of $25.00" in sent["text"] and sent["message_thread_id"] == 7
    assert await app._may_start(bot, Job(user_id=ADMIN, label="text", run=None, from_user=True))

    app._told.clear()  # an explanation that did not arrive is given with the next message
    bot = FakeBot({42: [error(TelegramBadRequest, "Bad Request: chat not found")]})
    assert [await app._may_start(bot, job) for _ in range(3)] == [False] * 3
    assert len(bot.sent) == 1 and "$25.00 of $25.00" in bot.sent[0]["text"]


# ---- today's budget ------------------------------------------------------------------------------
async def alert(bot):
    notices.watch_day_budget(bot)
    await notices.settled()


async def test_the_admin_is_told_at_each_level_and_raises_todays_budget(tracker):
    bot = FakeBot()
    pay(tracker, 39, user_id=USER)
    await alert(bot)
    assert bot.sent == []
    pay(tracker, 2, user_id=USER)
    await asyncio.gather(alert(bot), alert(bot))
    assert bot.to(ADMIN) == ["💸 Over 80% of today's budget is used: $41.00 of $50.00."]
    early, _ = sent_message(bot.sent[0])
    pay(tracker, 10, user_id=USER)
    await alert(bot)
    message, buttons = sent_message(bot.sent[-1])
    day = spend.today()
    assert buttons == {"Today $75": f"grant_day_{day}_75", "Today $100": f"grant_day_{day}_100", "♾ No limit today": f"grant_day_{day}_0"}
    await tap(buttons["Today $100"], message, bot)
    await tap(buttons["Today $100"], message, bot)
    assert spend.day_budget() == 100 and "✅ Today's budget is now $100.00." in message.edit_text.await_args_list[0].args[0]
    await tap(buttons["Today $75"], early, bot)
    assert spend.day_budget() == 100 and "already $100.00" in last(early.edit_text)[0]  # never lowered
    await alert(bot)
    assert len(bot.sent) == 2
    pay(tracker, 30, user_id=USER)
    await alert(bot)
    assert len(bot.sent) == 3 and "$81.00 of $100.00" in bot.sent[-1]["text"]  # the levels count anew
    await tap(buttons["♾ No limit today"], message, bot)
    assert spend.day_budget() is None and "No limit today" in last(message.edit_text)[0]


async def test_a_button_of_another_day_does_nothing(tracker):
    page = make_message("💸")
    callback = await tap("grant_day_2020-01-01_75", page, FakeBot())
    assert "This was for 2020-01-01" in callback.answer.await_args.args[0]
    page.edit_text.assert_not_awaited()
    assert spend.day_budget() == 50


async def test_a_raise_that_is_used_up_already_is_said_with_larger_ones(tracker):
    pay(tracker, 51, user_id=USER)
    bot = FakeBot()
    await alert(bot)
    message, buttons = sent_message(bot.sent[-1])
    pay(tracker, 120, user_id=USER)  # turns that were still running
    await tap(buttons["Today $75"], message, bot)
    await notices.settled()
    text, buttons = bot.sent[-1]["text"], sent_message(bot.sent[-1])[1]
    assert "$171.00 of $75.00" in text and list(buttons) == ["Today $225", "Today $300", "♾ No limit today"]


async def test_an_alert_that_did_not_arrive_is_sent_with_the_next_turn(tracker):
    pay(tracker, 55, user_id=USER)
    bot = FakeBot({1: [error(TelegramBadRequest, "Bad Request: chat not found")]})
    await alert(bot)
    assert bot.sent == []
    await alert(bot)
    await alert(bot)
    assert len(bot.sent) == 1


async def test_the_stats_page_shows_and_sets_the_budgets(tracker):
    pay(tracker, 26, user_id=USER)
    act(tracker, 1)
    bot, page = FakeBot(), make_message()
    await tap("stats_back_main", page, bot)
    assert "💵 Today $26.00 of $50.00" in last(page.edit_text)[0]
    await tap("stats_user_42", page, bot)
    text, buttons = last(page.edit_text)
    assert "$26.00/$25.00 (default) · ⛔ used up" in text and buttons["💵 Budget"] == "grant_budget_42"
    await tap(buttons["💵 Budget"], page, bot)
    text, buttons = last(page.edit_text)
    assert "*$25.00 (default)*" in text and "*$26.00*" in text
    assert list(buttons) == ["$5", "$10", "$25", "$50", "$100", "$250", "♾ Unlimited", "Default ($25.00)", "⬅️ Back to User"]
    await tap(buttons["$50"], page, bot)
    assert "$26.00/$50.00" in last(page.edit_text)[0] and bot.to(USER) == ["💵 Your budget is now $50.00 for 30 days, $26.00 of it used. You can go on."]
    await tap(buttons["♾ Unlimited"], page, bot)
    assert "Budget: ♾ unlimited" in last(page.edit_text)[0] and get_quota(USER).budget_usd is None
    await tap(buttons["Default ($25.00)"], page, bot)
    assert get_quota(USER).budget_is_default and get_quota(USER).budget_usd == 25
    await asyncio.gather(tap("grant_setbudget_42_100", page, bot), tap("grant_setbudget_42_100", page, bot))  # a double tap
    assert len(bot.to(USER)) == 2 and get_quota(USER).budget_usd == 100
    bot.sent.pop()
    await tap("grant_setbudget_42_100", page, bot)
    assert len(bot.to(USER)) == 1  # only good news to someone who was waiting for it
    await tap("grant_budget_1", page, bot)
    assert "The admin has no budget" in last(page.edit_text)[0]


# ---- run_turn --------------------------------------------------------------------------------------
@pytest.fixture
def usage(tracker, monkeypatch):
    import bot.streaming as streaming

    monkeypatch.setattr(streaming, "config", SimpleNamespace(streaming_enabled=False))
    rows = []
    real = tracker.track_usage
    monkeypatch.setattr(tracker, "track_usage", lambda uid, **k: (rows.append(k), real(uid, **k)))
    return rows


@pytest.mark.parametrize("end", ["answer", "failure", "stop"])
async def test_the_turns_tool_calls_are_on_one_row_only(tracker, usage, monkeypatch, end):
    async def behaviour(update_status, on_text_chunk, trace):
        trace.add_usage({"input_tokens": 10}, model="small", cost_usd=0.01)  # a side call comes first
        for _ in range(2):
            trace.add_usage({"input_tokens": 100}, model="large", cost_usd=0.5)
        for name in ("read_file", "search_web", "read_file"):
            trace.start(name, {}).done("ok", True)
        if end == "failure":
            raise RuntimeError("boom")
        if end == "stop":
            raise asyncio.CancelledError
        return "Done.", []

    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(behaviour))
    turn = agent_runner.run_turn(bot=ChatBot(), user_id=USER, chat_id=42, prompt="hi")
    if end == "stop":
        with pytest.raises(asyncio.CancelledError):
            await turn
    else:
        await turn
    assert {r["model"]: r["tool_calls"] for r in usage} == {"small": 0, "large": 3} and len(usage) == 2


def spends(usd, outcome=None):
    async def behaviour(update_status, on_text_chunk, trace):
        trace.add_usage({"input_tokens": 100}, model="m", cost_usd=usd)
        if outcome is not None:
            return await outcome()
        return "Done.", []

    return behaviour


async def test_a_stopped_turn_is_recorded_once_and_its_late_calls_after_it(tracker, usage, monkeypatch):
    started, traces = asyncio.Event(), []

    async def behaviour(update_status, on_text_chunk, trace):
        traces.append(trace)
        trace.add_usage({"input_tokens": 100}, model="m", cost_usd=0.5)
        started.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(behaviour))
    ctx = JobContext(Job(user_id=USER, label="text", run=None))
    running = asyncio.create_task(agent_runner.run_turn(bot=ChatBot(), user_id=USER, chat_id=42, prompt="hi", ctx=ctx))
    await asyncio.wait_for(started.wait(), 5)
    assert get_quota(USER).spent_usd == pytest.approx(0.5) and usage == []  # counted while it runs
    ctx.cancel_reason = "user"
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert [r["cost_usd"] for r in usage] == [0.5] and spend.pending() == 0
    assert get_quota(USER).spent_usd == pytest.approx(0.5)
    traces[0].add_usage({"input_tokens": 1}, model="m", cost_usd=0.2)  # a call that was still running
    assert [r["cost_usd"] for r in usage] == [0.5, 0.2] and tracker.get_spend(USER) == pytest.approx(0.7)


@pytest.mark.parametrize("kind", ["answer", "failure", "delivery fails", "cancelled during the delivery"])
async def test_every_other_end_records_once_too(tracker, usage, monkeypatch, kind):
    async def fail():
        raise RuntimeError("boom")

    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(spends(0.5, fail if kind == "failure" else None)))
    bot = ChatBot()
    if kind == "delivery fails":
        monkeypatch.setattr(agent_runner.ChatSender, "send_markdown", AsyncMock(side_effect=RuntimeError("down")))
    if kind == "cancelled during the delivery":
        monkeypatch.setattr(agent_runner.ChatSender, "send_markdown", AsyncMock(side_effect=asyncio.CancelledError))
        with pytest.raises(asyncio.CancelledError):
            await agent_runner.run_turn(bot=bot, user_id=USER, chat_id=42, prompt="hi")
    else:
        await agent_runner.run_turn(bot=bot, user_id=USER, chat_id=42, prompt="hi")
    assert [r["cost_usd"] for r in usage] == [0.5] and spend.pending() == 0


async def test_the_agent_gets_the_turns_spending_and_no_continue_without_money(tracker, usage, monkeypatch):
    seen = []

    class Agent:
        def __init__(self, *, spend=None, **kw):
            seen.append(spend)
            self.agent = SimpleNamespace(limit_reached=True, budget_reached=len(seen) == 1)

        async def generate_response(self, prompt, update_status, on_text_chunk=None, trace=None):
            return "Done.", []

    monkeypatch.setattr(agent_runner, "_agents", lambda: SimpleNamespace(ChainOfThoughtAgent=Agent))
    for expected in (False, True):
        result = await agent_runner.run_turn(bot=ChatBot(), user_id=USER, chat_id=42, prompt="hi", unattended=True)
        record = turn_actions.load(USER, result.turn_id)
        assert record.limit_reached is expected
    assert isinstance(seen[0], spend.TurnSpend) and seen[0].unattended and seen[0].user_id == USER


@pytest.mark.parametrize("left, spoken", [(1.0, 1), (0.05, 0)])
async def test_a_spoken_reply_needs_its_money(tracker, usage, monkeypatch, left, spoken):
    async def behaviour(update_status, on_text_chunk, trace):
        return "y" * 1000, []  # $0.10 to read aloud

    said = AsyncMock(return_value=None)
    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(behaviour))
    monkeypatch.setattr(agent_runner, "synthesize_speech", said)
    pay(tracker, 25 - left, user_id=USER)
    bot = ChatBot()
    result = await agent_runner.run_turn(bot=bot, user_id=USER, chat_id=42, prompt="hi", speak=True)
    assert result.response == "y" * 1000 and said.await_count == spoken and spend.pending() == 0


async def test_a_scheduled_turn_the_user_joined_is_theirs(tracker, usage, monkeypatch):
    """The day's budget stops what nobody waits for, not the admin who has just written to it."""
    from bot import inbox

    seen = []

    class Agent:
        def __init__(self, *, inbox=None, background=None, spend=None, **kw):
            self.inbox, self.spend, self.agent = inbox, spend, SimpleNamespace(limit_reached=False)

        async def generate_response(self, prompt, update_status, on_text_chunk=None, trace=None):
            seen.append(self.spend.unattended)
            prepared = asyncio.get_running_loop().create_future()
            prepared.set_result(inbox.Prepared(prompt="and this?"))
            self.inbox.deliver(inbox.InboxItem(kind=inbox.USER, seq=1, future=prepared))
            await self.inbox.drain()
            seen.append(self.spend.unattended)
            return "Done.", []

    monkeypatch.setattr(agent_runner, "_agents", lambda: SimpleNamespace(ChainOfThoughtAgent=Agent))
    await agent_runner.run_turn(bot=ChatBot(), user_id=ADMIN, chat_id=1, prompt="task", unattended=True)
    assert seen == [True, False]


def test_takes_reads_the_signature():
    class Old:
        def __init__(self, *, user_id, inbox=None, background=None): ...

    class New:
        def __init__(self, *, user_id, inbox=None, background=None, spend=None): ...

    assert agent_runner.takes_live_turn(Old) and not agent_runner.takes(Old, "spend") and agent_runner.takes(New, "spend")


async def test_the_day_budget_is_checked_after_a_turn(tracker, usage, monkeypatch):
    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(spends(55)))
    alerts = []
    monkeypatch.setattr(notices, "_deliver", AsyncMock(side_effect=lambda *a: alerts.append(a[1:3]) or True))
    await agent_runner.run_turn(bot=ChatBot(), user_id=USER, chat_id=42, prompt="hi")
    await notices.settled()
    assert len(alerts) == 1 and alerts[0][0] == ADMIN and "$55.00 of $50.00" in alerts[0][1]


async def test_status_updates_do_not_read_the_quota_every_time(tracker, usage, monkeypatch):
    calls = []
    monkeypatch.setattr(agent_runner, "usage_line", lambda uid, limit: calls.append(1) or "line\n")

    async def behaviour(update_status, on_text_chunk, trace):
        for i in range(20):
            await update_status("tools", str(i), i, 0)
        return "Done.", []

    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(behaviour))
    await agent_runner.run_turn(bot=ChatBot(), user_id=USER, chat_id=42, prompt="hi", limit=50)
    assert len(calls) == 1


def test_the_usage_line_needs_no_budget_queries(tracker, monkeypatch):
    act(tracker, 3)
    monkeypatch.setattr(spend, "status", lambda *a, **k: 1 / 0)
    assert limits.usage_line(USER, 50) == "📊 *Usage:* _3/50 actions (30d)_\n"
    assert limits.usage_line(USER, None) == ""


async def test_a_failed_turn_logs_the_error_class_and_place_only(caplog, monkeypatch):
    words = " ".join(["the", "user's", "words"])

    async def fail():
        raise ValueError(words)

    monkeypatch.setattr(agent_runner, "_agents", lambda: fake_agents(spends(0, fail)))
    await agent_runner.run_turn(bot=ChatBot(), user_id=USER, chat_id=42, prompt="hi")
    assert "ValueError" in caplog.text and "in fail" in caplog.text and words not in caplog.text
