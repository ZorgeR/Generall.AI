"""Turns nobody is waiting for (scheduled tasks, background results) when a limit is used up, and
what may be scheduled at all. Real SQLite and a real reminders store in tmp_path, ``run_turn`` faked."""
import asyncio
import importlib
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from test_limit_grants import FakeBot, act, error, make_message
from test_spend import pay

import agents.user_interactions as ui
from agents.user_interactions import UserInteractions
from bot import background, inbox, jobs, limits, notices, runtime, spend
from bot.agent_runner import QUIET_MARKER, TurnResult
from bot.auth import auth
from bot.config import config
from bot.handlers import middleware, reminders_ui
from bot.queue import Job, JobContext, QueueManager
from bot.settings import UserSettings
from reminders_store import RemindersStore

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
    monkeypatch.setattr(spend, "config", replace(config, user_budget_usd=25.0, daily_budget_usd=50.0))
    monkeypatch.setattr(ui, "config", replace(config, max_agent_tasks=10))
    spend.reset()
    inbox.reset()
    background.reset()
    yield
    spend.reset()
    inbox.reset()
    background.reset()


@pytest.fixture
def tracker():
    import stats

    return stats.stats_tracker


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = RemindersStore(base_dir=tmp_path / "data")
    for module in (jobs, ui, reminders_ui):
        monkeypatch.setattr(module, "reminders_store", store)
    return store


@pytest.fixture
def turns(monkeypatch):
    """What ``run_turn`` was called with; every run is a quiet one."""
    seen: list[dict] = []

    async def run_turn(**kw):
        seen.append(kw)
        return TurnResult(response="", messages=[], quiet=True)

    monkeypatch.setattr(jobs, "run_turn", run_turn)
    monkeypatch.setattr("bot.agent_runner.run_turn", run_turn)
    return seen


def task(text="Check the news", *, minutes=-1, periodic=False, **fields):
    at = (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()
    record = {"text": text, "type": "agent", "status": "pending", "time": at, "is_periodic": periodic, "enabled": True, **fields}
    return {**record, "period_type": "daily", "period_interval": 1, "next_trigger": at} if periodic else record


async def tick(bot, user_id=USER):
    """One scan of the scheduler, and every job it queued run to its end."""
    queue = SimpleNamespace(jobs=[])

    async def submit(job):
        queue.jobs.append(job)

    queue.submit = submit
    await jobs.check_reminders(bot, queue)
    for job in queue.jobs:
        await job.run(JobContext(job))
    await notices.settled()
    return len(queue.jobs)


def make_due(reminders):
    for r in reminders:
        r["time"] = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()


def pass_time(tracker, how_long):
    """Everything recorded so far happened that much earlier, and notices end that much sooner."""
    with tracker._get_connection() as conn:
        for table, column in (("usage_events", "timestamp"), ("stats_events", "timestamp"), ("notices", "at")):
            for rowid, at in conn.execute(f"SELECT rowid, {column} FROM {table}").fetchall():
                conn.execute(f"UPDATE {table} SET {column} = ? WHERE rowid = ?", ((datetime.fromisoformat(at) - how_long).isoformat(), rowid))
        conn.commit()


def buttons(message) -> list[str]:
    markup = message.get("reply_markup")
    return [b.callback_data for row in markup.inline_keyboard for b in row] if markup else []


# ---- scheduled tasks ----------------------------------------------------------------------------
async def test_repeating_tasks_skip_their_runs_and_the_user_hears_it_once_per_pause(tracker, store, turns):
    UserSettings(USER).set("timezone", "America/New_York", "name")
    act(tracker, 50, days=29)
    a = await store.add(USER, task("a", periodic=True))
    b = await store.add(USER, task("b", periodic=True))
    bot = FakeBot()
    assert await tick(bot) == 2
    assert turns == [] and len(bot.sent) == 1
    text = bot.to(USER)[0]
    assert text.startswith("⏸ Your scheduled tasks are paused: you've reached your action limit (50/50 for 30 days). They go on by themselves from ")
    assert "(America/New_York" in text and buttons(bot.sent[0]) == ["usage_ask"]
    now = datetime.now(timezone.utc)
    for before, after in zip((a, b), await store.load(USER)):
        assert after["status"] == "pending" and after["enabled"] and after["last_result"] == "paused"
        assert now < datetime.fromisoformat(after["time"]) < now + timedelta(days=1) and after["next_trigger"] == after["time"]
        assert datetime.fromisoformat(after["time"]) - datetime.fromisoformat(before["time"]) == timedelta(days=1)
        assert after.get("last_triggered") is None and "processing_since" not in after

    async def due_again():
        await store.update(USER, make_due)

    await due_again()
    assert await tick(bot) == 2 and len(bot.sent) == 1  # still the same pause

    tracker.add_bonus(USER, 100)
    await due_again()
    await tick(bot)
    assert [t["unattended"] for t in turns] == [True, True] and turns[0]["limit"] == 50 and turns[0]["quiet_marker"] == QUIET_MARKER
    assert [r["last_result"] for r in await store.load(USER)] == ["quiet", "quiet"] and len(bot.sent) == 1

    act(tracker, 100)  # the bonus is gone too: a new pause, announced from the next day on
    await due_again()
    await tick(bot)
    assert len(turns) == 2 and len(bot.sent) == 1
    pass_time(tracker, timedelta(days=1))
    act(tracker, 50)
    await due_again()
    await tick(bot)
    assert len(turns) == 2 and len(bot.sent) == 2


async def test_at_the_limit_the_pause_is_not_announced_with_every_run(tracker, store, monkeypatch):
    """Old spending leaves the 30 days hour by hour, one run uses it up again and the next one waits."""
    ran = []

    async def run_turn(**kw):
        ran.append(kw)
        pay(tracker, 0.25, user_id=USER)
        return TurnResult(response="", messages=[], quiet=True)

    monkeypatch.setattr("bot.agent_runner.run_turn", run_turn)
    monkeypatch.setattr(jobs, "run_turn", run_turn)
    for hours in range(1, 49):
        pay(tracker, 0.25, user_id=USER, days=30, hours=-hours)
    pay(tracker, 13, user_id=USER, days=2)
    for name in "ab":
        await store.add(USER, task(name, periodic=True))
    bot = FakeBot()
    for _ in range(47):
        assert await tick(bot) == 2
        pass_time(tracker, timedelta(hours=1, seconds=1))
        await store.update(USER, make_due)
    assert len(ran) >= 40 and 1 <= len(bot.sent) <= 2


async def test_a_pause_that_outlasts_the_announced_time_is_said_again(tracker, store, turns):
    """Paused by the day's budget until tomorrow, and tomorrow the user's own budget is used up."""
    pay(tracker, 50, user_id="7")
    await store.add(USER, task(periodic=True))
    bot = FakeBot()
    await tick(bot)
    assert "the bot has used its budget for today" in bot.to(USER)[0]
    pay(tracker, 25, user_id=USER)
    await store.add(USER, task(periodic=True))
    await tick(bot)
    assert len(bot.to(USER)) == 1  # not over yet
    with tracker._get_connection() as conn:
        [(at,)] = conn.execute("SELECT at FROM notices WHERE key = 'paused:42'").fetchall()
        assert timedelta(hours=23) < datetime.fromisoformat(at) - datetime.now(timezone.utc) <= timedelta(days=1)
        conn.execute("UPDATE notices SET at = ? WHERE key = 'paused:42'", (datetime.now(timezone.utc).isoformat(),))
        conn.commit()
    await store.add(USER, task(periodic=True))
    await tick(bot)
    assert len(bot.to(USER)) == 2 and "you've used your budget" in bot.to(USER)[1]
    assert turns == []


async def test_a_pause_nobody_could_be_told_about_is_told_with_the_next_run(tracker, store, turns):
    pay(tracker, 25, user_id=USER)
    await store.add(USER, task(periodic=True))
    await store.add(USER, task(periodic=True))
    bot = FakeBot({42: [error(TelegramBadRequest, "Bad Request: chat not found")]})
    await tick(bot)
    assert len(bot.sent) == 1 and "you've used your budget ($25.00 of $25.00 for 30 days)" in bot.to(USER)[0]
    blocked = FakeBot({42: error(TelegramForbiddenError)})
    tracker.clear_notice("paused:42")
    await store.add(USER, task(periodic=True))
    await tick(blocked)
    assert tracker.claim_notice("paused:42") is False  # who blocked the bot is not tried again every run


async def test_a_task_for_one_time_is_switched_off_and_runs_once_it_is_enabled(tracker, store, turns):
    act(tracker, 50, days=29)
    record = await store.add(USER, task("Send the *report* to_me"))
    bot = FakeBot()
    await tick(bot)
    assert turns == [] and len(bot.sent) == 1
    message = bot.sent[0]
    assert "“Send the *report* to_me”" in message["text"] and "you've reached your action limit" in message["text"]
    assert "switched off in /reminders" in message["text"] and "parse_mode" not in message and buttons(message) == ["usage_ask"]
    (stored,) = await store.load(USER)
    assert (stored["status"], stored["enabled"], stored["last_result"]) == ("pending", False, "paused")
    assert stored["time"] == record["time"]

    tracker.add_bonus(USER, 100)
    assert await tick(bot) == 0  # room again, but it does not start by itself
    page = make_message(chat_id=42)
    object.__setattr__(page, "delete", AsyncMock())
    await reminders_ui.toggle_reminder(page, USER, record["id"])
    assert await tick(bot) == 1
    assert len(turns) == 1 and "Send the *report* to_me" in turns[0]["prompt"]
    assert (await store.load(USER))[0]["status"] == "completed" and len(bot.sent) == 1


async def test_a_held_back_task_that_was_moved_or_deleted_meanwhile(tracker, store, turns):
    act(tracker, 50)
    moved, gone = await store.add(USER, task("moved")), await store.add(USER, task("gone"))
    snapshots = [dict(moved), dict(gone)]
    later = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()

    def _change(reminders):
        reminders[0].update(time=later, status="processing")
        del reminders[1]

    await store.update(USER, _change)
    bot = FakeBot()
    for snapshot in snapshots:
        await jobs.run_agent_reminder(bot, USER, snapshot, JobContext(Job(user_id=USER, label="t", run=None)))
    (stored,) = await store.load(USER)
    assert stored["time"] == later and stored["status"] == "pending" and stored["enabled"]  # the new time stands
    assert bot.sent == [] and turns == []


async def test_the_days_budget_holds_the_admins_tasks_but_not_the_admin(tracker, store, turns):
    pay(tracker, 50, user_id="7")
    await store.add(ADMIN, task(periodic=True))
    bot = FakeBot()
    assert await tick(bot) == 1 and turns == []
    paused = [m for m in bot.sent if m["text"].startswith("⏸")]
    assert len(paused) == 1 and "the bot has used its budget for today" in paused[0]["text"] and buttons(paused[0]) == []
    alerts = [m for m in bot.sent if m["text"].startswith("💸")]
    assert len(alerts) == 1 and "$50.00 of $50.00" in alerts[0]["text"]
    handler = AsyncMock()
    await middleware.AuthMiddleware(check_limits=True)(handler, make_message("hi"), {})
    handler.assert_awaited_once()


# ---- background results --------------------------------------------------------------------------
async def test_a_result_the_limits_hold_back_is_announced_and_waits_for_the_next_turn(tracker, turns, monkeypatch):
    queue = QueueManager(max_concurrent_turns=2, turn_timeout=30)
    monkeypatch.setattr(runtime, "queue", queue)
    pay(tracker, 30, user_id=USER)
    bot = FakeBot()
    host = background.host_for(USER, bot=bot, chat_id=42, thread_id=7)

    async def work():
        return "42 rows"

    running = asyncio.create_task(work())
    task_id = host.adopt(running, tool_name="run_command", tool_use_id="u1", display_args="{}", started=0.0, max_chars=1000)
    for _ in range(500):
        if bot.sent:
            break
        await asyncio.sleep(0.01)
    (message,) = bot.sent
    assert turns == [] and message["message_thread_id"] == 7 and buttons(message) == ["usage_ask"]
    assert "run_command" in message["text"] and "you've used your budget ($30.00 of $25.00 for 30 days)" in message["text"]
    assert "42 rows" not in message["text"] and host.unread() == [task_id]

    elsewhere = inbox.open_inbox(USER, 8, base="data/42")
    background.host_for(USER, bot=bot, chat_id=42, thread_id=8).announce_held()
    assert not elsewhere.has_pending()  # another topic's turn is not told
    inbox.finish(elsewhere)
    box = inbox.open_inbox(USER, 7, base="data/42")
    host = background.host_for(USER, bot=bot, chat_id=42, thread_id=7)
    host.announce_held()
    host.announce_held()
    blocks = await box.drain()
    assert len(blocks) == 1 and f'task_id "{task_id}"' in blocks[0]["text"]  # said once, by the turn that can read it
    inbox.finish(box)
    await queue.shutdown()


async def test_an_admitted_notification_turn_is_unattended(tracker, turns, monkeypatch):
    record = SimpleNamespace(id="t1", tool="run_command", unread=True, status="done", elapsed=lambda: 3, held=False)
    batch = background._Batch(USER, None, [record])
    await background._run_notification(FakeBot(), batch, JobContext(Job(user_id=USER, label="n", run=None)))
    assert len(turns) == 1 and turns[0]["unattended"] is True and turns[0]["limit"] == 50


# ---- what may be scheduled -------------------------------------------------------------------------
def schedule(text="t", **args):
    return {"reminder_text": text, "reminder_time": "2099-01-05 09:00", "reminder_type": "agent", **args}


def tool():
    return UserInteractions(USER, SimpleNamespace(send_markdown=AsyncMock()))


async def test_the_cap_on_agent_tasks_holds_for_a_batch(store, monkeypatch):
    monkeypatch.setattr(ui, "config", replace(config, max_agent_tasks=3))
    await store.add(USER, task("off", enabled=False))
    await store.add(USER, task("done", status="completed"))
    results = await asyncio.gather(*(tool().execute_tool("schedule_reminder", schedule(str(i))) for i in range(5)))
    refused = [r for r in results if r.startswith("Error: not scheduled.")]
    assert len(refused) == 3 and "3 scheduled agent tasks" in refused[0] and "/reminders" in refused[0]
    stored = await store.load(USER)
    assert len(stored) == 4 and len({r["id"] for r in stored}) == 4
    assert (await tool().execute_tool("schedule_reminder", schedule(reminder_type="user"))).startswith("Successfully")  # these are free
    monkeypatch.setattr(ui, "config", replace(config, max_agent_tasks=0))
    assert (await tool().execute_tool("schedule_reminder", schedule())).startswith("Successfully")


@pytest.mark.parametrize("period_type, interval, expected", [
    ("yearly", 1, "period_type must be one of hourly, daily, weekly, monthly"),
    ("daily", 0, "period_interval must be a whole number"),
    ("daily", -2, "period_interval must be a whole number"),
    ("daily", 1.5, "period_interval must be a whole number"),
    ("daily", "2", "period_interval must be a whole number"),
    ("daily", True, "period_interval must be a whole number"),
    ("monthly", 10**9, "too far apart"),
])
async def test_a_period_the_scheduler_could_not_step_is_refused(store, period_type, interval, expected):
    sender = SimpleNamespace(send_markdown=AsyncMock())
    result = await UserInteractions(USER, sender).execute_tool(
        "schedule_reminder", schedule(is_periodic=True, period_type=period_type, period_interval=interval))
    assert result.startswith("Error: ") and expected in result
    assert await store.load(USER) == []
    sender.send_markdown.assert_not_awaited()


async def test_a_voice_message_goes_through_the_shared_speech_function(monkeypatch):
    from bot import media

    calls = []

    async def speech(text, voice_id, user_id=None):
        calls.append((text, user_id))
        return b"mp3" if len(calls) == 1 else None

    monkeypatch.setattr(media, "synthesize_speech", speech)  # it records what the speech costs
    sender = SimpleNamespace(send_voice=AsyncMock())
    interactions = UserInteractions(USER, sender)
    assert (await interactions.execute_tool("send_voice_message", {"text": "Hi"})).startswith("Requested voice message")
    assert (await interactions.execute_tool("send_voice_message", {"text": "Hi"})).startswith("Error")
    assert calls == [("Hi", USER)] * 2
    sender.send_voice.assert_awaited_once()


def test_the_limit_reason_reads_inside_a_sentence():
    assert limits.limit_reason(limits.Quota(50, 50)) == "you've reached your action limit (50/50 for 30 days)"
