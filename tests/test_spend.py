"""Spending limits (app/bot/spend.py) and how they join the action quota (app/bot/limits.py)."""
import asyncio
import importlib
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

import models
from agents.trace import ToolTrace
from bot import limits, spend
from bot.auth import auth
from bot.config import config

ADMIN, USER, OTHER = "1", "1001", "2002"


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import stats as stats_module

    importlib.reload(stats_module)
    monkeypatch.setattr(auth, "admin_id", ADMIN)
    monkeypatch.setattr(spend, "config", replace(config, user_budget_usd=25.0, daily_budget_usd=50.0))
    spend.reset()
    yield stats_module.stats_tracker
    spend.reset()


def pay(tracker, usd, user_id=USER, **ago):
    ts = (datetime.now(timezone.utc) - timedelta(**ago)).isoformat()
    with tracker._get_connection() as conn:
        conn.execute("INSERT INTO usage_events (user_id, timestamp, model, cost_usd) VALUES (?, ?, 'm', ?)", (user_id, ts, usd))
        conn.commit()


def trace_with(usd):
    trace = ToolTrace()
    trace.add_usage({"input_tokens": 1}, model="priced", cost_usd=usd)
    return trace


def test_the_users_budget_covers_thirty_days(tracker):
    pay(tracker, 20, days=31)
    pay(tracker, 10, days=20)
    pay(tracker, 14.99, days=5)
    pay(tracker, 9, OTHER)
    quota = limits.get_quota(USER)
    assert quota.allowed and quota.spent_usd == pytest.approx(24.99) and quota.budget_usd == 25
    pay(tracker, 0.01)
    quota = limits.get_quota(USER)
    assert quota.blocked_by == "budget" and not limits.admit(USER).allowed
    # below the budget again when the 20-day-old turn leaves the window
    assert abs(quota.frees_at - (datetime.now(timezone.utc) + timedelta(days=10))) < timedelta(minutes=1)
    text = limits.limit_reached_text(quota)
    assert "$25.00 of $25.00" in text and "You can go on from" in text and len(text) <= 200


def test_a_users_own_budget_replaces_the_default(tracker):
    pay(tracker, 30)
    assert limits.get_quota(USER).budget_is_default
    tracker.set_user_budget(USER, 40)
    quota = limits.get_quota(USER)
    assert quota.allowed and quota.budget_usd == 40 and not quota.budget_is_default
    tracker.set_user_budget(USER, 0)
    assert limits.get_quota(USER).budget_usd is None
    tracker.set_user_budget(USER, None)
    assert limits.get_quota(USER).blocked_by == "budget"


def test_the_days_budget_holds_everyone_back_but_the_admins_own_messages(tracker):
    pay(tracker, 20, OTHER)
    pay(tracker, 29.9, ADMIN)
    pay(tracker, 100, OTHER, days=2)
    assert limits.get_quota(USER).allowed
    pay(tracker, 0.2, ADMIN)  # what the admin costs counts too
    quota = limits.get_quota(USER)
    assert quota.blocked_by == "total" and quota.frees_at == spend.next_day()
    assert "budget for today" in limits.limit_reached_text(quota)
    assert limits.get_quota(ADMIN).allowed
    assert limits.get_quota(ADMIN, unattended=True).blocked_by == "total"
    tracker.set_day_budget(spend.today(), 80)
    assert limits.get_quota(USER).allowed and limits.get_quota(ADMIN, unattended=True).allowed
    tracker.set_day_budget(spend.today(), 0)
    assert spend.day_budget() is None


def test_no_limits_when_switched_off(tracker, monkeypatch):
    monkeypatch.setattr(spend, "config", replace(config, user_budget_usd=0.0, daily_budget_usd=0.0))
    pay(tracker, 10_000)
    assert limits.get_quota(USER).allowed and limits.get_quota(ADMIN, unattended=True).allowed


def test_the_action_limit_says_when_it_is_over(tracker):
    with tracker._get_connection() as conn:
        for days in range(29, 29 - 25, -1):
            for _ in range(2):
                conn.execute("INSERT INTO stats_events (user_id, event_type, timestamp) VALUES (?, 'tool_used', ?)",
                             (USER, (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()))
        conn.commit()
    quota = limits.get_quota(USER)
    assert quota.blocked_by == "actions" and quota.used == quota.limit == 50
    assert abs(quota.frees_at - (datetime.now(timezone.utc) + timedelta(days=1))) < timedelta(minutes=1)
    pay(tracker, 26, days=3)  # both used up: the later moment counts
    assert abs(limits.get_quota(USER).frees_at - (datetime.now(timezone.utc) + timedelta(days=27))) < timedelta(minutes=1)


async def test_a_running_turn_counts_before_it_is_recorded(tracker):
    pay(tracker, 20)
    turn = spend.TurnSpend(USER, trace_with(4))
    assert limits.get_quota(USER).spent_usd == pytest.approx(24) and await turn.exhausted() is None
    turn.trace.add_usage({"input_tokens": 1}, model="priced", cost_usd=1)
    assert "$25.00 for 30 days" in await turn.exhausted()
    turn.close()
    assert limits.get_quota(USER).spent_usd == pytest.approx(20)


async def test_expensive_calls_are_held_back_together(tracker):
    """Two videos in one message: the money for the first is set aside before the second is checked."""
    pay(tracker, 20)
    turn = spend.TurnSpend(USER, ToolTrace())
    first = turn.hold("video_generator", {})
    assert first is not None and spend.pending(USER) == pytest.approx(3.2) and spend.pending(OTHER) == 0
    with pytest.raises(spend.BudgetError, match=r"about \$3.20 and only \$1.80"):
        turn.hold("image_to_video_generator", {})
    assert turn.hold("read_file", {}) is None
    first.release()
    first.release()
    assert spend.pending() == 0 and turn.hold("video_generator", {}) is not None


async def test_the_admin_can_start_anything(tracker):
    pay(tracker, 1000, ADMIN)
    turn = spend.TurnSpend(ADMIN, ToolTrace())
    assert turn.hold("video_generator", {}) is not None and await turn.exhausted() is None
    with pytest.raises(spend.BudgetError):
        spend.TurnSpend(ADMIN, ToolTrace(), unattended=True).hold("video_generator", {})


async def test_a_failing_check_does_not_stop_the_turn(tracker, monkeypatch):
    def broken(*args, **kw):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(spend, "status", broken)
    turn = spend.TurnSpend(USER, ToolTrace())
    assert await turn.exhausted() is None and turn.hold("video_generator", {}) is not None


def test_paid_calls_outside_the_loop_count(tracker, monkeypatch):
    spend.record(USER, "whisper-1", 0.06)
    spend.record(None, "whisper-1", 0.06)
    assert limits.get_quota(USER).spent_usd == pytest.approx(0.06) and tracker.get_spend_today() == pytest.approx(0.06)
    monkeypatch.setattr(tracker, "track_usage", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("locked")))
    spend.record(USER, "whisper-1", 0.06)  # logged, not raised


def test_the_admin_is_told_once_per_level(tracker):
    pay(tracker, 39)
    assert spend.due_alert() is None
    pay(tracker, 2)
    assert spend.due_alert() == (80, pytest.approx(41), 50)
    assert spend.due_alert() is None
    pay(tracker, 10)
    assert spend.due_alert()[0] == 100 and spend.due_alert() is None
    tracker.set_day_budget(spend.today(), 60)  # 51 of 60: the 80% level of the new amount
    assert spend.due_alert()[0] == 80 and spend.due_alert() is None


def test_notices_are_claimed_once(tracker):
    assert tracker.claim_notice("k") and not tracker.claim_notice("k")
    assert not tracker.claim_notice("k", ttl_hours=1) and tracker.claim_notice("k", ttl_hours=0)
    tracker.clear_notice("k")
    assert tracker.claim_notice("k")


def test_budget_settings_from_the_environment(monkeypatch):
    from bot.config import load_config

    monkeypatch.delenv("USER_BUDGET_USD", raising=False)
    monkeypatch.setenv("DAILY_BUDGET_USD", "$12.50")
    monkeypatch.setenv("MAX_AGENT_TASKS", "3")
    loaded = load_config()
    assert (loaded.user_budget_usd, loaded.daily_budget_usd, loaded.max_agent_tasks) == (25.0, 12.5, 3)
    for text, amount in (("0", 0), ("-5", 0), ("much", 50.0), ("inf", 50.0), ("nan", 50.0), ("", 50.0)):
        monkeypatch.setenv("DAILY_BUDGET_USD", text)
        assert load_config().daily_budget_usd == amount


def test_content_log_shows_sizes_only(monkeypatch):
    import content_log

    monkeypatch.delenv("LOG_CONTENT", raising=False)
    assert content_log.show("my secret") == "<9 chars>" and "secret" not in content_log.show({"q": "my secret"})
    assert content_log.show(None) == "nothing" and content_log.show(b"abc") == "<3 bytes>"
    assert content_log.error(ValueError("my secret")) == "ValueError"
    monkeypatch.setenv("LOG_CONTENT", "true")
    assert content_log.show("my secret") == "my secret" and "my secret" in content_log.error(ValueError("my secret"))


def test_an_alert_that_was_not_delivered_is_due_again(tracker):
    pay(tracker, 45)
    assert spend.due_alert()[0] == 80 and spend.due_alert() is None
    spend.forget_alert(80, 50.0)
    assert spend.due_alert()[0] == 80


# ---- one dollar is one dollar ----------------------------------------------------------------------
async def test_the_cost_of_a_call_uses_up_the_money_set_aside_for_it(tracker):
    """Else a video that is paid for but still being sent would count twice."""
    trace = ToolTrace()
    turn = spend.TurnSpend(USER, trace)
    with turn.hold("video_generator", {}):
        assert spend.pending(USER) == pytest.approx(3.2)
        trace.add_usage({"input_tokens": 0}, model="veo", cost_usd=3.0)
        assert spend.pending(USER) == pytest.approx(3.2)  # 3.00 spent, 0.20 still set aside
        await asyncio.to_thread(trace.add_usage, {"input_tokens": 0}, model="veo", cost_usd=1.0)  # more than expected
        assert spend.pending(USER) == pytest.approx(4)
    trace.add_usage({"input_tokens": 0}, model="veo", cost_usd=1.0)  # not this call's any more
    assert spend.pending(USER) == pytest.approx(5)
    turn.close()
    assert spend.pending() == 0


async def test_a_call_that_was_left_running_keeps_its_money_until_it_is_billed(tracker):
    """Stop cannot interrupt the provider: until it has answered, the money is as good as spent."""
    trace = ToolTrace()
    turn = spend.TurnSpend(USER, trace)
    started, answered, seen = threading.Event(), threading.Event(), []

    def provider():
        with spend.paid_request():
            started.set()
            answered.wait(5)
            trace.add_usage({"input_tokens": 0}, model="image", cost_usd=0.15)
            seen.append(spend.pending(USER))

    async def call():
        with turn.hold("generate_image", {}):
            await asyncio.to_thread(provider)

    running = asyncio.create_task(call())
    await asyncio.to_thread(started.wait, 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert spend.pending(USER) == pytest.approx(0.20)
    answered.set()
    for _ in range(100):
        if seen and spend.pending(USER) == pytest.approx(0.15):
            break
        await asyncio.sleep(0.01)
    assert seen == [pytest.approx(0.20)] and spend.pending(USER) == pytest.approx(0.15)  # what it really cost
    turn.close()


def test_usage_is_settled_in_one_step(tracker):
    """Worker threads add usage while the turn's rows are written: each addition is in a row once."""
    trace = ToolTrace()
    stop, added = threading.Event(), [0] * 4

    def work(i):
        while not stop.is_set():
            trace.add_usage({"input_tokens": 1}, model=f"m{i % 2}", cost_usd=0.001)
            added[i] += 1

    workers = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for w in workers:
        w.start()
    late, lock = [], threading.Lock()

    def store_late(model, counts, cost):
        with lock:
            late.append(counts["input_tokens"])

    time.sleep(0.02)
    stored = trace.settle(store_late)
    time.sleep(0.02)
    stop.set()
    for w in workers:
        w.join()
    assert sum(u["input_tokens"] for u in stored.values()) + sum(late) == sum(added) and late
    assert stored["m0"]["cost_usd"] == pytest.approx(stored["m0"]["input_tokens"] * 0.001)


async def test_a_turn_becomes_the_users_when_they_join_it(tracker):
    """The day's budget ends the admin's scheduled task, but not once the admin has written to it."""
    pay(tracker, 60, OTHER)
    joined = False
    turn = spend.TurnSpend(ADMIN, ToolTrace(), unattended=lambda: not joined)
    assert turn.unattended and "today" in await turn.exhausted()
    joined = True
    assert not turn.unattended and await turn.exhausted() is None


@pytest.mark.parametrize("name, args, cost", [
    ("send_voice_message", {"text": "x" * 5000}, 0.5), ("send_voice_message", {}, 0), ("run_subagent", {"task": "t"}, 0.10),
    ("run_subagent", {"model": "fast"}, 0.02), ("read_file", {}, 0),
])
def test_what_a_call_may_cost(name, args, cost):
    assert models.estimate_tool_cost(name, args) == pytest.approx(cost)


def test_the_moment_given_is_never_too_early(tracker):
    """It is shown to the minute: at 12:34:56 the user must not be told 12:34."""
    pay(tracker, 26, days=3)
    exact = datetime.now(timezone.utc) + timedelta(days=27)
    at = limits.get_quota(USER).frees_at
    assert (at.second, at.microsecond) == (0, 0) and timedelta(seconds=-1) <= at - exact <= timedelta(minutes=1)


def test_the_users_own_limit_is_named_first(tracker):
    """The day's budget is over at midnight; theirs is not, and the admin can help with it."""
    pay(tracker, 60)
    quota = limits.get_quota(USER)
    assert quota.total_reached and quota.blocked_by == "budget" and quota.frees_at > spend.next_day()


def test_a_notice_until_a_moment(tracker):
    soon = datetime.now(timezone.utc) + timedelta(hours=1)
    assert tracker.claim_notice("k", until=soon) and not tracker.claim_notice("k", until=soon + timedelta(days=9))
    tracker.clear_notice("k")
    assert tracker.claim_notice("k", until=soon - timedelta(hours=2)) and tracker.claim_notice("k", until=soon)


def test_setting_the_same_budget_again_changes_nothing(tracker):
    assert tracker.set_user_budget(USER, 50) and not tracker.set_user_budget(USER, 50.0)
    assert tracker.set_user_budget(USER, None) and not tracker.set_user_budget(USER, None)


async def test_a_failing_check_holds_no_queued_message_back(tracker, monkeypatch):
    assert await limits.out_of_money(USER) is None
    pay(tracker, 26)
    assert (await limits.out_of_money(USER)).budget_reached
    monkeypatch.setattr(limits, "get_quota", lambda *a, **kw: 1 / 0)
    assert await limits.out_of_money(USER) is None
