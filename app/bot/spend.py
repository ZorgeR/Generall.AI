"""Spending limits in dollars: per user over 30 days, and for everyone together per UTC day.

The action limit (``bot.limits``) counts messages and tool calls, but a video costs a thousand times
more than asking for the time. These limits count money, from the estimates in ``models.py`` that
``usage_events`` keeps. The amounts, 0 = no limit, first match wins:

* a user: the one the admin gave this user, the one set for each user, ``USER_BUDGET_USD``;
* every day: the one the admin set for every day, ``DAILY_BUDGET_USD``. One given for today only counts
  when it is the larger one.

The admin sets them in ``/stats`` and they are kept in ``stats.db``, so they apply at once and outlive a
deploy; the environment variables only count until then.

Who is held back: users by both. The admin's own messages by neither, but everything they cost
counts towards the day; the admin's scheduled tasks and other turns nobody is waiting for
(``unattended``) stop with the day's budget, since a task gone wrong is what that one is for.

``TurnSpend`` is the turn's side of it. ``usage_events`` is written when a turn ends, so what running
turns have spent so far, and what the expensive calls under way are expected to cost (``hold``), is
kept here in memory and counted on top. The agent core only sees ``exhausted`` (before each further
model call) and ``hold`` (before an expensive tool). Every dollar is counted once: what a call is
billed for is taken off its hold, and a turn leaves the memory before its rows are written. So
whoever adds the two up reads the database first and ``pending`` second: at worst a finishing turn
is missing for a moment, never there twice.

``status`` and everything that calls it reads SQLite: blocking, but indexed and quick, as the quota is.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator

import content_log
from bot.auth import auth
from bot.config import config

logger = logging.getLogger(__name__)

WINDOW_DAYS = 30
DAY, USER = "day", "user"  # the two budgets that can be set for good: of everyone per day, of each user
ALERT_LEVELS = (100, 80)  # percent of the day's budget at which the admin is told, highest first

_turns: set["TurnSpend"] = set()  # running turns whose usage is not in stats.db yet
_holds: dict["Hold", float] = {}  # expensive calls under way: what is expected of them and not billed yet, in USD
_holds_lock = threading.Lock()  # providers are called from worker threads
_current: ContextVar["Hold | None"] = ContextVar("current_hold", default=None)  # of the call this code runs for


def reset() -> None:
    """Forget the running turns (tests)."""
    _turns.clear()
    _holds.clear()


def _tracker():
    from stats import stats_tracker  # lazy: importing stats creates data/stats.db

    return stats_tracker


def usd(amount: float) -> str:
    return f"${amount:,.2f}"


def today() -> str:
    """The UTC day the shared budget is counted for."""
    return datetime.now(timezone.utc).date().isoformat()


def next_day() -> datetime:
    """When the next UTC day, and with it the next shared budget, begins."""
    now = datetime.now(timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)


@dataclass(frozen=True)
class Spend:
    """Where a user stands; a budget of None means no limit."""

    user_usd: float
    user_budget: float | None
    total_usd: float
    total_budget: float | None
    budget_is_default: bool = True

    @property
    def user_left(self) -> float | None:
        return None if self.user_budget is None else self.user_budget - self.user_usd

    @property
    def total_left(self) -> float | None:
        return None if self.total_budget is None else self.total_budget - self.total_usd

    @property
    def blocked_by(self) -> str | None:
        """"total" (everyone's budget for today is used up), "budget" (the user's own), or None."""
        if self.total_left is not None and self.total_left <= 0:
            return "total"
        if self.user_left is not None and self.user_left <= 0:
            return "budget"
        return None


def _turn_cost(trace: Any) -> float:
    return sum(trace.model_cost(model) or 0.0 for model in list(trace.usage_by_model))


def pending(user_id: str | None = None) -> float:
    """What is spent or about to be, but not recorded yet, by one user or by everyone."""
    turns = sum(_turn_cost(t.trace) for t in list(_turns) if user_id is None or t.user_id == user_id)
    holds = sum(cost for hold, cost in list(_holds.items()) if user_id is None or hold.user_id == user_id)
    return turns + holds


def server_budget(kind: str) -> float | None:
    """What the environment says, None = no limit; it counts until the admin sets an amount."""
    return (config.daily_budget_usd if kind == DAY else config.user_budget_usd) or None


def default_budget(kind: str) -> float | None:
    """The budget of every ``DAY`` for everyone together, or of each ``USER`` without one of their own;
    None = no limit."""
    own = _tracker().get_default_budget(kind)
    return server_budget(kind) if own is None else own or None


def day_budget() -> float | None:
    """Today's budget for everyone together, None when there is none: that of every day, or what the admin
    gave today when that is more. So a change for every day never takes back what today was given."""
    own, usual = _tracker().get_day_budget(today()), default_budget(DAY)
    if own is None or usual is None:
        return usual
    return max(own, usual) if own else None


def status(user_id: str, *, unattended: bool = False) -> Spend:
    """The numbers that apply to this user now (``unattended``: to a turn nobody is waiting for)."""
    user_id = str(user_id)
    tracker = _tracker()
    admin = auth.is_admin(user_id)
    own = None if admin else tracker.get_user_budget(user_id)
    budget = None if admin else default_budget(USER) if own is None else own or None
    total_budget = None if admin and not unattended else day_budget()
    return Spend(
        user_usd=tracker.get_spend(user_id, WINDOW_DAYS) + pending(user_id),
        user_budget=budget,
        total_usd=tracker.get_spend_today() + pending(),
        total_budget=total_budget,
        budget_is_default=own is None,
    )


def record(user_id: str | None, model: str, cost_usd: float, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
    """Record a paid call made outside the agent loop (a transcription, a voice reply, a described
    document) as a usage row of its own. Blocking, never raises."""
    if not user_id:
        return
    _billed(cost_usd)
    try:
        _tracker().track_usage(str(user_id), model=model, api_calls=1, input_tokens=input_tokens, output_tokens=output_tokens,
                               cost_usd=cost_usd)
    except Exception as e:  # noqa: BLE001 - accounting never breaks the call it counts
        logger.warning("Could not record the cost of %s for %s: %s", model, user_id, content_log.error(e))


# ---- a running turn --------------------------------------------------------------------------------
class BudgetError(Exception):
    """An expensive call was not started; the text is the tool result the model reads."""

    def __init__(self, cost: float, left: float, *, total: bool) -> None:
        self.cost, self.left, self.total = cost, max(0.0, left), total
        whose = "the bot's budget for today" if total else f"the user's {WINDOW_DAYS}-day budget"
        super().__init__(
            f"Error: not started. This costs about {usd(cost)} and only {usd(self.left)} of {whose} is left. "
            "Do not try it again in this turn; tell the user. /usage shows what they have left."
        )


async def exhausted(user_id: str, *, unattended: bool = False) -> str | None:
    """Why nothing more may be spent for this user now, or None. A failing check never stops anything."""
    try:
        now = await asyncio.to_thread(status, user_id, unattended=unattended)
    except Exception as e:  # noqa: BLE001 - SQLite busy; the next check asks again
        logger.warning("Could not check the budget of %s: %s", user_id, content_log.error(e))
        return None
    if now.blocked_by == "total":
        return "the bot's budget for today is used up"
    if now.blocked_by == "budget":
        return f"the user's budget of {usd(now.user_budget or 0)} for {WINDOW_DAYS} days is used up"
    return None


def hold(user_id: str, tool_name: str, tool_args: Any, *, unattended: bool = False) -> "Hold | None":
    """Set the expected cost of a call aside until the hold is released; None when it costs nothing
    worth it. Raises ``BudgetError`` when that much is not left. Call it on the event loop: calls
    of one batch are checked one after the other, so together they cannot pass the limit."""
    from models import estimate_tool_cost

    cost = estimate_tool_cost(tool_name, tool_args)
    if cost <= 0:
        return None
    try:
        now = status(user_id, unattended=unattended)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not check the budget of %s: %s", user_id, content_log.error(e))
        return Hold(user_id, cost)
    for left, total in ((now.user_left, False), (now.total_left, True)):
        if left is not None and cost > left:
            logger.info("%s of %s not started: about %s, %s left", tool_name, user_id, usd(cost), usd(max(0.0, left)))
            raise BudgetError(cost, left, total=total)
    return Hold(user_id, cost)


class Hold:
    """Money set aside for one call. ``with hold:`` around the call takes what it is billed for off the
    money set aside, and releases the rest at the end; a provider that is still working then (Stop cannot
    interrupt a worker thread) keeps it until it has answered (``paid_request``)."""

    def __init__(self, user_id: str, cost: float) -> None:
        self.user_id = str(user_id)
        self._requests, self._over, self._token = 0, False, None
        with _holds_lock:
            _holds[self] = cost

    def __enter__(self) -> "Hold":
        self._token = _current.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        _current.reset(self._token)
        self.release()

    def bill(self, cost: float) -> None:
        with _holds_lock:
            if self in _holds:
                _holds[self] = max(0.0, _holds[self] - cost)

    def release(self) -> None:
        """The call is over. Idempotent."""
        self._change(over=True)

    def _change(self, *, requests: int = 0, over: bool = False) -> None:
        with _holds_lock:
            self._requests += requests
            self._over = self._over or over
            if self._over and not self._requests:
                _holds.pop(self, None)


def _billed(cost_usd: float | None) -> None:
    """A cost is about to be counted: it uses up the money set aside for the call it belongs to."""
    current = _current.get()
    if current is not None and cost_usd:
        current.bill(cost_usd)


@contextmanager
def paid_request() -> Iterator[None]:
    """Around a provider's call and the counting of its cost, in the worker thread that makes it. A
    stopped turn does not wait for that thread, but the call is billed all the same: its money stays
    set aside until then. Entered in the thread itself, so a call that never starts holds nothing."""
    current = _current.get()
    if current is None:
        yield
        return
    current._change(requests=1)
    try:
        yield
    finally:
        current._change(requests=-1)


def abandoned() -> bool:
    """Is the call this code runs for over already (Stop, /cancel, a failed turn)? Its worker thread goes on."""
    current = _current.get()
    return current is not None and current._over


class TurnSpend:
    """The spending of one turn while it runs (``run_turn`` opens it, ``close`` before its usage is stored).

    ``unattended`` may be a function: a turn nobody was waiting for can become the user's own, when
    they write to it while it runs."""

    def __init__(self, user_id: str, trace: Any, *, unattended: bool | Callable[[], bool] = False) -> None:
        self.user_id = str(user_id)
        self.trace = trace
        self._unattended = unattended
        trace.on_cost = _billed
        _turns.add(self)

    @property
    def unattended(self) -> bool:
        return bool(self._unattended() if callable(self._unattended) else self._unattended)

    def close(self) -> None:
        """The turn's usage goes to ``usage_events`` now: stop counting it here. Idempotent."""
        _turns.discard(self)

    async def exhausted(self) -> str | None:
        """Why the turn must come to an end now, for the model, or None."""
        return await exhausted(self.user_id, unattended=self.unattended)

    def hold(self, tool_name: str, tool_args: Any) -> Hold | None:
        return hold(self.user_id, tool_name, tool_args, unattended=self.unattended)


# ---- telling the admin -------------------------------------------------------------------------------
def _alert_key(level: int, budget: float) -> str:
    # The amount is part of the key: after the admin raised today's budget the levels count anew.
    return f"daily{level}:{today()}:{budget:g}"


def due_alert() -> tuple[int, float, float] | None:
    """(percent, spent, budget) the first time today's spending passes a level of ``ALERT_LEVELS``."""
    budget = day_budget()
    if budget is None:
        return None
    spent = _tracker().get_spend_today() + pending()
    passed = [level for level in ALERT_LEVELS if spent >= budget * level / 100]
    fresh = [level for level in passed if _tracker().claim_notice(_alert_key(level, budget))]
    return (passed[0], spent, budget) if passed and passed[0] in fresh else None


def forget_alert(level: int, budget: float) -> None:
    """The admin could not be told: the next check says it again."""
    _tracker().clear_notice(_alert_key(level, budget))
