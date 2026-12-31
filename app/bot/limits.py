"""Whether a user may start another turn: the action quota (rolling 30 days) and the budgets.

``get_quota`` is the whole picture: the limit, the actions that count against it, the extra
actions the admin gave (bonus, used once the limit is used up), the limit resets the user can
still spend (``/usage``), and what they have spent of their budget in dollars (``bot.spend``;
a limit reset or a bonus does not change that one). ``blocked_by`` says which of them is used up,
``frees_at`` when that is over. ``admit`` is the same for a turn about to start. Blocking SQLite: call
it in a worker thread outside the middleware.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

import content_log
from bot import spend, timezones
from bot.auth import auth

logger = logging.getLogger(__name__)

LIMIT_WINDOW_DAYS = 30


@dataclass(frozen=True)
class ResetTickets:
    """Limit resets that came together: how many are left and until when (None = no expiry date)."""

    left: int
    expires_at: datetime | None


@dataclass(frozen=True)
class Quota:
    used: int
    limit: int | None  # None = unlimited (admin, 0)
    is_default: bool = False  # the user has no limit of their own yet
    bonus_left: int = 0
    bonus_total: int = 0  # of the bonuses that are not used up
    tickets: tuple[ResetTickets, ...] = ()  # soonest expiry first
    spent_usd: float = 0.0  # estimated, the same 30 days
    budget_usd: float | None = None  # None = unlimited
    budget_is_default: bool = True
    total_reached: bool = False  # everyone's budget for today is used up, and that holds this user back
    frees_at: datetime | None = None  # when a used-up limit lets the user go on; None when it is unknown

    @property
    def actions_left(self) -> bool:
        return not self.limit or self.used < self.limit or self.bonus_left > 0

    @property
    def budget_reached(self) -> bool:
        return self.budget_usd is not None and self.spent_usd >= self.budget_usd

    @property
    def blocked_by(self) -> str | None:
        """What is used up: "budget" (the user's own), "actions", "total" (the bot's budget for today), or
        None. The user's own come first: they end last (``frees_at``), and the admin can help with them."""
        if self.budget_reached:
            return "budget"
        if not self.actions_left:
            return "actions"
        return "total" if self.total_reached else None

    @property
    def allowed(self) -> bool:
        return self.blocked_by is None

    @property
    def resets(self) -> int:
        return sum(t.left for t in self.tickets)

    @property
    def can_reset(self) -> bool:
        """A limit reset would do something: it brings back actions, not money. So not while the user's own budget
        is used up, and with that of the day only when the actions are used up too (they go on at midnight)."""
        return bool(self.limit and self.resets and self.used) and self.blocked_by in (None, "actions")


def _actions(user_id: str) -> dict[str, Any]:
    """The part of a ``Quota`` that counts actions."""
    from stats import DEFAULT_ACTION_LIMIT, stats_tracker  # lazy: importing stats creates data/stats.db

    if auth.is_admin(user_id):
        return {"used": 0, "limit": None}
    data = stats_tracker.get_quota(user_id, days=LIMIT_WINDOW_DAYS)
    limit = DEFAULT_ACTION_LIMIT if data["limit"] is None else data["limit"]
    return {
        "used": data["used"],
        "limit": limit or None,
        "is_default": data["limit"] is None,
        "bonus_left": data["bonus_left"],
        "bonus_total": data["bonus_total"],
        "tickets": tuple(
            ResetTickets(t["left"], datetime.fromisoformat(t["expires_at"]) if t["expires_at"] else None)
            for t in data["tickets"]
        ),
    }


def get_quota(user_id: str, *, unattended: bool = False) -> Quota:
    """``unattended``: for a turn nobody is waiting for (a scheduled task). The day's budget holds
    those back for the admin too, whose own messages always get through."""
    user_id = str(user_id)
    money = spend.status(user_id, unattended=unattended)
    quota = Quota(
        **_actions(user_id),
        spent_usd=money.user_usd,
        budget_usd=money.user_budget,
        budget_is_default=money.budget_is_default,
        total_reached=money.blocked_by == "total",
    )
    return quota if quota.allowed else replace(quota, frees_at=_frees_at(user_id, quota))


def admit(user_id: str, *, unattended: bool = False) -> Quota:
    """The quota for a turn that is about to start: every way into the agent asks here first."""
    from stats import stats_tracker

    if not auth.is_admin(user_id):
        stats_tracker.ensure_user_limit(str(user_id))
    return get_quota(user_id, unattended=unattended)


def _money_only(user_id: str) -> Quota:
    quota = replace(get_quota(user_id), limit=None)
    return quota if quota.allowed else replace(quota, frees_at=_frees_at(str(user_id), quota))


async def out_of_money(user_id: str) -> Quota | None:
    """The quota of a user for whom nothing more may be spent now, else None: for what was let in before
    (a queued message) or counts as no action (🔊 Listen). It speaks of the money only, whatever else is used
    up. A failing check holds nobody back."""
    try:
        quota = await asyncio.to_thread(_money_only, user_id)
    except Exception as e:  # noqa: BLE001 - SQLite busy
        logger.warning("Could not check the budget of %s: %s", user_id, content_log.error(e))
        return None
    return quota if quota.budget_reached or quota.total_reached else None


def _frees_at(user_id: str, quota: Quota) -> datetime | None:
    """When the user can go on without anyone's help: the latest moment when more than one limit is used up,
    None when one of them is not known (used up only by what a running turn has spent so far)."""
    from stats import stats_tracker

    moments: list[datetime | None] = []
    if quota.total_reached:
        moments.append(spend.next_day())
    if quota.budget_reached:
        at = stats_tracker.spend_frees_at(user_id, quota.budget_usd, LIMIT_WINDOW_DAYS)
        moments.append(datetime.fromisoformat(at) if at else None)
    if quota.limit and not quota.actions_left:
        at = stats_tracker.actions_free_at(user_id, quota.limit, LIMIT_WINDOW_DAYS)
        moments.append(datetime.fromisoformat(at) if at else None)
    at = max(moments, default=None) if None not in moments else None
    if at is not None and (at.second or at.microsecond):  # shown to the minute: name one that is over then
        at = at.replace(second=0, microsecond=0) + timedelta(minutes=1)
    return at


def usage_line(user_id: str, limit: int | None) -> str:
    """Markdown v1 usage line for status messages, or '' when unlimited."""
    if not limit:
        return ""
    actions = _actions(str(user_id))
    bonus = f" · bonus {actions['bonus_left']} left" if actions.get("bonus_left") else ""
    return f"📊 *Usage:* _{actions['used']}/{limit} actions (30d){bonus}_\n"


def limit_reason(quota: Quota) -> str:
    """What is used up, as the middle of a sentence (plain text)."""
    if quota.blocked_by == "total":
        return "the bot has used its budget for today"
    if quota.blocked_by == "budget":
        return f"you've used your budget ({spend.usd(quota.spent_usd)} of {spend.usd(quota.budget_usd or 0)} for {LIMIT_WINDOW_DAYS} days)"
    return f"you've reached your action limit ({quota.used}/{quota.limit} for {LIMIT_WINDOW_DAYS} days)"


def limit_reached_text(quota: Quota, zone: Any = None, *, reset_hint: bool = True) -> str:
    """What is used up and when the user can go on (in their ``zone``), as plain text short enough
    for a callback alert (200 characters). Without ``reset_hint`` limit resets are not mentioned."""
    reason = limit_reason(quota)
    text = f"⚠️ {reason[0].upper()}{reason[1:]}."
    if reset_hint and quota.blocked_by == "actions" and quota.can_reset:
        if quota.total_reached:  # the reset does not help before the bot has a new budget
            return f"{text} Use a limit reset in /usage, then write again from {timezones.format_local(spend.next_day(), zone)}."
        return f"{text} You have {plural(quota.resets, 'limit reset')}: use one in /usage and send your message again."
    if quota.frees_at is not None:
        text += f" You can go on from {timezones.format_local(quota.frees_at, zone)}."
    return text


def plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"
