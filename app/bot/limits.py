"""Per-user action quota (rolling 30 days), backed by stats.db.

``get_quota`` is the whole picture: the limit, the actions that count against it, the extra
actions the admin gave (bonus, used once the limit is used up) and the limit resets the user can
still spend (``/usage``). Blocking SQLite: call it in a worker thread outside the middleware.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from bot.auth import auth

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

    @property
    def allowed(self) -> bool:
        return not self.limit or self.used < self.limit or self.bonus_left > 0

    @property
    def resets(self) -> int:
        return sum(t.left for t in self.tickets)

    @property
    def can_reset(self) -> bool:
        return bool(self.limit and self.resets and self.used)


def get_quota(user_id: str) -> Quota:
    from stats import DEFAULT_ACTION_LIMIT, stats_tracker  # lazy: importing stats creates data/stats.db

    user_id = str(user_id)
    if auth.is_admin(user_id):
        return Quota(used=0, limit=None)
    data = stats_tracker.get_quota(user_id, days=LIMIT_WINDOW_DAYS)
    limit = DEFAULT_ACTION_LIMIT if data["limit"] is None else data["limit"]
    return Quota(
        used=data["used"],
        limit=limit or None,
        is_default=data["limit"] is None,
        bonus_left=data["bonus_left"],
        bonus_total=data["bonus_total"],
        tickets=tuple(
            ResetTickets(t["left"], datetime.fromisoformat(t["expires_at"]) if t["expires_at"] else None)
            for t in data["tickets"]
        ),
    )


def check_user_limits(user_id: str) -> tuple[bool, int, int | None]:
    """Return (allowed, used, limit). ``limit`` is None when unlimited (admin, 0)."""
    from stats import stats_tracker

    if not auth.is_admin(user_id):
        stats_tracker.ensure_user_limit(str(user_id))
    quota = get_quota(user_id)
    return quota.allowed, quota.used, quota.limit


def usage_line(user_id: str, limit: int | None) -> str:
    """Markdown v1 usage line for status messages, or '' when unlimited."""
    if not limit:
        return ""
    quota = get_quota(user_id)
    bonus = f" · bonus {quota.bonus_left} left" if quota.bonus_left else ""
    return f"📊 *Usage:* _{quota.used}/{limit} actions (30d){bonus}_\n"


def limit_reached_text(quota: Quota) -> str:
    """Why a message was not taken, short enough for a callback alert (200 characters)."""
    text = f"⚠️ You've reached your action limit ({quota.used}/{quota.limit} for {LIMIT_WINDOW_DAYS} days)."
    if quota.can_reset:
        return f"{text} You have {plural(quota.resets, 'limit reset')}: use one in /usage and send your message again."
    return f"{text} Contact admin."


def plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"
