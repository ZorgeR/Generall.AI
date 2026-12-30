"""Reminder persistence shared by the agent tool, the scheduler and the /reminders UI.

All read-modify-write cycles go through ``update()`` which holds a per-user
``asyncio.Lock`` so the scheduler, the UI and the agent tool cannot clobber
each other's writes.

Reminder record shape (the ``processing_since`` field is used while an agent reminder is
queued/running; ``timezone``, ``weekdays`` and the ``last_result`` / ``quiet_runs`` fields came
with the v3 wave)::

    {id, user_id, text, time (ISO UTC), type: "user"|"agent", status: "pending"|"processing"|"completed"|"failed",
     created_at, is_periodic, period_type, period_interval, last_triggered, next_trigger,
     [enabled], [completed_at], [agent_response], [processing_since],
     [timezone: IANA name the reminder was scheduled in], [weekdays: [0..6], Monday = 0, daily reminders only],
     [last_result: "quiet"|"answered"], [quiet_runs: int], [snoozed_from: id]}

Times are stored in UTC. ``calculate_next_trigger`` steps daily/weekly/monthly periods in the
reminder's own zone (wall-clock time, so "every day at 9" stays at 9 across a DST change) and
skips the days a ``weekdays`` list leaves out; hourly periods are absolute.

The file sits in the sandbox's workspace, so it is read and written through ``safe_files``: a link
or a FIFO in its place counts as no file. One that is there but is not a JSON list is never written
over: ``update`` keeps a copy next to it first (``reminders.json.broken-<time>``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import safe_files

logger = logging.getLogger(__name__)

PERIOD_TYPES = ("hourly", "daily", "weekly", "monthly")
WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MAX_FILE_BYTES = 8 * 1024 * 1024  # one user's reminders.json; the scheduler reads it every 10 s


def period_delta(period_type: str, interval: int) -> timedelta:
    interval = int(interval)
    if period_type == "hourly":
        return timedelta(hours=interval)
    if period_type == "daily":
        return timedelta(days=interval)
    if period_type == "weekly":
        return timedelta(weeks=interval)
    if period_type == "monthly":
        return timedelta(days=30 * interval)
    raise ValueError(f"Unknown period type: {period_type}")


def zone_or_utc(tz: Any) -> ZoneInfo | timezone:
    """``ZoneInfo`` for a stored zone name (or a ``ZoneInfo`` as is); UTC for "" / None / unknown."""
    if isinstance(tz, ZoneInfo):
        return tz
    if not tz:
        return timezone.utc
    try:
        return ZoneInfo(str(tz))
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("Unknown reminder time zone %r, using UTC", tz)
        return timezone.utc


def clean_weekdays(weekdays: Any) -> list[int] | None:
    """Sorted, de-duplicated weekday numbers (0 = Monday .. 6 = Sunday); None when nothing was given.

    Raises ``ValueError`` for anything that is not an int in 0..6 or for an empty list."""
    if weekdays is None:
        return None
    if isinstance(weekdays, (str, bytes)) or not hasattr(weekdays, "__iter__"):
        raise ValueError("weekdays must be a list of integers 0 (Monday) .. 6 (Sunday)")
    days: set[int] = set()
    for item in weekdays:
        if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 6:
            raise ValueError("weekdays must be a list of integers 0 (Monday) .. 6 (Sunday)")
        days.add(item)
    if not days:
        raise ValueError("weekdays must name at least one day")
    return sorted(days)


def _allowed_day(moment: datetime, weekdays: list[int] | None, tz: ZoneInfo | timezone) -> bool:
    return not weekdays or moment.astimezone(tz).weekday() in weekdays


def first_allowed_trigger(first: datetime, weekdays: list[int] | None, tz: Any = None) -> datetime:
    """``first`` itself, or the same local time on the next day in ``weekdays`` (in zone ``tz``)."""
    zone = zone_or_utc(tz)
    moment = first
    for _ in range(8):
        if _allowed_day(moment, weekdays, zone):
            return moment
        moment = (moment.astimezone(zone) + timedelta(days=1)).astimezone(timezone.utc)
    return first  # unreachable with a valid list; never loop forever on a corrupt record


def calculate_next_trigger(
    reminder_time: str, period_type: str, period_interval: int, weekdays: Any = None, tz: Any = None,
) -> datetime:
    """Next trigger strictly in the future, stepping from ``reminder_time`` by the period.

    Daily, weekly and monthly steps are wall-clock steps in zone ``tz`` (an IANA name or ``ZoneInfo``;
    None = UTC), so a local 09:00 stays 09:00 across a DST change; hourly steps are absolute. With a
    ``weekdays`` list (daily reminders) days outside the list are skipped."""
    now = datetime.now(timezone.utc)
    last = parse_time(reminder_time)
    step = period_delta(period_type, period_interval)
    if step <= timedelta(0):
        raise ValueError("period_interval must be positive")
    zone = zone_or_utc(tz)
    days = clean_weekdays(weekdays)
    if period_type == "hourly":
        zone_for_step: ZoneInfo | timezone = timezone.utc
    else:
        zone_for_step = zone
    local = last.astimezone(zone_for_step)
    for _ in range(100_000):  # bounded: a reminder far in the past still terminates
        local = local + step  # aware + timedelta = wall-clock arithmetic in zone_for_step
        candidate = local.astimezone(timezone.utc)
        if candidate > now and _allowed_day(candidate, days, zone):
            return candidate
    raise ValueError("could not find the next trigger time")


def parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def new_reminder_id(existing: list[dict]) -> str:
    taken = {str(r.get("id")) for r in existing}
    while True:
        candidate = uuid.uuid4().hex[:8]
        if candidate not in taken:
            return candidate


class RemindersStore:
    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self._locks: dict[str, asyncio.Lock] = {}
        self._reported: set[str] = set()  # users whose unreadable file is in the log already

    def path(self, user_id: str) -> Path:
        return self.base_dir / str(user_id) / "reminders" / "reminders.json"

    def exists(self, user_id: str) -> bool:
        return safe_files.is_file(self.path(user_id), root=self.base_dir)

    def _lock(self, user_id: str) -> asyncio.Lock:
        return self._locks.setdefault(str(user_id), asyncio.Lock())

    def user_ids(self) -> Iterator[str]:
        try:
            with os.scandir(self.base_dir) as entries:  # trusted path: the data root, no workspace yet
                names = [entry.name for entry in entries if entry.is_dir(follow_symlinks=False)]
        except FileNotFoundError:
            names = []
        return (name for name in names if self.exists(name))

    def _read(self, user_id: str) -> tuple[list[dict], Exception | None]:
        """The stored reminders, and what is wrong with a file that is there but cannot be read (it
        may still be recovered by hand). A link or a FIFO in its place is nothing of ours: empty."""
        user_id = str(user_id)
        reminders: list[dict] = []
        problem = broken = None
        try:
            data = safe_files.read_json(self.path(user_id), MAX_FILE_BYTES, root=self.base_dir)
            if not isinstance(data, list):
                raise ValueError("not a JSON list")
            reminders = [r for r in data if isinstance(r, dict)]
        except FileNotFoundError:
            pass
        except safe_files.UnsafePath as e:
            problem = e
        except Exception as e:  # noqa: BLE001 - too large, not UTF-8, not JSON, nested too deeply ...
            problem = broken = e
        if problem is None:
            self._reported.discard(user_id)
        elif user_id not in self._reported:
            self._reported.add(user_id)
            logger.error("Error reading reminders for %s: %s", user_id, problem)
        return reminders, broken

    def _write(self, user_id: str, reminders: list[dict]) -> None:
        path = self.path(user_id)
        safe_files.ensure_dir(path.parent, root=self.base_dir)
        safe_files.write_json(path, reminders, root=self.base_dir)

    def _keep_broken(self, user_id: str, broken: Exception) -> None:
        """Copy the unreadable file aside before it is replaced. One that cannot be copied (too
        large, an I/O error) stays, and the write is refused."""
        if isinstance(broken, OSError):
            raise broken
        path = self.path(user_id)
        kept = path.with_name(f"{path.name}.broken-{datetime.now(timezone.utc):%Y%m%d%H%M%S}")
        safe_files.write_bytes(kept, safe_files.read_bytes(path, MAX_FILE_BYTES, root=self.base_dir), root=self.base_dir)
        logger.warning("The unreadable reminders file of %s was kept as %s", user_id, kept.name)

    async def load(self, user_id: str) -> list[dict]:
        async with self._lock(user_id):
            return self._read(user_id)[0]

    async def save(self, user_id: str, reminders: list[dict]) -> None:
        async with self._lock(user_id):
            self._write(user_id, reminders)

    async def update(self, user_id: str, mutate: Callable[[list[dict]], Any]) -> Any:
        """Load, apply ``mutate(reminders)`` in place, persist if anything changed, return its result."""
        async with self._lock(user_id):
            reminders, broken = self._read(user_id)
            before = json.dumps(reminders, sort_keys=True, ensure_ascii=False)
            result = mutate(reminders)
            if json.dumps(reminders, sort_keys=True, ensure_ascii=False) != before:
                if broken is not None:
                    self._keep_broken(user_id, broken)
                self._write(user_id, reminders)
            return result

    async def add(self, user_id: str, reminder: dict) -> dict:
        def _add(reminders: list[dict]) -> dict:
            reminder.setdefault("id", new_reminder_id(reminders))
            reminders.append(reminder)
            return reminder

        return await self.update(user_id, _add)


reminders_store = RemindersStore()
