"""
Stats tracking module for tracking bot usage statistics.
Uses SQLite for thread-safe, atomic operations.
Tracks messages received/sent, tools used, describe operations, and media groups.
"""
import sqlite3
import os
import json
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple
from contextlib import contextmanager

import safe_files

STATS_DB = "data/stats.db"
DEFAULT_ACTION_LIMIT = 50


class StatsTracker:
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if StatsTracker._initialized:
            return
        StatsTracker._initialized = True
        self._init_db()
    
    def _init_db(self) -> None:
        """Initialize the SQLite database and create tables if needed"""
        os.makedirs(os.path.dirname(STATS_DB), exist_ok=True)
        
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS stats_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_subtype TEXT,
                    extra_data TEXT,
                    timestamp TEXT NOT NULL
                )
            """)
            
            # Create indexes for efficient queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_timestamp 
                ON stats_events(user_id, timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_event_type_timestamp 
                ON stats_events(event_type, timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON stats_events(timestamp)
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_limits (
                    user_id TEXT PRIMARY KEY,
                    action_limit INTEGER NOT NULL
                )
            """)
            # Token accounting: one row per model per turn (bot/agent_runner.record_usage)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS usage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    model TEXT NOT NULL,
                    api_calls INTEGER NOT NULL DEFAULT 0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                    tool_calls INTEGER NOT NULL DEFAULT 0,
                    duration_s REAL NOT NULL DEFAULT 0,
                    cost_usd REAL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_user_ts ON usage_events(user_id, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_events(timestamp)")
            self._init_grants(conn)
            self._init_budgets(conn)
            conn.commit()

    @staticmethod
    def _init_grants(conn: sqlite3.Connection) -> None:
        """What the admin gives users on top of the action limit: bonuses and limit resets."""
        # The bonus that paid for an event; NULL = it counts against the limit. Added to existing databases.
        if "bonus_id" not in {row["name"] for row in conn.execute("PRAGMA table_info(stats_events)")}:
            conn.execute("ALTER TABLE stats_events ADD COLUMN bonus_id INTEGER")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS limit_bonuses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                amount INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_bonus_user ON limit_bonuses(user_id)")
        # One admin action ("2 resets for everyone until Jan 7") and the notification text that goes with it
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reset_campaigns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                audience TEXT NOT NULL,
                resets INTEGER NOT NULL,
                expires_at TEXT,
                text TEXT NOT NULL,
                entities TEXT NOT NULL,
                report_chat_id INTEGER NOT NULL,
                report_message_id INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        # A user's share of a campaign, and whether they were told (the outbox of bot/broadcast.py)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reset_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                campaign_id INTEGER NOT NULL,
                user_id TEXT NOT NULL,
                resets INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT,
                notice TEXT NOT NULL DEFAULT 'pending'
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ticket_user ON reset_tickets(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ticket_campaign ON reset_tickets(campaign_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ticket_notice ON reset_tickets(notice)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS limit_resets (
                user_id TEXT PRIMARY KEY,
                reset_at TEXT NOT NULL
            )
        """)
    
    @staticmethod
    def _init_budgets(conn: sqlite3.Connection) -> None:
        """Spending limits in USD (bot/spend.py) that differ from the configured defaults."""
        # A user's own 30-day budget; 0 = unlimited, no row = that of each user
        conn.execute("CREATE TABLE IF NOT EXISTS user_budgets (user_id TEXT PRIMARY KEY, budget_usd REAL NOT NULL)")
        # Everyone's budget for one UTC day (YYYY-MM-DD), raised by the admin; no row = that of every day
        conn.execute("CREATE TABLE IF NOT EXISTS day_budgets (day TEXT PRIMARY KEY, budget_usd REAL NOT NULL)")
        # The budgets the admin set for good: "day" (everyone together, every day), "user" (each user without
        # a row in user_budgets); no row = DAILY_BUDGET_USD / USER_BUDGET_USD
        conn.execute("CREATE TABLE IF NOT EXISTS default_budgets (kind TEXT PRIMARY KEY, budget_usd REAL NOT NULL)")
        # Things to be said or done once ("paused:<uid>", "daily80:<day>"), see claim_notice
        conn.execute("CREATE TABLE IF NOT EXISTS notices (key TEXT PRIMARY KEY, at TEXT NOT NULL)")

    @contextmanager
    def _get_connection(self):
        """Get a database connection with WAL mode for better concurrency"""
        conn = sqlite3.connect(STATS_DB, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")  # Write-Ahead Logging for concurrency
        conn.execute("PRAGMA busy_timeout=30000")  # 30 second timeout
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def _get_timestamp(self) -> str:
        """Get current UTC timestamp in ISO format"""
        return datetime.now(timezone.utc).isoformat()
    
    def _get_cutoff_timestamp(self, days: int) -> str:
        """Get timestamp for N days ago"""
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        return cutoff.isoformat()
    
    # ---- token accounting ---------------------------------------------------
    def track_usage(self, user_id: str, *, model: str, api_calls: int, input_tokens: int, output_tokens: int,
                    cache_read_tokens: int = 0, cache_write_tokens: int = 0, tool_calls: int = 0,
                    duration_s: float = 0.0, cost_usd: Optional[float] = None) -> None:
        """Record the token usage of one turn for one model (does not count against action limits)."""
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO usage_events (user_id, timestamp, model, api_calls, input_tokens, output_tokens, "
                "cache_read_tokens, cache_write_tokens, tool_calls, duration_s, cost_usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(user_id), self._get_timestamp(), model, int(api_calls), int(input_tokens), int(output_tokens),
                 int(cache_read_tokens), int(cache_write_tokens), int(tool_calls), float(duration_s), cost_usd),
            )
            conn.commit()

    def get_usage(self, user_id: Optional[str] = None, days: Optional[int] = None) -> Dict[str, Any]:
        """Totals (and per-model split) of usage_events for one user or everyone, last N days or all time."""
        where, params = [], []
        if user_id is not None:
            where.append("user_id = ?")
            params.append(str(user_id))
        if days is not None:
            where.append("timestamp >= ?")
            params.append(self._get_cutoff_timestamp(days))
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT model, COUNT(*) AS turns, SUM(api_calls) AS api_calls, SUM(input_tokens) AS input_tokens, "
                "SUM(output_tokens) AS output_tokens, SUM(cache_read_tokens) AS cache_read_tokens, "
                "SUM(cache_write_tokens) AS cache_write_tokens, SUM(tool_calls) AS tool_calls, SUM(cost_usd) AS cost_usd "
                f"FROM usage_events{clause} GROUP BY model ORDER BY input_tokens DESC",
                params,
            ).fetchall()
        totals = {"turns": 0, "api_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
                  "cache_write_tokens": 0, "tool_calls": 0, "cost_usd": 0.0, "models": {}}
        for r in rows:
            entry = {k: (r[k] or 0) for k in ("turns", "api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "tool_calls")}
            entry["cost_usd"] = float(r["cost_usd"] or 0.0)
            totals["models"][r["model"]] = entry
            for k in ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "tool_calls", "cost_usd"):
                totals[k] += entry[k]
            totals["turns"] = max(totals["turns"], int(entry["turns"]))  # one turn writes one row per model
        return totals

    # ---- windows and time series (the /stats views and charts) ---------------
    def _day_start(self, days_back: int) -> datetime:
        """UTC midnight ``days_back`` days before today."""
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        return today - timedelta(days=days_back)

    @staticmethod
    def _where(conditions: List[Tuple[str, Any]]) -> Tuple[str, List[Any]]:
        clause = " AND ".join(c for c, _ in conditions)
        return (" WHERE " + clause if clause else ""), [v for _, v in conditions]

    def get_window_totals(self, days: Optional[int] = 30, *, offset_days: int = 0,
                          user_id: Optional[str] = None) -> Dict[str, Any]:
        """Headline numbers for the window [now - offset - days, now - offset); ``days=None`` = all time.

        ``offset_days=days`` gives the previous period, for the deltas in /stats.
        """
        conditions: List[Tuple[str, Any]] = []
        if user_id is not None:
            conditions.append(("user_id = ?", str(user_id)))
        if days is not None:
            conditions.append(("timestamp >= ?", self._get_cutoff_timestamp(days + offset_days)))
        if offset_days:
            conditions.append(("timestamp < ?", self._get_cutoff_timestamp(offset_days)))
        clause, params = self._where(conditions)
        with self._get_connection() as conn:
            ev = conn.execute(
                "SELECT SUM(event_type = 'message_received') AS received, SUM(event_type = 'message_sent') AS sent, "
                "SUM(event_type = 'tool_used') AS tools, SUM(event_type = 'describe_used') AS describes, "
                "SUM(event_type = 'media_group') AS media_groups, COUNT(DISTINCT user_id) AS active_users, "
                f"MAX(timestamp) AS last_seen FROM stats_events{clause}",
                params,
            ).fetchone()
            us = conn.execute(
                "SELECT SUM(api_calls) AS api_calls, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, "
                "SUM(cache_read_tokens) AS cache_read_tokens, SUM(cache_write_tokens) AS cache_write_tokens, "
                f"SUM(cost_usd) AS cost_usd FROM usage_events{clause}",
                params,
            ).fetchone()
        totals: Dict[str, Any] = {k: int(ev[k] or 0) for k in ("received", "sent", "tools", "describes", "media_groups", "active_users")}
        totals.update({k: int(us[k] or 0) for k in ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")})
        totals["cost_usd"] = float(us["cost_usd"] or 0.0)
        totals["last_seen"] = ev["last_seen"]
        return totals

    def get_daily_series(self, days: int = 30, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """One entry per UTC calendar day, oldest first, the last one is today; days without events are zeros."""
        first = self._day_start(days - 1)
        series = {
            (first + timedelta(days=i)).date().isoformat(): {
                "date": (first + timedelta(days=i)).date().isoformat(), "received": {}, "received_total": 0,
                "sent": 0, "tools": 0, "active_users": 0, "cost_usd": 0.0, "prompt_tokens": 0, "output_tokens": 0,
            }
            for i in range(days)
        }
        conditions: List[Tuple[str, Any]] = [("timestamp >= ?", first.isoformat())]
        if user_id is not None:
            conditions.append(("user_id = ?", str(user_id)))
        clause, params = self._where(conditions)
        with self._get_connection() as conn:
            events = conn.execute(
                "SELECT substr(timestamp, 1, 10) AS day, event_type, "
                "CASE WHEN event_type = 'message_received' THEN event_subtype END AS subtype, COUNT(*) AS n "
                f"FROM stats_events{clause} AND event_type IN ('message_received', 'message_sent', 'tool_used') "
                "GROUP BY day, event_type, subtype",
                params,
            ).fetchall()
            users = conn.execute(
                f"SELECT substr(timestamp, 1, 10) AS day, COUNT(DISTINCT user_id) AS n FROM stats_events{clause} GROUP BY day",
                params,
            ).fetchall()
            usage = conn.execute(
                "SELECT substr(timestamp, 1, 10) AS day, SUM(cost_usd) AS cost_usd, "
                "SUM(input_tokens + cache_read_tokens + cache_write_tokens) AS prompt_tokens, SUM(output_tokens) AS output_tokens "
                f"FROM usage_events{clause} GROUP BY day",
                params,
            ).fetchall()
        for r in events:
            day = series.get(r["day"])
            if day is None:
                continue
            if r["event_type"] == "message_received":
                subtype = r["subtype"] or "other"
                day["received"][subtype] = day["received"].get(subtype, 0) + r["n"]
                day["received_total"] += r["n"]
            elif r["event_type"] == "message_sent":
                day["sent"] += r["n"]
            else:
                day["tools"] += r["n"]
        for r in users:
            if r["day"] in series:
                series[r["day"]]["active_users"] = r["n"]
        for r in usage:
            if r["day"] in series:
                series[r["day"]].update(cost_usd=float(r["cost_usd"] or 0.0), prompt_tokens=int(r["prompt_tokens"] or 0),
                                        output_tokens=int(r["output_tokens"] or 0))
        return list(series.values())

    def get_hourly_activity(self, days: int = 30, user_id: Optional[str] = None) -> List[int]:
        """Messages received per UTC hour of day (24 buckets) over the last ``days`` days."""
        conditions: List[Tuple[str, Any]] = [("timestamp >= ?", self._get_cutoff_timestamp(days)),
                                             ("event_type = ?", "message_received")]
        if user_id is not None:
            conditions.append(("user_id = ?", str(user_id)))
        clause, params = self._where(conditions)
        hours = [0] * 24
        with self._get_connection() as conn:
            for r in conn.execute(
                f"SELECT CAST(substr(timestamp, 12, 2) AS INTEGER) AS hour, COUNT(*) AS n FROM stats_events{clause} GROUP BY hour",
                params,
            ):
                if r["hour"] is not None and 0 <= r["hour"] < 24:
                    hours[r["hour"]] = r["n"]
        return hours

    def get_users_ranked_by_cost(self, days: int = 30, limit: int = 20) -> List[Tuple[str, float]]:
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT user_id, SUM(cost_usd) AS cost FROM usage_events WHERE timestamp >= ? GROUP BY user_id ORDER BY cost DESC LIMIT ?",
                (self._get_cutoff_timestamp(days), int(limit)),
            ).fetchall()
        return [(r["user_id"], float(r["cost"] or 0.0)) for r in rows]

    def track_message_received(self, user_id: str, msg_type: str) -> None:
        """
        Track a received message.
        
        Args:
            user_id: The user's ID
            msg_type: Type of message - "text", "voice", "photo", or "document"
        """
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO stats_events (user_id, event_type, event_subtype, timestamp) VALUES (?, ?, ?, ?)",
                (user_id, "message_received", msg_type, self._get_timestamp())
            )
            conn.commit()
    
    def track_message_sent(self, user_id: str) -> None:
        """Track a sent message"""
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO stats_events (user_id, event_type, timestamp) VALUES (?, ?, ?)",
                (user_id, "message_sent", self._get_timestamp())
            )
            conn.commit()
    
    def track_tool_used(self, user_id: str, tool_name: str) -> None:
        """Track a tool usage"""
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO stats_events (user_id, event_type, event_subtype, timestamp) VALUES (?, ?, ?, ?)",
                (user_id, "tool_used", tool_name, self._get_timestamp())
            )
            conn.commit()
    
    def track_describe_used(self, user_id: str, describe_type: str) -> None:
        """
        Track a describe operation.
        
        Args:
            user_id: The user's ID
            describe_type: Type of describe - "image_anthropic", "image_openai", "pdf", "txt", "json", "docx", "xlsx"
        """
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO stats_events (user_id, event_type, event_subtype, timestamp) VALUES (?, ?, ?, ?)",
                (user_id, "describe_used", describe_type, self._get_timestamp())
            )
            conn.commit()
    
    def track_media_group_processed(self, user_id: str, photo_count: int) -> None:
        """Track a media group processing"""
        extra_data = json.dumps({"photo_count": photo_count})
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO stats_events (user_id, event_type, extra_data, timestamp) VALUES (?, ?, ?, ?)",
                (user_id, "media_group", extra_data, self._get_timestamp())
            )
            conn.commit()
    
    def get_user_stats(self, user_id: str, days: Optional[int] = None) -> Dict[str, Any]:
        """
        Get stats for a single user.
        
        Args:
            user_id: The user's ID
            days: If provided, only count events within this many days
            
        Returns:
            Dict with user's stats
        """
        with self._get_connection() as conn:
            # Build WHERE clause
            where_clause = "WHERE user_id = ?"
            params: List[Any] = [user_id]
            
            if days is not None:
                cutoff = self._get_cutoff_timestamp(days)
                where_clause += " AND timestamp >= ?"
                params.append(cutoff)
            
            # Messages received by type
            cursor = conn.execute(f"""
                SELECT event_subtype, COUNT(*) as count 
                FROM stats_events 
                {where_clause} AND event_type = 'message_received'
                GROUP BY event_subtype
            """, params)
            
            messages_received = {"text": 0, "voice": 0, "video": 0, "photo": 0, "audio": 0, "document": 0, "total": 0}
            for row in cursor:
                if row["event_subtype"] in messages_received:
                    messages_received[row["event_subtype"]] = row["count"]
                    messages_received["total"] += row["count"]
            
            # Messages sent
            cursor = conn.execute(f"""
                SELECT COUNT(*) as count 
                FROM stats_events 
                {where_clause} AND event_type = 'message_sent'
            """, params)
            messages_sent = cursor.fetchone()["count"]
            
            # Tools used
            cursor = conn.execute(f"""
                SELECT event_subtype, COUNT(*) as count 
                FROM stats_events 
                {where_clause} AND event_type = 'tool_used'
                GROUP BY event_subtype
            """, params)
            
            tools_used = {}
            tools_total = 0
            for row in cursor:
                tools_used[row["event_subtype"]] = row["count"]
                tools_total += row["count"]
            
            # Describe used
            cursor = conn.execute(f"""
                SELECT event_subtype, COUNT(*) as count 
                FROM stats_events 
                {where_clause} AND event_type = 'describe_used'
                GROUP BY event_subtype
            """, params)
            
            describe_used = {}
            describe_total = 0
            for row in cursor:
                describe_used[row["event_subtype"]] = row["count"]
                describe_total += row["count"]
            
            # Media groups
            cursor = conn.execute(f"""
                SELECT COUNT(*) as count 
                FROM stats_events 
                {where_clause} AND event_type = 'media_group'
            """, params)
            media_groups = cursor.fetchone()["count"]
            
            return {
                "messages_received": messages_received,
                "messages_sent": messages_sent,
                "tools_used": tools_used,
                "tools_total": tools_total,
                "describe_used": describe_used,
                "describe_total": describe_total,
                "media_groups_processed": media_groups
            }
    
    def get_aggregated_stats(self, days: Optional[int] = None) -> Dict[str, Any]:
        """
        Get aggregated stats across all users.
        
        Args:
            days: If provided, only count events within this many days
            
        Returns:
            Dict with aggregated stats
        """
        with self._get_connection() as conn:
            # Build WHERE clause for time filtering
            where_clause = ""
            params: List[Any] = []
            
            if days is not None:
                cutoff = self._get_cutoff_timestamp(days)
                where_clause = "WHERE timestamp >= ?"
                params = [cutoff]
            
            # Total unique users
            cursor = conn.execute(f"""
                SELECT COUNT(DISTINCT user_id) as count 
                FROM stats_events
                {where_clause}
            """, params)
            total_users = cursor.fetchone()["count"]
            
            # Messages received by type
            time_filter = f"AND timestamp >= '{self._get_cutoff_timestamp(days)}'" if days else ""
            cursor = conn.execute(f"""
                SELECT event_subtype, COUNT(*) as count 
                FROM stats_events 
                WHERE event_type = 'message_received' {time_filter}
                GROUP BY event_subtype
            """)
            
            messages_received = {"text": 0, "voice": 0, "video": 0, "photo": 0, "audio": 0, "document": 0, "total": 0}
            for row in cursor:
                if row["event_subtype"] in messages_received:
                    messages_received[row["event_subtype"]] = row["count"]
                    messages_received["total"] += row["count"]
            
            # Messages sent
            cursor = conn.execute(f"""
                SELECT COUNT(*) as count 
                FROM stats_events 
                WHERE event_type = 'message_sent' {time_filter}
            """)
            messages_sent = cursor.fetchone()["count"]
            
            # Tools used
            cursor = conn.execute(f"""
                SELECT event_subtype, COUNT(*) as count 
                FROM stats_events 
                WHERE event_type = 'tool_used' {time_filter}
                GROUP BY event_subtype
            """)
            
            tools_used = {}
            tools_total = 0
            for row in cursor:
                tools_used[row["event_subtype"]] = row["count"]
                tools_total += row["count"]
            
            # Describe used
            cursor = conn.execute(f"""
                SELECT event_subtype, COUNT(*) as count 
                FROM stats_events 
                WHERE event_type = 'describe_used' {time_filter}
                GROUP BY event_subtype
            """)
            
            describe_used = {}
            describe_total = 0
            for row in cursor:
                describe_used[row["event_subtype"]] = row["count"]
                describe_total += row["count"]
            
            # Media groups
            cursor = conn.execute(f"""
                SELECT COUNT(*) as count 
                FROM stats_events 
                WHERE event_type = 'media_group' {time_filter}
            """)
            media_groups = cursor.fetchone()["count"]
            
            return {
                "messages_received": messages_received,
                "messages_sent": messages_sent,
                "tools_used": tools_used,
                "tools_total": tools_total,
                "describe_used": describe_used,
                "describe_total": describe_total,
                "media_groups_processed": media_groups,
                "total_users": total_users
            }
    
    def get_users_ranked_by_activity(self, days: int = 30) -> List[Tuple[str, int]]:
        """
        Get users ranked by total activity in the specified time period.
        
        Args:
            days: Number of days to consider (default 30)
            
        Returns:
            List of (user_id, activity_count) tuples, sorted by activity desc
        """
        with self._get_connection() as conn:
            cutoff = self._get_cutoff_timestamp(days)
            
            cursor = conn.execute("""
                SELECT user_id, COUNT(*) as activity_count 
                FROM stats_events 
                WHERE timestamp >= ?
                GROUP BY user_id
                ORDER BY activity_count DESC
            """, (cutoff,))
            
            return [(row["user_id"], row["activity_count"]) for row in cursor]
    
    # ---- User Limits ----
    
    def ensure_user_limit(self, user_id: str) -> None:
        """If user has no limit row, insert one with DEFAULT_ACTION_LIMIT"""
        with self._get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO user_limits (user_id, action_limit) VALUES (?, ?)",
                (user_id, DEFAULT_ACTION_LIMIT)
            )
            conn.commit()
    
    def set_user_limit(self, user_id: str, limit: int) -> None:
        """Set or update user's action limit. 0 means unlimited."""
        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO user_limits (user_id, action_limit) VALUES (?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET action_limit = excluded.action_limit",
                (user_id, limit)
            )
            conn.commit()
    
    def _quota_start(self, conn: sqlite3.Connection, user_id: str, days: int) -> str:
        """Since when events count against the limit: ``days`` ago, or the last limit reset if that is later."""
        cutoff = self._get_cutoff_timestamp(days)
        row = conn.execute("SELECT reset_at FROM limit_resets WHERE user_id = ?", (user_id,)).fetchone()
        return max(cutoff, row["reset_at"]) if row else cutoff

    @staticmethod
    def _count_quota(conn: sqlite3.Connection, user_id: str, start: str) -> int:
        return conn.execute(
            "SELECT COUNT(*) AS n FROM stats_events WHERE user_id = ? AND timestamp >= ? AND bonus_id IS NULL",
            (user_id, start),
        ).fetchone()["n"]

    def get_quota(self, user_id: str, days: int = 30) -> Dict[str, Any]:
        """Where a user stands against their action limit.

        ``limit`` (None = no row, the default applies; 0 = unlimited), ``used`` = the events that count
        (every event of the last ``days`` days since the last limit reset, without those a bonus paid
        for), ``bonus_left`` / ``bonus_total`` over the bonuses that are not used up, ``tickets`` =
        the limit resets that can still be used, ``[{"left", "expires_at"}]``, soonest expiry first.

        Events over the limit are charged to the user's bonuses here, before anything is read, so
        whoever asks sees settled numbers.
        """
        uid = str(user_id)
        with self._get_connection() as conn:
            row = conn.execute("SELECT action_limit FROM user_limits WHERE user_id = ?", (uid,)).fetchone()
            limit = row["action_limit"] if row else None
            start = self._quota_start(conn, uid, days)
            used = self._count_quota(conn, uid, start)
            cap = DEFAULT_ACTION_LIMIT if limit is None else limit
            bonuses = conn.execute(
                "SELECT amount, used FROM limit_bonuses WHERE user_id = ? AND used < amount", (uid,)).fetchall()
            if bonuses and cap and used > cap:
                used = self._charge_bonuses(conn, uid, start, cap)
                bonuses = conn.execute(
                    "SELECT amount, used FROM limit_bonuses WHERE user_id = ? AND used < amount", (uid,)).fetchall()
            tickets = conn.execute(
                "SELECT resets - used AS remaining, expires_at FROM reset_tickets WHERE user_id = ? AND used < resets "
                "AND (expires_at IS NULL OR expires_at > ?) ORDER BY expires_at IS NULL, expires_at, id",
                (uid, self._get_timestamp()),
            ).fetchall()
        return {
            "limit": limit,
            "used": used,
            "bonus_left": sum(b["amount"] - b["used"] for b in bonuses),
            "bonus_total": sum(b["amount"] for b in bonuses),
            "tickets": [{"left": t["remaining"], "expires_at": t["expires_at"]} for t in tickets],
        }

    def _charge_bonuses(self, conn: sqlite3.Connection, user_id: str, start: str, cap: int) -> int:
        """Let the user's bonuses (oldest first) pay for the newest events over ``cap``; returns what
        still counts against the limit. A bonus never pays for events from before it was given: the
        user gets all of it, however far over the limit they were."""
        conn.execute("BEGIN IMMEDIATE")  # counted again under the write lock: two checks never charge twice
        used = self._count_quota(conn, user_id, start)
        for bonus in conn.execute(
            "SELECT id, amount - used AS remaining, created_at FROM limit_bonuses "
            "WHERE user_id = ? AND used < amount ORDER BY id", (user_id,),
        ).fetchall():
            if used <= cap:
                break
            paid = conn.execute(
                "UPDATE stats_events SET bonus_id = ? WHERE id IN (SELECT id FROM stats_events WHERE user_id = ? "
                "AND timestamp >= ? AND bonus_id IS NULL ORDER BY id DESC LIMIT ?)",
                (bonus["id"], user_id, max(start, bonus["created_at"]), min(used - cap, bonus["remaining"])),
            ).rowcount
            conn.execute("UPDATE limit_bonuses SET used = used + ? WHERE id = ?", (paid, bonus["id"]))
            used -= paid
        conn.commit()
        return used

    def add_bonus(self, user_id: str, amount: int) -> None:
        """Give a user ``amount`` extra actions, used once their limit is used up; they do not expire."""
        with self._get_connection() as conn:
            conn.execute("INSERT INTO limit_bonuses (user_id, amount, created_at) VALUES (?, ?, ?)",
                         (str(user_id), int(amount), self._get_timestamp()))
            conn.commit()

    def use_reset(self, user_id: str, expected_left: int, days: int = 30) -> bool:
        """Spend one limit reset (the one that expires first): earlier events stop counting.

        False, with nothing spent, when the user has not exactly ``expected_left`` of them (the button
        was pressed twice, or one expired meanwhile) or no action counts against the limit.
        """
        uid = str(user_id)
        now = self._get_timestamp()
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            tickets = conn.execute(
                "SELECT id, resets - used AS remaining FROM reset_tickets WHERE user_id = ? AND used < resets "
                "AND (expires_at IS NULL OR expires_at > ?) ORDER BY expires_at IS NULL, expires_at, id", (uid, now),
            ).fetchall()
            left = sum(t["remaining"] for t in tickets)
            if not left or left != expected_left or not self._count_quota(conn, uid, self._quota_start(conn, uid, days)):
                return False  # closing the connection rolls back
            conn.execute("UPDATE reset_tickets SET used = used + 1 WHERE id = ?", (tickets[0]["id"],))
            conn.execute("INSERT INTO limit_resets (user_id, reset_at) VALUES (?, ?) "
                         "ON CONFLICT(user_id) DO UPDATE SET reset_at = excluded.reset_at", (uid, now))
            conn.commit()
        return True

    def get_known_users(self) -> Dict[str, Optional[int]]:
        """Everyone who ever used the bot or has a limit row: ``{user_id: limit or None}``."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT u.user_id, l.action_limit FROM (SELECT user_id FROM stats_events UNION "
                "SELECT user_id FROM user_limits) u LEFT JOIN user_limits l ON l.user_id = u.user_id",
            ).fetchall()
        return {r["user_id"]: r["action_limit"] for r in rows}

    def actions_free_at(self, user_id: str, cap: int, days: int = 30) -> Optional[str]:
        """When a user at their limit of ``cap`` actions gets the next one back (ISO): the ``cap``-th
        newest action that counts leaves the window then. None when they are not at the limit."""
        uid = str(user_id)
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT timestamp FROM stats_events WHERE user_id = ? AND timestamp >= ? AND bonus_id IS NULL "
                "ORDER BY timestamp DESC LIMIT 1 OFFSET ?", (uid, self._quota_start(conn, uid, days), max(0, cap - 1)),
            ).fetchone()
        return (datetime.fromisoformat(row["timestamp"]) + timedelta(days=days)).isoformat() if row else None

    # ---- spending limits in USD (bot/spend.py) ----
    def get_spend(self, user_id: str, days: int = 30) -> float:
        """What the user's turns cost in the last ``days`` days (estimates, recorded usage only)."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT SUM(cost_usd) AS usd FROM usage_events WHERE user_id = ? AND timestamp >= ?",
                               (str(user_id), self._get_cutoff_timestamp(days))).fetchone()
        return float(row["usd"] or 0.0)

    def get_spend_today(self) -> float:
        """What everyone together cost since UTC midnight."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT SUM(cost_usd) AS usd FROM usage_events WHERE timestamp >= ?",
                               (self._day_start(0).isoformat(),)).fetchone()
        return float(row["usd"] or 0.0)

    def spend_frees_at(self, user_id: str, budget_usd: float, days: int = 30) -> Optional[str]:
        """When a user who spent ``budget_usd`` or more is below it again (ISO), None when they are below."""
        total = 0.0
        with self._get_connection() as conn:
            for row in conn.execute(
                "SELECT timestamp, cost_usd FROM usage_events WHERE user_id = ? AND timestamp >= ? AND cost_usd > 0 "
                "ORDER BY timestamp DESC", (str(user_id), self._get_cutoff_timestamp(days)),
            ):
                total += row["cost_usd"]
                if total >= budget_usd:
                    return (datetime.fromisoformat(row["timestamp"]) + timedelta(days=days)).isoformat()
        return None

    def get_user_budget(self, user_id: str) -> Optional[float]:
        """The user's own 30-day budget: None = the default applies, 0 = unlimited."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT budget_usd FROM user_budgets WHERE user_id = ?", (str(user_id),)).fetchone()
        return float(row["budget_usd"]) if row else None

    def set_user_budget(self, user_id: str, budget_usd: Optional[float]) -> bool:
        """Set the user's own budget (0 = unlimited), or go back to the default with None. True when that
        changed something (of two taps at the same moment, the first)."""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT budget_usd FROM user_budgets WHERE user_id = ?", (str(user_id),)).fetchone()
            if (row["budget_usd"] if row else None) == budget_usd:
                return False
            if budget_usd is None:
                conn.execute("DELETE FROM user_budgets WHERE user_id = ?", (str(user_id),))
            else:
                conn.execute("INSERT INTO user_budgets (user_id, budget_usd) VALUES (?, ?) "
                             "ON CONFLICT(user_id) DO UPDATE SET budget_usd = excluded.budget_usd",
                             (str(user_id), float(budget_usd)))
            conn.commit()
        return True

    def get_default_budget(self, kind: str) -> Optional[float]:
        """The budget the admin set for good, for every "day" or each "user"; None = the server's, 0 = unlimited."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT budget_usd FROM default_budgets WHERE kind = ?", (kind,)).fetchone()
        return float(row["budget_usd"]) if row else None

    def set_default_budget(self, kind: str, budget_usd: Optional[float]) -> None:
        """0 = unlimited, None = back to the server's."""
        with self._get_connection() as conn:
            if budget_usd is None:
                conn.execute("DELETE FROM default_budgets WHERE kind = ?", (kind,))
            else:
                conn.execute("INSERT INTO default_budgets (kind, budget_usd) VALUES (?, ?) "
                             "ON CONFLICT(kind) DO UPDATE SET budget_usd = excluded.budget_usd", (kind, float(budget_usd)))
            conn.commit()

    def get_day_budget(self, day: str) -> Optional[float]:
        """The budget the admin set for one UTC day (``YYYY-MM-DD``); None = that of every day, 0 = unlimited."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT budget_usd FROM day_budgets WHERE day = ?", (day,)).fetchone()
        return float(row["budget_usd"]) if row else None

    def set_day_budget(self, day: str, budget_usd: Optional[float]) -> None:
        """0 = unlimited, None = back to that of every day."""
        with self._get_connection() as conn:
            if budget_usd is None:
                conn.execute("DELETE FROM day_budgets WHERE day = ?", (day,))
            else:
                conn.execute("INSERT INTO day_budgets (day, budget_usd) VALUES (?, ?) "
                             "ON CONFLICT(day) DO UPDATE SET budget_usd = excluded.budget_usd", (day, float(budget_usd)))
            conn.commit()

    def claim_notice(self, key: str, ttl_hours: Optional[float] = None, *, until: Optional[datetime] = None) -> bool:
        """True for the first caller with this ``key``, also across restarts: whoever gets True says or
        does the thing, everyone else skips it. Again ``ttl_hours`` after that, or (``until``) once the
        moment its first caller gave has passed; with neither, never."""
        now = datetime.now(timezone.utc)
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT at FROM notices WHERE key = ?", (key,)).fetchone()
            if row:
                at = datetime.fromisoformat(row["at"])  # with ``until`` the moment it ends, else the moment of the claim
                over = now >= at if until is not None else ttl_hours is not None and now - at >= timedelta(hours=ttl_hours)
                if not over:
                    return False  # closing the connection rolls back
            conn.execute("INSERT INTO notices (key, at) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET at = excluded.at",
                         (key, (until or now).isoformat()))
            conn.commit()
        return True

    def shorten_notice(self, key: str, until: datetime) -> None:
        """Let a claimed notice end at ``until`` when it was to last longer."""
        with self._get_connection() as conn:
            conn.execute("UPDATE notices SET at = ? WHERE key = ? AND at > ?", (until.isoformat(), key, until.isoformat()))
            conn.commit()

    def clear_notice(self, key: str) -> None:
        """Forget a claimed notice, so the next ``claim_notice`` succeeds again."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM notices WHERE key = ?", (key,))
            conn.commit()

    # ---- limit resets given by the admin, and their notifications (bot/broadcast.py) ----
    def create_reset_campaign(self, user_ids: List[str], *, audience: str, resets: int, expires_at: Optional[str],
                              text: str, entities: List[Dict[str, Any]], report_chat_id: int,
                              report_message_id: int) -> int:
        """Give every user ``resets`` limit resets and queue their notifications, all or nothing.

        ``audience`` is ``all`` or the one user's id; ``text`` + ``entities`` is the admin's message;
        the report message is the admin's progress line. Returns the campaign id."""
        with self._get_connection() as conn:
            campaign_id = conn.execute(
                "INSERT INTO reset_campaigns (audience, resets, expires_at, text, entities, report_chat_id, "
                "report_message_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (audience, int(resets), expires_at, text, json.dumps(entities), int(report_chat_id),
                 int(report_message_id), self._get_timestamp()),
            ).lastrowid
            conn.executemany(
                "INSERT INTO reset_tickets (campaign_id, user_id, resets, expires_at) VALUES (?, ?, ?, ?)",
                [(campaign_id, str(uid), int(resets), expires_at) for uid in user_ids],
            )
            conn.commit()
        return int(campaign_id)

    def next_reset_notice(self) -> Optional[Dict[str, Any]]:
        """The next user to be told about their limit resets (oldest campaign first), or None."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT t.id, t.campaign_id, t.user_id, t.resets, t.expires_at, c.text, c.entities "
                "FROM reset_tickets t JOIN reset_campaigns c ON c.id = t.campaign_id "
                "WHERE t.notice = 'pending' ORDER BY t.id LIMIT 1",
            ).fetchone()
        return {**dict(row), "entities": json.loads(row["entities"])} if row else None

    def set_reset_notice(self, ticket_id: int, notice: str) -> None:
        """Record how telling a user went: sent, blocked (the user blocked the bot) or failed."""
        with self._get_connection() as conn:
            conn.execute("UPDATE reset_tickets SET notice = ? WHERE id = ?", (notice, int(ticket_id)))
            conn.commit()

    def get_reset_campaign(self, campaign_id: int) -> Dict[str, Any]:
        """A campaign and how many of its notifications are pending / sent / blocked / failed."""
        with self._get_connection() as conn:
            campaign = dict(conn.execute("SELECT * FROM reset_campaigns WHERE id = ?", (campaign_id,)).fetchone())
            counts = conn.execute(
                "SELECT notice, COUNT(*) AS n FROM reset_tickets WHERE campaign_id = ? GROUP BY notice", (campaign_id,),
            ).fetchall()
        campaign.update({"pending": 0, "sent": 0, "blocked": 0, "failed": 0})
        campaign.update({r["notice"]: r["n"] for r in counts})
        return campaign

    def last_campaign_to_all(self) -> Optional[str]:
        """When limit resets last went to everyone (ISO), or None."""
        with self._get_connection() as conn:
            return conn.execute("SELECT MAX(created_at) AS at FROM reset_campaigns WHERE audience = 'all'").fetchone()["at"]

    # ---- the user's own /usage view (bot/handlers/usage_ui.py) ---------------
    def get_user_usage_summary(self, user_id: str, days: int = 30, *, daily_days: int = 7) -> Dict[str, Any]:
        """Everything ``/usage`` shows one user about the last ``days`` days, in three queries.

        ``actions`` is every ``stats_events`` row (what the action limit counts); ``requests`` /
        ``answers`` / ``tool_calls`` / ``media_described`` / ``albums`` split it by event type.
        Tokens, API calls and cost are sums over ``usage_events``; ``models`` has one row per
        model (costliest first, ``tokens`` = every token processed) and ``daily`` one entry per
        UTC day for the last ``daily_days`` days, oldest first. Blocking SQLite: call it via
        ``asyncio.to_thread``.
        """
        uid = str(user_id)
        cutoff = self._get_cutoff_timestamp(days)
        first_day = self._day_start(daily_days - 1)
        with self._get_connection() as conn:
            ev = conn.execute(
                "SELECT COUNT(*) AS actions, SUM(event_type = 'message_received') AS requests, "
                "SUM(event_type = 'message_sent') AS answers, SUM(event_type = 'tool_used') AS tool_calls, "
                "SUM(event_type = 'describe_used') AS media_described, SUM(event_type = 'media_group') AS albums "
                "FROM stats_events WHERE user_id = ? AND timestamp >= ?",
                (uid, cutoff),
            ).fetchone()
            models = conn.execute(
                "SELECT model, SUM(api_calls) AS api_calls, SUM(input_tokens) AS input_tokens, "
                "SUM(output_tokens) AS output_tokens, SUM(cache_read_tokens) AS cache_read_tokens, "
                "SUM(cache_write_tokens) AS cache_write_tokens, SUM(cost_usd) AS cost_usd "
                "FROM usage_events WHERE user_id = ? AND timestamp >= ? GROUP BY model ORDER BY cost_usd DESC, model",
                (uid, cutoff),
            ).fetchall()
            daily_rows = conn.execute(
                "SELECT substr(timestamp, 1, 10) AS day, SUM(cost_usd) AS cost_usd, "
                "SUM(input_tokens + cache_read_tokens + cache_write_tokens) AS prompt_tokens, SUM(output_tokens) AS output_tokens "
                "FROM usage_events WHERE user_id = ? AND timestamp >= ? GROUP BY day",
                (uid, first_day.isoformat()),
            ).fetchall()
        summary: Dict[str, Any] = {"user_id": uid, "days": days}
        summary.update({k: int(ev[k] or 0) for k in ("actions", "requests", "answers", "tool_calls", "media_described", "albums")})
        token_keys = ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
        summary.update({k: 0 for k in token_keys})
        summary["cost_usd"] = 0.0
        summary["models"] = []
        for r in models:
            row = {k: int(r[k] or 0) for k in token_keys}
            row["model"] = r["model"]
            row["tokens"] = row["input_tokens"] + row["output_tokens"] + row["cache_read_tokens"] + row["cache_write_tokens"]
            row["cost_usd"] = float(r["cost_usd"] or 0.0)
            summary["models"].append(row)
            for k in token_keys:
                summary[k] += row[k]
            summary["cost_usd"] += row["cost_usd"]
        by_day = {r["day"]: r for r in daily_rows}
        summary["daily"] = []
        for i in range(daily_days):
            day = (first_day + timedelta(days=i)).date().isoformat()
            r = by_day.get(day)
            summary["daily"].append({
                "date": day,
                "cost_usd": float(r["cost_usd"] or 0.0) if r else 0.0,
                "prompt_tokens": int(r["prompt_tokens"] or 0) if r else 0,
                "output_tokens": int(r["output_tokens"] or 0) if r else 0,
            })
        return summary

    def get_user_workspace_size(self, user_id: str, base_dir: str = "data") -> Dict[str, int]:
        """File count and bytes under ``<base_dir>/<user_id>``: every file, hidden and temporary ones included.

        Symlinks count with their own size and are never followed, so a link out of the workspace
        cannot inflate it. A missing directory is an empty workspace. Blocking: run it in a worker thread.
        """
        files, size = safe_files.usage(os.path.join(base_dir, str(user_id)), root=base_dir)
        return {"files": files, "bytes": size}

# Global singleton instance
stats_tracker = StatsTracker()
