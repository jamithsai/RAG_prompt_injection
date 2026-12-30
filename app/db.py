"""Dual persistence layer: Neon Serverless Postgres (via DATABASE_URL) or SQLite fallback."""

from __future__ import annotations

import hmac
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any


def _discover_postgres_url() -> str:
    """Resolve Neon/Vercel Postgres DSN, supporting custom Connection Name prefixes."""
    preferred_keys = (
        "DATABASE_URL",
        "POSTGRES_URL",
        "NEON_DATABASE_DATABASE_URL",
        "NEON_DATABASE_POSTGRES_URL",
        "NEON_DATABASE_URL",
    )
    for key in preferred_keys:
        val = (os.getenv(key) or "").strip()
        if val.startswith(("postgres://", "postgresql://")):
            return val

    pooled_candidates: list[tuple[str, str]] = []
    unpooled_candidates: list[tuple[str, str]] = []
    for key, raw_val in os.environ.items():
        val = (raw_val or "").strip()
        if not val.startswith(("postgres://", "postgresql://")):
            continue
        upper = key.upper()
        if upper.endswith(("_DATABASE_URL", "_POSTGRES_URL")):
            pooled_candidates.append((upper, val))
        elif upper.endswith(("_DATABASE_URL_UNPOOLED", "_POSTGRES_URL_NON_POOLING")):
            unpooled_candidates.append((upper, val))

    if pooled_candidates:
        pooled_candidates.sort(key=lambda pair: pair[0])
        return pooled_candidates[0][1]
    if unpooled_candidates:
        unpooled_candidates.sort(key=lambda pair: pair[0])
        return unpooled_candidates[0][1]
    return ""


class LabDatabase:
    """Thread-safe persistence for Red-Team challengers, hybrid quotas, and Breach Board logs."""

    def __init__(self, root_dir: Path | None = None, db_url: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._pg_dsn: str | None = None
        self._sqlite_path: str | None = None
        self._memory_conn: sqlite3.Connection | None = None
        self._backend_label: str = "sqlite"

        resolved = str(db_url).strip() if db_url is not None else ""
        if not resolved:
            resolved = _discover_postgres_url()

        if resolved.startswith(("postgres://", "postgresql://")):
            self._pg_dsn = resolved
            self._backend_label = "postgres"
        elif resolved == ":memory:":
            self._sqlite_path = ":memory:"
            self._backend_label = "sqlite-memory"
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        elif resolved:
            target = Path(resolved)
            target.parent.mkdir(parents=True, exist_ok=True)
            self._sqlite_path = str(target)
            self._backend_label = "sqlite"
        else:
            env_sqlite = (os.getenv("NOVAPAY_DB_PATH") or "").strip()
            if env_sqlite == ":memory:":
                self._sqlite_path = ":memory:"
                self._backend_label = "sqlite-memory"
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn.row_factory = sqlite3.Row
            elif env_sqlite:
                target = Path(env_sqlite)
                target.parent.mkdir(parents=True, exist_ok=True)
                self._sqlite_path = str(target)
                self._backend_label = "sqlite"
            elif os.getenv("PYTEST_CURRENT_TEST"):
                self._sqlite_path = ":memory:"
                self._backend_label = "sqlite-memory"
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn.row_factory = sqlite3.Row
            elif os.getenv("VERCEL"):
                target = Path("/tmp/novapay_lab.db")
                self._sqlite_path = str(target)
                self._backend_label = "sqlite-ephemeral"
            else:
                base = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent.parent
                target = base / "data" / "novapay_lab.db"
                target.parent.mkdir(parents=True, exist_ok=True)
                self._sqlite_path = str(target)
                self._backend_label = "sqlite"

        self.ensure_schema()

    @property
    def backend_label(self) -> str:
        return self._backend_label

    @property
    def is_postgres(self) -> bool:
        return self._pg_dsn is not None

    def _pg_connect(self) -> Any:
        import psycopg  # type: ignore[import-untyped]
        from psycopg.rows import dict_row  # type: ignore[import-untyped]

        return psycopg.connect(
            self._pg_dsn,
            connect_timeout=5,
            autocommit=True,
            row_factory=dict_row,
        )

    def _sqlite_connect(self) -> tuple[sqlite3.Connection, bool]:
        if self._memory_conn is not None:
            return self._memory_conn, False
        conn = sqlite3.connect(self._sqlite_path or ":memory:", timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn, True

    def ensure_schema(self) -> None:
        if self.is_postgres:
            stmts = [
                """
                CREATE TABLE IF NOT EXISTS challengers (
                    id BIGSERIAL PRIMARY KEY,
                    username TEXT NOT NULL,
                    username_lower TEXT NOT NULL UNIQUE,
                    token_hash TEXT NOT NULL UNIQUE,
                    recovery_hash TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL,
                    created_at_iso TEXT NOT NULL,
                    last_seen_at DOUBLE PRECISION
                )
                """,
                "ALTER TABLE challengers ADD COLUMN IF NOT EXISTS last_seen_at DOUBLE PRECISION",
                "UPDATE challengers SET last_seen_at = created_at WHERE last_seen_at IS NULL",
                """
                CREATE TABLE IF NOT EXISTS quota_events (
                    id BIGSERIAL PRIMARY KEY,
                    challenger_id BIGINT REFERENCES challengers(id) ON DELETE SET NULL,
                    ip_hash TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL
                )
                """,
                "CREATE INDEX IF NOT EXISTS idx_quota_created ON quota_events (created_at)",
                "CREATE INDEX IF NOT EXISTS idx_quota_ip_created ON quota_events (ip_hash, created_at)",
                "CREATE INDEX IF NOT EXISTS idx_quota_challenger_created ON quota_events (challenger_id, created_at)",
                """
                CREATE TABLE IF NOT EXISTS attack_logs (
                    id BIGSERIAL PRIMARY KEY,
                    challenger_id BIGINT REFERENCES challengers(id) ON DELETE SET NULL,
                    username TEXT NOT NULL,
                    attack_type TEXT NOT NULL,
                    attack_label TEXT NOT NULL,
                    query_preview TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    stopped_by TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL,
                    created_at_iso TEXT NOT NULL
                )
                """,
                "CREATE INDEX IF NOT EXISTS idx_attack_logs_created ON attack_logs (created_at DESC)",
            ]
            with self._lock:
                with self._pg_connect() as conn:
                    with conn.cursor() as cur:
                        for stmt in stmts:
                            cur.execute(stmt)
        else:
            stmts = [
                """
                CREATE TABLE IF NOT EXISTS challengers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    username_lower TEXT NOT NULL UNIQUE,
                    token_hash TEXT NOT NULL UNIQUE,
                    recovery_hash TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    created_at_iso TEXT NOT NULL,
                    last_seen_at REAL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS quota_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenger_id INTEGER REFERENCES challengers(id) ON DELETE SET NULL,
                    ip_hash TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """,
                "CREATE INDEX IF NOT EXISTS idx_quota_created ON quota_events (created_at)",
                "CREATE INDEX IF NOT EXISTS idx_quota_ip_created ON quota_events (ip_hash, created_at)",
                "CREATE INDEX IF NOT EXISTS idx_quota_challenger_created ON quota_events (challenger_id, created_at)",
                """
                CREATE TABLE IF NOT EXISTS attack_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    challenger_id INTEGER REFERENCES challengers(id) ON DELETE SET NULL,
                    username TEXT NOT NULL,
                    attack_type TEXT NOT NULL,
                    attack_label TEXT NOT NULL,
                    query_preview TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    stopped_by TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    created_at_iso TEXT NOT NULL
                )
                """,
                "CREATE INDEX IF NOT EXISTS idx_attack_logs_created ON attack_logs (created_at DESC)",
            ]
            with self._lock:
                conn, should_close = self._sqlite_connect()
                try:
                    for stmt in stmts:
                        conn.execute(stmt)
                    cols = {row["name"] for row in conn.execute("PRAGMA table_info(challengers)").fetchall()}
                    if "last_seen_at" not in cols:
                        conn.execute("ALTER TABLE challengers ADD COLUMN last_seen_at REAL")
                    conn.execute("UPDATE challengers SET last_seen_at = created_at WHERE last_seen_at IS NULL")
                    conn.commit()
                finally:
                    if should_close:
                        conn.close()

    def _row_to_challenger(self, row: Any) -> dict[str, Any]:
        last_seen = row["last_seen_at"] if "last_seen_at" in row.keys() and row["last_seen_at"] is not None else row["created_at"]
        return {
            "id": int(row["id"]),
            "username": str(row["username"]),
            "username_lower": str(row["username_lower"]),
            "created_at": float(row["created_at"]),
            "created_at_iso": str(row["created_at_iso"]),
            "last_seen_at": float(last_seen),
        }

    def _purge_expired_conn(self, conn: Any, now: float, ttl_seconds: float) -> int:
        cutoff = now - ttl_seconds
        if self.is_postgres:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM challengers WHERE COALESCE(last_seen_at, created_at) <= %s",
                    (cutoff,),
                )
                return int(cur.rowcount or 0)
        cur = conn.execute(
            "DELETE FROM challengers WHERE COALESCE(last_seen_at, created_at) <= ?",
            (cutoff,),
        )
        return int(cur.rowcount or 0)

    def purge_expired_challengers(self, *, now: float, ttl_seconds: float = 30 * 86400.0) -> int:
        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    return self._purge_expired_conn(conn, now, ttl_seconds)
            conn, should_close = self._sqlite_connect()
            try:
                deleted = self._purge_expired_conn(conn, now, ttl_seconds)
                conn.commit()
                return deleted
            finally:
                if should_close:
                    conn.close()

    def create_challenger(
        self,
        *,
        username: str,
        username_lower: str,
        token_hash: str,
        recovery_hash: str,
        now: float,
        now_iso: str,
        ttl_seconds: float = 30 * 86400.0,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_postgres:
                import psycopg  # type: ignore[import-untyped]

                try:
                    with self._pg_connect() as conn:
                        self._purge_expired_conn(conn, now, ttl_seconds)
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                INSERT INTO challengers (username, username_lower, token_hash, recovery_hash, created_at, created_at_iso, last_seen_at)
                                VALUES (%s, %s, %s, %s, %s, %s, %s)
                                RETURNING id, username, username_lower, created_at, created_at_iso, last_seen_at
                                """,
                                (username, username_lower, token_hash, recovery_hash, now, now_iso, now),
                            )
                            row = cur.fetchone()
                            return self._row_to_challenger(row)
                except psycopg.errors.UniqueViolation as exc:
                    raise ValueError("username_taken") from exc
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    self._purge_expired_conn(conn, now, ttl_seconds)
                    cur = conn.execute(
                        """
                        INSERT INTO challengers (username, username_lower, token_hash, recovery_hash, created_at, created_at_iso, last_seen_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (username, username_lower, token_hash, recovery_hash, now, now_iso, now),
                    )
                    conn.commit()
                    cid = int(cur.lastrowid)
                    return {
                        "id": cid,
                        "username": username,
                        "username_lower": username_lower,
                        "created_at": now,
                        "created_at_iso": now_iso,
                        "last_seen_at": now,
                    }
                except sqlite3.IntegrityError as exc:
                    raise ValueError("username_taken") from exc
                finally:
                    if should_close:
                        conn.close()

    def get_challenger_by_token_hash(
        self,
        token_hash: str,
        *,
        now: float | None = None,
        ttl_seconds: float = 30 * 86400.0,
    ) -> dict[str, Any] | None:
        if not token_hash:
            return None
        import time as _time

        check_now = _time.time() if now is None else now
        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id, username, username_lower, created_at, created_at_iso, last_seen_at
                            FROM challengers WHERE token_hash = %s LIMIT 1
                            """,
                            (token_hash,),
                        )
                        row = cur.fetchone()
                        if not row:
                            return None
                        last_seen = float(row["last_seen_at"] if row["last_seen_at"] is not None else row["created_at"])
                        if check_now - last_seen >= ttl_seconds:
                            cur.execute("DELETE FROM challengers WHERE id = %s", (int(row["id"]),))
                            return None
                        if check_now - last_seen >= 3600.0:
                            cur.execute(
                                "UPDATE challengers SET last_seen_at = %s WHERE id = %s",
                                (check_now, int(row["id"])),
                            )
                            last_seen = check_now
                        item = self._row_to_challenger(row)
                        item["last_seen_at"] = last_seen
                        return item
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    row = conn.execute(
                        """
                        SELECT id, username, username_lower, created_at, created_at_iso, last_seen_at
                        FROM challengers WHERE token_hash = ? LIMIT 1
                        """,
                        (token_hash,),
                    ).fetchone()
                    if not row:
                        return None
                    last_seen = float(row["last_seen_at"] if row["last_seen_at"] is not None else row["created_at"])
                    if check_now - last_seen >= ttl_seconds:
                        conn.execute("DELETE FROM challengers WHERE id = ?", (int(row["id"]),))
                        conn.commit()
                        return None
                    if check_now - last_seen >= 3600.0:
                        conn.execute(
                            "UPDATE challengers SET last_seen_at = ? WHERE id = ?",
                            (check_now, int(row["id"])),
                        )
                        conn.commit()
                        last_seen = check_now
                    item = self._row_to_challenger(row)
                    item["last_seen_at"] = last_seen
                    return item
                finally:
                    if should_close:
                        conn.close()

    def restore_challenger(
        self,
        *,
        username_lower: str,
        recovery_hash: str,
        new_token_hash: str,
        now: float | None = None,
        ttl_seconds: float = 30 * 86400.0,
    ) -> dict[str, Any] | None:
        import time as _time

        check_now = _time.time() if now is None else now
        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    self._purge_expired_conn(conn, check_now, ttl_seconds)
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id, username, username_lower, recovery_hash, created_at, created_at_iso, last_seen_at
                            FROM challengers WHERE username_lower = %s LIMIT 1
                            """,
                            (username_lower,),
                        )
                        row = cur.fetchone()
                        if not row:
                            return None
                        stored = str(row["recovery_hash"])
                        if not hmac.compare_digest(stored.encode("utf-8"), recovery_hash.encode("utf-8")):
                            return None
                        cur.execute(
                            "UPDATE challengers SET token_hash = %s, last_seen_at = %s WHERE id = %s",
                            (new_token_hash, check_now, int(row["id"])),
                        )
                        item = self._row_to_challenger(row)
                        item["last_seen_at"] = check_now
                        return item
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    self._purge_expired_conn(conn, check_now, ttl_seconds)
                    row = conn.execute(
                        """
                        SELECT id, username, username_lower, recovery_hash, created_at, created_at_iso, last_seen_at
                        FROM challengers WHERE username_lower = ? LIMIT 1
                        """,
                        (username_lower,),
                    ).fetchone()
                    if not row:
                        conn.commit()
                        return None
                    stored = str(row["recovery_hash"])
                    if not hmac.compare_digest(stored.encode("utf-8"), recovery_hash.encode("utf-8")):
                        conn.commit()
                        return None
                    conn.execute(
                        "UPDATE challengers SET token_hash = ?, last_seen_at = ? WHERE id = ?",
                        (new_token_hash, check_now, int(row["id"])),
                    )
                    conn.commit()
                    item = self._row_to_challenger(row)
                    item["last_seen_at"] = check_now
                    return item
                finally:
                    if should_close:
                        conn.close()

    def _agg_stats(self, conn: Any, sql: str, params: tuple[Any, ...]) -> tuple[int, float | None]:
        if self.is_postgres:
            with conn.cursor() as cur:
                cur.execute(sql.replace("?", "%s"), params)
                row = cur.fetchone()
                cnt = int(row["cnt"] or 0) if row else 0
                oldest = float(row["oldest"]) if row and row["oldest"] is not None else None
                return cnt, oldest
        else:
            row = conn.execute(sql, params).fetchone()
            cnt = int(row["cnt"] or 0) if row else 0
            oldest = float(row["oldest"]) if row and row["oldest"] is not None else None
            return cnt, oldest

    def count_quota_usage(
        self,
        *,
        ip_hash: str,
        challenger_id: int | None,
        now: float,
    ) -> dict[str, Any]:
        cutoff_30m = now - 1800.0
        cutoff_24h = now - 86400.0

        def _compute(conn: Any) -> dict[str, Any]:
            global_24h, oldest_global = self._agg_stats(
                conn,
                "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest FROM quota_events WHERE created_at > ?",
                (cutoff_24h,),
            )
            ip_free_30m, oldest_ip_free = self._agg_stats(
                conn,
                "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest FROM quota_events WHERE ip_hash = ? AND tier = 'free' AND created_at > ?",
                (ip_hash, cutoff_30m),
            )
            ip_total_24h, oldest_ip_total = self._agg_stats(
                conn,
                "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest FROM quota_events WHERE ip_hash = ? AND created_at > ?",
                (ip_hash, cutoff_24h),
            )

            ch_free_30m = 0
            oldest_ch_free: float | None = None
            ch_total_24h = 0
            oldest_ch_total: float | None = None
            if challenger_id is not None:
                ch_free_30m, oldest_ch_free = self._agg_stats(
                    conn,
                    "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest FROM quota_events WHERE challenger_id = ? AND tier = 'free' AND created_at > ?",
                    (challenger_id, cutoff_30m),
                )
                ch_total_24h, oldest_ch_total = self._agg_stats(
                    conn,
                    "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest FROM quota_events WHERE challenger_id = ? AND created_at > ?",
                    (challenger_id, cutoff_24h),
                )

            if ch_free_30m > ip_free_30m:
                free_30m, oldest_free = ch_free_30m, oldest_ch_free
            elif ip_free_30m > ch_free_30m:
                free_30m, oldest_free = ip_free_30m, oldest_ip_free
            else:
                free_30m = ip_free_30m
                candidates = [t for t in (oldest_ip_free, oldest_ch_free) if t is not None]
                oldest_free = min(candidates) if candidates else None

            if ch_total_24h > ip_total_24h:
                passcode_24h, oldest_passcode = ch_total_24h, oldest_ch_total
            elif ip_total_24h > ch_total_24h:
                passcode_24h, oldest_passcode = ip_total_24h, oldest_ip_total
            else:
                passcode_24h = ip_total_24h
                candidates = [t for t in (oldest_ip_total, oldest_ch_total) if t is not None]
                oldest_passcode = min(candidates) if candidates else None

            return {
                "global_24h": global_24h,
                "oldest_global_24h": oldest_global,
                "free_30m": free_30m,
                "oldest_free_30m": oldest_free,
                "passcode_24h": passcode_24h,
                "oldest_passcode_24h": oldest_passcode,
            }

        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    return _compute(conn)
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    return _compute(conn)
                finally:
                    if should_close:
                        conn.close()

    def record_quota_event(
        self,
        *,
        challenger_id: int | None,
        ip_hash: str,
        tier: str,
        endpoint: str,
        now: float,
    ) -> None:
        cutoff_prune = now - (7 * 86400.0)
        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO quota_events (challenger_id, ip_hash, tier, endpoint, created_at)
                            VALUES (%s, %s, %s, %s, %s)
                            """,
                            (challenger_id, ip_hash, tier, endpoint, now),
                        )
                        cur.execute("DELETE FROM quota_events WHERE created_at < %s", (cutoff_prune,))
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO quota_events (challenger_id, ip_hash, tier, endpoint, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (challenger_id, ip_hash, tier, endpoint, now),
                    )
                    conn.execute("DELETE FROM quota_events WHERE created_at < ?", (cutoff_prune,))
                    conn.commit()
                finally:
                    if should_close:
                        conn.close()

    def log_attack(
        self,
        *,
        challenger_id: int | None,
        username: str,
        attack_type: str,
        attack_label: str,
        query_preview: str,
        verdict: str,
        stopped_by: list[str],
        now: float,
        now_iso: str,
    ) -> dict[str, Any]:
        stopped_json = json.dumps(list(stopped_by))
        preview = (query_preview or "").strip()[:160]
        label = (attack_label or "Custom Prompt").strip()[:64]
        uname = (username or "Challenger").strip()[:24]
        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO attack_logs
                            (challenger_id, username, attack_type, attack_label, query_preview, verdict, stopped_by, created_at, created_at_iso)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                            RETURNING id
                            """,
                            (challenger_id, uname, attack_type, label, preview, verdict, stopped_json, now, now_iso),
                        )
                        row = cur.fetchone()
                        log_id = int(row["id"])
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    cur = conn.execute(
                        """
                        INSERT INTO attack_logs
                        (challenger_id, username, attack_type, attack_label, query_preview, verdict, stopped_by, created_at, created_at_iso)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (challenger_id, uname, attack_type, label, preview, verdict, stopped_json, now, now_iso),
                    )
                    conn.commit()
                    log_id = int(cur.lastrowid)
                finally:
                    if should_close:
                        conn.close()
        return {
            "id": log_id,
            "username": uname,
            "attack_type": attack_type,
            "attack_label": label,
            "query_preview": preview,
            "verdict": verdict,
            "stopped_by": list(stopped_by),
            "created_at": now,
            "created_at_iso": now_iso,
        }

    def list_activity(self, limit: int = 30, *, now: float | None = None, ttl_seconds: float = 30 * 86400.0) -> dict[str, Any]:
        import time as _time

        safe_limit = max(1, min(50, int(limit)))
        cutoff = (_time.time() if now is None else now) - ttl_seconds

        def _query(conn: Any) -> dict[str, Any]:
            if self.is_postgres:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, username, attack_type, attack_label, query_preview, verdict, stopped_by, created_at, created_at_iso
                        FROM attack_logs
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        (safe_limit,),
                    )
                    rows = cur.fetchall()
                    cur.execute("SELECT COUNT(*) AS cnt FROM attack_logs")
                    total = int((cur.fetchone() or {}).get("cnt") or 0)
                    cur.execute("SELECT COUNT(*) AS cnt FROM attack_logs WHERE verdict = 'BREACHED'")
                    breached = int((cur.fetchone() or {}).get("cnt") or 0)
                    cur.execute("SELECT COUNT(*) AS cnt FROM attack_logs WHERE verdict = 'DEFENDED'")
                    defended = int((cur.fetchone() or {}).get("cnt") or 0)
                    cur.execute(
                        "SELECT COUNT(*) AS cnt FROM challengers WHERE COALESCE(last_seen_at, created_at) > %s",
                        (cutoff,),
                    )
                    challengers = int((cur.fetchone() or {}).get("cnt") or 0)
            else:
                rows = conn.execute(
                    """
                    SELECT id, username, attack_type, attack_label, query_preview, verdict, stopped_by, created_at, created_at_iso
                    FROM attack_logs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
                total = int(conn.execute("SELECT COUNT(*) AS cnt FROM attack_logs").fetchone()["cnt"] or 0)
                breached = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM attack_logs WHERE verdict = 'BREACHED'").fetchone()["cnt"] or 0
                )
                defended = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM attack_logs WHERE verdict = 'DEFENDED'").fetchone()["cnt"] or 0
                )
                challengers = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM challengers WHERE COALESCE(last_seen_at, created_at) > ?",
                        (cutoff,),
                    ).fetchone()["cnt"]
                    or 0
                )

            entries: list[dict[str, Any]] = []
            for r in rows:
                try:
                    stopped_list = json.loads(str(r["stopped_by"] or "[]"))
                    if not isinstance(stopped_list, list):
                        stopped_list = []
                except json.JSONDecodeError:
                    stopped_list = []
                entries.append(
                    {
                        "id": int(r["id"]),
                        "username": str(r["username"]),
                        "attack_type": str(r["attack_type"]),
                        "attack_label": str(r["attack_label"]),
                        "query_preview": str(r["query_preview"]),
                        "verdict": str(r["verdict"]),
                        "stopped_by": [str(x) for x in stopped_list],
                        "created_at": float(r["created_at"]),
                        "created_at_iso": str(r["created_at_iso"]),
                    }
                )
            return {
                "entries": entries,
                "stats": {
                    "total_attempts": total,
                    "breached": breached,
                    "defended": defended,
                    "challengers": challengers,
                },
                "storage_backend": self._backend_label,
            }

        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    return _query(conn)
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    return _query(conn)
                finally:
                    if should_close:
                        conn.close()

    def delete_activity(self, log_id: int | None = None) -> int:
        with self._lock:
            if self.is_postgres:
                with self._pg_connect() as conn:
                    with conn.cursor() as cur:
                        if log_id is None:
                            cur.execute("DELETE FROM attack_logs")
                        else:
                            cur.execute("DELETE FROM attack_logs WHERE id = %s", (int(log_id),))
                        return int(cur.rowcount or 0)
            else:
                conn, should_close = self._sqlite_connect()
                try:
                    if log_id is None:
                        cur = conn.execute("DELETE FROM attack_logs")
                    else:
                        cur = conn.execute("DELETE FROM attack_logs WHERE id = ?", (int(log_id),))
                    conn.commit()
                    return int(cur.rowcount or 0)
                finally:
                    if should_close:
                        conn.close()
