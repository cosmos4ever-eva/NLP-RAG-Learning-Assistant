"""Server-side cost guard for the public model demo.

The default backend remains unrestricted for local development and evaluation.
The Streamlit deployment entrypoint enables this guard explicitly.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from contextvars import ContextVar, Token
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable


class DemoLimitExceeded(RuntimeError):
    """Raised when the public demo may not start another paid model call."""


_CURRENT_VISITOR: ContextVar[str] = ContextVar("demo_visitor", default="anonymous")
_REQUEST_SCOPE: ContextVar[dict[str, bool] | None] = ContextVar(
    "demo_request_scope", default=None
)


def _is_true(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _positive_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _db_path() -> Path:
    configured = os.getenv("DEMO_GUARD_DB_PATH", "").strip()
    if configured:
        path = Path(configured)
    else:
        path = Path(os.getenv("TEMP", "/tmp")) / "nlp_rag_demo_guard.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _visitor_hash(visitor_id: str) -> str:
    normalized = (visitor_id or "anonymous").strip()[:512]
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def set_current_visitor(visitor_id: str | None) -> Token:
    return _CURRENT_VISITOR.set(visitor_id or "anonymous")


def reset_current_visitor(token: Token) -> None:
    _CURRENT_VISITOR.reset(token)


def get_current_visitor_key() -> str:
    """Return a stable opaque key for request-scoped, visitor-private state."""
    return _visitor_hash(_CURRENT_VISITOR.get())


def begin_demo_request() -> Token:
    """Start one user-visible task; internal model calls share its visitor charge."""
    return _REQUEST_SCOPE.set({"visitor_charged": False})


def end_demo_request(token: Token) -> None:
    _REQUEST_SCOPE.reset(token)


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_db_path(), timeout=10, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_usage (
            usage_day TEXT NOT NULL,
            visitor_hash TEXT NOT NULL,
            call_count INTEGER NOT NULL,
            PRIMARY KEY (usage_day, visitor_hash)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS demo_cache (
            cache_key TEXT PRIMARY KEY,
            response_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    return connection


def _usage(connection: sqlite3.Connection, usage_day: str, visitor_hash: str) -> int:
    row = connection.execute(
        "SELECT call_count FROM demo_usage WHERE usage_day = ? AND visitor_hash = ?",
        (usage_day, visitor_hash),
    ).fetchone()
    return int(row[0]) if row else 0


def _cache_key(namespace: str, prompt: str) -> str:
    material = f"{namespace.strip()}\n{prompt.strip()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def get_demo_status() -> dict[str, int | bool | None]:
    enabled = _is_true("DEMO_GUARD_ENABLED", False)
    visitor_limit = _positive_int("DEMO_VISITOR_DAILY_LIMIT", 3)
    global_limit = _positive_int("DEMO_GLOBAL_DAILY_LIMIT", 30)
    limits_enabled = _is_true("DEMO_DAILY_LIMITS_ENABLED", False)
    status: dict[str, int | bool | None] = {
        "enabled": enabled,
        "daily_limits_enabled": limits_enabled,
        "live_enabled": _is_true("DEMO_LIVE_ENABLED", True),
        "visitor_limit": visitor_limit if limits_enabled else None,
        "global_limit": global_limit if limits_enabled else None,
        "visitor_used": 0,
        "global_used": 0,
        "visitor_remaining": visitor_limit if limits_enabled else None,
        "global_remaining": global_limit if limits_enabled else None,
    }
    if not enabled:
        return status

    usage_day = date.today().isoformat()
    visitor_hash = _visitor_hash(_CURRENT_VISITOR.get())
    connection = _connect()
    try:
        visitor_used = _usage(connection, usage_day, visitor_hash)
        global_used = _usage(connection, usage_day, "__global__")
    finally:
        connection.close()
    status.update(
        visitor_used=visitor_used,
        global_used=global_used,
        visitor_remaining=max(0, visitor_limit - visitor_used) if limits_enabled else None,
        global_remaining=max(0, global_limit - global_used) if limits_enabled else None,
    )
    return status


def run_guarded_model_call(
    prompt: str,
    namespace: str,
    invoke: Callable[[], str],
) -> str:
    """Return a cached response or atomically reserve quota for one provider call."""
    if not _is_true("DEMO_GUARD_ENABLED", False):
        return invoke()
    if not _is_true("DEMO_LIVE_ENABLED", True):
        raise DemoLimitExceeded("实时模型体验已暂停，请先查看预置案例。")

    usage_day = date.today().isoformat()
    visitor_hash = _visitor_hash(_CURRENT_VISITOR.get())
    # Keep cached model output scoped to one anonymous visitor so personalized
    # learning prompts can never be replayed to another visitor.
    key = _cache_key(f"{namespace}:{visitor_hash}", prompt)
    visitor_limit = _positive_int("DEMO_VISITOR_DAILY_LIMIT", 3)
    global_limit = _positive_int("DEMO_GLOBAL_DAILY_LIMIT", 30)
    limits_enabled = _is_true("DEMO_DAILY_LIMITS_ENABLED", False)
    request_scope = _REQUEST_SCOPE.get()
    charge_visitor = request_scope is None or not request_scope["visitor_charged"]

    connection = _connect()
    try:
        cached = connection.execute(
            "SELECT response_text FROM demo_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if cached:
            return str(cached[0])

        connection.execute("BEGIN IMMEDIATE")
        visitor_used = _usage(connection, usage_day, visitor_hash)
        global_used = _usage(connection, usage_day, "__global__")
        if limits_enabled and charge_visitor and visitor_used >= visitor_limit:
            connection.execute("ROLLBACK")
            raise DemoLimitExceeded("今日个人体验额度已用完，请查看预置案例或明天再试。")
        if limits_enabled and global_used >= global_limit:
            connection.execute("ROLLBACK")
            raise DemoLimitExceeded("今日全站体验额度已用完，请查看预置案例或明天再试。")

        identities = ["__global__"]
        if charge_visitor:
            identities.append(visitor_hash)
        for identity in identities:
            connection.execute(
                """
                INSERT INTO demo_usage (usage_day, visitor_hash, call_count)
                VALUES (?, ?, 1)
                ON CONFLICT(usage_day, visitor_hash)
                DO UPDATE SET call_count = call_count + 1
                """,
                (usage_day, identity),
            )
        connection.execute("COMMIT")
        if charge_visitor and request_scope is not None:
            request_scope["visitor_charged"] = True

        try:
            response_text = invoke()
        except Exception:
            connection.execute("BEGIN IMMEDIATE")
            for identity in identities:
                connection.execute(
                    """
                    UPDATE demo_usage
                    SET call_count = MAX(0, call_count - 1)
                    WHERE usage_day = ? AND visitor_hash = ?
                    """,
                    (usage_day, identity),
                )
            connection.execute("COMMIT")
            if charge_visitor and request_scope is not None:
                request_scope["visitor_charged"] = False
            raise

        try:
            connection.execute(
                "INSERT OR REPLACE INTO demo_cache (cache_key, response_text, created_at) VALUES (?, ?, ?)",
                (key, response_text, datetime.now(timezone.utc).isoformat()),
            )
        except sqlite3.Error:
            # The paid call already happened. A cache write failure must not
            # refund quota and under-report actual model usage.
            pass
        return response_text
    finally:
        connection.close()
