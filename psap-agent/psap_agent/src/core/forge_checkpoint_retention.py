"""Mark completed Forge threads and expire their PostgreSQL checkpoints."""

import argparse
import asyncio
import re
from datetime import datetime, timedelta
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import Error

from psap_agent.src.settings import settings
from psap_agent.utils.pylogger import get_python_logger

_FORGE_THREAD_PATTERN = r"^forge-rhaiis-[0-9a-f]{32}$"
_FORGE_USER_ID = "forge-rhaiis"
_COMPLETED_THREAD_BATCH = """
WITH latest AS (
    SELECT DISTINCT ON (thread_id) thread_id, metadata
    FROM checkpoints
    WHERE checkpoint_ns = '' AND thread_id ~ %s
    ORDER BY thread_id, checkpoint_id DESC
)
SELECT thread_id
FROM latest
WHERE (metadata ->> 'forge_completed_at')::timestamptz <= %s
ORDER BY (metadata ->> 'forge_completed_at')::timestamptz, thread_id
LIMIT %s
"""
_LATEST_THREAD_CHECKPOINT = """
SELECT (metadata ->> 'forge_completed_at')::timestamptz AS completed_at
FROM checkpoints
WHERE thread_id = %s AND checkpoint_ns = ''
ORDER BY checkpoint_id DESC
LIMIT 1
"""
logger = get_python_logger(settings.PYTHON_LOG_LEVEL)


async def lock_forge_thread(checkpointer: Any, thread_id: str | None) -> bool:
    """Hold a thread lock until the request's dedicated checkpoint connection closes."""
    if (
        not isinstance(checkpointer, AsyncPostgresSaver)
        or thread_id is None
        or not re.fullmatch(_FORGE_THREAD_PATTERN, thread_id)
    ):
        return False
    await checkpointer.conn.execute(
        "SELECT pg_advisory_lock(hashtextextended(%s, 0))", (thread_id,)
    )
    return True


async def mark_forge_thread_complete(
    checkpointer: Any, thread_id: str | None, user_id: str | None
) -> None:
    """Mark the latest root checkpoint while still holding the request's thread lock."""
    if (
        user_id != _FORGE_USER_ID
        or thread_id is None
        or not re.fullmatch(_FORGE_THREAD_PATTERN, thread_id)
        or not isinstance(checkpointer, AsyncPostgresSaver)
    ):
        return

    try:
        await checkpointer.conn.execute(
            """
            UPDATE checkpoints
            SET metadata = metadata || jsonb_build_object('forge_completed_at', now())
            WHERE thread_id = %s AND checkpoint_ns = '' AND checkpoint_id = (
                SELECT checkpoint_id FROM checkpoints
                WHERE thread_id = %s AND checkpoint_ns = ''
                ORDER BY checkpoint_id DESC LIMIT 1
            )
            """,
            (thread_id, thread_id),
        )
    except Error:
        logger.warning("Could not mark Forge checkpoints complete", exc_info=True)


async def prune_forge_checkpoints(
    checkpointer: AsyncPostgresSaver, days: int, limit: int, apply: bool
) -> tuple[int, int]:
    """Check a bounded batch and delete only completed, expired Forge threads."""
    if days < 1 or limit < 1:
        raise ValueError("Retention days and batch limit must be positive")
    conn = checkpointer.conn
    cursor = await conn.execute("SELECT now() AS current_time")
    now = (await cursor.fetchone())["current_time"]
    cutoff = now - timedelta(days=days)
    cursor = await conn.execute(
        _COMPLETED_THREAD_BATCH, (_FORGE_THREAD_PATTERN, cutoff, limit)
    )
    thread_ids = [row["thread_id"] for row in await cursor.fetchall()]
    if not apply:
        return len(thread_ids), 0

    deleted = 0
    for thread_id in thread_ids:
        async with conn.transaction():
            if await _delete_expired_thread(checkpointer, thread_id, cutoff):
                deleted += 1
    return len(thread_ids), deleted


async def _delete_expired_thread(
    checkpointer: AsyncPostgresSaver, thread_id: str, cutoff: datetime
) -> bool:
    conn = checkpointer.conn
    cursor = await conn.execute(
        "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS acquired",
        (thread_id,),
    )
    if not (await cursor.fetchone())["acquired"]:
        return False

    cursor = await conn.execute(_LATEST_THREAD_CHECKPOINT, (thread_id,))
    latest = await cursor.fetchone()
    if not latest or not latest["completed_at"] or latest["completed_at"] > cutoff:
        return False
    await checkpointer.adelete_thread(thread_id)
    return True


async def _run(days: int, limit: int, apply: bool) -> None:
    async with AsyncPostgresSaver.from_conn_string(
        settings.database_uri
    ) as checkpointer:
        await checkpointer.conn.execute("SET statement_timeout = '60s'")
        await checkpointer.conn.execute("SET lock_timeout = '5s'")
        candidates, deleted = await prune_forge_checkpoints(
            checkpointer, days=days, limit=limit, apply=apply
        )
    logger.info(
        f"Forge checkpoint retention finished (apply={apply}, retention_days={days}, "
        f"candidates={candidates}, deleted={deleted}, batch_limit={limit})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--apply", action="store_true", help="Delete the eligible checkpoints."
    )
    args = parser.parse_args()
    if args.days < 1 or args.limit < 1:
        parser.error("--days and --limit must be positive")
    asyncio.run(_run(args.days, args.limit, args.apply))


if __name__ == "__main__":
    main()
