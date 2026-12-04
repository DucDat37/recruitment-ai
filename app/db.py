"""MySQL access.

recruitment-be owns the schema through Flyway; this service never creates or alters tables. Timestamps are
written with ``NOW(6)`` in SQL. The ``DATETIME`` columns hold Vietnam local time, so every session sets
``time_zone`` to ``+07:00`` to make ``NOW(6)`` agree with the backend whatever the server's own time zone is.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

import pymysql
from pymysql.connections import Connection
from pymysql.cursors import DictCursor

from app.config import Settings, get_settings

SESSION_TIME_ZONE = "+07:00"


def connect(settings: Optional[Settings] = None) -> Connection:
    """Opens a connection with autocommit off; rows come back as dicts."""
    s = settings or get_settings()
    return pymysql.connect(
        host=s.db_host,
        port=s.db_port,
        user=s.db_username,
        password=s.db_password.get_secret_value(),
        database=s.db_name,
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
        connect_timeout=10,
        init_command=f"SET time_zone = '{SESSION_TIME_ZONE}'",
    )


@contextmanager
def transaction(conn: Connection) -> Iterator[DictCursor]:
    """Yields a cursor and commits when the block ends, or rolls back if it raises."""
    cursor = conn.cursor()
    try:
        yield cursor
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        cursor.close()
