"""Rows of ``model_versions`` that belong to this worker.

recruitment-be does not seed them: at start-up the worker makes sure its own row exists (unique on
``model_name`` + ``version``) and uses its id for ``resume_extractions``. A new row is ``ACTIVE``; an existing
row is used as it is, and rows of other models are never touched. Changing the model or the prompt gives a
new row, so results of different models never overwrite each other.
"""

from __future__ import annotations

from typing import Optional

from pymysql.connections import Connection

from app.db import transaction

TASK_EXTRACTION = "EXTRACTION"
TASK_EMBEDDING = "EMBEDDING"


class ModelRegistryError(Exception):
    """The ``(model_name, version)`` row exists but was registered for another task."""


def ensure(
    conn: Connection,
    task: str,
    model_name: str,
    version: str,
    embedding_dimensions: Optional[int] = None,
) -> int:
    """Returns the id of the row for this model, inserting it (``ACTIVE``) when missing."""
    with transaction(conn) as cur:
        # INSERT IGNORE keeps the existing row when another worker inserted it first.
        cur.execute(
            "INSERT IGNORE INTO model_versions (model_name, version, task, embedding_dimensions, status) "
            "VALUES (%s, %s, %s, %s, 'ACTIVE')",
            (model_name, version, task, embedding_dimensions),
        )
        cur.execute(
            "SELECT id, task FROM model_versions WHERE model_name = %s AND version = %s",
            (model_name, version),
        )
        row = cur.fetchone()
    if row is None:
        raise ModelRegistryError(f"model_versions row {model_name} {version} could not be created")
    if row["task"] != task:
        raise ModelRegistryError(f"model_versions row {model_name} {version} is registered for {row['task']}")
    return int(row["id"])
