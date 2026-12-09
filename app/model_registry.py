"""Rows of ``model_versions`` that belong to this worker.

recruitment-be does not seed them: at start-up the worker makes sure its own rows exist (unique on
``model_name`` + ``version``) and uses their ids: extraction (``resume_extractions``), embedding (the vectors) and
matching (``match_results``). A new row is ``ACTIVE``. An existing row is used as it is, but only when its
``metrics`` equal the settings asked for now: a changed setting needs a new version in the code, so results of
different settings never overwrite each other. Rows of other models are never touched.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from pymysql.connections import Connection

from app.db import transaction

TASK_EXTRACTION = "EXTRACTION"
TASK_EMBEDDING = "EMBEDDING"
TASK_MATCHING = "MATCHING"


class ModelRegistryError(Exception):
    """The ``(model_name, version)`` row exists but was registered for another task."""


def ensure(
    conn: Connection,
    task: str,
    model_name: str,
    version: str,
    embedding_dimensions: Optional[int] = None,
    metrics: Optional[Dict[str, Any]] = None,
) -> int:
    """Returns the id of the row for this model, inserting it (``ACTIVE``) when missing."""
    with transaction(conn) as cur:
        # INSERT IGNORE keeps the existing row when another worker inserted it first.
        cur.execute(
            "INSERT IGNORE INTO model_versions (model_name, version, task, embedding_dimensions, metrics, status) "
            "VALUES (%s, %s, %s, %s, %s, 'ACTIVE')",
            (model_name, version, task, embedding_dimensions, _to_json(metrics)),
        )
        cur.execute(
            "SELECT id, task, metrics FROM model_versions WHERE model_name = %s AND version = %s",
            (model_name, version),
        )
        row = cur.fetchone()
    if row is None:
        raise ModelRegistryError(f"model_versions row {model_name} {version} could not be created")
    if row["task"] != task:
        raise ModelRegistryError(f"model_versions row {model_name} {version} is registered for {row['task']}")
    if _from_json(row["metrics"]) != metrics:
        raise ModelRegistryError(
            f"model_versions row {model_name} {version} was registered with other settings; "
            "give the new settings a new version in the code"
        )
    return int(row["id"])


def _to_json(metrics: Optional[Dict[str, Any]]) -> Optional[str]:
    return None if metrics is None else json.dumps(metrics, sort_keys=True)


def _from_json(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    return json.loads(value) if isinstance(value, str) else value
