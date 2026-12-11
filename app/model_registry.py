"""Rows of ``model_versions`` that belong to this worker (contract section 5).

recruitment-be does not seed them. At start-up the worker makes sure its own rows exist (unique on ``model_name`` +
``version``) and uses their ids: extraction (``resume_extractions``), embedding (the vectors) and matching
(``match_results``).

A new row is inserted as ``ACTIVE`` and retires the ``ACTIVE`` row of the same task in the same transaction, so each
task has at most one ``ACTIVE`` row. An embedding row is inserted as ``DRAFT`` instead; ``app/rollout.py`` activates it
once its vectors are complete. An existing row is used as it is. A changed setting needs a new version in the code,
so results of different settings never overwrite each other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

from pymysql.connections import Connection

from app.db import transaction

TASK_EXTRACTION = "EXTRACTION"
TASK_EMBEDDING = "EMBEDDING"
TASK_MATCHING = "MATCHING"

STATUS_ACTIVE = "ACTIVE"
STATUS_DRAFT = "DRAFT"
STATUS_RETIRED = "RETIRED"


class ModelRegistryError(Exception):
    """The row cannot be used: it was registered for another task or with other settings, or it is missing."""


@dataclass(frozen=True)
class Registration:
    """The row of a model: its id and its status."""

    id: int
    status: str


def ensure_row(
    conn: Connection,
    task: str,
    model_name: str,
    version: str,
    embedding_dimensions: Optional[int] = None,
    metrics: Optional[Dict[str, Any]] = None,
    activate_now: bool = True,
) -> Registration:
    """Returns the row of this model, inserting it when missing.

    A missing row is inserted as ``ACTIVE`` when ``activate_now`` (after retiring the ``ACTIVE`` row of the task),
    otherwise as ``DRAFT``. An existing row is returned unchanged.
    """
    with transaction(conn) as cur:
        row = _find(cur, model_name, version)
        if row is None:
            row = _insert(cur, task, model_name, version, embedding_dimensions, metrics, activate_now)
    if row is None:
        raise ModelRegistryError(f"model_versions row {model_name} {version} could not be created")
    if row["task"] != task:
        raise ModelRegistryError(f"model_versions row {model_name} {version} is registered for {row['task']}")
    if _from_json(row["metrics"]) != metrics:
        raise ModelRegistryError(
            f"model_versions row {model_name} {version} was registered with other settings; "
            "give the new settings a new version in the code"
        )
    return Registration(id=int(row["id"]), status=row["status"])


def activate(conn: Connection, model_version_id: int) -> None:
    """Makes a ``DRAFT`` row ``ACTIVE`` and retires the ``ACTIVE`` row of its task, in one transaction."""
    with transaction(conn) as cur:
        cur.execute("SELECT task, status FROM model_versions WHERE id = %s FOR UPDATE", (model_version_id,))
        row = cur.fetchone()
        if row is None:
            raise ModelRegistryError(f"model_versions.id {model_version_id} does not exist")
        if row["status"] == STATUS_ACTIVE:
            return
        if row["status"] != STATUS_DRAFT:
            raise ModelRegistryError(f"model_versions.id {model_version_id} is {row['status']} and cannot be activated")
        task = row["task"]
        # Lock the task's rows first, so that a second worker cannot activate another row of the same task meanwhile.
        cur.execute("SELECT id FROM model_versions WHERE task = %s FOR UPDATE", (task,))
        cur.execute(
            "UPDATE model_versions SET status = 'RETIRED' WHERE task = %s AND status = 'ACTIVE' AND id <> %s",
            (task, model_version_id),
        )
        cur.execute("UPDATE model_versions SET status = 'ACTIVE' WHERE id = %s", (model_version_id,))


def _find(cur, model_name: str, version: str) -> Optional[dict]:
    cur.execute(
        "SELECT id, task, status, metrics FROM model_versions WHERE model_name = %s AND version = %s",
        (model_name, version),
    )
    return cur.fetchone()


def _insert(
    cur,
    task: str,
    model_name: str,
    version: str,
    embedding_dimensions: Optional[int],
    metrics: Optional[Dict[str, Any]],
    activate_now: bool,
) -> Optional[dict]:
    if activate_now:
        # Lock the task's rows, then retire its ACTIVE row, so that the unique index on active_task never sees two.
        cur.execute("SELECT id FROM model_versions WHERE task = %s FOR UPDATE", (task,))
        cur.execute("UPDATE model_versions SET status = 'RETIRED' WHERE task = %s AND status = 'ACTIVE'", (task,))
    status = STATUS_ACTIVE if activate_now else STATUS_DRAFT
    # INSERT IGNORE keeps the existing row when another worker inserted it first. The status is one of the constants
    # above, never user input, so it is written into the SQL text and the parameters stay the same as before.
    cur.execute(
        "INSERT IGNORE INTO model_versions (model_name, version, task, embedding_dimensions, metrics, status) "
        f"VALUES (%s, %s, %s, %s, %s, '{status}')",
        (model_name, version, task, embedding_dimensions, _to_json(metrics)),
    )
    return _find(cur, model_name, version)


def _to_json(metrics: Optional[Dict[str, Any]]) -> Optional[str]:
    return None if metrics is None else json.dumps(metrics, sort_keys=True)


def _from_json(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    return json.loads(value) if isinstance(value, str) else value
