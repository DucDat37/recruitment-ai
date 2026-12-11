"""Activates this worker's DRAFT rows once their data is ready (contract section 5).

A new embedding model is inserted as ``DRAFT``, so the ``ACTIVE`` embedding model keeps serving while the new one is
filled. ``enqueue_missing`` queues ``EMBED_RESUME`` and ``EMBED_JOB`` for every row that has no vector for the model.
When ``missing_count`` reaches 0, the embedding row is activated, then the matching row, which depends on it. The
check runs when the queue is idle, at most once per ``check_every_seconds``.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from pymysql.connections import Connection

from app import model_registry
from app.db import transaction
from app.queue import EMBED_JOB, EMBED_RESUME, enqueue_once

log = logging.getLogger(__name__)

# Only jobs that the backend shows are embedded, the same rule as in tasks/embed_job.py.
_RESUMES_WITHOUT_VECTOR = (
    "FROM resumes r WHERE r.parse_status = 'DONE' AND r.deleted_at IS NULL "
    "AND NOT EXISTS (SELECT 1 FROM resume_embeddings e WHERE e.resume_id = r.id AND e.model_version_id = %s)"
)
_JOBS_WITHOUT_VECTOR = (
    "FROM jobs j WHERE j.status = 'PUBLISHED' AND j.expires_at IS NOT NULL AND j.expires_at > NOW(6) "
    "AND NOT EXISTS (SELECT 1 FROM job_embeddings e WHERE e.job_id = j.id AND e.model_version_id = %s)"
)


def enqueue_missing(conn: Connection, model_version_id: int) -> int:
    """Queues one embedding job per resume and per job that has no vector for the model. Returns how many."""
    with transaction(conn) as cur:
        cur.execute("SELECT r.id " + _RESUMES_WITHOUT_VECTOR, (model_version_id,))
        resume_ids = [row["id"] for row in cur.fetchall()]
        cur.execute("SELECT j.id " + _JOBS_WITHOUT_VECTOR, (model_version_id,))
        job_ids = [row["id"] for row in cur.fetchall()]
        for resume_id in resume_ids:
            enqueue_once(cur, EMBED_RESUME, resume_id=resume_id)
        for job_id in job_ids:
            enqueue_once(cur, EMBED_JOB, job_id=job_id)
    return len(resume_ids) + len(job_ids)


def missing_count(conn: Connection, model_version_id: int) -> int:
    """How many resumes and published jobs still have no vector for the model."""
    with transaction(conn) as cur:
        cur.execute(
            "SELECT (SELECT COUNT(*) " + _RESUMES_WITHOUT_VECTOR + ") + (SELECT COUNT(*) " + _JOBS_WITHOUT_VECTOR
            + ") AS missing",
            (model_version_id, model_version_id),
        )
        return int(cur.fetchone()["missing"])


class Rollout:
    """The DRAFT rows of this worker that still have to be activated."""

    def __init__(
        self,
        embedding: model_registry.Registration,
        matching: model_registry.Registration,
        check_every_seconds: float = 60.0,
    ) -> None:
        self._embedding_id: Optional[int] = embedding.id if embedding.status == model_registry.STATUS_DRAFT else None
        self._matching_id: Optional[int] = matching.id if matching.status == model_registry.STATUS_DRAFT else None
        self._check_every = check_every_seconds
        self._next_check = 0.0
        self._last_missing: Optional[int] = None

    @property
    def pending(self) -> bool:
        return self._embedding_id is not None or self._matching_id is not None

    def start(self, conn: Connection) -> None:
        """Queues the vectors a DRAFT embedding row is missing. Queuing again after a restart adds nothing new."""
        if self._embedding_id is not None:
            queued = enqueue_missing(conn, self._embedding_id)
            log.info("Embedding model %s is DRAFT; %s embedding jobs queued", self._embedding_id, queued)

    def on_idle(self, conn: Connection) -> None:
        """Activates what is ready. Called by the worker when the queue is empty."""
        if not self.pending or time.monotonic() < self._next_check:
            return
        self._next_check = time.monotonic() + self._check_every
        if self._embedding_id is not None:
            missing = missing_count(conn, self._embedding_id)
            if missing:
                if missing != self._last_missing:
                    log.info("Embedding model %s still has %s vectors to make", self._embedding_id, missing)
                    self._last_missing = missing
                return
            model_registry.activate(conn, self._embedding_id)
            log.info("Embedding model %s is ACTIVE", self._embedding_id)
            self._embedding_id = None
        if self._matching_id is not None:
            model_registry.activate(conn, self._matching_id)
            log.info("Matching model %s is ACTIVE", self._matching_id)
            self._matching_id = None
