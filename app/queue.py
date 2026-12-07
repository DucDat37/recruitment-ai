"""The job queue: the ``ai_processing_jobs`` table shared with recruitment-be.

recruitment-be adds ``QUEUED`` rows; this worker claims them with ``FOR UPDATE SKIP LOCKED`` so several workers
never take the same job. The rules (retries, stale jobs, ``resumes.parse_status``) follow the contract in
``recruitment-be/docs/plan-uc-19-22-ai-xu-ly-cv.md``. Every timestamp is written with ``NOW(6)``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import List, Optional, Sequence

from pymysql.connections import Connection

from app.db import transaction

PARSE_RESUME = "PARSE_RESUME"
EMBED_RESUME = "EMBED_RESUME"
TASK_TYPES = (PARSE_RESUME, EMBED_RESUME)

STATUS_QUEUED = "QUEUED"
STATUS_RUNNING = "RUNNING"
STATUS_SUCCEEDED = "SUCCEEDED"
STATUS_FAILED = "FAILED"

MAX_ERROR_CHARS = 1000


@dataclass(frozen=True)
class Job:
    id: str
    task_type: str
    resume_id: Optional[int]
    attempts: int
    """Attempts made so far, this one included (claiming adds one)."""
    max_attempts: int

    @property
    def is_last_attempt(self) -> bool:
        """True when a transient failure now would fail the job instead of queueing it again."""
        return self.attempts >= self.max_attempts


class JobLostError(Exception):
    """The job is no longer ``RUNNING`` for this worker (requeued as stale meanwhile); its result is dropped."""


def claim(conn: Connection, task_types: Sequence[str] = TASK_TYPES) -> Optional[Job]:
    """Takes the oldest queued job of the given types, or returns None when there is none.

    The job becomes ``RUNNING`` with one more attempt. For ``PARSE_RESUME`` the resume becomes ``PROCESSING``
    unless it was soft-deleted (the task then skips it without touching ``parse_status``).
    """
    if not task_types:
        return None
    placeholders = ", ".join(["%s"] * len(task_types))
    with transaction(conn) as cur:
        cur.execute(
            "SELECT id, task_type, resume_id, attempts, max_attempts FROM ai_processing_jobs "
            f"WHERE status = %s AND task_type IN ({placeholders}) AND attempts < max_attempts "
            "ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED",
            (STATUS_QUEUED, *task_types),
        )
        row = cur.fetchone()
        if row is None:
            return None
        cur.execute(
            "UPDATE ai_processing_jobs SET status = %s, attempts = attempts + 1, started_at = NOW(6), "
            "completed_at = NULL WHERE id = %s",
            (STATUS_RUNNING, row["id"]),
        )
        if row["task_type"] == PARSE_RESUME:
            cur.execute(
                "UPDATE resumes SET parse_status = 'PROCESSING' WHERE id = %s AND deleted_at IS NULL",
                (row["resume_id"],),
            )
    return Job(
        id=row["id"],
        task_type=row["task_type"],
        resume_id=row["resume_id"],
        attempts=row["attempts"] + 1,
        max_attempts=row["max_attempts"],
    )


def succeed(cur, job: Job, message: Optional[str] = None) -> None:
    """Marks the job ``SUCCEEDED``. Call it with the cursor of the transaction that writes the job's result,
    so both are committed together. Raises JobLostError when the job was taken away meanwhile, which rolls
    that transaction back."""
    cur.execute(
        "UPDATE ai_processing_jobs SET status = %s, completed_at = NOW(6), error_message = %s "
        "WHERE id = %s AND status = %s",
        (STATUS_SUCCEEDED, message, job.id, STATUS_RUNNING),
    )
    if cur.rowcount != 1:
        raise JobLostError(job.id)


def fail(conn: Connection, job: Job, error_message: str, permanent: bool) -> str:
    """Records a failure and returns the job's new status.

    A permanent error, or a transient one on the last attempt, makes the job ``FAILED`` (and the resume's
    ``parse_status`` ``FAILED`` for ``PARSE_RESUME``). Otherwise the job goes back to ``QUEUED`` and the resume
    stays ``PROCESSING``.
    """
    status = STATUS_FAILED if permanent or job.is_last_attempt else STATUS_QUEUED
    with transaction(conn) as cur:
        _finish_with_error(cur, job.id, job.task_type, job.resume_id, status, error_message)
    return status


def requeue_stale(conn: Connection, minutes: int, task_types: Sequence[str] = TASK_TYPES) -> List[str]:
    """Jobs ``RUNNING`` for longer than ``minutes`` (their worker died) go back to ``QUEUED``, or ``FAILED``
    when no attempt is left. Returns the ids that were changed."""
    if not task_types:
        return []
    placeholders = ", ".join(["%s"] * len(task_types))
    changed = []
    with transaction(conn) as cur:
        cur.execute(
            "SELECT id, task_type, resume_id, attempts, max_attempts FROM ai_processing_jobs "
            f"WHERE status = %s AND task_type IN ({placeholders}) "
            "AND started_at < NOW(6) - INTERVAL %s MINUTE FOR UPDATE SKIP LOCKED",
            (STATUS_RUNNING, *task_types, minutes),
        )
        for row in cur.fetchall():
            status = STATUS_FAILED if row["attempts"] >= row["max_attempts"] else STATUS_QUEUED
            message = f"STALE: no result within {minutes} minutes"
            _finish_with_error(cur, row["id"], row["task_type"], row["resume_id"], status, message)
            changed.append(row["id"])
    return changed


def enqueue(cur, task_type: str, resume_id: int) -> str:
    """Adds a ``QUEUED`` job inside the caller's transaction and returns its id."""
    if task_type not in TASK_TYPES:
        raise ValueError(f"unsupported task type {task_type}")
    job_id = str(uuid.uuid4())
    cur.execute(
        "INSERT INTO ai_processing_jobs (id, resume_id, task_type, status) VALUES (%s, %s, %s, %s)",
        (job_id, resume_id, task_type, STATUS_QUEUED),
    )
    return job_id


def _finish_with_error(cur, job_id: str, task_type: str, resume_id, status: str, message: str) -> None:
    cur.execute(
        "UPDATE ai_processing_jobs SET status = %s, error_message = %s, "
        "completed_at = CASE WHEN %s = 'FAILED' THEN NOW(6) ELSE NULL END "
        "WHERE id = %s AND status = %s",
        (status, message[:MAX_ERROR_CHARS], status, job_id, STATUS_RUNNING),
    )
    if status == STATUS_FAILED and task_type == PARSE_RESUME and cur.rowcount == 1:
        cur.execute(
            "UPDATE resumes SET parse_status = 'FAILED' WHERE id = %s AND deleted_at IS NULL", (resume_id,)
        )
