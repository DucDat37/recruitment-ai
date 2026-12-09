"""The job queue: the ``ai_processing_jobs`` table shared with recruitment-be.

recruitment-be adds ``QUEUED`` rows; this worker claims them with ``FOR UPDATE SKIP LOCKED`` so several workers
never take the same job. The rules (retries, stale jobs, ``resumes.parse_status``) follow the contract in
``recruitment-be/docs/ai-service-contract.md``. Every timestamp is written with ``NOW(6)``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import List, Optional, Sequence

from pymysql.connections import Connection

from app.db import transaction

PARSE_RESUME = "PARSE_RESUME"
EMBED_RESUME = "EMBED_RESUME"
EMBED_JOB = "EMBED_JOB"
MATCH_RESUME = "MATCH_RESUME"
MATCH_JOB = "MATCH_JOB"
TASK_TYPES = (PARSE_RESUME, EMBED_RESUME, EMBED_JOB, MATCH_RESUME, MATCH_JOB)
RESUME_TASKS = (PARSE_RESUME, EMBED_RESUME, MATCH_RESUME)
"""Task types whose target is ``resume_id``."""
JOB_TASKS = (EMBED_JOB, MATCH_JOB)
"""Task types whose target is ``job_id``, a job posting."""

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
    job_id: Optional[int] = None
    """The job posting of an ``EMBED_JOB`` or ``MATCH_JOB`` (``ai_processing_jobs.job_id``); None for resume tasks."""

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
            "SELECT id, task_type, resume_id, job_id, attempts, max_attempts FROM ai_processing_jobs "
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
        job_id=row.get("job_id"),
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


def enqueue(cur, task_type: str, resume_id: Optional[int] = None, job_id: Optional[int] = None) -> str:
    """Adds a ``QUEUED`` job inside the caller's transaction and returns its id.

    Resume tasks need ``resume_id``; ``EMBED_JOB`` and ``MATCH_JOB`` need ``job_id`` (the job posting), as the
    table's CHECK constraint requires.
    """
    if task_type not in TASK_TYPES:
        raise ValueError(f"unsupported task type {task_type}")
    queue_id = str(uuid.uuid4())
    if task_type in JOB_TASKS:
        if job_id is None:
            raise ValueError(f"{task_type} needs a job_id")
        cur.execute(
            "INSERT INTO ai_processing_jobs (id, job_id, task_type, status) VALUES (%s, %s, %s, %s)",
            (queue_id, job_id, task_type, STATUS_QUEUED),
        )
    else:
        if resume_id is None:
            raise ValueError(f"{task_type} needs a resume_id")
        cur.execute(
            "INSERT INTO ai_processing_jobs (id, resume_id, task_type, status) VALUES (%s, %s, %s, %s)",
            (queue_id, resume_id, task_type, STATUS_QUEUED),
        )
    return queue_id


def enqueue_once(
    cur, task_type: str, resume_id: Optional[int] = None, job_id: Optional[int] = None
) -> Optional[str]:
    """Like ``enqueue``, but adds nothing when a ``QUEUED`` job of the same type already waits for the same target.

    Returns None then. A ``RUNNING`` job does not count: it may have read the data before the change that calls this.
    Two workers that finish at the same moment can both add one; the extra run finds every pair unchanged.
    """
    if task_type not in TASK_TYPES:
        raise ValueError(f"unsupported task type {task_type}")
    target_column, target = ("resume_id", resume_id) if task_type in RESUME_TASKS else ("job_id", job_id)
    cur.execute(
        f"SELECT id FROM ai_processing_jobs WHERE task_type = %s AND {target_column} = %s AND status = %s LIMIT 1",
        (task_type, target, STATUS_QUEUED),
    )
    if cur.fetchone() is not None:
        return None
    return enqueue(cur, task_type, resume_id=resume_id, job_id=job_id)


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
