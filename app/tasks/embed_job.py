"""EMBED_JOB (UC-26): turns a published job posting into a vector in Qdrant.

The input text is fixed by the contract (section 8A): ``query: Title: <title>``, then ``Skills: <skill names>``
ordered by skill id, then the requirements and the description, one part per line; blank parts are left out with
their line. Job text uses the e5 prefix ``query: `` while resumes use ``passage: ``, as the phase 6 experiment
chose. Its SHA-256 is the ``source_hash``: when it matches the stored one, nothing is recomputed. A job that is no
longer published when the task runs is skipped. The Qdrant point is written first and ``job_embeddings`` after it;
a retry after a failure in between overwrites the same point. When the job is embedded (or was already), ``MATCH_JOB``
is queued in the same transaction, unless one is already waiting.
"""

from __future__ import annotations

from typing import Iterable, Optional

from pymysql.connections import Connection

from app.db import transaction
from app.embed.model import Embedder
from app.embed.vector_store import VectorStore
from app.errors import PermanentError
from app.queue import MATCH_JOB, Job, enqueue_once, succeed
from app.tasks.embed_resume import source_hash

QUERY_PREFIX = "query: "
SKIPPED_NOT_PUBLISHED = "Skipped: job not published"


def build_job_input(
    title: Optional[str],
    skill_names: Iterable[str],
    requirements: Optional[str],
    description: Optional[str],
) -> str:
    parts = [
        _labelled("Title: ", title),
        _labelled("Skills: ", ", ".join(skill_names)),
        (requirements or "").strip(),
        (description or "").strip(),
    ]
    return QUERY_PREFIX + "\n".join(part for part in parts if part)


def _labelled(label: str, value: Optional[str]) -> str:
    value = (value or "").strip()
    return label + value if value else ""


class EmbedJobTask:
    def __init__(self, embedder: Embedder, store: VectorStore, model_version_id: int) -> None:
        self._embedder = embedder
        self._store = store
        self._model_version_id = model_version_id

    def run(self, conn: Connection, job: Job) -> str:
        """Processes one queue entry and returns a short summary for the log (no job content)."""
        if job.job_id is None:
            raise PermanentError("JOB_NOT_FOUND", "the queue entry has no job_id")
        job_id = job.job_id
        with transaction(conn) as cur:
            # Whether the job is still shown is decided in SQL, so NOW(6) uses the session time zone (+07:00)
            # like the backend that wrote expires_at.
            cur.execute(
                "SELECT company_id, title, requirements, description, "
                "(status = 'PUBLISHED' AND expires_at IS NOT NULL AND expires_at > NOW(6)) AS published "
                "FROM jobs WHERE id = %s",
                (job_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise PermanentError("JOB_NOT_FOUND", f"no job {job_id}")
            if not row["published"]:
                succeed(cur, job, SKIPPED_NOT_PUBLISHED)
                return "skipped, job not published"
            cur.execute(
                "SELECT s.name FROM job_skills js JOIN skills s ON s.id = js.skill_id "
                "WHERE js.job_id = %s ORDER BY js.skill_id",
                (job_id,),
            )
            skill_names = [skill["name"] for skill in cur.fetchall()]
            text = build_job_input(row["title"], skill_names, row["requirements"], row["description"])
            digest = source_hash(text)
            cur.execute(
                "SELECT source_hash FROM job_embeddings WHERE job_id = %s AND model_version_id = %s",
                (job_id, self._model_version_id),
            )
            existing = cur.fetchone()
            if existing is not None and existing["source_hash"] == digest:
                succeed(cur, job)
                enqueue_once(cur, MATCH_JOB, job_id=job_id)
                return "unchanged, not recomputed"

        vector = self._embedder.embed(text)
        point_id = self._store.upsert_job(
            job_id,
            self._model_version_id,
            len(vector),
            vector,
            {
                "job_id": job_id,
                "company_id": row["company_id"],
                "model_version_id": self._model_version_id,
                "source_hash": digest,
            },
        )
        with transaction(conn) as cur:
            cur.execute(
                "INSERT INTO job_embeddings (job_id, model_version_id, vector_ref, source_hash) "
                "VALUES (%s, %s, %s, %s) "
                "ON DUPLICATE KEY UPDATE vector_ref = VALUES(vector_ref), source_hash = VALUES(source_hash), "
                "created_at = NOW(6)",
                (job_id, self._model_version_id, point_id, digest),
            )
            succeed(cur, job)
            enqueue_once(cur, MATCH_JOB, job_id=job_id)
        return f"DONE, {len(skill_names)} skills, {len(vector)} dimensions, point {point_id}"
