"""EMBED_RESUME (UC-21): turns a parsed resume into a vector in Qdrant.

The input text is fixed by the contract: ``passage: Skills: <skill names>\\n<extracted text>``, with skill names
from ``resume_skills`` (so a candidate's edits in UC-22 count) ordered by skill id. Its SHA-256 is the
``source_hash``: when it matches the stored one, nothing is recomputed. The Qdrant point is written first and
``resume_embeddings`` after it; a retry after a failure in between overwrites the same point. When the resume is
embedded (or was already), ``MATCH_RESUME`` is queued in the same transaction, unless one is already waiting.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Optional

from pymysql.connections import Connection

from app.db import transaction
from app.embed.model import Embedder
from app.embed.vector_store import VectorStore
from app.errors import PermanentError
from app.queue import MATCH_RESUME, Job, enqueue_once, succeed
from app.tasks.parse_resume import SKIPPED_DELETED

PASSAGE_PREFIX = "passage: "


def build_input(skill_names: Iterable[str], extracted_text: Optional[str]) -> str:
    return f"{PASSAGE_PREFIX}Skills: {', '.join(skill_names)}\n{extracted_text or ''}"


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbedResumeTask:
    def __init__(self, embedder: Embedder, store: VectorStore, model_version_id: int) -> None:
        self._embedder = embedder
        self._store = store
        self._model_version_id = model_version_id

    def run(self, conn: Connection, job: Job) -> str:
        """Processes one job and returns a short summary for the log (no resume content)."""
        if job.resume_id is None:
            raise PermanentError("RESUME_NOT_FOUND", "the job has no resume_id")
        resume_id = job.resume_id
        with transaction(conn) as cur:
            cur.execute("SELECT candidate_id, deleted_at FROM resumes WHERE id = %s", (resume_id,))
            resume = cur.fetchone()
            if resume is None:
                raise PermanentError("RESUME_NOT_FOUND", f"no resume {resume_id}")
            if resume["deleted_at"] is not None:
                succeed(cur, job, SKIPPED_DELETED)
                return "skipped, resume deleted"
            cur.execute(
                "SELECT extracted_text FROM resume_extractions WHERE resume_id = %s "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (resume_id,),
            )
            extraction = cur.fetchone()
            if extraction is None:
                raise PermanentError("NO_EXTRACTION", f"resume {resume_id} has not been parsed")
            cur.execute(
                "SELECT s.name FROM resume_skills rs JOIN skills s ON s.id = rs.skill_id "
                "WHERE rs.resume_id = %s ORDER BY rs.skill_id",
                (resume_id,),
            )
            skill_names = [row["name"] for row in cur.fetchall()]
            text = build_input(skill_names, extraction["extracted_text"])
            digest = source_hash(text)
            cur.execute(
                "SELECT source_hash FROM resume_embeddings WHERE resume_id = %s AND model_version_id = %s",
                (resume_id, self._model_version_id),
            )
            existing = cur.fetchone()
            if existing is not None and existing["source_hash"] == digest:
                succeed(cur, job)
                enqueue_once(cur, MATCH_RESUME, resume_id=resume_id)
                return "unchanged, not recomputed"

        vector = self._embedder.embed(text)
        point_id = self._store.upsert_resume(
            resume_id,
            self._model_version_id,
            len(vector),
            vector,
            {
                "resume_id": resume_id,
                "candidate_id": resume["candidate_id"],
                "model_version_id": self._model_version_id,
                "source_hash": digest,
            },
        )
        with transaction(conn) as cur:
            cur.execute(
                "INSERT INTO resume_embeddings (resume_id, model_version_id, vector_ref, source_hash) "
                "VALUES (%s, %s, %s, %s) "
                "ON DUPLICATE KEY UPDATE vector_ref = VALUES(vector_ref), source_hash = VALUES(source_hash), "
                "created_at = NOW(6)",
                (resume_id, self._model_version_id, point_id, digest),
            )
            succeed(cur, job)
            enqueue_once(cur, MATCH_RESUME, resume_id=resume_id)
        return f"DONE, {len(skill_names)} skills, {len(vector)} dimensions, point {point_id}"
