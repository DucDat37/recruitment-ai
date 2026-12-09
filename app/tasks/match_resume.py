"""MATCH_RESUME (UC-29): scores one resume against every job posting that is shown now.

The reads and the hash check run in one transaction; the vectors come from Qdrant, where they were stored by the
embedding task and are not computed again. A pair whose resume hash and job hash equal the stored ones is skipped
(UC-33). Every computed pair is stored, whatever its score (decision Q5): Java filters them when it builds a
recommendation. A job whose vector Qdrant does not hold is left out of this run, and the summary counts it.
"""

from __future__ import annotations

from typing import List

from pymysql.connections import Connection

from app.db import transaction
from app.embed.vector_store import JOBS, RESUMES, VectorStore
from app.errors import PermanentError
from app.match import candidates
from app.match.results import save_results
from app.match.score import MatchWeights, PairResult, cosine, score_pair
from app.queue import Job, succeed
from app.tasks.match_common import required_vector

SKIPPED_RESUME_NOT_ACTIVE = "Skipped: resume not active"


class MatchResumeTask:
    def __init__(
        self,
        store: VectorStore,
        weights: MatchWeights,
        embedding_model_version_id: int,
        matching_model_version_id: int,
    ) -> None:
        self._store = store
        self._weights = weights
        self._embedding_id = embedding_model_version_id
        self._matching_id = matching_model_version_id

    def run(self, conn: Connection, job: Job) -> str:
        """Processes one queue entry and returns a short summary for the log (no resume content)."""
        if job.resume_id is None:
            raise PermanentError("RESUME_NOT_FOUND", "the queue entry has no resume_id")
        resume_id = job.resume_id
        with transaction(conn) as cur:
            resume = candidates.load_resume(cur, resume_id, self._embedding_id)
            if resume is None:
                raise PermanentError("RESUME_NOT_FOUND", f"no resume {resume_id}")
            if not resume.active:
                succeed(cur, job, SKIPPED_RESUME_NOT_ACTIVE)
                return "skipped, resume not active"
            jobs = candidates.valid_jobs(cur, self._embedding_id)
            skills = candidates.job_skills(cur, [item.id for item in jobs])
            job_hashes = {
                item.id: candidates.job_source_hash(item.source_hash, skills.get(item.id, [])) for item in jobs
            }
            stored = candidates.stored_pairs_of_resume(cur, resume_id, self._matching_id)
            pending = [
                item for item in jobs if stored.get(item.id) != (resume.source_hash, job_hashes[item.id])
            ]
            resume_skills = candidates.resume_skill_ids(cur, [resume_id]).get(resume_id, set())

        results: List[PairResult] = []
        missing = 0
        if pending:
            resume_vector = required_vector(
                self._store, RESUMES, self._embedding_id, resume.vector_ref, f"resume {resume_id}", "EMBED_RESUME"
            )
            job_vectors = self._store.get_vectors(JOBS, self._embedding_id, [item.vector_ref for item in pending])
            for item in pending:
                vector = job_vectors.get(item.vector_ref)
                if vector is None:
                    missing += 1
                    continue
                results.append(
                    score_pair(
                        resume_id=resume_id,
                        job_id=item.id,
                        cos=cosine(resume_vector, vector),
                        skills=skills.get(item.id, []),
                        resume_skill_ids=resume_skills,
                        resume_experience_months=resume.experience_months,
                        job_min_experience_months=item.min_experience_months,
                        weights=self._weights,
                        resume_source_hash=resume.source_hash,
                        job_source_hash=job_hashes[item.id],
                    )
                )

        with transaction(conn) as cur:
            save_results(cur, self._matching_id, results)
            succeed(cur, job)
        unchanged = len(jobs) - len(pending)
        return f"DONE, {len(results)} pairs computed, {unchanged} unchanged, {missing} missing vectors"
