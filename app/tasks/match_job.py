"""MATCH_JOB (UC-29): scores one job posting against every resume of every active candidate.

Same rules as MATCH_RESUME: one transaction for the reads and the hash check, vectors read from Qdrant, unchanged
pairs skipped (UC-33), every computed pair stored (Q5), and a resume without a vector in Qdrant left out of the run.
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

SKIPPED_JOB_NOT_PUBLISHED = "Skipped: job not published"


class MatchJobTask:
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
        """Processes one queue entry and returns a short summary for the log (no job content)."""
        if job.job_id is None:
            raise PermanentError("JOB_NOT_FOUND", "the queue entry has no job_id")
        job_id = job.job_id
        with transaction(conn) as cur:
            subject = candidates.load_job(cur, job_id, self._embedding_id)
            if subject is None:
                raise PermanentError("JOB_NOT_FOUND", f"no job {job_id}")
            if not subject.active:
                succeed(cur, job, SKIPPED_JOB_NOT_PUBLISHED)
                return "skipped, job not published"
            skills = candidates.job_skills(cur, [job_id]).get(job_id, [])
            job_hash = candidates.job_source_hash(subject.source_hash, skills)
            resumes = candidates.valid_resumes(cur, self._embedding_id)
            stored = candidates.stored_pairs_of_job(cur, job_id, self._matching_id)
            pending = [item for item in resumes if stored.get(item.id) != (item.source_hash, job_hash)]
            resume_skills = candidates.resume_skill_ids(cur, [item.id for item in pending])

        results: List[PairResult] = []
        missing = 0
        if pending:
            job_vector = required_vector(
                self._store, JOBS, self._embedding_id, subject.vector_ref, f"job {job_id}", "EMBED_JOB"
            )
            resume_vectors = self._store.get_vectors(RESUMES, self._embedding_id, [item.vector_ref for item in pending])
            for item in pending:
                vector = resume_vectors.get(item.vector_ref)
                if vector is None:
                    missing += 1
                    continue
                results.append(
                    score_pair(
                        resume_id=item.id,
                        job_id=job_id,
                        cos=cosine(vector, job_vector),
                        skills=skills,
                        resume_skill_ids=resume_skills.get(item.id, set()),
                        resume_experience_months=item.experience_months,
                        job_min_experience_months=subject.min_experience_months,
                        weights=self._weights,
                        resume_source_hash=item.source_hash,
                        job_source_hash=job_hash,
                    )
                )

        with transaction(conn) as cur:
            save_results(cur, self._matching_id, results)
            succeed(cur, job)
        unchanged = len(resumes) - len(pending)
        return f"DONE, {len(results)} pairs computed, {unchanged} unchanged, {missing} missing vectors"
