"""Writes ``match_results`` (UC-29). Java only reads this table."""

from __future__ import annotations

import json
from typing import Sequence

from app.match.score import PairResult

UPSERT_SQL = (
    "INSERT INTO match_results (resume_id, job_id, model_version_id, score, semantic_score, skill_score, "
    "explanation, resume_source_hash, job_source_hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
    "ON DUPLICATE KEY UPDATE score = VALUES(score), semantic_score = VALUES(semantic_score), "
    "skill_score = VALUES(skill_score), explanation = VALUES(explanation), "
    "resume_source_hash = VALUES(resume_source_hash), job_source_hash = VALUES(job_source_hash), "
    "computed_at = NOW(6)"
)


def save_results(cur, matching_model_version_id: int, results: Sequence[PairResult]) -> None:
    """Stores every pair, replacing the values of a pair that was computed before with the same key."""
    if not results:
        return
    cur.executemany(
        UPSERT_SQL,
        [
            (
                result.resume_id,
                result.job_id,
                matching_model_version_id,
                result.score,
                result.semantic_score,
                result.skill_score,
                json.dumps(result.explanation, ensure_ascii=False),
                result.resume_source_hash,
                result.job_source_hash,
            )
            for result in results
        ],
    )
