"""What the matcher reads: valid resumes and job postings, their skills, the hashes of pairs already stored.

The rules of "valid" are in ``recruitment-be/docs/ai-service-contract.md`` section 8B, step 2. Every query uses the
model version of the embeddings in use, so vectors of another model never mix in. ``NOW(6)`` runs in the session
time zone (+07:00, see ``app/db.py``), the same clock the backend uses for ``expires_at``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.match.score import JobSkill

LATEST_EXTRACTION = (
    "LEFT JOIN resume_extractions ex ON ex.id = ("
    "SELECT x.id FROM resume_extractions x WHERE x.resume_id = r.id "
    "ORDER BY x.created_at DESC, x.id DESC LIMIT 1)"
)


@dataclass(frozen=True)
class MatchResume:
    id: int
    active: bool
    """False when the resume must be skipped: deleted, not DONE, candidate not ACTIVE, or no vector."""
    vector_ref: Optional[str]
    source_hash: Optional[str]
    experience_months: Optional[int]


@dataclass(frozen=True)
class MatchJob:
    id: int
    active: bool
    """False when the job must be skipped: not shown (not PUBLISHED, expired, company not VERIFIED) or no vector."""
    vector_ref: Optional[str]
    source_hash: Optional[str]
    min_experience_months: int


def _marks(values: Sequence[Any]) -> str:
    return ", ".join(["%s"] * len(values))


def load_resume(cur, resume_id: int, model_version_id: int) -> Optional[MatchResume]:
    """The resume, or None when it does not exist."""
    cur.execute(
        "SELECT r.id, r.deleted_at, r.parse_status, u.status AS candidate_status, "
        "re.vector_ref, re.source_hash, ex.extracted_data "
        "FROM resumes r JOIN users u ON u.id = r.candidate_id "
        "LEFT JOIN resume_embeddings re ON re.resume_id = r.id AND re.model_version_id = %s "
        f"{LATEST_EXTRACTION} WHERE r.id = %s",
        (model_version_id, resume_id),
    )
    row = cur.fetchone()
    if row is None:
        return None
    active = (
        row["deleted_at"] is None
        and row["parse_status"] == "DONE"
        and row["candidate_status"] == "ACTIVE"
        and row["vector_ref"] is not None
    )
    return MatchResume(
        id=row["id"],
        active=active,
        vector_ref=row["vector_ref"],
        source_hash=row["source_hash"],
        experience_months=experience_months(row["extracted_data"]),
    )


def load_job(cur, job_id: int, model_version_id: int) -> Optional[MatchJob]:
    """The job posting, or None when it does not exist."""
    cur.execute(
        "SELECT j.id, j.min_experience_months, je.vector_ref, je.source_hash, "
        "(j.status = 'PUBLISHED' AND j.expires_at > NOW(6) AND c.status = 'VERIFIED') AS shown "
        "FROM jobs j JOIN companies c ON c.id = j.company_id "
        "LEFT JOIN job_embeddings je ON je.job_id = j.id AND je.model_version_id = %s "
        "WHERE j.id = %s",
        (model_version_id, job_id),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return MatchJob(
        id=row["id"],
        active=bool(row["shown"]) and row["vector_ref"] is not None,
        vector_ref=row["vector_ref"],
        source_hash=row["source_hash"],
        min_experience_months=int(row["min_experience_months"]),
    )


def valid_jobs(cur, model_version_id: int) -> List[MatchJob]:
    """Every job posting that is shown and has a vector for this model, by id."""
    cur.execute(
        "SELECT j.id, j.min_experience_months, je.vector_ref, je.source_hash FROM jobs j "
        "JOIN companies c ON c.id = j.company_id AND c.status = 'VERIFIED' "
        "JOIN job_embeddings je ON je.job_id = j.id AND je.model_version_id = %s "
        "WHERE j.status = 'PUBLISHED' AND j.expires_at > NOW(6) ORDER BY j.id",
        (model_version_id,),
    )
    return [
        MatchJob(
            id=row["id"],
            active=True,
            vector_ref=row["vector_ref"],
            source_hash=row["source_hash"],
            min_experience_months=int(row["min_experience_months"]),
        )
        for row in cur.fetchall()
    ]


def valid_resumes(cur, model_version_id: int) -> List[MatchResume]:
    """Every processed resume of an active candidate that is not deleted and has a vector, by id."""
    cur.execute(
        "SELECT r.id, re.vector_ref, re.source_hash, ex.extracted_data FROM resumes r "
        "JOIN users u ON u.id = r.candidate_id AND u.status = 'ACTIVE' "
        "JOIN resume_embeddings re ON re.resume_id = r.id AND re.model_version_id = %s "
        f"{LATEST_EXTRACTION} WHERE r.deleted_at IS NULL AND r.parse_status = 'DONE' ORDER BY r.id",
        (model_version_id,),
    )
    return [
        MatchResume(
            id=row["id"],
            active=True,
            vector_ref=row["vector_ref"],
            source_hash=row["source_hash"],
            experience_months=experience_months(row["extracted_data"]),
        )
        for row in cur.fetchall()
    ]


def job_skills(cur, job_ids: Sequence[int]) -> Dict[int, List[JobSkill]]:
    """The skills of each job, in skill id order. A job without skills is missing from the result."""
    if not job_ids:
        return {}
    cur.execute(
        "SELECT js.job_id, js.skill_id, s.name, js.is_required, js.weight FROM job_skills js "
        f"JOIN skills s ON s.id = js.skill_id WHERE js.job_id IN ({_marks(job_ids)}) "
        "ORDER BY js.job_id, js.skill_id",
        tuple(job_ids),
    )
    result: Dict[int, List[JobSkill]] = {}
    for row in cur.fetchall():
        result.setdefault(row["job_id"], []).append(
            JobSkill(
                skill_id=row["skill_id"],
                name=row["name"],
                is_required=bool(row["is_required"]),
                weight=float(row["weight"]),
            )
        )
    return result


def resume_skill_ids(cur, resume_ids: Sequence[int]) -> Dict[int, Set[int]]:
    """The skill ids of each resume. A resume without skills is missing from the result."""
    if not resume_ids:
        return {}
    cur.execute(
        f"SELECT resume_id, skill_id FROM resume_skills WHERE resume_id IN ({_marks(resume_ids)})",
        tuple(resume_ids),
    )
    result: Dict[int, Set[int]] = {}
    for row in cur.fetchall():
        result.setdefault(row["resume_id"], set()).add(row["skill_id"])
    return result


def stored_pairs_of_resume(cur, resume_id: int, matching_model_version_id: int) -> Dict[int, Tuple[str, str]]:
    """Job id -> (resume_source_hash, job_source_hash) of the pairs of this resume already stored."""
    cur.execute(
        "SELECT job_id, resume_source_hash, job_source_hash FROM match_results "
        "WHERE resume_id = %s AND model_version_id = %s",
        (resume_id, matching_model_version_id),
    )
    return {row["job_id"]: (row["resume_source_hash"], row["job_source_hash"]) for row in cur.fetchall()}


def stored_pairs_of_job(cur, job_id: int, matching_model_version_id: int) -> Dict[int, Tuple[str, str]]:
    """Resume id -> (resume_source_hash, job_source_hash) of the pairs of this job already stored."""
    cur.execute(
        "SELECT resume_id, resume_source_hash, job_source_hash FROM match_results "
        "WHERE job_id = %s AND model_version_id = %s",
        (job_id, matching_model_version_id),
    )
    return {row["resume_id"]: (row["resume_source_hash"], row["job_source_hash"]) for row in cur.fetchall()}


def job_source_hash(embedding_source_hash: str, skills: Iterable[JobSkill]) -> str:
    """Hash of what a job's score depends on (contract section 8B, step 6).

    The text is the vector's ``source_hash``, a newline, then one ``skill_id:is_required:weight`` line per skill in
    skill id order, joined with newlines. The vector hash alone misses ``is_required`` and ``weight``.
    """
    lines = [
        f"{skill.skill_id}:{1 if skill.is_required else 0}:{skill.weight:.2f}"
        for skill in sorted(skills, key=lambda item: item.skill_id)
    ]
    text = embedding_source_hash + "\n" + "\n".join(lines)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def experience_months(extracted_data: Any) -> Optional[int]:
    """``totalExperienceMonths`` of an extraction (contract section 7), or None when it is unknown."""
    if isinstance(extracted_data, (bytes, bytearray)):
        extracted_data = extracted_data.decode("utf-8")
    if isinstance(extracted_data, str):
        try:
            extracted_data = json.loads(extracted_data)
        except ValueError:
            return None
    if not isinstance(extracted_data, dict):
        return None
    value = extracted_data.get("totalExperienceMonths")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value
