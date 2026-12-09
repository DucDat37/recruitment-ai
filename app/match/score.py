"""Score of one resume against one job posting (UC-29, decision Q7 of phase 7).

Pure functions: no database and no vector store. The formulas are in ``recruitment-be/docs/ai-service-contract.md``
section 8B; alpha, L and H were chosen by experiment M7.0 on 09/12/2026.

    skill_score    = sum(w_i * has_i) / sum(w_i) over the skills of the job
                     w_i = weight, times ``optional_skill_factor`` when the skill is not required
                     has_i = 1 when the resume has the skill
    semantic_score = clamp((cos - low) / (high - low), 0, 1)
    score          = alpha * skill_score + (1 - alpha) * semantic_score

All three values are stored rounded to 5 digits, the scale of ``match_results`` (DECIMAL(6,5)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Set

MODEL_NAME = "skill-semantic"
MODEL_VERSION = "1"
"""Stored as ``model_versions.model_name`` and ``version``. A new setting or formula needs a new version."""

DECIMAL_PLACES = 5
"""Digits kept for the stored scores."""

EXPLANATION_COSINE_PLACES = 4
"""Digits kept for the cosine in ``explanation`` (the contract example shows 0.8412)."""


@dataclass(frozen=True)
class MatchWeights:
    """The settings of the score. Changing any of them needs a new ``MODEL_VERSION``."""

    alpha: float = 0.8
    """Share of the skill score in the total (``1 - alpha`` goes to the semantic score)."""
    low: float = 0.75
    """L: the cosine that gives a semantic score of 0."""
    high: float = 0.92
    """H: the cosine that gives a semantic score of 1."""
    optional_skill_factor: float = 0.5
    """Weight factor of a skill the job does not require."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be between 0 and 1, not {self.alpha}")
        if self.high <= self.low:
            raise ValueError(f"high ({self.high}) must be greater than low ({self.low})")
        if self.optional_skill_factor < 0.0:
            raise ValueError(f"the optional skill factor must not be negative, not {self.optional_skill_factor}")

    def as_metrics(self, embedding_model_version_id: int) -> Dict[str, Any]:
        """The ``metrics`` of the ``MATCHING`` row in ``model_versions`` (contract section 8B)."""
        return {
            "alpha": self.alpha,
            "low": self.low,
            "high": self.high,
            "optionalSkillFactor": self.optional_skill_factor,
            "embeddingModelVersionId": embedding_model_version_id,
        }


@dataclass(frozen=True)
class JobSkill:
    """A skill of a job posting, as ``job_skills`` and ``skills`` give it."""

    skill_id: int
    name: str
    is_required: bool
    weight: float


@dataclass(frozen=True)
class PairResult:
    """The stored values of one ``match_results`` row."""

    resume_id: int
    job_id: int
    score: float
    semantic_score: float
    skill_score: float
    explanation: Dict[str, Any]
    resume_source_hash: str
    job_source_hash: str


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of two vectors; 0.0 when one of them is the zero vector."""
    if len(a) != len(b):
        raise ValueError(f"vectors have different sizes: {len(a)} and {len(b)}")
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def skill_score(skills: Iterable[JobSkill], resume_skill_ids: Set[int], optional_skill_factor: float) -> float:
    """Share of the job's skill weight that the resume has; 0.0 when the job has no weight at all."""
    total = 0.0
    matched = 0.0
    for skill in skills:
        weight = skill.weight * (1.0 if skill.is_required else optional_skill_factor)
        total += weight
        if skill.skill_id in resume_skill_ids:
            matched += weight
    return matched / total if total > 0.0 else 0.0


def semantic_score(cos: float, low: float, high: float) -> float:
    """The cosine rescaled linearly from [low, high] to [0, 1], clamped to that range."""
    return min(1.0, max(0.0, (cos - low) / (high - low)))


def build_explanation(
    cos: float,
    skills: Sequence[JobSkill],
    resume_skill_ids: Set[int],
    resume_experience_months: Optional[int],
    job_min_experience_months: Optional[int],
) -> Dict[str, Any]:
    """The ``explanation`` JSON of a pair (contract section 8B, step 7). Skill names are the ones of this run."""
    matched = []
    missing = []
    for skill in skills:
        item = {"skillId": skill.skill_id, "name": skill.name, "isRequired": skill.is_required}
        (matched if skill.skill_id in resume_skill_ids else missing).append(item)
    return {
        "cosine": round(cos, EXPLANATION_COSINE_PLACES),
        "matchedSkills": matched,
        "missingSkills": missing,
        "resumeExperienceMonths": resume_experience_months,
        "jobMinExperienceMonths": job_min_experience_months,
    }


def score_pair(
    *,
    resume_id: int,
    job_id: int,
    cos: float,
    skills: Sequence[JobSkill],
    resume_skill_ids: Set[int],
    resume_experience_months: Optional[int],
    job_min_experience_months: Optional[int],
    weights: MatchWeights,
    resume_source_hash: str,
    job_source_hash: str,
) -> PairResult:
    """Scores one resume against one job: the values to store in ``match_results``."""
    skills_part = skill_score(skills, resume_skill_ids, weights.optional_skill_factor)
    semantic_part = semantic_score(cos, weights.low, weights.high)
    total = weights.alpha * skills_part + (1.0 - weights.alpha) * semantic_part
    return PairResult(
        resume_id=resume_id,
        job_id=job_id,
        score=round(total, DECIMAL_PLACES),
        semantic_score=round(semantic_part, DECIMAL_PLACES),
        skill_score=round(skills_part, DECIMAL_PLACES),
        explanation=build_explanation(
            cos, skills, resume_skill_ids, resume_experience_months, job_min_experience_months
        ),
        resume_source_hash=resume_source_hash,
        job_source_hash=job_source_hash,
    )
