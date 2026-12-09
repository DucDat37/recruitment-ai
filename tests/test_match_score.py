import pytest

from app.match.score import (
    JobSkill,
    MatchWeights,
    build_explanation,
    cosine,
    score_pair,
    semantic_score,
    skill_score,
)

JAVA = JobSkill(skill_id=1, name="Java", is_required=True, weight=1.0)
MYSQL = JobSkill(skill_id=20, name="MySQL", is_required=False, weight=1.0)


# ---------------------------------------------------------------- cosine and semantic score


def test_cosine_of_equal_orthogonal_and_zero_vectors():
    assert cosine([0.6, 0.8], [0.6, 0.8]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_rejects_vectors_of_other_sizes():
    with pytest.raises(ValueError):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


def test_semantic_score_is_clamped_linear_between_low_and_high():
    assert semantic_score(0.70, 0.75, 0.92) == 0.0
    assert semantic_score(0.835, 0.75, 0.92) == pytest.approx(0.5)
    assert semantic_score(0.99, 0.75, 0.92) == 1.0


# ---------------------------------------------------------------- skill score


def test_skill_score_is_the_share_of_weight_the_resume_has():
    assert skill_score([JAVA, MYSQL], {1}, 0.5) == pytest.approx(1 / 1.5)
    assert skill_score([JAVA, MYSQL], {1, 20}, 0.5) == pytest.approx(1.0)
    assert skill_score([JAVA, MYSQL], set(), 0.5) == 0.0


def test_required_skills_weigh_more_than_optional_ones_by_the_factor():
    optional_java = JobSkill(skill_id=1, name="Java", is_required=False, weight=1.0)
    assert skill_score([JAVA, optional_java], {1}, 0.5) == pytest.approx(1.0)
    assert skill_score([JAVA, MYSQL], {20}, 0.5) == pytest.approx(0.5 / 1.5)
    assert skill_score([JAVA, MYSQL], {20}, 1.0) == pytest.approx(0.5)


def test_skill_weights_are_multiplied_by_the_skill_weight():
    heavy = JobSkill(skill_id=1, name="Java", is_required=True, weight=3.0)
    assert skill_score([heavy, MYSQL], {1}, 0.5) == pytest.approx(3.0 / 3.5)


def test_job_without_weight_has_skill_score_zero():
    assert skill_score([], {1}, 0.5) == 0.0
    zero = JobSkill(skill_id=1, name="Java", is_required=True, weight=0.0)
    assert skill_score([zero], {1}, 0.5) == 0.0


# ---------------------------------------------------------------- settings


def test_default_weights_are_the_values_chosen_by_experiment_m70():
    weights = MatchWeights()
    assert (weights.alpha, weights.low, weights.high, weights.optional_skill_factor) == (0.8, 0.75, 0.92, 0.5)


@pytest.mark.parametrize(
    "kwargs",
    [{"alpha": 1.5}, {"alpha": -0.1}, {"low": 0.9, "high": 0.9}, {"optional_skill_factor": -1.0}],
)
def test_invalid_weights_are_refused(kwargs):
    with pytest.raises(ValueError):
        MatchWeights(**kwargs)


def test_metrics_record_the_settings_and_the_embedding_model():
    assert MatchWeights().as_metrics(11) == {
        "alpha": 0.8,
        "low": 0.75,
        "high": 0.92,
        "optionalSkillFactor": 0.5,
        "embeddingModelVersionId": 11,
    }


# ---------------------------------------------------------------- pair score


def pair(cos, resume_skills, weights=MatchWeights(), skills=(JAVA, MYSQL)):
    return score_pair(
        resume_id=7,
        job_id=40,
        cos=cos,
        skills=list(skills),
        resume_skill_ids=set(resume_skills),
        resume_experience_months=14,
        job_min_experience_months=0,
        weights=weights,
        resume_source_hash="r" * 64,
        job_source_hash="j" * 64,
    )


def test_pair_score_combines_skill_and_semantic_scores():
    result = pair(cos=0.92, resume_skills={1})
    assert result.skill_score == pytest.approx(round(1 / 1.5, 5))
    assert result.semantic_score == pytest.approx(1.0)
    assert result.score == pytest.approx(round(0.8 * (1 / 1.5) + 0.2 * 1.0, 5))
    assert (result.resume_id, result.job_id) == (7, 40)
    assert (result.resume_source_hash, result.job_source_hash) == ("r" * 64, "j" * 64)


def test_scores_are_rounded_to_five_digits():
    result = pair(cos=0.8123456, resume_skills={1})
    for value in (result.score, result.semantic_score, result.skill_score):
        assert round(value, 5) == value


def test_a_resume_with_every_skill_outranks_one_with_none_at_the_same_cosine():
    full = pair(cos=0.85, resume_skills={1, 20})
    none = pair(cos=0.85, resume_skills=set())
    assert full.score > none.score


def test_explanation_lists_matched_and_missing_skills_with_names():
    result = pair(cos=0.841234, resume_skills={1})
    assert result.explanation == {
        "cosine": 0.8412,
        "matchedSkills": [{"skillId": 1, "name": "Java", "isRequired": True}],
        "missingSkills": [{"skillId": 20, "name": "MySQL", "isRequired": False}],
        "resumeExperienceMonths": 14,
        "jobMinExperienceMonths": 0,
    }


def test_explanation_keeps_unknown_experience_as_null():
    explanation = build_explanation(0.5, [JAVA], {1}, None, None)
    assert explanation["resumeExperienceMonths"] is None
    assert explanation["jobMinExperienceMonths"] is None
