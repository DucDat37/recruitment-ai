import hashlib

import pytest

from app.match import candidates
from app.match.candidates import MatchJob, MatchResume
from app.match.score import JobSkill
from tests.fake_db import FakeConnection

MODEL_VERSION_ID = 9


def resume_row(**overrides):
    row = {
        "id": 7,
        "deleted_at": None,
        "parse_status": "DONE",
        "candidate_status": "ACTIVE",
        "vector_ref": "point-7",
        "source_hash": "h7",
        "extracted_data": '{"totalExperienceMonths": 14, "skills": []}',
    }
    row.update(overrides)
    return row


def job_row(**overrides):
    row = {
        "id": 40,
        "min_experience_months": 12,
        "vector_ref": "point-40",
        "source_hash": "h40",
        "shown": 1,
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------- job hash (UC-33)


def test_job_hash_follows_the_contract_text():
    skills = [
        JobSkill(skill_id=2, name="MySQL", is_required=False, weight=0.5),
        JobSkill(skill_id=1, name="Java", is_required=True, weight=1.0),
    ]
    text = "abc\n1:1:1.00\n2:0:0.50"
    assert candidates.job_source_hash("abc", skills) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_job_hash_changes_with_required_or_weight_but_not_with_name():
    base = [JobSkill(skill_id=1, name="Java", is_required=True, weight=1.0)]
    required_changed = [JobSkill(skill_id=1, name="Java", is_required=False, weight=1.0)]
    weight_changed = [JobSkill(skill_id=1, name="Java", is_required=True, weight=2.0)]
    renamed = [JobSkill(skill_id=1, name="Java 8", is_required=True, weight=1.0)]
    digest = candidates.job_source_hash("abc", base)
    assert candidates.job_source_hash("abc", required_changed) != digest
    assert candidates.job_source_hash("abc", weight_changed) != digest
    assert candidates.job_source_hash("abc", renamed) == digest


def test_job_hash_without_skills_ends_with_a_newline():
    expected = hashlib.sha256("abc\n".encode("utf-8")).hexdigest()
    assert candidates.job_source_hash("abc", []) == expected


def test_job_hash_changes_with_the_vector_hash():
    assert candidates.job_source_hash("abc", []) != candidates.job_source_hash("abd", [])


# ---------------------------------------------------------------- experience


@pytest.mark.parametrize(
    "value, expected",
    [
        ('{"totalExperienceMonths": 14}', 14),
        ({"totalExperienceMonths": 0}, 0),
        ('{"totalExperienceMonths": null}', None),
        ('{"other": 3}', None),
        ("not json", None),
        ("null", None),
        (None, None),
        ('{"totalExperienceMonths": true}', None),
        ('{"totalExperienceMonths": "14"}', None),
    ],
)
def test_experience_months_is_read_from_the_extraction(value, expected):
    assert candidates.experience_months(value) == expected


# ---------------------------------------------------------------- resume and job validity


def test_resume_with_done_status_active_candidate_and_vector_is_active():
    conn = FakeConnection().on("WHERE r.id = %s", [resume_row()])
    resume = candidates.load_resume(conn.cursor(), 7, MODEL_VERSION_ID)
    assert resume == MatchResume(id=7, active=True, vector_ref="point-7", source_hash="h7", experience_months=14)
    [(sql, params)] = conn.sql("WHERE r.id = %s")
    assert params == (MODEL_VERSION_ID, 7)
    assert "re.model_version_id = %s" in sql


@pytest.mark.parametrize(
    "overrides",
    [
        {"deleted_at": "2026-12-01 10:00:00"},
        {"parse_status": "PENDING"},
        {"candidate_status": "LOCKED"},
        {"vector_ref": None, "source_hash": None},
    ],
)
def test_resume_that_is_not_valid_is_not_active(overrides):
    conn = FakeConnection().on("WHERE r.id = %s", [resume_row(**overrides)])
    assert candidates.load_resume(conn.cursor(), 7, MODEL_VERSION_ID).active is False


def test_missing_resume_loads_as_none():
    conn = FakeConnection().on("WHERE r.id = %s", [])
    assert candidates.load_resume(conn.cursor(), 7, MODEL_VERSION_ID) is None


def test_job_is_active_when_shown_with_a_vector():
    conn = FakeConnection().on("WHERE j.id = %s", [job_row()])
    job = candidates.load_job(conn.cursor(), 40, MODEL_VERSION_ID)
    assert job == MatchJob(
        id=40, active=True, vector_ref="point-40", source_hash="h40", min_experience_months=12
    )
    [(sql, _)] = conn.sql("WHERE j.id = %s")
    assert "j.expires_at > NOW(6)" in sql and "c.status = 'VERIFIED'" in sql


@pytest.mark.parametrize("overrides", [{"shown": 0}, {"shown": None}, {"vector_ref": None, "source_hash": None}])
def test_job_that_is_not_shown_or_has_no_vector_is_not_active(overrides):
    conn = FakeConnection().on("WHERE j.id = %s", [job_row(**overrides)])
    assert candidates.load_job(conn.cursor(), 40, MODEL_VERSION_ID).active is False


def test_valid_jobs_are_only_the_shown_ones_in_id_order():
    conn = FakeConnection().on("FROM jobs j", [job_row(id=1), job_row(id=2)])
    jobs = candidates.valid_jobs(conn.cursor(), MODEL_VERSION_ID)
    assert [job.id for job in jobs] == [1, 2]
    [(sql, params)] = conn.sql("FROM jobs j")
    assert params == (MODEL_VERSION_ID,)
    assert "j.expires_at > NOW(6)" in sql and "ORDER BY j.id" in sql


def test_valid_resumes_belong_to_active_candidates_and_are_done():
    conn = FakeConnection().on("FROM resumes r", [resume_row(id=13), resume_row(id=14)])
    resumes = candidates.valid_resumes(conn.cursor(), MODEL_VERSION_ID)
    assert [resume.id for resume in resumes] == [13, 14]
    [(sql, _)] = conn.sql("FROM resumes r")
    assert "u.status = 'ACTIVE'" in sql and "r.parse_status = 'DONE'" in sql and "r.deleted_at IS NULL" in sql


# ---------------------------------------------------------------- skills and stored pairs


def test_job_skills_are_grouped_by_job_and_typed():
    rows = [
        {"job_id": 1, "skill_id": 1, "name": "Java", "is_required": 1, "weight": "1.00"},
        {"job_id": 1, "skill_id": 20, "name": "MySQL", "is_required": 0, "weight": "0.50"},
    ]
    conn = FakeConnection().on("FROM job_skills js", rows)
    result = candidates.job_skills(conn.cursor(), [1, 2])
    assert result == {
        1: [
            JobSkill(skill_id=1, name="Java", is_required=True, weight=1.0),
            JobSkill(skill_id=20, name="MySQL", is_required=False, weight=0.5),
        ]
    }


def test_no_query_is_made_for_no_ids():
    conn = FakeConnection()
    assert candidates.job_skills(conn.cursor(), []) == {}
    assert candidates.resume_skill_ids(conn.cursor(), []) == {}
    assert conn.statements == []


def test_resume_skill_ids_are_grouped_by_resume():
    rows = [{"resume_id": 13, "skill_id": 1}, {"resume_id": 13, "skill_id": 20}]
    conn = FakeConnection().on("FROM resume_skills", rows)
    assert candidates.resume_skill_ids(conn.cursor(), [13, 14]) == {13: {1, 20}}


def test_stored_pairs_map_the_other_side_to_its_hashes():
    rows = [{"job_id": 40, "resume_source_hash": "r", "job_source_hash": "j"}]
    conn = FakeConnection().on("FROM match_results", rows)
    assert candidates.stored_pairs_of_resume(conn.cursor(), 7, 12) == {40: ("r", "j")}
    rows = [{"resume_id": 7, "resume_source_hash": "r", "job_source_hash": "j"}]
    conn = FakeConnection().on("FROM match_results", rows)
    assert candidates.stored_pairs_of_job(conn.cursor(), 40, 12) == {7: ("r", "j")}
