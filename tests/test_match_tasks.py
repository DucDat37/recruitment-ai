import json

import pytest
from qdrant_client import QdrantClient

from app.embed.vector_store import VectorStore, job_point_id, resume_point_id
from app.errors import PermanentError
from app.match import candidates
from app.match.score import JobSkill, MatchWeights
from app.queue import Job
from app.tasks.match_job import SKIPPED_JOB_NOT_PUBLISHED, MatchJobTask
from app.tasks.match_resume import SKIPPED_RESUME_NOT_ACTIVE, MatchResumeTask
from tests.fake_db import FakeConnection

EMBEDDING = 9
MATCHING = 12
WEIGHTS = MatchWeights()
JAVA = JobSkill(skill_id=1, name="Java", is_required=True, weight=1.0)


def store():
    return VectorStore(client=QdrantClient(":memory:"))


def put_resume(vectors, resume_id, vector):
    vectors.upsert_resume(resume_id, EMBEDDING, 3, vector, {})


def put_job(vectors, job_id, vector):
    vectors.upsert_job(job_id, EMBEDDING, 3, vector, {})


def resume_job(resume_id=7):
    return Job(id="queue-r", task_type="MATCH_RESUME", resume_id=resume_id, attempts=1, max_attempts=3)


def job_job(job_id=40):
    return Job(id="queue-j", task_type="MATCH_JOB", resume_id=None, attempts=1, max_attempts=3, job_id=job_id)


def skill_row(job_id, skill_id, name, required=1, weight="1.00"):
    return {"job_id": job_id, "skill_id": skill_id, "name": name, "is_required": required, "weight": weight}


def resume_subject(resume_id=7, **overrides):
    row = {
        "id": resume_id,
        "deleted_at": None,
        "parse_status": "DONE",
        "candidate_status": "ACTIVE",
        "vector_ref": resume_point_id(resume_id, EMBEDDING),
        "source_hash": f"hr{resume_id}",
        "extracted_data": json.dumps({"totalExperienceMonths": 14}),
    }
    row.update(overrides)
    return row


def job_entry(job_id):
    return {
        "id": job_id,
        "min_experience_months": 12,
        "vector_ref": job_point_id(job_id, EMBEDDING),
        "source_hash": f"hj{job_id}",
    }


def job_subject(job_id=40, shown=1):
    return {
        "id": job_id,
        "min_experience_months": 12,
        "vector_ref": job_point_id(job_id, EMBEDDING),
        "source_hash": f"hj{job_id}",
        "shown": shown,
    }


def resume_entry(resume_id):
    return {
        "id": resume_id,
        "vector_ref": resume_point_id(resume_id, EMBEDDING),
        "source_hash": f"hr{resume_id}",
        "extracted_data": json.dumps({"totalExperienceMonths": 14}),
    }


def resume_connection(resume=None, jobs=(), job_skills=(), resume_skills=(), stored=()):
    conn = FakeConnection()
    conn.on("WHERE r.id = %s", [resume] if resume else [])
    conn.on("JOIN companies c ON c.id = j.company_id AND c.status", list(jobs))
    conn.on("FROM job_skills js", list(job_skills))
    conn.on("FROM resume_skills WHERE resume_id IN", list(resume_skills))
    conn.on("SELECT job_id, resume_source_hash", list(stored))
    return conn


def job_connection(job=None, resumes=(), job_skills=(), resume_skills=(), stored=()):
    conn = FakeConnection()
    conn.on("WHERE j.id = %s", [job] if job else [])
    conn.on("JOIN users u ON u.id = r.candidate_id AND u.status = 'ACTIVE'", list(resumes))
    conn.on("FROM job_skills js", list(job_skills))
    conn.on("FROM resume_skills WHERE resume_id IN", list(resume_skills))
    conn.on("SELECT resume_id, resume_source_hash", list(stored))
    return conn


# ---------------------------------------------------------------- MATCH_RESUME


def test_match_resume_stores_a_pair_for_each_shown_job():
    vectors = store()
    put_resume(vectors, 7, [1.0, 0.0, 0.0])
    put_job(vectors, 40, [1.0, 0.0, 0.0])
    put_job(vectors, 41, [0.0, 1.0, 0.0])
    conn = resume_connection(
        resume=resume_subject(),
        jobs=[job_entry(40), job_entry(41)],
        job_skills=[skill_row(40, 1, "Java"), skill_row(41, 20, "MySQL")],
        resume_skills=[{"resume_id": 7, "skill_id": 1}],
    )
    summary = MatchResumeTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, resume_job())

    assert summary == "DONE, 2 pairs computed, 0 unchanged, 0 missing vectors"
    rows = {params[1]: params for _, params in conn.sql("INSERT INTO match_results")}
    assert set(rows) == {40, 41}
    assert rows[40][:3] == (7, 40, MATCHING)
    assert rows[40][3] == pytest.approx(1.0)  # score
    assert rows[40][5] == pytest.approx(1.0)  # skill score
    assert rows[41][3] == pytest.approx(0.0)
    assert rows[40][7] == "hr7"
    assert rows[40][8] == candidates.job_source_hash("hj40", [JAVA])
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"


def test_match_resume_does_not_compute_pairs_whose_hashes_are_unchanged():
    stored = [
        {"job_id": 40, "resume_source_hash": "hr7", "job_source_hash": candidates.job_source_hash("hj40", [JAVA])},
        {"job_id": 41, "resume_source_hash": "hr7", "job_source_hash": candidates.job_source_hash("hj41", [])},
    ]
    conn = resume_connection(
        resume=resume_subject(),
        jobs=[job_entry(40), job_entry(41)],
        job_skills=[skill_row(40, 1, "Java")],
        stored=stored,
    )
    summary = MatchResumeTask(store(), WEIGHTS, EMBEDDING, MATCHING).run(conn, resume_job())
    assert summary == "DONE, 0 pairs computed, 2 unchanged, 0 missing vectors"
    assert not conn.sql("INSERT INTO match_results")


def test_match_resume_recomputes_a_pair_whose_job_changed():
    vectors = store()
    put_resume(vectors, 7, [1.0, 0.0, 0.0])
    put_job(vectors, 40, [1.0, 0.0, 0.0])
    stored = [{"job_id": 40, "resume_source_hash": "hr7", "job_source_hash": "an old hash"}]
    conn = resume_connection(
        resume=resume_subject(),
        jobs=[job_entry(40)],
        job_skills=[skill_row(40, 1, "Java")],
        resume_skills=[{"resume_id": 7, "skill_id": 1}],
        stored=stored,
    )
    summary = MatchResumeTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, resume_job())
    assert summary == "DONE, 1 pairs computed, 0 unchanged, 0 missing vectors"
    assert len(conn.sql("INSERT INTO match_results")) == 1


def test_match_resume_skips_a_resume_that_is_not_active():
    conn = resume_connection(resume=resume_subject(deleted_at="2026-12-01 10:00:00"), jobs=[job_entry(40)])
    summary = MatchResumeTask(store(), WEIGHTS, EMBEDDING, MATCHING).run(conn, resume_job())
    assert summary == "skipped, resume not active"
    assert not conn.sql("INSERT INTO match_results")
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][1] == SKIPPED_RESUME_NOT_ACTIVE


def test_match_resume_of_an_unknown_resume_fails_permanently():
    with pytest.raises(PermanentError) as error:
        MatchResumeTask(store(), WEIGHTS, EMBEDDING, MATCHING).run(resume_connection(), resume_job(99))
    assert error.value.code == "RESUME_NOT_FOUND"


def test_match_resume_leaves_out_a_job_without_a_vector_and_counts_it():
    vectors = store()
    put_resume(vectors, 7, [1.0, 0.0, 0.0])
    put_job(vectors, 40, [1.0, 0.0, 0.0])
    conn = resume_connection(
        resume=resume_subject(),
        jobs=[job_entry(40), job_entry(41)],
        job_skills=[skill_row(40, 1, "Java")],
        resume_skills=[{"resume_id": 7, "skill_id": 1}],
    )
    summary = MatchResumeTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, resume_job())
    assert summary == "DONE, 1 pairs computed, 0 unchanged, 1 missing vectors"
    assert [params[1] for _, params in conn.sql("INSERT INTO match_results")] == [40]


def test_match_resume_without_its_own_vector_fails_permanently():
    vectors = store()
    put_job(vectors, 40, [1.0, 0.0, 0.0])
    conn = resume_connection(resume=resume_subject(), jobs=[job_entry(40)], job_skills=[skill_row(40, 1, "Java")])
    with pytest.raises(PermanentError) as error:
        MatchResumeTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, resume_job())
    assert error.value.code == "VECTOR_NOT_FOUND"
    assert not conn.sql("INSERT INTO match_results")


# ---------------------------------------------------------------- MATCH_JOB


def test_match_job_stores_a_pair_for_each_valid_resume():
    vectors = store()
    put_job(vectors, 40, [1.0, 0.0, 0.0])
    put_resume(vectors, 13, [1.0, 0.0, 0.0])
    put_resume(vectors, 14, [0.0, 1.0, 0.0])
    conn = job_connection(
        job=job_subject(),
        resumes=[resume_entry(13), resume_entry(14)],
        job_skills=[skill_row(40, 1, "Java")],
        resume_skills=[{"resume_id": 13, "skill_id": 1}],
    )
    summary = MatchJobTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, job_job())

    assert summary == "DONE, 2 pairs computed, 0 unchanged, 0 missing vectors"
    rows = {params[0]: params for _, params in conn.sql("INSERT INTO match_results")}
    assert set(rows) == {13, 14}
    assert rows[13][1:3] == (40, MATCHING)
    assert rows[13][3] == pytest.approx(1.0)
    assert rows[14][3] == pytest.approx(0.0)
    assert rows[13][7] == "hr13"
    assert rows[13][8] == candidates.job_source_hash("hj40", [JAVA])
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"


def test_match_job_does_not_compute_unchanged_pairs():
    job_hash = candidates.job_source_hash("hj40", [JAVA])
    stored = [
        {"resume_id": 13, "resume_source_hash": "hr13", "job_source_hash": job_hash},
        {"resume_id": 14, "resume_source_hash": "hr14", "job_source_hash": job_hash},
    ]
    conn = job_connection(
        job=job_subject(),
        resumes=[resume_entry(13), resume_entry(14)],
        job_skills=[skill_row(40, 1, "Java")],
        stored=stored,
    )
    summary = MatchJobTask(store(), WEIGHTS, EMBEDDING, MATCHING).run(conn, job_job())
    assert summary == "DONE, 0 pairs computed, 2 unchanged, 0 missing vectors"
    assert not conn.sql("INSERT INTO match_results")


def test_match_job_skips_a_job_that_is_not_shown():
    conn = job_connection(job=job_subject(shown=0), resumes=[resume_entry(13)])
    summary = MatchJobTask(store(), WEIGHTS, EMBEDDING, MATCHING).run(conn, job_job())
    assert summary == "skipped, job not published"
    assert not conn.sql("INSERT INTO match_results")
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][1] == SKIPPED_JOB_NOT_PUBLISHED


def test_match_job_of_an_unknown_job_fails_permanently():
    with pytest.raises(PermanentError) as error:
        MatchJobTask(store(), WEIGHTS, EMBEDDING, MATCHING).run(job_connection(), job_job(99))
    assert error.value.code == "JOB_NOT_FOUND"


def test_match_job_leaves_out_a_resume_without_a_vector_and_counts_it():
    vectors = store()
    put_job(vectors, 40, [1.0, 0.0, 0.0])
    put_resume(vectors, 13, [1.0, 0.0, 0.0])
    conn = job_connection(job=job_subject(), resumes=[resume_entry(13), resume_entry(14)], job_skills=[skill_row(40, 1, "Java")])
    summary = MatchJobTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, job_job())
    assert summary == "DONE, 1 pairs computed, 0 unchanged, 1 missing vectors"
    assert [params[0] for _, params in conn.sql("INSERT INTO match_results")] == [13]


def test_match_job_without_its_own_vector_fails_permanently():
    vectors = store()
    put_resume(vectors, 13, [1.0, 0.0, 0.0])
    conn = job_connection(job=job_subject(), resumes=[resume_entry(13)], job_skills=[skill_row(40, 1, "Java")])
    with pytest.raises(PermanentError) as error:
        MatchJobTask(vectors, WEIGHTS, EMBEDDING, MATCHING).run(conn, job_job())
    assert error.value.code == "VECTOR_NOT_FOUND"
