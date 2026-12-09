import uuid

import pytest
from qdrant_client import QdrantClient

from app.embed.vector_store import JOBS, VectorStore, collection_name, job_point_id, resume_point_id
from app.errors import PermanentError
from app.queue import Job
from app.tasks.embed_job import SKIPPED_NOT_PUBLISHED, EmbedJobTask, build_job_input
from app.tasks.embed_resume import source_hash
from tests.fake_db import FakeConnection
from tests.test_embed_resume import FakeEmbedder

MODEL_VERSION_ID = 9
TEXT = "query: Title: Java Backend\nSkills: Java, MySQL\nSpring Boot 1 year\nBuild REST APIs"


def queue_entry(job_id=40):
    return Job(id="queue-1", task_type="EMBED_JOB", resume_id=None, attempts=1, max_attempts=3, job_id=job_id)


def connection(published=1, exists=True, skills=("Java", "MySQL"), stored_hash=None):
    row = {
        "company_id": 9,
        "title": " Java Backend ",
        "requirements": "Spring Boot 1 year",
        "description": "Build REST APIs\n",
        "published": published,
    }
    conn = FakeConnection().on("FROM jobs WHERE id", [row] if exists else [])
    conn.on("FROM job_skills", [{"name": name} for name in skills])
    conn.on("SELECT source_hash FROM job_embeddings", [{"source_hash": stored_hash}] if stored_hash else [])
    return conn


def store():
    return VectorStore(client=QdrantClient(":memory:"))


# ---------------------------------------------------------------- input text and ids


def test_input_text_follows_the_contract():
    assert build_job_input(" Java Backend ", ["Java", "MySQL"], "Spring Boot 1 year", "Build REST APIs\n") == TEXT


def test_blank_parts_are_left_out_with_their_line():
    assert build_job_input("Tester", [], None, "  ") == "query: Title: Tester"
    assert build_job_input("Tester", ["Jira"], "", "Viết test case") == "query: Title: Tester\nSkills: Jira\nViết test case"


def test_job_point_id_and_collection_follow_the_contract():
    point = job_point_id(40, MODEL_VERSION_ID)
    assert point == str(uuid.uuid5(uuid.NAMESPACE_URL, f"job:40:{MODEL_VERSION_ID}"))
    assert uuid.UUID(point).version == 5
    assert point != resume_point_id(40, MODEL_VERSION_ID)
    assert collection_name(MODEL_VERSION_ID, JOBS) == "jobs_mv9"
    assert collection_name(MODEL_VERSION_ID) == "resumes_mv9"


# ---------------------------------------------------------------- run


def test_run_stores_the_vector_and_the_row():
    conn = connection()
    embedder = FakeEmbedder()
    vectors = store()
    summary = EmbedJobTask(embedder, vectors, MODEL_VERSION_ID).run(conn, queue_entry())

    assert embedder.texts == [TEXT]
    point_id = job_point_id(40, MODEL_VERSION_ID)
    assert summary == f"DONE, 2 skills, 3 dimensions, point {point_id}"

    [point] = vectors._client.retrieve("jobs_mv9", [point_id], with_vectors=True)
    assert point.payload == {
        "job_id": 40,
        "company_id": 9,
        "model_version_id": MODEL_VERSION_ID,
        "source_hash": source_hash(TEXT),
    }
    assert point.vector == pytest.approx([0.6, 0.8, 0.0])
    assert not vectors._client.collection_exists("resumes_mv9")

    [(sql, params)] = conn.sql("INSERT INTO job_embeddings")
    assert "ON DUPLICATE KEY UPDATE" in sql
    assert params == (40, MODEL_VERSION_ID, point_id, source_hash(TEXT))
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"
    assert "ORDER BY js.skill_id" in conn.sql("FROM job_skills")[0][0]
    assert "expires_at > NOW(6)" in conn.sql("FROM jobs WHERE id")[0][0]


def test_unchanged_input_is_not_recomputed():
    conn = connection(stored_hash=source_hash(TEXT))
    embedder = FakeEmbedder()
    summary = EmbedJobTask(embedder, store(), MODEL_VERSION_ID).run(conn, queue_entry())
    assert summary == "unchanged, not recomputed"
    assert embedder.texts == []
    assert not conn.sql("INSERT INTO job_embeddings")
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"


def test_edited_job_is_recomputed_on_the_same_point():
    vectors = store()
    first = connection()
    EmbedJobTask(FakeEmbedder(), vectors, MODEL_VERSION_ID).run(first, queue_entry())
    second = connection(skills=("Java",), stored_hash=source_hash(TEXT))
    EmbedJobTask(FakeEmbedder(), vectors, MODEL_VERSION_ID).run(second, queue_entry())

    [(_, params)] = second.sql("INSERT INTO job_embeddings")
    assert params[3] != source_hash(TEXT)
    assert vectors._client.count("jobs_mv9").count == 1


def test_job_no_longer_published_is_skipped():
    conn = connection(published=0)
    embedder = FakeEmbedder()
    summary = EmbedJobTask(embedder, store(), MODEL_VERSION_ID).run(conn, queue_entry())
    assert summary == "skipped, job not published"
    assert embedder.texts == []
    assert not conn.sql("FROM job_skills")
    update = conn.sql("UPDATE ai_processing_jobs")[0][1]
    assert update[0] == "SUCCEEDED" and update[1] == SKIPPED_NOT_PUBLISHED


def test_missing_job_fails_permanently():
    with pytest.raises(PermanentError) as error:
        EmbedJobTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(connection(exists=False), queue_entry())
    assert error.value.code == "JOB_NOT_FOUND"


def test_queue_entry_without_job_id_fails_permanently():
    with pytest.raises(PermanentError) as error:
        EmbedJobTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(connection(), queue_entry(job_id=None))
    assert error.value.code == "JOB_NOT_FOUND"


# ---------------------------------------------------------------- matching is queued after embedding


def test_embedding_queues_the_matching_task_for_the_job_posting():
    conn = connection()
    EmbedJobTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, queue_entry())
    [(_, params)] = conn.sql("INSERT INTO ai_processing_jobs")
    assert params[1:] == (40, "MATCH_JOB", "QUEUED")


def test_unchanged_job_still_queues_the_matching_task():
    conn = connection(stored_hash=source_hash(TEXT))
    EmbedJobTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, queue_entry())
    [(_, params)] = conn.sql("INSERT INTO ai_processing_jobs")
    assert params[1:] == (40, "MATCH_JOB", "QUEUED")


def test_a_job_that_is_not_published_does_not_queue_matching():
    conn = connection(published=0)
    EmbedJobTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, queue_entry())
    assert not conn.sql("INSERT INTO ai_processing_jobs")
