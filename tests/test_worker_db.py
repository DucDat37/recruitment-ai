"""Runs the queue and the PARSE_RESUME writes against the real recruitment_db (``pytest -m db``).

Each test creates its own user, resume and model_versions row and deletes them afterwards. Cloudinary and
Ollama are replaced by fakes. The tests are skipped when other jobs are queued, so a real job is never taken.
"""

import uuid

import pymysql
import pytest

from app import model_registry, queue
from app.db import connect, transaction
from app.embed.vector_store import VectorStore
from app.tasks.embed_resume import EmbedResumeTask
from app.tasks.parse_resume import ParseResumeTask
from tests.test_embed_resume import FakeEmbedder
from tests.test_parse_resume import FakeExtractor, FakeStorage, llm_outcome, resume_docx

pytestmark = pytest.mark.db


@pytest.fixture
def conn():
    try:
        connection = connect()
    except pymysql.MySQLError as ex:
        pytest.skip(f"MySQL is not reachable: {ex}")
    with transaction(connection) as cur:
        cur.execute(
            "SELECT COUNT(*) AS n FROM ai_processing_jobs WHERE status IN ('QUEUED', 'RUNNING') "
            "AND task_type IN ('PARSE_RESUME', 'EMBED_RESUME')"
        )
        busy = cur.fetchone()["n"]
    if busy:
        connection.close()
        pytest.skip(f"{busy} AI job(s) are queued or running; the test would take them")
    yield connection
    connection.close()


@pytest.fixture
def resume_id(conn):
    tag = uuid.uuid4().hex[:12]
    with transaction(conn) as cur:
        cur.execute(
            "INSERT INTO users (email, password_hash, role) VALUES (%s, 'x', 'CANDIDATE')",
            (f"pytest-{tag}@example.invalid",),
        )
        user_id = cur.lastrowid
        cur.execute(
            "INSERT INTO resumes (candidate_id, original_filename, storage_key, content_type, size_bytes, sha256) "
            "VALUES (%s, 'cv.docx', %s, 'application/octet-stream', 100, %s)",
            (user_id, f"pytest/{tag}/cv.docx", "0" * 64),
        )
        new_resume_id = cur.lastrowid
    yield new_resume_id
    with transaction(conn) as cur:
        cur.execute("DELETE FROM resumes WHERE id = %s", (new_resume_id,))  # cascades jobs, extractions, skills
        cur.execute("DELETE FROM users WHERE id = %s", (user_id,))


TEST_MODEL_NAME = "pytest-model"


def delete_test_models(conn):
    """Removes the test model rows and what refers to them, including rows left by an interrupted run."""
    with transaction(conn) as cur:
        for table in ("resume_extractions", "resume_embeddings"):
            cur.execute(
                f"DELETE FROM {table} WHERE model_version_id IN "
                "(SELECT id FROM model_versions WHERE model_name = %s)",
                (TEST_MODEL_NAME,),
            )
        cur.execute("DELETE FROM model_versions WHERE model_name = %s", (TEST_MODEL_NAME,))


@pytest.fixture
def model_version_id(conn):
    version = f"pytest-{uuid.uuid4().hex[:12]}"
    yield model_registry.ensure_row(
        conn, model_registry.TASK_EXTRACTION, TEST_MODEL_NAME, version, activate_now=False
    ).id
    delete_test_models(conn)


@pytest.fixture
def embedding_version_id(conn):
    version = f"pytest-{uuid.uuid4().hex[:12]}"
    yield model_registry.ensure_row(
        conn, model_registry.TASK_EMBEDDING, TEST_MODEL_NAME, version, 3, activate_now=False
    ).id
    delete_test_models(conn)


def enqueue(conn, resume_id):
    with transaction(conn) as cur:
        return queue.enqueue(cur, queue.PARSE_RESUME, resume_id)


def row(conn, sql, params):
    with transaction(conn) as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def test_model_registry_returns_the_same_row(conn, model_version_id):
    with transaction(conn) as cur:
        cur.execute("SELECT version, status FROM model_versions WHERE id = %s", (model_version_id,))
        version = cur.fetchone()
    assert version["status"] == "DRAFT"  # the fixture inserts DRAFT rows
    again = model_registry.ensure_row(
        conn, model_registry.TASK_EXTRACTION, TEST_MODEL_NAME, version["version"], activate_now=False
    ).id
    assert again == model_version_id


def test_parse_resume_end_to_end(conn, resume_id, model_version_id):
    job_id = enqueue(conn, resume_id)
    job = queue.claim(conn, (queue.PARSE_RESUME,))
    assert job.id == job_id and job.attempts == 1
    assert row(conn, "SELECT parse_status FROM resumes WHERE id = %s", (resume_id,))["parse_status"] == "PROCESSING"

    task = ParseResumeTask(FakeStorage(resume_docx()), FakeExtractor(llm_outcome()), model_version_id, 15000)
    task.run(conn, job)

    done = row(conn, "SELECT status, completed_at, error_message FROM ai_processing_jobs WHERE id = %s", (job_id,))
    assert done["status"] == "SUCCEEDED" and done["completed_at"] is not None and done["error_message"] is None
    assert row(conn, "SELECT parse_status FROM resumes WHERE id = %s", (resume_id,))["parse_status"] == "DONE"
    extraction = row(
        conn,
        "SELECT JSON_EXTRACT(extracted_data, '$.schemaVersion') AS v, confidence FROM resume_extractions "
        "WHERE resume_id = %s AND model_version_id = %s",
        (resume_id, model_version_id),
    )
    assert int(extraction["v"]) == 1 and float(extraction["confidence"]) == 0.9
    embed = row(
        conn, "SELECT status FROM ai_processing_jobs WHERE resume_id = %s AND task_type = 'EMBED_RESUME'", (resume_id,)
    )
    assert embed["status"] == "QUEUED"

    # Parsing again replaces the extraction and the skills instead of adding rows.
    with transaction(conn) as cur:
        cur.execute("DELETE FROM ai_processing_jobs WHERE resume_id = %s AND task_type = 'EMBED_RESUME'", (resume_id,))
    enqueue(conn, resume_id)
    task.run(conn, queue.claim(conn, (queue.PARSE_RESUME,)))
    counts = row(
        conn,
        "SELECT (SELECT COUNT(*) FROM resume_extractions WHERE resume_id = %s) AS extractions, "
        "(SELECT COUNT(*) FROM resume_skills WHERE resume_id = %s) AS skills, "
        "(SELECT JSON_LENGTH(extracted_data, '$.skills') FROM resume_extractions WHERE resume_id = %s) AS in_json",
        (resume_id, resume_id, resume_id),
    )
    assert counts["extractions"] == 1
    assert counts["skills"] == counts["in_json"]
    with transaction(conn) as cur:
        cur.execute("DELETE FROM ai_processing_jobs WHERE resume_id = %s AND task_type = 'EMBED_RESUME'", (resume_id,))


def test_retries_then_fails(conn, resume_id):
    job_id = enqueue(conn, resume_id)
    for attempt in (1, 2, 3):
        job = queue.claim(conn, (queue.PARSE_RESUME,))
        assert job.id == job_id and job.attempts == attempt
        status = queue.fail(conn, job, "LLM_UNAVAILABLE: test", permanent=False)
        assert status == ("FAILED" if attempt == 3 else "QUEUED")
    assert queue.claim(conn, (queue.PARSE_RESUME,)) is None
    assert row(conn, "SELECT parse_status FROM resumes WHERE id = %s", (resume_id,))["parse_status"] == "FAILED"


def test_skip_locked_gives_a_job_to_one_worker_only(conn, resume_id):
    enqueue(conn, resume_id)
    other = connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id FROM ai_processing_jobs WHERE status = 'QUEUED' AND resume_id = %s FOR UPDATE", (resume_id,))
        assert queue.claim(other, (queue.PARSE_RESUME,)) is None  # the row is locked by the first connection
        conn.rollback()
        assert queue.claim(other, (queue.PARSE_RESUME,)) is not None
    finally:
        other.close()


def test_stale_running_job_is_requeued(conn, resume_id):
    job_id = enqueue(conn, resume_id)
    queue.claim(conn, (queue.PARSE_RESUME,))
    with transaction(conn) as cur:
        cur.execute("UPDATE ai_processing_jobs SET started_at = NOW(6) - INTERVAL 20 MINUTE WHERE id = %s", (job_id,))
    assert queue.requeue_stale(conn, 15, (queue.PARSE_RESUME,)) == [job_id]
    assert row(conn, "SELECT status FROM ai_processing_jobs WHERE id = %s", (job_id,))["status"] == "QUEUED"


def test_embed_resume_end_to_end(conn, resume_id, model_version_id, embedding_version_id):
    from qdrant_client import QdrantClient

    enqueue(conn, resume_id)
    parse = ParseResumeTask(FakeStorage(resume_docx()), FakeExtractor(llm_outcome()), model_version_id, 15000)
    parse.run(conn, queue.claim(conn, (queue.PARSE_RESUME,)))

    embed = EmbedResumeTask(FakeEmbedder(), VectorStore(client=QdrantClient(":memory:")), embedding_version_id)
    job = queue.claim(conn, (queue.EMBED_RESUME,))
    assert job is not None and job.resume_id == resume_id
    assert embed.run(conn, job).startswith("DONE")
    stored = row(
        conn,
        "SELECT vector_ref, source_hash FROM resume_embeddings WHERE resume_id = %s AND model_version_id = %s",
        (resume_id, embedding_version_id),
    )
    assert len(stored["vector_ref"]) == 36 and len(stored["source_hash"]) == 64
    assert row(conn, "SELECT status FROM ai_processing_jobs WHERE id = %s", (job.id,))["status"] == "SUCCEEDED"

    with transaction(conn) as cur:
        queue.enqueue(cur, queue.EMBED_RESUME, resume_id)
    assert embed.run(conn, queue.claim(conn, (queue.EMBED_RESUME,))) == "unchanged, not recomputed"
