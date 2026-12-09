import hashlib
import uuid

import pytest
from qdrant_client import QdrantClient

from app.embed.vector_store import VectorStore, collection_name, resume_point_id
from app.errors import PermanentError, TransientError
from app.queue import Job
from app.tasks.embed_resume import EmbedResumeTask, build_input, source_hash
from app.tasks.parse_resume import SKIPPED_DELETED
from tests.fake_db import FakeConnection

MODEL_VERSION_ID = 9


class FakeEmbedder:
    dimensions = 3

    def __init__(self):
        self.texts = []

    def embed(self, text):
        self.texts.append(text)
        return [0.6, 0.8, 0.0]


def job():
    return Job(id="job-1", task_type="EMBED_RESUME", resume_id=7, attempts=1, max_attempts=3)


def connection(deleted_at=None, extraction=True, skills=("Java", "MySQL"), stored_hash=None):
    conn = FakeConnection().on("FROM resumes WHERE id", [{"candidate_id": 70, "deleted_at": deleted_at}])
    conn.on("FROM resume_extractions", [{"extracted_text": "Backend developer"}] if extraction else [])
    conn.on("FROM resume_skills", [{"name": name} for name in skills])
    conn.on("SELECT source_hash FROM resume_embeddings", [{"source_hash": stored_hash}] if stored_hash else [])
    return conn


def store():
    return VectorStore(client=QdrantClient(":memory:"))


# ---------------------------------------------------------------- input text and ids


def test_input_text_follows_the_contract():
    assert build_input(["Java", "MySQL"], "Backend developer") == "passage: Skills: Java, MySQL\nBackend developer"
    assert build_input([], None) == "passage: Skills: \n"


def test_source_hash_is_lowercase_sha256_hex():
    text = build_input(["Java"], "Tiếng Việt")
    assert source_hash(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert source_hash(text) == source_hash(text).lower() and len(source_hash(text)) == 64


def test_point_id_is_a_stable_uuid5():
    point = resume_point_id(7, 9)
    assert point == str(uuid.uuid5(uuid.NAMESPACE_URL, "resume:7:9"))
    assert uuid.UUID(point).version == 5
    assert collection_name(9) == "resumes_mv9"


# ---------------------------------------------------------------- run


def test_run_stores_the_vector_and_the_row():
    conn = connection()
    embedder = FakeEmbedder()
    vectors = store()
    summary = EmbedResumeTask(embedder, vectors, MODEL_VERSION_ID).run(conn, job())

    text = "passage: Skills: Java, MySQL\nBackend developer"
    assert embedder.texts == [text]
    point_id = resume_point_id(7, MODEL_VERSION_ID)
    assert summary == f"DONE, 2 skills, 3 dimensions, point {point_id}"

    [point] = vectors._client.retrieve(collection_name(MODEL_VERSION_ID), [point_id], with_vectors=True)
    assert point.payload == {
        "resume_id": 7,
        "candidate_id": 70,
        "model_version_id": MODEL_VERSION_ID,
        "source_hash": source_hash(text),
    }
    assert point.vector == pytest.approx([0.6, 0.8, 0.0])

    [(sql, params)] = conn.sql("INSERT INTO resume_embeddings")
    assert "ON DUPLICATE KEY UPDATE" in sql
    assert params == (7, MODEL_VERSION_ID, point_id, source_hash(text))
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"
    assert "ORDER BY rs.skill_id" in conn.sql("FROM resume_skills")[0][0]


def test_unchanged_input_is_not_recomputed():
    text = "passage: Skills: Java, MySQL\nBackend developer"
    conn = connection(stored_hash=source_hash(text))
    embedder = FakeEmbedder()
    summary = EmbedResumeTask(embedder, store(), MODEL_VERSION_ID).run(conn, job())
    assert summary == "unchanged, not recomputed"
    assert embedder.texts == []
    assert not conn.sql("INSERT INTO resume_embeddings")
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"


def test_changed_skills_are_recomputed():
    old = source_hash("passage: Skills: Java\nBackend developer")
    conn = connection(stored_hash=old)
    embedder = FakeEmbedder()
    EmbedResumeTask(embedder, store(), MODEL_VERSION_ID).run(conn, job())
    assert len(embedder.texts) == 1
    assert conn.sql("INSERT INTO resume_embeddings")


def test_deleted_resume_is_skipped():
    conn = connection(deleted_at="2026-12-01 10:00:00")
    embedder = FakeEmbedder()
    assert EmbedResumeTask(embedder, store(), MODEL_VERSION_ID).run(conn, job()) == "skipped, resume deleted"
    assert embedder.texts == []
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][1] == SKIPPED_DELETED


def test_resume_without_extraction_fails_permanently():
    with pytest.raises(PermanentError) as error:
        EmbedResumeTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(connection(extraction=False), job())
    assert error.value.code == "NO_EXTRACTION"


# ---------------------------------------------------------------- vector store errors


class BrokenClient:
    def collection_exists(self, name):
        raise ConnectionError("refused")


def test_unreachable_qdrant_is_transient():
    with pytest.raises(TransientError) as error:
        VectorStore(client=BrokenClient()).upsert_resume(7, 9, 3, [1.0, 0.0, 0.0], {})
    assert error.value.code == "VECTOR_STORE_UNAVAILABLE"


def test_collection_with_other_size_is_permanent():
    vectors = store()
    vectors.upsert_resume(1, 9, 3, [1.0, 0.0, 0.0], {})
    other = VectorStore(client=vectors._client)
    with pytest.raises(PermanentError) as error:
        other.upsert_resume(2, 9, 4, [1.0, 0.0, 0.0, 0.0], {})
    assert error.value.code == "VECTOR_SIZE_MISMATCH"


def test_embedding_again_overwrites_the_point():
    vectors = store()
    first = vectors.upsert_resume(7, 9, 3, [1.0, 0.0, 0.0], {"source_hash": "a"})
    second = vectors.upsert_resume(7, 9, 3, [0.0, 1.0, 0.0], {"source_hash": "b"})
    assert first == second
    assert vectors._client.count(collection_name(9)).count == 1


# ---------------------------------------------------------------- matching is queued after embedding


def test_embedding_queues_the_matching_task_in_the_same_transaction():
    conn = connection()
    EmbedResumeTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, job())
    [(_, params)] = conn.sql("INSERT INTO ai_processing_jobs")
    assert params[1:] == (7, "MATCH_RESUME", "QUEUED")
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"


def test_unchanged_resume_still_queues_the_matching_task():
    text = "passage: Skills: Java, MySQL\nBackend developer"
    conn = connection(stored_hash=source_hash(text))
    EmbedResumeTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, job())
    [(_, params)] = conn.sql("INSERT INTO ai_processing_jobs")
    assert params[1:] == (7, "MATCH_RESUME", "QUEUED")


def test_no_matching_task_is_added_while_one_is_waiting():
    conn = connection().on("SELECT id FROM ai_processing_jobs", [{"id": "waiting"}])
    EmbedResumeTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, job())
    assert not conn.sql("INSERT INTO ai_processing_jobs")


def test_deleted_resume_does_not_queue_matching():
    conn = connection(deleted_at="2026-12-01 10:00:00")
    EmbedResumeTask(FakeEmbedder(), store(), MODEL_VERSION_ID).run(conn, job())
    assert not conn.sql("INSERT INTO ai_processing_jobs")
