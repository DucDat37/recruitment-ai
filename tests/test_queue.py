import pytest

from app import queue
from app.queue import Job
from tests.fake_db import FakeConnection

QUEUED_ROW = {"id": "job-1", "task_type": "PARSE_RESUME", "resume_id": 7, "attempts": 0, "max_attempts": 3}


def job(attempts=1, max_attempts=3, task_type="PARSE_RESUME"):
    return Job(id="job-1", task_type=task_type, resume_id=7, attempts=attempts, max_attempts=max_attempts)


# ---------------------------------------------------------------- claim


def test_claim_returns_none_when_nothing_is_queued():
    conn = FakeConnection().on("FOR UPDATE SKIP LOCKED", [])
    assert queue.claim(conn) is None
    assert not conn.sql("UPDATE ai_processing_jobs") and not conn.sql("UPDATE resumes")
    assert conn.commits == 1


def test_claim_marks_the_job_running_and_the_resume_processing():
    conn = FakeConnection().on("FOR UPDATE SKIP LOCKED", [QUEUED_ROW])
    claimed = queue.claim(conn)
    assert claimed == Job(id="job-1", task_type="PARSE_RESUME", resume_id=7, attempts=1, max_attempts=3)

    select_sql, select_params = conn.statements[0]
    assert "status = %s" in select_sql and "attempts < max_attempts" in select_sql
    assert "ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED" in select_sql
    assert select_params == ("QUEUED", "PARSE_RESUME", "EMBED_RESUME", "EMBED_JOB", "MATCH_RESUME", "MATCH_JOB")
    assert "job_id" in select_sql

    [(running_sql, running_params)] = conn.sql("UPDATE ai_processing_jobs")
    assert "attempts = attempts + 1" in running_sql and "started_at = NOW(6)" in running_sql
    assert running_params == ("RUNNING", "job-1")
    [(resume_sql, resume_params)] = conn.sql("UPDATE resumes")
    assert "parse_status = 'PROCESSING'" in resume_sql and "deleted_at IS NULL" in resume_sql
    assert resume_params == (7,)
    assert conn.commits == 1


def test_claim_only_asks_for_the_given_task_types():
    row = dict(QUEUED_ROW, task_type="EMBED_RESUME")
    conn = FakeConnection().on("FOR UPDATE SKIP LOCKED", [row])
    claimed = queue.claim(conn, ("EMBED_RESUME",))
    assert claimed.task_type == "EMBED_RESUME"
    assert conn.statements[0][1] == ("QUEUED", "EMBED_RESUME")
    assert not conn.sql("UPDATE resumes")


def test_last_attempt():
    assert not job(attempts=2, max_attempts=3).is_last_attempt
    assert job(attempts=3, max_attempts=3).is_last_attempt


# ---------------------------------------------------------------- succeed and fail


def test_succeed_raises_when_the_job_is_no_longer_running():
    conn = FakeConnection().on("UPDATE ai_processing_jobs", rowcount=0)
    with pytest.raises(queue.JobLostError):
        queue.succeed(conn.cursor(), job())
    [(sql, params)] = conn.statements
    assert "completed_at = NOW(6)" in sql and params == ("SUCCEEDED", None, "job-1", "RUNNING")


def test_transient_failure_with_attempts_left_is_queued_again():
    conn = FakeConnection()
    assert queue.fail(conn, job(attempts=1), "LLM_UNAVAILABLE: timeout", permanent=False) == "QUEUED"
    [(sql, params)] = conn.sql("UPDATE ai_processing_jobs")
    assert params == ("QUEUED", "LLM_UNAVAILABLE: timeout", "QUEUED", "job-1", "RUNNING")
    assert not conn.sql("UPDATE resumes")


def test_transient_failure_on_the_last_attempt_fails_the_job_and_the_resume():
    conn = FakeConnection()
    assert queue.fail(conn, job(attempts=3), "STORAGE_UNAVAILABLE", permanent=False) == "FAILED"
    [(resume_sql, resume_params)] = conn.sql("UPDATE resumes")
    assert "parse_status = 'FAILED'" in resume_sql and resume_params == (7,)


def test_permanent_failure_fails_at_once():
    conn = FakeConnection()
    assert queue.fail(conn, job(attempts=1), "NO_TEXT", permanent=True) == "FAILED"
    assert conn.sql("UPDATE resumes")


def test_failed_embed_job_leaves_parse_status_alone():
    conn = FakeConnection()
    assert queue.fail(conn, job(task_type="EMBED_RESUME"), "X", permanent=True) == "FAILED"
    assert not conn.sql("UPDATE resumes")


def test_failure_of_a_job_taken_away_does_not_touch_the_resume():
    conn = FakeConnection().on("UPDATE ai_processing_jobs", rowcount=0)
    queue.fail(conn, job(attempts=3), "X", permanent=True)
    assert not conn.sql("UPDATE resumes")


def test_long_error_messages_are_cut():
    conn = FakeConnection()
    queue.fail(conn, job(), "x" * 5000, permanent=False)
    assert len(conn.sql("UPDATE ai_processing_jobs")[0][1][1]) == queue.MAX_ERROR_CHARS


# ---------------------------------------------------------------- stale jobs and enqueue


def test_stale_jobs_are_requeued_or_failed():
    rows = [
        {"id": "a", "task_type": "PARSE_RESUME", "resume_id": 1, "attempts": 1, "max_attempts": 3},
        {"id": "b", "task_type": "PARSE_RESUME", "resume_id": 2, "attempts": 3, "max_attempts": 3},
    ]
    conn = FakeConnection().on("INTERVAL %s MINUTE", rows)
    assert queue.requeue_stale(conn, 15) == ["a", "b"]
    assert conn.statements[0][1] == ("RUNNING", "PARSE_RESUME", "EMBED_RESUME", "EMBED_JOB", "MATCH_RESUME", "MATCH_JOB", 15)
    updates = conn.sql("UPDATE ai_processing_jobs")
    assert [params[0] for _, params in updates] == ["QUEUED", "FAILED"]
    assert updates[0][1][1] == "STALE: no result within 15 minutes"
    assert [params for _, params in conn.sql("UPDATE resumes")] == [(2,)]


def test_enqueue_inserts_a_queued_job():
    conn = FakeConnection()
    job_id = queue.enqueue(conn.cursor(), "EMBED_RESUME", 7)
    [(sql, params)] = conn.statements
    assert sql.startswith("INSERT INTO ai_processing_jobs")
    assert params == (job_id, 7, "EMBED_RESUME", "QUEUED")
    assert len(job_id) == 36


def test_enqueue_rejects_other_task_types():
    with pytest.raises(ValueError):
        queue.enqueue(FakeConnection().cursor(), "MATCH", 7)


def test_claim_returns_the_job_posting_of_embed_job():
    row = {"id": "job-2", "task_type": "EMBED_JOB", "resume_id": None, "job_id": 40, "attempts": 0, "max_attempts": 3}
    conn = FakeConnection().on("FOR UPDATE SKIP LOCKED", [row])
    claimed = queue.claim(conn, ("EMBED_JOB",))
    assert claimed == Job(id="job-2", task_type="EMBED_JOB", resume_id=None, attempts=1, max_attempts=3, job_id=40)
    assert not conn.sql("UPDATE resumes")


def test_enqueue_embed_job_inserts_the_job_posting():
    conn = FakeConnection()
    queue_id = queue.enqueue(conn.cursor(), "EMBED_JOB", job_id=40)
    [(sql, params)] = conn.statements
    assert sql.startswith("INSERT INTO ai_processing_jobs (id, job_id, task_type, status)")
    assert params == (queue_id, 40, "EMBED_JOB", "QUEUED")


def test_enqueue_needs_the_target_of_the_task_type():
    with pytest.raises(ValueError):
        queue.enqueue(FakeConnection().cursor(), "EMBED_JOB", 7)
    with pytest.raises(ValueError):
        queue.enqueue(FakeConnection().cursor(), "EMBED_RESUME", job_id=40)


def test_enqueue_match_tasks_take_their_own_target():
    conn = FakeConnection()
    resume_queue = queue.enqueue(conn.cursor(), "MATCH_RESUME", 7)
    job_queue = queue.enqueue(conn.cursor(), "MATCH_JOB", job_id=40)
    assert conn.statements[0][1] == (resume_queue, 7, "MATCH_RESUME", "QUEUED")
    assert conn.statements[1][1] == (job_queue, 40, "MATCH_JOB", "QUEUED")
    with pytest.raises(ValueError):
        queue.enqueue(FakeConnection().cursor(), "MATCH_JOB", 7)
    with pytest.raises(ValueError):
        queue.enqueue(FakeConnection().cursor(), "MATCH_RESUME", job_id=40)


def test_enqueue_once_adds_nothing_when_the_same_task_waits():
    conn = FakeConnection().on("SELECT id FROM ai_processing_jobs", [{"id": "queued-1"}])
    assert queue.enqueue_once(conn.cursor(), "MATCH_RESUME", resume_id=7) is None
    assert not conn.sql("INSERT INTO ai_processing_jobs")
    [(sql, params)] = conn.sql("SELECT id FROM ai_processing_jobs")
    assert "resume_id = %s" in sql
    assert params == ("MATCH_RESUME", 7, "QUEUED")


def test_enqueue_once_adds_the_job_when_none_waits():
    conn = FakeConnection()
    queue_id = queue.enqueue_once(conn.cursor(), "MATCH_JOB", job_id=40)
    assert len(queue_id) == 36
    [(sql, params)] = conn.sql("SELECT id FROM ai_processing_jobs")
    assert "job_id = %s" in sql
    assert params == ("MATCH_JOB", 40, "QUEUED")
    [(_, insert_params)] = conn.sql("INSERT INTO ai_processing_jobs")
    assert insert_params == (queue_id, 40, "MATCH_JOB", "QUEUED")


def test_enqueue_once_rejects_unknown_task_types_before_querying():
    conn = FakeConnection()
    with pytest.raises(ValueError):
        queue.enqueue_once(conn.cursor(), "MATCH", 7)
    assert not conn.statements
