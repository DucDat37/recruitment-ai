from app import rollout
from app.model_registry import Registration
from tests.fake_db import FakeConnection


def activation_answer(task_of):
    """Answers the row lookup that activate() makes, by the id it is asked for."""
    return lambda sql, params: ([{"task": task_of[params[0]], "status": "DRAFT"}], 1)


def test_start_queues_an_embedding_job_for_each_resume_and_job_without_a_vector():
    conn = (
        FakeConnection()
        .on("SELECT r.id FROM resumes r", [{"id": 5}, {"id": 6}])
        .on("SELECT j.id FROM jobs j", [{"id": 9}])
    )
    draft = rollout.Rollout(Registration(11, "DRAFT"), Registration(12, "ACTIVE"))
    draft.start(conn)
    queued = [(params[2], params[1]) for _, params in conn.sql("INSERT INTO ai_processing_jobs")]
    assert queued == [("EMBED_RESUME", 5), ("EMBED_RESUME", 6), ("EMBED_JOB", 9)]


def test_start_does_nothing_when_the_embedding_row_is_active():
    conn = FakeConnection()
    rollout.Rollout(Registration(11, "ACTIVE"), Registration(12, "ACTIVE")).start(conn)
    assert conn.statements == []


def test_missing_count_adds_resumes_and_jobs_without_a_vector():
    conn = FakeConnection().on("AS missing", [{"missing": 3}])
    assert rollout.missing_count(conn, 11) == 3
    [(_, params)] = conn.sql("AS missing")
    assert params == (11, 11)


def test_the_embedding_row_waits_for_its_vectors_and_then_the_matching_row_follows():
    state = {"missing": 2}
    conn = (
        FakeConnection()
        .on("AS missing", lambda sql, params: ([{"missing": state["missing"]}], 1))
        .on("SELECT task, status FROM model_versions WHERE id", activation_answer({11: "EMBEDDING", 12: "MATCHING"}))
    )
    draft = rollout.Rollout(Registration(11, "DRAFT"), Registration(12, "DRAFT"), check_every_seconds=0)

    draft.on_idle(conn)
    assert conn.sql("SET status = 'ACTIVE'") == []
    assert draft.pending

    state["missing"] = 0
    draft.on_idle(conn)
    activated = [params for _, params in conn.sql("SET status = 'ACTIVE' WHERE id")]
    assert activated == [(11,), (12,)]
    assert not draft.pending


def test_a_draft_matching_row_is_activated_when_its_embedding_row_is_already_active():
    conn = FakeConnection().on("SELECT task, status FROM model_versions WHERE id", activation_answer({12: "MATCHING"}))
    rollout.Rollout(Registration(11, "ACTIVE"), Registration(12, "DRAFT"), check_every_seconds=0).on_idle(conn)
    assert [params for _, params in conn.sql("SET status = 'ACTIVE' WHERE id")] == [(12,)]


def test_on_idle_does_nothing_when_no_row_is_draft():
    conn = FakeConnection()
    rollout.Rollout(Registration(11, "ACTIVE"), Registration(12, "ACTIVE")).on_idle(conn)
    assert conn.statements == []
