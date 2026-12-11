import pytest

from app.evaluation import job
from app.evaluation.job import CLICK, DISMISS, FeedbackEvent, LatestList, build_samples, is_due, run
from tests.fake_db import FakeConnection


def event(candidate, job_id, kind, batch):
    return FeedbackEvent(candidate, job_id, kind, batch)


def test_only_clicks_in_the_same_list_make_a_job_relevant_there():
    latest = [LatestList(candidate_id=1, batch_id="b-new")]
    events = [
        event(1, 10, CLICK, "b-old"),   # clicked in an older list: counts for recall, not for this list
        event(1, 11, CLICK, "b-new"),
    ]
    samples, excluded = build_samples(latest, {"b-new": [10, 11]}, events)
    assert excluded == 0
    assert samples[0].relevant_job_ids == frozenset({11})
    assert samples[0].all_clicked_job_ids == frozenset({10, 11})


def test_a_dismissal_in_the_same_list_overrides_a_click():
    latest = [LatestList(1, "b")]
    events = [event(1, 10, CLICK, "b"), event(1, 10, DISMISS, "b"), event(1, 11, CLICK, "b")]
    samples, _ = build_samples(latest, {"b": [10, 11]}, events)
    assert samples[0].relevant_job_ids == frozenset({11})


def test_a_candidate_who_never_clicked_is_left_out_and_counted():
    latest = [LatestList(1, "b1"), LatestList(2, "b2")]
    events = [event(1, 10, CLICK, "b1"), event(2, 10, DISMISS, "b2")]
    samples, excluded = build_samples(latest, {"b1": [10], "b2": [10]}, events)
    assert len(samples) == 1
    assert excluded == 1


def test_a_second_latest_row_for_the_same_candidate_is_ignored():
    latest = [LatestList(1, "b-first"), LatestList(1, "b-second")]
    events = [event(1, 10, CLICK, "b-second")]
    samples, excluded = build_samples(latest, {"b-first": [10], "b-second": [10]}, events)
    assert excluded == 0
    assert len(samples) == 1
    assert samples[0].relevant_job_ids == frozenset()


def test_is_due_when_the_table_has_no_rows_or_the_last_run_is_old():
    conn = FakeConnection().on("AS due", [{"due": 1}])
    assert is_due(conn) is True
    assert conn.sql("AS due")[0][1] == (job.INTERVAL_HOURS,)


def test_is_not_due_right_after_a_run():
    conn = FakeConnection().on("AS due", [{"due": 0}])
    assert is_due(conn) is False


def test_run_writes_one_row_per_k_with_the_averaged_numbers():
    conn = (
        FakeConnection()
        .on("FROM model_versions WHERE task", [{"id": 3}])
        .on("FROM candidate_job_events e", [
            {"candidate_id": 5, "job_id": 10, "event_type": CLICK, "batch_id": "b1"},
        ])
        .on("SELECT rb.id AS batch_id", [{"batch_id": "b1", "candidate_id": 5}])
        .on("SELECT ri.batch_id", [
            {"batch_id": "b1", "job_id": 10, "rank_no": 1},
            {"batch_id": "b1", "job_id": 11, "rank_no": 2},
        ])
    )
    assert run(conn) == 1
    rows = {params[1]: params for _, params in conn.sql("INSERT INTO evaluation_results")}
    assert sorted(rows) == [5, 10, 20]
    k5 = rows[5]
    assert k5[0] == 3                       # model_version_id
    assert k5[2] == pytest.approx(0.2)      # precision: 1 hit out of 5
    assert k5[3] == pytest.approx(1.0)      # recall: the only click is in the list
    assert k5[4] == pytest.approx(1.0)      # ndcg: the only click is at rank 1
    assert k5[5] == 1                       # sample size
    assert k5[6] == 0                       # excluded candidates
    assert rows[10][2] == pytest.approx(0.1)
    assert rows[20][2] == pytest.approx(0.05)
    assert conn.commits == 1
