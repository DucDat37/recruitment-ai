import json

import pytest

from app import model_registry
from app.model_registry import ModelRegistryError, Registration
from tests.fake_db import FakeConnection

SETTINGS = {"alpha": 0.8, "low": 0.75, "high": 0.92, "optionalSkillFactor": 0.5, "embeddingModelVersionId": 11}


def existing(task="MATCHING", metrics=None, status="ACTIVE"):
    row = {"id": 12, "task": task, "status": status, "metrics": None if metrics is None else json.dumps(metrics)}
    return FakeConnection().on("FROM model_versions WHERE model_name", [row])


def new_row(task="MATCHING", metrics=None, status="ACTIVE"):
    """The row is missing until an INSERT has run; after it, the row is there."""
    conn = FakeConnection()
    row = {"id": 13, "task": task, "status": status, "metrics": None if metrics is None else json.dumps(metrics)}

    def answer(sql, params):
        inserted = bool(conn.sql("INSERT IGNORE INTO model_versions"))
        return ([row] if inserted else [], 1)

    return conn.on("FROM model_versions WHERE model_name", answer)


def writes(conn):
    return [sql for sql, _ in conn.statements if sql.startswith(("INSERT", "UPDATE"))]


def activation(task="EMBEDDING", status="DRAFT"):
    return FakeConnection().on("SELECT task, status FROM model_versions WHERE id", [{"task": task, "status": status}])


def test_an_existing_row_with_the_same_settings_is_reused_and_not_touched():
    conn = existing(metrics=SETTINGS)
    registration = model_registry.ensure_row(
        conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=dict(SETTINGS)
    )
    assert registration == Registration(id=12, status="ACTIVE")
    assert conn.sql("INSERT") == []
    assert writes(conn) == []


def test_an_existing_draft_row_is_returned_as_draft():
    conn = existing(task="EMBEDDING", status="DRAFT")
    assert model_registry.ensure_row(conn, model_registry.TASK_EMBEDDING, "e5", "1", 768).status == "DRAFT"


def test_a_new_active_row_retires_the_active_row_of_its_task_before_the_insert():
    conn = new_row(metrics=SETTINGS)
    registration = model_registry.ensure_row(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)
    assert registration == Registration(id=13, status="ACTIVE")
    sql = [statement for statement, _ in conn.statements]
    retire = next(i for i, s in enumerate(sql) if "SET status = 'RETIRED' WHERE task = %s AND status = 'ACTIVE'" in s)
    insert = next(i for i, s in enumerate(sql) if s.startswith("INSERT IGNORE INTO model_versions"))
    assert retire < insert
    assert "'ACTIVE')" in sql[insert]


def test_a_new_embedding_row_is_inserted_as_draft_and_retires_nothing():
    conn = new_row(task="EMBEDDING", status="DRAFT")
    registration = model_registry.ensure_row(
        conn, model_registry.TASK_EMBEDDING, "e5", "2", 768, activate_now=False
    )
    assert registration == Registration(id=13, status="DRAFT")
    assert conn.sql("RETIRED") == []
    [(sql, params)] = conn.sql("INSERT IGNORE INTO model_versions")
    assert "'DRAFT')" in sql
    assert params == ("e5", "2", "EMBEDDING", 768, None)


def test_new_settings_are_stored_as_sorted_json():
    conn = new_row(metrics=SETTINGS)
    model_registry.ensure_row(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)
    [(_, params)] = conn.sql("INSERT IGNORE INTO model_versions")
    assert params[:3] == ("skill-semantic", "1", "MATCHING")
    assert params[4] == json.dumps(SETTINGS, sort_keys=True)


def test_a_row_with_other_settings_is_refused():
    conn = existing(metrics=dict(SETTINGS, alpha=0.6))
    with pytest.raises(ModelRegistryError) as error:
        model_registry.ensure_row(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)
    assert "new version" in str(error.value)


def test_a_row_of_another_task_is_refused():
    conn = existing(task="EMBEDDING")
    with pytest.raises(ModelRegistryError):
        model_registry.ensure_row(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)


def test_rows_without_metrics_keep_working():
    conn = existing(task="EMBEDDING", metrics=None)
    assert model_registry.ensure_row(conn, model_registry.TASK_EMBEDDING, "e5", "1", 768).id == 12
    assert conn.sql("INSERT") == []


def test_metrics_come_back_as_bytes_too():
    conn = FakeConnection().on(
        "FROM model_versions WHERE model_name",
        [{"id": 12, "task": "MATCHING", "status": "ACTIVE", "metrics": json.dumps(SETTINGS).encode("utf-8")}],
    )
    registration = model_registry.ensure_row(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)
    assert registration.id == 12


def test_activate_retires_the_other_active_row_of_the_task_before_activating_this_one():
    conn = activation()
    model_registry.activate(conn, 13)
    sql = [statement for statement, _ in conn.statements]
    retire = next(i for i, s in enumerate(sql) if "SET status = 'RETIRED' WHERE task = %s AND status = 'ACTIVE' AND id <> %s" in s)
    activate = next(i for i, s in enumerate(sql) if "SET status = 'ACTIVE' WHERE id = %s" in s)
    assert retire < activate
    assert conn.statements[retire][1] == ("EMBEDDING", 13)
    assert conn.statements[activate][1] == (13,)


def test_activate_leaves_an_active_row_as_it_is():
    conn = activation(status="ACTIVE")
    model_registry.activate(conn, 13)
    assert writes(conn) == []


def test_activate_refuses_a_retired_row():
    with pytest.raises(ModelRegistryError):
        model_registry.activate(activation(status="RETIRED"), 13)


def test_activate_refuses_a_missing_row():
    with pytest.raises(ModelRegistryError):
        model_registry.activate(FakeConnection(), 13)
