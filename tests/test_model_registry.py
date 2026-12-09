import json

import pytest

from app import model_registry
from app.model_registry import ModelRegistryError
from tests.fake_db import FakeConnection

SETTINGS = {"alpha": 0.8, "low": 0.75, "high": 0.92, "optionalSkillFactor": 0.5, "embeddingModelVersionId": 11}


def existing(task="MATCHING", metrics=None):
    return FakeConnection().on(
        "FROM model_versions WHERE model_name",
        [{"id": 12, "task": task, "metrics": None if metrics is None else json.dumps(metrics)}],
    )


def test_a_row_with_the_same_settings_is_reused():
    conn = existing(metrics=SETTINGS)
    assert model_registry.ensure(
        conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=dict(SETTINGS)
    ) == 12


def test_new_settings_are_stored_as_sorted_json():
    conn = existing(metrics=SETTINGS)
    model_registry.ensure(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)
    [(sql, params)] = conn.sql("INSERT IGNORE INTO model_versions")
    assert "metrics" in sql
    assert params[:3] == ("skill-semantic", "1", "MATCHING")
    assert params[4] == json.dumps(SETTINGS, sort_keys=True)


def test_a_row_with_other_settings_is_refused():
    conn = existing(metrics=dict(SETTINGS, alpha=0.6))
    with pytest.raises(ModelRegistryError) as error:
        model_registry.ensure(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)
    assert "new version" in str(error.value)


def test_a_row_of_another_task_is_refused():
    conn = existing(task="EMBEDDING")
    with pytest.raises(ModelRegistryError):
        model_registry.ensure(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS)


def test_rows_without_metrics_keep_working():
    conn = existing(task="EMBEDDING", metrics=None)
    assert model_registry.ensure(conn, model_registry.TASK_EMBEDDING, "e5", "1", 768) == 12
    [(_, params)] = conn.sql("INSERT IGNORE INTO model_versions")
    assert params == ("e5", "1", "EMBEDDING", 768, None)


def test_metrics_come_back_as_bytes_too():
    conn = FakeConnection().on(
        "FROM model_versions WHERE model_name",
        [{"id": 12, "task": "MATCHING", "metrics": json.dumps(SETTINGS).encode("utf-8")}],
    )
    assert model_registry.ensure(conn, model_registry.TASK_MATCHING, "skill-semantic", "1", metrics=SETTINGS) == 12
