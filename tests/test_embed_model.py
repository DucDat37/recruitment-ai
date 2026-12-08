from __future__ import annotations

import sys
import types

import pytest

from app.embed.model import Embedder


class NewModel:
    """sentence-transformers 5: only the new method name."""

    def __init__(self, name: str, device: str) -> None:
        self.name = name

    def get_embedding_dimension(self) -> int:
        return 768


class OldModel:
    """Older sentence-transformers: only the old method name."""

    def __init__(self, name: str, device: str) -> None:
        self.name = name

    def get_sentence_embedding_dimension(self) -> int:
        return 384


@pytest.mark.parametrize("model_class, expected", [(NewModel, 768), (OldModel, 384)])
def test_dimensions_work_with_old_and_new_sentence_transformers(monkeypatch, model_class, expected):
    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = model_class
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    assert Embedder("intfloat/multilingual-e5-base").dimensions == expected
