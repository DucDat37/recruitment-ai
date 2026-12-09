"""Helpers shared by MATCH_RESUME and MATCH_JOB."""

from __future__ import annotations

from typing import List

from app.embed.vector_store import VectorStore
from app.errors import PermanentError


def required_vector(
    store: VectorStore, kind: str, model_version_id: int, vector_ref: str, subject: str, embed_task: str
) -> List[float]:
    """The vector of the item being matched. Without it nothing can be scored, and running again will not help until
    its embedding task runs again, so the job fails permanently."""
    vector = store.get_vectors(kind, model_version_id, [vector_ref]).get(vector_ref)
    if vector is None:
        raise PermanentError("VECTOR_NOT_FOUND", f"{subject} has no vector in Qdrant; run {embed_task} again")
    return vector
