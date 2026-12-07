"""Resume vectors in Qdrant.

One collection per embedding model row: ``resumes_mv{model_version_id}`` with cosine distance, created on first
use. The point id is a UUID v5 of ``resume:{resume_id}:{model_version_id}``, so embedding a resume again
overwrites its point. Unreachable Qdrant is a transient error.
"""

from __future__ import annotations

import uuid
from typing import List, Optional

from app.errors import PermanentError, TransientError

POINT_NAMESPACE = uuid.NAMESPACE_URL
"""Namespace of the UUID v5 point ids. Phase 6 must use the same one for job vectors (``job:{id}:{mv}``)."""


def collection_name(model_version_id: int) -> str:
    return f"resumes_mv{model_version_id}"


def resume_point_id(resume_id: int, model_version_id: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"resume:{resume_id}:{model_version_id}"))


class VectorStore:
    def __init__(self, url: Optional[str] = None, client=None, timeout: int = 30) -> None:
        if client is None:
            from qdrant_client import QdrantClient

            client = QdrantClient(url=url, timeout=timeout)
        self._client = client
        self._ready = set()

    def upsert_resume(
        self,
        resume_id: int,
        model_version_id: int,
        dimensions: int,
        vector: List[float],
        payload: dict,
    ) -> str:
        """Stores the vector and returns its point id (kept as ``resume_embeddings.vector_ref``)."""
        from qdrant_client.models import PointStruct

        name = collection_name(model_version_id)
        point_id = resume_point_id(resume_id, model_version_id)
        try:
            self._ensure_collection(name, dimensions)
            self._client.upsert(
                collection_name=name,
                points=[PointStruct(id=point_id, vector=vector, payload=payload)],
                wait=True,
            )
        except PermanentError:
            raise
        except Exception as ex:  # noqa: BLE001 - the client raises several transport and response errors
            raise TransientError("VECTOR_STORE_UNAVAILABLE", ex.__class__.__name__) from ex
        return point_id

    def _ensure_collection(self, name: str, dimensions: int) -> None:
        if name in self._ready:
            return
        from qdrant_client.models import Distance, VectorParams

        if self._client.collection_exists(name):
            size = self._client.get_collection(name).config.params.vectors.size
            if size != dimensions:
                raise PermanentError(
                    "VECTOR_SIZE_MISMATCH", f"collection {name} holds {size}-dimension vectors, not {dimensions}"
                )
        else:
            self._client.create_collection(name, vectors_config=VectorParams(size=dimensions, distance=Distance.COSINE))
        self._ready.add(name)
