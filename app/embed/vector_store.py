"""Resume and job posting vectors in Qdrant.

One collection per kind and embedding model row: ``resumes_mv{model_version_id}`` and ``jobs_mv{model_version_id}``,
cosine distance, created on first use. The point id is a UUID v5 of ``resume:{resume_id}:{model_version_id}`` or
``job:{job_id}:{model_version_id}``, so embedding the same resume or job again overwrites its point. Unreachable
Qdrant is a transient error.
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional, Sequence

from app.errors import PermanentError, TransientError

POINT_NAMESPACE = uuid.NAMESPACE_URL
"""Namespace of the UUID v5 point ids, the same for resumes and jobs (see the contract)."""

RETRIEVE_BATCH = 256
"""Point ids asked for in one request when reading vectors back."""

RESUMES = "resumes"
JOBS = "jobs"
_POINT_PREFIX = {RESUMES: "resume", JOBS: "job"}


def collection_name(model_version_id: int, kind: str = RESUMES) -> str:
    if kind not in _POINT_PREFIX:
        raise ValueError(f"unknown vector kind {kind}")
    return f"{kind}_mv{model_version_id}"


def point_id(kind: str, target_id: int, model_version_id: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{_POINT_PREFIX[kind]}:{target_id}:{model_version_id}"))


def resume_point_id(resume_id: int, model_version_id: int) -> str:
    return point_id(RESUMES, resume_id, model_version_id)


def job_point_id(job_id: int, model_version_id: int) -> str:
    return point_id(JOBS, job_id, model_version_id)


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
        """Stores a resume vector and returns its point id (kept as ``resume_embeddings.vector_ref``)."""
        return self.upsert(RESUMES, resume_id, model_version_id, dimensions, vector, payload)

    def upsert_job(
        self,
        job_id: int,
        model_version_id: int,
        dimensions: int,
        vector: List[float],
        payload: dict,
    ) -> str:
        """Stores a job posting vector and returns its point id (kept as ``job_embeddings.vector_ref``)."""
        return self.upsert(JOBS, job_id, model_version_id, dimensions, vector, payload)

    def upsert(
        self,
        kind: str,
        target_id: int,
        model_version_id: int,
        dimensions: int,
        vector: List[float],
        payload: dict,
    ) -> str:
        from qdrant_client.models import PointStruct

        name = collection_name(model_version_id, kind)
        point = point_id(kind, target_id, model_version_id)
        try:
            self._ensure_collection(name, dimensions)
            self._client.upsert(
                collection_name=name,
                points=[PointStruct(id=point, vector=vector, payload=payload)],
                wait=True,
            )
        except PermanentError:
            raise
        except Exception as ex:  # noqa: BLE001 - the client raises several transport and response errors
            raise TransientError("VECTOR_STORE_UNAVAILABLE", ex.__class__.__name__) from ex
        return point

    def get_vectors(self, kind: str, model_version_id: int, point_ids: Sequence[str]) -> Dict[str, List[float]]:
        """The stored vectors of these point ids, keyed by point id. Ids Qdrant does not hold are left out."""
        unique = list(dict.fromkeys(point_ids))
        found: Dict[str, List[float]] = {}
        if not unique:
            return found
        name = collection_name(model_version_id, kind)
        try:
            if not self._client.collection_exists(name):
                return found
            for start in range(0, len(unique), RETRIEVE_BATCH):
                records = self._client.retrieve(name, unique[start:start + RETRIEVE_BATCH], with_vectors=True)
                for record in records:
                    if record.vector is not None:
                        found[str(record.id)] = [float(value) for value in record.vector]
        except Exception as ex:  # noqa: BLE001 - the client raises several transport and response errors
            raise TransientError("VECTOR_STORE_UNAVAILABLE", ex.__class__.__name__) from ex
        return found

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
