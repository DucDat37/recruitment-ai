"""The embedding model, loaded once per process with sentence-transformers.

``intfloat/multilingual-e5-base`` reads Vietnamese and English, gives 768-dimension vectors and reads at most
512 tokens (longer input is cut by the model). E5 models expect the prefix ``passage: `` on documents and
``query: `` on questions; the caller adds it, because it is part of the text that ``source_hash`` covers.
The first start downloads the model (about 1 GB) into the Hugging Face cache.
"""

from __future__ import annotations

from typing import List

MODEL_VERSION = "1"
"""Stored as ``model_versions.version`` with the model name (see the contract)."""


class Embedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        # sentence-transformers renamed get_sentence_embedding_dimension; keep working with older releases.
        get_dimension = getattr(self._model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = self._model.get_sentence_embedding_dimension
        self.dimensions = int(get_dimension())

    def embed(self, text: str) -> List[float]:
        """A vector of length 1, so the cosine and the dot product agree."""
        vector = self._model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        return [float(value) for value in vector]
