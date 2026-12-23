"""Lazy local-only Sentence Transformers embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


class EmbeddingService:
    def __init__(self, model_name: str, *, cache_directory: str | Path, local_files_only: bool = True, device: str = "cpu", dimension: int = 384, model_factory: Callable[..., Any] | None = None) -> None:
        self.model_name = model_name
        self.cache_directory = Path(cache_directory)
        self.local_files_only = local_files_only
        self.device = device
        self.dimension = dimension
        self.model_factory = model_factory
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if self.model_factory:
            self._model = self.model_factory(self.model_name, cache_folder=str(self.cache_directory), local_files_only=self.local_files_only, device=self.device)
        else:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError("sentence-transformers is not installed") from error
            self._model = SentenceTransformer(self.model_name, cache_folder=str(self.cache_directory), local_files_only=self.local_files_only, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str], *, task: str = "query") -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if task not in {"query", "passage", "generic"}:
            raise ValueError("task must be query, passage, or generic")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be non-empty strings")
        prepared = [f"{task}: {text}" if self.model_name == "intfloat/multilingual-e5-small" and task != "generic" else text for text in texts]
        model = self._load()
        tokenizer = getattr(model, "tokenizer", None)
        max_length = getattr(model, "max_seq_length", None)
        if tokenizer is not None and isinstance(max_length, int):
            tokenized = tokenizer(prepared, add_special_tokens=True, truncation=False, padding=False)
            if any(len(ids) > max_length for ids in tokenized["input_ids"]):
                raise ValueError("Text chunk exceeds the loaded embedding model's actual token limit")
        values = np.asarray(model.encode(prepared, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        if values.ndim != 2 or values.shape != (len(texts), self.dimension) or not np.isfinite(values).all():
            raise ValueError("Embedding output has an invalid shape or values")
        norms = np.linalg.norm(values, axis=1)
        if np.any(norms == 0):
            raise ValueError("Embedding output contains a zero vector")
        return np.ascontiguousarray(values / norms[:, None], dtype=np.float32)

    def encode_chunks(self, chunks: Sequence[dict[str, Any]]) -> np.ndarray:
        return self.encode([str(chunk["content"]) for chunk in chunks], task="passage")

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], task="query")[0]
