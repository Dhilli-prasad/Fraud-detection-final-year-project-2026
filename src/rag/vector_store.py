"""Exact FAISS inner-product index with normalized vectors and JSON metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FaissVectorStore:
    def __init__(self, directory: str | Path, dimension: int = 384, *, index_factory: Callable[[int], Any] | None = None) -> None:
        self.directory = Path(directory).resolve()
        self.dimension = dimension
        self.index_factory = index_factory
        self.index: Any | None = None
        self.chunks: list[dict[str, Any]] = []

    def _faiss(self) -> Any:
        try:
            import faiss
        except ImportError as error:
            raise RuntimeError("faiss-cpu is not installed") from error
        return faiss

    def build(self, vectors: np.ndarray, chunks: list[dict[str, Any]]) -> None:
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2 or values.shape != (len(chunks), self.dimension) or not np.isfinite(values).all():
            raise ValueError("Vector matrix and chunk metadata do not align")
        if not chunks:
            raise ValueError("Cannot build an empty vector index")
        if self.index_factory:
            index = self.index_factory(self.dimension)
        else:
            index = self._faiss().IndexFlatIP(self.dimension)
        index.add(np.ascontiguousarray(values))
        self.index, self.chunks = index, list(chunks)

    def search(self, vector: np.ndarray, top_k: int = 5) -> list[tuple[float, dict[str, Any]]]:
        if self.index is None:
            return []
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension or not np.isfinite(query).all() or top_k < 1:
            raise ValueError("Invalid query vector or top_k")
        scores, indices = self.index.search(np.ascontiguousarray(query), min(top_k, self.index.ntotal))
        return [(float(score), dict(self.chunks[int(index)])) for score, index in zip(scores[0], indices[0]) if int(index) >= 0]

    def save(self, *, source_fingerprints: dict[str, str], index_version: int = 1) -> None:
        if self.index is None:
            raise ValueError("Build an index before saving")
        self.directory.mkdir(parents=True, exist_ok=True)
        index_path, metadata_path = self.directory / "vectors.faiss", self.directory / "chunks.json"
        if self.index_factory is not None:
            raise RuntimeError("Injected test indexes cannot be persisted as FAISS")
        self._faiss().write_index(self.index, str(index_path))
        metadata_path.write_text(json.dumps({"index_version": index_version, "dimension": self.dimension, "source_fingerprints": source_fingerprints, "chunks": self.chunks}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        manifest = {"index_sha256": _sha(index_path), "metadata_sha256": _sha(metadata_path), "count": len(self.chunks), "index_version": index_version}
        (self.directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    def load(self, *, expected_source_fingerprints: dict[str, str], index_version: int = 1) -> None:
        manifest_path = self.directory / "manifest.json"
        index_path, metadata_path = self.directory / "vectors.faiss", self.directory / "chunks.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if manifest.get("index_sha256") != _sha(index_path) or manifest.get("metadata_sha256") != _sha(metadata_path):
            raise ValueError("FAISS index integrity check failed; refusing to load")
        if metadata.get("index_version") != index_version or metadata.get("dimension") != self.dimension:
            raise ValueError("FAISS index version or dimension mismatch")
        if metadata.get("source_fingerprints") != expected_source_fingerprints:
            raise ValueError("FAISS index source fingerprints do not match current documents")
        if not isinstance(metadata.get("chunks"), list) or len(metadata["chunks"]) != manifest.get("count"):
            raise ValueError("FAISS chunk metadata is malformed")
        self.index = self._faiss().read_index(str(index_path))
        if self.index.d != self.dimension or self.index.ntotal != len(metadata["chunks"]):
            self.index = None
            raise ValueError("FAISS index dimensions/count do not match metadata")
        self.chunks = metadata["chunks"]
