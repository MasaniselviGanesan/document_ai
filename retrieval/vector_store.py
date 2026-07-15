"""
retrieval/vector_store.py
==========================
A thin, temporary FAISS-backed vector store. "Temporary" per the spec: it
lives in memory for the current Streamlit session and is optionally
persisted to disk under vectors/ so a session can be reloaded without
re-embedding everything.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import settings, VECTORS_DIR
from embedding.chunker import Chunk
from utils.helpers import setup_logger, timed

logger = setup_logger(__name__, settings.log_level)

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None
    logger.warning("faiss not installed. Vector store will use a numpy fallback.")


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    """Wraps a FAISS ``IndexFlatIP`` (cosine similarity via normalized vectors).

    Falls back to a brute-force numpy cosine search if FAISS is not
    installed, so the retrieval pipeline never hard-fails.
    """

    def __init__(self, dim: int | None = None):
        self.dim = dim or settings.embedding_dim
        self._index = None
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None  # used only in numpy fallback
        self._use_faiss = faiss is not None
        self._build_index()

    def _build_index(self) -> None:
        if self._use_faiss:
            self._index = faiss.IndexFlatIP(self.dim)
        else:
            self._vectors = np.zeros((0, self.dim), dtype=np.float32)

    @timed
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add a batch of chunks + their (already L2-normalized) embeddings."""
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors must have the same length")
        if vectors.shape[0] == 0:
            return

        vectors = vectors.astype(np.float32)

        if self._use_faiss:
            self._index.add(vectors)
        else:
            self._vectors = np.vstack([self._vectors, vectors])

        self._chunks.extend(chunks)
        logger.info("Added %d vectors (total=%d)", vectors.shape[0], len(self._chunks))

    def search(self, query_vector: np.ndarray, top_k: int | None = None) -> list[SearchResult]:
        """Return the top-k most similar chunks to a query embedding."""
        top_k = top_k or settings.top_k
        if len(self._chunks) == 0:
            return []

        query_vector = query_vector.astype(np.float32).reshape(1, -1)
        top_k = min(top_k, len(self._chunks))

        if self._use_faiss:
            scores, indices = self._index.search(query_vector, top_k)
            scores, indices = scores[0], indices[0]
        else:
            sims = (self._vectors @ query_vector.T).flatten()
            indices = np.argsort(-sims)[:top_k]
            scores = sims[indices]

        results: list[SearchResult] = []
        for idx, score in zip(indices, scores):
            if idx < 0 or idx >= len(self._chunks):
                continue
            results.append(SearchResult(chunk=self._chunks[int(idx)], score=float(score)))
        return results

    def __len__(self) -> int:
        return len(self._chunks)

    # ----------------------------------------------------------------
    # Persistence
    # ----------------------------------------------------------------
    def save(self, doc_stem: str, out_dir: Path | None = None) -> Path:
        """Persist chunks + vectors to disk under vectors/<doc_stem>.pkl."""
        out_dir = out_dir or VECTORS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{doc_stem}.pkl"

        if self._use_faiss:
            vectors = faiss.rev_swig_ptr(self._index.get_xb(), len(self._chunks) * self.dim)
            vectors = np.array(vectors, dtype=np.float32).reshape(len(self._chunks), self.dim)
        else:
            vectors = self._vectors

        with open(path, "wb") as f:
            pickle.dump({"chunks": self._chunks, "vectors": vectors, "dim": self.dim}, f)
        logger.info("Saved vector store to %s", path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """Reload a previously-saved vector store."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        store = cls(dim=data["dim"])
        store.add(data["chunks"], data["vectors"])
        return store
