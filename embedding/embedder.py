"""
embedding/embedder.py
======================
Generates dense embeddings for text chunks using BAAI/bge-m3 via the
`FlagEmbedding` or `sentence-transformers` libraries (whichever is
available). Falls back to a deterministic hashing-based embedding so the
retrieval pipeline (chunking -> embedding -> FAISS -> search) remains fully
exercisable even without internet access to download model weights.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from config import settings
from utils.helpers import setup_logger, timed

logger = setup_logger(__name__, settings.log_level)


class BGEEmbedder:
    """Lazily-loaded BGE-M3 embedding model with graceful fallback."""

    def __init__(self, model_name: str | None = None, dim: int | None = None):
        self.model_name = model_name or settings.embedding_model_name
        self.dim = dim or settings.embedding_dim
        self._model: Any = None
        self._backend: str | None = None  # "flag_embedding" | "sentence_transformers" | "fallback"

    def _resolve_device(self) -> str:
        """Decide CPU vs GPU for the embedding model.

        Previously this was left entirely to each backend library's own
        auto-detection (no device= argument was passed at all), which meant
        BGE-M3 could silently end up on the same GPU as Qwen2.5-VL with
        neither aware of the other -- two independent, uncoordinated
        auto-detections sharing one 4GB card. This mirrors config.py's
        qwen_device setting instead, so both models make the same choice
        deliberately: if qwen_device="cpu", embeddings stay off the GPU too
        (avoiding contention); if "auto", both prefer GPU when available.
        """
        if settings.qwen_device == "cpu":
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _ensure_model(self) -> str:
        """Load the embedding model, trying FlagEmbedding then sentence-transformers."""
        if self._backend is not None:
            return self._backend

        device = self._resolve_device()
        use_fp16 = device == "cuda"

        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore

            logger.info(
                "Loading BGE-M3 via FlagEmbedding (device=%s, fp16=%s, cache_dir=%s)...",
                device,
                use_fp16,
                settings.hf_cache_dir,
            )
            self._model = BGEM3FlagModel(
                self.model_name,
                # fp16 was previously hardcoded False, forcing fp32 even
                # when a GPU was in use -- a real slowdown with no accuracy
                # benefit on CUDA. Now tied to the actual device: fp16 on
                # GPU (fast, minimal quality loss for retrieval embeddings),
                # fp32 on CPU (fp16 matmul support on CPU is inconsistent
                # and often not actually faster).
                use_fp16=use_fp16,
                devices=[device],
                cache_dir=settings.hf_cache_dir,
            )
            self._backend = "flag_embedding"
            return self._backend
        except Exception as exc:  # noqa: BLE001
            logger.info("FlagEmbedding unavailable (%s), trying sentence-transformers", exc)

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info(
                "Loading BGE-M3 via sentence-transformers (device=%s, cache_dir=%s)...",
                device,
                settings.hf_cache_dir,
            )
            self._model = SentenceTransformer(
                self.model_name,
                device=device,
                cache_folder=settings.hf_cache_dir,
            )
            self._backend = "sentence_transformers"
            return self._backend
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "No embedding backend available (%s). Falling back to a "
                "deterministic hashing embedding. Install `FlagEmbedding` or "
                "`sentence-transformers` for real semantic embeddings.",
                exc,
            )
            self._backend = "fallback"
            return self._backend

    @timed
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts.

        Args:
            texts: List of raw strings to embed.

        Returns:
            ``np.ndarray`` of shape (len(texts), self.dim), L2-normalized rows.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        backend = self._ensure_model()

        if backend == "flag_embedding":
            output = self._model.encode(
                texts,
                batch_size=settings.embedding_batch_size,
                max_length=8192,
            )
            vectors = np.asarray(output["dense_vecs"], dtype=np.float32)
        elif backend == "sentence_transformers":
            vectors = np.asarray(
                self._model.encode(
                    texts,
                    batch_size=settings.embedding_batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=False,
                ),
                dtype=np.float32,
            )
        else:
            vectors = np.stack([self._hash_embedding(t) for t in texts])

        return self._normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns a 1-D vector of shape (dim,)."""
        return self.embed_texts([query])[0]

    def _hash_embedding(self, text: str) -> np.ndarray:
        """Deterministic pseudo-embedding derived from repeated SHA-256 hashing.

        This is NOT semantically meaningful, but it is stable and gives every
        distinct string a distinct vector, which is enough to exercise the
        FAISS indexing/search machinery without a real model loaded.
        """
        rng_seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(rng_seed)
        vec = rng.normal(size=self.dim).astype(np.float32)
        return vec

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize rows so inner product == cosine similarity."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms
