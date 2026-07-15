"""
retrieval/search.py
====================
Semantic search: embed a query, retrieve top-k similar chunks from the
vector store, and shape the results for display in the Streamlit "Search"
tab (page number, similarity score, chunk preview).
"""

from __future__ import annotations

from dataclasses import dataclass

from embedding.embedder import BGEEmbedder
from retrieval.vector_store import VectorStore, SearchResult
from utils.helpers import setup_logger, timed
from config import settings

logger = setup_logger(__name__, settings.log_level)


@dataclass
class SearchHit:
    page_number: int
    similarity: float
    preview: str
    chunk_id: str


class SemanticSearchEngine:
    """Ties together the embedder and vector store for query-time search."""

    def __init__(self, embedder: BGEEmbedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    @timed
    def search(self, query: str, top_k: int | None = None, preview_chars: int = 220) -> list[SearchHit]:
        """Run semantic search for a free-text query.

        Args:
            query: User's search string.
            top_k: Number of results to return (defaults to config.settings.top_k).
            preview_chars: Max characters of chunk text to show in the preview.

        Returns:
            List of ``SearchHit`` sorted by descending similarity.
        """
        if not query.strip():
            return []

        query_vec = self.embedder.embed_query(query)
        results: list[SearchResult] = self.vector_store.search(query_vec, top_k=top_k)

        hits = [
            SearchHit(
                page_number=r.chunk.page_number,
                similarity=round(r.score, 4),
                preview=(r.chunk.text[:preview_chars] + ("..." if len(r.chunk.text) > preview_chars else "")),
                chunk_id=r.chunk.chunk_id,
            )
            for r in results
        ]
        logger.info("Search for %r returned %d hits", query, len(hits))
        return hits
