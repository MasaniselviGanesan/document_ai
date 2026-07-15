"""
retrieval/qa.py
================
Retrieval-augmented question answering: embed the question, retrieve the
top-k relevant chunks, build a context block tagged by page, and send it to
Qwen2.5-VL to generate a grounded answer. Also surfaces referenced pages and
similarity scores for the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from embedding.embedder import BGEEmbedder
from retrieval.vector_store import VectorStore, SearchResult
from vision.qwen_vl import QwenVLEngine
from utils.helpers import setup_logger, timed
from config import settings

logger = setup_logger(__name__, settings.log_level)


@dataclass
class QAAnswer:
    question: str
    answer: str
    referenced_pages: list[int] = field(default_factory=list)
    similarity_scores: list[float] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)


class QuestionAnsweringEngine:
    """RAG pipeline: embed -> retrieve -> ground -> generate."""

    def __init__(
        self,
        embedder: BGEEmbedder,
        vector_store: VectorStore,
        vlm_engine: QwenVLEngine,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.vlm_engine = vlm_engine

    @timed
    def answer(self, question: str, top_k: int | None = None) -> QAAnswer:
        """Answer a natural-language question grounded in the document.

        Args:
            question: The user's question.
            top_k: Number of chunks to retrieve as context.

        Returns:
            A ``QAAnswer`` with the generated answer, referenced pages, and
            per-chunk similarity scores.
        """
        top_k = top_k or settings.top_k

        if not question.strip():
            return QAAnswer(question=question, answer="Please enter a question.")

        if len(self.vector_store) == 0:
            return QAAnswer(
                question=question,
                answer="No document has been processed yet. Please upload and process a document first.",
            )

        query_vec = self.embedder.embed_query(question)
        results: list[SearchResult] = self.vector_store.search(query_vec, top_k=top_k)

        if not results:
            return QAAnswer(question=question, answer="No relevant content found in the document.")

        context = self._build_context(results)
        answer_text = self.vlm_engine.answer_question(question=question, context=context)

        referenced_pages = sorted({r.chunk.page_number for r in results})
        similarity_scores = [round(r.score, 4) for r in results]
        sources = [
            {
                "page_number": r.chunk.page_number,
                "similarity": round(r.score, 4),
                "chunk_id": r.chunk.chunk_id,
                "preview": r.chunk.text[:200],
            }
            for r in results
        ]

        logger.info(
            "QA: %r -> %d referenced pages, top score %.3f",
            question,
            len(referenced_pages),
            similarity_scores[0] if similarity_scores else 0.0,
        )

        return QAAnswer(
            question=question,
            answer=answer_text,
            referenced_pages=referenced_pages,
            similarity_scores=similarity_scores,
            sources=sources,
        )

    @staticmethod
    def _build_context(results: list[SearchResult]) -> str:
        """Build a page-tagged context block from retrieved chunks."""
        blocks = []
        for r in results:
            blocks.append(f"[Page {r.chunk.page_number} | similarity={r.score:.3f}]\n{r.chunk.text}")
        return "\n\n".join(blocks)
