"""
embedding/chunker.py
=====================
Splits the fused, page-tagged document content into overlapping text chunks
suitable for embedding + retrieval. Each chunk retains its originating
page number(s) so answers can always be traced back to a source page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fusion.combine import FusedDocument
from utils.helpers import setup_logger, new_id, content_hash
from config import settings

logger = setup_logger(__name__, settings.log_level)

_PAGE_HEADER_RE = re.compile(r"=== Page (\d+) ===")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    page_number: int
    char_start: int
    char_end: int
    content_hash: str


class TextChunker:
    """Fixed-size sliding-window chunker with page-boundary awareness."""

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    def chunk_document(self, fused: FusedDocument) -> list[Chunk]:
        """Chunk each page's combined text independently, so a chunk never
        silently spans two pages without attribution.

        Args:
            fused: The fused, page-structured document.

        Returns:
            A flat, de-duplicated list of ``Chunk`` objects.
        """
        chunks: list[Chunk] = []
        seen_hashes: set[str] = set()

        for page in fused.pages:
            page_text = page.combined
            if not page_text.strip():
                continue

            for chunk_text, start, end in self._sliding_window(page_text):
                h = content_hash(chunk_text)
                if h in seen_hashes:
                    continue  # skip exact duplicate chunks (e.g. repeated headers)
                seen_hashes.add(h)

                chunks.append(
                    Chunk(
                        chunk_id=new_id("chunk_"),
                        text=chunk_text,
                        page_number=page.page_number,
                        char_start=start,
                        char_end=end,
                        content_hash=h,
                    )
                )

        logger.info("Created %d chunks from %d pages", len(chunks), len(fused.pages))
        return chunks

    def _sliding_window(self, text: str) -> list[tuple[str, int, int]]:
        """Yield (chunk_text, start, end) tuples using a sliding window over `text`."""
        windows: list[tuple[str, int, int]] = []
        text = text.strip()
        n = len(text)
        if n <= self.chunk_size:
            return [(text, 0, n)]

        step = self.chunk_size - self.chunk_overlap
        start = 0
        while start < n:
            end = min(start + self.chunk_size, n)
            chunk_text = text[start:end]

            # Prefer to break on whitespace near the end to avoid mid-word cuts
            if end < n:
                last_space = chunk_text.rfind(" ")
                if last_space > self.chunk_size * 0.5:
                    end = start + last_space
                    chunk_text = text[start:end]

            windows.append((chunk_text.strip(), start, end))
            if end >= n:
                break
            start += step

        return windows
