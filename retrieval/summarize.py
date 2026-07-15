"""
retrieval/summarize.py
=======================
Generates a structured document summary (executive summary, key topics,
important concepts, important diagrams) from the fused combined content
using Qwen2.5-VL.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fusion.combine import FusedDocument
from vision.qwen_vl import QwenVLEngine
from utils.helpers import setup_logger, timed
from config import settings

logger = setup_logger(__name__, settings.log_level)


@dataclass
class DocumentSummary:
    title: str
    raw_summary: str
    executive_summary: str = ""
    key_topics: list[str] = field(default_factory=list)
    important_concepts: list[str] = field(default_factory=list)
    important_diagrams: list[str] = field(default_factory=list)


class SummarizationEngine:
    """Produces a structured summary of the whole document."""

    def __init__(self, vlm_engine: QwenVLEngine):
        self.vlm_engine = vlm_engine

    @timed
    def summarize(self, title: str, fused: FusedDocument) -> DocumentSummary:
        """Summarize the fused combined content of a document.

        Args:
            title: Document title (shown in the UI and prompt).
            fused: The fused, page-structured document.

        Returns:
            A ``DocumentSummary`` with both the raw markdown and parsed sections.
        """
        content = fused.combined_content
        if not content.strip():
            return DocumentSummary(title=title, raw_summary="No content available to summarize.")

        raw = self.vlm_engine.summarize(title=title, content=content)
        parsed = self._parse_sections(raw)

        return DocumentSummary(
            title=title,
            raw_summary=raw,
            executive_summary=parsed.get("Executive Summary", ""),
            key_topics=self._to_bullets(parsed.get("Key Topics", "")),
            important_concepts=self._to_bullets(parsed.get("Important Concepts", "")),
            important_diagrams=self._to_bullets(parsed.get("Important Diagrams", "")),
        )

    @staticmethod
    def _parse_sections(markdown_text: str) -> dict[str, str]:
        """Split a '## Section' formatted markdown string into a dict."""
        sections: dict[str, str] = {}
        current_header: str | None = None
        buffer: list[str] = []

        for line in markdown_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                if current_header is not None:
                    sections[current_header] = "\n".join(buffer).strip()
                current_header = stripped[3:].strip()
                buffer = []
            else:
                buffer.append(line)

        if current_header is not None:
            sections[current_header] = "\n".join(buffer).strip()

        return sections

    @staticmethod
    def _to_bullets(section_text: str) -> list[str]:
        """Extract bullet list items ('- ...' or '* ...') from a section's text."""
        bullets = []
        for line in section_text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("- ", "* ")):
                bullets.append(stripped[2:].strip())
        if not bullets and section_text.strip():
            bullets = [section_text.strip()]
        return bullets
