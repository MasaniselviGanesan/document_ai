"""
fusion/combine.py
==================
Merges the three content streams produced upstream — raw PDF text, OCR text
from scanned pages/images, and Qwen2.5-VL diagram explanations — into a
single ordered "combined content" string, structured page by page, that
downstream chunking/embedding operates on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ingestion.parser import ParsedDocument
from utils.helpers import setup_logger
from config import settings

logger = setup_logger(__name__, settings.log_level)


@dataclass
class DiagramExplanation:
    image_id: str
    page_number: int
    explanation: str
    saved_path: str


@dataclass
class FusedPage:
    page_number: int
    text: str
    ocr_text: str
    diagram_explanations: list[str] = field(default_factory=list)

    @property
    def combined(self) -> str:
        parts = []
        if self.text:
            parts.append(self.text)
        if self.ocr_text:
            parts.append(f"[OCR TEXT]\n{self.ocr_text}")
        for i, explanation in enumerate(self.diagram_explanations):
            parts.append(f"[DIAGRAM {i + 1} EXPLANATION]\n{explanation}")
        return "\n\n".join(parts).strip()


@dataclass
class FusedDocument:
    filename: str
    pages: list[FusedPage] = field(default_factory=list)

    @property
    def combined_content(self) -> str:
        blocks = []
        for page in self.pages:
            if not page.combined:
                continue
            blocks.append(f"=== Page {page.page_number} ===\n{page.combined}")
        return "\n\n".join(blocks)


def fuse_content(
    parsed: ParsedDocument,
    ocr_text_by_page: dict[int, str],
    diagram_explanations: list[DiagramExplanation],
) -> FusedDocument:
    """Combine text + OCR + diagram explanations into one structured document.

    Args:
        parsed: Output of ``PDFParser.parse``.
        ocr_text_by_page: Mapping of page_number -> concatenated OCR text
            (only populated for scanned pages or pages where OCR was run).
        diagram_explanations: Flat list of per-image explanations from Qwen2.5-VL.

    Returns:
        A ``FusedDocument`` ready for chunking.
    """
    explanations_by_page: dict[int, list[str]] = {}
    for exp in diagram_explanations:
        explanations_by_page.setdefault(exp.page_number, []).append(exp.explanation)

    fused_pages: list[FusedPage] = []
    for page in parsed.pages:
        fused_pages.append(
            FusedPage(
                page_number=page.page_number,
                text=page.text,
                ocr_text=ocr_text_by_page.get(page.page_number, ""),
                diagram_explanations=explanations_by_page.get(page.page_number, []),
            )
        )

    logger.info(
        "Fused %d pages (%d with OCR text, %d with diagram explanations)",
        len(fused_pages),
        sum(1 for p in fused_pages if p.ocr_text),
        sum(1 for p in fused_pages if p.diagram_explanations),
    )

    return FusedDocument(filename=parsed.filename, pages=fused_pages)
