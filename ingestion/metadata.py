"""
ingestion/metadata.py
======================
Derives document-level metadata used by the dashboard's "left panel":
filename, page count, detected language, image/diagram counts, etc.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

from ingestion.parser import ParsedDocument
from ingestion.image_extractor import ClassifiedImage
from utils.helpers import setup_logger
from config import settings

logger = setup_logger(__name__, settings.log_level)

# Very small, dependency-free language heuristic. For a real system this
# would be replaced with `langdetect` or `fasttext`, but we avoid pulling in
# another heavy dependency for an MVP.
_COMMON_ENGLISH_WORDS = {
    "the", "and", "of", "to", "in", "is", "for", "on", "with", "this", "that",
}


def guess_language(text: str) -> str:
    """Extremely lightweight language guess based on common English words.

    Returns "en" if the text looks like English, otherwise "unknown".
    This is intentionally simple for the MVP; swap in a real detector later.
    """
    if not text.strip():
        return "unknown"
    tokens = [t.strip(".,;:!?()[]\"'").lower() for t in text.split()]
    if not tokens:
        return "unknown"
    hits = sum(1 for t in tokens[:500] if t in _COMMON_ENGLISH_WORDS)
    ratio = hits / min(len(tokens), 500)
    return "en" if ratio > 0.02 else "unknown"


@dataclass
class DocumentMetadata:
    filename: str
    num_pages: int
    language: str
    num_images: int
    num_diagrams: int
    is_digital: bool
    title: str
    author: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_metadata(
    parsed: ParsedDocument, classified_images: list[ClassifiedImage]
) -> DocumentMetadata:
    """Assemble a ``DocumentMetadata`` record from parsing + classification results."""
    language = guess_language(parsed.full_text)
    num_diagrams = sum(1 for img in classified_images if img.is_diagram)

    meta = DocumentMetadata(
        filename=parsed.filename,
        num_pages=parsed.num_pages,
        language=language,
        num_images=len(classified_images),
        num_diagrams=num_diagrams,
        is_digital=parsed.is_digital,
        title=parsed.doc_metadata.get("title", parsed.filename),
        author=parsed.doc_metadata.get("author", ""),
    )
    logger.info("Metadata: %s", meta.to_dict())
    return meta
