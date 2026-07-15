"""
ingestion/parser.py
====================
Digital PDF parsing using PyMuPDF (fitz).

Responsible for:
    * Detecting whether a document is a "digital" PDF (has extractable text)
      or a scanned/image-only PDF that needs full-page OCR.
    * Extracting raw text per page.
    * Extracting embedded raster images per page.
    * Extracting page-level metadata (size, rotation, language guess).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from config import settings
from utils.helpers import setup_logger, safe_filename

logger = setup_logger(__name__, settings.log_level)

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - fallback for environments without PyMuPDF
    fitz = None
    logger.warning("PyMuPDF (fitz) not installed. PDF parsing will be degraded.")


@dataclass
class ExtractedImage:
    """A single raster image extracted from a page."""

    image_id: str
    page_number: int
    pil_image: Image.Image
    bbox: tuple[float, float, float, float] | None = None
    area_ratio: float = 0.0  # fraction of page area this image covers
    saved_path: str | None = None


@dataclass
class PageContent:
    """All content extracted from a single PDF page."""

    page_number: int
    text: str
    width: float
    height: float
    images: list[ExtractedImage] = field(default_factory=list)


@dataclass
class ParsedDocument:
    """Full result of parsing a document with PyMuPDF."""

    filename: str
    num_pages: int
    is_digital: bool
    pages: list[PageContent] = field(default_factory=list)
    doc_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def all_images(self) -> list[ExtractedImage]:
        images: list[ExtractedImage] = []
        for page in self.pages:
            images.extend(page.images)
        return images


class PDFParser:
    """Parses PDF documents into structured text + image content."""

    def __init__(self, min_text_chars_per_page: int = 20):
        # Below this threshold of extractable characters, a page is treated
        # as "scanned" and routed to full-page OCR instead of raw text use.
        self.min_text_chars_per_page = min_text_chars_per_page

    def parse(self, file_path: str | Path) -> ParsedDocument:
        """Parse a PDF file end to end.

        Args:
            file_path: Path to the .pdf file on disk.

        Returns:
            A populated ``ParsedDocument``.

        Raises:
            RuntimeError: if PyMuPDF is unavailable.
            FileNotFoundError: if the file does not exist.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"No such file: {file_path}")
        if fitz is None:
            raise RuntimeError(
                "PyMuPDF is required for PDF parsing. Install with `pip install pymupdf`."
            )

        logger.info("Opening PDF: %s", file_path.name)
        doc = fitz.open(str(file_path))

        pages: list[PageContent] = []
        total_text_chars = 0

        for page_index in range(len(doc)):
            page = doc[page_index]
            text = page.get_text("text") or ""
            total_text_chars += len(text.strip())

            width, height = page.rect.width, page.rect.height
            page_area = max(width * height, 1.0)

            images = self._extract_images_from_page(
                doc=doc, page=page, page_number=page_index + 1, page_area=page_area
            )

            pages.append(
                PageContent(
                    page_number=page_index + 1,
                    text=text.strip(),
                    width=width,
                    height=height,
                    images=images,
                )
            )
            logger.debug(
                "Page %d: %d chars, %d images", page_index + 1, len(text), len(images)
            )

        is_digital = (total_text_chars / max(len(doc), 1)) >= self.min_text_chars_per_page

        metadata = {
            "title": doc.metadata.get("title") or file_path.stem,
            "author": doc.metadata.get("author", ""),
            "subject": doc.metadata.get("subject", ""),
            "producer": doc.metadata.get("producer", ""),
            "page_count": len(doc),
        }

        doc.close()
        logger.info(
            "Parsed %s: %d pages, digital=%s", file_path.name, len(pages), is_digital
        )

        return ParsedDocument(
            filename=file_path.name,
            num_pages=len(pages),
            is_digital=is_digital,
            pages=pages,
            doc_metadata=metadata,
        )

    def _extract_images_from_page(
        self, doc: "fitz.Document", page: "fitz.Page", page_number: int, page_area: float
    ) -> list[ExtractedImage]:
        """Pull embedded raster images out of a single page."""
        extracted: list[ExtractedImage] = []
        image_list = page.get_images(full=True)

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to extract image xref=%s on page %d: %s", xref, page_number, exc
                )
                continue

            # Try to find the placement rectangle for an approximate area ratio
            bbox = None
            area_ratio = 0.0
            try:
                rects = page.get_image_rects(xref)
                if rects:
                    r = rects[0]
                    bbox = (r.x0, r.y0, r.x1, r.y1)
                    area_ratio = ((r.x1 - r.x0) * (r.y1 - r.y0)) / page_area
            except Exception:  # noqa: BLE001
                pass

            image_id = f"p{page_number}_img{img_index}"
            extracted.append(
                ExtractedImage(
                    image_id=image_id,
                    page_number=page_number,
                    pil_image=pil_image,
                    bbox=bbox,
                    area_ratio=area_ratio,
                )
            )
        return extracted


def detect_document_type(file_path: str | Path) -> str:
    """Cheap extension-based sniff used by the ingestion router.

    Returns:
        One of "pdf", "image", or "unknown".
    """
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}:
        return "image"
    return "unknown"
