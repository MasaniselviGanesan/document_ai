"""
ingestion/image_extractor.py
=============================
Post-processes the raw images pulled out by ``ingestion.parser`` and decides
which ones are meaningful "diagrams/charts" worth sending to the vision
model, versus small decorative assets (logos, bullets, icons) that should be
ignored.

Also handles persisting images to disk under outputs/images/ so the
Streamlit UI can render an image gallery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from config import settings, IMAGES_DIR
from ingestion.parser import ExtractedImage
from utils.helpers import setup_logger, safe_filename

logger = setup_logger(__name__, settings.log_level)


@dataclass
class ClassifiedImage:
    """An extracted image tagged as diagram-worthy or not, with a saved path."""

    image_id: str
    page_number: int
    is_diagram: bool
    saved_path: str
    width: int
    height: int
    area_ratio: float


class ImageExtractor:
    """Filters and persists images extracted from a document."""

    def __init__(
        self,
        min_diagram_area_ratio: float | None = None,
        min_pixel_dim: int = 80,
        output_dir: Path | None = None,
    ) -> None:
        self.min_diagram_area_ratio = (
            min_diagram_area_ratio
            if min_diagram_area_ratio is not None
            else settings.min_diagram_area_ratio
        )
        self.min_pixel_dim = min_pixel_dim
        self.output_dir = output_dir or IMAGES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process(
        self, images: list[ExtractedImage], doc_stem: str
    ) -> list[ClassifiedImage]:
        """Classify + persist a list of extracted images.

        Args:
            images: Raw images pulled from the PDF.
            doc_stem: Base filename (without extension) used to namespace
                saved files so multiple documents don't collide.

        Returns:
            List of ``ClassifiedImage`` records (both diagrams and non-diagrams
            are returned; the ``is_diagram`` flag lets callers filter).
        """
        results: list[ClassifiedImage] = []
        for img in images:
            w, h = img.pil_image.size
            is_tiny = w < self.min_pixel_dim or h < self.min_pixel_dim
            is_diagram = (not is_tiny) and (img.area_ratio >= self.min_diagram_area_ratio or img.area_ratio == 0.0)

            filename = safe_filename(f"{doc_stem}_{img.image_id}.png")
            save_path = self.output_dir / filename
            try:
                img.pil_image.save(save_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not save image %s: %s", img.image_id, exc)
                continue

            results.append(
                ClassifiedImage(
                    image_id=img.image_id,
                    page_number=img.page_number,
                    is_diagram=is_diagram,
                    saved_path=str(save_path),
                    width=w,
                    height=h,
                    area_ratio=img.area_ratio,
                )
            )

        logger.info(
            "Classified %d images (%d flagged as diagrams)",
            len(results),
            sum(1 for r in results if r.is_diagram),
        )
        return results

    @staticmethod
    def load(path: str) -> Image.Image:
        """Reload a persisted image from disk."""
        return Image.open(path).convert("RGB")
