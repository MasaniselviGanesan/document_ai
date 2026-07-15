"""
ingestion/doctr_ocr.py
=======================
Thin wrapper around python-doctr for running OCR on:
    * Full scanned pages (when a PDF has no extractable text layer)
    * Individual extracted images (charts/screenshots with embedded text)

DocTR is optional at runtime: if the package or its model weights are not
available (e.g. no internet access in a sandboxed environment), the module
falls back to a safe no-op that returns an empty OCR result and logs a
warning, so the rest of the pipeline keeps working end to end.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from config import settings
from utils.helpers import setup_logger, timed

logger = setup_logger(__name__, settings.log_level)


@dataclass
class OCRWord:
    text: str
    confidence: float
    bbox: tuple[float, float, float, float]  # normalized (x0, y0, x1, y1)


@dataclass
class OCRResult:
    text: str
    words: list[OCRWord] = field(default_factory=list)
    mean_confidence: float = 0.0
    engine: str = "doctr"


class DocTROCR:
    """Lazily-loaded DocTR OCR predictor.

    The model is only loaded on first use (``_ensure_model``) so importing
    this module never triggers a slow model download, which matters for
    fast Streamlit reloads during development.
    """

    def __init__(
        self,
        det_arch: str | None = None,
        reco_arch: str | None = None,
    ) -> None:
        self.det_arch = det_arch or settings.doctr_det_arch
        self.reco_arch = reco_arch or settings.doctr_reco_arch
        self._model: Any = None
        self._available = True

    def _ensure_model(self) -> bool:
        """Load the DocTR predictor on first call. Returns availability."""
        if self._model is not None:
            return True
        if not self._available:
            return False
        try:
            from doctr.models import ocr_predictor  # type: ignore

            # Note: ocr_predictor() has no cache_dir kwarg. Its weights are
            # instead redirected away from C:\Users\...\.cache by the
            # DOCTR_CACHE_DIR / TORCH_HOME environment variables that
            # config.py guarantees are set (via hf_env.py) before this
            # lazy import ever runs.
            logger.info(
                "Loading DocTR predictor (det=%s, reco=%s, cache=%s)...",
                self.det_arch,
                self.reco_arch,
                os.environ.get("DOCTR_CACHE_DIR"),
            )
            self._model = ocr_predictor(
                det_arch=self.det_arch, reco_arch=self.reco_arch, pretrained=True
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "DocTR unavailable (%s). OCR will be skipped and text-only "
                "fields will be left empty for affected images.",
                exc,
            )
            self._available = False
            return False

    @timed
    def run(self, image: Image.Image) -> OCRResult:
        """Run OCR on a single PIL image.

        Args:
            image: RGB PIL image.

        Returns:
            An ``OCRResult`` with concatenated text and per-word boxes.
            Returns an empty result (not an exception) if DocTR is
            unavailable, so callers do not need special-case error handling.
        """
        if image.width < settings.ocr_min_image_size or image.height < settings.ocr_min_image_size:
            return OCRResult(text="")

        if not self._ensure_model():
            return OCRResult(text="", engine="unavailable")

        try:
            from doctr.io import DocumentFile  # type: ignore

            np_image = np.array(image.convert("RGB"))
            result = self._model([np_image])
            export = result.export()

            words: list[OCRWord] = []
            lines_text: list[str] = []
            confidences: list[float] = []

            for page in export.get("pages", []):
                for block in page.get("blocks", []):
                    for line in block.get("lines", []):
                        line_words = []
                        for word in line.get("words", []):
                            (x0, y0), (x1, y1) = word["geometry"]
                            conf = float(word.get("confidence", 0.0))
                            words.append(
                                OCRWord(
                                    text=word["value"],
                                    confidence=conf,
                                    bbox=(x0, y0, x1, y1),
                                )
                            )
                            confidences.append(conf)
                            line_words.append(word["value"])
                        if line_words:
                            lines_text.append(" ".join(line_words))

            full_text = "\n".join(lines_text)
            mean_conf = float(np.mean(confidences)) if confidences else 0.0
            return OCRResult(text=full_text, words=words, mean_confidence=mean_conf)

        except Exception as exc:  # noqa: BLE001
            logger.error("DocTR OCR failed: %s", exc)
            return OCRResult(text="", engine="error")

    def run_batch(self, images: list[Image.Image]) -> list[OCRResult]:
        """Run OCR over a batch of images, one at a time (simple, robust)."""
        return [self.run(img) for img in images]
