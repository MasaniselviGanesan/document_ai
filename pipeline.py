"""
pipeline.py
===========
Top-level orchestrator that wires together every stage of the AI execution
pipeline described in the spec:

    Upload -> Detect type -> Parse (PyMuPDF) -> OCR (DocTR) ->
    Vision explanations (Qwen2.5-VL) -> Fuse -> Chunk -> Embed (BGE-M3) ->
    Store (FAISS) -> Ready for Search/QA/Summary

This module is UI-agnostic (no Streamlit imports) so it can be reused by a
future FastAPI microservice without changes.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from config import settings, OUTPUTS_DIR
from ingestion.parser import PDFParser, ParsedDocument, detect_document_type
from ingestion.doctr_ocr import DocTROCR
from ingestion.image_extractor import ImageExtractor, ClassifiedImage
from ingestion.metadata import build_metadata, DocumentMetadata
from vision.qwen_vl import QwenVLEngine
from fusion.combine import fuse_content, DiagramExplanation, FusedDocument
from embedding.chunker import TextChunker, Chunk
from embedding.embedder import BGEEmbedder
from retrieval.vector_store import VectorStore
from retrieval.search import SemanticSearchEngine
from retrieval.qa import QuestionAnsweringEngine
from retrieval.summarize import SummarizationEngine
from utils.helpers import setup_logger, save_json, safe_filename

logger = setup_logger(__name__, settings.log_level)

ProgressCallback = Callable[[str, float], None]


@dataclass
class PipelineResult:
    """Everything the UI needs after processing a document."""

    filename: str
    doc_stem: str
    metadata: DocumentMetadata
    parsed: ParsedDocument
    classified_images: list[ClassifiedImage]
    diagram_explanations: list[DiagramExplanation]
    fused: FusedDocument
    chunks: list[Chunk]
    search_engine: SemanticSearchEngine
    qa_engine: QuestionAnsweringEngine
    summarize_engine: SummarizationEngine
    output_paths: dict[str, str] = field(default_factory=dict)


class DocumentIntelligencePipeline:
    """Runs the full ingestion -> vision -> fusion -> embedding -> indexing pipeline."""

    def __init__(self) -> None:
        self.parser = PDFParser()
        self.ocr = DocTROCR()
        self.image_extractor = ImageExtractor()
        self.vlm = QwenVLEngine()
        self.chunker = TextChunker()
        self.embedder = BGEEmbedder()
        # This pipeline instance is shared across every Streamlit session in
        # the process (via st.cache_resource in app.py). Without this lock,
        # two sessions/browser tabs clicking "Process Document" at the same
        # time would both call generate()/embed() on the SAME underlying
        # CPU-bound model objects concurrently -- doubling (or worse)
        # CPU load and risking undefined behavior from concurrent use of a
        # single model instance. Serializing here means the second request
        # simply waits its turn instead of racing the first.
        self._lock = threading.Lock()

    def process(
        self, file_path: str | Path, progress_cb: ProgressCallback | None = None
    ) -> PipelineResult:
        """Run the full pipeline on a single uploaded document.

        Args:
            file_path: Path to the uploaded file on disk.
            progress_cb: Optional callback(stage_name, fraction_complete in [0,1])
                used to drive a Streamlit progress bar.

        Returns:
            A ``PipelineResult`` bundling every artifact + ready-to-use engines.
        """
        with self._lock:
            return self._process_locked(file_path, progress_cb)

    def _process_locked(
        self, file_path: str | Path, progress_cb: ProgressCallback | None = None
    ) -> PipelineResult:
        """Actual pipeline body; only ever called with self._lock held."""

        def report(stage: str, frac: float) -> None:
            logger.info("[%s] %.0f%%", stage, frac * 100)
            if progress_cb:
                progress_cb(stage, frac)

        file_path = Path(file_path)
        doc_stem = safe_filename(file_path.stem)

        # ---- 1. Detect document type ----
        report("Uploading", 0.05)
        doc_type = detect_document_type(file_path)
        if doc_type != "pdf":
            raise ValueError(
                f"Unsupported document type '{doc_type}'. This MVP supports PDF files."
            )

        # ---- 2. Parse (PyMuPDF): text + metadata + images ----
        report("Parsing", 0.15)
        parsed = self.parser.parse(file_path)

        # ---- 3. OCR: only on extracted images / scanned pages ----
        report("OCR", 0.30)
        ocr_text_by_page: dict[int, str] = {}
        classified_images = self.image_extractor.process(parsed.all_images, doc_stem)

        if not parsed.is_digital:
            # Scanned PDF: run OCR at the page level using each page rendered
            # as an image. We approximate this here by OCR-ing embedded
            # images per page, since PyMuPDF text extraction already failed.
            ocr_budget = settings.max_images_to_ocr
            for page in parsed.pages:
                if ocr_budget <= 0:
                    logger.warning(
                        "Reached max_images_to_ocr=%d; skipping OCR on "
                        "remaining pages to keep processing time bounded.",
                        settings.max_images_to_ocr,
                    )
                    break
                page_images = [img for img in page.images]
                texts = []
                for img in page_images:
                    if ocr_budget <= 0:
                        break
                    result = self.ocr.run(img.pil_image)
                    ocr_budget -= 1
                    if result.text:
                        texts.append(result.text)
                if texts:
                    ocr_text_by_page[page.page_number] = "\n".join(texts)
        else:
            # Digital PDF: still OCR any image that looks diagram-like in case
            # it contains embedded text (e.g. a screenshot pasted into a slide).
            ocr_budget = settings.max_images_to_ocr
            for img, classified in zip(parsed.all_images, classified_images):
                if ocr_budget <= 0:
                    logger.warning(
                        "Reached max_images_to_ocr=%d; skipping OCR on "
                        "remaining images to keep processing time bounded.",
                        settings.max_images_to_ocr,
                    )
                    break
                if classified.is_diagram:
                    result = self.ocr.run(img.pil_image)
                    ocr_budget -= 1
                    if result.text:
                        ocr_text_by_page.setdefault(img.page_number, "")
                        ocr_text_by_page[img.page_number] += (
                            ("\n" if ocr_text_by_page[img.page_number] else "") + result.text
                        )

        # ---- 4. Vision analysis: explain diagrams/images with Qwen2.5-VL ----
        report("Vision Analysis", 0.55)
        diagram_explanations: list[DiagramExplanation] = []
        all_diagram_images = [
            (img, cls)
            for img, cls in zip(parsed.all_images, classified_images)
            if cls.is_diagram
        ]

        # On CPU-only hardware, generating an explanation for even one
        # diagram can take 1-5+ minutes, and pins all available CPU cores
        # the whole time (which is what makes the rest of the machine feel
        # laggy). A document with many diagrams (e.g. 15) can otherwise turn
        # "Vision Analysis" into a 30-60+ minute, system-wide-slowdown step.
        # Capping how many diagrams actually get sent to the model keeps a
        # single document's processing time bounded and predictable; the
        # remaining diagrams are still shown in the Image Gallery, just
        # without a generated explanation.
        diagram_images = all_diagram_images[: settings.max_diagrams_to_explain]
        skipped_count = len(all_diagram_images) - len(diagram_images)
        if skipped_count > 0:
            logger.warning(
                "Document has %d diagrams; explaining only the first %d "
                "(max_diagrams_to_explain=%d) to keep CPU processing time "
                "bounded. Increase settings.max_diagrams_to_explain in "
                "config.py if you have a GPU or more patience.",
                len(all_diagram_images),
                len(diagram_images),
                settings.max_diagrams_to_explain,
            )

        for i, (img, cls) in enumerate(diagram_images):
            explanation_text = self.vlm.explain_diagram(
                image=img.pil_image,
                page_number=img.page_number,
                document_title=parsed.doc_metadata.get("title", parsed.filename),
            )
            diagram_explanations.append(
                DiagramExplanation(
                    image_id=img.image_id,
                    page_number=img.page_number,
                    explanation=explanation_text,
                    saved_path=cls.saved_path,
                )
            )
            if diagram_images:
                report("Vision Analysis", 0.55 + 0.15 * ((i + 1) / len(diagram_images)))

        # ---- 5. Fuse text + OCR + diagram explanations ----
        report("Chunking", 0.75)
        fused = fuse_content(parsed, ocr_text_by_page, diagram_explanations)

        # ---- 6. Chunk ----
        chunks = self.chunker.chunk_document(fused)

        # ---- 7. Embed (BGE-M3) ----
        report("Embedding", 0.85)
        vectors = self.embedder.embed_texts([c.text for c in chunks])

        # ---- 8. Store in FAISS ----
        vector_store = VectorStore(dim=self.embedder.dim)
        vector_store.add(chunks, vectors)

        # ---- 9. Build metadata + retrieval engines ----
        metadata = build_metadata(parsed, classified_images)
        search_engine = SemanticSearchEngine(self.embedder, vector_store)
        qa_engine = QuestionAnsweringEngine(self.embedder, vector_store, self.vlm)
        summarize_engine = SummarizationEngine(self.vlm)

        # ---- 10. Persist outputs ----
        report("Completed", 0.95)
        output_paths = self._persist_outputs(
            doc_stem=doc_stem,
            parsed=parsed,
            metadata=metadata,
            fused=fused,
            chunks=chunks,
            diagram_explanations=diagram_explanations,
        )
        vector_store.save(doc_stem)

        report("Completed", 1.0)

        return PipelineResult(
            filename=parsed.filename,
            doc_stem=doc_stem,
            metadata=metadata,
            parsed=parsed,
            classified_images=classified_images,
            diagram_explanations=diagram_explanations,
            fused=fused,
            chunks=chunks,
            search_engine=search_engine,
            qa_engine=qa_engine,
            summarize_engine=summarize_engine,
            output_paths=output_paths,
        )

    def _persist_outputs(
        self,
        doc_stem: str,
        parsed: ParsedDocument,
        metadata: DocumentMetadata,
        fused: FusedDocument,
        chunks: list[Chunk],
        diagram_explanations: list[DiagramExplanation],
    ) -> dict[str, str]:
        """Write document.json, combined_content.txt, metadata.json,
        diagram_explanations.json as specified."""
        doc_dir = OUTPUTS_DIR
        paths: dict[str, str] = {}

        combined_path = doc_dir / f"{doc_stem}_combined_content.txt"
        combined_path.write_text(fused.combined_content, encoding="utf-8")
        paths["combined_content"] = str(combined_path)

        metadata_path = doc_dir / f"{doc_stem}_metadata.json"
        save_json(metadata.to_dict(), metadata_path)
        paths["metadata"] = str(metadata_path)

        diagrams_path = doc_dir / f"{doc_stem}_diagram_explanations.json"
        save_json(
            [
                {
                    "image_id": d.image_id,
                    "page_number": d.page_number,
                    "explanation": d.explanation,
                    "saved_path": d.saved_path,
                }
                for d in diagram_explanations
            ],
            diagrams_path,
        )
        paths["diagram_explanations"] = str(diagrams_path)

        document_json_path = doc_dir / f"{doc_stem}_document.json"
        save_json(
            {
                "metadata": metadata.to_dict(),
                "text": parsed.full_text,
                "ocr_text": "\n".join(
                    p.combined for p in fused.pages if p.ocr_text
                ),
                "diagram_explanations": [d.explanation for d in diagram_explanations],
                "combined_content": fused.combined_content,
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "text": c.text,
                        "page_number": c.page_number,
                    }
                    for c in chunks
                ],
            },
            document_json_path,
        )
        paths["document_json"] = str(document_json_path)

        logger.info("Persisted outputs for %s: %s", doc_stem, list(paths.keys()))
        return paths
