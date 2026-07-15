"""
app.py
======
Streamlit dashboard for the Multimodal Document Intelligence Engine.

Run with:
    streamlit run app.py

Layout:
    LEFT   -> Upload + document stats + processing status
    CENTER -> Preview / Extracted Text / Image Gallery / Diagrams / Metadata
    RIGHT  -> Question Answering / Search / Summary
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import settings, UPLOADS_DIR
from pipeline import DocumentIntelligencePipeline, PipelineResult
from utils.helpers import setup_logger, safe_filename

logger = setup_logger(__name__, settings.log_level)

st.set_page_config(
    page_title="Multimodal Document Intelligence Engine",
    page_icon="\U0001F4C4",
    layout="wide",
)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models (first run only)...")
def get_pipeline() -> DocumentIntelligencePipeline:
    """Build the pipeline (and lazily-loaded model wrappers) exactly once.

    ``st.cache_resource`` is Streamlit's recommended mechanism for
    singleton, non-serializable objects like loaded ML models: unlike
    ``st.session_state``, the cached object is shared across *every* rerun
    and *every* browser session in this server process, so Qwen2.5-VL and
    BGE-M3 are each downloaded/loaded into memory at most once no matter how
    many times the script reruns or how many users connect.
    """
    return DocumentIntelligencePipeline()


if "result" not in st.session_state:
    st.session_state.result: PipelineResult | None = None
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "processing_stage" not in st.session_state:
    st.session_state.processing_stage = None
if "is_processing" not in st.session_state:
    st.session_state.is_processing = False
if "queue" not in st.session_state:
    st.session_state.queue: list[Path] = []
if "queued_names" not in st.session_state:
    # Tracks filenames already saved to the queue this session, so
    # re-running the script (e.g. from an unrelated widget interaction)
    # doesn't silently re-queue the same uploaded files again.
    st.session_state.queued_names: set[str] = set()

STAGES = ["Uploading", "Parsing", "OCR", "Vision Analysis", "Chunking", "Embedding", "Completed"]


def run_pipeline(file_path: Path, container) -> None:
    """Process one document through the full pipeline with a live progress bar."""
    progress_bar = container.progress(0.0, text="Starting...")
    status_placeholder = container.empty()

    def progress_cb(stage: str, frac: float) -> None:
        st.session_state.processing_stage = stage
        progress_bar.progress(min(frac, 1.0), text=f"{stage} ({int(frac * 100)}%)")
        status_placeholder.info(f"Status: **{stage}**")

    try:
        pipeline = get_pipeline()
        result = pipeline.process(file_path, progress_cb=progress_cb)
        st.session_state.result = result
        st.session_state.qa_history = []
        progress_bar.progress(1.0, text="Completed")
        status_placeholder.success(f"'{file_path.name}' processed.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline failed")
        status_placeholder.error(f"Processing failed for '{file_path.name}': {exc}")


def drain_queue() -> None:
    """Process every queued document strictly one at a time.

    Runs inside a single Streamlit script execution (triggered by the
    "Process Document(s)" button), so the whole queue is drained in one go
    rather than requiring the user to click through each file. Because
    ``pipeline.process()`` itself is guarded by the pipeline's internal lock
    (see pipeline.py), this is also safe if another browser session tries to
    process something concurrently -- that session's call simply blocks
    until this one finishes.
    """
    st.session_state.is_processing = True
    try:
        while st.session_state.queue:
            next_path = st.session_state.queue.pop(0)
            remaining = len(st.session_state.queue)
            with st.container(border=True):
                st.write(
                    f"**Processing: {next_path.name}**"
                    + (f"  ({remaining} more queued)" if remaining else "")
                )
                run_pipeline(next_path, st.container())
    finally:
        st.session_state.is_processing = False


# --------------------------------------------------------------------------
# Title
# --------------------------------------------------------------------------
st.title("\U0001F4C4 Multimodal Document Intelligence Engine")
st.caption("Upload a PDF -> parse, OCR, understand diagrams, embed, and chat with your document.")

left_col, center_col, right_col = st.columns([1.1, 2.1, 1.6], gap="large")

# --------------------------------------------------------------------------
# LEFT PANEL — Upload + stats + status
# --------------------------------------------------------------------------
with left_col:
    st.subheader("\U0001F4E4 Upload")
    uploaded_files = st.file_uploader(
        "Choose PDF document(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple files -- they'll be queued and "
        "processed one at a time (only one document is ever processed at "
        "once, to avoid overloading the CPU/GPU).",
    )

    is_busy = st.session_state.is_processing
    if uploaded_files:
        if st.button(
            "Process Document(s)",
            type="primary",
            width="stretch",
            disabled=is_busy,
        ):
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                # Skip files already queued this session (Streamlit reruns
                # the whole script on every interaction, so without this
                # guard the same selection would be re-queued repeatedly).
                if uf.name in st.session_state.queued_names:
                    continue
                save_path = UPLOADS_DIR / safe_filename(uf.name)
                with open(save_path, "wb") as f:
                    f.write(uf.getbuffer())
                st.session_state.queue.append(save_path)
                st.session_state.queued_names.add(uf.name)

    if is_busy:
        st.caption(
            "A document is already being processed (this can take several "
            "minutes) — please wait for it to finish."
        )
    elif st.session_state.queue:
        queued = ", ".join(p.name for p in st.session_state.queue)
        st.caption(f"Queued and waiting: {queued}")

    # Drain the queue (processes strictly one document at a time). Runs
    # after the button/queue-population logic above so newly-added files
    # are picked up immediately in the same script execution.
    if st.session_state.queue and not st.session_state.is_processing:
        drain_queue()

    st.divider()
    st.subheader("\U0001F4CA Document Stats")

    result = st.session_state.result
    if result is not None:
        m = result.metadata
        st.metric("Filename", m.filename)
        c1, c2 = st.columns(2)
        c1.metric("Pages", m.num_pages)
        c2.metric("Language", m.language)
        c3, c4 = st.columns(2)
        c3.metric("Images", m.num_images)
        c4.metric("Diagrams", m.num_diagrams)
        st.metric("Document Type", "Digital PDF" if m.is_digital else "Scanned PDF")
        st.success("Status: Completed")
    else:
        st.info("No document processed yet. Upload a PDF and click **Process Document**.")

# --------------------------------------------------------------------------
# CENTER PANEL — Preview / Text / Images / Diagrams / Metadata
# --------------------------------------------------------------------------
with center_col:
    st.subheader("\U0001F4D6 Document Explorer")

    if result is None:
        st.info("Nothing to show yet — process a document first.")
    else:
        tabs = st.tabs(
            ["Preview", "Extracted Text", "Image Gallery", "Diagram Explanations", "Metadata"]
        )

        # Preview tab
        with tabs[0]:
            st.write(f"**{result.parsed.doc_metadata.get('title', result.filename)}**")
            st.write(f"{result.metadata.num_pages} pages | {len(result.chunks)} chunks indexed")
            preview_text = result.fused.combined_content[:3000]
            st.text_area("Combined content preview", preview_text, height=400)

        # Extracted text tab
        with tabs[1]:
            page_numbers = [p.page_number for p in result.parsed.pages]
            if page_numbers:
                selected_page = st.selectbox("Select page", page_numbers)
                page = next(p for p in result.parsed.pages if p.page_number == selected_page)
                st.text_area("Page text", page.text or "(no extractable text on this page)", height=350)
            else:
                st.write("No pages found.")

        # Image gallery tab
        with tabs[2]:
            if not result.classified_images:
                st.write("No images were extracted from this document.")
            else:
                cols = st.columns(3)
                for i, img in enumerate(result.classified_images):
                    with cols[i % 3]:
                        try:
                            st.image(
                                img.saved_path,
                                caption=f"Page {img.page_number} {'(diagram)' if img.is_diagram else ''}",
                                width="stretch",
                            )
                        except Exception:  # noqa: BLE001
                            st.write(f"Image unavailable: {img.image_id}")

        # Diagram explanations tab
        with tabs[3]:
            if not result.diagram_explanations:
                st.write("No diagrams were detected/explained in this document.")
            else:
                for d in result.diagram_explanations:
                    with st.expander(f"Page {d.page_number} — {d.image_id}"):
                        try:
                            st.image(d.saved_path, width="stretch")
                        except Exception:  # noqa: BLE001
                            pass
                        st.write(d.explanation)

        # Metadata tab
        with tabs[4]:
            st.json(result.metadata.to_dict())
            st.write("**Output files:**")
            for name, path in result.output_paths.items():
                st.code(f"{name}: {path}", language=None)

# --------------------------------------------------------------------------
# RIGHT PANEL — QA / Search / Summary
# --------------------------------------------------------------------------
with right_col:
    st.subheader("\U0001F916 Ask Your Document")

    if result is None:
        st.info("Process a document to enable QA, search, and summarization.")
    else:
        qa_tab, search_tab, summary_tab = st.tabs(["Question Answering", "Search", "Summary"])

        # ---- Question Answering ----
        with qa_tab:
            question = st.text_input("Ask a question about the document", key="qa_input")
            if st.button("Ask", key="ask_btn") and question.strip():
                with st.spinner("Retrieving context and generating answer..."):
                    qa_result = result.qa_engine.answer(question)
                st.session_state.qa_history.insert(0, qa_result)

            for qa in st.session_state.qa_history:
                with st.container(border=True):
                    st.markdown(f"**Q: {qa.question}**")
                    st.write(qa.answer)
                    if qa.referenced_pages:
                        st.caption(f"Referenced pages: {qa.referenced_pages}")
                    if qa.similarity_scores:
                        st.caption(
                            "Similarity scores: "
                            + ", ".join(f"{s:.3f}" for s in qa.similarity_scores)
                        )

        # ---- Semantic Search ----
        with search_tab:
            query = st.text_input("Search the document", key="search_input")
            if st.button("Search", key="search_btn") and query.strip():
                with st.spinner("Searching..."):
                    hits = result.search_engine.search(query)
                if not hits:
                    st.warning("No results found.")
                for hit in hits:
                    with st.container(border=True):
                        st.markdown(f"**Page {hit.page_number}** — similarity `{hit.similarity:.3f}`")
                        st.write(hit.preview)

        # ---- Summary ----
        with summary_tab:
            if st.button("Generate Summary", key="summary_btn"):
                with st.spinner("Summarizing document..."):
                    title = result.parsed.doc_metadata.get("title", result.filename)
                    summary = result.summarize_engine.summarize(title, result.fused)
                st.session_state.summary = summary

            summary = st.session_state.get("summary")
            if summary is not None:
                st.markdown("### Executive Summary")
                st.write(summary.executive_summary or "N/A")

                st.markdown("### Key Topics")
                for topic in summary.key_topics or ["N/A"]:
                    st.write(f"- {topic}")

                st.markdown("### Important Concepts")
                for concept in summary.important_concepts or ["N/A"]:
                    st.write(f"- {concept}")

                st.markdown("### Important Diagrams")
                for diagram in summary.important_diagrams or ["N/A"]:
                    st.write(f"- {diagram}")

                with st.expander("Raw model output"):
                    st.text(summary.raw_summary)

st.divider()
st.caption(
    "Multimodal Document Intelligence Engine — MVP prototype. "
    "PyMuPDF + DocTR + Qwen2.5-VL + BGE-M3 + FAISS."
)
