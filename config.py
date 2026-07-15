"""
config.py
=========
Central configuration for the Multimodal Document Intelligence Engine.

All tunable parameters, model names, and directory paths live here so that
every module can import a single source of truth instead of hard-coding
values throughout the codebase.

IMPORTANT: ``hf_env`` is imported FIRST, before anything else in this file
(and therefore before anything else in the project, since every module
imports ``config`` before importing ``transformers``/``huggingface_hub``/
``torch``/``sentence_transformers``/``FlagEmbedding``). This guarantees the
Hugging Face cache environment variables are set before those libraries are
ever imported anywhere in the process. See ``hf_env.py`` for the full
explanation of why import order matters here.
"""

import hf_env  # noqa: F401  (side-effect import: must run before any HF import)

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Base directories
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
VECTORS_DIR = BASE_DIR / "vectors"
IMAGES_DIR = OUTPUTS_DIR / "images"

for _dir in (UPLOADS_DIR, OUTPUTS_DIR, VECTORS_DIR, IMAGES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    """Runtime configuration for the whole pipeline."""

    # ---- OCR ----
    doctr_det_arch: str = "db_resnet50"
    doctr_reco_arch: str = "crnn_vgg16_bn"
    ocr_min_image_size: int = 32  # px, skip tiny icons/bullets

    # ---- Hugging Face cache ----
    # All from_pretrained() calls across the project pass this explicitly as
    # cache_dir=, in addition to the environment variables already set by
    # hf_env.py (imported above). This is intentionally redundant: it means
    # correctness does not depend on env-var import order in any one module.
    hf_cache_dir: str = str(hf_env.get_hf_cache_dir())

    # ---- Vision-Language model ----
    # Using the 3B variant instead of 7B: much smaller download (~7GB vs ~16GB)
    # and lower VRAM/RAM footprint, at some cost to answer/explanation quality.
    # Override via config or an env-driven settings loader if you later want
    # to switch back to the 7B (or up to 72B) variant.
    qwen_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    # "cpu" forces CPU inference regardless of whether a CUDA GPU is present.
    # "auto" uses a CUDA GPU automatically when available.
    #
    # DEFAULT IS "auto" AS OF THIS VERSION. History: an earlier crash where
    # the whole Streamlit process silently died partway through loading
    # weights (~98%) was first assumed to be a GPU/CUDA issue, but
    # debug_gpu_load.py proved torch.cuda.is_available() was False on that
    # run (the torch build was CPU-only) -- the crash never touched the
    # GPU. Real cause: loading the 3B model in float32 needs ~12-15GB RAM
    # for weights alone, which exhausted available system RAM. Fixed via
    # bfloat16 CPU loading (see vision/qwen_vl.py). Separately, after
    # installing CUDA-enabled torch (cu128) and torchvision, a full
    # end-to-end debug_gpu_load.py run confirmed on this exact machine
    # (RTX 2050, 4GB VRAM): torch.cuda.is_available()=True, a basic CUDA
    # matmul succeeded, bitsandbytes imported cleanly, the actual 4-bit
    # quantized load (the same code path used in production here) loaded
    # successfully (~2GB VRAM), and a real test generation completed
    # correctly. GPU is therefore confirmed working, not experimental, on
    # this hardware -- hence "auto" is now the default. If this ever
    # regresses (e.g. after a driver/library update), re-run
    # debug_gpu_load.py to isolate the cause rather than assuming, and fall
    # back to "cpu" only if that script itself fails.
    qwen_device: str = "auto"
    # Upper bound on GPU VRAM (in GiB) accelerate is allowed to use when
    # splitting the model across GPU + CPU. Left with headroom below the
    # card's actual VRAM (e.g. a 4GB card -> 3.2GiB budget here) so the OS/
    # display/other apps aren't starved and inference doesn't OOM. Only
    # relevant if qwen_device is set to "auto".
    gpu_max_memory_gib: float = 3.2
    # Upper bound on *system RAM* accelerate is allowed to use for whichever
    # layers don't fit on the GPU.
    cpu_max_memory_gib: float = 10.0
    # Diagram explanations were previously reusing qwen_max_new_tokens (512)
    # for EVERY diagram. On CPU with a 3B model, 512 tokens of generation
    # can take several minutes per image; with a document containing 15
    # diagrams (like "Computer Vision Foundation (2).pdf" in testing) that
    # adds up to 30+ minutes and pins all CPU cores the whole time, which is
    # exactly the "stuck at 55% / system lagging" symptom. A short
    # explanation only needs ~120-150 tokens, so this is a huge speedup with
    # no real loss in usefulness.
    qwen_diagram_max_new_tokens: int = 120
    qwen_max_new_tokens: int = 400
    qwen_temperature: float = 0.2
    # Only used if qwen_device = "auto". Try loading Qwen2.5-VL 4-bit
    # quantized (via bitsandbytes) onto the GPU first when a CUDA device is
    # available. A 3B model in 4-bit is roughly 1.5-2GB, which comfortably
    # fits entirely on a small 4GB card in principle -- much faster and, in
    # theory, more stable than splitting fp16 layers between GPU and CPU
    # RAM. In practice this has been the source of a hard process crash on
    # at least one 4GB card (see qwen_device comment above); treat GPU mode
    # as experimental on small/older cards. Falls back automatically (see
    # vision/qwen_vl.py) to the fp16 GPU+CPU split
    # (gpu_max_memory_gib/cpu_max_memory_gib) if bitsandbytes isn't
    # installed or the quantized load raises a *catchable* Python error,
    # pure CPU if no GPU is present at all.
    qwen_use_4bit: bool = True
    # Diagrams/images are resized (longest side capped at this many pixels,
    # aspect ratio preserved) before being sent to Qwen2.5-VL. Vision
    # transformers scale their token count with image resolution, so this
    # is one of the single biggest levers on both speed and memory use --
    # full-resolution document scans/exports can otherwise be several
    # thousand pixels on a side for no real gain in diagram-understanding
    # quality.
    max_image_dimension: int = 768
    # Hard cap on how many diagrams get sent to Qwen2.5-VL per document, to
    # keep CPU-only processing time bounded regardless of how image-heavy a
    # PDF is. Diagrams beyond this cap are skipped (not explained) rather
    # than silently making "Vision Analysis" take an unbounded amount of
    # time. Raise this if you have a GPU or more patience.
    max_diagrams_to_explain: int = 6
    # Same rationale as max_diagrams_to_explain: DocTR OCR on CPU took
    # 3-27s per image in testing, so an image-heavy PDF can also turn the
    # OCR stage into several unbounded minutes. Cap it too.
    max_images_to_ocr: int = 10

    # ---- Embeddings ----
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_dim: int = 1024  # bge-m3 native dimension
    embedding_batch_size: int = 16
    # embedding/embedder.py's device selection follows qwen_device above
    # (cpu -> cpu, auto -> cuda if available). Previously the embedding
    # model had NO explicit device argument at all and was left to each
    # backend library's own auto-detection, uncoordinated with Qwen2.5-VL's
    # device choice -- risking both models silently landing on the same
    # GPU with neither aware of the other. Also previously hardcoded
    # use_fp16=False unconditionally (forcing fp32 even on GPU, a real
    # slowdown); now fp16 follows the resolved device. NOTE: Qwen2.5-VL
    # stays resident in VRAM for the app's lifetime (st.cache_resource
    # singleton), so if both end up on GPU their VRAM footprints add
    # together (~2GB Qwen 4-bit + ~1.2GB BGE-M3 fp16) even though they run
    # at different pipeline stages -- verify this fits with headroom on
    # your actual card rather than assuming it does.

    # ---- Chunking ----
    chunk_size: int = 800          # characters per chunk
    chunk_overlap: int = 150       # characters of overlap between chunks

    # ---- Retrieval ----
    top_k: int = 5

    # ---- FAISS ----
    faiss_index_type: str = "IndexFlatIP"  # cosine via normalized inner product

    # ---- Misc ----
    min_diagram_area_ratio: float = 0.01  # fraction of page area to count as "diagram"
    log_level: str = os.environ.get("DOCAI_LOG_LEVEL", "INFO")

    extra: dict = field(default_factory=dict)


settings = Settings()
