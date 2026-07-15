# Multimodal Document Intelligence Engine (MVP)

A functional AI prototype demonstrating a complete multimodal document
understanding pipeline: parse → OCR → vision-explain diagrams → fuse →
chunk → embed → index → search / QA / summarize.

## Architecture

```
document_ai/
    app.py                  Streamlit dashboard (entry point)
    pipeline.py             UI-agnostic orchestrator wiring every stage
    config.py                Central settings (model names, paths, chunk size...)

    ingestion/
        parser.py            PyMuPDF: text, metadata, embedded images, digital-vs-scanned detection
        doctr_ocr.py          DocTR OCR wrapper (lazy-loaded, graceful fallback)
        image_extractor.py    Filters/classifies images as diagram-worthy, persists to disk
        metadata.py            Builds the DocumentMetadata record (language, counts, etc.)

    vision/
        qwen_vl.py            Qwen2.5-VL wrapper: diagram explanation, QA, summarization
        prompts.py             All prompt templates

    fusion/
        combine.py             Merges text + OCR + diagram explanations per page

    embedding/
        chunker.py              Page-aware sliding-window chunker with de-duplication
        embedder.py              BGE-M3 embeddings (FlagEmbedding -> sentence-transformers -> hashing fallback)

    retrieval/
        vector_store.py         FAISS IndexFlatIP wrapper (numpy fallback if FAISS missing)
        search.py                 Semantic search
        qa.py                      RAG question answering
        summarize.py               Structured document summarization

    utils/helpers.py            Logging, IDs, JSON I/O, timing decorator

    uploads/  outputs/  vectors/   Runtime data directories (auto-created)
```

## Setup

**Windows (recommended path — avoids filling up C:):**

```powershell
# From inside the activated venv, in the project folder:
.\setup_env.ps1
```

This redirects both pip's download cache and every Hugging Face cache to
`D:\hf_cache` (and `D:\pip_cache`) before installing anything, and installs
the CPU-only build of torch (~200MB) instead of the much larger default
CUDA build (~2-3GB), since `requirements.txt` now points at PyTorch's CPU
wheel index via `--extra-index-url`. If you do have an NVIDIA GPU and want
GPU acceleration, edit `requirements.txt` to remove the
`--extra-index-url https://download.pytorch.org/whl/cpu` line first.

**Manual / other platforms:**

```bash
pip install -r requirements.txt
```

Notes:
- `python-doctr`, `transformers`/`torch` (Qwen2.5-VL), and `FlagEmbedding`
  (BGE-M3) are heavy, optional-at-runtime dependencies. Every wrapper in
  this codebase (`DocTROCR`, `QwenVLEngine`, `BGEEmbedder`) lazily loads its
  model and **gracefully falls back** to a clearly-labeled heuristic if the
  model/weights aren't available, so the full pipeline (upload → search →
  QA → summary) is always exercisable end to end, even before you've
  downloaded multi-gigabyte model weights.
- **If your logs show `No module named 'torch'` everywhere**, that's not a
  bug — it means torch isn't installed yet in the active venv, so every
  stage is silently using its fallback (hashing embeddings instead of
  BGE-M3, extractive snippets instead of Qwen2.5-VL answers, no OCR). Run
  `setup_env.ps1` (or `pip install -r requirements.txt`) inside the same
  venv you use to `streamlit run app.py`, then restart Streamlit.
- The project defaults to `Qwen/Qwen2.5-VL-3B-Instruct` (not the 7B
  variant) to keep the download and RAM/VRAM footprint smaller. Change
  `qwen_model_name` in `config.py` if you want a larger/smaller model.
- **UPDATE — the "dies silently while loading weights" crash was actually
  CPU RAM exhaustion, not a GPU issue.** `debug_gpu_load.py` confirmed
  `torch.cuda.is_available()` was `False` on the affected machine (the
  installed torch build was CPU-only), so that crash never touched the
  GPU at all — it was happening in the plain CPU loading path. The real
  cause: loading the 3B model in `float32` needs roughly 12-15GB of RAM
  just for the weights, and the machine was already at 63-75% of 16GB RAM
  from other running apps, so Windows silently killed the process once
  memory ran out — indistinguishable from a native crash without digging
  in. **Fix applied**: CPU loading now uses `bfloat16` instead of
  `float32` (`vision/qwen_vl.py`), roughly halving the RAM needed for
  weights to ~7GB, which fits comfortably. `pixel_values` and other
  floating-point model inputs are now explicitly cast to match
  (`inputs.to(device, dtype=self._dtype)`), since a bfloat16 model with
  float32 inputs would otherwise raise a dtype-mismatch error during the
  forward pass.
- **GPU usage: confirmed working, now the default.** `config.py` defaults
  to `qwen_device = "auto"`. `debug_gpu_load.py` proved end-to-end on the
  reference machine (RTX 2050, 4GB VRAM): CUDA visible to torch, a basic
  matmul, bitsandbytes import, an actual 4-bit quantized model load
  (~2GB VRAM), and a real test generation all succeeded. Requires
  CUDA-enabled torch (`requirements.txt` now defaults to the `cu128` wheel
  index, not CPU-only) -- if `torch.cuda.is_available()` is `False` for
  you, re-run `pip install -r requirements.txt` to make sure you have the
  CUDA build, not the CPU-only one. Fall back to `qwen_device = "cpu"` only
  if `debug_gpu_load.py` itself fails on your machine.
- **BGE-M3 embedding device/precision, fixed to follow GPU usage properly.**
  `embedding/embedder.py` previously passed no device argument at all to
  either backend library (`FlagEmbedding` or `sentence-transformers`),
  leaving device selection entirely to each library's own auto-detection --
  uncoordinated with Qwen2.5-VL's device choice. It also hardcoded
  `use_fp16=False` unconditionally, forcing slower fp32 computation even
  when a GPU was available. Both are now fixed: device selection follows
  `qwen_device` (so embeddings and the VLM make the same CPU/GPU choice
  deliberately, not by accident), and fp16 is enabled automatically when
  running on GPU. **Trade-off worth knowing**: Qwen2.5-VL stays resident in
  VRAM for the app's lifetime, so if both end up on GPU their memory
  footprints add together (~2GB Qwen 4-bit + ~1.2GB BGE-M3 fp16, on a 4GB
  card) even though they run at different pipeline stages. This is
  expected to fit but hasn't been measured with a real multi-page,
  multi-diagram document yet -- watch VRAM usage (`nvidia-smi`) during the
  embedding stage specifically to confirm before relying on it.
- Images/diagrams are downscaled (`max_image_dimension`, default 768px,
  aspect ratio preserved) before being sent to Qwen2.5-VL. Vision
  transformers scale their token count with resolution, so this alone is a
  large speed/memory win regardless of CPU or GPU.
- **CPU-only performance caps** (relevant if you set `qwen_device = "cpu"`):
  generating a single diagram explanation can take 1-5+ minutes and pins
  all available CPU cores while it runs, which can make the whole machine
  feel laggy for an image-heavy PDF. To keep this bounded, `config.py`
  caps
  `max_diagrams_to_explain` (default 6) and `max_images_to_ocr` (default
  10) per document — diagrams/images beyond the cap are still shown in the
  gallery, just without a generated explanation/OCR text. Raise these caps
  if you have a GPU or don't mind longer waits. `hf_env.py` also scales
  `OMP_NUM_THREADS`/`MKL_NUM_THREADS` to (CPU count − 1) rather than a
  fixed number, so at least one core stays free for the OS/UI.
- **Concurrency**: the pipeline's heavy model calls are shared across every
  browser session (via `st.cache_resource`) and protected by a lock, so two
  people (or two tabs) processing documents at once are serialized rather
  than doubling CPU load by running concurrently. The "Process Document"
  button also disables itself while a run is in progress in that session.
- For real semantic embeddings, install `FlagEmbedding` (preferred, native
  BGE-M3 support) or `sentence-transformers` (both are already in
  `requirements.txt`).

## Run

```bash
streamlit run app.py
```

Then in the browser:
1. **Left panel** — upload a PDF, click "Process Document", watch the live
   status: Uploading → Parsing → OCR → Vision Analysis → Chunking →
   Embedding → Completed.
2. **Center panel** — browse the Preview, per-page Extracted Text, Image
   Gallery, Diagram Explanations, and raw Metadata.
3. **Right panel** — ask grounded questions (Question Answering), run
   Semantic Search, or generate a structured Summary (Executive Summary,
   Key Topics, Important Concepts, Important Diagrams).

## Outputs

Every processed document writes these files to `outputs/`:

| File | Contents |
|---|---|
| `<doc>_document.json` | metadata + text + ocr_text + diagram_explanations + combined_content + chunks |
| `<doc>_combined_content.txt` | fully fused, page-tagged text used for chunking |
| `<doc>_metadata.json` | filename, page count, language, image/diagram counts |
| `<doc>_diagram_explanations.json` | per-image Qwen2.5-VL explanations |
| `outputs/images/` | persisted extracted images used by the gallery |
| `vectors/<doc>.pkl` | persisted FAISS chunks + embeddings for reloading a session |

## Extending toward production

This MVP is intentionally a single Streamlit process with in-memory /
pickle-persisted FAISS. `pipeline.py` has no Streamlit imports, so the next
step is straightforward: wrap `DocumentIntelligencePipeline` in a FastAPI
service, swap the pickle-based `VectorStore` for a managed vector DB (e.g.
Qdrant), and move `uploads/` / `outputs/` to object storage.

## Troubleshooting

**Using a GPU (e.g. NVIDIA RTX 2050) — confirmed working, now the default:**

This project defaults to GPU acceleration (`config.py`: `qwen_device =
"auto"`, `requirements.txt`: CUDA torch wheel index) as of this version.
Earlier in development, a crash was seen where the process silently died
partway through loading weights (~98%), and was initially (wrongly)
assumed to be GPU-related. `debug_gpu_load.py` proved that crash actually
happened on a CPU-only torch build with `torch.cuda.is_available()=False`
-- the real cause was CPU RAM exhaustion from loading in `float32` (fixed
via `bfloat16`, see `vision/qwen_vl.py`). A separate, later run of
`debug_gpu_load.py` -- this time with CUDA-enabled torch actually
installed -- confirmed the GPU path itself works end-to-end: CUDA visible,
a basic matmul, `bitsandbytes` import, an actual 4-bit quantized model load
(~2GB VRAM on a 4GB card), and a real test generation all succeeded.

If you need to install/reinstall the CUDA build (e.g. `pip list` shows
`torch==...+cpu`):

```powershell
pip uninstall torch torchvision -y
pip install -r requirements.txt
```

`requirements.txt` already points at the `cu128` wheel index by default,
so this alone should give you a CUDA-enabled install matching `config.py`'s
`qwen_device = "auto"`. Verify with:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Expect something like `2.x.x+cu128 True`. If it prints `False`, the CPU
wheel was installed instead -- re-check the `--extra-index-url` line in
`requirements.txt` and reinstall.

`qwen_device = "auto"` tries `bitsandbytes` 4-bit quantization first (the
confirmed-working path), falling back to `accelerate`'s
`device_map="auto"` (splitting Qwen2.5-VL's layers between GPU VRAM and
system RAM via `gpu_max_memory_gib` / `cpu_max_memory_gib`) if
quantization isn't available, and to CPU entirely if no GPU is found. **If
you ever see the process die silently while loading weights again**, don't
assume it's the GPU -- re-run `debug_gpu_load.py` first to isolate the real
cause the way we did here, since the two crashes we've actually seen on
this project turned out to have completely different root causes despite
looking identical from the outside. Set `qwen_device = "cpu"` in
`config.py` only if `debug_gpu_load.py` itself fails.

**Processing multiple documents:**

The uploader now accepts multiple PDFs at once. They're queued and
processed strictly one at a time (never concurrently) -- both within a
session and across browser tabs/sessions, since the underlying model
instances are shared and guarded by an internal lock. The "Process
Document(s)" button is disabled while something is processing, and the
sidebar shows what's still queued.

**`streamlit run app.py` appears to hang / prints nothing / Ctrl+C doesn't
stop it:**

If your venv (`.venv`) lives *inside* the project folder (e.g.
`D:\document_ai\.venv`), Streamlit's file watcher will try to recursively
scan the entire project directory for changes on startup -- including every
file under `.venv\Lib\site-packages`, which is tens of thousands of files
once torch/transformers/faiss/opencv/onnx are installed. On Windows this
scan can take a very long time and looks exactly like a frozen terminal;
`Ctrl+C` often won't respond until the scan finishes, since it's stuck in a
tight file-system loop rather than in interruptible Python bytecode.

This project ships a `.streamlit/config.toml` with `fileWatcherType = "none"`
to disable that watcher entirely, which should make this a non-issue going
forward (re-run `streamlit run app.py` manually after code changes instead
of relying on hot-reload).

**If a run is already stuck right now and `Ctrl+C` isn't responding:**

```powershell
# Open a NEW PowerShell window (don't touch the stuck one), then:
Get-Process python | Stop-Process -Force
```

or use Task Manager -> find `python.exe` (the one using CPU/memory) ->
End Task.

**PowerShell won't run `setup_env.ps1` ("not digitally signed" /
"cannot be loaded"):**

You likely don't need it anymore if `pip list` already shows torch,
transformers, streamlit, etc. installed -- just run `streamlit run app.py`
directly. If you do need to (re-)run it, either:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\setup_env.ps1
```

or avoid PowerShell's execution policy entirely with the bundled batch file:

```powershell
setup_env.bat
```
