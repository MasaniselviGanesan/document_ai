"""
hf_env.py
=========
Single source of truth for redirecting ALL Hugging Face (and related ML
library) caches away from the default OS drive/user profile location
(e.g. ``C:\\Users\\USER\\.cache\\huggingface``) to a configurable cache
directory (default: ``D:\\hf_cache``).

WHY THIS FILE EXISTS AND MUST BE IMPORTED FIRST
------------------------------------------------
``huggingface_hub`` (and therefore ``transformers``, ``sentence-transformers``,
and ``FlagEmbedding``, which all sit on top of it) reads its cache-location
environment variables (``HF_HOME``, ``HF_HUB_CACHE``, etc.) **once**, at
*import time* of ``huggingface_hub.constants``. Setting these variables
after any of those libraries have already been imported has no effect for
the lifetime of the process, because the resolved paths are already baked
into module-level constants.

To guarantee correctness regardless of import order elsewhere in the
project, this module:

    1. Computes the cache directory (overridable via the ``HF_CACHE_DIR``
       environment variable, defaulting to ``D:\\hf_cache`` on Windows and
       ``~/hf_cache`` elsewhere).
    2. Sets every relevant environment variable *before* anything else in
       this module (or any importer of this module) touches ``transformers``
       or ``huggingface_hub``.
    3. Creates the target directories so the very first download doesn't
       fail on a missing path.

Every entry point of this application (``app.py``) and every module that
may end up importing a Hugging Face library (``vision/qwen_vl.py``,
``embedding/embedder.py``, ``ingestion/doctr_ocr.py``) imports this module
*first* -- before ``transformers``, ``huggingface_hub``, ``torch``,
``sentence_transformers``, or ``FlagEmbedding`` -- via ``config.py``, which
is always the first project-local import in every module (see the top of
``config.py``).

In addition to setting environment variables, every ``from_pretrained()``
call in this project also passes ``cache_dir=settings.hf_cache_dir``
explicitly (see ``vision/qwen_vl.py`` and ``embedding/embedder.py``). This
gives us two independent, redundant guarantees that no download can ever
land on ``C:``: correct env vars *and* an explicit ``cache_dir`` argument.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Resolve the target cache directory.
#
# Override at deploy time with, e.g.:
#     set HF_CACHE_DIR=D:\hf_cache          (Windows)
#     export HF_CACHE_DIR=/mnt/data/hf_cache (Linux/macOS)
#
# Defaults to D:\hf_cache on Windows (per this project's requirement) and to
# a home-relative folder on other platforms so the same code is portable to
# the Linux containers used for development/testing.
# --------------------------------------------------------------------------
_DEFAULT_WINDOWS_CACHE = r"D:\hf_cache"
_DEFAULT_OTHER_CACHE = str(Path.home() / "hf_cache")

_default_cache = _DEFAULT_WINDOWS_CACHE if os.name == "nt" else _DEFAULT_OTHER_CACHE
HF_CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", _default_cache))

# Sub-directories for each library so everything stays organized under one
# root, while still being fully isolated from C:\Users\<user>\.cache.
_HF_HUB_DIR = HF_CACHE_DIR / "hub"
_TRANSFORMERS_DIR = HF_CACHE_DIR / "transformers"
_SENTENCE_TRANSFORMERS_DIR = HF_CACHE_DIR / "sentence_transformers"
_TORCH_DIR = HF_CACHE_DIR / "torch"
_DATASETS_DIR = HF_CACHE_DIR / "datasets"

for _dir in (
    HF_CACHE_DIR,
    _HF_HUB_DIR,
    _TRANSFORMERS_DIR,
    _SENTENCE_TRANSFORMERS_DIR,
    _TORCH_DIR,
    _DATASETS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Set every environment variable consulted by huggingface_hub / transformers
# / sentence-transformers / FlagEmbedding / torch, BEFORE those libraries are
# ever imported anywhere in the process.
#
# `setdefault` is used so an operator can still override any single value
# via the real OS environment without editing code, while guaranteeing a
# safe, C:-free default in every other case.
# --------------------------------------------------------------------------

# huggingface_hub (modern, canonical variables)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(_HF_HUB_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_HF_HUB_DIR))  # legacy alias

# transformers (legacy variable, still read by some code paths/older pins)
os.environ.setdefault("TRANSFORMERS_CACHE", str(_TRANSFORMERS_DIR))

# datasets (in case anything in the pipeline pulls in HF datasets later)
os.environ.setdefault("HF_DATASETS_CACHE", str(_DATASETS_DIR))

# sentence-transformers (used by embedding/embedder.py as a fallback backend)
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(_SENTENCE_TRANSFORMERS_DIR))

# torch hub (python-doctr and some torchvision-based weights use this)
os.environ.setdefault("TORCH_HOME", str(_TORCH_DIR))

# --------------------------------------------------------------------------
# Disable hf_xet's parallel accelerated downloader.
#
# huggingface_hub uses the `hf_xet` package (if installed) to download large
# files via many concurrent connections/threads for speed. On a Windows
# machine that's already under memory/handle pressure (e.g. running a 3B
# vision-language model), this has been observed to exhaust OS resources
# entirely: "thread 'hf-xet-0' panicked ... unexpected error when polling
# the I/O driver: Os { code: 1450, ... Insufficient system resources ... }".
# Falling back to the plain (single-connection, slightly slower but far
# more stable) HTTP downloader avoids this crash.
# --------------------------------------------------------------------------
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# python-doctr: its own cache dir (used for both its native mirror weights
# and its huggingface_hub-backed "hf-hub" pretrained backend).
_DOCTR_DIR = HF_CACHE_DIR / "doctr"
_DOCTR_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DOCTR_CACHE_DIR", str(_DOCTR_DIR))

# Quality-of-life: fully-offline installs (Windows + no symlink privileges)
# fail noisily with confusing warnings about symlinks. Disable that warning
# since we are not relying on symlinks for correctness.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------
# Windows-specific native crash fix: duplicate OpenMP runtime.
#
# torch, numpy (MKL builds), and faiss-cpu each bundle their own copy of the
# Intel OpenMP runtime (libiomp5md.dll) on Windows. When more than one gets
# loaded into the same process, the result is not a clean Python exception --
# it's a native access violation ("python.exe - Application Error: The
# instruction at 0x... referenced memory at 0x.... The memory could not be
# written"), typically surfacing while the model's weights are being loaded
# into tensors (i.e. exactly the point at which multiple libraries first
# touch OpenMP-parallelized code at once).
#
# KMP_DUPLICATE_LIB_OK=TRUE tells Intel's OpenMP runtime to tolerate multiple
# copies being loaded instead of crashing. This is the standard, widely-used
# workaround (also what conda-forge/PyTorch's own troubleshooting docs
# recommend) for this exact crash signature on Windows.
# --------------------------------------------------------------------------
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Also cap the number of OpenMP/MKL threads torch will spawn. Beyond
# avoiding the crash above, uncontrolled thread counts on CPU-only inference
# can themselves destabilize low-RAM Windows machines during model loading;
# a conservative default still gives good CPU inference throughput.
#
# IMPORTANT: this is scaled to the machine rather than a flat "4". A fixed
# value of 4 is fine on an 8+ core desktop but is *100% of the cores* on a
# 4-core laptop -- which starves the OS/UI of any CPU time during
# inference and is exactly what makes the whole system feel frozen/laggy
# while Qwen2.5-VL is generating. Leaving at least one core free keeps the
# rest of the machine (including Streamlit's own UI thread) responsive.
_cpu_count = os.cpu_count() or 4
_inference_threads = max(1, _cpu_count - 1)
os.environ.setdefault("OMP_NUM_THREADS", str(_inference_threads))
os.environ.setdefault("MKL_NUM_THREADS", str(_inference_threads))

# --------------------------------------------------------------------------
# Disable hf_xet's accelerated download path.
#
# `hf_xet` (installed automatically as a fast-transfer backend by recent
# huggingface_hub versions) downloads large files using many concurrent
# Rust-managed threads/connections. On a machine that's already under
# memory/handle pressure (e.g. mid-way through loading Qwen2.5-VL), this can
# exhaust Windows' handle/thread quota and crash with something like:
#     "unexpected error when polling the I/O driver: Os { code: 1450, ...
#      message: 'Insufficient system resources...' }"
# Setting HF_HUB_DISABLE_XET=1 makes huggingface_hub fall back to its
# ordinary single-connection HTTP downloader instead -- slower per-file, but
# far more stable on a resource-constrained machine, and it still respects
# every cache_dir setting above.
# --------------------------------------------------------------------------
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def get_hf_cache_dir() -> Path:
    """Return the resolved Hugging Face cache directory as a ``Path``.

    Importing this module already has the side effect of configuring every
    relevant environment variable; this getter exists so callers that need
    to pass ``cache_dir=`` explicitly to ``from_pretrained()`` (belt-and-
    braces redundancy, see module docstring) have a single canonical value
    to use.
    """
    return HF_CACHE_DIR
