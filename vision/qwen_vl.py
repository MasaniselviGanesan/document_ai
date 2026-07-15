"""
vision/qwen_vl.py
==================
Wrapper around Qwen2.5-VL used for three jobs in the pipeline:

    1. Explaining extracted diagrams/images (vision + language)
    2. Answering questions grounded in retrieved text chunks (language only)
    3. Producing structured document summaries (language only)

The model is loaded lazily via transformers on first use. If the model
weights or GPU/transformers stack are not available in the current
environment (e.g. an offline sandbox), the wrapper transparently falls back
to a deterministic, clearly-labeled heuristic response so the rest of the
application (UI, retrieval, chunking, FAISS) remains fully testable without
requiring multi-gigabyte model downloads.
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from config import settings
from utils.helpers import setup_logger, timed
from vision.prompts import (
    DIAGRAM_EXPLANATION_SYSTEM_PROMPT,
    QA_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
    build_diagram_prompt,
    build_qa_prompt,
    build_summary_prompt,
)

logger = setup_logger(__name__, settings.log_level)


class QwenVLEngine:
    """Lazily-loaded Qwen2.5-VL inference engine with graceful degradation."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.qwen_model_name
        self._model: Any = None
        self._processor: Any = None
        self._available = True
        self._device = "cpu"
        self._dtype: Any = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if not self._available:
            return False
        try:
            import torch

            # Belt-and-braces alongside the OMP_NUM_THREADS/MKL_NUM_THREADS
            # env vars set in hf_env.py: torch's own thread pool is
            # sometimes already initialized by the time those are read, so
            # set it explicitly too. Keeps CPU-side work (tokenization,
            # any CPU-offloaded layers, DocTR running concurrently) from
            # oversubscribing every core and dragging down the whole
            # system, which is what caused the "system lagging" symptom.
            torch.set_num_threads(4)
            from transformers import AutoProcessor

            logger.info(
                "Loading Qwen2.5-VL model '%s' (device=%s, cache_dir=%s)...",
                self.model_name,
                settings.qwen_device,
                settings.hf_cache_dir,
            )
            if settings.qwen_device == "cpu":
                self._device = "cpu"
            else:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            # Qwen2.5-VL requires the Qwen2_5_VLForConditionalGeneration class.
            # The visually-similar Qwen2VLForConditionalGeneration class is for
            # the *previous* generation (Qwen2-VL) and, while it may partially
            # load Qwen2.5-VL checkpoints on some transformers versions, it
            # silently mismatches config fields (e.g. the updated MRoPE
            # section config) and triggers "unexpected/missing keys"
            # warnings on load. We try the correct class first and only fall
            # back to the older class for pinned/older transformers installs
            # that predate the Qwen2.5-VL integration.
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as _QwenModelClass
            except ImportError:
                logger.warning(
                    "transformers version does not expose "
                    "Qwen2_5_VLForConditionalGeneration (requires >=4.49). "
                    "Falling back to Qwen2VLForConditionalGeneration, which "
                    "may emit key-mismatch warnings for Qwen2.5-VL "
                    "checkpoints. Upgrade transformers to silence this."
                )
                from transformers import Qwen2VLForConditionalGeneration as _QwenModelClass

            if self._device == "cpu":
                # For CPU-only inference, load the model directly rather than
                # routing through accelerate's device_map dispatch/offload
                # machinery (device_map="cpu"). That path is meant for
                # multi-device/offloaded loading and is unnecessary overhead
                # here; low_cpu_mem_usage=True still keeps peak RAM during
                # loading down by streaming weights in rather than
                # materializing the full model twice.
                #
                # DTYPE: bfloat16, not float32. This was the actual root
                # cause of the "process dies silently around 98% while
                # loading weights" crash: debug_gpu_load.py confirmed
                # torch.cuda.is_available() is False on this machine (the
                # torch build here is CPU-only), so that crash was NEVER a
                # GPU/CUDA issue at all -- it was happening on this exact
                # CPU code path. A 3B-parameter model in float32 needs
                # roughly 12-15GB of RAM just for the weights; on a machine
                # already sitting at 63-75% of 16GB RAM from other apps
                # (Task Manager showed this), that reliably exhausts memory
                # and gets the process killed by Windows -- which looks
                # identical to a silent native crash. bfloat16 roughly
                # halves that to ~7GB, which fits comfortably. Modern torch
                # (>=1.10) supports bfloat16 CPU inference natively; it may
                # be marginally slower per-operation than float32 on CPUs
                # without native bf16 instructions, but avoiding an OOM
                # kill entirely is a far bigger win.
                self._model = _QwenModelClass.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    low_cpu_mem_usage=True,
                    cache_dir=settings.hf_cache_dir,
                )
                self._model.to("cpu")
                self._dtype = torch.bfloat16
            else:
                loaded = False

                # Attempt 1: 4-bit quantized, entirely on GPU. A 3B model at
                # 4-bit is roughly 1.5-2GB -- comfortably fits on a 4GB card
                # with room to spare for activations/KV cache, and is both
                # faster and more stable than splitting fp16 layers across
                # GPU+CPU (no PCIe transfer overhead per layer during
                # generation).
                if settings.qwen_use_4bit:
                    try:
                        from transformers import BitsAndBytesConfig

                        bnb_config = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                        )
                        logger.info("Attempting 4-bit quantized load on GPU (bitsandbytes)...")
                        self._model = _QwenModelClass.from_pretrained(
                            self.model_name,
                            quantization_config=bnb_config,
                            device_map={"": 0},
                            low_cpu_mem_usage=True,
                            cache_dir=settings.hf_cache_dir,
                        )
                        loaded = True
                        self._dtype = torch.float16
                        logger.info("Loaded Qwen2.5-VL 4-bit quantized, fully on GPU.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "4-bit GPU load unavailable (%s). Falling back to "
                            "fp16 GPU+CPU split via accelerate.",
                            exc,
                        )

                # Attempt 2 (fallback): fp16, split across GPU + CPU RAM via
                # accelerate's device_map="auto" + an explicit max_memory
                # budget, so a too-small GPU still gets used for as many
                # layers as fit rather than being ignored entirely.
                if not loaded:
                    max_memory = {
                        0: f"{settings.gpu_max_memory_gib}GiB",
                        "cpu": f"{settings.cpu_max_memory_gib}GiB",
                    }
                    logger.info("Splitting model across devices with max_memory=%s", max_memory)
                    self._model = _QwenModelClass.from_pretrained(
                        self.model_name,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        max_memory=max_memory,
                        low_cpu_mem_usage=True,
                        cache_dir=settings.hf_cache_dir,
                    )
                    self._dtype = torch.float16

            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                cache_dir=settings.hf_cache_dir,
            )
            logger.info("Qwen2.5-VL loaded on %s", self._device)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Qwen2.5-VL unavailable (%s). Falling back to heuristic "
                "text-only responses for vision/QA/summary tasks.",
                exc,
            )
            self._available = False
            return False

    # ------------------------------------------------------------------
    # Core generation primitives
    # ------------------------------------------------------------------
    @staticmethod
    def _resize_for_inference(image: Image.Image, max_dim: int) -> Image.Image:
        """Downscale an image so its longest side is at most ``max_dim`` px.

        Vision transformers (Qwen2.5-VL included) scale their vision-token
        count with input resolution, so this is one of the biggest single
        levers on both generation speed and memory use -- a full-resolution
        page render or embedded diagram can otherwise be several thousand
        pixels on a side for no real gain in diagram-understanding quality.
        Upscaling never happens (small images are left as-is).
        """
        w, h = image.size
        longest = max(w, h)
        if longest <= max_dim:
            return image
        scale = max_dim / float(longest)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return image.resize(new_size, Image.LANCZOS)

    def _generate_vision(
        self,
        image: Image.Image,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        """Run a real Qwen2.5-VL vision+text generation call."""
        image = self._resize_for_inference(image, settings.max_image_dimension)
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text_prompt], images=[image], return_tensors="pt"
        ).to(self._device, dtype=self._dtype)

        generated_ids = self._model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or settings.qwen_max_new_tokens,
            temperature=settings.qwen_temperature,
            do_sample=settings.qwen_temperature > 0,
        )
        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0].strip()

    def _generate_text(self, system_prompt: str, user_prompt: str) -> str:
        """Run a text-only Qwen2.5-VL generation call (no image)."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[text_prompt], return_tensors="pt").to(self._device)
        generated_ids = self._model.generate(
            **inputs,
            max_new_tokens=settings.qwen_max_new_tokens,
            temperature=settings.qwen_temperature,
            do_sample=settings.qwen_temperature > 0,
        )
        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0].strip()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @timed
    def explain_diagram(
        self, image: Image.Image, page_number: int, document_title: str
    ) -> str:
        """Generate a natural-language explanation of a diagram/chart/image."""
        user_prompt = build_diagram_prompt(page_number, document_title)

        if self._ensure_model():
            try:
                return self._generate_vision(
                    image,
                    DIAGRAM_EXPLANATION_SYSTEM_PROMPT,
                    user_prompt,
                    max_new_tokens=settings.qwen_diagram_max_new_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Qwen vision generation failed: %s", exc)

        return self._fallback_diagram_explanation(image, page_number)

    @timed
    def answer_question(self, question: str, context: str) -> str:
        """Answer a question grounded in retrieved context chunks."""
        user_prompt = build_qa_prompt(question, context)

        if self._ensure_model():
            try:
                return self._generate_text(QA_SYSTEM_PROMPT, user_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.error("Qwen QA generation failed: %s", exc)

        return self._fallback_answer(question, context)

    @timed
    def summarize(self, title: str, content: str) -> str:
        """Produce a structured summary of the full combined document content."""
        # Guard against extremely long inputs overflowing the context window.
        truncated = content[:12000]
        user_prompt = build_summary_prompt(title, truncated)

        if self._ensure_model():
            try:
                return self._generate_text(SUMMARY_SYSTEM_PROMPT, user_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.error("Qwen summarization failed: %s", exc)

        return self._fallback_summary(title, truncated)

    # ------------------------------------------------------------------
    # Fallback heuristics (used only when the real model is unavailable)
    # ------------------------------------------------------------------
    @staticmethod
    def _fallback_diagram_explanation(image: Image.Image, page_number: int) -> str:
        w, h = image.size
        aspect = "wide" if w > h * 1.3 else ("tall" if h > w * 1.3 else "square-ish")
        return (
            f"[fallback-mode] Visual on page {page_number}: a {aspect} image "
            f"({w}x{h}px). Qwen2.5-VL is not loaded in this environment, so "
            f"this is a placeholder description. Install `transformers` with "
            f"GPU support and valid model weights to get a real explanation."
        )

    @staticmethod
    def _fallback_answer(question: str, context: str) -> str:
        snippet = context[:500].replace("\n", " ")
        return (
            f"[fallback-mode] Qwen2.5-VL is not loaded, so this is a naive "
            f"extractive response rather than a generated answer.\n\n"
            f"Question: {question}\n"
            f"Most relevant retrieved snippet: \"{snippet}...\"\n\n"
            f"Please review the referenced pages below for the full context."
        )

    @staticmethod
    def _fallback_summary(title: str, content: str) -> str:
        words = content.split()
        preview = " ".join(words[:120])
        return (
            f"## Executive Summary\n"
            f"[fallback-mode] {title} could not be summarized by Qwen2.5-VL "
            f"because the model is not loaded in this environment. Below is "
            f"a raw preview instead:\n\n{preview}...\n\n"
            f"## Key Topics\n- (unavailable without the vision-language model)\n\n"
            f"## Important Concepts\n- (unavailable without the vision-language model)\n\n"
            f"## Important Diagrams\n- (unavailable without the vision-language model)\n"
        )
