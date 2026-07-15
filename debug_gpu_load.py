"""
debug_gpu_load.py
==================
Standalone diagnostic script -- NOT part of the app -- to isolate exactly
where/why Qwen2.5-VL crashes when loading onto the GPU.

WHY A SEPARATE SCRIPT: running this outside Streamlit removes an entire
layer (Streamlit's own process/thread model, the file watcher, the
progress-bar callbacks) from the picture, so whatever happens here is
purely about torch + CUDA + bitsandbytes + this specific GPU/driver. It also
prints a timestamped checkpoint after every step and flushes immediately,
so even if the process dies with zero traceback, you'll know exactly which
line it died on from the last checkpoint printed.

HOW TO USE:

1. Open TWO terminals (both with the venv activated in the project folder).

2. In terminal 1, start a live GPU monitor:
       nvidia-smi -l 1
   Leave this running. Watch "Memory-Usage" and "GPU-Util" as terminal 2
   runs. If memory climbs steadily then the process disappears right as it
   nears 4096MiB, that's a VRAM overflow. If GPU-Util never moves and it
   still dies, that points elsewhere (driver/DLL issue).

3. In terminal 2, run:
       python debug_gpu_load.py
   Watch which CHECKPOINT line is the last one printed before it dies.

4. Right after it dies, open Windows Event Viewer:
       Win+R -> eventvwr.msc -> Windows Logs -> Application
   Look for the most recent red "Error" entry around the time of the crash
   (source is often "Application Error" or "nvlddmkm" or similar). Note:
       - The "Faulting module" field -- e.g. nvcuda.dll, cudart64_*.dll,
         a bitsandbytes .pyd file, or python313.dll -- tells us which
         layer actually crashed.
       - The Exception code -- e.g. 0xc0000005 (access violation, matches
         what you saw) vs anything CUDA-specific.
   Also check Windows Logs -> System for any "Display driver nvlddmkm
   stopped responding and has successfully recovered" event around the
   same timestamp -- that specific message means TDR (driver timeout)
   killed it, which points at a driver-level timeout rather than plain
   out-of-memory.

Report back: which CHECKPOINT was last printed, what nvidia-smi showed at
that moment, and whatever Event Viewer shows for that timestamp -- that's
enough to pin down the real cause.
"""

from __future__ import annotations

import sys
import time


def checkpoint(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] CHECKPOINT: {msg}", flush=True)


def main() -> None:
    checkpoint("script started")

    import torch

    checkpoint(f"torch imported, version={torch.__version__}")
    checkpoint(f"torch.version.cuda={torch.version.cuda}")
    checkpoint(f"torch.cuda.is_available()={torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print(
            "\ntorch.cuda.is_available() is False -- torch cannot see your "
            "GPU at all (most likely you still have the CPU-only torch "
            "build installed, or the NVIDIA driver/CUDA install is broken). "
            "Nothing below this point will use the GPU. Run:\n"
            "    python -c \"import torch; print(torch.__version__)\"\n"
            "If it ends in '+cpu', that's why -- see requirements.txt for "
            "the CUDA wheel index to switch to.\n"
        )
        sys.exit(1)

    checkpoint(f"device name: {torch.cuda.get_device_name(0)}")
    checkpoint(
        f"total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    )

    # Step 1: allocate a small dummy tensor on the GPU. If this alone fails
    # or crashes, the problem is torch<->CUDA<->driver, before Qwen/
    # bitsandbytes are even involved.
    checkpoint("allocating a small test tensor on cuda:0...")
    x = torch.randn(1000, 1000, device="cuda:0")
    y = x @ x
    torch.cuda.synchronize()
    checkpoint(f"basic CUDA matmul OK, result shape={tuple(y.shape)}")
    del x, y
    torch.cuda.empty_cache()

    # Step 2: try importing bitsandbytes in isolation.
    checkpoint("importing bitsandbytes...")
    try:
        import bitsandbytes as bnb  # noqa: F401

        checkpoint(f"bitsandbytes imported OK, version={bnb.__version__}")
    except Exception as exc:  # noqa: BLE001
        checkpoint(f"bitsandbytes import FAILED: {exc}")
        print(
            "\nbitsandbytes failed to import -- this alone would explain "
            "the crash if it happens during the quantized-load attempt. "
            "Try: pip install --upgrade bitsandbytes\n"
        )
        sys.exit(1)

    # Step 3: load the processor only (small, fast, no GPU memory).
    from config import settings

    checkpoint(f"loading AutoProcessor for {settings.qwen_model_name}...")
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        settings.qwen_model_name, cache_dir=settings.hf_cache_dir
    )
    checkpoint("processor loaded OK")

    # Step 4: load the model WITHOUT quantization first (plain fp16, whole
    # model on GPU, no device_map splitting). This isolates whether
    # bitsandbytes/quantization specifically is the problem, or whether ANY
    # GPU load of this model crashes.
    from transformers import Qwen2_5_VLForConditionalGeneration

    checkpoint("attempting PLAIN fp16 load, entirely on cuda:0 (no quantization)...")
    checkpoint("(watch nvidia-smi in the other terminal now)")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        settings.qwen_model_name,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        cache_dir=settings.hf_cache_dir,
    )
    checkpoint("PLAIN fp16 GPU load SUCCEEDED (no crash without quantization)")
    checkpoint(
        f"VRAM allocated after load: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB"
    )

    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    allocated = torch.cuda.memory_allocated(0) / 1e9
    if allocated > total_vram:
        print(
            f"\nWARNING: plain fp16 used {allocated:.2f}GB but the card only has "
            f"{total_vram:.2f}GB of dedicated VRAM. Windows silently spilled the "
            f"excess into shared system memory (WDDM allows this) rather than "
            f"erroring -- it 'worked' here, but real inference adds activation "
            f"memory on top and may not be as forgiving. The 4-bit quantized "
            f"path tested next is the one actually used by the app by default "
            f"and should fit natively within VRAM.\n"
        )

    # Free the fp16 model before testing 4-bit, so we're not holding both in
    # memory at once (which would make the 4-bit test artificially likely to
    # look fine even if it wouldn't be on its own).
    del model
    torch.cuda.empty_cache()
    checkpoint("freed plain fp16 model, VRAM reset for a clean 4-bit test")

    # Step 5: the ACTUAL path the app uses by default -- 4-bit quantized,
    # entirely on GPU via bitsandbytes. This is what earlier crashed
    # silently (though we now know that was really the CPU-float32-OOM bug,
    # not this). Testing it directly here, isolated, with torchvision now
    # present, gives a clean answer either way.
    from transformers import BitsAndBytesConfig

    checkpoint("attempting 4-bit quantized load on cuda:0 (bitsandbytes, nf4)...")
    checkpoint("(watch nvidia-smi in the other terminal now)")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model_4bit = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        settings.qwen_model_name,
        quantization_config=bnb_config,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        cache_dir=settings.hf_cache_dir,
    )
    checkpoint("4-BIT QUANTIZED GPU LOAD SUCCEEDED")
    checkpoint(
        f"VRAM allocated after 4-bit load: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB"
    )

    # Step 6: run one tiny real generation to prove the model actually
    # works end-to-end on GPU, not just that weights loaded.
    checkpoint("running a short test generation on GPU...")
    messages = [{"role": "user", "content": "Say hello in exactly three words."}]
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    gen_inputs = processor(text=[text_prompt], return_tensors="pt").to(
        "cuda:0", dtype=torch.float16
    )
    output_ids = model_4bit.generate(**gen_inputs, max_new_tokens=20)
    output_text = processor.batch_decode(output_ids, skip_special_tokens=True)
    checkpoint(f"generation OK, output: {output_text[0]!r}")

    print(
        "\nEverything passed: GPU is genuinely usable on this machine, "
        "including the exact 4-bit quantized path the app uses by default. "
        "Set qwen_device='auto' in config.py and run the real app.\n"
    )


if __name__ == "__main__":
    main()
