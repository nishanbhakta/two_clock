"""
Hardware-independent configuration for the Drafts on Two Clocks engine.

This file keeps every tuneable knob and hardware-specific setting in one place.
The inference logic (engine, scheduler, prefill, decode) imports from here
instead of hard-coding values.  When we move from the RTX 3050 laptop to a
Colab T4, only this file needs to change.
"""

# ---------------------------------------------------------------------------
# Model identity  (pinned by the problem statement)
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B"
MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
MODEL_PRECISION = "float16"            # FP16, as required

# Optional draft model for speculative decoding (Phase D+)
DRAFT_MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DRAFT_MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"

# ---------------------------------------------------------------------------
# Engine limits  (mandated by the benchmark contract)
# ---------------------------------------------------------------------------
MAX_ACTIVE_REQUESTS = 8                # At most 8 admitted requests
MAX_COMMITS_PER_STEP = 8              # At most 8 token commits per request per step()
MAX_PROMPT_LENGTH = 768               # Prompt can be up to 768 tokens
MAX_OUTPUT_TOKENS = 64                # Each request generates 1-64 tokens

# ---------------------------------------------------------------------------
# Baseline & ablation chunk settings
# ---------------------------------------------------------------------------
BASELINE_PREFILL_CHUNK_SIZE = 128          # One 128-token prefill chunk per step
ADAPTIVE_PREFILL_CHUNK_WITH_DECODE = 64    # Smaller chunks protect >=4 active decode streams
ADAPTIVE_PREFILL_CHUNK_LIGHT_DECODE = 128  # Balanced chunks when 1-3 decode streams are active
ADAPTIVE_PREFILL_CHUNK_NO_DECODE = 256     # Larger chunks speed up TTFT when decode is idle
ADAPTIVE_HEAVY_DECODE_THRESHOLD = 4        # Switch to 64-token chunks at >=4 active decoders

# Optimized variant settings (row-batched GEMMs + prefix cache + prompt-lookup + 48/128/256 chunks)
OPTIMIZED_PREFILL_CHUNK_WITH_DECODE = 48
OPTIMIZED_PREFILL_CHUNK_DEEP_QUEUE = 48
OPTIMIZED_DEEP_QUEUE_THRESHOLD = 3
OPTIMIZED_PREFILL_CHUNK_LIGHT_DECODE = 128
OPTIMIZED_PREFILL_CHUNK_NO_DECODE = 256
OPTIMIZED_MAX_DECODE_PAD = 1024
OPTIMIZED_MAX_SPEC_DRAFT = 6
OPTIMIZED_PREFIX_BLOCK_SIZE = 32
OPTIMIZED_PREFIX_MAX_BLOCKS = 128

# ---------------------------------------------------------------------------
# Hardware profiles
# ---------------------------------------------------------------------------
# The active profile is selected by DEVICE_PROFILE below.

PROFILES = {
    "rtx3050_laptop": {
        "device": "cuda",
        "gpu_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
        "vram_gb": 6,
        "compute_capability": (8, 6),
        "notes": "Development only. Do NOT use timings for competition.",
    },
    "colab_t4": {
        "device": "cuda",
        "gpu_name": "Tesla T4",
        "vram_gb": 16,
        "compute_capability": (7, 5),
        "notes": "Official evaluation GPU. All scored runs must use this.",
    },
}

import os
from pathlib import Path

# Change this or set env var DRAFTS_PROFILE to override auto-detection:
#   "rtx3050_laptop" | "colab_t4" | "auto"
def detect_device_profile() -> str:
    """
    Automatically choose the hardware profile without breaking CPU/no-torch imports.

    Priority:
      1. `DRAFTS_PROFILE` environment variable (if valid).
      2. Detected CUDA GPU name (`T4` -> `colab_t4`).
      3. Colab runtime environment (`/content` or `COLAB_RELEASE_TAG`).
      4. Fallback to `rtx3050_laptop`.
    """
    override = os.environ.get("DRAFTS_PROFILE", "").strip()
    if override in PROFILES:
        return override

    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            if "T4" in gpu_name:
                return "colab_t4"
            if "3050" in gpu_name:
                return "rtx3050_laptop"
    except Exception:
        pass

    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab_t4"

    return "rtx3050_laptop"


DEVICE_PROFILE = detect_device_profile()

# Convenience accessors
DEVICE = PROFILES[DEVICE_PROFILE]["device"]

# ---------------------------------------------------------------------------
# Warmup configuration  (mandated by problem statement section on practice)
# ---------------------------------------------------------------------------
# Before timing, warm up with these two synthetic requests at time 0.
WARMUP_REQUESTS = [
    {
        "request_id": "warmup-0",
        "arrival_ms": 0,
        "prompt_ids": [17] * 32,       # 32 copies of token ID 17
        "output_tokens": 3,
    },
    {
        "request_id": "warmup-1",
        "arrival_ms": 0,
        "prompt_ids": [21] * 160,      # 160 copies of token ID 21
        "output_tokens": 3,
    },
]

# ---------------------------------------------------------------------------
# Experiment variants  (required by the submission contract)
# ---------------------------------------------------------------------------
VARIANTS = ["baseline", "optimized", "ablation"]
