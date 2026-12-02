"""
load_model.py — Load Qwen2.5-1.5B for local development and verification.

This module handles:
  1. Loading the tokenizer from the pinned revision.
  2. Loading the model in FP16 on CUDA.
  3. Setting evaluation mode (disables dropout etc.).
  4. Reporting memory consumption.

The judge driver loads the model for you during official runs and passes it
through `context.target`.  This file is for LOCAL development and debugging
only.  During judging, we use the model from context — we never reload it.

Key concepts for a learner:
  - AutoModelForCausalLM: Hugging Face's universal loader that picks the right
    model class (Qwen2ForCausalLM here) based on the checkpoint config.
  - dtype=torch.float16: Loads weights in half-precision, using ~3 GB
    instead of ~6 GB.  The problem statement mandates FP16.
  - model.eval(): Switches off training-only layers like dropout.  Critical
    for deterministic greedy decoding.
  - torch.inference_mode(): A context manager that disables autograd entirely,
    saving memory and compute.  We use this during forward passes.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DEVICE,
    MODEL_NAME,
    MODEL_PRECISION,
    MODEL_REVISION,
)


def load_tokenizer():
    """Load the pinned Qwen2.5-1.5B tokenizer (CPU-only, no GPU needed)."""
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    )
    return tokenizer


def load_model(device: str | None = None):
    """
    Load Qwen2.5-1.5B in FP16 and place it on the requested device.

    Args:
        device: "cuda", "cuda:0", or "cpu".  Defaults to config.DEVICE.

    Returns:
        model: A Qwen2ForCausalLM in eval mode on the requested device.

    Why we do each step:
        1. AutoModelForCausalLM.from_pretrained — downloads (or uses cached)
           weights and instantiates the correct architecture.
        2. dtype=torch.float16 — the problem statement requires FP16.
           This halves memory vs. FP32.
        3. revision=... — pins the exact commit so results are reproducible.
        4. model.eval() — required for deterministic output; disables dropout.
    """
    if device is None:
        device = DEVICE

    # Map the string precision from config to a torch dtype
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[MODEL_PRECISION]

    print(f"Loading {MODEL_NAME} (revision {MODEL_REVISION[:12]}...) in {MODEL_PRECISION}")
    print(f"Target device: {device}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        dtype=dtype,
        # device_map is not used — we move manually for clarity and control.
    )

    # Move the model to the GPU.  On a 6 GB RTX 3050, the 1.5B model in FP16
    # uses roughly 3 GB of VRAM, leaving room for KV caches and activations.
    model = model.to(device)

    # Eval mode: turns off dropout and batch-norm training behavior.
    model.eval()

    print(f"Model loaded.  Type: {type(model).__name__}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Dtype: {next(model.parameters()).dtype}")
    print(f"  Device: {next(model.parameters()).device}")

    return model


def report_gpu_memory():
    """Print a summary of current GPU memory usage."""
    if not torch.cuda.is_available():
        print("CUDA not available — skipping memory report.")
        return

    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print(f"\nGPU Memory Report:")
    print(f"  Currently allocated: {allocated:.1f} MiB")
    print(f"  Currently reserved:  {reserved:.1f} MiB")
    print(f"  Peak allocated:      {max_allocated:.1f} MiB")


if __name__ == "__main__":
    # ----- Quick verification when run directly -----
    print("=" * 60)
    print("STEP 1: Check CUDA availability")
    print("=" * 60)
    print(f"  torch version:  {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  CUDA version:   {torch.version.cuda}")
        print(f"  GPU count:      {torch.cuda.device_count()}")
        print(f"  GPU name:       {torch.cuda.get_device_name(0)}")
        cap = torch.cuda.get_device_capability(0)
        print(f"  Compute cap:    {cap[0]}.{cap[1]}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        print(f"  Total VRAM:     {total_mem:.0f} MiB")
    else:
        print("  ⚠ No CUDA GPU detected. Model will not load on 'cuda'.")
        print("  You can still test on CPU by passing device='cpu'.")

    print()
    print("=" * 60)
    print("STEP 2: Load tokenizer")
    print("=" * 60)
    tok = load_tokenizer()
    print(f"  Tokenizer type: {type(tok).__name__}")
    print(f"  Vocab size:     {tok.vocab_size}")
    print(f"  EOS token ID:   {tok.eos_token_id}")

    # Encode a quick test to verify the tokenizer works
    test_text = "Hello, world!"
    test_ids = tok.encode(test_text, add_special_tokens=False)
    print(f"  Test encode '{test_text}' -> {test_ids}")

    print()
    print("=" * 60)
    print("STEP 3: Load model")
    print("=" * 60)
    target_device = "cuda" if torch.cuda.is_available() else "cpu"
    if target_device == "cpu":
        print("  Loading on CPU (slower, but works for correctness checks)")

    model = load_model(device=target_device)

    print()
    print("=" * 60)
    print("STEP 4: GPU memory after model load")
    print("=" * 60)
    report_gpu_memory()

    print()
    print("=" * 60)
    print("STEP 5: Quick inference sanity check")
    print("=" * 60)

    # Run a tiny forward pass to verify the model produces sensible output.
    # This mirrors what the engine will do: encode → forward → argmax.
    prompt = "The capital of France is"
    input_ids = tok.encode(prompt, add_special_tokens=False)
    print(f"  Prompt: '{prompt}'")
    print(f"  Token IDs: {input_ids}")

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=target_device)

    with torch.inference_mode():
        # Forward pass: returns logits for every position
        outputs = model(input_ids=input_tensor)
        # outputs.logits shape: [batch=1, seq_len, vocab_size]
        logits = outputs.logits

        # The last position's logits predict the next token
        next_token_logits = logits[0, -1, :]  # shape: [vocab_size]
        next_token_id = torch.argmax(next_token_logits).item()

        # Decode the predicted token
        next_token_text = tok.decode([next_token_id])

    print(f"  Logits shape:   {logits.shape}")
    print(f"  Next token ID:  {next_token_id}")
    print(f"  Next token:     '{next_token_text}'")
    print(f"  Full text:      '{prompt}{next_token_text}'")

    report_gpu_memory()

    print()
    print("=" * 60)
    print("STEP 6: Verify greedy argmax with tie-breaking")
    print("=" * 60)
    # The problem statement says: lowest token ID wins a tie.
    # torch.argmax returns the first max by default, which IS the lowest index
    # for a contiguous 1-D tensor.  Let's verify this explicitly.
    test_logits = torch.tensor([3.0, 5.0, 5.0, 2.0])
    argmax_id = torch.argmax(test_logits).item()
    print(f"  Logits: {test_logits.tolist()}")
    print(f"  argmax: {argmax_id}  (should be 1, the lowest index among ties)")
    assert argmax_id == 1, f"Tie-breaking failed: got {argmax_id}, expected 1"
    print("  ✓ Tie-breaking is correct (lowest index wins)")

    print()
    print("=" * 60)
    print("ALL CHECKS PASSED")
    print("=" * 60)
