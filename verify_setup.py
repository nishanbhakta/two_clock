"""
verify_setup.py — One-command environment and model verification.

Run this after installing dependencies to confirm everything works:

    python verify_setup.py

It checks:
  1. Python version
  2. PyTorch installation and version
  3. CUDA availability and GPU detection
  4. Transformers installation and version
  5. Tokenizer loading from the pinned revision
  6. Model loading in FP16
  7. Model precision verification
  8. GPU memory consumption
  9. Single forward pass sanity check
  10. Greedy argmax tie-breaking correctness
  11. Adapter canary check (synthetic logits from adapter-canary.json)

If any check fails, the script prints a clear error and continues
with remaining checks.
"""

import json
import sys
import time
from pathlib import Path

CHECKS_PASSED = 0
CHECKS_FAILED = 0


def check(name, condition, detail=""):
    """Report pass/fail for a named check."""
    global CHECKS_PASSED, CHECKS_FAILED
    status = "✓" if condition else "✗"
    if condition:
        CHECKS_PASSED += 1
    else:
        CHECKS_FAILED += 1
    msg = f"  [{status}] {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    return condition


def main():
    print("=" * 60)
    print("Drafts on Two Clocks — Environment Verification")
    print("=" * 60)

    # --- 1. Python ---
    print(f"\n1. Python")
    py_ver = sys.version
    check("Python version", True, py_ver.split()[0])

    # --- 2. PyTorch ---
    print(f"\n2. PyTorch")
    try:
        import torch
        check("torch importable", True, f"v{torch.__version__}")
    except ImportError:
        check("torch importable", False, "pip install torch")
        print("\n⚠ Cannot continue without PyTorch. Install it first.")
        return

    # --- 3. CUDA ---
    print(f"\n3. CUDA / GPU")
    cuda_ok = check("CUDA available", torch.cuda.is_available())
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        check("GPU detected", True, gpu_name)
        cap = torch.cuda.get_device_capability(0)
        check("Compute capability", True, f"{cap[0]}.{cap[1]}")
        total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        check("VRAM", True, f"{total:.0f} MiB")
        cuda_ver = torch.version.cuda
        check("CUDA version", True, cuda_ver)
    else:
        print("    ⚠ No GPU found. You can test on CPU but cannot measure performance.")

    device = "cuda" if cuda_ok else "cpu"

    # --- 4. Transformers ---
    print(f"\n4. Transformers")
    try:
        import transformers
        check("transformers importable", True, f"v{transformers.__version__}")
        # Check the specific class we need
        from transformers import Qwen2ForCausalLM
        check("Qwen2ForCausalLM available", True)
    except ImportError as e:
        check("transformers importable", False, str(e))
        print("\n⚠ Cannot continue without transformers. Install: pip install transformers==5.15.1")
        return

    # --- 5. Tokenizer ---
    print(f"\n5. Tokenizer (pinned revision)")
    from config import MODEL_NAME, MODEL_REVISION
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        check("Tokenizer loaded", True, f"vocab_size={tokenizer.vocab_size}")
        eos_id = tokenizer.eos_token_id
        check("EOS token ID", True, str(eos_id))
    except Exception as e:
        check("Tokenizer loaded", False, str(e))
        print("\n⚠ Cannot continue without the tokenizer.")
        return

    # --- 6. Model loading ---
    print(f"\n6. Model loading ({device})")
    from load_model import load_model

    try:
        t0 = time.perf_counter()
        model = load_model(device=device)
        load_time = time.perf_counter() - t0
        check("Model loaded", True, f"{load_time:.1f}s")
    except Exception as e:
        check("Model loaded", False, str(e))
        print("\n⚠ Model loading failed.")
        return

    # --- 7. Precision ---
    print(f"\n7. Precision verification")
    param_dtype = next(model.parameters()).dtype
    check("FP16 weights", param_dtype == torch.float16, str(param_dtype))
    check("Eval mode", not model.training)

    # --- 8. Memory ---
    print(f"\n8. GPU memory")
    if cuda_ok:
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        check("Memory allocated", True, f"{allocated:.0f} MiB")
        check("Memory reserved", True, f"{reserved:.0f} MiB")
    else:
        print("    (skipped — no GPU)")

    # --- 9. Forward pass ---
    print(f"\n9. Forward pass sanity check")
    prompt_ids = tokenizer.encode("Hello", add_special_tokens=False)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        outputs = model(input_ids=input_tensor, use_cache=True)
        logits = outputs.logits
        check("Logits shape", logits.dim() == 3,
              f"{logits.shape} [batch, seq, vocab]")
        next_id = torch.argmax(logits[0, -1, :]).item()
        check("Greedy next token", isinstance(next_id, int), str(next_id))
        kv = outputs.past_key_values
        check("KV cache returned", kv is not None,
              f"{len(kv)} layers" if kv else "None")

    # --- 10. Tie-breaking ---
    print(f"\n10. Argmax tie-breaking")
    ties = torch.tensor([3.0, 5.0, 5.0, 2.0])
    result = torch.argmax(ties).item()
    check("Lowest index wins tie", result == 1, f"argmax={result}")

    # --- 11. Adapter canary ---
    print(f"\n11. Adapter canary (synthetic logits)")
    canary_path = Path(__file__).parent / "adapter-canary.json"
    if canary_path.exists():
        canary = json.loads(canary_path.read_text())
        logits_rows = canary["next_token_logits"]
        expected = canary["expected_token_ids"]

        # Walk through the logits rows and verify greedy argmax
        predicted = []
        for row in logits_rows:
            t = torch.tensor(row, dtype=torch.float32)
            predicted.append(torch.argmax(t).item())

        match = predicted == expected
        check("Canary tokens match", match,
              f"predicted={predicted}, expected={expected}")
        if not match:
            for i, (p, e) in enumerate(zip(predicted, expected)):
                if p != e:
                    print(f"    ⚠ First mismatch at position {i}: "
                          f"got {p}, expected {e}")
                    print(f"      Logits: {logits_rows[i]}")
                    break
    else:
        check("Canary file exists", False, str(canary_path))

    # --- Summary ---
    print(f"\n{'=' * 60}")
    total = CHECKS_PASSED + CHECKS_FAILED
    print(f"Results: {CHECKS_PASSED}/{total} checks passed, "
          f"{CHECKS_FAILED} failed")
    if CHECKS_FAILED == 0:
        print("✓ Environment is ready for development!")
    else:
        print("⚠ Some checks failed. Review the output above.")
    print("=" * 60)


if __name__ == "__main__":
    main()
