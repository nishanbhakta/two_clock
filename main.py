"""
main.py — Entry point for local development and manual inference testing.

This file demonstrates the full manual autoregressive inference loop that
the engine will eventually use:

  1. Tokenize a prompt.
  2. Run the prefill forward pass (process all prompt tokens at once).
  3. Extract logits at the last position → greedy argmax → first token.
  4. Create the KV cache from the prefill pass.
  5. Run decode forward passes one token at a time, feeding each new token
     and the KV cache.

Understanding this loop is essential because the competition requires
explicit control — we cannot just call model.generate().

Usage:
    python main.py                    # Run on CUDA if available, else CPU
    python main.py --device cpu       # Force CPU
    python main.py --prompt "Once upon a time"
    python main.py --max-tokens 20
"""

import argparse
import time

import torch

from config import DEVICE
from load_model import load_model, load_tokenizer, report_gpu_memory
from src.kv_cache import get_cache_seq_length


def manual_greedy_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 16,
    device: str = "cuda",
):
    """
    Generate tokens one at a time using manual autoregressive decoding.

    This is the core loop that our engine must implement.  The key idea:

    PREFILL PHASE (step 1):
      - Feed ALL prompt tokens to the model in one forward pass.
      - The model returns logits for every position AND a KV cache.
      - The KV cache stores the computed key/value tensors for each layer,
        so we don't have to recompute them on subsequent steps.
      - We only care about the logits at the LAST position (they predict
        the first new token).

    DECODE PHASE (steps 2+):
      - Feed ONLY the most recently generated token to the model.
      - Also pass the KV cache from the previous step.
      - The model extends the KV cache with the new token's key/value,
        and returns logits predicting the next token.
      - This is much faster than re-processing the entire sequence.

    Args:
        model:          The loaded Qwen2ForCausalLM.
        tokenizer:      The corresponding tokenizer.
        prompt:         Text prompt to continue.
        max_new_tokens: How many tokens to generate.
        device:         "cuda" or "cpu".

    Returns:
        generated_ids:  List of generated token IDs.
        generated_text: The decoded text of only the generated tokens.
    """
    # ----- Encode the prompt -----
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    print(f"\nPrompt: '{prompt}'")
    print(f"Prompt tokens ({len(input_ids)}): {input_ids}")

    # Convert to a tensor: shape [1, seq_len]  (batch size = 1)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    generated_ids = []
    past_key_values = None  # Will hold the KV cache after prefill

    with torch.inference_mode():
        # ===================================================================
        # PREFILL: Process all prompt tokens in one forward pass
        # ===================================================================
        print(f"\n--- Prefill ({len(input_ids)} tokens) ---")
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        outputs = model(
            input_ids=input_tensor,
            past_key_values=None,       # No cache yet
            use_cache=True,             # Ask the model to return a KV cache
        )

        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        prefill_time = time.perf_counter() - t0

        # outputs.logits shape: [batch=1, seq_len, vocab_size]
        # outputs.past_key_values: tuple of (key, value) for each layer
        logits = outputs.logits
        past_key_values = outputs.past_key_values

        # The logits at the last position predict the first new token.
        # Greedy decoding: pick the token with the highest logit value.
        # For ties: torch.argmax on a 1-D contiguous tensor returns the
        # smallest index, which matches the problem's "lowest ID wins" rule.
        next_token_logits = logits[0, -1, :]  # shape: [vocab_size]
        next_token_id = torch.argmax(next_token_logits).item()
        generated_ids.append(next_token_id)

        print(f"  Prefill time:    {prefill_time*1000:.1f} ms")
        print(f"  First token ID:  {next_token_id}")
        print(f"  First token:     '{tokenizer.decode([next_token_id])}'")
        cached_positions = get_cache_seq_length(past_key_values)
        print(f"  KV cache positions: {cached_positions} (= prompt length)")

        # ===================================================================
        # DECODE: Generate remaining tokens one at a time
        # ===================================================================
        print(f"\n--- Decode ({max_new_tokens - 1} more tokens) ---")

        for step in range(1, max_new_tokens):
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            # Feed ONLY the last generated token, plus the KV cache.
            # The model will attend to all previous tokens via the cache.
            token_input = torch.tensor(
                [[next_token_id]], dtype=torch.long, device=device
            )

            outputs = model(
                input_ids=token_input,
                past_key_values=past_key_values,  # Reuse cached keys/values
                use_cache=True,                    # Keep extending the cache
            )

            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            decode_time = time.perf_counter() - t0

            # Update the cache with the new token's contribution
            past_key_values = outputs.past_key_values

            # logits shape: [batch=1, seq_len=1, vocab_size]
            next_token_logits = outputs.logits[0, -1, :]
            next_token_id = torch.argmax(next_token_logits).item()
            generated_ids.append(next_token_id)

            decoded_so_far = tokenizer.decode(generated_ids)
            print(
                f"  Step {step:2d}: token {next_token_id:6d}"
                f"  '{tokenizer.decode([next_token_id])}'"
                f"  ({decode_time*1000:.1f} ms)"
            )

    generated_text = tokenizer.decode(generated_ids)
    return generated_ids, generated_text


def main():
    parser = argparse.ArgumentParser(description="Manual autoregressive inference demo")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--prompt", default="The capital of France is", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=16, help="Tokens to generate")
    args = parser.parse_args()

    device = args.device or (DEVICE if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("Drafts on Two Clocks — Manual Inference Demo")
    print("=" * 60)

    # Load model and tokenizer
    tokenizer = load_tokenizer()
    model = load_model(device=device)
    report_gpu_memory()

    # Run manual generation
    generated_ids, generated_text = manual_greedy_generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        device=device,
    )

    print(f"\n{'=' * 60}")
    print(f"Generated {len(generated_ids)} tokens:")
    print(f"  IDs:  {generated_ids}")
    print(f"  Text: '{args.prompt}{generated_text}'")
    print(f"{'=' * 60}")

    report_gpu_memory()


if __name__ == "__main__":
    main()
