"""
generate_stress_inputs.py — Generate adversarial/stress tokenized inputs to expose
greedy-output mismatches, cache alignment bugs, tie-breaking errors, and chunk
boundary edge cases.

All generated requests conform to the Official Evaluation Envelope in
`problem-statement.md`:
  - Burst: 1-24 requests, prompt_len 1-768, output_tokens 1-64
  - Pressure: 5-24 requests (4 steady streams at t=0 with output_tokens 12-64)
  - Valid Qwen/Qwen2.5-1.5B token IDs (plus optional EOS / repetitive patterns)

Usage:
    python benchmark/generate_stress_inputs.py --out custom-mismatch-inputs.json
    python run_benchmark.py --inputs custom-mismatch-inputs.json --trials 1 --out results/stress_check.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


TEXT_CORPUS = [
    (
        "Read these notes from the materials room and continue the inventory in the same format.\n"
        "A volunteer labels a blue crate with the inspection date and returns the clipboard to the desk.\n"
        "The notebook describes why four measuring cups gave different readings for the same amount of sand.\n"
    ),
    (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    (
        "Theorem 1 (Cauchy-Schwarz Inequality): For all vectors u and v in an inner product space, "
        "|<u, v>|^2 <= <u, u> * <v, v>. Equality holds if and only if u and v are linearly dependent.\n"
    ),
    (
        "Step 1: Open the valve slowly until the pressure gauge stabilizes at 2.4 bar.\n"
        "Step 2: Record the ambient temperature and wait thirty seconds before opening drain B.\n"
        "Step 3: Compare the baseline reading with yesterday's calibration log.\n"
    ),
    (
        "In a distant valley surrounded by granite ridges, the observatory keeper wound the brass clockwork "
        "every evening before logging cloud cover, barometric drift, and horizon visibility.\n"
    ),
]


def _make_prompt(base_ids: list[int], length: int, tail_override: list[int] | None = None) -> list[int]:
    """Repeat/truncate `base_ids` to exact `length`, optionally replacing the tail."""
    assert 1 <= length <= 768
    repeated = (base_ids * ((length + len(base_ids) - 1) // len(base_ids)))[:length]
    if tail_override and length > len(tail_override):
        repeated = repeated[: length - len(tail_override)] + tail_override
    return repeated


def generate_stress_inputs(tokenizer, seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    encoded = [tokenizer.encode(txt, add_special_tokens=False) for txt in TEXT_CORPUS]
    eos_id = int(tokenizer.eos_token_id)

    # Shared prefix base used to test PrefixCache reuse + near-match divergence.
    shared_base = encoded[0] * 12

    # Near-EOS style prompt to verify generation does NOT stop at EOS.
    eos_prompt = tokenizer.encode("End of document.\n", add_special_tokens=False) + [eos_id]

    # High-entropy random valid token prompt to force diverse logit distributions.
    vocab_limit = min(50000, int(tokenizer.vocab_size))
    random_prompt = [rng.randint(10, vocab_limit - 1) for _ in range(300)]

    # ------------------------------------------------------------------
    # BURST STRESS TRACE (16 requests, >8 queued, mixed lengths & budgets)
    # ------------------------------------------------------------------
    burst_specs = [
        # (id, arrival_ms, prompt_ids, output_tokens)
        ("m_b0_len1", 0, encoded[4][:1], 1),                                      # min len=1, budget=1 (finishes in prefill)
        ("m_b1_256_prefix_src", 0, _make_prompt(shared_base, 256), 24),           # populates 256-tok prefix blocks
        ("m_b2_512_shared", 0, _make_prompt(shared_base, 512), 20),               # shares 256-tok prefix + extends to 512
        ("m_b3_near_match", 0, _make_prompt(shared_base, 257, [99, 101, 103]), 18),  # near match diverging at tail + non-aligned 257
        ("m_b4_eos_probe", 5, eos_prompt[:33], 16),                               # non-aligned 33 + contains EOS token
        ("m_b5_code_129", 12, _make_prompt(encoded[1], 129), 32),                 # 128+1 boundary
        ("m_b6_math_63", 25, _make_prompt(encoded[2], 63), 40),                   # 64-1 boundary
        ("m_b7_max768", 40, _make_prompt(encoded[3], 768), 16),                   # max prompt length 768
        ("m_b8_exact_repeat", 60, _make_prompt(shared_base, 256), 24),            # exact repeat of m_b1
        ("m_b9_random_255", 75, random_prompt[:255], 12),                         # 256-1 random valid IDs (low spec hit)
        ("m_b10_31", 90, _make_prompt(encoded[0], 31), 64),                       # 32-1 boundary, max budget 64
        ("m_b11_65", 110, _make_prompt(encoded[1], 65), 14),                      # 64+1 boundary
        ("m_b12_127", 140, _make_prompt(encoded[2], 127), 22),                    # 128-1 boundary
        ("m_b13_513", 180, _make_prompt(shared_base, 513, [42, 43]), 10),         # 512+1 near-match
        ("m_b14_short_repeat", 220, _make_prompt(shared_base, 128), 28),          # prefix of m_b1
        ("m_b15_tail_budget1", 300, _make_prompt(encoded[4], 199), 1),            # irregular offset + budget 1
    ]

    burst = [
        {
            "request_id": rid,
            "arrival_ms": arrival_ms,
            "prompt_ids": pids,
            "output_tokens": out_toks,
            "steady": False,
        }
        for rid, arrival_ms, pids, out_toks in burst_specs
    ]

    # ------------------------------------------------------------------
    # PRESSURE STRESS TRACE (4 mixed-length steady + 10 delayed prompts)
    # ------------------------------------------------------------------
    pressure_specs = [
        # 4 steady streams with mixed non-aligned lengths & mixed steady budgets (12-64)
        ("m_s0", 0, _make_prompt(encoded[0], 65), 48, True),
        ("m_s1", 0, _make_prompt(encoded[1], 127), 36, True),
        ("m_s2", 0, _make_prompt(shared_base, 193), 64, True),
        ("m_s3", 0, _make_prompt(encoded[2], 257), 28, True),
        # 10 delayed requests (>8 total active+queued) testing shared prefixes, boundaries, and random tokens
        ("m_p0_max768", 0, _make_prompt(shared_base, 768), 16, False),
        ("m_p1_code768", 0, _make_prompt(encoded[1], 768), 12, False),
        ("m_p2_near_match", 15, _make_prompt(shared_base, 511, [77, 88, 99]), 20, False),
        ("m_p3_budget1", 40, _make_prompt(encoded[3], 33), 1, False),
        ("m_p4_eos", 75, _make_prompt(eos_prompt, 129), 18, False),
        ("m_p5_random", 100, random_prompt[:299], 10, False),
        ("m_p6_exact_repeat", 160, _make_prompt(shared_base, 768), 16, False),
        ("m_p7_tiny", 220, encoded[4][:7], 24, False),
        ("m_p8_513", 300, _make_prompt(encoded[2], 513), 8, False),
        ("m_p9_640", 450, _make_prompt(encoded[0], 640), 14, False),
    ]

    pressure = [
        {
            "request_id": rid,
            "arrival_ms": arrival_ms,
            "prompt_ids": pids,
            "output_tokens": out_toks,
            "steady": is_steady,
        }
        for rid, arrival_ms, pids, out_toks, is_steady in pressure_specs
    ]

    return {"burst": burst, "pressure": pressure}


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("custom-mismatch-inputs.json"),
        help="Output tokenized stress inputs JSON path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    inputs = generate_stress_inputs(tokenizer, seed=args.seed)
    args.out.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    print(
        f"Generated {args.out} "
        f"(burst={len(inputs['burst'])} requests, pressure={len(inputs['pressure'])} requests)"
    )


if __name__ == "__main__":
    main()
