"""
run_benchmark.py — Reproducible CLI runner for Burst and Streaming Pressure benchmarks.

Runs warmup, 3 trials per variant (`baseline`, `optimized`, `ablation`) on both
`burst` and `pressure` (18 timed runs total by default), verifies exact greedy
output against a 128-token-chunked single-request oracle, prints comparison
metrics, and saves raw results to `results/practice.json`.

Usage:
    python run_benchmark.py
    python run_benchmark.py --trials 1 --variants baseline   # Quick smoke check
    python run_benchmark.py --out results/practice.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import time
from config import DEVICE, MAX_ACTIVE_REQUESTS, MODEL_NAME, MODEL_REVISION
from load_model import load_model, load_tokenizer
from src.benchmark_driver import run_practice_suite
from src.metrics import format_comparison_table
from submission import make_engine


ROOT = Path(__file__).resolve().parent
PUBLIC_WORKLOADS = ROOT / "public-workloads.json"

t0 = time.time()
@dataclass
class RunnerContext:
    target: object
    device: str
    eos_id: int
    max_active: int = MAX_ACTIVE_REQUESTS


def ensure_tokenized_inputs(inputs_path: Path, tokenizer) -> dict:
    """Load `public-inputs.json`, or generate it from `public-workloads.json`."""
    if inputs_path.is_file():
        return json.loads(inputs_path.read_text(encoding="utf-8"))

    from benchmark.prepare_inputs import prepare

    print(f"{inputs_path} not found — generating from {PUBLIC_WORKLOADS.name}...")
    manifest = json.loads(PUBLIC_WORKLOADS.read_text(encoding="utf-8"))
    tokenized = prepare(manifest, tokenizer)
    inputs_path.write_text(json.dumps(tokenized, indent=2) + "\n", encoding="utf-8")
    return tokenized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=ROOT / "public-inputs.json",
        help="Path to tokenized public inputs JSON (auto-created if missing).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "practice.json",
        help="Output JSON path (default: results/practice.json).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of timed trials per (workload, variant) pair (default: 3).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "optimized", "ablation"],
        choices=["baseline", "optimized", "ablation"],
        help="Variants to benchmark.",
    )
    parser.add_argument(
        "--workloads",
        nargs="+",
        default=["burst", "pressure"],
        choices=["burst", "pressure"],
        help="Workloads to benchmark.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override (`cuda` or `cpu`). Defaults to auto CUDA detection.",
    )
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="Skip single-request oracle verification (faster, but no exactness check).",
    )
    args = parser.parse_args()

    device = args.device or (DEVICE if torch.cuda.is_available() else "cpu")

    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        if "T4" not in gpu_name:
            print(
                f"WARNING: Running on {gpu_name!r}, not Colab Tesla T4.\n"
                "Use local runs for correctness & relative debugging only; "
                "official results/practice.json must be recorded on a Google Colab T4.\n"
            )
    else:
        print("WARNING: CUDA not active — running on CPU for functional testing only.\n")

    print(f"Loading tokenizer & model {MODEL_NAME} ({MODEL_REVISION[:12]}...) on {device}...")
    tokenizer = load_tokenizer()
    model = load_model(device=device)
    inputs = ensure_tokenized_inputs(args.inputs, tokenizer)

    context = RunnerContext(
        target=model,
        device=device,
        eos_id=int(tokenizer.eos_token_id),
        max_active=MAX_ACTIVE_REQUESTS,
    )

    print(
        f"\nRunning practice suite: workloads={args.workloads}, "
        f"variants={args.variants}, trials={args.trials} "
        f"({len(args.workloads) * len(args.variants) * args.trials} timed runs)..."
    )

    results = run_practice_suite(
        engine_factory=make_engine,
        context=context,
        inputs=inputs,
        variants=args.variants,
        workloads=args.workloads,
        trials_per_variant=args.trials,
        verify_oracle=not args.skip_oracle,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(format_comparison_table(results["summary"]))
    print(f"\nSaved raw results to {args.out}")
    print(time.time() -  t0)


if __name__ == "__main__":
    main()
