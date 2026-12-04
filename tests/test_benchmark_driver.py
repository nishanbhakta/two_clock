"""
test_benchmark_driver.py — Fast unit tests for Burst & Streaming Pressure
metrics, trigger release semantics, callback guards, and JSON output schema.

Run with:
    python -m unittest tests/test_benchmark_driver.py -v
"""

from __future__ import annotations

import sys
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.metrics import (
    compute_trial_metrics,
    evaluate_against_baseline,
    nearest_rank_p95,
)

if TORCH_AVAILABLE:
    from src.benchmark_driver import run_practice_suite, run_single_replay
    from src.kv_cache import BatchedMockCache, get_cache_seq_length
    from submission import make_engine


class _MockCache:
    def __init__(self, seq_len: int, tokens: list[int]) -> None:
        self.seq_len = seq_len
        self.tokens = tokens

    def get_seq_length(self) -> int:
        return self.seq_len


class _TinyDeterministicModel:
    """Fast synthetic causal LM for benchmark driver tests."""

    def __init__(self, vocab_size: int = 32, delay_s: float = 0.0) -> None:
        self.vocab_size = vocab_size
        self.delay_s = delay_s
        self.seen_requests_keys: list[set[str]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        cache_position: torch.Tensor | None = None,
    ):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        seq_len = int(input_ids.shape[1])

        if isinstance(past_key_values, BatchedMockCache):
            batch_size = int(input_ids.shape[0])
            logits = torch.zeros((batch_size, 1, self.vocab_size), dtype=torch.float32)
            for bi, c in enumerate(past_key_values.caches):
                c.tokens.append(int(input_ids[bi, 0].item()))
                c.seq_len += 1
                tok = (sum(c.tokens) + len(c.tokens)) % self.vocab_size
                logits[bi, 0, tok] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

        history = list(past_key_values.tokens) if past_key_values is not None else []
        history.extend(int(t) for t in input_ids[0].tolist())
        tok = (sum(history) + len(history)) % self.vocab_size
        logits = torch.zeros((1, seq_len, self.vocab_size), dtype=torch.float32)
        logits[0, -1, tok] = 10.0
        return SimpleNamespace(
            logits=logits,
            past_key_values=_MockCache(len(history), history),
        )

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


@dataclass
class _TestContext:
    target: object
    device: str = "cpu"
    eos_id: int = 0
    max_active: int = 8


class TestMetricsMath(unittest.TestCase):
    def test_nearest_rank_p95_matches_spec(self):
        # Burst: 12 values -> ceil(0.95 * 12) = 12th value (max)
        vals_12 = [float(i) for i in range(1, 13)]
        self.assertEqual(nearest_rank_p95(vals_12), 12.0)

        # Pressure: 4 values -> ceil(0.95 * 4) = 4th value (max)
        vals_4 = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(nearest_rank_p95(vals_4), 40.0)

        # 20 values -> ceil(0.95 * 20) = 19th value
        vals_20 = [float(i) for i in range(1, 21)]
        self.assertEqual(nearest_rank_p95(vals_20), 19.0)

    def test_pressure_metrics_exclude_non_steady_from_worst_gap(self):
        trial = {
            "peak_allocated_mib": 100.0,
            "token_ids": {
                "s0": [1, 2, 3, 4],
                "s1": [1, 2, 3, 4],
                "s2": [1, 2, 3, 4],
                "s3": [1, 2, 3, 4],
                "p0": [9, 9],
            },
            "scheduled_arrival_ms": {
                "s0": 0.0,
                "s1": 0.0,
                "s2": 0.0,
                "s3": 0.0,
                "p0": 10.0,
            },
            "commit_ms": {
                "s0": [5.0, 10.0, 15.0, 20.0],     # max gap = 5
                "s1": [6.0, 11.0, 16.0, 22.0],     # max gap = 6
                "s2": [7.0, 12.0, 20.0, 25.0],     # max gap = 8
                "s3": [8.0, 13.0, 18.0, 24.0],     # max gap = 6
                "p0": [30.0, 90.0],                # gap = 60, must NOT enter worst_gap_p95_ms
            },
        }
        metrics = compute_trial_metrics(
            trial,
            workload="pressure",
            steady_ids={"s0", "s1", "s2", "s3"},
            oracle_tokens=trial["token_ids"],
        )
        self.assertEqual(metrics["worst_gap_p95_ms"], 8.0)
        self.assertEqual(metrics["ttft_p95_ms"], 20.0)  # p0 TTFT = 30 - 10 = 20
        self.assertEqual(metrics["makespan_ms"], 90.0)
        self.assertEqual(metrics["exact_fraction"], 1.0)

    def test_125_percent_guard_and_score_preview(self):
        base = {
            "median_ttft_p95_ms": 100.0,
            "median_makespan_ms": 1000.0,
            "min_exact_fraction": 1.0,
        }
        # Exact parity gives 10.0 / 20 points on a single trace.
        parity = evaluate_against_baseline(base, dict(base), workload="burst")
        self.assertTrue(parity["latency_eligible"])
        self.assertAlmostEqual(parity["normalized_score_out_of_20"], 10.0)

        # 2x speedup gives full 20.0 / 20 points.
        fast = {"median_ttft_p95_ms": 50.0, "median_makespan_ms": 900.0, "min_exact_fraction": 1.0}
        fast_eval = evaluate_against_baseline(base, fast, workload="burst")
        self.assertAlmostEqual(fast_eval["normalized_score_out_of_20"], 20.0)

        # Makespan > 125% violates guard -> 0 points.
        slow_makespan = {"median_ttft_p95_ms": 40.0, "median_makespan_ms": 1300.0, "min_exact_fraction": 1.0}
        bad_eval = evaluate_against_baseline(base, slow_makespan, workload="burst")
        self.assertFalse(bad_eval["latency_eligible"])
        self.assertEqual(bad_eval["normalized_score_out_of_20"], 0.0)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for replay driver tests.")
class TestBenchmarkDriver(unittest.TestCase):
    def test_pressure_trigger_strips_steady_and_schedules_offsets(self):
        seen_arrival_keys: list[set[str]] = []

        class RecordingEngine:
            def __init__(self, inner) -> None:
                self.inner = inner

            def step(self, arrivals, emit):
                for req in arrivals:
                    seen_arrival_keys.append(set(req.keys()))
                self.inner.step(arrivals, emit)

        model = _TinyDeterministicModel(delay_s=0.001)
        ctx = _TestContext(target=model)

        pressure_requests = [
            {"request_id": "s0", "arrival_ms": 0, "prompt_ids": [1, 2, 3], "output_tokens": 6, "steady": True},
            {"request_id": "s1", "arrival_ms": 0, "prompt_ids": [4, 5, 6], "output_tokens": 6, "steady": True},
            {"request_id": "s2", "arrival_ms": 0, "prompt_ids": [7, 8, 9], "output_tokens": 6, "steady": True},
            {"request_id": "s3", "arrival_ms": 0, "prompt_ids": [1, 3, 5], "output_tokens": 6, "steady": True},
            {"request_id": "p0", "arrival_ms": 0, "prompt_ids": [2] * 20, "output_tokens": 2, "steady": False},
            {"request_id": "p1", "arrival_ms": 5, "prompt_ids": [3] * 20, "output_tokens": 2, "steady": False},
        ]

        trial = run_single_replay(
            engine_factory=lambda c, v: RecordingEngine(make_engine(c, v)),
            context=ctx,
            variant="baseline",
            requests=pressure_requests,
            workload_kind="pressure",
        )

        # Ensure `steady` was stripped before reaching engine.step().
        for key_set in seen_arrival_keys:
            self.assertEqual(key_set, {"request_id", "arrival_ms", "prompt_ids", "output_tokens"})

        # Trigger time is the earliest 4th-token commit across s0..s3.
        fourth_commits = [trial["commit_ms"][f"s{i}"][3] for i in range(4)]
        trigger_ms = min(fourth_commits)

        self.assertAlmostEqual(trial["scheduled_arrival_ms"]["p0"], trigger_ms, places=5)
        self.assertAlmostEqual(trial["scheduled_arrival_ms"]["p1"], trigger_ms + 5.0, places=5)
        self.assertGreaterEqual(trial["commit_ms"]["p0"][0], trial["scheduled_arrival_ms"]["p0"])
        self.assertGreaterEqual(trial["commit_ms"]["p1"][0], trial["scheduled_arrival_ms"]["p1"])

    def test_practice_suite_all_three_variants_and_schema(self):
        model = _TinyDeterministicModel()
        ctx = _TestContext(target=model)

        inputs = {
            "burst": [
                {"request_id": "b0", "arrival_ms": 0, "prompt_ids": [1, 2, 3], "output_tokens": 3, "steady": False},
                {"request_id": "b1", "arrival_ms": 2, "prompt_ids": [4] * 140, "output_tokens": 2, "steady": False},
            ],
            "pressure": [
                {"request_id": "s0", "arrival_ms": 0, "prompt_ids": [1, 2], "output_tokens": 5, "steady": True},
                {"request_id": "s1", "arrival_ms": 0, "prompt_ids": [2, 3], "output_tokens": 5, "steady": True},
                {"request_id": "s2", "arrival_ms": 0, "prompt_ids": [3, 4], "output_tokens": 5, "steady": True},
                {"request_id": "s3", "arrival_ms": 0, "prompt_ids": [4, 5], "output_tokens": 5, "steady": True},
                {"request_id": "p0", "arrival_ms": 0, "prompt_ids": [6] * 150, "output_tokens": 2, "steady": False},
            ],
        }

        result = run_practice_suite(
            engine_factory=make_engine,
            context=ctx,
            inputs=inputs,
            variants=("baseline", "optimized", "ablation"),
            workloads=("burst", "pressure"),
            trials_per_variant=2,
            verify_oracle=True,
            environment_override={
                "gpu": "Test CPU",
                "torch": torch.__version__,
                "transformers": "test",
                "target_revision": "test-rev",
            },
        )

        self.assertEqual(
            set(result["environment"].keys()),
            {"gpu", "torch", "transformers", "target_revision"},
        )
        for workload in ("burst", "pressure"):
            for variant in ("baseline", "optimized", "ablation"):
                trials = result["workloads"][workload][variant]["trials"]
                self.assertEqual(len(trials), 2)
                for trial in trials:
                    self.assertEqual(
                        set(trial.keys()),
                        {"peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"},
                    )
                self.assertEqual(result["summary"][workload][variant]["min_exact_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
