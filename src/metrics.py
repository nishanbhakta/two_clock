"""
metrics.py — Exact benchmark metric calculations matching `problem-statement.md`
and `evaluation.md`.

Metrics implemented:
  - Nearest-rank p95: 1-based index `ceil(0.95 * n)`
  - Burst:
      * Per-request TTFT = first commit_ms - scheduled_arrival_ms
      * Primary metric: p95 TTFT across all requests
      * Makespan = max(last commit_ms) - min(scheduled_arrival_ms)
      * Exact-request fraction = fraction matching oracle sequence & length
  - Streaming Pressure:
      * Per-steady-stream worst gap = max consecutive inter-token delta
      * Primary metric: p95 of steady-stream worst gaps
      * Guard metrics: p95 TTFT across all requests, makespan, exactness
  - 125% guard checks and normalized point preview (`20 * min(1, B / (2 * max(0.001, T)))`)
"""

from __future__ import annotations

import math
import statistics
from typing import Any


def nearest_rank_p95(values: list[float]) -> float:
    """Return the nearest-rank 95th percentile (1-based index ceil(0.95 * n))."""
    if not values:
        raise ValueError("Cannot compute nearest-rank p95 of an empty list.")
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return float(ordered[idx])


def compute_exact_fraction(
    token_ids_by_req: dict[str, list[int]],
    oracle_tokens: dict[str, list[int]] | None,
) -> float | None:
    """
    Compute the fraction of requests whose emitted sequence matches the oracle
    in both token IDs and length. Returns None if no oracle is provided.
    """
    if oracle_tokens is None:
        return None
    if not oracle_tokens:
        return 1.0
    exact_matches = sum(
        1
        for rid, expected in oracle_tokens.items()
        if token_ids_by_req.get(rid) == expected
    )
    return exact_matches / len(oracle_tokens)


def find_first_mismatch(
    token_ids_by_req: dict[str, list[int]],
    oracle_tokens: dict[str, list[int]],
) -> dict[str, Any] | None:
    """Return details for the first request/position that diverges from oracle."""
    for rid, expected in oracle_tokens.items():
        actual = token_ids_by_req.get(rid, [])
        limit = min(len(actual), len(expected))
        for pos in range(limit):
            if actual[pos] != expected[pos]:
                return {
                    "request_id": rid,
                    "position": pos,
                    "actual": actual[pos],
                    "expected": expected[pos],
                }
        if len(actual) != len(expected):
            return {
                "request_id": rid,
                "position": limit,
                "actual_len": len(actual),
                "expected_len": len(expected),
            }
    return None


def compute_trial_metrics(
    trial: dict[str, Any],
    workload: str,
    steady_ids: set[str] | None = None,
    oracle_tokens: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """
    Compute all competition metrics for a single trial record.

    `trial` must contain:
      - `peak_allocated_mib`
      - `token_ids` (dict[req_id, list[int]])
      - `scheduled_arrival_ms` (dict[req_id, float])
      - `commit_ms` (dict[req_id, list[float]])
    """
    scheduled: dict[str, float] = trial["scheduled_arrival_ms"]
    commits: dict[str, list[float]] = trial["commit_ms"]
    token_ids: dict[str, list[int]] = trial["token_ids"]

    req_ids = list(scheduled.keys())
    if not req_ids:
        raise ValueError("Trial has no requests.")

    ttfts_ms: dict[str, float] = {}
    all_first_commits: list[float] = []
    all_last_commits: list[float] = []

    for rid in req_ids:
        req_commits = commits[rid]
        if not req_commits:
            raise ValueError(f"Request {rid!r} has no commit timestamps.")
        ttfts_ms[rid] = float(req_commits[0]) - float(scheduled[rid])
        all_first_commits.append(float(req_commits[0]))
        all_last_commits.append(float(req_commits[-1]))

    earliest_arrival = min(float(scheduled[rid]) for rid in req_ids)
    latest_commit = max(all_last_commits)
    makespan_ms = latest_commit - earliest_arrival
    ttft_p95_ms = nearest_rank_p95(list(ttfts_ms.values()))
    exact_fraction = compute_exact_fraction(token_ids, oracle_tokens)

    result: dict[str, Any] = {
        "ttft_p95_ms": ttft_p95_ms,
        "makespan_ms": makespan_ms,
        "exact_fraction": exact_fraction,
        "peak_allocated_mib": float(trial["peak_allocated_mib"]),
    }

    if workload == "pressure":
        steady = steady_ids or set()
        if not steady:
            raise ValueError("Pressure metrics require non-empty steady_ids.")
        steady_max_gaps: dict[str, float] = {}
        for rid in sorted(steady):
            req_commits = commits[rid]
            if len(req_commits) < 2:
                raise ValueError(
                    f"Steady stream {rid!r} needs >= 2 commits for inter-token gaps, got {len(req_commits)}."
                )
            gaps = [
                float(req_commits[i]) - float(req_commits[i - 1])
                for i in range(1, len(req_commits))
            ]
            steady_max_gaps[rid] = max(gaps)

        result["worst_gap_p95_ms"] = nearest_rank_p95(list(steady_max_gaps.values()))
        result["steady_max_gaps_ms"] = steady_max_gaps

    return result


def summarize_variant_trials(
    trials: list[dict[str, Any]],
    workload: str,
    steady_ids: set[str] | None = None,
    oracle_tokens: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Aggregate 1+ trials using median across runs and lowest exactness fraction."""
    if not trials:
        raise ValueError("Cannot summarize an empty trial list.")

    per_trial = [
        compute_trial_metrics(t, workload=workload, steady_ids=steady_ids, oracle_tokens=oracle_tokens)
        for t in trials
    ]

    summary: dict[str, Any] = {
        "num_trials": len(per_trial),
        "median_ttft_p95_ms": float(statistics.median(m["ttft_p95_ms"] for m in per_trial)),
        "median_makespan_ms": float(statistics.median(m["makespan_ms"] for m in per_trial)),
        "max_peak_allocated_mib": max(m["peak_allocated_mib"] for m in per_trial),
        "per_trial": per_trial,
    }

    exact_vals = [m["exact_fraction"] for m in per_trial if m["exact_fraction"] is not None]
    summary["min_exact_fraction"] = min(exact_vals) if exact_vals else None

    if workload == "pressure":
        summary["median_worst_gap_p95_ms"] = float(
            statistics.median(m["worst_gap_p95_ms"] for m in per_trial)
        )

    return summary


def evaluate_against_baseline(
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
    workload: str,
) -> dict[str, Any]:
    """
    Apply official latency-eligibility guards and compute the single-trace
    normalized score preview `20 * min(1, B / (2 * max(0.001, T)))`.
    """
    min_exact = candidate_summary.get("min_exact_fraction")
    exact_ok = True if min_exact is None else (min_exact == 1.0)

    makespan_ratio = (
        candidate_summary["median_makespan_ms"] / max(0.001, baseline_summary["median_makespan_ms"])
    )
    makespan_guard_ok = makespan_ratio <= 1.25

    if workload == "burst":
        ttft_guard_ok = True
        b_primary = baseline_summary["median_ttft_p95_ms"]
        t_primary = candidate_summary["median_ttft_p95_ms"]
        eligible = exact_ok and makespan_guard_ok
    elif workload == "pressure":
        ttft_ratio = (
            candidate_summary["median_ttft_p95_ms"] / max(0.001, baseline_summary["median_ttft_p95_ms"])
        )
        ttft_guard_ok = ttft_ratio <= 1.25
        b_primary = baseline_summary["median_worst_gap_p95_ms"]
        t_primary = candidate_summary["median_worst_gap_p95_ms"]
        eligible = exact_ok and makespan_guard_ok and ttft_guard_ok
    else:
        raise ValueError(f"Unsupported workload: {workload!r}")

    if eligible:
        normalized_score_20 = 20.0 * min(1.0, b_primary / (2.0 * max(0.001, t_primary)))
    else:
        normalized_score_20 = 0.0

    return {
        "exact_ok": exact_ok,
        "makespan_guard_ok": makespan_guard_ok,
        "makespan_ratio": makespan_ratio,
        "ttft_guard_ok": ttft_guard_ok,
        "latency_eligible": eligible,
        "normalized_score_out_of_20": round(normalized_score_20, 2),
    }


def format_comparison_table(summary_by_workload: dict[str, dict[str, Any]]) -> str:
    """Format a compact console summary across workloads and variants."""
    lines: list[str] = []
    for workload, variants in summary_by_workload.items():
        lines.append(f"\n=== Workload: {workload.upper()} ===")
        if workload == "burst":
            lines.append(
                f"{'Variant':<12} {'Exact':>8} {'p95 TTFT (ms)':>15} {'Makespan (ms)':>15} "
                f"{'Peak MiB':>10} {'Guard':>8} {'Score/20':>9}"
            )
        else:
            lines.append(
                f"{'Variant':<12} {'Exact':>8} {'p95 Gap (ms)':>14} {'p95 TTFT (ms)':>15} "
                f"{'Makespan (ms)':>15} {'Peak MiB':>10} {'Guard':>8} {'Score/20':>9}"
            )

        for variant_name, info in variants.items():
            exact = info.get("min_exact_fraction")
            exact_str = f"{exact:.3f}" if exact is not None else "skipped"
            eval_info = info.get("vs_baseline", {})
            guard_str = "PASS" if eval_info.get("latency_eligible", True) else "FAIL"
            score_str = (
                f"{eval_info['normalized_score_out_of_20']:.2f}"
                if "normalized_score_out_of_20" in eval_info
                else "-"
            )

            if workload == "burst":
                lines.append(
                    f"{variant_name:<12} {exact_str:>8} "
                    f"{info['median_ttft_p95_ms']:>15.2f} "
                    f"{info['median_makespan_ms']:>15.2f} "
                    f"{info['max_peak_allocated_mib']:>10.1f} "
                    f"{guard_str:>8} {score_str:>9}"
                )
            else:
                lines.append(
                    f"{variant_name:<12} {exact_str:>8} "
                    f"{info['median_worst_gap_p95_ms']:>14.2f} "
                    f"{info['median_ttft_p95_ms']:>15.2f} "
                    f"{info['median_makespan_ms']:>15.2f} "
                    f"{info['max_peak_allocated_mib']:>10.1f} "
                    f"{guard_str:>8} {score_str:>9}"
                )
    return "\n".join(lines)
