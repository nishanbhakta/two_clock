"""
benchmark_driver.py — Practice replay driver for Burst and Streaming Pressure.

Implements the exact replay protocol from `problem-statement.md`:
  1. Warmup before each (workload, variant) using the 2 spec warmup requests.
  2. Reset CUDA peak memory stats before each fresh replay.
  3. Create a fresh engine via `submission.make_engine(context, variant)`.
  4. Use a host monotonic clock (`time.perf_counter()`):
       - Burst: release requests at fixed `arrival_ms`.
       - Pressure: release `steady=True` streams at time zero; hold back other
         requests until the first 4th-token commit among steady streams
         (`trigger_ms`), then schedule them at `trigger_ms + offset_ms`.
       - Strip `"steady"` before passing request dicts to `engine.step`.
       - Timestamp every host-ready token inside `emit(request_id, token_id)`.
       - Enforce <= 8 commits per request per step, exact token budgets, and
         the 90-second replay deadline.
  5. Compute independent 128-token-chunked single-request oracle outputs for
     exactness verification (`exact_request_fraction`).
"""

from __future__ import annotations

import platform
import time
from copy import deepcopy
from typing import Any, Callable

import torch

from config import (
    BASELINE_PREFILL_CHUNK_SIZE,
    MAX_COMMITS_PER_STEP,
    MODEL_REVISION,
    WARMUP_REQUESTS,
)
from src.inference import forward_single_request, select_greedy_token
from src.kv_cache import supports_cache_position
from src.metrics import (
    evaluate_against_baseline,
    find_first_mismatch,
    summarize_variant_trials,
)


REPLAY_DEADLINE_MS = 90_000.0


def _strip_steady(req: dict[str, Any], scheduled_arrival_ms: float) -> dict[str, Any]:
    """Return a clean Request dict matching `submission.Request` (without `steady`)."""
    return {
        "request_id": str(req["request_id"]),
        "arrival_ms": float(scheduled_arrival_ms),
        "prompt_ids": list(req["prompt_ids"]),
        "output_tokens": int(req["output_tokens"]),
    }


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _wait_until_ms(start_s: float, target_ms: float) -> None:
    """Wait until host monotonic clock reaches `target_ms` with low wakeup jitter."""
    while True:
        elapsed_ms = (time.perf_counter() - start_s) * 1000.0
        remaining_s = (target_ms - elapsed_ms) / 1000.0
        if remaining_s <= 0.0:
            return
        if remaining_s > 0.015:
            time.sleep(remaining_s - 0.010)
        elif remaining_s > 0.002:
            time.sleep(0.001)


def compute_oracle_outputs(
    model: Any,
    requests: list[dict[str, Any]],
    device: str,
    chunk_size: int = BASELINE_PREFILL_CHUNK_SIZE,
) -> dict[str, list[int]]:
    """
    Run each request alone with 128-token chunked prefill and greedy argmax
    to produce the exact reference token sequences (`evaluation.md`).
    """
    use_cache_pos = supports_cache_position(model)
    oracle: dict[str, list[int]] = {}

    for req in requests:
        rid = str(req["request_id"])
        prompt_ids = list(req["prompt_ids"])
        budget = int(req["output_tokens"])

        past = None
        last_logits = None
        for start in range(0, len(prompt_ids), chunk_size):
            chunk = prompt_ids[start : start + chunk_size]
            last_logits, past = forward_single_request(
                model=model,
                token_ids=chunk,
                past_key_values=past,
                device=device,
                use_cache_position=use_cache_pos,
            )

        assert last_logits is not None
        tokens = [select_greedy_token(last_logits[0, -1, :])]
        while len(tokens) < budget:
            logits, past = forward_single_request(
                model=model,
                token_ids=[tokens[-1]],
                past_key_values=past,
                device=device,
                use_cache_position=use_cache_pos,
            )
            tokens.append(select_greedy_token(logits[0, -1, :]))

        oracle[rid] = tokens

    return oracle


def run_warmup(
    engine_factory: Callable[[Any, str], Any],
    context: Any,
    variant: str,
) -> None:
    """Warm up a variant using the spec-defined synthetic warmup requests."""
    engine = engine_factory(context, variant)
    expected = {req["request_id"]: int(req["output_tokens"]) for req in WARMUP_REQUESTS}
    emitted_counts = {rid: 0 for rid in expected}

    def emit(rid: str, _tok: int) -> None:
        emitted_counts[rid] += 1

    arrivals = [deepcopy(req) for req in WARMUP_REQUESTS]
    engine.step(arrivals, emit)
    while sum(emitted_counts.values()) < sum(expected.values()):
        engine.step([], emit)

    _sync_if_cuda(context.device)


def run_single_replay(
    engine_factory: Callable[[Any, str], Any],
    context: Any,
    variant: str,
    requests: list[dict[str, Any]],
    workload_kind: str,
    deadline_ms: float = REPLAY_DEADLINE_MS,
) -> dict[str, Any]:
    """
    Execute one timed replay of `workload_kind` (`"burst"` or `"pressure"`).

    Returns a trial dict matching the `results/practice.json` schema:
      - `peak_allocated_mib`
      - `token_ids`
      - `scheduled_arrival_ms`
      - `commit_ms`
    """
    if workload_kind not in ("burst", "pressure"):
        raise ValueError(f"Invalid workload_kind: {workload_kind!r}")

    use_cuda = context.device.startswith("cuda") and torch.cuda.is_available()
    _sync_if_cuda(context.device)
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    engine = engine_factory(context, variant)

    # Index requests in fixture order so tie-breaking on arrival_ms preserves fixture order.
    indexed = list(enumerate(requests))
    total_requests = len(indexed)
    budgets = {str(req["request_id"]): int(req["output_tokens"]) for req in requests}

    token_ids: dict[str, list[int]] = {rid: [] for rid in budgets}
    commit_ms: dict[str, list[float]] = {rid: [] for rid in budgets}
    scheduled_arrival_ms: dict[str, float] = {}

    steady_ids: set[str] = set()
    pending_releases: list[tuple[float, int, dict[str, Any]]] = []
    held_back: list[tuple[int, dict[str, Any]]] = []

    if workload_kind == "burst":
        for fix_idx, req in indexed:
            t_arr = float(req["arrival_ms"])
            scheduled_arrival_ms[str(req["request_id"])] = t_arr
            pending_releases.append((t_arr, fix_idx, req))
        pending_releases.sort(key=lambda item: (item[0], item[1]))
    else:
        for fix_idx, req in indexed:
            rid = str(req["request_id"])
            if req.get("steady", False):
                steady_ids.add(rid)
                t_arr = float(req["arrival_ms"])
                scheduled_arrival_ms[rid] = t_arr
                pending_releases.append((t_arr, fix_idx, req))
            else:
                held_back.append((fix_idx, req))
        pending_releases.sort(key=lambda item: (item[0], item[1]))
        if not steady_ids:
            raise ValueError("Streaming Pressure workload requires at least one `steady=True` request.")

    released_ids: set[str] = set()
    completed_requests = 0
    trigger_ms: float | None = None

    start_s = time.perf_counter()

    while completed_requests < total_requests:
        now_ms = (time.perf_counter() - start_s) * 1000.0
        if now_ms > deadline_ms:
            raise TimeoutError(
                f"Replay exceeded {deadline_ms:.0f} ms deadline "
                f"({completed_requests}/{total_requests} completed)."
            )

        # If no work is currently inside the engine, sleep until the next scheduled arrival.
        in_flight = len(released_ids) - completed_requests
        if in_flight == 0 and pending_releases and pending_releases[0][0] > now_ms:
            _wait_until_ms(start_s, pending_releases[0][0])
            now_ms = (time.perf_counter() - start_s) * 1000.0

        due_arrivals: list[dict[str, Any]] = []
        while pending_releases and pending_releases[0][0] <= now_ms:
            sched_ms, _fix_idx, raw_req = pending_releases.pop(0)
            rid = str(raw_req["request_id"])
            released_ids.add(rid)
            due_arrivals.append(_strip_steady(raw_req, sched_ms))

        step_commit_counts: dict[str, int] = {}

        def emit(rid: str, tok: int) -> None:
            nonlocal completed_requests, trigger_ms

            if not isinstance(rid, str):
                raise TypeError(f"emit request_id must be str, got {type(rid).__name__}")
            if isinstance(tok, bool) or not isinstance(tok, int):
                raise TypeError(f"emit token_id must be Python int, got {type(tok).__name__}")
            if rid not in released_ids:
                raise RuntimeError(f"Engine emitted token for unreleased/unknown request {rid!r}")

            step_commit_counts[rid] = step_commit_counts.get(rid, 0) + 1
            if step_commit_counts[rid] > MAX_COMMITS_PER_STEP:
                raise RuntimeError(
                    f"Request {rid!r} exceeded {MAX_COMMITS_PER_STEP} commits in one step."
                )

            if len(token_ids[rid]) >= budgets[rid]:
                raise RuntimeError(
                    f"Request {rid!r} exceeded output budget ({budgets[rid]})."
                )

            elapsed_ms = (time.perf_counter() - start_s) * 1000.0
            token_ids[rid].append(tok)
            commit_ms[rid].append(elapsed_ms)

            if len(token_ids[rid]) == budgets[rid]:
                completed_requests += 1

            # Trigger delayed Pressure arrivals on the first 4th-token commit among steady streams.
            if (
                workload_kind == "pressure"
                and trigger_ms is None
                and rid in steady_ids
                and len(token_ids[rid]) == 4
            ):
                trigger_ms = elapsed_ms
                for fix_idx, delayed_req in held_back:
                    d_rid = str(delayed_req["request_id"])
                    abs_arrival = trigger_ms + float(delayed_req["arrival_ms"])
                    scheduled_arrival_ms[d_rid] = abs_arrival
                    pending_releases.append((abs_arrival, fix_idx, delayed_req))
                held_back.clear()
                pending_releases.sort(key=lambda item: (item[0], item[1]))

        engine.step(due_arrivals, emit)

    _sync_if_cuda(context.device)
    peak_mib = (
        float(torch.cuda.max_memory_allocated() / (2 ** 20))
        if use_cuda
        else 0.0
    )

    return {
        "peak_allocated_mib": round(peak_mib, 3),
        "token_ids": token_ids,
        "scheduled_arrival_ms": scheduled_arrival_ms,
        "commit_ms": commit_ms,
    }


def collect_environment_metadata(device: str) -> dict[str, Any]:
    """Record hardware and pinned software versions for `results/practice.json`."""
    import transformers

    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = f"CPU ({platform.processor() or platform.machine()})"

    return {
        "gpu": gpu_name,
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "target_revision": MODEL_REVISION,
    }


def run_practice_suite(
    engine_factory: Callable[[Any, str], Any],
    context: Any,
    inputs: dict[str, list[dict[str, Any]]],
    variants: list[str] | tuple[str, ...] = ("baseline", "optimized", "ablation"),
    workloads: list[str] | tuple[str, ...] = ("burst", "pressure"),
    trials_per_variant: int = 3,
    verify_oracle: bool = True,
    environment_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run the full practice benchmark suite across variants and workloads.

    Default setup runs 3 variants x 2 workloads x 3 trials = 18 timed replays,
    plus warmup before each (workload, variant) pair and oracle verification.
    """
    oracle_by_workload: dict[str, dict[str, list[int]] | None] = {}
    for w_name in workloads:
        if verify_oracle:
            oracle_by_workload[w_name] = compute_oracle_outputs(
                model=context.target,
                requests=inputs[w_name],
                device=context.device,
            )
        else:
            oracle_by_workload[w_name] = None

    workloads_out: dict[str, dict[str, Any]] = {}
    summary_out: dict[str, dict[str, Any]] = {}

    for w_name in workloads:
        w_requests = inputs[w_name]
        steady_ids = {
            str(req["request_id"])
            for req in w_requests
            if req.get("steady", False)
        }
        oracle_tokens = oracle_by_workload[w_name]

        workloads_out[w_name] = {}
        summary_out[w_name] = {}

        for variant in variants:
            run_warmup(engine_factory, context, variant)

            variant_trials: list[dict[str, Any]] = []
            for _trial_idx in range(trials_per_variant):
                trial_record = run_single_replay(
                    engine_factory=engine_factory,
                    context=context,
                    variant=variant,
                    requests=w_requests,
                    workload_kind=w_name,
                )
                if oracle_tokens is not None:
                    mismatch = find_first_mismatch(trial_record["token_ids"], oracle_tokens)
                    if mismatch is not None:
                        print(
                            f"  [!] Mismatch in {w_name}/{variant} trial {_trial_idx + 1}: "
                            f"{mismatch}"
                        )
                variant_trials.append(trial_record)

            workloads_out[w_name][variant] = {"trials": variant_trials}
            summary_out[w_name][variant] = summarize_variant_trials(
                trials=variant_trials,
                workload=w_name,
                steady_ids=steady_ids if w_name == "pressure" else None,
                oracle_tokens=oracle_tokens,
            )

        if "baseline" in summary_out[w_name]:
            base_summary = summary_out[w_name]["baseline"]
            for variant in variants:
                summary_out[w_name][variant]["vs_baseline"] = evaluate_against_baseline(
                    baseline_summary=base_summary,
                    candidate_summary=summary_out[w_name][variant],
                    workload=w_name,
                )

    env_meta = (
        environment_override
        if environment_override is not None
        else collect_environment_metadata(context.device)
    )

    return {
        "environment": env_meta,
        "workloads": workloads_out,
        "summary": summary_out,
    }
