"""Run the public Burst and Streaming Pressure practice workloads."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from config import MODEL_REVISION, WARMUP_REQUESTS
from load_model import load_model
from src.inference import forward_single_request, select_greedy_token
from src.kv_cache import supports_cache_position
from submission import make_engine


VARIANTS = ("baseline", "optimized", "ablation")
WORKLOADS = ("burst", "pressure")


class Context:
    def __init__(self, target: Any, device: str, eos_id: int | None, max_active: int = 8):
        self.target = target
        self.device = device
        self.eos_id = eos_id
        self.max_active = max_active


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _warmup(context: Context, variant: str) -> None:
    engine = make_engine(context, variant)
    engine.step(
        [dict(request) for request in WARMUP_REQUESTS],
        lambda _request_id, _token_id: None,
    )
    while engine.has_pending_work():
        engine.step([], lambda _request_id, _token_id: None)


def _oracle(model: Any, request: dict[str, Any], device: str) -> list[int]:
    use_cache_position = supports_cache_position(model)
    past = None
    logits = None
    prompt_ids = request["prompt_ids"]
    for start in range(0, len(prompt_ids), 128):
        logits, past = forward_single_request(
            model,
            prompt_ids[start : start + 128],
            past,
            device,
            use_cache_position,
        )

    if logits is None:
        raise ValueError(f"Request {request['request_id']!r} has an empty prompt.")
    token_id = select_greedy_token(logits[0, -1, :])
    output = [token_id]
    while len(output) < request["output_tokens"]:
        logits, past = forward_single_request(
            model, [output[-1]], past, device, use_cache_position
        )
        output.append(select_greedy_token(logits[0, -1, :]))
    return output


def _p95(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot calculate p95 without values.")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_replay(
    context: Context,
    workload_name: str,
    fixture: list[dict[str, Any]],
    variant: str,
    trial: int,
    timeout_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    engine = make_engine(context, variant)
    indexed = list(enumerate(fixture))
    records: dict[str, dict[str, Any]] = {}
    steady_ids: set[str] = set()
    scheduled: dict[str, float] = {}

    for _, request in indexed:
        request_id = str(request["request_id"])
        if request_id in records:
            raise ValueError(f"Duplicate request_id {request_id!r} in {workload_name}.")
        if workload_name == "burst" or request.get("steady", False):
            scheduled[request_id] = float(request["arrival_ms"])
            records[request_id] = {
                "token_ids": [],
                "scheduled_arrival_ms": float(request["arrival_ms"]),
                "commit_ms": [],
            }
            if request.get("steady", False):
                steady_ids.add(request_id)

    if workload_name == "pressure" and len(steady_ids) != 4:
        raise ValueError(f"Expected four steady streams; found {len(steady_ids)}.")

    delayed = [
        (index, request)
        for index, request in indexed
        if workload_name == "pressure" and not request.get("steady", False)
    ]
    trigger_ms: float | None = None
    emitted_by_request: dict[str, int] = {}
    start = time.perf_counter()
    released_ids: set[str] = set()

    def emit(request_id: str, token_id: int) -> None:
        request_id = str(request_id)
        commit_ms = (time.perf_counter() - start) * 1000
        if request_id not in records:
            raise RuntimeError(f"Engine emitted an unknown request {request_id!r}.")
        records[request_id]["token_ids"].append(int(token_id))
        records[request_id]["commit_ms"].append(commit_ms)
        emitted_by_request[request_id] = emitted_by_request.get(request_id, 0) + 1

        nonlocal trigger_ms
        if (
            workload_name == "pressure"
            and trigger_ms is None
            and request_id in steady_ids
            and emitted_by_request[request_id] == 4
        ):
            trigger_ms = commit_ms
            for _, request in delayed:
                delayed_id = str(request["request_id"])
                scheduled[delayed_id] = trigger_ms + float(request["arrival_ms"])
                records[delayed_id] = {
                    "token_ids": [],
                    "scheduled_arrival_ms": scheduled[delayed_id],
                    "commit_ms": [],
                }

    try:
        while True:
            elapsed_ms = (time.perf_counter() - start) * 1000
            if (time.perf_counter() - start) > timeout_s:
                raise TimeoutError(
                    f"{workload_name}/{variant}/trial-{trial} exceeded {timeout_s:.0f}s."
                )

            due = [
                (index, request)
                for index, request in indexed
                if str(request["request_id"]) not in released_ids
                and str(request["request_id"]) in scheduled
                and scheduled[str(request["request_id"])] <= elapsed_ms
            ]
            due.sort(key=lambda pair: (scheduled[str(pair[1]["request_id"])], pair[0]))
            arrivals = []
            for _, request in due:
                request_id = str(request["request_id"])
                released_ids.add(request_id)
                arrivals.append(
                    {
                        "request_id": request_id,
                        "arrival_ms": scheduled[request_id],
                        "prompt_ids": request["prompt_ids"],
                        "output_tokens": request["output_tokens"],
                    }
                )

            if not engine.has_pending_work() and not arrivals:
                if len(released_ids) == len(fixture):
                    break
                future_times = [
                    scheduled[str(request["request_id"])]
                    for _, request in indexed
                    if str(request["request_id"]) not in released_ids
                    and str(request["request_id"]) in scheduled
                ]
                if not future_times:
                    if workload_name == "pressure" and trigger_ms is None:
                        raise RuntimeError("Pressure replay ended before its fourth-token trigger.")
                    raise RuntimeError("Replay has unreleased requests but no scheduled release.")
                delay_s = max(0.0, (min(future_times) - elapsed_ms) / 1000)
                if delay_s:
                    time.sleep(delay_s)
                continue

            engine.step(arrivals, emit)

        _sync(context.device)
    finally:
        _sync(context.device)

    expected_ids = {str(request["request_id"]) for request in fixture}
    if set(records) != expected_ids:
        raise RuntimeError("Replay did not record every request.")
    for request in fixture:
        request_id = str(request["request_id"])
        if len(records[request_id]["token_ids"]) != int(request["output_tokens"]):
            raise RuntimeError(
                f"{request_id} emitted {len(records[request_id]['token_ids'])} tokens; "
                f"expected {request['output_tokens']}."
            )

    duration_ms = (time.perf_counter() - start) * 1000
    if context.device.startswith("cuda"):
        peak_mib = torch.cuda.max_memory_allocated(context.device) / (1024**2)
    else:
        peak_mib = 0.0
    trial_record: dict[str, Any] = {"peak_allocated_mib": peak_mib}
    trial_record.update(records)

    ttft = [
        record["commit_ms"][0] - record["scheduled_arrival_ms"]
        for record in records.values()
    ]
    makespan = max(record["commit_ms"][-1] for record in records.values()) - min(
        record["scheduled_arrival_ms"] for record in records.values()
    )
    metrics: dict[str, Any] = {
        "duration_ms": duration_ms,
        "ttft_p95_ms": _p95(ttft),
        "makespan_ms": makespan,
        "exact_request_fraction": None,
    }
    if workload_name == "pressure":
        stream_gaps = [
            max(b - a for a, b in zip(records[request_id]["commit_ms"],
                                      records[request_id]["commit_ms"][1:]))
            for request_id in steady_ids
        ]
        metrics["worst_gap_p95_ms"] = _p95(stream_gaps)
        metrics["trigger_ms"] = trigger_ms
    return trial_record, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--device", default=None, help="Defaults to config.DEVICE.")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")

    if not args.inputs.is_file():
        raise FileNotFoundError(
            f"{args.inputs} not found. Run benchmark/prepare_inputs.py first."
        )
    public = json.loads(args.inputs.read_text(encoding="utf-8"))
    for name in WORKLOADS:
        if name not in public or not isinstance(public[name], list):
            raise ValueError(f"Input file must contain a {name!r} request list.")

    import transformers

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device=device)
    context = Context(model, device, getattr(model.config, "eos_token_id", None))
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    result: dict[str, Any] = {
        "environment": {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": MODEL_REVISION,
        },
        "workloads": {
            name: {variant: {"trials": []} for variant in VARIANTS}
            for name in WORKLOADS
        },
    }

    oracle_outputs: dict[str, dict[str, list[int]]] = {}
    print(f"Device: {device} ({gpu_name})")
    print(f"Trials per variant/workload: {args.trials}; deadline: {args.timeout:.0f}s per replay")

    for workload_name in WORKLOADS:
        fixture = public[workload_name]
        print(f"\nChecking oracle outputs for {workload_name}...")
        oracle_outputs[workload_name] = {
            str(request["request_id"]): _oracle(model, request, device)
            for request in fixture
        }

        for variant in VARIANTS:
            for trial in range(1, args.trials + 1):
                print(f"Warmup: {workload_name}/{variant}/trial-{trial}")
                _warmup(context, variant)
                _sync(device)
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats(device)

                print(f"Running: {workload_name}/{variant}/trial-{trial}")
                trial_record, metrics = _run_replay(
                    context, workload_name, fixture, variant, trial, args.timeout
                )
                exact = sum(
                    trial_record[str(request["request_id"])]["token_ids"]
                    == oracle_outputs[workload_name][str(request["request_id"])]
                    for request in fixture
                )
                metrics["exact_request_fraction"] = exact / len(fixture)
                result["workloads"][workload_name][variant]["trials"].append(trial_record)
                _atomic_write(args.out, result)

                summary = (
                    f"exact={exact}/{len(fixture)} "
                    f"TTFT-p95={metrics['ttft_p95_ms']:.1f}ms "
                    f"makespan={metrics['makespan_ms']:.1f}ms "
                    f"peak={trial_record['peak_allocated_mib']:.1f}MiB"
                )
                if "worst_gap_p95_ms" in metrics:
                    summary += f" worst-gap-p95={metrics['worst_gap_p95_ms']:.1f}ms"
                print(f"Completed {workload_name}/{variant}/trial-{trial}: {summary}")

    print(f"\nPractice results written to {args.out}")
    print("Note: use a Colab T4 for submission-quality timings.")


if __name__ == "__main__":
    main()
