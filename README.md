# Drafts on Two Clocks — Single-GPU Inference Engine

Local FP16 inference engine for **`Qwen/Qwen2.5-1.5B`** (`8faed761d45a263340a0528343f099c05c9a4323`) balancing **Burst TTFT** and **Streaming Pressure inter-token gap** while preserving greedy oracle parity.

---

## 1. Install & Environment Setup

### Google Colab Tesla T4 (Official Evaluation Environment)
Select **Runtime → Change runtime type → T4 GPU**, confirm `nvidia-smi` shows a Tesla T4, then install the pinned T4 stack (`torch==2.12.0+cu126`, `transformers==5.15.1`):

```bash
python -m pip install -r benchmark/requirements-t4.txt
python benchmark/setup_t4.py
```

### Local Development (Optional CPU / Dev GPU)
```bash
python -m pip install -r requirements.txt
```
*(Install a matching CUDA build of PyTorch first if using a local NVIDIA GPU; local timings must not substitute for Colab T4 measurements.)*

---

## 2. Reproducing `results/practice.json`

Prepare the tokenized practice inputs (`public-inputs.json`) if not already present, then run the single practice command from the repository root:

```bash
python benchmark/prepare_inputs.py --out public-inputs.json
python run_benchmark.py --trials 3 --out results/practice.json
```

*(Note: [run_benchmark.py](run_benchmark.py) also auto-generates `public-inputs.json` from `public-workloads.json` if missing, so `python run_benchmark.py --trials 3 --out results/practice.json` reproduces [results/practice.json](results/practice.json) end-to-end across `baseline`, `optimized`, and `ablation`.)*

### Verification & Stress Tools
- **Unit test suite (23 tests):**
  ```bash
  python -m unittest tests/test_baseline.py tests/test_benchmark_driver.py tests/test_optimized.py tests/test_invariants.py -v
  ```
- **Adversarial / stress input generator:**
  ```bash
  python benchmark/generate_stress_inputs.py
  python run_benchmark.py --inputs stress-inputs/seed_456.json --trials 1 --out results/stress_seed_456.json
  ```

---

## 3. Design Entry Points

| Path | Role |
| --- | --- |
| [`submission.py`](submission.py) | Judge adapter exporting `make_engine(context, variant)` (`baseline`, `optimized`, `ablation`) with fresh per-instance state |
| [`config.py`](config.py) | Pinned model checkpoint, contract limits (`max_active=8`, `max_commits_per_step=8`), and scheduler/cache thresholds |
| [`src/engine.py`](src/engine.py) | `BaselineEngine.step(arrivals, emit)` orchestrating admission, decode/speculation, prefill, and retirement |
| [`src/request_manager.py`](src/request_manager.py) | `RequestState` KV ownership, FIFO queue/admission (`<= 8` active), and immediate cache retirement |
| [`src/scheduler.py`](src/scheduler.py) | `BaselineScheduler` (`128`-chunk `M=1`) and `AdaptiveChunkScheduler` (`48/128/256` chunks + contention-gated speculation) |
| [`src/row_decode.py`](src/row_decode.py) | GEMM-batched linear projections (`[M, 1, K]`) paired with unpadded per-request `q_len=1` attention (`DynamicCache`) |
| [`src/decode.py`](src/decode.py) | Single-request `run_decode_step` and `run_batched_decode_step` with Tier-1 FP16 near-tie guard (`margin <= 0.20`) |
| [`src/speculative.py`](src/speculative.py) | Zero-VRAM trailing `2–4`-gram prompt lookup (`propose_lookup_tokens`) and `q_len=1` row-batched speculative verification |
| [`src/prefill.py`](src/prefill.py) & [`src/prefix_cache.py`](src/prefix_cache.py) | Chunked prefill and intra-replay LRU trie (`32`-token blocks, `max_blocks=128`) cloning tensors for strict cache isolation |
| [`run_benchmark.py`](run_benchmark.py), [`src/benchmark_driver.py`](src/benchmark_driver.py), [`src/metrics.py`](src/metrics.py) | Warmup, peak VRAM reset/capture, monotonic timestamping, `128`-chunked oracle check, and scoring (`evaluation.md`) |

---

## 4. Variants Implemented

- **`baseline`:** Fixed `128`-token prefill chunk, `1` request per forward (`M=1`), FIFO admission (`<= 8`).
- **`ablation`:** Length-unpadded `row_decode` (`M >= 2` batched projections + per-request `q_len=1` SDPA + Tier-1 `0.20` tie guard) and adaptive `64 / 128 / 256` prefill chunks, with `PrefixCache` and speculative verification disabled.
- **`optimized`:** Adds intra-replay `PrefixCache` (`block_size=32`, `max_blocks=128`), prompt-lookup speculative verification (`max_draft=6` when `prefill_request is None`), and `48 / 128 / 256` adaptive chunking on top of `row_decode` + Tier-1 `0.20` tie guard.

---

## 5. Submission Artifacts

- [`README.md`](README.md) — Install, reproducing command, and architecture entry points
- [`submission.py`](submission.py) — Benchmark adapter exporting `make_engine`
- [`requirements.txt`](requirements.txt) — Additional dependencies (`transformers==5.15.1`)
- [`report.pdf`](report.pdf) — Project report (hypothesis, design, Colab T4 measurements, analysis, contributions)
- [`results/practice.json`](results/practice.json) — Raw 18-trial Colab T4 output (`baseline`, `optimized`, `ablation` across Burst & Pressure)

## References
- [Problem statement](problem-statement.md) · [Scoring rules](evaluation.md)
- [Pinned Qwen2.5-1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) · [Optional Qwen2.5-0.5B draft](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
