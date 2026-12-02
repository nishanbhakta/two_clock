# Drafts on Two Clocks — Development Setup Guide (`read.md`)

> **Note:** This file documents the local development setup and initial inference scaffolding created for the **Drafts on Two Clocks** challenge, while keeping the original participant kit [README.md](README.md) intact.

---

## 1. Project Overview

**Drafts on Two Clocks** is a single-GPU LLM inference systems challenge. The goal is to build a local inference engine that manages concurrent arriving and running requests while balancing two competing latency clocks:

1. **Time To First Token (TTFT)** — how long newly arriving requests wait before committing their first token (measured in the **Burst** workload).
2. **Inter-token Gap / Worst Token Gap** — how long already-streaming requests stall between consecutive tokens when new prompts arrive (measured in the **Streaming Pressure** workload).

All optimizations must preserve **exact greedy output** matching the pinned target model:

- **Target Model:** `Qwen/Qwen2.5-1.5B` (base checkpoint, not instruct)
- **Pinned Target Revision:** `8faed761d45a263340a0528343f099c05c9a4323`
- **Optional Draft Model:** `Qwen/Qwen2.5-0.5B` (revision `060db6499f32faf8b98477b0a26969ef7d8b9987`)
- **Precision:** FP16 (`torch.float16`)
- **Framework / Library:** PyTorch + Hugging Face Transformers (`Qwen2ForCausalLM`)

At this stage (**Step 1: Environment & Model Setup**), the project provides configuration, model/tokenizer loading, manual autoregressive prefill/decode inference, and an 11-check environment verification suite. The scheduler and engine modules will be added incrementally in subsequent steps.

---

## 2. Development vs. Evaluation Hardware

The setup strictly separates hardware profiles from inference logic so you can learn and verify correctness locally before running timed experiments on Google Colab.

| Setting | Local Development (Laptop) | Official Competition (Colab) |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU | NVIDIA Tesla T4 (`1` GPU) |
| **VRAM** | 6 GB | 16 GB |
| **Compute Capability** | `(8, 6)` (Ampere) | `(7, 5)` (Turing) |
| **OS / IDE** | Windows / VS Code | Google Colab Linux runtime |
| **PyTorch** | CUDA 12.x compatible build | `2.12.0+cu126` |
| **TorchVision** | Matching CUDA build | `0.27.0+cu126` |
| **Transformers** | `5.15.1` | `5.15.1` |
| **Profile Key (`config.py`)** | `"rtx3050_laptop"` | `"colab_t4"` |

> **Important:** Never use local RTX 3050 timing measurements as official competition results. Use the laptop for setup, learning, and functional/correctness verification, then switch `DEVICE_PROFILE = "colab_t4"` in [config.py](config.py) and measure on a Colab T4.

---

## 3. Repository & Directory Structure

Below is the current workspace layout, separated into **newly created setup files** and **supplied participant kit files**:

```text
draft/
├── config.py                     # [Created] Centralized model, engine limits, hardware profiles & warmup config
├── load_model.py                 # [Created] Pinned tokenizer & FP16 model loader + memory & sanity checks
├── main.py                       # [Created] Manual autoregressive prefill + KV-cache decode demo
├── verify_setup.py               # [Created] 11-check environment, model, precision, and canary verifier
├── requirements.txt              # [Created] Local dependency pin (transformers==5.15.1)
├── read.md                       # [Created] This setup documentation
├── src/
│   └── __init__.py               # [Created] Package root for upcoming engine/scheduler/cache modules
├── tests/                        # [Created] Directory for upcoming unit & correctness tests
├── results/                      # [Created] Directory for upcoming practice/benchmark JSON outputs
│
├── README.md                     # [Kit] Original participant kit instructions
├── problem-statement.pdf / .md   # [Kit] Authoritative challenge specification
├── evaluation.pdf / .md          # [Kit] Official 100-point scoring rubric
├── submission.py                 # [Kit] Judge adapter interface stub (make_engine)
├── adapter-canary.json           # [Kit] Synthetic 4-token logits & tie-breaking check
├── public-workloads.json         # [Kit] Practice Burst & Streaming Pressure prompt definitions
├── colab.ipynb                   # [Kit] Colab T4 setup & input preparation notebook
└── benchmark/
    ├── prepare_inputs.py         # [Kit] Tokenizes public-workloads.json into public-inputs.json
    ├── requirements.txt          # [Kit] CPU tokenization dependency (transformers==5.15.1)
    ├── requirements-t4.txt       # [Kit] Pinned Colab T4 dependencies (torch/torchvision cu126 + transformers)
    └── setup_t4.py               # [Kit] Colab T4 installer & GPU verification script
```

Only the files needed for environment setup and basic manual inference have been created so far—no empty placeholder modules were generated.

---

## 4. Installation Instructions

### A. Local Windows Setup (RTX 3050)

Run the following commands in PowerShell or a terminal from the `draft/` directory:

1. **Install PyTorch & TorchVision with CUDA support:**

   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```

   *(If your NVIDIA driver supports an earlier CUDA toolkit, check `nvidia-smi` and use the matching PyTorch wheel index such as `cu124` or `cu121`.)*

2. **Install Transformers (`5.15.1`):**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Verify the environment and model:**

   ```powershell
   python verify_setup.py
   ```

4. *(Optional)* **Prepare tokenized public practice inputs (CPU-only):**

   ```powershell
   pip install -r benchmark/requirements.txt
   python benchmark/prepare_inputs.py --out public-inputs.json
   ```

### B. Google Colab Setup (Official T4 Environment)

When migrating to Colab, select **Runtime → Change runtime type → T4 GPU**, confirm the GPU with `nvidia-smi`, update `DEVICE_PROFILE = "colab_t4"` in [config.py](config.py), and run the kit's setup script:

```bash
python benchmark/setup_t4.py
```

`benchmark/setup_t4.py` uninstalls incompatible `torchaudio`, installs `benchmark/requirements-t4.txt` (`torch==2.12.0+cu126`, `torchvision==0.27.0+cu126`, `transformers==5.15.1`), and asserts a single Tesla T4 (`(7, 5)` compute capability) with working CUDA and `Qwen2ForCausalLM` imports.

---

## 5. Detailed Breakdown of Created Files

### `config.py`
Centralizes all configuration constants so engine logic stays portable and hardware-agnostic:

- **Model Identity:**
  - `MODEL_NAME = "Qwen/Qwen2.5-1.5B"`
  - `MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"`
  - `MODEL_PRECISION = "float16"`
  - `DRAFT_MODEL_NAME = "Qwen/Qwen2.5-0.5B"` and `DRAFT_MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"` (reserved for later speculative decoding exploration)
- **Benchmark Contract Limits:**
  - `MAX_ACTIVE_REQUESTS = 8`
  - `MAX_COMMITS_PER_STEP = 8`
  - `MAX_PROMPT_LENGTH = 768`
  - `MAX_OUTPUT_TOKENS = 64`
  - `BASELINE_PREFILL_CHUNK_SIZE = 128`
- **Hardware Profiles (`PROFILES`):**
  - `"rtx3050_laptop"` (`device="cuda"`, 6 GB VRAM, compute capability `(8, 6)`)
  - `"colab_t4"` (`device="cuda"`, 16 GB VRAM, compute capability `(7, 5)`)
  - Selected via `DEVICE_PROFILE` (currently `"rtx3050_laptop"`), exposing `DEVICE`.
- **Warmup & Variants:**
  - `WARMUP_REQUESTS`: the two spec-mandated warmup requests at time `0` (`"warmup-0"` with `[17] * 32` for `3` tokens, and `"warmup-1"` with `[21] * 160` for `3` tokens).
  - `VARIANTS = ["baseline", "optimized", "ablation"]`.

---

### `load_model.py`
Handles local loading of the pinned tokenizer and model (during official judging, `submission.py` uses `context.target` directly without reloading):

- **`load_tokenizer()`**: Loads `AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)` on CPU.
- **`load_model(device=None)`**:
  - Maps `MODEL_PRECISION` (`"float16"`) to `torch.float16`.
  - Loads `AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=dtype)` without `device_map`, then explicitly calls `.to(device)` and `model.eval()`.
  - Prints model class (`Qwen2ForCausalLM`), parameter count, weight dtype, and device.
- **`report_gpu_memory()`**: Reports `torch.cuda.memory_allocated()`, `torch.cuda.memory_reserved()`, and `torch.cuda.max_memory_allocated()` in MiB.
- **Direct execution (`python load_model.py`)**: Runs a 6-step check (CUDA availability, tokenizer encode check, model loading, memory usage, single forward pass under `torch.inference_mode()`, and `torch.argmax` tie-breaking verification).

---

### `main.py`
Demonstrates explicit, manual autoregressive inference without calling `model.generate()`, establishing the exact execution pattern our scheduled engine will later interleave across multiple requests:

- **`manual_greedy_generate(model, tokenizer, prompt, max_new_tokens=16, device="cuda")`**:
  1. Tokenizes the prompt with `add_special_tokens=False` and creates a `[1, seq_len]` `torch.long` tensor.
  2. **Prefill Pass** (inside `torch.inference_mode()`): Calls `model(input_ids=input_tensor, past_key_values=None, use_cache=True)` to process the prompt and build `past_key_values`.
  3. **First Token**: Extracts `logits[0, -1, :]` and takes `torch.argmax(...)` (returning the lowest index on ties) to commit the first token. Inspects `past_key_values` layer count and layer-0 key tensor shape `[batch, num_heads, seq_len, head_dim]`.
  4. **Decode Loop**: For each remaining token (`1 .. max_new_tokens - 1`), feeds only `[[next_token_id]]` along with `past_key_values=past_key_values` and `use_cache=True`, updates `past_key_values`, and selects the next greedy token while timing prefill and each decode step.
- **CLI Arguments**:
  - `--device`: Override device (`cuda` or `cpu`; defaults to `config.DEVICE` if CUDA is available, else `cpu`).
  - `--prompt`: Input text (default: `"The capital of France is"`).
  - `--max-tokens`: Number of tokens to generate (default: `16`).

---

### `verify_setup.py`
A standalone 11-check validation script (`python verify_setup.py`) that verifies the full local stack end-to-end:

1. **Python** — prints active Python version.
2. **PyTorch** — checks `torch` import and version.
3. **CUDA / GPU** — checks `torch.cuda.is_available()`, GPU name, compute capability, total VRAM (MiB), and CUDA version.
4. **Transformers** — checks `transformers` import, version, and `Qwen2ForCausalLM` availability.
5. **Tokenizer** — loads pinned `Qwen/Qwen2.5-1.5B` tokenizer, reports `vocab_size` and `eos_token_id`.
6. **Model loading** — calls `load_model(device=device)` and records load time.
7. **Precision & mode** — asserts `next(model.parameters()).dtype == torch.float16` and `not model.training`.
8. **GPU memory** — reports allocated and reserved MiB after model load.
9. **Forward pass** — encodes `"Hello"`, runs `model(input_ids=..., use_cache=True)` under `torch.inference_mode()`, verifies 3D logits shape, integer greedy token ID, and non-`None` KV cache.
10. **Argmax tie-breaking** — verifies `torch.argmax(torch.tensor([3.0, 5.0, 5.0, 2.0])).item() == 1` (lowest token ID wins ties).
11. **Adapter canary** — loads `adapter-canary.json` and verifies greedy argmax across `next_token_logits` yields `expected_token_ids` (`[5, 2, 0, 7]`), testing standard argmax, tie-breaking (`4` vs `4` -> `2`), and continuing past `eos_id` (`0`).

---

### `requirements.txt`
Pins `transformers==5.15.1` for local development and documents the PyTorch CUDA 12.6 wheel installation command (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`) so PyTorch can be matched cleanly to the local Windows CUDA environment.

---

## 6. Verification Commands

After installing dependencies, run these commands from `draft/`:

```powershell
# Run the full 11-check verification suite
python verify_setup.py

# Run the manual prefill + KV-cache decode demo
python main.py --prompt "The capital of France is" --max-tokens 16

# Optional: force CPU mode if testing without CUDA
python main.py --device cpu --max-tokens 8
```

---

## 7. Alignment with Competition Rules & Next Steps

### Benchmark Contract Requirements (for Upcoming Phases)
- **Adapter (`submission.py`)**: Export `make_engine(context, variant)` returning an engine with `step(arrivals, emit) -> None`, using `context.target`, `context.device`, `context.eos_id`, and `context.max_active` (`8`).
- **Execution Rules**:
  - Admit at most `8` active requests; queue excess arrivals.
  - Commit at most `8` tokens per request per `step()` call via `emit(request_id, token_id)`.
  - Generate exactly `output_tokens` tokens per request—do **not** stop on EOS.
  - Break logit ties in favor of the lowest token ID.
  - Never buffer ready tokens, read future arrivals, identify workload families from request IDs, or share prompt-derived cache state across fresh engine instances.

### Development Roadmap

| Phase | Planned Work |
| :--- | :--- |
| **Step 1 (Current)** | Environment setup, `config.py`, `load_model.py`, `main.py`, `verify_setup.py` |
| **Step 2** | Target-only **Baseline Engine** (FIFO admission up to 8 active, decode 1 token per decoding request in admission order, 128-token prefill chunk for oldest prefill request, 1 request per forward pass) |
| **Step 3** | Practice replay driver (warmup, monotonic host clock, Burst & Streaming Pressure trigger handling, peak GPU memory tracking via `torch.cuda.max_memory_allocated()`) |
| **Step 4** | Correctness test suite in `tests/` (canary, tie-breaking, EOS continuation, non-aligned prompts, >8 queued requests, exact oracle match) |
| **Step 5** | Optimization & Ablation variants (chunked prefill sizing, decode-aware scheduling, adaptive chunking, KV cache management) |
| **Step 6** | Colab T4 runs (3 trials × 3 variants × 2 workloads = 18 practice runs -> `results/practice.json`), `README.md` reproducible command, and 3–5 page `report.pdf` |
