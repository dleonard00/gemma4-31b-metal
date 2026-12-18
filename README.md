# gemma4-31b-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mlx-community/gemma-4-31b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit)** (native MLX 8-bit `g=64` dense 31B Gemma 4) paired with **[`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2)** speculative decoding (quantized on load to Q4_0 NAX + Unified Bayes Adaptive Speculative Tree + Batched `c2..c4` verification) on Apple Silicon.

**100% Mathematically Lossless:** Exact MLX8 target verification (`6/6` prefix-120 parity vs MLX, `6/6` c1 & `4/4` c4 greedy parity, exact top-5 logit ordering) with lossless Leviathan/Chen + Simpson-calibrated `T>0` rejection sampling (`4.54` tokens emitted per verify cycle).

### Headline Verified Results (Move 37 R3 — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`, auto `GEMMA4_MAX_TREE_BR=2`)

| Metric | Control 0 (`mlx 0.32.5`) | Move 37 R1 | Move 37 R2 | **Move 37 R3 Winner** | Gain vs C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `3.23 s` (load) | `4.70 s` | `11.22 s` | **`4.76 s`** | **`2.36×` vs R2** |
| **Memory RSS / Swap Delta** | — | `47.64 GiB` | `45.06 GiB` / `0 MB` | **`37.19 GiB` cold (`37.23 GiB` end) / `0.0 MB`** | **`-10.4 GiB` vs R1** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `22.30 tok/s` | `85.12` med / `95.25` peak | `84.54` med / `98.09` peak | **`88.52 tok/s` med / `97.25 tok/s` peak** (`88.95` A/B) | **`3.97×` vs C0** (`97.3` math, `95.0` code) |
| **`c1 T=0.6` (Lossless Spec)** | — | `76.08` med / `95.59` peak | `79.18` med / `98.94` peak | **`77.23 tok/s` med / `90.09 tok/s` peak** | **`3.46×` vs C0** |
| **Thinking Mode (`<\|channel>thought`)** | — | `109.69 tok/s` | `108.90 tok/s` | **`103.45 tok/s` dec (`105.52` e2e)** | Exact `399` PASS |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `160.60` e2e / `209.07` sum | `169.44` e2e / `216.16` sum | **`187.87 tok/s` agg e2e / `236.94 tok/s` sum** | **`8.42×` vs C0 c1** (`+10.9%` vs R2) |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | — | — | **`159.22 tok/s` agg e2e / `199.29 tok/s` sum** | Batched `c2..c4` DFlash2 |
| **`4K` Cold Prefill (`5,058` tok)** | `1,462.5 tok/s` | `1,397.5 tok/s` | `1,454.9 tok/s` | **`1,470.3 tok/s`** (`3.44 s` TTFT, needle PASS) | Beats MLX C0 |
| **`4K` Warm Prefix Cache TTFT** | — | `982.0 ms` | `85.1 ms` | **`85.2 ms`** (`5,049` cached, **`40.4×`** cold) | **`11.5×` vs R1** |
| **`16K` Cold / Warm Prefix Cache (`22.5K` tok)** | — | — | — | **`1,278–1,365 tok/s`** / **`133.2 ms`** (`22,449` cached, **`131.9×`** cold) | **`3/3` Needle PASS** |
| **Anthropic `/v1/messages` (Sync & SSE)** | — | Sync only | Sync only | **`2/2 PASS`** (`399` sync / `42` SSE) | Full SSE streaming |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`, auto `GEMMA4_MAX_TREE_BR=4`)

| Metric | Move 37 R2 Baseline | **Move 37 R3 Winner** | Gain |
| --- | ---: | ---: | --- |
| **Cold Startup / Peak RSS / Swap** | `6.75 s` / `41.09 GiB` / `216.7 MB` | **`4.65 s` / `37.21 GiB` / `0.0 MB`** | **`-31%` start, `-3.88 GiB` RAM, `0 MB` swap** |
| **`c1 T=0.0` (6 diverse prompts)** | `53.09` med / `61.33` peak | **`64.93 tok/s` med / `76.29 tok/s` peak** | **`+22.3%` med / `+24.4%` peak** |
| **`c1 T=0.6` Median / Peak** | `45.86 tok/s` | **`51.43 tok/s` med / `68.66 tok/s` peak** | **`+12.1%`** |
| **`c4` Concurrent (`T=0.0` / `T=0.6`)** | `86.78` / `86.25 tok/s` e2e | **`94.81` / `95.81 tok/s` agg e2e** (`147.1` / `140.9` sum) | **`+9.3%` / `+11.1%`** |
| **`4K` Cold / Warm Prefix Cache TTFT** | `636.6 tok/s` / `138.7 ms` | **`640.0 tok/s` / `122.8 ms`** (`4,108/4,128` cached) | **`-11.5%` warm TTFT** |
| **`16K` Cold / Warm Prefix Cache TTFT** | `611.5 tok/s` / `171.4 ms` | **`610.8 tok/s` / `163.0 ms`** (`3/3` Needle PASS) | **`-4.9%` warm TTFT** |
| **Thinking / Anthropic `/v1/messages`** | `61.26 tok/s` / Sync only | **`74.01 tok/s` (`+20.8%`) / `2/2 PASS` (Sync + SSE)** | Full SSE streaming |

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU + Hardware NAX (`990.7 GB/s` DRAM), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Portable Target:** **Apple M5 Max MacBook Pro (128 GB unified memory)** — 40-core Metal 4.1 GPU + Hardware NAX (`~554 GB/s` DRAM); runs at `37.2 GiB` peak RSS with `0.0 MB` swap.
- **Minimum Memory:** **≥ 64 GB unified memory** recommended (`~37.2 GiB` RSS for MLX8 31B weights + Q4_0 DFlash2 + 4 concurrent `32K` KV slots + lazy GPU prefix pool).
- **Toolchain:** Xcode Command Line Tools (`xcrun metal`, `xcrun metallib`, `clang++` C++20) and [`uv`](https://docs.astral.sh/uv/).

---

## Intended Model Weights

Download both the MLX 8-bit target checkpoint and the RedHatAI DFlash2 speculative drafter using `hf`:

- **Target Model (MLX 8-bit):** [`mlx-community/gemma-4-31b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit) (`~33 GiB`)
- **Speculative Drafter (DFlash2):** [`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2) (`~2.4 GiB`, quantized to Q4_0 on load)

```bash
hf download mlx-community/gemma-4-31b-it-8bit \
  --local-dir "$HOME/models/mlx-community/gemma-4-31b-it-8bit"

hf download RedHatAI/gemma-4-31B-it-speculator.dflash2 \
  --local-dir "$HOME/models/RedHatAI/gemma-4-31B-it-speculator.dflash2"
```

---

## What Changes Were Made & Metrics Optimized

### Move 37 R1 → R2 → R3 Breakthroughs
- **Coalesced 128B-Burst Split-K=4 MLX8 NAX (`BN=32` `m8`/`m16`/`m32`) + Fused `splitk_reduce_gu_geglu`:** Cut `B=8` verification latency from `97.72 -> 81.02 ms` (`-17.1%`) and `c4` step from `122.94 -> 104.04 ms` (`-15.4%`) on M5 Max, translating directly into `+22.3%` `c1 T=0` on M5 Max and `+10.9%` `c4` on M5 Ultra (`187.87 tok/s`).
- **8 KB Coalesced Q4_0 `BN=32 BK=128` Split-K=4 DFlash2 & Q4 Draft LM Head:** Cut DFlash2 draft latency from `10.09 -> 7.94 ms` (`-21.3%`) while keeping full exact MLX8 verification.
- **Unified Bayes Speculative Tree (`BR<=4`, hardware-auto-selected `BR=2` on M5 Ultra / `BR=4` on M5 Max) + Exact Survival `tail_ev` + Calibrated `T>0` Simpson/Residual Scale:** Dynamically balances verification batch size (`B=8..32`) against acceptance entropy, sustaining `4.54` tokens emitted per verify cycle (`57.5%` accept) with `6/6` c1 & `4/4` c4 greedy parity.
- **Zero-KV-Copy GPU Tree Verify + GPU Blit Commit + Lazy GPU `p_arena` Prefix Pool with Exact `total_hint`:** Eliminated `34.5 GiB` of empty tail Metal arena slabs — cutting peak RSS by **`-10.4 GiB`** on M5 Ultra (`47.6 -> 37.2 GiB`) and **`-3.88 GiB`** on M5 Max while dropping swap delta from `216.7 MB -> 0.0 MB` and warm `4K` TTFT to **`85.2 ms`** (`40.4×` vs cold).
- **Hardware-Aware `start.sh` + Full Anthropic `/v1/messages` SSE Streaming:** Automatically selects `GEMMA4_MAX_TREE_BR=2` on ≥60-core M5 Ultra and `4` on ≤40-core M5 Max, and streams Anthropic `thinking` + `text` SSE events cleanly.

---

## How We Did It & Skills Used

Built and hill-climbed across Move 37 R1, R2, and R3 on both M5 Ultra and M5 Max using:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Roofline-first analysis, strict top-5 logit & greedy parity checks against MLX Control 0, noise-controlled A/B experiments (`BR=2` vs `BR=4` per silicon tier), ledger discipline, and full multi-regime live HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Non-obvious structural wins including 128B-burst coalesced Split-K MLX8 NAX with fused GeGLU reduction, exact survival `tail_ev` Bayes speculative tree pruning, zero-KV-copy GPU tree verification, and exact-`total_hint` lazy GPU prefix pool arenas that eliminated 34.5 GiB of slab waste.

---

## Self-Contained Recreation Prompt

To recreate and tune this exact bare-metal engine from scratch on your own Apple Silicon Mac without trusting third-party code, copy and paste this prompt into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MTL4CommandBuffer + Hardware NAX) inference engine and FastAPI OpenAI/Anthropic HTTP server for `mlx-community/gemma-4-31b-it-8bit` (native MLX 8-bit g=64 Gemma 4 31B with hybrid sliding-window + global attention, logit softcapping, and `<|channel>thought` reasoning) paired with `RedHatAI/gemma-4-31B-it-speculator.dflash2` on Apple Silicon.

Follow these strict engineering rules:
1. Establish Control 0 first on mlx 0.32.5 + mlx-vlm: capture top-5 logits, greedy token IDs, and baseline c1 (~22.3 tok/s) / 4K prefill (~1,462 tok/s) speeds on M5 Ultra.
2. Load native MLX8 weights into exact-`total_hint` Metal residency arenas (avoiding empty tail slabs so total RSS stays ~37.2 GiB with 0.0 MB swap) and quantize the DFlash2 drafter + draft LM head to 8 KB coalesced Q4_0 BN=32 BK=128 on load.
3. Implement custom Metal 4.1 kernels:
   - Coalesced 128B-burst Split-K=4 MLX8 Hardware NAX GEMMs (BN=32 m8/m16/m32) + fused `splitk_reduce_gu_geglu`.
   - 8 KB coalesced Q4_0 BN=32 BK=128 Split-K=4 DFlash2 + Q4 draft LM head kernels.
   - Unified Bayes-Optimal Speculative Tree (BR<=4, auto-selecting BR=2 on >=60-core M5 Ultra and BR=4 on 40-core M5 Max) with exact survival tail_ev, calibrated T>0 Simpson/residual rejection scale, zero-KV-copy GPU tree verification, GPU blit KV commit, and batched c2..c4 DFlash2 verification.
   - Lazy GPU-resident `p_arena` prefix cache pool delivering ~85 ms 4K warm TTFT and ~133 ms 16K warm TTFT.
4. Expose OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, and Anthropic `/v1/messages` (sync + full SSE streaming with `thinking` + `text` content blocks) in an isolated uv `.venv`.
5. Hill-climb using `inference-optimisation-skill` and `move-37` with strict A/B qualification across c1/c4 T=0 & T=0.6, 4K/16K cold & warm prefix cache TTFT, 3/3 16K needle-in-a-haystack recall, thinking mode, and 0.0 MB swap delta on both M5 Ultra and M5 Max.
```

---

## Build, CLI Flags & Environment Variables

### Build

```bash
# 1. Compile Metal 4.1 shaders and C++20 engine + shared library
make -j4 metallib && make -j4 all

# 2. Create isolated Python environment with uv
uv sync
```

### CLI Flags (`server.py` / `./start.sh`)

| Flag | Default | Env Var | Description |
| --- | --- | --- | --- |
| `--model-dir` | `$HOME/models/mlx-community/gemma-4-31b-it-8bit` | `MODEL_DIR` / `GEMMA4_MODEL_DIR` | Path to MLX 8-bit target model weights |
| `--dflash-dir` | `$HOME/models/RedHatAI/gemma-4-31B-it-speculator.dflash2` | `DRAFT_DIR` / `GEMMA4_DFLASH_DIR` | Path to DFlash2 drafter weights (empty disables DFlash2) |
| `--host` | `0.0.0.0` | `HOST` / `GEMMA4_HOST` | HTTP bind host |
| `--port` | `8113` | `PORT` / `GEMMA4_PORT` | HTTP bind port |
| `--max-ctx` | `32768` | `MAX_CTX` / `GEMMA4_MAX_CTX` | Maximum context length per slot |
| `--model-name` | `gemma-4-31b-it-metal` | `GEMMA4_MODEL_NAME` | Reported model ID in API responses |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `GEMMA4_MAX_TREE_BR` | auto (`2` on ≥60 cores, `4` on <60 cores) | Max speculative tree branches (`1..4`) |
| `GEMMA4_QKV_SK` / `GEMMA4_GU_SK` / `GEMMA4_OD_SK` | `4` / `4` / `4` | Split-K factors (`1..8`) for QKV, Gate-Up, and Out-Down projections |
| `GEMMA4_Q4_DRAFT_HEAD` | `1` | Use coalesced Q4_0 draft LM head |
| `GEMMA4_BAYES_PRUNER` | `1` | Enable Bayes speculative pruner for `c1` |
| `GEMMA4_BATCH_PRUNER` | `1` | Enable Bayes speculative pruner for `c2..c4` |
| `GEMMA4_BN32_M32` | `1` | Enable `BN=32 M=32` NAX kernel for large verify trees |
| `GEMMA4_GEMV_MAX_B` | `5` | Max batch size routed to GEMV before NAX MMA (`1..8`) |
| `GEMMA4_DF_TAU` | `0.0` | DFlash2 confidence early-exit threshold (`0.0..0.99`) |
| `GEMMA4_DISABLE_DFLASH` | `0` | Set to `1` to disable DFlash2 speculation (pure AR) |

---

## Run & API Usage

```bash
# Start in background (auto-builds if needed and waits for /health)
MODEL_DIR="$HOME/models/mlx-community/gemma-4-31b-it-8bit" \
DRAFT_DIR="$HOME/models/RedHatAI/gemma-4-31B-it-speculator.dflash2" \
./start.sh start

# Check status / health / stop
./start.sh status
curl -s http://127.0.0.1:8113/health | python3 -m json.tool
./start.sh stop
```

### OpenAI `/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8113/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31b-it-metal",
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'
```

### Anthropic `/v1/messages`

```bash
curl -s http://127.0.0.1:8113/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31b-it-metal",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 19 * 21? Answer with just the number."}]
  }'
```

## License

MIT — see [LICENSE](LICENSE).
