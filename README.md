# gemma4-31b-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware INT8/BF16 NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mlx-community/gemma-4-31b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit)** (native MLX 8-bit `g=64` dense 31B Gemma 4) paired with **[`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2)** speculative decoding (Magic-FP16 Q4_0 NAX + 2/3/4-Branch Caterpillar Speculative Tree + Ragged `R*` Batched `c2..c4`), **zero-cost escalating 6-gram prompt-lookup hybrid drafting**, **Hardware INT8 NAX MLX8 prefill**, **Zero-RSS Split-KV NAX FlashPrefill**, and drop-in **`--draft-mode solospec` / `--solospec-dir` readiness** (awaiting NVIDIA's legal-review release of `Gemma-4-31B-SoloSpec`) on Apple Silicon.

**100% Mathematically Lossless:** Exact untouched MLX 8-bit target verification + BF16 KV cache (exact Control 0 top-5 logits & `gen_ids`, `384/384` bit-exact `file_edit` AR parity on 6-gram + INT8 NAX prefill, FP32 exact multi-branch tree attention, exact multi-candidate sequential Leviathan/Chen `T>0` rejection sampling, and `3/3` `22.5K` Needle-in-a-Haystack PASS).

### Headline Verified Results (Prompt 9 / Move 37 R4 Winner — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`, auto-Ultra `SK=6`, `BN=16`, `BR<=2`, INT8 NAX Prefill + Split-KV + 6-Gram)

| Metric | Control 0 (`mlx 0.32.5`) | R3 Baseline (`tops` harness) | **Prompt 9 / Move 37 R4 Winner** | Gain vs R3 Baseline / C0 |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup / Weight Load** | `3.23 s` (load) | `5.04 s` (`2.80 s` load) | **`~5.04 s` (`2.79 s` load)** | CLT runtime Metal 4.1 compile |
| **Memory RSS / Swap Delta** | — | `37.25 GiB` / `0.00 MB` | **`37.23 GiB` / `0.00 MB`** (`-3.37 GiB` w/o DFlash2) | **`0.00 MB` swap** |
| **Control 0 Top-5 & TTFT** | Exact ref | `76.07 ms` / Exact Top-5 | **`65.18 ms` / Exact Top-5** (`gen_ids` exact) | **`-14.3%` TTFT** |
| **CLI `--bench 128` (`code_fib`)** | — | `78.09 tok/s` (`5.15 emit`) | **`91.54 tok/s`** (`5.583 emit`, `69.62%` acc) | **`+17.2%`** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `22.30 tok/s` (`25.59` pure AR) | `81.56` med / `103.57` peak | **`87.37 tok/s` med / `111.36 tok/s` peak** | **`+7.1%` med / `+7.5%` peak** (`3.92×` vs C0, `3.41×` vs AR) |
| **`file_edit` Refactor (6-Gram Hybrid, 384 tok)** | `24.07 tok/s` (pure AR) | — | **`278.96 tok/s`** (`ar_exact=True`, `384/384`) | **`11.59×` vs AR** (100% bit-exact!) |
| **`c1 T=0.6` (Lossless Spec, 4 prompts)** | — | `74.38` med / `108.50` peak | **`79.12 tok/s` med / `111.21 tok/s` peak** | **`+6.4%` med** |
| **Thinking Mode (`<\|channel>thought`)** | — | `116.35` dec / `107.88` e2e | **`115.39 tok/s` dec (`107.26` e2e)** | Exact `399` PASS |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `134.25` agg / `218.42` sum | **`156.89 tok/s` agg e2e / `248.56 tok/s` sum** | **`+16.9%` agg / `+13.8%` sum** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `131.80` agg / `205.07` sum | **`155.32 tok/s` agg e2e / `238.64 tok/s` sum** | **`+17.8%` agg / `+16.4%` sum** |
| **CLI `B=2048` Cold Prefill** | — | `1,645.9 tok/s` (`1,244 ms`) | **`2,135.6 tok/s` (`959.0 ms`, `2,386` lin-only)** | **`+29.8%`** (Hardware INT8 NAX) |
| **`5K` Cold Prefill (`4,398` tok)** | `1,462.5 tok/s` | `1,481.5 tok/s` (`3,336 ms`) | **`1,972.5 tok/s`** (`2,229.7 ms`, needle PASS) | **`+33.1%` vs R3 / `+34.9%` OVER MLX C0** |
| **`5K` Warm Prefix Cache TTFT** | — | `94.20 ms` (`35.4×`) | **`67.92 ms`** (`4,376` cached, `32.8×` cold) | **`-27.9%` warm TTFT** |
| **`22.5K` Cold Prefill (`22,893` tok)** | — | `1,265.2 tok/s` (`18,094 ms`) | **`1,552.2 tok/s`** (`14,748.9 ms`) | **`+22.7%` vs R3** |
| **`22.5K` Warm Prefix Cache TTFT** | — | `153.19 ms` (`118.1×`) | **`91.55 ms`** (`22,871` cached, **`161.1×`** cold) | **`-40.2%` warm TTFT** |
| **`22.5K` Needle-in-a-Haystack** | — | `3/3 PASS` | **`3/3 PASS`** (`10%`, `50%`, `90%`) | Exact recall |
| **Anthropic `/v1/messages` (Sync & SSE)** | — | `2/2 PASS` | **`2/2 PASS`** (`399` sync / `42` SSE) | Full SSE streaming |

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

### Prompt 9 / Move 37 R4 Breakthroughs (Hardware INT8 NAX Prefill + Split-KV FlashPrefill + Escalating 6-Gram + Auto-Ultra R4)
- **Apple MLX Hardware INT8 NAX MLX8 Prefill (`gemm_mlx8_int8_nax_128x64` / `64x64`, `16×64×32` register-`ct_a` + exact per-64-group bias correction, reusing `s_w_deq2_` with 0 extra RSS):** Replaced BF16 dequant prefill for `B>=64`, jumping `B=2048` prefill by **`+29.8%`** (`1,645.9 -> 2,135.6 tok/s`, `2,386 tok/s` linear-only), **`5K` cold prefill by `+33.1%`** (`1,481.5 -> 1,972.5 tok/s`, **`+34.9%` over stock MLX `0.32.5`**), and **`22.5K` cold prefill by `+22.7%`** (`1,265.2 -> 1,552.2 tok/s`) with `3/3` `22.5K` Needle PASS.
- **Zero-RSS Split-KV NAX FlashPrefill (`g4_swa_prefill_nax_256_sk`, `g4_fa_prefill_nax_512_sk`, `g4_prefill_sk_reduce`):** Reuses idle scratch buffers for `B<=64` warm-cache tails (`SK=4/8` -> 128–256 TGs on 80-core M5 Ultra), cutting **`5K` warm TTFT by `-27.9%`** (`94.2 -> 67.9 ms`) and **`22.5K` warm TTFT by `-40.2%`** (`153.2 -> 91.6 ms`, `161.1×` faster than cold!).
- **Zero-Cost Escalating 6-Gram Prompt-Lookup Hybrid (`GEMMA4_NGRAM=1`, 100% Lossless):** Scans recent context (`<=16K` tokens) for exact 6-gram matches with `>=8` continuation tokens; verifies `K<=15` (`B=16`, `59.9 ms`) on first hit and escalates to `K<=31` (`B=32`, `66.0 ms`) on confirmed copy streaks (`acc>=8`), hitting **`278.96 tok/s` (`11.59×` over AR, `384/384` bit-exact `ar_exact=True`)** on code refactoring with zero false-positive regression on open-ended prompts.
- **Auto-Ultra `SK=6` Double-Buffered `BN=16` (`m16` for `B<=16`), Coalesced Zero-`hsum` MLX8 GEMV, Magic-FP16 Q4_0 DFlash2 + Zero-Copy QKV, FP32 Exact Tree Attention, and Ragged `R*` `c4`:** Boosted `c1 T=0` by `+7.1%` (`81.56 -> 87.37` med, `111.36` peak), `c1 T=0.6` by `+6.4%` (`74.38 -> 79.12` med), `c4 T=0` by **`+16.9%`** (`134.25 -> 156.89` agg / `248.56` sum), and `c4 T=0.6` by **`+17.8%`** (`131.80 -> 155.32` agg / `238.64` sum), while pinning `QOS_CLASS_USER_INTERACTIVE` + adaptive `5 ms` spin (`GEMMA4_SPIN_MS`).
- **Drop-In SoloSpec CLI Readiness (`--draft-mode auto|dflash2|solospec|none` & `--solospec-dir`):** Wired clean `--draft-mode` and `--solospec-dir` support across `engine.hpp`, `c_api.cpp`, `server.py`, `start.sh`, and `test_main.cpp` (verified `-3.37 GiB` RSS savings when running without DFlash2 and exact `--test-solospec-stub` AR parity). Note: per [NVlabs/SoloSpec](https://github.com/NVlabs/SoloSpec) and [`@PavloMolchanov`](https://x.com/PavloMolchanov/status/2132752850732421168), NVIDIA's `Gemma-4-31B-SoloSpec` (`360M` LoRA) checkpoint is currently marked **"Coming soon" (legal review)**.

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
| `--solospec-dir` | `""` | `GEMMA4_SOLOSPEC_DIR` | Path to SoloSpec LoRA + LiteTree weights once released by NVIDIA |
| `--draft-mode` | `auto` | `GEMMA4_DRAFT_MODE` | Speculative mode: `auto` (6-Gram + DFlash2), `dflash2`, `solospec`, or `none` (pure AR) |
| `--host` | `0.0.0.0` | `HOST` / `GEMMA4_HOST` | HTTP bind host |
| `--port` | `8113` | `PORT` / `GEMMA4_PORT` | HTTP bind port |
| `--max-ctx` | `32768` | `MAX_CTX` / `GEMMA4_MAX_CTX` | Maximum context length per slot |
| `--model-name` | `gemma-4-31b-it-metal` | `GEMMA4_MODEL_NAME` | Reported model ID in API responses |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `GEMMA4_DRAFT_MODE` | `auto` | `auto` (6-Gram + DFlash2), `dflash2`, `solospec`, or `none` |
| `GEMMA4_PREFILL_MODE` | `2` | `2` = Hardware INT8 NAX MLX8 prefill (`1,972 tok/s` 5K), `0` = legacy BF16 dequant |
| `GEMMA4_NGRAM` | `1` | Enable zero-cost escalating 6-gram prompt-lookup hybrid (`279 tok/s` on `file_edit`, bit-exact) |
| `GEMMA4_SPLIT_KV_PF` | `1` | Enable Zero-RSS Split-KV NAX FlashPrefill for `B<=64` warm-cache tails |
| `GEMMA4_SPIN_MS` | `5` | Adaptive P-core spin-wait window (ms) before blocking on GPU completion (`QOS_CLASS_USER_INTERACTIVE`) |
| `GEMMA4_MAX_TREE_BR` | auto (`2` on ≥60 cores, `4` on <60 cores) | Max speculative tree branches (`1..4`) |
| `GEMMA4_QKV_SK` / `GU_SK` / `OD_SK` | auto (`6` on Ultra, `4` on Max) | Split-K factors (`1..8`) for QKV, Gate-Up, and Out-Down projections |
| `GEMMA4_RAGGED_BATCH` | `1` | Enable ragged per-stream `R*` `c2..c4` verification |
| `GEMMA4_Q4_DRAFT_HEAD` | `1` | Use Magic-FP16 coalesced Q4_0 draft LM head |
| `GEMMA4_BAYES_PRUNER` | `1` | Enable Bayes speculative pruner for `c1` |
| `GEMMA4_BATCH_PRUNER` | `1` | Enable Bayes speculative pruner for `c2..c4` |
| `GEMMA4_BN32_M32` | `1` | Enable `BN=32 M=32` NAX kernel for large verify trees |
| `GEMMA4_GEMV_MAX_B` | auto (`7` on Ultra, `5` on Max) | Max batch size routed to GEMV before NAX MMA (`1..8`) |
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

## Acknowledgements & Credits

This engine builds on open-source research, kernel algorithms, and model checkpoints shared by the Apple Silicon and speculative decoding community:

- **Apple MLX Team** — `affine_qmm_t_int_nax` (`qmm_t_int_nax_staged_impl`) hardware INT8 NAX `g=64` matrix multiplication algorithm adapted for our **`2,135 tok/s` (`B=2048`) / `1,972.5 tok/s` (`5K`)** MLX8 prefill kernels: [ml-explore/mlx](https://github.com/ml-explore/mlx).
- **Pavlo Molchanov (`@PavloMolchanov`) & NVIDIA Research** — **SoloSpec** self-drafting LoRA + LiteTree speculative decoding architecture, Gemma-4-31B evaluation benchmarks (`7.2` accepted tokens, `360–369M` LoRA), and lossy-draft / exact-verify insight shaping our `--draft-mode solospec` readiness: [X post (accepted tokens)](https://x.com/PavloMolchanov/status/2132752850732421168) · [X post (speedups)](https://x.com/PavloMolchanov/status/2132752855518097703) · [NVlabs/SoloSpec](https://github.com/NVlabs/SoloSpec) · [nvidia/solospec (HF Collection)](https://huggingface.co/collections/nvidia/solospec) · [Project Page](https://nvlabs.github.io/SoloSpec/).
- **`@minimodels_ai`** — First Apple M5 Ultra Metal SoloSpec port & benchmark demonstrating >3.7× greedy decode speedup on Apple Silicon: [X post](https://x.com/minimodels_ai/status/2132845041529848232).
- **`@bonellisystems`** — Apple M5 Ultra Metal 4 hardware INT8 NAX (`231 TOPS` PLAIN8 NAX) inspiration & Zig+Metal benchmark work: [X post (231-TOPS INT8 NAX)](https://x.com/bonellisystems/status/2132477881137893455) · [bonellisystems/splash-m5-ultra](https://github.com/bonellisystems/splash-m5-ultra).
- **`@Cut_Code`** — M5 Ultra file-edit benchmark motivation for our zero-cost escalating 6-gram prompt-lookup hybrid (`278.96 tok/s`, `384/384` bit-exact): [X post](https://x.com/Cut_Code/status/2126679348312686793).
- **RedHatAI** — Gemma-4-31B DFlash2 block-diffusion speculative drafter: [RedHatAI/gemma-4-31B-it-speculator.dflash2](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2).
- **mlx-community & Google** — Target Gemma-4-31B-IT MLX 8-bit quantized checkpoint: [mlx-community/gemma-4-31b-it-8bit](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit) · [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it).
- **Foundational Speculative Decoding & Attention Research** — Exact lossless rejection sampling (Leviathan et al. 2023; Chen et al. 2023), speculative tree verification (SpecInfer, Miao et al. 2024), and FlashAttention Split-KV parallel decoding (Dao et al. 2023).

## License

MIT — see [LICENSE](LICENSE).
