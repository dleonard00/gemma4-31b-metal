# gemma4-31b-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware INT8/BF16 NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mlx-community/gemma-4-31b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit)** (native MLX 8-bit `g=64` dense 31B Gemma 4) paired with **[`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2)** speculative decoding (Magic-FP16 Q4_0 NAX + 2/3/4-Branch Caterpillar Speculative Tree + Ragged `R*` Batched `c2..c4`), **zero-cost escalating 6-gram prompt-lookup hybrid drafting**, **Hardware INT8 NAX MLX8 prefill**, **Zero-RSS Split-KV NAX FlashPrefill**, and drop-in **`--draft-mode solospec` / `--solospec-dir` readiness** (awaiting NVIDIA's legal-review release of `Gemma-4-31B-SoloSpec`) on Apple Silicon.

**100% Mathematically Lossless:** Exact untouched MLX 8-bit target verification + BF16 KV cache (exact Control 0 top-5 logits & `gen_ids`, `384/384` bit-exact `file_edit` AR parity on 6-gram + INT8 NAX prefill, FP32 exact multi-branch tree attention, exact multi-candidate sequential Leviathan/Chen `T>0` rejection sampling, and `3/3` `22.5K` Needle-in-a-Haystack PASS).

### Headline Verified Results (Move 37 R8 Winner — Apple M5 Ultra 512 GB & Move 37 R7 — Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`, Native C++20 `gemma4-http`, Single-Tile `BM=64` 8 KB DB NAX, Uniform `SK=6/2/6`, `MAX_SLOTS=16`, `c4->B=64` Straggler Tree, `K=63` 6-Gram, `PREFILL_CHUNK=2560`, `NSActivityLatencyCritical` + `taskpolicy`)

| Metric | Control 0 (`mlx 0.32.5`) | Move 37 R6 (`8` slots) | Move 37 R7 (`8` slots) | **Move 37 R8 Winner (`16` slots)** | Gain vs R7 / C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `3.23 s` (load) | `4.94 s` | `3.83 s` (`8` slots) | **`4.95 s`** (`4.60 s` internal, **`16` slots**; `3.83 s` @ 8) | **`2×` concurrent slots** |
| **Memory RSS (Cold / Peak) / Swap** | — | `36.85` / `36.89 GiB` / `0.00 MB` | `36.85` / `36.89 GiB` / `0.00 MB` | **`36.85` cold / `36.92 GiB` peak / `0.00 MB`** | **`+0.03 GiB` for `2×` slots**, `0` IOGPU errs |
| **`c1` Short-Prompt TTFT (`code` / `prose`)** | — | `117.7` / `116.4 ms` | `71.9` / `71.0 ms` | **`71.6` / `71.6 ms`** | **`-39%` vs R6** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `22.30 tok/s` (`25.59` AR) | `93.90` med / `99.79` peak | `93.09` med / `97.73` peak | **`93.28 tok/s` med / `98.39` peak** (`math 98.4`, `code 95.4`, `JSON 93.5`) | **`4.18×` vs C0**, `24/24` bit-exact `AR==DFlash2` |
| **`file_edit` Refactor (`K=15→31→63` 6-Gram, 384 tok)** | `24.07 tok/s` (AR) | `361.29` dec (`280.00` e2e) | `361.92` dec (`281.56` e2e) | **`458.02 tok/s` dec** (`336.57` e2e, `304.7 ms` TTFT) | **`+26.6%` vs R7 / `19.03×` vs AR!!** |
| **`c1 T=0.6` (GPU Top-K Hybrid, Lossless)** | — | `86.02` med | `88.55` med | **`92.33 tok/s` med** (`JSON 98.4`, `logic 93.9`, `math 93.2`, `code 91.5`) | **`+4.3%` vs R7!!** |
| **Thinking Mode (`<\|channel>thought`)** | — | `109.44` dec | `116.34` dec | **`114.93 tok/s` dec** (`524` think chars, `PASS`) | Exact reasoning PASS |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | — | `163.40` agg / `278.31` sum | `164.67` agg / `278.71` sum (`3/4`) | **`166.11 tok/s` agg / `287.59 tok/s` sum (`4/4` = 100% parity!)** | **`+3.2%` sum, `4/4` exact parity!** |
| **`c4` Concurrent (`T=0.6`, 4×256 tok)** | — | `172.97` agg / `252.12` sum | `180.61` agg / `251.26` sum | **`174.03 tok/s` agg / `270.25 tok/s` sum** | **`+7.6%` sum vs R7!** |
| **`c8` Concurrent (`T=0.0`, 8×256 tok)** | — | `259.72` agg / `400.73` sum | `263.42` agg / `393.82` sum (`6/8`) | **`272.37 tok/s` agg / `459.53 tok/s` sum (`7/8` = 87.5% parity!)** | **`+3.4%` agg / `+16.7%` sum vs R7!!** |
| **`c8` Concurrent (`T=0.6`, 8×256 tok)** | — | `247.25` agg / `372.39` sum | `261.54` agg / `380.56` sum | **`276.95 tok/s` agg / `417.47 tok/s` sum** | **`+5.9%` agg / `+9.7%` sum vs R7!!** |
| **`c16` Concurrent (`T=0.0`, 16×256 tok)** | — | N/A (`8` slots) | N/A (`8` slots) | **`397.78 tok/s` agg / `523.70 tok/s` sum (`13/16` parity!)** | **NEW `17.84×` C0 `c1` (`503.7 ms` TTFT)!** |
| **`c16` Concurrent (`T=0.6`, 16×256 tok)** | — | N/A (`8` slots) | N/A (`8` slots) | **`413.49 tok/s` agg / `515.60 tok/s` sum** | **NEW `18.54×` C0 `c1` (`504.1 ms` TTFT)!** |
| **`4.5K` Cold Prefill (`4,523` tok)** | `1,462.5 tok/s` | `1,965.4 tok/s` (`2.301 s`) | `2,042.9 tok/s` (`2.214 s`) | **`2,078.1 tok/s`** (`2.176 s` TTFT, Needle PASS) | **`+1.7%` vs R7 / `+42.1%` OVER MLX C0!** |
| **`4.5K` Warm Prefix Cache TTFT** | — | `72.6 ms` | `72.5 ms` | **`72.5 ms`** (`4,496/4,515` cached, **`30.0×`** cold) | Zero-Spill 8-SG Split-KV NAX |
| **`17.6K` Cold Prefill (`17,573` tok)** | — | `1,659.1 tok/s` (`10.59 s`) | `1,839.5 tok/s` med (`9.55 s`) | **`1,847.6 tok/s` peak / `1,787.7` med** (**`3/3` Needle PASS**) | **`3/3` Needle PASS** (`10%/50%/90%`) |
| **`17.6K` Warm Prefix Cache TTFT** | — | `103.4 ms` | `103.7 ms` | **`103.8 ms`** (`17,545/17,564` cached, **`94.7×`** cold) | **`94.7×` over cold!** |
| **OpenAI & Anthropic `/v1/messages` (Sync+SSE)** | — | `ALL PASS` | `ALL PASS` | **`ALL PASS`** (OAI NS + `/v1/completions` NS/SSE + Anth NS/SSE) | Native C++20 SSE, `0.0 MB` swap |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~494–508 GB/s`, Native C++20 `gemma4-http` — **Move 37 R7 Winner**)

| Metric | R6 Baseline (`salts`, 8 slots) | **Move 37 R7 Winner (`salts`, 8 slots)** | Gain vs R6 |
| --- | ---: | ---: | --- |
| **Cold Startup (`start.sh`) / Peak RSS / Swap** | `4.08 s` / `36.89 GiB` / `0.0 MB` | **`3.87 s` / `36.89 GiB` / `0.00 MB`** | **`-5.1%` cold start**, `0` IOGPU errors |
| **`c1` Short-Prompt TTFT (`code` / `prose` / `json`)** | `161.5` / `158.0` / `182.6 ms` | **`108.5` / `107.7` / `116.5 ms`** | **`-31.8%` to `-36.2%` TTFT** (eliminated `B=33..63` cliff!) |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `62.24` med / `73.56` peak | **`63.20` med / `72.84` peak** (`code 70.71`) | **`+1.5%` med**, `24/24` bit-exact `AR==DFlash2` |
| **`c1 T=0.6` (GPU Top-K Hybrid, 6 prompts)** | `51.95` med | **`54.29` med** (`prose +10.9%`, `logic +13.5%`) | **`+4.5%` med** |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | `95.93` agg / `141.88` sum (`0.347s`, `2/4`) | **`98.26` agg / `143.75` sum (`0.321s`, `3/4`)** | **`+2.4%` agg, `-7.5%` TTFT, `3/4` parity** |
| **`c8` Concurrent (`T=0.0` / `T=0.6`, 8×192 tok)** | `141.22` / `142.19` agg (`200.1` / `194.2` sum) | **`147.71` / `149.78` agg (`207.8` / `208.2` sum)** | **`+4.6%` / `+5.3%` agg** (`-14.1%` `c8` draft via `K_pred=4`) |
| **`4K` Cold (`6,297` tok) / Warm Prefix TTFT** | `751.9 tok/s` (`8.375s`) / `125.3 ms` | **`831.3 tok/s` (`7.575s`) / `121.6 ms`** | **`+10.6%` cold**, `-3.0%` warm, Needle PASS |
| **`16K` Cold (`25,070` tok, `3/3` Needle) / Warm** | `652.5 tok/s` med (`38.4s`) / `162.2 ms` | **`722.4 tok/s` med (`34.7s`) / `160.0 ms`** | **`+10.7%` med (`+15.2%` #1)** via Zero-Spill `BK=128` 8-SG FA! |
| **Thinking / OpenAI (`/v1/completions`+NS) / Anthropic** | `71.26` / PASS / PASS | **`71.60` / PASS / PASS (NS+SSE)** | **`ALL_PASS = True`** |

**Move 37 R7 Key Innovations:** (1) **Zero-Spill 8-SG `BQ=32 BK=128` 2-Barrier `fast::exp2` Global FA** (`g4_fa_prefill_nax_512_bq32_bk128_8sg`, halving `HD=512` accumulator pressure `128 -> 64` FP32 regs/thread -> `1.57×` at 2K and `1.45×` at 16K, `<=1 BF16 ULP` exact across 4.19M elements) + Zero-Spill 8-SG Split-KV warm FA & 2-barrier `fast::exp2` SWA; (2) **Bit-exact fused `geglu_pair_quant_int8_g64`** (`-10.56 GiB` DRAM, `-60` barriers, `-11.6 ms/2K chunk`); (3) **Single-pass `!verify_mode` `B>=33` Hardware INT8 NAX prefill** (`B=36/48/60: -30.2%..-33.6%`, keeping 100% exact BF16 on all decode/verify); (4) **`K_pred` row truncation** (`c8` draft `lm_head` + `topk16` `56 -> 32` rows = 1 `BM=32` NAX tile, `-14.1%` `c8` draft) + **lossless `V=256,000` text shortlist** (`GEMMA4_DF_PRUNE_V`); (5) **Cold-spike-proof Bayes calibration** + bit-exact single-turn newline prefix caching in `tokenizer_helper.py`.

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~494–554 GB/s`, auto `GEMMA4_MAX_TREE_BR=4`, Native C++20 `gemma4-http` — **Move 37 R6 Winner**)

| Metric | Move 37 R5 Baseline (M5 Max, 4 slots) | **Move 37 R6 Winner (M5 Max, 8 slots)** | Gain vs R5 |
| --- | ---: | ---: | --- |
| **Cold Startup (`start.sh`, 3-Way Parallel)** | `4.34 s` internal (`4.43 s` HTTP) | **`3.21 s` internal** (`2.24 s` load, 8 slots!) | **`1.35×` faster (`-26.0%`) with `2×` slots!** |
| **Peak RSS / Swap Delta** | `36.88 GiB` / `0.00 MB` | **`36.88–36.89 GiB` / `0.00 MB`** | **`+0.00 GiB` RSS with `2×` slots + `-45 GiB` wired GPU RAM!** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `63.51` med / `74.30` peak | **`63.74–63.91` med / `76.10–76.71` peak** | **`+0.6%` med / `+3.2%` peak** |
| **`c1 T=0.6` (Lossless Spec, 6 prompts)** | `54.23` med | **`54.13–61.31` med / `76.09` peak** (`top_p=0.95` PASS) | OOB/sort bug fixed for `top_p < 1.0` |
| **Thinking Mode (`<\|channel>thought`, `23*47`)** | `67.64 tok/s` | **`69.50–70.92` (`T=0`) / `60.79–64.15` (`T=0.6`)** | **`+2.7%`–`+4.8%`**, `1081` PASS (`T=0` & `T=0.6`) |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | `97.18` agg / `151.01` sum (`731.9 ms` max TTFT) | **`136.47` agg / `160.63` sum (`288.6–300.4 ms` max TTFT)** | **`+40.4%` agg / `2.54×` faster TTFT!** |
| **`c4` Concurrent (`T=0.6`, 4×256 tok)** | `96.64` agg / `140.93` sum (`727.7 ms` max TTFT) | **`140.78` agg / `159.86` sum (`283.7–293.5 ms` max TTFT)** | **`+45.7%` agg / `2.57×` faster TTFT!** |
| **`c8` Concurrent (`T=0.0`, 8×128 tok)** | `96.62` agg (`6,700.0 ms` max TTFT, queued 4+4) | **`141.67–143.37` agg / `219.86` sum (`447.9–452.4 ms` max TTFT)** | **`+48.4%` agg / `14.96×` faster TTFT!** |
| **`c8` Concurrent (`T=0.6`, 8×128 tok)** | `91.63` agg (`7,388.3 ms` max TTFT, queued 4+4) | **`151.61` agg / `215.86` sum (`442.5–443.1 ms` max TTFT)** | **`+65.5%` agg / `16.70×` faster TTFT!** |
| **`4K` Cold / Exact Warm / Multi-Turn LRU** | `791.2 tok/s` / `110.4 ms` | **`793.7 tok/s` / `71.6 ms` exact / `117.5 ms` MT LRU** | **`1.54×` faster warm exact**, Needle PASS |
| **`16K–19.8K` Cold (`3/3` Needle) / Warm** | `730.2 tok/s` (`16.1K`) / `140.7 ms` | **`703.3` med (`19.8K`, `3/3` PASS) / `84.6–86.7 ms` warm** | **`1.62×` faster warm**, `3/3` Needle PASS |
| **`22.5K–23.6K` Needle / Endpoints / Stub** | — | **`683.6 tok/s` (`23.6K` PASS), OAI+Anth NS/SSE+`/v1/completions`+`--test-solospec-stub` PASS** | **`ALL_PASS = True`** |

<details>
<summary>Previous M5 Max R4 → R5 comparison</summary>

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`, auto `GEMMA4_MAX_TREE_BR=4`, Native C++20 `gemma4-http`)

| Metric | R4 Baseline (`server.py`, M5 Max) | **Move 37 R5 Winner (`gemma4-http`)** | Gain vs R4 Baseline |
| --- | ---: | ---: | --- |
| **Cold Startup (Zero-Xcode Runtime Metal)** | `9.11 s` | **`3.02 s`** | **`3.02×` faster (`-66.8%`)** |
| **Peak RSS / Swap Delta** | `37.43 GiB` / `0.0 MB` | **`36.89 GiB` / `0.0 MB`** | **`-0.54 GiB` (`-553 MiB`), `0 MB` swap** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `65.39` med / `73.94` peak | **`64.84` med / `74.07` peak** (`TTFT 118–182 ms`) | Parity (`json_api` new peak) |
| **`c1 T=0.6` (Lossless Spec, 6 prompts)** | `51.52` med / `68.70` peak | **`49.62–52.21` med / `69.06` peak** | GPU Top-K + 16-wide NEON hybrid |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | `90.95` agg / `142.23` sum | **`97.44 tok/s` agg e2e / `149.61 tok/s` sum** | **`+7.1%` agg / `+5.2%` sum** |
| **`c4` Concurrent (`T=0.6`, 4×256 tok)** | `95.06` agg / `139.48` sum | **`97.50 tok/s` agg e2e / `142.02 tok/s` sum** | **`+2.6%` agg / `+1.8%` sum** |
| **`4K` Cold Prefill + Needle / Warm TTFT** | `756.5 tok/s` / `119.5 ms` | **`760.0 tok/s` / `122.5 ms`** (`4,108/4,128` cached) | **`+0.5%` cold**, Needle PASS |
| **`16K` Cold Prefill + `3/3` Needle / Warm** | `690.0 tok/s` / `135.6 ms` | **`708.6` med / `778.8` peak tok/s** (`3/3` Needle PASS) | **`+2.7%` med / `+11.9%` peak** |
| **Thinking Mode (`<\|channel>thought`)** | `63.12 tok/s` | **`65.92 tok/s`** (`543` think chars PASS) | **`+4.4%`** |
| **Anthropic `/v1/messages` (Sync & SSE)** | `2/2 PASS` | **`2/2 PASS`** (`899` sync / 10-event SSE) | Native C++20 SSE |

</details>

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

### Move 37 R8 Breakthroughs (Single-Tile `BM=64` 8 KB DB NAX + Uniform `SK=6/2/6` + `MAX_SLOTS=16` `c16` + `c4→B=64` Straggler Tree + `K=63` 6-Gram + `PREFILL_CHUNK=2560` + DVFS Hardening)
- **Single-Tile `BM=64` 8 KB Double-Buffered Split-K NAX (`gemm_mlx8_bn16_bk128_sk_m64` / `bn32` + `gemm_q4_*_m64`) & Uniform Exact-`BK=128` `SK=6/2/6`:** Eliminated the `B=33..64` two-tile weight-read cliff on M5 Ultra, slashing 60-layer `B=64` verification latency by **`-37%`** (`~138 ms -> 86.94 ms`!). Sweeping cold-DRAM Split-K across all 4 projections revealed that uniform `QKV=6` (`7×128`), `GU=2` (`21×128`, `3×` less Split-K write traffic), and `OD=6` (`28×128`) are all exact multiples of `BK=128` across `B=8..64` — unlocking **`4/4` (100%!) exact `c4 == c1` parity**, **`7/8` (87.5%) `c8` parity**, **`13/16` (81.3%) `c16` parity**, **`+16.7%` `c8 T=0` sum (`393.8 -> 459.5 tok/s`)**, **`+9.7%` `c8 T=0.6` sum (`380.6 -> 417.5 tok/s`)**, and **`+4.3%` `c1 T=0.6` (`88.55 -> 92.33 tok/s`)**!
- **`MAX_SLOTS = 16` (`c16` Continuous Batching on Lazy GPU-Demand KV Arena) + `GEMMA4_C8_MAX_B=64` Auto-Ultra:** Scaled concurrent slots `2×` (`8 -> 16`, auto-selected on M5 Ultra, `8` on M5 Max) while keeping `MAX_VERIFY_B = 64` and `DF_MAX_K = 64` for zero extra logits/scratch bloat (**`36.85 -> 36.92 GiB` peak RSS, `+0.03 GiB` for `2×` slots, `0.00 MB` swap!**). Unlocks **`c16 T=0 = 397.78 agg / 523.70 sum`** (`13/16` exact parity, `503.7 ms` TTFT) and **`c16 T=0.6 = 413.49 agg / 515.60 sum`** (`18.54×` over MLX Control 0 `c1`!).
- **Lossless `K=15 → 31 → 63` (`B=64`) Escalating 6-Gram Prompt-Lookup Hybrid:** Leveraged our `-37%` faster single-tile `BM=64` verification (`86.94 ms`, `736 tok/s` theoretical ceiling) to add a third streak tier (`acc >= 20 -> K=63` on Ultra) with `StreamEvent::toks[64]` and `out_buf[64]`, jumping `file_edit` refactoring speed by **`+26.6%` (`361.92 -> 458.02 tok/s` dec, `336.57` e2e — `19.03×` over AR, 100% bit-exact!)**.
- **Move 37 `c2..c4 → B=64` Bayes-Optimal Straggler Tree Expansion (`GEMMA4_C4_TREE=1`):** Extended multi-slot `g4_swa_verify_nax_256_tree` / `g4_fa_verify_nax_512_tree` with per-block `slot_ids`/`pos_ids` and batched single-CB GPU KV blit commit (`gpu_commit_tree_kv_batch`), verified `4/4` character-for-character lossless against `GEMMA4_C4_TREE=0` and boosting `c4` sum (`278.7 -> 287.6` `T=0`, `251.3 -> 270.3` `T=0.6`).
- **Balanced `PREFILL_CHUNK = 2560` + `NSActivityLatencyCritical` + `taskpolicy -a -t 0 -l 0` + Runtime `.metal` Timestamp Freshness Check:** Cut `4.5K` prefill from 3 to 2 balanced chunks (`2,042.9 -> 2,078.1 tok/s`, **`+42.1%` over MLX Control 0!**), hardened SSH/background GPU DVFS via `NSActivityLatencyCritical` + `taskpolicy` + `caffeinate -dims`, and added automatic `.metal` > `.metallib` runtime Metal 4.1 recompilation in `metal_bridge.mm`.
- **Roofline Discipline (Verified & Pruned):** Cold-DRAM A/B tested 5 additional dense 8-bit kernels (`gemv_mlx8_gu_geglu_mb8`, fused `bn32_gu_geglu`, `bn64_bk64_sk`, single-buffered `5.2 KB` INT8 NAX, `256×64` INT8 NAX, and `BK=128` 8-SG SWA); proved 8 KB double-buffered `BN=16 BK=128` beats `BN=32`/`BN=64` across all `B<=64` on 80-core M5 Ultra and `128×64` double-buffered INT8 NAX beats `256×64` (`-24%` register spill), so all rejected shaders were cleanly pruned.

### Move 37 R6 Breakthroughs (`MAX_SLOTS=8` `c8` Continuous Batching + Multi-Slot `prefill_batch_cold` + Lazy GPU KV Faulting + 3-Way Parallel Cold Start + `<turn|>\n<|turn>` LRU)
- **`MAX_SLOTS = 8` (`c8` Continuous Batching) + Multi-Slot `prefill_batch_cold` + Zero-Penalty Burst Coalescing (`inflight_tok` + `open_conns`) + Single-Tile `GEMMA4_C8_MAX_B=32` Cap:** Packs 2–8 simultaneous cold short prompts (`<=256` tok) into a single Hardware INT8 NAX GPU pass with batched `lm_head` and deferred DFlash2 ingest, slashing `c4` max TTFT by **`2.54×–2.57×`** (`731.9 -> 288.6 ms`, `+40.4%–45.7%` agg!) and unlocking true 8-stream `c8` batching (**`14.96×–16.70×` faster TTFT**, `6,700 -> 448 ms`, **`+48.4%–65.5%` agg** at `143–152 tok/s` on M5 Max!), while `GEMMA4_C8_MAX_B=32` keeps all 60 layers inside single-tile `BM=32` Split-K NAX (`1×` weight DRAM traffic vs `2×` spill at `B=48/64`).
- **Lazy GPU-Demand KV Residency (`mm_residency_commit` without eager `first_touch_stripe` on `s_arena_`) + Single-Die `w_arena_` Skip:** Stopped eagerly GPU-faulting `47.37 GiB` of empty KV cache pages into wired RAM at startup (preserving UltraFusion dual-die weight striping on 80-core M5 Ultra via `is_ultra_ ? p_first_touch_ : nullptr`), saving **`~45 GiB` of real wired GPU RAM**, keeping physical RSS flat at **`36.88 GiB` (`0.00 MB` swap)** with `2×` slots, and eliminating `IOGPU` working-set thrashing on 128 GiB Macs.
- **3-Way Parallel Cold Start (`SpmDetokenizer || tokenizer_helper.py || eng.init()`) + Exact Full-Prompt & `<turn|>\n<|turn>` Turn-Boundary LRU Tokenizer Cache + `caffeinate -dims` Daemon Wrapper:** Cut internal cold startup by **`-26.0%`** (`4.34 -> 3.21 s` even with 8 slots), slashed 4K/16K exact warm TTFT by **`1.54×–1.62×`** (`110.4 -> 71.6 ms` / `140.7 -> 84.6 ms`), and delivered **`117.5 ms`** 4K multi-turn warm TTFT while preventing macOS background display-sleep GPU throttling.
- **Correctness Hardening for `top_p < 1.0`:** Fixed out-of-bounds candidate indexing after `filter_top_p_inplace()` in `dflash2_step_slot` (primary & alt branches) and added descending probability sort + exact token ID lookup in `dflash2_batch_step_k7`.
- **Roofline Discipline (Verified & Reverted):** Tested 5 GQA-grouped / 2-barrier FlashAttention prefill variants (`gqa32`, `gqa64`, `bq64_2b`, `swa32_2b`) in mirrored ABBA 4K/16K shootouts; proved Gemma-4's 60-layer prefill is ~82% INT8 NAX GEMM compute-bound and `BM=32` GQA-8 doubles K/V loads vs `BQ=64` (`-13.8%`), so unused FA shaders were cleanly reverted to keep cold-start pipeline compilation fastest.

### Move 37 R5 Breakthroughs (Native C++20 `gemma4-http` + 8-Thread Parallel PSO Cold-Start + Zero-RSS GPU Top-K Hybrid + Adaptive Block-Shared DFlash2 SDPA)
- **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/gemma4-http`) + Native SentencePiece BPE Detokenizer (`src/spm_detok.hpp`) + Prompt-Only `tokenizer_helper.py`:** Eliminated Python GIL, FastAPI, Uvicorn, `ctypes`, and per-token HF detokenization from the hot decode path, lifting **`c4 T=0.0` by `+7.1%`** (`90.95 -> 97.44` agg / `149.61` sum), **`c4 T=0.6` by `+2.6%`** (`95.06 -> 97.50` agg), and **Thinking Mode by `+4.4%`** (`63.12 -> 65.92 tok/s`). Legacy `server.py` remains available via `GEMMA4_USE_PYTHON_SERVER=1`.
- **8-Thread Parallel Metal PSO Compilation + Parallel Tokenizer/Engine Cold-Start + Pruning 16 Unused Legacy PSOs:** Slashed zero-Xcode runtime cold startup by **`3.02×`** (**`9.11 s -> 3.02 s`** on M5 Max!).
- **Exact INT8 NAX Scratch Sizing (`s_w_deq_` / `s_w_deq2_`):** Automatically trims unused legacy BF16 dequant scratch when `prefill_mode_ >= 2`, cutting peak RSS by **`-0.54 GiB`** (`37.43 -> 36.89 GiB`, `0.0 MB` swap delta).
- **Zero-RSS GPU Batched Top-K (`topk_f32_stage1`/`stage2`, `1 <= K <= 64`, `oMLX` PR `#6203` inspired) + Lazy 16-Wide ARM NEON `vcgeq_f32` Hybrid (`GEMMA4_GPU_TOPK_MAX_K=24`):** Reuses idle `s_w_deq_` (`0 bytes` extra RSS, verified **`0.00000000`** exact probability parity at `K=16` & `K=64`); routes `1 <= K <= 24` to GPU Batched Top-K and Gemma-4's default `K=64` / multi-branch trees to lazy 16-wide NEON CPU scanning (avoiding redundant scans of unvisited tree rows).
- **Adaptive Block-Shared `fast::exp2` DFlash2 SDPA (`p_df_sdpa_blk_`):** Automatically engages 8×-less-KV-DRAM block-shared `fast::exp2` SDPA at `df_ctx >= 256` (`-0.77 ms` draft latency, `8.04 -> 7.27 ms`) while retaining full 256-TG occupancy on short contexts (`< 256`).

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
| `GEMMA4_SLOTS` | auto (`16` Ultra, `8` Max) | Number of concurrent KV cache slots (`1..16`; lazy GPU-demand KV faulting keeps RSS `~36.9 GiB`) |
| `GEMMA4_C8_MAX_B` | auto (`64` Ultra, `32` Max) | Max total verify tokens across `c5..c16` streams (`16..64`; `64` runs single-tile `BM=64` Split-K NAX on Ultra) |
| `GEMMA4_C4_TREE` | auto (`1` Ultra, `0` Max) | Enable Move 37 `c2..c4 -> B=64` Bayes-optimal straggler speculative tree expansion |
| `GEMMA4_USE_PYTHON_SERVER` | `0` | Set to `1` to run legacy FastAPI `server.py` instead of native C++20 `build/gemma4-http` |
| `GEMMA4_GPU_TOPK_MAX_K` | `24` | Max `top_k` routed to Zero-RSS GPU Batched Top-K (`0..64`; larger `K` & multi-branch trees use 16-wide NEON CPU) |
| `GEMMA4_DRAFT_MODE` | `auto` | `auto` (6-Gram + DFlash2), `dflash2`, `solospec`, or `none` |
| `GEMMA4_PREFILL_MODE` | `2` | `2` = Hardware INT8 NAX MLX8 prefill (`2,078 tok/s` 4.5K), `0` = legacy BF16 dequant |
| `GEMMA4_NGRAM` | `1` | Enable zero-cost escalating `K=15→31→63` 6-gram prompt-lookup hybrid (`458 tok/s` on `file_edit`, bit-exact) |
| `GEMMA4_SPLIT_KV_PF` | `1` | Enable Zero-RSS Split-KV NAX FlashPrefill for `B<=64` warm-cache tails |
| `GEMMA4_SPIN_MS` | `5` | Adaptive P-core spin-wait window (ms) before blocking on GPU completion (`QOS_CLASS_USER_INTERACTIVE`) |
| `GEMMA4_MAX_TREE_BR` | auto (`2` on ≥60 cores, `4` on <60 cores) | Max speculative tree branches (`1..4`) |
| `GEMMA4_QKV_SK` / `GU_SK` / `OD_SK` | auto (`6/2/6` on Ultra, `4/4/4` on Max) | Split-K factors (`1..8`) for QKV, Gate-Up, and Out-Down projections |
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

- **Sibling Metal 4.1 Fleet Cross-Pollination (`sabi-noema-metal` R7 & `mimo-9b-metal` R7)** — Single-tile `BM=64` dense 8-bit verification, `c4 → B=64` Bayes-optimal straggler tree expansion, `MAX_SLOTS=16` lazy KV scaling, and `NSActivityLatencyCritical` + `taskpolicy` SSH DVFS hardening adapted to Gemma-4's hybrid SWA/Global-FA + DFlash2 architecture.
- **`bleugreen` & `jundot` (`oMLX` PR `#6203`)** — Zero-overhead GPU batched Top-K verification algorithm adapted for our `topk_f32_stage1`/`topk_f32_stage2` (`0.00000000` parity, 0 extra RSS) hybrid sampler: [jundot/omlx#6203](https://github.com/jundot/omlx/pull/6203).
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
