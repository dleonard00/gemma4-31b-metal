# gemma4-31b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and native HTTP server for **[`mlx-community/gemma-4-31b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit)**, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

Gemma 4 31B is a dense 31-billion-parameter model (~33 GB in Apple's 8-bit **MLX** quantized format) combining sliding-window and global attention with built-in reasoning channels. Paired with **[`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2)** (**DFlash2**, a lightweight companion draft model that proposes upcoming tokens for parallel verification) and zero-cost prompt-lookup drafting, this engine achieves **4.2x faster single-user generation**, **7.0x faster code edits**, **+42% faster prompt reading**, and **16 simultaneous users**—all 100% mathematically lossless, with drop-in readiness for **SoloSpec** (NVIDIA's upcoming self-drafting adapter).

## Performance at a Glance

![gemma4-31b-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with zero disk swap and zero GPU errors:

| Benchmark | Stock Baseline (`mlx`) | `gemma4-31b-metal` | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 22.3 tokens/s | **93.3 tokens/s** median (**98.4** peak) | **4.2x faster** |
| **Single-User Speed (creative, temp 0.6)** | 22.3 tokens/s *(23.5 peak)* | **92.3 tokens/s** median (**98.4** peak) | **4.1x faster** |
| **Thinking Mode (step-by-step reasoning)** | 23.4 tokens/s | **114.9 tokens/s** | **4.9x faster** (100% lossless) |
| **Code & File Editing (refactoring)** | 65.0 tokens/s *(52.4 end-to-end)* | **458.0 tokens/s** decode (**336.6** end-to-end) | **7.0x faster** decode (**6.4x** end-to-end) |
| **4 Simultaneous Users** | 74.5 end-to-end / 79.2 combined | **166.1** end-to-end / **287.6 tokens/s** combined | **2.2x** end-to-end / **3.6x** combined |
| **8 Simultaneous Users** | 109.6 end-to-end / 117.2 combined | **272.4** end-to-end / **459.5 tokens/s** combined | **2.5x** end-to-end / **3.9x** combined |
| **16 Simultaneous Users (temp 0 / 0.6)** | 177.1 / 183.4 tokens/s end-to-end | **397.8** / **413.5 tokens/s** end-to-end | **2.2x / 2.3x faster** |
| **4.5K Prompt Reading (cold / warm prefix)** | 1,462.5 tokens/s / 163.0 ms exact *(264.6 ms tail)* | **2,078.1 tokens/s** / **72.5 ms** warm | **+42% faster** cold (**2.2x–3.6x** warm) |
| **17.6K Prompt Reading (cold / warm prefix)** | 1,295.6 tokens/s / 183.4 ms exact *(284.5 ms tail)* | **1,847.6** peak (**1,787.7** med) / **103.8 ms** warm | **+38%–43%** cold (**1.8x–2.7x** warm), 3/3 needle pass |

## What This Engine Accomplishes

- **4.2x faster single-user generation with zero quality loss:** Lifts deterministic generation from 22.3 tokens/s to **93.3 tokens/s**, creative sampling to **92.3 tokens/s**, and thinking mode to **114.9 tokens/s** while keeping the 8-bit weights and full 16-bit (**BF16**) attention cache untouched.
- **458 tokens/s on code edits:** Zero-cost escalating prompt-lookup decoding matches repeated code spans and verifies up to 63 tokens in a single GPU pass, delivering **7.0x** the stock baseline decode speed (**6.4x** end-to-end) on refactoring tasks.
- **16 simultaneous users in ~36.9 GB of RAM:** Reaches **397.8 tokens/s** end-to-end (**523.7 tokens/s** combined decode) in deterministic mode and **413.5 tokens/s** end-to-end under creative sampling with zero disk swap.
- **Beats stock MLX by +42% on prompt reading:** Processes 4.5K prompts at **2,078.1 tokens/s** and passes 3/3 long-context needle-in-a-haystack recall checks at 17.6K tokens, with warm cached prompts responding in **72.5 ms** (4.5K) and **103.8 ms** (17.6K).
- **Native OpenAI & Anthropic server + SoloSpec readiness:** Runs directly in C++20 with streaming and non-streaming `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` (including thinking blocks), plus `--draft-mode solospec` CLI wiring ready for NVIDIA's upcoming `Gemma-4-31B-SoloSpec` release.

## How We Achieved These Improvements

- **Single-Tile 64-Token Verification & Hardware 8-Bit Matrix Prefill:** Custom **Metal 4.1** (Apple's GPU programming framework) shaders eliminate the two-tile memory cliff for batches of 33 to 64 tokens—cutting 60-layer verification latency by 37%—while native Apple M5 8-bit integer matrix acceleration drives 4.5K prompt reading **+42%** past stock MLX.
- **Zero-Spill Global & Sliding-Window Attention:** Re-engineered 8-group FlashAttention shaders halve per-thread register pressure on Gemma 4's wide 512-dimensional global attention heads, paired with split-memory warm-tail attention that keeps all 80 M5 Ultra GPU cores busy even on short follow-up prompts.
- **Adaptive Multi-Branch Speculative Trees & Straggler Expansion:** Quantizes the DFlash2 drafter to compact 4-bit precision on load and uses an online statistical pruner to balance speculative tree depth against acceptance rates—plus straggler tree expansion for 2–4 concurrent users so slower streams catch up without stalling the batch.
- **Escalating 6-Gram Code-Edit Drafting:** Scans recent context for exact phrase matches and escalates smoothly from 15 to 31 to 63 verified tokens per pass, achieving **458.0 tokens/s** on code refactoring with 100% identical output.
- **Lazy 16-Slot Memory & Parallel Cold Start:** GPU-demand-paged conversation caches double concurrency to 16 slots at only **~36.9 GB** peak memory (0 MB swap), while multi-threaded shader compilation and native C++ detokenization cut server startup to **4.95 seconds** with automatic runtime Metal compilation.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **72.3%** raw overall → **73.9%** nuanced adjusted overall (**+1.6 pts** after spirit-of-the-test formatting audit).
- **Standout Suites:** `GSM8K` **100.0%**, `SEAL-Tools` **95.2%**, `MMLU-Redux` **90.0%**, `AMC/AIME` **80.0%** (`MedXpertQA` 70.0%, `ARC-AGI` 40.0%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that structure an AI assistant's workflow around rigorous measurement, parity testing, and architectural problem-solving:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces roofline-first hardware modeling, exact top-5 logit and token parity checks against stock MLX, noise-controlled A/B experiments, and full multi-regime live HTTP qualification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Applied when incremental optimizations plateau to rethink structural bottlenecks—yielding single-tile 64-token verification, zero-spill wide-head global attention, straggler tree expansion across concurrent users, and lazy GPU-demand memory arenas.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with default macOS settings.
- **OS & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20 and Metal 4.1 support), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

Download the 8-bit MLX Gemma 4 31B checkpoint (~33 GB) and the RedHatAI DFlash2 speculative drafter (~2.4 GB):

```bash
hf download mlx-community/gemma-4-31b-it-8bit \
  --local-dir "$HOME/models/mlx-community/gemma-4-31b-it-8bit"

hf download RedHatAI/gemma-4-31B-it-speculator.dflash2 \
  --local-dir "$HOME/models/RedHatAI/gemma-4-31B-it-speculator.dflash2"
```

### 2. Build & Start the Server

```bash
# Compile Metal 4.1 shaders and the C++20 engine + HTTP server
make -j4 metallib && make -j4 all

# Set up the isolated Python environment for the tokenizer helper
uv sync

# Start the server in the background (waits for /health)
MODEL_DIR="$HOME/models/mlx-community/gemma-4-31b-it-8bit" \
DRAFT_DIR="$HOME/models/RedHatAI/gemma-4-31B-it-speculator.dflash2" \
./start.sh start

# Check status, health, or stop
./start.sh status
curl -s http://127.0.0.1:8113/health | python3 -m json.tool
./start.sh stop
```

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions
curl -s http://127.0.0.1:8113/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31b-it-metal",
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic-compatible Messages API
curl -s http://127.0.0.1:8113/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31b-it-metal",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 19 * 21? Answer with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Models & Drafters:** Google ([`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it)) and `mlx-community` ([`mlx-community/gemma-4-31b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit)) for the target 8-bit MLX checkpoint; RedHatAI for [`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2).
- **Apple Silicon Metal & Sampling Community:** `bleugreen` and `jundot` for zero-overhead GPU batched top-K verification ([`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203)); the Apple MLX Team ([`ml-explore/mlx`](https://github.com/ml-explore/mlx)) for the 8-bit integer matrix multiplication algorithm; `@bonellisystems` for Apple M5 Ultra hardware 8-bit matrix-acceleration inspiration ([X post](https://x.com/bonellisystems/status/2132477881137893455), [`bonellisystems/splash-m5-ultra`](https://github.com/bonellisystems/splash-m5-ultra)); and [`@Cut_Code`](https://x.com/Cut_Code/status/2126679348312686793) for M5 Ultra file-edit benchmarks motivating prompt-lookup drafting.
- **SoloSpec Research & Community:** Pavlo Molchanov (`@PavloMolchanov`) and NVIDIA Research for the SoloSpec self-drafting architecture and Gemma-4-31B benchmarks ([accepted tokens post](https://x.com/PavloMolchanov/status/2132752850732421168), [speedups post](https://x.com/PavloMolchanov/status/2132752855518097703), [`NVlabs/SoloSpec`](https://github.com/NVlabs/SoloSpec), [`nvidia/solospec`](https://huggingface.co/collections/nvidia/solospec), [Project Page](https://nvlabs.github.io/SoloSpec/)); and [`@minimodels_ai`](https://x.com/minimodels_ai/status/2132845041529848232) for the first Apple M5 Ultra Metal SoloSpec port.
- **Cross-Engine & Foundational Research:** Shared Metal 4.1 design patterns from sibling Apple Silicon engines (`sabi-noema-metal` and `mimo-9b-metal`); lossless speculative rejection sampling (Leviathan et al. 2023; Chen et al. 2023); speculative tree verification (SpecInfer, Miao et al. 2024); and FlashAttention split-memory parallel decoding (Tri Dao et al. 2023).
- **Optimization Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
