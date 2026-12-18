#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace gemma4 {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct Gemma4Config {
    static constexpr uint32_t NUM_LAYERS      = 60;
    static constexpr uint32_t H               = 5376;
    static constexpr uint32_t INTER           = 21504;
    static constexpr uint32_t VOCAB_SIZE      = 262144;
    static constexpr float    RMS_EPS         = 1e-6f;
    static constexpr float    EMBED_SCALE     = 73.32121111929344f; // sqrt(5376)
    static constexpr float    LOGIT_SOFTCAP   = 30.0f;

    // Sliding Attention (50 layers: l % 6 != 5)
    static constexpr uint32_t SWA_Q_HEADS     = 32;
    static constexpr uint32_t SWA_KV_HEADS    = 16;
    static constexpr uint32_t SWA_HEAD_DIM    = 256;
    static constexpr uint32_t SWA_Q_DIM       = 8192;  // 32 * 256
    static constexpr uint32_t SWA_KV_DIM      = 4096;  // 16 * 256
    static constexpr uint32_t SWA_QKV_DIM     = 16384; // 8192 + 4096 + 4096
    static constexpr uint32_t SWA_WINDOW      = 1024;
    static constexpr uint32_t SWA_RING        = 4096;  // power of 2 >= 2 * PREFILL_CHUNK (2048)
    static constexpr float    SWA_ROPE_THETA  = 10000.0f;

    // Global Full Attention (10 layers: l % 6 == 5, k_eq_v = True, Proportional RoPE 25%)
    static constexpr uint32_t FA_Q_HEADS      = 32;
    static constexpr uint32_t FA_KV_HEADS     = 4;
    static constexpr uint32_t FA_HEAD_DIM     = 512;
    static constexpr uint32_t FA_Q_DIM        = 16384; // 32 * 512
    static constexpr uint32_t FA_KV_DIM       = 2048;  // 4 * 512
    static constexpr uint32_t FA_QK_DIM       = 18432; // 16384 + 2048 (no v_proj!)
    static constexpr float    FA_ROPE_THETA   = 1000000.0f;

    static constexpr uint32_t NUM_SWA_LAYERS  = 50;
    static constexpr uint32_t NUM_FA_LAYERS   = 10;

    // DFlash2 (RedHatAI/gemma-4-31B-it-speculator.dflash2)
    static constexpr uint32_t DF_LAYERS       = 5;
    static constexpr uint32_t DF_BLOCK        = 8;
    static constexpr uint32_t DF_Q_HEADS      = 32;
    static constexpr uint32_t DF_KV_HEADS     = 16;
    static constexpr uint32_t DF_HEAD_DIM     = 256;
    static constexpr uint32_t DF_Q_DIM        = 8192;
    static constexpr uint32_t DF_KV_DIM       = 4096;
    static constexpr uint32_t DF_INTER        = 21504;
    static constexpr uint32_t DF_WINDOW       = 2048;
    static constexpr uint32_t DF_CONV_GROUP   = 16;
    static constexpr uint32_t DF_CONV_GROUPS  = 336;   // 5376 / 16
    static constexpr uint32_t DF_CONV_PROJ    = 1344;  // 4 * 336
    static constexpr uint32_t DF_SEL_RANK     = 256;
    static constexpr uint32_t DF_SEL_TOPK     = 16;
    static constexpr float    DF_ROPE_THETA   = 10000.0f;
    static constexpr int32_t  DF_MASK_TOKEN   = 4;
    static constexpr int      DF_TAPS[5]      = {1, 17, 29, 47, 59};

    static constexpr bool is_full_attn(int l) { return (l % 6) == 5; }
};

struct Mlx8Linear {
    Slice w; // [N, K] uint8
    Slice s; // [N, K/64] BF16 scales
    Slice b; // [N, K/64] BF16 biases
    uint32_t N = 0, K = 0;
};

struct Q8Linear {
    Slice w; // [N, K] int8
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct Q4Linear {
    Slice w; // [N, K/2] uint8 (de-interleaved g32: byte j holds lo=q[j]+8, hi=q[j+16]+8)
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct LayerWeights {
    bool is_full = false;
    uint32_t attn_idx = 0; // 0..49 for SWA, 0..9 for FA
    float layer_scalar = 1.0f;
    Slice input_norm;      // [5376] BF16
    Slice post_attn_norm;  // [5376] BF16
    Slice pre_ffn_norm;    // [5376] BF16
    Slice post_ffn_norm;   // [5376] BF16

    Mlx8Linear qkv_proj;   // SWA: [16384, 5376] (Q+K+V), FA: [18432, 5376] (Q+K)
    Slice q_norm;          // SWA: [256] BF16, FA: [512] BF16
    Slice k_norm;          // SWA: [256] BF16, FA: [512] BF16
    Mlx8Linear o_proj;     // SWA: [5376, 8192], FA: [5376, 16384]

    Mlx8Linear gate_proj;  // [21504, 5376]
    Mlx8Linear up_proj;    // [21504, 5376]
    Mlx8Linear down_proj;  // [5376, 21504]
};

struct DFlash2LayerWeights {
    Slice input_norm;      // [5376] BF16
    Slice post_norm;       // [5376] BF16
    Slice attn_conv_base;  // [2, 2, 5376] BF16
    Slice attn_conv_proj;  // [1344, 5376] BF16
    Slice mlp_conv_base;   // [2, 2, 5376] BF16
    Slice mlp_conv_proj;   // [1344, 5376] BF16
    Slice q_norm;          // [256] BF16
    Slice k_norm;          // [256] BF16
    Q4Linear qkv_proj;     // [16384, 5376] Q4_0 contiguous (Q+K+V); q/k/v are zero-copy views!
    Q4Linear q_proj;       // [8192, 5376] Q4_0 view into qkv_proj[0..8191]
    Q4Linear k_proj;       // [4096, 5376] Q4_0 view into qkv_proj[8192..12287]
    Q4Linear v_proj;       // [4096, 5376] Q4_0 view into qkv_proj[12288..16383]
    Q4Linear o_proj;       // [5376, 8192] Q4_0 de-interleaved
    Q4Linear gate_proj;    // [21504, 5376] Q4_0 de-interleaved
    Q4Linear up_proj;      // [21504, 5376] Q4_0 de-interleaved
    Q4Linear down_proj;    // [5376, 21504] Q4_0 de-interleaved
};

struct DFlash2Weights {
    bool loaded = false;
    bool has_lm_head_q4 = false;
    Q4Linear fc_w;         // [5376, 26880] Q4_0 de-interleaved
    Q4Linear lm_head_q4;   // [262144, 5376] draft-only Q4_0 copy of tied embed_tokens
    Slice hidden_norm;     // [5376] BF16
    Slice final_norm;      // [5376] BF16
    Slice sel_hidden_proj; // [256, 5376] BF16
    Slice sel_pred_cb;     // [262144, 256] BF16
    Slice sel_succ_cb;     // [262144, 256] BF16
    DFlash2LayerWeights layers[Gemma4Config::DF_LAYERS];
};

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static void quantize_bf16_to_q4(const uint16_t* src, uint8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    size_t row_bytes = K >> 1;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src + (size_t)r * K;
        uint8_t* wr = dst_w + (size_t)r * row_bytes;
        uint16_t* sr = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            const uint16_t* grp = row + (size_t)g * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(grp[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
            sr[g] = f32_to_fp16(sc);
            uint8_t* wg = wr + (size_t)g * 16u;
            for (int j = 0; j < 16; ++j) {
                int ql = (int)std::lrintf(vals[j] * inv);
                int qh = (int)std::lrintf(vals[j + 16] * inv);
                if (ql > 7) ql = 7; else if (ql < -8) ql = -8;
                if (qh > 7) qh = 7; else if (qh < -8) qh = -8;
                wg[j] = (uint8_t)((uint32_t)(ql + 8) | ((uint32_t)(qh + 8) << 4));
            }
        }
    }
}

static void quantize_mlx8_to_q4_rows(
    const uint8_t* src_w, const uint16_t* src_s, const uint16_t* src_b,
    uint8_t* dst_w, uint16_t* dst_s, uint32_t r0, uint32_t r1, uint32_t K
) {
    uint32_t kg = K >> 5;
    uint32_t mg_cnt = K >> 6;
    size_t row_bytes = K >> 1;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* rw = src_w + (size_t)r * K;
        const uint16_t* rs = src_s + (size_t)r * mg_cnt;
        const uint16_t* rb = src_b + (size_t)r * mg_cnt;
        uint8_t* dw = dst_w + (size_t)r * row_bytes;
        uint16_t* ds = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            uint32_t mg = g >> 1;
            float msc = bf16_to_f32(rs[mg]);
            float mbi = bf16_to_f32(rb[mg]);
            const uint8_t* grp = rw + (size_t)g * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = (float)grp[i] * msc + mbi;
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
            ds[g] = f32_to_fp16(sc);
            uint8_t* wg = dw + (size_t)g * 16u;
            for (int j = 0; j < 16; ++j) {
                int ql = (int)std::lrintf(vals[j] * inv);
                int qh = (int)std::lrintf(vals[j + 16] * inv);
                if (ql > 7) ql = 7; else if (ql < -8) ql = -8;
                if (qh > 7) qh = 7; else if (qh < -8) qh = -8;
                wg[j] = (uint8_t)((uint32_t)(ql + 8) | ((uint32_t)(qh + 8) << 4));
            }
        }
    }
}

static void quantize_bf16_to_q8(const uint16_t* src, int8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src + (size_t)r * K;
        int8_t* wr = dst_w + (size_t)r * K;
        uint16_t* sr = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            const uint16_t* grp = row + (size_t)g * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(grp[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            sr[g] = f32_to_fp16(sc);
            int8_t* wg = wr + (size_t)g * 32u;
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lrintf(vals[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                wg[i] = (int8_t)q;
            }
        }
    }
}

struct CopyJob {
    std::string file_path;
    uint64_t file_offset = 0;
    size_t nbytes = 0;
    void* dst = nullptr;
};

static bool run_copy_jobs(const std::vector<CopyJob>& jobs) {
    if (jobs.empty()) return true;
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (unsigned t = 0; t < nthreads; ++t) {
        workers.emplace_back([&]() {
            std::unordered_map<std::string, int> fds;
            while (ok.load(std::memory_order_relaxed)) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                const auto& j = jobs[i];
                int fd = -1;
                auto it = fds.find(j.file_path);
                if (it != fds.end()) fd = it->second;
                else {
                    fd = ::open(j.file_path.c_str(), O_RDONLY);
                    if (fd < 0) { ok.store(false); break; }
                    fds[j.file_path] = fd;
                }
                size_t done = 0;
                uint8_t* dp = static_cast<uint8_t*>(j.dst);
                while (done < j.nbytes) {
                    size_t chunk = std::min<size_t>(j.nbytes - done, 64ull << 20);
                    ssize_t nr = ::pread(fd, dp + done, chunk, (off_t)(j.file_offset + done));
                    if (nr <= 0) { ok.store(false); break; }
                    done += (size_t)nr;
                }
            }
            for (auto& kv : fds) ::close(kv.second);
        });
    }
    for (auto& w : workers) w.join();
    return ok.load();
}

struct Gemma4Weights {
    Mlx8Linear embed_tokens; // [262144, 5376] MLX8 (shared tied lm_head + DFlash2 lm_head!)
    Slice final_norm;        // [5376] BF16
    LayerWeights layers[Gemma4Config::NUM_LAYERS];
    DFlash2Weights dflash;

    bool load(const std::string& model_dir, const std::string& dflash_dir,
              MetalArena& arena, MMPipeline* first_touch_pso) {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            std::fprintf(stderr, "[weights] load_directory failed: %s\n", model_dir.c_str());
            return false;
        }
        std::fprintf(stderr, "[weights] Indexed %zu tensors across %zu shards\n",
                     idx.tensors.size(), idx.shard_files.size());

        constexpr uint32_t H = Gemma4Config::H;
        constexpr uint32_t I = Gemma4Config::INTER;
        constexpr uint32_t V = Gemma4Config::VOCAB_SIZE;
        std::vector<CopyJob> jobs;
        jobs.reserve(1800);

        auto enqueue_raw = [&](const std::string& name, void* dst, size_t expected) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end() || it->second.nbytes != expected) {
                std::fprintf(stderr, "[weights] Missing/bad tensor %s (got %llu expected %zu)\n",
                             name.c_str(),
                             (unsigned long long)(it == idx.tensors.end() ? 0 : it->second.nbytes),
                             expected);
                return false;
            }
            jobs.push_back(CopyJob{it->second.file_path, it->second.file_offset, expected, dst});
            return true;
        };

        auto alloc_bf16 = [&](const std::string& name, size_t elems, Slice& out) -> bool {
            out = arena.alloc(elems * 2);
            return enqueue_raw(name, out.cpu_ptr, elems * 2);
        };
        auto alloc_mlx8 = [&](const std::string& base, uint32_t N, uint32_t K, Mlx8Linear& out) -> bool {
            out.N = N; out.K = K;
            size_t kg = K >> 6;
            out.w = arena.alloc((size_t)N * K);
            out.s = arena.alloc((size_t)N * kg * 2);
            out.b = arena.alloc((size_t)N * kg * 2);
            return enqueue_raw(base + ".weight", out.w.cpu_ptr, (size_t)N * K)
                && enqueue_raw(base + ".scales", out.s.cpu_ptr, (size_t)N * kg * 2)
                && enqueue_raw(base + ".biases", out.b.cpu_ptr, (size_t)N * kg * 2);
        };
        auto alloc_mlx8_fused = [&](const std::vector<std::pair<std::string, uint32_t>>& parts,
                                    uint32_t K, Mlx8Linear& out) -> bool {
            uint32_t total_N = 0;
            for (const auto& pr : parts) total_N += pr.second;
            out.N = total_N; out.K = K;
            size_t kg = K >> 6;
            out.w = arena.alloc((size_t)total_N * K);
            out.s = arena.alloc((size_t)total_N * kg * 2);
            out.b = arena.alloc((size_t)total_N * kg * 2);
            size_t row_off = 0;
            for (const auto& pr : parts) {
                uint8_t* dw = static_cast<uint8_t*>(out.w.cpu_ptr) + row_off * K;
                uint8_t* ds = static_cast<uint8_t*>(out.s.cpu_ptr) + row_off * kg * 2;
                uint8_t* db = static_cast<uint8_t*>(out.b.cpu_ptr) + row_off * kg * 2;
                if (!enqueue_raw(pr.first + ".weight", dw, (size_t)pr.second * K)) return false;
                if (!enqueue_raw(pr.first + ".scales", ds, (size_t)pr.second * kg * 2)) return false;
                if (!enqueue_raw(pr.first + ".biases", db, (size_t)pr.second * kg * 2)) return false;
                row_off += pr.second;
            }
            return true;
        };

        const std::string P = "language_model.model.";
        if (!alloc_mlx8(P + "embed_tokens", V, H, embed_tokens)) return false;
        if (!alloc_bf16(P + "norm.weight", H, final_norm)) return false;

        std::vector<uint16_t> layer_scalars_bf16(Gemma4Config::NUM_LAYERS, 0x3F80);
        uint32_t swa_i = 0, fa_i = 0;
        for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
            auto& L = layers[l];
            L.is_full = Gemma4Config::is_full_attn(l);
            L.attn_idx = L.is_full ? fa_i++ : swa_i++;
            std::string pfx = P + "layers." + std::to_string(l) + ".";
            if (!alloc_bf16(pfx + "input_layernorm.weight", H, L.input_norm)) return false;
            if (!alloc_bf16(pfx + "post_attention_layernorm.weight", H, L.post_attn_norm)) return false;
            if (!alloc_bf16(pfx + "pre_feedforward_layernorm.weight", H, L.pre_ffn_norm)) return false;
            if (!alloc_bf16(pfx + "post_feedforward_layernorm.weight", H, L.post_ffn_norm)) return false;
            if (!enqueue_raw(pfx + "layer_scalar", &layer_scalars_bf16[l], 2)) return false;

            std::string sp = pfx + "self_attn.";
            if (L.is_full) {
                if (!alloc_mlx8_fused({
                        {sp + "q_proj", Gemma4Config::FA_Q_DIM},
                        {sp + "k_proj", Gemma4Config::FA_KV_DIM},
                    }, H, L.qkv_proj)) return false;
                if (!alloc_bf16(sp + "q_norm.weight", Gemma4Config::FA_HEAD_DIM, L.q_norm)) return false;
                if (!alloc_bf16(sp + "k_norm.weight", Gemma4Config::FA_HEAD_DIM, L.k_norm)) return false;
                if (!alloc_mlx8(sp + "o_proj", H, Gemma4Config::FA_Q_DIM, L.o_proj)) return false;
            } else {
                if (!alloc_mlx8_fused({
                        {sp + "q_proj", Gemma4Config::SWA_Q_DIM},
                        {sp + "k_proj", Gemma4Config::SWA_KV_DIM},
                        {sp + "v_proj", Gemma4Config::SWA_KV_DIM},
                    }, H, L.qkv_proj)) return false;
                if (!alloc_bf16(sp + "q_norm.weight", Gemma4Config::SWA_HEAD_DIM, L.q_norm)) return false;
                if (!alloc_bf16(sp + "k_norm.weight", Gemma4Config::SWA_HEAD_DIM, L.k_norm)) return false;
                if (!alloc_mlx8(sp + "o_proj", H, Gemma4Config::SWA_Q_DIM, L.o_proj)) return false;
            }

            if (!alloc_mlx8(pfx + "mlp.gate_proj", I, H, L.gate_proj)) return false;
            if (!alloc_mlx8(pfx + "mlp.up_proj",   I, H, L.up_proj)) return false;
            if (!alloc_mlx8(pfx + "mlp.down_proj", H, I, L.down_proj)) return false;
        }

        // Load DFlash2 (quantized to de-interleaved Q4_0 + optional draft-only Q4_0 lm_head!)
        std::vector<CopyJob> df_jobs;
        struct Q4Job { std::string name; uint32_t N, K; Q4Linear* dst; };
        std::vector<Q4Job> qjobs;
        bool want_q4_head = true;
        if (const char* env = std::getenv("GEMMA4_Q4_DRAFT_HEAD")) {
            want_q4_head = (std::atoi(env) != 0);
        }
        SafetensorsIndex df_idx;
        if (!dflash_dir.empty() && df_idx.load_directory(dflash_dir)) {
            auto alloc_df_bf16 = [&](const std::string& name, size_t expected, Slice& out) -> bool {
                auto it = df_idx.tensors.find(name);
                if (it == df_idx.tensors.end() || it->second.nbytes != expected) {
                    std::fprintf(stderr, "[dflash2] Missing/bad tensor %s (got %llu expected %zu)\n",
                                 name.c_str(),
                                 (unsigned long long)(it == df_idx.tensors.end() ? 0 : it->second.nbytes),
                                 expected);
                    return false;
                }
                out = arena.alloc(expected);
                df_jobs.push_back(CopyJob{it->second.file_path, it->second.file_offset, expected, out.cpu_ptr});
                return true;
            };
            auto add_q4 = [&](const std::string& name, uint32_t N, uint32_t K, Q4Linear& dst) -> bool {
                auto it = df_idx.tensors.find(name);
                if (it == df_idx.tensors.end()) return false;
                dst.N = N; dst.K = K;
                dst.w = arena.alloc((size_t)N * (K >> 1));
                dst.s = arena.alloc((size_t)N * (K >> 5) * 2);
                qjobs.push_back(Q4Job{name, N, K, &dst});
                return true;
            };

            bool ok = true;
            ok &= add_q4("fc.weight", H, 5u * H, dflash.fc_w);
            ok &= alloc_df_bf16("hidden_norm.weight", (size_t)H * 2, dflash.hidden_norm);
            ok &= alloc_df_bf16("norm.weight", (size_t)H * 2, dflash.final_norm);
            ok &= alloc_df_bf16("candidate_selector.hidden_projection.weight", (size_t)Gemma4Config::DF_SEL_RANK * H * 2, dflash.sel_hidden_proj);
            ok &= alloc_df_bf16("candidate_selector.predecessor_codebook", (size_t)V * Gemma4Config::DF_SEL_RANK * 2, dflash.sel_pred_cb);
            ok &= alloc_df_bf16("candidate_selector.successor_codebook", (size_t)V * Gemma4Config::DF_SEL_RANK * 2, dflash.sel_succ_cb);

            for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
                auto& DL = dflash.layers[l];
                std::string pfx = "layers." + std::to_string(l) + ".";
                ok &= alloc_df_bf16(pfx + "input_layernorm.weight", (size_t)H * 2, DL.input_norm);
                ok &= alloc_df_bf16(pfx + "post_attention_layernorm.weight", (size_t)H * 2, DL.post_norm);
                ok &= alloc_df_bf16(pfx + "attention_conv.base_kernel", 4ull * H * 2, DL.attn_conv_base);
                ok &= alloc_df_bf16(pfx + "attention_conv.kernel_projection.weight", (size_t)Gemma4Config::DF_CONV_PROJ * H * 2, DL.attn_conv_proj);
                ok &= alloc_df_bf16(pfx + "mlp_conv.base_kernel", 4ull * H * 2, DL.mlp_conv_base);
                ok &= alloc_df_bf16(pfx + "mlp_conv.kernel_projection.weight", (size_t)Gemma4Config::DF_CONV_PROJ * H * 2, DL.mlp_conv_proj);
                ok &= alloc_df_bf16(pfx + "self_attn.q_norm.weight", (size_t)Gemma4Config::DF_HEAD_DIM * 2, DL.q_norm);
                ok &= alloc_df_bf16(pfx + "self_attn.k_norm.weight", (size_t)Gemma4Config::DF_HEAD_DIM * 2, DL.k_norm);
                {
                    constexpr uint32_t QN = Gemma4Config::DF_Q_DIM, KN = Gemma4Config::DF_KV_DIM, TN = QN + 2u * KN;
                    DL.qkv_proj.N = TN; DL.qkv_proj.K = H;
                    DL.qkv_proj.w = arena.alloc((size_t)TN * (H >> 1));
                    DL.qkv_proj.s = arena.alloc((size_t)TN * (H >> 5) * 2);
                    auto sub_slice = [](const Slice& base, size_t byte_off, size_t bytes) -> Slice {
                        Slice s = base;
                        s.offset += byte_off;
                        s.gpu_addr += byte_off;
                        s.cpu_ptr = static_cast<uint8_t*>(base.cpu_ptr) + byte_off;
                        s.size = bytes;
                        return s;
                    };
                    auto bind_q4_view = [&](const std::string& tname, uint32_t row_off, uint32_t rows, Q4Linear& dst) -> bool {
                        if (df_idx.tensors.find(tname) == df_idx.tensors.end()) return false;
                        dst.N = rows; dst.K = H;
                        size_t wb = (size_t)rows * (H >> 1), sb = (size_t)rows * (H >> 5) * 2;
                        dst.w = sub_slice(DL.qkv_proj.w, (size_t)row_off * (H >> 1), wb);
                        dst.s = sub_slice(DL.qkv_proj.s, (size_t)row_off * (H >> 5) * 2, sb);
                        qjobs.push_back(Q4Job{tname, rows, H, &dst});
                        return true;
                    };
                    ok &= bind_q4_view(pfx + "self_attn.q_proj.weight", 0u, QN, DL.q_proj);
                    ok &= bind_q4_view(pfx + "self_attn.k_proj.weight", QN, KN, DL.k_proj);
                    ok &= bind_q4_view(pfx + "self_attn.v_proj.weight", QN + KN, KN, DL.v_proj);
                }
                ok &= add_q4(pfx + "self_attn.o_proj.weight", H, Gemma4Config::DF_Q_DIM, DL.o_proj);
                ok &= add_q4(pfx + "mlp.gate_proj.weight", Gemma4Config::DF_INTER, H, DL.gate_proj);
                ok &= add_q4(pfx + "mlp.up_proj.weight", Gemma4Config::DF_INTER, H, DL.up_proj);
                ok &= add_q4(pfx + "mlp.down_proj.weight", H, Gemma4Config::DF_INTER, DL.down_proj);
            }
            if (ok && want_q4_head) {
                dflash.lm_head_q4.N = V;
                dflash.lm_head_q4.K = H;
                dflash.lm_head_q4.w = arena.alloc((size_t)V * (H >> 1));
                dflash.lm_head_q4.s = arena.alloc((size_t)V * (H >> 5) * 2);
                dflash.has_lm_head_q4 = true;
            }
            dflash.loaded = ok;
        }

        // Single arena commit + UltraFusion first-touch + parallel pread + parallel Q4_0 quantization!
        arena.commit_and_first_touch(first_touch_pso);
        jobs.insert(jobs.end(), df_jobs.begin(), df_jobs.end());
        if (!run_copy_jobs(jobs)) {
            std::fprintf(stderr, "[weights] run_copy_jobs failed!\n");
            return false;
        }
        for (uint32_t l = 0; l < Gemma4Config::NUM_LAYERS; ++l) {
            layers[l].layer_scalar = bf16_to_f32(layer_scalars_bf16[l]);
        }

        if (dflash.loaded && !qjobs.empty()) {
            std::atomic<size_t> qnext{0};
            std::atomic<bool> qok{true};
            unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
            std::vector<std::thread> qw;
            for (unsigned t = 0; t < nthreads; ++t) {
                qw.emplace_back([&]() {
                    std::unordered_map<std::string, int> fds;
                    std::vector<uint16_t> buf;
                    while (qok.load(std::memory_order_relaxed)) {
                        size_t i = qnext.fetch_add(1, std::memory_order_relaxed);
                        if (i >= qjobs.size()) break;
                        const auto& qj = qjobs[i];
                        const auto& ti = df_idx.tensors.at(qj.name);
                        int fd = -1;
                        auto it = fds.find(ti.file_path);
                        if (it != fds.end()) fd = it->second;
                        else {
                            fd = ::open(ti.file_path.c_str(), O_RDONLY);
                            if (fd < 0) { qok.store(false); break; }
                            fds[ti.file_path] = fd;
                        }
                        buf.resize(ti.nbytes >> 1);
                        uint16_t* src_bf = buf.data();
                        size_t done = 0;
                        uint8_t* dp = reinterpret_cast<uint8_t*>(src_bf);
                        while (done < ti.nbytes) {
                            size_t chunk = std::min<size_t>(ti.nbytes - done, 64ull << 20);
                            ssize_t nr = ::pread(fd, dp + done, chunk, (off_t)(ti.file_offset + done));
                            if (nr <= 0) { qok.store(false); break; }
                            done += (size_t)nr;
                        }
                        if (!qok.load(std::memory_order_relaxed)) break;
                        quantize_bf16_to_q4(src_bf,
                                            static_cast<uint8_t*>(qj.dst->w.cpu_ptr),
                                            static_cast<uint16_t*>(qj.dst->s.cpu_ptr),
                                            qj.N, qj.K);
                    }
                    for (auto& kv : fds) ::close(kv.second);
                });
            }
            for (auto& w : qw) w.join();
            if (!qok.load()) {
                std::fprintf(stderr, "[dflash2] Q4 quantization failed!\n");
                dflash.loaded = false;
            }
        }

        if (dflash.loaded && dflash.has_lm_head_q4) {
            unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
            std::vector<std::thread> hw;
            hw.reserve(nthreads);
            uint32_t rows_per = (V + nthreads - 1u) / nthreads;
            for (unsigned t = 0; t < nthreads; ++t) {
                uint32_t r0 = t * rows_per;
                uint32_t r1 = std::min(V, r0 + rows_per);
                if (r0 >= r1) break;
                hw.emplace_back([&, r0, r1]() {
                    quantize_mlx8_to_q4_rows(
                        static_cast<const uint8_t*>(embed_tokens.w.cpu_ptr),
                        static_cast<const uint16_t*>(embed_tokens.s.cpu_ptr),
                        static_cast<const uint16_t*>(embed_tokens.b.cpu_ptr),
                        static_cast<uint8_t*>(dflash.lm_head_q4.w.cpu_ptr),
                        static_cast<uint16_t*>(dflash.lm_head_q4.s.cpu_ptr),
                        r0, r1, H);
                });
            }
            for (auto& w : hw) w.join();
        }

        auto t1 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[weights] Loaded Gemma-4-31B-IT MLX-8bit%s in %.2fs (%.2f GiB across %zu slabs; L0 scalar=%.4f, L5 scalar=%.4f)\n",
                     dflash.loaded ? (dflash.has_lm_head_q4 ? " + Q4_0 DFlash2 (Q4 draft head)" : " + Q4_0 DFlash2 (MLX8 draft head)") : "",
                     std::chrono::duration<double>(t1 - t0).count(),
                     (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                     arena.num_slabs(),
                     layers[0].layer_scalar, layers[5].layer_scalar);
        return true;
    }
};

} // namespace gemma4
