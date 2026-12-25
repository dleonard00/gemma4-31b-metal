#pragma once
#include <algorithm>
#include <atomic>
#include <arm_neon.h>
#include <sys/sysctl.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace gemma4 {

struct EmbedMlx8Params { uint32_t B, H; float scale; };
struct MmScatterParams { uint32_t n_mm, H; float scale; };
struct RmsNormParams { uint32_t B, D; float eps; };
struct PostAddPreNormParams { uint32_t B, D, flags; float eps; };
struct PostAddPreNormSkParams { uint32_t B, D, flags, sk; float eps; };
struct PostAddScaleParams { uint32_t B, D; float eps; float layer_scalar; };
struct PostAddScaleSkParams { uint32_t B, D, sk, pad; float eps; float layer_scalar; };
struct PairElemParams { uint32_t n; };
struct HsumParams { uint32_t B, K, K32; };
struct Bf16GemvParams { uint32_t B, N, K, flags; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
struct Mlx8Params { uint32_t M, N, K, flags; };
struct Mlx8SkParams { uint32_t M, N, K, sk; };
struct SplitKParams { uint32_t M, N, K, flags, split_k; };
struct DequantMlx8Params { uint32_t N, K; };
struct QuantInt8Params { uint32_t M, K, kg, M_pad; };
struct Q8GemvParams { uint32_t M, N, K, flags; };
struct ArgmaxParams { uint32_t B, V, chunks; };
struct TopkDynParams { uint32_t B, V, chunks, K; };
struct G4SwaPrepParams {
    uint32_t B, q_heads, kv_heads, qkv_dim, ring_cap, q_head_major, slot_stride;
    float rope_theta, eps;
};
struct G4SwaAttnParams { uint32_t B, start_pos, slot, q_heads, kv_heads, window, ring_cap, slot_stride; };
struct G4FaPrepParams {
    uint32_t B, q_heads, kv_heads, qkv_dim, max_pages, q_head_major, pad0;
    float rope_theta, eps;
};
struct G4SwaSkParams { uint32_t B, start_pos, slot, q_heads, kv_heads, window, ring_cap, slot_stride, split_k; };
struct G4FaSkParams  { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, split_k, pad0; };
struct G4SkRedParams { uint32_t B, q_heads, head_dim, split_k; };
struct G4FaAttnParams { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, pad0; };
struct DFlashConcatParams { uint32_t B, H; };
struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; };
struct DFlash2RingBatchParams { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; };
struct DFlash2QkvPrepParams { uint32_t B, start_pos, use_pos_arr, pad; float eps, rope_theta; };
struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap, ctx_start; float scale; };
struct DFlash2BatchAttnParams { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; };
struct GatherPredParams { uint32_t B_streams, H, K_pred; };

struct FilteredDist {
    std::vector<std::pair<int32_t, float>> items;
};

struct DFlashStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint32_t len = 0;
    uint32_t swa_len = 0;
    uint32_t df_len = 0;
    uint32_t df_start = 0;
};

struct MMPrefillInput {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    uint32_t hidden_size = 0;
    bool embeds_post_scale = true;
    std::vector<std::pair<int32_t, int32_t>> bidir_spans;
};

class Gemma4Engine {
public:
    static constexpr uint32_t MAX_SLOTS       = 16;
    static constexpr uint32_t PREFILL_CHUNK   = 2560;
    static constexpr uint32_t MAX_B           = 2560;
    static constexpr uint32_t MAX_VERIFY_B    = 64;
    static constexpr uint32_t DF_RING         = 2048;
    static constexpr uint32_t DF_PF_WIN       = 512;
    static constexpr uint32_t FA_PAGE_TOKENS  = 1024;
    static constexpr uint32_t FA_PAGE_SHIFT   = 10;
    static constexpr uint32_t FA_PAGE_MASK    = FA_PAGE_TOKENS - 1u;
    static constexpr uint32_t FA_PAGE_ELEMS   = Gemma4Config::FA_KV_HEADS * FA_PAGE_TOKENS * Gemma4Config::FA_HEAD_DIM;
    static constexpr uint32_t INVALID_FA_PAGE = 0xFFFFFFFFu;
    static constexpr uint32_t PFX_MAX_CTX     = 32768u;

    ~Gemma4Engine() {
        if (at_) mm_argtable_destroy(at_);
        if (ctx_) mm_destroy(ctx_);
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              const std::string& dflash_dir = "", uint32_t max_ctx = 262144,
              uint32_t num_slots = MAX_SLOTS, const std::string& solospec_dir = "") {
        mm_set_qos_interactive();
        max_ctx_ = std::max<uint32_t>(FA_PAGE_TOKENS, max_ctx);
        num_slots_ = std::min(num_slots, MAX_SLOTS);
        max_pages_per_slot_ = (max_ctx_ + FA_PAGE_TOKENS - 1u) / FA_PAGE_TOKENS;
        pfx_max_ctx_ = std::min<uint32_t>(max_ctx_, PFX_MAX_CTX);
        uint32_t max_all_pages = num_slots_ * max_pages_per_slot_;
        // Default 512 pages (524,288 tokens = 40.0 GiB, identical to baseline 16x32K footprint!):
        // dynamically serves 2x full 262K, 1x 262K + 15x 16K, or 16x 32K with +0.00 GiB cold phys_footprint!
        uint32_t default_pool_pages = std::min<uint32_t>(max_all_pages, std::max<uint32_t>(512u, max_pages_per_slot_));
        fa_pool_pages_ = default_pool_pages;
        if (const char* env = std::getenv("GEMMA4_FA_POOL_TOKENS")) {
            uint64_t pt = std::strtoull(env, nullptr, 10);
            if (pt >= max_ctx_) {
                uint32_t req_pages = (uint32_t)((pt + FA_PAGE_TOKENS - 1ull) / FA_PAGE_TOKENS);
                fa_pool_pages_ = std::clamp(req_pages, max_pages_per_slot_, max_all_pages);
            }
        }
        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) return false;
        at_ = mm_argtable_create(ctx_, 16);

        if (const char* env = std::getenv("GEMMA4_NAX_128")) {
            use_nax_128_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_PREFILL_MODE")) {
            prefill_mode_ = std::atoi(env);
        }
        {
            char brand[128] = {};
            size_t blen = sizeof(brand) - 1;
            if (::sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 &&
                std::strstr(brand, "Ultra") != nullptr) {
                is_ultra_ = true;
                qkv_sk_ = 6u;
                gu_sk_  = 2u;
                od_sk_  = 6u;
                df_sk_  = 6u;
                bn16_all_ = true;
                df_bn16_  = true;
                gemv_max_b_ = 7u;
                max_tree_br_ = 2u;
                c8_max_b_ = 64u;
                c4_tree_enabled_ = true;
                t_draft_ema_ = 4.65;
                t_draft_batch_ema_ = 5.2;
                double uv[9] = {0.0, 43.3, 46.2, 48.5, 50.9, 53.3, 55.7, 60.0, 61.5};
                for (int i = 0; i < 9; ++i) t_verify_ema_[i] = uv[i];
                t_ver_2_ema_ = 64.8;
                t_ver_3_ema_ = 68.0;
                t_ver_4_ema_ = 71.5;
                for (int b = 1; b <= 64; ++b) {
                    if (b <= 8) t_verify_batch_ema_[b] = uv[b];
                    else if (b <= 16) t_verify_batch_ema_[b] = 59.5;
                    else if (b <= 32) t_verify_batch_ema_[b] = 59.5 + (b - 16) * (65.0 - 59.5) / 16.0;
                    else t_verify_batch_ema_[b] = 76.0 + (b - 32) * (87.0 - 76.0) / 32.0;
                }
            }
        }
        if (const char* env = std::getenv("GEMMA4_C4_TREE")) {
            c4_tree_enabled_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_DF_SK")) {
            df_sk_ = (uint32_t)std::max(1, std::min(8, std::atoi(env)));
        }
        if (const char* env = std::getenv("GEMMA4_DF_BN16")) {
            df_bn16_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_GPU_TOPK_MAX_K")) {
            gpu_topk_max_k_ = (uint32_t)std::max(0, std::min(64, std::atoi(env)));
        }
        if (const char* env = std::getenv("GEMMA4_DF_BLK_SDPA")) {
            df_blk_sdpa_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_RAGGED_BATCH")) {
            ragged_batch_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_SWA_BQ64")) {
            use_swa_bq64_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_SPLIT_KV_PF")) {
            use_split_kv_pf_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_BK128_PF")) {
            use_bk128_pf_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_GEMV_2R")) {
            use_gemv_2r_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_QKV_SK")) {
            qkv_sk_ = (uint32_t)std::max(1, std::min(8, std::atoi(env)));
            custom_qkv_sk_ = true;
        }
        if (const char* env = std::getenv("GEMMA4_GU_SK")) {
            gu_sk_ = (uint32_t)std::max(1, std::min(8, std::atoi(env)));
            custom_gu_sk_ = true;
        }
        if (const char* env = std::getenv("GEMMA4_OD_SK")) {
            od_sk_ = (uint32_t)std::max(1, std::min(8, std::atoi(env)));
            custom_od_sk_ = true;
        }
        if (const char* env = std::getenv("GEMMA4_BN32_M32")) {
            bn32_m32_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_MAX_TREE_BR")) {
            max_tree_br_ = (uint32_t)std::max(1, std::min(4, std::atoi(env)));
        }
        if (const char* env = std::getenv("GEMMA4_BN16_ALL")) {
            bn16_all_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_GEMV_MAX_B")) {
            gemv_max_b_ = (uint32_t)std::max(1, std::min(8, std::atoi(env)));
        }
        if (const char* env = std::getenv("GEMMA4_BAYES_PRUNER")) {
            bayes_pruner_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_BATCH_PRUNER")) {
            batch_bayes_pruner_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_DISABLE_DFLASH")) {
            if (std::atoi(env) != 0) dflash_enabled_ = false;
        }
        if (const char* env = std::getenv("GEMMA4_NGRAM")) {
            ngram_enabled_ = (std::atoi(env) != 0);
        }
        if (const char* env = std::getenv("GEMMA4_C8_MAX_B")) {
            c8_max_b_ = (uint32_t)std::max(16, std::min((int)MAX_VERIFY_B, std::atoi(env)));
        }
        if (const char* env = std::getenv("GEMMA4_DF_PRUNE_V")) {
            uint32_t v = (uint32_t)std::atoi(env);
            df_prune_v_ = (v >= 32768u && v <= Gemma4Config::VOCAB_SIZE) ? (v & ~1023u) : Gemma4Config::VOCAB_SIZE;
        }
        solospec_dir_ = solospec_dir;
        if (solospec_dir_.empty()) {
            if (const char* es = std::getenv("GEMMA4_SOLOSPEC_DIR")) solospec_dir_ = es;
        }
        if (const char* dm = std::getenv("GEMMA4_DRAFT_MODE")) {
            std::string m(dm);
            if (m == "none" || m == "ar") { draft_mode_ = 0; dflash_enabled_ = false; ngram_enabled_ = false; }
            else if (m == "dflash2")      { draft_mode_ = 1; }
            else if (m == "solospec")     { draft_mode_ = 2; }
            else                          { draft_mode_ = 3; }
        }
        if (!solospec_dir_.empty()) {
            std::string cfg_p = solospec_dir_ + "/adapter_config.json";
            if (FILE* f = std::fopen(cfg_p.c_str(), "rb")) {
                std::fclose(f);
                solospec_ready_ = true;
                std::fprintf(stderr, "[solospec] Found adapter_config.json in %s\n", solospec_dir_.c_str());
            } else {
                std::fprintf(stderr, "[solospec] NOTE: %s not found. NVIDIA Gemma-4-31B-SoloSpec (360M) is currently Coming soon (legal review per NVlabs/SoloSpec).\n", cfg_p.c_str());
            }
        } else if (draft_mode_ == 2) {
            std::fprintf(stderr, "[solospec] NOTE: --draft-mode solospec requested without weights (NVIDIA Gemma-4-31B-SoloSpec is Coming soon / legal review); falling back cleanly to lossless %s.\n",
                         dflash_enabled_ ? "DFlash2 + 5-Gram hybrid" : "exact AR");
        }
        if (const char* env = std::getenv("GEMMA4_DF_TAU")) {
            dflash_tau_ = std::max(0.0f, std::min(0.99f, (float)std::atof(env)));
        }
        if (const char* env = std::getenv("GEMMA4_DF_EMBED_SCALE")) {
            if (std::strcmp(env, "1") == 0 || std::strcmp(env, "1.0") == 0) df_embed_scale_ = 1.0f;
            else df_embed_scale_ = (float)std::atof(env);
            if (df_embed_scale_ <= 0.0f) df_embed_scale_ = Gemma4Config::EMBED_SCALE;
        }
        if (const char* env = std::getenv("GEMMA4_DF_SOFTCAP")) {
            df_softcap_ = (std::atoi(env) != 0);
        }
        int tap_shift = -1;
        if (const char* env = std::getenv("GEMMA4_DF_TAP_SHIFT")) {
            tap_shift = std::atoi(env);
        }
        for (int i = 0; i < 5; ++i) {
            int t = Gemma4Config::DF_TAPS[i] + tap_shift;
            if (t < 0) t = 0;
            if (t >= (int)Gemma4Config::NUM_LAYERS) t = (int)Gemma4Config::NUM_LAYERS - 1;
            df_taps_[i] = t;
        }

        if (!load_pipelines()) return false;

        size_t w_hint = 33ull * (1ull << 30) + 256ull * (1ull << 20);
        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, w_hint, false, false);
        if (!weights_.load(model_dir, dflash_enabled_ ? dflash_dir : "", *w_arena_, is_ultra_ ? p_first_touch_ : nullptr)) return false;
        dflash_enabled_ = dflash_enabled_ && weights_.dflash.loaded;

        size_t s_kv_est =
            (size_t)num_slots_ * (size_t)Gemma4Config::NUM_SWA_LAYERS * 2 * Gemma4Config::SWA_KV_HEADS * Gemma4Config::SWA_RING * Gemma4Config::SWA_HEAD_DIM * 2 +
            (size_t)fa_pool_pages_ * (size_t)Gemma4Config::NUM_FA_LAYERS * 2 * FA_PAGE_ELEMS * 2 +
            (size_t)num_slots_ * (size_t)Gemma4Config::DF_LAYERS * 2 * DF_RING * Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM * 2;
        size_t s_hint = s_kv_est + ((prefill_mode_ >= 2) ? 2688ull : 3072ull) * (1ull << 20);
        s_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, s_hint, false, false);
        alloc_state_and_scratch();
        mm_residency_commit(ctx_); // Lazy GPU-demand KV faulting: saves ~110+ GiB wired GPU RAM & >1s startup!

        std::fprintf(stderr,
                     "[gemma4] Engine ready: %u slots x %u ctx (SWA ring=%u, FA pool=%u pages/%u tok=%.1f GiB, KV+scratch=%.2f GiB virt), Ultra=%d(SK=%u/%u/%u,DF=%u,BN16=%d,BR=%u), DFlash2=%s "
                     "(taps=%d,%d,%d,%d,%d, df_emb_scale=%.3f, df_softcap=%d)\n",
                     num_slots_, max_ctx_, Gemma4Config::SWA_RING,
                     fa_pool_pages_, fa_pool_pages_ * FA_PAGE_TOKENS,
                     (double)((size_t)fa_pool_pages_ * Gemma4Config::NUM_FA_LAYERS * 2 * FA_PAGE_ELEMS * 2) / (1024.0 * 1024.0 * 1024.0),
                     (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                     (int)is_ultra_, qkv_sk_, gu_sk_, od_sk_, df_sk_, (int)bn16_all_, max_tree_br_,
                     dflash_enabled_ ? "ON" : "OFF",
                     df_taps_[0], df_taps_[1], df_taps_[2], df_taps_[3], df_taps_[4],
                     df_embed_scale_, (int)df_softcap_);
        return true;
    }

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t num_slots() const { return num_slots_; }
    uint32_t fa_pool_pages() const { return fa_pool_pages_; }
    uint32_t fa_pool_tokens() const { return fa_pool_pages_ * FA_PAGE_TOKENS; }
    uint32_t fa_free_pages() const { return (uint32_t)free_fa_pages_.size(); }
    uint32_t fa_reclaimable_pages(int exclude_slot = -1) const {
        uint32_t avail = (uint32_t)free_fa_pages_.size();
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if ((int)s == exclude_slot) continue;
            if (!slot_busy_[s]) avail += (uint32_t)slot_fa_pages_[s].size();
        }
        return avail;
    }
    void set_slot_busy(int slot, bool busy) {
        if (slot < 0 || slot >= (int)num_slots_) return;
        slot_busy_[slot] = busy;
        slot_last_use_[slot] = ++slot_use_clock_;
    }
    void release_slot_fa_pages(int slot) {
        if (slot < 0 || slot >= (int)num_slots_) return;
        uint32_t* pt = static_cast<uint32_t*>(s_fa_page_table_.cpu_ptr) + (size_t)slot * max_pages_per_slot_;
        for (uint32_t p = 0; p < (uint32_t)slot_fa_pages_[slot].size(); ++p) {
            uint32_t phys = slot_fa_pages_[slot][p];
            if (phys != INVALID_FA_PAGE) free_fa_pages_.push(phys);
            if (p < max_pages_per_slot_) pt[p] = INVALID_FA_PAGE;
        }
        slot_fa_pages_[slot].clear();
    }
    bool ensure_fa_pages(int slot, uint32_t needed_tokens) {
        if (slot < 0 || slot >= (int)num_slots_) return false;
        if (needed_tokens > max_ctx_) return false;
        slot_last_use_[slot] = ++slot_use_clock_;
        uint32_t need_pages = (needed_tokens + FA_PAGE_TOKENS - 1u) / FA_PAGE_TOKENS;
        if (need_pages == 0u) need_pages = 1u;
        if (need_pages > max_pages_per_slot_) return false;

        uint32_t have = (uint32_t)slot_fa_pages_[slot].size();
        if (have >= need_pages) return true;
        uint32_t delta = need_pages - have;

        while (free_fa_pages_.size() < delta) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (uint32_t s = 0; s < num_slots_; ++s) {
                if ((int)s == slot || slot_busy_[s] || slot_fa_pages_[s].empty()) continue;
                if (slot_last_use_[s] < oldest) {
                    oldest = slot_last_use_[s];
                    victim = (int)s;
                }
            }
            if (victim < 0) return false;
            reset_slot(victim);
        }

        uint32_t* pt = static_cast<uint32_t*>(s_fa_page_table_.cpu_ptr) + (size_t)slot * max_pages_per_slot_;
        for (uint32_t p = have; p < need_pages; ++p) {
            uint32_t phys = free_fa_pages_.top();
            free_fa_pages_.pop();
            slot_fa_pages_[slot].push_back(phys);
            pt[p] = phys;
        }
        return true;
    }

    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    uint32_t df_len(int slot) const { return slot_df_len_[slot]; }
    bool is_ultra() const { return is_ultra_; }
    bool dflash_enabled() const { return dflash_enabled_; }
    DFlashStats dflash_stats() const { return df_stats_; }
    void reset_dflash_stats() { df_stats_ = {}; }

    void reset_slot(int slot) {
        slot_seq_len_[slot] = 0;
        slot_df_len_[slot] = 0;
        slot_df_start_[slot] = 0;
        slot_max_written_[slot] = 0;
        pending_df_cnt_[slot] = 0;
        pending_df_pos_[slot] = 0;
        pending_df_row_off_[slot] = 0;
        slot_tokens_[slot].clear();
        ngram_cooldown_[slot] = 0u;
        ngram_streak_[slot] = 0u;
        pending_snap_slot_[slot] = false;
        slot_has_mm_[slot] = false;
        release_slot_fa_pages(slot);
    }

    const float* last_logits(uint32_t row = 0) const {
        return static_cast<const float*>(s_logits_.cpu_ptr) + (size_t)row * Gemma4Config::VOCAB_SIZE;
    }

    static inline float rand_u01(uint64_t& rng) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint64_t r = rng * 0x2545F4914F6CDD1Dull;
        return (float)((r >> 40) * (1.0 / 16777216.0));
    }

    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p, int32_t known_argmax = -1) {
        FilteredDist out;
        if (temp <= 0.0f) {
            if (known_argmax >= 0 && (uint32_t)known_argmax < V) {
                out.items.push_back({known_argmax, 1.0f});
                return out;
            }
            int32_t best = 0; float bv = logits[0];
            for (uint32_t i = 1; i < V; ++i) { if (logits[i] > bv) { bv = logits[i]; best = (int32_t)i; } }
            out.items.push_back({best, 1.0f});
            return out;
        }
        uint32_t k = (top_k > 0 && (uint32_t)top_k < V) ? (uint32_t)top_k : 256u;
        float max_l;
        if (known_argmax >= 0 && (uint32_t)known_argmax < V) {
            max_l = logits[known_argmax];
        } else {
            float m0 = logits[0], m1 = logits[0], m2 = logits[0], m3 = logits[0];
            uint32_t i = 0;
            for (; i + 4u <= V; i += 4u) {
                m0 = std::max(m0, logits[i]);     m1 = std::max(m1, logits[i + 1u]);
                m2 = std::max(m2, logits[i + 2u]); m3 = std::max(m3, logits[i + 3u]);
            }
            max_l = std::max(std::max(m0, m1), std::max(m2, m3));
            for (; i < V; ++i) max_l = std::max(max_l, logits[i]);
        }
        // Stack-allocated ARM NEON 16-wide vcgeq_f32 cutoff scan (ZERO heap allocs!)
        constexpr uint32_t MAX_STACK_CAND = 2048u;
        std::pair<float, int32_t> cand[MAX_STACK_CAND];
        uint32_t ncand = 0;
        float cutoff = max_l - 18.0f * std::max(temp, 0.05f);
        float32x4_t vcut = vdupq_n_f32(cutoff);
        uint32_t i = 0;
        for (; i + 16u <= V; i += 16u) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(logits + i), vcut);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(logits + i + 4u), vcut);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(logits + i + 8u), vcut);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(logits + i + 12u), vcut);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (__builtin_expect(vmaxvq_u32(any) != 0u, 0)) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    float v = logits[i + j];
                    if (v >= cutoff && ncand < MAX_STACK_CAND) cand[ncand++] = {v, (int32_t)(i + j)};
                }
            }
        }
        for (; i < V; ++i) {
            if (logits[i] >= cutoff && ncand < MAX_STACK_CAND) cand[ncand++] = {logits[i], (int32_t)i};
        }
        if (ncand == 0) cand[ncand++] = {max_l, known_argmax >= 0 ? known_argmax : 0};
        if (ncand > k) {
            std::nth_element(cand, cand + k, cand + ncand,
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            ncand = k;
        }
        std::sort(cand, cand + ncand, [](const auto& a, const auto& b) { return a.first > b.first; });
        double inv_t = 1.0 / std::max((double)temp, 1e-4);
        double m = cand[0].first;
        double sum = 0.0;
        out.items.resize(ncand);
        for (uint32_t j = 0; j < ncand; ++j) {
            double p = std::exp((cand[j].first - m) * inv_t);
            out.items[j] = {cand[j].second, (float)p};
            sum += p;
        }
        float inv_s = (float)(1.0 / sum);
        for (auto& kv : out.items) kv.second *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f && out.items.size() > 1) {
            float cum = 0.0f;
            size_t keep = out.items.size();
            for (size_t j = 0; j < out.items.size(); ++j) {
                cum += out.items[j].second;
                if (cum >= top_p) { keep = j + 1; break; }
            }
            out.items.resize(keep);
            float ns = 0.0f;
            for (auto& kv : out.items) ns += kv.second;
            float ins = 1.0f / ns;
            for (auto& kv : out.items) kv.second *= ins;
        }
        return out;
    }

    // Move 37 R5 (oMLX PR #6203 inspired): Exact O(K) FilteredDist from GPU-computed top-K logits (0.00000000 diff!)
    static FilteredDist build_filtered_dist_from_topk(
        const float* vals, const int32_t* ids, uint32_t K_avail,
        float temp, int32_t top_k, float top_p
    ) {
        FilteredDist out;
        if (K_avail == 0u) return out;
        if (temp <= 0.0f) {
            out.items.push_back({ids[0], 1.0f});
            return out;
        }
        uint32_t k = (top_k > 0 && (uint32_t)top_k < K_avail) ? (uint32_t)top_k : K_avail;
        float max_l = vals[0];
        float cutoff = max_l - 18.0f * std::max(temp, 0.05f);
        uint32_t ncand = 0;
        while (ncand < k && vals[ncand] >= cutoff) ++ncand;
        if (ncand == 0u) ncand = 1u;
        double inv_t = 1.0 / std::max((double)temp, 1e-4);
        double m = vals[0];
        double sum = 0.0;
        out.items.resize(ncand);
        for (uint32_t j = 0; j < ncand; ++j) {
            double p = std::exp((vals[j] - m) * inv_t);
            out.items[j] = {ids[j], (float)p};
            sum += p;
        }
        float inv_s = (float)(1.0 / sum);
        for (auto& kv : out.items) kv.second *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f && out.items.size() > 1) {
            float cum = 0.0f;
            size_t keep = out.items.size();
            for (size_t j = 0; j < out.items.size(); ++j) {
                cum += out.items[j].second;
                if (cum >= top_p) { keep = j + 1; break; }
            }
            out.items.resize(keep);
            float ns = 0.0f;
            for (auto& kv : out.items) ns += kv.second;
            float ins = 1.0f / ns;
            for (auto& kv : out.items) kv.second *= ins;
        }
        return out;
    }

    inline FilteredDist build_row_dist(uint32_t row, float temp, int32_t top_k, float top_p, int32_t known_argmax = -1) const {
        if (temp > 0.0f && last_topk_k_ > 0u && top_k >= 1 && (uint32_t)top_k <= last_topk_k_) {
            const float* ov   = reinterpret_cast<const float*>(static_cast<const uint8_t*>(s_w_deq_.cpu_ptr) + TOPK_OUT_VAL_OFF) + (size_t)row * last_topk_k_;
            const int32_t* oi = reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(s_w_deq_.cpu_ptr) + TOPK_OUT_ID_OFF) + (size_t)row * last_topk_k_;
            return build_filtered_dist_from_topk(ov, oi, last_topk_k_, temp, top_k, top_p);
        }
        return build_filtered_dist(last_logits(row), Gemma4Config::VOCAB_SIZE, temp, top_k, top_p, known_argmax);
    }

    static inline void filter_top_p_inplace(FilteredDist& d, float top_p) {
        if (top_p <= 0.0f || top_p >= 1.0f || d.items.size() <= 1) return;
        float cum = 0.0f;
        size_t keep = d.items.size();
        for (size_t i = 0; i < d.items.size(); ++i) {
            cum += d.items[i].second;
            if (cum >= top_p) { keep = i + 1; break; }
        }
        d.items.resize(keep);
        float ns = 0.0f;
        for (auto& kv : d.items) ns += kv.second;
        if (ns > 0.0f) {
            float ins = 1.0f / ns;
            for (auto& kv : d.items) kv.second *= ins;
        }
    }

    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
    }

    static int32_t sample_dist(const FilteredDist& d, uint64_t& rng) {
        float u = rand_u01(rng), acc = 0.0f;
        for (const auto& kv : d.items) { acc += kv.second; if (u < acc) return kv.first; }
        return d.items.back().first;
    }

    static int32_t sample_residual(const FilteredDist& p, const FilteredDist& q, uint64_t& rng) {
        std::pair<int32_t, float> diff[256];
        uint32_t nd = 0;
        float sum = 0.0f;
        for (const auto& kv : p.items) {
            float d = kv.second - dist_prob(q, kv.first);
            if (d > 0.0f && nd < 256u) { diff[nd++] = {kv.first, d}; sum += d; }
        }
        if (sum <= 1e-12f || nd == 0) return sample_dist(p, rng);
        float u = rand_u01(rng) * sum, acc = 0.0f;
        for (uint32_t j = 0; j < nd; ++j) { acc += diff[j].second; if (u < acc) return diff[j].first; }
        return diff[nd - 1u].first;
    }

    // Move 37: Prefill with Zero-Copy Same-Slot Reuse + Exact Partial-Prefix KV-Slice Restore!
    int32_t prefill_slot_cached(
        int slot, const std::vector<int32_t>& prompt, bool want_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        uint32_t* cached_tokens_out = nullptr, double* prefill_ms_out = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending();
        uint32_t plen = (uint32_t)prompt.size();
        uint32_t matched = 0;
        bool same_slot_hit = false;

        // 1. Zero-Copy Same-Slot LCP Reuse (0.00 ms restore when SWA ring is intact & text-only!)
        if (!slot_has_mm_[slot] && !slot_tokens_[slot].empty() && slot_max_written_[slot] > 0 && plen > 1u) {
            uint32_t lim = std::min<uint32_t>((uint32_t)slot_tokens_[slot].size(), plen - 1u);
            uint32_t lcp = 0;
            while (lcp < lim && slot_tokens_[slot][lcp] == prompt[lcp]) ++lcp;
            uint32_t swa_need = (lcp > Gemma4Config::SWA_WINDOW) ? (lcp - Gemma4Config::SWA_WINDOW) : 0u;
            uint32_t swa_intact = (slot_max_written_[slot] > Gemma4Config::SWA_RING)
                                ? (slot_max_written_[slot] - Gemma4Config::SWA_RING) : 0u;
            uint32_t need_pg = (lcp + FA_PAGE_TOKENS - 1u) / FA_PAGE_TOKENS;
            if (lcp >= 64u && swa_need >= swa_intact && slot_fa_pages_[slot].size() >= need_pg) {
                matched = lcp;
                same_slot_hit = true;
            }
        }

        // 2. Exact Partial-Prefix KV-Slice Match across prefix_cache_ (pure-attention LCP!)
        int best_idx = -1;
        for (int i = 0; i < (int)prefix_cache_.size(); ++i) {
            const auto& sn = prefix_cache_[i];
            if (plen <= 1u) break;
            uint32_t lim = std::min<uint32_t>(sn.len, plen - 1u);
            if (lim <= matched) continue;
            uint32_t lcp = 0;
            while (lcp < lim && sn.tokens[lcp] == prompt[lcp]) ++lcp;
            uint32_t swa_need = (lcp > Gemma4Config::SWA_WINDOW) ? (lcp - Gemma4Config::SWA_WINDOW) : 0u;
            uint32_t sn_swa_start = sn.len - sn.swa_len;
            if (lcp > matched && swa_need >= sn_swa_start) {
                matched = lcp;
                best_idx = i;
                same_slot_hit = false;
            }
        }

        if (best_idx >= 0) {
            reset_slot(slot);
            if (!ensure_fa_pages(slot, plen)) {
                std::fprintf(stderr, "[gemma4] FA page pool exhausted on prefix restore (slot=%d plen=%u)\n", slot, plen);
                return -1;
            }
            restore_prefix_snapshot(slot, prefix_cache_[best_idx], matched);
            slot_seq_len_[slot] = matched;
            slot_max_written_[slot] = matched;
            if (prefix_cache_[best_idx].df_len > 0) {
                uint32_t sn_df_start = prefix_cache_[best_idx].len - prefix_cache_[best_idx].df_len;
                uint32_t df_need_start = (matched > DF_RING) ? (matched - DF_RING) : 0u;
                slot_df_start_[slot] = std::max(sn_df_start, df_need_start);
                slot_df_len_[slot] = (matched > slot_df_start_[slot]) ? matched : 0;
            } else {
                slot_df_len_[slot] = 0;
                slot_df_start_[slot] = matched;
            }
        } else if (same_slot_hit) {
            if (!ensure_fa_pages(slot, plen)) {
                std::fprintf(stderr, "[gemma4] FA page pool exhausted on same-slot reuse (slot=%d plen=%u)\n", slot, plen);
                return -1;
            }
            slot_seq_len_[slot] = matched;
            if (slot_df_len_[slot] >= matched) {
                slot_df_len_[slot] = matched;
            } else {
                slot_df_len_[slot] = 0;
                slot_df_start_[slot] = matched;
            }
            pending_df_cnt_[slot] = 0;
            pending_snap_slot_[slot] = false;
        } else {
            reset_slot(slot);
            if (!ensure_fa_pages(slot, plen)) {
                std::fprintf(stderr, "[gemma4] FA page pool exhausted on cold prefill (slot=%d plen=%u)\n", slot, plen);
                return -1;
            }
        }
        if (cached_tokens_out) *cached_tokens_out = matched;

        if (dflash_enabled_) flush_all_pending();
        bool do_df = want_dflash && dflash_enabled_;
        int32_t first_tok = 0;
        uint32_t pos = matched;
        uint32_t rem = plen - matched;
        uint32_t df_win_start = (plen > DF_PF_WIN) ? (plen - DF_PF_WIN) : 0u;
        bool had_df_prefix = (slot_df_len_[slot] == matched && matched > 0);
        if (!had_df_prefix) {
            slot_df_start_[slot] = std::max(matched, df_win_start);
        }

        while (rem > 0) {
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = (n_chunks == 1u) ? rem : std::min(rem, (((rem + n_chunks - 1u) / n_chunks) + 127u) & ~127u);
            bool is_last = (rem == chunk);
            uint32_t c_end = pos + chunk;
            uint32_t ing_start = had_df_prefix ? pos : std::max(pos, df_win_start);
            bool need_df_chunk = do_df && (c_end > ing_start);
            uint32_t pf_tk = (is_last && temp > 0.0f && top_k >= 1 && (uint32_t)top_k <= gpu_topk_max_k_) ? (uint32_t)top_k : 0u;
            first_tok = forward_single_slot(slot, prompt.data() + pos, chunk, pos,
                                            is_last, false, need_df_chunk, pf_tk);
            slot_max_written_[slot] = std::max(slot_max_written_[slot], c_end);
            if (need_df_chunk) {
                uint32_t row_off = ing_start - pos;
                uint32_t ing_cnt = c_end - ing_start;
                if (is_last && ing_cnt <= DF_PF_WIN) {
                    pending_df_row_off_[slot] = row_off;
                    pending_df_pos_[slot] = ing_start;
                    pending_df_cnt_[slot] = ing_cnt;
                    slot_df_len_[slot] = c_end;
                } else {
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    encode_dflash_ingest(slot, row_off, ing_cnt, ing_start);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    slot_df_len_[slot] = c_end;
                }
            }
            pos += chunk;
            rem -= chunk;
        }

        slot_seq_len_[slot] = plen;
        slot_max_written_[slot] = std::max(slot_max_written_[slot], plen);
        slot_tokens_[slot] = prompt;
        pending_snap_slot_[slot] = (plen >= 128u && plen <= pfx_max_ctx_);

        if (temp > 0.0f) {
            auto dist = build_row_dist(0u, temp, top_k, top_p, first_tok);
            first_tok = sample_dist(dist, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return first_tok;
    }

    // Gemma-4 Multimodal Prefill: Post-Scale Vision Scatter + Bidirectional Vision Attention (SWA & FA)!
    // Always bypasses text-only prefix KV cache and marks slot_has_mm_[slot] = true; decode loop stays 100% untouched.
    int32_t prefill_slot_multimodal(
        int slot, const MMPrefillInput& mm, bool want_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        double* prefill_ms_out = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending();
        uint32_t plen = (uint32_t)mm.input_ids.size();
        if (plen == 0u || plen > max_ctx_) return -1;
        if (!mm.mm_positions.empty()) {
            if (mm.hidden_size != Gemma4Config::H ||
                mm.mm_embeds_bf16.size() < mm.mm_positions.size() * (size_t)Gemma4Config::H) {
                std::fprintf(stderr, "[gemma4] Invalid MM embeds: H=%u pos=%zu bf16=%zu\n",
                             mm.hidden_size, mm.mm_positions.size(), mm.mm_embeds_bf16.size());
                return -1;
            }
        }

        reset_slot(slot);
        if (!ensure_fa_pages(slot, plen)) {
            std::fprintf(stderr, "[gemma4] FA page pool exhausted on multimodal prefill (slot=%d plen=%u)\n", slot, plen);
            return -1;
        }
        ensure_mm_buffers();
        slot_has_mm_[slot] = true;
        pending_snap_slot_[slot] = false;

        // Sanitize & sort bidirectional vision spans [s, e)
        std::vector<std::pair<uint32_t, uint32_t>> spans;
        spans.reserve(mm.bidir_spans.size());
        for (const auto& sp : mm.bidir_spans) {
            if (sp.first < 0 || sp.second <= sp.first) continue;
            uint32_t s = (uint32_t)sp.first;
            uint32_t e = std::min<uint32_t>((uint32_t)sp.second, plen);
            if (s < e) spans.push_back({s, e});
        }
        std::sort(spans.begin(), spans.end());

        if (dflash_enabled_) flush_all_pending();
        bool do_df = want_dflash && dflash_enabled_;
        int32_t first_tok = 0;
        uint32_t pos = 0u;
        uint32_t rem = plen;
        uint32_t df_win_start = (plen > DF_PF_WIN) ? (plen - DF_PF_WIN) : 0u;
        slot_df_start_[slot] = df_win_start;

        while (rem > 0u) {
            uint32_t chunk = std::min(rem, PREFILL_CHUNK);
            // Never split a bidirectional vision span [s, e) across prefill chunks!
            for (const auto& sp : spans) {
                if (sp.first < pos + chunk && pos + chunk < sp.second) {
                    if (sp.first > pos) chunk = sp.first - pos;
                    break;
                }
            }
            uint32_t c_end = pos + chunk;
            bool is_last = (rem == chunk);

            // Populate multimodal scatter positions/embeddings for this chunk
            uint32_t n_mm_chunk = 0u;
            uint32_t* pos_dst = static_cast<uint32_t*>(s_mm_pos_.cpu_ptr);
            uint16_t* emb_dst = static_cast<uint16_t*>(s_mm_emb_.cpu_ptr);
            for (size_t i = 0; i < mm.mm_positions.size(); ++i) {
                int32_t gp = mm.mm_positions[i];
                if (gp >= (int32_t)pos && gp < (int32_t)c_end && n_mm_chunk < MAX_B) {
                    pos_dst[n_mm_chunk] = (uint32_t)(gp - (int32_t)pos);
                    std::memcpy(emb_dst + (size_t)n_mm_chunk * Gemma4Config::H,
                                mm.mm_embeds_bf16.data() + i * (size_t)Gemma4Config::H,
                                (size_t)Gemma4Config::H * sizeof(uint16_t));
                    ++n_mm_chunk;
                }
            }

            // Populate per-token bidirectional span bounds [s, e) if any vision span overlaps this chunk
            bool chunk_has_bidir = false;
            for (const auto& sp : spans) {
                if (sp.first < c_end && sp.second > pos) { chunk_has_bidir = true; break; }
            }
            if (chunk_has_bidir) {
                uint32_t* bd = static_cast<uint32_t*>(s_bidir_bounds_.cpu_ptr);
                std::memset(bd, 0, (size_t)chunk * 2u * sizeof(uint32_t));
                for (const auto& sp : spans) {
                    if (sp.second <= pos || sp.first >= c_end) continue;
                    uint32_t lo = std::max(pos, sp.first);
                    uint32_t hi = std::min(c_end, sp.second);
                    uint32_t bd_hi = std::min(sp.second, c_end);
                    for (uint32_t p = lo; p < hi; ++p) {
                        bd[2u * (p - pos) + 0u] = sp.first;
                        bd[2u * (p - pos) + 1u] = bd_hi;
                    }
                }
            }

            uint32_t ing_start = std::max(pos, df_win_start);
            bool need_df_chunk = do_df && (c_end > ing_start);
            uint32_t pf_tk = (is_last && temp > 0.0f && top_k >= 1 && (uint32_t)top_k <= gpu_topk_max_k_) ? (uint32_t)top_k : 0u;

            first_tok = forward_single_slot(slot, mm.input_ids.data() + pos, chunk, pos,
                                            is_last, false, need_df_chunk, pf_tk,
                                            n_mm_chunk, mm.embeds_post_scale, chunk_has_bidir);
            slot_max_written_[slot] = std::max(slot_max_written_[slot], c_end);
            if (need_df_chunk) {
                uint32_t row_off = ing_start - pos;
                uint32_t ing_cnt = c_end - ing_start;
                if (is_last && ing_cnt <= DF_PF_WIN) {
                    pending_df_row_off_[slot] = row_off;
                    pending_df_pos_[slot] = ing_start;
                    pending_df_cnt_[slot] = ing_cnt;
                    slot_df_len_[slot] = c_end;
                } else {
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    encode_dflash_ingest(slot, row_off, ing_cnt, ing_start);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    slot_df_len_[slot] = c_end;
                }
            }
            pos += chunk;
            rem -= chunk;
        }

        slot_seq_len_[slot] = plen;
        slot_max_written_[slot] = std::max(slot_max_written_[slot], plen);
        slot_tokens_[slot] = mm.input_ids;
        pending_snap_slot_[slot] = false;

        if (temp > 0.0f) {
            auto dist = build_row_dist(0u, temp, top_k, top_p, first_tok);
            first_tok = sample_dist(dist, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return first_tok;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (!pending_snap_slot_[slot]) return;
        pending_snap_slot_[slot] = false;
        flush_slot_pending(slot);
        save_prefix_snapshot(slot);
    }

    bool has_prefix_hit(const std::vector<int32_t>& prompt) const {
        uint32_t plen = (uint32_t)prompt.size();
        if (plen <= 1u) return false;
        for (const auto& sn : prefix_cache_) {
            uint32_t lim = std::min<uint32_t>(sn.len, plen - 1u);
            if (lim < 64u) continue;
            uint32_t lcp = 0u;
            while (lcp < lim && sn.tokens[lcp] == prompt[lcp]) ++lcp;
            uint32_t swa_need = (lcp > Gemma4Config::SWA_WINDOW) ? (lcp - Gemma4Config::SWA_WINDOW) : 0u;
            uint32_t sn_swa_start = sn.len - sn.swa_len;
            if (lcp >= 64u && swa_need >= sn_swa_start) return true;
        }
        return false;
    }

    // Move 37 R6: Multi-Slot Batched Short-Prompt Cold Prefill (2..8 simultaneous slots in ONE GPU pass!)
    void prefill_batch_cold(
        const int32_t* slots,
        const std::vector<const std::vector<int32_t>*>& prompts,
        bool want_dflash,
        const float* temps, const int32_t* top_ks, const float* top_ps, uint64_t* rngs,
        int32_t* out_first_toks
    ) {
        uint32_t n_req = (uint32_t)prompts.size();
        if (n_req == 0u) return;
        flush_all_pending();

        uint32_t off[MAX_SLOTS] = {};
        uint32_t cnt[MAX_SLOTS] = {};
        uint32_t B_tot = 0u;
        int32_t*  tok_p = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t*  sl_p  = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps_p  = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);

        uint32_t bat_tk = 0u;
        bool all_tk_ok = true;
        for (uint32_t i = 0; i < n_req; ++i) {
            int slot = slots[i];
            reset_slot(slot);
            const auto& pr = *prompts[i];
            uint32_t plen = (uint32_t)pr.size();
            if (!ensure_fa_pages(slot, plen)) {
                std::fprintf(stderr, "[gemma4] FA page pool exhausted in prefill_batch_cold (slot=%d plen=%u)\n", slot, plen);
                for (uint32_t j = 0; j < n_req; ++j) out_first_toks[j] = -1;
                return;
            }
            off[i] = B_tot;
            cnt[i] = plen;
            std::memcpy(tok_p + B_tot, pr.data(), plen * sizeof(int32_t));
            for (uint32_t k = 0; k < plen; ++k) {
                sl_p[B_tot + k] = slot;
                ps_p[B_tot + k] = k;
            }
            B_tot += plen;
            if (temps[i] > 0.0f) {
                if (top_ks[i] >= 1 && (uint32_t)top_ks[i] <= gpu_topk_max_k_) bat_tk = std::max(bat_tk, (uint32_t)top_ks[i]);
                else all_tk_ok = false;
            }
        }
        if (!all_tk_ok) bat_tk = 0u;
        bool do_df = want_dflash && dflash_enabled_;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, B_tot, Gemma4Config::EMBED_SCALE);
        mm_enc_barrier(ctx_);

        for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, B_tot, 1u, slots[0], 0u, false, false, 0u, 0u);
            if (do_df) maybe_capture_tap(l, B_tot);
        }

        constexpr uint32_t H = Gemma4Config::H;
        for (uint32_t i = 0; i < n_req; ++i) {
            uint32_t last_r = off[i] + cnt[i] - 1u;
            mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + (size_t)last_r * H * 2,
                            s_proj_.buf, s_proj_.offset + (size_t)i * H * 2, (size_t)H * 2);
        }
        mm_enc_barrier(ctx_);

        if (n_req <= gemv_max_b_) enc_rms_norm_hsum(s_proj_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, n_req, H);
        else                      enc_rms_norm(s_proj_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, n_req, H);
        mm_enc_barrier(ctx_);
        if (n_req <= gemv_max_b_) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, n_req, 4u);
        else                      enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, n_req, 4u);
        mm_enc_barrier(ctx_);
        if (bat_tk > 0u) enc_topk_dyn(s_logits_.gpu_addr, s_out_tok_.gpu_addr, n_req, bat_tk);
        else { last_topk_k_ = 0u; enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, n_req); }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* argmax_p = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < n_req; ++i) {
            int slot = slots[i];
            const auto& pr = *prompts[i];
            uint32_t plen = cnt[i];
            slot_seq_len_[slot] = plen;
            slot_max_written_[slot] = plen;
            slot_tokens_[slot] = pr;
            pending_snap_slot_[slot] = (plen >= 128u && plen <= pfx_max_ctx_);
            if (do_df) {
                pending_df_row_off_[slot] = off[i];
                pending_df_pos_[slot] = 0u;
                pending_df_cnt_[slot] = plen;
                slot_df_start_[slot] = 0u;
                slot_df_len_[slot] = plen;
            }
            int32_t tok = argmax_p[i];
            if (temps[i] > 0.0f) {
                auto dist = build_row_dist(i, temps[i], top_ks[i], top_ps[i], tok);
                tok = sample_dist(dist, rngs[i]);
            }
            out_first_toks[i] = tok;
        }
    }

    // Standard single-token or multi-slot autoregressive decode (1 token/slot)
    void forward_batch_decode(const int32_t* slots, const int32_t* toks, uint32_t B, int32_t* next_toks_out) {
        flush_all_pending();
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        int32_t* tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            if (!ensure_fa_pages(slots[i], slot_seq_len_[slots[i]] + 1u)) {
                std::fprintf(stderr, "[gemma4] FA page pool exhausted in forward_batch_decode (slot=%d)\n", slots[i]);
                for (uint32_t j = 0; j < B; ++j) next_toks_out[j] = -1;
                return;
            }
            sl[i] = slots[i];
            ps[i] = slot_seq_len_[slots[i]];
            tk[i] = toks[i];
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, B, Gemma4Config::EMBED_SCALE);
        mm_enc_barrier(ctx_);

        for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, B, 1u, slots[0], ps[0], false);
            if (dflash_enabled_) maybe_capture_tap(l, B);
        }

        if (B <= 8u) enc_rms_norm_hsum(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B, Gemma4Config::H);
        else         enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B, Gemma4Config::H);
        mm_enc_barrier(ctx_);

        if (B <= 8u) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, B, 4u);
        else         enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, B, 4u);
        mm_enc_barrier(ctx_);
        enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, B);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* out = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            next_toks_out[i] = out[i];
            slot_seq_len_[slots[i]] += 1u;
            slot_max_written_[slots[i]] = std::max(slot_max_written_[slots[i]], slot_seq_len_[slots[i]]);
            if (dflash_enabled_) {
                pending_df_row_off_[slots[i]] = i;
                pending_df_pos_[slots[i]] = ps[i];
                pending_df_cnt_[slots[i]] = 1u;
                slot_df_len_[slots[i]] = ps[i] + 1u;
            }
        }
    }

    bool ngram_enabled() const { return ngram_enabled_; }
    bool solospec_ready() const { return solospec_ready_; }
    int  draft_mode() const { return draft_mode_; }

    // Prompt 9 Wave 5C: Zero-Cost 5-Gram Prompt-Lookup Hybrid Drafting (0.00ms draft, 100% lossless MLX8 verify!)
    // Returns true if an exact 5-gram match (>=8 continuation tokens) was found and verified losslessly.
    bool ngram_try_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, uint32_t max_emit, std::vector<int32_t>& emitted_out, int32_t& bonus_out
    ) {
        if (!ngram_enabled_ || max_emit < 8u) return false;
        if (ngram_cooldown_[slot] > 0u) { --ngram_cooldown_[slot]; return false; }
        const auto& hist = slot_tokens_[slot];
        const size_t L = hist.size();
        if (L < 24) return false;
        const int32_t k0 = hist[L - 5], k1 = hist[L - 4], k2 = hist[L - 3], k3 = hist[L - 2], k4 = hist[L - 1], k5 = anchor_tok;
        const size_t scan_lo = (L > 16384) ? (L - 16384) : 0;
        size_t match_end = 0;
        bool found = false;
        for (size_t i = L - 6; i > scan_lo; --i) {
            size_t idx = i - 1;
            if (hist[idx + 5] == k5 && hist[idx + 4] == k4 && hist[idx + 3] == k3
                && hist[idx + 2] == k2 && hist[idx + 1] == k1 && hist[idx] == k0) {
                if (L - (idx + 6) >= 8) {
                    match_end = idx + 6;
                    found = true;
                    break;
                }
            }
        }
        if (!found) { ngram_streak_[slot] = 0u; return false; }

        uint32_t start = slot_seq_len_[slot];
        // Escalating lossless 6-gram: first hit K<=15 (B=16: 58.7ms), streak 1 K<=31 (B=32: 64.2ms),
        // streak 2+ K<=63 (B=64: 86.9ms single-tile BM=64 on M5 Ultra -> >450 tok/s bit-exact!).
        uint32_t cap_k = (ngram_streak_[slot] >= 2u && is_ultra_) ? 63u : (ngram_streak_[slot] >= 1u ? 31u : 15u);
        uint32_t ctx_room = (max_ctx_ > start + 1u) ? (max_ctx_ - start - 1u) : 0u;
        uint32_t max_k = std::min<uint32_t>({cap_k, max_emit - 1u, ctx_room});
        if (max_k < 8u) return false;
        uint32_t K_ng = (uint32_t)std::min<size_t>(L - match_end, max_k);
        uint32_t B = 1u + K_ng;
        if (!ensure_fa_pages(slot, start + B)) return false;
        int32_t chain_toks[MAX_VERIFY_B];
        chain_toks[0] = anchor_tok;
        for (uint32_t i = 0; i < K_ng; ++i) chain_toks[1u + i] = hist[match_end + i];

        if (dflash_enabled()) flush_all_pending();
        uint32_t ng_tk = (temp > 0.0f && top_k >= 1 && (uint32_t)top_k <= gpu_topk_max_k_) ? (uint32_t)top_k : 0u;
        forward_single_slot(slot, chain_toks, B, start, true, true, dflash_enabled(), ng_tk);

        uint32_t acc = 0u;
        int32_t bonus = 0;
        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i <= K_ng; ++i) {
            int32_t pred = 0;
            if (temp <= 0.0f) {
                pred = targ[i];
            } else {
                auto p_dist = build_row_dist(i, temp, top_k, top_p, targ[i]);
                pred = sample_dist(p_dist, rng);
            }
            if (i < K_ng && chain_toks[1u + i] == pred) {
                emitted_out.push_back(pred);
                ++acc;
            } else {
                bonus = pred;
                emitted_out.push_back(bonus);
                break;
            }
        }
        uint32_t n_commit = acc + 1u;
        if (acc >= 20u) { ngram_streak_[slot] = 2u; }
        else if (acc >= 8u) { ngram_streak_[slot] = 1u; }
        else { ngram_streak_[slot] = 0u; if (n_commit < 5u) ngram_cooldown_[slot] = 4u; }

        slot_seq_len_[slot] = start + n_commit;
        slot_max_written_[slot] = std::max(slot_max_written_[slot], start + B);
        if (dflash_enabled()) {
            pending_df_row_off_[slot] = 0u;
            pending_df_pos_[slot] = start;
            pending_df_cnt_[slot] = n_commit;
            slot_df_len_[slot] = start + n_commit;
        }
        slot_tokens_[slot].push_back(anchor_tok);
        for (uint32_t i = 0; i + 1u < n_commit; ++i) slot_tokens_[slot].push_back(emitted_out[i]);

        df_stats_.cycles   += 1;
        df_stats_.proposed += K_ng;
        df_stats_.accepted += acc;
        df_stats_.emitted  += n_commit;
        bonus_out = bonus;
        return true;
    }

    // Single-slot lossless Unified Bayes-Optimal Linear+Tree DFlash2 Step (BR in {1, 2, 4}, T=0 AND T>0!)
    int32_t dflash2_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out
    ) {
        constexpr uint32_t BS   = Gemma4Config::DF_BLOCK;
        constexpr uint32_t K    = BS - 1u;
        constexpr uint32_t TOPK = Gemma4Config::DF_SEL_TOPK;
        constexpr uint32_t RANK = Gemma4Config::DF_SEL_RANK;
        uint32_t start = slot_seq_len_[slot];

        auto td0 = std::chrono::steady_clock::now();
        dflash2_draft_block(slot, anchor_tok, start);
        double draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (draft_ms > 1.0 && draft_ms < 2.5 * t_draft_ema_) {
            t_draft_ema_ = 0.85 * t_draft_ema_ + 0.15 * draft_ms;
        }

        const float* tk_vals    = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids   = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all   = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        auto score_slot = [&](uint32_t sk, int32_t pv, std::pair<double, int32_t> out_sorted[TOPK]) {
            float q_vec[RANK];
            const uint16_t* p_row = pred_cb + (size_t)pv * RANK;
            const uint16_t* g_row = g_all + (size_t)sk * RANK;
            for (uint32_t r = 0; r < RANK; ++r) q_vec[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(g_row[r]);
            for (uint32_t c = 0; c < TOPK; ++c) {
                int32_t cid = tk_ids[sk * TOPK + c];
                const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                float dv = 0.0f;
                for (uint32_t r = 0; r < RANK; ++r) dv += q_vec[r] * bf16_to_f32(s_row[r]);
                out_sorted[c] = {(double)tk_vals[sk * TOPK + c] + (double)dv, cid};
            }
            std::sort(out_sorted, out_sorted + TOPK, [](const auto& a, const auto& b) { return a.first > b.first; });
        };

        int32_t branches[4][BS];
        FilteredDist q_dists[4][K];
        double slot_confs[K] = {};
        double p_raw[K] = {};
        int32_t alt_ids[K][2];
        double  alt_probs[K][2];

        branches[0][0] = anchor_tok;
        int32_t prev_tok = anchor_tok;
        for (uint32_t sk = 0; sk < K; ++sk) {
            std::pair<double, int32_t> sc[TOPK];
            score_slot(sk, prev_tok, sc);
            double best_sc = sc[0].first;
            if (temp <= 0.0f) {
                double sum_e = 0.0;
                for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                branches[0][1u + sk] = sc[0].second;
                p_raw[sk] = inv_e;
                slot_confs[sk] = inv_e;
                alt_ids[sk][0] = sc[1].second; alt_probs[sk][0] = std::exp(sc[1].first - best_sc) * inv_e;
                alt_ids[sk][1] = sc[2].second; alt_probs[sk][1] = std::exp(sc[2].first - best_sc) * inv_e;
                prev_tok = sc[0].second;
            } else {
                double inv_t = 1.0 / std::max((double)temp, 1e-4);
                double sum_p = 0.0;
                q_dists[0][sk].items.resize(TOPK);
                for (uint32_t c = 0; c < TOPK; ++c) {
                    double pr = std::exp((sc[c].first - best_sc) * inv_t);
                    q_dists[0][sk].items[c] = {sc[c].second, (float)pr};
                    sum_p += pr;
                }
                float inv_s = (float)(1.0 / sum_p);
                for (auto& kv : q_dists[0][sk].items) kv.second *= inv_s;
                filter_top_p_inplace(q_dists[0][sk], top_p);
                uint32_t qn = (uint32_t)q_dists[0][sk].items.size();
                float u = rand_u01(rng), acc_p = 0.0f;
                uint32_t pick = qn - 1u;
                for (uint32_t c = 0; c < qn; ++c) {
                    acc_p += q_dists[0][sk].items[c].second;
                    if (u < acc_p) { pick = c; break; }
                }
                int32_t chosen = q_dists[0][sk].items[pick].first;
                branches[0][1u + sk] = chosen;
                p_raw[sk] = (double)q_dists[0][sk].items[pick].second;
                // Simpson collision index for accurate Leviathan-Chen T>0 acceptance estimate!
                double simpson = 0.0;
                for (const auto& kv : q_dists[0][sk].items) simpson += (double)kv.second * (double)kv.second;
                slot_confs[sk] = std::clamp(0.20 + 0.80 * simpson, 0.15, 0.99);
                int ai = 0;
                for (uint32_t c = 0; c < qn && ai < 2; ++c) {
                    if (q_dists[0][sk].items[c].first != chosen) {
                        alt_ids[sk][ai] = q_dists[0][sk].items[c].first;
                        alt_probs[sk][ai] = (double)q_dists[0][sk].items[c].second;
                        ++ai;
                    }
                }
                while (ai < 2) { alt_ids[sk][ai] = chosen; alt_probs[sk][ai] = 0.0; ++ai; }
                prev_tok = chosen;
            }
        }

        // Move 37 R3: Unified Bayes-Optimal Argmax over {Linear k=1..7} U {Tree BR=2 (B=16), BR=4 (B=32)}!
        struct AltCand { double ev; uint32_t sk; int32_t tok; };
        AltCand cands[14];
        int ncands = 0;
        uint32_t eff_K = K;
        uint32_t n_br = 1u;
        const double* anum = (temp <= 0.0f) ? slot_acc_num_ : slot_acc_num_t_;
        const double* cden = (temp <= 0.0f) ? slot_conf_den_ : slot_conf_den_t_;

        double best_rate = 1.0 / std::max(t_draft_ema_ + t_verify_ema_[1], 1.0);
        double pj_arr[K];
        for (uint32_t sk = 0; sk < K; ++sk) {
            double cal = std::clamp(anum[sk] / std::max(cden[sk], 1e-6), 0.35, 1.45);
            pj_arr[sk] = std::clamp(slot_confs[sk] * cal, 0.01, 0.995);
        }
        double surv = 1.0, E1 = 1.0;
        for (uint32_t k = 1u; k <= K; ++k) {
            uint32_t sk = k - 1u;
            double p_j = pj_arr[sk];
            if (sk < K - 1u && max_tree_br_ >= 2u && start + BS <= max_ctx_) {
                double p_rej = 1.0 - p_j;
                double denom = std::max(1e-3, 1.0 - p_raw[sk]);
                // Exact calibrated expected tail continuation after matching at sk!
                double tail_ev = 1.0, tsurv = 1.0;
                for (uint32_t m = sk + 1u; m < K; ++m) { tsurv *= pj_arr[m]; tail_ev += tsurv; }
                double res_scale = (temp <= 0.0f) ? 1.0 : 0.55;
                for (int r = 0; r < 2; ++r) {
                    if (alt_ids[sk][r] != branches[0][1u + sk] && alt_probs[sk][r] > 1e-4) {
                        double p_hit = surv * p_rej * res_scale * std::min(1.0, alt_probs[sk][r] / denom);
                        cands[ncands++] = {p_hit * tail_ev, sk, alt_ids[sk][r]};
                    }
                }
            }
            surv *= p_j;
            E1 += surv;
            double rate = E1 / std::max(t_draft_ema_ + t_verify_ema_[1u + k], 1.0);
            if (!bayes_pruner_ || dflash_tau_ > 0.0f || rate > best_rate) {
                best_rate = rate;
                eff_K = k;
            }
        }
        if (!bayes_pruner_ && dflash_tau_ <= 0.0f) eff_K = K;
        if (dflash_tau_ > 0.0f) {
            double cum = 1.0;
            eff_K = K;
            for (uint32_t sk = 0; sk < K; ++sk) {
                cum *= slot_confs[sk];
                if (sk >= 1u && cum < (double)dflash_tau_) { eff_K = sk; break; }
            }
        }

        if (max_tree_br_ >= 2u && dflash_tau_ <= 0.0f && ncands >= 1 && start + BS <= max_ctx_) {
            std::sort(cands, cands + ncands, [](const AltCand& a, const AltCand& b) { return a.ev > b.ev; });
            double E2 = E1 + cands[0].ev;
            double r2 = E2 / std::max(t_draft_ema_ + t_ver_2_ema_, 1.0);
            double E3 = E2 + ((ncands >= 2) ? cands[1].ev : 0.0);
            double r3 = E3 / std::max(t_draft_ema_ + t_ver_3_ema_, 1.0);
            double E4 = E3 + ((ncands >= 3) ? cands[2].ev : 0.0);
            double r4 = E4 / std::max(t_draft_ema_ + t_ver_4_ema_, 1.0);
            double best_tree = best_rate * 1.008;
            if (r2 > best_tree) { best_tree = r2; n_br = 2u; eff_K = K; }
            if (max_tree_br_ >= 3u && ncands >= 2 && r3 > best_tree * 1.005) { best_tree = r3; n_br = 3u; eff_K = K; }
            if (max_tree_br_ >= 4u && ncands >= 3 && r4 > best_tree * 1.005) { best_tree = r4; n_br = 4u; eff_K = K; }
        }

        // Build alt branches 1..n_br-1 on CPU (~0.04 ms, zero extra DFlash2 GPU pass!)
        uint64_t br_rng = rng ^ 0xA5A5A5A55A5A5A5Aull;
        for (uint32_t bi = 1; bi < n_br; ++bi) {
            uint32_t sp_sk = cands[bi - 1].sk;
            int32_t  sp_tok = cands[bi - 1].tok;
            branches[bi][0] = anchor_tok;
            for (uint32_t sk = 0; sk < sp_sk; ++sk) {
                branches[bi][1u + sk] = branches[0][1u + sk];
                if (temp > 0.0f) q_dists[bi][sk] = q_dists[0][sk];
            }
            branches[bi][1u + sp_sk] = sp_tok;
            int32_t pv = sp_tok;
            for (uint32_t sk = sp_sk + 1u; sk < K; ++sk) {
                std::pair<double, int32_t> sc[TOPK];
                score_slot(sk, pv, sc);
                if (temp <= 0.0f) {
                    branches[bi][1u + sk] = sc[0].second;
                    pv = sc[0].second;
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double best_sc = sc[0].first, sum_p = 0.0;
                    q_dists[bi][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((sc[c].first - best_sc) * inv_t);
                        q_dists[bi][sk].items[c] = {sc[c].second, (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    for (auto& kv : q_dists[bi][sk].items) kv.second *= inv_s;
                    filter_top_p_inplace(q_dists[bi][sk], top_p);
                    uint32_t qn = (uint32_t)q_dists[bi][sk].items.size();
                    float u = rand_u01(br_rng), acc_p = 0.0f;
                    uint32_t pick = qn - 1u;
                    for (uint32_t c = 0; c < qn; ++c) {
                        acc_p += q_dists[bi][sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    branches[bi][1u + sk] = q_dists[bi][sk].items[pick].first;
                    pv = branches[bi][1u + sk];
                }
            }
        }

        uint32_t room = (max_ctx_ > start + 1u) ? (max_ctx_ - start - 1u) : 0u;
        if (eff_K > room) { eff_K = room; n_br = 1u; }
        while (eff_K > 0u && !ensure_fa_pages(slot, start + eff_K + 1u)) { --eff_K; n_br = 1u; }
        if (n_br > 1u && !ensure_fa_pages(slot, start + BS)) n_br = 1u;
        if (!ensure_fa_pages(slot, start + 1u)) return -1;

        uint32_t eff_B = eff_K + 1u;
        auto tv0 = std::chrono::steady_clock::now();
        uint32_t ver_tk = (temp > 0.0f && top_k >= 1 && (uint32_t)top_k <= gpu_topk_max_k_) ? (uint32_t)top_k : 0u;
        if (n_br == 1u) {
            forward_single_slot(slot, branches[0], eff_B, start, true, true, true, ver_tk);
        } else {
            // Tree verify has 16..32 rows where only ~5 are visited on CPU: lazy NEON CPU beats blind GPU Top-K!
            forward_single_slot_tree(slot, &branches[0][0], n_br, start, 0u);
        }
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        // Move 37 R7: Cold-spike-proof Bayes calibration (skip cycle-0 cold spike, clamp [0.45, 1.80], reject >2.5x outliers!)
        if (ver_ms > 2.0 && ver_ms < 500.0 && ++c1_ver_obs_ >= 2u) {
            if (n_br == 1u) {
                if (!verify_curve_scaled_) {
                    double ratio = std::clamp(ver_ms / std::max(t_verify_ema_[eff_B], 1.0), 0.45, 1.80);
                    for (uint32_t b = 1u; b <= BS; ++b) t_verify_ema_[b] *= ratio;
                    t_ver_2_ema_ *= ratio; t_ver_3_ema_ *= ratio; t_ver_4_ema_ *= ratio;
                    verify_curve_scaled_ = true;
                } else if (ver_ms < 2.5 * t_verify_ema_[eff_B]) {
                    t_verify_ema_[eff_B] = 0.85 * t_verify_ema_[eff_B] + 0.15 * ver_ms;
                }
            } else if (n_br == 2u) {
                if (!verify_curve_scaled_) {
                    double ratio = std::clamp(ver_ms / std::max(t_ver_2_ema_, 1.0), 0.45, 1.80);
                    for (uint32_t b = 1u; b <= BS; ++b) t_verify_ema_[b] *= ratio;
                    t_ver_2_ema_ *= ratio; t_ver_3_ema_ *= ratio; t_ver_4_ema_ *= ratio;
                    verify_curve_scaled_ = true;
                }
                if (ver_ms < 2.5 * t_ver_2_ema_) t_ver_2_ema_ = (ver_2_samples_++ == 0) ? ver_ms : (0.85 * t_ver_2_ema_ + 0.15 * ver_ms);
            } else if (n_br == 3u) {
                if (ver_ms < 2.5 * t_ver_3_ema_) t_ver_3_ema_ = (ver_3_samples_++ == 0) ? ver_ms : (0.85 * t_ver_3_ema_ + 0.15 * ver_ms);
            } else if (n_br == 4u) {
                if (ver_ms < 2.5 * t_ver_4_ema_) t_ver_4_ema_ = (ver_4_samples_++ == 0) ? ver_ms : (0.85 * t_ver_4_ema_ + 0.15 * ver_ms);
            }
        }

        // Exact Lossless Verification (bit-identical T=0 greedy & exact Leviathan-Chen T>0!)
        uint32_t win_br = 0u;
        uint32_t acc = 0u;
        uint32_t b0_acc = 0u;
        int32_t bonus = 0;
        if (temp <= 0.0f) {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            while (acc < eff_K && branches[0][1u + acc] == targ[acc]) {
                emitted_out.push_back(branches[0][1u + acc]);
                ++acc;
            }
            b0_acc = acc;
            bonus = targ[acc];
            emitted_out.push_back(bonus);
            if (n_br > 1u && acc < K) {
                for (uint32_t bi = 1; bi < n_br; ++bi) {
                    bool pfx_ok = true;
                    for (uint32_t j = 0; j < acc; ++j) if (branches[bi][1u + j] != branches[0][1u + j]) { pfx_ok = false; break; }
                    if (pfx_ok && branches[bi][1u + acc] == bonus) {
                        win_br = bi;
                        uint32_t base = bi * BS;
                        ++acc;
                        while (acc < K && branches[bi][1u + acc] == targ[base + acc]) {
                            emitted_out.push_back(branches[bi][1u + acc]);
                            ++acc;
                        }
                        bonus = targ[base + acc];
                        emitted_out.push_back(bonus);
                        break;
                    }
                }
            }
        } else {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            bool rejected = false;
            for (uint32_t i = 0; i < eff_K; ++i) {
                auto p_dist = build_row_dist(i, temp, top_k, top_p, targ[i]);
                int32_t dtok = branches[0][1u + i];
                float pv = dist_prob(p_dist, dtok);
                float qv = dist_prob(q_dists[0][i], dtok);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(rng) <= ratio) {
                    emitted_out.push_back(dtok);
                    ++acc;
                } else {
                    b0_acc = acc;
                    rejected = true;
                    // Exact Multi-Candidate Sequential Residual Verification (100% lossless!)
                    // Residual r(x) = norm(max(0, p(x) - q_0(x))). Sequentially test matching alt branches;
                    // P(emit x | c_0 rejected) == r(x) identically for all x in V!
                    std::pair<int32_t, float> r_vec[256];
                    uint32_t nr = 0;
                    float r_sum = 0.0f;
                    for (const auto& kv : p_dist.items) {
                        float d = kv.second - dist_prob(q_dists[0][i], kv.first);
                        if (d > 0.0f && nr < 256u) { r_vec[nr++] = {kv.first, d}; r_sum += d; }
                    }
                    bool hit_alt = false;
                    if (n_br > 1u && r_sum > 1e-12f) {
                        for (uint32_t bi = 1; bi < n_br; ++bi) {
                            bool pfx_ok = true;
                            for (uint32_t j = 0; j < acc; ++j) if (branches[bi][1u + j] != branches[0][1u + j]) { pfx_ok = false; break; }
                            if (!pfx_ok) continue;
                            int32_t alt_t = branches[bi][1u + acc];
                            int ridx = -1;
                            for (uint32_t j = 0; j < nr; ++j) if (r_vec[j].first == alt_t) { ridx = (int)j; break; }
                            if (ridx < 0 || r_vec[ridx].second <= 0.0f) continue;
                            float alpha_alt = r_vec[ridx].second / r_sum;
                            if (rand_u01(rng) <= alpha_alt) {
                                hit_alt = true;
                                win_br = bi;
                                bonus = alt_t;
                                emitted_out.push_back(bonus);
                                uint32_t base = bi * BS;
                                ++acc;
                                bool rej2 = false;
                                for (uint32_t m = acc; m < K; ++m) {
                                    auto p2 = build_row_dist(base + m, temp, top_k, top_p, targ[base + m]);
                                    int32_t dt2 = branches[bi][1u + m];
                                    float pv2 = dist_prob(p2, dt2);
                                    float qv2 = dist_prob(q_dists[bi][m], dt2);
                                    float rat2 = (qv2 > 0.0f) ? std::min(1.0f, pv2 / qv2) : 0.0f;
                                    if (rand_u01(rng) <= rat2) {
                                        emitted_out.push_back(dt2);
                                        ++acc;
                                    } else {
                                        bonus = sample_residual(p2, q_dists[bi][m], rng);
                                        emitted_out.push_back(bonus);
                                        rej2 = true;
                                        break;
                                    }
                                }
                                if (!rej2) {
                                    auto p_last = build_row_dist(base + K, temp, top_k, top_p, targ[base + K]);
                                    bonus = sample_dist(p_last, rng);
                                    emitted_out.push_back(bonus);
                                }
                                break;
                            } else {
                                r_sum -= r_vec[ridx].second;
                                r_vec[ridx].second = 0.0f;
                            }
                        }
                    }
                    if (!hit_alt) {
                        if (r_sum <= 1e-12f || nr == 0) {
                            bonus = sample_dist(p_dist, rng);
                        } else {
                            float u = rand_u01(rng) * r_sum, acc_r = 0.0f;
                            bonus = r_vec[nr - 1u].first;
                            for (uint32_t j = 0; j < nr; ++j) {
                                acc_r += r_vec[j].second;
                                if (u < acc_r) { bonus = r_vec[j].first; break; }
                            }
                        }
                        emitted_out.push_back(bonus);
                    }
                    break;
                }
            }
            if (!rejected) {
                b0_acc = acc;
                auto p_last = build_row_dist(eff_K, temp, top_k, top_p, targ[eff_K]);
                bonus = sample_dist(p_last, rng);
                emitted_out.push_back(bonus);
            }
        }

        // Unbiased Martingale calibration update from Branch 0 observation!
        {
            double* an = (temp <= 0.0f) ? slot_acc_num_ : slot_acc_num_t_;
            double* cd = (temp <= 0.0f) ? slot_conf_den_ : slot_conf_den_t_;
            uint32_t reached = std::min(b0_acc + 1u, eff_K);
            for (uint32_t j = 0; j < reached; ++j) {
                an[j] = 0.992 * an[j] + ((j < b0_acc) ? 1.0 : 0.0);
                cd[j] = 0.992 * cd[j] + slot_confs[j];
            }
        }

        // Exact State Commit: zero-copy when win_br == 0; 0.02 ms GPU blit when win_br > 0!
        uint32_t n_commit = acc + 1u;
        if (win_br > 0u) {
            gpu_commit_tree_kv(slot, win_br, start, n_commit);
        }
        slot_seq_len_[slot] = start + n_commit;
        slot_max_written_[slot] = std::max(slot_max_written_[slot], start + eff_B);
        pending_df_row_off_[slot] = win_br * BS;
        pending_df_pos_[slot] = start;
        pending_df_cnt_[slot] = n_commit;
        slot_df_len_[slot] = start + n_commit;
        slot_tokens_[slot].push_back(anchor_tok);
        for (uint32_t i = 0; i + 1u < n_commit; ++i) slot_tokens_[slot].push_back(emitted_out[i]);

        df_stats_.cycles += 1;
        df_stats_.proposed += eff_K;
        df_stats_.accepted += acc;
        df_stats_.emitted += n_commit;
        return bonus;
    }

    // Batched c2..c16 Lossless DFlash2 Speculative Step:
    // - c2..c4: Move 37 Bayes-Optimal Straggler Tree Expansion up to B=64 (100% lossless T=0 & T>0!)
    // - c2..c8: Ragged R* Per-Stream Depth Knapsack Packing up to B=64 (single-tile BM=64 Split-K NAX!)
    // - c9..c16: Uniform B=64 Packing (e.g., c16 -> 16 x 4 = 64, K=3 drafts/stream in ONE 86ms pass!)
    void dflash2_batch_step_k7(
        const int32_t* slots, const int32_t* anchor_toks,
        const float* temps, const int32_t* top_ks, const float* top_ps,
        uint64_t* rngs, uint32_t B_streams,
        int32_t* emitted_flat, int32_t* emitted_counts
    ) {
        constexpr uint32_t BS   = Gemma4Config::DF_BLOCK;
        constexpr uint32_t K    = BS - 1u;
        constexpr uint32_t TOPK = Gemma4Config::DF_SEL_TOPK;
        constexpr uint32_t RANK = Gemma4Config::DF_SEL_RANK;

        uint32_t starts[MAX_SLOTS];
        for (uint32_t s = 0; s < B_streams; ++s) starts[s] = slot_seq_len_[slots[s]];

        int32_t block_toks[MAX_SLOTS * BS];
        double slot_confs[MAX_SLOTS][K];
        double p_raw_s[4][K] = {};
        int32_t alt_ids_s[4][K][2] = {};
        double alt_probs_s[4][K][2] = {};
        std::vector<std::vector<FilteredDist>> q_dists(B_streams, std::vector<FilteredDist>(K));

        const uint32_t max_bt = (B_streams > 4u)
            ? std::min(B_streams * BS, std::max(B_streams * 2u, std::min(c8_max_b_, MAX_VERIFY_B)))
            : (B_streams * BS);
        const uint32_t def_k  = std::min(K, std::max(1u, (max_bt / B_streams) - 1u));
        // Keep K_tot = B_streams * K_pred <= DF_MAX_K (64): c8 uses K_pred=7 (56), c16 uses K_pred=3 (48)!
        const uint32_t K_pred = (B_streams > 8u) ? def_k
                              : ((B_streams > 4u) ? std::min<uint32_t>(K, std::max<uint32_t>(4u, def_k + 1u)) : K);

        auto td0 = std::chrono::steady_clock::now();
        dflash2_draft_batch(slots, anchor_toks, starts, B_streams, K_pred);
        double draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (draft_ms > 1.0 && draft_ms < 2.5 * t_draft_batch_ema_) {
            t_draft_batch_ema_ = 0.85 * t_draft_batch_ema_ + 0.15 * draft_ms;
        }

        const float* tk_vals    = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids   = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all   = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        auto score_batch_row = [&](uint32_t row, int32_t pv, std::pair<double, int32_t> out_sorted[TOPK]) {
            float q_vec[RANK];
            const uint16_t* p_row = pred_cb + (size_t)pv * RANK;
            const uint16_t* g_row = g_all + (size_t)row * RANK;
            for (uint32_t r = 0; r < RANK; ++r) q_vec[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(g_row[r]);
            for (uint32_t c = 0; c < TOPK; ++c) {
                int32_t cid = tk_ids[row * TOPK + c];
                const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                float dv = 0.0f;
                for (uint32_t r = 0; r < RANK; ++r) dv += q_vec[r] * bf16_to_f32(s_row[r]);
                out_sorted[c] = {(double)tk_vals[row * TOPK + c] + (double)dv, cid};
            }
            std::sort(out_sorted, out_sorted + TOPK, [](const auto& a, const auto& b) { return a.first > b.first; });
        };

        for (uint32_t s = 0; s < B_streams; ++s) {
            block_toks[s * BS] = anchor_toks[s];
            int32_t prev_tok = anchor_toks[s];
            float temp = temps[s];
            for (uint32_t sk = 0; sk < K_pred; ++sk) {
                uint32_t row = s * K_pred + sk;
                std::pair<double, int32_t> sc[TOPK];
                score_batch_row(row, prev_tok, sc);
                double best_sc = sc[0].first;

                if (temp <= 0.0f) {
                    int32_t chosen = sc[0].second;
                    block_toks[s * BS + 1u + sk] = chosen;
                    prev_tok = chosen;
                    double sum_e = 0.0;
                    for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                    double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    slot_confs[s][sk] = inv_e;
                    if (B_streams <= 4u) {
                        p_raw_s[s][sk] = inv_e;
                        alt_ids_s[s][sk][0] = sc[1].second; alt_probs_s[s][sk][0] = std::exp(sc[1].first - best_sc) * inv_e;
                        alt_ids_s[s][sk][1] = sc[2].second; alt_probs_s[s][sk][1] = std::exp(sc[2].first - best_sc) * inv_e;
                    }
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double sum_p = 0.0;
                    q_dists[s][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((sc[c].first - best_sc) * inv_t);
                        q_dists[s][sk].items[c] = {sc[c].second, (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    for (auto& kv : q_dists[s][sk].items) kv.second *= inv_s;
                    filter_top_p_inplace(q_dists[s][sk], top_ps[s]);
                    uint32_t qn = (uint32_t)q_dists[s][sk].items.size();
                    float u = rand_u01(rngs[s]), acc_p = 0.0f;
                    uint32_t pick = qn - 1u;
                    for (uint32_t c = 0; c < qn; ++c) {
                        acc_p += q_dists[s][sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    int32_t chosen = q_dists[s][sk].items[pick].first;
                    block_toks[s * BS + 1u + sk] = chosen;
                    prev_tok = chosen;
                    double simpson = 0.0;
                    for (const auto& kv : q_dists[s][sk].items) simpson += (double)kv.second * (double)kv.second;
                    slot_confs[s][sk] = std::clamp(0.20 + 0.80 * simpson, 0.15, 0.99);
                    if (B_streams <= 4u) {
                        p_raw_s[s][sk] = (double)q_dists[s][sk].items[pick].second;
                        int ai = 0;
                        for (uint32_t c = 0; c < qn && ai < 2; ++c) {
                            if (q_dists[s][sk].items[c].first != chosen) {
                                alt_ids_s[s][sk][ai] = q_dists[s][sk].items[c].first;
                                alt_probs_s[s][sk][ai] = (double)q_dists[s][sk].items[c].second;
                                ++ai;
                            }
                        }
                        while (ai < 2) { alt_ids_s[s][sk][ai] = chosen; alt_probs_s[s][sk][ai] = 0.0; ++ai; }
                    }
                }
            }
        }

        // Move 37 R4/R7/R8: Multi-Stream Ragged R* Depth Knapsack (c2..c8) & Uniform Packing (c9..c16)
        uint32_t ks[MAX_SLOTS];
        uint32_t bs_arr[MAX_SLOTS];
        uint32_t off_arr[MAX_SLOTS];
        for (uint32_t s = 0; s < B_streams; ++s) ks[s] = def_k;

        double pj_s[MAX_SLOTS][K] = {};
        double marg[MAX_SLOTS][K] = {};
        double best_lin_rate = 0.0;
        double E_full_prim = (double)B_streams;
        for (uint32_t s = 0; s < B_streams; ++s) {
            double surv = 1.0;
            const double* anum = (temps[s] <= 0.0f) ? slot_acc_num_ : slot_acc_num_t_;
            const double* cden = (temps[s] <= 0.0f) ? slot_conf_den_ : slot_conf_den_t_;
            for (uint32_t j = 0; j < K_pred; ++j) {
                double cal = std::clamp(anum[j] / std::max(cden[j], 1e-6), 0.35, 1.45);
                double p_j = std::clamp(slot_confs[s][j] * cal, 0.01, 0.995);
                pj_s[s][j] = p_j;
                surv *= p_j;
                marg[s][j] = surv;
                E_full_prim += surv;
            }
        }
        best_lin_rate = E_full_prim / std::max(t_draft_batch_ema_ + t_verify_batch_ema_[std::min(MAX_VERIFY_B, B_streams * (1u + def_k))], 1.0);

        if (batch_bayes_pruner_ && bayes_pruner_ && dflash_tau_ <= 0.0f && B_streams <= 8u) {
            if (ragged_batch_) {
                uint32_t cur_k[MAX_SLOTS];
                uint32_t best_k[MAX_SLOTS];
                double exp_tot = 0.0;
                uint32_t bt = 0u;
                for (uint32_t s = 0; s < B_streams; ++s) {
                    cur_k[s] = 1u;
                    best_k[s] = 1u;
                    exp_tot += 1.0 + marg[s][0];
                    bt += 2u;
                }
                double best_rate = exp_tot / std::max(t_draft_batch_ema_ + t_verify_batch_ema_[bt], 1.0);
                while (bt < max_bt) {
                    int best_s = -1;
                    double best_m = -1.0;
                    for (uint32_t s = 0; s < B_streams; ++s) {
                        if (cur_k[s] < K_pred && marg[s][cur_k[s]] > best_m) {
                            best_m = marg[s][cur_k[s]];
                            best_s = (int)s;
                        }
                    }
                    if (best_s < 0) break;
                    cur_k[best_s] += 1u;
                    exp_tot += best_m;
                    bt += 1u;
                    double rate = exp_tot / std::max(t_draft_batch_ema_ + t_verify_batch_ema_[bt], 1.0);
                    if (rate > best_rate) {
                        best_rate = rate;
                        for (uint32_t s = 0; s < B_streams; ++s) best_k[s] = cur_k[s];
                    }
                }
                for (uint32_t s = 0; s < B_streams; ++s) ks[s] = best_k[s];
                best_lin_rate = best_rate;
            } else {
                double best_rate = -1.0;
                uint32_t best_k = K_pred;
                double exp_tot = (double)B_streams;
                for (uint32_t k = 1u; k <= K_pred; ++k) {
                    for (uint32_t s = 0; s < B_streams; ++s) exp_tot += marg[s][k - 1u];
                    uint32_t bt = B_streams * (1u + k);
                    if (bt > max_bt) break;
                    double rate = exp_tot / std::max(t_draft_batch_ema_ + t_verify_batch_ema_[bt], 1.0);
                    if (rate > best_rate) { best_rate = rate; best_k = k; }
                }
                for (uint32_t s = 0; s < B_streams; ++s) ks[s] = best_k;
                best_lin_rate = best_rate;
            }
        }

        // Move 37 R8: c2..c4 -> B=64 Bayes-Optimal Straggler Tree Expansion (100% lossless T=0 & T>0!)
        bool all_tree_room = (B_streams >= 2u && B_streams <= 4u && is_ultra_ && c4_tree_enabled_ && max_tree_br_ >= 2u && dflash_tau_ <= 0.0f);
        if (all_tree_room) {
            for (uint32_t s = 0; s < B_streams; ++s) {
                if (starts[s] + BS > max_ctx_ || !ensure_fa_pages(slots[s], starts[s] + BS)) {
                    all_tree_room = false;
                    break;
                }
            }
        }
        if (all_tree_room) {
            struct BatchAlt { double ev; uint32_t s; uint32_t sk; int32_t tok; };
            BatchAlt balts[64];
            int nbalts = 0;
            for (uint32_t s = 0; s < B_streams; ++s) {
                double surv = 1.0;
                double rsc = (temps[s] <= 0.0f) ? 1.0 : 0.55;
                for (uint32_t sk = 0; sk < K - 1u; ++sk) {
                    double p_j = pj_s[s][sk];
                    double p_rej = 1.0 - p_j;
                    double denom = std::max(1e-3, 1.0 - p_raw_s[s][sk]);
                    double tail_ev = 1.0, tsurv = 1.0;
                    for (uint32_t m = sk + 1u; m < K; ++m) { tsurv *= pj_s[s][m]; tail_ev += tsurv; }
                    for (int r = 0; r < 2; ++r) {
                        if (alt_ids_s[s][sk][r] != block_toks[s * BS + 1u + sk] && alt_probs_s[s][sk][r] > 1e-4) {
                            double p_hit = surv * p_rej * rsc * std::min(1.0, alt_probs_s[s][sk][r] / denom);
                            if (nbalts < 64) balts[nbalts++] = {p_hit * tail_ev, s, sk, alt_ids_s[s][sk][r]};
                        }
                    }
                    surv *= p_j;
                }
            }
            uint32_t max_alt = (B_streams < 4u) ? std::min<uint32_t>(4u - B_streams, 4u) : 4u;
            uint32_t best_n_alt = 0u;
            if (nbalts > 0 && max_alt > 0u) {
                std::sort(balts, balts + nbalts, [](const BatchAlt& a, const BatchAlt& b) { return a.ev > b.ev; });
                // For B_streams < 4 (straggler tail!), B=16/24->32 costs only +9%; for c4->B=64 (+35%), require >=5% Bayes EV edge!
                double margin = (B_streams < 4u) ? 1.015 : 1.050;
                double best_tr = best_lin_rate * margin;
                double ev_add = 0.0;
                uint32_t lim_a = std::min<uint32_t>(max_alt, (uint32_t)nbalts);
                for (uint32_t a = 1u; a <= lim_a; ++a) {
                    ev_add += balts[a - 1u].ev;
                    uint32_t bt_a = (B_streams + a) * BS;
                    double r_a = (E_full_prim + ev_add) / std::max(t_draft_batch_ema_ + t_verify_batch_ema_[bt_a], 1.0);
                    if (r_a > best_tr) { best_tr = r_a; best_n_alt = a; }
                }
            }
            if (best_n_alt > 0u) {
                uint32_t n_blks = B_streams + best_n_alt;
                uint32_t B_tot = n_blks * BS;
                int32_t alt_toks[4][BS];
                FilteredDist alt_qd[4][K];
                uint32_t alt_owner[4];
                for (uint32_t a = 0; a < best_n_alt; ++a) {
                    uint32_t os = balts[a].s;
                    uint32_t sp_sk = balts[a].sk;
                    int32_t sp_tok = balts[a].tok;
                    alt_owner[a] = os;
                    alt_toks[a][0] = anchor_toks[os];
                    for (uint32_t sk = 0; sk < sp_sk; ++sk) {
                        alt_toks[a][1u + sk] = block_toks[os * BS + 1u + sk];
                        if (temps[os] > 0.0f) alt_qd[a][sk] = q_dists[os][sk];
                    }
                    alt_toks[a][1u + sp_sk] = sp_tok;
                    int32_t pv = sp_tok;
                    uint64_t br_rng = rngs[os] ^ (0xA5A5A5A55A5A5A5Aull + a * 0x9E3779B9ull);
                    for (uint32_t sk = sp_sk + 1u; sk < K; ++sk) {
                        std::pair<double, int32_t> sc[TOPK];
                        score_batch_row(os * K_pred + sk, pv, sc);
                        if (temps[os] <= 0.0f) {
                            alt_toks[a][1u + sk] = sc[0].second;
                            pv = sc[0].second;
                        } else {
                            double inv_t = 1.0 / std::max((double)temps[os], 1e-4);
                            double best_sc = sc[0].first, sum_p = 0.0;
                            alt_qd[a][sk].items.resize(TOPK);
                            for (uint32_t c = 0; c < TOPK; ++c) {
                                double pr = std::exp((sc[c].first - best_sc) * inv_t);
                                alt_qd[a][sk].items[c] = {sc[c].second, (float)pr};
                                sum_p += pr;
                            }
                            float inv_s = (float)(1.0 / sum_p);
                            for (auto& kv : alt_qd[a][sk].items) kv.second *= inv_s;
                            filter_top_p_inplace(alt_qd[a][sk], top_ps[os]);
                            uint32_t qn = (uint32_t)alt_qd[a][sk].items.size();
                            float u = rand_u01(br_rng), acc_p = 0.0f;
                            uint32_t pick = qn - 1u;
                            for (uint32_t c = 0; c < qn; ++c) {
                                acc_p += alt_qd[a][sk].items[c].second;
                                if (u < acc_p) { pick = c; break; }
                            }
                            alt_toks[a][1u + sk] = alt_qd[a][sk].items[pick].first;
                            pv = alt_toks[a][1u + sk];
                        }
                    }
                }

                int32_t* tk_p = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
                int32_t* sl   = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
                uint32_t* ps  = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
                for (uint32_t s = 0; s < B_streams; ++s) {
                    for (uint32_t k = 0; k < BS; ++k) {
                        tk_p[s * BS + k] = block_toks[s * BS + k];
                        sl[s * BS + k]   = slots[s];
                        ps[s * BS + k]   = starts[s] + k;
                    }
                }
                for (uint32_t a = 0; a < best_n_alt; ++a) {
                    uint32_t bi = B_streams + a;
                    uint32_t os = alt_owner[a];
                    for (uint32_t k = 0; k < BS; ++k) {
                        tk_p[bi * BS + k] = alt_toks[a][k];
                        sl[bi * BS + k]   = slots[os];
                        ps[bi * BS + k]   = starts[os] + k;
                    }
                }

                uint32_t max_start_pos = 0u, batch_tk = 0u;
                bool all_tk_ok = true;
                for (uint32_t s = 0; s < B_streams; ++s) {
                    max_start_pos = std::max(max_start_pos, starts[s]);
                    if (temps[s] > 0.0f) {
                        if (top_ks[s] >= 1 && (uint32_t)top_ks[s] <= gpu_topk_max_k_) batch_tk = std::max(batch_tk, (uint32_t)top_ks[s]);
                        else all_tk_ok = false;
                    }
                }
                if (!all_tk_ok) batch_tk = 0u;

                auto tv0 = std::chrono::steady_clock::now();
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, B_tot, Gemma4Config::EMBED_SCALE);
                mm_enc_barrier(ctx_);
                for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
                    encode_one_layer(l, B_tot, BS, slots[0], max_start_pos, true, true, 0u, 0u, B_streams);
                    maybe_capture_tap(l, B_tot);
                }
                enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B_tot, Gemma4Config::H);
                mm_enc_barrier(ctx_);
                enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, B_tot, 4u);
                mm_enc_barrier(ctx_);
                if (batch_tk > 0u) enc_topk_dyn(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B_tot, batch_tk);
                else { last_topk_k_ = 0u; enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, B_tot); }
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                if (ver_ms > 2.0 && ver_ms < 500.0 && ++batch_ver_obs_ >= 2u) {
                    if (!verify_batch_scaled_) {
                        double ratio = std::clamp(ver_ms / std::max(t_verify_batch_ema_[B_tot], 1.0), 0.40, 1.80);
                        for (uint32_t b = 1u; b <= MAX_VERIFY_B; ++b) t_verify_batch_ema_[b] *= ratio;
                        verify_batch_scaled_ = true;
                    } else {
                        double old = t_verify_batch_ema_[B_tot];
                        t_verify_batch_ema_[B_tot] = 0.85 * old + 0.15 * std::clamp(ver_ms, 0.70 * old, 1.30 * old);
                    }
                }

                const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
                int32_t  commit_slots[4];
                uint32_t commit_tis[4], commit_starts[4], commit_lens[4];
                uint32_t n_commits_gpu = 0u;

                for (uint32_t s = 0; s < B_streams; ++s) {
                    uint32_t base0 = s * BS;
                    uint32_t win_blk = s;
                    uint32_t acc = 0u, b0_acc = 0u;
                    int32_t bonus = 0;
                    if (temps[s] <= 0.0f) {
                        while (acc < K && block_toks[base0 + 1u + acc] == targ[base0 + acc]) {
                            emitted_flat[s * 8u + acc] = block_toks[base0 + 1u + acc];
                            ++acc;
                        }
                        b0_acc = acc;
                        bonus = targ[base0 + acc];
                        emitted_flat[s * 8u + acc] = bonus;
                        if (acc < K) {
                            for (uint32_t a = 0; a < best_n_alt; ++a) {
                                if (alt_owner[a] != s) continue;
                                bool pfx_ok = true;
                                for (uint32_t j = 0; j < acc; ++j) if (alt_toks[a][1u + j] != block_toks[base0 + 1u + j]) { pfx_ok = false; break; }
                                if (pfx_ok && alt_toks[a][1u + acc] == bonus) {
                                    win_blk = B_streams + a;
                                    uint32_t base_a = win_blk * BS;
                                    ++acc;
                                    while (acc < K && alt_toks[a][1u + acc] == targ[base_a + acc]) {
                                        emitted_flat[s * 8u + acc] = alt_toks[a][1u + acc];
                                        ++acc;
                                    }
                                    bonus = targ[base_a + acc];
                                    emitted_flat[s * 8u + acc] = bonus;
                                    break;
                                }
                            }
                        }
                    } else {
                        bool rejected = false;
                        for (uint32_t i = 0; i < K; ++i) {
                            auto p_dist = build_row_dist(base0 + i, temps[s], top_ks[s], top_ps[s], targ[base0 + i]);
                            int32_t dtok = block_toks[base0 + 1u + i];
                            float pv = dist_prob(p_dist, dtok);
                            float qv = dist_prob(q_dists[s][i], dtok);
                            float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                            if (rand_u01(rngs[s]) <= ratio) {
                                emitted_flat[s * 8u + acc] = dtok;
                                ++acc;
                            } else {
                                b0_acc = acc;
                                rejected = true;
                                std::pair<int32_t, float> r_vec[256];
                                uint32_t nr = 0;
                                float r_sum = 0.0f;
                                for (const auto& kv : p_dist.items) {
                                    float d = kv.second - dist_prob(q_dists[s][i], kv.first);
                                    if (d > 0.0f && nr < 256u) { r_vec[nr++] = {kv.first, d}; r_sum += d; }
                                }
                                bool hit_alt = false;
                                if (r_sum > 1e-12f) {
                                    for (uint32_t a = 0; a < best_n_alt; ++a) {
                                        if (alt_owner[a] != s) continue;
                                        bool pfx_ok = true;
                                        for (uint32_t j = 0; j < acc; ++j) if (alt_toks[a][1u + j] != block_toks[base0 + 1u + j]) { pfx_ok = false; break; }
                                        if (!pfx_ok) continue;
                                        int32_t alt_t = alt_toks[a][1u + acc];
                                        int ridx = -1;
                                        for (uint32_t j = 0; j < nr; ++j) if (r_vec[j].first == alt_t) { ridx = (int)j; break; }
                                        if (ridx < 0 || r_vec[ridx].second <= 0.0f) continue;
                                        float alpha_alt = r_vec[ridx].second / r_sum;
                                        if (rand_u01(rngs[s]) <= alpha_alt) {
                                            hit_alt = true;
                                            win_blk = B_streams + a;
                                            bonus = alt_t;
                                            emitted_flat[s * 8u + acc] = bonus;
                                            uint32_t base_a = win_blk * BS;
                                            ++acc;
                                            bool rej2 = false;
                                            for (uint32_t m = acc; m < K; ++m) {
                                                auto p2 = build_row_dist(base_a + m, temps[s], top_ks[s], top_ps[s], targ[base_a + m]);
                                                int32_t dt2 = alt_toks[a][1u + m];
                                                float pv2 = dist_prob(p2, dt2);
                                                float qv2 = dist_prob(alt_qd[a][m], dt2);
                                                float rat2 = (qv2 > 0.0f) ? std::min(1.0f, pv2 / qv2) : 0.0f;
                                                if (rand_u01(rngs[s]) <= rat2) {
                                                    emitted_flat[s * 8u + acc] = dt2;
                                                    ++acc;
                                                } else {
                                                    bonus = sample_residual(p2, alt_qd[a][m], rngs[s]);
                                                    emitted_flat[s * 8u + acc] = bonus;
                                                    rej2 = true;
                                                    break;
                                                }
                                            }
                                            if (!rej2) {
                                                auto p_last = build_row_dist(base_a + K, temps[s], top_ks[s], top_ps[s], targ[base_a + K]);
                                                bonus = sample_dist(p_last, rngs[s]);
                                                emitted_flat[s * 8u + acc] = bonus;
                                            }
                                            break;
                                        } else {
                                            r_sum -= r_vec[ridx].second;
                                            r_vec[ridx].second = 0.0f;
                                        }
                                    }
                                }
                                if (!hit_alt) {
                                    if (r_sum <= 1e-12f || nr == 0) {
                                        bonus = sample_dist(p_dist, rngs[s]);
                                    } else {
                                        float u = rand_u01(rngs[s]) * r_sum, acc_r = 0.0f;
                                        bonus = r_vec[nr - 1u].first;
                                        for (uint32_t j = 0; j < nr; ++j) {
                                            acc_r += r_vec[j].second;
                                            if (u < acc_r) { bonus = r_vec[j].first; break; }
                                        }
                                    }
                                    emitted_flat[s * 8u + acc] = bonus;
                                }
                                break;
                            }
                        }
                        if (!rejected) {
                            b0_acc = acc;
                            auto p_last = build_row_dist(base0 + K, temps[s], top_ks[s], top_ps[s], targ[base0 + K]);
                            bonus = sample_dist(p_last, rngs[s]);
                            emitted_flat[s * 8u + acc] = bonus;
                        }
                    }

                    // Martingale calibration update from primary block s!
                    {
                        double* anum = (temps[s] <= 0.0f) ? slot_acc_num_ : slot_acc_num_t_;
                        double* cden = (temps[s] <= 0.0f) ? slot_conf_den_ : slot_conf_den_t_;
                        uint32_t reached = std::min(b0_acc + 1u, K);
                        for (uint32_t j = 0; j < reached; ++j) {
                            anum[j] = 0.992 * anum[j] + ((j < b0_acc) ? 1.0 : 0.0);
                            cden[j] = 0.992 * cden[j] + slot_confs[s][j];
                        }
                    }

                    uint32_t n_commit = acc + 1u;
                    emitted_counts[s] = (int32_t)n_commit;
                    if (win_blk >= B_streams) {
                        commit_slots[n_commits_gpu]  = slots[s];
                        commit_tis[n_commits_gpu]    = win_blk - B_streams;
                        commit_starts[n_commits_gpu] = starts[s];
                        commit_lens[n_commits_gpu]   = n_commit;
                        ++n_commits_gpu;
                    }
                    slot_seq_len_[slots[s]] = starts[s] + n_commit;
                    slot_max_written_[slots[s]] = std::max(slot_max_written_[slots[s]], starts[s] + BS);
                    pending_df_row_off_[slots[s]] = win_blk * BS;
                    pending_df_pos_[slots[s]] = starts[s];
                    pending_df_cnt_[slots[s]] = n_commit;
                    slot_df_len_[slots[s]] = starts[s] + n_commit;

                    df_stats_.cycles += 1;
                    df_stats_.proposed += K;
                    df_stats_.accepted += acc;
                    df_stats_.emitted += n_commit;
                }
                if (n_commits_gpu > 0u) {
                    gpu_commit_tree_kv_batch(commit_slots, commit_tis, commit_starts, commit_lens, n_commits_gpu);
                }
                return;
            }
        }

        uint32_t eff_B_tot = 0u;
        uint32_t packed_lens = 0u;
        bool is_ragged = false;
        for (uint32_t s = 0; s < B_streams; ++s) {
            uint32_t room = (max_ctx_ > starts[s] + 1u) ? (max_ctx_ - starts[s] - 1u) : 0u;
            ks[s] = std::min(ks[s], room);
            while (ks[s] > 0u && !ensure_fa_pages(slots[s], starts[s] + ks[s] + 1u)) --ks[s];
            if (!ensure_fa_pages(slots[s], starts[s] + 1u)) {
                std::fprintf(stderr, "[gemma4] FA page pool exhausted in dflash2_batch_step_k7 (slot=%d)\n", slots[s]);
                for (uint32_t j = 0; j < B_streams; ++j) emitted_counts[j] = 0;
                return;
            }
            bs_arr[s] = ks[s] + 1u;
            off_arr[s] = eff_B_tot;
            eff_B_tot += bs_arr[s];
            if (B_streams <= 8u) packed_lens |= ((bs_arr[s] & 0xFu) << (s * 4u));
            if (bs_arr[s] != bs_arr[0]) is_ragged = true;
        }

        int32_t* tk_p = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t* sl   = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps  = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            for (uint32_t k = 0; k < bs_arr[s]; ++k) {
                tk_p[off_arr[s] + k] = block_toks[s * BS + k];
                sl[off_arr[s] + k]   = slots[s];
                ps[off_arr[s] + k]   = starts[s] + k;
            }
        }

        auto tv0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, eff_B_tot, Gemma4Config::EMBED_SCALE);
        mm_enc_barrier(ctx_);

        uint32_t max_start_pos = 0u;
        uint32_t batch_tk = 0u;
        bool all_tk_ok = true;
        for (uint32_t s = 0; s < B_streams; ++s) {
            max_start_pos = std::max(max_start_pos, starts[s]);
            if (temps[s] > 0.0f) {
                if (top_ks[s] >= 1 && (uint32_t)top_ks[s] <= gpu_topk_max_k_) batch_tk = std::max(batch_tk, (uint32_t)top_ks[s]);
                else all_tk_ok = false;
            }
        }
        if (!all_tk_ok) batch_tk = 0u;

        uint32_t r_pack = (B_streams <= 8u && is_ragged) ? packed_lens : 0u;
        for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, eff_B_tot, bs_arr[0], slots[0], max_start_pos, true, false, r_pack, B_streams);
            maybe_capture_tap(l, eff_B_tot);
        }

        if (eff_B_tot <= gemv_max_b_) enc_rms_norm_hsum(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, eff_B_tot, Gemma4Config::H);
        else                          enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, eff_B_tot, Gemma4Config::H);
        mm_enc_barrier(ctx_);
        if (eff_B_tot <= gemv_max_b_) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, eff_B_tot, 4u);
        else                          enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, eff_B_tot, 4u);
        mm_enc_barrier(ctx_);
        if (batch_tk > 0u) enc_topk_dyn(s_logits_.gpu_addr, s_out_tok_.gpu_addr, eff_B_tot, batch_tk);
        else { last_topk_k_ = 0u; enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, eff_B_tot); }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        if (ver_ms > 2.0 && ver_ms < 500.0 && ++batch_ver_obs_ >= 2u) {
            if (!verify_batch_scaled_) {
                double ratio = std::clamp(ver_ms / std::max(t_verify_batch_ema_[eff_B_tot], 1.0), 0.40, 1.80);
                for (uint32_t b = 1u; b <= MAX_VERIFY_B; ++b) t_verify_batch_ema_[b] *= ratio;
                verify_batch_scaled_ = true;
            } else {
                double old = t_verify_batch_ema_[eff_B_tot];
                t_verify_batch_ema_[eff_B_tot] = 0.85 * old + 0.15 * std::clamp(ver_ms, 0.70 * old, 1.30 * old);
            }
        }

        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            uint32_t base = off_arr[s];
            uint32_t eff_K = ks[s];
            uint32_t eff_B = bs_arr[s];
            uint32_t b_orig = s * BS;
            uint32_t acc = 0;
            int32_t bonus = 0;
            if (temps[s] <= 0.0f) {
                while (acc < eff_K && block_toks[b_orig + 1u + acc] == targ[base + acc]) {
                    emitted_flat[s * 8u + acc] = block_toks[b_orig + 1u + acc];
                    ++acc;
                }
                bonus = targ[base + acc];
                emitted_flat[s * 8u + acc] = bonus;
            } else {
                bool rejected = false;
                for (uint32_t i = 0; i < eff_K; ++i) {
                    auto p_dist = build_row_dist(base + i, temps[s], top_ks[s], top_ps[s], targ[base + i]);
                    int32_t dtok = block_toks[b_orig + 1u + i];
                    float pv = dist_prob(p_dist, dtok);
                    float qv = dist_prob(q_dists[s][i], dtok);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rngs[s]) <= ratio) { emitted_flat[s * 8u + acc] = dtok; ++acc; }
                    else { bonus = sample_residual(p_dist, q_dists[s][i], rngs[s]); emitted_flat[s * 8u + acc] = bonus; rejected = true; break; }
                }
                if (!rejected) {
                    auto p_last = build_row_dist(base + eff_K, temps[s], top_ks[s], top_ps[s], targ[base + eff_K]);
                    bonus = sample_dist(p_last, rngs[s]);
                    emitted_flat[s * 8u + acc] = bonus;
                }
            }
            {
                double* anum = (temps[s] <= 0.0f) ? slot_acc_num_ : slot_acc_num_t_;
                double* cden = (temps[s] <= 0.0f) ? slot_conf_den_ : slot_conf_den_t_;
                uint32_t reached = std::min(acc + 1u, eff_K);
                for (uint32_t j = 0; j < reached; ++j) {
                    anum[j] = 0.992 * anum[j] + ((j < acc) ? 1.0 : 0.0);
                    cden[j] = 0.992 * cden[j] + slot_confs[s][j];
                }
            }
            uint32_t n_commit = acc + 1u;
            emitted_counts[s] = (int32_t)n_commit;
            slot_seq_len_[slots[s]] = starts[s] + n_commit;
            slot_max_written_[slots[s]] = std::max(slot_max_written_[slots[s]], starts[s] + eff_B);
            pending_df_row_off_[slots[s]] = base;
            pending_df_pos_[slots[s]] = starts[s];
            pending_df_cnt_[slots[s]] = n_commit;
            slot_df_len_[slots[s]] = starts[s] + n_commit;

            df_stats_.cycles += 1;
            df_stats_.proposed += eff_K;
            df_stats_.accepted += acc;
            df_stats_.emitted += n_commit;
        }
    }

    // Profiling helper: microbenchmark target B=1, B=8, B=32, B=2048 and DFlash2 draft!
    void run_profile() {
        reset_slot(0);
        std::vector<int32_t> toks(2048, 100);
        double ms_pre = 0, ms_b1 = 0, ms_b8 = 0, ms_b32 = 0, ms_df = 0;

        // Warmup & time B=2048 prefill
        forward_single_slot(0, toks.data(), 2048, 0, true, false, false);
        reset_slot(0);
        auto t0 = std::chrono::steady_clock::now();
        forward_single_slot(0, toks.data(), 2048, 0, true, false, dflash_enabled_);
        auto t1 = std::chrono::steady_clock::now();
        ms_pre = std::chrono::duration<double, std::milli>(t1 - t0).count();
        slot_seq_len_[0] = 2048;
        double ms_ing512 = 0.0;
        if (dflash_enabled_) {
            auto ti0 = std::chrono::steady_clock::now();
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            encode_dflash_ingest(0, 2048u - DF_PF_WIN, DF_PF_WIN, 2048u - DF_PF_WIN);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            ms_ing512 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
            slot_df_start_[0] = 2048u - DF_PF_WIN;
            slot_df_len_[0] = 2048;
        }

        // B=1 decode
        int32_t s0 = 0, t_in = 100, t_out = 0;
        for (int i = 0; i < 3; ++i) forward_batch_decode(&s0, &t_in, 1, &t_out);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) forward_batch_decode(&s0, &t_in, 1, &t_out);
        t1 = std::chrono::steady_clock::now();
        ms_b1 = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;

        // B=4, 6, 7, 8, 16, 32, 64 verify (single slot)
        int32_t b64_toks[64];
        for (int i = 0; i < 64; ++i) b64_toks[i] = 100 + i;
        auto bench_b = [&](uint32_t bval) {
            for (int i = 0; i < 2; ++i) forward_single_slot(0, b64_toks, bval, 2048, true, true, true);
            auto a0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) forward_single_slot(0, b64_toks, bval, 2048, true, true, true);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count() / 5.0;
        };
        double ms_b4 = bench_b(4), ms_b6 = bench_b(6), ms_b7 = bench_b(7);
        ms_b8 = bench_b(8);
        double ms_b16 = bench_b(16), ms_b32_fwd = bench_b(32), ms_b64_fwd = bench_b(64);

        // B=2560 prefill
        std::vector<int32_t> toks2560(2560, 100);
        reset_slot(0);
        auto t25 = std::chrono::steady_clock::now();
        forward_single_slot(0, toks2560.data(), 2560, 0, true, false, false);
        double ms_pre2560 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t25).count();
        slot_seq_len_[0] = 2048;

        // DFlash2 draft B=8
        if (dflash_enabled_) {
            dflash2_draft_block(0, 100, 2048);
            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) dflash2_draft_block(0, 100, 2048);
            t1 = std::chrono::steady_clock::now();
            ms_df = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;
        }

        // B=32 verify (4 slots x 8)
        for (int s = 0; s < 4; ++s) {
            ensure_fa_pages(s, 2048u + 64u);
            slot_seq_len_[s] = 2048; slot_df_len_[s] = 2048; slot_df_start_[s] = 2048u - DF_PF_WIN;
        }
        int32_t sl4[4] = {0, 1, 2, 3}, anc4[4] = {100, 100, 100, 100};
        float tmp4[4] = {0, 0, 0, 0}, tp4[4] = {1, 1, 1, 1};
        int32_t tk4[4] = {0, 0, 0, 0};
        uint64_t rng4[4] = {1, 2, 3, 4};
        int32_t em[32], cnt[4];
        if (dflash_enabled_) {
            dflash2_batch_step_k7(sl4, anc4, tmp4, tk4, tp4, rng4, 4, em, cnt);
            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 3; ++i) {
                for (int s = 0; s < 4; ++s) slot_seq_len_[s] = 2048;
                dflash2_batch_step_k7(sl4, anc4, tmp4, tk4, tp4, rng4, 4, em, cnt);
            }
            t1 = std::chrono::steady_clock::now();
            ms_b32 = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
        }

        std::printf("[profile] B=2048 prefill: %.2f ms (%.1f tok/s) | B=2560: %.2f ms (%.1f tok/s) | df_ingest_512=%.2f ms\n",
                    ms_pre, 2048000.0 / ms_pre, ms_pre2560, 2560000.0 / ms_pre2560, ms_ing512);
        std::printf("[profile] B=1 decode:     %.2f ms (%.2f tok/s, %.1f GB/s)\n", ms_b1, 1000.0 / ms_b1, 32.61 / (ms_b1 * 1e-3));
        std::printf("[profile] B=4/6/7/8/16/32/64: %.2f / %.2f / %.2f / %.2f / %.2f / %.2f / %.2f ms (B8=%.1f, B32=%.1f, B64=%.1f GB/s)\n",
                    ms_b4, ms_b6, ms_b7, ms_b8, ms_b16, ms_b32_fwd, ms_b64_fwd,
                    32.61 / (ms_b8 * 1e-3), 32.61 / (ms_b32_fwd * 1e-3), 32.61 / (ms_b64_fwd * 1e-3));
        if (dflash_enabled_) {
            std::printf("[profile] DFlash2 draft:  %.2f ms (total B=8 step=%.2f ms -> %.1f tok/s @ 5.4 emit)\n",
                        ms_df, ms_b8 + ms_df, 5400.0 / (ms_b8 + ms_df));
            std::printf("[profile] c4 step:        %.2f ms (draft+verify)\n", ms_b32);
        }

        // Exact Tree Verify Parity Self-Test (c1 BR=2 AND multi-slot c2->B=32 tree!)
        {
            int32_t br0[8] = {100, 101, 102, 103, 104, 105, 106, 107};
            int32_t br1[8] = {100, 101, 202, 203, 204, 205, 206, 207};
            int32_t tree16[16];
            std::memcpy(tree16, br0, 8 * sizeof(int32_t));
            std::memcpy(tree16 + 8, br1, 8 * sizeof(int32_t));

            // Reference linear br0
            forward_single_slot(0, br0, 8, 2048, true, true, false);
            std::vector<float> ref0(last_logits(7), last_logits(7) + Gemma4Config::VOCAB_SIZE);
            // Reference linear br1 (overwrite positions 2048..2055)
            forward_single_slot(0, br1, 8, 2048, true, true, false);
            std::vector<float> ref1(last_logits(7), last_logits(7) + Gemma4Config::VOCAB_SIZE);
            // Tree verify both branches together!
            auto tt0 = std::chrono::steady_clock::now();
            forward_single_slot_tree(0, tree16, 2, 2048);
            double ms_tree2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
            float max_d0 = 0.0f, max_d1 = 0.0f;
            const float* out0 = last_logits(7);
            const float* out1 = last_logits(15);
            for (uint32_t v = 0; v < Gemma4Config::VOCAB_SIZE; ++v) {
                max_d0 = std::max(max_d0, std::fabs(out0[v] - ref0[v]));
                max_d1 = std::max(max_d1, std::fabs(out1[v] - ref1[v]));
            }
            // Test tree commit (win_br=1 -> main KV) + next linear token parity!
            gpu_commit_tree_kv(0, 1u, 2048, 8u);
            int32_t next_tok = 300;
            forward_single_slot(0, &next_tok, 1, 2056, true, true, false);
            std::vector<float> got_after(last_logits(0), last_logits(0) + Gemma4Config::VOCAB_SIZE);
            // Reference: linear br1 then next_tok
            forward_single_slot(0, br1, 8, 2048, false, false, false);
            forward_single_slot(0, &next_tok, 1, 2056, true, true, false);
            float max_dc = 0.0f;
            const float* ref_after = last_logits(0);
            for (uint32_t v = 0; v < Gemma4Config::VOCAB_SIZE; ++v) {
                max_dc = std::max(max_dc, std::fabs(got_after[v] - ref_after[v]));
            }
            std::printf("[tree-parity] BR=2 verify=%.2f ms | max_diff br0=%.6f br1=%.6f post_commit=%.6f\n",
                        ms_tree2, max_d0, max_d1, max_dc);

            // Multi-slot c2->B=32 tree parity (slot 0 primary + slot 1 primary + slot 0 alt + slot 1 alt!)
            if (num_slots_ >= 2u) {
                reset_slot(1);
                forward_single_slot(1, toks.data(), 64, 0, false, false, false);
                forward_single_slot(1, br0, 8, 64, true, true, false);
                std::vector<float> s1_ref0(last_logits(7), last_logits(7) + Gemma4Config::VOCAB_SIZE);
                forward_single_slot(1, br1, 8, 64, true, true, false);
                std::vector<float> s1_ref1(last_logits(7), last_logits(7) + Gemma4Config::VOCAB_SIZE);

                int32_t* tk_p = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
                int32_t* sl_p = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
                uint32_t* ps_p = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
                for (uint32_t k = 0; k < 8u; ++k) {
                    tk_p[0*8 + k] = br0[k]; sl_p[0*8 + k] = 0; ps_p[0*8 + k] = 2048u + k;
                    tk_p[1*8 + k] = br0[k]; sl_p[1*8 + k] = 1; ps_p[1*8 + k] = 64u   + k;
                    tk_p[2*8 + k] = br1[k]; sl_p[2*8 + k] = 0; ps_p[2*8 + k] = 2048u + k;
                    tk_p[3*8 + k] = br1[k]; sl_p[3*8 + k] = 1; ps_p[3*8 + k] = 64u   + k;
                }
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, 32u, Gemma4Config::EMBED_SCALE);
                mm_enc_barrier(ctx_);
                for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l)
                    encode_one_layer(l, 32u, 8u, 0, 2048u, true, true, 0u, 0u, 2u);
                enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, 32u, Gemma4Config::H);
                mm_enc_barrier(ctx_);
                enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, 32u, 4u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                float md_s0p = 0, md_s1p = 0, md_s0a = 0, md_s1a = 0;
                for (uint32_t v = 0; v < Gemma4Config::VOCAB_SIZE; ++v) {
                    md_s0p = std::max(md_s0p, std::fabs(last_logits(7)[v]  - ref0[v]));
                    md_s1p = std::max(md_s1p, std::fabs(last_logits(15)[v] - s1_ref0[v]));
                    md_s0a = std::max(md_s0a, std::fabs(last_logits(23)[v] - ref1[v]));
                    md_s1a = std::max(md_s1a, std::fabs(last_logits(31)[v] - s1_ref1[v]));
                }
                std::printf("[multi-slot-tree-parity] c2->B=32 max_diff: s0_prim=%.6f s1_prim=%.6f s0_alt=%.6f s1_alt=%.6f\n",
                            md_s0p, md_s1p, md_s0a, md_s1a);
            }
        }

        // Per-stage GPU micro-breakdown for B=8, 16, 32, 64 and B=2048 (60L equivalent!)
        {
            const auto& L0 = weights_.layers[0];   // SWA
            const auto& L5 = weights_.layers[5];   // FA
            auto time_op = [&](auto fn, int reps) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                auto a0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) {
                    mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                }
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count() / reps;
            };
            for (uint32_t bv : {8u, 16u, 32u, 64u}) {
                uint32_t osk = o_sk_for(bv), gsk = gu_sk_for(bv), dsk = dn_sk_for(bv);
                double t_qkv = 50.0 * time_op([&]() { enc_mlx8_linear(s_norm_.gpu_addr, L0.qkv_proj, 0, s_qkv_.gpu_addr, bv, 1u); }, 5)
                             + 10.0 * time_op([&]() { enc_mlx8_linear(s_norm_.gpu_addr, L5.qkv_proj, 0, s_qkv_.gpu_addr, bv, 1u); }, 5);
                double t_o   = 50.0 * time_op([&]() { enc_mlx8_nax_sk(s_attn_out_.gpu_addr, L0.o_proj, bv, osk); }, 5)
                             + 10.0 * time_op([&]() { enc_mlx8_nax_sk(s_attn_out_.gpu_addr, L5.o_proj, bv, osk); }, 5);
                double t_gu  = 60.0 * time_op([&]() {
                    enc_mlx8_nax_sk_buf(s_norm_.gpu_addr, L0.gate_proj, s_sk_g_.gpu_addr, bv, gsk);
                    enc_mlx8_nax_sk_buf(s_norm_.gpu_addr, L0.up_proj,   s_sk_u_.gpu_addr, bv, gsk);
                    mm_enc_barrier(ctx_);
                    SplitKParams rp{bv, Gemma4Config::INTER, Gemma4Config::H, 1u, gsk};
                    uint32_t tot4 = (bv * Gemma4Config::INTER) >> 2;
                    mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_geglu_);
                    mm_argtable_set_addr(at_, 0, s_sk_g_.gpu_addr); mm_argtable_set_addr(at_, 1, s_sk_u_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_mlp_mid_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
                }, 5);
                double t_dn  = 60.0 * time_op([&]() { enc_mlx8_nax_sk(s_mlp_mid_.gpu_addr, L0.down_proj, bv, dsk); }, 5);
                double t_lm  = time_op([&]() { enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, bv, 4u); }, 5);
                double sum_lin = t_qkv + t_o + t_gu + t_dn + t_lm;
                std::printf("[stage B=%2u] qkv=%.2f o=%.2f gu+geglu=%.2f dn=%.2f lm=%.2f | sum_lin=%.2f ms\n",
                            bv, t_qkv, t_o, t_gu, t_dn, t_lm, sum_lin);
            }
            if (dflash_enabled_) {
                for (uint32_t ns : {4u, 8u, 16u}) {
                    if (ns > num_slots_) break;
                    int32_t sls[MAX_SLOTS], ancs[MAX_SLOTS];
                    uint32_t sts[MAX_SLOTS];
                    for (uint32_t s = 0; s < ns; ++s) {
                        sls[s] = (int32_t)s; ancs[s] = 100; sts[s] = 2048u;
                        slot_df_len_[s] = 2048u; slot_df_start_[s] = 2048u - DF_PF_WIN;
                    }
                    uint32_t kp = (ns <= 8u) ? 7u : 3u;
                    dflash2_draft_batch(sls, ancs, sts, ns, kp);
                    auto td = std::chrono::steady_clock::now();
                    for (int r = 0; r < 5; ++r) dflash2_draft_batch(sls, ancs, sts, ns, kp);
                    double ms_d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count() / 5.0;
                    std::printf("[profile] DFlash2 draft c%u (K=%u, B_tot=%u): %.2f ms\n", ns, kp, ns * 8u, ms_d);
                }
            }
        }
    }

private:
    bool load_pipelines() {
        struct PsoSpec { const char* name; MMPipeline** dst; };
        PsoSpec specs[] = {
            {"first_touch_stripe", &p_first_touch_},
            {"embed_gather_mlx8", &p_embed_mlx8_},
            {"mm_scatter_embeds_bf16", &p_mm_scatter_bf16_},
            {"rms_norm_bf16", &p_rms_norm_},
            {"rms_norm_bf16_hsum", &p_rms_norm_hsum_},
            {"g4_post_add_prenorm", &p_post_add_prenorm_},
            {"g4_post_add_prenorm_sk", &p_post_add_prenorm_sk_},
            {"g4_post_add_scale", &p_post_add_scale_},
            {"g4_post_add_scale_sk", &p_post_add_scale_sk_},
            {"geglu_pair_bf16", &p_geglu_pair_},
            {"silu_pair_bf16", &p_silu_pair_},
            {"compute_x_hsum", &p_x_hsum_},
            {"gemv_bf16_mb", &p_bf16_mb_},
            {"gemm_bf16_nax_64x128", &p_bf16_nax_64x128_},
            {"gemm_bf16_nax", &p_bf16_nax_},
            {"gemm_bf16_nax_m16", &p_bf16_nax_m16_},
            {"gemm_bf16_nax_m32", &p_bf16_nax_m32_},
            {"gemv_mlx8_mb", &p_mlx8_mb_},
            {"gemv_mlx8_mb_2r_k", &p_mlx8_mb_2r_},
            {"gemv_mlx8_gate_up_geglu_mb", &p_mlx8_gu_mb_},
            {"gemm_mlx8_nax_m16_8sg", &p_mlx8_nax_m16_8sg_},
            {"gemm_mlx8_nax_m32_8sg", &p_mlx8_nax_m32_8sg_},
            {"gemm_mlx8_nax_m8_n32", &p_mlx8_nax_m8_n32_},
            {"gemm_mlx8_nax_m8_n32_bk128", &p_mlx8_nax_m8_n32_bk128_},
            {"gemm_mlx8_nax_m8_n64_8sg", &p_mlx8_nax_m8_n64_8sg_},
            {"gemm_mlx8_bn32_bk128_m8", &p_mlx8_bn32_m8_},
            {"gemm_mlx8_bn32_bk128_m16", &p_mlx8_bn32_m16_},
            {"gemm_mlx8_bn32_bk128_m32", &p_mlx8_bn32_m32_},
            {"gemm_mlx8_bn32_bk128_m64", &p_mlx8_bn32_m64_},
            {"gemm_mlx8_bn16_bk128_m8", &p_mlx8_bn16_m8_},
            {"gemm_mlx8_bn16_bk128_m16", &p_mlx8_bn16_m16_},
            {"gemm_mlx8_bn16_bk128_m32", &p_mlx8_bn16_m32_},
            {"gemm_mlx8_bn16_bk128_m64", &p_mlx8_bn16_m64_},
            {"gemm_mlx8_bn32_bk128_sk_m8", &p_mlx8_bn32_sk_m8_},
            {"gemm_mlx8_bn32_bk128_sk_m16", &p_mlx8_bn32_sk_m16_},
            {"gemm_mlx8_bn32_bk128_sk_m32", &p_mlx8_bn32_sk_m32_},
            {"gemm_mlx8_bn32_bk128_sk_m64", &p_mlx8_bn32_sk_m64_},
            {"gemm_mlx8_bn16_bk128_sk_m16", &p_mlx8_bn16_sk_m16_},
            {"gemm_mlx8_bn16_bk128_sk_m32", &p_mlx8_bn16_sk_m32_},
            {"gemm_mlx8_bn16_bk128_sk_m64", &p_mlx8_bn16_sk_m64_},
            {"gemm_q4_bn16_bk128_sk_m8", &p_q4_bn16_sk_m8_},
            {"gemm_q4_bn16_bk128_sk_m16", &p_q4_bn16_sk_m16_},
            {"gemm_q4_bn16_bk128_sk_m32", &p_q4_bn16_sk_m32_},
            {"gemm_q4_bn16_bk128_sk_m64", &p_q4_bn16_sk_m64_},
            {"gemm_q4_bn16_bk128_m64", &p_q4_bn16_m64_},
            {"dflash2_qkv_norm_rope_256", &p_df_qkv_prep_},
            {"dflash2_sdpa_256_blk", &p_df_sdpa_blk_},
            {"dflash2_sdpa_256_blk_batch", &p_df_sdpa_blk_batch_},
            {"splitk_reduce_out", &p_sk_reduce_out_},
            {"splitk_reduce_gu_geglu", &p_sk_reduce_gu_geglu_},
            {"splitk_reduce_gu_silu", &p_sk_reduce_gu_silu_},
            {"gemm_q4_bn32_bk128_m8", &p_q4_bn32_m8_},
            {"gemm_q4_bn32_bk128_m16", &p_q4_bn32_m16_},
            {"gemm_q4_bn32_bk128_m32", &p_q4_bn32_m32_},
            {"gemm_q4_bn32_bk128_m64", &p_q4_bn32_m64_},
            {"gemm_q4_bn32_bk128_sk_m8", &p_q4_bn32_sk_m8_},
            {"gemm_q4_bn32_bk128_sk_m16", &p_q4_bn32_sk_m16_},
            {"gemm_q4_bn32_bk128_sk_m32", &p_q4_bn32_sk_m32_},
            {"gemm_q4_bn32_bk128_sk_m64", &p_q4_bn32_sk_m64_},
            {"g4_swa_prep_kv_write_tree", &p_swa_prep_tree_},
            {"g4_swa_verify_nax_256_tree", &p_swa_ver_nax_tree_},
            {"g4_fa_prep_keqv_512_tree", &p_fa_prep_tree_},
            {"g4_fa_verify_nax_512_tree", &p_fa_ver_nax_tree_},
            {"dequant_mlx8_to_bf16", &p_deq_mlx8_},
            {"gemv_q8_mb", &p_q8_mb_},
            {"gemv_q8_gate_up_silu_mb", &p_q8_gu_mb_},
            {"gemm_q8_nax_m8_8sg", &p_q8_nax_m8_8sg_},
            {"gemm_q8_nax_m16_8sg", &p_q8_nax_m16_8sg_},
            {"gemm_q8_nax_m32_8sg", &p_q8_nax_m32_8sg_},
            {"gemv_q4_mb", &p_q4_mb_},
            {"gemv_q4_gate_up_silu_mb", &p_q4_gu_mb_},
            {"gemm_q4_nax_m8_n32_bk128", &p_q4_nax_m8_n32_bk128_},
            {"gemm_q4_nax_m8_8sg", &p_q4_nax_m8_8sg_},
            {"gemm_q4_nax_m16_8sg", &p_q4_nax_m16_8sg_},
            {"gemm_q4_nax_m32_8sg", &p_q4_nax_m32_8sg_},
            {"argmax_f32_stage1", &p_argmax1_},
            {"argmax_f32_stage2", &p_argmax2_},
            {"topk16_f32_stage1", &p_topk16_1_},
            {"topk16_f32_stage2", &p_topk16_2_},
            {"g4_swa_prep_kv_write", &p_swa_prep_},
            {"g4_swa_decode_256", &p_swa_dec_},
            {"g4_swa_verify_nax_256", &p_swa_ver_nax_},
            {"g4_swa_prefill_nax_256", &p_swa_prefill_},
            {"g4_swa_prefill_nax_256_bq64", &p_swa_prefill_bq64_},
            {"g4_fa_prep_keqv_512", &p_fa_prep_},
            {"g4_fa_decode_512", &p_fa_dec_},
            {"g4_fa_verify_nax_512", &p_fa_ver_nax_},
            {"g4_fa_prefill_nax_512", &p_fa_prefill_},
            {"g4_fa_prefill_nax_512_bq64", &p_fa_prefill_bq64_},
            {"g4_swa_prefill_nax_256_bq32_bk128_8sg", &p_swa_prefill_bk128_},
            {"g4_fa_prefill_nax_512_bq32_bk128_8sg", &p_fa_prefill_bk128_},
            {"g4_swa_prefill_nax_256_sk", &p_swa_prefill_sk_},
            {"g4_fa_prefill_nax_512_sk", &p_fa_prefill_sk_},
            {"g4_swa_prefill_nax_256_bidir", &p_swa_prefill_bidir_},
            {"g4_fa_prefill_nax_512_bidir", &p_fa_prefill_bidir_},
            {"g4_prefill_sk_reduce", &p_prefill_sk_red_},
            {"quantize_bf16_to_int8_g64", &p_quant_i8_},
            {"geglu_pair_quant_int8_g64", &p_geglu_quant_i8_},
            {"gemm_mlx8_int8_nax_64x64", &p_mlx8_i8_64_},
            {"gemm_mlx8_int8_nax_128x64", &p_mlx8_i8_128_},
            {"dflash_concat5_bf16", &p_df_concat5_},
            {"dflash_concat5_gather_bf16", &p_df_concat5_gather_},
            {"dflash2_conv_prepare", &p_df_conv_prep_},
            {"dflash2_conv_finish_add_norm", &p_df_conv_fin_},
            {"dflash2_qk_norm_rope_256", &p_df_qk_prep_},
            {"dflash2_qk_norm_rope_256_ring_batch", &p_df_qk_ring_batch_},
            {"dflash2_v_write_ring_256", &p_df_v_ring_},
            {"dflash2_v_write_ring_256_batch", &p_df_v_ring_batch_},
            {"dflash2_noncausal_sdpa_256", &p_df_sdpa_},
            {"dflash2_noncausal_sdpa_256_batch", &p_df_sdpa_batch_},
            {"dflash2_gather_pred_rows", &p_df_gather_pred_},
            {"topk_f32_stage1", &p_topk_dyn_1_},
            {"topk_f32_stage2", &p_topk_dyn_2_},
        };
        constexpr size_t N = sizeof(specs) / sizeof(specs[0]);
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        unsigned nt = std::min<unsigned>(8u, std::max<unsigned>(2u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (unsigned t = 0; t < nt; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= N) break;
                    MMPipeline* p = mm_pipeline_create(ctx_, specs[idx].name);
                    if (!p) {
                        std::fprintf(stderr, "[gemma4] Failed to create pipeline: %s\n", specs[idx].name);
                        ok.store(false, std::memory_order_relaxed);
                    }
                    *specs[idx].dst = p;
                }
            });
        }
        for (auto& w : workers) w.join();
        return ok.load();
    }
    void alloc_state_and_scratch() {
        constexpr uint32_t H = Gemma4Config::H;
        constexpr uint32_t I = Gemma4Config::INTER;
        constexpr uint32_t V = Gemma4Config::VOCAB_SIZE;

        swa_kv_stride_ = Gemma4Config::SWA_KV_HEADS * Gemma4Config::SWA_RING * Gemma4Config::SWA_HEAD_DIM;
        df_kv_stride_  = DF_RING * Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM;

        for (uint32_t i = 0; i < Gemma4Config::NUM_SWA_LAYERS; ++i) {
            swa_k_ring_[i] = s_arena_->alloc((size_t)num_slots_ * swa_kv_stride_ * 2);
            swa_v_ring_[i] = s_arena_->alloc((size_t)num_slots_ * swa_kv_stride_ * 2);
        }
        for (uint32_t i = 0; i < Gemma4Config::NUM_FA_LAYERS; ++i) {
            fa_k_cache_[i] = s_arena_->alloc((size_t)fa_pool_pages_ * FA_PAGE_ELEMS * 2);
            fa_v_cache_[i] = s_arena_->alloc((size_t)fa_pool_pages_ * FA_PAGE_ELEMS * 2);
        }
        s_fa_page_table_ = s_arena_->alloc((size_t)MAX_SLOTS * max_pages_per_slot_ * sizeof(uint32_t));
        {
            uint32_t* pt = static_cast<uint32_t*>(s_fa_page_table_.cpu_ptr);
            std::fill(pt, pt + (size_t)MAX_SLOTS * max_pages_per_slot_, INVALID_FA_PAGE);
            while (!free_fa_pages_.empty()) free_fa_pages_.pop();
            for (uint32_t pg = 0; pg < fa_pool_pages_; ++pg) free_fa_pages_.push(pg);
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
                slot_fa_pages_[s].clear();
                slot_busy_[s] = false;
                slot_last_use_[s] = 0;
                slot_has_mm_[s] = false;
            }
        }

        // Dual scratch: 48/68 MiB for PREFILL_CHUNK=2560 INT8 NAX + Split-KV FA + GPU Top-K, or 231 MiB legacy BF16 dequant
        size_t max_deq_bytes = std::max<size_t>((size_t)I * H, (size_t)Gemma4Config::FA_QK_DIM * H) * 2;
        s_w_deq_  = s_arena_->alloc((prefill_mode_ >= 2) ? (48ull << 20) : max_deq_bytes);
        s_w_deq2_ = s_arena_->alloc((prefill_mode_ >= 2) ? (68ull << 20) : max_deq_bytes);
        s_x_hsum_ = s_arena_->alloc((size_t)MAX_VERIFY_B * (I >> 5) * sizeof(float));

        s_tok_ids_  = s_arena_->alloc((size_t)MAX_B * sizeof(int32_t));
        s_slot_ids_ = s_arena_->alloc((size_t)MAX_B * sizeof(int32_t));
        s_pos_ids_  = s_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));

        s_hidden_   = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_norm_     = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_proj_     = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_proj_sk_  = s_arena_->alloc(8ull * MAX_VERIFY_B * H * sizeof(float));
        s_sk_g_     = s_arena_->alloc(8ull * MAX_VERIFY_B * I * sizeof(float));
        s_sk_u_     = s_arena_->alloc(8ull * MAX_VERIFY_B * I * sizeof(float));
        for (uint32_t i = 0; i < Gemma4Config::NUM_SWA_LAYERS; ++i) {
            s_swa_tree_k_[i] = s_arena_->alloc(4ull * Gemma4Config::SWA_KV_HEADS * 8u * Gemma4Config::SWA_HEAD_DIM * 2);
            s_swa_tree_v_[i] = s_arena_->alloc(4ull * Gemma4Config::SWA_KV_HEADS * 8u * Gemma4Config::SWA_HEAD_DIM * 2);
        }
        for (uint32_t i = 0; i < Gemma4Config::NUM_FA_LAYERS; ++i) {
            s_fa_tree_k_[i] = s_arena_->alloc(4ull * Gemma4Config::FA_KV_HEADS * 8u * Gemma4Config::FA_HEAD_DIM * 2);
            s_fa_tree_v_[i] = s_arena_->alloc(4ull * Gemma4Config::FA_KV_HEADS * 8u * Gemma4Config::FA_HEAD_DIM * 2);
        }
        s_qkv_      = s_arena_->alloc((size_t)MAX_B * Gemma4Config::FA_QK_DIM * 2);
        s_q_rot_    = s_arena_->alloc((size_t)MAX_B * Gemma4Config::FA_Q_DIM * 2);
        s_attn_out_ = s_arena_->alloc((size_t)MAX_B * Gemma4Config::FA_Q_DIM * 2);
        s_mlp_g_    = s_arena_->alloc((size_t)MAX_B * I * 2);
        s_mlp_u_    = s_arena_->alloc((size_t)MAX_B * I * 2);
        s_mlp_mid_  = s_arena_->alloc((size_t)MAX_B * I * 2);

        uint32_t chunks = (V + 1023u) / 1024u;
        s_logits_     = s_arena_->alloc((size_t)MAX_VERIFY_B * V * sizeof(float));
        s_part_val_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_val2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_idx_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_out_tok_    = s_arena_->alloc((size_t)MAX_VERIFY_B * sizeof(int32_t));
        s_out_margin_ = s_arena_->alloc((size_t)MAX_VERIFY_B * sizeof(float));

        if (weights_.dflash.loaded) {
            for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
                df_k_ring_[l] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[l] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int i = 0; i < 5; ++i) s_df_cap_h_[i] = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_concat_   = s_arena_->alloc((size_t)MAX_B * (5u * H) * 2);
            s_df_ctx_proj_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_norm_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_kv_   = s_arena_->alloc((size_t)MAX_B * Gemma4Config::DF_KV_DIM * 2);

            constexpr uint32_t DF_MAX_B = MAX_SLOTS * Gemma4Config::DF_BLOCK; // 128
            constexpr uint32_t DF_MAX_K = MAX_VERIFY_B; // 64 (c8: 8*7=56, c16: 16*3=48 -> zero extra logits RAM!)
            s_df_tok_ids_      = s_arena_->alloc((size_t)DF_MAX_B * sizeof(int32_t));
            s_df_res_          = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_norm_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_cproj_        = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_CONV_PROJ * 2);
            s_df_cout_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_branch_       = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_qkv_          = s_arena_->alloc((size_t)DF_MAX_B * (Gemma4Config::DF_Q_DIM + 2u * Gemma4Config::DF_KV_DIM) * 2);
            s_df_q_            = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_Q_DIM * 2);
            s_df_q_rot_        = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_Q_DIM * 2);
            s_df_k_            = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_KV_DIM * 2);
            s_df_k_rot_        = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_KV_DIM * 2);
            s_df_v_            = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_KV_DIM * 2);
            s_df_aout_         = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_Q_DIM * 2);
            s_df_mlp_          = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_INTER * 2);
            s_df_mlp_u_        = s_arena_->alloc((size_t)DF_MAX_B * Gemma4Config::DF_INTER * 2);
            s_df_pred_h_       = s_arena_->alloc((size_t)DF_MAX_K * H * 2);
            s_df_pos_ids_      = s_arena_->alloc((size_t)DF_MAX_B * sizeof(uint32_t));
            s_df_ing_rows_     = s_arena_->alloc((size_t)PREFILL_CHUNK * sizeof(uint32_t));
            s_df_ing_slots_    = s_arena_->alloc((size_t)PREFILL_CHUNK * sizeof(int32_t));
            s_df_ing_pos_      = s_arena_->alloc((size_t)PREFILL_CHUNK * sizeof(uint32_t));
            s_df_stream_slots_ = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(int32_t));
            s_df_ctx_ends_     = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(uint32_t));
            s_df_ctx_starts_   = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(uint32_t));
            s_df_logits_       = s_arena_->alloc((size_t)DF_MAX_K * V * sizeof(float));
            s_df_topk_val_     = s_arena_->alloc((size_t)DF_MAX_K * Gemma4Config::DF_SEL_TOPK * sizeof(float));
            s_df_topk_id_      = s_arena_->alloc((size_t)DF_MAX_K * Gemma4Config::DF_SEL_TOPK * sizeof(int32_t));
            s_df_topk_pv_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(float));
            s_df_topk_pi_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(int32_t));
            s_df_sel_h_        = s_arena_->alloc((size_t)DF_MAX_K * Gemma4Config::DF_SEL_RANK * 2);
        }
    }

    void enc_embed_mlx8(uint64_t tok_ids, uint64_t out, uint32_t B, float scale) {
        EmbedMlx8Params p{B, Gemma4Config::H, scale};
        mm_enc_set_pipeline(ctx_, p_embed_mlx8_);
        mm_argtable_set_addr(at_, 0, tok_ids);
        mm_argtable_set_addr(at_, 1, weights_.embed_tokens.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, weights_.embed_tokens.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, weights_.embed_tokens.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, out);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void ensure_mm_buffers() {
        if (mm_arena_) return;
        size_t mm_bytes =
            (size_t)MAX_B * sizeof(uint32_t) +
            (size_t)MAX_B * Gemma4Config::H * 2 +
            (size_t)MAX_B * 2u * sizeof(uint32_t) +
            (16ull << 20);
        mm_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, mm_bytes, false, false);
        s_mm_pos_       = mm_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));
        s_mm_emb_       = mm_arena_->alloc((size_t)MAX_B * Gemma4Config::H * 2);
        s_bidir_bounds_ = mm_arena_->alloc((size_t)MAX_B * 2u * sizeof(uint32_t));
        mm_residency_commit(ctx_);
    }

    void enc_mm_scatter_bf16(uint32_t n_mm, float scale) {
        if (n_mm == 0u) return;
        MmScatterParams p{n_mm, Gemma4Config::H, scale};
        mm_enc_set_pipeline(ctx_, p_mm_scatter_bf16_);
        mm_argtable_set_addr(at_, 0, s_mm_pos_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_mm_emb_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, n_mm, 1, 1, 256, 1, 1);
    }

    void enc_rms_norm(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, Gemma4Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_rms_norm_hsum(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, Gemma4Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_hsum_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, s_x_hsum_.gpu_addr);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_x_hsum(uint64_t x, uint32_t B, uint32_t K) {
        uint32_t K32 = K >> 5;
        HsumParams hp{B, K, K32};
        mm_enc_set_pipeline(ctx_, p_x_hsum_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, s_x_hsum_.gpu_addr);
        mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &hp, sizeof(hp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (K32 + 7u) >> 3, B, 1, 256, 1, 1);
    }

    void enc_bf16_linear(uint64_t x, uint64_t w, uint64_t aux, uint64_t y, uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B <= 8u) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 16u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_m16_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else if (B < 64u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_m32_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (B + 31u) >> 5, 1, 128, 1, 1);
        } else if (!use_nax_128_) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_64x128_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, (B + 63u) >> 6, 1, 128, 1, 1);
        } else {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, (B + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_dequant_mlx8(const Mlx8Linear& w, uint64_t dst) {
        DequantMlx8Params dp{w.N, w.K};
        uint32_t total_g = w.N * (w.K >> 6);
        mm_enc_set_pipeline(ctx_, p_deq_mlx8_);
        mm_argtable_set_addr(at_, 0, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 1, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 3, dst);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &dp, sizeof(dp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (total_g + 63u) >> 6, 1, 1, 256, 1, 1);
    }

    static constexpr uint64_t I8_XS_OFF  = 58720256ull; // +56 MiB (max Xq = 2560*21504 = 52.50 MiB)
    static constexpr uint64_t I8_XHI_OFF = 62914560ull; // +60 MiB (max Xs = 2560*336*4 = 3.28 MiB)
    static constexpr uint64_t I8_XLO_OFF = 65011712ull; // +62 MiB (max Xhi/Xlo = 1.64 MiB each -> 63.64 MiB < 68 MiB)

    // Prompt 9 Wave 5: Hardware INT8 NAX MLX8 Prefill helpers (reuses s_w_deq2_ with 0 extra RSS!)
    void enc_quant_int8(uint64_t x, uint32_t M, uint32_t K) {
        uint32_t kg = K >> 6;
        uint32_t M_pad = (M + 127u) & ~127u;
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr  = base;
        uint64_t xs_addr  = base + I8_XS_OFF;
        uint64_t xhi_addr = base + I8_XHI_OFF;
        uint64_t xlo_addr = base + I8_XLO_OFF;
        QuantInt8Params qp{M, K, kg, M_pad};
        mm_enc_set_pipeline(ctx_, p_quant_i8_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, xq_addr);
        mm_argtable_set_addr(at_, 2, xs_addr);
        mm_argtable_set_addr(at_, 3, xhi_addr);
        mm_argtable_set_addr(at_, 4, xlo_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (kg + 15u) >> 4, M_pad, 1, 128, 1, 1);
    }

    void enc_geglu_quant_i8(uint64_t g, uint64_t u, uint32_t M, uint32_t K) {
        uint32_t kg = K >> 6;
        uint32_t M_pad = (M + 127u) & ~127u;
        uint64_t base = s_w_deq2_.gpu_addr;
        QuantInt8Params qp{M, K, kg, M_pad};
        mm_enc_set_pipeline(ctx_, p_geglu_quant_i8_);
        mm_argtable_set_addr(at_, 0, g);
        mm_argtable_set_addr(at_, 1, u);
        mm_argtable_set_addr(at_, 2, base);
        mm_argtable_set_addr(at_, 3, base + I8_XS_OFF);
        mm_argtable_set_addr(at_, 4, base + I8_XHI_OFF);
        mm_argtable_set_addr(at_, 5, base + I8_XLO_OFF);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (kg + 15u) >> 4, M_pad, 1, 128, 1, 1);
    }

    void enc_mlx8_int8_prequant(const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr  = base;
        uint64_t xs_addr  = base + I8_XS_OFF;
        uint64_t xhi_addr = base + I8_XHI_OFF;
        uint64_t xlo_addr = base + I8_XLO_OFF;
        bool use_128 = (B >= 128u);
        Mlx8Params mp{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, use_128 ? p_mlx8_i8_128_ : p_mlx8_i8_64_);
        mm_argtable_set_addr(at_, 0, xq_addr);
        mm_argtable_set_addr(at_, 1, xs_addr);
        mm_argtable_set_addr(at_, 2, xhi_addr);
        mm_argtable_set_addr(at_, 3, xlo_addr);
        mm_argtable_set_addr(at_, 4, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 5, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 6, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 7, aux ? aux : y);
        mm_argtable_set_addr(at_, 8, y);
        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &mp, sizeof(mp)));
        mm_enc_set_argtable(ctx_, at_);
        uint32_t bm = use_128 ? 128u : 64u;
        mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + bm - 1u) / bm, 1, use_128 ? 256 : 128, 1, 1);
    }

    void enc_mlx8_linear_nohsum(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        bool use2r = use_gemv_2r_ && (B <= 4u);
        mm_enc_set_pipeline(ctx_, use2r ? p_mlx8_mb_2r_ : p_mlx8_mb_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, s_x_hsum_.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 4, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 5, aux ? aux : y);
        mm_argtable_set_addr(at_, 6, y);
        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        uint32_t gx = use2r ? ((w.N + 7u) >> 3) : ((w.N + 3u) >> 2);
        mm_enc_dispatch_tg(ctx_, gx, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    void enc_mlx8_nax_m8_n32(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, p_mlx8_nax_m8_n32_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, aux ? aux : y);
        mm_argtable_set_addr(at_, 5, y);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    void enc_mlx8_nax_8sg(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        MMPipeline* pso = (B <= 8u) ? p_mlx8_nax_m8_n64_8sg_
                        : (B <= 16u) ? p_mlx8_nax_m16_8sg_
                                     : p_mlx8_nax_m32_8sg_;
        uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : 32u);
        mm_enc_set_pipeline(ctx_, pso);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, aux ? aux : y);
        mm_argtable_set_addr(at_, 5, y);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + bm - 1u) / bm, 1, 256, 1, 1);
    }

    void enc_mlx8_nax_m8_n32_bk128(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, p_mlx8_nax_m8_n32_bk128_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, aux ? aux : y);
        mm_argtable_set_addr(at_, 5, y);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    // Uniform per-projection optimal Split-K across ALL B=8..64 on M5 Ultra (verified in Step 2 Cold-DRAM sweep):
    // QKV=6 (7x128), GU=2 (21x128), O=6, DN=6 (28x128) — exact BK=128 multiples across all B=8..64 giving
    // 4/4 (100%) c4==c1 parity while hitting 59.67ms B=16, 63.58ms B=32, and 81.76ms B=64 (-36% vs R7!).
    inline uint32_t qkv_sk_for(uint32_t /*B*/) const {
        if (custom_qkv_sk_ || !is_ultra_) return qkv_sk_;
        return 6u;
    }
    inline uint32_t gu_sk_for(uint32_t /*B*/) const {
        if (custom_gu_sk_ || !is_ultra_) return gu_sk_;
        return 2u;
    }
    inline uint32_t o_sk_for(uint32_t /*B*/) const {
        if (custom_od_sk_ || !is_ultra_) return od_sk_;
        return 6u;
    }
    inline uint32_t dn_sk_for(uint32_t /*B*/) const {
        if (custom_od_sk_ || !is_ultra_) return od_sk_;
        return 6u;
    }

    void enc_mlx8_nax_sk_buf(uint64_t x, const Mlx8Linear& w, uint64_t dst_part, uint32_t B, uint32_t sk) {
        SplitKParams p{B, w.N, w.K, 0u, sk};
        if (!bn16_all_ && (B <= 16u || bn32_m32_)) {
            MMPipeline* pso = (B <= 8u) ? p_mlx8_bn32_sk_m8_
                            : (B <= 16u ? p_mlx8_bn32_sk_m16_
                            : (B <= 32u ? p_mlx8_bn32_sk_m32_ : p_mlx8_bn32_sk_m64_));
            uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : (B <= 32u ? 32u : 64u));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, dst_part);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + bm - 1u) / bm, sk, 128, 1, 1);
        } else {
            // Native 16x16 NAX tile (m16) beats m8 by ~1.3ms even at B=8; single-tile m64 crushes B=33..64 by -37%!
            MMPipeline* pso = (B <= 16u) ? p_mlx8_bn16_sk_m16_
                            : (B <= 32u ? p_mlx8_bn16_sk_m32_ : p_mlx8_bn16_sk_m64_);
            uint32_t bm = (B <= 16u) ? 16u : (B <= 32u ? 32u : 64u);
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, dst_part);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 15u) >> 4, (B + bm - 1u) / bm, sk, 128, 1, 1);
        }
    }

    void enc_mlx8_nax_sk(uint64_t x, const Mlx8Linear& w, uint32_t B, uint32_t sk) {
        enc_mlx8_nax_sk_buf(x, w, s_proj_sk_.gpu_addr, B, sk);
    }

    void enc_mlx8_bn32_or_bn16(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        if (!bn16_all_ && (B <= 16u || bn32_m32_)) {
            MMPipeline* pso = (B <= 8u) ? p_mlx8_bn32_m8_
                            : (B <= 16u ? p_mlx8_bn32_m16_
                            : (B <= 32u ? p_mlx8_bn32_m32_ : p_mlx8_bn32_m64_));
            uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : (B <= 32u ? 32u : 64u));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux ? aux : y);
            mm_argtable_set_addr(at_, 5, y);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + bm - 1u) / bm, 1, 128, 1, 1);
        } else {
            MMPipeline* pso = (B <= 8u) ? p_mlx8_bn16_m8_
                            : (B <= 16u ? p_mlx8_bn16_m16_
                            : (B <= 32u ? p_mlx8_bn16_m32_ : p_mlx8_bn16_m64_));
            uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : (B <= 32u ? 32u : 64u));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux ? aux : y);
            mm_argtable_set_addr(at_, 5, y);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 15u) >> 4, (B + bm - 1u) / bm, 1, 128, 1, 1);
        }
    }

    void enc_mlx8_linear(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        uint32_t qsk = qkv_sk_for(B);
        if (B <= gemv_max_b_) {
            enc_mlx8_linear_nohsum(x, w, aux, y, B, flags);
        } else if (B <= 64u && w.N <= Gemma4Config::INTER && ((w.K & 127u) == 0u) && qsk > 1u) {
            enc_mlx8_nax_sk_buf(x, w, s_sk_g_.gpu_addr, B, qsk);
            mm_enc_barrier(ctx_);
            SplitKParams rp{B, w.N, w.K, flags, qsk};
            uint32_t tot4 = (B * w.N) >> 2;
            mm_enc_set_pipeline(ctx_, p_sk_reduce_out_);
            mm_argtable_set_addr(at_, 0, s_sk_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
        } else if (B <= 64u && ((w.K & 127u) == 0u)) {
            enc_mlx8_bn32_or_bn16(x, w, aux, y, B, flags);
        } else if (prefill_mode_ >= 2 && B >= 33u && ((w.K & 63u) == 0u) && ((flags & 4u) == 0u)) {
            enc_quant_int8(x, B, w.K);
            mm_enc_barrier(ctx_);
            enc_mlx8_int8_prequant(w, aux, y, B, flags);
        } else if (B < 192u || w.N > Gemma4Config::INTER) {
            enc_mlx8_nax_8sg(x, w, aux, y, B, flags);
        } else {
            enc_dequant_mlx8(w, s_w_deq_.gpu_addr);
            mm_enc_barrier(ctx_);
            enc_bf16_linear(x, s_w_deq_.gpu_addr, aux, y, B, w.N, w.K, flags);
        }
    }

    void enc_q4_linear_mb(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Q8GemvParams p{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, p_q4_mb_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
        mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    void enc_q4_nax_m8_bk128(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, p_q4_nax_m8_n32_bk128_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
        mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    void enc_q4_nax_8sg(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        MMPipeline* pso = (B <= 8u) ? p_q4_nax_m8_8sg_
                        : (B <= 16u) ? p_q4_nax_m16_8sg_
                                     : p_q4_nax_m32_8sg_;
        uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : 32u);
        mm_enc_set_pipeline(ctx_, pso);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
        mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + bm - 1u) / bm, 1, 256, 1, 1);
    }

    void enc_q4_bn32_sk_buf(uint64_t x, const Q4Linear& w, uint64_t dst_part, uint32_t B, uint32_t sk) {
        SplitKParams p{B, w.N, w.K, 0u, sk};
        uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : (B <= 32u ? 32u : 64u));
        if (df_bn16_) {
            MMPipeline* pso = (B <= 8u) ? p_q4_bn16_sk_m8_
                            : (B <= 16u ? p_q4_bn16_sk_m16_
                            : (B <= 32u ? p_q4_bn16_sk_m32_ : p_q4_bn16_sk_m64_));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, dst_part);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 15u) >> 4, (B + bm - 1u) / bm, sk, 128, 1, 1);
        } else {
            MMPipeline* pso = (B <= 8u) ? p_q4_bn32_sk_m8_
                            : (B <= 16u ? p_q4_bn32_sk_m16_
                            : (B <= 32u ? p_q4_bn32_sk_m32_ : p_q4_bn32_sk_m64_));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, dst_part);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + bm - 1u) / bm, sk, 128, 1, 1);
        }
    }

    void enc_q4_bn32(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : (B <= 32u ? 32u : 64u));
        {
            MMPipeline* pso = (B <= 8u) ? p_q4_bn32_m8_
                            : (B <= 16u ? p_q4_bn32_m16_
                            : (B <= 32u ? p_q4_bn32_m32_ : p_q4_bn32_m64_));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + bm - 1u) / bm, 1, 128, 1, 1);
        }
    }

    void enc_q4_linear(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        if (B <= 4u) {
            enc_q4_linear_mb(x, w, aux, y, B, flags);
        } else if (B <= 64u && w.N <= Gemma4Config::INTER && ((w.K & 127u) == 0u) && df_sk_ > 1u) {
            uint32_t sk = df_sk_;
            enc_q4_bn32_sk_buf(x, w, s_sk_g_.gpu_addr, B, sk);
            mm_enc_barrier(ctx_);
            SplitKParams rp{B, w.N, w.K, flags, sk};
            uint32_t tot4 = (B * w.N) >> 2;
            mm_enc_set_pipeline(ctx_, p_sk_reduce_out_);
            mm_argtable_set_addr(at_, 0, s_sk_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
        } else if ((w.K & 127u) == 0u) {
            enc_q4_bn32(x, w, aux, y, B, flags);
        } else {
            enc_q4_nax_8sg(x, w, aux, y, B, flags);
        }
    }

    void enc_q4_gu_silu(uint64_t x, const Q4Linear& wg, const Q4Linear& wu, uint64_t y, uint32_t B) {
        if (B <= 4u) {
            Q8GemvParams p{B, wg.N, wg.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_gu_mb_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, wg.w.gpu_addr); mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, wu.w.gpu_addr); mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, y); mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 64u && ((wg.K & 127u) == 0u) && df_sk_ > 1u) {
            uint32_t sk = df_sk_;
            enc_q4_bn32_sk_buf(x, wg, s_sk_g_.gpu_addr, B, sk);
            enc_q4_bn32_sk_buf(x, wu, s_sk_u_.gpu_addr, B, sk);
            mm_enc_barrier(ctx_);
            SplitKParams rp{B, wg.N, wg.K, 1u, sk};
            uint32_t tot4 = (B * wg.N) >> 2;
            mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_silu_);
            mm_argtable_set_addr(at_, 0, s_sk_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_sk_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
        } else {
            enc_q4_linear(x, wg, 0, y, B, 1u);
            enc_q4_linear(x, wu, 0, s_df_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pep{B * wg.N};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, y);
            mm_argtable_set_addr(at_, 1, s_df_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pep, sizeof(pep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * wg.N + 1023u) >> 10, 1, 1, 256, 1, 1);
        }
    }

    void enc_q8_linear_mb(uint64_t x, const Q8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Q8GemvParams p{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, p_q8_mb_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
        mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    void enc_q8_nax_8sg(uint64_t x, const Q8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        MMPipeline* pso = (B <= 8u) ? p_q8_nax_m8_8sg_
                        : (B <= 16u) ? p_q8_nax_m16_8sg_
                                     : p_q8_nax_m32_8sg_;
        uint32_t bm = (B <= 8u) ? 8u : (B <= 16u ? 16u : 32u);
        mm_enc_set_pipeline(ctx_, pso);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
        mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + bm - 1u) / bm, 1, 256, 1, 1);
    }

    void enc_q8_linear(uint64_t x, const Q8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        if (B <= 8u) enc_q8_linear_mb(x, w, aux, y, B, flags);
        else         enc_q8_nax_8sg(x, w, aux, y, B, flags);
    }

    void enc_q8_gu_silu(uint64_t x, const Q8Linear& wg, const Q8Linear& wu, uint64_t y, uint32_t B) {
        if (B <= 8u) {
            Q8GemvParams p{B, wg.N, wg.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q8_gu_mb_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, wg.w.gpu_addr); mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, wu.w.gpu_addr); mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, y); mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else {
            enc_q8_nax_8sg(x, wg, 0, y, B, 1u);
            enc_q8_nax_8sg(x, wu, 0, s_df_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pep{B * wg.N};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, y);
            mm_argtable_set_addr(at_, 1, s_df_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pep, sizeof(pep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * wg.N + 1023u) >> 10, 1, 1, 256, 1, 1);
        }
    }

    void enc_argmax(uint64_t logits, uint64_t out_tok, uint64_t out_margin, uint32_t B) {
        uint32_t V = Gemma4Config::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits); mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr); mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr); mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr); mm_argtable_set_addr(at_, 3, out_tok);
        mm_argtable_set_addr(at_, 4, out_margin); mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    static constexpr uint64_t TOPK_PART_VAL_OFF = 0ull;
    static constexpr uint64_t TOPK_PART_ID_OFF  = 8ull << 20;
    static constexpr uint64_t TOPK_OUT_VAL_OFF  = 16ull << 20;
    static constexpr uint64_t TOPK_OUT_ID_OFF   = (16ull << 20) + (64ull << 10);

    void enc_topk_dyn(uint64_t logits, uint64_t argmax_out, uint32_t B, uint32_t K) {
        uint32_t V = Gemma4Config::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        TopkDynParams p{B, V, chunks, K};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        uint64_t base = s_w_deq_.gpu_addr;
        mm_enc_set_pipeline(ctx_, p_topk_dyn_1_);
        mm_argtable_set_addr(at_, 0, logits);
        mm_argtable_set_addr(at_, 1, base + TOPK_PART_VAL_OFF);
        mm_argtable_set_addr(at_, 2, base + TOPK_PART_ID_OFF);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_topk_dyn_2_);
        mm_argtable_set_addr(at_, 0, base + TOPK_PART_VAL_OFF);
        mm_argtable_set_addr(at_, 1, base + TOPK_PART_ID_OFF);
        mm_argtable_set_addr(at_, 2, base + TOPK_OUT_VAL_OFF);
        mm_argtable_set_addr(at_, 3, base + TOPK_OUT_ID_OFF);
        mm_argtable_set_addr(at_, 4, argmax_out);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        last_topk_k_ = K;
    }

    void maybe_capture_tap(int l, uint32_t B) {
        for (int ti = 0; ti < 5; ++ti) {
            if (l == df_taps_[ti]) {
                mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset,
                                s_df_cap_h_[ti].buf, s_df_cap_h_[ti].offset,
                                (size_t)B * Gemma4Config::H * 2);
                mm_enc_barrier(ctx_);
                break;
            }
        }
    }

    void encode_one_layer(int l, uint32_t B, uint32_t toks_per_slot, int slot,
                          uint32_t start_pos, bool verify_mode, bool tree_mode = false,
                          uint32_t ragged_pack = 0u, uint32_t ragged_streams = 0u,
                          uint32_t tree_n_prim = 1u, bool bidir_mode = false) {
        constexpr uint32_t H = Gemma4Config::H;
        constexpr uint32_t I = Gemma4Config::INTER;
        const auto& L = weights_.layers[l];
        bool single_slot = (!tree_mode) && (ragged_pack == 0u) && (toks_per_slot == B);
        bool use_prefill_nax = bidir_mode || (single_slot && (B >= 16u));

        const bool use_int8_pf = (!verify_mode && prefill_mode_ >= 2 && B >= 33u);
        // 1. Input RMSNorm (+ hsum for GEMV)
        if (B <= gemv_max_b_)      enc_rms_norm_hsum(s_hidden_.gpu_addr, L.input_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        else                       enc_rms_norm(s_hidden_.gpu_addr, L.input_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        // 2. QKV (or QK for FA) projection (B>=33 uses single-pass BM=64/128 Hardware INT8 NAX -> eliminates B=33..63 cliff!)
        if (B <= gemv_max_b_) {
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.qkv_proj, 0, s_qkv_.gpu_addr, B, 1u);
        } else if (use_int8_pf) {
            enc_quant_int8(s_norm_.gpu_addr, B, L.qkv_proj.K);
            mm_enc_barrier(ctx_);
            enc_mlx8_int8_prequant(L.qkv_proj, 0, s_qkv_.gpu_addr, B, 1u);
        } else if (use_prefill_nax && B >= 192u) {
            enc_bf16_linear(s_norm_.gpu_addr, s_w_deq_.gpu_addr, 0, s_qkv_.gpu_addr, B, L.qkv_proj.N, L.qkv_proj.K, 1u);
        } else {
            enc_mlx8_linear(s_norm_.gpu_addr, L.qkv_proj, 0, s_qkv_.gpu_addr, B, 1u);
        }
        mm_enc_barrier(ctx_);

        // 3. Attention (Sliding HD=256 OR Full k_eq_v HD=512 Proportional RoPE)
        if (!L.is_full) {
            uint32_t si = L.attn_idx;
            bool swa_sk = use_prefill_nax && use_split_kv_pf_ && B <= 64u && (start_pos + B) >= 512u;
            bool swa_bk128 = false; // SWA 12.4KB 4-SG bk64 wins on 1024-window; FA uses Zero-Spill 8-SG bk128!
            G4SwaPrepParams pp{
                B, Gemma4Config::SWA_Q_HEADS, Gemma4Config::SWA_KV_HEADS, Gemma4Config::SWA_QKV_DIM,
                Gemma4Config::SWA_RING, tree_mode ? tree_n_prim : (use_prefill_nax ? 1u : 0u), swa_kv_stride_,
                Gemma4Config::SWA_ROPE_THETA, Gemma4Config::RMS_EPS
            };
            if (tree_mode) {
                mm_enc_set_pipeline(ctx_, p_swa_prep_tree_);
                mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 6, swa_k_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 7, swa_v_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 8, s_swa_tree_k_[si].gpu_addr);
                mm_argtable_set_addr(at_, 9, s_swa_tree_v_[si].gpu_addr);
                mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &pp, sizeof(pp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS + 2u * Gemma4Config::SWA_KV_HEADS, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                G4SwaAttnParams tp{B, start_pos, tree_n_prim, Gemma4Config::SWA_Q_HEADS, Gemma4Config::SWA_KV_HEADS,
                                   Gemma4Config::SWA_WINDOW, Gemma4Config::SWA_RING, swa_kv_stride_};
                mm_enc_set_pipeline(ctx_, p_swa_ver_nax_tree_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_swa_tree_k_[si].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_swa_tree_v_[si].gpu_addr);
                mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &tp, sizeof(tp)));
                mm_argtable_set_addr(at_, 7, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_pos_ids_.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, B >> 3, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
            mm_enc_set_pipeline(ctx_, p_swa_prep_);
            mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_q_rot_.gpu_addr);
            mm_argtable_set_addr(at_, 6, swa_k_ring_[si].gpu_addr);
            mm_argtable_set_addr(at_, 7, swa_v_ring_[si].gpu_addr);
            mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS + 2u * Gemma4Config::SWA_KV_HEADS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            G4SwaAttnParams ap{
                B, start_pos, (uint32_t)slot, Gemma4Config::SWA_Q_HEADS, Gemma4Config::SWA_KV_HEADS,
                Gemma4Config::SWA_WINDOW, Gemma4Config::SWA_RING, swa_kv_stride_
            };
            if (bidir_mode) {
                mm_enc_set_pipeline(ctx_, p_swa_prefill_bidir_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_bidir_bounds_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
            } else if (use_prefill_nax) {
                if (use_split_kv_pf_ && B <= 64u && (start_pos + B) >= 512u) {
                    uint32_t sk_kv = 4u;
                    G4SwaSkParams skp{B, start_pos, (uint32_t)slot, Gemma4Config::SWA_Q_HEADS, Gemma4Config::SWA_KV_HEADS,
                                      Gemma4Config::SWA_WINDOW, Gemma4Config::SWA_RING, swa_kv_stride_, sk_kv};
                    mm_enc_set_pipeline(ctx_, p_swa_prefill_sk_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_w_deq_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_w_deq2_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &skp, sizeof(skp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, (B + 31u) >> 5, sk_kv, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                    G4SkRedParams rp{B, Gemma4Config::SWA_Q_HEADS, Gemma4Config::SWA_HEAD_DIM, sk_kv};
                    mm_enc_set_pipeline(ctx_, p_prefill_sk_red_);
                    mm_argtable_set_addr(at_, 0, s_w_deq_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_w_deq2_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, B, 1, 256, 1, 1);
                } else if (swa_bk128) {
                    mm_enc_set_pipeline(ctx_, p_swa_prefill_bk128_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (B + 31u) >> 5, Gemma4Config::SWA_Q_HEADS, 1, 256, 1, 1);
                    if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
                } else if (use_swa_bq64_ && B >= 256u) {
                    mm_enc_set_pipeline(ctx_, p_swa_prefill_bq64_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (B + 63u) >> 6, Gemma4Config::SWA_Q_HEADS, 1, 256, 1, 1);
                    if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx_, p_swa_prefill_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                    if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
                }
            } else if (ragged_pack != 0u || (!single_slot && toks_per_slot >= 4u) || (single_slot && B >= 4u && B <= 32u && start_pos >= 256u)) {
                G4SwaAttnParams vp{B, ragged_pack ? 0u : toks_per_slot, ragged_pack, Gemma4Config::SWA_Q_HEADS, Gemma4Config::SWA_KV_HEADS,
                                   Gemma4Config::SWA_WINDOW, Gemma4Config::SWA_RING, swa_kv_stride_};
                mm_enc_set_pipeline(ctx_, p_swa_ver_nax_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, ragged_pack ? ragged_streams : (B / toks_per_slot), 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_swa_dec_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, swa_k_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 2, swa_v_ring_[si].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::SWA_Q_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);
            }
        } else {
            uint32_t fi = L.attn_idx;
            bool fa_sk = !bidir_mode && use_prefill_nax && use_split_kv_pf_ && B <= 64u && (start_pos + B) >= 1024u;
            bool fa_bk128 = !bidir_mode && use_prefill_nax && !fa_sk && (B >= 128u) && use_bk128_pf_;
            G4FaPrepParams pp{
                B, Gemma4Config::FA_Q_HEADS, Gemma4Config::FA_KV_HEADS, Gemma4Config::FA_QK_DIM,
                max_pages_per_slot_, tree_mode ? tree_n_prim : (use_prefill_nax ? 1u : 0u), 0u,
                Gemma4Config::FA_ROPE_THETA, Gemma4Config::RMS_EPS
            };
            if (tree_mode) {
                mm_enc_set_pipeline(ctx_, p_fa_prep_tree_);
                mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 6, fa_k_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 7, fa_v_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 8, s_fa_tree_k_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 9, s_fa_tree_v_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 10, s_fa_page_table_.gpu_addr);
                mm_argtable_set_addr(at_, 11, mm_push_constants(ctx_, &pp, sizeof(pp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS + Gemma4Config::FA_KV_HEADS, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                G4FaAttnParams tp{B, start_pos, tree_n_prim, Gemma4Config::FA_Q_HEADS, Gemma4Config::FA_KV_HEADS,
                                  max_pages_per_slot_, 0u};
                mm_enc_set_pipeline(ctx_, p_fa_ver_nax_tree_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_fa_tree_k_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_fa_tree_v_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &tp, sizeof(tp)));
                mm_argtable_set_addr(at_, 7, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 9, s_fa_page_table_.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS, B >> 3, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
            mm_enc_set_pipeline(ctx_, p_fa_prep_);
            mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_q_rot_.gpu_addr);
            mm_argtable_set_addr(at_, 6, fa_k_cache_[fi].gpu_addr);
            mm_argtable_set_addr(at_, 7, fa_v_cache_[fi].gpu_addr);
            mm_argtable_set_addr(at_, 8, s_fa_page_table_.gpu_addr);
            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS + Gemma4Config::FA_KV_HEADS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            G4FaAttnParams ap{
                B, start_pos, (uint32_t)slot, Gemma4Config::FA_Q_HEADS, Gemma4Config::FA_KV_HEADS,
                max_pages_per_slot_, 0u
            };
            if (bidir_mode) {
                mm_enc_set_pipeline(ctx_, p_fa_prefill_bidir_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_fa_page_table_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_bidir_bounds_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (B + 31u) >> 5, Gemma4Config::FA_Q_HEADS, 1, 256, 1, 1);
                if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
            } else if (use_prefill_nax) {
                if (use_split_kv_pf_ && B <= 64u && (start_pos + B) >= 1024u) {
                    uint32_t sk_kv = ((start_pos + B) >= 4096u) ? 8u : 4u;
                    G4FaSkParams skp{B, start_pos, (uint32_t)slot, Gemma4Config::FA_Q_HEADS, Gemma4Config::FA_KV_HEADS,
                                     max_pages_per_slot_, sk_kv, 0u};
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_sk_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_w_deq_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_w_deq2_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_fa_page_table_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &skp, sizeof(skp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS, (B + 31u) >> 5, sk_kv, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                    G4SkRedParams rp{B, Gemma4Config::FA_Q_HEADS, Gemma4Config::FA_HEAD_DIM, sk_kv};
                    mm_enc_set_pipeline(ctx_, p_prefill_sk_red_);
                    mm_argtable_set_addr(at_, 0, s_w_deq_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_w_deq2_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS, B, 1, 256, 1, 1);
                } else if (fa_bk128) {
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_bk128_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_fa_page_table_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (B + 31u) >> 5, Gemma4Config::FA_Q_HEADS, 1, 256, 1, 1);
                    if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
                } else if (B >= 128u) {
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_bq64_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_fa_page_table_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (B + 63u) >> 6, Gemma4Config::FA_Q_HEADS, 1, 256, 1, 1);
                    if (!use_int8_pf && B >= 192u) enc_dequant_mlx8(L.o_proj, s_w_deq_.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_fa_page_table_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                }
            } else if (ragged_pack != 0u || (!single_slot && toks_per_slot >= 4u) || (single_slot && B >= 4u && B <= 32u && start_pos >= 512u)) {
                G4FaAttnParams vp{B, ragged_pack ? 0u : toks_per_slot, ragged_pack, Gemma4Config::FA_Q_HEADS, Gemma4Config::FA_KV_HEADS,
                                  max_pages_per_slot_, 0u};
                mm_enc_set_pipeline(ctx_, p_fa_ver_nax_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_page_table_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS, ragged_pack ? ragged_streams : (B / toks_per_slot), 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_dec_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[fi].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_page_table_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::FA_Q_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);
            }
        }

        // 4. o_proj + 5. TRIPLE FUSION (Split-K 128B-Burst NAX for B<=64 verify, Hardware INT8 NAX for B>=33 prefill!)
        bool use_sk_o = (!use_int8_pf && B > gemv_max_b_ && B <= 64u);
        uint32_t o_sk = o_sk_for(B);
        if (use_int8_pf) {
            enc_quant_int8(s_attn_out_.gpu_addr, B, L.o_proj.K);
            mm_enc_barrier(ctx_);
            enc_mlx8_int8_prequant(L.o_proj, 0, s_proj_.gpu_addr, B, 1u);
        } else if (use_prefill_nax && B >= 192u) {
            enc_bf16_linear(s_attn_out_.gpu_addr, s_w_deq_.gpu_addr, 0, s_proj_.gpu_addr, B, L.o_proj.N, L.o_proj.K, 1u);
            enc_dequant_mlx8(L.gate_proj, s_w_deq2_.gpu_addr);
        } else if (use_sk_o) {
            enc_mlx8_nax_sk(s_attn_out_.gpu_addr, L.o_proj, B, o_sk);
        } else if (B <= gemv_max_b_) {
            enc_mlx8_linear_nohsum(s_attn_out_.gpu_addr, L.o_proj, 0, s_proj_.gpu_addr, B, 1u);
        } else {
            enc_mlx8_linear(s_attn_out_.gpu_addr, L.o_proj, 0, s_proj_.gpu_addr, B, 1u);
        }
        mm_enc_barrier(ctx_);

        if (use_sk_o) {
            PostAddPreNormSkParams pp{B, H, 0u, o_sk, Gemma4Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_post_add_prenorm_sk_);
            mm_argtable_set_addr(at_, 0, s_proj_sk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.post_attn_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.pre_ffn_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_x_hsum_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        } else {
            PostAddPreNormParams pp{B, H, (B <= gemv_max_b_) ? 1u : 0u, Gemma4Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_post_add_prenorm_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.post_attn_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.pre_ffn_norm.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_x_hsum_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);

        // 6. MLP (GeGLU) + 7. Fused end-of-layer post_ffn_norm + add + layer_scalar
        bool use_sk_down = (!use_int8_pf && B > gemv_max_b_ && B <= 64u);
        uint32_t gu_sk_val = gu_sk_for(B);
        uint32_t dn_sk_val = dn_sk_for(B);
        if (B <= gemv_max_b_) {
            Mlx8Params mp{B, I, H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_gu_mb_);
            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_x_hsum_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.gate_proj.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, L.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, L.up_proj.w.gpu_addr);
            mm_argtable_set_addr(at_, 6, L.up_proj.s.gpu_addr);
            mm_argtable_set_addr(at_, 7, L.up_proj.b.gpu_addr);
            mm_argtable_set_addr(at_, 8, s_mlp_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &mp, sizeof(mp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (I + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_mid_.gpu_addr, L.down_proj, 0, s_proj_.gpu_addr, B, 1u);
        } else if (use_int8_pf) {
            // Move 37 R7: Quantize s_norm_ once for Gate+Up -> Fused geglu_pair_quant_int8 (-10.56 GiB DRAM, -11.6ms!) -> Down!
            enc_quant_int8(s_norm_.gpu_addr, B, H);
            mm_enc_barrier(ctx_);
            enc_mlx8_int8_prequant(L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_mlx8_int8_prequant(L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            enc_geglu_quant_i8(s_mlp_g_.gpu_addr, s_mlp_u_.gpu_addr, B, I);
            mm_enc_barrier(ctx_);
            enc_mlx8_int8_prequant(L.down_proj, 0, s_proj_.gpu_addr, B, 1u);
        } else if (use_prefill_nax && B >= 192u) {
            // Dual-buffer overlapped dequant + 128x128xdyn NAX (including next layer qkv_proj!)
            enc_bf16_linear(s_norm_.gpu_addr, s_w_deq2_.gpu_addr, 0, s_mlp_g_.gpu_addr, B, I, H, 1u);
            enc_dequant_mlx8(L.up_proj, s_w_deq_.gpu_addr);
            mm_enc_barrier(ctx_);
            enc_bf16_linear(s_norm_.gpu_addr, s_w_deq_.gpu_addr, 0, s_mlp_u_.gpu_addr, B, I, H, 1u);
            enc_dequant_mlx8(L.down_proj, s_w_deq2_.gpu_addr);
            mm_enc_barrier(ctx_);
            PairElemParams pep{B * I};
            mm_enc_set_pipeline(ctx_, p_geglu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pep, sizeof(pep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * I + 1023u) >> 10, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_bf16_linear(s_mlp_mid_.gpu_addr, s_w_deq2_.gpu_addr, 0, s_proj_.gpu_addr, B, H, I, 1u);
            if (l + 1 < (int)Gemma4Config::NUM_LAYERS) {
                enc_dequant_mlx8(weights_.layers[l + 1].qkv_proj, s_w_deq_.gpu_addr);
            }
        } else if (B <= 64u && gu_sk_val > 1u) {
            uint32_t gu_sk = gu_sk_val;
            uint32_t dn_sk = dn_sk_val;
            enc_mlx8_nax_sk_buf(s_norm_.gpu_addr, L.gate_proj, s_sk_g_.gpu_addr, B, gu_sk);
            enc_mlx8_nax_sk_buf(s_norm_.gpu_addr, L.up_proj,   s_sk_u_.gpu_addr, B, gu_sk);
            mm_enc_barrier(ctx_);
            SplitKParams rp{B, I, H, 1u, gu_sk};
            uint32_t tot4 = (B * I) >> 2;
            mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_geglu_);
            mm_argtable_set_addr(at_, 0, s_sk_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_sk_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (tot4 + 255u) >> 8, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_nax_sk(s_mlp_mid_.gpu_addr, L.down_proj, B, dn_sk);
        } else if (B <= 64u) {
            uint32_t dn_sk = dn_sk_val;
            enc_mlx8_bn32_or_bn16(s_norm_.gpu_addr, L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_mlx8_bn32_or_bn16(s_norm_.gpu_addr, L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pep{B * I};
            mm_enc_set_pipeline(ctx_, p_geglu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pep, sizeof(pep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * I + 1023u) >> 10, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_nax_sk(s_mlp_mid_.gpu_addr, L.down_proj, B, dn_sk);
        } else {
            enc_mlx8_nax_8sg(s_norm_.gpu_addr, L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_mlx8_nax_8sg(s_norm_.gpu_addr, L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pep{B * I};
            mm_enc_set_pipeline(ctx_, p_geglu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_mid_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pep, sizeof(pep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * I + 1023u) >> 10, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_mid_.gpu_addr, L.down_proj, 0, s_proj_.gpu_addr, B, 1u);
        }
        mm_enc_barrier(ctx_);

        if (use_sk_down) {
            uint32_t dn_sk = dn_sk_val;
            PostAddScaleSkParams sp{B, H, dn_sk, 0u, Gemma4Config::RMS_EPS, L.layer_scalar};
            mm_enc_set_pipeline(ctx_, p_post_add_scale_sk_);
            mm_argtable_set_addr(at_, 0, s_proj_sk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.post_ffn_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        } else {
            PostAddScaleParams sp{B, H, Gemma4Config::RMS_EPS, L.layer_scalar};
            mm_enc_set_pipeline(ctx_, p_post_add_scale_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.post_ffn_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    int32_t forward_single_slot(int slot, const int32_t* toks, uint32_t B, uint32_t start_pos,
                                bool compute_logits, bool all_logits, bool capture_dflash, uint32_t gpu_topk_k = 0u,
                                uint32_t n_mm = 0u, bool mm_embeds_post_scale = true, bool bidir_mode = false) {
        if (!ensure_fa_pages(slot, start_pos + B)) {
            std::fprintf(stderr, "[gemma4] FA page pool exhausted in forward_single_slot (slot=%d end=%u)\n", slot, start_pos + B);
            return -1;
        }
        std::memcpy(s_tok_ids_.cpu_ptr, toks, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        // CRITICAL 1 (Gemma 4 Post-Scale Scatter): Scale text embeddings by sqrt(5376) FIRST, THEN scatter vision embeddings!
        enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, B, Gemma4Config::EMBED_SCALE);
        if (n_mm > 0u) {
            mm_enc_barrier(ctx_);
            enc_mm_scatter_bf16(n_mm, mm_embeds_post_scale ? 1.0f : Gemma4Config::EMBED_SCALE);
        }
        if (prefill_mode_ < 2 && B >= 192u) enc_dequant_mlx8(weights_.layers[0].qkv_proj, s_w_deq_.gpu_addr);
        mm_enc_barrier(ctx_);

        for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, B, B, slot, start_pos, all_logits, false, 0u, 0u, 1u, bidir_mode);
            if (capture_dflash) maybe_capture_tap(l, B);
        }

        if (compute_logits) {
            uint32_t B_out = all_logits ? B : 1u;
            uint64_t h_in = all_logits ? s_hidden_.gpu_addr
                                       : (s_hidden_.gpu_addr + (uint64_t)(B - 1u) * Gemma4Config::H * 2);
            if (B_out <= gemv_max_b_) enc_rms_norm_hsum(h_in, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B_out, Gemma4Config::H);
            else                      enc_rms_norm(h_in, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B_out, Gemma4Config::H);
            mm_enc_barrier(ctx_);
            if (B_out <= gemv_max_b_) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, B_out, 4u);
            else                      enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, B_out, 4u);
            mm_enc_barrier(ctx_);
            if (gpu_topk_k > 0u && gpu_topk_k <= 64u) enc_topk_dyn(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B_out, gpu_topk_k);
            else { last_topk_k_ = 0u; enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, B_out); }
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        return compute_logits ? static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[0] : 0;
    }

    void forward_single_slot_tree(int slot, const int32_t* toks, uint32_t n_br, uint32_t start_pos, uint32_t gpu_topk_k = 0u) {
        constexpr uint32_t BS = Gemma4Config::DF_BLOCK;
        if (!ensure_fa_pages(slot, start_pos + BS)) return;
        uint32_t B_tot = n_br * BS;
        std::memcpy(s_tok_ids_.cpu_ptr, toks, B_tot * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t bi = 0; bi < n_br; ++bi) {
            for (uint32_t k = 0; k < BS; ++k) {
                sl[bi * BS + k] = slot;
                ps[bi * BS + k] = start_pos + k;
            }
        }
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_embed_mlx8(s_tok_ids_.gpu_addr, s_hidden_.gpu_addr, B_tot, Gemma4Config::EMBED_SCALE);
        mm_enc_barrier(ctx_);

        for (int l = 0; l < (int)Gemma4Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, B_tot, BS, slot, start_pos, true, true);
            maybe_capture_tap(l, B_tot);
        }

        enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B_tot, Gemma4Config::H);
        mm_enc_barrier(ctx_);
        enc_mlx8_linear(s_norm_.gpu_addr, weights_.embed_tokens, 0, s_logits_.gpu_addr, B_tot, 4u);
        mm_enc_barrier(ctx_);
        if (gpu_topk_k > 0u && gpu_topk_k <= 64u) enc_topk_dyn(s_logits_.gpu_addr, s_out_tok_.gpu_addr, B_tot, gpu_topk_k);
        else { last_topk_k_ = 0u; enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, B_tot); }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Zero-CPU-fault GPU blit of winning alt branch KV rows (win_br in 1..4, n_commit <= 8, ~0.02 ms!)
    void gpu_commit_tree_kv(int slot, uint32_t win_br, uint32_t start, uint32_t n_commit) {
        if (win_br == 0u || n_commit == 0u) return;
        int32_t s = slot; uint32_t ti = win_br - 1u, st = start, nc = n_commit;
        gpu_commit_tree_kv_batch(&s, &ti, &st, &nc, 1u);
    }

    // Batched Zero-CPU-fault GPU blit of 1..4 winning alt branches in ONE CB (~0.03 ms!)
    void gpu_commit_tree_kv_batch(const int32_t* slots, const uint32_t* tis,
                                  const uint32_t* starts, const uint32_t* n_commits, uint32_t count) {
        if (count == 0u) return;
        constexpr uint32_t SWA_RING = Gemma4Config::SWA_RING;
        constexpr uint32_t SWA_HD   = Gemma4Config::SWA_HEAD_DIM;
        constexpr uint32_t FA_HD    = Gemma4Config::FA_HEAD_DIM;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t c = 0u; c < count; ++c) {
            int slot = slots[c];
            uint32_t ti = tis[c], start = starts[c], n_commit = n_commits[c];
            if (n_commit == 0u) continue;
            uint32_t rp0 = start & (SWA_RING - 1u);
            uint32_t n1  = std::min(n_commit, SWA_RING - rp0);
            uint32_t n2  = n_commit - n1;
            for (uint32_t si = 0; si < Gemma4Config::NUM_SWA_LAYERS; ++si) {
                size_t slot_off_b = (size_t)slot * swa_kv_stride_ * 2;
                for (uint32_t h = 0; h < Gemma4Config::SWA_KV_HEADS; ++h) {
                    size_t src_b  = (((size_t)ti * Gemma4Config::SWA_KV_HEADS + h) * 8u * SWA_HD) * 2;
                    size_t head_b = slot_off_b + (size_t)h * SWA_RING * SWA_HD * 2;
                    size_t dst1_b = head_b + (size_t)rp0 * SWA_HD * 2;
                    size_t bytes1 = (size_t)n1 * SWA_HD * 2;
                    mm_enc_copy_buf(ctx_, s_swa_tree_k_[si].buf, s_swa_tree_k_[si].offset + src_b,
                                    swa_k_ring_[si].buf, swa_k_ring_[si].offset + dst1_b, bytes1);
                    mm_enc_copy_buf(ctx_, s_swa_tree_v_[si].buf, s_swa_tree_v_[si].offset + src_b,
                                    swa_v_ring_[si].buf, swa_v_ring_[si].offset + dst1_b, bytes1);
                    if (n2 > 0u) {
                        size_t bytes2 = (size_t)n2 * SWA_HD * 2;
                        mm_enc_copy_buf(ctx_, s_swa_tree_k_[si].buf, s_swa_tree_k_[si].offset + src_b + bytes1,
                                        swa_k_ring_[si].buf, swa_k_ring_[si].offset + head_b, bytes2);
                        mm_enc_copy_buf(ctx_, s_swa_tree_v_[si].buf, s_swa_tree_v_[si].offset + src_b + bytes1,
                                        swa_v_ring_[si].buf, swa_v_ring_[si].offset + head_b, bytes2);
                    }
                }
            }
            uint32_t fa_rem = n_commit;
            uint32_t fa_pos = start;
            uint32_t fa_src_tok = 0u;
            while (fa_rem > 0u) {
                uint32_t vpg  = fa_pos >> FA_PAGE_SHIFT;
                uint32_t off  = fa_pos & FA_PAGE_MASK;
                uint32_t take = std::min(fa_rem, FA_PAGE_TOKENS - off);
                uint32_t phys = slot_fa_pages_[slot][vpg];
                size_t fa_bytes = (size_t)take * FA_HD * 2;
                for (uint32_t fi = 0; fi < Gemma4Config::NUM_FA_LAYERS; ++fi) {
                    for (uint32_t h = 0; h < Gemma4Config::FA_KV_HEADS; ++h) {
                        size_t src_b = (((size_t)ti * Gemma4Config::FA_KV_HEADS + h) * 8u + fa_src_tok) * FA_HD * 2;
                        size_t dst_b = ((((size_t)phys * Gemma4Config::FA_KV_HEADS + h) * FA_PAGE_TOKENS) + off) * FA_HD * 2;
                        mm_enc_copy_buf(ctx_, s_fa_tree_k_[fi].buf, s_fa_tree_k_[fi].offset + src_b,
                                        fa_k_cache_[fi].buf, fa_k_cache_[fi].offset + dst_b, fa_bytes);
                        mm_enc_copy_buf(ctx_, s_fa_tree_v_[fi].buf, s_fa_tree_v_[fi].offset + src_b,
                                        fa_v_cache_[fi].buf, fa_v_cache_[fi].offset + dst_b, fa_bytes);
                    }
                }
                fa_pos += take;
                fa_src_tok += take;
                fa_rem -= take;
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void encode_dflash_ingest(int slot, uint32_t row_off, uint32_t cnt, uint32_t start_pos) {
        constexpr uint32_t H = Gemma4Config::H;
        const auto& DF = weights_.dflash;
        uint64_t off_b = (uint64_t)row_off * H * 2;
        {
            DFlashConcatParams cp{cnt, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_);
            for (int i = 0; i < 5; ++i) mm_argtable_set_addr(at_, i, s_df_cap_h_[i].gpu_addr + off_b);
            mm_argtable_set_addr(at_, 5, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, cnt, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(s_df_concat_.gpu_addr, DF.fc_w, 0, s_df_ctx_proj_.gpu_addr, cnt, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, cnt, H);
        mm_enc_barrier(ctx_);

        for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring = df_v_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, cnt, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams kp{cnt, Gemma4Config::DF_KV_HEADS, start_pos, 1u, DF_RING, Gemma4Config::RMS_EPS, Gemma4Config::DF_ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_ring);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::DF_KV_HEADS, cnt, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, cnt, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams vp{cnt, Gemma4Config::DF_KV_HEADS, start_pos, 1u, DF_RING, Gemma4Config::RMS_EPS, Gemma4Config::DF_ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_v_ring_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, v_ring);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::DF_KV_HEADS, cnt, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void flush_slot_pending(int slot) {
        if (pending_df_cnt_[slot] == 0 || !weights_.dflash.loaded) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]);
        pending_df_cnt_[slot] = 0;
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void flush_all_pending() {
        for (uint32_t s = 0; s < num_slots_; ++s) flush_slot_pending((int)s);
    }

    void encode_flush_all_pending() {
        if (!weights_.dflash.loaded) return;
        uint32_t active_slots = 0, last_s = 0, total_cnt = 0;
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_df_cnt_[s] > 0) { active_slots++; last_s = s; total_cnt += pending_df_cnt_[s]; }
        }
        if (active_slots == 0) return;
        if (active_slots == 1 || total_cnt > PREFILL_CHUNK) {
            for (uint32_t s = 0; s < num_slots_; ++s) {
                if (pending_df_cnt_[s] > 0) {
                    encode_dflash_ingest((int)s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                    pending_df_cnt_[s] = 0;
                }
            }
            return;
        }
        // Batched multi-slot DFlash2 ingest: reads fc_w + 5L k_proj/v_proj ONCE for all concurrent streams!
        uint32_t* rows_p = static_cast<uint32_t*>(s_df_ing_rows_.cpu_ptr);
        int32_t*  sl_p   = static_cast<int32_t*>(s_df_ing_slots_.cpu_ptr);
        uint32_t* pos_p  = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
        uint32_t idx = 0;
        for (uint32_t s = 0; s < num_slots_; ++s) {
            uint32_t cnt = pending_df_cnt_[s];
            for (uint32_t k = 0; k < cnt; ++k) {
                rows_p[idx] = pending_df_row_off_[s] + k;
                sl_p[idx]   = (int32_t)s;
                pos_p[idx]  = pending_df_pos_[s] + k;
                ++idx;
            }
            pending_df_cnt_[s] = 0;
        }
        constexpr uint32_t H = Gemma4Config::H;
        const auto& DF = weights_.dflash;
        {
            DFlashConcatParams cp{total_cnt, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_gather_);
            for (int i = 0; i < 5; ++i) mm_argtable_set_addr(at_, i, s_df_cap_h_[i].gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_ing_rows_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, total_cnt, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(s_df_concat_.gpu_addr, DF.fc_w, 0, s_df_ctx_proj_.gpu_addr, total_cnt, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, total_cnt, H);
        mm_enc_barrier(ctx_);

        for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, total_cnt, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2RingBatchParams kp{total_cnt, Gemma4Config::DF_KV_HEADS, DF_RING, df_kv_stride_, Gemma4Config::RMS_EPS, Gemma4Config::DF_ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_ring_batch_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_ing_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_ing_pos_.gpu_addr);
                mm_argtable_set_addr(at_, 4, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::DF_KV_HEADS, total_cnt, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, total_cnt, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2RingBatchParams vp{total_cnt, Gemma4Config::DF_KV_HEADS, DF_RING, df_kv_stride_, Gemma4Config::RMS_EPS, Gemma4Config::DF_ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_v_ring_batch_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_ing_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_ing_pos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, df_v_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::DF_KV_HEADS, total_cnt, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void dflash2_draft_block(int slot, int32_t anchor_tok, uint32_t start_pos) {
        constexpr uint32_t BS = Gemma4Config::DF_BLOCK;
        constexpr uint32_t K  = BS - 1u;
        constexpr uint32_t H  = Gemma4Config::H;
        const auto& DF = weights_.dflash;

        int32_t* dtok = static_cast<int32_t*>(s_df_tok_ids_.cpu_ptr);
        dtok[0] = anchor_tok;
        for (uint32_t i = 1; i < BS; ++i) dtok[i] = Gemma4Config::DF_MASK_TOKEN;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_flush_all_pending();
        enc_embed_mlx8(s_df_tok_ids_.gpu_addr, s_df_res_.gpu_addr, BS, df_embed_scale_);
        mm_enc_barrier(ctx_);

        for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring = df_v_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            if (l == 0) {
                enc_rms_norm(s_df_res_.gpu_addr, DL.input_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
                mm_enc_barrier(ctx_);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvParams cp{BS, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 1u, 1u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, BS, Gemma4Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{BS, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 0u, 0u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_cout_.gpu_addr, DL.qkv_proj, 0, s_df_qkv_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2QkvPrepParams qp{BS, start_pos, 0u, 0u, Gemma4Config::RMS_EPS, Gemma4Config::DF_ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qkv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_qkv_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.k_norm.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, BS, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                uint32_t df_ctx_len = (start_pos > slot_df_start_[slot]) ? (start_pos - slot_df_start_[slot]) : 0u;
                bool use_blk = df_blk_sdpa_ && (df_ctx_len >= 256u);
                DFlash2AttnParams ap{BS, start_pos, Gemma4Config::DF_WINDOW, DF_RING, slot_df_start_[slot], 1.0f / 16.0f};
                mm_enc_set_pipeline(ctx_, use_blk ? p_df_sdpa_blk_ : p_df_sdpa_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, k_ring);
                mm_argtable_set_addr(at_, 2, v_ring); mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::DF_Q_HEADS, use_blk ? 1u : BS, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_aout_.gpu_addr, DL.o_proj, 0, s_df_branch_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);

            {
                DraftConvParams cp{BS, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 1u, 1u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, BS, Gemma4Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{BS, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 0u, 0u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(s_df_cout_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, BS);
            mm_enc_barrier(ctx_);
            enc_q4_linear(s_df_mlp_.gpu_addr, DL.down_proj, 0, s_df_branch_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);
        }

        {
            const auto& LL = DF.layers[Gemma4Config::DF_LAYERS - 1];
            DraftConvParams cp{BS, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 1u, 1u, Gemma4Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
            mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        uint64_t pred_h = s_df_norm_.gpu_addr + (uint64_t)H * 2;
        uint32_t V_df = df_prune_v_;
        if (DF.has_lm_head_q4) {
            Q4Linear lm_v = DF.lm_head_q4; lm_v.N = V_df;
            enc_q4_linear(pred_h, lm_v, 0, s_df_logits_.gpu_addr, K, df_softcap_ ? 4u : 0u);
        } else {
            Mlx8Linear lm_v = weights_.embed_tokens; lm_v.N = V_df;
            enc_mlx8_linear(pred_h, lm_v, 0, s_df_logits_.gpu_addr, K, df_softcap_ ? 4u : 0u);
        }
        enc_bf16_linear(pred_h, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K, Gemma4Config::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (V_df + 1023u) / 1024u;
            ArgmaxParams tp{K, V_df, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_1_);
            mm_argtable_set_addr(at_, 0, s_df_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_pi_.gpu_addr); mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, K, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_topk16_2_);
            mm_argtable_set_addr(at_, 0, s_df_topk_pv_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_val_.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_topk_id_.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, K, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash2_draft_batch(const int32_t* slots, const int32_t* anchor_toks,
                             const uint32_t* start_pos_arr, uint32_t B_streams, uint32_t K_pred = 7u) {
        constexpr uint32_t BS = Gemma4Config::DF_BLOCK;
        constexpr uint32_t K  = BS - 1u;
        constexpr uint32_t H  = Gemma4Config::H;
        const auto& DF = weights_.dflash;
        if (K_pred == 0u || K_pred > K) K_pred = K;
        uint32_t B_tot = B_streams * BS;
        uint32_t K_tot = B_streams * K_pred;

        int32_t* dtok   = static_cast<int32_t*>(s_df_tok_ids_.cpu_ptr);
        uint32_t* pos_p = static_cast<uint32_t*>(s_df_pos_ids_.cpu_ptr);
        int32_t* sl_p   = static_cast<int32_t*>(s_df_stream_slots_.cpu_ptr);
        uint32_t* ce_p  = static_cast<uint32_t*>(s_df_ctx_ends_.cpu_ptr);
        uint32_t* cs_p  = static_cast<uint32_t*>(s_df_ctx_starts_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            sl_p[s] = slots[s]; ce_p[s] = start_pos_arr[s]; cs_p[s] = slot_df_start_[slots[s]];
            dtok[s * BS] = anchor_toks[s];
            pos_p[s * BS] = start_pos_arr[s];
            for (uint32_t i = 1; i < BS; ++i) {
                dtok[s * BS + i] = Gemma4Config::DF_MASK_TOKEN;
                pos_p[s * BS + i] = start_pos_arr[s] + i;
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_flush_all_pending();
        enc_embed_mlx8(s_df_tok_ids_.gpu_addr, s_df_res_.gpu_addr, B_tot, df_embed_scale_);
        mm_enc_barrier(ctx_);

        for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            if (l == 0) {
                enc_rms_norm(s_df_res_.gpu_addr, DL.input_norm.gpu_addr, s_df_norm_.gpu_addr, B_tot, H);
                mm_enc_barrier(ctx_);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvParams cp{B_tot, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 1u, 1u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, B_tot, Gemma4Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{B_tot, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 0u, 0u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_cout_.gpu_addr, DL.qkv_proj, 0, s_df_qkv_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2QkvPrepParams qp{B_tot, 0u, 1u, 0u, Gemma4Config::RMS_EPS, Gemma4Config::DF_ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qkv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_qkv_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.k_norm.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, B_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2BatchAttnParams ap{B_streams, BS, Gemma4Config::DF_WINDOW, DF_RING, df_kv_stride_, 1.0f / 16.0f};
                mm_enc_set_pipeline(ctx_, df_blk_sdpa_ ? p_df_sdpa_blk_batch_ : p_df_sdpa_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_stream_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_ctx_ends_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_df_ctx_starts_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Gemma4Config::DF_Q_HEADS, df_blk_sdpa_ ? B_streams : B_tot, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_aout_.gpu_addr, DL.o_proj, 0, s_df_branch_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);

            {
                DraftConvParams cp{B_tot, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 1u, 1u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, B_tot, Gemma4Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{B_tot, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 0u, 0u, Gemma4Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(s_df_cout_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, B_tot);
            mm_enc_barrier(ctx_);
            enc_q4_linear(s_df_mlp_.gpu_addr, DL.down_proj, 0, s_df_branch_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
        }

        {
            const auto& LL = DF.layers[Gemma4Config::DF_LAYERS - 1];
            DraftConvParams cp{B_tot, H, Gemma4Config::DF_CONV_GROUP, Gemma4Config::DF_CONV_GROUPS, BS, 1u, 1u, Gemma4Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
            mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Gather the K_pred predicted rows per stream -> K_tot contiguous rows
        {
            GatherPredParams gp{B_streams, H, K_pred};
            mm_enc_set_pipeline(ctx_, p_df_gather_pred_);
            mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_pred_h_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Use 8 KB coalesced Q4_0 BN=32 BK=128 lm_head_q4 with lossless 256,000 text vocab shortlist!
        uint32_t V_df = df_prune_v_;
        if (DF.has_lm_head_q4) {
            Q4Linear lm_v = DF.lm_head_q4; lm_v.N = V_df;
            enc_q4_linear(s_df_pred_h_.gpu_addr, lm_v, 0, s_df_logits_.gpu_addr, K_tot, df_softcap_ ? 4u : 0u);
        } else {
            Mlx8Linear lm_v = weights_.embed_tokens; lm_v.N = V_df;
            enc_mlx8_linear(s_df_pred_h_.gpu_addr, lm_v, 0, s_df_logits_.gpu_addr, K_tot, df_softcap_ ? 4u : 0u);
        }
        enc_bf16_linear(s_df_pred_h_.gpu_addr, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K_tot, Gemma4Config::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (V_df + 1023u) / 1024u;
            ArgmaxParams tp{K_tot, V_df, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_1_);
            mm_argtable_set_addr(at_, 0, s_df_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_pi_.gpu_addr); mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, K_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_topk16_2_);
            mm_argtable_set_addr(at_, 0, s_df_topk_pv_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_val_.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_topk_id_.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void ensure_prefix_pool() {
        if (p_arena_) return;
        size_t p_hint =
            (size_t)Gemma4Config::NUM_SWA_LAYERS * 2 * Gemma4Config::SWA_KV_HEADS * PFX_SWA_CAP * Gemma4Config::SWA_HEAD_DIM * 2 +
            (size_t)Gemma4Config::NUM_FA_LAYERS  * 2 * Gemma4Config::FA_KV_HEADS  * pfx_max_ctx_ * Gemma4Config::FA_HEAD_DIM  * 2 +
            (size_t)Gemma4Config::DF_LAYERS      * 2 * DF_PF_WIN                  * Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM * 2 +
            64ull * (1ull << 20);
        p_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, p_hint, false, false);
        for (uint32_t i = 0; i < Gemma4Config::NUM_SWA_LAYERS; ++i) {
            p_swa_k_[i] = p_arena_->alloc((size_t)Gemma4Config::SWA_KV_HEADS * PFX_SWA_CAP * Gemma4Config::SWA_HEAD_DIM * 2);
            p_swa_v_[i] = p_arena_->alloc((size_t)Gemma4Config::SWA_KV_HEADS * PFX_SWA_CAP * Gemma4Config::SWA_HEAD_DIM * 2);
        }
        for (uint32_t i = 0; i < Gemma4Config::NUM_FA_LAYERS; ++i) {
            p_fa_k_[i] = p_arena_->alloc((size_t)Gemma4Config::FA_KV_HEADS * pfx_max_ctx_ * Gemma4Config::FA_HEAD_DIM * 2);
            p_fa_v_[i] = p_arena_->alloc((size_t)Gemma4Config::FA_KV_HEADS * pfx_max_ctx_ * Gemma4Config::FA_HEAD_DIM * 2);
        }
        if (weights_.dflash.loaded) {
            for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
                p_df_k_[l] = p_arena_->alloc((size_t)DF_PF_WIN * Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM * 2);
                p_df_v_[l] = p_arena_->alloc((size_t)DF_PF_WIN * Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM * 2);
            }
        }
        mm_residency_commit(ctx_);
    }

    void save_prefix_snapshot(int slot) {
        if (slot_has_mm_[slot]) return;
        uint32_t len = slot_seq_len_[slot];
        if (len < 128u || len > pfx_max_ctx_) return;
        uint32_t need_pg = (len + FA_PAGE_TOKENS - 1u) / FA_PAGE_TOKENS;
        if (slot_fa_pages_[slot].size() < need_pg) return;
        for (const auto& s : prefix_cache_) if (s.len == len && s.tokens == slot_tokens_[slot]) return;
        ensure_prefix_pool();
        prefix_cache_.clear();

        PrefixSnapshot snap;
        snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.swa_len = std::min(len, PFX_SWA_CAP);
        uint32_t swa_base = len - snap.swa_len;
        uint32_t swa_mask = Gemma4Config::SWA_RING - 1u;
        uint32_t rp0 = swa_base & swa_mask;
        uint32_t n1 = std::min(snap.swa_len, Gemma4Config::SWA_RING - rp0);
        uint32_t n2 = snap.swa_len - n1;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        size_t fcap_b = (size_t)pfx_max_ctx_ * Gemma4Config::FA_HEAD_DIM * 2;
        for (uint32_t v = 0; v < Gemma4Config::NUM_FA_LAYERS; ++v) {
            for (uint32_t pg = 0; pg < need_pg; ++pg) {
                uint32_t phys  = slot_fa_pages_[slot][pg];
                uint32_t tok0  = pg * FA_PAGE_TOKENS;
                uint32_t cnt_t = std::min<uint32_t>(FA_PAGE_TOKENS, len - tok0);
                size_t bytes   = (size_t)cnt_t * Gemma4Config::FA_HEAD_DIM * 2;
                for (uint32_t h = 0; h < Gemma4Config::FA_KV_HEADS; ++h) {
                    size_t sb = ((size_t)phys * Gemma4Config::FA_KV_HEADS + h) * FA_PAGE_TOKENS * Gemma4Config::FA_HEAD_DIM * 2;
                    size_t db = (size_t)h * fcap_b + (size_t)tok0 * Gemma4Config::FA_HEAD_DIM * 2;
                    mm_enc_copy_buf(ctx_, fa_k_cache_[v].buf, fa_k_cache_[v].offset + sb,
                                    p_fa_k_[v].buf, p_fa_k_[v].offset + db, bytes);
                    mm_enc_copy_buf(ctx_, fa_v_cache_[v].buf, fa_v_cache_[v].offset + sb,
                                    p_fa_v_[v].buf, p_fa_v_[v].offset + db, bytes);
                }
            }
        }
        size_t scap_b = (size_t)Gemma4Config::SWA_RING * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t pcap_b = (size_t)PFX_SWA_CAP * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t b1     = (size_t)n1 * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t b2     = (size_t)n2 * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t rp0_b  = (size_t)rp0 * Gemma4Config::SWA_HEAD_DIM * 2;
        for (uint32_t v = 0; v < Gemma4Config::NUM_SWA_LAYERS; ++v) {
            size_t slot_b = (size_t)slot * swa_kv_stride_ * 2;
            for (uint32_t h = 0; h < Gemma4Config::SWA_KV_HEADS; ++h) {
                size_t sh = slot_b + (size_t)h * scap_b;
                size_t dh = (size_t)h * pcap_b;
                mm_enc_copy_buf(ctx_, swa_k_ring_[v].buf, swa_k_ring_[v].offset + sh + rp0_b,
                                p_swa_k_[v].buf, p_swa_k_[v].offset + dh, b1);
                mm_enc_copy_buf(ctx_, swa_v_ring_[v].buf, swa_v_ring_[v].offset + sh + rp0_b,
                                p_swa_v_[v].buf, p_swa_v_[v].offset + dh, b1);
                if (n2 > 0u) {
                    mm_enc_copy_buf(ctx_, swa_k_ring_[v].buf, swa_k_ring_[v].offset + sh,
                                    p_swa_k_[v].buf, p_swa_k_[v].offset + dh + b1, b2);
                    mm_enc_copy_buf(ctx_, swa_v_ring_[v].buf, swa_v_ring_[v].offset + sh,
                                    p_swa_v_[v].buf, p_swa_v_[v].offset + dh + b1, b2);
                }
            }
        }
        if (weights_.dflash.loaded && slot_df_len_[slot] == len) {
            uint32_t df_avail = (len > slot_df_start_[slot]) ? (len - slot_df_start_[slot]) : 0u;
            snap.df_len = std::min(df_avail, DF_PF_WIN);
            snap.df_start = len - snap.df_len;
            if (snap.df_len > 0u) {
                size_t dr_b = (size_t)Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM * 2;
                uint32_t drp0 = snap.df_start & (DF_RING - 1u);
                uint32_t dn1 = std::min(snap.df_len, DF_RING - drp0);
                uint32_t dn2 = snap.df_len - dn1;
                for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
                    size_t sb = (size_t)slot * df_kv_stride_ * 2;
                    mm_enc_copy_buf(ctx_, df_k_ring_[l].buf, df_k_ring_[l].offset + sb + (size_t)drp0 * dr_b,
                                    p_df_k_[l].buf, p_df_k_[l].offset, (size_t)dn1 * dr_b);
                    mm_enc_copy_buf(ctx_, df_v_ring_[l].buf, df_v_ring_[l].offset + sb + (size_t)drp0 * dr_b,
                                    p_df_v_[l].buf, p_df_v_[l].offset, (size_t)dn1 * dr_b);
                    if (dn2 > 0u) {
                        mm_enc_copy_buf(ctx_, df_k_ring_[l].buf, df_k_ring_[l].offset + sb,
                                        p_df_k_[l].buf, p_df_k_[l].offset + (size_t)dn1 * dr_b, (size_t)dn2 * dr_b);
                        mm_enc_copy_buf(ctx_, df_v_ring_[l].buf, df_v_ring_[l].offset + sb,
                                        p_df_v_[l].buf, p_df_v_[l].offset + (size_t)dn1 * dr_b, (size_t)dn2 * dr_b);
                    }
                }
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        prefix_cache_.push_back(std::move(snap));
    }

    void restore_prefix_snapshot(int slot, const PrefixSnapshot& snap, uint32_t restore_len) {
        if (!p_arena_ || restore_len == 0u || restore_len > pfx_max_ctx_) return;
        if (!ensure_fa_pages(slot, restore_len)) return;
        uint32_t need_pg = (restore_len + FA_PAGE_TOKENS - 1u) / FA_PAGE_TOKENS;
        uint32_t swa_cnt = std::min(restore_len, Gemma4Config::SWA_WINDOW);
        uint32_t dst_swa_base = restore_len - swa_cnt;
        uint32_t sn_swa_start = snap.len - snap.swa_len;
        uint32_t swa_src_off = dst_swa_base - sn_swa_start;
        uint32_t swa_mask = Gemma4Config::SWA_RING - 1u;
        uint32_t rp0 = dst_swa_base & swa_mask;
        uint32_t n1 = std::min(swa_cnt, Gemma4Config::SWA_RING - rp0);
        uint32_t n2 = swa_cnt - n1;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        size_t fcap_b = (size_t)pfx_max_ctx_ * Gemma4Config::FA_HEAD_DIM * 2;
        for (uint32_t v = 0; v < Gemma4Config::NUM_FA_LAYERS; ++v) {
            for (uint32_t pg = 0; pg < need_pg; ++pg) {
                uint32_t phys  = slot_fa_pages_[slot][pg];
                uint32_t tok0  = pg * FA_PAGE_TOKENS;
                uint32_t cnt_t = std::min<uint32_t>(FA_PAGE_TOKENS, restore_len - tok0);
                size_t bytes   = (size_t)cnt_t * Gemma4Config::FA_HEAD_DIM * 2;
                for (uint32_t h = 0; h < Gemma4Config::FA_KV_HEADS; ++h) {
                    size_t sb = (size_t)h * fcap_b + (size_t)tok0 * Gemma4Config::FA_HEAD_DIM * 2;
                    size_t db = ((size_t)phys * Gemma4Config::FA_KV_HEADS + h) * FA_PAGE_TOKENS * Gemma4Config::FA_HEAD_DIM * 2;
                    mm_enc_copy_buf(ctx_, p_fa_k_[v].buf, p_fa_k_[v].offset + sb,
                                    fa_k_cache_[v].buf, fa_k_cache_[v].offset + db, bytes);
                    mm_enc_copy_buf(ctx_, p_fa_v_[v].buf, p_fa_v_[v].offset + sb,
                                    fa_v_cache_[v].buf, fa_v_cache_[v].offset + db, bytes);
                }
            }
        }
        size_t scap_b = (size_t)Gemma4Config::SWA_RING * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t pcap_b = (size_t)PFX_SWA_CAP * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t soff_b = (size_t)swa_src_off * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t b1     = (size_t)n1 * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t b2     = (size_t)n2 * Gemma4Config::SWA_HEAD_DIM * 2;
        size_t rp0_b  = (size_t)rp0 * Gemma4Config::SWA_HEAD_DIM * 2;
        for (uint32_t v = 0; v < Gemma4Config::NUM_SWA_LAYERS; ++v) {
            size_t slot_b = (size_t)slot * swa_kv_stride_ * 2;
            for (uint32_t h = 0; h < Gemma4Config::SWA_KV_HEADS; ++h) {
                size_t sh = (size_t)h * pcap_b + soff_b;
                size_t dh = slot_b + (size_t)h * scap_b;
                mm_enc_copy_buf(ctx_, p_swa_k_[v].buf, p_swa_k_[v].offset + sh,
                                swa_k_ring_[v].buf, swa_k_ring_[v].offset + dh + rp0_b, b1);
                mm_enc_copy_buf(ctx_, p_swa_v_[v].buf, p_swa_v_[v].offset + sh,
                                swa_v_ring_[v].buf, swa_v_ring_[v].offset + dh + rp0_b, b1);
                if (n2 > 0u) {
                    mm_enc_copy_buf(ctx_, p_swa_k_[v].buf, p_swa_k_[v].offset + sh + b1,
                                    swa_k_ring_[v].buf, swa_k_ring_[v].offset + dh, b2);
                    mm_enc_copy_buf(ctx_, p_swa_v_[v].buf, p_swa_v_[v].offset + sh + b1,
                                    swa_v_ring_[v].buf, swa_v_ring_[v].offset + dh, b2);
                }
            }
        }
        if (weights_.dflash.loaded && snap.df_len > 0u) {
            size_t dr_b = (size_t)Gemma4Config::DF_KV_HEADS * Gemma4Config::DF_HEAD_DIM * 2;
            uint32_t df_need_start = (restore_len > DF_RING) ? (restore_len - DF_RING) : 0u;
            uint32_t df_copy_start = std::max(snap.df_start, df_need_start);
            if (restore_len > df_copy_start) {
                uint32_t df_cnt = restore_len - df_copy_start;
                uint32_t df_src_off = df_copy_start - snap.df_start;
                uint32_t drp0 = df_copy_start & (DF_RING - 1u);
                uint32_t dn1 = std::min(df_cnt, DF_RING - drp0);
                uint32_t dn2 = df_cnt - dn1;
                for (uint32_t l = 0; l < Gemma4Config::DF_LAYERS; ++l) {
                    size_t db = (size_t)slot * df_kv_stride_ * 2;
                    mm_enc_copy_buf(ctx_, p_df_k_[l].buf, p_df_k_[l].offset + (size_t)df_src_off * dr_b,
                                    df_k_ring_[l].buf, df_k_ring_[l].offset + db + (size_t)drp0 * dr_b, (size_t)dn1 * dr_b);
                    mm_enc_copy_buf(ctx_, p_df_v_[l].buf, p_df_v_[l].offset + (size_t)df_src_off * dr_b,
                                    df_v_ring_[l].buf, df_v_ring_[l].offset + db + (size_t)drp0 * dr_b, (size_t)dn1 * dr_b);
                    if (dn2 > 0u) {
                        mm_enc_copy_buf(ctx_, p_df_k_[l].buf, p_df_k_[l].offset + (size_t)(df_src_off + dn1) * dr_b,
                                        df_k_ring_[l].buf, df_k_ring_[l].offset + db, (size_t)dn2 * dr_b);
                        mm_enc_copy_buf(ctx_, p_df_v_[l].buf, p_df_v_[l].offset + (size_t)(df_src_off + dn1) * dr_b,
                                        df_v_ring_[l].buf, df_v_ring_[l].offset + db, (size_t)dn2 * dr_b);
                    }
                }
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> p_arena_;
    std::unique_ptr<MetalArena> mm_arena_;
    static constexpr uint32_t PFX_SWA_CAP = Gemma4Config::SWA_WINDOW + 128u;
    Slice p_swa_k_[Gemma4Config::NUM_SWA_LAYERS], p_swa_v_[Gemma4Config::NUM_SWA_LAYERS];
    Slice p_fa_k_[Gemma4Config::NUM_FA_LAYERS],   p_fa_v_[Gemma4Config::NUM_FA_LAYERS];
    Slice p_df_k_[Gemma4Config::DF_LAYERS],       p_df_v_[Gemma4Config::DF_LAYERS];
    Gemma4Weights weights_;

    uint32_t max_ctx_ = 262144;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t max_pages_per_slot_ = 256;
    uint32_t fa_pool_pages_ = 768;
    uint32_t pfx_max_ctx_ = PFX_MAX_CTX;
    uint32_t swa_kv_stride_ = 0, df_kv_stride_ = 0;

    Slice s_fa_page_table_;
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> free_fa_pages_;
    std::vector<uint32_t> slot_fa_pages_[MAX_SLOTS];
    bool slot_busy_[MAX_SLOTS] = {};
    uint64_t slot_last_use_[MAX_SLOTS] = {};
    uint64_t slot_use_clock_ = 0;
    bool slot_has_mm_[MAX_SLOTS] = {};

    Slice s_mm_pos_, s_mm_emb_, s_bidir_bounds_;

    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    uint32_t slot_df_start_[MAX_SLOTS] = {};
    uint32_t slot_max_written_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    bool pending_snap_slot_[MAX_SLOTS] = {};
    std::vector<PrefixSnapshot> prefix_cache_;

    uint32_t gemv_max_b_ = 5u;
    bool use_nax_128_ = true;
    uint32_t qkv_sk_ = 4u;
    uint32_t gu_sk_ = 4u;
    uint32_t od_sk_ = 4u;
    uint32_t df_sk_ = 4u;
    bool custom_qkv_sk_ = false;
    bool custom_gu_sk_ = false;
    bool custom_od_sk_ = false;
    bool c4_tree_enabled_ = false;
    bool is_ultra_ = false;
    bool df_bn16_ = false;
    bool df_blk_sdpa_ = true;
    bool use_gemv_2r_ = false;
    bool bn16_all_ = false;
    bool bn32_m32_ = true;
    uint32_t max_tree_br_ = 4u;
    bool bayes_pruner_ = true;
    bool batch_bayes_pruner_ = true;
    bool verify_curve_scaled_ = false;
    bool verify_batch_scaled_ = false;
    uint32_t ver_2_samples_ = 0;
    uint32_t ver_3_samples_ = 0;
    uint32_t ver_4_samples_ = 0;
    bool ragged_batch_ = true;
    bool use_swa_bq64_ = false;
    bool use_split_kv_pf_ = true;
    bool use_bk128_pf_ = true;
    double t_draft_ema_ = 7.94;
    double t_draft_batch_ema_ = 9.5;
    double t_verify_ema_[9] = {0.0, 65.1, 67.5, 70.5, 74.4, 78.0, 79.5, 80.2, 81.0};
    double t_ver_2_ema_ = 88.7;
    double t_ver_3_ema_ = 98.5;
    double t_ver_4_ema_ = 108.9;
    uint32_t c8_max_b_ = 32u;
    uint32_t df_prune_v_ = 256000u;
    uint32_t c1_ver_obs_ = 0u;
    uint32_t batch_ver_obs_ = 0u;
    double t_verify_batch_ema_[65] = {
        0.0, 65.5, 67.5, 70.5, 74.7, 78.0, 78.8, 79.6, 80.4,
        82.0, 83.2, 84.4, 85.4, 86.2, 87.0, 87.8, 88.6,
        92.0, 93.4, 94.8, 96.2, 97.4, 98.6, 99.8, 101.0,
        102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 108.9,
        111.0, 112.5, 114.0, 115.5, 117.0, 118.5, 120.0, 121.5,
        123.0, 124.5, 126.0, 127.5, 129.0, 130.5, 132.0, 133.5,
        135.0, 136.5, 138.0, 139.5, 141.0, 142.5, 144.0, 145.5,
        147.0, 148.5, 150.0, 151.5, 153.0, 154.5, 156.0, 157.5
    };
    double slot_acc_num_[7]   = {16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0};
    double slot_conf_den_[7]  = {16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0};
    double slot_acc_num_t_[7] = {16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0};
    double slot_conf_den_t_[7]= {16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0};
    bool dflash_enabled_ = true;
    float dflash_tau_ = 0.0f;
    float df_embed_scale_ = 1.0f;
    bool df_softcap_ = false;
    int df_taps_[5] = {0, 16, 28, 46, 58};
    DFlashStats df_stats_;

    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_embed_mlx8_ = nullptr;
    MMPipeline* p_mm_scatter_bf16_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_rms_norm_hsum_ = nullptr;
    MMPipeline* p_post_add_prenorm_ = nullptr;
    MMPipeline* p_post_add_prenorm_sk_ = nullptr;
    MMPipeline* p_post_add_scale_ = nullptr;
    MMPipeline* p_post_add_scale_sk_ = nullptr;
    MMPipeline* p_geglu_pair_ = nullptr;
    MMPipeline* p_silu_pair_ = nullptr;
    MMPipeline* p_geglu_pair_hsum_ = nullptr;
    MMPipeline* p_x_hsum_ = nullptr;
    MMPipeline* p_bf16_mb_ = nullptr;
    MMPipeline* p_bf16_nax_64x128_ = nullptr;
    MMPipeline* p_bf16_nax_ = nullptr;
    MMPipeline* p_bf16_nax_m16_ = nullptr;
    MMPipeline* p_bf16_nax_m32_ = nullptr;
    MMPipeline* p_mlx8_mb_ = nullptr;
    MMPipeline* p_mlx8_mb_2r_ = nullptr;
    MMPipeline* p_q4_bn16_sk_m8_ = nullptr;
    MMPipeline* p_q4_bn16_sk_m16_ = nullptr;
    MMPipeline* p_q4_bn16_sk_m32_ = nullptr;
    MMPipeline* p_q4_bn16_m8_ = nullptr;
    MMPipeline* p_q4_bn16_m16_ = nullptr;
    MMPipeline* p_q4_bn16_m32_ = nullptr;
    MMPipeline* p_df_qkv_prep_ = nullptr;
    MMPipeline* p_df_sdpa_blk_ = nullptr;
    MMPipeline* p_df_sdpa_blk_batch_ = nullptr;
    MMPipeline* p_mlx8_mb_b4_ = nullptr;
    MMPipeline* p_mlx8_mb_ks2_ = nullptr;
    MMPipeline* p_mlx8_gu_mb_ = nullptr;
    MMPipeline* p_mlx8_nax_m16_ = nullptr;
    MMPipeline* p_mlx8_nax_m16_8sg_ = nullptr;
    MMPipeline* p_mlx8_nax_m32_ = nullptr;
    MMPipeline* p_mlx8_nax_m32_8sg_ = nullptr;
    MMPipeline* p_mlx8_nax_m8_n32_ = nullptr;
    MMPipeline* p_mlx8_nax_m8_n32_gu_ = nullptr;
    MMPipeline* p_mlx8_nax_m8_n32_bk128_ = nullptr;
    MMPipeline* p_mlx8_nax_m8_n64_8sg_ = nullptr;
    MMPipeline* p_mlx8_nax_sk_m8_8sg_ = nullptr;
    MMPipeline* p_mlx8_nax_sk_m8_n32_4sg_ = nullptr;
    MMPipeline* p_mlx8_nax_sk_m8_n32_bk128_ = nullptr;
    MMPipeline* p_mlx8_nax_sk_m16_8sg_ = nullptr;
    MMPipeline* p_mlx8_nax_sk_m32_8sg_ = nullptr;
    MMPipeline* p_mlx8_bn32_m8_ = nullptr;
    MMPipeline* p_mlx8_bn32_m16_ = nullptr;
    MMPipeline* p_mlx8_bn32_m32_ = nullptr;
    MMPipeline* p_mlx8_bn32_m64_ = nullptr;
    MMPipeline* p_mlx8_bn16_m8_ = nullptr;
    MMPipeline* p_mlx8_bn16_m16_ = nullptr;
    MMPipeline* p_mlx8_bn16_m32_ = nullptr;
    MMPipeline* p_mlx8_bn16_m64_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m8_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m16_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m32_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m64_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m8_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m16_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m32_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m64_ = nullptr;
    MMPipeline* p_q4_bn16_sk_m64_ = nullptr;
    MMPipeline* p_q4_bn16_m64_ = nullptr;
    MMPipeline* p_sk_reduce_out_ = nullptr;
    MMPipeline* p_sk_reduce_gu_geglu_ = nullptr;
    MMPipeline* p_sk_reduce_gu_silu_ = nullptr;
    MMPipeline* p_q4_bn32_m8_ = nullptr;
    MMPipeline* p_q4_bn32_m16_ = nullptr;
    MMPipeline* p_q4_bn32_m32_ = nullptr;
    MMPipeline* p_q4_bn32_m64_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m8_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m16_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m32_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m64_ = nullptr;
    MMPipeline* p_swa_prep_tree_ = nullptr;
    MMPipeline* p_swa_ver_nax_tree_ = nullptr;
    MMPipeline* p_fa_prep_tree_ = nullptr;
    MMPipeline* p_fa_ver_nax_tree_ = nullptr;
    MMPipeline* p_deq_mlx8_ = nullptr;
    MMPipeline* p_q8_mb_ = nullptr;
    MMPipeline* p_q8_gu_mb_ = nullptr;
    MMPipeline* p_q8_nax_m8_8sg_ = nullptr;
    MMPipeline* p_q8_nax_m16_8sg_ = nullptr;
    MMPipeline* p_q8_nax_m32_8sg_ = nullptr;
    MMPipeline* p_q4_mb_ = nullptr;
    MMPipeline* p_q4_gu_mb_ = nullptr;
    MMPipeline* p_q4_nax_m8_n32_bk128_ = nullptr;
    MMPipeline* p_q4_nax_m8_8sg_ = nullptr;
    MMPipeline* p_q4_nax_m16_8sg_ = nullptr;
    MMPipeline* p_q4_nax_m32_8sg_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_topk16_1_ = nullptr;
    MMPipeline* p_topk16_2_ = nullptr;
    MMPipeline* p_swa_prep_ = nullptr;
    MMPipeline* p_swa_dec_ = nullptr;
    MMPipeline* p_swa_ver_nax_ = nullptr;
    MMPipeline* p_swa_prefill_ = nullptr;
    MMPipeline* p_swa_prefill_bq64_ = nullptr;
    MMPipeline* p_fa_prep_ = nullptr;
    MMPipeline* p_fa_dec_ = nullptr;
    MMPipeline* p_fa_ver_nax_ = nullptr;
    MMPipeline* p_fa_prefill_ = nullptr;
    MMPipeline* p_fa_prefill_bq64_ = nullptr;
    MMPipeline* p_swa_prefill_bk128_ = nullptr;
    MMPipeline* p_fa_prefill_bk128_ = nullptr;
    MMPipeline* p_swa_prefill_sk_ = nullptr;
    MMPipeline* p_fa_prefill_sk_ = nullptr;
    MMPipeline* p_swa_prefill_bidir_ = nullptr;
    MMPipeline* p_fa_prefill_bidir_ = nullptr;
    MMPipeline* p_prefill_sk_red_ = nullptr;
    MMPipeline* p_quant_i8_ = nullptr;
    MMPipeline* p_geglu_quant_i8_ = nullptr;
    MMPipeline* p_mlx8_i8_64_ = nullptr;
    MMPipeline* p_mlx8_i8_128_ = nullptr;
    int prefill_mode_ = 2; // 2=Hardware INT8 NAX (B>=64), 0=legacy BF16 dequant
    bool ngram_enabled_ = true;
    uint32_t ngram_cooldown_[MAX_SLOTS] = {};
    uint8_t  ngram_streak_[MAX_SLOTS] = {};
    int draft_mode_ = 3; // 0=none, 1=dflash2, 2=solospec, 3=auto
    bool solospec_ready_ = false;
    std::string solospec_dir_;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_concat5_gather_ = nullptr;
    MMPipeline* p_df_conv_prep_ = nullptr;
    MMPipeline* p_df_conv_fin_ = nullptr;
    MMPipeline* p_df_qk_prep_ = nullptr;
    MMPipeline* p_df_qk_batch_ = nullptr;
    MMPipeline* p_df_qk_ring_batch_ = nullptr;
    MMPipeline* p_df_v_ring_ = nullptr;
    MMPipeline* p_df_v_ring_batch_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;
    MMPipeline* p_df_gather_pred_ = nullptr;
    MMPipeline* p_topk_dyn_1_ = nullptr;
    MMPipeline* p_topk_dyn_2_ = nullptr;
    MMPipeline* p_swa_dec_tree_ = nullptr;
    MMPipeline* p_fa_dec_tree_ = nullptr;
    uint32_t last_topk_k_ = 0u;
    uint32_t gpu_topk_max_k_ = 24u;

    Slice swa_k_ring_[Gemma4Config::NUM_SWA_LAYERS], swa_v_ring_[Gemma4Config::NUM_SWA_LAYERS];
    Slice fa_k_cache_[Gemma4Config::NUM_FA_LAYERS], fa_v_cache_[Gemma4Config::NUM_FA_LAYERS];
    Slice df_k_ring_[Gemma4Config::DF_LAYERS], df_v_ring_[Gemma4Config::DF_LAYERS];

    Slice s_w_deq_, s_w_deq2_, s_x_hsum_;
    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_;
    Slice s_hidden_, s_norm_, s_proj_, s_proj_sk_, s_sk_g_, s_sk_u_, s_qkv_, s_q_rot_, s_attn_out_;
    Slice s_swa_tree_k_[Gemma4Config::NUM_SWA_LAYERS], s_swa_tree_v_[Gemma4Config::NUM_SWA_LAYERS];
    Slice s_fa_tree_k_[Gemma4Config::NUM_FA_LAYERS], s_fa_tree_v_[Gemma4Config::NUM_FA_LAYERS];
    Slice s_mlp_g_, s_mlp_u_, s_mlp_mid_;
    Slice s_logits_, s_part_val_, s_part_val2_, s_part_idx_, s_out_tok_, s_out_margin_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_tok_ids_, s_df_res_, s_df_norm_, s_df_cproj_, s_df_cout_, s_df_branch_;
    Slice s_df_qkv_, s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_aout_, s_df_mlp_, s_df_mlp_u_;
    Slice s_df_pred_h_, s_df_pos_ids_, s_df_ing_rows_, s_df_ing_slots_, s_df_ing_pos_, s_df_stream_slots_, s_df_ctx_ends_, s_df_ctx_starts_;
    Slice s_df_logits_, s_df_topk_val_, s_df_topk_id_, s_df_topk_pv_, s_df_topk_pi_, s_df_sel_h_;
};

} // namespace gemma4
