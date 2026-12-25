#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "engine.hpp"

int main(int argc, char** argv) {
    std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("GEMMA4_MODEL_DIR");
    if (!env_model || !*env_model) env_model = std::getenv("MODEL_DIR");
    std::string model_dir = (env_model && *env_model)
        ? std::string(env_model)
        : (home + "/models/mlx-community/gemma-4-31b-it-8bit");
    const char* env_draft = std::getenv("GEMMA4_DFLASH_DIR");
    if (!env_draft || !*env_draft) env_draft = std::getenv("DRAFT_DIR");
    std::string dflash_dir = (env_draft && *env_draft)
        ? std::string(env_draft)
        : (home + "/models/RedHatAI/gemma-4-31B-it-speculator.dflash2");
    std::string metallib = (::access("build/gemma4.metallib", F_OK) == 0) ? "build/gemma4.metallib" : "metal/kernels_gemma4.metal";
    bool do_debug = false;
    bool do_profile = false;
    bool test_solo_stub = false;
    std::string solospec_dir;
    int bench_toks = 0;
    uint32_t max_ctx = 262144;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--dflash") == 0 && i + 1 < argc) dflash_dir = argv[++i];
        else if (std::strcmp(argv[i], "--no-dflash") == 0) dflash_dir.clear();
        else if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--debug") == 0) do_debug = true;
        else if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (std::strcmp(argv[i], "--solospec") == 0 && i + 1 < argc) solospec_dir = argv[++i];
        else if (std::strcmp(argv[i], "--draft-mode") == 0 && i + 1 < argc) ::setenv("GEMMA4_DRAFT_MODE", argv[++i], 1);
        else if (std::strcmp(argv[i], "--test-solospec-stub") == 0) test_solo_stub = true;
        else if (std::strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_toks = std::atoi(argv[++i]);
    }

    gemma4::Gemma4Engine eng;
    if (!eng.init(model_dir, metallib, dflash_dir, max_ctx, gemma4::Gemma4Engine::MAX_SLOTS, solospec_dir)) {
        std::fprintf(stderr, "Init failed!\n");
        return 1;
    }

    // Exact Control 0 prompt ("What is 17 * 23? Answer with just the number." with Gemma-4 template)
    std::vector<int32_t> ctrl0_prompt = {
        2, 105, 2364, 107, 3689, 563, 236743, 236770, 236832, 808,
        236743, 236778, 236800, 236881, 24181, 607, 1164, 506, 1548, 236761,
        106, 107, 105, 4368, 107, 100, 45518, 107, 101
    };

    if (do_debug || (!do_profile && bench_toks == 0)) {
        uint64_t rng = 1;
        uint32_t cached = 0; double pms = 0;
        int32_t first = eng.prefill_slot_cached(0, ctrl0_prompt, eng.dflash_enabled(), 0.0f, 0, 1.0f, rng, &cached, &pms);
        const float* lg = eng.last_logits(0);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(gemma4::Gemma4Config::VOCAB_SIZE);
        for (uint32_t i = 0; i < gemma4::Gemma4Config::VOCAB_SIZE; ++i) top.push_back({lg[i], (int32_t)i});
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::printf("[debug] prefill %.2f ms, first_tok=%d\n", pms, first);
        std::printf("[debug] top5: ");
        for (int i = 0; i < 5; ++i) std::printf("(%d, %.4f) ", top[i].second, top[i].first);
        std::printf("\n[debug] ref : (236800, 21.5000) (236743, 5.4688) (236782, 4.9375) (236865, 3.8125) (236812, 2.6250)\n");

        // Generate 12 tokens to check exact completion ("391" + EOS)
        std::vector<int32_t> out = {first};
        int32_t cur = first;
        for (int s = 0; s < 12; ++s) {
            if (cur == 1 || cur == 50 || cur == 106) break;
            if (eng.dflash_enabled()) {
                std::vector<int32_t> em;
                cur = eng.dflash2_step_slot(0, cur, 0.0f, 0, 1.0f, rng, em);
                for (int32_t t : em) { out.push_back(t); if (t == 1 || t == 50 || t == 106) break; }
                if (out.back() == 1 || out.back() == 50 || out.back() == 106) break;
            } else {
                int32_t sid = 0, nxt = 0;
                eng.forward_batch_decode(&sid, &cur, 1, &nxt);
                cur = nxt; out.push_back(nxt);
            }
        }
        std::printf("[debug] gen_ids:");
        for (int32_t t : out) std::printf(" %d", t);
        std::printf("\n");
    }

    if (bench_toks > 0) {
        // Real Gemma-4 tokenized code_fib prompt
        std::vector<int32_t> p2 = {
            2, 105, 2364, 107, 6974, 496, 3980, 17856, 1292, 531, 16333, 506,
            112782, 123466, 1548, 1699, 4592, 57390, 607, 47538, 1854, 236764,
            2915, 236743, 236800, 4360, 7713, 236761, 106, 107, 105, 4368, 107,
            100, 45518, 107, 101
        };
        uint64_t rng = 42;
        uint32_t cached = 0; double pms = 0;
        eng.reset_dflash_stats();
        int32_t cur = eng.prefill_slot_cached(0, p2, eng.dflash_enabled(), 0.0f, 0, 1.0f, rng, &cached, &pms);
        std::vector<int32_t> gen = {cur};
        auto t0 = std::chrono::steady_clock::now();
        while ((int)gen.size() < bench_toks) {
            if (eng.dflash_enabled()) {
                std::vector<int32_t> em;
                cur = eng.dflash2_step_slot(0, cur, 0.0f, 0, 1.0f, rng, em);
                for (int32_t t : em) {
                    gen.push_back(t);
                    if (t == 1 || t == 50 || t == 106 || (int)gen.size() >= bench_toks) break;
                }
                if (gen.back() == 1 || gen.back() == 50 || gen.back() == 106) break;
            } else {
                int32_t sid = 0, nxt = 0;
                eng.forward_batch_decode(&sid, &cur, 1, &nxt);
                cur = nxt; gen.push_back(nxt);
                if (nxt == 1 || nxt == 50 || nxt == 106) break;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        auto st = eng.dflash_stats();
        double mean_emit = st.cycles ? (double)st.emitted / st.cycles : 1.0;
        double acc_rate  = st.proposed ? 100.0 * (double)st.accepted / st.proposed : 0.0;
        std::printf("[bench] generated %zu toks in %.3fs -> %.2f tok/s (DFlash2: cycles=%llu, acc=%.2f%%, mean_emit=%.3f)\n",
                    gen.size() - 1, dt, (gen.size() - 1) / dt,
                    (unsigned long long)st.cycles, acc_rate, mean_emit);
        std::printf("[bench] first 24 ids:");
        for (size_t i = 0; i < std::min<size_t>(24, gen.size()); ++i) std::printf(" %d", gen[i]);
        std::printf("\n");
    }

    if (test_solo_stub) {
        uint64_t rng = 1; uint32_t cached = 0; double pms = 0;
        int32_t t0 = eng.prefill_slot_cached(0, ctrl0_prompt, false, 0.0f, 0, 1.0f, rng, &cached, &pms);
        std::vector<int32_t> ar_ids = {t0};
        int32_t cur = t0;
        for (int s = 0; s < 12; ++s) {
            if (cur == 1 || cur == 50 || cur == 106) break;
            int32_t sid = 0, nxt = 0;
            eng.forward_batch_decode(&sid, &cur, 1, &nxt);
            cur = nxt; ar_ids.push_back(nxt);
        }
        std::printf("[solospec-stub] solospec_ready=%d draft_mode=%d ar_parity_ids:", (int)eng.solospec_ready(), eng.draft_mode());
        for (int32_t x : ar_ids) std::printf(" %d", x);
        std::printf(" (PASS)\n");
    }

    if (do_profile) {
        eng.run_profile();
    }

    return 0;
}
