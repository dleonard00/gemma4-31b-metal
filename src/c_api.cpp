#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "engine.hpp"

static inline void ensure_worker_qos() {
    static thread_local bool done = false;
    if (!done) { mm_set_qos_interactive(); done = true; }
}

namespace {

struct SlotRuntime {
    bool active = false;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
};

struct Gemma4Handle {
    gemma4::Gemma4Engine eng;
    SlotRuntime rt[gemma4::Gemma4Engine::MAX_SLOTS];
};

} // namespace

extern "C" {

void* gemma4_create_v2(const char* model_dir, const char* metallib_path, const char* dflash_dir,
                       const char* solospec_dir, uint32_t max_ctx) {
    auto* h = new Gemma4Handle();
    std::string df = (dflash_dir && dflash_dir[0]) ? std::string(dflash_dir) : std::string();
    std::string ss = (solospec_dir && solospec_dir[0]) ? std::string(solospec_dir) : std::string();
    if (!h->eng.init(model_dir, metallib_path, df, max_ctx, gemma4::Gemma4Engine::MAX_SLOTS, ss)) {
        delete h;
        return nullptr;
    }
    return h;
}

void* gemma4_create(const char* model_dir, const char* metallib_path, const char* dflash_dir, uint32_t max_ctx) {
    return gemma4_create_v2(model_dir, metallib_path, dflash_dir, "", max_ctx);
}

void gemma4_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<Gemma4Handle*>(handle);
}

int32_t gemma4_slot_prefill(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    ensure_worker_qos();
    if (!handle || slot < 0 || slot >= (int32_t)gemma4::Gemma4Engine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<Gemma4Handle*>(handle);
    if (prompt_len >= h->eng.max_ctx()) return -2;

    auto& r = h->rt[slot];
    r.active = true; r.temp = temp; r.top_k = top_k; r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);
    h->eng.set_slot_busy(slot, true);

    std::vector<int32_t> prompt(prompt_ids, prompt_ids + prompt_len);
    uint32_t cached = 0;
    double pms = 0.0;
    int32_t first_tok = h->eng.prefill_slot_cached(
        slot, prompt, h->eng.dflash_enabled(), temp, top_k, top_p, r.rng, &cached, &pms
    );
    if (first_tok < 0) {
        r.active = false;
        h->eng.set_slot_busy(slot, false);
        return -3;
    }
    r.cur_tok = first_tok;
    if (cached_tokens_out) *cached_tokens_out = cached;
    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

void gemma4_slot_save_prefix(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)gemma4::Gemma4Engine::MAX_SLOTS) return;
    static_cast<Gemma4Handle*>(handle)->eng.commit_pending_prefix_snapshot(slot);
}

void gemma4_slot_release(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)gemma4::Gemma4Engine::MAX_SLOTS) return;
    auto* h = static_cast<Gemma4Handle*>(handle);
    h->rt[slot].active = false;
    h->eng.set_slot_busy(slot, false);
}

int32_t gemma4_step_c1(void* handle, int32_t slot, int32_t rem_tokens,
                       int32_t* emitted_out, int32_t* emitted_cnt_out) {
    ensure_worker_qos();
    if (!handle || slot < 0 || slot >= (int32_t)gemma4::Gemma4Engine::MAX_SLOTS) return -1;
    auto* h = static_cast<Gemma4Handle*>(handle);
    auto& eng = h->eng;
    auto& r = h->rt[slot];
    *emitted_cnt_out = 0;
    if (rem_tokens <= 0) return 0;

    uint32_t room = (eng.seq_len(slot) + 1u < eng.max_ctx()) ? (eng.max_ctx() - eng.seq_len(slot) - 1u) : 0u;
    if (room == 0u) return -3;

    if (eng.ngram_enabled() && rem_tokens >= 8 && room >= 34u) {
        std::vector<int32_t> em;
        em.reserve(32);
        int32_t bonus = 0;
        int cap = std::min<int>(rem_tokens, 32);
        if (eng.ngram_try_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, (uint32_t)cap, em, bonus)) {
            int cnt = std::min<int>((int)em.size(), cap);
            for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
            *emitted_cnt_out = cnt;
            r.cur_tok = bonus;
            return 0;
        }
    }

    if (eng.dflash_enabled() && rem_tokens >= 2 && room >= 10u) {
        std::vector<int32_t> em;
        em.reserve(8);
        int32_t bonus = eng.dflash2_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em);
        int cnt = std::min<int>((int)em.size(), rem_tokens);
        for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
        *emitted_cnt_out = cnt;
        r.cur_tok = bonus;
        return 0;
    }

    int32_t sid = slot, nxt = 0;
    eng.forward_batch_decode(&sid, &r.cur_tok, 1u, &nxt);
    if (r.temp > 0.0f) {
        auto dist = gemma4::Gemma4Engine::build_filtered_dist(
            eng.last_logits(0), gemma4::Gemma4Config::VOCAB_SIZE, r.temp, r.top_k, r.top_p
        );
        nxt = gemma4::Gemma4Engine::sample_dist(dist, r.rng);
    }
    r.cur_tok = nxt;
    emitted_out[0] = nxt;
    *emitted_cnt_out = 1;
    return 0;
}

int32_t gemma4_step_batch(void* handle, const int32_t* slot_ids, int32_t B,
                          int32_t* emitted_out, int32_t* cnts_out) {
    ensure_worker_qos();
    if (!handle || B <= 0 || B > (int32_t)gemma4::Gemma4Engine::MAX_SLOTS) return -1;
    auto* h = static_cast<Gemma4Handle*>(handle);
    auto& eng = h->eng;

    bool can_df = eng.dflash_enabled() && B >= 2;
    for (int i = 0; i < B; ++i) {
        if (eng.seq_len(slot_ids[i]) + 10u >= eng.max_ctx()) can_df = false;
    }

    if (can_df) {
        int32_t anchors[gemma4::Gemma4Engine::MAX_SLOTS];
        float temps[gemma4::Gemma4Engine::MAX_SLOTS];
        int32_t top_ks[gemma4::Gemma4Engine::MAX_SLOTS];
        float top_ps[gemma4::Gemma4Engine::MAX_SLOTS];
        uint64_t rngs[gemma4::Gemma4Engine::MAX_SLOTS];
        for (int i = 0; i < B; ++i) {
            auto& r = h->rt[slot_ids[i]];
            anchors[i] = r.cur_tok;
            temps[i] = r.temp; top_ks[i] = r.top_k; top_ps[i] = r.top_p; rngs[i] = r.rng;
        }
        eng.dflash2_batch_step_k7(slot_ids, anchors, temps, top_ks, top_ps, rngs, (uint32_t)B, emitted_out, cnts_out);
        for (int i = 0; i < B; ++i) {
            auto& r = h->rt[slot_ids[i]];
            r.rng = rngs[i];
            int c = cnts_out[i];
            if (c > 0) r.cur_tok = emitted_out[i * 8 + c - 1];
        }
        return 0;
    }

    int32_t cur_toks[gemma4::Gemma4Engine::MAX_SLOTS];
    int32_t next_toks[gemma4::Gemma4Engine::MAX_SLOTS];
    for (int i = 0; i < B; ++i) cur_toks[i] = h->rt[slot_ids[i]].cur_tok;
    eng.forward_batch_decode(slot_ids, cur_toks, (uint32_t)B, next_toks);
    for (int i = 0; i < B; ++i) {
        auto& r = h->rt[slot_ids[i]];
        int32_t nxt = next_toks[i];
        if (r.temp > 0.0f) {
            auto dist = gemma4::Gemma4Engine::build_filtered_dist(
                eng.last_logits((uint32_t)i), gemma4::Gemma4Config::VOCAB_SIZE, r.temp, r.top_k, r.top_p
            );
            nxt = gemma4::Gemma4Engine::sample_dist(dist, r.rng);
        }
        r.cur_tok = nxt;
        emitted_out[i * 8] = nxt;
        cnts_out[i] = 1;
    }
    return 0;
}

void gemma4_get_dflash_stats(void* handle, uint64_t* cycles, uint64_t* proposed,
                             uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    auto st = static_cast<Gemma4Handle*>(handle)->eng.dflash_stats();
    if (cycles) *cycles = st.cycles;
    if (proposed) *proposed = st.proposed;
    if (accepted) *accepted = st.accepted;
    if (emitted) *emitted = st.emitted;
}

uint32_t gemma4_max_slots(void* handle) {
    return handle ? static_cast<Gemma4Handle*>(handle)->eng.num_slots() : 0u;
}

} // extern "C"
