// ============================================================================
// kernels_gemma4.metal — Bare-Metal Metal 4.1 Kernels for Gemma-4-31B-IT-8bit
// (60L MLX8 g64: 50 Sliding HD=256 + 10 Global k_eq_v HD=512 Proportional RoPE
//  + GeGLU + layer_scalar + logit_softcap=30 + Q8_0 DFlash2 HD=256!)
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float gelu_tanh_f32(float x) {
    float x3 = x * x * x;
    float inner = 0.7978845608028654f * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

inline float softcap30_f32(float x) {
    return 30.0f * metal::precise::tanh(x * (1.0f / 30.0f));
}

// ============================================================================
// 1. Utility, Embed (MLX8 tied + sqrt(H)), Fused Norms, GeGLU & Softcap
// ============================================================================

struct FirstTouchParams { uint32_t num_stripes; };
kernel void first_touch_stripe(
    device uint32_t* buf [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.num_stripes) buf[(uint64_t)tid * 4096u] = 0u;
}

// Gather directly from MLX8 tied embed_tokens [V, H] and multiply by scale (sqrt(5376) or 1.0)!
struct EmbedMlx8Params { uint32_t B, H; float scale; };
kernel void embed_gather_mlx8(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const bfloat* S        [[buffer(2)]],
    device const bfloat* B_bias   [[buffer(3)]],
    device bfloat* out            [[buffer(4)]],
    constant EmbedMlx8Params& p   [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    int32_t tok = tok_ids[tgid];
    uint kg = p.H >> 6;
    device const uchar* wr  = W + (uint64_t)tok * p.H;
    device const bfloat* sr = S + (uint64_t)tok * kg;
    device const bfloat* br = B_bias + (uint64_t)tok * kg;
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    uint H4 = p.H >> 2;
    for (uint i = tid; i < H4; i += 256u) {
        uint g = i >> 4; // 16 float4s per 64-elem group
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uchar4 q = *(device const uchar4*)(wr + i * 4u);
        float4 v = fma(float4(q), sc, bi) * p.scale;
        dst[i] = bfloat4(v);
    }
}

// Scatter post-scale (or scaled) multimodal BF16 embeddings into hidden[local_pos[i], :]
struct MmScatterParams { uint32_t n_mm, H; float scale; };
kernel void mm_scatter_embeds_bf16(
    device const uint32_t* local_pos [[buffer(0)]],
    device const bfloat* mm_embeds   [[buffer(1)]],
    device bfloat* hidden            [[buffer(2)]],
    constant MmScatterParams& p      [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.n_mm) return;
    uint pos = local_pos[tgid];
    uint H4 = p.H >> 2;
    device const bfloat4* src = (device const bfloat4*)(mm_embeds + (uint64_t)tgid * p.H);
    device bfloat4* dst = (device bfloat4*)(hidden + (uint64_t)pos * p.H);
    if (p.scale == 1.0f) {
        for (uint i = tid; i < H4; i += 256u) dst[i] = src[i];
    } else {
        for (uint i = tid; i < H4; i += 256u) dst[i] = bfloat4(float4(src[i]) * p.scale);
    }
}

struct RmsNormParams { uint32_t B, D; float eps; };
kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) yp[i] = bfloat4(float4(xp[i]) * inv * float4(wp[i]));
}

// Fused RMSNorm + 32-element half-group sum x_hsum[b, k/32] for MLX8 GEMV!
kernel void rms_norm_bf16_hsum(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    device float* x_hsum   [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    uint K32 = p.D >> 5;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device bfloat* yp = y + (uint64_t)tgid * p.D;
    device float* hp  = x_hsum + (uint64_t)tgid * K32;
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint hg = sg; hg < K32; hg += 8u) {
        uint idx = hg * 32u + lane;
        bfloat ov = (bfloat)((float)x[(uint64_t)tgid * p.D + idx] * inv * (float)w[idx]);
        yp[idx] = ov;
        float s = simd_sum((float)ov);
        if (lane == 0u) hp[hg] = s;
    }
}

// TRIPLE FUSION for Gemma-4 attention -> MLP transition:
// res_out = res_in + post_attn_norm(branch_in)
// norm_out = pre_ffn_norm(res_out)  [+ optional x_hsum when flags & 1]
struct PostAddPreNormParams { uint32_t B, D, flags; float eps; };
kernel void g4_post_add_prenorm(
    device const bfloat* branch_in [[buffer(0)]],
    device const bfloat* post_w    [[buffer(1)]],
    device const bfloat* res_in    [[buffer(2)]],
    device const bfloat* pre_w     [[buffer(3)]],
    device bfloat* res_out         [[buffer(4)]],
    device bfloat* norm_out        [[buffer(5)]],
    device float* x_hsum           [[buffer(6)]],
    constant PostAddPreNormParams& p [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    uint K32 = p.D >> 5;
    uint64_t row = (uint64_t)tgid * p.D;
    device const bfloat4* bp = (device const bfloat4*)(branch_in + row);
    device const bfloat4* rp = (device const bfloat4*)(res_in + row);
    device const bfloat4* pw = (device const bfloat4*)post_w;
    device bfloat4* ro = (device bfloat4*)(res_out + row);
    threadgroup float sbuf[8];

    // 1. RMS of branch_in
    float ss1 = 0.0f;
    for (uint i = tid; i < D4; i += 256u) { float4 v = float4(bp[i]); ss1 += dot(v, v); }
    float inv1 = metal::precise::rsqrt(block_sum<256>(ss1, sbuf, lane, sg) / (float)p.D + p.eps);

    // 2. res_out = res_in + bfloat(branch_in * inv1 * post_w) AND accumulate RMS of res_out!
    float ss2 = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        bfloat4 nb = bfloat4(float4(bp[i]) * inv1 * float4(pw[i]));
        bfloat4 rnew = bfloat4(float4(rp[i]) + float4(nb));
        ro[i] = rnew;
        float4 rf = float4(rnew);
        ss2 += dot(rf, rf);
    }
    float inv2 = metal::precise::rsqrt(block_sum<256>(ss2, sbuf, lane, sg) / (float)p.D + p.eps);

    // 3. norm_out = pre_w * res_out * inv2 (+ optional x_hsum)
    if (p.flags & 1u) {
        device const bfloat* rs = res_out + row;
        device bfloat* no = norm_out + row;
        device float* hp = x_hsum + (uint64_t)tgid * K32;
        for (uint hg = sg; hg < K32; hg += 8u) {
            uint idx = hg * 32u + lane;
            bfloat ov = (bfloat)((float)rs[idx] * inv2 * (float)pre_w[idx]);
            no[idx] = ov;
            float s = simd_sum((float)ov);
            if (lane == 0u) hp[hg] = s;
        }
    } else {
        device const bfloat4* qw = (device const bfloat4*)pre_w;
        device bfloat4* no = (device bfloat4*)(norm_out + row);
        for (uint i = tid; i < D4; i += 256u) no[i] = bfloat4(float4(ro[i]) * inv2 * float4(qw[i]));
    }
}

// Fused Split-K reduction + PostAddPreNorm (SK float partials -> sum -> post_attn_norm -> res_out -> pre_ffn_norm [+ hsum])
struct PostAddPreNormSkParams { uint32_t B, D, flags, sk; float eps; };
kernel void g4_post_add_prenorm_sk(
    device const float* part_in    [[buffer(0)]], // [SK, B, D] float
    device const bfloat* post_w    [[buffer(1)]],
    device const bfloat* res_in    [[buffer(2)]],
    device const bfloat* pre_w     [[buffer(3)]],
    device bfloat* res_out         [[buffer(4)]],
    device bfloat* norm_out        [[buffer(5)]],
    device float* x_hsum           [[buffer(6)]],
    constant PostAddPreNormSkParams& p [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    uint K32 = p.D >> 5;
    uint64_t row = (uint64_t)tgid * p.D;
    uint64_t sk_stride = (uint64_t)p.B * p.D;
    device const bfloat4* rp = (device const bfloat4*)(res_in + row);
    device const bfloat4* pw = (device const bfloat4*)post_w;
    device bfloat4* ro = (device bfloat4*)(res_out + row);
    threadgroup float sbuf[8];

    // 1. Sum SK float partials -> BF16 rounded branch value, accumulate RMS
    float ss1 = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(0.0f);
        for (uint s = 0u; s < p.sk; ++s) v += *(device const float4*)(part_in + (uint64_t)s * sk_stride + row + i * 4u);
        v = float4(bfloat4(v));
        ss1 += dot(v, v);
    }
    float inv1 = metal::precise::rsqrt(block_sum<256>(ss1, sbuf, lane, sg) / (float)p.D + p.eps);

    // 2. Re-sum partials (hot in L1/L2!), apply post_w, add residual, compute RMS of res_out
    float ss2 = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(0.0f);
        for (uint s = 0u; s < p.sk; ++s) v += *(device const float4*)(part_in + (uint64_t)s * sk_stride + row + i * 4u);
        bfloat4 nb = bfloat4(float4(bfloat4(v)) * inv1 * float4(pw[i]));
        bfloat4 rnew = bfloat4(float4(rp[i]) + float4(nb));
        ro[i] = rnew;
        float4 rf = float4(rnew);
        ss2 += dot(rf, rf);
    }
    float inv2 = metal::precise::rsqrt(block_sum<256>(ss2, sbuf, lane, sg) / (float)p.D + p.eps);

    if (p.flags & 1u) {
        device const bfloat* rs = res_out + row;
        device bfloat* no = norm_out + row;
        device float* hp = x_hsum + (uint64_t)tgid * K32;
        for (uint hg = sg; hg < K32; hg += 8u) {
            uint idx = hg * 32u + lane;
            bfloat ov = (bfloat)((float)rs[idx] * inv2 * (float)pre_w[idx]);
            no[idx] = ov;
            float s = simd_sum((float)ov);
            if (lane == 0u) hp[hg] = s;
        }
    } else {
        device const bfloat4* qw = (device const bfloat4*)pre_w;
        device bfloat4* no = (device bfloat4*)(norm_out + row);
        for (uint i = tid; i < D4; i += 256u) no[i] = bfloat4(float4(ro[i]) * inv2 * float4(qw[i]));
    }
}

// Fused Split-K reduction + PostAddScale (SK float partials -> sum -> post_ffn_norm -> add res -> * layer_scalar)
struct PostAddScaleSkParams { uint32_t B, D, sk, pad; float eps; float layer_scalar; };
kernel void g4_post_add_scale_sk(
    device const float* part_in      [[buffer(0)]], // [SK, B, D] float
    device const bfloat* post_w      [[buffer(1)]],
    device const bfloat* res_in      [[buffer(2)]],
    device bfloat* res_out           [[buffer(3)]],
    constant PostAddScaleSkParams& p [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    uint64_t row = (uint64_t)tgid * p.D;
    uint64_t sk_stride = (uint64_t)p.B * p.D;
    device const bfloat4* rp = (device const bfloat4*)(res_in + row);
    device const bfloat4* pw = (device const bfloat4*)post_w;
    device bfloat4* ro = (device bfloat4*)(res_out + row);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(0.0f);
        for (uint s = 0u; s < p.sk; ++s) v += *(device const float4*)(part_in + (uint64_t)s * sk_stride + row + i * 4u);
        v = float4(bfloat4(v));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    float lsc = p.layer_scalar;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(0.0f);
        for (uint s = 0u; s < p.sk; ++s) v += *(device const float4*)(part_in + (uint64_t)s * sk_stride + row + i * 4u);
        bfloat4 nm = bfloat4(float4(bfloat4(v)) * inv * float4(pw[i]));
        bfloat4 sum = bfloat4(float4(rp[i]) + float4(nm));
        ro[i] = bfloat4(float4(sum) * lsc);
    }
}

// Fused Gemma-4 end-of-layer: res_out = (res_in + post_ffn_norm(mlp_out)) * layer_scalar!
struct PostAddScaleParams { uint32_t B, D; float eps; float layer_scalar; };
kernel void g4_post_add_scale(
    device const bfloat* mlp_out   [[buffer(0)]],
    device const bfloat* post_w    [[buffer(1)]],
    device const bfloat* res_in    [[buffer(2)]],
    device bfloat* res_out         [[buffer(3)]],
    constant PostAddScaleParams& p [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    uint64_t row = (uint64_t)tgid * p.D;
    device const bfloat4* mp = (device const bfloat4*)(mlp_out + row);
    device const bfloat4* rp = (device const bfloat4*)(res_in + row);
    device const bfloat4* pw = (device const bfloat4*)post_w;
    device bfloat4* ro = (device bfloat4*)(res_out + row);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) { float4 v = float4(mp[i]); ss += dot(v, v); }
    threadgroup float sbuf[8];
    float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    float lsc = p.layer_scalar;
    for (uint i = tid; i < D4; i += 256u) {
        bfloat4 nm = bfloat4(float4(mp[i]) * inv * float4(pw[i]));
        bfloat4 sum = bfloat4(float4(rp[i]) + float4(nm));
        ro[i] = bfloat4(float4(sum) * lsc);
    }
}

struct PairElemParams { uint32_t n; };
kernel void geglu_pair_bf16(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint tid               [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.n) return;
    float4 gv = float4(*(device const bfloat4*)(g + i));
    float4 uv = float4(*(device const bfloat4*)(u + i));
    float4 r = float4(gelu_tanh_f32(gv.x) * uv.x, gelu_tanh_f32(gv.y) * uv.y,
                      gelu_tanh_f32(gv.z) * uv.z, gelu_tanh_f32(gv.w) * uv.w);
    *(device bfloat4*)(out + i) = bfloat4(r);
}

kernel void silu_pair_bf16(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint tid               [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.n) return;
    float4 gv = float4(*(device const bfloat4*)(g + i));
    float4 uv = float4(*(device const bfloat4*)(u + i));
    float4 r = (gv / (1.0f + exp(-gv))) * uv;
    *(device bfloat4*)(out + i) = bfloat4(r);
}

struct HsumParams { uint32_t B, K, K32; };
kernel void geglu_pair_bf16_hsum(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    device float* x_hsum   [[buffer(3)]],
    constant HsumParams& p [[buffer(4)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint hg = tgid.x * 8u + sg;
    uint b  = tgid.y;
    if (hg >= p.K32 || b >= p.B) return;
    uint64_t idx = (uint64_t)b * p.K + hg * 32u + lane;
    bfloat ov = (bfloat)(gelu_tanh_f32((float)g[idx]) * (float)u[idx]);
    out[idx] = ov;
    float s = simd_sum((float)ov);
    if (lane == 0u) x_hsum[(uint64_t)b * p.K32 + hg] = s;
}

kernel void compute_x_hsum(
    device const bfloat* X [[buffer(0)]],
    device float* x_hsum   [[buffer(1)]],
    constant HsumParams& p [[buffer(2)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint hg = tgid.x * 8u + sg;
    uint b  = tgid.y;
    if (hg >= p.K32 || b >= p.B) return;
    float s = simd_sum((float)X[(uint64_t)b * p.K + hg * 32u + lane]);
    if (lane == 0u) x_hsum[(uint64_t)b * p.K32 + hg] = s;
}

// ============================================================================
// 2. BF16 GEMV + NAX 128x128xdyn (for Prefill & DFlash2 BF16 ops)
// ============================================================================

struct Bf16GemvParams { uint32_t B, N, K, flags; };
template <uint NB>
inline void gemv_bf16_mb_2r(
    device const bfloat* X, device const bfloat* wr0, device const bfloat* wr1,
    device const bfloat* aux, device void* Y,
    uint b0, uint r0, uint r1, bool has_r1, constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* wp0 = (device const ulong2*)wr0;
    device const ulong2* wp1 = (device const ulong2*)wr1;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 wraw0 = wp0[k], wraw1 = wp1[k];
        float4 w00 = float4(as_type<bfloat4>(wraw0.x)), w01 = float4(as_type<bfloat4>(wraw0.y));
        float4 w10 = float4(as_type<bfloat4>(wraw1.x)), w11 = float4(as_type<bfloat4>(wraw1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xraw = xp[k];
            float4 x0 = float4(as_type<bfloat4>(xraw.x)), x1 = float4(as_type<bfloat4>(xraw.y));
            a0[i] += dot(w00, x0) + dot(w01, x1);
            a1[i] += dot(w10, x0) + dot(w11, x1);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]), s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0; else ((device float*)Y)[idx0] = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1; else ((device float*)Y)[idx1] = s1;
            }
        }
    }
}

kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* Y [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wr0 = W + (uint64_t)r0 * p.K, *wr1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_2r<1u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_bf16_mb_2r<2u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_bf16_mb_2r<3u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: gemv_bf16_mb_2r<4u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: gemv_bf16_mb_2r<5u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: gemv_bf16_mb_2r<6u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: gemv_bf16_mb_2r<7u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_bf16_mb_2r<8u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
// Prefill tile: 64x128 x dynamic K, 4 SGs (128t) -> higher occupancy & peak TFLOPS on M5 Max!
kernel void gemm_bf16_nax_64x128(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint num_n = ((uint)p.N + 127u) >> 7;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 128u);
    int32_t m0 = (int32_t)(tgid.y * 64u);
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cC = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cC);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    bool scap  = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_bf16_nax(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint num_n = ((uint)p.N + 127u) >> 7;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 128u);
    int32_t m0 = (int32_t)(tgid.y * 128u);
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cC = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cC);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

template <int BM>
inline void gemm_bf16_nax_small(
    device bfloat* A, device bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_n = ((uint)p.N + 63u) >> 6;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    int32_t m0 = (int32_t)(tgid.y * (uint)BM);
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cC = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cC);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}
kernel void gemm_bf16_nax_m16(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) { gemm_bf16_nax_small<16>(A, B, aux, C, p, tgid); }
kernel void gemm_bf16_nax_m32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) { gemm_bf16_nax_small<32>(A, B, aux, C, p, tgid); }

// ============================================================================
// 3. MLX8 Affine (g64) Kernels (flags bit0:bf16, bit1:add_r, bit2:softcap30!)
// ============================================================================

struct Mlx8Params { uint32_t M, N, K, flags; };

template <uint NB>
inline void gemv_mlx8_mb_1r(
    device const bfloat* X, device const float* /*x_hsum*/,
    device const uchar* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y, uint b0, uint r, constant Mlx8Params& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    // Move 37 R4: 100% coalesced 128B-burst (32 lanes x 16B = 512B contiguous) + zero x_hsum DRAM traffic!
    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        uint k = k0 + lane * 16u;
        if (k < p.K) {
            uint g = k >> 6;
            float sc = (float)sr[g], bi = (float)br[g];
            uint4 q = *(device const uint4*)(wr + k);
            float4 w0 = float4(as_type<uchar4>(q.x)) * sc;
            float4 w1 = float4(as_type<uchar4>(q.y)) * sc;
            float4 w2 = float4(as_type<uchar4>(q.z)) * sc;
            float4 w3 = float4(as_type<uchar4>(q.w)) * sc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
                float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
                float4 xs = (fx0 + fx1) + (fx2 + fx3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                float tv = dot(w0, fx0) + dot(w1, fx1) + dot(w2, fx2) + dot(w3, fx3);
                a[i] = fma(xsum, bi, a[i] + tv);
            }
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    bool scap  = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (scap)  s = softcap30_f32(s);
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

template <uint NB>
inline void gemv_mlx8_mb_2r(
    device const bfloat* X,
    device const uchar* wr0, device const bfloat* sr0, device const bfloat* br0,
    device const uchar* wr1, device const bfloat* sr1, device const bfloat* br1,
    device const bfloat* aux, device void* Y, uint b0, uint r0, uint r1, bool has_r1,
    constant Mlx8Params& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        uint k = k0 + lane * 16u;
        if (k < p.K) {
            uint g = k >> 6;
            float sc0 = (float)sr0[g], bi0 = (float)br0[g];
            float sc1 = (float)sr1[g], bi1 = (float)br1[g];
            uint4 q0 = *(device const uint4*)(wr0 + k);
            uint4 q1 = *(device const uint4*)(wr1 + k);
            float4 u0 = float4(as_type<uchar4>(q0.x)) * sc0, u1 = float4(as_type<uchar4>(q0.y)) * sc0;
            float4 u2 = float4(as_type<uchar4>(q0.z)) * sc0, u3 = float4(as_type<uchar4>(q0.w)) * sc0;
            float4 v0 = float4(as_type<uchar4>(q1.x)) * sc1, v1 = float4(as_type<uchar4>(q1.y)) * sc1;
            float4 v2 = float4(as_type<uchar4>(q1.z)) * sc1, v3 = float4(as_type<uchar4>(q1.w)) * sc1;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
                float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
                float4 xs = (fx0 + fx1) + (fx2 + fx3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[i] = fma(xsum, bi0, a0[i] + dot(u0, fx0) + dot(u1, fx1) + dot(u2, fx2) + dot(u3, fx3));
                a1[i] = fma(xsum, bi1, a1[i] + dot(v0, fx0) + dot(v1, fx1) + dot(v2, fx2) + dot(v3, fx3));
            }
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]), s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (scap)  s0 = softcap30_f32(s0);
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0; else ((device float*)Y)[idx0] = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (scap)  s1 = softcap30_f32(s1);
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1; else ((device float*)Y)[idx1] = s1;
            }
        }
    }
}

kernel void gemv_mlx8_mb(
    device const bfloat* X [[buffer(0)]], device const float* x_hsum [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* B [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]], device void* Y [[buffer(6)]], constant Mlx8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar* wr = W + (uint64_t)r * p.K;
    device const bfloat* sr = S + (uint64_t)r * kg, *br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_1r<1u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_mb_1r<2u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_mb_1r<3u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_mb_1r<4u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_mb_1r<5u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_mb_1r<6u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_mb_1r<7u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx8_mb_1r<8u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

kernel void gemv_mlx8_mb_2r_k(
    device const bfloat* X [[buffer(0)]], device const float* x_hsum [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* B [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]], device void* Y [[buffer(6)]], constant Mlx8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.M) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar* wr0 = W + (uint64_t)r0 * p.K, *wr1 = W + (uint64_t)r1 * p.K;
    device const bfloat* sr0 = S + (uint64_t)r0 * kg, *br0 = B + (uint64_t)r0 * kg;
    device const bfloat* sr1 = S + (uint64_t)r1 * kg, *br1 = B + (uint64_t)r1 * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_2r<1u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_mlx8_mb_2r<2u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_mlx8_mb_2r<3u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: gemv_mlx8_mb_2r<4u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: gemv_mlx8_mb_2r<5u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: gemv_mlx8_mb_2r<6u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: gemv_mlx8_mb_2r<7u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_mlx8_mb_2r<8u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

// Low-register B-tile=4 variant (grid.y = (M+3)>>2): halves register pressure & doubles TGs on large-K/small-N (down_proj, o_fa)!
kernel void gemv_mlx8_mb_b4(
    device const bfloat* X [[buffer(0)]], device const float* x_hsum [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* B [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]], device void* Y [[buffer(6)]], constant Mlx8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 4u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(4u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar* wr = W + (uint64_t)r * p.K;
    device const bfloat* sr = S + (uint64_t)r * kg, *br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_1r<1u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_mb_1r<2u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_mb_1r<3u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx8_mb_1r<4u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

// 2-way K-split MLX8 GEMV (grid.x = (N+3)>>2, grid.y = 2) -> halves K-loop & doubles TG count on down_proj/o_fa!
// Writes partial sums to Y_part [2, M, N] or directly reduces? Better: 8-SG TG (256 threads) where 2 SGs split K per row!
template <uint NB>
inline void gemv_mlx8_mb_ks2_1r(
    device const bfloat* X, device const float* x_hsum,
    device const uchar* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y, uint b0, uint r, constant Mlx8Params& p,
    uint k_half, uint sg_pair, uint lane, threadgroup float* sm_part
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    uint K32 = p.K >> 5;
    for (uint k = (k_half * 32u + lane) * 32u; k < p.K; k += 2048u) {
        uint g = k >> 6, hg = k >> 5;
        float sc = (float)sr[g], bi = (float)br[g];
        uint4 q0 = *(device const uint4*)(wr + k);
        uint4 q1 = *(device const uint4*)(wr + k + 16u);
        float4 w0 = float4(as_type<uchar4>(q0.x)), w1 = float4(as_type<uchar4>(q0.y));
        float4 w2 = float4(as_type<uchar4>(q0.z)), w3 = float4(as_type<uchar4>(q0.w));
        float4 w4 = float4(as_type<uchar4>(q1.x)), w5 = float4(as_type<uchar4>(q1.y));
        float4 w6 = float4(as_type<uchar4>(q1.z)), w7 = float4(as_type<uchar4>(q1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                     + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)))
                     + dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                     + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            a[i] = fma(tv, sc, fma(x_hsum[(uint64_t)(b0 + i) * K32 + hg], bi, a[i]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) sm_part[(sg_pair * 2u + k_half) * 8u + i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_half == 0u && lane == 0u) {
        bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            float s = sm_part[(sg_pair * 2u + 0u) * 8u + i] + sm_part[(sg_pair * 2u + 1u) * 8u + i];
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (scap)  s = softcap30_f32(s);
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

// 8-SG (256 threads), 4 rows/TG, 2 SGs cooperating on K per row!
kernel void gemv_mlx8_mb_ks2(
    device const bfloat* X [[buffer(0)]], device const float* x_hsum [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* B [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]], device void* Y [[buffer(6)]], constant Mlx8Params& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint sg_pair = sg >> 1;
    uint k_half = sg & 1u;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg_pair;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar* wr = W + (uint64_t)r * p.K;
    device const bfloat* sr = S + (uint64_t)r * kg, *br = B + (uint64_t)r * kg;
    threadgroup float sm_part[64];
    switch (nb) {
        case 1u: gemv_mlx8_mb_ks2_1r<1u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        case 2u: gemv_mlx8_mb_ks2_1r<2u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        case 3u: gemv_mlx8_mb_ks2_1r<3u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        case 4u: gemv_mlx8_mb_ks2_1r<4u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        case 5u: gemv_mlx8_mb_ks2_1r<5u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        case 6u: gemv_mlx8_mb_ks2_1r<6u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        case 7u: gemv_mlx8_mb_ks2_1r<7u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
        default: gemv_mlx8_mb_ks2_1r<8u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, k_half, sg_pair, lane, sm_part); break;
    }
}

template <uint NB>
inline void gemv_mlx8_gu_geglu_1r(
    device const bfloat* X, device const float* /*x_hsum*/,
    device const uchar* gw, device const bfloat* gs, device const bfloat* gb,
    device const uchar* uw, device const bfloat* us, device const bfloat* ub,
    device bfloat* Y, uint b0, uint r, constant Mlx8Params& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        uint k = k0 + lane * 16u;
        if (k < p.K) {
            uint g = k >> 6;
            float gsc = (float)gs[g], gbi = (float)gb[g];
            float usc = (float)us[g], ubi = (float)ub[g];
            uint4 gq = *(device const uint4*)(gw + k);
            uint4 uq = *(device const uint4*)(uw + k);
            float4 g0=float4(as_type<uchar4>(gq.x))*gsc, g1=float4(as_type<uchar4>(gq.y))*gsc,
                   g2=float4(as_type<uchar4>(gq.z))*gsc, g3=float4(as_type<uchar4>(gq.w))*gsc;
            float4 u0=float4(as_type<uchar4>(uq.x))*usc, u1=float4(as_type<uchar4>(uq.y))*usc,
                   u2=float4(as_type<uchar4>(uq.z))*usc, u3=float4(as_type<uchar4>(uq.w))*usc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                float4 fx0=float4(as_type<bfloat4>(x01.x)), fx1=float4(as_type<bfloat4>(x01.y)),
                       fx2=float4(as_type<bfloat4>(x23.x)), fx3=float4(as_type<bfloat4>(x23.y));
                float4 xs = (fx0 + fx1) + (fx2 + fx3);
                float sx = (xs.x + xs.y) + (xs.z + xs.w);
                ag[i] = fma(sx, gbi, ag[i] + dot(g0,fx0) + dot(g1,fx1) + dot(g2,fx2) + dot(g3,fx3));
                au[i] = fma(sx, ubi, au[i] + dot(u0,fx0) + dot(u1,fx1) + dot(u2,fx2) + dot(u3,fx3));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(gelu_tanh_f32(og) * ou);
    }
}

kernel void gemv_mlx8_gate_up_geglu_mb(
    device const bfloat* X [[buffer(0)]], device const float* x_hsum [[buffer(1)]],
    device const uchar* Wg [[buffer(2)]], device const bfloat* Sg [[buffer(3)]], device const bfloat* Bg [[buffer(4)]],
    device const uchar* Wu [[buffer(5)]], device const bfloat* Su [[buffer(6)]], device const bfloat* Bu [[buffer(7)]],
    device bfloat* Y [[buffer(8)]], constant Mlx8Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const bfloat* gs = Sg + (uint64_t)r * kg, *us = Su + (uint64_t)r * kg;
    device const bfloat* gb = Bg + (uint64_t)r * kg, *ub = Bu + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_gu_geglu_1r<1u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_gu_geglu_1r<2u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_gu_geglu_1r<3u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_gu_geglu_1r<4u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_gu_geglu_1r<5u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_gu_geglu_1r<6u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_gu_geglu_1r<7u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        default: gemv_mlx8_gu_geglu_1r<8u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
    }
}

template <int BM>
inline void gemm_mlx8_nax_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp, qhi = *(device const uint4*)(wp + 16u);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(qlo.x)),sc,bi)); dst[1]=bfloat4(fma(float4(as_type<uchar4>(qlo.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(qlo.z)),sc,bi)); dst[3]=bfloat4(fma(float4(as_type<uchar4>(qlo.w)),sc,bi));
            dst[4]=bfloat4(fma(float4(as_type<uchar4>(qhi.x)),sc,bi)); dst[5]=bfloat4(fma(float4(as_type<uchar4>(qhi.y)),sc,bi));
            dst[6]=bfloat4(fma(float4(as_type<uchar4>(qhi.z)),sc,bi)); dst[7]=bfloat4(fma(float4(as_type<uchar4>(qhi.w)),sc,bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

// Double-buffered 8-SG MLX8 NAX Split-K (BN=64, BK=64, tgid.z = k_slice in 0..SK-1):
// Turns small-N/huge-K projections (down_proj 5376x21504, o_fa 5376x16384) into 336 TGs with K=5376!
struct Mlx8SkParams { uint32_t M, N, K, sk; };

template <int BM, int NSG>
inline void gemm_mlx8_nax_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant Mlx8SkParams& p,
    threadgroup bfloat* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint ks = tgid.z;
    if (n0 >= p.N || m0 >= p.M || ks >= p.sk) return;

    uint k_blocks = p.K >> 6;
    uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    uint k_start = (ks * kb_per) << 6;
    uint k_end = min(p.K, ((ks + 1u) * kb_per) << 6);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint buf = 0u;
    if constexpr (NSG == 8) {
        uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
        bool valid_r = (r_glob < p.N);
        for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 64u + c_off);
            if (valid_r) {
                uint g = k0 >> 6;
                float sc = (float)S[(uint64_t)r_glob * kg + g];
                float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
                uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
                dst[0]=bfloat4(fma(float4(as_type<uchar4>(q.x)),sc,bi));
                dst[1]=bfloat4(fma(float4(as_type<uchar4>(q.y)),sc,bi));
                dst[2]=bfloat4(fma(float4(as_type<uchar4>(q.z)),sc,bi));
                dst[3]=bfloat4(fma(float4(as_type<uchar4>(q.w)),sc,bi));
            } else {
                dst[0]=bfloat4(float4(0.0f)); dst[1]=bfloat4(float4(0.0f));
                dst[2]=bfloat4(float4(0.0f)); dst[3]=bfloat4(float4(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA.slice((int32_t)k0, (int32_t)m0);
            if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
            buf ^= 1u;
        }
    } else {
        uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
        bool valid_r = (r_glob < p.N);
        for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 64u + c_off);
            if (valid_r) {
                uint g = k0 >> 6;
                float sc = (float)S[(uint64_t)r_glob * kg + g];
                float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
                device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
                uint4 qlo = *(device const uint4*)wp, qhi = *(device const uint4*)(wp + 16u);
                dst[0]=bfloat4(fma(float4(as_type<uchar4>(qlo.x)),sc,bi)); dst[1]=bfloat4(fma(float4(as_type<uchar4>(qlo.y)),sc,bi));
                dst[2]=bfloat4(fma(float4(as_type<uchar4>(qlo.z)),sc,bi)); dst[3]=bfloat4(fma(float4(as_type<uchar4>(qlo.w)),sc,bi));
                dst[4]=bfloat4(fma(float4(as_type<uchar4>(qhi.x)),sc,bi)); dst[5]=bfloat4(fma(float4(as_type<uchar4>(qhi.y)),sc,bi));
                dst[6]=bfloat4(fma(float4(as_type<uchar4>(qhi.z)),sc,bi)); dst[7]=bfloat4(fma(float4(as_type<uchar4>(qhi.w)),sc,bi));
            } else {
                for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA.slice((int32_t)k0, (int32_t)m0);
            if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
            buf ^= 1u;
        }
    }

    uint64_t slice_base = (uint64_t)ks * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[slice_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx8_nax_sk_m8_4sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device float* C_part [[buffer(4)]], constant Mlx8SkParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_sk_impl<8, 4>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_sk_m8_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device float* C_part [[buffer(4)]], constant Mlx8SkParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_sk_impl<8, 8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_sk_m16_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device float* C_part [[buffer(4)]], constant Mlx8SkParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_sk_impl<16, 8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_sk_m32_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device float* C_part [[buffer(4)]], constant Mlx8SkParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_sk_impl<32, 8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_m8_n64(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// Double-buffered 4-SG MLX8 NAX with BN=32 (168 TGs on N=5376 down_proj/o_proj -> >2x occupancy on 80 cores!)
template <int BM>
inline void gemm_mlx8_nax_n32_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_pair, extents<int32_t, 64, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_pair + 2048, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    // 128 threads load 32 rows x 64 cols = 2048 elements = 16 elements (1 uint4) per thread!
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(q.x)),sc,bi));
            dst[1]=bfloat4(fma(float4(as_type<uchar4>(q.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(q.z)),sc,bi));
            dst[3]=bfloat4(fma(float4(as_type<uchar4>(q.w)),sc,bi));
        } else {
            dst[0]=bfloat4(float4(0.0f)); dst[1]=bfloat4(float4(0.0f));
            dst[2]=bfloat4(float4(0.0f)); dst[3]=bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m8_n32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[4096]; gemm_mlx8_nax_n32_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_m32_n32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[4096]; gemm_mlx8_nax_n32_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// Move 37: Fused gate + up + GeGLU in NAX cooperative registers (BM=8, BN=32, BK=64, 4-SG)!
// Reads A (s_norm_) ONCE, fuses GeGLU in registers, eliminates 60 barriers + 41 MB intermediate traffic!
kernel void gemm_mlx8_nax_m8_n32_gu_geglu(
    device bfloat* A [[buffer(0)]],
    device const uchar* Wg [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uchar* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device bfloat* Y [[buffer(7)]], constant Mlx8Params& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.N || m0 >= p.M) return;

    // smWg (4 KB) + smWu (4 KB) = 8 KB total TG memory!
    threadgroup bfloat smW[4096];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmWg = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW, extents<int32_t, 64, 32>());
    auto tSmWu = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW + 2048, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmWg), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dg = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);
        threadgroup bfloat4* du = (threadgroup bfloat4*)(smW + 2048u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float gsc = (float)Sg[(uint64_t)r_glob * kg + g], gbi = (float)Bg[(uint64_t)r_glob * kg + g];
            float usc = (float)Su[(uint64_t)r_glob * kg + g], ubi = (float)Bu[(uint64_t)r_glob * kg + g];
            uint4 qg = *(device const uint4*)(Wg + (uint64_t)r_glob * p.K + k0 + c_off);
            uint4 qu = *(device const uint4*)(Wu + (uint64_t)r_glob * p.K + k0 + c_off);
            dg[0]=bfloat4(fma(float4(as_type<uchar4>(qg.x)),gsc,gbi));
            dg[1]=bfloat4(fma(float4(as_type<uchar4>(qg.y)),gsc,gbi));
            dg[2]=bfloat4(fma(float4(as_type<uchar4>(qg.z)),gsc,gbi));
            dg[3]=bfloat4(fma(float4(as_type<uchar4>(qg.w)),gsc,gbi));
            du[0]=bfloat4(fma(float4(as_type<uchar4>(qu.x)),usc,ubi));
            du[1]=bfloat4(fma(float4(as_type<uchar4>(qu.y)),usc,ubi));
            du[2]=bfloat4(fma(float4(as_type<uchar4>(qu.z)),usc,ubi));
            du[3]=bfloat4(fma(float4(as_type<uchar4>(qu.w)),usc,ubi));
        } else {
            for (uint i = 0u; i < 4u; ++i) { dg[i] = bfloat4(float4(0.0f)); du[i] = bfloat4(float4(0.0f)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmWg, cG);
        op.run(mA, tSmWu, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                float gv = (float)(bfloat)cG[i];
                float uv = (float)(bfloat)cU[i];
                Y[(uint64_t)row * p.N + col] = (bfloat)(gelu_tanh_f32(gv) * uv);
            }
        }
    }
}

// Move 37: BK=128 double-stepped 4-SG MLX8 NAX (BM=8, BN=32, BK=128) -> HALVES barriers!
kernel void gemm_mlx8_nax_m8_n32_bk128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[8192]; // 2 x (32 x 128) = 16 KB double-buffered!
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW + 4096, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(8, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    // 128 threads load 32 rows x 128 cols = 4096 elems = 32 elems (2 uint4) per thread!
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp, qhi = *(device const uint4*)(wp + 16u);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(qlo.x)),sc,bi)); dst[1]=bfloat4(fma(float4(as_type<uchar4>(qlo.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(qlo.z)),sc,bi)); dst[3]=bfloat4(fma(float4(as_type<uchar4>(qlo.w)),sc,bi));
            dst[4]=bfloat4(fma(float4(as_type<uchar4>(qhi.x)),sc,bi)); dst[5]=bfloat4(fma(float4(as_type<uchar4>(qhi.y)),sc,bi));
            dst[6]=bfloat4(fma(float4(as_type<uchar4>(qhi.z)),sc,bi)); dst[7]=bfloat4(fma(float4(as_type<uchar4>(qhi.w)),sc,bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

// Double-buffered 4-SG BN=32 BK=128 Split-K MLX8 NAX (16 KB smW -> HALVES barriers on down_proj/o_proj!)
kernel void gemm_mlx8_nax_sk_m8_n32_bk128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant Mlx8SkParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 8u;
    uint ks = tgid.z;
    if (n0 >= p.N || m0 >= p.M || ks >= p.sk) return;

    uint k_blocks = p.K >> 7;
    uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    uint k_start = (ks * kb_per) << 7;
    uint k_end = min(p.K, ((ks + 1u) * kb_per) << 7);

    threadgroup bfloat smW[8192];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW + 4096, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(8, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp, qhi = *(device const uint4*)(wp + 16u);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(qlo.x)),sc,bi)); dst[1]=bfloat4(fma(float4(as_type<uchar4>(qlo.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(qlo.z)),sc,bi)); dst[3]=bfloat4(fma(float4(as_type<uchar4>(qlo.w)),sc,bi));
            dst[4]=bfloat4(fma(float4(as_type<uchar4>(qhi.x)),sc,bi)); dst[5]=bfloat4(fma(float4(as_type<uchar4>(qhi.y)),sc,bi));
            dst[6]=bfloat4(fma(float4(as_type<uchar4>(qhi.z)),sc,bi)); dst[7]=bfloat4(fma(float4(as_type<uchar4>(qhi.w)),sc,bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t slice_base = (uint64_t)ks * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) C_part[slice_base + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

// Double-buffered 4-SG BN=32 Split-K MLX8 NAX (8 KB smW -> 2x occupancy + 672 TGs on down_proj!)
kernel void gemm_mlx8_nax_sk_m8_n32_4sg(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant Mlx8SkParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 8u;
    uint ks = tgid.z;
    if (n0 >= p.N || m0 >= p.M || ks >= p.sk) return;

    uint k_blocks = p.K >> 6;
    uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    uint k_start = (ks * kb_per) << 6;
    uint k_end = min(p.K, ((ks + 1u) * kb_per) << 6);

    threadgroup bfloat smW[4096];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW, extents<int32_t, 64, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW + 2048, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 2048u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(q.x)),sc,bi));
            dst[1]=bfloat4(fma(float4(as_type<uchar4>(q.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(q.z)),sc,bi));
            dst[3]=bfloat4(fma(float4(as_type<uchar4>(q.w)),sc,bi));
        } else {
            dst[0]=bfloat4(float4(0.0f)); dst[1]=bfloat4(float4(0.0f));
            dst[2]=bfloat4(float4(0.0f)); dst[3]=bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t slice_base = (uint64_t)ks * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) C_part[slice_base + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

// 2-SG ultra-light MLX8 NAX (BM=8, BN=32, BK=64) -> 64 threads/TG, 8 KB smW -> MASSIVE occupancy for B=8!
kernel void gemm_mlx8_nax_m8_n32_2sg(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[4096];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW, extents<int32_t, 64, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW + 2048, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    // 64 threads load 32 rows x 64 cols = 32 elements (2 uint4) per thread!
    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 2048u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp, qhi = *(device const uint4*)(wp + 16u);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(qlo.x)),sc,bi)); dst[1]=bfloat4(fma(float4(as_type<uchar4>(qlo.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(qlo.z)),sc,bi)); dst[3]=bfloat4(fma(float4(as_type<uchar4>(qlo.w)),sc,bi));
            dst[4]=bfloat4(fma(float4(as_type<uchar4>(qhi.x)),sc,bi)); dst[5]=bfloat4(fma(float4(as_type<uchar4>(qhi.y)),sc,bi));
            dst[6]=bfloat4(fma(float4(as_type<uchar4>(qhi.z)),sc,bi)); dst[7]=bfloat4(fma(float4(as_type<uchar4>(qhi.w)),sc,bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m16(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_m32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// 8-SG double-buffered MLX8 NAX (BM=8 or BM=32, BN=64, BK=64): 1 uint4/thread dequant -> blazing fast for BOTH B=5..8 and B=17..32!
template <int BM>
inline void gemm_mlx8_nax_8sg_impl(
    device bfloat* A, device const uchar* W,
    device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C,
    constant Mlx8Params& p, threadgroup bfloat* smW,
    uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0]=bfloat4(fma(float4(as_type<uchar4>(q.x)),sc,bi));
            dst[1]=bfloat4(fma(float4(as_type<uchar4>(q.y)),sc,bi));
            dst[2]=bfloat4(fma(float4(as_type<uchar4>(q.z)),sc,bi));
            dst[3]=bfloat4(fma(float4(as_type<uchar4>(q.w)),sc,bi));
        } else {
            dst[0]=bfloat4(float4(0.0f)); dst[1]=bfloat4(float4(0.0f));
            dst[2]=bfloat4(float4(0.0f)); dst[3]=bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m8_n64_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_8sg_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_m16_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_8sg_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }
kernel void gemm_mlx8_nax_m32_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]], device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]], constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_8sg_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// Double-buffered 8-SG Q8_0 NAX (BM=8 or BM=32, BN=64, BK=64) for DFlash2 draft!
template <int BM>
inline void gemm_q8_nax_8sg_impl(
    device bfloat* A, device const char* W,
    device const half* S, device const bfloat* aux,
    device void* C, constant Mlx8Params& p, threadgroup bfloat* smW,
    uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 16u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0]=bfloat4(float4(as_type<char4>(q.x))*sc);
            dst[1]=bfloat4(float4(as_type<char4>(q.y))*sc);
            dst[2]=bfloat4(float4(as_type<char4>(q.z))*sc);
            dst[3]=bfloat4(float4(as_type<char4>(q.w))*sc);
        } else {
            dst[0]=bfloat4(float4(0.0f)); dst[1]=bfloat4(float4(0.0f));
            dst[2]=bfloat4(float4(0.0f)); dst[3]=bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_q8_nax_m8_8sg(device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_q8_nax_8sg_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }
kernel void gemm_q8_nax_m16_8sg(device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_q8_nax_8sg_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }
kernel void gemm_q8_nax_m32_8sg(device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_q8_nax_8sg_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

// ============================================================================
// 4b. De-Interleaved Q4_0 Linear & NAX Kernels (for 5L DFlash2 + Q4 Draft Head!)
// ============================================================================

inline float4 q4_lo_f4(uint word, float sc) {
    uchar4 b = as_type<uchar4>(word) & uchar4(0x0Fu);
    return (float4(b) - 8.0f) * sc;
}
inline float4 q4_hi_f4(uint word, float sc) {
    uchar4 b = as_type<uchar4>(word) >> uchar4(4u);
    return (float4(b) - 8.0f) * sc;
}
// Magic-FP16 Q4_0 unpack: 0x6400 | nib = 1024 + nib -> sub 1032.0h = nib - 8 (100% exact, 2x FP16 SIMD rate!)
inline bfloat4 q4_lo_bf4_m16(uint word, half hsc) {
    ushort4 b = ushort4(as_type<uchar4>(word) & uchar4(0x0Fu));
    return bfloat4((as_type<half4>(b | ushort4(0x6400u)) - half4(1032.0h)) * hsc);
}
inline bfloat4 q4_hi_bf4_m16(uint word, half hsc) {
    ushort4 b = ushort4(as_type<uchar4>(word) >> uchar4(4u));
    return bfloat4((as_type<half4>(b | ushort4(0x6400u)) - half4(1032.0h)) * hsc);
}

template <uint NB>
inline void gemv_q4_mb_1r(
    device const bfloat* X, device const uchar* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r, constant Mlx8Params& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        float sc = (float)sr[g];
        uint4 q = *(device const uint4*)(wr + (uint64_t)g * 16u);
        {
            float4 w0 = q4_lo_f4(q.x, sc), w1 = q4_lo_f4(q.y, sc);
            float4 w2 = q4_lo_f4(q.z, sc), w3 = q4_lo_f4(q.w, sc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                a[i] += dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                      + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)));
            }
        }
        {
            float4 w0 = q4_hi_f4(q.x, sc), w1 = q4_hi_f4(q.y, sc);
            float4 w2 = q4_hi_f4(q.z, sc), w3 = q4_hi_f4(q.w, sc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 x01 = xp[0], x23 = xp[1];
                a[i] += dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                      + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)));
            }
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (scap)  s = softcap30_f32(s);
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s; else ((device float*)Y)[idx] = s;
        }
    }
}

kernel void gemv_q4_mb(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* Y [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const uchar* wr = W + (uint64_t)r * (p.K >> 1);
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q4_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q4_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q4_gu_silu_1r(
    device const bfloat* X, device const uchar* gw, device const half* gs,
    device const uchar* uw, device const half* us, device bfloat* Y, uint b0, uint r, constant Mlx8Params& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        float gsc = (float)gs[g], usc = (float)us[g];
        uint4 gq = *(device const uint4*)(gw + (uint64_t)g * 16u);
        uint4 uq = *(device const uint4*)(uw + (uint64_t)g * 16u);
        {
            float4 g0=q4_lo_f4(gq.x,gsc), g1=q4_lo_f4(gq.y,gsc), g2=q4_lo_f4(gq.z,gsc), g3=q4_lo_f4(gq.w,gsc);
            float4 u0=q4_lo_f4(uq.x,usc), u1=q4_lo_f4(uq.y,usc), u2=q4_lo_f4(uq.z,usc), u3=q4_lo_f4(uq.w,usc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                float4 fx0=float4(as_type<bfloat4>(x01.x)), fx1=float4(as_type<bfloat4>(x01.y)),
                       fx2=float4(as_type<bfloat4>(x23.x)), fx3=float4(as_type<bfloat4>(x23.y));
                ag[i] += dot(g0,fx0) + dot(g1,fx1) + dot(g2,fx2) + dot(g3,fx3);
                au[i] += dot(u0,fx0) + dot(u1,fx1) + dot(u2,fx2) + dot(u3,fx3);
            }
        }
        {
            float4 g0=q4_hi_f4(gq.x,gsc), g1=q4_hi_f4(gq.y,gsc), g2=q4_hi_f4(gq.z,gsc), g3=q4_hi_f4(gq.w,gsc);
            float4 u0=q4_hi_f4(uq.x,usc), u1=q4_hi_f4(uq.y,usc), u2=q4_hi_f4(uq.z,usc), u3=q4_hi_f4(uq.w,usc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 x01 = xp[0], x23 = xp[1];
                float4 fx0=float4(as_type<bfloat4>(x01.x)), fx1=float4(as_type<bfloat4>(x01.y)),
                       fx2=float4(as_type<bfloat4>(x23.x)), fx3=float4(as_type<bfloat4>(x23.y));
                ag[i] += dot(g0,fx0) + dot(g1,fx1) + dot(g2,fx2) + dot(g3,fx3);
                au[i] += dot(u0,fx0) + dot(u1,fx1) + dot(u2,fx2) + dot(u3,fx3);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]), ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q4_gate_up_silu_mb(
    device const bfloat* X [[buffer(0)]], device const uchar* Wg [[buffer(1)]], device const half* Sg [[buffer(2)]],
    device const uchar* Wu [[buffer(3)]], device const half* Su [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* gw = Wg + (uint64_t)r * kb, *uw = Wu + (uint64_t)r * kb;
    device const half* gs = Sg + (uint64_t)r * kg, *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q4_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q4_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// Double-buffered 4-SG Q4_0 NAX (BM=8, BN=32, BK=128): 1 thread = 1 full 32-elem Q4 group (1 coalesced uint4)!
kernel void gemm_q4_nax_m8_n32_bk128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[8192];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW + 4096, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(8, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint kb = p.K >> 1;
    uint r_loc = tid >> 2, g_in_bk = tid & 3u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 128u + g_in_bk * 32u);
        if (valid_r) {
            uint g = (k0 >> 5) + g_in_bk;
            half hsc = S[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)g * 16u);
            dst[0] = q4_lo_bf4_m16(q.x, hsc); dst[1] = q4_lo_bf4_m16(q.y, hsc);
            dst[2] = q4_lo_bf4_m16(q.z, hsc); dst[3] = q4_lo_bf4_m16(q.w, hsc);
            dst[4] = q4_hi_bf4_m16(q.x, hsc); dst[5] = q4_hi_bf4_m16(q.y, hsc);
            dst[6] = q4_hi_bf4_m16(q.z, hsc); dst[7] = q4_hi_bf4_m16(q.w, hsc);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

// Double-buffered 8-SG Q4_0 NAX (BM=8/16/32, BN=64, BK=64) for c1 & c4 DFlash2 draft + 2K ingest!
template <int BM>
inline void gemm_q4_nax_8sg_impl(
    device bfloat* A, device const uchar* W,
    device const half* S, device const bfloat* aux,
    device void* C, constant Mlx8Params& p, threadgroup bfloat* smW,
    uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint kb = p.K >> 1;
    uint r_loc = tid >> 2, g_in_bk = (tid >> 1) & 1u, half_g = tid & 1u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint c_base = g_in_bk * 32u + half_g * 8u;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dlo = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 64u + c_base);
        threadgroup bfloat4* dhi = (threadgroup bfloat4*)(smW + buf * 4096u + r_loc * 64u + c_base + 16u);
        if (valid_r) {
            uint g = (k0 >> 5) + g_in_bk;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kb + (uint64_t)g * 16u + half_g * 8u);
            dlo[0] = bfloat4(q4_lo_f4(q.x, sc)); dlo[1] = bfloat4(q4_lo_f4(q.y, sc));
            dhi[0] = bfloat4(q4_hi_f4(q.x, sc)); dhi[1] = bfloat4(q4_hi_f4(q.y, sc));
        } else {
            dlo[0] = bfloat4(float4(0.0f)); dlo[1] = bfloat4(float4(0.0f));
            dhi[0] = bfloat4(float4(0.0f)); dhi[1] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC); else op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_q4_nax_m8_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_q4_nax_8sg_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }
kernel void gemm_q4_nax_m16_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_q4_nax_8sg_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }
kernel void gemm_q4_nax_m32_8sg(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat smW[8192]; gemm_q4_nax_8sg_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

struct DequantMlx8Params { uint32_t N, K; };
kernel void dequant_mlx8_to_bf16(
    device const uchar* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], device const bfloat* B [[buffer(2)]],
    device bfloat* out [[buffer(3)]], constant DequantMlx8Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint total_g = p.N * (p.K >> 6);
    uint g_idx = tgid * 64u + (tid >> 2);
    if (g_idx >= total_g) return;
    uint sub = tid & 3u;
    float sc = (float)S[g_idx], bi = (float)B[g_idx];
    uint64_t off = (uint64_t)g_idx * 64u + sub * 16u;
    uint4 q = *(device const uint4*)(W + off);
    device bfloat4* dst = (device bfloat4*)(out + off);
    dst[0]=bfloat4(fma(float4(as_type<uchar4>(q.x)),sc,bi)); dst[1]=bfloat4(fma(float4(as_type<uchar4>(q.y)),sc,bi));
    dst[2]=bfloat4(fma(float4(as_type<uchar4>(q.z)),sc,bi)); dst[3]=bfloat4(fma(float4(as_type<uchar4>(q.w)),sc,bi));
}

// ============================================================================
// 4. Q8_0 Linear Kernels (for 5L DFlash2!)
// ============================================================================

struct Q8GemvParams { uint32_t M, N, K, flags; };
template <uint NB>
inline void gemv_q8_mb_1r(
    device const bfloat* X, device const char* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        uint4 qlo = *(device const uint4*)(wr + k), qhi = *(device const uint4*)(wr + k + 16u);
        float4 w0=float4(as_type<char4>(qlo.x)),w1=float4(as_type<char4>(qlo.y)),w2=float4(as_type<char4>(qlo.z)),w3=float4(as_type<char4>(qlo.w)),
               w4=float4(as_type<char4>(qhi.x)),w5=float4(as_type<char4>(qhi.y)),w6=float4(as_type<char4>(qhi.z)),w7=float4(as_type<char4>(qhi.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = dot(w0,float4(as_type<bfloat4>(x01.x)))+dot(w1,float4(as_type<bfloat4>(x01.y)))
                     + dot(w2,float4(as_type<bfloat4>(x23.x)))+dot(w3,float4(as_type<bfloat4>(x23.y)))
                     + dot(w4,float4(as_type<bfloat4>(x45.x)))+dot(w5,float4(as_type<bfloat4>(x45.y)))
                     + dot(w6,float4(as_type<bfloat4>(x67.x)))+dot(w7,float4(as_type<bfloat4>(x67.y)));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s; else ((device float*)Y)[idx] = s;
        }
    }
}

kernel void gemv_q8_mb(
    device const bfloat* X [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* Y [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const char* wr = W + (uint64_t)r * p.K;
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q8_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q8_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q8_gu_silu_1r(
    device const bfloat* X, device const char* gw, device const half* gs,
    device const char* uw, device const half* us, device bfloat* Y, uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        uint4 gq0 = *(device const uint4*)(gw + k), gq1 = *(device const uint4*)(gw + k + 16u);
        uint4 uq0 = *(device const uint4*)(uw + k), uq1 = *(device const uint4*)(uw + k + 16u);
        float4 g0=float4(as_type<char4>(gq0.x)),g1=float4(as_type<char4>(gq0.y)),g2=float4(as_type<char4>(gq0.z)),g3=float4(as_type<char4>(gq0.w)),
               g4=float4(as_type<char4>(gq1.x)),g5=float4(as_type<char4>(gq1.y)),g6=float4(as_type<char4>(gq1.z)),g7=float4(as_type<char4>(gq1.w));
        float4 u0=float4(as_type<char4>(uq0.x)),u1=float4(as_type<char4>(uq0.y)),u2=float4(as_type<char4>(uq0.z)),u3=float4(as_type<char4>(uq0.w)),
               u4=float4(as_type<char4>(uq1.x)),u5=float4(as_type<char4>(uq1.y)),u6=float4(as_type<char4>(uq1.z)),u7=float4(as_type<char4>(uq1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float4 fx0=float4(as_type<bfloat4>(x01.x)),fx1=float4(as_type<bfloat4>(x01.y)),
                   fx2=float4(as_type<bfloat4>(x23.x)),fx3=float4(as_type<bfloat4>(x23.y)),
                   fx4=float4(as_type<bfloat4>(x45.x)),fx5=float4(as_type<bfloat4>(x45.y)),
                   fx6=float4(as_type<bfloat4>(x67.x)),fx7=float4(as_type<bfloat4>(x67.y));
            float tg = dot(g0,fx0)+dot(g1,fx1)+dot(g2,fx2)+dot(g3,fx3)+dot(g4,fx4)+dot(g5,fx5)+dot(g6,fx6)+dot(g7,fx7);
            float tu = dot(u0,fx0)+dot(u1,fx1)+dot(u2,fx2)+dot(u3,fx3)+dot(u4,fx4)+dot(u5,fx5)+dot(u6,fx6)+dot(u7,fx7);
            ag[i] = fma(tg, gsc, ag[i]); au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]), ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q8_gate_up_silu_mb(
    device const bfloat* X [[buffer(0)]], device const char* Wg [[buffer(1)]], device const half* Sg [[buffer(2)]],
    device const char* Wu [[buffer(3)]], device const half* Su [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 5;
    device const char* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const half* gs = Sg + (uint64_t)r * kg, *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q8_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q8_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 5. Argmax + 2-Stage Parallel Top-16
// ============================================================================

struct ArgmaxParams { uint32_t B, V, chunks; };
inline void merge_top2(thread float& v1, thread int32_t& i1, thread float& v2, float ov1, int32_t oi1, float ov2) {
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = max(v1, ov2); v1 = ov1; i1 = oi1; }
    else if (ov1 > v2) { v2 = ov1; }
}

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]], device float* part_val [[buffer(1)]],
    device int32_t* part_idx [[buffer(2)]], device float* part_val2 [[buffer(3)]],
    constant ArgmaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float best_v = -INFINITY, sec_v = -INFINITY; int32_t best_i = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > best_v) { sec_v = best_v; best_v = v; best_i = (int32_t)i; }
        else if (v > sec_v) { sec_v = v; }
    }
    threadgroup float sv[8], sv2[8]; threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY; best_i = (lane < 8u) ? si[lane] : 0; sec_v = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        if (lane == 0u) { uint64_t idx = (uint64_t)b * p.chunks + chunk; part_val[idx] = best_v; part_idx[idx] = best_i; part_val2[idx] = sec_v; }
    }
}

kernel void argmax_f32_stage2(
    device const float* part_val [[buffer(0)]], device const int32_t* part_idx [[buffer(1)]],
    device const float* part_val2 [[buffer(2)]], device int32_t* out_tok [[buffer(3)]],
    device float* out_margin [[buffer(4)]], constant ArgmaxParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid; if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks, *pv2 = part_val2 + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, sec_v = -INFINITY; int32_t best_i = 0;
    for (uint i = tid; i < p.chunks; i += 256u) merge_top2(best_v, best_i, sec_v, pv[i], pi[i], pv2[i]);
    threadgroup float sv[8], sv2[8]; threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY; best_i = (lane < 8u) ? si[lane] : 0; sec_v = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        if (lane == 0u) { out_tok[b] = best_i; out_margin[b] = best_v - sec_v; }
    }
}

kernel void topk16_f32_stage1(
    device const float* logits [[buffer(0)]], device float* part_vals [[buffer(1)]],
    device int32_t* part_ids [[buffer(2)]], constant ArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[2] = {-INFINITY, -INFINITY}; int32_t li[2] = {0, 0};
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > lv[1]) {
            if (v > lv[0]) { lv[1] = lv[0]; li[1] = li[0]; lv[0] = v; li[0] = (int32_t)i; }
            else           { lv[1] = v; li[1] = (int32_t)i; }
        }
    }
    uint ptr = 0u; threadgroup float sv[8]; threadgroup int32_t si[8];
    uint64_t out_base = ((uint64_t)b * p.chunks + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < 2u) ? lv[ptr] : -INFINITY; int32_t mi = (ptr < 2u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY; mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[out_base + k] = mv; part_ids[out_base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 2u && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk16_f32_stage2(
    device const float* part_vals [[buffer(0)]], device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]], device int32_t* out_ids [[buffer(3)]],
    constant ArgmaxParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid; if (b >= p.B) return;
    uint total = p.chunks * 16u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}; int32_t li[4] = {0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[3]) {
            if (v > lv[0])      { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=lv[0]; li[1]=li[0]; lv[0]=v; li[0]=id; }
            else if (v > lv[1]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=v; li[1]=id; }
            else if (v > lv[2]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=v; li[2]=id; }
            else                { lv[3]=v; li[3]=id; }
        }
    }
    uint ptr = 0u; threadgroup float sv[8]; threadgroup int32_t si[8];
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < 4u) ? lv[ptr] : -INFINITY; int32_t mi = (ptr < 4u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY; mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { out_vals[(uint64_t)b * 16u + k] = mv; out_ids[(uint64_t)b * 16u + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 4u && li[ptr] == si[0]) ++ptr;
    }
}

// ============================================================================
// 6. Gemma-4 Sliding Attention (HD=256, 32 Q, 16 KV, ring=2048, win=1024, scale=1.0)
// ============================================================================

struct G4SwaPrepParams {
    uint32_t B, q_heads, kv_heads, qkv_dim, ring_cap, q_head_major, slot_stride;
    float rope_theta, eps;
};
// Grid = (32 + 16 + 16 = 64, B), TG = (256)
kernel void g4_swa_prep_kv_write(
    device const bfloat* qkv      [[buffer(0)]], // [B, 16384]: Q(8192) + K(4096) + V(4096)
    device const bfloat* q_norm_w [[buffer(1)]], // [256]
    device const bfloat* k_norm_w [[buffer(2)]], // [256]
    device const int32_t* slot_ids[[buffer(3)]], // [B]
    device const uint32_t* pos_ids[[buffer(4)]], // [B]
    device bfloat* q_out          [[buffer(5)]], // [B, 32, 256] or [32, B, 256]
    device bfloat* k_ring         [[buffer(6)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* v_ring         [[buffer(7)]], // [MAX_SLOTS, 16, ring_cap, 256]
    constant G4SwaPrepParams& p   [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hid = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint pos = pos_ids[b], slot = (uint)slot_ids[b];
    uint rp = pos & (p.ring_cap - 1u);
    device const bfloat* row = qkv + (uint64_t)b * p.qkv_dim;
    threadgroup float sbuf[8], tmp[256];

    if (hid < p.q_heads) {
        uint h = hid;
        float v = (float)row[h * 256u + tid];
        float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
        tmp[tid] = (float)(bfloat)(v * inv * (float)q_norm_w[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fi = (tid < 128u) ? tid : (tid - 128u);
        float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
        float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
        float x0 = tmp[fi], x1 = tmp[fi + 128u];
        bfloat rv = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
        uint64_t dst = (p.q_head_major == 2u) ? ((((uint64_t)(h >> 1) * p.B + b) * 2u + (h & 1u)) * 256u + tid)
                     : (p.q_head_major == 1u) ? (((uint64_t)h * p.B + b) * 256u + tid)
                                              : (((uint64_t)b * p.q_heads + h) * 256u + tid);
        q_out[dst] = rv;
    } else if (hid < p.q_heads + p.kv_heads) {
        uint kvh = hid - p.q_heads;
        float v = (float)row[p.q_heads * 256u + kvh * 256u + tid];
        float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
        tmp[tid] = (float)(bfloat)(v * inv * (float)k_norm_w[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fi = (tid < 128u) ? tid : (tid - 128u);
        float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
        float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
        float x0 = tmp[fi], x1 = tmp[fi + 128u];
        uint64_t kv_off = (uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.ring_cap + rp) * 256u + tid;
        k_ring[kv_off] = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
    } else {
        uint kvh = hid - p.q_heads - p.kv_heads;
        if (kvh >= p.kv_heads) return;
        float v = (float)row[(p.q_heads + p.kv_heads) * 256u + kvh * 256u + tid];
        float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
        uint64_t kv_off = (uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.ring_cap + rp) * 256u + tid;
        v_ring[kv_off] = (bfloat)(v * inv);
    }
}

struct G4SwaAttnParams { uint32_t B, start_pos, slot, q_heads, kv_heads, window, ring_cap, slot_stride; };
// Decode SDPA for Gemma-4 Sliding Attention (HD=256, scale=1.0, window=1024)
// Grid = (32, B), TG = (256)
kernel void g4_swa_decode_256(
    device const bfloat* q_in      [[buffer(0)]],
    device const bfloat* k_ring    [[buffer(1)]],
    device const bfloat* v_ring    [[buffer(2)]],
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* out             [[buffer(5)]],
    constant G4SwaAttnParams& p    [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads); // 32 / 16 = 2
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;
    uint kv_start = (kv_end > p.window) ? (kv_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]);
    float4 q1 = float4(qp[lane * 2u + 1u]);

    device const bfloat* kb = k_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device const bfloat* vb = v_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = kv_start + sg; pos < kv_end; pos += 8u) {
        uint rp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)rp * 256u);
        float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)rp * 256u);
        o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be;
        o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)b * p.q_heads + h) * 256u);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l);
    }
}

// Multi-Query 4-token/TG Sliding Attention Decode (HD=256, scale=1.0): reads KV ONCE for 4 consecutive tokens -> 4x less KV BW!
// Grid = (32, ceil(B / 4)), TG = (256) (8 SGs split KV positions; each lane holds 4 tokens x 2 float4!)
kernel void g4_swa_decode_256_b4(
    device const bfloat* q_in      [[buffer(0)]],
    device const bfloat* k_ring    [[buffer(1)]],
    device const bfloat* v_ring    [[buffer(2)]],
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* out             [[buffer(5)]],
    constant G4SwaAttnParams& p    [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b0 = tgid.y * 4u;
    if (h >= p.q_heads || b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b0];
    uint p0 = pos_ids[b0];
    uint pmax = pos_ids[b0 + nb - 1u];
    uint kv_end = pmax + 1u;
    uint kv_start = (p0 + 1u > p.window) ? (p0 + 1u - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    float4 q0[4], q1[4], o0[4], o1[4];
    float m[4], l[4];
    uint qpos[4], qwin[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        if (i < nb) {
            device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)(b0 + i) * p.q_heads + h) * 256u);
            q0[i] = float4(qp[lane * 2u + 0u]); q1[i] = float4(qp[lane * 2u + 1u]);
            qpos[i] = pos_ids[b0 + i];
            qwin[i] = (qpos[i] + 1u > p.window) ? (qpos[i] + 1u - p.window) : 0u;
        } else {
            q0[i] = float4(0.0f); q1[i] = float4(0.0f); qpos[i] = 0u; qwin[i] = 0u;
        }
        m[i] = -INFINITY; l[i] = 0.0f; o0[i] = float4(0.0f); o1[i] = float4(0.0f);
    }

    device const bfloat* kb = k_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device const bfloat* vb = v_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    for (uint pos = kv_start + sg; pos < kv_end; pos += 8u) {
        uint rp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)rp * 256u);
        float4 k0 = float4(kp[lane * 2u + 0u]), k1 = float4(kp[lane * 2u + 1u]);
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)rp * 256u);
        float4 v0 = float4(vp[lane * 2u + 0u]), v1 = float4(vp[lane * 2u + 1u]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            float sc = simd_sum(dot(q0[i], k0) + dot(q1[i], k1));
            if (i < nb && pos >= qwin[i] && pos <= qpos[i]) {
                float mn = max(m[i], sc);
                float a = (m[i] == -INFINITY) ? 0.0f : exp(m[i] - mn), be = exp(sc - mn);
                l[i] = l[i] * a + be; m[i] = mn;
                o0[i] = o0[i] * a + v0 * be;
                o1[i] = o1[i] * a + v1 * be;
            }
        }
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    for (uint i = 0u; i < nb; ++i) {
        if (lane == 0u) { tg_m[sg] = m[i]; tg_l[sg] = l[i]; }
        tg_o0[sg][lane] = o0[i]; tg_o1[sg][lane] = o1[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
            float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_m[s] > -INFINITY) {
                    float w = exp(tg_m[s] - gm);
                    gl += tg_l[s] * w; go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w;
                }
            }
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)(b0 + i) * p.q_heads + h) * 256u);
            dst[lane * 2u + 0u] = bfloat4(go0 * inv_l);
            dst[lane * 2u + 1u] = bfloat4(go1 * inv_l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched BM=8 NAX Verify Attention for SWA (HD=256, scale=1.0, ring_cap=4096, win=1024):
// Reads KV ONCE per 8-token speculative block (8x less KV BW!), works for c1 (32 TGs) AND c2..c4 (64..128 TGs)!
// Grid = (32 Q heads, B_streams), TG = (128) (4 SGs), q_in layout = [B_tot, 32, 256] (NO prep change needed!)
kernel void g4_swa_verify_nax_256(
    device const bfloat* q_in      [[buffer(0)]], // [B_tot, 32, 256]
    device bfloat* k_ring          [[buffer(1)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* v_ring          [[buffer(2)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device const int32_t* slot_ids [[buffer(3)]], // [B_tot]
    device const uint32_t* pos_ids [[buffer(4)]], // [B_tot]
    device bfloat* out             [[buffer(5)]], // [B_tot, 32, 256]
    constant G4SwaAttnParams& p    [[buffer(6)]], // p.B = B_tot, p.start_pos = block_size (8)
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, st = tgid.y;
    uint b0, q_cnt;
    if (p.start_pos == 0u) {
        b0 = 0u;
        for (uint s = 0u; s < st; ++s) b0 += (p.slot >> (s * 4u)) & 0xFu;
        q_cnt = (p.slot >> (st * 4u)) & 0xFu;
        if (h >= p.q_heads || b0 >= p.B || q_cnt == 0u) return;
    } else {
        uint bs = p.start_pos;
        b0 = st * bs;
        if (h >= p.q_heads || b0 >= p.B) return;
        q_cnt = min(bs, p.B - b0);
    }
    uint slot = (uint)slot_ids[b0];
    uint q_min_pos = pos_ids[b0];
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup bfloat smQ[8][256];
    threadgroup float  smS[8][64];
    threadgroup bfloat smP[8][64];
    threadgroup float  sm_m[8], sm_l[8], sm_alpha[8];

    // Load Q[b0..b0+q_cnt-1, h, 0..255] into smQ[8][256] (4 KB!)
    for (uint r = 0u; r < 8u; ++r) {
        if (r < q_cnt) {
            device const bfloat2* qp = (device const bfloat2*)(q_in + ((uint64_t)(b0 + r) * p.q_heads + h) * 256u);
            *(threadgroup bfloat2*)(&smQ[r][tid * 2u]) = qp[tid];
        } else {
            *(threadgroup bfloat2*)(&smQ[r][tid * 2u]) = bfloat2(0.0bf, 0.0bf);
        }
    }
    if (tid < 8u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = q_min_pos + q_cnt;
    uint kv_min = (q_min_pos + 1u > p.window) ? (q_min_pos + 1u - p.window) : 0u;
    uint k_start = kv_min & ~63u;
    uint mask = p.ring_cap - 1u;

    device bfloat* k_base = k_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 256, 8>, tensor_inline>(&smQ[0][0], extents<int32_t, 256, 8>());
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 8>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 8>());

    constexpr auto descQK = matmul2d_descriptor(8, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(8, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    for (uint k0 = k_start; k0 < kv_end; k0 += 64u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 8u; rr += 4u) {
            uint qpos = q_min_pos + rr;
            uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
            uint c0 = lane, c1 = lane + 32u;
            uint p0_pos = k0 + c0, p1_pos = k0 + c1;
            bool v0 = (rr < q_cnt) && (p0_pos >= win_lo) && (p0_pos <= qpos);
            bool v1 = (rr < q_cnt) && (p1_pos >= win_lo) && (p1_pos <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            constexpr float LOG2E = 1.4426950408889634f;
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
            float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
            float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(b0 + rr) * p.q_heads + h) * 256u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
            }
        }
    }
}

// Move 37: 8-SG BQ=64 KV-Head-Outer SLC-Friendly NAX FlashAttention-2 for SWA (HD=256, scale=1.0)
// Grid = (ceil(B / 64), 32 Q heads), TG = (256) -> halves KV reads & keeps each KV head hot in SLC!
kernel void g4_swa_prefill_nax_256_bq64(
    device bfloat* q_hm         [[buffer(0)]], // [32, B, 256]
    device bfloat* k_ring       [[buffer(1)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* v_ring       [[buffer(2)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* out          [[buffer(3)]], // [B, 32, 256]
    constant G4SwaAttnParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint qb0 = tgid.x * 64u, h = tgid.y;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(64u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[64][64];
    threadgroup bfloat smP[64][64];
    threadgroup float  sm_m[64], sm_l[64], sm_alpha[64];
    if (tid < 64u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_min_pos = p.start_pos + qb0;
    uint kv_end = q_min_pos + q_cnt;
    uint kv_min = (q_min_pos + 1u > p.window) ? (q_min_pos + 1u - p.window) : 0u;
    uint k_start = kv_min & ~63u;
    uint mask = p.ring_cap - 1u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    for (uint k0 = k_start; k0 < kv_end; k0 += 64u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 64u; rr += 8u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
            uint c0 = lane, c1 = lane + 32u;
            uint p0_pos = k0 + c0, p1_pos = k0 + c1;
            bool v0 = (rr < q_cnt) && (p0_pos >= win_lo) && (p0_pos <= qpos);
            bool v1 = (rr < q_cnt) && (p1_pos >= win_lo) && (p1_pos <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float e0 = v0 ? exp(s0 - mn) : 0.0f;
            float e1 = v1 ? exp(s1 - mn) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
            }
        }
    }
}

// NAX FlashAttention-2 Prefill for Gemma-4 Sliding Attention (BQ=32, BK=64, HD=256, scale=1.0, ring=2048!)
// Grid = (32, ceil(B / 32)), TG = (128)
kernel void g4_swa_prefill_nax_256(
    device bfloat* q_hm         [[buffer(0)]], // [32, B, 256]
    device bfloat* k_ring       [[buffer(1)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* v_ring       [[buffer(2)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* out          [[buffer(3)]], // [B, 32, 256]
    constant G4SwaAttnParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_min_pos = p.start_pos + qb0;
    uint kv_end = q_min_pos + q_cnt;
    uint kv_min = (q_min_pos + 1u > p.window) ? (q_min_pos + 1u - p.window) : 0u;
    uint k_start = kv_min & ~63u; // 64-aligned tile start -> never wraps mid-tile inside ring_cap=2048!
    uint mask = p.ring_cap - 1u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    uint max_win_lo = (kv_end > p.window) ? (kv_end - p.window) : 0u;
    for (uint k0 = k_start; k0 < kv_end; k0 += 64u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i]; // scale = 1.0!
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_cnt == 32u) && (k0 >= max_win_lo) && (k0 + 63u <= q_min_pos);
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                uint c0 = lane, c1 = lane + 32u;
                float s0 = smS[rr][c0], s1 = smS[rr][c1];
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = metal::fast::exp2((s0 - mn) * LOG2E);
                float e1 = metal::fast::exp2((s1 - mn) * LOG2E);
                float ps = simd_sum(e0 + e1);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                uint qpos = p.start_pos + qb0 + rr;
                uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
                uint c0 = lane, c1 = lane + 32u;
                uint p0_pos = k0 + c0, p1_pos = k0 + c1;
                bool v0 = (rr < q_cnt) && (p0_pos >= win_lo) && (p0_pos <= qpos);
                bool v1 = (rr < q_cnt) && (p1_pos >= win_lo) && (p1_pos <= qpos);
                float s0 = v0 ? smS[rr][c0] : -INFINITY;
                float s1 = v1 ? smS[rr][c1] : -INFINITY;
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
                float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
                float ps = simd_sum(e0 + e1);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 7. Gemma-4 Global Attention (HD=512, 32 Q, 4 KV, k_eq_v=True, Proportional RoPE 25%, scale=1.0)
//    Elastic Paged KV Pool: PAGE_TOKENS=1024 (1<<10), [POOL_PAGES, 4, 1024, 512] BF16
// ============================================================================

struct G4FaPrepParams {
    uint32_t B, q_heads, kv_heads, qkv_dim, max_pages, q_head_major, pad0;
    float rope_theta, eps;
};
// Grid = (32 + 4 = 36, B), TG = (256) (each thread handles d=tid and d2=tid+256!)
kernel void g4_fa_prep_keqv_512(
    device const bfloat* qk        [[buffer(0)]], // [B, 18432]: Q(16384) + K(2048)
    device const bfloat* q_norm_w  [[buffer(1)]], // [512]
    device const bfloat* k_norm_w  [[buffer(2)]], // [512]
    device const int32_t* slot_ids [[buffer(3)]], // [B]
    device const uint32_t* pos_ids [[buffer(4)]], // [B]
    device bfloat* q_out           [[buffer(5)]], // [B, 32, 512] or [32, B, 512]
    device bfloat* k_cache         [[buffer(6)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* v_cache         [[buffer(7)]], // [POOL_PAGES, 4, 1024, 512]
    device const uint32_t* page_table [[buffer(8)]], // [MAX_SLOTS, max_pages]
    constant G4FaPrepParams& p     [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hid = tgid.x, b = tgid.y;
    if (b >= p.B || hid >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b], slot = (uint)slot_ids[b];
    device const bfloat* row = qk + (uint64_t)b * p.qkv_dim;
    threadgroup float sbuf[8];

    if (hid < p.q_heads) {
        uint h = hid;
        device const bfloat* src = row + h * 512u;
        float v0 = (float)src[tid], v1 = (float)src[tid + 256u];
        float inv = metal::precise::rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)q_norm_w[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)q_norm_w[tid + 256u]);
        // Proportional RoPE: only tid < 64 rotates (paired with tid + 256), exponent = 2*tid / 512.0!
        float r0 = n0, r1 = n1;
        if (tid < 64u) {
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * tid) / 512.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            r0 = n0 * c - n1 * s;
            r1 = n1 * c + n0 * s;
        }
        uint64_t dst = (p.q_head_major == 2u) ? ((((uint64_t)(h >> 3) * p.B + b) * 8u + (h & 7u)) * 512u)
                     : (p.q_head_major == 1u) ? (((uint64_t)h * p.B + b) * 512u)
                                              : (((uint64_t)b * p.q_heads + h) * 512u);
        q_out[dst + tid]        = (bfloat)r0;
        q_out[dst + tid + 256u] = (bfloat)r1;
    } else {
        uint kvh = hid - p.q_heads;
        device const bfloat* src = row + p.q_heads * 512u + kvh * 512u;
        float v0 = (float)src[tid], v1 = (float)src[tid + 256u];
        float inv = metal::precise::rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
        uint phys_pg = page_table[(uint64_t)slot * p.max_pages + (pos >> 10)];
        uint pg_off  = pos & 1023u;
        uint64_t kv_off = (((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull + pg_off) * 512ull;
        // k_eq_v: V = RMSNormNoScale(raw K) BEFORE k_norm!
        v_cache[kv_off + tid]        = (bfloat)(v0 * inv);
        v_cache[kv_off + tid + 256u] = (bfloat)(v1 * inv);
        // K = ProportionalRoPE(RMSNorm(raw K, k_norm))
        float n0 = (float)(bfloat)(v0 * inv * (float)k_norm_w[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)k_norm_w[tid + 256u]);
        float r0 = n0, r1 = n1;
        if (tid < 64u) {
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * tid) / 512.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            r0 = n0 * c - n1 * s;
            r1 = n1 * c + n0 * s;
        }
        k_cache[kv_off + tid]        = (bfloat)r0;
        k_cache[kv_off + tid + 256u] = (bfloat)r1;
    }
}

struct G4FaAttnParams { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, pad0; };
// Decode SDPA for Gemma-4 Global Attention (HD=512, scale=1.0, Elastic Paged KV Pool)
// Grid = (32, B), TG = (256) (8 SGs x 32 lanes, 4x float4 = 16 dims/lane -> 512 dims!)
kernel void g4_fa_decode_512(
    device const bfloat* q_in         [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const int32_t* slot_ids    [[buffer(3)]],
    device const uint32_t* pos_ids    [[buffer(4)]],
    device bfloat* out                [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    constant G4FaAttnParams& p        [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads); // 32 / 4 = 8
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 512u);
    float4 q0 = float4(qp[lane * 4u + 0u]), q1 = float4(qp[lane * 4u + 1u]);
    float4 q2 = float4(qp[lane * 4u + 2u]), q3 = float4(qp[lane * 4u + 3u]);

    device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages;
    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    for (uint pg_base = 0u; pg_base < kv_end; pg_base += 1024u) {
        uint phys_pg = pt[pg_base >> 10];
        uint pg_len  = min(1024u, kv_end - pg_base);
        device const bfloat* kb = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device const bfloat* vb = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        for (uint lp = sg; lp < pg_len; lp += 8u) {
            device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)lp * 512u);
            float sc = simd_sum(dot(q0, float4(kp[lane * 4u + 0u])) + dot(q1, float4(kp[lane * 4u + 1u]))
                              + dot(q2, float4(kp[lane * 4u + 2u])) + dot(q3, float4(kp[lane * 4u + 3u])));
            float mn = max(m, sc);
            float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
            l = l * a + be; m = mn;
            device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)lp * 512u);
            o0 = o0 * a + float4(vp[lane * 4u + 0u]) * be;
            o1 = o1 * a + float4(vp[lane * 4u + 1u]) * be;
            o2 = o2 * a + float4(vp[lane * 4u + 2u]) * be;
            o3 = o3 * a + float4(vp[lane * 4u + 3u]) * be;
        }
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32], tg_o2[8][32], tg_o3[8][32]; // 16 KB
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1; tg_o2[sg][lane] = o2; tg_o3[sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f), go2 = float4(0.0f), go3 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w;
                go2 += tg_o2[s][lane] * w; go3 += tg_o3[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)b * p.q_heads + h) * 512u);
        dst[lane * 4u + 0u] = bfloat4(go0 * inv_l); dst[lane * 4u + 1u] = bfloat4(go1 * inv_l);
        dst[lane * 4u + 2u] = bfloat4(go2 * inv_l); dst[lane * 4u + 3u] = bfloat4(go3 * inv_l);
    }
}

// Batched BM=8 NAX Verify Attention for Global FA (HD=512, scale=1.0, Elastic Paged KV Pool)
// Grid = (32 Q heads, B_streams), TG = (128)
kernel void g4_fa_verify_nax_512(
    device const bfloat* q_in         [[buffer(0)]], // [B_tot, 32, 512]
    device bfloat* k_cache            [[buffer(1)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* v_cache            [[buffer(2)]], // [POOL_PAGES, 4, 1024, 512]
    device const int32_t* slot_ids    [[buffer(3)]],
    device const uint32_t* pos_ids    [[buffer(4)]],
    device bfloat* out                [[buffer(5)]], // [B_tot, 32, 512]
    device const uint32_t* page_table [[buffer(6)]],
    constant G4FaAttnParams& p        [[buffer(7)]], // p.B = B_tot, p.start_pos = block_size
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, st = tgid.y;
    uint b0, q_cnt;
    if (p.start_pos == 0u) {
        b0 = 0u;
        for (uint s = 0u; s < st; ++s) b0 += (p.slot >> (s * 4u)) & 0xFu;
        q_cnt = (p.slot >> (st * 4u)) & 0xFu;
        if (h >= p.q_heads || b0 >= p.B || q_cnt == 0u) return;
    } else {
        uint bs = p.start_pos;
        b0 = st * bs;
        if (h >= p.q_heads || b0 >= p.B) return;
        q_cnt = min(bs, p.B - b0);
    }
    uint slot = (uint)slot_ids[b0];
    uint q_min_pos = pos_ids[b0];
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup bfloat smQ[8][512];
    threadgroup float  smS[8][64];
    threadgroup bfloat smP[8][64];
    threadgroup float  sm_m[8], sm_l[8], sm_alpha[8];

    for (uint r = 0u; r < 8u; ++r) {
        if (r < q_cnt) {
            device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)(b0 + r) * p.q_heads + h) * 512u);
            *(threadgroup bfloat4*)(&smQ[r][tid * 4u]) = qp[tid];
        } else {
            *(threadgroup bfloat4*)(&smQ[r][tid * 4u]) = bfloat4(0.0bf);
        }
    }
    if (tid < 8u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = q_min_pos + q_cnt;
    device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 512, 8>, tensor_inline>(&smQ[0][0], extents<int32_t, 512, 8>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 8>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 8>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(8, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(8, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f; }

    auto mQ0 = tQ.slice(0, 0), mQ1 = tQ.slice(256, 0);

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, kv_end - (k0 & ~1023u));
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));

        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(tK.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        auto mK0 = tK.slice(0,   (int32_t)pg_off);
        auto mK1 = tK.slice(256, (int32_t)pg_off);
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 8u; rr += 4u) {
            uint qpos = q_min_pos + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float e0 = v0 ? exp(s0 - mn) : 0.0f;
            float e1 = v1 ? exp(s1 - mn) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a; cO2[i] *= a; cO3[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)pg_off);
        auto mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off);
        auto mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        opPV.run(tP, mV2, cO2);
        opPV.run(tP, mV3, cO3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(b0 + rr) * p.q_heads + h) * 512u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
                out[dst + 256u + col] = (bfloat)(cO2[i] * inv_l);
                out[dst + 384u + col] = (bfloat)(cO3[i] * inv_l);
            }
        }
    }
}

// Move 37: 8-SG BQ=64 KV-Head-Outer SLC-Friendly NAX FlashAttention-2 for Global FA (HD=512, scale=1.0, Elastic Paged KV Pool)
// Grid = (ceil(B / 64), 32 Q heads), TG = (256)
kernel void g4_fa_prefill_nax_512_bq64(
    device bfloat* q_hm               [[buffer(0)]], // [32, B, 512]
    device bfloat* k_cache            [[buffer(1)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* v_cache            [[buffer(2)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* out                [[buffer(3)]], // [B, 32, 512]
    device const uint32_t* page_table [[buffer(4)]],
    constant G4FaAttnParams& p        [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint qb0 = tgid.x * 64u, h = tgid.y;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(64u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[64][64];
    threadgroup bfloat smP[64][64];
    threadgroup float  sm_m[64], sm_l[64], sm_alpha[64];
    if (tid < 64u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 512u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(512, (int32_t)p.B));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 64>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ0 = tQ.slice(0, (int32_t)qb0);
    auto mQ1 = tQ.slice(256, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; }

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, kv_end - (k0 & ~1023u));
        uint k_cnt    = min(64u, kv_end - k0);
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto mK0 = tK.slice(0, (int32_t)pg_off);
        auto mK1 = tK.slice(256, (int32_t)pg_off);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr float LOG2E = 1.4426950408889634f;
        bool full_valid = (q_cnt == 64u) && (k_cnt == 64u) && (k0 + 63u <= p.start_pos + qb0);
        if (full_valid) {
            for (uint rr = sg; rr < 64u; rr += 8u) {
                uint c0 = lane, c1 = lane + 32u;
                float s0 = smS[rr][c0], s1 = smS[rr][c1];
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = metal::fast::exp2((s0 - mn) * LOG2E), e1 = metal::fast::exp2((s1 - mn) * LOG2E);
                float ps = simd_sum(e0 + e1);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 64u; rr += 8u) {
                uint qpos = p.start_pos + qb0 + rr;
                uint c0 = lane, c1 = lane + 32u;
                bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
                bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
                float s0 = v0 ? smS[rr][c0] : -INFINITY;
                float s1 = v1 ? smS[rr][c1] : -INFINITY;
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f, e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
                float ps = simd_sum(e0 + e1);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i]*=a; cO1[i]*=a; cO2[i]*=a; cO3[i]*=a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)pg_off); auto mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off); auto mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0); opPV.run(tP, mV1, cO1); opPV.run(tP, mV2, cO2); opPV.run(tP, mV3, cO3);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 512u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
                out[dst + 256u + col] = (bfloat)(cO2[i] * inv_l);
                out[dst + 384u + col] = (bfloat)(cO3[i] * inv_l);
            }
        }
    }
}

// NAX FlashAttention-2 Prefill for Gemma-4 Global Attention (BQ=32, BK=64, HD=512, scale=1.0, Elastic Paged KV Pool)
// Grid = (32, ceil(B / 32)), TG = (128)
kernel void g4_fa_prefill_nax_512(
    device bfloat* q_hm               [[buffer(0)]], // [32, B, 512]
    device bfloat* k_cache            [[buffer(1)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* v_cache            [[buffer(2)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* out                [[buffer(3)]], // [B, 32, 512]
    device const uint32_t* page_table [[buffer(4)]],
    constant G4FaAttnParams& p        [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 512u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(512, (int32_t)p.B));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ0 = tQ.slice(0, (int32_t)qb0);
    auto mQ1 = tQ.slice(256, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; }

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, kv_end - (k0 & ~1023u));
        uint k_cnt    = min(64u, kv_end - k0);
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto mK0 = tK.slice(0, (int32_t)pg_off);
        auto mK1 = tK.slice(256, (int32_t)pg_off);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i]; // scale = 1.0!
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float e0 = v0 ? exp(s0 - mn) : 0.0f, e1 = v1 ? exp(s1 - mn) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i]*=a; cO1[i]*=a; cO2[i]*=a; cO3[i]*=a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)pg_off); auto mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off); auto mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0); opPV.run(tP, mV1, cO1); opPV.run(tP, mV2, cO2); opPV.run(tP, mV3, cO3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 512u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
                out[dst + 256u + col] = (bfloat)(cO2[i] * inv_l);
                out[dst + 384u + col] = (bfloat)(cO3[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 8. DFlash2 Speculative Drafter Kernels (Gemma-4-31B-DFlash2: 32 Q, 16 KV, HD=256!)
// ============================================================================

struct DFlashConcatParams { uint32_t B, H; };
kernel void dflash_concat5_bf16(
    device const bfloat* h0 [[buffer(0)]], device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]], device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant DFlashConcatParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0=(device const bfloat4*)(h0+(uint64_t)tgid*p.H), *s1=(device const bfloat4*)(h1+(uint64_t)tgid*p.H),
                        *s2=(device const bfloat4*)(h2+(uint64_t)tgid*p.H), *s3=(device const bfloat4*)(h3+(uint64_t)tgid*p.H),
                        *s4=(device const bfloat4*)(h4+(uint64_t)tgid*p.H);
    for (uint i = tid; i < H4; i += 256u) { d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i]; }
}

kernel void dflash_concat5_gather_bf16(
    device const bfloat* h0 [[buffer(0)]], device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]], device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]], device const uint32_t* row_idx [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant DFlashConcatParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint sr = row_idx[tgid];
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0=(device const bfloat4*)(h0+(uint64_t)sr*p.H), *s1=(device const bfloat4*)(h1+(uint64_t)sr*p.H),
                        *s2=(device const bfloat4*)(h2+(uint64_t)sr*p.H), *s3=(device const bfloat4*)(h3+(uint64_t)sr*p.H),
                        *s4=(device const bfloat4*)(h4+(uint64_t)sr*p.H);
    for (uint i = tid; i < H4; i += 256u) { d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i]; }
}

struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
kernel void dflash2_conv_prepare(
    device const bfloat* x [[buffer(0)]], device const bfloat* proj [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant DraftConvParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tgid; if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H, prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + p.side) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + p.side) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = ((uint64_t)p.side * 2ull + 0ull) * p.H, bk1 = ((uint64_t)p.side * 2ull + 1ull) * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float v = ((float)base_kernel[bk0 + d] + (float)proj[p0 + g]) * (float)x[cur_off + d];
        if (pos_in_blk > 0u) v = fma((float)base_kernel[bk1 + d] + (float)proj[p1 + g], (float)x[prv_off + d], v);
        out[cur_off + d] = (bfloat)v;
    }
}

kernel void dflash2_conv_finish_add_norm(
    device const bfloat* x [[buffer(0)]], device const bfloat* proj [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]], device const bfloat* res_in [[buffer(3)]],
    device const bfloat* norm_w [[buffer(4)]], device bfloat* res_out [[buffer(5)]],
    device bfloat* normed_out [[buffer(6)]], constant DraftConvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid; if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H, prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = (1ull * 2ull + 0ull) * p.H, bk1 = (1ull * 2ull + 1ull) * p.H;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float cv = ((float)base_kernel[bk0 + d] + (float)proj[p0 + g]) * (float)x[cur_off + d];
        if (pos_in_blk > 0u) cv = fma((float)base_kernel[bk1 + d] + (float)proj[p1 + g], (float)x[prv_off + d], cv);
        bfloat rbf = (bfloat)((float)res_in[cur_off + d] + (float)(bfloat)cv);
        res_out[cur_off + d] = rbf;
        float rf = (float)rbf; ss += rf * rf;
    }
    if (p.has_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint d = tid; d < p.H; d += 256u) normed_out[cur_off + d] = (bfloat)((float)res_out[cur_off + d] * inv * (float)norm_w[d]);
    }
}

struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; };
// Full 256-dim NeoX RoPE (half=128) + 1-centered RMSNorm for Gemma-4 DFlash2 Q & K!
// Grid = (n_heads, B), TG = (256)
kernel void dflash2_qk_norm_rope_256(
    device const bfloat* x [[buffer(0)]], device const bfloat* norm_w [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant DFlash2HeadParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 256u;
    float v = (float)src[tid];
    threadgroup float sbuf[8], tmp[256];
    float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = p.start_pos + b;
    uint dst_r = p.write_kv ? (pos & (p.ring_cap - 1u)) : b;
    device bfloat* dst = out + ((uint64_t)dst_r * p.n_heads + h) * 256u;
    uint fi = (tid < 128u) ? tid : (tid - 128u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 128u];
    dst[tid] = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_qk_norm_rope_256_batch(
    device const bfloat* x [[buffer(0)]], device const bfloat* norm_w [[buffer(1)]],
    device const uint32_t* pos_ids [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant DFlash2HeadParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 256u;
    float v = (float)src[tid];
    threadgroup float sbuf[8], tmp[256];
    float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = pos_ids[b];
    device bfloat* dst = out + ((uint64_t)b * p.n_heads + h) * 256u;
    uint fi = (tid < 128u) ? tid : (tid - 128u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 128u];
    dst[tid] = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring_256(
    device const bfloat* v_in [[buffer(0)]], device bfloat* v_ring [[buffer(1)]],
    constant DFlash2HeadParams& p [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint dst_r = (p.start_pos + b) & (p.ring_cap - 1u);
    v_ring[((uint64_t)dst_r * p.n_heads + h) * 256u + tid] = v_in[((uint64_t)b * p.n_heads + h) * 256u + tid];
}

struct DFlash2RingBatchParams { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; };
kernel void dflash2_qk_norm_rope_256_ring_batch(
    device const bfloat* x [[buffer(0)]], device const bfloat* norm_w [[buffer(1)]],
    device const int32_t* slot_ids [[buffer(2)]], device const uint32_t* pos_ids [[buffer(3)]],
    device bfloat* k_ring_all [[buffer(4)]], constant DFlash2RingBatchParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 256u;
    float v = (float)src[tid];
    threadgroup float sbuf[8], tmp[256];
    float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot = (uint)slot_ids[b], pos = pos_ids[b];
    uint dst_r = pos & (p.ring_cap - 1u);
    device bfloat* dst = k_ring_all + (uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 256u;
    uint fi = (tid < 128u) ? tid : (tid - 128u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 128u];
    dst[tid] = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring_256_batch(
    device const bfloat* v_in [[buffer(0)]], device const int32_t* slot_ids [[buffer(1)]],
    device const uint32_t* pos_ids [[buffer(2)]], device bfloat* v_ring_all [[buffer(3)]],
    constant DFlash2RingBatchParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint slot = (uint)slot_ids[b], dst_r = pos_ids[b] & (p.ring_cap - 1u);
    v_ring_all[(uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 256u + tid]
        = v_in[((uint64_t)b * p.n_heads + h) * 256u + tid];
}

struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap, ctx_start; float scale; };
// Non-causal DFlash2 SDPA (32 Q, 16 KV, HD=256, scale=1/16)
kernel void dflash2_noncausal_sdpa_256(
    device const bfloat* q_noise [[buffer(0)]], device const bfloat* k_ring [[buffer(1)]],
    device const bfloat* v_ring [[buffer(2)]], device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant DFlash2AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 32u || qb >= p.q_len) return;
    uint kvh = h >> 1; // 32 / 16 = 2
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale, q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    kv_start = max(kv_start, p.ctx_start);
    uint mask = p.ring_cap - 1u;

    float m = -INFINITY, l = 0.0f; float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 16u + kvh) * 256u);
        float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, sc); float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 16u + kvh) * 256u);
        o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be; o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
    }
    if (sg < p.q_len) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)sg * 16u + kvh) * 256u);
        float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, sc); float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)sg * 16u + kvh) * 256u);
        o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be; o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY; for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) { float w = exp(tg_m[s] - gm); gl += tg_l[s] * w; go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w; }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 256u);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l); dst[lane * 2u + 1u] = bfloat4(go1 * inv_l);
    }
}

struct DFlash2BatchAttnParams { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; };
kernel void dflash2_noncausal_sdpa_256_batch(
    device const bfloat* q_noise [[buffer(0)]], device const bfloat* k_ring_all [[buffer(1)]],
    device const bfloat* v_ring_all [[buffer(2)]], device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]], device const int32_t* stream_slots [[buffer(5)]],
    device const uint32_t* ctx_ends [[buffer(6)]], device const uint32_t* ctx_starts [[buffer(7)]],
    device bfloat* out [[buffer(8)]], constant DFlash2BatchAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb >= B_tot) return;
    uint blk = qb / p.block_size, blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk], ctx_end = ctx_ends[blk], kvh = h >> 1;
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale, q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    kv_start = max(kv_start, ctx_starts[blk]);
    uint mask = p.ring_cap - 1u;

    float m = -INFINITY, l = 0.0f; float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 16u + kvh) * 256u);
        float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, sc); float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 16u + kvh) * 256u);
        o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be; o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
    }
    if (sg < p.block_size) {
        uint kb = blk_base + sg;
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)kb * 16u + kvh) * 256u);
        float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, sc); float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)kb * 16u + kvh) * 256u);
        o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be; o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY; for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) { float w = exp(tg_m[s] - gm); gl += tg_l[s] * w; go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w; }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 256u);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l); dst[lane * 2u + 1u] = bfloat4(go1 * inv_l);
    }
}

struct GatherPredParams { uint32_t B_streams, H, K_pred; };
kernel void dflash2_gather_pred_rows(
    device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant GatherPredParams& p [[buffer(2)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint kp = p.K_pred;
    uint total = p.B_streams * kp; if (tgid >= total) return;
    uint src_row = (tgid / kp) * 8u + 1u + (tgid % kp);
    uint H4 = p.H >> 2;
    device const bfloat4* sp = (device const bfloat4*)(src + (uint64_t)src_row * p.H);
    device bfloat4* dp = (device bfloat4*)(dst + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dp[i] = sp[i];
}

// ============================================================================
// 9. Move 37 R3: Coalesced 128B-Burst MLX8 NAX (BN=32/BN=16, BK=128) + Split-K!
//    8 KB smW -> 2x occupancy + 2x matmul2d(BM, BN, 64) + softcap30 support!
// ============================================================================

struct SplitKParams { uint32_t M, N, K, flags, split_k; };

template <int BM>
inline void gemm_mlx8_bn32_bk128_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, g_add = c_lane >> 1;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_mlx8_bn32_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

template <int BM>
inline void gemm_mlx8_bn16_bk128_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair, extents<int32_t, 128, 16>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair + 2048, extents<int32_t, 128, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 3, c_lane = tid & 7u, c_off = c_lane * 16u, g_add = c_lane >> 2;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0);
        if (buf == 0u) {
            auto mW0 = tSmW0.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW0.slice(64, 0); op.run(mA1, mW1, cC);
        } else {
            auto mW0 = tSmW1.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW1.slice(64, 0); op.run(mA1, mW1, cC);
        }
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_mlx8_bn16_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

template <int BM>
inline void gemm_mlx8_bn32_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, g_add = c_lane >> 1;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_mlx8_bn32_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

template <int BM>
inline void gemm_mlx8_bn16_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair, extents<int32_t, 128, 16>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair + 2048, extents<int32_t, 128, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 3, c_lane = tid & 7u, c_off = c_lane * 16u, g_add = c_lane >> 2;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0);
        if (buf == 0u) {
            auto mW0 = tSmW0.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW0.slice(64, 0); op.run(mA1, mW1, cC);
        } else {
            auto mW0 = tSmW1.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW1.slice(64, 0); op.run(mA1, mW1, cC);
        }
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_mlx8_bn16_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void splitk_reduce_out(
    device const float*  C_part [[buffer(0)]],
    device const bfloat* aux    [[buffer(1)]],
    device void*         C_out  [[buffer(2)]],
    constant SplitKParams& p    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = (p.M * p.N) >> 2;
    if (tid >= tot4) return;
    uint64_t stride4 = (uint64_t)tot4;
    device const float4* cp = (device const float4*)C_part;
    float4 acc = cp[tid];
    for (uint s = 1u; s < p.split_k; ++s) acc += cp[s * stride4 + tid];
    if ((p.flags & 2u) != 0u) acc += float4(((device const bfloat4*)aux)[tid]);
    if ((p.flags & 4u) != 0u) {
        acc = float4(softcap30_f32(acc.x), softcap30_f32(acc.y), softcap30_f32(acc.z), softcap30_f32(acc.w));
    }
    if ((p.flags & 1u) != 0u) ((device bfloat4*)C_out)[tid] = bfloat4(acc);
    else                      ((device float4*)C_out)[tid]  = acc;
}

kernel void splitk_reduce_gu_geglu(
    device const float* G_part [[buffer(0)]],
    device const float* U_part [[buffer(1)]],
    device bfloat*      Y_out  [[buffer(2)]],
    constant SplitKParams& p   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = (p.M * p.N) >> 2;
    if (tid >= tot4) return;
    uint64_t stride4 = (uint64_t)tot4;
    device const float4* gp = (device const float4*)G_part;
    device const float4* up = (device const float4*)U_part;
    float4 g = gp[tid];
    float4 u = up[tid];
    for (uint s = 1u; s < p.split_k; ++s) {
        g += gp[s * stride4 + tid];
        u += up[s * stride4 + tid];
    }
    float4 gb = float4(bfloat4(g));
    float4 ub = float4(bfloat4(u));
    float4 res = float4(gelu_tanh_f32(gb.x) * ub.x, gelu_tanh_f32(gb.y) * ub.y,
                        gelu_tanh_f32(gb.z) * ub.z, gelu_tanh_f32(gb.w) * ub.w);
    ((device bfloat4*)Y_out)[tid] = bfloat4(res);
}

kernel void splitk_reduce_gu_silu(
    device const float* G_part [[buffer(0)]],
    device const float* U_part [[buffer(1)]],
    device bfloat*      Y_out  [[buffer(2)]],
    constant SplitKParams& p   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = (p.M * p.N) >> 2;
    if (tid >= tot4) return;
    uint64_t stride4 = (uint64_t)tot4;
    device const float4* gp = (device const float4*)G_part;
    device const float4* up = (device const float4*)U_part;
    float4 g = gp[tid];
    float4 u = up[tid];
    for (uint s = 1u; s < p.split_k; ++s) {
        g += gp[s * stride4 + tid];
        u += up[s * stride4 + tid];
    }
    float4 gb = float4(bfloat4(g));
    float4 ub = float4(bfloat4(u));
    float4 res = (gb / (1.0f + exp(-gb))) * ub;
    ((device bfloat4*)Y_out)[tid] = bfloat4(res);
}

// ============================================================================
// 9b. Move 37 R3 Wave 3: 8 KB Coalesced Q4_0 NAX (BN=32, BK=128) + Split-K for DFlash2!
//     128t (4 SGs): 32 rows x 4 Q4 groups = 1 uint4/thread (64B/row coalesced burst), 2x occupancy!
// ============================================================================

template <int BM>
inline void gemm_q4_bn32_bk128_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint kb = p.K >> 1;
    uint r_loc = tid >> 2, g_in_bk = tid & 3u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + g_in_bk * 32u);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 5) + g_in_bk;
            half hsc = S[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)g * 16u);
            dst[0] = q4_lo_bf4_m16(q.x, hsc); dst[1] = q4_lo_bf4_m16(q.y, hsc);
            dst[2] = q4_lo_bf4_m16(q.z, hsc); dst[3] = q4_lo_bf4_m16(q.w, hsc);
            dst[4] = q4_hi_bf4_m16(q.x, hsc); dst[5] = q4_hi_bf4_m16(q.y, hsc);
            dst[6] = q4_hi_bf4_m16(q.z, hsc); dst[7] = q4_hi_bf4_m16(q.w, hsc);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_q4_bn32_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

template <int BM>
inline void gemm_q4_bn32_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint kb = p.K >> 1;
    uint r_loc = tid >> 2, g_in_bk = tid & 3u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + g_in_bk * 32u);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 5) + g_in_bk;
            half hsc = S[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)g * 16u);
            dst[0] = q4_lo_bf4_m16(q.x, hsc); dst[1] = q4_lo_bf4_m16(q.y, hsc);
            dst[2] = q4_lo_bf4_m16(q.z, hsc); dst[3] = q4_lo_bf4_m16(q.w, hsc);
            dst[4] = q4_hi_bf4_m16(q.x, hsc); dst[5] = q4_hi_bf4_m16(q.y, hsc);
            dst[6] = q4_hi_bf4_m16(q.z, hsc); dst[7] = q4_hi_bf4_m16(q.w, hsc);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_q4_bn32_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]],
    constant SplitKParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]],
    constant SplitKParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]],
    constant SplitKParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

// ============================================================================
// 10. Move 37 R3: Zero-KV-Copy GPU Tree Verify Kernels (SWA HD=256 & FA HD=512)
//     br == 0 writes/reads main KV cache (0.000000 diff vs linear!);
//     br >= 1 writes to tiny side tree_k/tree_v [3, KVH, 8, HD] and reads
//     past prefix [kv_start, start_pos) from main cache + [0..rr] from tree!
// ============================================================================

kernel void g4_swa_prep_kv_write_tree(
    device const bfloat* qkv      [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device const int32_t* slot_ids[[buffer(3)]],
    device const uint32_t* pos_ids[[buffer(4)]],
    device bfloat* q_out          [[buffer(5)]],
    device bfloat* k_ring         [[buffer(6)]],
    device bfloat* v_ring         [[buffer(7)]],
    device bfloat* tree_k         [[buffer(8)]], // [3, 16, 8, 256]
    device bfloat* tree_v         [[buffer(9)]], // [3, 16, 8, 256]
    constant G4SwaPrepParams& p   [[buffer(10)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hid = tgid.x, b = tgid.y;
    if (b >= p.B) return;
    uint br = b >> 3, k_in_br = b & 7u;
    uint n_prim = max(1u, p.q_head_major);
    uint pos = pos_ids[b], slot = (uint)slot_ids[b];
    uint rp = pos & (p.ring_cap - 1u);
    device const bfloat* row = qkv + (uint64_t)b * p.qkv_dim;
    threadgroup float sbuf[8], tmp[256];

    if (hid < p.q_heads) {
        uint h = hid;
        float v = (float)row[h * 256u + tid];
        float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
        tmp[tid] = (float)(bfloat)(v * inv * (float)q_norm_w[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fi = (tid < 128u) ? tid : (tid - 128u);
        float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
        float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
        float x0 = tmp[fi], x1 = tmp[fi + 128u];
        q_out[((uint64_t)b * p.q_heads + h) * 256u + tid] = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
    } else if (hid < p.q_heads + p.kv_heads) {
        uint kvh = hid - p.q_heads;
        float v = (float)row[p.q_heads * 256u + kvh * 256u + tid];
        float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
        tmp[tid] = (float)(bfloat)(v * inv * (float)k_norm_w[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fi = (tid < 128u) ? tid : (tid - 128u);
        float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
        float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
        float x0 = tmp[fi], x1 = tmp[fi + 128u];
        bfloat rv = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
        if (br < n_prim) {
            k_ring[(uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.ring_cap + rp) * 256u + tid] = rv;
        } else {
            tree_k[(((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u + k_in_br) * 256u + tid] = rv;
        }
    } else {
        uint kvh = hid - p.q_heads - p.kv_heads;
        if (kvh >= p.kv_heads) return;
        float v = (float)row[(p.q_heads + p.kv_heads) * 256u + kvh * 256u + tid];
        float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
        bfloat rv = (bfloat)(v * inv);
        if (br < n_prim) {
            v_ring[(uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.ring_cap + rp) * 256u + tid] = rv;
        } else {
            tree_v[(((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u + k_in_br) * 256u + tid] = rv;
        }
    }
}

// Grid = (32 Q heads, n_br), TG = (128) (4 SGs)
// Supports both c1 (n_prim=1, n_br<=4) and c2..c4 multi-slot straggler tree (n_prim=B_streams, n_br<=8)!
kernel void g4_swa_verify_nax_256_tree(
    device const bfloat* q_in      [[buffer(0)]], // [n_br * 8, 32, 256]
    device bfloat* k_ring          [[buffer(1)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* v_ring          [[buffer(2)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device const bfloat* tree_k    [[buffer(3)]], // [4, 16, 8, 256]
    device const bfloat* tree_v    [[buffer(4)]], // [4, 16, 8, 256]
    device bfloat* out             [[buffer(5)]], // [n_br * 8, 32, 256]
    constant G4SwaAttnParams& p    [[buffer(6)]], // p.B = B_tot, p.slot = n_prim (1..4)
    device const int32_t* slot_ids [[buffer(7)]], // [B_tot]
    device const uint32_t* pos_ids [[buffer(8)]], // [B_tot]
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, br = tgid.y;
    uint b0 = br * 8u;
    if (h >= p.q_heads || b0 >= p.B) return;
    uint q_cnt = min(8u, p.B - b0);
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint n_prim = max(1u, p.slot);
    bool is_prim = (br < n_prim);
    uint slot = (uint)slot_ids[b0];
    uint start_pos = pos_ids[b0];

    threadgroup bfloat smQ[8][256];
    threadgroup float  smS[8][64];
    threadgroup bfloat smP[8][64];
    threadgroup float  sm_m[8], sm_l[8], sm_alpha[8];

    for (uint r = 0u; r < 8u; ++r) {
        if (r < q_cnt) {
            device const bfloat2* qp = (device const bfloat2*)(q_in + ((uint64_t)(b0 + r) * p.q_heads + h) * 256u);
            *(threadgroup bfloat2*)(&smQ[r][tid * 2u]) = qp[tid];
        } else {
            *(threadgroup bfloat2*)(&smQ[r][tid * 2u]) = bfloat2(0.0bf, 0.0bf);
        }
    }
    if (tid < 8u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = is_prim ? (start_pos + q_cnt) : start_pos;
    uint kv_min = (start_pos + 1u > p.window) ? (start_pos + 1u - p.window) : 0u;
    uint k_start = kv_min & ~63u;
    uint mask = p.ring_cap - 1u;

    device bfloat* k_base = k_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 256, 8>, tensor_inline>(&smQ[0][0], extents<int32_t, 256, 8>());
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 8>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 8>());

    constexpr auto descQK = matmul2d_descriptor(8, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(8, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    for (uint k0 = k_start; k0 < kv_end; k0 += 64u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 8u; rr += 4u) {
            uint qpos = start_pos + rr;
            uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
            uint c0 = lane, c1 = lane + 32u;
            uint p0_pos = k0 + c0, p1_pos = k0 + c1;
            uint lim = is_prim ? (qpos + 1u) : start_pos;
            bool v0 = (rr < q_cnt) && (p0_pos >= win_lo) && (p0_pos < lim);
            bool v1 = (rr < q_cnt) && (p1_pos >= win_lo) && (p1_pos < lim);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float e0 = v0 ? exp(s0 - mn) : 0.0f;
            float e1 = v1 ? exp(s1 - mn) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_prim) {
        uint64_t tbase = ((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u * 256u;
        for (uint rr = sg; rr < q_cnt; rr += 4u) {
            threadgroup const bfloat4* qp = (threadgroup const bfloat4*)(&smQ[rr][0]);
            float4 q0 = float4(qp[lane * 2u + 0u]), q1 = float4(qp[lane * 2u + 1u]);
            float rm = -INFINITY;
            for (uint k = 0u; k <= rr; ++k) {
                device const bfloat4* tkp = (device const bfloat4*)(tree_k + tbase + (uint64_t)k * 256u);
                float sc = simd_sum(dot(q0, float4(tkp[lane * 2u + 0u])) + dot(q1, float4(tkp[lane * 2u + 1u])));
                if (lane == 0u) smS[rr][k] = sc;
                rm = max(rm, sc);
            }
            if (lane == 0u) {
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
                float ps = 0.0f;
                for (uint k = 0u; k <= rr; ++k) {
                    float e = exp(smS[rr][k] - mn);
                    smP[rr][k] = (bfloat)e;
                    ps += e;
                }
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + ps;
                sm_m[rr] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                uint col = (uint)idx[0], rr = (uint)idx[1];
                if (rr < q_cnt) {
                    float a = sm_alpha[rr];
                    float v0 = cO0[i] * a, v1 = cO1[i] * a;
                    for (uint k = 0u; k <= rr; ++k) {
                        float w = (float)smP[rr][k];
                        uint64_t tv_off = tbase + (uint64_t)k * 256u + col;
                        v0 = fma(w, (float)tree_v[tv_off],        v0);
                        v1 = fma(w, (float)tree_v[tv_off + 128u], v1);
                    }
                    cO0[i] = v0; cO1[i] = v1;
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(b0 + rr) * p.q_heads + h) * 256u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
            }
        }
    }
}

kernel void g4_fa_prep_keqv_512_tree(
    device const bfloat* qk           [[buffer(0)]],
    device const bfloat* q_norm_w     [[buffer(1)]],
    device const bfloat* k_norm_w     [[buffer(2)]],
    device const int32_t* slot_ids    [[buffer(3)]],
    device const uint32_t* pos_ids    [[buffer(4)]],
    device bfloat* q_out              [[buffer(5)]],
    device bfloat* k_cache            [[buffer(6)]],
    device bfloat* v_cache            [[buffer(7)]],
    device bfloat* tree_k             [[buffer(8)]], // [4, 4, 8, 512]
    device bfloat* tree_v             [[buffer(9)]], // [4, 4, 8, 512]
    device const uint32_t* page_table [[buffer(10)]],
    constant G4FaPrepParams& p        [[buffer(11)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint hid = tgid.x, b = tgid.y;
    if (b >= p.B || hid >= p.q_heads + p.kv_heads) return;
    uint br = b >> 3, k_in_br = b & 7u;
    uint n_prim = max(1u, p.q_head_major);
    uint pos = pos_ids[b], slot = (uint)slot_ids[b];
    device const bfloat* row = qk + (uint64_t)b * p.qkv_dim;
    threadgroup float sbuf[8];

    if (hid < p.q_heads) {
        uint h = hid;
        device const bfloat* src = row + h * 512u;
        float v0 = (float)src[tid], v1 = (float)src[tid + 256u];
        float inv = metal::precise::rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)q_norm_w[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)q_norm_w[tid + 256u]);
        float r0 = n0, r1 = n1;
        if (tid < 64u) {
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * tid) / 512.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            r0 = n0 * c - n1 * s; r1 = n1 * c + n0 * s;
        }
        uint64_t dst = ((uint64_t)b * p.q_heads + h) * 512u;
        q_out[dst + tid] = (bfloat)r0; q_out[dst + tid + 256u] = (bfloat)r1;
    } else {
        uint kvh = hid - p.q_heads;
        device const bfloat* src = row + p.q_heads * 512u + kvh * 512u;
        float v0 = (float)src[tid], v1 = (float)src[tid + 256u];
        float inv = metal::precise::rsqrt(block_sum<256>(v0 * v0 + v1 * v1, sbuf, lane, sg) / 512.0f + p.eps);
        float n0 = (float)(bfloat)(v0 * inv * (float)k_norm_w[tid]);
        float n1 = (float)(bfloat)(v1 * inv * (float)k_norm_w[tid + 256u]);
        float r0 = n0, r1 = n1;
        if (tid < 64u) {
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * tid) / 512.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            r0 = n0 * c - n1 * s; r1 = n1 * c + n0 * s;
        }
        if (br < n_prim) {
            uint phys_pg = page_table[(uint64_t)slot * p.max_pages + (pos >> 10)];
            uint pg_off  = pos & 1023u;
            uint64_t kv_off = (((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull + pg_off) * 512ull;
            v_cache[kv_off + tid] = (bfloat)(v0 * inv); v_cache[kv_off + tid + 256u] = (bfloat)(v1 * inv);
            k_cache[kv_off + tid] = (bfloat)r0;         k_cache[kv_off + tid + 256u] = (bfloat)r1;
        } else {
            uint64_t kv_off = (((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u + k_in_br) * 512u;
            tree_v[kv_off + tid] = (bfloat)(v0 * inv); tree_v[kv_off + tid + 256u] = (bfloat)(v1 * inv);
            tree_k[kv_off + tid] = (bfloat)r0;         tree_k[kv_off + tid + 256u] = (bfloat)r1;
        }
    }
}

// Grid = (32 Q heads, n_br), TG = (128) (4 SGs)
// Supports both c1 (n_prim=1, n_br<=4) and c2..c4 multi-slot straggler tree (n_prim=B_streams, n_br<=8)!
kernel void g4_fa_verify_nax_512_tree(
    device const bfloat* q_in         [[buffer(0)]], // [n_br * 8, 32, 512]
    device bfloat* k_cache            [[buffer(1)]], // [POOL_PAGES, 4, 1024, 512]
    device bfloat* v_cache            [[buffer(2)]], // [POOL_PAGES, 4, 1024, 512]
    device const bfloat* tree_k       [[buffer(3)]], // [4, 4, 8, 512]
    device const bfloat* tree_v       [[buffer(4)]], // [4, 4, 8, 512]
    device bfloat* out                [[buffer(5)]], // [n_br * 8, 32, 512]
    constant G4FaAttnParams& p        [[buffer(6)]], // p.B = B_tot, p.slot = n_prim (1..4)
    device const int32_t* slot_ids    [[buffer(7)]], // [B_tot]
    device const uint32_t* pos_ids    [[buffer(8)]], // [B_tot]
    device const uint32_t* page_table [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, br = tgid.y;
    uint b0 = br * 8u;
    if (h >= p.q_heads || b0 >= p.B) return;
    uint q_cnt = min(8u, p.B - b0);
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint n_prim = max(1u, p.slot);
    bool is_prim = (br < n_prim);
    uint slot = (uint)slot_ids[b0];
    uint start_pos = pos_ids[b0];

    threadgroup bfloat smQ[8][512];
    threadgroup float  smS[8][64];
    threadgroup bfloat smP[8][64];
    threadgroup float  sm_m[8], sm_l[8], sm_alpha[8];

    for (uint r = 0u; r < 8u; ++r) {
        if (r < q_cnt) {
            device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)(b0 + r) * p.q_heads + h) * 512u);
            *(threadgroup bfloat4*)(&smQ[r][tid * 4u]) = qp[tid];
        } else {
            *(threadgroup bfloat4*)(&smQ[r][tid * 4u]) = bfloat4(0.0bf);
        }
    }
    if (tid < 8u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = is_prim ? (start_pos + q_cnt) : start_pos;
    device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 512, 8>, tensor_inline>(&smQ[0][0], extents<int32_t, 512, 8>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 8>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 8>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(8, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(8, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f; }

    auto mQ0 = tQ.slice(0, 0), mQ1 = tQ.slice(256, 0);

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, kv_end - (k0 & ~1023u));
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));

        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(tK.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        auto mK0 = tK.slice(0,   (int32_t)pg_off);
        auto mK1 = tK.slice(256, (int32_t)pg_off);
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 8u; rr += 4u) {
            uint qpos = start_pos + rr;
            uint c0 = lane, c1 = lane + 32u;
            uint lim = is_prim ? (qpos + 1u) : start_pos;
            bool v0 = (rr < q_cnt) && (k0 + c0 < lim);
            bool v1 = (rr < q_cnt) && (k0 + c1 < lim);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float e0 = v0 ? exp(s0 - mn) : 0.0f;
            float e1 = v1 ? exp(s1 - mn) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a; cO2[i] *= a; cO3[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)pg_off); auto mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off); auto mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0); opPV.run(tP, mV1, cO1); opPV.run(tP, mV2, cO2); opPV.run(tP, mV3, cO3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_prim) {
        uint64_t tbase = ((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u * 512u;
        for (uint rr = sg; rr < q_cnt; rr += 4u) {
            threadgroup const bfloat4* qp = (threadgroup const bfloat4*)(&smQ[rr][0]);
            float4 q0 = float4(qp[lane * 4u + 0u]), q1 = float4(qp[lane * 4u + 1u]);
            float4 q2 = float4(qp[lane * 4u + 2u]), q3 = float4(qp[lane * 4u + 3u]);
            float rm = -INFINITY;
            for (uint k = 0u; k <= rr; ++k) {
                device const bfloat4* tkp = (device const bfloat4*)(tree_k + tbase + (uint64_t)k * 512u);
                float sc = simd_sum(dot(q0, float4(tkp[lane * 4u + 0u])) + dot(q1, float4(tkp[lane * 4u + 1u]))
                                  + dot(q2, float4(tkp[lane * 4u + 2u])) + dot(q3, float4(tkp[lane * 4u + 3u])));
                if (lane == 0u) smS[rr][k] = sc;
                rm = max(rm, sc);
            }
            if (lane == 0u) {
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
                float ps = 0.0f;
                for (uint k = 0u; k <= rr; ++k) {
                    float e = exp(smS[rr][k] - mn);
                    smP[rr][k] = (bfloat)e;
                    ps += e;
                }
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + ps;
                sm_m[rr] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                uint col = (uint)idx[0], rr = (uint)idx[1];
                if (rr < q_cnt) {
                    float a = sm_alpha[rr];
                    float v0 = cO0[i] * a, v1 = cO1[i] * a, v2 = cO2[i] * a, v3 = cO3[i] * a;
                    for (uint k = 0u; k <= rr; ++k) {
                        float w = (float)smP[rr][k];
                        uint64_t tv_off = tbase + (uint64_t)k * 512u + col;
                        v0 = fma(w, (float)tree_v[tv_off],        v0);
                        v1 = fma(w, (float)tree_v[tv_off + 128u], v1);
                        v2 = fma(w, (float)tree_v[tv_off + 256u], v2);
                        v3 = fma(w, (float)tree_v[tv_off + 384u], v3);
                    }
                    cO0[i] = v0; cO1[i] = v1; cO2[i] = v2; cO3[i] = v3;
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(b0 + rr) * p.q_heads + h) * 512u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
                out[dst + 256u + col] = (bfloat)(cO2[i] * inv_l);
                out[dst + 384u + col] = (bfloat)(cO3[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 11. Move 37 R4 Wave 2: DFlash2 Propose Turbo Kernels!
//     (a) 8 KB Double-Buffered Magic-FP16 Q4_0 BN=16 BK=128 Split-K NAX
//     (b) Fused DFlash2 QKV Norm + RoPE + V-Extract (single & batch)
//     (c) Block-Shared 8-SG DFlash2 Non-Causal SDPA (8x less KV ring DRAM!)
// ============================================================================

template <int BM>
inline void gemm_q4_bn16_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair, extents<int32_t, 128, 16>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair + 2048, extents<int32_t, 128, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint kb = p.K >> 1;
    uint r_loc = tid >> 3, c_lane = tid & 7u;
    uint g_in_bk = c_lane >> 1, half_g = c_lane & 1u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint c_base = g_in_bk * 32u + half_g * 8u;

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        threadgroup bfloat4* dlo = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_base);
        threadgroup bfloat4* dhi = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_base + 16u);
        if (valid_r) {
            uint g = (k0 >> 5) + g_in_bk;
            half hsc = S[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kb + (uint64_t)g * 16u + half_g * 8u);
            dlo[0] = q4_lo_bf4_m16(q.x, hsc); dlo[1] = q4_lo_bf4_m16(q.y, hsc);
            dhi[0] = q4_hi_bf4_m16(q.x, hsc); dhi[1] = q4_hi_bf4_m16(q.y, hsc);
        } else {
            dlo[0] = bfloat4(float4(0.0f)); dlo[1] = bfloat4(float4(0.0f));
            dhi[0] = bfloat4(float4(0.0f)); dhi[1] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0);
        if (buf == 0u) {
            auto mW0 = tSmW0.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW0.slice(64, 0); op.run(mA1, mW1, cC);
        } else {
            auto mW0 = tSmW1.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW1.slice(64, 0); op.run(mA1, mW1, cC);
        }
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_q4_bn16_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]],
    constant SplitKParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn16_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]],
    constant SplitKParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn16_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]],
    constant SplitKParams& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

struct DFlash2QkvPrepParams { uint32_t B, start_pos, use_pos_arr, pad; float eps, rope_theta; };
kernel void dflash2_qkv_norm_rope_256(
    device const bfloat* qkv       [[buffer(0)]],
    device const bfloat* q_norm_w  [[buffer(1)]],
    device const bfloat* k_norm_w  [[buffer(2)]],
    device const uint32_t* pos_ids [[buffer(3)]],
    device bfloat* q_rot           [[buffer(4)]],
    device bfloat* k_rot           [[buffer(5)]],
    device bfloat* v_out           [[buffer(6)]],
    constant DFlash2QkvPrepParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint hid = tgid.x, b = tgid.y;
    if (b >= p.B || hid >= 64u) return;
    device const bfloat* row = qkv + (uint64_t)b * 16384u;
    if (hid >= 48u) {
        uint kvh = hid - 48u;
        v_out[((uint64_t)b * 16u + kvh) * 256u + tid] = row[12288u + kvh * 256u + tid];
        return;
    }
    bool is_q = (hid < 32u);
    uint h = is_q ? hid : (hid - 32u);
    device const bfloat* src = is_q ? (row + h * 256u) : (row + 8192u + h * 256u);
    device const bfloat* nw  = is_q ? q_norm_w : k_norm_w;
    float v = (float)src[tid];
    threadgroup float sbuf[8], tmp[256];
    float inv = metal::precise::rsqrt(block_sum<256>(v * v, sbuf, lane, sg) / 256.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = p.use_pos_arr ? pos_ids[b] : (p.start_pos + b);
    uint fi = (tid < 128u) ? tid : (tid - 128u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 256.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 128u];
    bfloat rv = (bfloat)((tid < 128u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
    if (is_q) q_rot[((uint64_t)b * 32u + h) * 256u + tid] = rv;
    else      k_rot[((uint64_t)b * 16u + h) * 256u + tid] = rv;
}

// Block-Shared 8-SG DFlash2 Non-Causal SDPA (8x less KV ring DRAM, ZERO cross-SG reduce!)
kernel void dflash2_sdpa_256_blk(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    if (h >= 32u) return;
    uint qb = sg;
    uint kvh = h >> 1;

    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    if (qb < p.q_len) {
        float sc2 = p.scale * 1.4426950408889634f;
        device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 256u);
        q0 = float4(qp[lane * 2u + 0u]) * sc2;
        q1 = float4(qp[lane * 2u + 1u]) * sc2;
    }

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    kv_start = max(kv_start, p.ctx_start);
    uint mask = p.ring_cap - 1u;

    threadgroup bfloat smK[8][256];
    threadgroup bfloat smV[8][256];

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint pos0 = kv_start; pos0 < p.ctx_end; pos0 += 8u) {
        uint cnt = min(8u, p.ctx_end - pos0);
        if (sg < cnt) {
            uint cp = (pos0 + sg) & mask;
            device const ulong2* kp = (device const ulong2*)(k_ring + ((uint64_t)cp * 16u + kvh) * 256u);
            device const ulong2* vp = (device const ulong2*)(v_ring + ((uint64_t)cp * 16u + kvh) * 256u);
            ((threadgroup ulong2*)&smK[sg][0])[lane] = kp[lane];
            ((threadgroup ulong2*)&smV[sg][0])[lane] = vp[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qb < p.q_len) {
            for (uint t = 0u; t < cnt; ++t) {
                threadgroup const bfloat4* kp = (threadgroup const bfloat4*)(&smK[t][0]);
                float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
                float mn = max(m, sc);
                float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn), be = metal::fast::exp2(sc - mn);
                l = l * a + be; m = mn;
                threadgroup const bfloat4* vp = (threadgroup const bfloat4*)(&smV[t][0]);
                o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be;
                o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.q_len) {
        device const ulong2* kp = (device const ulong2*)(k_noise + ((uint64_t)sg * 16u + kvh) * 256u);
        device const ulong2* vp = (device const ulong2*)(v_noise + ((uint64_t)sg * 16u + kvh) * 256u);
        ((threadgroup ulong2*)&smK[sg][0])[lane] = kp[lane];
        ((threadgroup ulong2*)&smV[sg][0])[lane] = vp[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qb < p.q_len) {
        for (uint t = 0u; t < p.q_len; ++t) {
            threadgroup const bfloat4* kp = (threadgroup const bfloat4*)(&smK[t][0]);
            float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
            float mn = max(m, sc);
            float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn), be = metal::fast::exp2(sc - mn);
            l = l * a + be; m = mn;
            threadgroup const bfloat4* vp = (threadgroup const bfloat4*)(&smV[t][0]);
            o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be;
            o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 256u);
        dst[lane * 2u + 0u] = bfloat4(o0 * inv_l);
        dst[lane * 2u + 1u] = bfloat4(o1 * inv_l);
    }
}

kernel void dflash2_sdpa_256_blk_batch(
    device const bfloat* q_noise      [[buffer(0)]],
    device const bfloat* k_ring_all   [[buffer(1)]],
    device const bfloat* v_ring_all   [[buffer(2)]],
    device const bfloat* k_noise      [[buffer(3)]],
    device const bfloat* v_noise      [[buffer(4)]],
    device const int32_t* stream_slots[[buffer(5)]],
    device const uint32_t* ctx_ends   [[buffer(6)]],
    device const uint32_t* ctx_starts [[buffer(7)]],
    device bfloat* out                [[buffer(8)]],
    constant DFlash2BatchAttnParams& p[[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, blk = tgid.y;
    if (h >= 32u || blk >= p.B_streams) return;
    uint blk_base = blk * p.block_size;
    uint qb = sg;
    uint slot = (uint)stream_slots[blk], ctx_end = ctx_ends[blk], kvh = h >> 1;
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;

    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    if (qb < p.block_size) {
        float sc2 = p.scale * 1.4426950408889634f;
        device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)(blk_base + qb) * 32u + h) * 256u);
        q0 = float4(qp[lane * 2u + 0u]) * sc2;
        q1 = float4(qp[lane * 2u + 1u]) * sc2;
    }

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    kv_start = max(kv_start, ctx_starts[blk]);
    uint mask = p.ring_cap - 1u;

    threadgroup bfloat smK[8][256];
    threadgroup bfloat smV[8][256];

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint pos0 = kv_start; pos0 < ctx_end; pos0 += 8u) {
        uint cnt = min(8u, ctx_end - pos0);
        if (sg < cnt) {
            uint cp = (pos0 + sg) & mask;
            device const ulong2* kp = (device const ulong2*)(k_ring + ((uint64_t)cp * 16u + kvh) * 256u);
            device const ulong2* vp = (device const ulong2*)(v_ring + ((uint64_t)cp * 16u + kvh) * 256u);
            ((threadgroup ulong2*)&smK[sg][0])[lane] = kp[lane];
            ((threadgroup ulong2*)&smV[sg][0])[lane] = vp[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qb < p.block_size) {
            for (uint t = 0u; t < cnt; ++t) {
                threadgroup const bfloat4* kp = (threadgroup const bfloat4*)(&smK[t][0]);
                float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
                float mn = max(m, sc);
                float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn), be = metal::fast::exp2(sc - mn);
                l = l * a + be; m = mn;
                threadgroup const bfloat4* vp = (threadgroup const bfloat4*)(&smV[t][0]);
                o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be;
                o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.block_size) {
        uint kb = blk_base + sg;
        device const ulong2* kp = (device const ulong2*)(k_noise + ((uint64_t)kb * 16u + kvh) * 256u);
        device const ulong2* vp = (device const ulong2*)(v_noise + ((uint64_t)kb * 16u + kvh) * 256u);
        ((threadgroup ulong2*)&smK[sg][0])[lane] = kp[lane];
        ((threadgroup ulong2*)&smV[sg][0])[lane] = vp[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qb < p.block_size) {
        for (uint t = 0u; t < p.block_size; ++t) {
            threadgroup const bfloat4* kp = (threadgroup const bfloat4*)(&smK[t][0]);
            float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
            float mn = max(m, sc);
            float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn), be = metal::fast::exp2(sc - mn);
            l = l * a + be; m = mn;
            threadgroup const bfloat4* vp = (threadgroup const bfloat4*)(&smV[t][0]);
            o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be;
            o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)(blk_base + qb) * 32u + h) * 256u);
        dst[lane * 2u + 0u] = bfloat4(o0 * inv_l);
        dst[lane * 2u + 1u] = bfloat4(o1 * inv_l);
    }
}

// Move 37 R4: 8 KB Double-Buffered Magic-FP16 Q4_0 BN=16 BK=128 NAX (no-SK, for lm_head_q4 [262144, 5376]!)
template <int BM>
inline void gemm_q4_bn16_bk128_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair, extents<int32_t, 128, 16>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair + 2048, extents<int32_t, 128, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint kb = p.K >> 1;
    uint r_loc = tid >> 3, c_lane = tid & 7u;
    uint g_in_bk = c_lane >> 1, half_g = c_lane & 1u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    uint c_base = g_in_bk * 32u + half_g * 8u;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dlo = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_base);
        threadgroup bfloat4* dhi = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_base + 16u);
        if (valid_r) {
            uint g = (k0 >> 5) + g_in_bk;
            half hsc = S[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kb + (uint64_t)g * 16u + half_g * 8u);
            dlo[0] = q4_lo_bf4_m16(q.x, hsc); dlo[1] = q4_lo_bf4_m16(q.y, hsc);
            dhi[0] = q4_hi_bf4_m16(q.x, hsc); dhi[1] = q4_hi_bf4_m16(q.y, hsc);
        } else {
            dlo[0] = bfloat4(float4(0.0f)); dlo[1] = bfloat4(float4(0.0f));
            dhi[0] = bfloat4(float4(0.0f)); dhi[1] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0);
        if (buf == 0u) {
            auto mW0 = tSmW0.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW0.slice(64, 0); op.run(mA1, mW1, cC);
        } else {
            auto mW0 = tSmW1.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW1.slice(64, 0); op.run(mA1, mW1, cC);
        }
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u, scap = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (scap)  val = softcap30_f32(val);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_q4_bn16_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn16_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn16_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

// ============================================================================
// 12. Move 37 R4 Wave 4: Zero-RSS Split-KV NAX FlashPrefill (SWA HD=256 & FA HD=512)!
//     Reuses idle s_w_deq_ / s_w_deq2_ scratch for B <= 64 -> 256 TGs saturating 80 M5 Ultra cores!
// ============================================================================

struct G4SwaSkParams { uint32_t B, start_pos, slot, q_heads, kv_heads, window, ring_cap, slot_stride, split_k; };
struct G4FaSkParams  { uint32_t B, start_pos, slot, q_heads, kv_heads, max_pages, split_k, pad0; };
struct G4SkRedParams { uint32_t B, q_heads, head_dim, split_k; };

// Grid = (32 Q heads, ceil(B/32), split_k), TG = (128)
kernel void g4_swa_prefill_nax_256_sk(
    device bfloat* q_hm         [[buffer(0)]],
    device bfloat* k_ring       [[buffer(1)]],
    device bfloat* v_ring       [[buffer(2)]],
    device float* o_part        [[buffer(3)]], // [split_k, B, 32, 256] unnormalized float
    device float2* ml_part      [[buffer(4)]], // [split_k, B, 32] (m, l)
    constant G4SwaSkParams& p   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 32u, sk = tgid.z;
    if (h >= p.q_heads || qb0 >= p.B || sk >= p.split_k) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    uint q_min_pos = p.start_pos + qb0;
    uint kv_end = q_min_pos + q_cnt;
    uint kv_min = (q_min_pos + 1u > p.window) ? (q_min_pos + 1u - p.window) : 0u;
    uint k_base0 = kv_min & ~63u;
    uint n_tiles = (kv_end > k_base0) ? ((kv_end - k_base0 + 63u) >> 6) : 0u;
    uint c_tiles = (n_tiles + p.split_k - 1u) / p.split_k;
    uint k_start = k_base0 + ((sk * c_tiles) << 6);
    uint k_end   = min(kv_end, k_base0 + (((sk + 1u) * c_tiles) << 6));

    uint64_t ml_sk_base = (uint64_t)sk * p.B * p.q_heads;
    uint64_t o_sk_base  = ml_sk_base * 256u;

    if (k_start >= k_end) {
        if (tid < q_cnt) ml_part[ml_sk_base + (uint64_t)(qb0 + tid) * p.q_heads + h] = float2(-INFINITY, 0.0f);
        return;
    }

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask = p.ring_cap - 1u;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
            uint c0 = lane, c1 = lane + 32u;
            uint p0_pos = k0 + c0, p1_pos = k0 + c1;
            bool v0 = (rr < q_cnt) && (p0_pos < k_end) && (p0_pos >= win_lo) && (p0_pos <= qpos);
            bool v1 = (rr < q_cnt) && (p1_pos < k_end) && (p1_pos >= win_lo) && (p1_pos <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float e0 = v0 ? exp(s0 - mn) : 0.0f;
            float e1 = v1 ? exp(s1 - mn) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < q_cnt) ml_part[ml_sk_base + (uint64_t)(qb0 + tid) * p.q_heads + h] = float2(sm_m[tid], sm_l[tid]);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                uint64_t dst = o_sk_base + ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u;
                o_part[dst + col]        = cO0[i];
                o_part[dst + 128u + col] = cO1[i];
            }
        }
    }
}

// Grid = (32 Q heads, ceil(B/32), split_k), TG = (256)
kernel void g4_fa_prefill_nax_512_sk(
    device bfloat* q_hm               [[buffer(0)]],
    device bfloat* k_cache            [[buffer(1)]],
    device bfloat* v_cache            [[buffer(2)]],
    device float* o_part              [[buffer(3)]], // [split_k, B, 32, 512] unnormalized float
    device float2* ml_part            [[buffer(4)]], // [split_k, B, 32] (m, l)
    device const uint32_t* page_table [[buffer(5)]],
    constant G4FaSkParams& p          [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 32u, sk = tgid.z;
    if (h >= p.q_heads || qb0 >= p.B || sk >= p.split_k) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    uint n_tiles = (kv_end + 63u) >> 6;
    uint c_tiles = (n_tiles + p.split_k - 1u) / p.split_k;
    uint k_start = (sk * c_tiles) << 6;
    uint k_end   = min(kv_end, ((sk + 1u) * c_tiles) << 6);

    uint64_t ml_sk_base = (uint64_t)sk * p.B * p.q_heads;
    uint64_t o_sk_base  = ml_sk_base * 512u;

    if (k_start >= k_end) {
        if (tid < q_cnt) ml_part[ml_sk_base + (uint64_t)(qb0 + tid) * p.q_heads + h] = float2(-INFINITY, 0.0f);
        return;
    }

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 512u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(512, (int32_t)p.B));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ0 = tQ.slice(0, (int32_t)qb0);
    auto mQ1 = tQ.slice(256, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; }

    constexpr float LOG2E = 1.4426950408889634f;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, k_end - (k0 & ~1023u));
        uint k_cnt    = min(64u, k_end - k0);
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto mK0 = tK.slice(0, (int32_t)pg_off);
        auto mK1 = tK.slice(256, (int32_t)pg_off);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 8u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
            float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
            float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
            float ps = simd_sum(e0 + e1);
            smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i]*=a; cO1[i]*=a; cO2[i]*=a; cO3[i]*=a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)pg_off); auto mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off); auto mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0); opPV.run(tP, mV1, cO1); opPV.run(tP, mV2, cO2); opPV.run(tP, mV3, cO3);
    }

    if (tid < q_cnt) ml_part[ml_sk_base + (uint64_t)(qb0 + tid) * p.q_heads + h] = float2(sm_m[tid], sm_l[tid]);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                uint64_t dst = o_sk_base + ((uint64_t)(qb0 + rr) * p.q_heads + h) * 512u;
                o_part[dst + col]        = cO0[i];
                o_part[dst + 128u + col] = cO1[i];
                o_part[dst + 256u + col] = cO2[i];
                o_part[dst + 384u + col] = cO3[i];
            }
        }
    }
}

// Universal Split-KV FlashPrefill Merge (works for both HD=256 SWA and HD=512 FA!)
// Grid = (q_heads, B), TG = (256)
kernel void g4_prefill_sk_reduce(
    device const float*  o_part  [[buffer(0)]], // [split_k, B, q_heads, head_dim]
    device const float2* ml_part [[buffer(1)]], // [split_k, B, q_heads]
    device bfloat*       out     [[buffer(2)]], // [B, q_heads, head_dim]
    constant G4SkRedParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint64_t ml_stride = (uint64_t)p.B * p.q_heads;
    uint64_t ml_off    = (uint64_t)b * p.q_heads + h;
    float gm = -INFINITY;
    float m_arr[8], l_arr[8];
    for (uint s = 0u; s < p.split_k; ++s) {
        float2 ml = ml_part[(uint64_t)s * ml_stride + ml_off];
        m_arr[s] = ml.x; l_arr[s] = ml.y;
        gm = max(gm, ml.x);
    }
    float gl = 0.0f;
    float w_arr[8];
    for (uint s = 0u; s < p.split_k; ++s) {
        float w = (m_arr[s] > -INFINITY) ? exp(m_arr[s] - gm) : 0.0f;
        w_arr[s] = w;
        gl += l_arr[s] * w;
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    uint64_t o_stride = ml_stride * p.head_dim;
    uint64_t o_off    = ml_off * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.split_k; ++s) {
            if (w_arr[s] > 0.0f) acc += o_part[(uint64_t)s * o_stride + o_off + d] * w_arr[s];
        }
        out[o_off + d] = (bfloat)(acc * inv_l);
    }
}


// ============================================================================
// 13. Prompt 9 Wave 5: Apple M5 230-TOPS Hardware INT8 NAX MLX8 Prefill
//     Adapted from Apple MLX (qmm_t_int_nax_staged_impl g=64 Affine INT8)
// ============================================================================
// Move 37 R7: Bit-Exact Fused Prefill INT8 Quant Kernels (eliminates 180 barriers & 13.1 GiB DRAM / 2K chunk!)
struct QuantInt8Params { uint32_t M, K, kg, M_pad; };
kernel void geglu_pair_quant_int8_g64(
    device const bfloat* G     [[buffer(0)]],
    device const bfloat* U     [[buffer(1)]],
    device int8_t* Xq          [[buffer(2)]],
    device float*  Xs          [[buffer(3)]],
    device bfloat* Xsum_hi     [[buffer(4)]],
    device bfloat* Xsum_lo     [[buffer(5)]],
    constant QuantInt8Params& p[[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint g_in_tg = tid >> 3;
    uint sub = tid & 7u;
    uint g = tgid.x * 16u + g_in_tg;
    if (row >= p.M_pad || g >= p.kg) return;
    uint k0 = g * 64u + sub * 8u;
    uint64_t off = (uint64_t)row * p.K + k0;
    if (row >= p.M) {
        *(device uint2*)(Xq + off) = uint2(0u, 0u);
        if (sub == 0u) {
            uint64_t goff = (uint64_t)row * p.kg + g;
            Xs[goff] = 0.0f;
            Xsum_hi[goff] = (bfloat)0.0f;
            Xsum_lo[goff] = (bfloat)0.0f;
        }
        return;
    }
    float4 g0 = float4(*(device const bfloat4*)(G + off));
    float4 u0 = float4(*(device const bfloat4*)(U + off));
    float4 g1 = float4(*(device const bfloat4*)(G + off + 4u));
    float4 u1 = float4(*(device const bfloat4*)(U + off + 4u));
    float4 v0 = float4(bfloat4(float4(gelu_tanh_f32(g0.x) * u0.x, gelu_tanh_f32(g0.y) * u0.y,
                                      gelu_tanh_f32(g0.z) * u0.z, gelu_tanh_f32(g0.w) * u0.w)));
    float4 v1 = float4(bfloat4(float4(gelu_tanh_f32(g1.x) * u1.x, gelu_tanh_f32(g1.y) * u1.y,
                                      gelu_tanh_f32(g1.z) * u1.z, gelu_tanh_f32(g1.w) * u1.w)));
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q0 = char4(rint(v0 * inv));
    char4 q1 = char4(rint(v1 * inv));
    *(device uint2*)(Xq + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    int qsum = (int)q0.x + (int)q0.y + (int)q0.z + (int)q0.w + (int)q1.x + (int)q1.y + (int)q1.z + (int)q1.w;
    qsum += simd_shuffle_xor(qsum, 1);
    qsum += simd_shuffle_xor(qsum, 2);
    qsum += simd_shuffle_xor(qsum, 4);
    if (sub == 0u) {
        float sc = amax / 127.0f;
        uint64_t goff = (uint64_t)row * p.kg + g;
        Xs[goff] = sc;
        float sm = sc * (float)qsum;
        bfloat hi = (bfloat)sm;
        Xsum_hi[goff] = hi;
        Xsum_lo[goff] = (bfloat)(sm - (float)hi);
    }
}

kernel void quantize_bf16_to_int8_g64(
    device const bfloat* X     [[buffer(0)]],
    device int8_t* Xq          [[buffer(1)]],
    device float*  Xs          [[buffer(2)]],
    device bfloat* Xsum_hi     [[buffer(3)]],
    device bfloat* Xsum_lo     [[buffer(4)]],
    constant QuantInt8Params& p[[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint g_in_tg = tid >> 3;
    uint sub = tid & 7u;
    uint g = tgid.x * 16u + g_in_tg;
    if (row >= p.M_pad || g >= p.kg) return;
    uint k0 = g * 64u + sub * 8u;
    uint64_t off = (uint64_t)row * p.K + k0;
    if (row >= p.M) {
        *(device uint2*)(Xq + off) = uint2(0u, 0u);
        if (sub == 0u) {
            uint64_t goff = (uint64_t)row * p.kg + g;
            Xs[goff] = 0.0f;
            Xsum_hi[goff] = (bfloat)0.0f;
            Xsum_lo[goff] = (bfloat)0.0f;
        }
        return;
    }
    float4 v0 = float4(*(device const bfloat4*)(X + off));
    float4 v1 = float4(*(device const bfloat4*)(X + off + 4u));
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q0 = char4(rint(v0 * inv));
    char4 q1 = char4(rint(v1 * inv));
    *(device uint2*)(Xq + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    int qsum = (int)q0.x + (int)q0.y + (int)q0.z + (int)q0.w + (int)q1.x + (int)q1.y + (int)q1.z + (int)q1.w;
    qsum += simd_shuffle_xor(qsum, 1);
    qsum += simd_shuffle_xor(qsum, 2);
    qsum += simd_shuffle_xor(qsum, 4);
    if (sub == 0u) {
        float sc = amax / 127.0f;
        uint64_t goff = (uint64_t)row * p.kg + g;
        Xs[goff] = sc;
        float sm = sc * (float)qsum;
        bfloat hi = (bfloat)sm;
        Xsum_hi[goff] = hi;
        Xsum_lo[goff] = (bfloat)(sm - (float)hi);
    }
}

template <uint BM, uint NSG>
inline void gemm_mlx8_int8_nax_staged_impl(
    device int8_t* Xq, device const float* Xs, device bfloat* Xsum_hi, device bfloat* Xsum_lo,
    device const uchar* W, device bfloat* S, device bfloat* Bi,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup int8_t* Ws, threadgroup bfloat* Sb,
    uint2 tgid, uint tid, uint sg, uint lane
) {
    constexpr int BKP = 80;
    constexpr int TILE_SZ = 64 * BKP;
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * BM, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sg_m = m0 + sg * 16u;
    const bool active_sg = (sg_m < p.M);
    const uint kg = p.K >> 6;

    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)(sg_m + fm) * p.K + 2u * fn);
    const device uint2* x1 = x0 + p.K;
    const device float* xs0_p = Xs + (uint64_t)(sg_m + fm) * kg;
    const device float* xs1_p = Xs + (uint64_t)(sg_m + fm + 8u) * kg;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_c[i] = 0;

    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    const uint bi = (NSG == 4u) ? (tid >> 1) : (tid >> 2);
    const uint bj = (NSG == 4u) ? ((tid & 1u) << 5) : ((tid & 3u) << 4);
    const uint r_glob = n0 + bi;
    const bool valid_r = (r_glob < p.N);
    const uint sb_idx = ((bi & 15u) >> 2) * 16u + (bi >> 4) * 4u + (bi & 3u);

    uint4 pf0, pf1;
    bfloat pf_sc = (bfloat)0.0f;
    auto fetch_w = [&](uint k_off, uint g) {
        if (valid_r) {
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k_off + bj;
            pf0 = *(device const uint4*)wp ^ uint4(0x80808080u);
            if constexpr (NSG == 4u) pf1 = *(device const uint4*)(wp + 16u) ^ uint4(0x80808080u);
            if (bj == 0u) pf_sc = S[(uint64_t)r_glob * kg + g];
        } else {
            pf0 = uint4(0u); pf1 = uint4(0u); pf_sc = (bfloat)0.0f;
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + bi * BKP;
        if constexpr (NSG == 4u) {
            dst += bj;
            *(threadgroup uint4*)(dst)       = uint4(pf0.x, pf0.z, pf1.x, pf1.z);
            *(threadgroup uint4*)(dst + 16u) = uint4(pf0.y, pf0.w, pf1.y, pf1.w);
        } else {
            uint blk = bj & ~31u;
            uint hi8 = (bj & 16u) >> 1;
            *(threadgroup uint2*)(dst + blk + hi8)       = uint2(pf0.x, pf0.z);
            *(threadgroup uint2*)(dst + blk + 16u + hi8) = uint2(pf0.y, pf0.w);
        }
        if (bj == 0u) Sb[st * 64u + sb_idx] = pf_sc;
    };

    uint2 a_cur[2];
    fetch_w(0u, 0u);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[0];
        a_cur[1] = x1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u, it = 0u; k < p.K; k += 64u, ++it) {
        const bool more = (k + 64u < p.K);
        if (more) fetch_w(k + 64u, (k + 64u) >> 6);
        if (active_sg) {
            threadgroup int8_t* ws = Ws + (it & 1u) * TILE_SZ;
            const threadgroup bfloat* sb = Sb + (it & 1u) * 64u;
            const uint g = k >> 6;
            const float xg0 = xs0_p[g];
            const float xg1 = xs1_p[g];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const uint kn = (s == 0u) ? (k + 32u) : (more ? (k + 64u) : k);
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                b_ten tB(ws + 32u * s, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }

            const threadgroup bfloat4* sv = (const threadgroup bfloat4*)(sb + 4u * fn);
            const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
            #pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    acc[8 * n + c]     = fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]);
                    acc[8 * n + 4 + c] = fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]);
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;

    constexpr auto desc_f = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, execution_simdgroup> f_op;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    tt tHi(Xsum_hi + (uint64_t)sg_m * kg, dextents<int, 2>((int)kg, 16), array<int, 2>{1, (int)kg});
    tt tLo(Xsum_lo + (uint64_t)sg_m * kg, dextents<int, 2>((int)kg, 16), array<int, 2>{1, (int)kg});
    tt tBi(Bi + (uint64_t)n0 * kg, dextents<int, 2>((int)kg, 64), array<int, 2>{1, (int)kg});
    tt tS (S  + (uint64_t)n0 * kg, dextents<int, 2>((int)kg, 64), array<int, 2>{1, (int)kg});
    auto ct_f = f_op.template get_destination_cooperative_tensor<tt, tt, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_f[i] = acc[i];
    f_op.run(tHi, tBi, ct_f);
    f_op.run(tLo, tBi, ct_f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) { acc[i] = ct_f[i]; ct_f[i] = 0.0f; }
    f_op.run(tHi, tS, ct_f);
    f_op.run(tLo, tS, ct_f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = fma(128.0f, ct_f[i], acc[i]);

    const bool is_bf = (p.flags & 1u) != 0u;
    const bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        const uint col = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = sg_m + fm + r * 8u;
            if (row < p.M) {
                if (col + 3u < p.N) {
                    uint64_t off = (uint64_t)row * p.N + col;
                    float4 v = float4(acc[8u * n + 4u * r + 0u], acc[8u * n + 4u * r + 1u],
                                      acc[8u * n + 4u * r + 2u], acc[8u * n + 4u * r + 3u]);
                    if (add_r) v += float4(*(device const bfloat4*)(aux + off));
                    if (is_bf) *(device bfloat4*)((device bfloat*)C + off) = bfloat4(v);
                    else       *(device float4*)((device float*)C + off)   = v;
                } else {
                    for (uint c = 0u; c < 4u; ++c) if (col + c < p.N) {
                        uint64_t off = (uint64_t)row * p.N + col + c;
                        float val = acc[8u * n + 4u * r + c];
                        if (add_r) val += (float)aux[off];
                        if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                        else       ((device float*)C)[off]  = val;
                    }
                }
            }
        }
    }
}

kernel void gemm_mlx8_int8_nax_64x64(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device bfloat* Xsum_hi [[buffer(2)]], device bfloat* Xsum_lo [[buffer(3)]],
    device const uchar* W [[buffer(4)]], device bfloat* S [[buffer(5)]], device bfloat* Bi [[buffer(6)]],
    device const bfloat* aux [[buffer(7)]], device void* C [[buffer(8)]], constant Mlx8Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16)));
    gemm_mlx8_int8_nax_staged_impl<64u, 4u>(Xq, Xs, Xsum_hi, Xsum_lo, W, S, Bi, aux, C, p, Ws, Sb, tgid, tid, sg, lane);
}

kernel void gemm_mlx8_int8_nax_128x64(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device bfloat* Xsum_hi [[buffer(2)]], device bfloat* Xsum_lo [[buffer(3)]],
    device const uchar* W [[buffer(4)]], device bfloat* S [[buffer(5)]], device bfloat* Bi [[buffer(6)]],
    device const bfloat* aux [[buffer(7)]], device void* C [[buffer(8)]], constant Mlx8Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16)));
    gemm_mlx8_int8_nax_staged_impl<128u, 8u>(Xq, Xs, Xsum_hi, Xsum_lo, W, S, Bi, aux, C, p, Ws, Sb, tgid, tid, sg, lane);
}


// ============================================================================
// 13. Move 37 R5: Zero-RSS GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203)
//     & Exact FP32 Short-Context Tree Attention (4/4 AR == c1 == c4 Parity!)
// ============================================================================
struct TopkDynParams { uint32_t B, V, chunks, K; };

kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i]; int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
                    }
                    lv[pos] = v; li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0]; ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i) ++ptr;
    }
}

// Exact FP32 Tree Decode SDPA for SWA (HD=256) matching g4_swa_decode_256 bit-for-bit!
// Grid = (32, B_tot), TG = (256)
kernel void g4_swa_decode_256_tree(
    device const bfloat* q_in      [[buffer(0)]],
    device const bfloat* k_ring    [[buffer(1)]],
    device const bfloat* v_ring    [[buffer(2)]],
    device const bfloat* tree_k    [[buffer(3)]],
    device const bfloat* tree_v    [[buffer(4)]],
    device bfloat* out             [[buffer(5)]],
    constant G4SwaAttnParams& p    [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint br = b >> 3, k_in_br = b & 7u;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint kv_end = p.start_pos + k_in_br + 1u;
    uint kv_start = (kv_end > p.window) ? (kv_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]);
    float4 q1 = float4(qp[lane * 2u + 1u]);

    device const bfloat* kb = k_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device const bfloat* vb = v_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    uint64_t tbase = (br > 0u) ? (((uint64_t)(br - 1u) * p.kv_heads + kvh) * 8u * 256u) : 0ull;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = kv_start + sg; pos < kv_end; pos += 8u) {
        device const bfloat4* kp;
        device const bfloat4* vp;
        if (br == 0u || pos < p.start_pos) {
            uint rp = pos & mask;
            kp = (device const bfloat4*)(kb + (uint64_t)rp * 256u);
            vp = (device const bfloat4*)(vb + (uint64_t)rp * 256u);
        } else {
            uint64_t toff = tbase + (uint64_t)(pos - p.start_pos) * 256u;
            kp = (device const bfloat4*)(tree_k + toff);
            vp = (device const bfloat4*)(tree_v + toff);
        }
        float sc = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        o0 = o0 * a + float4(vp[lane * 2u + 0u]) * be;
        o1 = o1 * a + float4(vp[lane * 2u + 1u]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)b * p.q_heads + h) * 256u);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l);
    }
}

// Exact FP32 Tree Decode SDPA for Global FA (HD=512, Elastic Paged KV Pool)
// Grid = (32, B_tot), TG = (256)
kernel void g4_fa_decode_512_tree(
    device const bfloat* q_in         [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const bfloat* tree_k       [[buffer(3)]],
    device const bfloat* tree_v       [[buffer(4)]],
    device bfloat* out                [[buffer(5)]],
    constant G4FaAttnParams& p        [[buffer(6)]],
    device const uint32_t* page_table [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint br = b >> 3, k_in_br = b & 7u;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint kv_end = p.start_pos + k_in_br + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 512u);
    float4 q0 = float4(qp[lane * 4u + 0u]), q1 = float4(qp[lane * 4u + 1u]);
    float4 q2 = float4(qp[lane * 4u + 2u]), q3 = float4(qp[lane * 4u + 3u]);

    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;
    uint64_t tbase = (br > 0u) ? (((uint64_t)(br - 1u) * p.kv_heads + kvh) * 8u * 512u) : 0ull;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    for (uint pos = sg; pos < kv_end; pos += 8u) {
        device const bfloat4* kp;
        device const bfloat4* vp;
        if (br == 0u || pos < p.start_pos) {
            uint phys_pg = pt[pos >> 10];
            uint pg_off  = pos & 1023u;
            uint64_t kv_off = (((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull + pg_off) * 512ull;
            kp = (device const bfloat4*)(k_cache + kv_off);
            vp = (device const bfloat4*)(v_cache + kv_off);
        } else {
            uint64_t toff = tbase + (uint64_t)(pos - p.start_pos) * 512u;
            kp = (device const bfloat4*)(tree_k + toff);
            vp = (device const bfloat4*)(tree_v + toff);
        }
        float sc = simd_sum(dot(q0, float4(kp[lane * 4u + 0u])) + dot(q1, float4(kp[lane * 4u + 1u]))
                          + dot(q2, float4(kp[lane * 4u + 2u])) + dot(q3, float4(kp[lane * 4u + 3u])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        o0 = o0 * a + float4(vp[lane * 4u + 0u]) * be;
        o1 = o1 * a + float4(vp[lane * 4u + 1u]) * be;
        o2 = o2 * a + float4(vp[lane * 4u + 2u]) * be;
        o3 = o3 * a + float4(vp[lane * 4u + 3u]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32], tg_o2[8][32], tg_o3[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1; tg_o2[sg][lane] = o2; tg_o3[sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go0 = float4(0.0f), go1 = float4(0.0f), go2 = float4(0.0f), go3 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w; go1 += tg_o1[s][lane] * w;
                go2 += tg_o2[s][lane] * w; go3 += tg_o3[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)b * p.q_heads + h) * 512u);
        dst[lane * 4u + 0u] = bfloat4(go0 * inv_l); dst[lane * 4u + 1u] = bfloat4(go1 * inv_l);
        dst[lane * 4u + 2u] = bfloat4(go2 * inv_l); dst[lane * 4u + 3u] = bfloat4(go3 * inv_l);
    }
}


kernel void g4_fa_prefill_nax_512_bq32_bk128_8sg(
    device bfloat* q_hm               [[buffer(0)]],
    device bfloat* k_cache            [[buffer(1)]],
    device bfloat* v_cache            [[buffer(2)]],
    device bfloat* out                [[buffer(3)]],
    device const uint32_t* page_table [[buffer(4)]],
    constant G4FaAttnParams& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint qb0 = tgid.x * 32u, h = tgid.y;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][128];
    threadgroup bfloat smP[32][128];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    constexpr float LOG2E = 1.4426950408889634f;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 512u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(512, (int32_t)p.B));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ0 = tQ.slice(0, (int32_t)qb0), mQ1 = tQ.slice(256, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; }

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, kv_end - (k0 & ~1023u));
        uint k_cnt    = min(128u, kv_end - k0);
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto mK0 = tK.slice(0, (int32_t)pg_off), mK1 = tK.slice(256, (int32_t)pg_off);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_cnt == 32u) && (k_cnt == 128u) && (k0 + 127u <= p.start_pos + qb0);
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 8u) {
                float s0 = smS[rr][lane], s1 = smS[rr][lane+32u], s2 = smS[rr][lane+64u], s3 = smS[rr][lane+96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = metal::fast::exp2((s0 - mn) * LOG2E), e1 = metal::fast::exp2((s1 - mn) * LOG2E);
                float e2 = metal::fast::exp2((s2 - mn) * LOG2E), e3 = metal::fast::exp2((s3 - mn) * LOG2E);
                float ps = simd_sum(e0 + e1 + e2 + e3);
                smP[rr][lane] = (bfloat)e0; smP[rr][lane+32u] = (bfloat)e1;
                smP[rr][lane+64u] = (bfloat)e2; smP[rr][lane+96u] = (bfloat)e3;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 8u) {
                uint qpos = p.start_pos + qb0 + rr;
                uint c0 = lane, c1 = lane+32u, c2 = lane+64u, c3 = lane+96u;
                bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
                bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
                bool v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos);
                bool v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos);
                float s0 = v0 ? smS[rr][c0] : -INFINITY, s1 = v1 ? smS[rr][c1] : -INFINITY;
                float s2 = v2 ? smS[rr][c2] : -INFINITY, s3 = v3 ? smS[rr][c3] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
                float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
                float e2 = v2 ? metal::fast::exp2((s2 - mn) * LOG2E) : 0.0f;
                float e3 = v3 ? metal::fast::exp2((s3 - mn) * LOG2E) : 0.0f;
                float ps = simd_sum(e0 + e1 + e2 + e3);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                smP[rr][c2] = (bfloat)e2; smP[rr][c3] = (bfloat)e3;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i]*=a; cO1[i]*=a; cO2[i]*=a; cO3[i]*=a;
            }
        }
        auto mV0 = tV.slice(0, (int32_t)pg_off), mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off), mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0); opPV.run(tP, mV1, cO1); opPV.run(tP, mV2, cO2); opPV.run(tP, mV3, cO3);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 512u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
                out[dst + 256u + col] = (bfloat)(cO2[i] * inv_l);
                out[dst + 384u + col] = (bfloat)(cO3[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 14. Gemma-4 Vision Bidirectional Prefill NAX FlashAttention-2 Kernels
//     Allows (q, k) whenever causal_ok(q, k) OR (k in [bd.x, bd.y)) where
//     bd = bidir_bounds[q_local] is the half-open [start, end) vision span
//     containing q (or {0, 0} for text tokens). Unused on text-only prompts!
// ============================================================================

// Sliding Attention (HD=256, BQ=32, BK=64, 4-SG, scale=1.0) with Vision Bidir Overlay
// Grid = (32, ceil(B / 32)), TG = (128)
kernel void g4_swa_prefill_nax_256_bidir(
    device bfloat* q_hm            [[buffer(0)]], // [32, B, 256]
    device bfloat* k_ring          [[buffer(1)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* v_ring          [[buffer(2)]], // [MAX_SLOTS, 16, ring_cap, 256]
    device bfloat* out             [[buffer(3)]], // [B, 32, 256]
    device const uint2* bidir_bnds [[buffer(4)]], // [B] half-open [s, e) or {0, 0}
    constant G4SwaAttnParams& p    [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_min_pos = p.start_pos + qb0;
    uint causal_kv_end = q_min_pos + q_cnt;
    uint kv_end = causal_kv_end;
    uint kv_min = (q_min_pos + 1u > p.window) ? (q_min_pos + 1u - p.window) : 0u;
    for (uint r = 0u; r < q_cnt; ++r) {
        uint2 bd = bidir_bnds[qb0 + r];
        if (bd.y > kv_end) kv_end = bd.y;
        if (bd.y > 0u && bd.x < kv_min) kv_min = bd.x;
    }
    uint k_start = kv_min & ~63u;
    uint mask = p.ring_cap - 1u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    uint max_win_lo = (causal_kv_end > p.window) ? (causal_kv_end - p.window) : 0u;
    for (uint k0 = k_start; k0 < kv_end; k0 += 64u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_cnt == 32u) && (k0 >= max_win_lo) && (k0 + 63u <= q_min_pos);
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                uint c0 = lane, c1 = lane + 32u;
                float s0 = smS[rr][c0], s1 = smS[rr][c1];
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = metal::fast::exp2((s0 - mn) * LOG2E);
                float e1 = metal::fast::exp2((s1 - mn) * LOG2E);
                float ps = simd_sum(e0 + e1);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                uint qpos = p.start_pos + qb0 + rr;
                uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
                uint2 bd = (rr < q_cnt) ? bidir_bnds[qb0 + rr] : uint2(0u, 0u);
                uint c0 = lane, c1 = lane + 32u;
                uint p0_pos = k0 + c0, p1_pos = k0 + c1;
                bool v0 = (rr < q_cnt) && (p0_pos < kv_end) &&
                          (((p0_pos >= win_lo) && (p0_pos <= qpos)) || ((p0_pos >= bd.x) && (p0_pos < bd.y)));
                bool v1 = (rr < q_cnt) && (p1_pos < kv_end) &&
                          (((p1_pos >= win_lo) && (p1_pos <= qpos)) || ((p1_pos >= bd.x) && (p1_pos < bd.y)));
                float s0 = v0 ? smS[rr][c0] : -INFINITY;
                float s1 = v1 ? smS[rr][c1] : -INFINITY;
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
                float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
                float ps = simd_sum(e0 + e1);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
            }
        }
    }
}

// Global Full Attention (HD=512, BQ=32, BK=128, 8-SG, Elastic Paged KV Pool) with Vision Bidir Overlay
// Grid = (ceil(B / 32), 32 Q heads), TG = (256)
kernel void g4_fa_prefill_nax_512_bidir(
    device bfloat* q_hm               [[buffer(0)]],
    device bfloat* k_cache            [[buffer(1)]],
    device bfloat* v_cache            [[buffer(2)]],
    device bfloat* out                [[buffer(3)]],
    device const uint32_t* page_table [[buffer(4)]],
    device const uint2* bidir_bnds    [[buffer(5)]],
    constant G4FaAttnParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint qb0 = tgid.x * 32u, h = tgid.y;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][128];
    threadgroup bfloat smP[32][128];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    for (uint r = 0u; r < q_cnt; ++r) {
        uint2 bd = bidir_bnds[qb0 + r];
        if (bd.y > kv_end) kv_end = bd.y;
    }
    constexpr float LOG2E = 1.4426950408889634f;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 512u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(512, (int32_t)p.B));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());
    auto tKV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, 1024));

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ0 = tQ.slice(0, (int32_t)qb0), mQ1 = tQ.slice(256, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(128, 0)), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(256, 0)), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tKV_proto.slice(384, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i]=0; cO1[i]=0; cO2[i]=0; cO3[i]=0; }

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint phys_pg  = pt[k0 >> 10];
        uint pg_off   = k0 & 1023u;
        uint pg_valid = min(1024u, kv_end - (k0 & ~1023u));
        uint k_cnt    = min(128u, kv_end - k0);
        device bfloat* k_base = k_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        device bfloat* v_base = v_cache + ((uint64_t)phys_pg * p.kv_heads + kvh) * (1024ull * 512ull);
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(512, (int32_t)pg_valid));
        auto mK0 = tK.slice(0, (int32_t)pg_off), mK1 = tK.slice(256, (int32_t)pg_off);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;
        opQK.run(mQ0, mK0, cS);
        opQK.run(mQ1, mK1, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_cnt == 32u) && (k_cnt == 128u) && (k0 + 127u <= p.start_pos + qb0);
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 8u) {
                float s0 = smS[rr][lane], s1 = smS[rr][lane+32u], s2 = smS[rr][lane+64u], s3 = smS[rr][lane+96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = metal::fast::exp2((s0 - mn) * LOG2E), e1 = metal::fast::exp2((s1 - mn) * LOG2E);
                float e2 = metal::fast::exp2((s2 - mn) * LOG2E), e3 = metal::fast::exp2((s3 - mn) * LOG2E);
                float ps = simd_sum(e0 + e1 + e2 + e3);
                smP[rr][lane] = (bfloat)e0; smP[rr][lane+32u] = (bfloat)e1;
                smP[rr][lane+64u] = (bfloat)e2; smP[rr][lane+96u] = (bfloat)e3;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 8u) {
                uint qpos = p.start_pos + qb0 + rr;
                uint2 bd = (rr < q_cnt) ? bidir_bnds[qb0 + rr] : uint2(0u, 0u);
                uint c0 = lane, c1 = lane+32u, c2 = lane+64u, c3 = lane+96u;
                uint p0 = k0 + c0, p1 = k0 + c1, p2 = k0 + c2, p3 = k0 + c3;
                bool v0 = (rr < q_cnt) && (c0 < k_cnt) && ((p0 <= qpos) || ((p0 >= bd.x) && (p0 < bd.y)));
                bool v1 = (rr < q_cnt) && (c1 < k_cnt) && ((p1 <= qpos) || ((p1 >= bd.x) && (p1 < bd.y)));
                bool v2 = (rr < q_cnt) && (c2 < k_cnt) && ((p2 <= qpos) || ((p2 >= bd.x) && (p2 < bd.y)));
                bool v3 = (rr < q_cnt) && (c3 < k_cnt) && ((p3 <= qpos) || ((p3 >= bd.x) && (p3 < bd.y)));
                float s0 = v0 ? smS[rr][c0] : -INFINITY, s1 = v1 ? smS[rr][c1] : -INFINITY;
                float s2 = v2 ? smS[rr][c2] : -INFINITY, s3 = v3 ? smS[rr][c3] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
                float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
                float e2 = v2 ? metal::fast::exp2((s2 - mn) * LOG2E) : 0.0f;
                float e3 = v3 ? metal::fast::exp2((s3 - mn) * LOG2E) : 0.0f;
                float ps = simd_sum(e0 + e1 + e2 + e3);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                smP[rr][c2] = (bfloat)e2; smP[rr][c3] = (bfloat)e3;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i]*=a; cO1[i]*=a; cO2[i]*=a; cO3[i]*=a;
            }
        }
        auto mV0 = tV.slice(0, (int32_t)pg_off), mV1 = tV.slice(128, (int32_t)pg_off);
        auto mV2 = tV.slice(256, (int32_t)pg_off), mV3 = tV.slice(384, (int32_t)pg_off);
        opPV.run(tP, mV0, cO0); opPV.run(tP, mV1, cO1); opPV.run(tP, mV2, cO2); opPV.run(tP, mV3, cO3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 512u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
                out[dst + 256u + col] = (bfloat)(cO2[i] * inv_l);
                out[dst + 384u + col] = (bfloat)(cO3[i] * inv_l);
            }
        }
    }
}

// Move 37 R7: Zero-Spill 8-SG BQ=32 BK=128 SWA (HD=256: 32 acc regs/thread, 2x larger BK=128 NAX tile!)
kernel void g4_swa_prefill_nax_256_bq32_bk128_8sg(
    device bfloat* q_hm         [[buffer(0)]],
    device bfloat* k_ring       [[buffer(1)]],
    device bfloat* v_ring       [[buffer(2)]],
    device bfloat* out          [[buffer(3)]],
    constant G4SwaAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint qb0 = tgid.x * 32u, h = tgid.y;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][128];
    threadgroup bfloat smP[32][128];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_min_pos = p.start_pos + qb0;
    uint kv_end = q_min_pos + q_cnt;
    uint kv_min = (q_min_pos + 1u > p.window) ? (q_min_pos + 1u - p.window) : 0u;
    uint k_start = kv_min & ~127u;
    uint mask = p.ring_cap - 1u;
    constexpr float LOG2E = 1.4426950408889634f;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;
    device bfloat* v_base = v_ring + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.ring_cap * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)p.ring_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    uint max_win_lo = (kv_end > p.window) ? (kv_end - p.window) : 0u;
    for (uint k0 = k_start; k0 < kv_end; k0 += 128u) {
        uint rp0 = k0 & mask;
        auto mK = tK.slice(0, (int32_t)rp0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_cnt == 32u) && (k0 >= max_win_lo) && (k0 + 127u <= q_min_pos);
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 8u) {
                float s0 = smS[rr][lane], s1 = smS[rr][lane+32u], s2 = smS[rr][lane+64u], s3 = smS[rr][lane+96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = metal::fast::exp2((s0 - mn) * LOG2E), e1 = metal::fast::exp2((s1 - mn) * LOG2E);
                float e2 = metal::fast::exp2((s2 - mn) * LOG2E), e3 = metal::fast::exp2((s3 - mn) * LOG2E);
                float ps = simd_sum(e0 + e1 + e2 + e3);
                smP[rr][lane] = (bfloat)e0; smP[rr][lane+32u] = (bfloat)e1;
                smP[rr][lane+64u] = (bfloat)e2; smP[rr][lane+96u] = (bfloat)e3;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 8u) {
                uint qpos = q_min_pos + rr;
                uint win_lo = (qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
                uint c0 = lane, c1 = lane+32u, c2 = lane+64u, c3 = lane+96u;
                bool v0 = (rr < q_cnt) && (k0 + c0 >= win_lo) && (k0 + c0 <= qpos);
                bool v1 = (rr < q_cnt) && (k0 + c1 >= win_lo) && (k0 + c1 <= qpos);
                bool v2 = (rr < q_cnt) && (k0 + c2 >= win_lo) && (k0 + c2 <= qpos);
                bool v3 = (rr < q_cnt) && (k0 + c3 >= win_lo) && (k0 + c3 <= qpos);
                float s0 = v0 ? smS[rr][c0] : -INFINITY, s1 = v1 ? smS[rr][c1] : -INFINITY;
                float s2 = v2 ? smS[rr][c2] : -INFINITY, s3 = v3 ? smS[rr][c3] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2((mo - mn) * LOG2E);
                float e0 = v0 ? metal::fast::exp2((s0 - mn) * LOG2E) : 0.0f;
                float e1 = v1 ? metal::fast::exp2((s1 - mn) * LOG2E) : 0.0f;
                float e2 = v2 ? metal::fast::exp2((s2 - mn) * LOG2E) : 0.0f;
                float e3 = v3 ? metal::fast::exp2((s3 - mn) * LOG2E) : 0.0f;
                float ps = simd_sum(e0 + e1 + e2 + e3);
                smP[rr][c0] = (bfloat)e0; smP[rr][c1] = (bfloat)e1;
                smP[rr][c2] = (bfloat)e2; smP[rr][c3] = (bfloat)e3;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)rp0);
        auto mV1 = tV.slice(128, (int32_t)rp0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t dst = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u;
                out[dst + col]        = (bfloat)(cO0[i] * inv_l);
                out[dst + 128u + col] = (bfloat)(cO1[i] * inv_l);
            }
        }
    }
}


// ============================================================================
// 15. Move 37 R8: Single-Tile BM=64 8 KB Double-Buffered BN=16/BN=32 BK=128
//     MLX8 & Q4_0 DFlash2 Kernels (Cuts B=64 linear 128ms -> 81ms, -37%!)
// ============================================================================

kernel void gemm_mlx8_bn32_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<64>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<64>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<64>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<64>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn16_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Mlx8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_impl<64>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn16_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn16_bk128_sk_impl<64>(A, W, S, C_part, p, smW, tgid, tid); }
