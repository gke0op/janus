// ============================================================================
// JANUS // shaders/janus_metal.metal
//
// Standalone Apple Silicon Metal compute kernels for Hybrid Gated DeltaNet +
// Full Gated Attention models (e.g. Qwen3.8-27B / Qwen3.5-27B):
//   - 48 Gated DeltaNet layers (causal depthwise conv1d L=4 + SiLU,
//     L2-norm Q/K, exp(-exp(A_log)*softplus(a+dt_bias)) decay, sigmoid(b)
//     delta rule update in FP32 [48, 128, 128], and RMSNormGated * SiLU(z))
//   - 16 Full Gated Attention layers (interleaved [Q, Gate] per head,
//     Q/K RMSNorm, 0.25 Partial NeoX RoPE, GQA 24:4, sigmoid(gate) output)
//   - RMSNorm (+ optional fused Block-64 FWHT), SwiGLU (+ FWHT-64)
//   - 2D-grid Batched MatVec (`grid.y = B`) and simdgroup_float8x8 MMA GEMM
//     for BF16, Q8, Q4_HAD, Q3_HAD, and Q2_HAD so batched prefill and
//     speculative tree verification amortize each NVMe weight sweep.
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct bf8 { bfloat4 lo; bfloat4 hi; };
struct f8  { float4  lo; float4  hi; };
struct c8  { char4   lo; char4   hi; };

inline float q4_dot8_std(f8 xv, uint pk, float neg8_xsum) {
    const float4 w0 = float4(
        float(pk & 0xFu),
        float((pk >> 4) & 0xFu),
        float((pk >> 8) & 0xFu),
        float((pk >> 12) & 0xFu)
    );
    const float4 w1 = float4(
        float((pk >> 16) & 0xFu),
        float((pk >> 20) & 0xFu),
        float((pk >> 24) & 0xFu),
        float((pk >> 28) & 0xFu)
    );
    return neg8_xsum + dot(xv.lo, w0) + dot(xv.hi, w1);
}

inline float q2_dot16_std(f8 xv0, f8 xv1, uint pk, float xsum16, half sc) {
    const float4 w0 = float4(
        float(pk & 3u),
        float((pk >> 2) & 3u),
        float((pk >> 4) & 3u),
        float((pk >> 6) & 3u)
    );
    const float4 w1 = float4(
        float((pk >> 8) & 3u),
        float((pk >> 10) & 3u),
        float((pk >> 12) & 3u),
        float((pk >> 14) & 3u)
    );
    const float4 w2 = float4(
        float((pk >> 16) & 3u),
        float((pk >> 18) & 3u),
        float((pk >> 20) & 3u),
        float((pk >> 22) & 3u)
    );
    const float4 w3 = float4(
        float((pk >> 24) & 3u),
        float((pk >> 26) & 3u),
        float((pk >> 28) & 3u),
        float((pk >> 30) & 3u)
    );
    const float qdot = dot(xv0.lo, w0) + dot(xv0.hi, w1) + dot(xv1.lo, w2) + dot(xv1.hi, w3);
    return fma(2.0f, qdot, -3.0f * xsum16) * float(sc);
}

inline float q3_word10_dot(float4 v0, float4 v1, float2 v2, uint w) {
    const float4 q0 = float4(
        float(w & 7u),
        float((w >> 3) & 7u),
        float((w >> 6) & 7u),
        float((w >> 9) & 7u)
    );
    const float4 q1 = float4(
        float((w >> 12) & 7u),
        float((w >> 15) & 7u),
        float((w >> 18) & 7u),
        float((w >> 21) & 7u)
    );
    const float2 q2 = float2(
        float((w >> 24) & 7u),
        float((w >> 27) & 7u)
    );
    return dot(v0, q0) + dot(v1, q1) + dot(v2, q2);
}

inline void q3_group32_pair_std(
    device const float4* x4, uint b4,
    uint a0, uint a1, uint a2,
    uint b0, uint b1, uint b2,
    thread float& dot0, thread float& dot1
) {
    device const f8* x8 = (device const f8*)(x4 + b4);
    const f8 xv0 = x8[0u];
    const f8 xv1 = x8[1u];
    const f8 xv2 = x8[2u];
    const f8 xv3 = x8[3u];

    const float4 sum4 = (xv0.lo + xv0.hi) + (xv1.lo + xv1.hi) + (xv2.lo + xv2.hi) + (xv3.lo + xv3.hi);
    const float xsum = (sum4.x + sum4.y) + (sum4.z + sum4.w);

    const float4 m0 = float4(xv1.lo.z, xv1.lo.w, xv1.hi.x, xv1.hi.y);
    const float4 m1 = float4(xv1.hi.z, xv1.hi.w, xv2.lo.x, xv2.lo.y);

    const uint a_e30 = ((a0 >> 30) & 3u) | (((a1 >> 30) & 1u) << 2);
    const uint a_e31 = ((a1 >> 31) & 1u) | (((a2 >> 30) & 3u) << 1);
    const float qa = q3_word10_dot(xv0.lo, xv0.hi, xv1.lo.xy, a0)
                   + q3_word10_dot(m0, m1, xv2.lo.zw, a1)
                   + q3_word10_dot(xv2.hi, xv3.lo, xv3.hi.xy, a2)
                   + dot(xv3.hi.zw, float2(float(a_e30), float(a_e31)));
    dot0 = fma(-3.0f, xsum, qa);

    const uint b_e30 = ((b0 >> 30) & 3u) | (((b1 >> 30) & 1u) << 2);
    const uint b_e31 = ((b1 >> 31) & 1u) | (((b2 >> 30) & 3u) << 1);
    const float qb = q3_word10_dot(xv0.lo, xv0.hi, xv1.lo.xy, b0)
                   + q3_word10_dot(m0, m1, xv2.lo.zw, b1)
                   + q3_word10_dot(xv2.hi, xv3.lo, xv3.hi.xy, b2)
                   + dot(xv3.hi.zw, float2(float(b_e30), float(b_e31)));
    dot1 = fma(-3.0f, xsum, qb);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ============================================================================
// 1. Batched Effective-Weight RMSNorm (`x * inv_rms * w`) + Optional Fused FWHT-64
//    (Packer normalizes HF zero-centered `1+w` -> effective `w` at pack time;
//     MLX checkpoints are already 1-centered.)
//    `grid = (1, B)`, `tg = (256, 1)`
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* out_rot [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { D, bits(eps), do_fwht, x_base_off }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint d = dims.x;
    const float eps = as_type<float>(dims.y);
    const bool do_fwht = (dims.z != 0u);
    const uint b = tg_pos.y;
    device const float* xp = x + dims.w + uint64_t(b) * d;
    device float* op = out + uint64_t(b) * d;
    device float* orp = out_rot + uint64_t(b) * d;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;

    float sq = 0.0f;
    for (uint i = lid; i < d; i += 256u) {
        const float v = xp[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_red[8];
    if (lane == 0u) s_red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (lane < 8u) ? s_red[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    const float inv_rms = rsqrt(total_sq / float(d) + eps);

    if (!do_fwht) {
        for (uint i = lid; i < d; i += 256u) {
            op[i] = xp[i] * inv_rms * w[i];
        }
    } else {
        const uint n_blks = d >> 6;
        for (uint blk = sg_id; blk < n_blks; blk += 8u) {
            const uint base = blk * 64u;
            const uint i0 = base + lane;
            const uint i1 = base + lane + 32u;
            float a = xp[i0] * inv_rms * w[i0];
            float bval = xp[i1] * inv_rms * w[i1];
            op[i0] = a;
            op[i1] = bval;
            #pragma unroll
            for (uint st = 0u; st < 5u; st++) {
                const uint h = 1u << st;
                const bool upper = (lane & h) != 0u;
                const float pa = simd_shuffle_xor(a, ushort(h));
                const float pb = simd_shuffle_xor(bval, ushort(h));
                a = upper ? (pa - a) : (a + pa);
                bval = upper ? (pb - bval) : (bval + pb);
            }
            orp[i0] = (a + bval) * 0.125f;
            orp[i1] = (a - bval) * 0.125f;
        }
    }
}

// ============================================================================
// 2. Batched FWHT-64, Fused SwiGLU (+ FWHT-64), and Residual Add
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_fwht64(
    device const float* x_in [[buffer(0)]],
    device float* x_out [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // { dim (mult of 64), 0, 0, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint dim = dims.x;
    const uint b = tg_pos.y;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint blk_base = (tg_pos.x * 8u + sg_id) * 64u;
    if (blk_base >= dim) return;

    device const float* xp = x_in + uint64_t(b) * dim;
    device float* op = x_out + uint64_t(b) * dim;
    float a = xp[blk_base + lane];
    float bv = xp[blk_base + lane + 32u];
    #pragma unroll
    for (uint st = 0u; st < 5u; st++) {
        const uint h = 1u << st;
        const bool upper = (lane & h) != 0u;
        const float pa = simd_shuffle_xor(a, ushort(h));
        const float pb = simd_shuffle_xor(bv, ushort(h));
        a = upper ? (pa - a) : (a + pa);
        bv = upper ? (pb - bv) : (bv + pb);
    }
    op[blk_base + lane] = (a + bv) * 0.125f;
    op[blk_base + lane + 32u] = (a - bv) * 0.125f;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_swiglu_fwht64(
    device const float* gate_in [[buffer(0)]],
    device const float* up_in [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // { F (mult of 64), do_fwht, 0, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint F = dims.x;
    const bool do_fwht = (dims.y != 0u);
    const uint b = tg_pos.y;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint blk_base = (tg_pos.x * 8u + sg_id) * 64u;
    if (blk_base >= F) return;

    const uint64_t boff = uint64_t(b) * F;
    const uint i0 = blk_base + lane;
    const uint i1 = blk_base + lane + 32u;
    float a = silu_f32(gate_in[boff + i0]) * up_in[boff + i0];
    float bv = silu_f32(gate_in[boff + i1]) * up_in[boff + i1];
    if (do_fwht) {
        #pragma unroll
        for (uint st = 0u; st < 5u; st++) {
            const uint h = 1u << st;
            const bool upper = (lane & h) != 0u;
            const float pa = simd_shuffle_xor(a, ushort(h));
            const float pb = simd_shuffle_xor(bv, ushort(h));
            a = upper ? (pa - a) : (a + pa);
            bv = upper ? (pb - bv) : (bv + pb);
        }
        out[boff + i0] = (a + bv) * 0.125f;
        out[boff + i1] = (a - bv) * 0.125f;
    } else {
        out[boff + i0] = a;
        out[boff + i1] = bv;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_resid_add(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // { D, 0, 0, 0 }
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = dims.x;
    if (gid.x >= d) return;
    const uint64_t idx = uint64_t(gid.y) * d + gid.x;
    x[idx] = x[idx] + delta[idx];
}

// ============================================================================
// 3. 2D-Grid Batched MatVec Kernels (`grid.y = B`, `x_off`, `out_off`)
//    Supports BF16, Q8, Q4_HAD/Q4_SYM, Q3_HAD, and Q2_HAD!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_matvec_bf16(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // { in_dim (mult of 8), out_dim, x_off, out_off }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x;
    const uint out_dim = dims.y;
    const uint b = tg_pos.y;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row0 = (tg_pos.x * 8u + sg_id) * 2u;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1u) < out_dim;

    const uint chunks8 = in_dim >> 3;
    device const f8* x8 = (device const f8*)(x + dims.z + uint64_t(b) * in_dim);
    device const bf8* w0 = (device const bf8*)(w_bf16 + uint64_t(row0) * uint64_t(in_dim));
    device const bf8* w1 = has_r1 ? (device const bf8*)(w_bf16 + uint64_t(row0 + 1u) * uint64_t(in_dim)) : w0;

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint c = lane; c < chunks8; c += 32u) {
        const f8 xv = x8[c];
        const bf8 v0 = w0[c];
        a0 = fma(xv.lo, float4(v0.lo), a0);
        a0 = fma(xv.hi, float4(v0.hi), a0);
        if (has_r1) {
            const bf8 v1 = w1[c];
            a1 = fma(xv.lo, float4(v1.lo), a1);
            a1 = fma(xv.hi, float4(v1.hi), a1);
        }
    }
    const float s0 = simd_sum(a0.x + a0.y + a0.z + a0.w);
    const float s1 = simd_sum(a1.x + a1.y + a1.z + a1.w);
    if (lane == 0u) {
        device float* op = out + dims.w + uint64_t(b) * out_dim;
        op[row0] = s0;
        if (has_r1) op[row0 + 1u] = s1;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_matvec_q8(
    device const float* x [[buffer(0)]],
    device const char* w_q8 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, x_off, out_off }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x;
    const uint out_dim = dims.y;
    const uint b = tg_pos.y;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row0 = (tg_pos.x * 8u + sg_id) * 2u;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1u) < out_dim;

    const uint n_groups = in_dim >> 5;
    const uint chunks8 = in_dim >> 3;
    device const f8* x8 = (device const f8*)(x + dims.z + uint64_t(b) * in_dim);
    device const c8* q0 = (device const c8*)(w_q8 + uint64_t(row0) * uint64_t(in_dim));
    device const c8* q1 = has_r1 ? (device const c8*)(w_q8 + uint64_t(row0 + 1u) * uint64_t(in_dim)) : q0;
    device const half* sc0 = w_sc + uint64_t(row0) * uint64_t(n_groups);
    device const half* sc1 = has_r1 ? (w_sc + uint64_t(row0 + 1u) * uint64_t(n_groups)) : sc0;

    float s0 = 0.0f, s1 = 0.0f;
    for (uint c = lane; c < chunks8; c += 32u) {
        const uint g = c >> 2;
        const f8 xv = x8[c];
        const c8 v0 = q0[c];
        s0 = fma(dot(xv.lo, float4(v0.lo)) + dot(xv.hi, float4(v0.hi)), float(sc0[g]), s0);
        if (has_r1) {
            const c8 v1 = q1[c];
            s1 = fma(dot(xv.lo, float4(v1.lo)) + dot(xv.hi, float4(v1.hi)), float(sc1[g]), s1);
        }
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (lane == 0u) {
        device float* op = out + dims.w + uint64_t(b) * out_dim;
        op[row0] = s0;
        if (has_r1) op[row0 + 1u] = s1;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_matvec_q4(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, x_off, out_off }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint in_dim = dims.x;
    const uint out_dim = dims.y;
    const uint b = tg_pos.y;
    const uint sgs_per_tg = tg_size.x >> 5;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row0 = (tg_pos.x * sgs_per_tg + sg_id) * 4u;
    if (row0 >= out_dim) return;
    const uint r1 = min(row0 + 1u, out_dim - 1u);
    const uint r2 = min(row0 + 2u, out_dim - 1u);
    const uint r3 = min(row0 + 3u, out_dim - 1u);

    const uint n_groups = in_dim >> 5;
    const uint chunks8 = in_dim >> 3;
    device const f8* x8 = (device const f8*)(x + dims.z + uint64_t(b) * in_dim);
    device const uint* q0 = w_q4 + uint64_t(row0) * uint64_t(chunks8);
    device const uint* q1 = w_q4 + uint64_t(r1) * uint64_t(chunks8);
    device const uint* q2 = w_q4 + uint64_t(r2) * uint64_t(chunks8);
    device const uint* q3 = w_q4 + uint64_t(r3) * uint64_t(chunks8);
    device const half* sc0 = w_sc + uint64_t(row0) * uint64_t(n_groups);
    device const half* sc1 = w_sc + uint64_t(r1) * uint64_t(n_groups);
    device const half* sc2 = w_sc + uint64_t(r2) * uint64_t(n_groups);
    device const half* sc3 = w_sc + uint64_t(r3) * uint64_t(n_groups);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint c = lane; c < chunks8; c += 32u) {
        const uint g = c >> 2;
        const f8 xv = x8[c];
        const uint p0 = q0[c], p1 = q1[c], p2 = q2[c], p3 = q3[c];
        const float hs0 = float(sc0[g]), hs1 = float(sc1[g]), hs2 = float(sc2[g]), hs3 = float(sc3[g]);
        const float4 xs = xv.lo + xv.hi;
        const float n8 = -8.0f * ((xs.x + xs.y) + (xs.z + xs.w));
        s0 = fma(q4_dot8_std(xv, p0, n8), hs0, s0);
        s1 = fma(q4_dot8_std(xv, p1, n8), hs1, s1);
        s2 = fma(q4_dot8_std(xv, p2, n8), hs2, s2);
        s3 = fma(q4_dot8_std(xv, p3, n8), hs3, s3);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0u) {
        device float* op = out + dims.w + uint64_t(b) * out_dim;
        op[row0] = s0;
        if (row0 + 1u < out_dim) op[row0 + 1u] = s1;
        if (row0 + 2u < out_dim) op[row0 + 2u] = s2;
        if (row0 + 3u < out_dim) op[row0 + 3u] = s3;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_matvec_q3(
    device const float* x [[buffer(0)]],
    device const uint* w_q3 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, x_off, out_off }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint in_dim = dims.x;
    const uint out_dim = dims.y;
    const uint b = tg_pos.y;
    const uint sgs_per_tg = tg_size.x >> 5;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row0 = (tg_pos.x * sgs_per_tg + sg_id) * 2u;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1u) < out_dim;

    const uint n_groups = in_dim >> 5;
    device const float4* x4 = (device const float4*)(x + dims.z + uint64_t(b) * in_dim);
    device const uint* q0 = w_q3 + uint64_t(row0) * uint64_t(n_groups) * 3u;
    device const uint* q1 = has_r1 ? (w_q3 + uint64_t(row0 + 1u) * uint64_t(n_groups) * 3u) : q0;
    device const half* sc0 = w_sc + uint64_t(row0) * uint64_t(n_groups);
    device const half* sc1 = has_r1 ? (w_sc + uint64_t(row0 + 1u) * uint64_t(n_groups)) : sc0;

    float s0 = 0.0f, s1 = 0.0f;
    for (uint g = lane; g < n_groups; g += 32u) {
        const uint g3 = g * 3u;
        const uint a0 = q0[g3], a1 = q0[g3 + 1u], a2 = q0[g3 + 2u];
        const uint b0 = has_r1 ? q1[g3] : 0u, b1 = has_r1 ? q1[g3 + 1u] : 0u, b2 = has_r1 ? q1[g3 + 2u] : 0u;
        float d0, d1;
        q3_group32_pair_std(x4, g * 8u, a0, a1, a2, b0, b1, b2, d0, d1);
        s0 = fma(d0, float(sc0[g]), s0);
        if (has_r1) s1 = fma(d1, float(sc1[g]), s1);
    }
    s0 = simd_sum(s0);
    if (has_r1) s1 = simd_sum(s1);
    if (lane == 0u) {
        device float* op = out + dims.w + uint64_t(b) * out_dim;
        op[row0] = s0;
        if (has_r1) op[row0 + 1u] = s1;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_matvec_q2(
    device const float* x [[buffer(0)]],
    device const uint* w_q2 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, x_off, out_off }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint in_dim = dims.x;
    const uint out_dim = dims.y;
    const uint b = tg_pos.y;
    const uint sgs_per_tg = tg_size.x >> 5;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row0 = (tg_pos.x * sgs_per_tg + sg_id) * 2u;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1u) < out_dim;

    const uint n_groups = in_dim >> 5;
    const uint chunks16 = in_dim >> 4;
    device const f8* x8 = (device const f8*)(x + dims.z + uint64_t(b) * in_dim);
    device const uint* q0 = w_q2 + uint64_t(row0) * uint64_t(chunks16);
    device const uint* q1 = has_r1 ? (w_q2 + uint64_t(row0 + 1u) * uint64_t(chunks16)) : q0;
    device const half* sc0 = w_sc + uint64_t(row0) * uint64_t(n_groups);
    device const half* sc1 = has_r1 ? (w_sc + uint64_t(row0 + 1u) * uint64_t(n_groups)) : sc0;

    float s0 = 0.0f, s1 = 0.0f;
    for (uint c = lane; c < chunks16; c += 32u) {
        const uint g = c >> 1;
        const uint p0 = q0[c];
        const uint p1 = has_r1 ? q1[c] : 0u;
        const f8 xv0 = x8[c * 2u + 0u];
        const f8 xv1 = x8[c * 2u + 1u];
        const float xsum = (xv0.lo.x + xv0.lo.y + xv0.lo.z + xv0.lo.w)
                         + (xv0.hi.x + xv0.hi.y + xv0.hi.z + xv0.hi.w)
                         + (xv1.lo.x + xv1.lo.y + xv1.lo.z + xv1.lo.w)
                         + (xv1.hi.x + xv1.hi.y + xv1.hi.z + xv1.hi.w);
        s0 += q2_dot16_std(xv0, xv1, p0, xsum, sc0[g]);
        if (has_r1) s1 += q2_dot16_std(xv0, xv1, p1, xsum, sc1[g]);
    }
    s0 = simd_sum(s0);
    if (has_r1) s1 = simd_sum(s1);
    if (lane == 0u) {
        device float* op = out + dims.w + uint64_t(b) * out_dim;
        op[row0] = s0;
        if (has_r1) op[row0 + 1u] = s1;
    }
}

// ============================================================================
// 3b. Native Apple Silicon M3 (AGX G16G) FP32 simdgroup_float8x8 MMA GEMM
//     (BM=32, BN=64, BK=32, 13.5 KiB SRAM <= 16 KiB, full FP32 inputs & accum!)
//     1 weight DRAM pass per 32 tokens, 4 accumulators/SG -> zero spills, high occupancy,
//     and bit-exact parity (<5e-4) with B=1 scalar MatVec!
// ============================================================================
inline void q35_mma_load_x_tile(
    uint b0, uint lid, uint B, uint in_dim, uint k0,
    device const float* x_ptr,
    threadgroup float* As_ptr
) {
    const uint ar = lid >> 3;
    const uint ac = (lid & 7u) << 2;
    if (b0 + ar < B) {
        *(threadgroup float4*)(As_ptr + ar * 36u + ac) = *(device const float4*)(x_ptr + uint64_t(b0 + ar) * uint64_t(in_dim) + k0 + ac);
    } else {
        *(threadgroup float4*)(As_ptr + ar * 36u + ac) = float4(0.0f);
    }
}

inline void q35_mma_compute_tile(
    threadgroup float* As_ptr,
    threadgroup float* Bs_ptr,
    uint sg_m, uint sg_n,
    thread simdgroup_float8x8 (&acc)[4]
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_float8x8 ma;
        simdgroup_load(ma, As_ptr + (sg_m * 8u) * 36u + kk, 36, ulong2(0, 0), false);
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ni++) {
            simdgroup_float8x8 mb;
            simdgroup_load(mb, Bs_ptr + (sg_n * 32u + ni * 8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[ni], ma, mb, acc[ni]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void q35_mma_store_out(
    threadgroup float* smem_ptr,
    thread simdgroup_float8x8 (&acc)[4],
    uint sg_m, uint sg_n, uint lid, uint b0, uint row0, uint B, uint out_dim,
    device float* out_ptr
) {
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        simdgroup_store(acc[ni], smem_ptr + (sg_m * 8u) * 64u + (sg_n * 32u + ni * 8u), 64, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c_col = (lid & 15u) << 2;
    const uint r_base = lid >> 4;
    for (uint dr = 0u; dr < 32u; dr += 16u) {
        const uint r = r_base + dr;
        if (b0 + r < B) {
            const float4 v = *(threadgroup const float4*)(smem_ptr + r * 64u + c_col);
            *(device float4*)(out_ptr + uint64_t(b0 + r) * uint64_t(out_dim) + row0 + c_col) = v;
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma_bf16(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 32u;
    if (b0 >= B || row0 >= out_dim) return;

    threadgroup float smem[3456];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1152;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, c_ld = (lid & 3u) << 3;
    const uint64_t w_row_base = uint64_t(row0 + r_ld) * uint64_t(in_dim);
    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        q35_mma_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        const bf8 wv = *(device const bf8*)(w_bf16 + w_row_base + k0 + c_ld);
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 0u) = float4(wv.lo);
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 4u) = float4(wv.hi);
        q35_mma_compute_tile(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma_q8(
    device const float* x [[buffer(0)]],
    device const char* w_q8 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 32u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;

    threadgroup float smem[3456];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1152;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_ld = sub << 3;
    device const c8* w_row = (device const c8*)(w_q8 + uint64_t(row0 + r_ld) * uint64_t(in_dim));
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        q35_mma_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        const c8 cv = w_row[(g << 2) + sub];
        const float sc = float(s_row[g]);
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 0u) = float4(cv.lo) * sc;
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 4u) = float4(cv.hi) * sc;
        q35_mma_compute_tile(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma_q4(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 32u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;
    const uint chunks8 = in_dim >> 3;

    threadgroup float smem[3456];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1152;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_ld = sub << 3;
    device const uint* w_row = w_q4 + uint64_t(row0 + r_ld) * uint64_t(chunks8);
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        q35_mma_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        const uint pk = w_row[(g << 2) + sub];
        const float sc = float(s_row[g]);
        const float m8 = -8.0f * sc;
        const float4 v0 = fma(float4(float(pk & 0xFu), float((pk >> 4) & 0xFu), float((pk >> 8) & 0xFu), float((pk >> 12) & 0xFu)), sc, m8);
        const float4 v1 = fma(float4(float((pk >> 16) & 0xFu), float((pk >> 20) & 0xFu), float((pk >> 24) & 0xFu), float((pk >> 28) & 0xFu)), sc, m8);
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 0u) = v0;
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 4u) = v1;
        q35_mma_compute_tile(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma_q3(
    device const float* x [[buffer(0)]],
    device const uint* w_q3 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 32u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;

    threadgroup float smem[3456];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1152;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_ld = sub << 3;
    device const uint* w_row = w_q3 + uint64_t(row0 + r_ld) * uint64_t(n_groups) * 3u;
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        q35_mma_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        const uint g3 = g * 3u;
        const uint w0 = w_row[g3];
        const uint w1 = w_row[g3 + 1u];
        const uint w2 = w_row[g3 + 2u];
        const float sc = float(s_row[g]);
        const float m3 = -3.0f * sc;
        float4 qlo, qhi;
        if (sub == 0u) {
            qlo = float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u));
            qhi = float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u));
        } else if (sub == 1u) {
            qlo = float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(w1 & 7u), float((w1 >> 3) & 7u));
            qhi = float4(float((w1 >> 6) & 7u), float((w1 >> 9) & 7u), float((w1 >> 12) & 7u), float((w1 >> 15) & 7u));
        } else if (sub == 2u) {
            qlo = float4(float((w1 >> 18) & 7u), float((w1 >> 21) & 7u), float((w1 >> 24) & 7u), float((w1 >> 27) & 7u));
            qhi = float4(float(w2 & 7u), float((w2 >> 3) & 7u), float((w2 >> 6) & 7u), float((w2 >> 9) & 7u));
        } else {
            const uint e30 = ((w0 >> 30) & 3u) | (((w1 >> 30) & 1u) << 2);
            const uint e31 = ((w1 >> 31) & 1u) | (((w2 >> 30) & 3u) << 1);
            qlo = float4(float((w2 >> 12) & 7u), float((w2 >> 15) & 7u), float((w2 >> 18) & 7u), float((w2 >> 21) & 7u));
            qhi = float4(float((w2 >> 24) & 7u), float((w2 >> 27) & 7u), float(e30), float(e31));
        }
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 0u) = fma(qlo, sc, m3);
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 4u) = fma(qhi, sc, m3);
        q35_mma_compute_tile(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma_q2(
    device const float* x [[buffer(0)]],
    device const uint* w_q2 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 32u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;
    const uint chunks16 = in_dim >> 4;

    threadgroup float smem[3456];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1152;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_ld = sub << 3;
    device const uint* w_row = w_q2 + uint64_t(row0 + r_ld) * uint64_t(chunks16);
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        q35_mma_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        const uint pk = w_row[(g << 1) + (sub >> 1)] >> ((sub & 1u) << 4);
        const float hs = float(s_row[g]);
        const float s2 = hs + hs;
        const float m3 = -3.0f * hs;
        const float4 v0 = fma(float4(float(pk & 3u), float((pk >> 2) & 3u), float((pk >> 4) & 3u), float((pk >> 6) & 3u)), s2, m3);
        const float4 v1 = fma(float4(float((pk >> 8) & 3u), float((pk >> 10) & 3u), float((pk >> 12) & 3u), float((pk >> 14) & 3u)), s2, m3);
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 0u) = v0;
        *(threadgroup float4*)(Bs + r_ld * 36u + c_ld + 4u) = v1;
        q35_mma_compute_tile(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

// ============================================================================
// 3c. High-Batch Native AGX FP32 simdgroup_float8x8 MMA GEMM (B > 32)
//     (BM=64, BN=64, BK=16, 10.0 KiB SRAM <= 16 KiB, 1 DRAM weight read per 64 toks!)
//     Each 32-col weight group is read & dequantized ONCE into registers, then fed
//     as two 16-wide K halves -> 2x fewer DRAM weight reads & dequants at B=64..128!
// ============================================================================
inline void q35_mma64_load_x_tile(
    uint b0, uint lid, uint B, uint in_dim, uint k_off,
    device const float* x_ptr,
    threadgroup float* As_ptr
) {
    const uint ar = lid >> 2;
    const uint ac = (lid & 3u) << 2;
    if (b0 + ar < B) {
        *(threadgroup float4*)(As_ptr + ar * 20u + ac) = *(device const float4*)(x_ptr + uint64_t(b0 + ar) * uint64_t(in_dim) + k_off + ac);
    } else {
        *(threadgroup float4*)(As_ptr + ar * 20u + ac) = float4(0.0f);
    }
}

inline void q35_mma64_compute_half(
    threadgroup float* As_ptr,
    threadgroup float* Bs_ptr,
    uint sg_m, uint sg_n,
    thread simdgroup_float8x8 (&acc)[8]
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 16u; kk += 8u) {
        simdgroup_float8x8 ma0, ma1;
        simdgroup_load(ma0, As_ptr + (sg_m * 16u + 0u) * 20u + kk, 20, ulong2(0, 0), false);
        simdgroup_load(ma1, As_ptr + (sg_m * 16u + 8u) * 20u + kk, 20, ulong2(0, 0), false);
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ni++) {
            simdgroup_float8x8 mb;
            simdgroup_load(mb, Bs_ptr + (sg_n * 32u + ni * 8u) * 20u + kk, 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[ni], ma0, mb, acc[ni]);
            simdgroup_multiply_accumulate(acc[4u + ni], ma1, mb, acc[4u + ni]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void q35_mma64_store_out(
    threadgroup float* smem_ptr,
    thread simdgroup_float8x8 (&acc)[8],
    uint sg_m, uint sg_n, uint lid, uint b0, uint row0, uint B, uint out_dim,
    device float* out_ptr
) {
    const uint c_col = (lid & 15u) << 2;
    const uint r_base = lid >> 4;

    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        simdgroup_store(acc[ni], smem_ptr + (sg_m * 8u) * 64u + (sg_n * 32u + ni * 8u), 64, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dr = 0u; dr < 32u; dr += 16u) {
        const uint rs = r_base + dr;
        const uint r_out = (rs >> 3) * 16u + (rs & 7u);
        if (b0 + r_out < B) {
            const float4 v = *(threadgroup const float4*)(smem_ptr + rs * 64u + c_col);
            *(device float4*)(out_ptr + uint64_t(b0 + r_out) * uint64_t(out_dim) + row0 + c_col) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ni = 0u; ni < 4u; ni++)
        simdgroup_store(acc[4u + ni], smem_ptr + (sg_m * 8u) * 64u + (sg_n * 32u + ni * 8u), 64, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dr = 0u; dr < 32u; dr += 16u) {
        const uint rs = r_base + dr;
        const uint r_out = (rs >> 3) * 16u + 8u + (rs & 7u);
        if (b0 + r_out < B) {
            const float4 v = *(threadgroup const float4*)(smem_ptr + rs * 64u + c_col);
            *(device float4*)(out_ptr + uint64_t(b0 + r_out) * uint64_t(out_dim) + row0 + c_col) = v;
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma64_bf16(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint4& dims [[buffer(3)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 64u;
    if (b0 >= B || row0 >= out_dim) return;

    threadgroup float smem[2560];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1280;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; i++)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u;
    const uint c_half = (sub & 1u) << 3;
    const uint64_t w_row_base = uint64_t(row0 + r_ld) * uint64_t(in_dim);

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        const bf8 wv = *(device const bf8*)(w_bf16 + w_row_base + k0 + (sub << 3));
        const float4 v0 = float4(wv.lo);
        const float4 v1 = float4(wv.hi);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        if (sub < 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0 + 16u, x, As);
        if (sub >= 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma64_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma64_q8(
    device const float* x [[buffer(0)]],
    device const char* w_q8 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 64u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;

    threadgroup float smem[2560];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1280;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; i++)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_half = (sub & 1u) << 3;
    device const c8* w_row = (device const c8*)(w_q8 + uint64_t(row0 + r_ld) * uint64_t(in_dim));
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        const c8 cv = w_row[(g << 2) + sub];
        const float sc = float(s_row[g]);
        const float4 v0 = float4(cv.lo) * sc;
        const float4 v1 = float4(cv.hi) * sc;
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        if (sub < 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0 + 16u, x, As);
        if (sub >= 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma64_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma64_q4(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 64u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;
    const uint chunks8 = in_dim >> 3;

    threadgroup float smem[2560];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1280;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; i++)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_half = (sub & 1u) << 3;
    device const uint* w_row = w_q4 + uint64_t(row0 + r_ld) * uint64_t(chunks8);
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        const uint pk = w_row[(g << 2) + sub];
        const float sc = float(s_row[g]);
        const float m8 = -8.0f * sc;
        const float4 v0 = fma(float4(float(pk & 0xFu), float((pk >> 4) & 0xFu), float((pk >> 8) & 0xFu), float((pk >> 12) & 0xFu)), sc, m8);
        const float4 v1 = fma(float4(float((pk >> 16) & 0xFu), float((pk >> 20) & 0xFu), float((pk >> 24) & 0xFu), float((pk >> 28) & 0xFu)), sc, m8);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        if (sub < 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0 + 16u, x, As);
        if (sub >= 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma64_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma64_q3(
    device const float* x [[buffer(0)]],
    device const uint* w_q3 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 64u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;

    threadgroup float smem[2560];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1280;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; i++)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_half = (sub & 1u) << 3;
    device const uint* w_row = w_q3 + uint64_t(row0 + r_ld) * uint64_t(n_groups) * 3u;
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        const uint g3 = g * 3u;
        const uint w0 = w_row[g3];
        const uint w1 = w_row[g3 + 1u];
        const uint w2 = w_row[g3 + 2u];
        const float sc = float(s_row[g]);
        const float m3 = -3.0f * sc;
        float4 qlo, qhi;
        if (sub == 0u) {
            qlo = float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u));
            qhi = float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u));
        } else if (sub == 1u) {
            qlo = float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(w1 & 7u), float((w1 >> 3) & 7u));
            qhi = float4(float((w1 >> 6) & 7u), float((w1 >> 9) & 7u), float((w1 >> 12) & 7u), float((w1 >> 15) & 7u));
        } else if (sub == 2u) {
            qlo = float4(float((w1 >> 18) & 7u), float((w1 >> 21) & 7u), float((w1 >> 24) & 7u), float((w1 >> 27) & 7u));
            qhi = float4(float(w2 & 7u), float((w2 >> 3) & 7u), float((w2 >> 6) & 7u), float((w2 >> 9) & 7u));
        } else {
            const uint e30 = ((w0 >> 30) & 3u) | (((w1 >> 30) & 1u) << 2);
            const uint e31 = ((w1 >> 31) & 1u) | (((w2 >> 30) & 3u) << 1);
            qlo = float4(float((w2 >> 12) & 7u), float((w2 >> 15) & 7u), float((w2 >> 18) & 7u), float((w2 >> 21) & 7u));
            qhi = float4(float((w2 >> 24) & 7u), float((w2 >> 27) & 7u), float(e30), float(e31));
        }
        const float4 v0 = fma(qlo, sc, m3);
        const float4 v1 = fma(qhi, sc, m3);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        if (sub < 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0 + 16u, x, As);
        if (sub >= 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma64_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gemm_mma64_q2(
    device const float* x [[buffer(0)]],
    device const uint* w_q2 [[buffer(1)]],
    device const half* w_sc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint4& dims [[buffer(4)]], // { in_dim, out_dim, B, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint in_dim = dims.x, out_dim = dims.y, B = dims.z;
    const uint row0 = tg_pos.x * 64u;
    const uint b0 = tg_pos.y * 64u;
    if (b0 >= B || row0 >= out_dim) return;
    const uint n_groups = in_dim >> 5;
    const uint chunks16 = in_dim >> 4;

    threadgroup float smem[2560];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + 1280;

    const uint sg_id = lid >> 5, sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; i++)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_ld = lid >> 2, sub = lid & 3u, c_half = (sub & 1u) << 3;
    device const uint* w_row = w_q2 + uint64_t(row0 + r_ld) * uint64_t(chunks16);
    device const half* s_row = w_sc + uint64_t(row0 + r_ld) * uint64_t(n_groups);

    for (uint g = 0u; g < n_groups; g++) {
        const uint k0 = g << 5;
        const uint pk = w_row[(g << 1) + (sub >> 1)] >> ((sub & 1u) << 4);
        const float hs = float(s_row[g]);
        const float s2 = hs + hs;
        const float m3 = -3.0f * hs;
        const float4 v0 = fma(float4(float(pk & 3u), float((pk >> 2) & 3u), float((pk >> 4) & 3u), float((pk >> 6) & 3u)), s2, m3);
        const float4 v1 = fma(float4(float((pk >> 8) & 3u), float((pk >> 10) & 3u), float((pk >> 12) & 3u), float((pk >> 14) & 3u)), s2, m3);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0, x, As);
        if (sub < 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
        q35_mma64_load_x_tile(b0, lid, B, in_dim, k0 + 16u, x, As);
        if (sub >= 2u) {
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 0u) = v0;
            *(threadgroup float4*)(Bs + r_ld * 20u + c_half + 4u) = v1;
        }
        q35_mma64_compute_half(As, Bs, sg_m, sg_n, acc);
    }
    q35_mma64_store_out(smem, acc, sg_m, sg_n, lid, b0, row0, B, out_dim, out);
}

// ============================================================================
// 4. Qwen3.5 Gated DeltaNet: Causal Depthwise Conv1d (L=4) + SiLU
//    Handles `B` sequential tokens in a single dispatch (exact causal_conv1d_update)!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_conv1d_silu(
    device const float* qkv_in [[buffer(0)]],   // [B, conv_dim]
    device const float* conv_w [[buffer(1)]],   // [conv_dim, 4] (w[0]=oldest .. w[3]=newest)
    device float* conv_state [[buffer(2)]],     // [conv_dim, 3] (s[0]=t-3, s[1]=t-2, s[2]=t-1)
    device float* qkv_out [[buffer(3)]],        // [B, conv_dim]
    constant uint4& dims [[buffer(4)]],         // { conv_dim, B, 0, 0 }
    uint gid [[thread_position_in_grid]]
) {
    const uint C = dims.x;
    const uint B = dims.y;
    if (gid >= C) return;

    const float w0 = conv_w[gid * 4u + 0u];
    const float w1 = conv_w[gid * 4u + 1u];
    const float w2 = conv_w[gid * 4u + 2u];
    const float w3 = conv_w[gid * 4u + 3u];

    float s0 = conv_state[gid * 3u + 0u];
    float s1 = conv_state[gid * 3u + 1u];
    float s2 = conv_state[gid * 3u + 2u];

    for (uint b = 0u; b < B; b++) {
        const uint64_t idx = uint64_t(b) * C + gid;
        const float cur = qkv_in[idx];
        const float y = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * cur)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv_out[idx] = silu_f32(y);
    }

    conv_state[gid * 3u + 0u] = s0;
    conv_state[gid * 3u + 1u] = s1;
    conv_state[gid * 3u + 2u] = s2;
}

// ============================================================================
// 5. Qwen3.5 Gated DeltaNet: Fused Recurrent Step + Qwen3_5RMSNormGated
//    Exact `torch_recurrent_gated_delta_rule` (L2norm Q/K, /sqrt(KD),
//    g = -exp(A_log)*softplus(a+dt_bias), beta = sigmoid(b), S[hv, KD, VD])
//    followed by `norm_w * rsqrt(mean(o^2) + eps) * o * silu(z)`.
//    `grid = (num_v_heads, 1)`, `tg = (head_v_dim, 1)` (head_v_dim mult of 32, <= 256).
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_recur_step(
    device const float* qkv_silu [[buffer(0)]], // [B, 2*key_dim + value_dim]
    device const float* z_buf [[buffer(1)]],    // [B, value_dim]
    device const float* a_buf [[buffer(2)]],    // [B, num_v_heads]
    device const float* b_buf [[buffer(3)]],    // [B, num_v_heads]
    device const float* a_log [[buffer(4)]],    // [num_v_heads]
    device const float* dt_bias [[buffer(5)]],  // [num_v_heads]
    device const float* norm_w [[buffer(6)]],   // [head_v_dim] (standard w, NOT 1+w!)
    device float* state [[buffer(7)]],          // [num_v_heads, head_k_dim, head_v_dim]
    device float* out [[buffer(8)]],            // [B, value_dim]
    constant uint4& dims0 [[buffer(9)]],        // { num_k_heads, num_v_heads, head_k_dim, head_v_dim }
    constant uint4& dims1 [[buffer(10)]],       // { B, bits(eps), 0, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint n_kh = dims0.x;
    const uint n_vh = dims0.y;
    const uint KD = dims0.z;
    const uint VD = dims0.w;
    const uint B = dims1.x;
    const float eps = as_type<float>(dims1.y);
    const uint hv = tg_id;
    if (hv >= n_vh || lid >= VD) return;

    const uint v_per_k = n_vh / n_kh;
    const uint hk = hv / v_per_k; // exact repeat_interleave(n_vh / n_kh)
    const uint key_dim = n_kh * KD;
    const uint val_dim = n_vh * VD;
    const uint conv_dim = 2u * key_dim + val_dim;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_sgs = tg_size >> 5;

    const float neg_exp_a = -exp(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float nw = norm_w[lid];
    const float q_scale = rsqrt(float(KD));

    device float* S_hv = state + uint64_t(hv) * uint64_t(KD) * uint64_t(VD);

    threadgroup float s_q[256];
    threadgroup float s_k[256];
    threadgroup float s_red[8];

    for (uint b = 0u; b < B; b++) {
        device const float* qkv_b = qkv_silu + uint64_t(b) * conv_dim;
        device const float* q_src = qkv_b + hk * KD;
        device const float* k_src = qkv_b + key_dim + hk * KD;
        device const float* v_src = qkv_b + 2u * key_dim + hv * VD;

        // 1. Load & L2-normalize Q and K (exact `x * rsqrt(sum(x^2) + 1e-6)`), scale Q by 1/sqrt(KD)
        float sq_q = 0.0f;
        float sq_k = 0.0f;
        for (uint ki = lid; ki < KD; ki += VD) {
            const float qv = q_src[ki];
            const float kv = k_src[ki];
            s_q[ki] = qv;
            s_k[ki] = kv;
            sq_q = fma(qv, qv, sq_q);
            sq_k = fma(kv, kv, sq_k);
        }
        sq_q = simd_sum(sq_q);
        if (lane == 0u) s_red[sg_id] = sq_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_q = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot_q = simd_sum(tot_q);
        const float inv_q = rsqrt(tot_q + 1e-6f) * q_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        sq_k = simd_sum(sq_k);
        if (lane == 0u) s_red[sg_id] = sq_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_k = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot_k = simd_sum(tot_k);
        const float inv_k = rsqrt(tot_k + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = lid; ki < KD; ki += VD) {
            s_q[ki] *= inv_q;
            s_k[ki] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute scalar decay & beta for this (b, hv)
        const float g_val = neg_exp_a * softplus_f32(a_buf[uint64_t(b) * n_vh + hv] + dt_b);
        const float decay = exp(g_val);
        const float beta = sigmoid_f32(b_buf[uint64_t(b) * n_vh + hv]);

        // 3. Pass 1: decay S[:, vj] and compute kv_mem[vj] = sum_k S[k, vj] * k_hat[k]
        float kv_mem = 0.0f;
        for (uint ki = 0u; ki < KD; ki++) {
            const uint off = ki * VD + lid;
            const float sv = S_hv[off] * decay;
            S_hv[off] = sv;
            kv_mem = fma(sv, s_k[ki], kv_mem);
        }

        // 4. Pass 2: rank-1 delta update & output projection out[vj] = sum_k S[k, vj] * q_hat[k]
        const float delta = (v_src[lid] - kv_mem) * beta;
        float out_v = 0.0f;
        for (uint ki = 0u; ki < KD; ki++) {
            const uint off = ki * VD + lid;
            const float sv = fma(s_k[ki], delta, S_hv[off]);
            S_hv[off] = sv;
            out_v = fma(sv, s_q[ki], out_v);
        }

        // 5. Fused Qwen3_5RMSNormGated: (out_v * inv_rms * norm_w) * silu(z)
        float sq_o = simd_sum(out_v * out_v);
        if (lane == 0u) s_red[sg_id] = sq_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_o = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot_o = simd_sum(tot_o);
        const float inv_o = rsqrt(tot_o / float(VD) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float zv = z_buf[uint64_t(b) * val_dim + hv * VD + lid];
        out[uint64_t(b) * val_dim + hv * VD + lid] = (out_v * inv_o * nw) * silu_f32(zv);
    }
}

// ============================================================================
// 6. Qwen3.5 Full Gated Attention: De-Interleave [Q, Gate], Zero-Centered Q/K
//    RMSNorm (`1 + w`), Partial NeoX RoPE (`rotary_dim = HD * 0.25`), and FP16 KV Store.
//    `grid = (num_q_heads + num_kv_heads, B)`, `tg = (head_dim, 1)` (head_dim <= 256).
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_attn_qk_prep_kvstore(
    device const float* qg_in [[buffer(0)]],    // [B, num_q_heads * 2 * HD] (interleaved [Q_h, Gate_h])
    device const float* k_in [[buffer(1)]],     // [B, num_kv_heads * HD]
    device const float* v_in [[buffer(2)]],     // [B, num_kv_heads * HD]
    device const float* q_norm_w [[buffer(3)]], // [HD] (zero-centered 1+w)
    device const float* k_norm_w [[buffer(4)]], // [HD] (zero-centered 1+w)
    device float* q_out [[buffer(5)]],          // [B, num_q_heads * HD]
    device float* gate_out [[buffer(6)]],       // [B, num_q_heads * HD]
    device half* k_cache [[buffer(7)]],         // [max_seq, num_kv_heads, HD] (slice for this attn layer)
    device half* v_cache [[buffer(8)]],         // [max_seq, num_kv_heads, HD]
    constant uint4& dims0 [[buffer(9)]],        // { num_q_heads, num_kv_heads, HD, rotary_dim }
    constant uint4& dims1 [[buffer(10)]],       // { pos0, bits(eps), bits(rope_theta), rope_pos_offset }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint n_qh = dims0.x;
    const uint n_kvh = dims0.y;
    const uint HD = dims0.z;
    const uint rdim = dims0.w;
    const uint half_r = rdim >> 1;
    const uint b = tg_pos.y;
    const uint pos = dims1.x + b;
    const uint rope_pos = pos + dims1.w;
    const float eps = as_type<float>(dims1.y);
    const float theta = as_type<float>(dims1.z);

    if (lid >= HD) return;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_sgs = tg_size.x >> 5;

    threadgroup float s_vec[256];
    threadgroup float s_red[8];

    const uint head_idx = tg_pos.x;
    if (head_idx < n_qh) {
        const uint q_dim = n_qh * HD;
        const uint64_t qg_base = uint64_t(b) * (2u * q_dim) + uint64_t(head_idx) * (2u * HD);
        const float qv = qg_in[qg_base + lid];
        gate_out[uint64_t(b) * q_dim + head_idx * HD + lid] = qg_in[qg_base + HD + lid];

        float sq = simd_sum(qv * qv);
        if (lane == 0u) s_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        const float inv_rms = rsqrt(tot / float(HD) + eps);
        s_vec[lid] = qv * inv_rms * q_norm_w[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = s_vec[lid];
        if (lid < rdim) {
            const uint pair_i = (lid < half_r) ? lid : (lid - half_r);
            const float inv_freq = pow(theta, -float(2u * pair_i) / float(rdim));
            const float ang = float(rope_pos) * inv_freq;
            const float cs = cos(ang);
            const float sn = sin(ang);
            if (lid < half_r) {
                out_v = s_vec[lid] * cs - s_vec[lid + half_r] * sn;
            } else {
                out_v = s_vec[lid] * cs + s_vec[lid - half_r] * sn;
            }
        }
        q_out[uint64_t(b) * q_dim + head_idx * HD + lid] = out_v;
    } else if (head_idx < n_qh + n_kvh) {
        const uint kh = head_idx - n_qh;
        const uint kv_dim = n_kvh * HD;
        const uint64_t kv_in_idx = uint64_t(b) * kv_dim + kh * HD + lid;
        const float kv = k_in[kv_in_idx];
        const float vv = v_in[kv_in_idx];

        float sq = simd_sum(kv * kv);
        if (lane == 0u) s_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        const float inv_rms = rsqrt(tot / float(HD) + eps);
        s_vec[lid] = kv * inv_rms * k_norm_w[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_k = s_vec[lid];
        if (lid < rdim) {
            const uint pair_i = (lid < half_r) ? lid : (lid - half_r);
            const float inv_freq = pow(theta, -float(2u * pair_i) / float(rdim));
            const float ang = float(rope_pos) * inv_freq;
            const float cs = cos(ang);
            const float sn = sin(ang);
            if (lid < half_r) {
                out_k = s_vec[lid] * cs - s_vec[lid + half_r] * sn;
            } else {
                out_k = s_vec[lid] * cs + s_vec[lid - half_r] * sn;
            }
        }
        const uint64_t cache_idx = uint64_t(pos) * kv_dim + kh * HD + lid;
        k_cache[cache_idx] = half(out_k);
        v_cache[cache_idx] = half(vv);
    }
}

// ============================================================================
// 7. Qwen3.5 Full Gated Attention: Causal GQA Softmax + Sigmoid Output Gate
//    `grid = (num_q_heads, B)`, `tg = (256, 1)` (8 SIMD groups x 32 lanes).
//    Supports any `HD in {32, 64, 128, 256}` cleanly with zero spills!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_attn_gqa_gated(
    device const float* q_buf [[buffer(0)]],    // [B, num_q_heads * HD]
    device const float* gate_buf [[buffer(1)]], // [B, num_q_heads * HD]
    device const half* k_cache [[buffer(2)]],   // [max_seq, num_kv_heads, HD]
    device const half* v_cache [[buffer(3)]],   // [max_seq, num_kv_heads, HD]
    device float* out [[buffer(4)]],            // [B, num_q_heads * HD]
    constant uint4& dims [[buffer(5)]],         // { num_q_heads, num_kv_heads, HD, pos0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint n_qh = dims.x;
    const uint n_kvh = dims.y;
    const uint HD = dims.z;
    const uint b = tg_pos.y;
    const uint seq_len = dims.w + b + 1u; // attend causally over [0 .. pos0 + b]
    const uint h = tg_pos.x;
    if (h >= n_qh) return;

    const uint kh = h / (n_qh / n_kvh);
    const uint kv_dim = n_kvh * HD;
    const uint q_dim = n_qh * HD;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_reps = HD >> 5; // 1..8 (HD <= 256)
    const float scale = rsqrt(float(HD));

    device const float* q_h = q_buf + uint64_t(b) * q_dim + h * HD;
    float q_reg[8];
    float o_reg[8];
    for (uint r = 0u; r < n_reps; r++) {
        q_reg[r] = q_h[lane + r * 32u];
        o_reg[r] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = sg_id; t < seq_len; t += 8u) {
        const uint64_t base = uint64_t(t) * kv_dim + kh * HD;
        float dot_qk = 0.0f;
        for (uint r = 0u; r < n_reps; r++) {
            dot_qk = fma(q_reg[r], float(k_cache[base + lane + r * 32u]), dot_qk);
        }
        const float score = simd_sum(dot_qk) * scale;
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        for (uint r = 0u; r < n_reps; r++) {
            o_reg[r] = fma(p, float(v_cache[base + lane + r * 32u]), o_reg[r] * alpha);
        }
        m_i = m_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8][256];
    if (lane == 0u) {
        s_m[sg_id] = m_i;
        s_l[sg_id] = l_i;
    }
    for (uint r = 0u; r < n_reps; r++) {
        s_o[sg_id][lane + r * 32u] = o_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < HD) {
        float m_tot = -INFINITY;
        for (uint s = 0u; s < 8u; s++) m_tot = max(m_tot, s_m[s]);
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            if (s_l[s] > 0.0f) {
                const float w = exp(s_m[s] - m_tot);
                l_tot += s_l[s] * w;
                o_tot = fma(s_o[s][lid], w, o_tot);
            }
        }
        const uint64_t out_idx = uint64_t(b) * q_dim + h * HD + lid;
        const float attn_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
        out[out_idx] = attn_v * sigmoid_f32(gate_buf[out_idx]);
    }
}

// ============================================================================
// 8. Speculative Decoding Helpers: Zero-Overhead FP32 Copy + Zero-NVMe GDN
//    State Replay (Bit-Exact Recurrent State Reconstruction Without Weights)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // { count, 0, 0, 0 }
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dims.x) return;
    dst[gid] = src[gid];
}

struct Q35Pack32 {
    uint w[32];
};

struct Q35Anc128 {
    uint4 m[128];
};

inline uint get_u8_128(constant Q35Pack32& packed, uint idx) {
    return (packed.w[idx >> 2] >> ((idx & 3u) << 3)) & 0xFFu;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_conv1d_silu_path(
    device const float* qkv_in [[buffer(0)]],      // [max_b, conv_dim]
    device const float* conv_w [[buffer(1)]],      // [conv_dim, 4]
    device float* conv_state [[buffer(2)]],        // [conv_dim, 3]
    device float* qkv_out [[buffer(3)]],           // [L, conv_dim]
    constant uint4& dims [[buffer(4)]],            // { conv_dim, L, max_b, 0 }
    constant Q35Pack32& slot_packed [[buffer(5)]], // 128 u8 slot indices packed into 32 uints
    uint gid [[thread_position_in_grid]]
) {
    const uint C = dims.x;
    const uint L = dims.y;
    const uint max_b = dims.z;
    if (gid >= C) return;

    const float w0 = conv_w[gid * 4u + 0u];
    const float w1 = conv_w[gid * 4u + 1u];
    const float w2 = conv_w[gid * 4u + 2u];
    const float w3 = conv_w[gid * 4u + 3u];

    float s0 = conv_state[gid * 3u + 0u];
    float s1 = conv_state[gid * 3u + 1u];
    float s2 = conv_state[gid * 3u + 2u];

    for (uint k = 0u; k < L && k < 128u; k++) {
        const uint slot = get_u8_128(slot_packed, k);
        if (slot >= max_b) return;
        const float cur = qkv_in[uint64_t(slot) * C + gid];
        const float y = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * cur)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv_out[uint64_t(k) * C + gid] = silu_f32(y);
    }

    conv_state[gid * 3u + 0u] = s0;
    conv_state[gid * 3u + 1u] = s1;
    conv_state[gid * 3u + 2u] = s2;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_state_replay(
    device const float* qkv_silu [[buffer(0)]],    // [L, 2*key_dim + value_dim] (dense along path)
    device const float* a_buf [[buffer(1)]],       // [max_b, num_v_heads]
    device const float* b_buf [[buffer(2)]],       // [max_b, num_v_heads]
    device const float* a_log [[buffer(3)]],       // [num_v_heads]
    device const float* dt_bias [[buffer(4)]],     // [num_v_heads]
    device float* state [[buffer(5)]],             // [num_v_heads, head_k_dim, head_v_dim]
    constant uint4& dims0 [[buffer(6)]],           // { num_k_heads, num_v_heads, head_k_dim, head_v_dim }
    constant uint4& dims1 [[buffer(7)]],           // { L, max_b, 0, 0 }
    constant Q35Pack32& slot_packed [[buffer(8)]], // 128 u8 slot indices packed into 32 uints
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint n_kh = dims0.x;
    const uint n_vh = dims0.y;
    const uint KD = dims0.z;
    const uint VD = dims0.w;
    const uint L = dims1.x;
    const uint max_b = dims1.y;
    const uint hv = tg_id;
    if (hv >= n_vh || lid >= VD) return;

    const uint v_per_k = n_vh / n_kh;
    const uint hk = hv / v_per_k;
    const uint key_dim = n_kh * KD;
    const uint conv_dim = 2u * key_dim + n_vh * VD;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_sgs = tg_size >> 5;

    const float neg_exp_a = -exp(a_log[hv]);
    const float dt_b = dt_bias[hv];
    device float* S_hv = state + uint64_t(hv) * uint64_t(KD) * uint64_t(VD);

    threadgroup float s_k[256];
    threadgroup float s_red[8];

    for (uint k = 0u; k < L && k < 128u; k++) {
        const uint slot = get_u8_128(slot_packed, k);
        const uint safe_slot = (slot < max_b) ? slot : 0u;
        device const float* qkv_b = qkv_silu + uint64_t(k) * conv_dim;
        device const float* k_src = qkv_b + key_dim + hk * KD;
        device const float* v_src = qkv_b + 2u * key_dim + hv * VD;

        float sq_k = 0.0f;
        for (uint ki = lid; ki < KD; ki += VD) {
            const float kv = k_src[ki];
            s_k[ki] = kv;
            sq_k = fma(kv, kv, sq_k);
        }
        sq_k = simd_sum(sq_k);
        if (lane == 0u) s_red[sg_id] = sq_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_k = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot_k = simd_sum(tot_k);
        const float inv_k = rsqrt(tot_k + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = lid; ki < KD; ki += VD) {
            s_k[ki] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_val = neg_exp_a * softplus_f32(a_buf[uint64_t(safe_slot) * n_vh + hv] + dt_b);
        const float decay = exp(g_val);
        const float beta = sigmoid_f32(b_buf[uint64_t(safe_slot) * n_vh + hv]);

        float kv_mem = 0.0f;
        for (uint ki = 0u; ki < KD; ki++) {
            const uint off = ki * VD + lid;
            const float sv = S_hv[off] * decay;
            S_hv[off] = sv;
            kv_mem = fma(sv, s_k[ki], kv_mem);
        }

        const float delta = (v_src[lid] - kv_mem) * beta;
        for (uint ki = 0u; ki < KD; ki++) {
            const uint off = ki * VD + lid;
            S_hv[off] = fma(s_k[ki], delta, S_hv[off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 9. General Arbitrary-Topology Tree Speculative Verification Kernels (B <= 128)
//    Verifies ANY multi-level tree topology (EAGLE-2 / Sequoia priority tree)
//    across Hybrid GDN + Full Attention in a SINGLE NVMe weight sweep!
//    Heavy-light DFS ordering guarantees <= 6 GDN stack slots (18 MiB total for 27B).
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_conv1d_silu_tree(
    device const float* qkv_in [[buffer(0)]],        // [B, conv_dim]
    device const float* conv_w [[buffer(1)]],        // [conv_dim, 4]
    device const float* conv_state [[buffer(2)]],    // [conv_dim, 3] (read-only base state)
    device float* qkv_out [[buffer(3)]],             // [B, conv_dim]
    constant uint4& dims [[buffer(4)]],              // { conv_dim, B, 0, 0 }
    constant Q35Pack32& parent_packed [[buffer(5)]], // 128 u8 parent indices (0xFF for root 0)
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint C = dims.x;
    const uint B = dims.y;
    const uint c = tg_pos.x * 256u + lid;
    const uint b = tg_pos.y;
    if (c >= C || b >= B || b >= 128u) return;

    const float w0 = conv_w[c * 4u + 0u];
    const float w1 = conv_w[c * 4u + 1u];
    const float w2 = conv_w[c * 4u + 2u];
    const float w3 = conv_w[c * 4u + 3u];

    const float s0 = conv_state[c * 3u + 0u];
    const float s1 = conv_state[c * 3u + 1u];
    const float s2 = conv_state[c * 3u + 2u];

    const uint p1 = get_u8_128(parent_packed, b);
    const bool has1 = (p1 < B && p1 < 128u);
    const uint p2 = has1 ? get_u8_128(parent_packed, p1) : 255u;
    const bool has2 = has1 && (p2 < B && p2 < 128u);
    const uint p3 = has2 ? get_u8_128(parent_packed, p2) : 255u;
    const bool has3 = has2 && (p3 < B && p3 < 128u);

    const float x3 = qkv_in[uint64_t(b) * C + c];
    const float x2 = has1 ? qkv_in[uint64_t(p1) * C + c] : s2;
    const float x1 = has2 ? qkv_in[uint64_t(p2) * C + c] : (has1 ? s2 : s1);
    const float x0 = has3 ? qkv_in[uint64_t(p3) * C + c] : (has2 ? s2 : (has1 ? s1 : s0));

    const float y = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
    qkv_out[uint64_t(b) * C + c] = silu_f32(y);
}

inline void gdn_recur_step_one(
    uint b_qkv, uint b_ab, uint b_out,
    uint hk, uint hv, uint n_vh, uint key_dim, uint val_dim, uint conv_dim,
    uint KD, uint VD, uint lid, uint sg_id, uint lane, uint n_sgs,
    float neg_exp_a, float dt_b, float nw, float q_scale, float eps,
    device const float* qkv_silu,
    device const float* z_buf,
    device const float* a_buf,
    device const float* b_buf,
    device float* S_hv,
    device float* out,
    threadgroup float* s_q,
    threadgroup float* s_k,
    threadgroup float* s_red,
    bool emit_out
) {
    device const float* qkv_b = qkv_silu + uint64_t(b_qkv) * conv_dim;
    device const float* q_src = qkv_b + hk * KD;
    device const float* k_src = qkv_b + key_dim + hk * KD;
    device const float* v_src = qkv_b + 2u * key_dim + hv * VD;

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (uint ki = lid; ki < KD; ki += VD) {
        const float kv = k_src[ki];
        s_k[ki] = kv;
        sq_k = fma(kv, kv, sq_k);
        if (emit_out) {
            const float qv = q_src[ki];
            s_q[ki] = qv;
            sq_q = fma(qv, qv, sq_q);
        }
    }
    sq_k = simd_sum(sq_k);
    if (lane == 0u) s_red[sg_id] = sq_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_k = (lane < n_sgs) ? s_red[lane] : 0.0f;
    tot_k = simd_sum(tot_k);
    const float inv_k = rsqrt(tot_k + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_q = 0.0f;
    if (emit_out) {
        sq_q = simd_sum(sq_q);
        if (lane == 0u) s_red[sg_id] = sq_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_q = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot_q = simd_sum(tot_q);
        inv_q = rsqrt(tot_q + 1e-6f) * q_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ki = lid; ki < KD; ki += VD) {
        s_k[ki] *= inv_k;
        if (emit_out) s_q[ki] *= inv_q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_val = neg_exp_a * softplus_f32(a_buf[uint64_t(b_ab) * n_vh + hv] + dt_b);
    const float decay = exp(g_val);
    const float beta = sigmoid_f32(b_buf[uint64_t(b_ab) * n_vh + hv]);

    float kv_mem = 0.0f;
    for (uint ki = 0u; ki < KD; ki++) {
        const uint off = ki * VD + lid;
        const float sv = S_hv[off] * decay;
        S_hv[off] = sv;
        kv_mem = fma(sv, s_k[ki], kv_mem);
    }

    const float delta = (v_src[lid] - kv_mem) * beta;
    if (emit_out) {
        float out_v = 0.0f;
        for (uint ki = 0u; ki < KD; ki++) {
            const uint off = ki * VD + lid;
            const float sv = fma(s_k[ki], delta, S_hv[off]);
            S_hv[off] = sv;
            out_v = fma(sv, s_q[ki], out_v);
        }

        float sq_o = simd_sum(out_v * out_v);
        if (lane == 0u) s_red[sg_id] = sq_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_o = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot_o = simd_sum(tot_o);
        const float inv_o = rsqrt(tot_o / float(VD) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float zv = z_buf[uint64_t(b_out) * val_dim + hv * VD + lid];
        out[uint64_t(b_out) * val_dim + hv * VD + lid] = (out_v * inv_o * nw) * silu_f32(zv);
    } else {
        for (uint ki = 0u; ki < KD; ki++) {
            const uint off = ki * VD + lid;
            S_hv[off] = fma(s_k[ki], delta, S_hv[off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_recur_step_tree(
    device const float* qkv_silu [[buffer(0)]],
    device const float* z_buf [[buffer(1)]],
    device const float* a_buf [[buffer(2)]],
    device const float* b_buf [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* branch_root [[buffer(8)]],           // [max_slots, num_v_heads, KD, VD] shared scratch stack
    device float* out [[buffer(9)]],
    constant uint4& dims0 [[buffer(10)]],              // { num_k_heads, num_v_heads, KD, VD }
    constant uint4& dims1 [[buffer(11)]],              // { B, bits(eps), max_slots, 0 }
    constant Q35Pack32& gdn_ops_packed [[buffer(12)]], // 128 u8 DFS ops: low nibble=restore slot, high nibble=save slot (0xF=none)
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint n_kh = dims0.x;
    const uint n_vh = dims0.y;
    const uint KD = dims0.z;
    const uint VD = dims0.w;
    const uint B = dims1.x;
    const float eps = as_type<float>(dims1.y);
    const uint max_slots = dims1.z;
    const uint hv = tg_id;
    if (hv >= n_vh || lid >= VD) return;

    const uint v_per_k = n_vh / n_kh;
    const uint hk = hv / v_per_k;
    const uint key_dim = n_kh * KD;
    const uint val_dim = n_vh * VD;
    const uint conv_dim = 2u * key_dim + val_dim;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_sgs = tg_size >> 5;

    const float neg_exp_a = -exp(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float nw = norm_w[lid];
    const float q_scale = rsqrt(float(KD));

    const uint64_t hv_off = uint64_t(hv) * uint64_t(KD) * uint64_t(VD);
    const uint64_t slot_stride = uint64_t(n_vh) * uint64_t(KD) * uint64_t(VD);
    device float* S_hv = state + hv_off;

    threadgroup float s_q[256];
    threadgroup float s_k[256];
    threadgroup float s_red[8];

    for (uint b = 0u; b < B && b < 128u; b++) {
        const uint op = get_u8_128(gdn_ops_packed, b);
        const uint rst = op & 0x0Fu;
        if (rst < max_slots) {
            device const float* R_src = branch_root + uint64_t(rst) * slot_stride + hv_off;
            for (uint ki = 0u; ki < KD; ki++) {
                const uint off = ki * VD + lid;
                S_hv[off] = R_src[off];
            }
        }
        gdn_recur_step_one(
            b, b, b, hk, hv, n_vh, key_dim, val_dim, conv_dim, KD, VD, lid, sg_id, lane, n_sgs,
            neg_exp_a, dt_b, nw, q_scale, eps, qkv_silu, z_buf, a_buf, b_buf, S_hv, out, s_q, s_k, s_red, true
        );
        const uint sv = (op >> 4) & 0x0Fu;
        if (sv < max_slots) {
            device float* R_dst = branch_root + uint64_t(sv) * slot_stride + hv_off;
            for (uint ki = 0u; ki < KD; ki++) {
                const uint off = ki * VD + lid;
                R_dst[off] = S_hv[off];
            }
        }
    }
}

// ============================================================================
// 9b. Batched Multi-Node Wave GDN Kernels (GPU-Resident Drafter Wave Expansion)
//     Evaluates a minimal induced subtree `M <= 128` of `W` frontier nodes directly
//     from cached `verify_qkv/a/b` + read-only `gdn_states_bak` (`rst = 0xE`),
//     writing `gdn_out[wave_out_idx]` ONLY for the `W` new wave nodes!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_conv1d_silu_wave(
    device const float* verify_qkv [[buffer(0)]],    // [max_b, conv_dim]
    device const float* conv_w [[buffer(1)]],        // [conv_dim, 4]
    device const float* conv_bak [[buffer(2)]],      // [conv_dim, 3] (read-only base state)
    device float* qkv_out [[buffer(3)]],             // [M, conv_dim]
    constant uint4& dims [[buffer(4)]],              // { conv_dim, M, max_b, 0 }
    constant Q35Pack32& parent_packed [[buffer(5)]], // DFS parent index in [0..M-1] or 0xFF for root
    constant Q35Pack32& slot_packed [[buffer(6)]],   // orig_slot in [0..max_b-1] for each DFS node
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint C = dims.x;
    const uint M = dims.y;
    const uint max_b = dims.z;
    const uint c = tg_pos.x * 256u + lid;
    const uint b = tg_pos.y;
    if (c >= C || b >= M || b >= 128u) return;

    const float w0 = conv_w[c * 4u + 0u];
    const float w1 = conv_w[c * 4u + 1u];
    const float w2 = conv_w[c * 4u + 2u];
    const float w3 = conv_w[c * 4u + 3u];

    const float s0 = conv_bak[c * 3u + 0u];
    const float s1 = conv_bak[c * 3u + 1u];
    const float s2 = conv_bak[c * 3u + 2u];

    const uint sl0 = get_u8_128(slot_packed, b);
    if (sl0 >= max_b) return;
    const uint p1 = get_u8_128(parent_packed, b);
    const bool has1 = (p1 < M && p1 < 128u);
    const uint sl1 = has1 ? get_u8_128(slot_packed, p1) : 255u;
    const uint p2 = has1 ? get_u8_128(parent_packed, p1) : 255u;
    const bool has2 = has1 && (p2 < M && p2 < 128u);
    const uint sl2 = has2 ? get_u8_128(slot_packed, p2) : 255u;
    const uint p3 = has2 ? get_u8_128(parent_packed, p2) : 255u;
    const bool has3 = has2 && (p3 < M && p3 < 128u);
    const uint sl3 = has3 ? get_u8_128(slot_packed, p3) : 255u;

    const float x3 = verify_qkv[uint64_t(sl0) * C + c];
    const float x2 = (has1 && sl1 < max_b) ? verify_qkv[uint64_t(sl1) * C + c] : s2;
    const float x1 = (has2 && sl2 < max_b) ? verify_qkv[uint64_t(sl2) * C + c] : (has1 ? s2 : s1);
    const float x0 = (has3 && sl3 < max_b) ? verify_qkv[uint64_t(sl3) * C + c] : (has2 ? s2 : (has1 ? s1 : s0));

    const float y = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
    qkv_out[uint64_t(b) * C + c] = silu_f32(y);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_gdn_recur_wave(
    device const float* qkv_silu [[buffer(0)]],        // [M, conv_dim]
    device const float* z_buf [[buffer(1)]],           // [W, val_dim]
    device const float* verify_a [[buffer(2)]],        // [max_b, num_v_heads]
    device const float* verify_b [[buffer(3)]],        // [max_b, num_v_heads]
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device const float* state_bak [[buffer(7)]],       // [num_v_heads, KD, VD] (read-only base!)
    device float* state_work [[buffer(8)]],            // [num_v_heads, KD, VD] (scratch working state)
    device float* branch_root [[buffer(9)]],           // [max_slots, num_v_heads, KD, VD]
    device float* out [[buffer(10)]],                  // [W, val_dim]
    constant uint4& dims0 [[buffer(11)]],              // { num_k_heads, num_v_heads, KD, VD }
    constant uint4& dims1 [[buffer(12)]],              // { M, bits(eps), max_slots, max_b | (W << 16) }
    constant Q35Pack32& gdn_ops_packed [[buffer(13)]], // low nibble: 0..5=stack, 0xE=state_bak, 0xF=keep; high nibble: 0..5=save, 0xF=none
    constant Q35Pack32& slot_packed [[buffer(14)]],    // orig_slot in verify_a/b
    constant Q35Pack32& wave_out_packed [[buffer(15)]],// wave_idx in [0..W-1] or 0xFF for replay-only ancestor
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint n_kh = dims0.x;
    const uint n_vh = dims0.y;
    const uint KD = dims0.z;
    const uint VD = dims0.w;
    const uint M = dims1.x;
    const float eps = as_type<float>(dims1.y);
    const uint max_slots = dims1.z;
    const uint max_b = dims1.w & 0xFFFFu;
    const uint W = (dims1.w >> 16) & 0xFFFFu;
    const uint hv = tg_id;
    if (hv >= n_vh || lid >= VD) return;

    const uint v_per_k = n_vh / n_kh;
    const uint hk = hv / v_per_k;
    const uint key_dim = n_kh * KD;
    const uint val_dim = n_vh * VD;
    const uint conv_dim = 2u * key_dim + val_dim;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_sgs = tg_size >> 5;

    const float neg_exp_a = -exp(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float nw = norm_w[lid];
    const float q_scale = rsqrt(float(KD));

    const uint64_t hv_off = uint64_t(hv) * uint64_t(KD) * uint64_t(VD);
    const uint64_t slot_stride = uint64_t(n_vh) * uint64_t(KD) * uint64_t(VD);
    device const float* S_bak = state_bak + hv_off;
    device float* S_hv = state_work + hv_off;

    threadgroup float s_q[256];
    threadgroup float s_k[256];
    threadgroup float s_red[8];

    for (uint i = 0u; i < M && i < 128u; i++) {
        const uint op = get_u8_128(gdn_ops_packed, i);
        const uint rst = op & 0x0Fu;
        if (rst == 0x0Eu) {
            for (uint ki = 0u; ki < KD; ki++) {
                const uint off = ki * VD + lid;
                S_hv[off] = S_bak[off];
            }
        } else if (rst < max_slots) {
            device const float* R_src = branch_root + uint64_t(rst) * slot_stride + hv_off;
            for (uint ki = 0u; ki < KD; ki++) {
                const uint off = ki * VD + lid;
                S_hv[off] = R_src[off];
            }
        }
        const uint orig_sl = get_u8_128(slot_packed, i);
        const uint safe_sl = (orig_sl < max_b) ? orig_sl : 0u;
        const uint w_idx = get_u8_128(wave_out_packed, i);
        const bool emit = (w_idx < W);
        gdn_recur_step_one(
            i, safe_sl, emit ? w_idx : 0u, hk, hv, n_vh, key_dim, val_dim, conv_dim, KD, VD, lid, sg_id, lane, n_sgs,
            neg_exp_a, dt_b, nw, q_scale, eps, qkv_silu, z_buf, verify_a, verify_b, S_hv, out, s_q, s_k, s_red, emit
        );
        const uint sv = (op >> 4) & 0x0Fu;
        if (sv < max_slots) {
            device float* R_dst = branch_root + uint64_t(sv) * slot_stride + hv_off;
            for (uint ki = 0u; ki < KD; ki++) {
                const uint off = ki * VD + lid;
                R_dst[off] = S_hv[off];
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_attn_qk_prep_kvstore_tree(
    device const float* qg_in [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device const float* q_norm_w [[buffer(3)]],
    device const float* k_norm_w [[buffer(4)]],
    device float* q_out [[buffer(5)]],
    device float* gate_out [[buffer(6)]],
    device half* k_cache [[buffer(7)]],
    device half* v_cache [[buffer(8)]],
    constant uint4& dims0 [[buffer(9)]],            // { num_q_heads, num_kv_heads, HD, rotary_dim }
    constant uint4& dims1 [[buffer(10)]],           // { pos0, bits(eps), bits(rope_theta), B | (slot_base << 8) }
    constant Q35Pack32& depth_packed [[buffer(11)]],// 128 u8 tree depths
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint n_qh = dims0.x;
    const uint n_kvh = dims0.y;
    const uint HD = dims0.z;
    const uint rdim = dims0.w;
    const uint half_r = rdim >> 1;
    const uint b = tg_pos.y;
    const uint pos0 = dims1.x;
    const float eps = as_type<float>(dims1.y);
    const float theta = as_type<float>(dims1.z);
    const uint B = dims1.w & 0xFFu;
    const uint slot_base = (dims1.w >> 8) & 0xFFu;
    if (b >= B || b >= 128u || lid >= HD) return;

    const uint rope_pos = pos0 + get_u8_128(depth_packed, b);
    const uint cache_slot = pos0 + slot_base + b;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_sgs = tg_size.x >> 5;

    threadgroup float s_vec[256];
    threadgroup float s_red[8];

    const uint head_idx = tg_pos.x;
    if (head_idx < n_qh) {
        const uint q_dim = n_qh * HD;
        const uint64_t qg_base = uint64_t(b) * (2u * q_dim) + uint64_t(head_idx) * (2u * HD);
        const float qv = qg_in[qg_base + lid];
        gate_out[uint64_t(b) * q_dim + head_idx * HD + lid] = qg_in[qg_base + HD + lid];

        float sq = simd_sum(qv * qv);
        if (lane == 0u) s_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        const float inv_rms = rsqrt(tot / float(HD) + eps);
        s_vec[lid] = qv * inv_rms * q_norm_w[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = s_vec[lid];
        if (lid < rdim) {
            const uint pair_i = (lid < half_r) ? lid : (lid - half_r);
            const float inv_freq = pow(theta, -float(2u * pair_i) / float(rdim));
            const float ang = float(rope_pos) * inv_freq;
            const float cs = cos(ang);
            const float sn = sin(ang);
            if (lid < half_r) {
                out_v = s_vec[lid] * cs - s_vec[lid + half_r] * sn;
            } else {
                out_v = s_vec[lid] * cs + s_vec[lid - half_r] * sn;
            }
        }
        q_out[uint64_t(b) * q_dim + head_idx * HD + lid] = out_v;
    } else if (head_idx < n_qh + n_kvh) {
        const uint kh = head_idx - n_qh;
        const uint kv_dim = n_kvh * HD;
        const uint64_t kv_in_idx = uint64_t(b) * kv_dim + kh * HD + lid;
        const float kv = k_in[kv_in_idx];
        const float vv = v_in[kv_in_idx];

        float sq = simd_sum(kv * kv);
        if (lane == 0u) s_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < n_sgs) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        const float inv_rms = rsqrt(tot / float(HD) + eps);
        s_vec[lid] = kv * inv_rms * k_norm_w[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_k = s_vec[lid];
        if (lid < rdim) {
            const uint pair_i = (lid < half_r) ? lid : (lid - half_r);
            const float inv_freq = pow(theta, -float(2u * pair_i) / float(rdim));
            const float ang = float(rope_pos) * inv_freq;
            const float cs = cos(ang);
            const float sn = sin(ang);
            if (lid < half_r) {
                out_k = s_vec[lid] * cs - s_vec[lid + half_r] * sn;
            } else {
                out_k = s_vec[lid] * cs + s_vec[lid - half_r] * sn;
            }
        }
        const uint64_t cache_idx = uint64_t(cache_slot) * kv_dim + kh * HD + lid;
        k_cache[cache_idx] = half(out_k);
        v_cache[cache_idx] = half(vv);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_attn_gqa_gated_tree(
    device const float* q_buf [[buffer(0)]],
    device const float* gate_buf [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],            // { num_q_heads, num_kv_heads, HD, pos0 }
    constant uint4& tree_d [[buffer(6)]],          // { B, max_j_override (0 => b), 0, 0 }
    constant Q35Anc128& anc_masks [[buffer(7)]],   // [128] uint4 128-bit ancestor bitmasks
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint n_qh = dims.x;
    const uint n_kvh = dims.y;
    const uint HD = dims.z;
    const uint pos0 = dims.w;
    const uint B = tree_d.x;
    const uint b = tg_pos.y;
    const uint h = tg_pos.x;
    if (h >= n_qh || b >= B || b >= 128u) return;

    const uint kh = h / (n_qh / n_kvh);
    const uint kv_dim = n_kvh * HD;
    const uint q_dim = n_qh * HD;
    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_reps = HD >> 5;
    const float scale = rsqrt(float(HD));

    device const float* q_h = q_buf + uint64_t(b) * q_dim + h * HD;
    float q_reg[8];
    float o_reg[8];
    for (uint r = 0u; r < n_reps; r++) {
        q_reg[r] = q_h[lane + r * 32u];
        o_reg[r] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    // 1. All past prefix KV slots [0 .. pos0 - 1]
    for (uint t = sg_id; t < pos0; t += 8u) {
        const uint64_t base = uint64_t(t) * kv_dim + kh * HD;
        float dot_qk = 0.0f;
        for (uint r = 0u; r < n_reps; r++) {
            dot_qk = fma(q_reg[r], float(k_cache[base + lane + r * 32u]), dot_qk);
        }
        const float score = simd_sum(dot_qk) * scale;
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        for (uint r = 0u; r < n_reps; r++) {
            o_reg[r] = fma(p, float(v_cache[base + lane + r * 32u]), o_reg[r] * alpha);
        }
        m_i = m_new;
    }

    // 2. Tree ancestor KV slots [pos0 .. pos0 + max_j] filtered by 128-bit `anc_masks.m[b]`
    const uint max_j = (tree_d.y > 0u) ? min(tree_d.y, 127u) : b;
    const uint4 mask = anc_masks.m[b];
    for (uint j = sg_id; j <= max_j; j += 8u) {
        const uint w_idx = j >> 5;
        const uint mword = (w_idx == 0u) ? mask.x : ((w_idx == 1u) ? mask.y : ((w_idx == 2u) ? mask.z : mask.w));
        if (((mword >> (j & 31u)) & 1u) == 0u) continue;
        const uint t = pos0 + j;
        const uint64_t base = uint64_t(t) * kv_dim + kh * HD;
        float dot_qk = 0.0f;
        for (uint r = 0u; r < n_reps; r++) {
            dot_qk = fma(q_reg[r], float(k_cache[base + lane + r * 32u]), dot_qk);
        }
        const float score = simd_sum(dot_qk) * scale;
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        for (uint r = 0u; r < n_reps; r++) {
            o_reg[r] = fma(p, float(v_cache[base + lane + r * 32u]), o_reg[r] * alpha);
        }
        m_i = m_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8][256];
    if (lane == 0u) {
        s_m[sg_id] = m_i;
        s_l[sg_id] = l_i;
    }
    for (uint r = 0u; r < n_reps; r++) {
        s_o[sg_id][lane + r * 32u] = o_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < HD) {
        float m_tot = -INFINITY;
        for (uint s = 0u; s < 8u; s++) m_tot = max(m_tot, s_m[s]);
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            if (s_l[s] > 0.0f) {
                const float w = exp(s_m[s] - m_tot);
                l_tot += s_l[s] * w;
                o_tot = fma(s_o[s][lid], w, o_tot);
            }
        }
        const uint64_t out_idx = uint64_t(b) * q_dim + h * HD + lid;
        const float attn_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
        out[out_idx] = attn_v * sigmoid_f32(gate_buf[out_idx]);
    }
}

// ============================================================================
// 10. On-GPU Vocab-Chunked Top-32 + Child-Logit + Full-Vocab Softmax Extractor
//     Processes `[B, v_len]` chunk (`v0 .. v0 + v_len`) and merges exact top-32,
//     exact child_logits[8], exact global max_logit, and exact sum_exp(t=1, t=temp)
//     into `Q35LogitSummary[B]` (`304 B/node`), capping logits RAM at <=30.3 MiB
//     for ANY batch B <= 128 AND enabling zero-extra-RAM streamed lm_head!
// ============================================================================
struct Q35LogitSummary {
    uint top_ids[32];
    float top_logits[32];
    float child_logits[8];
    float max_logit;
    float sum_exp_t1;
    float sum_exp_temp;
    uint _pad;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_logits_topk_chunk(
    device const float* logits_chunk [[buffer(0)]], // [B, v_len]
    device const uint* child_toks [[buffer(1)]],    // [B, 8] (0xFFFFFFFF = unused)
    device Q35LogitSummary* out [[buffer(2)]],      // [B]
    constant uint4& dims0 [[buffer(3)]],            // { v0, v_len, B, is_first_chunk }
    constant uint4& dims1 [[buffer(4)]],            // { bits(inv_temp), has_children, 0, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    const uint v0 = dims0.x;
    const uint v_len = dims0.y;
    const uint B = dims0.z;
    const bool is_first = (dims0.w != 0u);
    const float inv_temp = as_type<float>(dims1.x);
    const bool has_children = (dims1.y != 0u);
    const uint b = tg_id;
    if (b >= B) return;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;
    device const float* row = logits_chunk + uint64_t(b) * uint64_t(v_len);

    // 1. Direct O(1) lookup for up to 8 queried child tokens
    if (lid < 8u) {
        if (is_first) out[b].child_logits[lid] = -INFINITY;
        if (has_children) {
            const uint ctok = child_toks[uint64_t(b) * 8u + lid];
            if (ctok >= v0 && ctok < v0 + v_len) {
                out[b].child_logits[lid] = row[ctok - v0];
            }
        }
    }

    // 2. Pass 1: find exact chunk_max and each thread's local top-4
    float tv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    uint ti[4] = { 0u, 0u, 0u, 0u };
    for (uint v = lid; v < v_len; v += 256u) {
        const float val = row[v];
        if (val > tv[3]) {
            if (val > tv[0]) {
                tv[3] = tv[2]; ti[3] = ti[2];
                tv[2] = tv[1]; ti[2] = ti[1];
                tv[1] = tv[0]; ti[1] = ti[0];
                tv[0] = val;   ti[0] = v0 + v;
            } else if (val > tv[1]) {
                tv[3] = tv[2]; ti[3] = ti[2];
                tv[2] = tv[1]; ti[2] = ti[1];
                tv[1] = val;   ti[1] = v0 + v;
            } else if (val > tv[2]) {
                tv[3] = tv[2]; ti[3] = ti[2];
                tv[2] = val;   ti[2] = v0 + v;
            } else {
                tv[3] = val;   ti[3] = v0 + v;
            }
        }
    }

    threadgroup float s_red[8];
    threadgroup uint s_lid[8];
    threadgroup float c_val[32];
    threadgroup uint c_id[32];

    float lmax = simd_max(tv[0]);
    if (lane == 0u) s_red[sg_id] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cmax = (lane < 8u) ? s_red[lane] : -INFINITY;
    cmax = simd_max(cmax);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Pass 2: exact chunk sum_exp for t=1 and active temperature
    float s_t1 = 0.0f;
    float s_tp = 0.0f;
    if (isfinite(cmax)) {
        for (uint v = lid; v < v_len; v += 256u) {
            const float diff = row[v] - cmax;
            if (diff > -40.0f) s_t1 += exp(diff);
            const float dtp = diff * inv_temp;
            if (dtp > -40.0f) s_tp += exp(dtp);
        }
    }
    s_t1 = simd_sum(s_t1);
    if (lane == 0u) s_red[sg_id] = s_t1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_t1 = (lane < 8u) ? s_red[lane] : 0.0f;
    tot_t1 = simd_sum(tot_t1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s_tp = simd_sum(s_tp);
    if (lane == 0u) s_red[sg_id] = s_tp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_tp = (lane < 8u) ? s_red[lane] : 0.0f;
    tot_tp = simd_sum(tot_tp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Extract chunk top-32 across all 256 threads (1024 candidates -> exact top-32, lowest-id tie-break!)
    threadgroup uint s_tid[8];
    uint cur = 0u;
    for (uint k = 0u; k < 32u; k++) {
        const float cand = (cur < 4u) ? tv[cur] : -INFINITY;
        const uint cid = (cur < 4u) ? ti[cur] : 0xFFFFFFFFu;
        const float sg_mx = simd_max(cand);
        const bool is_sg_tie = (cur < 4u && isfinite(cand) && cand == sg_mx);
        const uint sg_min_id = simd_min(is_sg_tie ? cid : 0xFFFFFFFFu);
        const uint win_in_sg = simd_min((is_sg_tie && cid == sg_min_id) ? lid : 256u);
        if (lane == 0u) {
            s_red[sg_id] = sg_mx;
            s_tid[sg_id] = sg_min_id;
            s_lid[sg_id] = win_in_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_v = (lane < 8u) ? s_red[lane] : -INFINITY;
        const float g_mx = simd_max(g_v);
        const bool is_g_tie = (lane < 8u && isfinite(g_v) && g_v == g_mx);
        const uint g_min_id = simd_min(is_g_tie ? s_tid[lane] : 0xFFFFFFFFu);
        const uint g_win = simd_min((is_g_tie && s_tid[lane] == g_min_id) ? s_lid[lane] : 256u);
        if (lid == g_win && cur < 4u) {
            c_val[k] = tv[cur];
            c_id[k] = ti[cur];
            cur += 1u;
        } else if (g_win >= 256u && lid == 0u) {
            c_val[k] = -INFINITY;
            c_id[k] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Write or merge with existing summary from prior vocab chunks
    if (lid == 0u) {
        if (is_first) {
            for (uint k = 0u; k < 32u; k++) {
                out[b].top_logits[k] = c_val[k];
                out[b].top_ids[k] = c_id[k];
            }
            out[b].max_logit = cmax;
            out[b].sum_exp_t1 = tot_t1;
            out[b].sum_exp_temp = tot_tp;
            out[b]._pad = 0u;
        } else {
            const float prev_m = out[b].max_logit;
            const float new_m = max(prev_m, cmax);
            const float sc_prev_t1 = isfinite(prev_m) ? exp(prev_m - new_m) : 0.0f;
            const float sc_cur_t1 = isfinite(cmax) ? exp(cmax - new_m) : 0.0f;
            const float sc_prev_tp = isfinite(prev_m) ? exp((prev_m - new_m) * inv_temp) : 0.0f;
            const float sc_cur_tp = isfinite(cmax) ? exp((cmax - new_m) * inv_temp) : 0.0f;
            out[b].max_logit = new_m;
            out[b].sum_exp_t1 = out[b].sum_exp_t1 * sc_prev_t1 + tot_t1 * sc_cur_t1;
            out[b].sum_exp_temp = out[b].sum_exp_temp * sc_prev_tp + tot_tp * sc_cur_tp;

            float m_v[32];
            uint m_i[32];
            uint pa = 0u;
            uint pb = 0u;
            for (uint k = 0u; k < 32u; k++) {
                const float va = out[b].top_logits[pa];
                const float vb = c_val[pb];
                if (va >= vb) {
                    m_v[k] = va;
                    m_i[k] = out[b].top_ids[pa];
                    pa += 1u;
                } else {
                    m_v[k] = vb;
                    m_i[k] = c_id[pb];
                    pb += 1u;
                }
            }
            for (uint k = 0u; k < 32u; k++) {
                out[b].top_logits[k] = m_v[k];
                out[b].top_ids[k] = m_i[k];
            }
        }
    }
}

// ============================================================================
// 11. Batched MTP Pre-FC Fusion: cat([RMSNorm(e, w_e), RMSNorm(h, w_h)]) -> [B, 2*D]
//     + optional fused Block-64 FWHT (valid since Block-64 FWHT is block-diagonal
//     and D is a multiple of 64).
//     `grid = (2, B)` (tg_pos.x == 0 => embed [0..D), 1 => hidden [D..2*D))
//     `tg = (256, 1)`
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void k_q35_mtp_fuse_norm_cat(
    device const float* e_in [[buffer(0)]],
    device const float* h_in [[buffer(1)]],
    device const float* w_e [[buffer(2)]],
    device const float* w_h [[buffer(3)]],
    device float* out_cat [[buffer(4)]],
    constant uint4& dims [[buffer(5)]], // { D, bits(eps), do_fwht, 0 }
    uint lid [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint d = dims.x;
    const float eps = as_type<float>(dims.y);
    const bool do_fwht = (dims.z != 0u);
    const uint half_id = tg_pos.x;
    const uint b = tg_pos.y;

    device const float* xp = (half_id == 0u ? e_in : h_in) + uint64_t(b) * d;
    device const float* wp = (half_id == 0u) ? w_e : w_h;
    device float* op = out_cat + uint64_t(b) * (2u * d) + uint64_t(half_id) * d;

    const uint sg_id = lid >> 5;
    const uint lane = lid & 31u;

    float sq = 0.0f;
    for (uint i = lid; i < d; i += 256u) {
        const float v = xp[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_red[8];
    if (lane == 0u) s_red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (lane < 8u) ? s_red[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    const float inv_rms = rsqrt(total_sq / float(d) + eps);

    if (!do_fwht) {
        for (uint i = lid; i < d; i += 256u) {
            op[i] = xp[i] * inv_rms * wp[i];
        }
    } else {
        const uint n_blks = d >> 6;
        for (uint blk = sg_id; blk < n_blks; blk += 8u) {
            const uint base = blk * 64u;
            const uint i0 = base + lane;
            const uint i1 = base + lane + 32u;
            float a = xp[i0] * inv_rms * wp[i0];
            float bval = xp[i1] * inv_rms * wp[i1];
            #pragma unroll
            for (uint st = 0u; st < 5u; st++) {
                const uint h = 1u << st;
                const bool upper = (lane & h) != 0u;
                const float pa = simd_shuffle_xor(a, ushort(h));
                const float pb = simd_shuffle_xor(bval, ushort(h));
                a = upper ? (pa - a) : (a + pa);
                bval = upper ? (pb - bval) : (bval + pb);
            }
            op[i0] = (a + bval) * 0.125f;
            op[i1] = (a - bval) * 0.125f;
        }
    }
}

