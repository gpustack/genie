// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` Absorbed MLA kernels
// (`genie-tensor.metallib` via `nn_mla_tensor.tensor`).
//
// Isolated from `genie.metallib` so Apple7-Apple9 devices never load or JIT
// Metal 4 tensor operations.
//
// Kernels:
// 1. `mla_attend_tensor_{,tree_,splitk_part_,splitk_part_tree_}f16`:
//    `BM = 16` heads x `BN = 64` keys Flash-MLA and Split-K decode/Tree-8
//    verify on `execution_simdgroups<4>` (`128` threads, `16 x 32` per warp =
//    full Neural Accelerator width), `TN = 128` `P @ V` (`4` cooperative FP32
//    accumulators, `64` floats/lane, zero stack spills), direct device DMA on
//    contiguous causal/SWA tiles and `BK = 128 + 64` SRAM staging on gathered
//    sparse/ring-wrap/tree tiles, with deferred-sink FP32 online softmax.
// 2. `mla_prep_q_{q8,q4,bf16}_tensor`:
//    per-head `BM = 32 x BN = 64 x BK = 64` `matmul2d` `embed_q` absorption +
//    trailing interleaved RoPE (`12 KiB` TG SRAM).
// 3. `mla_vup_gate_{q8,q4,bf16}_tensor`:
//    per-head `BM = 32 x BN = 64 x BK = 64` `matmul2d` `unembed_out`
//    decompression + fused `* sigmoid(linear_gate)` -> FP32 (`12 KiB` TG SRAM).

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define MLA_TENSOR_INLINE inline __attribute__((always_inline))

constant int MLA_T_KV_LORA = 512;
constant int MLA_T_KV_ROW = 576;
constant uint MLA_T_SPLIT_STRIDE = 514u;

struct MlaTreeParams {
    uint num_nodes;
    uint pad0;
    uint pad1;
    uint pad2;
    uchar depth[8];
    uchar ancestors[64];
};

struct MlaPrepQParams {
    uint tokens;
    uint num_heads;
    uint kv_lora;
    uint qk_nope;
    uint qk_rope;
    uint p0;
    uint q_nope_head_stride;
    uint q_nope_token_stride;
    uint q_pe_head_stride;
    uint q_pe_token_stride;
    uint pos_row_offset;
    uint skip_rope;
    float theta;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaAttendParams {
    uint tokens;
    uint num_heads;
    uint kv_lora;
    uint qk_rope;
    uint p0;
    uint mode;
    uint window_size;
    uint ring_capacity;
    uint max_keys;
    uint cache_slots;
    uint num_splits;
    float scale;
};

struct MlaVupGateParams {
    uint tokens;
    uint num_heads;
    uint kv_lora;
    uint v_head_dim;
    uint gate_token_stride;
    uint out_token_stride;
    uint pad0;
    uint pad1;
};

MLA_TENSOR_INLINE float mla_t_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

MLA_TENSOR_INLINE float mla_t_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

MLA_TENSOR_INLINE void mla_t_rope_pair(
    float x0,
    float x1,
    int pos,
    uint pair_idx,
    uint rotary_dim,
    float theta,
    thread float& o0,
    thread float& o1
) {
    const float inv_freq = 1.0f / pow(theta, float(2u * pair_idx) / float(rotary_dim));
    const float angle = float(pos) * inv_freq;
    const float s = precise::sin(angle);
    const float c = precise::cos(angle);
    o0 = x0 * c - x1 * s;
    o1 = x0 * s + x1 * c;
}

MLA_TENSOR_INLINE void mla_t_dequant_q8_8(
    uint2 packed8,
    float scale,
    float bias,
    thread float4& w0,
    thread float4& w1
) {
    const uchar4 q0 = as_type<uchar4>(packed8.x);
    const uchar4 q1 = as_type<uchar4>(packed8.y);
    w0 = fma(float4(q0), float4(scale), float4(bias));
    w1 = fma(float4(q1), float4(scale), float4(bias));
}

MLA_TENSOR_INLINE void mla_t_dequant_q4_8(
    uint word,
    float scale,
    float bias,
    thread float4& w0,
    thread float4& w1
) {
    const float4 q0 = float4(
        float((word >> 0u) & 0xFu),
        float((word >> 4u) & 0xFu),
        float((word >> 8u) & 0xFu),
        float((word >> 12u) & 0xFu)
    );
    const float4 q1 = float4(
        float((word >> 16u) & 0xFu),
        float((word >> 20u) & 0xFu),
        float((word >> 24u) & 0xFu),
        float((word >> 28u) & 0xFu)
    );
    w0 = fma(q0, float4(scale), float4(bias));
    w1 = fma(q1, float4(scale), float4(bias));
}

MLA_TENSOR_INLINE void mla_t_dequant_bf16_8(
    uint4 raw8,
    thread float4& w0,
    thread float4& w1
) {
    const ushort4 b0 = as_type<ushort4>(raw8.xy);
    const ushort4 b1 = as_type<ushort4>(raw8.zw);
    w0 = float4(
        mla_t_bf16_to_f32(b0.x),
        mla_t_bf16_to_f32(b0.y),
        mla_t_bf16_to_f32(b0.z),
        mla_t_bf16_to_f32(b0.w)
    );
    w1 = float4(
        mla_t_bf16_to_f32(b1.x),
        mla_t_bf16_to_f32(b1.y),
        mla_t_bf16_to_f32(b1.z),
        mla_t_bf16_to_f32(b1.w)
    );
}

// ============================================================================
// 1. Metal 4 `matmul2d` Flash-MLA & Split-K Decode/Tree-8 Verify (`128` threads)
// ============================================================================

template <bool TREE, bool SPLITK>
MLA_TENSOR_INLINE void mla_attend_tensor_impl(
    device const half* qa,
    device const half* kv_cache,
    device const float* sinks,
    device half* ctx_out,
    device float* ws_out,
    constant MlaAttendParams& a,
    device const int* keys,
    device const int* nkeys,
    constant MlaTreeParams& tr,
    uint3 tgp,
    uint tid,
    threadgroup half* sBuf,
    threadgroup half* sP,
    threadgroup float* sm,
    threadgroup float* sl,
    threadgroup float* sc,
    threadgroup int* sslot
) {
    threadgroup float* sF = reinterpret_cast<threadgroup float*>(sBuf);

    const uint h0 = tgp.x * 16u;
    const uint sp = SPLITK ? tgp.y : 0u;
    const uint t = SPLITK ? tgp.z : tgp.y;
    const int pos = int(a.p0) + (TREE ? int(tr.depth[t & 7u]) : int(t));

    int nk = 0;
    int lo = 0;
    if (a.mode == 0u) {
        nk = pos + 1;
    } else if (a.mode == 1u) {
        lo = max(0, pos - int(a.window_size) + 1);
        nk = pos - lo + 1;
    } else {
        nk = nkeys[t];
    }

    int j_start = 0;
    int j_end = nk;
    if (SPLITK) {
        const int ntiles = (nk + 63) >> 6;
        const int S = int(a.num_splits);
        const int tps = (ntiles + S - 1) / S;
        j_start = (int(sp) * tps) << 6;
        j_end = min(nk, (int(sp + 1u) * tps) << 6);
        if (j_start >= j_end) {
            for (uint r = 0u; r < 16u; ++r) {
                device float* o = ws_out + (((ulong(t) * ulong(a.num_heads) + ulong(h0 + r)) * ulong(a.num_splits)) + ulong(sp)) * ulong(MLA_T_SPLIT_STRIDE);
                if (tid == 0u) {
                    o[0] = -INFINITY;
                    o[1] = 0.0f;
                }
                for (uint c = tid; c < uint(MLA_T_KV_LORA); c += 128u) {
                    o[2u + c] = 0.0f;
                }
            }
            return;
        }
    }

    if (tid < 16u) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }

    device half* qbase = const_cast<device half*>(qa + (ulong(t) * ulong(a.num_heads) + ulong(h0)) * ulong(MLA_T_KV_ROW));
    device half* cbase = const_cast<device half*>(kv_cache);
    device const int* klist = (a.mode == 2u) ? (keys + ulong(t) * ulong(a.max_keys)) : nullptr;
    const int safe_slots = max(int(a.cache_slots), 64);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qbase, dextents<int32_t, 2>(MLA_T_KV_ROW, 16));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tCache(cbase, dextents<int32_t, 2>(MLA_T_KV_ROW, safe_slots));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK64(sBuf, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK128(sBuf, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sF, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO128(sF, dextents<int32_t, 2>(128, 16));

    constexpr auto dQK_full = matmul2d_descriptor(16, 64, MLA_T_KV_ROW, false, true, false);
    constexpr auto dQK_128 = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dQK_64 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dPV_128 = matmul2d_descriptor(16, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<dQK_full, execution_simdgroups<4>> opQK_full;
    matmul2d<dQK_128, execution_simdgroups<4>> opQK_128;
    matmul2d<dQK_64, execution_simdgroups<4>> opQK_64;
    matmul2d<dPV_128, execution_simdgroups<4>> opPV;

    auto vdummy = tCache.template slice<128, 64>(0, 0);
    auto acc0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
            acc2[i] = 0.0f;
            acc3[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j0 = j_start; j0 < j_end; j0 += 64) {
        bool contig = false;
        int slot0 = 0;
        if (j0 + 64 <= j_end) {
            if (a.mode == 0u && (!TREE || j0 + 64 <= int(a.p0))) {
                slot0 = a.ring_capacity > 0u ? (j0 % int(a.ring_capacity)) : j0;
                contig = ((a.ring_capacity == 0u) || (slot0 + 64 <= int(a.ring_capacity)))
                    && (slot0 + 64 <= int(a.cache_slots));
            } else if (a.mode == 1u && (!TREE || lo + j0 + 64 <= int(a.p0))) {
                slot0 = (lo + j0) % int(a.ring_capacity);
                contig = (slot0 + 64 <= int(a.ring_capacity)) && (slot0 + 64 <= int(a.cache_slots));
            }
        }

        if (contig) {
            auto mQ = tQ.template slice<MLA_T_KV_ROW, 16>(0, 0);
            auto mK = tCache.template slice<MLA_T_KV_ROW, 64>(0, slot0);
            opQK_full.run(mQ, mK, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid < 64u) {
                const int j = j0 + int(tid);
                int sl_i = -1;
                if (j < j_end) {
                    int lp = 0;
                    if (a.mode == 0u) {
                        lp = j;
                    } else if (a.mode == 1u) {
                        lp = lo + j;
                    } else {
                        lp = klist[j];
                    }
                    int phys = lp;
                    if (TREE && lp >= int(a.p0)) {
                        const uint d = uint(lp - int(a.p0)) & 7u;
                        phys = int(a.p0) + int(tr.ancestors[(t & 7u) * 8u + d]);
                    }
                    sl_i = a.ring_capacity > 0u ? (phys % int(a.ring_capacity)) : phys;
                }
                sslot[tid] = sl_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mQ0 = tQ.template slice<128, 16>(0, 0);
            auto accS = opQK_128.template get_destination_cooperative_tensor<decltype(mQ0), decltype(tK128), float>();
            #pragma unroll
            for (uint16_t i = 0; i < accS.get_capacity(); ++i) {
                if (accS.is_valid_element(i)) {
                    accS[i] = 0.0f;
                }
            }
            for (int ks = 0; ks < 4; ++ks) {
                for (uint p_idx = 0u; p_idx < 8u; ++p_idx) {
                    const uint idx = p_idx * 128u + tid;
                    const uint kr = idx >> 4u;
                    const uint kc = (idx & 15u) << 3u;
                    const int sl_i = sslot[kr];
                    *reinterpret_cast<threadgroup uint4*>(sBuf + kr * 128u + kc) =
                        sl_i >= 0 ? *reinterpret_cast<device const uint4*>(kv_cache + ulong(sl_i) * ulong(MLA_T_KV_ROW) + ulong(ks * 128 + int(kc)))
                                  : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto mQk = tQ.template slice<128, 16>(ks * 128, 0);
                opQK_128.run(mQk, tK128, accS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            {
                for (uint p_idx = 0u; p_idx < 4u; ++p_idx) {
                    const uint idx = p_idx * 128u + tid;
                    const uint kr = idx >> 3u;
                    const uint kc = (idx & 7u) << 3u;
                    const int sl_i = sslot[kr];
                    *reinterpret_cast<threadgroup uint4*>(sBuf + kr * 64u + kc) =
                        sl_i >= 0 ? *reinterpret_cast<device const uint4*>(kv_cache + ulong(sl_i) * ulong(MLA_T_KV_ROW) + 512ul + ulong(kc))
                                  : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto mQlast = tQ.template slice<64, 16>(512, 0);
                opQK_64.run(mQlast, tK64, accS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            accS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Exact natural-exp online softmax over sF[16][64] (8 threads/head) -> sP[16][64]
        {
            const uint r = tid >> 3u;
            const uint lane8 = tid & 7u;
            const uint kbase = lane8 * 8u;
            float vals[8];
            float mx = -INFINITY;
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                const int kidx = j0 + int(kbase + e);
                const float x = (kidx < j_end) ? sF[r * 64u + kbase + e] * a.scale : -INFINITY;
                vals[e] = x;
                mx = max(mx, x);
            }
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float m_old = sm[r];
            const float mn = max(m_old, mx);
            const float corr = (m_old == -INFINITY) ? 0.0f : exp(m_old - mn);
            float ps = 0.0f;
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                const int kidx = j0 + int(kbase + e);
                const float p = (kidx < j_end) ? exp(vals[e] - mn) : 0.0f;
                ps += p;
                sP[r * 64u + kbase + e] = half(p);
            }
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(2));
            ps += simd_shuffle_xor(ps, ushort(4));
            if (lane8 == 0u) {
                sm[r] = mn;
                sl[r] = sl[r] * corr + ps;
                sc[r] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > j_start) {
            #pragma unroll
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) {
                    const float c = sc[acc0.get_multidimensional_index(i)[1]];
                    acc0[i] *= c;
                    acc1[i] *= c;
                    acc2[i] *= c;
                    acc3[i] *= c;
                }
            }
        }

        if (contig) {
            auto v0 = tCache.template slice<128, 64>(0, slot0);
            opPV.run(tP, v0, acc0);
            auto v1 = tCache.template slice<128, 64>(128, slot0);
            opPV.run(tP, v1, acc1);
            auto v2 = tCache.template slice<128, 64>(256, slot0);
            opPV.run(tP, v2, acc2);
            auto v3 = tCache.template slice<128, 64>(384, slot0);
            opPV.run(tP, v3, acc3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #define MLA_PV128_STAGE(COL0, ACC) \
                for (uint p_idx = 0u; p_idx < 8u; ++p_idx) { \
                    const uint idx = p_idx * 128u + tid; \
                    const uint vr = idx >> 4u; \
                    const uint vc = (idx & 15u) << 3u; \
                    const int sl_i = sslot[vr]; \
                    *reinterpret_cast<threadgroup uint4*>(sBuf + vr * 128u + vc) = \
                        sl_i >= 0 ? *reinterpret_cast<device const uint4*>(kv_cache + ulong(sl_i) * ulong(MLA_T_KV_ROW) + ulong(COL0) + ulong(vc)) \
                                  : uint4(0u); \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                opPV.run(tP, tK128, ACC); \
                threadgroup_barrier(mem_flags::mem_threadgroup);
            MLA_PV128_STAGE(0, acc0)
            MLA_PV128_STAGE(128, acc1)
            MLA_PV128_STAGE(256, acc2)
            MLA_PV128_STAGE(384, acc3)
            #undef MLA_PV128_STAGE
        }
    }

    if (SPLITK) {
        if (tid < 16u) {
            device float* o = ws_out + (((ulong(t) * ulong(a.num_heads) + ulong(h0 + tid)) * ulong(a.num_splits)) + ulong(sp)) * ulong(MLA_T_SPLIT_STRIDE);
            o[0] = sm[tid];
            o[1] = sl[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #define MLA_STORE_WS128(COL0, ACC) \
            ACC.store(tO128); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint p_idx = 0u; p_idx < 16u; ++p_idx) { \
                const uint idx = p_idx * 128u + tid; \
                const uint r = idx >> 7u; \
                const uint c = idx & 127u; \
                device float* o = ws_out + (((ulong(t) * ulong(a.num_heads) + ulong(h0 + r)) * ulong(a.num_splits)) + ulong(sp)) * ulong(MLA_T_SPLIT_STRIDE); \
                o[2u + (COL0) + c] = sF[r * 128u + c]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup);
        MLA_STORE_WS128(0u, acc0)
        MLA_STORE_WS128(128u, acc1)
        MLA_STORE_WS128(256u, acc2)
        MLA_STORE_WS128(384u, acc3)
        #undef MLA_STORE_WS128
    } else {
        if (tid < 16u) {
            const float sk = sinks[h0 + tid];
            const float m_k = sm[tid];
            if (m_k == -INFINITY) {
                sc[tid] = 0.0f;
            } else {
                const float m_fin = max(m_k, sk);
                const float so = exp(m_k - m_fin);
                sc[tid] = so / (sl[tid] * so + exp(sk - m_fin));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #define MLA_STORE_O128(COL0, ACC) \
            ACC.store(tO128); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint p_idx = 0u; p_idx < 8u; ++p_idx) { \
                const uint idx = p_idx * 128u + tid; \
                const uint r = idx >> 6u; \
                const uint c2 = (idx & 63u) * 2u; \
                const float inv = sc[r]; \
                *reinterpret_cast<device half2*>(ctx_out + (ulong(t) * ulong(a.num_heads) + ulong(h0 + r)) * ulong(MLA_T_KV_LORA) + ulong(COL0) + ulong(c2)) = \
                    half2(half(sF[r * 128u + c2] * inv), half(sF[r * 128u + c2 + 1u] * inv)); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup);
        MLA_STORE_O128(0u, acc0)
        MLA_STORE_O128(128u, acc1)
        MLA_STORE_O128(256u, acc2)
        MLA_STORE_O128(384u, acc3)
        #undef MLA_STORE_O128
    }
}

kernel void mla_attend_tensor_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device half* ctx_out [[buffer(3)]],
    constant MlaAttendParams& a [[buffer(4)]],
    device const int* keys [[buffer(5)]],
    device const int* nkeys [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sBuf[64 * 128];
    threadgroup half sP[16 * 64];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    constant MlaTreeParams* dummy_tr = reinterpret_cast<constant MlaTreeParams*>(&a);
    mla_attend_tensor_impl<false, false>(
        qa, kv_cache, sinks, ctx_out, nullptr, a, keys, nkeys, *dummy_tr,
        uint3(tgp.x, tgp.y, 0u), tid, sBuf, sP, sm, sl, sc, sslot
    );
}

kernel void mla_attend_tensor_tree_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device half* ctx_out [[buffer(3)]],
    constant MlaAttendParams& a [[buffer(4)]],
    device const int* keys [[buffer(5)]],
    device const int* nkeys [[buffer(6)]],
    constant MlaTreeParams& tr [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sBuf[64 * 128];
    threadgroup half sP[16 * 64];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    mla_attend_tensor_impl<true, false>(
        qa, kv_cache, sinks, ctx_out, nullptr, a, keys, nkeys, tr,
        uint3(tgp.x, tgp.y, 0u), tid, sBuf, sP, sm, sl, sc, sslot
    );
}

kernel void mla_attend_tensor_splitk_part_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device float* ws_out [[buffer(2)]],
    constant MlaAttendParams& a [[buffer(3)]],
    device const int* keys [[buffer(4)]],
    device const int* nkeys [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sBuf[64 * 128];
    threadgroup half sP[16 * 64];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    constant MlaTreeParams* dummy_tr = reinterpret_cast<constant MlaTreeParams*>(&a);
    mla_attend_tensor_impl<false, true>(
        qa, kv_cache, nullptr, nullptr, ws_out, a, keys, nkeys, *dummy_tr,
        tgp, tid, sBuf, sP, sm, sl, sc, sslot
    );
}

kernel void mla_attend_tensor_splitk_part_tree_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device float* ws_out [[buffer(2)]],
    constant MlaAttendParams& a [[buffer(3)]],
    device const int* keys [[buffer(4)]],
    device const int* nkeys [[buffer(5)]],
    constant MlaTreeParams& tr [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sBuf[64 * 128];
    threadgroup half sP[16 * 64];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    mla_attend_tensor_impl<true, true>(
        qa, kv_cache, nullptr, nullptr, ws_out, a, keys, nkeys, tr,
        tgp, tid, sBuf, sP, sm, sl, sc, sslot
    );
}

// ============================================================================
// 2. Per-Head Metal 4 `matmul2d` `mla_prep_q` (`BM = 32, BN = 64, BK = 64`)
// ============================================================================

template <int FMT>
MLA_TENSOR_INLINE void mla_prep_q_tensor_impl(
    device const float* q_nope,
    device const float* q_pe,
    device const void* weights,
    device const ushort* scales,
    device const ushort* biases,
    device half* qa,
    constant MlaPrepQParams& p,
    uint3 tgp,
    uint tid,
    threadgroup half* sA,
    threadgroup half* sB
) {
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sB); // aliases 8 KiB = 2048 floats (32 x 64)!
    const uint n0 = tgp.x * 64u;
    const uint t0 = tgp.y * 32u;
    const uint h = tgp.z;
    const uint groups = p.qk_nope >> 6u;
    const uint kv_row_dim = p.kv_lora + p.qk_rope;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(sA, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(sO, dextents<int32_t, 2>(64, 32));

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * 64u;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 4u;
            const uint c4 = (idx & 15u) << 2u;
            const uint t = t0 + r;
            float4 v = float4(0.0f);
            if (t < p.tokens) {
                device const float* src = q_nope + ulong(t) * ulong(p.q_nope_token_stride) + ulong(h) * ulong(p.q_nope_head_stride) + ulong(k0 + c4);
                v = float4(src[0], src[1], src[2], src[3]);
            }
            *reinterpret_cast<threadgroup half4*>(sA + r * 64u + c4) = half4(v);
        }
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 3u;
            const uint sub = idx & 7u;
            const uint c_out = n0 + r;
            half4 h0 = half4(0.0h);
            half4 h1 = half4(0.0h);
            if (c_out < p.kv_lora) {
                const ulong row_idx = ulong(h) * ulong(p.kv_lora) + ulong(c_out);
                float4 w0 = float4(0.0f);
                float4 w1 = float4(0.0f);
                if (FMT == 8) {
                    const float scale = mla_t_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_t_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint2* wptr = static_cast<device const uint2*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_t_dequant_q8_8(wptr[0], scale, bias, w0, w1);
                } else if (FMT == 4) {
                    const float scale = mla_t_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_t_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint* wptr = static_cast<device const uint*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_t_dequant_q4_8(wptr[0], scale, bias, w0, w1);
                } else {
                    device const uint4* wptr = static_cast<device const uint4*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_t_dequant_bf16_8(wptr[0], w0, w1);
                }
                h0 = half4(w0);
                h1 = half4(w1);
            }
            const uint c8 = sub * 8u;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8) = h0;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8 + 4u) = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 8u; ++pass) {
        const uint idx = pass * 128u + tid;
        const uint r = idx >> 5u;
        const uint c2 = (idx & 31u) * 2u;
        const uint t = t0 + r;
        const uint col = n0 + c2;
        if (t < p.tokens) {
            device half* row_dst = qa + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim);
            if (col + 1u < p.kv_lora) {
                *reinterpret_cast<device half2*>(row_dst + col) =
                    half2(half(sO[r * 64u + c2]), half(sO[r * 64u + c2 + 1u]));
            } else if (col < p.kv_lora) {
                row_dst[col] = half(sO[r * 64u + c2]);
            }
        }
    }

    if (tgp.x == 0u && p.skip_rope == 0u) {
        const uint rope_pairs = p.qk_rope >> 1u;
        const uint total_pairs = 32u * rope_pairs;
        for (uint idx = tid; idx < total_pairs; idx += 128u) {
            const uint tt = idx / rope_pairs;
            const uint i = idx % rope_pairs;
            const uint t = t0 + tt;
            if (t >= p.tokens) {
                continue;
            }
            device const float* qp = q_pe + ulong(t) * ulong(p.q_pe_token_stride) + ulong(h) * ulong(p.q_pe_head_stride) + ulong(2u * i);
            float o0 = 0.0f;
            float o1 = 0.0f;
            mla_t_rope_pair(qp[0], qp[1], int(p.p0 + t), i, p.qk_rope, p.theta, o0, o1);
            device half* dst = qa + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim) + ulong(p.kv_lora + 2u * i);
            dst[0] = half(o0);
            dst[1] = half(o1);
        }
    }
}

kernel void mla_prep_q_q8_tensor(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device half* qa [[buffer(5)]],
    constant MlaPrepQParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_prep_q_tensor_impl<8>(q_nope, q_pe, packed, scales, biases, qa, p, tgp, tid, sA, sB);
}

kernel void mla_prep_q_q4_tensor(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device half* qa [[buffer(5)]],
    constant MlaPrepQParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_prep_q_tensor_impl<4>(q_nope, q_pe, packed, scales, biases, qa, p, tgp, tid, sA, sB);
}

kernel void mla_prep_q_bf16_tensor(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const ushort* weights [[buffer(2)]],
    device half* qa [[buffer(3)]],
    constant MlaPrepQParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_prep_q_tensor_impl<16>(q_nope, q_pe, weights, nullptr, nullptr, qa, p, tgp, tid, sA, sB);
}

// ============================================================================
// 3. Per-Head Metal 4 `matmul2d` `mla_vup_gate` (`BM = 32, BN = 64, BK = 64`)
// ============================================================================

template <int FMT>
MLA_TENSOR_INLINE void mla_vup_gate_tensor_impl(
    device const half* ctx,
    device const void* weights,
    device const ushort* scales,
    device const ushort* biases,
    device const float* gate,
    device float* out,
    constant MlaVupGateParams& p,
    uint3 tgp,
    uint tid,
    threadgroup half* sA,
    threadgroup half* sB
) {
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sB);
    const uint n0 = tgp.x * 64u;
    const uint t0 = tgp.y * 32u;
    const uint h = tgp.z;
    const uint groups = p.kv_lora >> 6u;
    const bool full_m = (t0 + 32u <= p.tokens);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_dev(
        const_cast<device half*>(ctx),
        dextents<int32_t, 2>(int(p.num_heads * p.kv_lora), max(int(p.tokens), 32))
    );
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA_tg(sA, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(sO, dextents<int32_t, 2>(64, 32));

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA_tg), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * 64u;
        if (!full_m) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint idx = pass * 128u + tid;
                const uint r = idx >> 3u;
                const uint c8 = (idx & 7u) << 3u;
                const uint t = t0 + r;
                const uint4 av = (t < p.tokens)
                    ? *reinterpret_cast<device const uint4*>(ctx + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.kv_lora) + ulong(k0 + c8))
                    : uint4(0u);
                *reinterpret_cast<threadgroup uint4*>(sA + r * 64u + c8) = av;
            }
        }
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 3u;
            const uint sub = idx & 7u;
            const uint j_out = n0 + r;
            half4 h0 = half4(0.0h);
            half4 h1 = half4(0.0h);
            if (j_out < p.v_head_dim) {
                const ulong row_idx = ulong(h) * ulong(p.v_head_dim) + ulong(j_out);
                float4 w0 = float4(0.0f);
                float4 w1 = float4(0.0f);
                if (FMT == 8) {
                    const float scale = mla_t_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_t_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint2* wptr = static_cast<device const uint2*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_t_dequant_q8_8(wptr[0], scale, bias, w0, w1);
                } else if (FMT == 4) {
                    const float scale = mla_t_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_t_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint* wptr = static_cast<device const uint*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_t_dequant_q4_8(wptr[0], scale, bias, w0, w1);
                } else {
                    device const uint4* wptr = static_cast<device const uint4*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_t_dequant_bf16_8(wptr[0], w0, w1);
                }
                h0 = half4(w0);
                h1 = half4(w1);
            }
            const uint c8 = sub * 8u;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8) = h0;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8 + 4u) = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full_m) {
            auto mA = tA_dev.template slice<64, 32>(int(h * p.kv_lora + k0), int(t0));
            op.run(mA, tB, acc);
        } else {
            op.run(tA_tg, tB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 8u; ++pass) {
        const uint idx = pass * 128u + tid;
        const uint r = idx >> 5u;
        const uint c2 = (idx & 31u) * 2u;
        const uint t = t0 + r;
        const uint col = n0 + c2;
        if (t < p.tokens) {
            if (col + 1u < p.v_head_dim) {
                const uint hc0 = h * p.v_head_dim + col;
                const float g0 = gate[ulong(t) * ulong(p.gate_token_stride) + ulong(hc0)];
                const float g1 = gate[ulong(t) * ulong(p.gate_token_stride) + ulong(hc0 + 1u)];
                const float v0 = sO[r * 64u + c2] * mla_t_sigmoid(g0);
                const float v1 = sO[r * 64u + c2 + 1u] * mla_t_sigmoid(g1);
                *reinterpret_cast<device float2*>(out + ulong(t) * ulong(p.out_token_stride) + ulong(hc0)) = float2(v0, v1);
            } else if (col < p.v_head_dim) {
                const uint hc0 = h * p.v_head_dim + col;
                const float g0 = gate[ulong(t) * ulong(p.gate_token_stride) + ulong(hc0)];
                out[ulong(t) * ulong(p.out_token_stride) + ulong(hc0)] =
                    sO[r * 64u + c2] * mla_t_sigmoid(g0);
            }
        }
    }
}

kernel void mla_vup_gate_q8_tensor(
    device const half* ctx [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MlaVupGateParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_vup_gate_tensor_impl<8>(ctx, packed, scales, biases, gate, out, p, tgp, tid, sA, sB);
}

kernel void mla_vup_gate_q4_tensor(
    device const half* ctx [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MlaVupGateParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_vup_gate_tensor_impl<4>(ctx, packed, scales, biases, gate, out, p, tgp, tid, sA, sB);
}

kernel void mla_vup_gate_bf16_tensor(
    device const half* ctx [[buffer(0)]],
    device const ushort* weights [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MlaVupGateParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_vup_gate_tensor_impl<16>(ctx, weights, nullptr, nullptr, gate, out, p, tgp, tid, sA, sB);
}
