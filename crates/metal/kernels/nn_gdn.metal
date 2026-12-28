// Gated delta network kernels: causal depthwise convolution, the gate
// derivation, query/key normalization, the recurrent state update, and the
// gated output norm.
//
// The convolution buffer holds q, k and v concatenated, so the split is index
// arithmetic inside these kernels rather than a separate pass.

#include <metal_stdlib>

using namespace metal;

constant uint GDN_TILED_KV_FLAG = 0x80000000u;
constant uint GDN_KEY_HEADS_MASK = 0x7FFFFFFFu;

inline float gdn_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Depthwise causal convolution with a SiLU, kernel width 4, plus SiLU.
//
// One lane per channel. The lane walks the sequence in order and keeps the
// three previous inputs in registers, so the recurrent part needs no memory
// traffic; the stored conv state is only written back at the end.
kernel void conv1d_silu(device const float* qkv [[buffer(0)]],      // [tokens, conv_dim]
                        device const ushort* weight [[buffer(1)]],   // [conv_dim, 4] bfloat16
                        device float* out [[buffer(2)]],         // [tokens, conv_dim]
                        device float* state [[buffer(3)]],       // [3, conv_dim]
                        constant uint2& cfg [[buffer(4)]],        // (tokens, channels)
                        uint channel [[thread_position_in_grid]]) {
    uint tokens = cfg.x;
    uint channels = cfg.y;
    if (channel >= channels) {
        return;
    }

    // The converter stores the kernel width contiguous per channel, so the
    // `[conv_dim, 1, 4]` source shape flattens to exactly this stride.
    float w0 = gdn_bf16_to_f32(weight[channel * 4 + 0]);
    float w1 = gdn_bf16_to_f32(weight[channel * 4 + 1]);
    float w2 = gdn_bf16_to_f32(weight[channel * 4 + 2]);
    float w3 = gdn_bf16_to_f32(weight[channel * 4 + 3]);

    float s0 = state[0 * channels + channel];
    float s1 = state[1 * channels + channel];
    float s2 = state[2 * channels + channel];

    for (uint t = 0; t < tokens; ++t) {
        float x3 = qkv[t * channels + channel];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        out[t * channels + channel] = acc / (1.0f + exp(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }

    state[0 * channels + channel] = s0;
    state[1 * channels + channel] = s1;
    state[2 * channels + channel] = s2;
}

// Parallel 2D prefill depthwise causal convolution + SiLU (`tokens > 16`).
//
// Each thread owns one channel and a contiguous tile of `CONV_PREFILL_TILE`
// tokens, reading `state` read-only for `t0 == 0` and `qkv[t0-3..t0-1]` for
// `t0 > 0`. Bit-exact identical to `conv1d_silu` while saturating all GPU
// cores across long prefills. Paired with `conv1d_state_update`.
constant uint CONV_PREFILL_TILE = 16;

kernel void conv1d_silu_prefill(device const float* qkv [[buffer(0)]],      // [tokens, conv_dim]
                                device const ushort* weight [[buffer(1)]],  // [conv_dim, 4] bfloat16
                                device float* out [[buffer(2)]],            // [tokens, conv_dim]
                                device const float* state [[buffer(3)]],    // [3, conv_dim] (read-only)
                                constant uint2& cfg [[buffer(4)]],          // (tokens, channels)
                                uint2 pos [[thread_position_in_grid]]) {
    const uint channel = pos.x;
    const uint t0 = pos.y * CONV_PREFILL_TILE;
    const uint tokens = cfg.x;
    const uint channels = cfg.y;
    if (channel >= channels || t0 >= tokens) {
        return;
    }

    const float w0 = gdn_bf16_to_f32(weight[channel * 4u + 0u]);
    const float w1 = gdn_bf16_to_f32(weight[channel * 4u + 1u]);
    const float w2 = gdn_bf16_to_f32(weight[channel * 4u + 2u]);
    const float w3 = gdn_bf16_to_f32(weight[channel * 4u + 3u]);

    float s0;
    float s1;
    float s2;
    if (t0 == 0u) {
        s0 = state[0u * channels + channel];
        s1 = state[1u * channels + channel];
        s2 = state[2u * channels + channel];
    } else {
        s0 = (t0 >= 3u) ? qkv[ulong(t0 - 3u) * channels + channel] : state[t0 * channels + channel];
        s1 = (t0 >= 2u) ? qkv[ulong(t0 - 2u) * channels + channel] : state[(t0 + 1u) * channels + channel];
        s2 = qkv[ulong(t0 - 1u) * channels + channel];
    }

    const uint t_end = min(t0 + CONV_PREFILL_TILE, tokens);
    for (uint t = t0; t < t_end; ++t) {
        const ulong idx = ulong(t) * channels + channel;
        const float x3 = qkv[idx];
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        out[idx] = acc / (1.0f + exp(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
}

// Update the 3-row rolling convolution state from the last 3 rows of `qkv`
// (requires `tokens >= 3`). Dispatched immediately after `conv1d_silu_prefill`.
kernel void conv1d_state_update(device const float* qkv [[buffer(0)]],   // [tokens, conv_dim]
                                device float* state [[buffer(1)]],       // [3, conv_dim]
                                constant uint2& cfg [[buffer(2)]],       // (tokens, channels)
                                uint channel [[thread_position_in_grid]]) {
    const uint tokens = cfg.x;
    const uint channels = cfg.y;
    if (channel >= channels || tokens < 3u) {
        return;
    }
    state[0u * channels + channel] = qkv[ulong(tokens - 3u) * channels + channel];
    state[1u * channels + channel] = qkv[ulong(tokens - 2u) * channels + channel];
    state[2u * channels + channel] = qkv[ulong(tokens - 1u) * channels + channel];
}

// Gates from the two per-head projections.
//
// `beta = sigmoid(b)` and `g = exp(-exp(A_log) * softplus(a + dt_bias))`.
kernel void gdn_gates(device const float* a [[buffer(0)]],       // [tokens, heads]
                      device const float* b [[buffer(1)]],       // [tokens, heads]
                      device const float* a_log [[buffer(2)]],   // [heads] float32
                      device const float* dt_bias [[buffer(3)]], // [heads] float32
                      device float* g [[buffer(4)]],             // [tokens, heads]
                      device float* beta [[buffer(5)]],          // [tokens, heads]
                      constant uint2& cfg [[buffer(6)]],          // (tokens, heads)
                      uint index [[thread_position_in_grid]]) {
    if (index >= cfg.x * cfg.y) {
        return;
    }
    uint h = index % cfg.y;
    float decay = a_log[h];
    float softplus_input = a[index] + dt_bias[h];
    float softplus = log(1.0f + exp(softplus_input));
    g[index] = exp(-exp(decay) * softplus);
    beta[index] = 1.0f / (1.0f + exp(-b[index]));
}

// L2-normalize q and k, folding the readout scale into q.
//
// The reference normalizes each head over its own `key_dim`, because that is
// the last axis of a `[tokens, heads, key_dim]` tensor. One lane owns one
// token and walks its heads, so the reduction stays per head rather than
// spanning the whole row.
//
// # The row stride is passed, not derived
//
// `q` and `k` are windows onto one `[tokens, 2 * key_total + value_total]`
// convolution output: `q` is the block at the start of a row and `k` the block
// `key_total` elements after it, and `v` follows. A row is therefore wider than
// the key block, so the stride cannot be `kheads * key_dim` — that is the width
// of the key block inside a row, not the width of the row. The host passes the
// row width in `cfg.w` and the two windows are bound at their block offsets, so
// a whole block of tokens normalizes in one dispatch instead of a row at a time.
//
// The per-head arithmetic below is unchanged, and at one row the addresses are
// the addresses the row-at-a-time dispatch produced.
//
// # The grid says how the heads are spread
//
// A grid of (token, kheads) gives each head its own lane, and a grid of
// (token, one) gives the token's lane the whole row and makes it walk the
// heads. The two mappings compute the same thing in the same order, so they
// agree bit for bit, and the second is the shape the pin compares the first
// against.
//
// The decode runs one token, so the serial mapping is one lane for the row's
// heads, and the row's sums are one lane's serial sums.
inline void normalize_qk_plane(device float* row,
                               uint head,
                               uint key_dim,
                               bool vec4_aligned,
                               float scale_factor,
                               float rms_eps) {
    device float* hrow = row + head * key_dim;
    float total = 0.0f;
    if (vec4_aligned) {
        device float4* vec = reinterpret_cast<device float4*>(hrow);
        uint quads = key_dim >> 2;
        for (uint q = 0; q < quads; ++q) {
            float4 v = vec[q];
            total = fma(v.x, v.x, total);
            total = fma(v.y, v.y, total);
            total = fma(v.z, v.z, total);
            total = fma(v.w, v.w, total);
        }
        float scale = scale_factor * rsqrt(total / float(key_dim) + rms_eps);
        for (uint q = 0; q < quads; ++q) {
            vec[q] *= scale;
        }
        return;
    }
    for (uint i = 0; i < key_dim; ++i) {
        float v = hrow[i];
        total = fma(v, v, total);
    }
    float scale = scale_factor * rsqrt(total / float(key_dim) + rms_eps);
    for (uint i = 0; i < key_dim; ++i) {
        hrow[i] *= scale;
    }
}

kernel void normalize_qk(device float* q [[buffer(0)]],  // [tokens, kheads, key_dim]
                         device float* k [[buffer(1)]],
                         constant uint4& cfg [[buffer(2)]],   // (tokens, kheads, key_dim, row_stride)
                         constant float2& scale_eps [[buffer(3)]],  // (inv_scale, eps)
                         uint2 position [[thread_position_in_grid]],   // (token, head)
                         uint2 threads [[threads_per_grid]]) {        // (one, kheads or 2*kheads)
    uint key_dim = cfg.z;
    uint kheads = cfg.y;
    uint token = position.x;
    if (token >= cfg.x) {
        return;
    }
    float inv_scale = scale_eps.x;
    float q_factor = inv_scale * inv_scale;
    // The reference adds eps to the sum of squares and the readout scale to
    // the result; an RMS pass adds eps to the mean instead, so eps is scaled
    // by inv_scale squared to make the two agree.
    float rms_eps = scale_eps.y * inv_scale * inv_scale;
    bool vec4_aligned = ((key_dim & 3u) == 0u) && ((cfg.w & 3u) == 0u);
    device float* qrow = q + token * cfg.w;
    device float* krow = k + token * cfg.w;

    // The grid's shape says which mapping runs: one head in the grid is the
    // serial mapping, `2 * kheads` splits `q` and `k` across one full warp
    // simultaneously, and `kheads` walks `q` then `k` per head.
    if (threads.y == 1) {
        for (uint h = 0; h < kheads; ++h) {
            normalize_qk_plane(qrow, h, key_dim, vec4_aligned, q_factor, rms_eps);
            normalize_qk_plane(krow, h, key_dim, vec4_aligned, inv_scale, rms_eps);
        }
        return;
    }
    if (threads.y == 2u * kheads) {
        uint slot = position.y;
        if (slot < kheads) {
            normalize_qk_plane(qrow, slot, key_dim, vec4_aligned, q_factor, rms_eps);
        } else if (slot < 2u * kheads) {
            normalize_qk_plane(krow, slot - kheads, key_dim, vec4_aligned, inv_scale, rms_eps);
        }
        return;
    }
    uint head = position.y;
    if (head >= kheads) {
        return;
    }
    normalize_qk_plane(qrow, head, key_dim, vec4_aligned, q_factor, rms_eps);
    normalize_qk_plane(krow, head, key_dim, vec4_aligned, inv_scale, rms_eps);
}

// The lanes one state row is folded by.
//
// The row is walked in a strided pattern, so this constant is the stride and
// the simdgroup width at the same time. The host carries the same number, so
// the two cannot drift apart without this constant moving in both.
constant uint GDN_LANES = 32;

// The most state elements one lane holds in registers across a multi-token
// walk. `GDN_STATE_REG_LIMIT * GDN_LANES` is the widest state row the
// register path below serves: eight floats a lane over the simdgroup's
// thirty-two lanes is a `key_dim` of 256, which covers every committed
// configuration.
constant uint GDN_STATE_REG_LIMIT = 8;

// The four-row register schedule's shape.
//
// One threadgroup holds four simdgroups, and one simdgroup owns four
// consecutive state rows, so a threadgroup owns sixteen rows and each row is
// still folded by the same thirty-two lanes in the same strided pattern the
// one-row schedules use. The schedule exists for the row width whose four
// elements a lane can name one at a time: a `key_dim` of
// `GDN_MULTIROW_STATE_WIDTH` makes the lane's four registers four named
// floats, and named floats are what keep the row out of thread-local memory
// (see the branch below).
constant uint GDN_MULTIROW_STATE_WIDTH = 128;
constant uint GDN_MULTIROW_ROWS_PER_SIMDGROUP = 4;
constant uint GDN_MULTIROW_SIMDGROUPS = 4;
constant uint GDN_MULTIROW_ROWS_PER_GROUP =
    GDN_MULTIROW_ROWS_PER_SIMDGROUP * GDN_MULTIROW_SIMDGROUPS;

// One recurrent step of the gated delta rule, run for every token in order.
//
// The convolution emits `[q, k, v]` as three contiguous blocks, so this reads
// each of them at its own offset rather than through a rearranged copy. The
// value heads outnumber the key heads, so several value heads share one key
// head: `key_repeat = value_heads / key_heads`.
//
// # One simdgroup owns one state row
//
// The row a lane owns is `key_dim` wide, and the lanes that own neighbouring
// rows are `key_dim` floats apart in memory. One warp's load therefore reached
// `key_dim` separate cache lines to use four bytes from each, and the whole
// dispatch was one thread per row: for the target shape that is 6144 threads,
// which is under two warps per core on a device with eighty of them. A kernel
// that reads fifty megabytes per layer per token cannot reach the memory
// system with that little parallelism in flight.
//
// One simdgroup now owns one state row, and the row is walked in a strided
// pattern: lane `l` takes the elements `l`, `l + GDN_LANES`, `l + 2 *
// GDN_LANES`, and so on. The warp's thirty-two lanes therefore read
// thirty-two consecutive floats, and the dispatch carries thirty-two times
// the threads it did.
//
// # The reduction is split, and split is the point
//
// The key projection and the query projection are reductions over the row.
// Each lane folds its own elements in order and `simd_sum` folds the simdgroup
// around it, so the sum is not the one-lane plain loop the kernel used to
// run. The two agree on the same state to a tolerance rather than bit for
// bit, which is the contract the acceptance comparator already states for a
// reordered f32 sum.
//
// The delta write and the query projection are one pass rather than two: the
// value the query reads is the value the delta writes, so it is folded as it
// is written instead of being written and read back.
//
// # The row rides in registers across a prefill
//
// A decode walks one token, but a prefill walks several tokens against the
// same state row, and the loop below then reads and writes the row in device
// memory twice a token. Between tokens no lane reads any other lane's state
// elements — the only cross-lane values are the two simd sums — so for a
// multi-token walk over a row the lanes can hold their own elements in
// registers and touch device memory once on the way in and once on the way
// out. The arithmetic is the loop below's, lane for lane and term for term:
// the same lane owns the same columns, multiplies the same decay, and folds
// the same two fma chains into the same two simd sums, so the state and the
// outputs are identical, not close. A decode (one token) and a row wider
// than the registers keep the loop below, so the shipped kernel's shape is
// untouched there.
kernel void gdn_step(device const float* conv [[buffer(0)]],   // [tokens, q | k | v]
                     device const float* g [[buffer(1)]],     // [tokens, value_heads]
                     device const float* beta [[buffer(2)]],  // [tokens, value_heads]
                     device float* state [[buffer(3)]],       // [value_heads, value_dim, key_dim]
                     device float* out [[buffer(4)]],         // [tokens, value_heads, value_dim]
                     constant uint4& cfg [[buffer(5)]],       // (tokens, value_heads, key_dim, value_dim)
                     constant uint4& cfg2 [[buffer(6)]],      // (key_heads, key_dim, value_dim, key_total)
                     uint2 group [[threadgroup_position_in_grid]],
                     uint2 lane [[thread_position_in_threadgroup]],
                     uint2 tpg [[threads_per_threadgroup]]) {
    uint tokens = cfg.x;
    uint value_heads = cfg.y;
    uint key_dim = cfg.z;
    uint value_dim = cfg.w;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    uint key_total = cfg2.w;
    if (key_heads == 0u || value_heads % key_heads != 0u) {
        return;
    }

    // # The four-row schedule: sixteen named floats, no array
    //
    // The one-row register path holds its lane's elements in `float s[8]`.
    // The array is indexed by a loop counter the compiler cannot fold, so
    // Metal keeps the array in thread-local memory and every token pays a
    // stack load and a stack store per element. The uzu engine's own prefill
    // kernel carries a comment about exactly this (`METAL_PRAGMA_UNROLL` is
    // ignored under metal4 `-O2`, so a loop over `s[i]` keeps the array in
    // an alloca).
    //
    // When a lane's elements are few enough, the array can go away: the host
    // dispatches four simdgroups a threadgroup, each simdgroup owning four
    // consecutive rows, and the kernel names every element. Lane `l` still
    // owns the columns `l`, `l + 32`, `l + 64` and `l + 96` of its row, so
    // the arithmetic below is the register path's, term for term: the same
    // lane multiplies the same decay, folds the same `fma` chains in the
    // same order, and reduces each row with its own `simd_sum`, so the state
    // and the outputs are identical to the one-row dispatch's, bit for bit.
    //
    // Four rows share one read of `q` and `k`, and a row's output leaves as
    // one sixteen-byte store, so the schedule also cuts the global traffic a
    // prefill pays. The dispatch decides which shapes take it; a decode and
    // any row width the registers cannot name keep the paths below.
    if (tpg.x == GDN_MULTIROW_SIMDGROUPS * GDN_LANES
        && key_dim == GDN_MULTIROW_STATE_WIDTH
        && value_dim % GDN_MULTIROW_ROWS_PER_GROUP == 0) {
        uint sg = lane.x / GDN_LANES;
        uint l = lane.x % GDN_LANES;
        uint head = group.x;
        uint value_head =
            group.y * GDN_MULTIROW_ROWS_PER_GROUP + sg * GDN_MULTIROW_ROWS_PER_SIMDGROUP;
        if (head >= value_heads) {
            return;
        }

        uint key_repeat = value_heads / key_heads;
        uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
        uint value_total = value_heads * value_dim;
        device float* srow0 = state + (head * value_dim + value_head + 0) * key_dim;
        device float* srow1 = state + (head * value_dim + value_head + 1) * key_dim;
        device float* srow2 = state + (head * value_dim + value_head + 2) * key_dim;
        device float* srow3 = state + (head * value_dim + value_head + 3) * key_dim;

        float s0_0 = srow0[l + 0], s0_1 = srow0[l + 32], s0_2 = srow0[l + 64], s0_3 = srow0[l + 96];
        float s1_0 = srow1[l + 0], s1_1 = srow1[l + 32], s1_2 = srow1[l + 64], s1_3 = srow1[l + 96];
        float s2_0 = srow2[l + 0], s2_1 = srow2[l + 32], s2_2 = srow2[l + 64], s2_3 = srow2[l + 96];
        float s3_0 = srow3[l + 0], s3_1 = srow3[l + 32], s3_2 = srow3[l + 64], s3_3 = srow3[l + 96];

        for (uint t = 0; t < tokens; ++t) {
            device const float* base = conv + t * (2 * key_total + value_total);
            device const float* q = base + key_head * key_dim;
            device const float* k = base + key_total + key_head * key_dim;

            // One read of the row's query, key, decay and write serves all
            // four rows.
            float q0 = q[l + 0], q1 = q[l + 32], q2 = q[l + 64], q3 = q[l + 96];
            float k0 = k[l + 0], k1 = k[l + 32], k2 = k[l + 64], k3 = k[l + 96];
            float decay = g[t * value_heads + head];
            float write = beta[t * value_heads + head];

            // The key projection reads the decayed row. Each row folds its
            // own elements in its own order, exactly the register path's
            // chain, and each row's sum is its own `simd_sum`.
            float p0 = 0.0f;
            s0_0 *= decay; p0 = fma(k0, s0_0, p0);
            s0_1 *= decay; p0 = fma(k1, s0_1, p0);
            s0_2 *= decay; p0 = fma(k2, s0_2, p0);
            s0_3 *= decay; p0 = fma(k3, s0_3, p0);
            float p1 = 0.0f;
            s1_0 *= decay; p1 = fma(k0, s1_0, p1);
            s1_1 *= decay; p1 = fma(k1, s1_1, p1);
            s1_2 *= decay; p1 = fma(k2, s1_2, p1);
            s1_3 *= decay; p1 = fma(k3, s1_3, p1);
            float p2 = 0.0f;
            s2_0 *= decay; p2 = fma(k0, s2_0, p2);
            s2_1 *= decay; p2 = fma(k1, s2_1, p2);
            s2_2 *= decay; p2 = fma(k2, s2_2, p2);
            s2_3 *= decay; p2 = fma(k3, s2_3, p2);
            float p3 = 0.0f;
            s3_0 *= decay; p3 = fma(k0, s3_0, p3);
            s3_1 *= decay; p3 = fma(k1, s3_1, p3);
            s3_2 *= decay; p3 = fma(k2, s3_2, p3);
            s3_3 *= decay; p3 = fma(k3, s3_3, p3);
            float memory0 = simd_sum(p0);
            float memory1 = simd_sum(p1);
            float memory2 = simd_sum(p2);
            float memory3 = simd_sum(p3);

            // The delta writes the rows, and the query projections read
            // them. The four rows' values are one sixteen-byte load; their
            // correction is the register path's, row for row.
            float4 v4 =
                *reinterpret_cast<const device float4*>(base + 2 * key_total
                                                        + head * value_dim + value_head);
            float c0 = (v4.x - memory0) * write;
            float c1 = (v4.y - memory1) * write;
            float c2 = (v4.z - memory2) * write;
            float c3 = (v4.w - memory3) * write;

            float a0 = 0.0f;
            s0_0 = fma(k0, c0, s0_0); a0 = fma(s0_0, q0, a0);
            s0_1 = fma(k1, c0, s0_1); a0 = fma(s0_1, q1, a0);
            s0_2 = fma(k2, c0, s0_2); a0 = fma(s0_2, q2, a0);
            s0_3 = fma(k3, c0, s0_3); a0 = fma(s0_3, q3, a0);
            float a1 = 0.0f;
            s1_0 = fma(k0, c1, s1_0); a1 = fma(s1_0, q0, a1);
            s1_1 = fma(k1, c1, s1_1); a1 = fma(s1_1, q1, a1);
            s1_2 = fma(k2, c1, s1_2); a1 = fma(s1_2, q2, a1);
            s1_3 = fma(k3, c1, s1_3); a1 = fma(s1_3, q3, a1);
            float a2 = 0.0f;
            s2_0 = fma(k0, c2, s2_0); a2 = fma(s2_0, q0, a2);
            s2_1 = fma(k1, c2, s2_1); a2 = fma(s2_1, q1, a2);
            s2_2 = fma(k2, c2, s2_2); a2 = fma(s2_2, q2, a2);
            s2_3 = fma(k3, c2, s2_3); a2 = fma(s2_3, q3, a2);
            float a3 = 0.0f;
            s3_0 = fma(k0, c3, s3_0); a3 = fma(s3_0, q0, a3);
            s3_1 = fma(k1, c3, s3_1); a3 = fma(s3_1, q1, a3);
            s3_2 = fma(k2, c3, s3_2); a3 = fma(s3_2, q2, a3);
            s3_3 = fma(k3, c3, s3_3); a3 = fma(s3_3, q3, a3);
            float4 y4 = float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
            *reinterpret_cast<device float4*>(out + (t * value_heads + head) * value_dim
                                              + value_head) = y4;
        }

        srow0[l + 0] = s0_0; srow0[l + 32] = s0_1; srow0[l + 64] = s0_2; srow0[l + 96] = s0_3;
        srow1[l + 0] = s1_0; srow1[l + 32] = s1_1; srow1[l + 64] = s1_2; srow1[l + 96] = s1_3;
        srow2[l + 0] = s2_0; srow2[l + 32] = s2_1; srow2[l + 64] = s2_2; srow2[l + 96] = s2_3;
        srow3[l + 0] = s3_0; srow3[l + 32] = s3_1; srow3[l + 64] = s3_2; srow3[l + 96] = s3_3;
        return;
    }

    // One threadgroup per state row. The row is `value_dim` wide inside a
    // head, and there are `value_heads` heads.
    uint index = group.x;
    uint lane_index = lane.x;
    uint value_head = index % value_dim;
    uint head = index / value_dim;
    if (head >= value_heads) {
        return;
    }

    uint key_repeat = value_heads / key_heads;
    uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    device float* srow = state + (head * value_dim + value_head) * key_dim;

    uint value_total = value_heads * value_dim;

    if (tokens > 1 && key_dim <= GDN_STATE_REG_LIMIT * GDN_LANES) {
        float s[GDN_STATE_REG_LIMIT];
        uint i = 0;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            s[i] = srow[d];
        }
        for (uint t = 0; t < tokens; ++t) {
            device const float* base = conv + t * (2 * key_total + value_total);
            device const float* q = base + key_head * key_dim;
            device const float* k = base + key_total + key_head * key_dim;

            float decay = g[t * value_heads + head];
            float write = beta[t * value_heads + head];

            // The key projection reads the decayed row.
            float partial = 0.0f;
            i = 0;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                float value = s[i] * decay;
                s[i] = value;
                partial = fma(k[d], value, partial);
            }
            float memory = simd_sum(partial);

            // The delta writes the row, and the query projection reads it.
            float correction = (base[2 * key_total + head * value_dim + value_head] - memory) * write;
            float accumulated = 0.0f;
            i = 0;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                float value = fma(k[d], correction, s[i]);
                s[i] = value;
                accumulated = fma(value, q[d], accumulated);
            }
            float y = simd_sum(accumulated);
            if (lane_index == 0) {
                out[(t * value_heads + head) * value_dim + value_head] = y;
            }
        }
        i = 0;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            srow[d] = s[i];
        }
        return;
    }

    if (tokens == 1 && key_dim == GDN_MULTIROW_STATE_WIDTH) {
        device const float* q = conv + key_head * GDN_MULTIROW_STATE_WIDTH;
        device const float* k = conv + key_total + key_head * GDN_MULTIROW_STATE_WIDTH;
        float decay = g[head];
        float write = beta[head];

        float s0 = srow[lane_index + 0] * decay;
        float s1 = srow[lane_index + 32] * decay;
        float s2 = srow[lane_index + 64] * decay;
        float s3 = srow[lane_index + 96] * decay;

        float k0 = k[lane_index + 0];
        float k1 = k[lane_index + 32];
        float k2 = k[lane_index + 64];
        float k3 = k[lane_index + 96];

        float partial = 0.0f;
        partial = fma(k0, s0, partial);
        partial = fma(k1, s1, partial);
        partial = fma(k2, s2, partial);
        partial = fma(k3, s3, partial);
        float memory = simd_sum(partial);

        float correction = (conv[2 * key_total + head * value_dim + value_head] - memory) * write;
        s0 = fma(k0, correction, s0);
        s1 = fma(k1, correction, s1);
        s2 = fma(k2, correction, s2);
        s3 = fma(k3, correction, s3);

        srow[lane_index + 0] = s0;
        srow[lane_index + 32] = s1;
        srow[lane_index + 64] = s2;
        srow[lane_index + 96] = s3;

        float accumulated = 0.0f;
        accumulated = fma(s0, q[lane_index + 0], accumulated);
        accumulated = fma(s1, q[lane_index + 32], accumulated);
        accumulated = fma(s2, q[lane_index + 64], accumulated);
        accumulated = fma(s3, q[lane_index + 96], accumulated);
        float y = simd_sum(accumulated);
        if (lane_index == 0) {
            out[head * value_dim + value_head] = y;
        }
        return;
    }

    for (uint t = 0; t < tokens; ++t) {
        device const float* base = conv + t * (2 * key_total + value_total);
        device const float* q = base + key_head * key_dim;
        device const float* k = base + key_total + key_head * key_dim;

        float decay = g[t * value_heads + head];
        float write = beta[t * value_heads + head];

        // The key projection reads the decayed row.
        float partial = 0.0f;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES) {
            float value = srow[d] * decay;
            srow[d] = value;
            partial = fma(k[d], value, partial);
        }
        float memory = simd_sum(partial);

        // The delta writes the row, and the query projection reads it.
        float correction = (base[2 * key_total + head * value_dim + value_head] - memory) * write;
        float accumulated = 0.0f;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES) {
            float value = fma(k[d], correction, srow[d]);
            srow[d] = value;
            accumulated = fma(value, q[d], accumulated);
        }
        float y = simd_sum(accumulated);
        if (lane_index == 0) {
            out[(t * value_heads + head) * value_dim + value_head] = y;
        }
    }
}

// The gated output norm: SiLU(gate) * rmsnorm(out, weight).
//
// The reference normalizes each head over its own `value_dim`, not over the
// whole flattened row, and its weight is one vector per head dimension. The
// reduction and the weight index therefore both step by head; taking the mean
// over the whole row would read past a `value_dim`-wide weight.
//
// # The grid says how the heads are spread
//
// A grid of (token, heads) gives each head its own lane: the head's sum of
// squares and the head's write are that lane's own work, and the heads' sums
// are independent of each other. A grid of (token, one) gives the token's lane
// the whole row, and the lane walks the heads.
//
// Both mappings compute the same thing in the same order, so they agree bit
// for bit, and the second is the shape the pin compares the first against.
//
// # Why the grid matters
//
// The decode runs one token. The serial mapping is then one lane for the whole
// row, and the row's heads are one lane's serial sums: sixteen sums, one
// after another, each waiting on its own loads. The per-head mapping gives
// the device one lane per head, and the row's sums are then sixteen
// independent chains the device interleaves.
inline void gdn_norm_gate_head(device const float* xrow,
                               device const float* grow,
                               device float* orow,
                               device const float* weight,
                               uint head,
                               uint value_dim,
                               float eps) {
    device const float* xh = xrow + head * value_dim;
    device const float* gh = grow + head * value_dim;
    device float* oh = orow + head * value_dim;
    if ((value_dim & 3u) == 0u) {
        device const float4* xv = reinterpret_cast<device const float4*>(xh);
        device const float4* gv = reinterpret_cast<device const float4*>(gh);
        device const float4* wv = reinterpret_cast<device const float4*>(weight);
        device float4* ov = reinterpret_cast<device float4*>(oh);
        float total = 0.0f;
        uint quads = value_dim >> 2;
        for (uint q = 0; q < quads; ++q) {
            float4 v = xv[q];
            total = fma(v.x, v.x, total);
            total = fma(v.y, v.y, total);
            total = fma(v.z, v.z, total);
            total = fma(v.w, v.w, total);
        }
        float scale = rsqrt(total / float(value_dim) + eps);
        for (uint q = 0; q < quads; ++q) {
            float4 x4 = xv[q];
            float4 g4 = gv[q];
            float4 w4 = wv[q];
            ov[q] = float4(
                (g4.x / (1.0f + exp(-g4.x))) * (x4.x * scale * w4.x),
                (g4.y / (1.0f + exp(-g4.y))) * (x4.y * scale * w4.y),
                (g4.z / (1.0f + exp(-g4.z))) * (x4.z * scale * w4.z),
                (g4.w / (1.0f + exp(-g4.w))) * (x4.w * scale * w4.w)
            );
        }
        return;
    }
    float total = 0.0f;
    for (uint i = 0; i < value_dim; ++i) {
        float v = xh[i];
        total = fma(v, v, total);
    }
    float scale = rsqrt(total / float(value_dim) + eps);
    for (uint i = 0; i < value_dim; ++i) {
        float g = gh[i];
        oh[i] = (g / (1.0f + exp(-g))) * (xh[i] * scale * weight[i]);
    }
}

kernel void gdn_norm_gate(device const float* x [[buffer(0)]],    // [tokens, heads, value_dim]
                          device const float* gate [[buffer(1)]], // [tokens, heads, value_dim]
                          device const float* weight [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant uint3& cfg [[buffer(4)]],      // (tokens, heads, value_dim)
                          constant float& eps [[buffer(5)]],
                          uint2 position [[thread_position_in_grid]],   // (token, head)
                          uint2 threads [[threads_per_grid]]) {        // (one, heads)
    uint heads = cfg.y;
    uint value_dim = cfg.z;
    uint token = position.x;
    if (token >= cfg.x) {
        return;
    }
    uint width = heads * value_dim;
    device const float* xrow = x + token * width;
    device const float* grow = gate + token * width;
    device float* orow = out + token * width;

    // The grid's shape says which mapping runs: one head in the grid is the
    // serial mapping, and more than one is the per-head mapping.
    if (threads.y == 1) {
        for (uint h = 0; h < heads; ++h) {
            gdn_norm_gate_head(xrow, grow, orow, weight, h, value_dim, eps);
        }
        return;
    }
    uint head = position.y;
    if (head >= heads) {
        return;
    }
    gdn_norm_gate_head(xrow, grow, orow, weight, head, value_dim, eps);
}

// Fused `SiLU(gate) * rmsnorm(x, weight)` writing directly to a tile-padded FP16
// activation buffer `[padded_rows, heads * value_dim]` (zero-padding rows
// `[tokens .. padded_rows)`). Eliminates `scratch.gated` FP32 traffic and `f32_to_f16`.
kernel void gdn_norm_gate_to_f16(device const float* x [[buffer(0)]],
                                 device const float* gate [[buffer(1)]],
                                 device const float* weight [[buffer(2)]],
                                 device half* out [[buffer(3)]],
                                 constant uint4& cfg [[buffer(4)]], // (tokens, heads, value_dim, padded_rows)
                                 constant float& eps [[buffer(5)]],
                                 uint2 position [[thread_position_in_grid]]) {
    const uint tokens = cfg.x;
    const uint heads = cfg.y;
    const uint value_dim = cfg.z;
    const uint padded_rows = cfg.w;
    const uint token = position.x;
    const uint head = position.y;
    if (token >= padded_rows || head >= heads) {
        return;
    }
    const ulong width = ulong(heads) * ulong(value_dim);
    device half* oh = out + ulong(token) * width + ulong(head) * ulong(value_dim);
    if (token >= tokens) {
        if ((value_dim & 3u) == 0u) {
            device half4* ov = reinterpret_cast<device half4*>(oh);
            const uint quads = value_dim >> 2u;
            for (uint q = 0u; q < quads; ++q) {
                ov[q] = half4(0.0h);
            }
        } else {
            for (uint i = 0u; i < value_dim; ++i) {
                oh[i] = half(0.0h);
            }
        }
        return;
    }
    device const float* xh = x + ulong(token) * width + ulong(head) * ulong(value_dim);
    device const float* gh = gate + ulong(token) * width + ulong(head) * ulong(value_dim);
    if ((value_dim & 3u) == 0u) {
        device const float4* xv = reinterpret_cast<device const float4*>(xh);
        device const float4* gv = reinterpret_cast<device const float4*>(gh);
        device const float4* wv = reinterpret_cast<device const float4*>(weight);
        device half4* ov = reinterpret_cast<device half4*>(oh);
        float total = 0.0f;
        const uint quads = value_dim >> 2u;
        for (uint q = 0u; q < quads; ++q) {
            const float4 v = xv[q];
            total = fma(v.x, v.x, total);
            total = fma(v.y, v.y, total);
            total = fma(v.z, v.z, total);
            total = fma(v.w, v.w, total);
        }
        const float scale = rsqrt(total / float(value_dim) + eps);
        for (uint q = 0u; q < quads; ++q) {
            const float4 x4 = xv[q];
            const float4 g4 = gv[q];
            const float4 w4 = wv[q];
            const float4 res = (g4 / (1.0f + exp(-g4))) * (x4 * scale * w4);
            ov[q] = half4(clamp(res, float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }
    float total = 0.0f;
    for (uint i = 0u; i < value_dim; ++i) {
        const float v = xh[i];
        total = fma(v, v, total);
    }
    const float scale = rsqrt(total / float(value_dim) + eps);
    for (uint i = 0u; i < value_dim; ++i) {
        const float g = gh[i];
        const float res = (g / (1.0f + exp(-g))) * (xh[i] * scale * weight[i]);
        oh[i] = half(clamp(res, -65504.0f, 65504.0f));
    }
}

// Device-side f32 buffer copy inside the gated-delta family so saving a
// speculative verify block's pending recurrence inputs stays in one compute
// encoder without splitting attribution families.
kernel void gdn_copy_f32(device const float* src [[buffer(0)]],
                         device float* dst [[buffer(1)]],
                         constant uint& count [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
    uint base = index * 4u;
    if (base + 4u <= count) {
        *reinterpret_cast<device float4*>(dst + base) =
            *reinterpret_cast<device const float4*>(src + base);
        return;
    }
    for (uint i = base; i < count && i < base + 4u; ++i) {
        dst[i] = src[i];
    }
}

/// Bit-exact IEEE round-to-nearest-even `f32 -> bf16` copy for GDN state
/// checkpointing (halves checkpoint storage and eliminates CPU conversion).
inline ushort gdn_f32_to_bf16_bits(float v) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | uint((bits & 0x007FFFFFu) != 0u));
    }
    const uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

kernel void gdn_copy_f32_to_bf16(device const float* src [[buffer(0)]],
                                 device ushort* dst [[buffer(1)]],
                                 constant uint& count [[buffer(2)]],
                                 uint index [[thread_position_in_grid]]) {
    const uint base = index * 4u;
    if (base + 4u <= count) {
        const float4 v = *reinterpret_cast<device const float4*>(src + base);
        *reinterpret_cast<device ushort4*>(dst + base) = ushort4(
            gdn_f32_to_bf16_bits(v.x),
            gdn_f32_to_bf16_bits(v.y),
            gdn_f32_to_bf16_bits(v.z),
            gdn_f32_to_bf16_bits(v.w));
        return;
    }
    for (uint i = base; i < count && i < base + 4u; ++i) {
        dst[i] = gdn_f32_to_bf16_bits(src[i]);
    }
}

// Deferred-commit depthwise causal convolution with SiLU for speculative
// verification.
//
// First advances `(s0, s1, s2)` across `pending_tokens` surviving rows from the
// previous verify round and writes the committed `[3, conv_dim]` state once
// when `pending_tokens > 0`. Then evaluates `tokens` candidate rows into `out`
// in registers without overwriting the committed state in memory. When
// `tokens == 0`, performs a commit-only flush of `pending_tokens`.
kernel void conv1d_silu_deferred(device const float* pending_qkv [[buffer(0)]], // [pending_tokens, conv_dim]
                                 device const float* qkv [[buffer(1)]],         // [tokens, conv_dim]
                                 device const ushort* weight [[buffer(2)]],     // [conv_dim, 4] bfloat16
                                 device float* out [[buffer(3)]],               // [tokens, conv_dim]
                                 device float* state [[buffer(4)]],             // [3, conv_dim]
                                 constant uint3& cfg [[buffer(5)]],             // (pending_tokens, tokens, channels)
                                 uint channel [[thread_position_in_grid]]) {
    uint pending_tokens = cfg.x;
    uint tokens = cfg.y;
    uint channels = cfg.z;
    if (channel >= channels) {
        return;
    }

    float s0 = state[0 * channels + channel];
    float s1 = state[1 * channels + channel];
    float s2 = state[2 * channels + channel];

    if (pending_tokens > 0u) {
        for (uint t = 0; t < pending_tokens; ++t) {
            float x3 = pending_qkv[t * channels + channel];
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
        state[0 * channels + channel] = s0;
        state[1 * channels + channel] = s1;
        state[2 * channels + channel] = s2;
    }

    if (tokens == 0u) {
        return;
    }

    float w0 = gdn_bf16_to_f32(weight[channel * 4 + 0]);
    float w1 = gdn_bf16_to_f32(weight[channel * 4 + 1]);
    float w2 = gdn_bf16_to_f32(weight[channel * 4 + 2]);
    float w3 = gdn_bf16_to_f32(weight[channel * 4 + 3]);

    for (uint t = 0; t < tokens; ++t) {
        float x3 = qkv[t * channels + channel];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        out[t * channels + channel] = acc / (1.0f + exp(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
}

// Deferred-commit gated delta recurrence for speculative verification.
//
// Reads committed `state` once into registers, folds `pending_tokens` surviving
// rows from the previous round and writes the committed state back once (when
// `pending_tokens > 0`), then walks `tokens` candidate rows in those same
// registers writing `out` without modifying `state` in memory. Uses the exact
// same lane ownership, decay order, `fma` chains, and `simd_sum` reductions as
// `gdn_step` so outputs and committed state match sequential `gdn_step` bit for
// bit. When `tokens == 0`, performs a commit-only flush of `pending_tokens`.
kernel void gdn_step_deferred(device const float* pending_conv [[buffer(0)]], // [pending_tokens, q | k | v]
                              device const float* pending_g [[buffer(1)]],    // [pending_tokens, value_heads]
                              device const float* pending_beta [[buffer(2)]], // [pending_tokens, value_heads]
                              device const float* conv [[buffer(3)]],         // [tokens, q | k | v]
                              device const float* g [[buffer(4)]],            // [tokens, value_heads]
                              device const float* beta [[buffer(5)]],         // [tokens, value_heads]
                              device float* state [[buffer(6)]],              // [value_heads, value_dim, key_dim]
                              device float* out [[buffer(7)]],                // [tokens, value_heads, value_dim]
                              constant uint4& cfg [[buffer(8)]],              // (tokens, value_heads, key_dim, value_dim)
                              constant uint4& cfg2 [[buffer(9)]],             // (key_heads, pending_tokens, value_dim, key_total)
                              uint2 group [[threadgroup_position_in_grid]],
                              uint2 lane [[thread_position_in_threadgroup]],
                              uint2 tpg [[threads_per_threadgroup]]) {
    uint tokens = cfg.x;
    uint value_heads = cfg.y;
    uint key_dim = cfg.z;
    uint value_dim = cfg.w;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    uint pending_tokens = cfg2.y;
    uint key_total = cfg2.w;
    if (key_heads == 0u || value_heads % key_heads != 0u) {
        return;
    }

    if (tpg.x == GDN_MULTIROW_SIMDGROUPS * GDN_LANES
        && key_dim == GDN_MULTIROW_STATE_WIDTH
        && value_dim % GDN_MULTIROW_ROWS_PER_GROUP == 0) {
        uint sg = lane.x / GDN_LANES;
        uint l = lane.x % GDN_LANES;
        uint head = group.x;
        uint value_head =
            group.y * GDN_MULTIROW_ROWS_PER_GROUP + sg * GDN_MULTIROW_ROWS_PER_SIMDGROUP;
        if (head >= value_heads) {
            return;
        }

        uint key_repeat = value_heads / key_heads;
        uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
        uint value_total = value_heads * value_dim;
        uint row_stride = 2 * key_total + value_total;
        device float* srow0 = state + (head * value_dim + value_head + 0) * key_dim;
        device float* srow1 = state + (head * value_dim + value_head + 1) * key_dim;
        device float* srow2 = state + (head * value_dim + value_head + 2) * key_dim;
        device float* srow3 = state + (head * value_dim + value_head + 3) * key_dim;

        float s0_0 = srow0[l + 0], s0_1 = srow0[l + 32], s0_2 = srow0[l + 64], s0_3 = srow0[l + 96];
        float s1_0 = srow1[l + 0], s1_1 = srow1[l + 32], s1_2 = srow1[l + 64], s1_3 = srow1[l + 96];
        float s2_0 = srow2[l + 0], s2_1 = srow2[l + 32], s2_2 = srow2[l + 64], s2_3 = srow2[l + 96];
        float s3_0 = srow3[l + 0], s3_1 = srow3[l + 32], s3_2 = srow3[l + 64], s3_3 = srow3[l + 96];

        if (pending_tokens > 0u) {
            for (uint t = 0; t < pending_tokens; ++t) {
                device const float* base = pending_conv + t * row_stride;
                device const float* k = base + key_total + key_head * key_dim;
                float k0 = k[l + 0], k1 = k[l + 32], k2 = k[l + 64], k3 = k[l + 96];
                float decay = pending_g[t * value_heads + head];
                float write = pending_beta[t * value_heads + head];

                float p0 = 0.0f;
                s0_0 *= decay; p0 = fma(k0, s0_0, p0);
                s0_1 *= decay; p0 = fma(k1, s0_1, p0);
                s0_2 *= decay; p0 = fma(k2, s0_2, p0);
                s0_3 *= decay; p0 = fma(k3, s0_3, p0);
                float p1 = 0.0f;
                s1_0 *= decay; p1 = fma(k0, s1_0, p1);
                s1_1 *= decay; p1 = fma(k1, s1_1, p1);
                s1_2 *= decay; p1 = fma(k2, s1_2, p1);
                s1_3 *= decay; p1 = fma(k3, s1_3, p1);
                float p2 = 0.0f;
                s2_0 *= decay; p2 = fma(k0, s2_0, p2);
                s2_1 *= decay; p2 = fma(k1, s2_1, p2);
                s2_2 *= decay; p2 = fma(k2, s2_2, p2);
                s2_3 *= decay; p2 = fma(k3, s2_3, p2);
                float p3 = 0.0f;
                s3_0 *= decay; p3 = fma(k0, s3_0, p3);
                s3_1 *= decay; p3 = fma(k1, s3_1, p3);
                s3_2 *= decay; p3 = fma(k2, s3_2, p3);
                s3_3 *= decay; p3 = fma(k3, s3_3, p3);
                float memory0 = simd_sum(p0);
                float memory1 = simd_sum(p1);
                float memory2 = simd_sum(p2);
                float memory3 = simd_sum(p3);

                float4 v4 =
                    *reinterpret_cast<const device float4*>(base + 2 * key_total
                                                            + head * value_dim + value_head);
                float c0 = (v4.x - memory0) * write;
                float c1 = (v4.y - memory1) * write;
                float c2 = (v4.z - memory2) * write;
                float c3 = (v4.w - memory3) * write;

                s0_0 = fma(k0, c0, s0_0);
                s0_1 = fma(k1, c0, s0_1);
                s0_2 = fma(k2, c0, s0_2);
                s0_3 = fma(k3, c0, s0_3);
                s1_0 = fma(k0, c1, s1_0);
                s1_1 = fma(k1, c1, s1_1);
                s1_2 = fma(k2, c1, s1_2);
                s1_3 = fma(k3, c1, s1_3);
                s2_0 = fma(k0, c2, s2_0);
                s2_1 = fma(k1, c2, s2_1);
                s2_2 = fma(k2, c2, s2_2);
                s2_3 = fma(k3, c2, s2_3);
                s3_0 = fma(k0, c3, s3_0);
                s3_1 = fma(k1, c3, s3_1);
                s3_2 = fma(k2, c3, s3_2);
                s3_3 = fma(k3, c3, s3_3);
            }

            srow0[l + 0] = s0_0; srow0[l + 32] = s0_1; srow0[l + 64] = s0_2; srow0[l + 96] = s0_3;
            srow1[l + 0] = s1_0; srow1[l + 32] = s1_1; srow1[l + 64] = s1_2; srow1[l + 96] = s1_3;
            srow2[l + 0] = s2_0; srow2[l + 32] = s2_1; srow2[l + 64] = s2_2; srow2[l + 96] = s2_3;
            srow3[l + 0] = s3_0; srow3[l + 32] = s3_1; srow3[l + 64] = s3_2; srow3[l + 96] = s3_3;
        }

        for (uint t = 0; t < tokens; ++t) {
            device const float* base = conv + t * row_stride;
            device const float* q = base + key_head * key_dim;
            device const float* k = base + key_total + key_head * key_dim;

            float q0 = q[l + 0], q1 = q[l + 32], q2 = q[l + 64], q3 = q[l + 96];
            float k0 = k[l + 0], k1 = k[l + 32], k2 = k[l + 64], k3 = k[l + 96];
            float decay = g[t * value_heads + head];
            float write = beta[t * value_heads + head];

            float p0 = 0.0f;
            s0_0 *= decay; p0 = fma(k0, s0_0, p0);
            s0_1 *= decay; p0 = fma(k1, s0_1, p0);
            s0_2 *= decay; p0 = fma(k2, s0_2, p0);
            s0_3 *= decay; p0 = fma(k3, s0_3, p0);
            float p1 = 0.0f;
            s1_0 *= decay; p1 = fma(k0, s1_0, p1);
            s1_1 *= decay; p1 = fma(k1, s1_1, p1);
            s1_2 *= decay; p1 = fma(k2, s1_2, p1);
            s1_3 *= decay; p1 = fma(k3, s1_3, p1);
            float p2 = 0.0f;
            s2_0 *= decay; p2 = fma(k0, s2_0, p2);
            s2_1 *= decay; p2 = fma(k1, s2_1, p2);
            s2_2 *= decay; p2 = fma(k2, s2_2, p2);
            s2_3 *= decay; p2 = fma(k3, s2_3, p2);
            float p3 = 0.0f;
            s3_0 *= decay; p3 = fma(k0, s3_0, p3);
            s3_1 *= decay; p3 = fma(k1, s3_1, p3);
            s3_2 *= decay; p3 = fma(k2, s3_2, p3);
            s3_3 *= decay; p3 = fma(k3, s3_3, p3);
            float memory0 = simd_sum(p0);
            float memory1 = simd_sum(p1);
            float memory2 = simd_sum(p2);
            float memory3 = simd_sum(p3);

            float4 v4 =
                *reinterpret_cast<const device float4*>(base + 2 * key_total
                                                        + head * value_dim + value_head);
            float c0 = (v4.x - memory0) * write;
            float c1 = (v4.y - memory1) * write;
            float c2 = (v4.z - memory2) * write;
            float c3 = (v4.w - memory3) * write;

            float a0 = 0.0f;
            s0_0 = fma(k0, c0, s0_0); a0 = fma(s0_0, q0, a0);
            s0_1 = fma(k1, c0, s0_1); a0 = fma(s0_1, q1, a0);
            s0_2 = fma(k2, c0, s0_2); a0 = fma(s0_2, q2, a0);
            s0_3 = fma(k3, c0, s0_3); a0 = fma(s0_3, q3, a0);
            float a1 = 0.0f;
            s1_0 = fma(k0, c1, s1_0); a1 = fma(s1_0, q0, a1);
            s1_1 = fma(k1, c1, s1_1); a1 = fma(s1_1, q1, a1);
            s1_2 = fma(k2, c1, s1_2); a1 = fma(s1_2, q2, a1);
            s1_3 = fma(k3, c1, s1_3); a1 = fma(s1_3, q3, a1);
            float a2 = 0.0f;
            s2_0 = fma(k0, c2, s2_0); a2 = fma(s2_0, q0, a2);
            s2_1 = fma(k1, c2, s2_1); a2 = fma(s2_1, q1, a2);
            s2_2 = fma(k2, c2, s2_2); a2 = fma(s2_2, q2, a2);
            s2_3 = fma(k3, c2, s2_3); a2 = fma(s2_3, q3, a2);
            float a3 = 0.0f;
            s3_0 = fma(k0, c3, s3_0); a3 = fma(s3_0, q0, a3);
            s3_1 = fma(k1, c3, s3_1); a3 = fma(s3_1, q1, a3);
            s3_2 = fma(k2, c3, s3_2); a3 = fma(s3_2, q2, a3);
            s3_3 = fma(k3, c3, s3_3); a3 = fma(s3_3, q3, a3);
            float4 y4 = float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
            *reinterpret_cast<device float4*>(out + (t * value_heads + head) * value_dim
                                              + value_head) = y4;
        }
        return;
    }

    uint index = group.x;
    uint lane_index = lane.x;
    uint value_head = index % value_dim;
    uint head = index / value_dim;
    if (head >= value_heads || key_dim > GDN_STATE_REG_LIMIT * GDN_LANES) {
        return;
    }

    uint key_repeat = value_heads / key_heads;
    uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    device float* srow = state + (head * value_dim + value_head) * key_dim;
    uint value_total = value_heads * value_dim;
    uint row_stride = 2 * key_total + value_total;

    float s[GDN_STATE_REG_LIMIT];
    uint i = 0;
    for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
        s[i] = srow[d];
    }

    if (pending_tokens > 0u) {
        for (uint t = 0; t < pending_tokens; ++t) {
            device const float* base = pending_conv + t * row_stride;
            device const float* k = base + key_total + key_head * key_dim;
            float decay = pending_g[t * value_heads + head];
            float write = pending_beta[t * value_heads + head];

            float partial = 0.0f;
            i = 0;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                float value = s[i] * decay;
                s[i] = value;
                partial = fma(k[d], value, partial);
            }
            float memory = simd_sum(partial);
            float correction = (base[2 * key_total + head * value_dim + value_head] - memory) * write;
            i = 0;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                s[i] = fma(k[d], correction, s[i]);
            }
        }
        i = 0;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            srow[d] = s[i];
        }
    }

    for (uint t = 0; t < tokens; ++t) {
        device const float* base = conv + t * row_stride;
        device const float* q = base + key_head * key_dim;
        device const float* k = base + key_total + key_head * key_dim;

        float decay = g[t * value_heads + head];
        float write = beta[t * value_heads + head];

        float partial = 0.0f;
        i = 0;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            float value = s[i] * decay;
            s[i] = value;
            partial = fma(k[d], value, partial);
        }
        float memory = simd_sum(partial);

        float correction = (base[2 * key_total + head * value_dim + value_head] - memory) * write;
        float accumulated = 0.0f;
        i = 0;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            float value = fma(k[d], correction, s[i]);
            s[i] = value;
            accumulated = fma(value, q[d], accumulated);
        }
        float y = simd_sum(accumulated);
        if (lane_index == 0) {
            out[(t * value_heads + head) * value_dim + value_head] = y;
        }
    }
}

// ---------------------------------------------------------------------------
// Equal-width best-first tree verification kernels (deferred commit, FP32)
// ---------------------------------------------------------------------------

// Maximum tree verify width supported by `gdn_step_tree_deferred`.
//
// `NR = 2` value rows per threadgroup x `W_MAX = 8` tree nodes x `Dk = 128`
// floats = `4096` floats = `16 KiB` of threadgroup SRAM, staying within
// Apple Silicon's 16 KiB occupancy budget while also serving the generic
// single-row fallback up to `Dk = 256` (`1 * 16 * 256 = 4096` floats).
constant uint GDN_TREE_MAX_WIDTH = 16;
constant uint GDN_TREE_MULTIROW_SIMDGROUPS = 2;
constant uint GDN_TREE_MULTIROW_LANES = GDN_TREE_MULTIROW_SIMDGROUPS * GDN_LANES;

inline float gdn_conv_tree_tap(int idx,
                               float s0,
                               float s1,
                               float s2,
                               device const float* qkv,
                               uint channel,
                               uint channels) {
    if (idx < 0) {
        return 0.0f;
    }
    if (idx == 0) {
        return s0;
    }
    if (idx == 1) {
        return s1;
    }
    if (idx == 2) {
        return s2;
    }
    return qkv[ulong(uint(idx - 3)) * channels + channel];
}

// Deferred-commit tree depthwise causal convolution with SiLU (kernel width 4).
//
// Phase 1 advances `(s0, s1, s2)` across `pending_tokens` accepted sequential
// rows from the previous round and writes the committed `[3, channels]` state
// once when `pending_tokens > 0` (identical to `conv1d_silu_deferred`).
//
// Phase 2 evaluates each tree row `r in 0..tokens` by gathering its 4 taps
// from `[base_conv_state (0..2) || qkv (3..3+tokens-1)]` using
// `conv_idx[r * 4 + j]`, writing `out[r, channel]` without modifying `state`.
// When `tokens == 0`, performs a commit-only flush of `pending_tokens`.
//
// Bit-identical to `conv1d_silu_deferred` whenever `conv_idx` describes a
// linear chain (`DraftTree::is_chain()`).
kernel void conv1d_silu_tree_deferred(
    device const float* pending_qkv [[buffer(0)]], // [pending_tokens, channels]
    device const float* qkv [[buffer(1)]],         // [tokens, channels]
    device const ushort* weight [[buffer(2)]],     // [channels, 4] bfloat16
    device const int* conv_idx [[buffer(3)]],      // [tokens, 4] gather indices
    device float* out [[buffer(4)]],               // [tokens, channels]
    device float* state [[buffer(5)]],             // [3, channels]
    constant uint3& cfg [[buffer(6)]],             // (pending_tokens, tokens, channels)
    uint channel [[thread_position_in_grid]]) {
    uint pending_tokens = cfg.x;
    uint tokens = cfg.y;
    uint channels = cfg.z;
    if (channel >= channels) {
        return;
    }

    float s0 = state[0 * channels + channel];
    float s1 = state[1 * channels + channel];
    float s2 = state[2 * channels + channel];

    if (pending_tokens > 0u) {
        for (uint t = 0u; t < pending_tokens; ++t) {
            float x3 = pending_qkv[ulong(t) * channels + channel];
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
        state[0 * channels + channel] = s0;
        state[1 * channels + channel] = s1;
        state[2 * channels + channel] = s2;
    }

    if (tokens == 0u) {
        return;
    }

    float w0 = gdn_bf16_to_f32(weight[channel * 4u + 0u]);
    float w1 = gdn_bf16_to_f32(weight[channel * 4u + 1u]);
    float w2 = gdn_bf16_to_f32(weight[channel * 4u + 2u]);
    float w3 = gdn_bf16_to_f32(weight[channel * 4u + 3u]);

    for (uint r = 0u; r < tokens; ++r) {
        device const int* taps = conv_idx + ulong(r) * 4u;
        float t0 = gdn_conv_tree_tap(taps[0], s0, s1, s2, qkv, channel, channels);
        float t1 = gdn_conv_tree_tap(taps[1], s0, s1, s2, qkv, channel, channels);
        float t2 = gdn_conv_tree_tap(taps[2], s0, s1, s2, qkv, channel, channels);
        float t3 = gdn_conv_tree_tap(taps[3], s0, s1, s2, qkv, channel, channels);
        float acc = w0 * t0 + w1 * t1 + w2 * t2 + w3 * t3;
        out[ulong(r) * channels + channel] = acc / (1.0f + exp(-acc));
    }
}

// Deferred-commit tree gated delta recurrence (FP32 state arithmetic).
//
// Phase 1 folds `pending_tokens` accepted sequential rows from the previous
// round in FP32 registers and writes the updated base `state` once when
// `pending_tokens > 0`.
//
// Phase 2 walks `tokens <= GDN_TREE_MAX_WIDTH` tree nodes in topological order
// using `parent[t]` (`parent[0] = -1`, `0 <= parent[t] < t`). Each lane only
// reads and writes its own strided columns (`l + 0, l + 32, l + 64, l + 96`)
// inside `threadgroup float st`, so no threadgroup barriers are required.
//
// Fast path (`tpg.x == 64`, `key_dim == 128`, `value_dim % 2 == 0`):
//   dispatch `(value_heads, value_dim / 2, 64)` — 2 value rows per threadgroup
//   (`NR = 2`, 8 KiB TG SRAM).
// Fallback path (`tpg.x == 32`, `key_dim <= 256`):
//   dispatch `(value_heads * value_dim, 1, 32)` — 1 value row per threadgroup.
//
// Bit-compatible with `gdn_step_deferred` when `parent == [-1, 0, 1, ..., W-2]`.
template <uint MAX_W>
inline void gdn_step_tree_deferred_impl(
    device const float* pending_conv,
    device const float* pending_g,
    device const float* pending_beta,
    device const float* conv,
    device const float* g,
    device const float* beta,
    device const int* parent,
    device float* state,
    device float* out,
    constant uint4& cfg,
    constant uint4& cfg2,
    threadgroup float* st,
    uint2 group,
    uint2 lane,
    uint2 tpg) {
    uint tokens = cfg.x;
    uint value_heads = cfg.y;
    uint key_dim = cfg.z;
    uint value_dim = cfg.w;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    uint pending_tokens = cfg2.y;
    uint key_total = cfg2.w;
    if (key_heads == 0u || value_heads % key_heads != 0u || tokens > MAX_W) {
        return;
    }

    if (tpg.x == GDN_TREE_MULTIROW_LANES
        && key_dim == GDN_MULTIROW_STATE_WIDTH
        && value_dim % GDN_TREE_MULTIROW_SIMDGROUPS == 0u) {
        uint sg = lane.x / GDN_LANES;
        uint l = lane.x % GDN_LANES;
        uint head = group.x;
        uint value_head = group.y * GDN_TREE_MULTIROW_SIMDGROUPS + sg;
        if (head >= value_heads || value_head >= value_dim) {
            return;
        }

        uint key_repeat = value_heads / key_heads;
        uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
        uint value_total = value_heads * value_dim;
        uint row_stride = 2u * key_total + value_total;
        device float* srow = state + (ulong(head) * value_dim + value_head) * key_dim;

        float base0 = srow[l + 0u];
        float base1 = srow[l + 32u];
        float base2 = srow[l + 64u];
        float base3 = srow[l + 96u];

        if (pending_tokens > 0u) {
            for (uint t = 0u; t < pending_tokens; ++t) {
                device const float* row_base = pending_conv + ulong(t) * row_stride;
                device const float* k = row_base + key_total + key_head * key_dim;
                float k0 = k[l + 0u];
                float k1 = k[l + 32u];
                float k2 = k[l + 64u];
                float k3 = k[l + 96u];
                float decay = pending_g[t * value_heads + head];
                float write = pending_beta[t * value_heads + head];

                float partial = 0.0f;
                base0 *= decay; partial = fma(k0, base0, partial);
                base1 *= decay; partial = fma(k1, base1, partial);
                base2 *= decay; partial = fma(k2, base2, partial);
                base3 *= decay; partial = fma(k3, base3, partial);
                float memory = simd_sum(partial);

                float v = row_base[2u * key_total + head * value_dim + value_head];
                float correction = (v - memory) * write;
                base0 = fma(k0, correction, base0);
                base1 = fma(k1, correction, base1);
                base2 = fma(k2, correction, base2);
                base3 = fma(k3, correction, base3);
            }
            srow[l + 0u] = base0;
            srow[l + 32u] = base1;
            srow[l + 64u] = base2;
            srow[l + 96u] = base3;
        }

        if (tokens == 0u) {
            return;
        }

        threadgroup float* my_st =
            st + sg * (MAX_W * GDN_MULTIROW_STATE_WIDTH);

        for (uint t = 0u; t < tokens; ++t) {
            int p = parent[t];
            float s0, s1, s2, s3;
            if (p < 0 || uint(p) >= t) {
                s0 = base0;
                s1 = base1;
                s2 = base2;
                s3 = base3;
            } else {
                threadgroup const float* sp = my_st + uint(p) * GDN_MULTIROW_STATE_WIDTH;
                s0 = sp[l + 0u];
                s1 = sp[l + 32u];
                s2 = sp[l + 64u];
                s3 = sp[l + 96u];
            }

            device const float* row_base = conv + ulong(t) * row_stride;
            device const float* q = row_base + key_head * key_dim;
            device const float* k = row_base + key_total + key_head * key_dim;
            float q0 = q[l + 0u], q1 = q[l + 32u], q2 = q[l + 64u], q3 = q[l + 96u];
            float k0 = k[l + 0u], k1 = k[l + 32u], k2 = k[l + 64u], k3 = k[l + 96u];
            float decay = g[t * value_heads + head];
            float write = beta[t * value_heads + head];

            float partial = 0.0f;
            s0 *= decay; partial = fma(k0, s0, partial);
            s1 *= decay; partial = fma(k1, s1, partial);
            s2 *= decay; partial = fma(k2, s2, partial);
            s3 *= decay; partial = fma(k3, s3, partial);
            float memory = simd_sum(partial);

            float v = row_base[2u * key_total + head * value_dim + value_head];
            float correction = (v - memory) * write;

            float accumulated = 0.0f;
            s0 = fma(k0, correction, s0); accumulated = fma(s0, q0, accumulated);
            s1 = fma(k1, correction, s1); accumulated = fma(s1, q1, accumulated);
            s2 = fma(k2, correction, s2); accumulated = fma(s2, q2, accumulated);
            s3 = fma(k3, correction, s3); accumulated = fma(s3, q3, accumulated);
            float y = simd_sum(accumulated);
            if (l == 0u) {
                out[(ulong(t) * value_heads + head) * value_dim + value_head] = y;
            }

            threadgroup float* dst_st = my_st + t * GDN_MULTIROW_STATE_WIDTH;
            dst_st[l + 0u] = s0;
            dst_st[l + 32u] = s1;
            dst_st[l + 64u] = s2;
            dst_st[l + 96u] = s3;
        }
        return;
    }

    // Generic 1-simdgroup-per-row fallback (key_dim <= 256, tokens <= 8).
    uint index = group.x;
    uint lane_index = lane.x;
    uint value_head = index % value_dim;
    uint head = index / value_dim;
    if (head >= value_heads
        || lane_index >= GDN_LANES
        || key_dim > GDN_STATE_REG_LIMIT * GDN_LANES) {
        return;
    }

    uint key_repeat = value_heads / key_heads;
    uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    device float* srow = state + (ulong(head) * value_dim + value_head) * key_dim;
    uint value_total = value_heads * value_dim;
    uint row_stride = 2u * key_total + value_total;

    float base_s[GDN_STATE_REG_LIMIT];
    uint i = 0u;
    for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
        base_s[i] = srow[d];
    }

    if (pending_tokens > 0u) {
        for (uint t = 0u; t < pending_tokens; ++t) {
            device const float* row_base = pending_conv + ulong(t) * row_stride;
            device const float* k = row_base + key_total + key_head * key_dim;
            float decay = pending_g[t * value_heads + head];
            float write = pending_beta[t * value_heads + head];

            float partial = 0.0f;
            i = 0u;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                float value = base_s[i] * decay;
                base_s[i] = value;
                partial = fma(k[d], value, partial);
            }
            float memory = simd_sum(partial);
            float correction =
                (row_base[2u * key_total + head * value_dim + value_head] - memory) * write;
            i = 0u;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                base_s[i] = fma(k[d], correction, base_s[i]);
            }
        }
        i = 0u;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            srow[d] = base_s[i];
        }
    }

    for (uint t = 0u; t < tokens; ++t) {
        int p = parent[t];
        device const float* row_base = conv + ulong(t) * row_stride;
        device const float* q = row_base + key_head * key_dim;
        device const float* k = row_base + key_total + key_head * key_dim;
        float decay = g[t * value_heads + head];
        float write = beta[t * value_heads + head];

        float cur_s[GDN_STATE_REG_LIMIT];
        float partial = 0.0f;
        i = 0u;
        if (p < 0 || uint(p) >= t) {
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                float value = base_s[i] * decay;
                cur_s[i] = value;
                partial = fma(k[d], value, partial);
            }
        } else {
            threadgroup const float* sp = st + uint(p) * key_dim;
            for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
                float value = sp[d] * decay;
                cur_s[i] = value;
                partial = fma(k[d], value, partial);
            }
        }
        float memory = simd_sum(partial);

        float correction =
            (row_base[2u * key_total + head * value_dim + value_head] - memory) * write;
        float accumulated = 0.0f;
        threadgroup float* dst_st = st + t * key_dim;
        i = 0u;
        for (uint d = lane_index; d < key_dim; d += GDN_LANES, ++i) {
            float value = fma(k[d], correction, cur_s[i]);
            dst_st[d] = value;
            accumulated = fma(value, q[d], accumulated);
        }
        float y = simd_sum(accumulated);
        if (lane_index == 0u) {
            out[(ulong(t) * value_heads + head) * value_dim + value_head] = y;
        }
    }
}

kernel void gdn_step_tree_deferred(
    device const float* pending_conv [[buffer(0)]], // [pending_tokens, q | k | v]
    device const float* pending_g [[buffer(1)]],    // [pending_tokens, value_heads]
    device const float* pending_beta [[buffer(2)]], // [pending_tokens, value_heads]
    device const float* conv [[buffer(3)]],         // [tokens, q | k | v]
    device const float* g [[buffer(4)]],            // [tokens, value_heads]
    device const float* beta [[buffer(5)]],         // [tokens, value_heads]
    device const int* parent [[buffer(6)]],         // [tokens] topological parent indices
    device float* state [[buffer(7)]],              // [value_heads, value_dim, key_dim]
    device float* out [[buffer(8)]],                // [tokens, value_heads, value_dim]
    constant uint4& cfg [[buffer(9)]],              // (tokens, value_heads, key_dim, value_dim)
    constant uint4& cfg2 [[buffer(10)]],            // (key_heads, pending_tokens, value_dim, key_total)
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    // 2 * 8 * 128 == 1 * 8 * 256 == 2048 floats (8 KiB TG SRAM for peak occupancy).
    threadgroup float st[GDN_TREE_MULTIROW_SIMDGROUPS * 8u * GDN_MULTIROW_STATE_WIDTH];
    gdn_step_tree_deferred_impl<8u>(
        pending_conv, pending_g, pending_beta, conv, g, beta, parent, state, out,
        cfg, cfg2, st, group, lane, tpg
    );
}

kernel void gdn_step_tree_deferred_w16(
    device const float* pending_conv [[buffer(0)]],
    device const float* pending_g [[buffer(1)]],
    device const float* pending_beta [[buffer(2)]],
    device const float* conv [[buffer(3)]],
    device const float* g [[buffer(4)]],
    device const float* beta [[buffer(5)]],
    device const int* parent [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint4& cfg [[buffer(9)]],
    constant uint4& cfg2 [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    // 2 * 16 * 128 == 1 * 16 * 256 == 4096 floats (16 KiB TG SRAM for wide trees W=9..=16).
    threadgroup float st[GDN_TREE_MULTIROW_SIMDGROUPS * GDN_TREE_MAX_WIDTH * GDN_MULTIROW_STATE_WIDTH];
    gdn_step_tree_deferred_impl<GDN_TREE_MAX_WIDTH>(
        pending_conv, pending_g, pending_beta, conv, g, beta, parent, state, out,
        cfg, cfg2, st, group, lane, tpg
    );
}

inline void gdn_copy_quad_row(device const float* src,
                              device float* dst,
                              uint src_row,
                              uint dst_row,
                              uint col,
                              uint stride) {
    if (col >= stride) {
        return;
    }
    if (src == dst && src_row == dst_row) {
        return;
    }
    ulong src_base = ulong(src_row) * stride + col;
    ulong dst_base = ulong(dst_row) * stride + col;
    if ((stride & 3u) == 0u) {
        *reinterpret_cast<device float4*>(dst + dst_base) =
            *reinterpret_cast<device const float4*>(src + src_base);
        return;
    }
    for (uint i = 0u; i < 4u && (col + i) < stride; ++i) {
        dst[dst_base + i] = src[src_base + i];
    }
}

// Compact `accepted_count` accepted tree rows selected by `row_indices` from a
// `[W, stride]` staging buffer into a sequential `[accepted_count, stride]`
// pending buffer using coalesced float4 column traffic.
//
// Dispatch 1D grid of `ceil(stride / 4)` threads. Because each thread owns one
// 4-float column and walks `dst_row = 0..accepted_count` sequentially, this
// kernel is race-free both out-of-place (`src != dst`) and in-place
// (`src == dst`) for any strictly increasing `row_indices` (such as any root
// path in a topologically ordered `DraftTree`).
kernel void gdn_gather_rows_f32(
    device const float* src [[buffer(0)]],       // [W, stride]
    device float* dst [[buffer(1)]],             // [accepted_count, stride]
    device const int* row_indices [[buffer(2)]], // [accepted_count]
    constant uint2& cfg [[buffer(3)]],           // (accepted_count, stride)
    uint index [[thread_position_in_grid]]) {
    uint accepted_count = cfg.x;
    uint stride = cfg.y;
    uint col = index << 2;
    if (accepted_count == 0u || col >= stride) {
        return;
    }
    for (uint dst_row = 0u; dst_row < accepted_count; ++dst_row) {
        int src_row_i = row_indices[dst_row];
        if (src_row_i < 0) {
            continue;
        }
        gdn_copy_quad_row(src, dst, uint(src_row_i), dst_row, col, stride);
    }
}

// Fused 1-dispatch compaction of all four deferred GDN pending buffers
// `(conv_in, conv_out, g, beta)` for one GDN layer.
//
// Dispatch 1D grid of `ceil(max(conv_dim, v_heads) / 4)` threads. Each thread
// owns one 4-float column across all four buffers and walks
// `dst_row = 0..accepted_count` sequentially, so compaction costs a single
// dispatch per GDN layer and is race-free both out-of-place (`src != dst`) and
// in-place (`src == dst`) for strictly increasing `row_indices`.
kernel void gdn_compact_tree_pending(
    device const float* src_conv_in [[buffer(0)]],  // [W, conv_dim]
    device float* dst_conv_in [[buffer(1)]],        // [accepted_count, conv_dim]
    device const float* src_conv_out [[buffer(2)]], // [W, conv_dim]
    device float* dst_conv_out [[buffer(3)]],       // [accepted_count, conv_dim]
    device const float* src_g [[buffer(4)]],        // [W, v_heads]
    device float* dst_g [[buffer(5)]],              // [accepted_count, v_heads]
    device const float* src_beta [[buffer(6)]],     // [W, v_heads]
    device float* dst_beta [[buffer(7)]],           // [accepted_count, v_heads]
    device const int* row_indices [[buffer(8)]],    // [accepted_count]
    constant uint3& cfg [[buffer(9)]],              // (accepted_count, conv_dim, v_heads)
    uint index [[thread_position_in_grid]]) {
    uint accepted_count = cfg.x;
    uint conv_dim = cfg.y;
    uint v_heads = cfg.z;
    uint col = index << 2;
    uint max_stride = max(conv_dim, v_heads);
    if (accepted_count == 0u || col >= max_stride) {
        return;
    }
    for (uint dst_row = 0u; dst_row < accepted_count; ++dst_row) {
        int src_row_i = row_indices[dst_row];
        if (src_row_i < 0) {
            continue;
        }
        uint src_row = uint(src_row_i);
        gdn_copy_quad_row(src_conv_in, dst_conv_in, src_row, dst_row, col, conv_dim);
        gdn_copy_quad_row(src_conv_out, dst_conv_out, src_row, dst_row, col, conv_dim);
        gdn_copy_quad_row(src_g, dst_g, src_row, dst_row, col, v_heads);
        gdn_copy_quad_row(src_beta, dst_beta, src_row, dst_row, col, v_heads);
    }
}

// ---------------------------------------------------------------------------
// Exact FP32 WY-chunked parallel GDN prefill (`C = 32` and `C = 64`)
// ---------------------------------------------------------------------------
//
// Reformulates `C` consecutive rank-1 gated delta state updates into a 2-stage
// `8x8`-blocked, named-register FP32 `simdgroup_matrix<float, 8, 8>` pipeline
// across every Apple7-Apple10+ GPU (zero Metal 4 TensorOps dependency):
//
// 1. `gdn_wy_prep_c32` / `gdn_wy_prep_c64` (grid `(key_heads, num_chunks)`):
//    - Computes `Q @ K^T` and `K @ K^T` once per GQA `key_head` using explicitly
//      named `simdgroup_matrix` accumulators (avoiding Metal 4 `-O2` `alloca`
//      stack spills on array-indexed `simdgroup_matrix` variables).
//    - Converts multiplicative gate `alpha = g[t, h]` in `[0, 1]` to log-decay
//      `g_log <= 0` (`alpha > 0 ? log(alpha) : -104.0f`, where `exp(-104) == 0`
//      in IEEE-754 FP32 so `g_cum[i] - g_cum[j]` never produces `NaN`).
//    - Inverts `T = (I + A)^{-1}` in-place in conflict-free SRAM (`M_STRIDE = C + 4`)
//      and emits `8x8`-blocked `wy_w`, pre-transposed `wy_k` (`K_decay^T`),
//      `wy_q` (`Q_scaled`), `wy_u`, causal `wy_m`, and `wy_decay = exp(g_cum[C-1])`.
//
// 2. `gdn_wy_scan_c32` / `gdn_wy_scan_c64` (grid `(value_heads, ceil(value_dim / 32))`):
//    - Holds `st0..st15`, `u0..u{NT_C-1}`, and `o0..o{NT_C-1}` in explicitly named
//      FP32 `simdgroup_matrix<float, 8, 8>` registers (zero `alloca` stack spills,
//      zero `threadgroup_barrier`s across the entire chunk scan).
//    - Per chunk: fuses `U_new = U - W @ S_prev^T` and `O_inter = Q_scaled @ S_prev^T`
//      in one pass over `st0..st15`, accumulates `O = O_inter + M @ U_new`, stores `O`
//      directly via `simdgroup_store`, and updates `S^T = chunk_decay * S^T + K_decay^T @ U_new`.

constant uint GDN_WY_THREADS = 128u;
constant uint GDN_WY_BV = 32u;

inline void gdn_wy_negate_mat(thread simdgroup_matrix<float, 8, 8>& m) {
    m.thread_elements()[0] = -m.thread_elements()[0];
    m.thread_elements()[1] = -m.thread_elements()[1];
}

inline void gdn_wy_scale_mat(thread simdgroup_matrix<float, 8, 8>& m, float s) {
    m.thread_elements()[0] *= s;
    m.thread_elements()[1] *= s;
}

#define GDN_WY_PREP_DOT_C32( STAGE_LHS, STAGE_RHS, LHS_STRIDE, MAT_OUT, M_STRIDE ) \
    do { \
        simdgroup_matrix<float, 8, 8> a00 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a01 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a10 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a11 = simdgroup_matrix<float, 8, 8>(0.0f); \
        for (uint d0 = 0u; d0 < key_dim; d0 += 16u) { \
            for (uint idx4 = tid; idx4 < (32u * 16u) / 4u; idx4 += GDN_WY_THREADS) { \
                const uint r = idx4 >> 2u; \
                const uint c = (idx4 & 3u) << 2u; \
                float4 lv = float4(0.0f); \
                float4 rv = float4(0.0f); \
                if (r < valid_rows && d0 + c < key_dim) { \
                    device const float* rptr = conv + ulong(t_base + r) * ulong(row_stride); \
                    lv = *reinterpret_cast<device const float4*>(rptr + ulong((STAGE_LHS) + d0 + c)); \
                    rv = *reinterpret_cast<device const float4*>(rptr + ulong((STAGE_RHS) + d0 + c)); \
                } \
                *reinterpret_cast<threadgroup float4*>(stage_l + r * (LHS_STRIDE) + c) = lv; \
                *reinterpret_cast<threadgroup float4*>(stage_r + r * (LHS_STRIDE) + c) = rv; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (sg_r >= sg_c) { \
                for (uint sub = 0u; sub < 2u; ++sub) { \
                    simdgroup_matrix<float, 8, 8> l0, l1, r0, r1; \
                    simdgroup_load(l0, stage_l + (r_quad + 0u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), false); \
                    simdgroup_load(l1, stage_l + (r_quad + 8u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), false); \
                    simdgroup_load(r0, stage_r + (c_quad + 0u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), true); \
                    simdgroup_load(r1, stage_r + (c_quad + 8u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), true); \
                    simdgroup_multiply_accumulate(a00, l0, r0, a00); \
                    if (sg_r > sg_c) { \
                        simdgroup_multiply_accumulate(a01, l0, r1, a01); \
                    } \
                    simdgroup_multiply_accumulate(a10, l1, r0, a10); \
                    simdgroup_multiply_accumulate(a11, l1, r1, a11); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        if (sg_r >= sg_c) { \
            simdgroup_store(a00, (MAT_OUT) + (r_quad + 0u) * (M_STRIDE) + (c_quad + 0u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a01, (MAT_OUT) + (r_quad + 0u) * (M_STRIDE) + (c_quad + 8u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a10, (MAT_OUT) + (r_quad + 8u) * (M_STRIDE) + (c_quad + 0u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a11, (MAT_OUT) + (r_quad + 8u) * (M_STRIDE) + (c_quad + 8u), (M_STRIDE), ulong2(0, 0), false); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)

#define GDN_WY_PREP_DOT_C64( STAGE_LHS, STAGE_RHS, LHS_STRIDE, MAT_OUT, M_STRIDE ) \
    do { \
        simdgroup_matrix<float, 8, 8> a00 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a01 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a02 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a03 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a10 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a11 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a12 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a13 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a20 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a21 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a22 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a23 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a30 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a31 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a32 = simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_matrix<float, 8, 8> a33 = simdgroup_matrix<float, 8, 8>(0.0f); \
        for (uint d0 = 0u; d0 < key_dim; d0 += 16u) { \
            for (uint idx4 = tid; idx4 < (64u * 16u) / 4u; idx4 += GDN_WY_THREADS) { \
                const uint r = idx4 >> 2u; \
                const uint c = (idx4 & 3u) << 2u; \
                float4 lv = float4(0.0f); \
                float4 rv = float4(0.0f); \
                if (r < valid_rows && d0 + c < key_dim) { \
                    device const float* rptr = conv + ulong(t_base + r) * ulong(row_stride); \
                    lv = *reinterpret_cast<device const float4*>(rptr + ulong((STAGE_LHS) + d0 + c)); \
                    rv = *reinterpret_cast<device const float4*>(rptr + ulong((STAGE_RHS) + d0 + c)); \
                } \
                *reinterpret_cast<threadgroup float4*>(stage_l + r * (LHS_STRIDE) + c) = lv; \
                *reinterpret_cast<threadgroup float4*>(stage_r + r * (LHS_STRIDE) + c) = rv; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (sg_r >= sg_c) { \
                for (uint sub = 0u; sub < 2u; ++sub) { \
                    simdgroup_matrix<float, 8, 8> l0, l1, l2, l3, r0, r1, r2, r3; \
                    simdgroup_load(l0, stage_l + (r_quad + 0u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), false); \
                    simdgroup_load(l1, stage_l + (r_quad + 8u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), false); \
                    simdgroup_load(l2, stage_l + (r_quad + 16u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), false); \
                    simdgroup_load(l3, stage_l + (r_quad + 24u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), false); \
                    simdgroup_load(r0, stage_r + (c_quad + 0u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), true); \
                    simdgroup_load(r1, stage_r + (c_quad + 8u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), true); \
                    simdgroup_load(r2, stage_r + (c_quad + 16u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), true); \
                    simdgroup_load(r3, stage_r + (c_quad + 24u) * (LHS_STRIDE) + sub * 8u, (LHS_STRIDE), ulong2(0, 0), true); \
                    simdgroup_multiply_accumulate(a00, l0, r0, a00); \
                    if (sg_r > sg_c) { \
                        simdgroup_multiply_accumulate(a01, l0, r1, a01); \
                        simdgroup_multiply_accumulate(a02, l0, r2, a02); \
                        simdgroup_multiply_accumulate(a03, l0, r3, a03); \
                    } \
                    simdgroup_multiply_accumulate(a10, l1, r0, a10); \
                    simdgroup_multiply_accumulate(a11, l1, r1, a11); \
                    if (sg_r > sg_c) { \
                        simdgroup_multiply_accumulate(a12, l1, r2, a12); \
                        simdgroup_multiply_accumulate(a13, l1, r3, a13); \
                    } \
                    simdgroup_multiply_accumulate(a20, l2, r0, a20); \
                    simdgroup_multiply_accumulate(a21, l2, r1, a21); \
                    simdgroup_multiply_accumulate(a22, l2, r2, a22); \
                    if (sg_r > sg_c) { \
                        simdgroup_multiply_accumulate(a23, l2, r3, a23); \
                    } \
                    simdgroup_multiply_accumulate(a30, l3, r0, a30); \
                    simdgroup_multiply_accumulate(a31, l3, r1, a31); \
                    simdgroup_multiply_accumulate(a32, l3, r2, a32); \
                    simdgroup_multiply_accumulate(a33, l3, r3, a33); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        if (sg_r >= sg_c) { \
            simdgroup_store(a00, (MAT_OUT) + (r_quad + 0u) * (M_STRIDE) + (c_quad + 0u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a01, (MAT_OUT) + (r_quad + 0u) * (M_STRIDE) + (c_quad + 8u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a02, (MAT_OUT) + (r_quad + 0u) * (M_STRIDE) + (c_quad + 16u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a03, (MAT_OUT) + (r_quad + 0u) * (M_STRIDE) + (c_quad + 24u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a10, (MAT_OUT) + (r_quad + 8u) * (M_STRIDE) + (c_quad + 0u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a11, (MAT_OUT) + (r_quad + 8u) * (M_STRIDE) + (c_quad + 8u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a12, (MAT_OUT) + (r_quad + 8u) * (M_STRIDE) + (c_quad + 16u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a13, (MAT_OUT) + (r_quad + 8u) * (M_STRIDE) + (c_quad + 24u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a20, (MAT_OUT) + (r_quad + 16u) * (M_STRIDE) + (c_quad + 0u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a21, (MAT_OUT) + (r_quad + 16u) * (M_STRIDE) + (c_quad + 8u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a22, (MAT_OUT) + (r_quad + 16u) * (M_STRIDE) + (c_quad + 16u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a23, (MAT_OUT) + (r_quad + 16u) * (M_STRIDE) + (c_quad + 24u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a30, (MAT_OUT) + (r_quad + 24u) * (M_STRIDE) + (c_quad + 0u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a31, (MAT_OUT) + (r_quad + 24u) * (M_STRIDE) + (c_quad + 8u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a32, (MAT_OUT) + (r_quad + 24u) * (M_STRIDE) + (c_quad + 16u), (M_STRIDE), ulong2(0, 0), false); \
            simdgroup_store(a33, (MAT_OUT) + (r_quad + 24u) * (M_STRIDE) + (c_quad + 24u), (M_STRIDE), ulong2(0, 0), false); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)

template <uint C>
inline void gdn_wy_prep_impl(device const float* conv,
                             device const float* g,
                             device const float* beta,
                             device float* wy_w,
                             device float* wy_k,
                             device float* wy_q,
                             device float* wy_u,
                             device float* wy_m,
                             device float* wy_decay,
                             device float* kk_buf,
                             constant uint4& cfg,
                             constant uint4& cfg2,
                             threadgroup float* mat,
                             threadgroup float* kk_cache,
                             threadgroup float* stage_ab,
                             threadgroup float* g_cum,
                             threadgroup float* beta_s,
                             uint2 group,
                             uint tid) {
    static_assert(C == 32u || C == 64u, "gdn_wy_prep_impl supports C=32 or C=64");
    constexpr uint HALF_C = C / 2u;
    constexpr uint NTILES = HALF_C / 8u;
    constexpr uint NT_C = C / 8u;
    constexpr uint M_STRIDE = C + 4u;
    constexpr uint AB_STRIDE = 36u;

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint key_dim = cfg.z;
    const uint value_dim = cfg.w;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint num_chunks = cfg2.y;
    const uint key_total = cfg2.w;

    const uint key_head = group.x;
    const uint c_idx = group.y;
    if (key_heads == 0u || key_head >= key_heads || c_idx >= num_chunks || value_heads % key_heads != 0u) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint t_base = c_idx * C;
    const uint valid_rows = (t_base < tokens) ? min(C, tokens - t_base) : 0u;
    const uint key_repeat = value_heads / key_heads;
    const uint v_total = value_heads * value_dim;
    const uint row_stride = 2u * key_total + v_total;
    const uint k_tiles = key_dim >> 3u;
    const uint v_tiles = value_dim >> 3u;

    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    const uint r_quad = sg_r * HALF_C;
    const uint c_quad = sg_c * HALF_C;
    const uint c_off = sg_c * 16u;

    threadgroup float* stage_l = stage_ab;
    threadgroup float* stage_r = stage_ab + C * 18u;

    // 1. Compute `Q @ K^T` once per `(key_head, chunk)` with named accumulators (zero `alloca`).
    if constexpr (C == 32u) {
        GDN_WY_PREP_DOT_C32(key_head * key_dim, key_total + key_head * key_dim, 18u, mat, M_STRIDE);
    } else {
        GDN_WY_PREP_DOT_C64(key_head * key_dim, key_total + key_head * key_dim, 18u, mat, M_STRIDE);
    }

    for (uint rep = 0u; rep < key_repeat; ++rep) {
        const uint head = tiled_kv ? (rep * key_heads + key_head) : (key_head * key_repeat + rep);
        if (tid < C) {
            if (tid < valid_rows) {
                const ulong g_idx = ulong(t_base + tid) * ulong(value_heads) + ulong(head);
                const float alpha = g[g_idx];
                g_cum[tid] = (alpha > 0.0f) ? log(alpha) : -104.0f;
            } else {
                g_cum[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float running = 0.0f;
            for (uint i = 0u; i < C; ++i) {
                running += g_cum[i];
                g_cum[i] = running;
            }
            wy_decay[head * num_chunks + c_idx] = exp(running);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* wy_m_dst = wy_m + (ulong(c_idx) * ulong(value_heads) + ulong(head)) * ulong(C * C);
        for (uint idx4 = tid; idx4 < (C * C) / 4u; idx4 += GDN_WY_THREADS) {
            const uint blk = idx4 >> 4u;
            const uint ti = blk / NT_C;
            const uint tc = blk % NT_C;
            const uint in_blk4 = idx4 & 15u;
            const uint r_loc = in_blk4 >> 1u;
            const uint c_loc = (in_blk4 & 1u) << 2u;
            const uint i = ti * 8u + r_loc;
            const uint j0 = tc * 8u + c_loc;
            const float gi = g_cum[i];
            float4 mv = float4(0.0f);
            for (uint e = 0u; e < 4u; ++e) {
                const uint j = j0 + e;
                if (i < valid_rows && j <= i) {
                    mv[e] = mat[i * M_STRIDE + j] * exp(gi - g_cum[j]);
                }
            }
            *reinterpret_cast<device float4*>(wy_m_dst + (idx4 << 2u)) = mv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Compute `K @ K^T` once per `(key_head, chunk)` with named accumulators into `kk_cache` (`C=32`)
    //    or dedicated `kk_buf` (`C=64` so total TG SRAM stays <= 27 KiB with zero head aliasing).
    device float* kk_global = kk_buf + ulong(key_head * num_chunks + c_idx) * ulong(C * C);
    if constexpr (C == 32u) {
        GDN_WY_PREP_DOT_C32(key_total + key_head * key_dim, key_total + key_head * key_dim, 18u, kk_cache, M_STRIDE);
    } else {
        GDN_WY_PREP_DOT_C64(key_total + key_head * key_dim, key_total + key_head * key_dim, 18u, mat, M_STRIDE);
        for (uint idx4 = tid; idx4 < (64u * 64u) / 4u; idx4 += GDN_WY_THREADS) {
            const uint flat = idx4 << 2u;
            const uint i = flat >> 6u;
            const uint j = flat & 63u;
            *reinterpret_cast<device float4*>(kk_global + flat) =
                *reinterpret_cast<threadgroup const float4*>(mat + i * M_STRIDE + j);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    for (uint rep = 0u; rep < key_repeat; ++rep) {
        const uint head = tiled_kv ? (rep * key_heads + key_head) : (key_head * key_repeat + rep);

        if (tid < C) {
            if (tid < valid_rows) {
                const ulong g_idx = ulong(t_base + tid) * ulong(value_heads) + ulong(head);
                const float alpha = g[g_idx];
                g_cum[tid] = (alpha > 0.0f) ? log(alpha) : -104.0f;
                beta_s[tid] = beta[g_idx];
            } else {
                g_cum[tid] = 0.0f;
                beta_s[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float running = 0.0f;
            for (uint i = 0u; i < C; ++i) {
                running += g_cum[i];
                g_cum[i] = running;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < C * C; idx += GDN_WY_THREADS) {
            const uint i = idx / C;
            const uint j = idx % C;
            float val = 0.0f;
            if (j == i) {
                val = 1.0f;
            } else if (j < i && i < valid_rows) {
                const float dot_kk = (C == 32u) ? kk_cache[i * M_STRIDE + j] : kk_global[idx];
                val = beta_s[i] * exp(g_cum[i] - g_cum[j]) * dot_kk;
            }
            mat[i * M_STRIDE + j] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact 16x16 diagonal block forward substitution in FP32.
        if (sg < (C / 16u)) {
            const uint base = sg * 16u;
            threadgroup float* blk = mat + base * M_STRIDE + base;
            for (uint r = 0u; r < 16u; ++r) {
                const float a_row = (lane < 16u) ? blk[r * M_STRIDE + lane] : 0.0f;
                float sum = 0.0f;
                for (uint m = 0u; m < r; ++m) {
                    const float a_rm = simd_shuffle(a_row, ushort(m));
                    if (lane <= m) {
                        sum = fma(a_rm, blk[m * M_STRIDE + lane], sum);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 16u) {
                    blk[r * M_STRIDE + lane] = (lane < r) ? (-sum) : ((lane == r) ? 1.0f : 0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Merge 16x16 blocks into 32x32 inverse blocks with named matrices (zero `alloca`).
        if (sg == 0u || (C == 64u && sg == 2u)) {
            const uint pb = (sg == 0u) ? 0u : 32u;
            simdgroup_matrix<float, 8, 8> t11_00, t11_01, t11_10, t11_11;
            simdgroup_matrix<float, 8, 8> a10_00, a10_01, a10_10, a10_11;
            simdgroup_load(t11_00, mat + (pb + 16u) * M_STRIDE + (pb + 16u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t11_01, mat + (pb + 16u) * M_STRIDE + (pb + 24u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t11_10, mat + (pb + 24u) * M_STRIDE + (pb + 16u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t11_11, mat + (pb + 24u) * M_STRIDE + (pb + 24u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_00, mat + (pb + 16u) * M_STRIDE + (pb + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_01, mat + (pb + 16u) * M_STRIDE + (pb + 8u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_10, mat + (pb + 24u) * M_STRIDE + (pb + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_11, mat + (pb + 24u) * M_STRIDE + (pb + 8u), M_STRIDE, ulong2(0, 0), false);

            simdgroup_matrix<float, 8, 8> p00 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p01 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p10 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p11 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(p00, t11_00, a10_00, p00);
            simdgroup_multiply_accumulate(p00, t11_01, a10_10, p00);
            simdgroup_multiply_accumulate(p01, t11_00, a10_01, p01);
            simdgroup_multiply_accumulate(p01, t11_01, a10_11, p01);
            simdgroup_multiply_accumulate(p10, t11_10, a10_00, p10);
            simdgroup_multiply_accumulate(p10, t11_11, a10_10, p10);
            simdgroup_multiply_accumulate(p11, t11_10, a10_01, p11);
            simdgroup_multiply_accumulate(p11, t11_11, a10_11, p11);
            gdn_wy_negate_mat(p00);
            gdn_wy_negate_mat(p01);
            gdn_wy_negate_mat(p10);
            gdn_wy_negate_mat(p11);

            simdgroup_matrix<float, 8, 8> t00_00, t00_01, t00_10, t00_11;
            simdgroup_load(t00_00, mat + (pb + 0u) * M_STRIDE + (pb + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t00_01, mat + (pb + 0u) * M_STRIDE + (pb + 8u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t00_10, mat + (pb + 8u) * M_STRIDE + (pb + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t00_11, mat + (pb + 8u) * M_STRIDE + (pb + 8u), M_STRIDE, ulong2(0, 0), false);

            simdgroup_matrix<float, 8, 8> q00 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q01 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q10 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q11 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(q00, p00, t00_00, q00);
            simdgroup_multiply_accumulate(q00, p01, t00_10, q00);
            simdgroup_multiply_accumulate(q01, p00, t00_01, q01);
            simdgroup_multiply_accumulate(q01, p01, t00_11, q01);
            simdgroup_multiply_accumulate(q10, p10, t00_00, q10);
            simdgroup_multiply_accumulate(q10, p11, t00_10, q10);
            simdgroup_multiply_accumulate(q11, p10, t00_01, q11);
            simdgroup_multiply_accumulate(q11, p11, t00_11, q11);

            simdgroup_store(q00, mat + (pb + 16u) * M_STRIDE + (pb + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q01, mat + (pb + 16u) * M_STRIDE + (pb + 8u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q10, mat + (pb + 24u) * M_STRIDE + (pb + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q11, mat + (pb + 24u) * M_STRIDE + (pb + 8u), M_STRIDE, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (C == 64u) {
            const uint sr = sg_r * 16u;
            const uint sc = sg_c * 16u;
            simdgroup_matrix<float, 8, 8> p00 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p01 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p10 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p11 = simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint tk = 0u; tk < 4u; ++tk) {
                simdgroup_matrix<float, 8, 8> l0, l1, r0, r1;
                simdgroup_load(l0, mat + (32u + sr + 0u) * M_STRIDE + (32u + tk * 8u), M_STRIDE, ulong2(0, 0), false);
                simdgroup_load(l1, mat + (32u + sr + 8u) * M_STRIDE + (32u + tk * 8u), M_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r0, mat + (32u + tk * 8u) * M_STRIDE + (sc + 0u), M_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r1, mat + (32u + tk * 8u) * M_STRIDE + (sc + 8u), M_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(p00, l0, r0, p00);
                simdgroup_multiply_accumulate(p01, l0, r1, p01);
                simdgroup_multiply_accumulate(p10, l1, r0, p10);
                simdgroup_multiply_accumulate(p11, l1, r1, p11);
            }
            gdn_wy_negate_mat(p00);
            gdn_wy_negate_mat(p01);
            gdn_wy_negate_mat(p10);
            gdn_wy_negate_mat(p11);
            simdgroup_store(p00, stage_ab + (sr + 0u) * AB_STRIDE + (sc + 0u), AB_STRIDE, ulong2(0, 0), false);
            simdgroup_store(p01, stage_ab + (sr + 0u) * AB_STRIDE + (sc + 8u), AB_STRIDE, ulong2(0, 0), false);
            simdgroup_store(p10, stage_ab + (sr + 8u) * AB_STRIDE + (sc + 0u), AB_STRIDE, ulong2(0, 0), false);
            simdgroup_store(p11, stage_ab + (sr + 8u) * AB_STRIDE + (sc + 8u), AB_STRIDE, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> q00 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q01 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q10 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q11 = simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint tk = 0u; tk < 4u; ++tk) {
                simdgroup_matrix<float, 8, 8> l0, l1, r0, r1;
                simdgroup_load(l0, stage_ab + (sr + 0u) * AB_STRIDE + tk * 8u, AB_STRIDE, ulong2(0, 0), false);
                simdgroup_load(l1, stage_ab + (sr + 8u) * AB_STRIDE + tk * 8u, AB_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r0, mat + (tk * 8u) * M_STRIDE + (sc + 0u), M_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r1, mat + (tk * 8u) * M_STRIDE + (sc + 8u), M_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(q00, l0, r0, q00);
                simdgroup_multiply_accumulate(q01, l0, r1, q01);
                simdgroup_multiply_accumulate(q10, l1, r0, q10);
                simdgroup_multiply_accumulate(q11, l1, r1, q11);
            }
            simdgroup_store(q00, mat + (32u + sr + 0u) * M_STRIDE + (sc + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q01, mat + (32u + sr + 0u) * M_STRIDE + (sc + 8u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q10, mat + (32u + sr + 8u) * M_STRIDE + (sc + 0u), M_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q11, mat + (32u + sr + 8u) * M_STRIDE + (sc + 8u), M_STRIDE, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float g_end = g_cum[C - 1u];

        // 2c. Emit `8x8`-blocked `wy_w`, pre-transposed `wy_k` (`K_decay^T`), and `wy_q` (`Q_scaled`).
        device float* wy_w_hc =
            wy_w + (ulong(head * num_chunks + c_idx) * ulong(k_tiles) * ulong(NT_C)) * 64ul;
        device float* wy_k_hc =
            wy_k + (ulong(head * num_chunks + c_idx) * ulong(k_tiles) * ulong(NT_C)) * 64ul;
        device float* wy_q_hc =
            wy_q + (ulong(head * num_chunks + c_idx) * ulong(k_tiles) * ulong(NT_C)) * 64ul;

        for (uint d0 = 0u; d0 < key_dim; d0 += 32u) {
            for (uint idx4 = tid; idx4 < (C * 32u) / 4u; idx4 += GDN_WY_THREADS) {
                const uint r = idx4 >> 3u;
                const uint c = (idx4 & 7u) << 2u;
                float4 kv = float4(0.0f);
                if (r < valid_rows && d0 + c < key_dim) {
                    const float sc = beta_s[r] * exp(g_cum[r]);
                    device const float* kp =
                        conv + ulong(t_base + r) * ulong(row_stride) + ulong(key_total + key_head * key_dim + d0 + c);
                    kv = (*reinterpret_cast<device const float4*>(kp)) * sc;
                }
                *reinterpret_cast<threadgroup float4*>(stage_ab + r * AB_STRIDE + c) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d0 + c_off < key_dim) {
                const uint kt0 = (d0 + c_off) >> 3u;
                const bool has_c1 = (d0 + c_off + 8u < key_dim);
                for (uint ti_l = 0u; ti_l < NTILES; ++ti_l) {
                    const uint ti = sg_r * NTILES + ti_l;
                    const uint r0 = ti * 8u;
                    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
                    if (r0 < valid_rows) {
                        for (uint k0 = 0u; k0 <= r0; k0 += 8u) {
                            simdgroup_matrix<float, 8, 8> t_mat;
                            simdgroup_matrix<float, 8, 8> k_mat0;
                            simdgroup_load(t_mat, mat + r0 * M_STRIDE + k0, M_STRIDE, ulong2(0, 0), false);
                            simdgroup_load(k_mat0, stage_ab + k0 * AB_STRIDE + c_off, AB_STRIDE, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(acc0, t_mat, k_mat0, acc0);
                            if (has_c1) {
                                simdgroup_matrix<float, 8, 8> k_mat1;
                                simdgroup_load(k_mat1, stage_ab + k0 * AB_STRIDE + c_off + 8u, AB_STRIDE, ulong2(0, 0), false);
                                simdgroup_multiply_accumulate(acc1, t_mat, k_mat1, acc1);
                            }
                        }
                    }
                    simdgroup_store(acc0, wy_w_hc + ulong(kt0 * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    if (has_c1) {
                        simdgroup_store(acc1, wy_w_hc + ulong((kt0 + 1u) * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Emit pre-transposed `K_decay^T` (`wy_k`) and `Q_scaled` (`wy_q`) in `8x8` blocks.
            for (uint idx4 = tid; idx4 < (C * 32u) / 4u; idx4 += GDN_WY_THREADS) {
                const uint r = idx4 >> 3u;
                const uint c = (idx4 & 7u) << 2u;
                float4 kv = float4(0.0f);
                if (r < valid_rows && d0 + c < key_dim) {
                    const float ks = exp(g_end - g_cum[r]);
                    device const float* kp =
                        conv + ulong(t_base + r) * ulong(row_stride) + ulong(key_total + key_head * key_dim + d0 + c);
                    kv = (*reinterpret_cast<device const float4*>(kp)) * ks;
                }
                *reinterpret_cast<threadgroup float4*>(stage_ab + r * AB_STRIDE + c) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d0 + c_off < key_dim) {
                const uint kt0 = (d0 + c_off) >> 3u;
                const bool has_c1 = (d0 + c_off + 8u < key_dim);
                for (uint ti_l = 0u; ti_l < NTILES; ++ti_l) {
                    const uint ti = sg_r * NTILES + ti_l;
                    const uint r0 = ti * 8u;
                    simdgroup_matrix<float, 8, 8> kt_mat0;
                    simdgroup_load(kt_mat0, stage_ab + r0 * AB_STRIDE + c_off, AB_STRIDE, ulong2(0, 0), true);
                    simdgroup_store(kt_mat0, wy_k_hc + ulong(kt0 * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    if (has_c1) {
                        simdgroup_matrix<float, 8, 8> kt_mat1;
                        simdgroup_load(kt_mat1, stage_ab + r0 * AB_STRIDE + c_off + 8u, AB_STRIDE, ulong2(0, 0), true);
                        simdgroup_store(kt_mat1, wy_k_hc + ulong((kt0 + 1u) * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx4 = tid; idx4 < (C * 32u) / 4u; idx4 += GDN_WY_THREADS) {
                const uint r = idx4 >> 3u;
                const uint c = (idx4 & 7u) << 2u;
                float4 qv = float4(0.0f);
                if (r < valid_rows && d0 + c < key_dim) {
                    const float qs = exp(g_cum[r]);
                    device const float* qp =
                        conv + ulong(t_base + r) * ulong(row_stride) + ulong(key_head * key_dim + d0 + c);
                    qv = (*reinterpret_cast<device const float4*>(qp)) * qs;
                }
                *reinterpret_cast<threadgroup float4*>(stage_ab + r * AB_STRIDE + c) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d0 + c_off < key_dim) {
                const uint kt0 = (d0 + c_off) >> 3u;
                const bool has_c1 = (d0 + c_off + 8u < key_dim);
                for (uint ti_l = 0u; ti_l < NTILES; ++ti_l) {
                    const uint ti = sg_r * NTILES + ti_l;
                    const uint r0 = ti * 8u;
                    simdgroup_matrix<float, 8, 8> q_mat0;
                    simdgroup_load(q_mat0, stage_ab + r0 * AB_STRIDE + c_off, AB_STRIDE, ulong2(0, 0), false);
                    simdgroup_store(q_mat0, wy_q_hc + ulong(kt0 * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    if (has_c1) {
                        simdgroup_matrix<float, 8, 8> q_mat1;
                        simdgroup_load(q_mat1, stage_ab + r0 * AB_STRIDE + c_off + 8u, AB_STRIDE, ulong2(0, 0), false);
                        simdgroup_store(q_mat1, wy_q_hc + ulong((kt0 + 1u) * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2d. Emit `8x8`-blocked `wy_u` (`[value_heads, num_chunks, v_tiles, NT_C, 64]`).
        device float* wy_u_hc =
            wy_u + (ulong(head * num_chunks + c_idx) * ulong(v_tiles) * ulong(NT_C)) * 64ul;
        for (uint d0 = 0u; d0 < value_dim; d0 += 32u) {
            for (uint idx4 = tid; idx4 < (C * 32u) / 4u; idx4 += GDN_WY_THREADS) {
                const uint r = idx4 >> 3u;
                const uint c = (idx4 & 7u) << 2u;
                float4 vv = float4(0.0f);
                if (r < valid_rows && d0 + c < value_dim) {
                    const float sc = beta_s[r];
                    device const float* vp =
                        conv + ulong(t_base + r) * ulong(row_stride) + ulong(2u * key_total + head * value_dim + d0 + c);
                    vv = (*reinterpret_cast<device const float4*>(vp)) * sc;
                }
                *reinterpret_cast<threadgroup float4*>(stage_ab + r * AB_STRIDE + c) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d0 + c_off < value_dim) {
                const uint vt0 = (d0 + c_off) >> 3u;
                const bool has_c1 = (d0 + c_off + 8u < value_dim);
                for (uint ti_l = 0u; ti_l < NTILES; ++ti_l) {
                    const uint ti = sg_r * NTILES + ti_l;
                    const uint r0 = ti * 8u;
                    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
                    if (r0 < valid_rows) {
                        for (uint k0 = 0u; k0 <= r0; k0 += 8u) {
                            simdgroup_matrix<float, 8, 8> t_mat;
                            simdgroup_matrix<float, 8, 8> v_mat0;
                            simdgroup_load(t_mat, mat + r0 * M_STRIDE + k0, M_STRIDE, ulong2(0, 0), false);
                            simdgroup_load(v_mat0, stage_ab + k0 * AB_STRIDE + c_off, AB_STRIDE, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(acc0, t_mat, v_mat0, acc0);
                            if (has_c1) {
                                simdgroup_matrix<float, 8, 8> v_mat1;
                                simdgroup_load(v_mat1, stage_ab + k0 * AB_STRIDE + c_off + 8u, AB_STRIDE, ulong2(0, 0), false);
                                simdgroup_multiply_accumulate(acc1, t_mat, v_mat1, acc1);
                            }
                        }
                    }
                    simdgroup_store(acc0, wy_u_hc + ulong(vt0 * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    if (has_c1) {
                        simdgroup_store(acc1, wy_u_hc + ulong((vt0 + 1u) * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define GDN_FOR_16(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define GDN_STORE_OUT_TILE(O_MAT, TI) \
    do { \
        const uint r0 = t_base + (TI) * 8u; \
        if (r0 + 8u <= tokens) { \
            simdgroup_store(O_MAT, out + ulong(r0) * ulong(v_total) + ulong(out_col), v_total, ulong2(0, 0), false); \
        } else if (r0 < tokens) { \
            const uint rem = tokens - r0; \
            simdgroup_store(O_MAT, my_s, 9u, ulong2(0, 0), false); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint idx = lane; idx < rem * 8u; idx += 32u) { \
                const uint r_loc = idx >> 3u; \
                const uint c_loc = idx & 7u; \
                out[ulong(r0 + r_loc) * ulong(v_total) + ulong(out_col + c_loc)] = my_s[r_loc * 9u + c_loc]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)

kernel void gdn_wy_scan_c32(
    device const float* wy_w [[buffer(0)]],
    device const float* wy_k [[buffer(1)]],
    device const float* wy_q [[buffer(2)]],
    device const float* wy_u [[buffer(3)]],
    device const float* wy_m [[buffer(4)]],
    device const float* wy_decay [[buffer(5)]],
    device float* state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint4& cfg [[buffer(8)]],
    constant uint4& cfg2 [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch_s[4u * 72u];

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint value_dim = cfg.w;
    const uint key_heads = cfg2.x & GDN_KEY_HEADS_MASK;
    const uint num_chunks = cfg2.y;

    const uint head = group.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint v_sg = group.y * GDN_WY_BV + sg * 8u;
    if (key_heads == 0u || head >= value_heads || v_sg >= value_dim || value_heads % key_heads != 0u) {
        return;
    }

    const uint v_tiles = value_dim >> 3u;
    const uint vt = v_sg >> 3u;
    const uint v_total = value_heads * value_dim;
    const uint out_col = head * value_dim + v_sg;
    device float* state_head = state + ulong(head * value_dim) * 128ul;
    threadgroup float* my_s = scratch_s + sg * 72u;

    #define GDN_LOAD_ST_128(KT) \
        simdgroup_matrix<float, 8, 8> st##KT; \
        simdgroup_load(st##KT, state_head + ulong(v_sg) * 128ul + ulong((KT) * 8u), 128u, ulong2(0, 0), true);
    GDN_FOR_16(GDN_LOAD_ST_128)
    #undef GDN_LOAD_ST_128

    for (uint c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        const uint t_base = c_idx * 32u;
        const ulong hc = ulong(head * num_chunks + c_idx);
        device const float* u_hc = wy_u + (hc * ulong(v_tiles) + ulong(vt)) * 256ul;
        device const float* w_hc = wy_w + hc * 4096ul;
        device const float* q_hc = wy_q + hc * 4096ul;
        device const float* k_hc = wy_k + hc * 4096ul;
        device const float* m_hc = wy_m + ulong(c_idx * value_heads + head) * 1024ul;

        simdgroup_matrix<float, 8, 8> u0, u1, u2, u3;
        simdgroup_load(u0, u_hc + 0ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u1, u_hc + 64ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u2, u_hc + 128ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u3, u_hc + 192ul, 8u, ulong2(0, 0), false);
        gdn_wy_negate_mat(u0);
        gdn_wy_negate_mat(u1);
        gdn_wy_negate_mat(u2);
        gdn_wy_negate_mat(u3);

        simdgroup_matrix<float, 8, 8> o0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o2 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o3 = simdgroup_matrix<float, 8, 8>(0.0f);

        #define GDN_C32_WQ_STEP(KT) \
            { \
                simdgroup_matrix<float, 8, 8> l0, l1, l2, l3; \
                simdgroup_load(l0, w_hc + ulong(((KT) * 4u + 0u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(l1, w_hc + ulong(((KT) * 4u + 1u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(l2, w_hc + ulong(((KT) * 4u + 2u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(l3, w_hc + ulong(((KT) * 4u + 3u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_multiply_accumulate(u0, l0, st##KT, u0); \
                simdgroup_multiply_accumulate(u1, l1, st##KT, u1); \
                simdgroup_multiply_accumulate(u2, l2, st##KT, u2); \
                simdgroup_multiply_accumulate(u3, l3, st##KT, u3); \
                simdgroup_load(l0, q_hc + ulong(((KT) * 4u + 0u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(l1, q_hc + ulong(((KT) * 4u + 1u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(l2, q_hc + ulong(((KT) * 4u + 2u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(l3, q_hc + ulong(((KT) * 4u + 3u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_multiply_accumulate(o0, l0, st##KT, o0); \
                simdgroup_multiply_accumulate(o1, l1, st##KT, o1); \
                simdgroup_multiply_accumulate(o2, l2, st##KT, o2); \
                simdgroup_multiply_accumulate(o3, l3, st##KT, o3); \
            }
        GDN_FOR_16(GDN_C32_WQ_STEP)
        #undef GDN_C32_WQ_STEP

        gdn_wy_negate_mat(u0);
        gdn_wy_negate_mat(u1);
        gdn_wy_negate_mat(u2);
        gdn_wy_negate_mat(u3);

        {
            simdgroup_matrix<float, 8, 8> m0, m1, m2, m3;
            simdgroup_load(m0, m_hc + (0u * 4u + 0u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m1, m_hc + (1u * 4u + 0u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m2, m_hc + (1u * 4u + 1u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o0, m0, u0, o0);
            simdgroup_multiply_accumulate(o1, m1, u0, o1);
            simdgroup_multiply_accumulate(o1, m2, u1, o1);

            simdgroup_load(m0, m_hc + (2u * 4u + 0u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m1, m_hc + (2u * 4u + 1u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m2, m_hc + (2u * 4u + 2u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o2, m0, u0, o2);
            simdgroup_multiply_accumulate(o2, m1, u1, o2);
            simdgroup_multiply_accumulate(o2, m2, u2, o2);

            simdgroup_load(m0, m_hc + (3u * 4u + 0u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m1, m_hc + (3u * 4u + 1u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m2, m_hc + (3u * 4u + 2u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_load(m3, m_hc + (3u * 4u + 3u) * 64u, 8u, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o3, m0, u0, o3);
            simdgroup_multiply_accumulate(o3, m1, u1, o3);
            simdgroup_multiply_accumulate(o3, m2, u2, o3);
            simdgroup_multiply_accumulate(o3, m3, u3, o3);
        }

        GDN_STORE_OUT_TILE(o0, 0u);
        GDN_STORE_OUT_TILE(o1, 1u);
        GDN_STORE_OUT_TILE(o2, 2u);
        GDN_STORE_OUT_TILE(o3, 3u);

        const float chunk_decay = wy_decay[hc];
        #define GDN_C32_S_STEP(KT) \
            { \
                gdn_wy_scale_mat(st##KT, chunk_decay); \
                simdgroup_matrix<float, 8, 8> k0, k1, k2, k3; \
                simdgroup_load(k0, k_hc + ulong(((KT) * 4u + 0u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(k1, k_hc + ulong(((KT) * 4u + 1u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(k2, k_hc + ulong(((KT) * 4u + 2u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_load(k3, k_hc + ulong(((KT) * 4u + 3u) * 64u), 8u, ulong2(0, 0), false); \
                simdgroup_multiply_accumulate(st##KT, k0, u0, st##KT); \
                simdgroup_multiply_accumulate(st##KT, k1, u1, st##KT); \
                simdgroup_multiply_accumulate(st##KT, k2, u2, st##KT); \
                simdgroup_multiply_accumulate(st##KT, k3, u3, st##KT); \
            }
        GDN_FOR_16(GDN_C32_S_STEP)
        #undef GDN_C32_S_STEP
    }

    #define GDN_STORE_ST_128(KT) \
        simdgroup_store(st##KT, my_s, 9u, ulong2(0, 0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            const uint v_loc = idx >> 3u; \
            const uint k_loc = idx & 7u; \
            state_head[ulong(v_sg + v_loc) * 128ul + ulong((KT) * 8u + k_loc)] = my_s[k_loc * 9u + v_loc]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);
    GDN_FOR_16(GDN_STORE_ST_128)
    #undef GDN_STORE_ST_128
}

kernel void gdn_wy_scan_c64(
    device const float* wy_w [[buffer(0)]],
    device const float* wy_k [[buffer(1)]],
    device const float* wy_q [[buffer(2)]],
    device const float* wy_u [[buffer(3)]],
    device const float* wy_m [[buffer(4)]],
    device const float* wy_decay [[buffer(5)]],
    device float* state [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint4& cfg [[buffer(8)]],
    constant uint4& cfg2 [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch_s[4u * 72u];

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint value_dim = cfg.w;
    const uint key_heads = cfg2.x & GDN_KEY_HEADS_MASK;
    const uint num_chunks = cfg2.y;

    const uint head = group.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint v_sg = group.y * GDN_WY_BV + sg * 8u;
    if (key_heads == 0u || head >= value_heads || v_sg >= value_dim || value_heads % key_heads != 0u) {
        return;
    }

    const uint v_tiles = value_dim >> 3u;
    const uint vt = v_sg >> 3u;
    const uint v_total = value_heads * value_dim;
    const uint out_col = head * value_dim + v_sg;
    device float* state_head = state + ulong(head * value_dim) * 128ul;
    threadgroup float* my_s = scratch_s + sg * 72u;

    #define GDN_LOAD_ST_128(KT) \
        simdgroup_matrix<float, 8, 8> st##KT; \
        simdgroup_load(st##KT, state_head + ulong(v_sg) * 128ul + ulong((KT) * 8u), 128u, ulong2(0, 0), true);
    GDN_FOR_16(GDN_LOAD_ST_128)
    #undef GDN_LOAD_ST_128

    for (uint c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        const uint t_base = c_idx * 64u;
        const ulong hc = ulong(head * num_chunks + c_idx);
        device const float* u_hc = wy_u + (hc * ulong(v_tiles) + ulong(vt)) * 512ul;
        device const float* w_hc = wy_w + hc * 8192ul;
        device const float* q_hc = wy_q + hc * 8192ul;
        device const float* k_hc = wy_k + hc * 8192ul;
        device const float* m_hc = wy_m + ulong(c_idx * value_heads + head) * 4096ul;

        simdgroup_matrix<float, 8, 8> u0, u1, u2, u3, u4, u5, u6, u7;
        simdgroup_load(u0, u_hc + 0ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u1, u_hc + 64ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u2, u_hc + 128ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u3, u_hc + 192ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u4, u_hc + 256ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u5, u_hc + 320ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u6, u_hc + 384ul, 8u, ulong2(0, 0), false);
        simdgroup_load(u7, u_hc + 448ul, 8u, ulong2(0, 0), false);
        gdn_wy_negate_mat(u0); gdn_wy_negate_mat(u1); gdn_wy_negate_mat(u2); gdn_wy_negate_mat(u3);
        gdn_wy_negate_mat(u4); gdn_wy_negate_mat(u5); gdn_wy_negate_mat(u6); gdn_wy_negate_mat(u7);

        simdgroup_matrix<float, 8, 8> o0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o2 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o3 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o4 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o5 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o6 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> o7 = simdgroup_matrix<float, 8, 8>(0.0f);

        #define GDN_C64_WQ_STEP(KT) \
            { \
                simdgroup_matrix<float, 8, 8> lhs; \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 0u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u0, lhs, st##KT, u0); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 1u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u1, lhs, st##KT, u1); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 2u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u2, lhs, st##KT, u2); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 3u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u3, lhs, st##KT, u3); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 4u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u4, lhs, st##KT, u4); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 5u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u5, lhs, st##KT, u5); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 6u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u6, lhs, st##KT, u6); \
                simdgroup_load(lhs, w_hc + ulong(((KT) * 8u + 7u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(u7, lhs, st##KT, u7); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 0u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o0, lhs, st##KT, o0); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 1u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o1, lhs, st##KT, o1); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 2u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o2, lhs, st##KT, o2); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 3u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o3, lhs, st##KT, o3); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 4u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o4, lhs, st##KT, o4); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 5u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o5, lhs, st##KT, o5); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 6u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o6, lhs, st##KT, o6); \
                simdgroup_load(lhs, q_hc + ulong(((KT) * 8u + 7u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o7, lhs, st##KT, o7); \
            }
        GDN_FOR_16(GDN_C64_WQ_STEP)
        #undef GDN_C64_WQ_STEP

        gdn_wy_negate_mat(u0); gdn_wy_negate_mat(u1); gdn_wy_negate_mat(u2); gdn_wy_negate_mat(u3);
        gdn_wy_negate_mat(u4); gdn_wy_negate_mat(u5); gdn_wy_negate_mat(u6); gdn_wy_negate_mat(u7);

        #define GDN_M64(TI, TC) \
            { simdgroup_matrix<float, 8, 8> m; simdgroup_load(m, m_hc + ((TI) * 8u + (TC)) * 64u, 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(o##TI, m, u##TC, o##TI); }
        GDN_M64(0,0)
        GDN_M64(1,0) GDN_M64(1,1)
        GDN_M64(2,0) GDN_M64(2,1) GDN_M64(2,2)
        GDN_M64(3,0) GDN_M64(3,1) GDN_M64(3,2) GDN_M64(3,3)
        GDN_M64(4,0) GDN_M64(4,1) GDN_M64(4,2) GDN_M64(4,3) GDN_M64(4,4)
        GDN_M64(5,0) GDN_M64(5,1) GDN_M64(5,2) GDN_M64(5,3) GDN_M64(5,4) GDN_M64(5,5)
        GDN_M64(6,0) GDN_M64(6,1) GDN_M64(6,2) GDN_M64(6,3) GDN_M64(6,4) GDN_M64(6,5) GDN_M64(6,6)
        GDN_M64(7,0) GDN_M64(7,1) GDN_M64(7,2) GDN_M64(7,3) GDN_M64(7,4) GDN_M64(7,5) GDN_M64(7,6) GDN_M64(7,7)
        #undef GDN_M64

        GDN_STORE_OUT_TILE(o0, 0u); GDN_STORE_OUT_TILE(o1, 1u); GDN_STORE_OUT_TILE(o2, 2u); GDN_STORE_OUT_TILE(o3, 3u);
        GDN_STORE_OUT_TILE(o4, 4u); GDN_STORE_OUT_TILE(o5, 5u); GDN_STORE_OUT_TILE(o6, 6u); GDN_STORE_OUT_TILE(o7, 7u);

        const float chunk_decay = wy_decay[hc];
        #define GDN_C64_S_STEP(KT) \
            { \
                gdn_wy_scale_mat(st##KT, chunk_decay); \
                simdgroup_matrix<float, 8, 8> kt_m; \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 0u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u0, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 1u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u1, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 2u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u2, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 3u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u3, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 4u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u4, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 5u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u5, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 6u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u6, st##KT); \
                simdgroup_load(kt_m, k_hc + ulong(((KT) * 8u + 7u) * 64u), 8u, ulong2(0, 0), false); simdgroup_multiply_accumulate(st##KT, kt_m, u7, st##KT); \
            }
        GDN_FOR_16(GDN_C64_S_STEP)
        #undef GDN_C64_S_STEP
    }

    #define GDN_STORE_ST_128(KT) \
        simdgroup_store(st##KT, my_s, 9u, ulong2(0, 0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            const uint v_loc = idx >> 3u; \
            const uint k_loc = idx & 7u; \
            state_head[ulong(v_sg + v_loc) * 128ul + ulong((KT) * 8u + k_loc)] = my_s[k_loc * 9u + v_loc]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);
    GDN_FOR_16(GDN_STORE_ST_128)
    #undef GDN_STORE_ST_128
}

template <uint C>
inline void gdn_wy_scan_generic_impl(device const float* wy_w,
                                     device const float* wy_k,
                                     device const float* wy_q,
                                     device const float* wy_u,
                                     device const float* wy_m,
                                     device const float* wy_decay,
                                     device float* state,
                                     device float* out,
                                     constant uint4& cfg,
                                     constant uint4& cfg2,
                                     threadgroup float* scratch_s,
                                     uint2 group,
                                     uint tid) {
    static_assert(C == 32u || C == 64u, "gdn_wy_scan_generic_impl supports C=32 or C=64");
    constexpr uint NT_C = C / 8u;

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint key_dim = cfg.z;
    const uint value_dim = cfg.w;
    const uint key_heads = cfg2.x & GDN_KEY_HEADS_MASK;
    const uint num_chunks = cfg2.y;

    const uint head = group.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint v_sg = group.y * GDN_WY_BV + sg * 8u;
    if (key_heads == 0u || head >= value_heads || v_sg >= value_dim || value_heads % key_heads != 0u) {
        return;
    }

    const uint k_tiles = key_dim >> 3u;
    const uint v_tiles = value_dim >> 3u;
    const uint vt = v_sg >> 3u;
    const uint v_total = value_heads * value_dim;
    const uint out_col = head * value_dim + v_sg;
    device float* state_head = state + ulong(head * value_dim) * ulong(key_dim);
    threadgroup float* my_s = scratch_s + sg * 72u;

    simdgroup_matrix<float, 8, 8> st[16];
    for (uint kt = 0u; kt < 16u; ++kt) {
        if (kt < k_tiles) {
            simdgroup_load(st[kt], state_head + ulong(v_sg) * ulong(key_dim) + ulong(kt * 8u), key_dim, ulong2(0, 0), true);
        } else {
            st[kt] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        const uint t_base = c_idx * C;
        const ulong hc = ulong(head * num_chunks + c_idx);
        device const float* u_hc = wy_u + (hc * ulong(v_tiles) + ulong(vt)) * ulong(NT_C * 64u);
        device const float* w_hc = wy_w + hc * ulong(k_tiles * NT_C * 64u);
        device const float* q_hc = wy_q + hc * ulong(k_tiles * NT_C * 64u);
        device const float* k_hc = wy_k + hc * ulong(k_tiles * NT_C * 64u);
        device const float* m_hc = wy_m + ulong(c_idx * value_heads + head) * ulong(C * C);

        simdgroup_matrix<float, 8, 8> u_acc[NT_C];
        simdgroup_matrix<float, 8, 8> o_acc[NT_C];
        for (uint ti = 0u; ti < NT_C; ++ti) {
            simdgroup_load(u_acc[ti], u_hc + ulong(ti) * 64ul, 8u, ulong2(0, 0), false);
            gdn_wy_negate_mat(u_acc[ti]);
            o_acc[ti] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            for (uint ti = 0u; ti < NT_C; ++ti) {
                simdgroup_matrix<float, 8, 8> lhs;
                simdgroup_load(lhs, w_hc + ulong(kt * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(u_acc[ti], lhs, st[kt], u_acc[ti]);
                simdgroup_load(lhs, q_hc + ulong(kt * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[ti], lhs, st[kt], o_acc[ti]);
            }
        }

        for (uint ti = 0u; ti < NT_C; ++ti) {
            gdn_wy_negate_mat(u_acc[ti]);
        }

        for (uint ti = 0u; ti < NT_C; ++ti) {
            for (uint tc = 0u; tc <= ti; ++tc) {
                simdgroup_matrix<float, 8, 8> m;
                simdgroup_load(m, m_hc + ulong(ti * NT_C + tc) * 64ul, 8u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[ti], m, u_acc[tc], o_acc[ti]);
            }
            GDN_STORE_OUT_TILE(o_acc[ti], ti);
        }

        const float chunk_decay = wy_decay[hc];
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            gdn_wy_scale_mat(st[kt], chunk_decay);
            for (uint ti = 0u; ti < NT_C; ++ti) {
                simdgroup_matrix<float, 8, 8> kt_m;
                simdgroup_load(kt_m, k_hc + ulong(kt * NT_C + ti) * 64ul, 8u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(st[kt], kt_m, u_acc[ti], st[kt]);
            }
        }
    }

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        simdgroup_store(st[kt], my_s, 9u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint v_loc = idx >> 3u;
            const uint k_loc = idx & 7u;
            state_head[ulong(v_sg + v_loc) * ulong(key_dim) + ulong(kt * 8u + k_loc)] =
                my_s[k_loc * 9u + v_loc];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gdn_wy_prep_c32(
    device const float* conv [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* wy_w [[buffer(3)]],
    device float* wy_k [[buffer(4)]],
    device float* wy_q [[buffer(5)]],
    device float* wy_u [[buffer(6)]],
    device float* wy_m [[buffer(7)]],
    device float* wy_decay [[buffer(8)]],
    device float* kk_buf [[buffer(9)]],
    constant uint4& cfg [[buffer(10)]],
    constant uint4& cfg2 [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float mat[32u * 36u];
    threadgroup float kk_cache[32u * 36u];
    threadgroup float stage_ab[32u * 36u];
    threadgroup float g_cum[32u];
    threadgroup float beta_s[32u];
    gdn_wy_prep_impl<32u>(
        conv, g, beta, wy_w, wy_k, wy_q, wy_u, wy_m, wy_decay, kk_buf, cfg, cfg2,
        mat, kk_cache, stage_ab, g_cum, beta_s, group, tid
    );
}

kernel void gdn_wy_prep_c64(
    device const float* conv [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* wy_w [[buffer(3)]],
    device float* wy_k [[buffer(4)]],
    device float* wy_q [[buffer(5)]],
    device float* wy_u [[buffer(6)]],
    device float* wy_m [[buffer(7)]],
    device float* wy_decay [[buffer(8)]],
    device float* kk_buf [[buffer(9)]],
    constant uint4& cfg [[buffer(10)]],
    constant uint4& cfg2 [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float mat[64u * 68u];
    threadgroup float stage_ab[64u * 36u];
    threadgroup float g_cum[64u];
    threadgroup float beta_s[64u];
    gdn_wy_prep_impl<64u>(
        conv, g, beta, wy_w, wy_k, wy_q, wy_u, wy_m, wy_decay, kk_buf, cfg, cfg2,
        mat, mat, stage_ab, g_cum, beta_s, group, tid
    );
}

#define GDN_WY_SCAN_GENERIC_ENTRY(NAME, CHUNK) \
kernel void NAME( \
    device const float* wy_w [[buffer(0)]], \
    device const float* wy_k [[buffer(1)]], \
    device const float* wy_q [[buffer(2)]], \
    device const float* wy_u [[buffer(3)]], \
    device const float* wy_m [[buffer(4)]], \
    device const float* wy_decay [[buffer(5)]], \
    device float* state [[buffer(6)]], \
    device float* out [[buffer(7)]], \
    constant uint4& cfg [[buffer(8)]], \
    constant uint4& cfg2 [[buffer(9)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float scratch_s[4u * 72u]; \
    gdn_wy_scan_generic_impl<CHUNK>( \
        wy_w, wy_k, wy_q, wy_u, wy_m, wy_decay, state, out, cfg, cfg2, \
        scratch_s, group, tid \
    ); \
}

GDN_WY_SCAN_GENERIC_ENTRY(gdn_wy_scan_c32_generic, 32u)
GDN_WY_SCAN_GENERIC_ENTRY(gdn_wy_scan_c64_generic, 64u)

// 1-pass register-resident FP32 GDN prefill scan (`key_dim == 128`, `value_dim == 128`).
//
// Each threadgroup owns `16` state rows of one value head (`4` simdgroups x `4` rows/SG,
// `8` lanes/row x `16` key cols/lane held in 4 named `float4` registers to avoid thread-local
// alloca spilling). Stages `Block` tokens of `q`, `k`, `v`, `g`, `beta` in threadgroup SRAM
// while prefetching the next `Block` tokens into registers. Supports an optional inline
// mid-block checkpoint store (`ckpt_row > 0`) so prefix-cache snapshots avoid splitting the
// recurrence or issuing a separate GPU-to-GPU state copy.
template <uint Block>
inline void gdn_scan_prefill_f32_d128_impl(
    device const float* conv,      // [tokens, 2 * key_total + value_total]
    device const float* g_buf,     // [tokens, value_heads]
    device const float* beta_buf,  // [tokens, value_heads]
    device float* state,           // [value_heads, 128, 128]
    device float* out,             // [tokens, value_heads, 128]
    device float* ckpt_state,      // [value_heads, 128, 128] (unused when ckpt_row == 0)
    constant uint4& cfg,           // (tokens, value_heads, key_heads, ckpt_row)
    threadgroup float* keys,       // [Block * 128]
    threadgroup float* queries,    // [Block * 128]
    threadgroup float* values,     // [Block * 16]
    threadgroup float* gates,      // [2 * Block]
    uint group,
    uint tid,
    ushort lane,
    ushort sg) {
    constexpr uint HEAD_DIM = 128u;
    constexpr uint ROWS = 16u;
    constexpr uint COLS = 16u;
    constexpr uint LANES_PER_ROW = HEAD_DIM / COLS; // 8
    constexpr uint THREADS = 128u;
    constexpr uint GROUPS_PER_HEAD = HEAD_DIM / ROWS; // 8
    constexpr uint QK_VECS_PER_THREAD = (Block * HEAD_DIM) / (THREADS * 4u); // 2 (B=8) or 4 (B=16)
    constexpr uint V_VECS_PER_LANE0 = (Block * ROWS) / (32u * 4u);           // 1 (B=8) or 2 (B=16)

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint raw_key_heads = cfg.z;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint ckpt_row = cfg.w;
    if (tokens == 0u || key_heads == 0u || (value_heads % key_heads) != 0u) {
        return;
    }

    const uint vh = group / GROUPS_PER_HEAD;
    if (vh >= value_heads) {
        return;
    }
    const uint key_repeat = value_heads / key_heads;
    const uint kh = tiled_kv ? (vh % key_heads) : (vh / key_repeat);
    const uint row_base = (group % GROUPS_PER_HEAD) * ROWS;
    const uint row = uint(sg) * (32u / LANES_PER_ROW) + (uint(lane) / LANES_PER_ROW);
    const uint col = (uint(lane) % LANES_PER_ROW) * COLS;

    const ulong key_total = ulong(key_heads) * ulong(HEAD_DIM);
    const ulong value_total = ulong(value_heads) * ulong(HEAD_DIM);
    const ulong conv_stride = 2ul * key_total + value_total;
    const ulong q_head_off = ulong(kh) * ulong(HEAD_DIM);
    const ulong k_head_off = key_total + q_head_off;
    const ulong v_head_off = 2ul * key_total + ulong(vh) * ulong(HEAD_DIM) + ulong(row_base);

    const ulong state_off = (ulong(vh) * ulong(HEAD_DIM) + ulong(row_base + row)) * ulong(HEAD_DIM) + ulong(col);
    device float4* s_ptr = reinterpret_cast<device float4*>(state + state_off);
    float4 s0 = s_ptr[0];
    float4 s1 = s_ptr[1];
    float4 s2 = s_ptr[2];
    float4 s3 = s_ptr[3];

    float4 q_fetch[QK_VECS_PER_THREAD];
    float4 k_fetch[QK_VECS_PER_THREAD];
    float4 v_fetch[V_VECS_PER_LANE0];
    float g_fetch = 0.0f;
    float b_fetch = 0.0f;

    // Metal 3.1 (macOS 14) does not allow C++ lambdas; use local block macros
    // to keep register and threadgroup staging identical to the original loop.
    #define GDN_SCAN_FETCH(START_TOK)                                                     \
        do {                                                                              \
            const uint fetch_start = (START_TOK);                                         \
            _Pragma("unroll")                                                             \
            for (uint n = 0u; n < QK_VECS_PER_THREAD; ++n) {                              \
                const uint elem = (n * THREADS + tid) * 4u;                               \
                const uint tok = fetch_start + (elem >> 7u);                              \
                const uint d = elem & 127u;                                               \
                if (tok < tokens) {                                                       \
                    const ulong row_base_off = ulong(tok) * conv_stride;                  \
                    q_fetch[n] = *reinterpret_cast<device const float4*>(                 \
                        conv + row_base_off + q_head_off + ulong(d));                     \
                    k_fetch[n] = *reinterpret_cast<device const float4*>(                 \
                        conv + row_base_off + k_head_off + ulong(d));                     \
                }                                                                         \
            }                                                                             \
            if (tid < 32u) {                                                              \
                _Pragma("unroll")                                                         \
                for (uint n = 0u; n < V_VECS_PER_LANE0; ++n) {                            \
                    const uint elem = (n * 32u + tid) * 4u;                               \
                    const uint tok = fetch_start + (elem >> 4u);                          \
                    const uint r = elem & 15u;                                            \
                    if (tok < tokens) {                                                   \
                        v_fetch[n] = *reinterpret_cast<device const float4*>(             \
                            conv + ulong(tok) * conv_stride + v_head_off + ulong(r));     \
                    }                                                                     \
                }                                                                         \
            }                                                                             \
            if (tid < Block && fetch_start + tid < tokens) {                              \
                const ulong gi = ulong(fetch_start + tid) * ulong(value_heads) + ulong(vh); \
                g_fetch = g_buf[gi];                                                      \
                b_fetch = beta_buf[gi];                                                   \
            }                                                                             \
        } while (false)

    #define GDN_SCAN_STAGE()                                                              \
        do {                                                                              \
            _Pragma("unroll")                                                             \
            for (uint n = 0u; n < QK_VECS_PER_THREAD; ++n) {                              \
                const uint elem = (n * THREADS + tid) * 4u;                               \
                *reinterpret_cast<threadgroup float4*>(queries + elem) = q_fetch[n];      \
                *reinterpret_cast<threadgroup float4*>(keys + elem) = k_fetch[n];         \
            }                                                                             \
            if (tid < 32u) {                                                              \
                _Pragma("unroll")                                                         \
                for (uint n = 0u; n < V_VECS_PER_LANE0; ++n) {                            \
                    const uint elem = (n * 32u + tid) * 4u;                               \
                    *reinterpret_cast<threadgroup float4*>(values + elem) = v_fetch[n];   \
                }                                                                         \
            }                                                                             \
            if (tid < Block) {                                                            \
                gates[tid] = g_fetch;                                                     \
                gates[Block + tid] = b_fetch;                                             \
            }                                                                             \
        } while (false)

    GDN_SCAN_FETCH(0u);
    GDN_SCAN_STAGE();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint start = 0u; start < tokens; start += Block) {
        const bool more = (start + Block) < tokens;
        if (more) {
            GDN_SCAN_FETCH(start + Block);
        }
        const uint count = min(Block, tokens - start);
        for (uint t = 0u; t < count; ++t) {
            const float d = gates[t];
            const float b = gates[Block + t];
            const threadgroup float4* kp = reinterpret_cast<const threadgroup float4*>(keys + t * HEAD_DIM + col);
            const threadgroup float4* qp = reinterpret_cast<const threadgroup float4*>(queries + t * HEAD_DIM + col);
            const float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
            const float4 q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];

            s0 *= d; s1 *= d; s2 *= d; s3 *= d;
            float4 p = fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3)));
            float mem = (p.x + p.y) + (p.z + p.w);
            mem += simd_shuffle_xor(mem, 1);
            mem += simd_shuffle_xor(mem, 2);
            mem += simd_shuffle_xor(mem, 4);

            const float delta = (values[t * ROWS + row] - mem) * b;
            s0 = fma(k0, delta, s0);
            s1 = fma(k1, delta, s1);
            s2 = fma(k2, delta, s2);
            s3 = fma(k3, delta, s3);

            float4 o = fma(s0, q0, fma(s1, q1, fma(s2, q2, s3 * q3)));
            float res = (o.x + o.y) + (o.z + o.w);
            res += simd_shuffle_xor(res, 1);
            res += simd_shuffle_xor(res, 2);
            res += simd_shuffle_xor(res, 4);

            if ((lane & (LANES_PER_ROW - 1u)) == 0u) {
                out[(ulong(start + t) * ulong(value_heads) + ulong(vh)) * ulong(HEAD_DIM) + ulong(row_base + row)] = res;
            }
            if (ckpt_row != 0u && (start + t + 1u) == ckpt_row) {
                device float4* c_ptr = reinterpret_cast<device float4*>(ckpt_state + state_off);
                c_ptr[0] = s0;
                c_ptr[1] = s1;
                c_ptr[2] = s2;
                c_ptr[3] = s3;
            }
        }
        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GDN_SCAN_STAGE();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef GDN_SCAN_STAGE
    #undef GDN_SCAN_FETCH

    s_ptr[0] = s0;
    s_ptr[1] = s1;
    s_ptr[2] = s2;
    s_ptr[3] = s3;
}

kernel void gdn_scan_prefill_f32_d128(
    device const float* conv [[buffer(0)]],
    device const float* g_buf [[buffer(1)]],
    device const float* beta_buf [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* ckpt_state [[buffer(5)]],
    constant uint4& cfg [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float keys[16u * 128u];
    threadgroup float queries[16u * 128u];
    threadgroup float values[16u * 16u];
    threadgroup float gates[2u * 16u];
    gdn_scan_prefill_f32_d128_impl<16u>(
        conv, g_buf, beta_buf, state, out, ckpt_state, cfg,
        keys, queries, values, gates, group, tid, lane, sg);
}

// ===========================================================================
// Bidirectional Block-Diffusion GDN (BD-GDN) Preview Primitives
//
// Strictly read-only over Genie's canonical `[3, channels]` conv_state and
// `[value_heads, value_dim, key_dim]` FP32 recurrent state `S_b`.
// ===========================================================================

constant uint BD_GDN_MAX_LANES = 8u;
constant uint BD_GDN_MAX_BLOCK_LEN = 32u;
constant uint BD_GDN_CONV_FLAG_LEFT_F32 = 1u << 0;
constant uint BD_GDN_CONV_FLAG_RIGHT_F32 = 1u << 1;

struct BdGdnConv1dParams {
    uint channels;
    uint block_len;
    uint num_lanes;
    uint weight_dtype_flags;
    uint lane_valid_masks[BD_GDN_MAX_LANES];
};

struct BdGdnLocalMemoryParams {
    uint key_heads;
    uint value_heads;
    uint key_dim;
    uint value_dim;
    uint qkv_stride;
    uint block_len;
    uint num_lanes;
    float rms_eps;
    float reference_block_size;
    uint pad0;
    uint pad1;
    uint pad2;
    uint lane_valid_masks[BD_GDN_MAX_LANES];
};

inline uint bd_gdn_effective_mask(uint raw_mask, uint block_len) {
    return (block_len >= 32u) ? raw_mask : (raw_mask & ((1u << block_len) - 1u));
}

inline float bd_gdn_silu(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + exp(-x));
    }
    const float ex = exp(x);
    return (x * ex) / (1.0f + ex);
}

inline float bd_gdn_load_weight(device const uchar* weight, ulong idx, bool is_f32) {
    if (is_f32) {
        return reinterpret_cast<device const float*>(weight)[idx];
    }
    return gdn_bf16_to_f32(reinterpret_cast<device const ushort*>(weight)[idx]);
}

inline void bd_gdn_conv1d_silu_impl(device const float* x,
                                    device const float* lane_conv_state,
                                    device const uchar* conv_weight,
                                    device const uchar* conv_right_weight,
                                    device float* out,
                                    const BdGdnConv1dParams p,
                                    uint3 gid) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint lane = gid.z;
    if (c >= p.channels
        || t >= p.block_len
        || lane >= p.num_lanes
        || p.block_len == 0u
        || p.block_len > BD_GDN_MAX_BLOCK_LEN
        || p.num_lanes == 0u
        || p.num_lanes > BD_GDN_MAX_LANES) {
        return;
    }

    const uint mask = bd_gdn_effective_mask(p.lane_valid_masks[lane], p.block_len);
    const ulong row_stride = ulong(p.channels);
    const ulong lane_base = ulong(lane) * ulong(p.block_len);
    const ulong out_idx = (lane_base + ulong(t)) * row_stride + ulong(c);
    if (((mask >> t) & 1u) == 0u) {
        out[out_idx] = 0.0f;
        return;
    }

    const bool left_f32 = (p.weight_dtype_flags & BD_GDN_CONV_FLAG_LEFT_F32) != 0u;
    const bool right_f32 = (p.weight_dtype_flags & BD_GDN_CONV_FLAG_RIGHT_F32) != 0u;
    float acc = 0.0f;

    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const int tau = int(t) - int(3u - k);
        float tap = 0.0f;
        if (tau < 0) {
            tap = lane_conv_state[ulong(uint(tau + 3)) * row_stride + ulong(c)];
        } else {
            const uint u_tau = uint(tau);
            if (((mask >> u_tau) & 1u) != 0u) {
                tap = x[(lane_base + ulong(u_tau)) * row_stride + ulong(c)];
            }
        }
        const float wk = bd_gdn_load_weight(conv_weight, ulong(c) * 4ul + ulong(k), left_f32);
        acc = fma(wk, tap, acc);
    }

    #pragma unroll
    for (uint r = 0u; r < 3u; ++r) {
        const uint look = t + 1u + r;
        if (look < p.block_len && (((mask >> look) & 1u) != 0u)) {
            const float wr =
                bd_gdn_load_weight(conv_right_weight, ulong(c) * 3ul + ulong(r), right_f32);
            const float x_look = x[(lane_base + ulong(look)) * row_stride + ulong(c)];
            acc = fma(wr, x_look, acc);
        }
    }

    out[out_idx] = bd_gdn_silu(acc);
}

kernel void bd_gdn_conv1d_silu_f32(device const float* x [[buffer(0)]],
                                   device const float* conv_state [[buffer(1)]],
                                   device const uchar* conv_weight [[buffer(2)]],
                                   device const uchar* conv_right_weight [[buffer(3)]],
                                   device float* out [[buffer(4)]],
                                   constant BdGdnConv1dParams& p [[buffer(5)]],
                                   uint3 gid [[thread_position_in_grid]]) {
    if (gid.z >= p.num_lanes || gid.z >= BD_GDN_MAX_LANES) {
        return;
    }
    device const float* lane_conv_state = conv_state + ulong(gid.z) * 3ul * ulong(p.channels);
    bd_gdn_conv1d_silu_impl(x, lane_conv_state, conv_weight, conv_right_weight, out, p, gid);
}

kernel void bd_gdn_conv1d_silu_batched8_f32(device const float* x [[buffer(0)]],
                                            device const float* conv_state0 [[buffer(1)]],
                                            device const float* conv_state1 [[buffer(2)]],
                                            device const float* conv_state2 [[buffer(3)]],
                                            device const float* conv_state3 [[buffer(4)]],
                                            device const float* conv_state4 [[buffer(5)]],
                                            device const float* conv_state5 [[buffer(6)]],
                                            device const float* conv_state6 [[buffer(7)]],
                                            device const float* conv_state7 [[buffer(8)]],
                                            device const uchar* conv_weight [[buffer(9)]],
                                            device const uchar* conv_right_weight [[buffer(10)]],
                                            device float* out [[buffer(11)]],
                                            constant BdGdnConv1dParams& p [[buffer(12)]],
                                            uint3 gid [[thread_position_in_grid]]) {
    if (gid.z >= p.num_lanes || gid.z >= BD_GDN_MAX_LANES) {
        return;
    }
    device const float* lane_conv_state = conv_state0;
    switch (gid.z) {
        case 0u: lane_conv_state = conv_state0; break;
        case 1u: lane_conv_state = conv_state1; break;
        case 2u: lane_conv_state = conv_state2; break;
        case 3u: lane_conv_state = conv_state3; break;
        case 4u: lane_conv_state = conv_state4; break;
        case 5u: lane_conv_state = conv_state5; break;
        case 6u: lane_conv_state = conv_state6; break;
        default: lane_conv_state = conv_state7; break;
    }
    bd_gdn_conv1d_silu_impl(x, lane_conv_state, conv_weight, conv_right_weight, out, p, gid);
}

inline float4 bd_gdn_load_state_row_128(device const float* lane_state,
                                        ulong vh_off,
                                        uint dv_r,
                                        uint value_dim,
                                        ushort lane,
                                        bool aligned16) {
    if (dv_r >= value_dim) {
        return float4(0.0f);
    }
    device const float* s_row = lane_state + (vh_off + ulong(dv_r)) * 128ul;
    if (aligned16) {
        return reinterpret_cast<device const float4*>(s_row)[lane];
    }
    const uint dk0 = uint(lane) * 4u;
    return float4(s_row[dk0], s_row[dk0 + 1u], s_row[dk0 + 2u], s_row[dk0 + 3u]);
}

inline float4 bd_gdn_load_s4(device const float* s_row,
                             uint key_dim,
                             uint sub_lane,
                             uint c_base) {
    float4 v = float4(0.0f);
    const uint dk0 = sub_lane + c_base * 8u;
    if (dk0 < key_dim) { v.x = s_row[dk0]; }
    if (dk0 + 8u < key_dim) { v.y = s_row[dk0 + 8u]; }
    if (dk0 + 16u < key_dim) { v.z = s_row[dk0 + 16u]; }
    if (dk0 + 24u < key_dim) { v.w = s_row[dk0 + 24u]; }
    return v;
}

inline float bd_gdn_dot_s4(float4 sv,
                           threadgroup const float* q_row,
                           uint key_dim,
                           uint sub_lane,
                           uint c_base,
                           float acc) {
    const uint dk0 = sub_lane + c_base * 8u;
    if (dk0 < key_dim) { acc = fma(sv.x, q_row[dk0], acc); }
    if (dk0 + 8u < key_dim) { acc = fma(sv.y, q_row[dk0 + 8u], acc); }
    if (dk0 + 16u < key_dim) { acc = fma(sv.z, q_row[dk0 + 16u], acc); }
    if (dk0 + 24u < key_dim) { acc = fma(sv.w, q_row[dk0 + 24u], acc); }
    return acc;
}

inline __attribute__((always_inline)) void bd_gdn_local_memory_impl(
                                     device const float* qkv,
                                     device const float* lane_state,
                                     device const float* logit_scale,
                                     device const float* history_bias,
                                     device const float* history_c,
                                     device float* out,
                                     constant BdGdnLocalMemoryParams& p,
                                     threadgroup float (*tg_q_hat)[128],
                                     threadgroup float (*tg_probs)[33],
                                     threadgroup float (*tg_r)[16],
                                     uint3 tgid,
                                     uint tid,
                                     ushort sg,
                                     ushort lane) {
    const uint vh = tgid.x;
    const uint dv_base = tgid.y * 16u;
    const uint batch_lane = tgid.z;
    const uint raw_key_heads = p.key_heads;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    if (vh >= p.value_heads
        || dv_base >= p.value_dim
        || batch_lane >= p.num_lanes
        || key_heads == 0u
        || p.value_heads == 0u
        || (p.value_heads % key_heads) != 0u
        || p.key_dim == 0u
        || p.key_dim > 128u
        || p.block_len == 0u
        || p.block_len > BD_GDN_MAX_BLOCK_LEN
        || p.num_lanes == 0u
        || p.num_lanes > BD_GDN_MAX_LANES) {
        return;
    }

    const uint mask = bd_gdn_effective_mask(p.lane_valid_masks[batch_lane], p.block_len);
    const uint out_stride = p.value_heads * p.value_dim;
    const uint dv_local = tid >> 3u;
    const uint sub_lane = tid & 7u;
    const uint dv_global = dv_base + dv_local;

    if (mask == 0u) {
        if (sub_lane == 0u && dv_global < p.value_dim) {
            const ulong row_head_off = ulong(vh) * ulong(p.value_dim) + ulong(dv_global);
            for (uint i = 0u; i < p.block_len; ++i) {
                out[(ulong(batch_lane) * ulong(p.block_len) + ulong(i)) * ulong(out_stride)
                    + row_head_off] = 0.0f;
            }
        }
        return;
    }

    const uint gqa_ratio = p.value_heads / key_heads;
    const uint kh = tiled_kv ? (vh % key_heads) : (vh / gqa_ratio);
    const uint key_total = key_heads * p.key_dim;
    const uint valid_count = max(popcount(mask), 1u);
    const float l_scale = logit_scale[vh];
    const float l_hist =
        history_bias[vh] + history_c[vh] * log(float(valid_count) / p.reference_block_size);

    // Step 1: Load and unit-L2-normalize raw post-conv Q (`sum_sq + rms_eps`, without 1/sqrt(d_k)).
    if (p.key_dim == 128u) {
        const ulong q_head_off = ulong(kh) * 128ul;
        for (uint i = sg; i < p.block_len; i += 4u) {
            float4 qv = float4(0.0f);
            if (((mask >> i) & 1u) != 0u) {
                device const float* q_ptr = qkv
                    + ulong(batch_lane * p.block_len + i) * ulong(p.qkv_stride)
                    + q_head_off;
                if ((reinterpret_cast<ulong>(q_ptr) & 15ul) == 0ul) {
                    qv = reinterpret_cast<device const float4*>(q_ptr)[lane];
                } else {
                    const uint dk0 = lane * 4u;
                    qv = float4(q_ptr[dk0], q_ptr[dk0 + 1u], q_ptr[dk0 + 2u], q_ptr[dk0 + 3u]);
                }
                const float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
                qv *= rsqrt(simd_sum(sq) + p.rms_eps);
            }
            *reinterpret_cast<threadgroup float4*>(&tg_q_hat[i][lane * 4u]) = qv;
        }
    } else {
        const ulong q_head_off = ulong(kh) * ulong(p.key_dim);
        for (uint i = sg; i < p.block_len; i += 4u) {
            if (((mask >> i) & 1u) != 0u) {
                device const float* q_ptr = qkv
                    + ulong(batch_lane * p.block_len + i) * ulong(p.qkv_stride)
                    + q_head_off;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                float sq = 0.0f;
                if (lane + 0u < p.key_dim) { q0 = q_ptr[lane + 0u]; sq = fma(q0, q0, sq); }
                if (lane + 32u < p.key_dim) { q1 = q_ptr[lane + 32u]; sq = fma(q1, q1, sq); }
                if (lane + 64u < p.key_dim) { q2 = q_ptr[lane + 64u]; sq = fma(q2, q2, sq); }
                if (lane + 96u < p.key_dim) { q3 = q_ptr[lane + 96u]; sq = fma(q3, q3, sq); }
                const float inv_norm = rsqrt(simd_sum(sq) + p.rms_eps);
                if (lane + 0u < p.key_dim) { tg_q_hat[i][lane + 0u] = q0 * inv_norm; }
                if (lane + 32u < p.key_dim) { tg_q_hat[i][lane + 32u] = q1 * inv_norm; }
                if (lane + 64u < p.key_dim) { tg_q_hat[i][lane + 64u] = q2 * inv_norm; }
                if (lane + 96u < p.key_dim) { tg_q_hat[i][lane + 96u] = q3 * inv_norm; }
            } else {
                if (lane + 0u < p.key_dim) { tg_q_hat[i][lane + 0u] = 0.0f; }
                if (lane + 32u < p.key_dim) { tg_q_hat[i][lane + 32u] = 0.0f; }
                if (lane + 64u < p.key_dim) { tg_q_hat[i][lane + 64u] = 0.0f; }
                if (lane + 96u < p.key_dim) { tg_q_hat[i][lane + 96u] = 0.0f; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Stream read-only S_b once into registers and stage r_i = (S_b @ q_hat_i) / sqrt(d_k)
    // in TG SRAM (`tg_r`) for `sub_lane == 0u`, avoiding runtime-indexed private-stack spills.
    const float inv_sqrt_dk = rsqrt(float(p.key_dim));

    if (p.key_dim == 128u) {
        const ulong vh_off = ulong(vh) * ulong(p.value_dim);
        const uint row0 = dv_base + uint(sg) * 4u;
        const bool aligned16 = (reinterpret_cast<ulong>(lane_state) & 15ul) == 0ul;
        const float4 s0 =
            bd_gdn_load_state_row_128(lane_state, vh_off, row0 + 0u, p.value_dim, lane, aligned16);
        const float4 s1 =
            bd_gdn_load_state_row_128(lane_state, vh_off, row0 + 1u, p.value_dim, lane, aligned16);
        const float4 s2 =
            bd_gdn_load_state_row_128(lane_state, vh_off, row0 + 2u, p.value_dim, lane, aligned16);
        const float4 s3 =
            bd_gdn_load_state_row_128(lane_state, vh_off, row0 + 3u, p.value_dim, lane, aligned16);

        for (uint i = 0u; i < p.block_len; ++i) {
            if (((mask >> i) & 1u) != 0u) {
                const float4 qv =
                    *reinterpret_cast<threadgroup const float4*>(&tg_q_hat[i][uint(lane) * 4u]);
                const float4 p0 = s0 * qv;
                const float4 p1 = s1 * qv;
                const float4 p2 = s2 * qv;
                const float4 p3 = s3 * qv;
                const float d0 = (p0.x + p0.y) + (p0.z + p0.w);
                const float d1 = (p1.x + p1.y) + (p1.z + p1.w);
                const float d2 = (p2.x + p2.y) + (p2.z + p2.w);
                const float d3 = (p3.x + p3.y) + (p3.z + p3.w);

                // Butterfly 4-row reduction across the 32 lanes: lanes 0..7 -> row 0,
                // 8..15 -> row 1, 16..23 -> row 2, 24..31 -> row 3 (`sub_lane == 0` writes).
                const bool hi16 = (lane & 16u) != 0u;
                const float recv_a = simd_shuffle_xor(hi16 ? d0 : d2, ushort(16));
                const float recv_b = simd_shuffle_xor(hi16 ? d1 : d3, ushort(16));
                const float q0 = (hi16 ? d2 : d0) + recv_a;
                const float q1 = (hi16 ? d3 : d1) + recv_b;
                const bool hi8 = (lane & 8u) != 0u;
                const float recv_c = simd_shuffle_xor(hi8 ? q0 : q1, ushort(8));
                float acc = (hi8 ? q1 : q0) + recv_c;
                acc += simd_shuffle_xor(acc, ushort(4));
                acc += simd_shuffle_xor(acc, ushort(2));
                acc += simd_shuffle_xor(acc, ushort(1));
                if (sub_lane == 0u && dv_global < p.value_dim) {
                    tg_r[i][dv_local] = acc * inv_sqrt_dk;
                }
            }
        }
    } else {
        float4 sv0 = float4(0.0f);
        float4 sv1 = float4(0.0f);
        float4 sv2 = float4(0.0f);
        float4 sv3 = float4(0.0f);
        if (dv_global < p.value_dim) {
            device const float* s_row =
                lane_state + (ulong(vh) * ulong(p.value_dim) + ulong(dv_global)) * ulong(p.key_dim);
            sv0 = bd_gdn_load_s4(s_row, p.key_dim, sub_lane, 0u);
            sv1 = bd_gdn_load_s4(s_row, p.key_dim, sub_lane, 4u);
            sv2 = bd_gdn_load_s4(s_row, p.key_dim, sub_lane, 8u);
            sv3 = bd_gdn_load_s4(s_row, p.key_dim, sub_lane, 12u);
        }
        for (uint i = 0u; i < p.block_len; ++i) {
            if (((mask >> i) & 1u) != 0u) {
                float acc = 0.0f;
                acc = bd_gdn_dot_s4(sv0, tg_q_hat[i], p.key_dim, sub_lane, 0u, acc);
                acc = bd_gdn_dot_s4(sv1, tg_q_hat[i], p.key_dim, sub_lane, 4u, acc);
                acc = bd_gdn_dot_s4(sv2, tg_q_hat[i], p.key_dim, sub_lane, 8u, acc);
                acc = bd_gdn_dot_s4(sv3, tg_q_hat[i], p.key_dim, sub_lane, 12u, acc);
                acc += simd_shuffle_xor(acc, ushort(1));
                acc += simd_shuffle_xor(acc, ushort(2));
                acc += simd_shuffle_xor(acc, ushort(4));
                if (sub_lane == 0u && dv_global < p.value_dim) {
                    tg_r[i][dv_local] = acc * inv_sqrt_dk;
                }
            }
        }
    }

    // Step 3a: Load and L2-normalize K, compute intra-block logits l_{i,j} = logit_scale * (q_hat_i . k_hat_j).
    const ulong k_head_off = ulong(key_total) + ulong(kh) * ulong(p.key_dim);
    if (p.key_dim == 128u) {
        for (uint j = sg; j < p.block_len; j += 4u) {
            if (((mask >> j) & 1u) == 0u) {
                if (lane < p.block_len) {
                    tg_probs[lane][j] = as_type<float>(0xFF800000u);
                }
                continue;
            }
            device const float* k_ptr = qkv
                + ulong(batch_lane * p.block_len + j) * ulong(p.qkv_stride)
                + k_head_off;
            float4 kv;
            if ((reinterpret_cast<ulong>(k_ptr) & 15ul) == 0ul) {
                kv = reinterpret_cast<device const float4*>(k_ptr)[lane];
            } else {
                const uint dk0 = lane * 4u;
                kv = float4(k_ptr[dk0], k_ptr[dk0 + 1u], k_ptr[dk0 + 2u], k_ptr[dk0 + 3u]);
            }
            const float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
            kv *= rsqrt(simd_sum(sq) + p.rms_eps);
            for (uint i = 0u; i < p.block_len; ++i) {
                if (((mask >> i) & 1u) != 0u) {
                    const float4 qv =
                        *reinterpret_cast<threadgroup const float4*>(&tg_q_hat[i][lane * 4u]);
                    const float4 prod = qv * kv;
                    const float dot_val = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                    if (lane == 0u) {
                        tg_probs[i][j] = l_scale * dot_val;
                    }
                } else if (lane == 0u) {
                    tg_probs[i][j] = as_type<float>(0xFF800000u);
                }
            }
        }
    } else {
        for (uint j = sg; j < p.block_len; j += 4u) {
            if (((mask >> j) & 1u) == 0u) {
                if (lane < p.block_len) {
                    tg_probs[lane][j] = as_type<float>(0xFF800000u);
                }
                continue;
            }
            device const float* k_ptr = qkv
                + ulong(batch_lane * p.block_len + j) * ulong(p.qkv_stride)
                + k_head_off;
            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            float sq = 0.0f;
            if (lane + 0u < p.key_dim) { k0 = k_ptr[lane + 0u]; sq = fma(k0, k0, sq); }
            if (lane + 32u < p.key_dim) { k1 = k_ptr[lane + 32u]; sq = fma(k1, k1, sq); }
            if (lane + 64u < p.key_dim) { k2 = k_ptr[lane + 64u]; sq = fma(k2, k2, sq); }
            if (lane + 96u < p.key_dim) { k3 = k_ptr[lane + 96u]; sq = fma(k3, k3, sq); }
            const float inv_norm = rsqrt(simd_sum(sq) + p.rms_eps);
            k0 *= inv_norm;
            k1 *= inv_norm;
            k2 *= inv_norm;
            k3 *= inv_norm;
            for (uint i = 0u; i < p.block_len; ++i) {
                if (((mask >> i) & 1u) != 0u) {
                    float part = 0.0f;
                    if (lane + 0u < p.key_dim) { part = fma(tg_q_hat[i][lane + 0u], k0, part); }
                    if (lane + 32u < p.key_dim) { part = fma(tg_q_hat[i][lane + 32u], k1, part); }
                    if (lane + 64u < p.key_dim) { part = fma(tg_q_hat[i][lane + 64u], k2, part); }
                    if (lane + 96u < p.key_dim) { part = fma(tg_q_hat[i][lane + 96u], k3, part); }
                    const float dot_val = simd_sum(part);
                    if (lane == 0u) {
                        tg_probs[i][j] = l_scale * dot_val;
                    }
                } else if (lane == 0u) {
                    tg_probs[i][j] = as_type<float>(0xFF800000u);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3b: Joint (block_len + 1) softmax on tg_probs and stage V tile into dead tg_q_hat.
    for (uint i = sg; i < p.block_len; i += 4u) {
        if (((mask >> i) & 1u) == 0u) {
            if (lane < p.block_len) {
                tg_probs[i][lane] = 0.0f;
            }
            if (lane == 0u) {
                tg_probs[i][32] = 0.0f;
            }
            continue;
        }
        const bool j_valid = (lane < p.block_len) && (((mask >> lane) & 1u) != 0u);
        const float logit_j = j_valid ? tg_probs[i][lane] : l_hist;
        const float m_i = simd_max(max(logit_j, l_hist));
        const float e_j = j_valid ? precise::exp(logit_j - m_i) : 0.0f;
        const float e_hist = precise::exp(l_hist - m_i);
        const float z_i = e_hist + simd_sum(e_j);
        const float inv_z = (z_i > 0.0f) ? (1.0f / z_i) : 0.0f;
        if (lane < p.block_len) {
            tg_probs[i][lane] = e_j * inv_z;
        }
        if (lane == 0u) {
            tg_probs[i][32] = e_hist * inv_z;
        }
    }

    const ulong v_head_off = ulong(2u * key_total) + ulong(vh) * ulong(p.value_dim);
    const uint total_v_elems = p.block_len * 16u;
    for (uint elem = tid; elem < total_v_elems; elem += 128u) {
        const uint j = elem >> 4u;
        const uint dv_off = elem & 15u;
        const uint dv_idx = dv_base + dv_off;
        float v_val = 0.0f;
        if (dv_idx < p.value_dim && (((mask >> j) & 1u) != 0u)) {
            v_val = qkv[ulong(batch_lane * p.block_len + j) * ulong(p.qkv_stride)
                        + v_head_off + ulong(dv_idx)];
        }
        tg_q_hat[j][dv_off] = v_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Weighted sum y_i = p_hist * r_i + sum_j p_{i,j} * v_j.
    if (dv_global < p.value_dim) {
        const ulong row_head_off = ulong(vh) * ulong(p.value_dim) + ulong(dv_global);
        for (uint i = 0u; i < p.block_len; ++i) {
            const ulong out_idx =
                (ulong(batch_lane) * ulong(p.block_len) + ulong(i)) * ulong(out_stride)
                + row_head_off;
            if (((mask >> i) & 1u) == 0u) {
                if (sub_lane == 0u) {
                    out[out_idx] = 0.0f;
                }
                continue;
            }
            float acc = 0.0f;
            for (uint j = sub_lane; j < p.block_len; j += 8u) {
                acc = fma(tg_probs[i][j], tg_q_hat[j][dv_local], acc);
            }
            acc += simd_shuffle_xor(acc, ushort(1));
            acc += simd_shuffle_xor(acc, ushort(2));
            acc += simd_shuffle_xor(acc, ushort(4));
            if (sub_lane == 0u) {
                out[out_idx] = fma(tg_probs[i][32], tg_r[i][dv_local], acc);
            }
        }
    }
}

kernel void bd_gdn_local_memory_f32(device const float* qkv [[buffer(0)]],
                                    device const float* state [[buffer(1)]],
                                    device const float* logit_scale [[buffer(2)]],
                                    device const float* history_bias [[buffer(3)]],
                                    device const float* history_c [[buffer(4)]],
                                    device float* out [[buffer(5)]],
                                    constant BdGdnLocalMemoryParams& p [[buffer(6)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    if (tgid.z >= p.num_lanes || tgid.z >= BD_GDN_MAX_LANES) {
        return;
    }
    threadgroup float tg_q_hat[BD_GDN_MAX_BLOCK_LEN][128];
    threadgroup float tg_probs[BD_GDN_MAX_BLOCK_LEN][33];
    threadgroup float tg_r[BD_GDN_MAX_BLOCK_LEN][16];
    const ulong lane_state_elems =
        ulong(p.value_heads) * ulong(p.value_dim) * ulong(p.key_dim);
    device const float* lane_state = state + ulong(tgid.z) * lane_state_elems;
    bd_gdn_local_memory_impl(
        qkv, lane_state, logit_scale, history_bias, history_c, out, p,
        tg_q_hat, tg_probs, tg_r, tgid, tid, sg, lane);
}

kernel void bd_gdn_local_memory_batched8_f32(device const float* qkv [[buffer(0)]],
                                             device const float* state0 [[buffer(1)]],
                                             device const float* state1 [[buffer(2)]],
                                             device const float* state2 [[buffer(3)]],
                                             device const float* state3 [[buffer(4)]],
                                             device const float* state4 [[buffer(5)]],
                                             device const float* state5 [[buffer(6)]],
                                             device const float* state6 [[buffer(7)]],
                                             device const float* state7 [[buffer(8)]],
                                             device const float* logit_scale [[buffer(9)]],
                                             device const float* history_bias [[buffer(10)]],
                                             device const float* history_c [[buffer(11)]],
                                             device float* out [[buffer(12)]],
                                             constant BdGdnLocalMemoryParams& p [[buffer(13)]],
                                             uint3 tgid [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    if (tgid.z >= p.num_lanes || tgid.z >= BD_GDN_MAX_LANES) {
        return;
    }
    threadgroup float tg_q_hat[BD_GDN_MAX_BLOCK_LEN][128];
    threadgroup float tg_probs[BD_GDN_MAX_BLOCK_LEN][33];
    threadgroup float tg_r[BD_GDN_MAX_BLOCK_LEN][16];
    device const float* lane_state = state0;
    switch (tgid.z) {
        case 0u: lane_state = state0; break;
        case 1u: lane_state = state1; break;
        case 2u: lane_state = state2; break;
        case 3u: lane_state = state3; break;
        case 4u: lane_state = state4; break;
        case 5u: lane_state = state5; break;
        case 6u: lane_state = state6; break;
        default: lane_state = state7; break;
    }
    bd_gdn_local_memory_impl(
        qkv, lane_state, logit_scale, history_bias, history_c, out, p,
        tg_q_hat, tg_probs, tg_r, tgid, tid, sg, lane);
}
