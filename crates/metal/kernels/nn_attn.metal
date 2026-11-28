// Full-attention kernels: partial rotary embedding, KV cache writes, and the
// causal attention read itself.
//
// One code path serves both prefill and decode: `tokens` is the number of
// positions being written now, and every new position may attend to all cached
// positions at or before itself. Decode is the `tokens == 1` case.
//
// Rotary embedding follows MLX's non-traditional convention, which is what
// `traditional=False` selects: the first `rotary_dim` elements of a head split
// into two halves, and element i pairs with element i + rotary_dim / 2. The
// frequency for that pair is `base^(-2i / rotary_dim)`. Adjacent pairing is the
// *traditional* convention and is not what this model uses.

#include <metal_stdlib>

using namespace metal;

// Split a gated projection into its query and gate halves.
//
// `q_proj` emits [tokens, heads, 2 * head_dim]: per head, the query occupies
// the first `head_dim` elements and the output gate the second. One lane per
// output element writes each half into its own contiguous buffer, so every
// later kernel sees a plain [tokens, heads, head_dim] row.
kernel void split_qgate(device const float* qg [[buffer(0)]],
                        device float* q [[buffer(1)]],
                        device float* gate [[buffer(2)]],
                        constant uint3& cfg [[buffer(3)]],  // (tokens, heads, head_dim)
                        uint index [[thread_position_in_grid]]) {
    uint head_dim = cfg.z;
    uint heads = cfg.y;
    uint span = heads * 2 * head_dim;
    if (index >= cfg.x * heads * head_dim) {
        return;
    }
    uint i = index % head_dim;
    uint rest = index / head_dim;
    uint h = rest % heads;
    uint t = rest / heads;
    uint src = t * span + h * (2 * head_dim) + i;
    q[index] = qg[src];
    gate[index] = qg[src + head_dim];
}

// Rotary on the query half of a gated projection.
//
// The input is [tokens, heads, head_dim]: the query half `split_qgate`
// wrote. Only the first `rotary_dim` elements rotate; the rest pass through.
kernel void rope_q(device const float* qg [[buffer(0)]],
                   device float* out [[buffer(1)]],
                   constant uint3& cfg [[buffer(2)]],   // (heads, head_dim, tokens)
                   constant uint3& cfg2 [[buffer(3)]],  // (rotary_dim, offset, unused)
                   constant float& theta_base [[buffer(4)]],
                   uint index [[thread_position_in_grid]]) {
    uint tokens = cfg.z;
    uint rotary_dim = cfg2.x;
    uint offset = cfg2.y;
    uint span = cfg.y;  // elements per head in the query half
    if (index >= tokens * cfg.x * span) {
        return;
    }
    uint i = index % span;
    uint rest = index / span;
    uint t = rest / cfg.x;
    uint base = (rest) * span + i;

    uint rot_half = rotary_dim / 2;
    if (i >= rotary_dim) {
        out[base] = qg[base];
        return;
    }
    if (i >= rot_half) {
        return;  // the upper half is written by its partner in the lower half
    }
    float pos = float(offset + t);
    float freq = pos * pow(theta_base, -2.0f * float(i) / float(rotary_dim));
    float c = cos(freq);
    float s = sin(freq);
    float x0 = qg[base];
    float x1 = qg[base + rot_half];
    out[base] = x0 * c - x1 * s;
    out[base + rot_half] = x0 * s + x1 * c;
}

// Rotary on the keys, writing straight into the cache at `offset`.
kernel void rope_k(device const float* k [[buffer(0)]],
                   device float* cache [[buffer(1)]],
                   constant uint3& cfg [[buffer(2)]],   // (heads, head_dim, tokens)
                   constant uint2& cfg2 [[buffer(3)]],  // (rotary_dim, offset)
                   constant float& theta_base [[buffer(4)]],
                   uint index [[thread_position_in_grid]]) {
    uint head_dim = cfg.y;
    uint tokens = cfg.z;
    uint rotary_dim = cfg2.x;
    uint offset = cfg2.y;
    uint span = head_dim;
    if (index >= tokens * cfg.x * span) {
        return;
    }
    uint i = index % span;
    uint rest = index / span;
    uint h = rest % cfg.x;
    uint t = rest / cfg.x;

    uint src_base = rest * span + i;
    uint dst_base = (offset + t) * (cfg.x * span) + h * span + i;

    uint rot_half = rotary_dim / 2;
    if (i >= rotary_dim) {
        cache[dst_base] = k[src_base];
        return;
    }
    if (i >= rot_half) {
        return;
    }
    float pos = float(offset + t);
    float freq = pos * pow(theta_base, -2.0f * float(i) / float(rotary_dim));
    float c = cos(freq);
    float s = sin(freq);
    float x0 = k[src_base];
    float x1 = k[src_base + rot_half];
    cache[dst_base] = x0 * c - x1 * s;
    cache[dst_base + rot_half] = x0 * s + x1 * c;
}

// Values are not rotated; they are written straight into the cache.
kernel void cache_write_v(device const float* v [[buffer(0)]],
                          device float* cache [[buffer(1)]],
                          constant uint3& cfg [[buffer(2)]],   // (heads, head_dim, tokens)
                          constant uint& cfg2 [[buffer(3)]],  // offset
                          uint index [[thread_position_in_grid]]) {
    uint head_dim = cfg.y;
    uint tokens = cfg.z;
    uint offset = cfg2;
    uint span = head_dim;
    if (index >= tokens * cfg.x * span) {
        return;
    }
    uint i = index % span;
    uint rest = index / span;
    uint h = rest % cfg.x;
    uint t = rest / cfg.x;
    cache[(offset + t) * (cfg.x * span) + h * span + i] = v[rest * span + i];
}

// The lanes one query head's dimensions are split by.
//
// The head's row is `head_dim` wide and the lane count divides it, so each
// lane owns a contiguous run of the row and the warp reads the whole row in
// one go.
constant uint ATTENTION_LANES = 32;

// The dims one lane may own.
//
// The bound is a compile-time ceiling rather than a shape, so the accumulator
// below is an unrolled register array instead of a private-memory one. A head
// narrower than the ceiling leaves the surplus lanes idle.
constant uint ATTENTION_DIMS_PER_LANE = 16;

// Causal attention over the KV cache.
//
// # One simdgroup owns one query head
//
// The kernel used to give one lane to each (token, query head), and each lane
// walked the whole visible cache twice: once for the running maximum and once
// for the weighted sum. A prefill that feeds one token at a time therefore ran
// the whole attention layer on `qheads` threads — twenty-four of them — while
// every one of them walked a cache that grows with the prompt. The work was
// serial in the length of the context and the device was idle next to it.
//
// One simdgroup now owns one query head. The head's dimensions are split
// across the lanes, so each lane folds a quarter of the dot product and
// `simd_sum` folds the simdgroup around it, and each lane keeps its own
// columns of the output in registers.
//
// # The reduction is split, and split is the point
//
// The dot product is now a sum of per-lane partial sums rather than one
// lane's plain loop, so the two agree on the same cache to a tolerance rather
// than bit for bit. That is the contract the acceptance comparator already
// states for a reordered f32 sum.
//
// The order of the cache rows is untouched: the running maximum still walks
// the visible rows in order, and so does the weighted sum. A maximum that
// changed because two scores were nearly tied would scale every weight and
// the denominator by the same factor, so the normalised output would not
// move.
kernel void attention(device const float* q [[buffer(0)]],        // [tokens, qheads, head_dim]
                      device const float* kcache [[buffer(1)]],   // [capacity, kheads, head_dim]
                      device const float* vcache [[buffer(2)]],   // [capacity, kheads, head_dim]
                      device float* out [[buffer(3)]],            // [tokens, qheads, head_dim]
                      constant uint4& cfg [[buffer(4)]],          // (tokens, qheads, head_dim, offset)
                      constant uint2& cfg2 [[buffer(5)]],         // (kheads, capacity)
                      constant float& scale [[buffer(6)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint2 lane [[thread_position_in_threadgroup]]) {
    uint t = group.x;
    uint h = group.y;
    uint lane_index = lane.x;
    uint head_dim = cfg.z;
    uint offset = cfg.w;
    uint kheads = cfg2.x;
    if (t >= cfg.x || h >= cfg.y) {
        return;
    }

    uint repeat = cfg.y / kheads;
    uint kvh = h / repeat;

    device const float* qrow = q + (t * cfg.y + h) * head_dim;
    uint visible = offset + t + 1;

    // The columns of the head this lane owns.
    uint per_lane = head_dim / ATTENTION_LANES;
    uint first = lane_index * per_lane;

    float running_max = -INFINITY;
    for (uint j = 0; j < visible; ++j) {
        device const float* krow = kcache + (j * kheads + kvh) * head_dim;
        float partial = 0.0f;
        for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
            if (i < per_lane) {
                partial = fma(qrow[first + i], krow[first + i], partial);
            }
        }
        float dot = simd_sum(partial);
        running_max = max(running_max, dot * scale);
    }

    // The columns of the output this lane owns, in registers.
    float accumulated[ATTENTION_DIMS_PER_LANE];
    for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
        accumulated[i] = 0.0f;
    }

    float denominator = 0.0f;
    for (uint j = 0; j < visible; ++j) {
        device const float* krow = kcache + (j * kheads + kvh) * head_dim;
        float partial = 0.0f;
        for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
            if (i < per_lane) {
                partial = fma(qrow[first + i], krow[first + i], partial);
            }
        }
        float dot = simd_sum(partial);
        float weight = exp(dot * scale - running_max);
        denominator += weight;
        device const float* vrow = vcache + (j * kheads + kvh) * head_dim;
        for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
            if (i < per_lane) {
                accumulated[i] = fma(weight, vrow[first + i], accumulated[i]);
            }
        }
    }

    float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    device float* orow = out + (t * cfg.y + h) * head_dim;
    for (uint i = 0; i < ATTENTION_DIMS_PER_LANE; ++i) {
        if (i < per_lane) {
            orow[first + i] = accumulated[i] * inverse;
        }
    }
}

// ---------------------------------------------------------------------------
// The GQA prefill attention
// ---------------------------------------------------------------------------

// The head width the GQA prefill kernel stages.
//
// The staged tile is indexed by whole rows of this width and the cooperative
// loads cover it in float4 vectors, so the host routes heads of exactly this
// width to the kernel and no other.
constant uint ATTENTION_GQA_HEAD_DIM = 256;

// The cache rows one GQA threadgroup stages into threadgroup memory.
constant uint ATTENTION_GQA_TILE_ROWS = 8;

// The float4 vectors one staged cache row covers.
constant uint ATTENTION_GQA_ROW_VECTORS = ATTENTION_GQA_HEAD_DIM / 4;

// One threadgroup owns one query row and the group of query heads that
// shares one key-value head.
//
// The kernel above gives one simdgroup to one (query, head) pair, and every
// one of those simdgroups then walks the whole visible cache on its own. A
// GQA prefill repeats that walk once per query head for rows that read the
// same cache rows: the query heads of one key-value head. This kernel gives
// the whole group one threadgroup, stages eight cache rows into threadgroup
// memory once, and lets the group's simdgroups share the tile, so a cache
// row is read from device memory once per query row instead of once per
// query head.
//
// The arithmetic is the kernel above's, lane for lane, so the outputs are
// bitwise identical on the same operands:
//
// - one 32-lane simdgroup still owns the per-lane columns of one
//   (query, head) pair and writes exactly those columns back;
// - the visible rows are still visited in ascending absolute order, twice,
//   with one fused multiply-add per owned column, one `simd_sum`, one
//   running maximum, one `exp`, one denominator add, and one weighted-V
//   fused multiply-add per owned column, in that order;
// - the lane's own columns are two whole float4 vectors at the staged head
//   width, so the staged tile and the query row are read as vectors: the
//   dot folds eight scalar fused multiply-adds in the input's order, and
//   the weighted sum accumulates a componentwise float4 fused multiply-add
//   whose components visit the same columns in the same order — a quarter
//   of the threadgroup read instructions and no arithmetic moves;
// - the query row enters per-lane registers before the two passes instead
//   of being re-read from device memory, which moves no arithmetic;
// - the normalisation and the output multiply are unchanged.
//
// The grid is exactly (tokens, key-value heads), so every simdgroup is
// active for any token count, and any offset and any token count are
// supported: `visible = offset + t + 1`. The host routes only multi-token
// GQA prefill calls of the staged head width here, and a decode keeps the
// kernel above for its occupancy.
kernel void attention_gqa(
    device const float* q [[buffer(0)]],          // [tokens, qheads, head_dim]
    device const float4* kcache [[buffer(1)]],    // [capacity, kheads, head_dim]
    device const float4* vcache [[buffer(2)]],    // [capacity, kheads, head_dim]
    device float* out [[buffer(3)]],              // [tokens, qheads, head_dim]
    constant uint4& cfg [[buffer(4)]],            // (tokens, qheads, head_dim, offset)
    constant uint2& cfg2 [[buffer(5)]],           // (kheads, capacity)
    constant float& scale [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint repeat = cfg.y / cfg2.x;
    const uint GROUP_THREADS = repeat * ATTENTION_LANES;
    const uint t = group.x;
    const uint h = group.y * repeat + simd;
    const uint kvh = group.y;
    const uint visible = cfg.w + t + 1;

    threadgroup float4 staged_k[ATTENTION_GQA_TILE_ROWS * ATTENTION_GQA_ROW_VECTORS];
    threadgroup float4 staged_v[ATTENTION_GQA_TILE_ROWS * ATTENTION_GQA_ROW_VECTORS];

    device const float* qrow = q + (t * cfg.y + h) * cfg.z;
    // The host routes only the staged head width here, so each lane owns
    // eight columns: two whole float4 vectors on a float4 boundary. The two
    // passes fold those eight columns as eight scalar fused multiply-adds in
    // the input's order, which is the order the scalar reads folded them in.
    const device float4* qvec = reinterpret_cast<const device float4*>(qrow);
    const float4 q0 = qvec[lane * 2 + 0];
    const float4 q1 = qvec[lane * 2 + 1];

    float running_max = -INFINITY;
    for (uint base = 0; base < visible; base += ATTENTION_GQA_TILE_ROWS) {
        const uint loaded = min(ATTENTION_GQA_TILE_ROWS, visible - base);
        for (uint index = tid; index < loaded * ATTENTION_GQA_ROW_VECTORS;
             index += GROUP_THREADS) {
            const uint r = index / ATTENTION_GQA_ROW_VECTORS;
            staged_k[index] =
                kcache[((base + r) * cfg2.x + kvh) * ATTENTION_GQA_ROW_VECTORS
                       + index % ATTENTION_GQA_ROW_VECTORS];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < loaded; ++r) {
            const uint slot = r * ATTENTION_GQA_ROW_VECTORS + lane * 2;
            const float4 k0 = staged_k[slot + 0];
            const float4 k1 = staged_k[slot + 1];
            float partial = 0.0f;
            partial = fma(q0.x, k0.x, partial);
            partial = fma(q0.y, k0.y, partial);
            partial = fma(q0.z, k0.z, partial);
            partial = fma(q0.w, k0.w, partial);
            partial = fma(q1.x, k1.x, partial);
            partial = fma(q1.y, k1.y, partial);
            partial = fma(q1.z, k1.z, partial);
            partial = fma(q1.w, k1.w, partial);
            float dot = simd_sum(partial);
            running_max = max(running_max, dot * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float denominator = 0.0f;
    for (uint base = 0; base < visible; base += ATTENTION_GQA_TILE_ROWS) {
        const uint loaded = min(ATTENTION_GQA_TILE_ROWS, visible - base);
        for (uint index = tid; index < loaded * ATTENTION_GQA_ROW_VECTORS;
             index += GROUP_THREADS) {
            const uint r = index / ATTENTION_GQA_ROW_VECTORS;
            const uint to = r * ATTENTION_GQA_ROW_VECTORS + index % ATTENTION_GQA_ROW_VECTORS;
            staged_k[to] =
                kcache[((base + r) * cfg2.x + kvh) * ATTENTION_GQA_ROW_VECTORS
                       + index % ATTENTION_GQA_ROW_VECTORS];
            staged_v[to] =
                vcache[((base + r) * cfg2.x + kvh) * ATTENTION_GQA_ROW_VECTORS
                       + index % ATTENTION_GQA_ROW_VECTORS];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < loaded; ++r) {
            const uint slot = r * ATTENTION_GQA_ROW_VECTORS + lane * 2;
            const float4 k0 = staged_k[slot + 0];
            const float4 k1 = staged_k[slot + 1];
            float partial = 0.0f;
            partial = fma(q0.x, k0.x, partial);
            partial = fma(q0.y, k0.y, partial);
            partial = fma(q0.z, k0.z, partial);
            partial = fma(q0.w, k0.w, partial);
            partial = fma(q1.x, k1.x, partial);
            partial = fma(q1.y, k1.y, partial);
            partial = fma(q1.z, k1.z, partial);
            partial = fma(q1.w, k1.w, partial);
            float dot = simd_sum(partial);
            float weight = exp(dot * scale - running_max);
            denominator += weight;
            const float4 v0 = staged_v[slot + 0];
            const float4 v1 = staged_v[slot + 1];
            acc0 = fma(float4(weight), v0, acc0);
            acc1 = fma(float4(weight), v1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    device float4* ovec = reinterpret_cast<device float4*>(
        out + (t * cfg.y + h) * cfg.z);
    ovec[lane * 2 + 0] = acc0 * inverse;
    ovec[lane * 2 + 1] = acc1 * inverse;
}

// ---------------------------------------------------------------------------
// The split attention
// ---------------------------------------------------------------------------
//
// # What this is
//
// The kernel above gives one threadgroup to each (token, query head) and every
// one of those threadgroups walks the whole visible cache. A decode therefore
// runs the attention layer on twenty-four threadgroups of thirty-two lanes,
// and the device is idle next to it: the layer moves about ninety megabytes
// of requests over fifteen and a half megabytes of cache and takes four and a
// half milliseconds to do it.
//
// These kernels cut the visible cache into slices and give each slice its own
// threadgroup, so the device gets as many warps as there are slices. Each
// threadgroup writes its slice's partial result, and `attention_combine`
// merges the partials.
//
// # What is shared with the kernel above
//
// The head's dimensions are split across the lanes, and the lane's terms are
// folded in the kernel above's order, so the sum is the same sum with a
// different partition of it. The weights are the same weights.
//
// The reads are not the same reads. The kernel above gives the lane a run of
// the head's dimensions and reads them one float at a time, so the warp's
// read reaches thirty-two cache lines and asks each of them for four bytes.
// Here the lane owns four consecutive dimensions of each chunk of a hundred
// and twenty-eight, so the warp's read of a chunk reaches half a kilobyte in
// one request and the read is sixteen bytes wide.
//
// # The two folds
//
// `attention_split` walks the cache twice, once for the running maximum and
// once for the weighted sum, the way the kernel above does. `attention_split`
// with the online fold walks it once: it keeps the running maximum and
// rescales what it has accumulated when a row's score exceeds the maximum.
// The weight of a row is `exp(score - maximum)` however the maximum is
// arrived at, so the online fold computes the same quantity with half the
// key traffic and half the dots.
//
// The two folds differ in arithmetic rather than in order alone, because the
// rescale multiplies the accumulator by a factor. The pins hold both to a
// tolerance against the kernel above's own fold.

// The lanes one query head's dimensions are split by.
constant uint ATTENTION_SPLIT_LANES = 32;

// The dimensions one lane owns inside one chunk of the head's dimensions.
//
// Four is a `float4`, so the lane's read is sixteen bytes wide.
constant uint ATTENTION_SPLIT_DIMS_PER_LANE = 4;

// The dimensions one chunk covers.
//
// The chunk is the unit the warp's read covers: thirty-two lanes of four
// dimensions each.
constant uint ATTENTION_SPLIT_CHUNK_DIMS = ATTENTION_SPLIT_LANES * ATTENTION_SPLIT_DIMS_PER_LANE;

// The chunks one head's dimensions cover.
//
// The bound is a compile-time ceiling rather than a shape, so the
// accumulators below are an unrolled register array instead of a
// private-memory one. A head narrower than the ceiling leaves the surplus
// chunks idle.
constant uint ATTENTION_SPLIT_MAX_CHUNKS = 4;

// Maximum simdgroups per threadgroup in `attention_combine`.
constant uint ATTENTION_COMBINE_MAX_SG = 8;

// What one query head's fold over a slice of the cache produced.
//
// The maximum and the denominator are the slice's own, and the accumulated
// columns are the slice's own sum of the weighted values.
struct AttentionSplitFold {
    float maximum;
    float denominator;
    float4 accumulated[ATTENTION_SPLIT_MAX_CHUNKS];
};

// Fold one query head over the cache rows in [start, end).
//
// The `ONLINE` template argument chooses the fold: the two-pass fold reads
// the keys twice and the online fold reads them once, keeping the running
// maximum and rescaling what it has accumulated.
//
// # The split
//
// The head's dimensions are split across the lanes, and the split is the
// strided one: the lane owns four consecutive dimensions of each chunk of a
// hundred and twenty-eight. The warp's read of a chunk therefore reaches
// half a kilobyte of the cache row in one request, and the read is sixteen
// bytes wide.
//
// The lane's own terms are folded in the order the kernel above folds them,
// so the sum is the kernel above's sum with a different partition.
template <bool ONLINE>
inline AttentionSplitFold attention_split_fold(device const float* qrow,
                                               device const float* kcache,
                                               device const float* vcache,
                                               uint head_dim,
                                               uint kheads,
                                               uint kvh,
                                               uint start,
                                               uint end,
                                               uint chunks,
                                               float scale,
                                               uint lane) {
    AttentionSplitFold fold;
    fold.maximum = -INFINITY;
    fold.denominator = 0.0f;
    for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
        fold.accumulated[c] = float4(0.0f);
    }

    // The lane's own dimensions of the head's row.
    uint first = lane * ATTENTION_SPLIT_DIMS_PER_LANE;

    // The lane's query values, one chunk's worth at a time. The loop is
    // bounded by the ceiling and guarded by the chunk count, so the array
    // stays in registers.
    float4 qv[ATTENTION_SPLIT_MAX_CHUNKS];
    for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
        qv[c] = float4(0.0f);
        if (c < chunks) {
            qv[c] = *reinterpret_cast<const device float4*>(
                qrow + c * ATTENTION_SPLIT_CHUNK_DIMS + first);
        }
    }

    float running = -INFINITY;
    float denominator = 0.0f;
    float4 accumulated[ATTENTION_SPLIT_MAX_CHUNKS];
    for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
        accumulated[c] = float4(0.0f);
    }

    // The first pass of the two-pass fold: the running maximum over the rows.
    if (!ONLINE) {
        for (uint j = start; j < end; ++j) {
            device const float* krow = kcache + (j * kheads + kvh) * head_dim;
            float partial = 0.0f;
            for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
                if (c < chunks) {
                    float4 key = *reinterpret_cast<const device float4*>(
                        krow + c * ATTENTION_SPLIT_CHUNK_DIMS + first);
                    partial = fma(qv[c].x, key.x, partial);
                    partial = fma(qv[c].y, key.y, partial);
                    partial = fma(qv[c].z, key.z, partial);
                    partial = fma(qv[c].w, key.w, partial);
                }
            }
            float dot = simd_sum(partial);
            running = max(running, dot * scale);
        }
    }

    // The weighted sum. The two-pass fold walks the rows again for it; the
    // online fold keeps the maximum it has and rescales what it has
    // accumulated whenever a row's score exceeds it.
    for (uint j = start; j < end; ++j) {
        device const float* krow = kcache + (j * kheads + kvh) * head_dim;
        float partial = 0.0f;
        for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
            if (c < chunks) {
                float4 key = *reinterpret_cast<const device float4*>(
                    krow + c * ATTENTION_SPLIT_CHUNK_DIMS + first);
                partial = fma(qv[c].x, key.x, partial);
                partial = fma(qv[c].y, key.y, partial);
                partial = fma(qv[c].z, key.z, partial);
                partial = fma(qv[c].w, key.w, partial);
            }
        }
        float dot = simd_sum(partial);
        float score = dot * scale;
        if (ONLINE) {
            if (score > running) {
                float factor = exp(running - score);
                running = score;
                denominator *= factor;
                for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
                    accumulated[c] *= factor;
                }
            }
        }
        float weight = exp(score - running);
        denominator += weight;
        device const float* vrow = vcache + (j * kheads + kvh) * head_dim;
        for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
            if (c < chunks) {
                float4 value = *reinterpret_cast<const device float4*>(
                    vrow + c * ATTENTION_SPLIT_CHUNK_DIMS + first);
                accumulated[c].x = fma(weight, value.x, accumulated[c].x);
                accumulated[c].y = fma(weight, value.y, accumulated[c].y);
                accumulated[c].z = fma(weight, value.z, accumulated[c].z);
                accumulated[c].w = fma(weight, value.w, accumulated[c].w);
            }
        }
    }
    fold.maximum = running;
    fold.denominator = denominator;
    for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
        fold.accumulated[c] = accumulated[c];
    }
    return fold;
}

// The split attention: one threadgroup per (slice, token and query head).
//
// The slice is a range of the visible cache rows, and the threadgroup folds
// that range on its own and writes the result as a partial. The partials are
// merged by `attention_combine`.
//
// The grid's first axis is the slice and the second is the token and the
// query head, so a decode's grid is (slices, twenty-four).
kernel void attention_split(device const float* q [[buffer(0)]],      // [tokens, qheads, head_dim]
                            device const float* kcache [[buffer(1)]], // [capacity, kheads, head_dim]
                            device const float* vcache [[buffer(2)]], // [capacity, kheads, head_dim]
                            device float* partial [[buffer(3)]],      // [tokens, qheads, splits, head_dim]
                            device float* meta [[buffer(4)]],          // [tokens, qheads, splits, 2]
                            constant uint4& cfg [[buffer(5)]],         // (tokens, qheads, head_dim, offset)
                            constant uint4& cfg2 [[buffer(6)]],        // (kheads, capacity, splits, chunk)
                            constant float& scale [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 lane [[thread_position_in_threadgroup]]) {
    uint split = group.x;
    uint index = group.y;
    uint tokens = cfg.x;
    uint qheads = cfg.y;
    uint head_dim = cfg.z;
    uint offset = cfg.w;
    uint kheads = cfg2.x;
    uint splits = cfg2.z;
    uint chunk = cfg2.w;
    if (split >= splits || index >= tokens * qheads) {
        return;
    }

    uint t = index / qheads;
    uint h = index % qheads;
    uint repeat = qheads / kheads;
    uint kvh = h / repeat;

    device const float* qrow = q + (t * qheads + h) * head_dim;
    uint visible = offset + t + 1;
    uint start = split * chunk;
    uint end = min(visible, start + chunk);
    uint chunks = head_dim / ATTENTION_SPLIT_CHUNK_DIMS;

    AttentionSplitFold fold = attention_split_fold<false>(
        qrow, kcache, vcache, head_dim, kheads, kvh, start, end, chunks, scale, lane.x);

    // The slice's partial. The columns the lane owns are written wide, and
    // the slice's maximum and denominator are written once.
    device float* acc = partial + (index * splits + split) * head_dim;
    for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
        if (c < chunks) {
            *reinterpret_cast<device float4*>(
                acc + c * ATTENTION_SPLIT_CHUNK_DIMS + lane.x * ATTENTION_SPLIT_DIMS_PER_LANE) =
                fold.accumulated[c];
        }
    }
    if (lane.x == 0) {
        device float* slot = meta + (index * splits + split) * 2;
        slot[0] = fold.maximum;
        slot[1] = fold.denominator;
    }
}

// The split attention with the one-pass fold.
//
// The partial it writes is the same partial `attention_split` writes: the
// slice's maximum, the slice's denominator, and the slice's weighted sum of
// the values. The merge is therefore the same merge.
kernel void attention_split_online(device const float* q [[buffer(0)]],      // [tokens, qheads, head_dim]
                                   device const float* kcache [[buffer(1)]], // [capacity, kheads, head_dim]
                                   device const float* vcache [[buffer(2)]], // [capacity, kheads, head_dim]
                                   device float* partial [[buffer(3)]],      // [tokens, qheads, splits, head_dim]
                                   device float* meta [[buffer(4)]],          // [tokens, qheads, splits, 2]
                                   constant uint4& cfg [[buffer(5)]],         // (tokens, qheads, head_dim, offset)
                                   constant uint4& cfg2 [[buffer(6)]],        // (kheads, capacity, splits, chunk)
                                   constant float& scale [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint2 lane [[thread_position_in_threadgroup]]) {
    uint split = group.x;
    uint index = group.y;
    uint tokens = cfg.x;
    uint qheads = cfg.y;
    uint head_dim = cfg.z;
    uint offset = cfg.w;
    uint kheads = cfg2.x;
    uint splits = cfg2.z;
    uint chunk = cfg2.w;
    if (split >= splits || index >= tokens * qheads) {
        return;
    }

    uint t = index / qheads;
    uint h = index % qheads;
    uint repeat = qheads / kheads;
    uint kvh = h / repeat;

    device const float* qrow = q + (t * qheads + h) * head_dim;
    uint visible = offset + t + 1;
    uint start = split * chunk;
    uint end = min(visible, start + chunk);
    uint chunks = head_dim / ATTENTION_SPLIT_CHUNK_DIMS;

    AttentionSplitFold fold = attention_split_fold<true>(
        qrow, kcache, vcache, head_dim, kheads, kvh, start, end, chunks, scale, lane.x);

    device float* acc = partial + (index * splits + split) * head_dim;
    for (uint c = 0; c < ATTENTION_SPLIT_MAX_CHUNKS; ++c) {
        if (c < chunks) {
            *reinterpret_cast<device float4*>(
                acc + c * ATTENTION_SPLIT_CHUNK_DIMS + lane.x * ATTENTION_SPLIT_DIMS_PER_LANE) =
                fold.accumulated[c];
        }
    }
    if (lane.x == 0) {
        device float* slot = meta + (index * splits + split) * 2;
        slot[0] = fold.maximum;
        slot[1] = fold.denominator;
    }
}

// The merge of the split attention's partials.
//
// # What it does
//
// Each slice's partial carries the slice's maximum and the slice's weighted
// sum. The maximum over the slices is the head's maximum, and each slice's
// sum is scaled by the ratio of the slice's maximum to the head's maximum
// before the sums are added. That is the usual flash-decoding merge, and it
// is the same arithmetic as the two-pass kernel's: the weight of a row is
// `exp(score - maximum)` however the maximum is arrived at.
//
// The denominator is the slices' denominators, scaled the same way.
kernel void attention_combine(device const float* partial [[buffer(0)]], // [tokens, qheads, splits, head_dim]
                              device const float* meta [[buffer(1)]],     // [tokens, qheads, splits, 2]
                              device float* out [[buffer(2)]],           // [tokens, qheads, head_dim]
                              constant uint4& cfg [[buffer(3)]],          // (tokens, qheads, head_dim, splits)
                              uint2 group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint2 tptg [[threads_per_threadgroup]]) {
    uint chunk = group.x;
    uint index = group.y;
    uint qheads = cfg.y;
    uint head_dim = cfg.z;
    uint splits = cfg.w;
    uint col = chunk * ATTENTION_SPLIT_CHUNK_DIMS + lane * ATTENTION_SPLIT_DIMS_PER_LANE;
    if (index >= cfg.x * qheads || col >= head_dim) {
        return;
    }

    uint num_sg = tptg.x / ATTENTION_SPLIT_LANES;
    if (num_sg <= 1u) {
        float maximum = -INFINITY;
        for (uint s = 0u; s < splits; ++s) {
            maximum = max(maximum, meta[(index * splits + s) * 2u]);
        }
        device float4* dst4 = reinterpret_cast<device float4*>(out + index * head_dim + col);
        if (maximum == -INFINITY) {
            *dst4 = float4(0.0f);
            return;
        }
        float denominator = 0.0f;
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < splits; ++s) {
            float2 m = *reinterpret_cast<device const float2*>(meta + (index * splits + s) * 2u);
            if (m.x > -INFINITY) {
                float w = exp(m.x - maximum);
                denominator += w * m.y;
                float4 v = *reinterpret_cast<device const float4*>(
                    partial + (index * splits + s) * head_dim + col);
                acc = fma(float4(w), v, acc);
            }
        }
        *dst4 = acc * (denominator > 0.0f ? (1.0f / denominator) : 0.0f);
        return;
    }

    float local_max = -INFINITY;
    float local_den = 0.0f;
    float4 local_acc = float4(0.0f);
    for (uint s = sg; s < splits; s += num_sg) {
        float2 m = *reinterpret_cast<device const float2*>(meta + (index * splits + s) * 2u);
        if (m.x > -INFINITY) {
            float4 v = *reinterpret_cast<device const float4*>(
                partial + (index * splits + s) * head_dim + col);
            if (local_max == -INFINITY) {
                local_max = m.x;
                local_den = m.y;
                local_acc = v;
            } else if (m.x > local_max) {
                float f = exp(local_max - m.x);
                local_max = m.x;
                local_den = fma(local_den, f, m.y);
                local_acc = fma(local_acc, float4(f), v);
            } else {
                float w = exp(m.x - local_max);
                local_den = fma(w, m.y, local_den);
                local_acc = fma(float4(w), v, local_acc);
            }
        }
    }

    threadgroup float2 sg_meta[ATTENTION_COMBINE_MAX_SG];
    threadgroup float4 sg_acc[ATTENTION_COMBINE_MAX_SG][ATTENTION_SPLIT_LANES];
    if (lane == 0u) {
        sg_meta[sg] = float2(local_max, local_den);
    }
    sg_acc[sg][lane] = local_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float maximum = -INFINITY;
        for (uint g = 0u; g < num_sg; ++g) {
            maximum = max(maximum, sg_meta[g].x);
        }
        device float4* dst4 = reinterpret_cast<device float4*>(out + index * head_dim + col);
        if (maximum == -INFINITY) {
            *dst4 = float4(0.0f);
            return;
        }
        float denominator = 0.0f;
        float4 acc = float4(0.0f);
        for (uint g = 0u; g < num_sg; ++g) {
            float2 m = sg_meta[g];
            if (m.x > -INFINITY) {
                float w = exp(m.x - maximum);
                denominator += w * m.y;
                acc = fma(float4(w), sg_acc[g][lane], acc);
            }
        }
        *dst4 = acc * (denominator > 0.0f ? (1.0f / denominator) : 0.0f);
    }
}
