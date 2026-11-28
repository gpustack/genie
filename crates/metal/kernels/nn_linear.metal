// Affine 4-bit group-64 matmul: out = x @ dequant(weight)^T.
//
// The weight arrives from the converter as three tensors that share one source
// key: a packed U32 `.weight`, BF16 `.scales` and BF16 `.biases`. A row of
// `in_features` logical values occupies `in_features / 8` packed words, because
// eight 4-bit values fill one 32-bit word. Value j lives in word j / 8 at
// nibble j % 8 counted from the least significant bit, and one scale and one
// bias cover each group of 64 values. The restored value is q * scale + bias.
//
// One lane per (output row, token). The whole reduction for that output
// lives in one lane, so there is no cross-lane communication and the host
// reference is a plain loop.

#include <metal_stdlib>

using namespace metal;

inline float nn_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

kernel void q4_matmul(device const float* x [[buffer(0)]],           // [tokens, in]
                      device const uint* packed [[buffer(1)]],       // [out, in / 8]
                      device const ushort* scales [[buffer(2)]],     // [out, in / 64]
                      device const ushort* biases [[buffer(3)]],      // [out, in / 64]
                      device float* out [[buffer(4)]],               // [tokens, out]
                      constant uint3& dims [[buffer(5)]],            // (tokens, out, in)
                      uint2 position [[thread_position_in_grid]]) {  // (out, token)
    uint n = position.x;
    uint t = position.y;
    uint in_features = dims.z;
    if (n >= dims.y || t >= dims.x) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    device const float* src = x + t * in_features;
    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    float total = 0.0f;
    for (uint g = 0; g < groups_per_row; ++g) {
        float scale = nn_bf16_to_f32(srow[g]);
        float bias = nn_bf16_to_f32(brow[g]);
        uint base = g * 64;
        for (uint e = 0; e < 64; ++e) {
            uint j = base + e;
            uint word = wrow[j >> 3];
            uint nibble = (word >> ((j & 7) * 4)) & 0xFu;
            total = fma(src[j], nibble * scale + bias, total);
        }
    }
    out[t * dims.y + n] = total;
}

// Fold the eight values of one packed word into the accumulator.
//
// The word holds eight 4-bit values, least significant nibble first. The
// dequantised weight is written out the way `q4_matmul` writes it, in the same
// expression, so the compiler makes the same rounding choice in both kernels
// and the two agree bit for bit.
inline float q4_wide_fold_word(device const float* src, uint j, uint word, float scale, float bias, float total) {
    float4 first = *reinterpret_cast<const device float4*>(src + j);
    float4 second = *reinterpret_cast<const device float4*>(src + j + 4);
    total = fma(first.x, float((word >> 0) & 0xFu) * scale + bias, total);
    total = fma(first.y, float((word >> 4) & 0xFu) * scale + bias, total);
    total = fma(first.z, float((word >> 8) & 0xFu) * scale + bias, total);
    total = fma(first.w, float((word >> 12) & 0xFu) * scale + bias, total);
    total = fma(second.x, float((word >> 16) & 0xFu) * scale + bias, total);
    total = fma(second.y, float((word >> 20) & 0xFu) * scale + bias, total);
    total = fma(second.z, float((word >> 24) & 0xFu) * scale + bias, total);
    total = fma(second.w, float((word >> 28) & 0xFu) * scale + bias, total);
    return total;
}

// Fold the sixty-four values of one group, which are eight packed words.
//
// The group is two sixteen-byte loads: the low four words and the high four.
inline float q4_wide_fold_group(device const float* src, uint base, uint4 low, uint4 high, float scale, float bias, float total) {
    total = q4_wide_fold_word(src, base + 0, low.x, scale, bias, total);
    total = q4_wide_fold_word(src, base + 8, low.y, scale, bias, total);
    total = q4_wide_fold_word(src, base + 16, low.z, scale, bias, total);
    total = q4_wide_fold_word(src, base + 24, low.w, scale, bias, total);
    total = q4_wide_fold_word(src, base + 32, high.x, scale, bias, total);
    total = q4_wide_fold_word(src, base + 40, high.y, scale, bias, total);
    total = q4_wide_fold_word(src, base + 48, high.z, scale, bias, total);
    total = q4_wide_fold_word(src, base + 56, high.w, scale, bias, total);
    return total;
}

// The wide-load affine 4-bit matmul: out = x @ dequant(weight)^T.
//
// # What this is
//
// `q4_matmul` gives one lane to each (output row, token) and folds that
// output's whole reduction in the lane. This kernel gives the same lane the
// same job and folds the same terms in the same order, so the two agree bit
// for bit. The difference is the width of the loads.
//
// # Why the loads are wider
//
// `q4_matmul` reads the packed weight one 32-bit word at a time, and a word
// holds eight values. A lane's load therefore asks the memory system for four
// bytes, and the warp's load reaches thirty-two different cache lines: the
// warp asks for thirty-two lines to move one line's worth of data, and it
// comes back a sector at a time over the next seven loads.
//
// This kernel reads the same words four at a time, as one sixteen-byte load.
// The warp still reaches thirty-two different lines, but it asks for four
// times the bytes per request and the lane's load count falls by four. The
// scale and the bias are read four at a time as well, and the activation is
// read four at a time.
//
// A decode reads the whole weight for one token, so the weight's traffic is
// the decode's traffic, and the width of the loads is what decides how fast
// that traffic moves.
//
// # The order is the same
//
// The lane folds the input's columns in order, one `fma` each, with the same
// dequantised weight, written out in the same expression, so the compiler
// makes the same rounding choice in both kernels. The accumulator never leaves
// the lane: nothing here splits a row's reduction.
//
// # What the host has to promise
//
// The wide loads need their addresses aligned: the weight's words in fours
// needs a multiple of four words, the groups in fours needs a multiple of four
// groups, and the activation in fours needs a multiple of four columns. An
// input width that is a multiple of two hundred and fifty-six gives all three,
// and the host checks that before it dispatches this kernel.
kernel void q4_matmul_wide(device const float* x [[buffer(0)]],          // [tokens, in]
                           device const uint* packed [[buffer(1)]],      // [out, in / 8]
                           device const ushort* scales [[buffer(2)]],    // [out, in / 64]
                           device const ushort* biases [[buffer(3)]],     // [out, in / 64]
                           device float* out [[buffer(4)]],              // [tokens, out]
                           constant uint3& dims [[buffer(5)]],           // (tokens, out, in)
                           uint2 position [[thread_position_in_grid]]) { // (out, token)
    uint n = position.x;
    uint t = position.y;
    uint in_features = dims.z;
    if (n >= dims.y || t >= dims.x) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    device const float* src = x + t * in_features;
    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    float total = 0.0f;

    // Four groups at a time: four scales, four biases, and eight sixteen-byte
    // loads of the weight. One group is sixty-four values, so four groups are
    // two hundred and fifty-six values and thirty-two words.
    uint fours = groups_per_row / 4;
    for (uint k = 0; k < fours; ++k) {
        ushort4 scales4 = *reinterpret_cast<const device ushort4*>(srow + k * 4);
        ushort4 biases4 = *reinterpret_cast<const device ushort4*>(brow + k * 4);
        uint4 w0 = *reinterpret_cast<const device uint4*>(wrow + k * 32);
        uint4 w1 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 4);
        uint4 w2 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 8);
        uint4 w3 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 12);
        uint4 w4 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 16);
        uint4 w5 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 20);
        uint4 w6 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 24);
        uint4 w7 = *reinterpret_cast<const device uint4*>(wrow + k * 32 + 28);
        uint base = k * 256;
        total = q4_wide_fold_group(src, base + 0, w0, w1, nn_bf16_to_f32(scales4.x), nn_bf16_to_f32(biases4.x), total);
        total = q4_wide_fold_group(src, base + 64, w2, w3, nn_bf16_to_f32(scales4.y), nn_bf16_to_f32(biases4.y), total);
        total = q4_wide_fold_group(src, base + 128, w4, w5, nn_bf16_to_f32(scales4.z), nn_bf16_to_f32(biases4.z), total);
        total = q4_wide_fold_group(src, base + 192, w6, w7, nn_bf16_to_f32(scales4.w), nn_bf16_to_f32(biases4.w), total);
    }

    // The groups that did not fill a fours.
    //
    // This is defensive code, and no pin covers it. The host refuses any
    // width that is not a whole number of two hundred and fifty-six, and
    // such a width leaves this loop empty, so nothing in the guarded path
    // reaches it. It stays because the kernel's contract is the guard's
    // contract, and a kernel that folds a width it was not given would be
    // worse than one that folds it slowly.
    for (uint g = fours * 4; g < groups_per_row; ++g) {
        float scale = nn_bf16_to_f32(srow[g]);
        float bias = nn_bf16_to_f32(brow[g]);
        uint4 low = *reinterpret_cast<const device uint4*>(wrow + g * 8);
        uint4 high = *reinterpret_cast<const device uint4*>(wrow + g * 8 + 4);
        total = q4_wide_fold_group(src, g * 64, low, high, scale, bias, total);
    }

    out[t * dims.y + n] = total;
}

// The block affine 4-bit matmul: out = x @ dequant(weight)^T, with the block's
// rows spread across the grid and the weight staged in threadgroup memory.
//
// # What this is
//
// One lane owns one (output row, block row). A block row is a token, and the
// tokens of a block are independent of each other, so the grid carries them: a
// sixteen-row block over a 5120-wide projection is 81920 lanes.
//
// # Why the rows have to be in the grid
//
// The kernel this replaces gave one lane to each output row and kept one
// accumulator per block row. Its grid was therefore as wide as the output and
// no wider: eighty threadgroups for a 5120-wide projection on forty GPU
// cores. One wave of work cannot hide a memory latency, and each lane's weight
// load reached a different cache line, so the weight's latency was the
// kernel's cost rather than its bandwidth. The two kernels do the same
// arithmetic, and the one-row kernel, which has sixteen times the lanes, is
// three times quicker at the production shapes.
//
// # Why the weight is staged
//
// A lane that owns one output row reads that row's weight. With one lane per
// (output row, block row), that weight would be read once per block row, and
// the extra lanes would cost sixteen times the traffic.
//
// The threadgroup stages the weight for its output rows instead. The lanes
// read consecutive words of one row at a time, so a warp's load reaches one
// cache line, and the staged words are read back out of threadgroup memory by
// every block row. The weight crosses the memory bus once for the block.
//
// # The order is the same, so the two agree bit for bit
//
// Each lane folds the input's columns in order, one `fma` each, with the same
// dequantised weight the one-row kernel uses, and the dequant is written out
// the same way, so the compiler makes the same rounding choice in both. The
// accumulator never leaves the lane: the tile stages the weight, it does not
// split the reduction. This is what separates it from
// `q4_matmul_few_rows_partial`, which splits a row's reduction across a
// threadgroup and therefore agrees only to a tolerance.
//
// # The lanes are independent, and that is the third win
//
// One row per lane is one dependent chain of `fma`s per lane, and the chain's
// latency is the kernel's floor however much bandwidth is left. One lane per
// (output row, block row) gives the machine that many chains to interleave,
// so the same arithmetic is issued at the machine's rate rather than at the
// chain's rate.
//
// # The bounds are compile-time constants
//
// The lane's block row and the threadgroup's output rows are compile-time
// constants, so the loops over them unroll and the lane's index arithmetic
// folds away. The host carries the same numbers, so the two cannot drift
// apart without this file moving in both.
constant uint Q4_BLOCK_MAX_ROWS = 16;
// The lanes one threadgroup holds. One lane serves one (output row, block
// row), so the lanes are the product of the two bounds below.
constant uint Q4_BLOCK_LANES = 64;
// The output rows one threadgroup holds.
constant uint Q4_BLOCK_ROWS_PER_GROUP = Q4_BLOCK_LANES / Q4_BLOCK_MAX_ROWS;
// The groups of sixty-four values staged at a time. One group is eight packed
// words, so a chunk of sixteen groups is a hundred and twenty-eight words per
// row.
constant uint Q4_BLOCK_CHUNK_GROUPS = 16;
constant uint Q4_BLOCK_CHUNK_WORDS = Q4_BLOCK_CHUNK_GROUPS * 8;
// One more than the chunk's width, so that the rows of the tile do not share a
// bank: a lane reads slot `row * STRIDE + word`, and the bank of that address
// is `(row + word) % 32` rather than `word % 32` for every row at once.
constant uint Q4_BLOCK_STRIDE = Q4_BLOCK_CHUNK_WORDS + 1;

kernel void q4_matmul_block(device const float* x [[buffer(0)]],      // [rows, in]
                            device const uint* packed [[buffer(1)]],  // [out, in / 8]
                            device const ushort* scales [[buffer(2)]],// [out, in / 64]
                            device const ushort* biases [[buffer(3)]], // [out, in / 64]
                            device float* out [[buffer(4)]],          // [rows, out]
                            constant uint4& dims [[buffer(5)]],        // (rows, out, in, max_rows)
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    // The lane's output row and the block row it folds. The block row is the
    // lane's index within its row's sixteen, and the output row is which of
    // the threadgroup's rows the lane serves.
    uint row_local = lane / Q4_BLOCK_MAX_ROWS;
    uint t = lane % Q4_BLOCK_MAX_ROWS;
    uint n = group * Q4_BLOCK_ROWS_PER_GROUP + row_local;

    // Every lane of the threadgroup reaches every barrier, so no lane may
    // leave early. A lane past the last output row does its share of the
    // staging and nothing else.
    bool live = n < out_features;
    uint safe = live ? n : 0;
    bool folds = live && t < rows;

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    device const uint* wrow = packed + safe * words_per_row;
    device const ushort* srow = scales + safe * groups_per_row;
    device const ushort* brow = biases + safe * groups_per_row;

    // The tile holds the weight for this threadgroup's output rows, for one
    // chunk of the input's columns at a time.
    threadgroup uint tile[Q4_BLOCK_ROWS_PER_GROUP * Q4_BLOCK_STRIDE];

    float total = 0.0f;
    for (uint chunk = 0; chunk < groups_per_row; chunk += Q4_BLOCK_CHUNK_GROUPS) {
        uint chunk_groups = min(Q4_BLOCK_CHUNK_GROUPS, groups_per_row - chunk);
        uint chunk_words = chunk_groups * 8;

        // The staging load. The lanes read consecutive words of one row, so
        // the warp's read reaches one cache line; the slot each word lands in
        // is its own index in that row's run of the tile.
        //
        // The lane's word within the row's chunk is its own index within the
        // row's sixteen lanes, which is also the block row it folds. The one
        // index serves both roles: the staging is about the weight, the block
        // row is about the output.
        for (uint k = 0; k < chunk_words; k += Q4_BLOCK_MAX_ROWS) {
            uint word = t + k;
            uint value = 0u;
            if (word < chunk_words) {
                value = wrow[chunk * 8 + word];
            }
            tile[row_local * Q4_BLOCK_STRIDE + word] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (folds) {
            for (uint g = 0; g < chunk_groups; ++g) {
                float scale = nn_bf16_to_f32(srow[chunk + g]);
                float bias = nn_bf16_to_f32(brow[chunk + g]);
                uint base = (chunk + g) * 64;
                for (uint e = 0; e < 64; ++e) {
                    uint j = base + e;
                    uint word = tile[row_local * Q4_BLOCK_STRIDE + g * 8 + (e >> 3)];
                    uint nibble = (word >> ((j & 7) * 4)) & 0xFu;
                    // The dequantised weight is written out the way the one-row
                    // kernel writes it, in the same expression, so the compiler
                    // makes the same rounding choice in both and the two agree
                    // bit for bit.
                    total = fma(x[t * in_features + j], nibble * scale + bias, total);
                }
            }
        }
        // The next chunk overwrites the tile, and the read above has to be
        // finished before it does.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (folds) {
        out[t * out_features + n] = total;
    }
}

// The tiled affine 4-bit matmul: out = x @ dequant(weight)^T, with the weight
// staged in threadgroup memory so the load is coalesced.
//
// # Why this is not `q4_matmul_block`
//
// `q4_matmul_block` gives one lane to each output row, and each lane reads its
// own weight row straight out of global memory. A warp of thirty-two lanes is
// therefore thirty-two lanes reading thirty-two *different* weight rows at the
// same offset, and every four-byte load the warp issues reaches thirty-two
// different cache lines. The bytes are all eventually used — the lane reads its
// row's whole line over the next eight columns — but the transactions are not:
// the warp asks the memory system for thirty-two lines to move one line's worth
// of data.
//
// Here the threadgroup stages the weight for its thirty-two output rows in
// threadgroup memory first. The load is coalesced: the thirty-two lanes read
// thirty-two consecutive words of **one** row at a time, so a warp's load
// reaches one cache line rather than thirty-two. The tile is then read back
// from threadgroup memory, where the banks are padded so that the read is
// conflict-free.
//
// # The order is the same, so the two agree bit for bit
//
// The accumulator never leaves the lane: it is register-resident across the
// group-chunk loop, so nothing is written and read back. The tile stages the
// weight; it does not split the reduction. The terms are folded in the
// input's column order, one `fma` each, with the same dequantised weight the
// one-row kernel uses. The only value that passes through memory is the
// packed weight word, and the threadgroup tile stages those words as `uint`,
// which copy exactly.
//
// # The block is a chunk count, not a register array
//
// `q4_matmul_block` holds every row of the block in one accumulator array, so
// the block's row count is bounded by that array and by nothing else. Here the
// block is processed in chunks of `Q4_TILED_MAX_ROWS` rows, and each chunk
// writes its own rows of the output, so the kernel accepts a block of any
// size.
//
// The price is traffic: the weight is streamed once per chunk, so a block of
// `n` rows streams the weight `ceil(n / Q4_TILED_MAX_ROWS)` times. The row
// count is therefore a decision about traffic and not a constant, and the
// measurement of it belongs to the curve rather than to this file.
constant uint Q4_TILED_LANES = 32;
constant uint Q4_TILED_MAX_ROWS = 16;
// One group is sixty-four values, and eight packed words hold sixty-four
// values, so four groups are thirty-two words.
constant uint Q4_TILED_GROUPS = 4;
constant uint Q4_TILED_CHUNK_WORDS = Q4_TILED_GROUPS * 8;
// One more than the chunk's width, so that the rows of the tile do not share a
// bank: lane `l` reads slot `l * STRIDE + w`, and the bank of that address is
// `(l + w) % 32` rather than `w % 32` for every lane at once.
constant uint Q4_TILED_STRIDE = Q4_TILED_CHUNK_WORDS + 1;

kernel void q4_matmul_tiled(device const float* x [[buffer(0)]],      // [rows, in]
                            device const uint* packed [[buffer(1)]],  // [out, in / 8]
                            device const ushort* scales [[buffer(2)]],// [out, in / 64]
                            device const ushort* biases [[buffer(3)]], // [out, in / 64]
                            device float* out [[buffer(4)]],          // [rows, out]
                            constant uint4& dims [[buffer(5)]],        // (rows, out, in, max_rows)
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]]) {
    uint rows = dims.x;    uint out_features = dims.y;
    uint in_features = dims.z;
    uint n0 = group * Q4_TILED_LANES;
    uint n = n0 + lane;

    // Every lane of the threadgroup reaches every barrier, so no lane may
    // leave early. A lane past the last output row does its share of the
    // staging and nothing else.
    bool live = n < out_features;
    uint safe = live ? n : 0;

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    device const ushort* srow = scales + safe * groups_per_row;
    device const ushort* brow = biases + safe * groups_per_row;

    // The tile holds the weight for this threadgroup's output rows, for one
    // chunk of the input's columns at a time.
    threadgroup uint tile[Q4_TILED_LANES * Q4_TILED_STRIDE];

    for (uint t0 = 0; t0 < rows; t0 += Q4_TILED_MAX_ROWS) {
        uint chunk_rows = min(Q4_TILED_MAX_ROWS, rows - t0);

        float total[Q4_TILED_MAX_ROWS];
        for (uint i = 0; i < Q4_TILED_MAX_ROWS; ++i) {
            total[i] = 0.0f;
        }

        for (uint g0 = 0; g0 < groups_per_row; g0 += Q4_TILED_GROUPS) {
            uint groups = min(Q4_TILED_GROUPS, groups_per_row - g0);
            uint words = groups * 8;

            // The staging load. The lanes read consecutive words of one row, so
            // the warp's read reaches one cache line; the slot each word lands
            // in is its own index in that row's run of the tile.
            //
            // The loop runs four rows at a time so that four loads are in
            // flight per lane. One at a time leaves the lane waiting on the
            // memory system for every row, and the staging is the whole of the
            // kernel's global traffic.
            bool word_ok = lane < words;
            for (uint r = 0; r < Q4_TILED_LANES; r += 4) {
                uint word0 = 0u;
                uint word1 = 0u;
                uint word2 = 0u;
                uint word3 = 0u;
                if (word_ok) {
                    if (n0 + r < out_features) {
                        word0 = packed[(n0 + r) * words_per_row + g0 * 8 + lane];
                    }
                    if (n0 + r + 1 < out_features) {
                        word1 = packed[(n0 + r + 1) * words_per_row + g0 * 8 + lane];
                    }
                    if (n0 + r + 2 < out_features) {
                        word2 = packed[(n0 + r + 2) * words_per_row + g0 * 8 + lane];
                    }
                    if (n0 + r + 3 < out_features) {
                        word3 = packed[(n0 + r + 3) * words_per_row + g0 * 8 + lane];
                    }
                }
                tile[r * Q4_TILED_STRIDE + lane] = word0;
                tile[(r + 1) * Q4_TILED_STRIDE + lane] = word1;
                tile[(r + 2) * Q4_TILED_STRIDE + lane] = word2;
                tile[(r + 3) * Q4_TILED_STRIDE + lane] = word3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (live) {
                for (uint g = 0; g < groups; ++g) {
                    float scale = nn_bf16_to_f32(srow[g0 + g]);
                    float bias = nn_bf16_to_f32(brow[g0 + g]);
                    uint base = (g0 + g) * 64;
                    uint slot = g * 8;
                    for (uint e = 0; e < 64; ++e) {
                        uint j = base + e;
                        uint word = tile[lane * Q4_TILED_STRIDE + slot + (e >> 3)];
                        uint nibble = (word >> ((j & 7) * 4)) & 0xFu;
                        for (uint t = 0; t < Q4_TILED_MAX_ROWS; ++t) {
                            if (t < chunk_rows) {
                                // The dequantised weight is written out the way
                                // the one-row kernel writes it, in the same
                                // expression, so the compiler makes the same
                                // rounding choice in both and the two agree bit
                                // for bit.
                                total[t] = fma(x[(t0 + t) * in_features + j], nibble * scale + bias, total[t]);
                            }
                        }
                    }
                }
            }
            // The next chunk overwrites the tile, and the read above has to be
            // finished before it does.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (live) {
            for (uint t = 0; t < Q4_TILED_MAX_ROWS; ++t) {
                if (t < chunk_rows) {
                    out[(t0 + t) * out_features + n] = total[t];
                }
            }
        }
    }
}

// Embedding gather over a quantized table.
//
// The converter quantizes `embed_tokens` like every other 2-D weight, so a
// plain float gather cannot read it. One lane per output element restores the
// same way `q4_matmul` does: nibble `h % 8` of word `h / 8`, scaled and biased
// by group `h / 64`.
kernel void embed_q4(device const uint* packed [[buffer(0)]],    // [vocab, hidden / 8]
                     device const ushort* scales [[buffer(1)]],  // [vocab, hidden / 64]
                     device const ushort* biases [[buffer(2)]],   // [vocab, hidden / 64]
                     device const uint* tokens [[buffer(3)]],      // [count]
                     device float* out [[buffer(4)]],             // [count, hidden]
                     constant uint3& cfg [[buffer(5)]],           // (count, hidden, groups)
                     uint index [[thread_position_in_grid]]) {
    uint hidden = cfg.y;
    uint groups_per_row = cfg.z;
    if (index >= cfg.x * hidden) {
        return;
    }
    uint t = index / hidden;
    uint h = index % hidden;
    uint row = tokens[t];

    uint words_per_row = hidden / 8;
    uint word = packed[row * words_per_row + (h >> 3)];
    uint nibble = (word >> ((h & 7) * 4)) & 0xFu;

    uint slot = row * groups_per_row + h / 64;
    float scale = nn_bf16_to_f32(scales[slot]);
    float bias = nn_bf16_to_f32(biases[slot]);
    out[index] = float(nibble) * scale + bias;
}

// The few-row affine 4-bit matmul, pass one of two.
//
// # Why this is not the kernel above
//
// `q4_matmul` is one lane per (output row, token), and it reads the whole
// weight for every token. Its weight traffic is therefore `tokens` times the
// weight, and that is why a prefill of a thousand tokens reads a thousand times
// what one token needs. A drafter block is a handful of rows: the rows are few
// and the weight is not, so the weight is the thing worth reusing.
//
// Here one threadgroup owns one (output row, weight tile) pair and holds the
// whole block. The tile's packed words, scale and bias are read once into
// registers and then used for every row, so weight traffic per output row falls
// with the row count instead of staying flat.
//
// # The reduction is split, and split is the point
//
// A threadgroup of `FEW_ROW_LANES` threads is two simdgroups of 32. Each lane
// owns `FEW_ROW_VALUES_PER_LANE` values, folds them locally, `simd_sum` folds a
// simdgroup, and a threadgroup-wide sum folds the two simdgroups. The partial
// for one (row, tile) is written by lane 0; pass two adds the tiles together.
//
// Because the summation order differs from the one-row kernel's plain loop, the
// two agree on the same weights only to a tolerance, not bit for bit. That is
// why the host carries a named tolerance rather than an equality claim.
//
// Pass two is a separate kernel because this one only ever reduces within a
// tile: the tiles of one output row live in different threadgroups and have to
// be brought together somewhere that cannot deadlock.
//
// The tile divides `in_features` exactly. `FEW_ROW_TILE_VALUES` is a multiple of
// the group width, so every tile boundary is also a group boundary and one scale
// and one bias cover each lane's run. A width that does not tile would leave a
// partial tile whose lanes run past the row, so the host refuses those shapes
// rather than dispatching one; see `FewRowShape`.
constant uint FEW_ROW_LANES = 64;
constant uint FEW_ROW_VALUES_PER_LANE = 4;
constant uint FEW_ROW_TILE_VALUES = 256;

kernel void q4_matmul_few_rows_partial(device const float* x [[buffer(0)]],       // [rows, in]
                                      device const uint* packed [[buffer(1)]],   // [out, in / 8]
                                      device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                      device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                                      device float* partial [[buffer(4)]],         // [out, tiles, rows]
                                      constant uint4& dims [[buffer(5)]],          // (out, in, rows, tiles)
                                      uint2 gid [[threadgroup_position_in_grid]],
                                      uint2 lane [[thread_position_in_threadgroup]]) {
    uint n = gid.x;
    uint tile = gid.y;
    uint out_features = dims.x;
    uint in_features = dims.y;
    uint rows = dims.z;
    uint tiles = dims.w;
    if (n >= out_features || tile >= tiles) {
        return;
    }

    // The threadgroup is a row wide, so `lane.x` is the lane and `lane.y` is
    // always zero.
    uint lane_index = lane.x;
    if (lane_index >= FEW_ROW_LANES) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    // Lane `l` takes the run of values starting at l * 4 inside the tile. The run
    // is four long, so it never straddles a group boundary and one scale and one
    // bias cover it. That is what keeps a tile's cost down to one weight load
    // per lane rather than a group lookup per value.
    uint j0 = tile * FEW_ROW_TILE_VALUES + lane_index * FEW_ROW_VALUES_PER_LANE;
    uint slot = j0 / 64;
    float scale = nn_bf16_to_f32(srow[slot]);
    float bias = nn_bf16_to_f32(brow[slot]);

    // The reuse: this tile's weights are read once and used by every row below.
    //
    // `j0` is a multiple of four and `FEW_ROW_TILE_VALUES` is a multiple of
    // eight, so `j0 & 7` is zero or four. Either way the four values `j0` to
    // `j0 + 3` sit at nibbles `(j0 & 7) + k`, which stay below eight, so they
    // are one packed word and no second word is needed. The earlier indexing by
    // `k >> 1` treated the pair as spanning two words and read the neighbouring
    // word for the run's second half.
    uint word = wrow[j0 >> 3];

    threadgroup float simd_totals[FEW_ROW_LANES / 32];

    for (uint t = 0; t < rows; ++t) {
        device const float* src = x + t * in_features;
        float total = 0.0f;
        for (uint k = 0; k < FEW_ROW_VALUES_PER_LANE; ++k) {
            uint nibble = (word >> (((j0 & 7u) + k) * 4u)) & 0xFu;
            total = fma(src[j0 + k], float(nibble) * scale + bias, total);
        }

        float simd_total = simd_sum(total);
        if (lane_index % 32 == 0) {
            simd_totals[lane_index / 32] = simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane_index == 0) {
            float sum = simd_totals[0];
            for (uint s = 1; s < FEW_ROW_LANES / 32; ++s) {
                sum += simd_totals[s];
            }
            partial[(n * tiles + tile) * rows + t] = sum;
        }
        // The next row overwrites `simd_totals`, and the read above has to be
        // finished before it does.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The few-row affine 4-bit matmul, pass two: add one output row's tiles.
kernel void q4_matmul_few_rows_reduce(device const float* partial [[buffer(0)]], // [out, tiles, rows]
                                      device float* out [[buffer(1)]],           // [rows, out]
                                      constant uint3& dims [[buffer(2)]],        // (out, rows, tiles)
                                      uint2 position [[thread_position_in_grid]]) {
    uint n = position.x;
    uint t = position.y;
    uint out_features = dims.x;
    uint rows = dims.y;
    uint tiles = dims.z;
    if (n >= out_features || t >= rows) {
        return;
    }

    device const float* column = partial + n * tiles * rows + t;
    float total = 0.0f;
    for (uint k = 0; k < tiles; ++k) {
        total += column[k * rows];
    }
    out[t * out_features + n] = total;
}


// ---------------------------------------------------------------------------
// The simdgroup-matrix affine 4-bit matmul
// ---------------------------------------------------------------------------
//
// # What this is for
//
// The one-row kernel gives one lane to each (output row, token), and the block
// kernel gives one lane to each (output row, block row) with the block's rows
// held in one lane's register array. Both fold a row's terms one `fma` at a
// time, so the dequantised weight is recomputed for every row that reads it.
// The register array's ceiling is sixteen rows, and past it the weight's traffic
// is the whole story again.
//
// This kernel is the shape the references use: the dequantised weight is staged
// once in threadgroup memory and folded by the simdgroup matrix unit, with the
// activation rows as the grid's dimension rather than as a register array. The
// weight's traffic then falls as `rows / MMA_NR1` instead of as `rows`, and the
// arithmetic runs on the matrix unit rather than on the scalar multipliers.
//
// # The tile
//
// A threadgroup owns `MMA_NR1` activation rows and `MMA_NR0` output columns and
// walks the input's columns in chunks of `MMA_NK`. Each chunk stages:
//
//   * the activation, as blocks of eight rows by eight columns, and
//   * the weight, dequantised, as blocks of eight inputs by eight outputs.
//
// The blocks are the unit the matrix operations read. `simdgroup_load` takes a
// source region of `elements_per_row` elements per row, and the block layout
// gives each matrix's eight rows a stride of eight, so the load reads a
// contiguous sixty-four floats.
//
// The two tiles are staged with opposite orientations, because the multiply
// wants the activation's input on the matrix's first index and the weight's
// output on it. The activation's block holds the activation row across the
// eight inputs, so the load's first index lands on the input. The weight's
// block holds the input down the eight outputs, so the same load's first index
// lands on the output.
//
// # The fold
//
// Each simdgroup owns `MMA_ACT_ROWS_PER_SG` activation rows and
// `MMA_OUT_COLS_PER_SG` output columns, which is eight accumulators of eight by
// eight: four row groups by two column groups. Every accumulator is a
// `simdgroup_matrix<float, 8, 8>`, so the products are the same products the
// scalar kernel forms, in the same precision, and only the order of the sum
// differs. The order is the matrix unit's, not the kernel's, so this kernel
// agrees with the one-row kernel to a tolerance rather than bit for bit.

/// The lanes one threadgroup holds. Four simdgroups of thirty-two.
constant uint MMA_THREADS = 128;
/// The activation rows one threadgroup holds.
constant uint MMA_NR1 = 64;
/// The output columns one threadgroup holds.
constant uint MMA_NR0 = 32;
/// The input's columns one chunk holds. Two chunks make a group of sixty-four.
constant uint MMA_NK = 32;

kernel void q4_matmul_mma(device const float* x [[buffer(0)]],      // [rows, in]
                          device const uint* packed [[buffer(1)]],  // [out, in / 8]
                          device const ushort* scales [[buffer(2)]],// [out, in / 64]
                          device const ushort* biases [[buffer(3)]], // [out, in / 64]
                          device float* out [[buffer(4)]],          // [rows, out]
                          constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                          uint3 grid [[threadgroup_position_in_grid]],
                          uint3 tid [[thread_position_in_threadgroup]],
                          uint sgi [[simdgroup_index_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint lane = tid.x;
    uint sg = sgi;
    uint row_base = grid.y * MMA_NR1;
    uint col_base = grid.x * MMA_NR0;

    // The simdgroup's share of the threadgroup's tile: half the rows and half
    // the columns, so four simdgroups cover the whole tile.
    uint sg_row = (sg >> 1) * 32;
    uint sg_col = (sg & 1) * 16;

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    // The activation's tile, and, once the fold is done, the output's tile. The
    // two are the same size, and the fold has finished with the activation when
    // the output needs the room, so they share the memory.
    threadgroup float act_tile[MMA_NR1 * MMA_NK];
    // The weight's tile, dequantised. It is its own memory because the
    // activation's blocks and the weight's blocks are indexed differently.
    threadgroup float w_tile[MMA_NR0 * MMA_NK];

    simdgroup_matrix<float, 8, 8> acc[8];
    for (uint i = 0; i < 8; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint chunk = 0; chunk < in_features; chunk += MMA_NK) {
        // ---- stage the activation ----
        //
        // The tile is blocks of eight rows by eight columns, so the slot is the
        // block's base plus the row's eight plus the column's one. The lane's
        // consecutive slots fall in consecutive banks of the block, and a
        // block's base is a multiple of sixty-four, so the warp's write reaches
        // thirty-two banks.
        for (uint i = lane; i < MMA_NR1 * MMA_NK; i += MMA_THREADS) {
            uint r = i / MMA_NK;
            uint k = i % MMA_NK;
            uint row = row_base + r;
            float value = (row < rows) ? x[row * in_features + chunk + k] : 0.0f;
            uint block = (r / 8) * (MMA_NK / 8) + (k / 8);
            act_tile[block * 64 + (r % 8) * 8 + (k % 8)] = value;
        }

        // ---- stage the weight, dequantised ----
        //
        // The tile is blocks of eight inputs by eight outputs, so the slot is
        // the block's base plus the input's eight plus the output's one. The
        // block's transposed order is the multiply's order.
        //
        // Each lane takes one output column and one of that column's four
        // words, so the warp reads eight columns of one group.
        uint group = chunk / 64;
        for (uint i = lane; i < MMA_NR0 * (MMA_NK / 8); i += MMA_THREADS) {
            uint c = i / (MMA_NK / 8);
            uint w = i % (MMA_NK / 8);
            uint col = col_base + c;
            uint word = packed[col * words_per_row + chunk / 8 + w];
            float scale = nn_bf16_to_f32(scales[col * groups_per_row + group]);
            float bias = nn_bf16_to_f32(biases[col * groups_per_row + group]);
            uint block = w * (MMA_NR0 / 8) + (c / 8);
            uint base = block * 64 + (c % 8);
            for (uint e = 0; e < 8; ++e) {
                uint nibble = (word >> (e * 4)) & 0xFu;
                // The dequantised weight is written out the way the one-row
                // kernel writes it, in the same expression, so the compiler
                // makes the same rounding choice in both.
                w_tile[base + e * 8] = nibble * scale + bias;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- fold ----
        //
        // The activation's matrix holds the input's column on the matrix's
        // column and the activation's row on the matrix's row; the weight's
        // matrix holds the output's column and the input's column. The
        // multiply then gives the output's column and the activation's row.
        for (uint step = 0; step < MMA_NK / 8; ++step) {
            simdgroup_matrix<float, 8, 8> ma[2];
            simdgroup_matrix<float, 8, 8> mb[4];
            for (uint g = 0; g < 2; ++g) {
                uint block = step * (MMA_NR0 / 8) + (sg_col / 8) + g;
                simdgroup_load(ma[g], w_tile + block * 64, 8, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 4; ++j) {
                uint block = (sg_row / 8 + j) * (MMA_NK / 8) + step;
                simdgroup_load(mb[j], act_tile + block * 64, 8, ulong2(0, 0), false);
            }
            for (uint i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(acc[i], mb[i / 2], ma[i % 2], acc[i]);
            }
        }

        // The next chunk overwrites the tiles, and the fold above has to be
        // finished before it does.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- store ----
    //
    // The accumulator holds the output's column on the matrix's column and the
    // activation's row on the matrix's row, and the output is row major, so the
    // store writes the row's eight outputs as eight consecutive floats.
    bool full_rows = row_base + MMA_NR1 <= rows;
    bool full_cols = col_base + MMA_NR0 <= out_features;

    if (full_rows && full_cols) {
        for (uint i = 0; i < 8; ++i) {
            uint r0 = row_base + sg_row + 8 * (i / 2);
            uint c0 = col_base + sg_col + 8 * (i % 2);
            simdgroup_store(acc[i], out + r0 * out_features + c0, out_features, ulong2(0, 0), false);
        }
        return;
    }

    // A short tile is staged and copied out one row at a time, because the
    // matrix store has no bounds of its own. The activation's memory is free
    // by now, and it is the same size.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) {
        uint r0 = sg_row + 8 * (i / 2);
        uint c0 = sg_col + 8 * (i % 2);
        simdgroup_store(acc[i], act_tile + r0 * MMA_NR0 + c0, MMA_NR0, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < MMA_NR1 * MMA_NR0; i += MMA_THREADS) {
        uint r = i / MMA_NR0;
        uint c = i % MMA_NR0;
        if (row_base + r < rows && col_base + c < out_features) {
            out[(row_base + r) * out_features + col_base + c] = act_tile[i];
        }
    }
}

// ---------------------------------------------------------------------------
// The split affine 4-bit matmul
// ---------------------------------------------------------------------------
//
// # What this is for
//
// A decode reads the whole weight for one token, so the weight's traffic is
// the decode's traffic. The wide-load kernel gives one lane to each output
// row, and a decode's small projections have very few output rows: the
// gated delta's two small projections have forty-eight.
//
// Forty-eight lanes is less than one threadgroup, so the projection's cost is
// the latency of the weight's read rather than the weight's bandwidth. The
// measurement that motivated this kernel puts those two projections at about
// four gigabytes per second while the wide projections run at four hundred.
//
// # The split
//
// `q4_matmul_split` splits the input's columns across threads. Each thread
// folds a slice of the input's groups and writes a partial, and
// `q4_matmul_split_reduce` adds the slices.
//
// # The order
//
// Within a slice the terms are folded in the wide kernel's order, with the
// wide kernel's expression for the dequantised weight, so the compiler makes
// the same rounding choice. Across the slices the sum is a different
// partition of the same sum, so the two agree to a tolerance rather than bit
// for bit.

/// The groups of sixty-four values the split divides the input's columns by.
///
/// One group is sixty-four values, and eight packed words hold sixty-four
/// values, so a slice is a whole number of groups and one scale and one bias
/// cover each slice's run.
constant uint Q4_SPLIT_GROUP = 64;

/// The split affine 4-bit matmul: out = x @ dequant(weight)^T, with the input's
/// columns split across threads.
///
/// # The grid
///
/// The grid is (output rows, slices, rows), and one thread owns one (output
/// row, slice, row) triple. The thread reads the slice's groups of that
/// row's weight and folds them into one partial.
///
/// The host promises that the row's groups divide evenly among the slices, so
/// every slice owns the same number of groups and no thread reads past the
/// row's end.
kernel void q4_matmul_split(device const float* x [[buffer(0)]],       // [rows, in]
                            device const uint* packed [[buffer(1)]],   // [out, in / 8]
                            device const ushort* scales [[buffer(2)]], // [out, in / 64]
                            device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                            device float* partial [[buffer(4)]],        // [out, splits, rows]
                            constant uint4& dims [[buffer(5)]],         // (out, in, rows, splits)
                            uint3 position [[thread_position_in_grid]]) {
    uint n = position.x;
    uint s = position.y;
    uint t = position.z;
    uint out_features = dims.x;
    uint in_features = dims.y;
    uint rows = dims.z;
    uint splits = dims.w;
    if (n >= out_features || s >= splits || t >= rows) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / Q4_SPLIT_GROUP;
    uint groups_per_split = groups_per_row / splits;
    uint first_group = s * groups_per_split;

    device const float* src = x + t * in_features;
    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    float total = 0.0f;

    // Four groups at a time: four scales, four biases, and eight sixteen-byte
    // loads of the weight. One group is sixty-four values, so four groups are
    // two hundred and fifty-six values and thirty-two words.
    uint fours = groups_per_split / 4;
    for (uint k = 0; k < fours; ++k) {
        uint g = first_group + k * 4;
        ushort4 scales4 = *reinterpret_cast<const device ushort4*>(srow + g);
        ushort4 biases4 = *reinterpret_cast<const device ushort4*>(brow + g);
        uint4 w0 = *reinterpret_cast<const device uint4*>(wrow + g * 8);
        uint4 w1 = *reinterpret_cast<const device uint4*>(wrow + g * 8 + 4);
        uint4 w2 = *reinterpret_cast<const device uint4*>(wrow + (g + 1) * 8);
        uint4 w3 = *reinterpret_cast<const device uint4*>(wrow + (g + 1) * 8 + 4);
        uint4 w4 = *reinterpret_cast<const device uint4*>(wrow + (g + 2) * 8);
        uint4 w5 = *reinterpret_cast<const device uint4*>(wrow + (g + 2) * 8 + 4);
        uint4 w6 = *reinterpret_cast<const device uint4*>(wrow + (g + 3) * 8);
        uint4 w7 = *reinterpret_cast<const device uint4*>(wrow + (g + 3) * 8 + 4);
        uint base = g * 64;
        total = q4_wide_fold_group(src, base + 0, w0, w1, nn_bf16_to_f32(scales4.x), nn_bf16_to_f32(biases4.x), total);
        total = q4_wide_fold_group(src, base + 64, w2, w3, nn_bf16_to_f32(scales4.y), nn_bf16_to_f32(biases4.y), total);
        total = q4_wide_fold_group(src, base + 128, w4, w5, nn_bf16_to_f32(scales4.z), nn_bf16_to_f32(biases4.z), total);
        total = q4_wide_fold_group(src, base + 192, w6, w7, nn_bf16_to_f32(scales4.w), nn_bf16_to_f32(biases4.w), total);
    }

    // The groups that did not fill a fours.
    for (uint g = fours * 4; g < groups_per_split; ++g) {
        uint gi = first_group + g;
        float scale = nn_bf16_to_f32(srow[gi]);
        float bias = nn_bf16_to_f32(brow[gi]);
        uint4 low = *reinterpret_cast<const device uint4*>(wrow + gi * 8);
        uint4 high = *reinterpret_cast<const device uint4*>(wrow + gi * 8 + 4);
        total = q4_wide_fold_group(src, gi * 64, low, high, scale, bias, total);
    }

    partial[(n * splits + s) * rows + t] = total;
}

/// The merge of the split affine 4-bit matmul's partials.
///
/// The slices are added in order, so the merge is deterministic.
kernel void q4_matmul_split_reduce(device const float* partial [[buffer(0)]], // [out, splits, rows]
                                   device float* out [[buffer(1)]],           // [rows, out]
                                   constant uint3& dims [[buffer(2)]],        // (out, rows, splits)
                                   uint2 position [[thread_position_in_grid]]) {
    uint n = position.x;
    uint t = position.y;
    uint out_features = dims.x;
    uint rows = dims.y;
    uint splits = dims.z;
    if (n >= out_features || t >= rows) {
        return;
    }

    device const float* column = partial + n * splits * rows + t;
    float total = 0.0f;
    for (uint k = 0; k < splits; ++k) {
        total += column[k * rows];
    }
    out[t * out_features + n] = total;
}

// The narrow-column multi-row affine 4-bit matmul: out = x @ dequant(weight)^T.
//
// # What this is
//
// `q4_matmul` gives one lane to each (output row, token), and that lane walks
// the whole weight row alone. At a production prefill the decay gates'
// projections are `rows x 48` against an input width of five thousand: every
// one of the row's forty-eight lanes reads the same twenty kilobytes of
// activations the other forty-seven just read, so the block's activation
// traffic is the projection width times the activations, and the weight is
// read once per activation row.
//
// This kernel gives one threadgroup four activation rows and sixty-four
// output columns. The threadgroup stages its four rows' inputs for one group
// of sixty-four columns in threadgroup memory — four coalesced reads the
// whole threadgroup then shares — and each lane folds its own output column
// against all four staged rows. The weight crosses the threadgroup once for
// four rows instead of once per row, and the activations cross it once
// instead of once per output column.
//
// # The order is the same, so the two agree bit for bit
//
// Each live lane folds its output's terms in the input's ascending order,
// one `fma` each, with the dequantised weight written out in the one-row
// kernel's own expression, so the compiler makes the same rounding choice in
// both kernels and the two agree bit for bit. The accumulator never leaves
// the lane: the tile stages the activations, it does not split the
// reduction. Each lane's four accumulators are four named floats, so there
// is no local array for Metal to keep in thread-local memory.
//
// # What the host has to promise
//
// The staged columns run sixty-four wide and the packed words are read four
// at a time, so the input width has to be a whole number of groups of
// sixty-four — which makes every weight row start on a sixteen-byte boundary
// and leaves no tail group. The output width runs to sixty-four columns a
// threadgroup; a lane past the last column stages with its neighbours and
// reaches every barrier, and folds and stores nothing. The activation rows
// are the grid's second dimension in blocks of four, so any row count is
// served, and a lane's rows past the block's end stage as zeros and store
// nothing.
//
// # The tile is a run of groups, double-buffered
//
// One group staged at a time would make the threadgroup's speed one global
// load's latency per group: stage, wait for it, fold it, and only then ask
// for the next. Four groups ride in the tile instead, and the tile is
// double-buffered, so the next pass's staging overlaps the current pass's
// folds and one barrier per pass is all the fold ever waits on. The staged
// values are still copies of the activations, and the fold is still the
// scalar kernel's own order, so the schedule changes none of the bits.
//
// # A threadgroup holds two folds, and that is the fourth win
//
// One lane folding one output column carries four accumulators — four
// independent chains — and four chains just hide one `fma`'s latency. A
// threadgroup of one hundred and twenty-eight lanes stages eight rows at
// once and folds them as two halves: the first simdgroup pair folds the
// block's first four rows, the second folds the last four. Every lane still
// carries four named accumulators, the tile stages once for the whole
// threadgroup, and the device holds twice the chains in flight per staged
// byte. Eight rows a threadgroup also makes the grid's second dimension
// smaller by half, which at the production shapes is what fits the run in
// whole waves rather than leaving threads to trail after them.
constant uint Q4_NARROW_COLS = 64;
constant uint Q4_NARROW_THREADS = 128;
constant uint Q4_NARROW_ROWS = 8;
constant uint Q4_NARROW_GROUPS = 4;
constant uint Q4_NARROW_COLS_STAGED = Q4_NARROW_COLS * Q4_NARROW_GROUPS;

// Stage this half's four rows of one pass's groups into tile `buf`.
//
// The threadgroup's first simdgroup pair stages the block's first four rows
// and the second stages the last four. Each thread reads one sixteen-byte
// run per row, so a warp's read is four consecutive runs of one row. A row
// past the block's end stages as zeros, and so does a group past the input's
// width — the fold skips those groups, so the zeros are never folded.
inline void q4_narrow_stage(threadgroup float (*tile)[Q4_NARROW_ROWS][Q4_NARROW_COLS_STAGED],
                            device const float* x,
                            uint rows,
                            uint in_features,
                            uint row0,
                            uint group0,
                            uint buf,
                            uint tid) {
    uint groups_per_row = in_features / 64;
    uint half_index = tid / (Q4_NARROW_THREADS / 2);
    uint slot = tid % (Q4_NARROW_COLS_STAGED / 4);
    uint first = half_index * (Q4_NARROW_ROWS / 2);
    for (uint r = 0; r < Q4_NARROW_ROWS / 2; ++r) {
        uint row = row0 + first + r;
        uint g = group0 + (slot * 4) / 64;
        float4 value = 0.0f;
        if (row < rows && g < groups_per_row) {
            value = *reinterpret_cast<const device float4*>(
                x + row * in_features + g * 64 + (slot * 4) % 64);
        }
        *reinterpret_cast<threadgroup float4*>(&tile[buf][first + r][slot * 4]) = value;
    }
}

// Fold the eight nibbles of one packed word into the four accumulators.
//
// The word covers the staged columns `E` to `E + 7`, least significant
// nibble first, and each accumulator folds its own row's staged values
// against the dequantised weights in the input's ascending order. The
// dequantised weight is written out the way `q4_matmul` writes it, in the
// same expression, so the compiler makes the same rounding choice in both
// kernels and the two agree bit for bit.
#define Q4_NARROW_FOLD_WORD(TILE, WORD, E)                                                    \
    do {                                                                                      \
        acc0 = fma(TILE[0][(E) + 0], float(((WORD) >> 0) & 0xFu) * scale + bias, acc0);       \
        acc0 = fma(TILE[0][(E) + 1], float(((WORD) >> 4) & 0xFu) * scale + bias, acc0);       \
        acc0 = fma(TILE[0][(E) + 2], float(((WORD) >> 8) & 0xFu) * scale + bias, acc0);       \
        acc0 = fma(TILE[0][(E) + 3], float(((WORD) >> 12) & 0xFu) * scale + bias, acc0);      \
        acc0 = fma(TILE[0][(E) + 4], float(((WORD) >> 16) & 0xFu) * scale + bias, acc0);      \
        acc0 = fma(TILE[0][(E) + 5], float(((WORD) >> 20) & 0xFu) * scale + bias, acc0);      \
        acc0 = fma(TILE[0][(E) + 6], float(((WORD) >> 24) & 0xFu) * scale + bias, acc0);      \
        acc0 = fma(TILE[0][(E) + 7], float(((WORD) >> 28) & 0xFu) * scale + bias, acc0);      \
        acc1 = fma(TILE[1][(E) + 0], float(((WORD) >> 0) & 0xFu) * scale + bias, acc1);       \
        acc1 = fma(TILE[1][(E) + 1], float(((WORD) >> 4) & 0xFu) * scale + bias, acc1);       \
        acc1 = fma(TILE[1][(E) + 2], float(((WORD) >> 8) & 0xFu) * scale + bias, acc1);       \
        acc1 = fma(TILE[1][(E) + 3], float(((WORD) >> 12) & 0xFu) * scale + bias, acc1);      \
        acc1 = fma(TILE[1][(E) + 4], float(((WORD) >> 16) & 0xFu) * scale + bias, acc1);      \
        acc1 = fma(TILE[1][(E) + 5], float(((WORD) >> 20) & 0xFu) * scale + bias, acc1);      \
        acc1 = fma(TILE[1][(E) + 6], float(((WORD) >> 24) & 0xFu) * scale + bias, acc1);      \
        acc1 = fma(TILE[1][(E) + 7], float(((WORD) >> 28) & 0xFu) * scale + bias, acc1);      \
        acc2 = fma(TILE[2][(E) + 0], float(((WORD) >> 0) & 0xFu) * scale + bias, acc2);       \
        acc2 = fma(TILE[2][(E) + 1], float(((WORD) >> 4) & 0xFu) * scale + bias, acc2);       \
        acc2 = fma(TILE[2][(E) + 2], float(((WORD) >> 8) & 0xFu) * scale + bias, acc2);       \
        acc2 = fma(TILE[2][(E) + 3], float(((WORD) >> 12) & 0xFu) * scale + bias, acc2);      \
        acc2 = fma(TILE[2][(E) + 4], float(((WORD) >> 16) & 0xFu) * scale + bias, acc2);      \
        acc2 = fma(TILE[2][(E) + 5], float(((WORD) >> 20) & 0xFu) * scale + bias, acc2);      \
        acc2 = fma(TILE[2][(E) + 6], float(((WORD) >> 24) & 0xFu) * scale + bias, acc2);      \
        acc2 = fma(TILE[2][(E) + 7], float(((WORD) >> 28) & 0xFu) * scale + bias, acc2);      \
        acc3 = fma(TILE[3][(E) + 0], float(((WORD) >> 0) & 0xFu) * scale + bias, acc3);       \
        acc3 = fma(TILE[3][(E) + 1], float(((WORD) >> 4) & 0xFu) * scale + bias, acc3);       \
        acc3 = fma(TILE[3][(E) + 2], float(((WORD) >> 8) & 0xFu) * scale + bias, acc3);       \
        acc3 = fma(TILE[3][(E) + 3], float(((WORD) >> 12) & 0xFu) * scale + bias, acc3);      \
        acc3 = fma(TILE[3][(E) + 4], float(((WORD) >> 16) & 0xFu) * scale + bias, acc3);      \
        acc3 = fma(TILE[3][(E) + 5], float(((WORD) >> 20) & 0xFu) * scale + bias, acc3);      \
        acc3 = fma(TILE[3][(E) + 6], float(((WORD) >> 24) & 0xFu) * scale + bias, acc3);      \
        acc3 = fma(TILE[3][(E) + 7], float(((WORD) >> 28) & 0xFu) * scale + bias, acc3);      \
    } while (0)

kernel void q4_matmul_narrow(device const float* x [[buffer(0)]],      // [rows, in]
                             device const uint* packed [[buffer(1)]],  // [out, in / 8]
                             device const ushort* scales [[buffer(2)]],// [out, in / 64]
                             device const ushort* biases [[buffer(3)]], // [out, in / 64]
                             device float* out [[buffer(4)]],          // [rows, out]
                             constant uint4& dims [[buffer(5)]],       // (rows, out, in, 0)
                             uint2 group [[threadgroup_position_in_grid]],
                             uint2 tid [[thread_position_in_threadgroup]]) {
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    // Both halves fold the same output columns: the lane's column is its
    // place in its half, and its half decides the rows.
    uint n = group.x * Q4_NARROW_COLS + tid.x % Q4_NARROW_COLS;
    uint row0 = group.y * Q4_NARROW_ROWS;

    // A lane past the last output column stages with its neighbours — every
    // lane of the threadgroup reaches every barrier — and folds a harmless
    // row zero's weight while it waits.
    bool live = n < out_features;
    uint safe = live ? n : 0u;
    device const uint* wrow = packed + safe * words_per_row;
    device const ushort* srow = scales + safe * groups_per_row;
    device const ushort* brow = biases + safe * groups_per_row;

    // The staged activations: this threadgroup's eight rows, one pass of
    // four groups at a time, double-buffered so the next pass's staging
    // overlaps this pass's folds. Two tiles of eight rows by two hundred
    // and fifty-six columns is sixteen kilobytes.
    threadgroup float xs[2][Q4_NARROW_ROWS][Q4_NARROW_COLS_STAGED];

    // This lane's half folds the block's first four rows or the last four.
    uint half_index = tid.x / (Q4_NARROW_THREADS / 2);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint passes = (groups_per_row + Q4_NARROW_GROUPS - 1) / Q4_NARROW_GROUPS;
    q4_narrow_stage(xs, x, rows, in_features, row0, 0, 0, tid.x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = 0; p < passes; ++p) {
        uint buf = p & 1u;
        uint g0 = p * Q4_NARROW_GROUPS;
        // The next pass stages into the other tile while this pass's folds
        // run; the barrier at the end of the pass is what every lane waits
        // on.
        if (p + 1 < passes) {
            q4_narrow_stage(xs, x, rows, in_features, row0, g0 + Q4_NARROW_GROUPS, buf ^ 1u,
                            tid.x);
        }
        if (live) {
            // This lane's half of the staged tile, as four rows.
            threadgroup float (*rows)[Q4_NARROW_COLS_STAGED] =
                xs[buf] + half_index * (Q4_NARROW_ROWS / 2);
            for (uint i = 0; i < Q4_NARROW_GROUPS; ++i) {
                uint g = g0 + i;
                // A group past the input's width staged as zeros above and
                // is skipped here, so nothing reads a weight row that does
                // not exist and no accumulator absorbs a term that is not
                // its own.
                if (g < groups_per_row) {
                    float scale = nn_bf16_to_f32(srow[g]);
                    float bias = nn_bf16_to_f32(brow[g]);
                    uint4 low = *reinterpret_cast<const device uint4*>(wrow + g * 8);
                    uint4 high = *reinterpret_cast<const device uint4*>(wrow + g * 8 + 4);
                    uint e0 = i * 64;
                    Q4_NARROW_FOLD_WORD(rows, low.x, e0 + 0);
                    Q4_NARROW_FOLD_WORD(rows, low.y, e0 + 8);
                    Q4_NARROW_FOLD_WORD(rows, low.z, e0 + 16);
                    Q4_NARROW_FOLD_WORD(rows, low.w, e0 + 24);
                    Q4_NARROW_FOLD_WORD(rows, high.x, e0 + 32);
                    Q4_NARROW_FOLD_WORD(rows, high.y, e0 + 40);
                    Q4_NARROW_FOLD_WORD(rows, high.z, e0 + 48);
                    Q4_NARROW_FOLD_WORD(rows, high.w, e0 + 56);
                }
            }
        }
        // The next pass's tile is fully staged by now, and this pass's
        // folds have finished reading theirs.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live) {
        uint first = row0 + half_index * (Q4_NARROW_ROWS / 2);
        if (first + 0 < rows) {
            out[(first + 0) * out_features + n] = acc0;
        }
        if (first + 1 < rows) {
            out[(first + 1) * out_features + n] = acc1;
        }
        if (first + 2 < rows) {
            out[(first + 2) * out_features + n] = acc2;
        }
        if (first + 3 < rows) {
            out[(first + 3) * out_features + n] = acc3;
        }
    }
}
