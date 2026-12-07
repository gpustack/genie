// The one-row affine 4-bit matmul, with one simdgroup per output row.
//
// # What this is for
//
// The decode reads the whole weight for one token, so the weight's traffic is
// the decode's traffic, and the width of the loads is what decides how fast
// that traffic moves.
//
// The shipped one-row kernel gives one lane to each output row and folds that
// row's whole reduction in the lane. Two things follow from that, and both
// cost the decode.
//
// The lane's load is a sixteen-byte load of the row's weight, and the warp's
// thirty-two lanes are thirty-two different rows, so the warp's load reaches
// thirty-two different cache lines to move one line's worth of data. And the
// lane's reduction is one dependent chain of `fma`s, so the row's arithmetic
// runs at the chain's rate however much bandwidth is left over.
//
// This kernel gives one simdgroup to each output row. The warp's load then
// reaches one row's weight rather than thirty-two rows' weights, and the
// reduction is thirty-two chains the machine interleaves rather than one.
//
// The measurement that asked for this put the decode's matmul at a hundred and
// thirty-five gigabytes per second on a device whose copies move four hundred
// and seventy-eight, so three and a half times of the bandwidth was idle.
//
// # The tokens
//
// A decode step is one token, but several requests decode together, and each
// of them wants the same weight. One dispatch per token reads the weight once
// per token, so the weight's traffic grows with the number of requests.
//
// This kernel therefore folds up to eight tokens against one read of the
// weight. The weight's traffic is the same whatever the token count is, so the
// aggregate rate grows with it.
//
// The dequantisation is hoisted out of the token loop to make that possible.
// Each word's eight values are dequantised once and then applied to every
// token's accumulator, so the weight is read once and dequantised once for the
// whole block of tokens.
//
// The activation is still read once per token, and it is read once per output
// row, so the activation's traffic grows with the token count too. What the
// folding buys is the weight: the weight is the traffic that comes from
// memory, and the activation is the traffic that comes from the cache.
//
// The tokens are folded against the weight in the one-token kernel's order,
// over the same values, with the same dequantised weight written out in the
// same expression. So each token's row is the one-token kernel's row, bit for
// bit, and the batched decode is indistinguishable from the serial one. The
// comparison is pinned in `crates/metal/tests/test_affine4_row_tokens.rs`.
//
// # The lane mapping
//
// The thirty-two lanes are four lane-groups of eight lanes.
//
// A block is two hundred and fifty-six values: thirty-two packed words, one
// hundred and twenty-eight bytes. Within a block the eight lanes take the
// eight sub-blocks of thirty-two values each, and a sub-block is four packed
// words, so a lane's load is sixteen bytes and the eight lanes of a
// lane-group read one block's weight in eight consecutive pieces.
//
// The four lane-groups stride the blocks: lane-group g takes blocks g, g + 4,
// g + 8 and so on. So one step covers four blocks, and the warp's load is
// four blocks' weight, five hundred and twelve bytes, in four runs of a
// hundred and twenty-eight.
//
// The lane's thirty-two values are the second half or the first half of one
// scale-and-bias group, because a block holds four groups of sixty-four
// values and a sub-block holds thirty-two. So a lane needs one scale and one
// bias, and the group it needs is the block's fourth plus the sub-block's
// half.
//
// # The reduction
//
// Each lane folds its own values, in the input's column order and with the
// same dequantised weight the shipped kernel writes out, so the products are
// the same products in the same precision. One `simd_sum` then reduces the
// thirty-two lanes' partials into the row's total.
//
// The sum's order is the simdgroup's rather than the input's, so this kernel
// and the shipped one agree to a tolerance rather than bit for bit. The
// tolerance is pinned in `crates/metal/tests/test_affine4_row.rs`.
//
// There is one simdgroup per threadgroup, so the reduction is entirely inside
// the simdgroup and nothing is combined through threadgroup memory.
//
// # The host's promise
//
// The width is a whole number of blocks, so the last step's tail is a lane
// group with no block rather than a partial block, and this kernel has no
// tail path. The host refuses a width that is not, and the refusal is in
// `metal::nn::q4_row_serves`.
//
// The grid is one threadgroup per output row and the threadgroup is one
// simdgroup, so the grid is as wide as the output and no wider. A projection
// with few output rows therefore leaves the device idle next to it, which is
// what the shipped split path exists to answer; this kernel answers it with
// thirty-two times the lanes rather than with a second dispatch.

#include <metal_stdlib>

using namespace metal;

/// The float the device reads from a bfloat16.
inline float q4_row_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

/// The values one block holds.
///
/// A block is thirty-two packed words, so it is two hundred and fifty-six
/// values, and it holds four scale-and-bias groups.
constant uint Q4_ROW_BLOCK_VALUES = 256;

/// The packed words one block holds.
constant uint Q4_ROW_BLOCK_WORDS = 32;

// The tile variant this family was compiled with.
//
// `hack/lib/build-metallib.sh` sets the two macros from `NN_ROW_VARIANT`;
// with none set the shape is the shipped one. A shape outside the table below
// is a compile error, so a build nobody measured cannot come out of this file
// by accident.
#ifndef NN_ROW_LANES
#define NN_ROW_LANES 32
#endif
#ifndef NN_ROW_SUB_WORDS
#define NN_ROW_SUB_WORDS 4
#endif
#if NN_ROW_LANES == 32 && NN_ROW_SUB_WORDS == 4
#elif NN_ROW_LANES == 64 && NN_ROW_SUB_WORDS == 4
#elif NN_ROW_LANES == 128 && NN_ROW_SUB_WORDS == 4
#elif NN_ROW_LANES == 32 && NN_ROW_SUB_WORDS == 8
#elif NN_ROW_LANES == 64 && NN_ROW_SUB_WORDS == 8
#elif NN_ROW_LANES == 128 && NN_ROW_SUB_WORDS == 8
#else
#error "this row-kernel shape is outside the committed tuning matrix"
#endif

/// The values one lane owns inside a block.
///
/// The lanes of a lane-group split a block's two hundred and fifty-six values
/// into equal pieces, and a piece is four packed words at the shipped width,
/// so a lane's load is sixteen bytes; the thirty-two-byte variant gives each
/// lane a whole scale-and-bias group.
constant uint Q4_ROW_SUB_VALUES = NN_ROW_SUB_WORDS * 8;

/// The packed words one lane owns inside a block.
constant uint Q4_ROW_SUB_WORDS = NN_ROW_SUB_WORDS;

/// The lanes one lane-group holds.
///
/// A lane-group covers one block together: its lanes' pieces partition the
/// block's two hundred and fifty-six values.
constant uint Q4_ROW_GROUP_LANES = Q4_ROW_BLOCK_VALUES / Q4_ROW_SUB_VALUES;

/// The lane-groups one simdgroup holds.
constant uint Q4_ROW_LANE_GROUPS = NN_ROW_LANES / Q4_ROW_GROUP_LANES;

/// The blocks one step covers.
///
/// One step gives each lane-group one block, and the lane-groups stride the
/// blocks by this many, so one step covers a lane-group per block.
constant uint Q4_ROW_STEP_BLOCKS = Q4_ROW_LANE_GROUPS;

/// The tokens one dispatch folds against one read of the weight.
///
/// The bound is a register bound: the kernel holds one accumulator per token,
/// and a token's accumulator lives beside the eight dequantised values and the
/// activation of the token being folded. Eight tokens fit in a lane's register
/// file with room to spare, and the bound is what the host refuses a larger
/// token count over.
constant uint Q4_ROW_MAX_TOKENS = 8;

/// The output rows one threadgroup folds against one read of the activation.
///
/// # Why the rows share a threadgroup
///
/// A projection's activation is read once for every output row: the
/// activation is the input, and each output row needs all of it. So the
/// activation's traffic is the output's width times the input's width, and
/// the weight's traffic is half of that. The activation's traffic is therefore
/// eight times the weight's traffic for one token, and it grows with the
/// token count: a batch of eight decodes reads eight times the activation
/// that one decode reads.
///
/// The activation is read from the cache and not from memory, so the traffic
/// is not a memory-bandwidth cost. It is still a cost, and the measurement
/// that asked for this kernel found it to be the cost that stopped the
/// batched decode from scaling: the batched kernel read the activation once
/// per output row and the activation's traffic put the batched path's
/// bandwidth ceiling where the serial path's arithmetic was.
///
/// A threadgroup that folds several output rows reads the activation once
/// and folds it against all of them, so the activation's traffic falls with
/// the number of rows the threadgroup holds. The weight's traffic does not
/// change: every output row's weight is still read once.
///
/// The bound is a register bound: the kernel holds one accumulator per token
/// and per row, so the rows and the tokens share the lane's register file.
/// Eight rows and eight tokens are sixty-four accumulators, which fit beside
/// the dequantised values and the activation being folded.
constant uint Q4_ROW_ROWS_PER_GROUP = 4;

/// The eight dequantised values one packed word holds.
///
/// The values are computed once per word and then shared by every token, so
/// the weight's traffic does not grow with the token count.
struct Q4RowValues {
    float v0;
    float v1;
    float v2;
    float v3;
    float v4;
    float v5;
    float v6;
    float v7;
};

/// The dequantised values of one packed word.
///
/// The expression is the one the one-token kernel writes, in the same form,
/// so the compiler makes the same rounding choice in both and the two fold
/// the same products.
inline Q4RowValues q4_row_dequantise(uint word, float scale, float bias) {
    Q4RowValues values;
    values.v0 = float((word >> 0) & 0xFu) * scale + bias;
    values.v1 = float((word >> 4) & 0xFu) * scale + bias;
    values.v2 = float((word >> 8) & 0xFu) * scale + bias;
    values.v3 = float((word >> 12) & 0xFu) * scale + bias;
    values.v4 = float((word >> 16) & 0xFu) * scale + bias;
    values.v5 = float((word >> 20) & 0xFu) * scale + bias;
    values.v6 = float((word >> 24) & 0xFu) * scale + bias;
    values.v7 = float((word >> 28) & 0xFu) * scale + bias;
    return values;
}

/// Fold one word's eight dequantised values into one token's accumulator.
///
/// The order is the one-token kernel's order: the word's eight values are
/// folded one `fma` at a time, in the input's column order, into the same
/// accumulator the one-token kernel folds them into.
inline float q4_row_apply_word(Q4RowValues values, float4 first, float4 second, float total) {
    total = fma(first.x, values.v0, total);
    total = fma(first.y, values.v1, total);
    total = fma(first.z, values.v2, total);
    total = fma(first.w, values.v3, total);
    total = fma(second.x, values.v4, total);
    total = fma(second.y, values.v5, total);
    total = fma(second.z, values.v6, total);
    total = fma(second.w, values.v7, total);
    return total;
}

/// Fold one word's eight values into one token's accumulator, with the values
/// already split into two halves of four.
///
/// The order is the one-token kernel's order: the word's eight values are
/// folded one `fma` at a time, in the input's column order, into the same
/// accumulator the one-token kernel folds them into. The halves are the
/// halves the staged values are kept in, so the fold is the same fold.
inline float q4_row_apply_values(float4 low, float4 high, float4 first, float4 second, float total) {
    total = fma(first.x, low.x, total);
    total = fma(first.y, low.y, total);
    total = fma(first.z, low.z, total);
    total = fma(first.w, low.w, total);
    total = fma(second.x, high.x, total);
    total = fma(second.y, high.y, total);
    total = fma(second.z, high.z, total);
    total = fma(second.w, high.w, total);
    return total;
}

/// The one-row affine 4-bit matmul: out = x @ dequant(weight)^T, with one
/// simdgroup per output row.
///
/// # The grid
///
/// The grid is one threadgroup per output row and the threadgroup is one
/// simdgroup, so a row is folded by thirty-two lanes that split the row's
/// reduction. The kernel serves up to eight tokens: a decode is one token, a
/// batch of decodes is a few, and the weight is read once for all of them.
///
/// # The bounds
///
/// The host promises that the width is a whole number of blocks, that the
/// token count is between one and the kernel's bound, and that the row is
/// inside the output. The first promise is what makes the last step's tail a
/// lane group with no block rather than a partial block.
kernel void q4_matmul_row(device const float* x [[buffer(0)]],         // [tokens, in]
                          device const uint* packed [[buffer(1)]],     // [out, in / 8]
                          device const ushort* scales [[buffer(2)]],   // [out, in / 64]
                          device const ushort* biases [[buffer(3)]],    // [out, in / 64]
                          device float* out [[buffer(4)]],             // [tokens, out]
                          constant uint3& dims [[buffer(5)]],           // (tokens, out, in)
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    uint n = row;
    uint tokens = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (n >= out_features || tokens < 1 || tokens > Q4_ROW_MAX_TOKENS) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;
    uint blocks_per_row = in_features / Q4_ROW_BLOCK_VALUES;

    device const float* src = x;
    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    // The lane's lane-group and its place inside it.
    uint lane_group = lane / Q4_ROW_GROUP_LANES;
    uint sub = lane % Q4_ROW_GROUP_LANES;

    // One accumulator per token. Every loop that touches the array has a
    // constant trip count and indexes it with that constant, so the compiler
    // unrolls the loop and the elements become distinct registers.
    float total[Q4_ROW_MAX_TOKENS];
    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        total[t] = 0.0f;
    }

    uint steps = (blocks_per_row + Q4_ROW_STEP_BLOCKS - 1) / Q4_ROW_STEP_BLOCKS;
    for (uint step = 0; step < steps; ++step) {
        // The lane-group strides the blocks by the step's width, so the four
        // lane-groups of one step cover four consecutive blocks.
        uint block = step * Q4_ROW_STEP_BLOCKS + lane_group;
        if (block >= blocks_per_row) {
            // The width is not a whole number of steps, so this lane-group has
            // no block in the last step. Its partial stays zero.
            continue;
        }

        // The lane's first value and its first packed word. Both are whole
        // numbers of sixteen bytes, so the loads are aligned.
        uint value_base = block * Q4_ROW_BLOCK_VALUES + sub * Q4_ROW_SUB_VALUES;
        uint word_base = block * Q4_ROW_BLOCK_WORDS + sub * Q4_ROW_SUB_WORDS;

        // The lane's values are one or more whole scale-and-bias groups' worth
        // of one group: a thirty-two-value piece is half of a group and shares
        // it with the next lane, a sixty-four-value piece is a whole group.
        uint group = block * (Q4_ROW_BLOCK_VALUES / 64) + (sub * Q4_ROW_SUB_VALUES) / 64;
        float scale = q4_row_bf16_to_f32(srow[group]);
        float bias = q4_row_bf16_to_f32(brow[group]);

#if NN_ROW_SUB_WORDS == 4
        uint4 words = *reinterpret_cast<const device uint4*>(wrow + word_base);

        // The four words, each dequantised once and then applied to every
        // token's accumulator. The weight is read once and dequantised once
        // for the whole block of tokens.
        //
        // The activation of a token is read inside the token loop, one token
        // at a time, so the kernel never holds more than one token's
        // activation at once.
        Q4RowValues values = q4_row_dequantise(words.x, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a0 = *reinterpret_cast<const device float4*>(token_row + value_base);
                float4 a1 = *reinterpret_cast<const device float4*>(token_row + value_base + 4);
                total[t] = q4_row_apply_word(values, a0, a1, total[t]);
            }
        }

        values = q4_row_dequantise(words.y, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a2 = *reinterpret_cast<const device float4*>(token_row + value_base + 8);
                float4 a3 = *reinterpret_cast<const device float4*>(token_row + value_base + 12);
                total[t] = q4_row_apply_word(values, a2, a3, total[t]);
            }
        }

        values = q4_row_dequantise(words.z, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a4 = *reinterpret_cast<const device float4*>(token_row + value_base + 16);
                float4 a5 = *reinterpret_cast<const device float4*>(token_row + value_base + 20);
                total[t] = q4_row_apply_word(values, a4, a5, total[t]);
            }
        }

        values = q4_row_dequantise(words.w, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a6 = *reinterpret_cast<const device float4*>(token_row + value_base + 24);
                float4 a7 = *reinterpret_cast<const device float4*>(token_row + value_base + 28);
                total[t] = q4_row_apply_word(values, a6, a7, total[t]);
            }
        }
#else
        // The lane's words, flat: one uint per eight values, two uint4 loads.
        // The word loop is the four-word path's, generalized; every index is
        // a constant after unrolling, so the words stay in registers.
        uint words[Q4_ROW_SUB_WORDS];
        {
            uint4 quad = *reinterpret_cast<const device uint4*>(wrow + word_base);
            words[0] = quad.x;
            words[1] = quad.y;
            words[2] = quad.z;
            words[3] = quad.w;
            uint4 quad_hi = *reinterpret_cast<const device uint4*>(wrow + word_base + 4);
            words[4] = quad_hi.x;
            words[5] = quad_hi.y;
            words[6] = quad_hi.z;
            words[7] = quad_hi.w;
        }

        Q4RowValues values;
        #pragma unroll
        for (uint w = 0; w < Q4_ROW_SUB_WORDS; ++w) {
            values = q4_row_dequantise(words[w], scale, bias);
            #pragma unroll
            for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
                if (t < tokens) {
                    device const float* token_row = src + t * in_features;
                    float4 a0 = *reinterpret_cast<const device float4*>(token_row + value_base + w * 8);
                    float4 a1 = *reinterpret_cast<const device float4*>(token_row + value_base + w * 8 + 4);
                    total[t] = q4_row_apply_word(values, a0, a1, total[t]);
                }
            }
        }
#endif
    }

    // One reduction per token. At the shipped shape the thirty-two lanes are
    // one simdgroup, and one `simd_sum` holds the token's total. A wider
    // threadgroup holds several simdgroups, so each simdgroup reduces its own
    // partial first and the threadgroup adds the simdgroups' totals in
    // simdgroup order.
#if NN_ROW_LANES == 32
    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        if (t < tokens) {
            total[t] = simd_sum(total[t]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                out[t * out_features + n] = total[t];
            }
        }
    }
#else
    threadgroup float sg_total[NN_ROW_LANES / 32][Q4_ROW_MAX_TOKENS];
    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        if (t < tokens) {
            total[t] = simd_sum(total[t]);
        }
    }
    if (lane % 32 == 0) {
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                sg_total[lane / 32][t] = total[t];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                float sum = 0.0f;
                #pragma unroll
                for (uint s = 0; s < NN_ROW_LANES / 32; ++s) {
                    sum += sg_total[s][t];
                }
                out[t * out_features + n] = sum;
            }
        }
    }
#endif
}


/// The grouped affine 4-bit matmul: out = x @ dequant(weight)^T, with one
/// simdgroup per group of output rows.
///
/// # What it is for
///
/// The one-row kernel above gives one threadgroup to each output row, so the
/// activation is read once for every output row. The activation's traffic is
/// then the output's width times the input's width, and for a decode that is
/// eight times the weight's traffic for one token and eight times that again
/// for a batch of eight.
///
/// This kernel gives one threadgroup to a **group** of output rows. The
/// activation is read once for the group and folded against every row of it,
/// so the activation's traffic falls with the group's size. The weight's
/// traffic does not move: every output row's weight is still read once, and
/// the group only changes who reads it.
///
/// The group is the grid's dimension: the grid is one threadgroup per group of
/// rows, so a projection with few output rows has few threadgroups, and the
/// host keeps such a projection on the one-row kernel.
///
/// # The fold is the one-row kernel's fold
///
/// The lane mapping is the one-row kernel's: the thirty-two lanes are four
/// lane-groups of eight, a lane owns thirty-two columns of a block, and a
/// lane's thirty-two values are half of one scale-and-bias group. The
/// dequantisation is the one-row kernel's, in the same expression. The
/// reduction is the one-row kernel's: the thirty-two lanes hold a row's
/// thirty-two partials and one `simd_sum` holds the row's total.
///
/// So each row of the group is the one-row kernel's row, bit for bit, and the
/// grouped kernel is indistinguishable from the one-row kernel run once per
/// row. The comparison is pinned in `crates/metal/tests/test_affine4_row_tokens.rs`.
///
/// # What the lane holds
///
/// The activation is the traffic this kernel exists to cut, so the lane reads
/// its own thirty-two columns of a block once for a token and folds them
/// against every row of the group. The word loop is outside the token loop
/// and the row loop is inside it, so the activation is read once and used
/// for every row of the group.
///
/// The weight is the other half of the fold, and each row needs its own, so
/// the lane holds the group's dequantised values for the word it is folding.
/// The word is dequantised once per row and applied to every token, so the
/// weight's traffic and its dequantisation are the one-row kernel's.
///
/// The group's rows, the batch's tokens and the group's dequantised values
/// share the lane's register file, and that is what bounds the group's size:
/// four rows and eight tokens fit, and eight rows and eight tokens do not.
///
/// Nothing is staged in the threadgroup's memory. Every value the lane folds
/// is the lane's own, so a staging would move values the lane already holds
/// and would cost the threadgroup memory the lane's register file does not
/// have.
kernel void q4_matmul_row_group(device const float* x [[buffer(0)]],         // [tokens, in]
                                device const uint* packed [[buffer(1)]],     // [out, in / 8]
                                device const ushort* scales [[buffer(2)]],   // [out, in / 64]
                                device const ushort* biases [[buffer(3)]],    // [out, in / 64]
                                device float* out [[buffer(4)]],             // [tokens, out]
                                constant uint3& dims [[buffer(5)]],           // (tokens, out, in)
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]]) {
    uint tokens = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    // The group's first row. The grid is one threadgroup per group, so the
    // group's rows are the rows from here to the group's end.
    uint row_base = group * Q4_ROW_ROWS_PER_GROUP;
    if (row_base >= out_features || tokens < 1 || tokens > Q4_ROW_MAX_TOKENS) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;
    uint blocks_per_row = in_features / Q4_ROW_BLOCK_VALUES;

    device const float* src = x;

    // The lane's lane-group and its place inside it.
    uint lane_group = lane / Q4_ROW_GROUP_LANES;
    uint sub = lane % Q4_ROW_GROUP_LANES;

    // One accumulator per token and per row of the group. Every loop that
    // touches the array has a constant trip count and indexes it with that
    // constant, so the compiler unrolls the loop and the elements become
    // distinct registers.
    float total[Q4_ROW_MAX_TOKENS][Q4_ROW_ROWS_PER_GROUP];
    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        #pragma unroll
        for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
            total[t][r] = 0.0f;
        }
    }

    uint steps = (blocks_per_row + Q4_ROW_STEP_BLOCKS - 1) / Q4_ROW_STEP_BLOCKS;
    for (uint step = 0; step < steps; ++step) {
        // The lane-group strides the blocks by the step's width, so the four
        // lane-groups of one step cover four consecutive blocks.
        uint block = step * Q4_ROW_STEP_BLOCKS + lane_group;
        if (block >= blocks_per_row) {
            // The width is not a whole number of steps, so this lane-group has
            // no block in the last step. Its partial stays zero.
            continue;
        }

        // The lane's first value and its first packed word. Both are whole
        // numbers of sixteen bytes, so the loads are aligned.
        uint value_base = block * Q4_ROW_BLOCK_VALUES + sub * Q4_ROW_SUB_VALUES;
        uint word_base = block * Q4_ROW_BLOCK_WORDS + sub * Q4_ROW_SUB_WORDS;

        // The lane's values are one or more whole scale-and-bias groups'
        // worth of one group, exactly as in the one-row kernel.
        uint scale_group = block * (Q4_ROW_BLOCK_VALUES / 64) + (sub * Q4_ROW_SUB_VALUES) / 64;

        // The group's rows are read together, so the lane holds each row's
        // four words of this block and each row's scale and bias. The words
        // are the one-row kernel's load: sixteen bytes at a time.
        //
        // The row's bound is a predicate and not a `break`, so the loop stays
        // a straight-line unrolled loop and the accumulators stay in
        // registers. A `break` would make the accumulator's index dynamic,
        // and the compiler would put the array in local memory.
        uint words[Q4_ROW_ROWS_PER_GROUP][Q4_ROW_SUB_WORDS];
        float scale[Q4_ROW_ROWS_PER_GROUP];
        float bias[Q4_ROW_ROWS_PER_GROUP];
        #pragma unroll
        for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
            uint n = row_base + r;
            words[r][0] = 0u;
            words[r][1] = 0u;
            words[r][2] = 0u;
            words[r][3] = 0u;
            scale[r] = 0.0f;
            bias[r] = 0.0f;
            if (n < out_features) {
                device const uint* wrow = packed + n * words_per_row;
                device const ushort* srow = scales + n * groups_per_row;
                device const ushort* brow = biases + n * groups_per_row;
                uint4 block_words = *reinterpret_cast<const device uint4*>(wrow + word_base);
                words[r][0] = block_words.x;
                words[r][1] = block_words.y;
                words[r][2] = block_words.z;
                words[r][3] = block_words.w;
#if NN_ROW_SUB_WORDS == 8
                uint4 block_words_hi = *reinterpret_cast<const device uint4*>(wrow + word_base + 4);
                words[r][4] = block_words_hi.x;
                words[r][5] = block_words_hi.y;
                words[r][6] = block_words_hi.z;
                words[r][7] = block_words_hi.w;
#endif
                scale[r] = q4_row_bf16_to_f32(srow[scale_group]);
                bias[r] = q4_row_bf16_to_f32(brow[scale_group]);
            }
        }

        // The word loop is outside the token loop, so a word's value is read
        // once and applied to every token, and the row loop is inside the
        // token loop, so the activation is read once and folded against every
        // row.
        //
        // The dequantisation is its own pass, before the token loop, because
        // the dequantised word does not depend on the token: dequantising it
        // inside the token loop would dequantise it once per token, and the
        // dequantisation is as much arithmetic as the fold is.
        for (uint w = 0; w < Q4_ROW_SUB_WORDS; ++w) {
            Q4RowValues values[Q4_ROW_ROWS_PER_GROUP];
            #pragma unroll
            for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
                values[r] = q4_row_dequantise(words[r][w], scale[r], bias[r]);
            }

            #pragma unroll
            for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
                if (t < tokens) {
                    // The activation is read once for the group, and the rows
                    // fold against it in turn.
                    device const float* token_row = src + t * in_features;
                    float4 first = *reinterpret_cast<const device float4*>(token_row + value_base + w * 8);
                    float4 second = *reinterpret_cast<const device float4*>(token_row + value_base + w * 8 + 4);
                    #pragma unroll
                    for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
                        if (row_base + r >= out_features) {
                            continue;
                        }
                        total[t][r] = q4_row_apply_values(
                            float4(values[r].v0, values[r].v1, values[r].v2, values[r].v3),
                            float4(values[r].v4, values[r].v5, values[r].v6, values[r].v7),
                            first,
                            second,
                            total[t][r]
                        );
                    }
                }
            }
        }
    }

    // One reduction per row and per token, exactly as the one-row kernel's:
    // at the shipped shape one `simd_sum` holds the row's total; a wider
    // threadgroup adds its simdgroups' totals in simdgroup order.
#if NN_ROW_LANES == 32
    for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
        uint n = row_base + r;
        if (n >= out_features) {
            continue;
        }
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                total[t][r] = simd_sum(total[t][r]);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
                if (t < tokens) {
                    out[t * out_features + n] = total[t][r];
                }
            }
        }
    }
#else
    threadgroup float sg_total[Q4_ROW_ROWS_PER_GROUP][NN_ROW_LANES / 32][Q4_ROW_MAX_TOKENS];
    for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                total[t][r] = simd_sum(total[t][r]);
            }
        }
    }
    if (lane % 32 == 0) {
        for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
            #pragma unroll
            for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
                if (t < tokens) {
                    sg_total[r][lane / 32][t] = total[t][r];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (uint r = 0; r < Q4_ROW_ROWS_PER_GROUP; ++r) {
            uint n = row_base + r;
            if (n >= out_features) {
                continue;
            }
            #pragma unroll
            for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
                if (t < tokens) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint s = 0; s < NN_ROW_LANES / 32; ++s) {
                        sum += sg_total[r][s][t];
                    }
                    out[t * out_features + n] = sum;
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// The fused row matmuls (the NN_ROW_FUSED build only)
// ---------------------------------------------------------------------------
//
// # What these are for
//
// The decode's projections are one dispatch per matrix: q, k and v are three
// dispatches that read the same activation, and the MLP's gate and up are two
// more. Each dispatch streams its own weights, and the tail of one dispatch
// and the head of the next leave the memory pipeline under-filled. The fused
// kernels take two or three of the family's weights per dispatch: one grid
// covers the rows of all of them, and every row's fold is the one-row
// kernel's fold, bit for bit — the row reads only its own weight's words, so
// fusing the dispatches changes who launches the row and nothing about the
// arithmetic. The pin is `crates/metal/tests/test_affine4_row_fused.rs`.
//
// # The shape
//
// The fused kernels exist at the shipped shape only (thirty-two lanes, four
// words a lane); `hack/build-metallib.sh` refuses the fused build beside any
// other row shape, so the contract surface stays one fold. The weights ride
// as separate buffer binds — no concatenated copy is made, the resident's
// weight buffers are the ones the dispatch reads, and the model's open costs
// nothing beyond the two extra pipeline states.
//
// # The segment map
//
// The grid is one threadgroup per output row of the fused set, in the order
// the caller states its weights. Row `n` below `dims.y` folds weight A's row
// `n`; the rows above it fold B's (and C's), re-based by the boundaries in
// the dims. The bounds check is per segment, exactly as the one-row kernel's.

#ifdef NN_ROW_FUSED

/// Bind and fold one segment's row: the one-row kernel's body, pointed at
/// the segment's weight and output.
inline void q4_row_fold_segment(device const float* x,
                                device const uint* packed,
                                device const ushort* scales,
                                device const ushort* biases,
                                device float* out,
                                uint n,
                                uint tokens,
                                uint out_features,
                                uint in_features,
                                uint lane) {
    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;
    uint blocks_per_row = in_features / Q4_ROW_BLOCK_VALUES;

    device const float* src = x;
    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    uint lane_group = lane / Q4_ROW_GROUP_LANES;
    uint sub = lane % Q4_ROW_GROUP_LANES;

    float total[Q4_ROW_MAX_TOKENS];
    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        total[t] = 0.0f;
    }

    uint steps = (blocks_per_row + Q4_ROW_STEP_BLOCKS - 1) / Q4_ROW_STEP_BLOCKS;
    for (uint step = 0; step < steps; ++step) {
        uint block = step * Q4_ROW_STEP_BLOCKS + lane_group;
        if (block >= blocks_per_row) {
            continue;
        }

        uint value_base = block * Q4_ROW_BLOCK_VALUES + sub * Q4_ROW_SUB_VALUES;
        uint word_base = block * Q4_ROW_BLOCK_WORDS + sub * Q4_ROW_SUB_WORDS;

        uint group = block * (Q4_ROW_BLOCK_VALUES / 64) + sub / 2;
        float scale = q4_row_bf16_to_f32(srow[group]);
        float bias = q4_row_bf16_to_f32(brow[group]);

        uint4 words = *reinterpret_cast<const device uint4*>(wrow + word_base);

        Q4RowValues values = q4_row_dequantise(words.x, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a0 = *reinterpret_cast<const device float4*>(token_row + value_base);
                float4 a1 = *reinterpret_cast<const device float4*>(token_row + value_base + 4);
                total[t] = q4_row_apply_word(values, a0, a1, total[t]);
            }
        }

        values = q4_row_dequantise(words.y, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a2 = *reinterpret_cast<const device float4*>(token_row + value_base + 8);
                float4 a3 = *reinterpret_cast<const device float4*>(token_row + value_base + 12);
                total[t] = q4_row_apply_word(values, a2, a3, total[t]);
            }
        }

        values = q4_row_dequantise(words.z, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a4 = *reinterpret_cast<const device float4*>(token_row + value_base + 16);
                float4 a5 = *reinterpret_cast<const device float4*>(token_row + value_base + 20);
                total[t] = q4_row_apply_word(values, a4, a5, total[t]);
            }
        }

        values = q4_row_dequantise(words.w, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a6 = *reinterpret_cast<const device float4*>(token_row + value_base + 24);
                float4 a7 = *reinterpret_cast<const device float4*>(token_row + value_base + 28);
                total[t] = q4_row_apply_word(values, a6, a7, total[t]);
            }
        }
    }

    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        if (t < tokens) {
            total[t] = simd_sum(total[t]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                out[t * out_features + n] = total[t];
            }
        }
    }
}

/// out_a = x @ A^T and out_b = x @ B^T, one dispatch: the MLP's gate and up.
kernel void q4_matmul_row_fused2(device const float* x [[buffer(0)]],
                                 device const uint* packed_a [[buffer(1)]],
                                 device const ushort* scales_a [[buffer(2)]],
                                 device const ushort* biases_a [[buffer(3)]],
                                 device float* out_a [[buffer(4)]],
                                 device const uint* packed_b [[buffer(5)]],
                                 device const ushort* scales_b [[buffer(6)]],
                                 device const ushort* biases_b [[buffer(7)]],
                                 device float* out_b [[buffer(8)]],
                                 constant uint4& dims [[buffer(9)]],   // (tokens, out_a, out_b, in)
                                 uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_position_in_threadgroup]]) {
    uint tokens = dims.x;
    uint rows_a = dims.y;
    uint rows_b = dims.z;
    uint in_features = dims.w;
    uint total_rows = rows_a + rows_b;
    if (row >= total_rows || tokens < 1 || tokens > Q4_ROW_MAX_TOKENS) {
        return;
    }
    if (row < rows_a) {
        q4_row_fold_segment(x, packed_a, scales_a, biases_a, out_a, row, tokens,
                            rows_a, in_features, lane);
    } else {
        q4_row_fold_segment(x, packed_b, scales_b, biases_b, out_b, row - rows_a, tokens,
                            rows_b, in_features, lane);
    }
}

/// out_a = x @ A^T, out_b = x @ B^T and out_c = x @ C^T, one dispatch: the
/// attention's q, k and v.
kernel void q4_matmul_row_fused3(device const float* x [[buffer(0)]],
                                 device const uint* packed_a [[buffer(1)]],
                                 device const ushort* scales_a [[buffer(2)]],
                                 device const ushort* biases_a [[buffer(3)]],
                                 device float* out_a [[buffer(4)]],
                                 device const uint* packed_b [[buffer(5)]],
                                 device const ushort* scales_b [[buffer(6)]],
                                 device const ushort* biases_b [[buffer(7)]],
                                 device float* out_b [[buffer(8)]],
                                 device const uint* packed_c [[buffer(9)]],
                                 device const ushort* scales_c [[buffer(10)]],
                                 device const ushort* biases_c [[buffer(11)]],
                                 device float* out_c [[buffer(12)]],
                                 constant uint4& dims [[buffer(13)]],  // (tokens, out_a, out_b, out_c)
                                 constant uint& in_features [[buffer(14)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_position_in_threadgroup]]) {
    uint tokens = dims.x;
    uint rows_a = dims.y;
    uint rows_b = dims.z;
    uint rows_c = dims.w;
    uint total_rows = rows_a + rows_b + rows_c;
    if (row >= total_rows || tokens < 1 || tokens > Q4_ROW_MAX_TOKENS) {
        return;
    }
    if (row < rows_a) {
        q4_row_fold_segment(x, packed_a, scales_a, biases_a, out_a, row, tokens,
                            rows_a, in_features, lane);
    } else if (row < rows_a + rows_b) {
        q4_row_fold_segment(x, packed_b, scales_b, biases_b, out_b, row - rows_a, tokens,
                            rows_b, in_features, lane);
    } else {
        q4_row_fold_segment(x, packed_c, scales_c, biases_c, out_c, row - rows_a - rows_b, tokens,
                            rows_c, in_features, lane);
    }
}

#endif

// ---------------------------------------------------------------------------
// The split-K row matmul (the NN_ROW_SPLITK build only)
// ---------------------------------------------------------------------------
//
// # What this is for
//
// The decode's row dispatches stream one weight each, and one simdgroup per
// output row leaves the memory pipeline under-filled: one row's blocks are
// read by one threadgroup, so the machine runs as many concurrent weight
// streams as it has threadgroups and no more. The split-K pair cuts each
// row's K dimension into slices and gives every slice its own threadgroup:
// S times the concurrent weight streams for the same bytes, at the cost of a
// partials round-trip and a second, tiny dispatch per projection.
//
// The split-K policy follows a simple occupancy rule: one or two rows take
// the largest split, a wide output with a shallow K takes less, and every
// slice owns whole 256-value blocks — the block is the scale-group's own unit,
// so a slice never straddles a scale.
// The slice map is fixed per build: slice `s` owns the blocks from
// `s * base + min(s, rem)` through the next `base + (s < rem)` blocks, where
// `base = blocks / S` and `rem = blocks % S`. The reduce adds the slices in
// slice order, so each split factor's answer is deterministic per config.
//
// The partials live in `[slice][row][token]` with the token stride padded to
// the kernel's token bound, so the layout is independent of the token count
// a dispatch actually folds.

#ifdef NN_ROW_SPLITK_ON

/// out[tokens, out] = x[tokens, in] @ weight^T, one K slice per threadgroup.
///
/// The grid is `(out, slices)`: threadgroup `(n, s)` folds slice `s` of row
/// `n` and writes that slice's per-token partials. The reduce kernel adds the
/// slices in slice order.
kernel void q4_matmul_row_split(device const float* x [[buffer(0)]],
                                device const uint* packed [[buffer(1)]],
                                device const ushort* scales [[buffer(2)]],
                                device const ushort* biases [[buffer(3)]],
                                device float* partials [[buffer(4)]],  // [S, out, MAX_TOKENS]
                                constant uint4& dims [[buffer(5)]],    // (tokens, out, in, slices)
                                constant uint2& plan [[buffer(6)]],    // (base, rem)
                                uint3 grid [[threadgroup_position_in_grid]],
                                uint3 tid [[thread_position_in_threadgroup]]) {
    uint n = grid.x;
    uint slice = grid.y;
    uint lane = tid.x;
    uint tokens = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;
    if (n >= out_features || tokens < 1 || tokens > Q4_ROW_MAX_TOKENS) {
        return;
    }

    uint base = plan.x;
    uint rem = plan.y;
    uint start = slice * base + min(slice, rem);
    uint count = base + (slice < rem ? 1u : 0u);
    if (count == 0u) {
        return;
    }

    uint words_per_row = in_features / 8;
    uint groups_per_row = in_features / 64;

    device const float* src = x;
    device const uint* wrow = packed + n * words_per_row;
    device const ushort* srow = scales + n * groups_per_row;
    device const ushort* brow = biases + n * groups_per_row;

    uint lane_group = lane / Q4_ROW_GROUP_LANES;
    uint sub = lane % Q4_ROW_GROUP_LANES;

    float total[Q4_ROW_MAX_TOKENS];
    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        total[t] = 0.0f;
    }

    uint steps = (count + Q4_ROW_STEP_BLOCKS - 1) / Q4_ROW_STEP_BLOCKS;
    for (uint step = 0; step < steps; ++step) {
        uint block = start + step * Q4_ROW_STEP_BLOCKS + lane_group;
        if (block >= start + count) {
            continue;
        }

        uint value_base = block * Q4_ROW_BLOCK_VALUES + sub * Q4_ROW_SUB_VALUES;
        uint word_base = block * Q4_ROW_BLOCK_WORDS + sub * Q4_ROW_SUB_WORDS;

        uint group = block * (Q4_ROW_BLOCK_VALUES / 64) + sub / 2;
        float scale = q4_row_bf16_to_f32(srow[group]);
        float bias = q4_row_bf16_to_f32(brow[group]);

        uint4 words = *reinterpret_cast<const device uint4*>(wrow + word_base);

        Q4RowValues values = q4_row_dequantise(words.x, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a0 = *reinterpret_cast<const device float4*>(token_row + value_base);
                float4 a1 = *reinterpret_cast<const device float4*>(token_row + value_base + 4);
                total[t] = q4_row_apply_word(values, a0, a1, total[t]);
            }
        }

        values = q4_row_dequantise(words.y, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a2 = *reinterpret_cast<const device float4*>(token_row + value_base + 8);
                float4 a3 = *reinterpret_cast<const device float4*>(token_row + value_base + 12);
                total[t] = q4_row_apply_word(values, a2, a3, total[t]);
            }
        }

        values = q4_row_dequantise(words.z, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a4 = *reinterpret_cast<const device float4*>(token_row + value_base + 16);
                float4 a5 = *reinterpret_cast<const device float4*>(token_row + value_base + 20);
                total[t] = q4_row_apply_word(values, a4, a5, total[t]);
            }
        }

        values = q4_row_dequantise(words.w, scale, bias);
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float* token_row = src + t * in_features;
                float4 a6 = *reinterpret_cast<const device float4*>(token_row + value_base + 24);
                float4 a7 = *reinterpret_cast<const device float4*>(token_row + value_base + 28);
                total[t] = q4_row_apply_word(values, a6, a7, total[t]);
            }
        }
    }

    #pragma unroll
    for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
        if (t < tokens) {
            total[t] = simd_sum(total[t]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < Q4_ROW_MAX_TOKENS; ++t) {
            if (t < tokens) {
                partials[(slice * out_features + n) * Q4_ROW_MAX_TOKENS + t] = total[t];
            }
        }
    }
}

/// Adds the slices in slice order: one threadgroup per output row, one lane
/// per token. The order is the map's, so the answer is the same every run.
kernel void q4_matmul_row_split_reduce(device const float* partials [[buffer(0)]],  // [S, out, MAX_TOKENS]
                                       device float* out [[buffer(1)]],             // [tokens, out]
                                       constant uint4& dims [[buffer(2)]],          // (tokens, out, in, slices)
                                       uint row [[threadgroup_position_in_grid]],
                                       uint lane [[thread_position_in_threadgroup]]) {
    uint n = row;
    uint tokens = dims.x;
    uint out_features = dims.y;
    uint slices = dims.w;
    if (n >= out_features || tokens < 1 || tokens > Q4_ROW_MAX_TOKENS) {
        return;
    }
    if (lane >= tokens) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < slices; ++s) {
        sum += partials[(s * out_features + n) * Q4_ROW_MAX_TOKENS + lane];
    }
    out[lane * out_features + n] = sum;
}

#endif

// ---------------------------------------------------------------------------
//
// The phase-one GEMV kernel: the approved design's inner loop, behind the
// build flag. `NN_GEMV_P1=1` compiles this block into the library; unset,
// the block is empty and the library is byte for byte the committed one.
//
// # The geometry
//
// One threadgroup folds P1_ROWS_PER_TG output rows against one read of the
// activation. The threadgroup's simdgroups split two ways, and the split is
// the geometry the knobs choose:
//
// * `NN_GEMV_P1_KS` simdgroups fold K slices (the intra-threadgroup K
//   split): each slice owns whole scale groups, the slice's lanes cover its
//   groups by slot, and the slice's partial per row is one `simd_sum` into
//   the threadgroup's scratch. One simdgroup of the row group then adds the
//   slices in slice order - fixed order, deterministic, no global partials,
//   no second dispatch. With `NN_GEMV_P1_KS=1` every simdgroup walks the
//   whole K and the scratch is unused.
// * the remaining simdgroups of the threadgroup split the rows: each
//   simdgroup owns `NN_GEMV_P1_ROWS` rows wholly (eight per lane at the
//   primary row count, four at the variant), so a row's reduction is one
//   simd_sum of its own simdgroup's partials and never leaves the
//   simdgroup.
//
// The lane covers `P1_VALUES` consecutive values of one scale group (a
// half group at the uint4 width, a quarter group at the uint2 width), and
// the simdgroup's slots walk the slice's groups `P1_SLOTS` at a time. The
// weight staging is double-buffered: the next step's row slices load while
// the current step folds (the measurement that priced the fold's tax on the
// Ultra). The dequantisation is the row family's expression - value for
// value - folded one fma at a time in the input's order.
//
// The kernel serves up to `NN_GEMV_P1_TOKENS` tokens against one read of
// the weight, one accumulator per token and per row.
//
// # The numerical contract
//
// The fold order inside a row is this kernel's own (lane slices, simd_sum
// reduction), so it agrees with the committed fold at the row family's
// fold tolerance, not bit for bit. The pins are
// `crates/metal/tests/test_affine4_gemv_p1.rs`.
#ifndef NN_GEMV_P1
#define NN_GEMV_P1 0
#endif
#if NN_GEMV_P1 == 1

#ifndef NN_GEMV_P1_TG
#define NN_GEMV_P1_TG 128
#endif
#ifndef NN_GEMV_P1_ROWS
#define NN_GEMV_P1_ROWS 8
#endif
#ifndef NN_GEMV_P1_U4
#define NN_GEMV_P1_U4 1
#endif
#ifndef NN_GEMV_P1_KS
#define NN_GEMV_P1_KS 1
#endif
#ifndef NN_GEMV_P1_TOKENS
#define NN_GEMV_P1_TOKENS 2
#endif

#if NN_GEMV_P1_TG != 64 && NN_GEMV_P1_TG != 128 && NN_GEMV_P1_TG != 256
#error "this phase-one GEMV threadgroup size is outside the committed sweep: 64, 128, 256"
#endif
#if NN_GEMV_P1_ROWS != 8 && NN_GEMV_P1_ROWS != 4
#error "this phase-one GEMV row count is outside the committed matrix: 8 (primary), 4"
#endif
#if NN_GEMV_P1_U4 != 0 && NN_GEMV_P1_U4 != 1
#error "this phase-one GEMV load width is outside the committed matrix: 1 (uint4), 0 (uint2)"
#endif
#if NN_GEMV_P1_KS != 1 && NN_GEMV_P1_KS != 2 && NN_GEMV_P1_KS != 4 && NN_GEMV_P1_KS != 8
#error "this phase-one GEMV K split is outside the committed matrix: 1, 2, 4, 8"
#endif
#if NN_GEMV_P1_TOKENS != 1 && NN_GEMV_P1_TOKENS != 2 && NN_GEMV_P1_TOKENS != 3
#error "this phase-one GEMV token bound is outside the committed matrix: 1, 2, 3"
#endif
#if NN_GEMV_P1_KS > (NN_GEMV_P1_TG / 32)
#error "the phase-one GEMV K split needs at least one simdgroup per slice"
#endif

// The lane's values per step: a half scale group at the uint4 width, a
// quarter group at the uint2 width. Both lie inside one scale group, so the
// lane reads one scale and one bias for its whole slice.
#if NN_GEMV_P1_U4 == 1
#define P1_VALUES 32
#define P1_WORDS 4
#else
#define P1_VALUES 16
#define P1_WORDS 2
#endif
#define P1_GROUP_LANES (64 / P1_VALUES)
#define P1_SLOTS (32 / P1_GROUP_LANES)
#define P1_SGS (NN_GEMV_P1_TG / 32)
#define P1_ROW_GROUPS (P1_SGS / NN_GEMV_P1_KS)
#define P1_ROWS_PER_TG (P1_ROW_GROUPS * NN_GEMV_P1_ROWS)

// Four nibbles of one word against the group's scale and bias.
inline float4 p1_decode4(uint word, uint shift, float scale, float bias) {
    return float4(float((word >> shift) & 0xFu), float((word >> (shift + 4u)) & 0xFu),
                  float((word >> (shift + 8u)) & 0xFu), float((word >> (shift + 12u)) & 0xFu)) *
               scale + bias;
}

// One word's eight dequantised values folded into one accumulator against
// two activation float4s, one fma at a time in the input's order.
inline float p1_fold_word(float4 a0, float4 a1, uint word, float scale, float bias, float acc) {
    float4 lo = p1_decode4(word, 0u, scale, bias);
    float4 hi = p1_decode4(word, 16u, scale, bias);
    acc = fma(a0.x, lo.x, acc);
    acc = fma(a0.y, lo.y, acc);
    acc = fma(a0.z, lo.z, acc);
    acc = fma(a0.w, lo.w, acc);
    acc = fma(a1.x, hi.x, acc);
    acc = fma(a1.y, hi.y, acc);
    acc = fma(a1.z, hi.z, acc);
    acc = fma(a1.w, hi.w, acc);
    return acc;
}

kernel void q4_gemv_p1(device const float* x [[buffer(0)]],        // [tokens, in]
                       device const uint* packed [[buffer(1)]],    // [out, in / 8]
                       device const ushort* scales [[buffer(2)]],  // [out, in / 64]
                       device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                       device float* out [[buffer(4)]],            // [tokens, out]
                       constant uint3& dims [[buffer(5)]],         // (tokens, out, in)
                       uint tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_position_in_threadgroup]]) {
    const uint out_features = dims.y;
    const uint groups_per_row = dims.z / 64u;
    // The dispatched token count, capped at the build's bound: a tokens=1
    // dispatch folds and reads one activation row, whatever the build's
    // token bound is.
    const uint live_tokens = min(dims.x, uint(NN_GEMV_P1_TOKENS));

    const uint sg = lane / 32u;
    const uint lane32 = lane % 32u;
    // The K split: the simdgroup's slice, whole scale groups of the row.
    const uint k_slice = sg % NN_GEMV_P1_KS;
    // The rows: the simdgroup's row group, `NN_GEMV_P1_ROWS` rows wholly.
    const uint row_group = sg / NN_GEMV_P1_KS;
    const uint slot = lane32 / P1_GROUP_LANES;
    const uint quarter = lane32 % P1_GROUP_LANES;

    const uint row_base = tg * P1_ROWS_PER_TG + row_group * NN_GEMV_P1_ROWS;
    // This slice's groups: whole groups per slice, the first slices taking
    // the remainder when the width does not divide evenly.
    const uint slice_groups = groups_per_row / NN_GEMV_P1_KS;
    const uint slice_extra = groups_per_row % NN_GEMV_P1_KS;
    const uint slice_start = k_slice * slice_groups + min(k_slice, slice_extra);
    const uint slice_count = slice_groups + (k_slice < slice_extra ? 1u : 0u);
    const uint steps = (slice_count + P1_SLOTS - 1u) / P1_SLOTS;

    // One accumulator per token and per row of the lane's own. The loops
    // over both run constant trip counts with constant indices, so the
    // arrays stay in registers.
    float acc[NN_GEMV_P1_TOKENS][NN_GEMV_P1_ROWS];
    for (uint t = 0; t < NN_GEMV_P1_TOKENS; ++t) {
        for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
            acc[t][r] = 0.0f;
        }
    }

    // The row bounds, computed once: a row outside the output reads and
    // writes nothing, and its accumulator stays zero.
    bool row_live[NN_GEMV_P1_ROWS];
    uint row_of[NN_GEMV_P1_ROWS];
    for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
        row_of[r] = row_base + r;
        row_live[r] = row_of[r] < out_features;
    }

    const uint words_per_row = dims.z / 8u;

    // Step zero's row slices, staged before the walk.
    uint4 cur4[NN_GEMV_P1_ROWS];
    uint2 cur2[NN_GEMV_P1_ROWS];
    {
        const uint g = slice_start + slot;
        const uint wo = g * 8u + quarter * P1_WORDS;
        const bool live = g < slice_start + slice_count;
        for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
            cur4[r] = uint4(0u);
            cur2[r] = uint2(0u, 0u);
            if (live && row_live[r]) {
                device const uint* wrow = packed + row_of[r] * words_per_row + wo;
#if NN_GEMV_P1_U4 == 1
                cur4[r] = *reinterpret_cast<const device uint4*>(wrow);
#else
                cur2[r] = *reinterpret_cast<const device uint2*>(wrow);
#endif
            }
        }
    }

    for (uint s = 0; s < steps; ++s) {
        // The next step's slices load before this step folds: the weight
        // staging stays one step in flight (the measurement that recovered
        // the fold's tax on the Ultra).
#if NN_GEMV_P1_U4 == 1
        uint4 next4[NN_GEMV_P1_ROWS];
#else
        uint2 next2[NN_GEMV_P1_ROWS];
#endif
        const uint g_next = slice_start + (s + 1u) * P1_SLOTS + slot;
        const uint wo_next = g_next * 8u + quarter * P1_WORDS;
        const bool next_live = (s + 1u < steps) && (g_next < slice_start + slice_count);
        for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
#if NN_GEMV_P1_U4 == 1
            next4[r] = uint4(0u);
#else
            next2[r] = uint2(0u, 0u);
#endif
            if (next_live && row_live[r]) {
                device const uint* wrow = packed + row_of[r] * words_per_row + wo_next;
#if NN_GEMV_P1_U4 == 1
                next4[r] = *reinterpret_cast<const device uint4*>(wrow);
#else
                next2[r] = *reinterpret_cast<const device uint2*>(wrow);
#endif
            }
        }

        const uint g = slice_start + s * P1_SLOTS + slot;
        const bool live = g < slice_start + slice_count;
        if (live) {
            // The activation of each token, the lane's own slice of the
            // step's groups, read once and folded against every row.
            constexpr uint P1_ACT_VEC = P1_VALUES / 4;
            float4 act[NN_GEMV_P1_TOKENS][P1_ACT_VEC];
            for (uint t = 0; t < NN_GEMV_P1_TOKENS; ++t) {
                for (uint v = 0; v < P1_ACT_VEC; ++v) {
                    act[t][v] = float4(0.0f);
                }
            }
            for (uint t = 0; t < live_tokens; ++t) {
                const device float4* at =
                    reinterpret_cast<const device float4*>(x + t * dims.z + g * 64u + quarter * P1_VALUES);
                for (uint v = 0; v < P1_ACT_VEC; ++v) {
                    act[t][v] = at[v];
                }
            }

            float sc[NN_GEMV_P1_ROWS];
            float bi[NN_GEMV_P1_ROWS];
            for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
                sc[r] = as_type<float>(uint(scales[row_of[r] * groups_per_row + g]) << 16);
                bi[r] = as_type<float>(uint(biases[row_of[r] * groups_per_row + g]) << 16);
            }

            for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
                if (!row_live[r]) {
                    continue;
                }
#if NN_GEMV_P1_U4 == 1
                uint4 w = cur4[r];
                for (uint t = 0; t < NN_GEMV_P1_TOKENS; ++t) {
                    float a = acc[t][r];
                    a = p1_fold_word(act[t][0], act[t][1], w.x, sc[r], bi[r], a);
                    a = p1_fold_word(act[t][2], act[t][3], w.y, sc[r], bi[r], a);
                    a = p1_fold_word(act[t][4], act[t][5], w.z, sc[r], bi[r], a);
                    a = p1_fold_word(act[t][6], act[t][7], w.w, sc[r], bi[r], a);
                    acc[t][r] = a;
                }
#else
                uint2 w = cur2[r];
                for (uint t = 0; t < NN_GEMV_P1_TOKENS; ++t) {
                    float a = acc[t][r];
                    a = p1_fold_word(act[t][0], act[t][1], w.x, sc[r], bi[r], a);
                    a = p1_fold_word(act[t][2], act[t][3], w.y, sc[r], bi[r], a);
                    acc[t][r] = a;
                }
#endif
            }
        }

#if NN_GEMV_P1_U4 == 1
        for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
            cur4[r] = next4[r];
        }
#else
        for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
            cur2[r] = next2[r];
        }
#endif
    }

    // The reduction. Each row's partial lives in its own simdgroup, so one
    // `simd_sum` holds the row's slice total. A K split above one adds the
    // slices through the threadgroup's scratch in slice order - fixed
    // order, deterministic, nothing leaves the threadgroup.
    for (uint t = 0; t < NN_GEMV_P1_TOKENS; ++t) {
        for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
            acc[t][r] = simd_sum(acc[t][r]);
        }
    }
#if NN_GEMV_P1_KS > 1
    threadgroup float p1_sr[NN_GEMV_P1_TOKENS][NN_GEMV_P1_KS][P1_ROWS_PER_TG];
    if (lane32 == 0u) {
        for (uint t = 0; t < live_tokens; ++t) {
            for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
                const uint local = row_group * NN_GEMV_P1_ROWS + r;
                if (row_live[r]) {
                    p1_sr[t][k_slice][local] = acc[t][r];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_slice == 0u) {
        for (uint t = 0; t < live_tokens; ++t) {
            for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
                const uint n = row_of[r];
                if (!row_live[r] || lane32 != 0u || n >= out_features) {
                    continue;
                }
                const uint local = row_group * NN_GEMV_P1_ROWS + r;
                float total = 0.0f;
                for (uint slice = 0; slice < NN_GEMV_P1_KS; ++slice) {
                    total += p1_sr[t][slice][local];
                }
                out[t * out_features + n] = total;
            }
        }
    }
#else
    if (lane32 == 0u) {
        for (uint t = 0; t < live_tokens; ++t) {
            for (uint r = 0; r < NN_GEMV_P1_ROWS; ++r) {
                const uint n = row_of[r];
                if (row_live[r] && n < out_features) {
                    out[t * out_features + n] = acc[t][r];
                }
            }
        }
    }
#endif
}

#endif

// ---------------------------------------------------------------------------
// Apple8 paired two-simdgroup single-token Q4 decode kernels
// ---------------------------------------------------------------------------
//
// Each threadgroup runs two independent 32-lane simdgroups (64 threads) with
// zero threadgroup scratch and zero barriers, specialized to one token and a
// compile-time input width `K`. All 32 weights read by a lane lie inside one
// 64-element scale-and-bias group, so `scale` and `bias` factor out of the
// 32-element inner dot product (`sum_x` shared across the 4 rows) and nibbles
// unpack via IEEE-754 half2 exponent injection without scalar int-to-float.

inline float q4_decode_pair_dot8(uint bits, float4 lo, float4 hi, float acc) {
    const half2 q04 = as_type<half2>((bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi_bits = bits >> 8u;
    const half2 q26 = as_type<half2>((hi_bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi_bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    acc = fma(lo.x, float(q04.x), acc);
    acc = fma(lo.y, float(q15.x), acc);
    acc = fma(lo.z, float(q26.x), acc);
    acc = fma(lo.w, float(q37.x), acc);
    acc = fma(hi.x, float(q04.y), acc);
    acc = fma(hi.y, float(q15.y), acc);
    acc = fma(hi.z, float(q26.y), acc);
    acc = fma(hi.w, float(q37.y), acc);
    return acc;
}

template <uint K, bool AddResidual = false>
inline void q4_decode_pair_impl(device const float* x,
                                device const uint* packed,
                                device const ushort* scales,
                                device const ushort* biases,
                                device float* out,
                                uint3 dims,
                                uint group,
                                uint simd,
                                uint lane) {
    static_assert(K % 1024u == 0u, "q4_decode_pair requires whole 1024-column steps");
    constexpr uint PACKED_STRIDE = K / 8u;
    constexpr uint GROUP_STRIDE = K / 64u;
    constexpr uint STEPS = K / 1024u;

    const uint out_features = dims.y;
    const uint first_row = (group * 2u + simd) * 4u;
    if (first_row >= out_features || dims.x != 1u || dims.z != K) {
        return;
    }

    if (first_row + 3u < out_features) {
        device const uint* p_ptr = packed + first_row * PACKED_STRIDE + 4u * lane;
        device const ushort* s_ptr = scales + first_row * GROUP_STRIDE + (lane >> 1u);
        device const ushort* b_ptr = biases + first_row * GROUP_STRIDE + (lane >> 1u);
        device const float* x_ptr = x + 32u * lane;
        float4 total = 0.0f;

        for (uint step = 0u; step < STEPS; ++step) {
            uint4 words[4];
            float scale[4];
            float bias[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                words[r] = *reinterpret_cast<const device uint4*>(p_ptr + r * PACKED_STRIDE);
                scale[r] = q4_row_bf16_to_f32(s_ptr[r * GROUP_STRIDE]);
                bias[r] = q4_row_bf16_to_f32(b_ptr[r * GROUP_STRIDE]);
            }
            float4 dot = 0.0f;
            float4 sum_x4 = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const float4 a0 = *reinterpret_cast<const device float4*>(x_ptr + 8u * w);
                const float4 a1 = *reinterpret_cast<const device float4*>(x_ptr + 8u * w + 4u);
                sum_x4 += a0 + a1;
                dot.x = q4_decode_pair_dot8(words[0][w], a0, a1, dot.x);
                dot.y = q4_decode_pair_dot8(words[1][w], a0, a1, dot.y);
                dot.z = q4_decode_pair_dot8(words[2][w], a0, a1, dot.z);
                dot.w = q4_decode_pair_dot8(words[3][w], a0, a1, dot.w);
            }
            const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
            total.x = fma(dot.x, scale[0], fma(sum_x, bias[0], total.x));
            total.y = fma(dot.y, scale[1], fma(sum_x, bias[1], total.y));
            total.z = fma(dot.z, scale[2], fma(sum_x, bias[2], total.z));
            total.w = fma(dot.w, scale[3], fma(sum_x, bias[3], total.w));
            p_ptr += 128u;
            s_ptr += 16u;
            b_ptr += 16u;
            x_ptr += 1024u;
        }

        const float4 sum = simd_sum(total);
        if (lane < 4u) {
            if constexpr (AddResidual) {
                out[first_row + lane] = out[first_row + lane] + sum[lane];
            } else {
                out[first_row + lane] = sum[lane];
            }
        }
        return;
    }

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* x_ptr = x + 32u * lane;
    for (uint step = 0u; step < STEPS; ++step) {
        const uint word_base = step * 128u + 4u * lane;
        const uint group_index = step * 16u + (lane >> 1u);
        uint4 words[4];
        float scale[4];
        float bias[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint n = first_row + r;
            words[r] = uint4(0u);
            scale[r] = 0.0f;
            bias[r] = 0.0f;
            if (n < out_features) {
                words[r] = *reinterpret_cast<const device uint4*>(
                    packed + n * PACKED_STRIDE + word_base
                );
                scale[r] = q4_row_bf16_to_f32(scales[n * GROUP_STRIDE + group_index]);
                bias[r] = q4_row_bf16_to_f32(biases[n * GROUP_STRIDE + group_index]);
            }
        }
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float4 sum_x4 = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const float4 a0 = *reinterpret_cast<const device float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<const device float4*>(x_ptr + 8u * w + 4u);
            sum_x4 += a0 + a1;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (first_row + r < out_features) {
                    dot[r] = q4_decode_pair_dot8(words[r][w], a0, a1, dot[r]);
                }
            }
        }
        const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (first_row + r < out_features) {
                total[r] = fma(dot[r], scale[r], fma(sum_x, bias[r], total[r]));
            }
        }
        x_ptr += 1024u;
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint n = first_row + r;
        if (n < out_features) {
            const float sum = simd_sum(total[r]);
            if (lane == 0u) {
                if constexpr (AddResidual) {
                    out[n] = out[n] + sum;
                } else {
                    out[n] = sum;
                }
            }
        }
    }
}

template <uint K>
inline void q4_decode_row_pair_impl(device const float* x,
                                    device const uint* packed,
                                    device const ushort* scales,
                                    device const ushort* biases,
                                    device float* out,
                                    constant uint3& dims,
                                    uint group,
                                    uint simd,
                                    uint lane) {
    static_assert(K % 1024u == 0u, "q4_decode_row_pair requires whole 1024-column steps");
    constexpr uint PACKED_STRIDE = K / 8u;
    constexpr uint GROUP_STRIDE = K / 64u;
    constexpr uint STEPS = K / 1024u;

    const uint row = group * 2u + simd;
    if (row >= dims.y || dims.x != 1u || dims.z != K) {
        return;
    }

    device const uint* w_ptr = packed + row * PACKED_STRIDE + 4u * lane;
    device const ushort* s_ptr = scales + row * GROUP_STRIDE + (lane >> 1u);
    device const ushort* b_ptr = biases + row * GROUP_STRIDE + (lane >> 1u);
    device const float* x_ptr = x + 32u * lane;
    float total = 0.0f;

    for (uint step = 0u; step < STEPS; ++step) {
        const uint4 words = *reinterpret_cast<const device uint4*>(w_ptr);
        const float scale = q4_row_bf16_to_f32(*s_ptr);
        const float bias = q4_row_bf16_to_f32(*b_ptr);
        float4 dot4 = 0.0f;
        float4 sum_x4 = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const float4 a0 = *reinterpret_cast<const device float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<const device float4*>(x_ptr + 8u * w + 4u);
            sum_x4 += a0 + a1;
            const uint bits = words[w];
            const half2 q04 = as_type<half2>((bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
            const half2 q15 = as_type<half2>((bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
            const uint hi_bits = bits >> 8u;
            const half2 q26 = as_type<half2>((hi_bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
            const half2 q37 = as_type<half2>((hi_bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
            dot4 = fma(a0, float4(q04.x, q15.x, q26.x, q37.x), dot4);
            dot4 = fma(a1, float4(q04.y, q15.y, q26.y, q37.y), dot4);
        }
        const float dot = (dot4.x + dot4.y) + (dot4.z + dot4.w);
        const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
        total = fma(dot, scale, fma(sum_x, bias, total));
        w_ptr += 128u;
        s_ptr += 16u;
        b_ptr += 16u;
        x_ptr += 1024u;
    }

    const float sum = simd_sum(total);
    if (lane == 0u) {
        out[row] = sum;
    }
}

#define Q4_DECODE_PAIR(K) \
kernel void q4_decode_pair_##K( \
    device const float* x [[buffer(0)]], \
    device const uint* packed [[buffer(1)]], \
    device const ushort* scales [[buffer(2)]], \
    device const ushort* biases [[buffer(3)]], \
    device float* out [[buffer(4)]], \
    constant uint3& dims [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q4_decode_pair_impl<K>(x, packed, scales, biases, out, dims, group, simd, lane); \
}

#define Q4_DECODE_ROW_PAIR(K) \
kernel void q4_decode_row_pair_##K( \
    device const float* x [[buffer(0)]], \
    device const uint* packed [[buffer(1)]], \
    device const ushort* scales [[buffer(2)]], \
    device const ushort* biases [[buffer(3)]], \
    device float* out [[buffer(4)]], \
    constant uint3& dims [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q4_decode_row_pair_impl<K>(x, packed, scales, biases, out, dims, group, simd, lane); \
}

Q4_DECODE_PAIR(5120)
Q4_DECODE_PAIR(6144)
Q4_DECODE_PAIR(17408)

Q4_DECODE_ROW_PAIR(5120)
Q4_DECODE_ROW_PAIR(6144)
Q4_DECODE_ROW_PAIR(17408)

/// Fused single-token `K=6144` Q4 decode projection + FP32 residual add
/// (`residual += x @ W^T`), bit-exact to `q4_decode_pair_6144` + `add`.
kernel void q4_decode_pair_6144_add(
    device const float* x [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* residual [[buffer(4)]],
    constant uint3& dims [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    q4_decode_pair_impl<6144u, true>(x, packed, scales, biases, residual, dims, group, simd, lane);
}

/// Fused single-token 3-output `K=5120` Q4 decode (`q_proj` + `k_proj` + `v_proj`),
/// bit-exact to three `q4_decode_pair_5120` dispatches while eliminating 2 GPU barriers.
kernel void q4_decode_pair_fused3_5120(
    device const float* x [[buffer(0)]],
    device const uint* p0 [[buffer(1)]],
    device const ushort* s0 [[buffer(2)]],
    device const ushort* b0 [[buffer(3)]],
    device float* o0 [[buffer(4)]],
    device const uint* p1 [[buffer(5)]],
    device const ushort* s1 [[buffer(6)]],
    device const ushort* b1 [[buffer(7)]],
    device float* o1 [[buffer(8)]],
    device const uint* p2 [[buffer(9)]],
    device const ushort* s2 [[buffer(10)]],
    device const ushort* b2 [[buffer(11)]],
    device float* o2 [[buffer(12)]],
    constant uint4& outs [[buffer(13)]], // (O0, O1, O2, 5120)
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint g0 = (outs.x + 7u) >> 3u;
    const uint g1 = (outs.y + 7u) >> 3u;
    device const uint* p = p0;
    device const ushort* s = s0;
    device const ushort* b = b0;
    device float* o = o0;
    uint out_n = outs.x;
    uint local_g = group;
    if (group >= g0 + g1) {
        p = p2; s = s2; b = b2; o = o2; out_n = outs.z; local_g = group - (g0 + g1);
    } else if (group >= g0) {
        p = p1; s = s1; b = b1; o = o1; out_n = outs.y; local_g = group - g0;
    }
    const uint3 d = uint3(1u, out_n, 5120u);
    q4_decode_pair_impl<5120u, false>(x, p, s, b, o, d, local_g, simd, lane);
}

/// Fused single-token 4-output `K=5120` GDN Q4 decode (`in_proj_qkv` + `in_proj_z`
/// + `in_proj_a` + `in_proj_b`), eliminating 3 GPU barriers per GDN layer and hiding
/// narrow `in_proj_a`/`in_proj_b` tail waves inside the wide QKV+Z dispatch.
kernel void q4_decode_pair_gdn4_5120(
    device const float* x [[buffer(0)]],
    device const uint* p0 [[buffer(1)]],
    device const ushort* s0 [[buffer(2)]],
    device const ushort* b0 [[buffer(3)]],
    device float* o0 [[buffer(4)]],
    device const uint* p1 [[buffer(5)]],
    device const ushort* s1 [[buffer(6)]],
    device const ushort* b1 [[buffer(7)]],
    device float* o1 [[buffer(8)]],
    device const uint* p2 [[buffer(9)]],
    device const ushort* s2 [[buffer(10)]],
    device const ushort* b2 [[buffer(11)]],
    device float* o2 [[buffer(12)]],
    device const uint* p3 [[buffer(13)]],
    device const ushort* s3 [[buffer(14)]],
    device const ushort* b3 [[buffer(15)]],
    device float* o3 [[buffer(16)]],
    constant uint4& outs [[buffer(17)]], // (O0, O1, O2, O3)
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint g0 = (outs.x + 7u) >> 3u;
    const uint g1 = (outs.y + 7u) >> 3u;
    const uint g2 = (outs.z + 7u) >> 3u;
    device const uint* p = p0;
    device const ushort* s = s0;
    device const ushort* b = b0;
    device float* o = o0;
    uint out_n = outs.x;
    uint local_g = group;
    if (group >= g0 + g1 + g2) {
        p = p3; s = s3; b = b3; o = o3; out_n = outs.w; local_g = group - (g0 + g1 + g2);
    } else if (group >= g0 + g1) {
        p = p2; s = s2; b = b2; o = o2; out_n = outs.z; local_g = group - (g0 + g1);
    } else if (group >= g0) {
        p = p1; s = s1; b = b1; o = o1; out_n = outs.y; local_g = group - g0;
    }
    const uint3 d = uint3(1u, out_n, 5120u);
    q4_decode_pair_impl<5120u, false>(x, p, s, b, o, d, local_g, simd, lane);
}

// ---------------------------------------------------------------------------
// Apple8 register-tiled multi-row Q4 decode kernels (`M = 2..=3`)
// ---------------------------------------------------------------------------
//
// Mirrors `q4_decode_pair_impl`'s Apple8 bandwidth-saturating schedule:
// two 32-lane simdgroups (64 threads/TG), zero threadgroup staging, zero
// `threadgroup_barrier`, zero MMA zero-row padding. Wide variants fold
// `R_SG = 4` output rows per simdgroup (8 rows/TG, 4 independent weight rows
// in flight per lane, cutting activation L1/L2 traffic 4x); narrow variants
// (`O <= 256`) fold `R_SG = 1` row per simdgroup (2 rows/TG).
//
// Inside each 4-word unroll step, activations are loaded one token row `t` at
// a time into a single `a0`/`a1` pair so register pressure stays tight on
// Apple8 (matching `q4_decode_pair` + `4*(M-1)` accumulator floats).

template <uint M, uint R_SG, uint K_CONST>
inline void q4_decode_r_impl(device const float* x,
                             device const uint* packed,
                             device const ushort* scales,
                             device const ushort* biases,
                             device float* out,
                             constant uint3& dims,
                             uint group,
                             uint simd,
                             uint lane) {
    static_assert(M == 2u || M == 3u, "q4_decode_r supports M = 2 or M = 3");
    static_assert(R_SG == 1u || R_SG == 4u, "q4_decode_r supports 1 or 4 rows per simdgroup");
    static_assert(K_CONST == 0u || (K_CONST % 1024u) == 0u,
                  "specialized q4_decode_r requires K multiple of 1024");

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint K = (K_CONST != 0u) ? K_CONST : dims.z;
    const uint first_row = (group * 2u + simd) * R_SG;
    if (first_row >= out_features || rows != M || K == 0u || (K & 63u) != 0u) {
        return;
    }
    if (K_CONST != 0u && dims.z != K_CONST) {
        return;
    }

    const uint words_per_row = K >> 3u;
    const uint groups_per_row = K >> 6u;
    const ulong out_ul = ulong(out_features);
    const ulong K_ul = ulong(K);
    device const float* x0 = x;
    device const float* x1 = x + K_ul;
    device const float* x2 = (M == 3u) ? (x + 2ul * K_ul) : x;

    float total[M][R_SG];
    #pragma unroll
    for (uint t = 0u; t < M; ++t) {
        #pragma unroll
        for (uint r = 0u; r < R_SG; ++r) {
            total[t][r] = 0.0f;
        }
    }

    if (R_SG == 1u || first_row + (R_SG - 1u) < out_features) {
        for (uint col = lane * 32u; col < K; col += 1024u) {
            const uint word_col = col >> 3u;
            const uint group_col = col >> 6u;
            uint4 words[R_SG];
            float scale[R_SG];
            float bias[R_SG];
            #pragma unroll
            for (uint r = 0u; r < R_SG; ++r) {
                const uint n = first_row + r;
                words[r] = *reinterpret_cast<const device uint4*>(
                    packed + ulong(n) * ulong(words_per_row) + ulong(word_col)
                );
                scale[r] = q4_row_bf16_to_f32(scales[n * groups_per_row + group_col]);
                bias[r] = q4_row_bf16_to_f32(biases[n * groups_per_row + group_col]);
            }

            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const uint x_off = col + 8u * w;
                const float4 a0_0 = *reinterpret_cast<const device float4*>(x0 + x_off);
                const float4 a1_0 = *reinterpret_cast<const device float4*>(x0 + x_off + 4u);
                const float4 a0_1 = *reinterpret_cast<const device float4*>(x1 + x_off);
                const float4 a1_1 = *reinterpret_cast<const device float4*>(x1 + x_off + 4u);
                float4 a0_2 = float4(0.0f);
                float4 a1_2 = float4(0.0f);
                if (M == 3u) {
                    a0_2 = *reinterpret_cast<const device float4*>(x2 + x_off);
                    a1_2 = *reinterpret_cast<const device float4*>(x2 + x_off + 4u);
                }
                #pragma unroll
                for (uint r = 0u; r < R_SG; ++r) {
                    const Q4RowValues v = q4_row_dequantise(words[r][w], scale[r], bias[r]);
                    const float4 lo = float4(v.v0, v.v1, v.v2, v.v3);
                    const float4 hi = float4(v.v4, v.v5, v.v6, v.v7);
                    total[0][r] = q4_row_apply_values(lo, hi, a0_0, a1_0, total[0][r]);
                    total[1][r] = q4_row_apply_values(lo, hi, a0_1, a1_1, total[1][r]);
                    if (M == 3u) {
                        total[2][r] = q4_row_apply_values(lo, hi, a0_2, a1_2, total[2][r]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < M; ++t) {
            #pragma unroll
            for (uint r = 0u; r < R_SG; ++r) {
                const float sum = simd_sum(total[t][r]);
                if (lane == 0u) {
                    out[ulong(t) * out_ul + ulong(first_row + r)] = sum;
                }
            }
        }
        return;
    }

    // Tail partial group when `R_SG == 4` and `out_features` is not a multiple of 4.
    for (uint col = lane * 32u; col < K; col += 1024u) {
        const uint word_col = col >> 3u;
        const uint group_col = col >> 6u;
        uint4 words[R_SG];
        float scale[R_SG];
        float bias[R_SG];
        #pragma unroll
        for (uint r = 0u; r < R_SG; ++r) {
            const uint n = first_row + r;
            words[r] = uint4(0u);
            scale[r] = 0.0f;
            bias[r] = 0.0f;
            if (n < out_features) {
                const ulong nl = ulong(n);
                words[r] = *reinterpret_cast<const device uint4*>(
                    packed + nl * ulong(words_per_row) + ulong(word_col)
                );
                scale[r] = q4_row_bf16_to_f32(scales[nl * ulong(groups_per_row) + ulong(group_col)]);
                bias[r] = q4_row_bf16_to_f32(biases[nl * ulong(groups_per_row) + ulong(group_col)]);
            }
        }

        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const ulong x_off = ulong(col + 8u * w);
            #pragma unroll
            for (uint t = 0u; t < M; ++t) {
                device const float* input = x + ulong(t) * K_ul + x_off;
                const float4 a0 = *reinterpret_cast<const device float4*>(input);
                const float4 a1 = *reinterpret_cast<const device float4*>(input + 4u);
                #pragma unroll
                for (uint r = 0u; r < R_SG; ++r) {
                    if (first_row + r < out_features) {
                        const Q4RowValues v = q4_row_dequantise(words[r][w], scale[r], bias[r]);
                        total[t][r] = q4_row_apply_values(
                            float4(v.v0, v.v1, v.v2, v.v3),
                            float4(v.v4, v.v5, v.v6, v.v7),
                            a0,
                            a1,
                            total[t][r]
                        );
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < M; ++t) {
        #pragma unroll
        for (uint r = 0u; r < R_SG; ++r) {
            const uint n = first_row + r;
            if (n < out_features) {
                const float sum = simd_sum(total[t][r]);
                if (lane == 0u) {
                    out[ulong(t) * out_ul + ulong(n)] = sum;
                }
            }
        }
    }
}

#define Q4_DECODE_R_ENTRY(NAME, M, R_SG, K_CONST) \
kernel void NAME( \
    device const float* x [[buffer(0)]], \
    device const uint* packed [[buffer(1)]], \
    device const ushort* scales [[buffer(2)]], \
    device const ushort* biases [[buffer(3)]], \
    device float* out [[buffer(4)]], \
    constant uint3& dims [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q4_decode_r_impl<M, R_SG, K_CONST>(x, packed, scales, biases, out, dims, group, simd, lane); \
}

Q4_DECODE_R_ENTRY(q4_decode_r2, 2u, 4u, 0u)
Q4_DECODE_R_ENTRY(q4_decode_r2_5120, 2u, 4u, 5120u)
Q4_DECODE_R_ENTRY(q4_decode_r2_6144, 2u, 4u, 6144u)
Q4_DECODE_R_ENTRY(q4_decode_r2_17408, 2u, 4u, 17408u)
Q4_DECODE_R_ENTRY(q4_decode_r2_n1, 2u, 1u, 0u)

Q4_DECODE_R_ENTRY(q4_decode_r3, 3u, 4u, 0u)
Q4_DECODE_R_ENTRY(q4_decode_r3_5120, 3u, 4u, 5120u)
Q4_DECODE_R_ENTRY(q4_decode_r3_6144, 3u, 4u, 6144u)
Q4_DECODE_R_ENTRY(q4_decode_r3_17408, 3u, 4u, 17408u)
Q4_DECODE_R_ENTRY(q4_decode_r3_n1, 3u, 1u, 0u)

// ---------------------------------------------------------------------------
// Apple8 small-M half-operand simdgroup-matrix Q4 projections (`M = 2..=16`)
// ---------------------------------------------------------------------------
//
// Computes `out[m, n] = sum_k x[m, k] * (nibble(W[n, k]) * scale[n, g] + bias[n, g])`
// transposed on 8x8 `simdgroup_half8x8` operands with FP32 accumulation
// (`simdgroup_matrix<float, 8, 8>` C[n][m] += A_half[n][k] * B_half[k][m]):
// - Each lane loads its two adjacent packed `uint` weight words straight into
//   registers (`uint2`), with zero threadgroup weight staging and zero barriers
//   inside the K loop. Row base pointers (`wptr`, `sptr`, `bptr`) are
//   precomputed once before the K loop to avoid 64-bit multiplies per group.
// - Up to `RT = 1` (`M in 2..=8`) or `RT = 2` (`M in 9..=16`) 8-row activation
//   tiles share one weight read.
// - Within each 64-input group (`8 words * 8 nibbles`), nibbles are extracted
//   in place via `half2(ushort2(w[t] & 0xFu))` with `w[t] >>= 4u` (exact
//   `[0..15]` in `half`, avoiding extra live unpack registers). Activations
//   are cast to `half4` and multiplied via `simdgroup_half8x8` HMMA (2x Apple8
//   MMA throughput), with FP32 `P[RT][NT]` accumulation and FP32 `scale`/`bias`
//   applied once per group. `sum_r` accumulates `float4(half4(x))` in a
//   vectorized `float2` reduced with 3 `simd_shuffle_xor` steps so
//   `bias * sum(x_f16)` cancels cleanly with `scale * sum(nibble * x_f16)`.
// - Groups are interleaved across `S = 4` simdgroups (128 threads/TG, `4 KiB`
//   threadgroup scratch for `r1` and `8 KiB` for `r2` with `NT = 4` = `32`
//   output cols/TG) and reduced once in coalesced row-major order at the end.
// - All buffer strides use 64-bit `ulong` arithmetic so wide outputs such as
//   `248320 x 5120` never overflow 32-bit `uint`.

template <uint RT, uint NT, uint S>
inline void q4_matmul_skinny_impl(device const float* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device float* out,
                                  constant uint3& dims,
                                  threadgroup float* part,
                                  uint3 tgpig,
                                  uint sgi,
                                  uint lane) {
    static_assert(RT == 1u || RT == 2u, "q4_matmul_skinny supports 1 or 2 8-row tiles");
    static_assert(NT >= 1u && NT <= 4u, "q4_matmul_skinny supports 1..=4 8-col tiles");
    static_assert(S == 4u, "q4_matmul_skinny uses 4-way intra-TG split-K");

    const uint R = dims.x;
    const uint N = dims.y;
    const uint K = dims.z;
    if (R == 0u || N == 0u || K == 0u || (K & 63u) != 0u) {
        return;
    }

    const uint n0 = tgpig.x * (8u * NT);
    const uint m0 = tgpig.y * (8u * RT);
    if (n0 >= N || m0 >= R) {
        return;
    }

    const uint G = K / 64u;
    const ulong K_ul = ulong(K);
    const ulong N_ul = ulong(N);
    const ulong words_per_row = ulong(K / 8u);
    const ulong groups_per_row = ulong(G);

    // Apple 8x8 simdgroup_matrix fragment coordinates for `lane`:
    // element `e` (`0` or `1`) of `mat.thread_elements()` maps to `(fm, fn + e)`.
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);

    device const float* x0[RT];
    device const float* x1[RT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        const uint r0 = min(m0 + 8u * r + fn, R - 1u);
        const uint r1 = min(m0 + 8u * r + fn + 1u, R - 1u);
        x0[r] = x + ulong(r0) * K_ul + ulong(8u * fm);
        x1[r] = x + ulong(r1) * K_ul + ulong(8u * fm);
    }

    float2 acc[RT][NT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            acc[r][t] = float2(0.0f);
        }
    }

    device const uint* wptr[NT];
    device const ushort* sptr[NT];
    device const ushort* bptr[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, N - 1u);
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(fn);
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
    }

    for (uint g = sgi; g < G; g += S) {
        uint2 w[NT];
        float sc[NT];
        float bi[NT];
        const ulong w_col = ulong(8u * g);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            w[t] = *reinterpret_cast<const device uint2*>(wptr[t] + w_col);
            sc[t] = q4_row_bf16_to_f32(sptr[t][g]);
            bi[t] = q4_row_bf16_to_f32(bptr[t][g]);
        }

        const ulong xo = ulong(64u * g);
        half4 ha0[RT];
        half4 hb0[RT];
        half4 ha1[RT];
        half4 hb1[RT];
        float2 sum_r[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            const float4 fa0 = *reinterpret_cast<const device float4*>(x0[r] + xo);
            const float4 fb0 = *reinterpret_cast<const device float4*>(x1[r] + xo);
            const float4 fa1 = *reinterpret_cast<const device float4*>(x0[r] + xo + 4u);
            const float4 fb1 = *reinterpret_cast<const device float4*>(x1[r] + xo + 4u);
            const float4 sfa = fa0 + fa1;
            const float4 sfb = fb0 + fb1;
            sum_r[r] = float2(
                (sfa.x + sfa.y) + (sfa.z + sfa.w),
                (sfb.x + sfb.y) + (sfb.z + sfb.w)
            );
            sum_r[r] += simd_shuffle_xor(sum_r[r], ushort(2));
            sum_r[r] += simd_shuffle_xor(sum_r[r], ushort(4));
            sum_r[r] += simd_shuffle_xor(sum_r[r], ushort(16));
            ha0[r] = half4(fa0);
            hb0[r] = half4(fb0);
            ha1[r] = half4(fa1);
            hb1[r] = half4(fb1);
        }

        simdgroup_matrix<float, 8, 8> P[RT][NT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                P[r][t] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                reinterpret_cast<thread half2&>(b[r].thread_elements()) =
                    half2(ha0[r][s], hb0[r][s]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2(w[t] & 0xFu));
                w[t] >>= 4u;
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                reinterpret_cast<thread half2&>(b[r].thread_elements()) =
                    half2(ha1[r][s], hb1[r][s]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2(w[t] & 0xFu));
                w[t] >>= 4u;
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                const float2 p = reinterpret_cast<thread float2&>(P[r][t].thread_elements());
                acc[r][t] = fma(float2(bi[t]), sum_r[r], fma(float2(sc[t]), p, acc[r][t]));
            }
        }
    }

    const uint tg_base = sgi * (RT * NT * 64u);
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        const uint r0 = 8u * r + fn;
        const uint r1 = r0 + 1u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const uint c_local = 8u * t + fm;
            part[tg_base + r0 * (8u * NT) + c_local] = acc[r][t].x;
            part[tg_base + r1 * (8u * NT) + c_local] = acc[r][t].y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sgi * 32u + lane; i < RT * NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            v += part[q * (RT * NT * 64u) + i];
        }
        const uint row = m0 + i / (8u * NT);
        const uint n = n0 + i % (8u * NT);
        if (row < R && n < N) {
            out[ulong(row) * N_ul + ulong(n)] = v;
        }
    }
}

#define Q4_MATMUL_SKINNY_ENTRY(NAME, RT, NT, S) \
kernel void NAME( \
    device const float* x [[buffer(0)]], \
    device const uint* packed [[buffer(1)]], \
    device const ushort* scales [[buffer(2)]], \
    device const ushort* biases [[buffer(3)]], \
    device float* out [[buffer(4)]], \
    constant uint3& dims [[buffer(5)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[S * RT * NT * 64u]; \
    q4_matmul_skinny_impl<RT, NT, S>(x, packed, scales, biases, out, dims, part, tgpig, sgi, lane); \
}

Q4_MATMUL_SKINNY_ENTRY(q4_matmul_skinny_r1, 1u, 2u, 4u)
Q4_MATMUL_SKINNY_ENTRY(q4_matmul_skinny_r2, 2u, 2u, 4u)
Q4_MATMUL_SKINNY_ENTRY(q4_matmul_skinny_r1_n1, 1u, 1u, 4u)
Q4_MATMUL_SKINNY_ENTRY(q4_matmul_skinny_r2_n1, 2u, 1u, 4u)

// ---------------------------------------------------------------------------
// Pre-converted FP16 activation + precomputed FP32 group row-sums (`M = 2..=16`)
// ---------------------------------------------------------------------------

kernel void skinny_f32_to_f16_rowsums(device const float* x [[buffer(0)]],
                                      device half* out_half [[buffer(1)]],
                                      device float* row_sums [[buffer(2)]],
                                      constant uint3& dims [[buffer(3)]], // (rows, cols, padded_rows)
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint groups = cols >> 6u;
    const uint g = tgpig.x * 4u + (lane >> 4u);
    const uint sub = lane & 15u;
    if (row >= padded_rows || cols == 0u || (cols & 63u) != 0u) {
        return;
    }

    float4 v = float4(0.0f);
    if (row < rows && g < groups) {
        const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u + sub * 4u);
        v = *reinterpret_cast<const device float4*>(x + base);
    }
    float gsum = (v.x + v.y) + (v.z + v.w);
    gsum += simd_shuffle_xor(gsum, ushort(1));
    gsum += simd_shuffle_xor(gsum, ushort(2));
    gsum += simd_shuffle_xor(gsum, ushort(4));
    gsum += simd_shuffle_xor(gsum, ushort(8));

    if (g < groups) {
        const ulong hbase = ulong(row) * ulong(cols) + ulong(g * 64u + sub * 4u);
        *reinterpret_cast<device half4*>(out_half + hbase) =
            (row < rows) ? half4(clamp(v, float4(-65504.0f), float4(65504.0f))) : half4(0.0h);
        if (sub == 0u) {
            row_sums[g * 16u + row] = (row < rows) ? gsum : 0.0f;
        }
    }
}

kernel void swiglu_f32_to_f16_rowsums(device const float* gate [[buffer(0)]],
                                      device const float* linear [[buffer(1)]],
                                      device half* out_half [[buffer(2)]],
                                      device float* row_sums [[buffer(3)]],
                                      constant uint3& dims [[buffer(4)]], // (rows, cols, padded_rows)
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint groups = cols >> 6u;
    const uint g = tgpig.x * 4u + (lane >> 4u);
    const uint sub = lane & 15u;
    if (row >= padded_rows || cols == 0u || (cols & 63u) != 0u) {
        return;
    }

    float4 v = float4(0.0f);
    if (row < rows && g < groups) {
        const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u + sub * 4u);
        const float4 gt = *reinterpret_cast<const device float4*>(gate + base);
        const float4 up = *reinterpret_cast<const device float4*>(linear + base);
        v = (gt / (1.0f + exp(-gt))) * up;
    }
    float gsum = (v.x + v.y) + (v.z + v.w);
    gsum += simd_shuffle_xor(gsum, ushort(1));
    gsum += simd_shuffle_xor(gsum, ushort(2));
    gsum += simd_shuffle_xor(gsum, ushort(4));
    gsum += simd_shuffle_xor(gsum, ushort(8));

    if (g < groups) {
        const ulong hbase = ulong(row) * ulong(cols) + ulong(g * 64u + sub * 4u);
        *reinterpret_cast<device half4*>(out_half + hbase) =
            (row < rows) ? half4(clamp(v, float4(-65504.0f), float4(65504.0f))) : half4(0.0h);
        if (sub == 0u) {
            row_sums[g * 16u + row] = (row < rows) ? gsum : 0.0f;
        }
    }
}

template <uint RT, uint NT, uint S>
inline void q4_matmul_skinny_f16_impl(device const half* x_half,
                                      device const float* row_sums,
                                      device const uint* packed,
                                      device const ushort* scales,
                                      device const ushort* biases,
                                      device float* out,
                                      uint3 dims,
                                      threadgroup float* part,
                                      uint3 tgpig,
                                      uint sgi,
                                      uint lane) {
    static_assert(RT == 1u || RT == 2u, "q4_matmul_skinny_f16 supports 1 or 2 8-row tiles");
    static_assert(NT >= 1u && NT <= 4u, "q4_matmul_skinny_f16 supports 1..=4 8-col tiles");
    static_assert(
        S == 2u || S == 4u || S == 8u,
        "q4_matmul_skinny_f16 uses 2-, 4-, or 8-way intra-TG split-K"
    );

    const uint R = dims.x;
    const uint N = dims.y;
    const uint K = dims.z;
    if (R == 0u || N == 0u || K == 0u || (K & 63u) != 0u) {
        return;
    }

    const uint n0 = tgpig.x * (8u * NT);
    const uint m0 = tgpig.y * (8u * RT);
    if (n0 >= N || m0 >= R) {
        return;
    }

    const uint G = K >> 6u;
    const ulong K_ul = ulong(K);
    const ulong N_ul = ulong(N);
    const ulong words_per_row = ulong(K >> 3u);
    const ulong groups_per_row = ulong(G);

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);

    device const half* xh_base = x_half + ulong(m0 + fn) * K_ul + ulong(8u * fm);
    device const uint* wptr[NT];
    device const ushort* sptr[NT];
    device const ushort* bptr[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, N - 1u);
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(fn);
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
    }

    float2 acc[RT][NT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            acc[r][t] = float2(0.0f);
        }
    }

    for (uint g = sgi; g < G; g += S) {
        // Issue ALL global loads at the top of the group step so `sc`, `bi`,
        // and `sum_r` latencies hide completely behind the 32 HMMA instructions!
        uint2 w[NT];
        float sc[NT];
        float bi[NT];
        const ulong w_col = ulong(8u * g);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            w[t] = *reinterpret_cast<const device uint2*>(wptr[t] + w_col);
            sc[t] = q4_row_bf16_to_f32(sptr[t][g]);
            bi[t] = q4_row_bf16_to_f32(bptr[t][g]);
        }

        const ulong xo = ulong(64u * g);
        half4 ha0[RT];
        half4 hb0[RT];
        half4 ha1[RT];
        half4 hb1[RT];
        float2 sum_r[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            device const half* xr0 = xh_base + ulong(8u * r) * K_ul + xo;
            device const half* xr1 = xr0 + K_ul;
            const uint4 va = *reinterpret_cast<const device uint4*>(xr0);
            const uint4 vb = *reinterpret_cast<const device uint4*>(xr1);
            ha0[r] = as_type<half4>(va.xy);
            ha1[r] = as_type<half4>(va.zw);
            hb0[r] = as_type<half4>(vb.xy);
            hb1[r] = as_type<half4>(vb.zw);
            sum_r[r] = *reinterpret_cast<const device float2*>(
                row_sums + ulong(g * 16u + m0 + 8u * r + fn)
            );
        }

        simdgroup_matrix<float, 8, 8> P[RT][NT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                P[r][t] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                reinterpret_cast<thread half2&>(b[r].thread_elements()) =
                    half2(ha0[r][s], hb0[r][s]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2(w[t] & 0xFu));
                w[t] >>= 4u;
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                reinterpret_cast<thread half2&>(b[r].thread_elements()) =
                    half2(ha1[r][s], hb1[r][s]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2(w[t] & 0xFu));
                w[t] >>= 4u;
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                const float2 p = reinterpret_cast<thread float2&>(P[r][t].thread_elements());
                acc[r][t] = fma(float2(bi[t]), sum_r[r], fma(float2(sc[t]), p, acc[r][t]));
            }
        }
    }

    const uint tg_base = sgi * (RT * NT * 64u);
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        const uint r0 = 8u * r + fn;
        const uint r1 = r0 + 1u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const uint c_local = 8u * t + fm;
            part[tg_base + r0 * (8u * NT) + c_local] = acc[r][t].x;
            part[tg_base + r1 * (8u * NT) + c_local] = acc[r][t].y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sgi * 32u + lane; i < RT * NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            v += part[q * (RT * NT * 64u) + i];
        }
        const uint row = m0 + i / (8u * NT);
        const uint n = n0 + i % (8u * NT);
        if (row < R && n < N) {
            out[ulong(row) * N_ul + ulong(n)] = v;
        }
    }
}

#define Q4_MATMUL_SKINNY_F16_ENTRY(NAME, RT, NT, S) \
kernel void NAME( \
    device const half* x_half [[buffer(0)]], \
    device const float* row_sums [[buffer(1)]], \
    device const uint* packed [[buffer(2)]], \
    device const ushort* scales [[buffer(3)]], \
    device const ushort* biases [[buffer(4)]], \
    device float* out [[buffer(5)]], \
    constant uint3& dims [[buffer(6)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[S * RT * NT * 64u]; \
    q4_matmul_skinny_f16_impl<RT, NT, S>( \
        x_half, row_sums, packed, scales, biases, out, dims, part, tgpig, sgi, lane \
    ); \
}

Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r1, 1u, 4u, 4u)
Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r2, 2u, 4u, 4u)
Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r1_n2, 1u, 2u, 4u)
Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r2_n2, 2u, 2u, 4u)
Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r1_n1, 1u, 1u, 4u)
Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r2_n1, 2u, 1u, 4u)
Q4_MATMUL_SKINNY_F16_ENTRY(q4_matmul_skinny_f16_r1_n2_s8, 1u, 2u, 8u)

template <uint RT, uint NT, uint S, uint KS>
inline void q4_matmul_skinny_f16_splitk_impl(device const half* x_half,
                                             device const float* row_sums,
                                             device const uint* packed,
                                             device const ushort* scales,
                                             device const ushort* biases,
                                             device float* partials,
                                             uint3 dims,
                                             threadgroup float* part,
                                             uint2 tgpig,
                                             uint sgi,
                                             uint lane) {
    const uint R = dims.x;
    const uint N = dims.y;
    const uint K = dims.z;
    const uint ks = tgpig.y;
    const uint n0 = tgpig.x * (8u * NT);
    if (R == 0u || N == 0u || K == 0u || (K & 63u) != 0u || n0 >= N || ks >= KS) {
        return;
    }

    const uint G = K >> 6u;
    const uint g_start = (ks * G) / KS;
    const uint g_end = ((ks + 1u) * G) / KS;
    const ulong K_ul = ulong(K);
    const ulong N_ul = ulong(N);
    const ulong words_per_row = ulong(K >> 3u);
    const ulong groups_per_row = ulong(G);

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);

    device const half* xh_base = x_half + ulong(fn) * K_ul + ulong(8u * fm);
    device const uint* wptr[NT];
    device const ushort* sptr[NT];
    device const ushort* bptr[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, N - 1u);
        wptr[t] = packed + ulong(nr) * words_per_row + ulong(fn);
        sptr[t] = scales + ulong(nr) * groups_per_row;
        bptr[t] = biases + ulong(nr) * groups_per_row;
    }

    float2 acc[RT][NT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            acc[r][t] = float2(0.0f);
        }
    }

    for (uint g = g_start + sgi; g < g_end; g += S) {
        uint2 w[NT];
        float sc[NT];
        float bi[NT];
        const ulong w_col = ulong(8u * g);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            w[t] = *reinterpret_cast<const device uint2*>(wptr[t] + w_col);
            sc[t] = q4_row_bf16_to_f32(sptr[t][g]);
            bi[t] = q4_row_bf16_to_f32(bptr[t][g]);
        }

        const ulong xo = ulong(64u * g);
        half4 ha0[RT];
        half4 hb0[RT];
        half4 ha1[RT];
        half4 hb1[RT];
        float2 sum_r[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            device const half* xr0 = xh_base + ulong(8u * r) * K_ul + xo;
            device const half* xr1 = xr0 + K_ul;
            const uint4 va = *reinterpret_cast<const device uint4*>(xr0);
            const uint4 vb = *reinterpret_cast<const device uint4*>(xr1);
            ha0[r] = as_type<half4>(va.xy);
            ha1[r] = as_type<half4>(va.zw);
            hb0[r] = as_type<half4>(vb.xy);
            hb1[r] = as_type<half4>(vb.zw);
            sum_r[r] = *reinterpret_cast<const device float2*>(
                row_sums + ulong(g * 16u + 8u * r + fn)
            );
        }

        simdgroup_matrix<float, 8, 8> P[RT][NT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                P[r][t] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                reinterpret_cast<thread half2&>(b[r].thread_elements()) =
                    half2(ha0[r][s], hb0[r][s]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2(w[t] & 0xFu));
                w[t] >>= 4u;
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_half8x8 b[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                reinterpret_cast<thread half2&>(b[r].thread_elements()) =
                    half2(ha1[r][s], hb1[r][s]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2(w[t] & 0xFu));
                w[t] >>= 4u;
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                const float2 p = reinterpret_cast<thread float2&>(P[r][t].thread_elements());
                acc[r][t] = fma(float2(bi[t]), sum_r[r], fma(float2(sc[t]), p, acc[r][t]));
            }
        }
    }

    const uint tg_base = sgi * (RT * NT * 64u);
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        const uint r0 = 8u * r + fn;
        const uint r1 = r0 + 1u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const uint c_local = 8u * t + fm;
            part[tg_base + r0 * (8u * NT) + c_local] = acc[r][t].x;
            part[tg_base + r1 * (8u * NT) + c_local] = acc[r][t].y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong slice_base = ulong(ks) * ulong(R) * N_ul;
    for (uint i = sgi * 32u + lane; i < RT * NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            v += part[q * (RT * NT * 64u) + i];
        }
        const uint row = i / (8u * NT);
        const uint n = n0 + i % (8u * NT);
        if (row < R && n < N) {
            partials[slice_base + ulong(row) * N_ul + ulong(n)] = v;
        }
    }
}

kernel void q4_matmul_skinny_f16_r1_n2_ks4(
    device const half* x_half [[buffer(0)]],
    device const float* row_sums [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant uint3& dims [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 1u * 2u * 64u];
    q4_matmul_skinny_f16_splitk_impl<1u, 2u, 4u, 4u>(
        x_half, row_sums, packed, scales, biases, partials, dims, part, tgpig, sgi, lane
    );
}

kernel void q4_matmul_skinny_f16_r2_n2_ks4(
    device const half* x_half [[buffer(0)]],
    device const float* row_sums [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant uint3& dims [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 2u * 64u];
    q4_matmul_skinny_f16_splitk_impl<2u, 2u, 4u, 4u>(
        x_half, row_sums, packed, scales, biases, partials, dims, part, tgpig, sgi, lane
    );
}

#define Q4_MATMUL_SKINNY_F16_FUSED2_ENTRY(NAME, RT, NT, S) \
kernel void NAME( \
    device const half* x_half [[buffer(0)]], \
    device const float* row_sums [[buffer(1)]], \
    device const uint* packed0 [[buffer(2)]], \
    device const ushort* scales0 [[buffer(3)]], \
    device const ushort* biases0 [[buffer(4)]], \
    device float* out0 [[buffer(5)]], \
    device const uint* packed1 [[buffer(6)]], \
    device const ushort* scales1 [[buffer(7)]], \
    device const ushort* biases1 [[buffer(8)]], \
    device float* out1 [[buffer(9)]], \
    constant uint4& dims [[buffer(10)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[S * RT * NT * 64u]; \
    const uint gx0 = (dims.y + (8u * NT - 1u)) / (8u * NT); \
    const bool second = tgpig.x >= gx0; \
    device const uint* p = second ? packed1 : packed0; \
    device const ushort* s = second ? scales1 : scales0; \
    device const ushort* b = second ? biases1 : biases0; \
    device float* o = second ? out1 : out0; \
    const uint n = second ? dims.z : dims.y; \
    const uint3 g = second ? uint3(tgpig.x - gx0, tgpig.y, tgpig.z) : tgpig; \
    const uint3 d = uint3(dims.x, n, dims.w); \
    q4_matmul_skinny_f16_impl<RT, NT, S>(x_half, row_sums, p, s, b, o, d, part, g, sgi, lane); \
}

Q4_MATMUL_SKINNY_F16_FUSED2_ENTRY(q4_matmul_skinny_f16_fused2_r1, 1u, 2u, 4u)
Q4_MATMUL_SKINNY_F16_FUSED2_ENTRY(q4_matmul_skinny_f16_fused2_r1_s8, 1u, 2u, 8u)
Q4_MATMUL_SKINNY_F16_FUSED2_ENTRY(q4_matmul_skinny_f16_fused2_r2, 2u, 2u, 4u)

#define Q4_MATMUL_SKINNY_F16_FUSED3_ENTRY(NAME, RT, NT, S) \
kernel void NAME( \
    device const half* x_half [[buffer(0)]], \
    device const float* row_sums [[buffer(1)]], \
    device const uint* packed0 [[buffer(2)]], \
    device const ushort* scales0 [[buffer(3)]], \
    device const ushort* biases0 [[buffer(4)]], \
    device float* out0 [[buffer(5)]], \
    device const uint* packed1 [[buffer(6)]], \
    device const ushort* scales1 [[buffer(7)]], \
    device const ushort* biases1 [[buffer(8)]], \
    device float* out1 [[buffer(9)]], \
    device const uint* packed2 [[buffer(10)]], \
    device const ushort* scales2 [[buffer(11)]], \
    device const ushort* biases2 [[buffer(12)]], \
    device float* out2 [[buffer(13)]], \
    constant uint4& dims0 [[buffer(14)]], \
    constant uint& K [[buffer(15)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[S * RT * NT * 64u]; \
    const uint gx0 = (dims0.y + (8u * NT - 1u)) / (8u * NT); \
    const uint gx1 = (dims0.z + (8u * NT - 1u)) / (8u * NT); \
    device const uint* p = packed0; \
    device const ushort* s = scales0; \
    device const ushort* b = biases0; \
    device float* o = out0; \
    uint n = dims0.y; \
    uint gx = tgpig.x; \
    if (tgpig.x >= gx0 + gx1) { \
        p = packed2; s = scales2; b = biases2; o = out2; n = dims0.w; gx = tgpig.x - (gx0 + gx1); \
    } else if (tgpig.x >= gx0) { \
        p = packed1; s = scales1; b = biases1; o = out1; n = dims0.z; gx = tgpig.x - gx0; \
    } \
    const uint3 d = uint3(dims0.x, n, K); \
    q4_matmul_skinny_f16_impl<RT, NT, S>( \
        x_half, row_sums, p, s, b, o, d, part, uint3(gx, tgpig.y, tgpig.z), sgi, lane \
    ); \
}

Q4_MATMUL_SKINNY_F16_FUSED3_ENTRY(q4_matmul_skinny_f16_fused3_r1, 1u, 2u, 4u)
Q4_MATMUL_SKINNY_F16_FUSED3_ENTRY(q4_matmul_skinny_f16_fused3_r1_s8, 1u, 2u, 8u)
Q4_MATMUL_SKINNY_F16_FUSED3_ENTRY(q4_matmul_skinny_f16_fused3_r2, 2u, 2u, 4u)

template <uint RT, uint S>
inline void q4_matmul_skinny_f16_ab_splitk_impl(device const half* x_half,
                                                device const float* row_sums,
                                                device const uint* packed0,
                                                device const ushort* scales0,
                                                device const ushort* biases0,
                                                device const uint* packed1,
                                                device const ushort* scales1,
                                                device const ushort* biases1,
                                                device float* partials,
                                                constant uint4& dims0, // (R, N0, N1, K)
                                                constant uint& ks_count,
                                                threadgroup float* part,
                                                uint2 tgpig,
                                                uint sgi,
                                                uint lane) {
    static_assert(RT == 1u || RT == 2u, "ab_splitk supports 1 or 2 8-row tiles");
    static_assert(S == 2u, "ab_splitk uses 2-way intra-TG split-K");

    const uint R = dims0.x;
    const uint N0 = dims0.y;
    const uint N1 = dims0.z;
    const uint K = dims0.w;
    const uint ks = tgpig.y;
    const uint tiles0 = (N0 + 7u) >> 3u;
    const uint tiles1 = (N1 + 7u) >> 3u;
    const uint total_tiles = tiles0 + tiles1;
    if (R == 0u || K == 0u || (K & 63u) != 0u || ks >= ks_count || tgpig.x >= total_tiles) {
        return;
    }

    const bool second = tgpig.x >= tiles0;
    const uint tile_local = second ? (tgpig.x - tiles0) : tgpig.x;
    const uint N_cur = second ? N1 : N0;
    device const uint* packed = second ? packed1 : packed0;
    device const ushort* scales = second ? scales1 : scales0;
    device const ushort* biases = second ? biases1 : biases0;

    const uint G = K >> 6u;
    const uint g_start = (ks * G) / ks_count;
    const uint g_end = ((ks + 1u) * G) / ks_count;

    const ulong K_ul = ulong(K);
    const ulong words_per_row = ulong(K >> 3u);
    const ulong groups_per_row = ulong(G);

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);

    const uint nr = min(tile_local * 8u + fm, N_cur - 1u);
    device const uint* wptr = packed + ulong(nr) * words_per_row + ulong(fn);
    device const ushort* sptr = scales + ulong(nr) * groups_per_row;
    device const ushort* bptr = biases + ulong(nr) * groups_per_row;
    device const half* xh_base = x_half + ulong(fn) * K_ul + ulong(8u * fm);

    float2 acc[RT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        acc[r] = float2(0.0f);
    }

    for (uint g = g_start + sgi; g < g_end; g += S) {
        uint2 w = *reinterpret_cast<const device uint2*>(wptr + ulong(8u * g));
        const float sc = q4_row_bf16_to_f32(sptr[g]);
        const float bi = q4_row_bf16_to_f32(bptr[g]);

        simdgroup_matrix<float, 8, 8> P[RT];
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            P[r] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        const ulong xo = ulong(64u * g);
        {
            half4 ha0[RT];
            half4 hb0[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                device const half* xr = xh_base + ulong(8u * r) * K_ul + xo;
                ha0[r] = *reinterpret_cast<const device half4*>(xr);
                hb0[r] = *reinterpret_cast<const device half4*>(xr + K_ul);
            }
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2((w >> (4u * s)) & 0xFu));
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_half8x8 b;
                    reinterpret_cast<thread half2&>(b.thread_elements()) =
                        half2(ha0[r][s], hb0[r][s]);
                    simdgroup_multiply_accumulate(P[r], a, b, P[r]);
                }
            }
        }
        {
            half4 ha1[RT];
            half4 hb1[RT];
            #pragma unroll
            for (uint r = 0u; r < RT; ++r) {
                device const half* xr = xh_base + ulong(8u * r) * K_ul + xo + 4u;
                ha1[r] = *reinterpret_cast<const device half4*>(xr);
                hb1[r] = *reinterpret_cast<const device half4*>(xr + K_ul);
            }
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                simdgroup_half8x8 a;
                reinterpret_cast<thread half2&>(a.thread_elements()) =
                    half2(ushort2((w >> (16u + 4u * s)) & 0xFu));
                #pragma unroll
                for (uint r = 0u; r < RT; ++r) {
                    simdgroup_half8x8 b;
                    reinterpret_cast<thread half2&>(b.thread_elements()) =
                        half2(ha1[r][s], hb1[r][s]);
                    simdgroup_multiply_accumulate(P[r], a, b, P[r]);
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            const float2 sr = *reinterpret_cast<const device float2*>(
                row_sums + ulong(g * 16u + 8u * r + fn)
            );
            const float2 p = reinterpret_cast<thread float2&>(P[r].thread_elements());
            acc[r] = fma(float2(bi), sr, fma(float2(sc), p, acc[r]));
        }
    }

    const uint tg_base = sgi * (RT * 64u);
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        const uint r0 = 8u * r + fn;
        part[tg_base + r0 * 8u + fm] = acc[r].x;
        part[tg_base + (r0 + 1u) * 8u + fm] = acc[r].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint stride_n = total_tiles * 8u;
    const uint r_pad = 8u * RT;
    const ulong slice_base = ulong(ks) * ulong(r_pad) * ulong(stride_n);
    for (uint i = sgi * 32u + lane; i < RT * 64u; i += S * 32u) {
        const float v = part[i] + part[RT * 64u + i];
        const uint row = i >> 3u;
        const uint col_pad = tgpig.x * 8u + (i & 7u);
        if (row < R) {
            partials[slice_base + ulong(row) * ulong(stride_n) + ulong(col_pad)] = v;
        }
    }
}

#define Q4_MATMUL_SKINNY_F16_AB_SPLITK_ENTRY(NAME, RT) \
kernel void NAME( \
    device const half* x_half [[buffer(0)]], \
    device const float* row_sums [[buffer(1)]], \
    device const uint* packed0 [[buffer(2)]], \
    device const ushort* scales0 [[buffer(3)]], \
    device const ushort* biases0 [[buffer(4)]], \
    device const uint* packed1 [[buffer(5)]], \
    device const ushort* scales1 [[buffer(6)]], \
    device const ushort* biases1 [[buffer(7)]], \
    device float* partials [[buffer(8)]], \
    constant uint4& dims0 [[buffer(9)]], \
    constant uint& ks_count [[buffer(10)]], \
    uint2 tgpig [[threadgroup_position_in_grid]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[2u * RT * 64u]; \
    q4_matmul_skinny_f16_ab_splitk_impl<RT, 2u>( \
        x_half, row_sums, packed0, scales0, biases0, packed1, scales1, biases1, \
        partials, dims0, ks_count, part, tgpig, sgi, lane \
    ); \
}

Q4_MATMUL_SKINNY_F16_AB_SPLITK_ENTRY(q4_matmul_skinny_f16_ab_splitk_r1, 1u)
Q4_MATMUL_SKINNY_F16_AB_SPLITK_ENTRY(q4_matmul_skinny_f16_ab_splitk_r2, 2u)

kernel void q4_matmul_skinny_ab_reduce(device const float* partials [[buffer(0)]],
                                       device float* out0 [[buffer(1)]],
                                       device float* out1 [[buffer(2)]],
                                       constant uint4& dims [[buffer(3)]], // (R, N0, N1, KS)
                                       uint tgpig [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const uint R = dims.x;
    const uint N0 = dims.y;
    const uint N1 = dims.z;
    const uint ks_count = dims.w;
    const uint n_sum = N0 + N1;
    const uint idx = tgpig * 128u + tid;
    if (R == 0u || n_sum == 0u || idx >= R * n_sum) {
        return;
    }

    const uint row = idx / n_sum;
    const uint c = idx % n_sum;
    const uint gx0 = (N0 + 7u) & ~7u;
    const uint gx1 = (N1 + 7u) & ~7u;
    const uint stride_n = gx0 + gx1;
    const uint r_pad = (R <= 8u) ? 8u : 16u;
    const uint c_pad = (c < N0) ? c : (gx0 + (c - N0));
    const ulong step = ulong(r_pad) * ulong(stride_n);
    const ulong base = ulong(row) * ulong(stride_n) + ulong(c_pad);

    float acc = 0.0f;
    for (uint ks = 0u; ks < ks_count; ++ks) {
        acc += partials[base + ulong(ks) * step];
    }
    if (c < N0) {
        out0[ulong(row) * ulong(N0) + ulong(c)] = acc;
    } else {
        out1[ulong(row) * ulong(N1) + ulong(c - N0)] = acc;
    }
}

// ---------------------------------------------------------------------------
// Shape-generic contiguous factored single-token Q4G64 decode (`in_features % 64 == 0`).
//
// Each simdgroup evaluates 4 contiguous output rows, sharing `x` loads and
// `sum_x` across all 4 rows with zero threadgroup barriers in the K loop:
// - 1024-column steps use 16B coalesced `uint4` weight loads (32 weights/lane)
// - 512-column remainder uses 8B coalesced `uint2` weight loads (16 weights/lane)
// - 64-column tail uses 4B coalesced `uint` weight loads (8 weights/lane)
// ---------------------------------------------------------------------------
inline float4 q4_decode_g64_4row_sum(device const float* x,
                                     device const uint* packed,
                                     device const ushort* scales,
                                     device const ushort* biases,
                                     uint first_row,
                                     uint out_features,
                                     uint in_features,
                                     uint lane) {
    const ulong packed_stride = ulong(in_features >> 3u);
    const ulong group_stride = ulong(in_features >> 6u);
    const uint steps1024 = in_features >> 10u;
    const bool full_quad = (first_row + 4u) <= out_features;

    float4 total = float4(0.0f);

    if (full_quad) {
        device const uint* p0 = packed + ulong(first_row) * packed_stride;
        device const ushort* s0 = scales + ulong(first_row) * group_stride;
        device const ushort* b0 = biases + ulong(first_row) * group_stride;

        for (uint step = 0u; step < steps1024; ++step) {
            const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
            const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
            const uint4 w0 = *reinterpret_cast<device const uint4*>(p0 + 0ul * packed_stride + w_off);
            const uint4 w1 = *reinterpret_cast<device const uint4*>(p0 + 1ul * packed_stride + w_off);
            const uint4 w2 = *reinterpret_cast<device const uint4*>(p0 + 2ul * packed_stride + w_off);
            const uint4 w3 = *reinterpret_cast<device const uint4*>(p0 + 3ul * packed_stride + w_off);
            const float sc0 = q4_row_bf16_to_f32(s0[0ul * group_stride + g_off]);
            const float sc1 = q4_row_bf16_to_f32(s0[1ul * group_stride + g_off]);
            const float sc2 = q4_row_bf16_to_f32(s0[2ul * group_stride + g_off]);
            const float sc3 = q4_row_bf16_to_f32(s0[3ul * group_stride + g_off]);
            const float bi0 = q4_row_bf16_to_f32(b0[0ul * group_stride + g_off]);
            const float bi1 = q4_row_bf16_to_f32(b0[1ul * group_stride + g_off]);
            const float bi2 = q4_row_bf16_to_f32(b0[2ul * group_stride + g_off]);
            const float bi3 = q4_row_bf16_to_f32(b0[3ul * group_stride + g_off]);

            device const float* x_ptr = x + ulong(step) * 1024ul + ulong(32u * lane);
            float4 dot = float4(0.0f);
            float4 sum_x4 = float4(0.0f);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
                sum_x4 += a0 + a1;
                dot.x = q4_decode_pair_dot8(w0[w], a0, a1, dot.x);
                dot.y = q4_decode_pair_dot8(w1[w], a0, a1, dot.y);
                dot.z = q4_decode_pair_dot8(w2[w], a0, a1, dot.z);
                dot.w = q4_decode_pair_dot8(w3[w], a0, a1, dot.w);
            }
            const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
            total.x = fma(dot.x, sc0, fma(sum_x, bi0, total.x));
            total.y = fma(dot.y, sc1, fma(sum_x, bi1, total.y));
            total.z = fma(dot.z, sc2, fma(sum_x, bi2, total.z));
            total.w = fma(dot.w, sc3, fma(sum_x, bi3, total.w));
        }

        uint k_off = steps1024 * 1024u;
        uint rem_k = in_features - k_off;
        if (rem_k >= 512u) {
            const ulong w_off = ulong(k_off >> 3u) + ulong(2u * lane);
            const ulong g_off = ulong(k_off >> 6u) + ulong(lane >> 2u);
            const uint2 w0 = *reinterpret_cast<device const uint2*>(p0 + 0ul * packed_stride + w_off);
            const uint2 w1 = *reinterpret_cast<device const uint2*>(p0 + 1ul * packed_stride + w_off);
            const uint2 w2 = *reinterpret_cast<device const uint2*>(p0 + 2ul * packed_stride + w_off);
            const uint2 w3 = *reinterpret_cast<device const uint2*>(p0 + 3ul * packed_stride + w_off);
            const float sc0 = q4_row_bf16_to_f32(s0[0ul * group_stride + g_off]);
            const float sc1 = q4_row_bf16_to_f32(s0[1ul * group_stride + g_off]);
            const float sc2 = q4_row_bf16_to_f32(s0[2ul * group_stride + g_off]);
            const float sc3 = q4_row_bf16_to_f32(s0[3ul * group_stride + g_off]);
            const float bi0 = q4_row_bf16_to_f32(b0[0ul * group_stride + g_off]);
            const float bi1 = q4_row_bf16_to_f32(b0[1ul * group_stride + g_off]);
            const float bi2 = q4_row_bf16_to_f32(b0[2ul * group_stride + g_off]);
            const float bi3 = q4_row_bf16_to_f32(b0[3ul * group_stride + g_off]);

            device const float* x_ptr = x + ulong(k_off) + ulong(16u * lane);
            float4 dot = float4(0.0f);
            float4 sum_x4 = float4(0.0f);
            #pragma unroll
            for (uint w = 0u; w < 2u; ++w) {
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
                sum_x4 += a0 + a1;
                dot.x = q4_decode_pair_dot8(w0[w], a0, a1, dot.x);
                dot.y = q4_decode_pair_dot8(w1[w], a0, a1, dot.y);
                dot.z = q4_decode_pair_dot8(w2[w], a0, a1, dot.z);
                dot.w = q4_decode_pair_dot8(w3[w], a0, a1, dot.w);
            }
            const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
            total.x = fma(dot.x, sc0, fma(sum_x, bi0, total.x));
            total.y = fma(dot.y, sc1, fma(sum_x, bi1, total.y));
            total.z = fma(dot.z, sc2, fma(sum_x, bi2, total.z));
            total.w = fma(dot.w, sc3, fma(sum_x, bi3, total.w));
            k_off += 512u;
            rem_k -= 512u;
        }

        if (rem_k > 0u) {
            const uint chunks8 = rem_k >> 3u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
                const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
                device const float* x_ptr = x + ulong(k_off) + ulong(c8 * 8u);
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
                const float4 sx4 = a0 + a1;
                const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
                total.x = fma(
                    q4_decode_pair_dot8(p0[0ul * packed_stride + w_off], a0, a1, 0.0f),
                    q4_row_bf16_to_f32(s0[0ul * group_stride + g_off]),
                    fma(sum_x, q4_row_bf16_to_f32(b0[0ul * group_stride + g_off]), total.x)
                );
                total.y = fma(
                    q4_decode_pair_dot8(p0[1ul * packed_stride + w_off], a0, a1, 0.0f),
                    q4_row_bf16_to_f32(s0[1ul * group_stride + g_off]),
                    fma(sum_x, q4_row_bf16_to_f32(b0[1ul * group_stride + g_off]), total.y)
                );
                total.z = fma(
                    q4_decode_pair_dot8(p0[2ul * packed_stride + w_off], a0, a1, 0.0f),
                    q4_row_bf16_to_f32(s0[2ul * group_stride + g_off]),
                    fma(sum_x, q4_row_bf16_to_f32(b0[2ul * group_stride + g_off]), total.z)
                );
                total.w = fma(
                    q4_decode_pair_dot8(p0[3ul * packed_stride + w_off], a0, a1, 0.0f),
                    q4_row_bf16_to_f32(s0[3ul * group_stride + g_off]),
                    fma(sum_x, q4_row_bf16_to_f32(b0[3ul * group_stride + g_off]), total.w)
                );
            }
        }
        return simd_sum(total);
    }

    // Tail rows (< 4 remaining rows).
    const uint chunks8 = in_features >> 3u;
    for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
        const ulong w_off = ulong(c8);
        const ulong g_off = ulong(c8 >> 3u);
        device const float* x_ptr = x + ulong(c8 * 8u);
        const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
        const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
        const float4 sx4 = a0 + a1;
        const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint n = first_row + r;
            if (n < out_features) {
                const uint word = packed[ulong(n) * packed_stride + w_off];
                const float sc = q4_row_bf16_to_f32(scales[ulong(n) * group_stride + g_off]);
                const float bi = q4_row_bf16_to_f32(biases[ulong(n) * group_stride + g_off]);
                total[r] = fma(q4_decode_pair_dot8(word, a0, a1, 0.0f), sc, fma(sum_x, bi, total[r]));
            }
        }
    }
    return simd_sum(total);
}

template <bool ADD_RESIDUAL>
inline void q4_decode_g64_store(device const float* x,
                                device const uint* packed,
                                device const ushort* scales,
                                device const ushort* biases,
                                device float* out,
                                uint out_features,
                                uint in_features,
                                uint first_row,
                                uint lane) {
    if (first_row >= out_features) {
        return;
    }
    const float4 sums = q4_decode_g64_4row_sum(
        x, packed, scales, biases, first_row, out_features, in_features, lane
    );
    if (lane < 4u && (first_row + lane) < out_features) {
        if constexpr (ADD_RESIDUAL) {
            out[first_row + lane] = out[first_row + lane] + sums[lane];
        } else {
            out[first_row + lane] = sums[lane];
        }
    }
}

kernel void q4_decode_g64_f32(device const float* x [[buffer(0)]],
                              device const uint* packed [[buffer(1)]],
                              device const ushort* scales [[buffer(2)]],
                              device const ushort* biases [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant uint3& dims [[buffer(5)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (dims.x != 1u || dims.z == 0u || (dims.z & 63u) != 0u) {
        return;
    }
    const uint first_row = group * 8u + simd * 4u;
    q4_decode_g64_store<false>(x, packed, scales, biases, out, dims.y, dims.z, first_row, lane);
}

kernel void q4_decode_g64_add_f32(device const float* x [[buffer(0)]],
                                  device const uint* packed [[buffer(1)]],
                                  device const ushort* scales [[buffer(2)]],
                                  device const ushort* biases [[buffer(3)]],
                                  device float* residual [[buffer(4)]],
                                  constant uint3& dims [[buffer(5)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (dims.x != 1u || dims.z == 0u || (dims.z & 63u) != 0u) {
        return;
    }
    const uint first_row = group * 8u + simd * 4u;
    q4_decode_g64_store<true>(x, packed, scales, biases, residual, dims.y, dims.z, first_row, lane);
}

kernel void q4_decode_g64_fused3_f32(device const float* x [[buffer(0)]],
                                     device const uint* p0 [[buffer(1)]],
                                     device const ushort* s0 [[buffer(2)]],
                                     device const ushort* b0 [[buffer(3)]],
                                     device float* o0 [[buffer(4)]],
                                     device const uint* p1 [[buffer(5)]],
                                     device const ushort* s1 [[buffer(6)]],
                                     device const ushort* b1 [[buffer(7)]],
                                     device float* o1 [[buffer(8)]],
                                     device const uint* p2 [[buffer(9)]],
                                     device const ushort* s2 [[buffer(10)]],
                                     device const ushort* b2 [[buffer(11)]],
                                     device float* o2 [[buffer(12)]],
                                     constant uint4& dims [[buffer(13)]], // (out0, out1, out2, in_features)
                                     constant uint2& groups [[buffer(14)]], // (g0, g0 + g1)
                                     uint group [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (dims.w == 0u || (dims.w & 63u) != 0u) {
        return;
    }
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;
    device float* out;
    uint out_features;
    uint local_group;
    if (group < groups.x) {
        packed = p0; scales = s0; biases = b0; out = o0;
        out_features = dims.x; local_group = group;
    } else if (group < groups.y) {
        packed = p1; scales = s1; biases = b1; out = o1;
        out_features = dims.y; local_group = group - groups.x;
    } else {
        packed = p2; scales = s2; biases = b2; out = o2;
        out_features = dims.z; local_group = group - groups.y;
    }
    const uint first_row = local_group * 8u + simd * 4u;
    q4_decode_g64_store<false>(x, packed, scales, biases, out, out_features, dims.w, first_row, lane);
}

kernel void q4_decode_g64_gate_up_swiglu_f32(device const float* x [[buffer(0)]],
                                             device const uint* gp [[buffer(1)]],
                                             device const ushort* gs [[buffer(2)]],
                                             device const ushort* gb [[buffer(3)]],
                                             device const uint* up [[buffer(4)]],
                                             device const ushort* us [[buffer(5)]],
                                             device const ushort* ub [[buffer(6)]],
                                             device float* act [[buffer(7)]],
                                             constant uint3& dims [[buffer(8)]], // (1, intermediate, in_features)
                                             uint group [[threadgroup_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    // 1 simdgroup (32 threads) evaluates 2 output rows of both `gate` and `up`
    // (4 rows total), sharing `x` loads and `sum_x` with zero threadgroup SRAM
    // and zero barriers while doubling TG occupancy on narrow intermediates.
    const uint row0 = group * 2u;
    const uint intermediate = dims.y;
    const uint in_features = dims.z;
    if (dims.x != 1u || in_features == 0u || (in_features & 63u) != 0u || row0 >= intermediate) {
        return;
    }
    const bool has_row1 = (row0 + 1u) < intermediate;
    const uint row1 = has_row1 ? (row0 + 1u) : row0;
    const ulong packed_stride = ulong(in_features >> 3u);
    const ulong group_stride = ulong(in_features >> 6u);

    device const uint* gp0 = gp + ulong(row0) * packed_stride;
    device const ushort* gs0 = gs + ulong(row0) * group_stride;
    device const ushort* gb0 = gb + ulong(row0) * group_stride;
    device const uint* up0 = up + ulong(row0) * packed_stride;
    device const ushort* us0 = us + ulong(row0) * group_stride;
    device const ushort* ub0 = ub + ulong(row0) * group_stride;

    device const uint* gp1 = gp + ulong(row1) * packed_stride;
    device const ushort* gs1 = gs + ulong(row1) * group_stride;
    device const ushort* gb1 = gb + ulong(row1) * group_stride;
    device const uint* up1 = up + ulong(row1) * packed_stride;
    device const ushort* us1 = us + ulong(row1) * group_stride;
    device const ushort* ub1 = ub + ulong(row1) * group_stride;

    const uint steps1024 = in_features >> 10u;
    float4 total = float4(0.0f);

    for (uint step = 0u; step < steps1024; ++step) {
        const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
        const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
        const uint4 gw0 = *reinterpret_cast<device const uint4*>(gp0 + w_off);
        const uint4 uw0 = *reinterpret_cast<device const uint4*>(up0 + w_off);
        const uint4 gw1 = *reinterpret_cast<device const uint4*>(gp1 + w_off);
        const uint4 uw1 = *reinterpret_cast<device const uint4*>(up1 + w_off);
        const float sc_g0 = q4_row_bf16_to_f32(gs0[g_off]);
        const float bi_g0 = q4_row_bf16_to_f32(gb0[g_off]);
        const float sc_u0 = q4_row_bf16_to_f32(us0[g_off]);
        const float bi_u0 = q4_row_bf16_to_f32(ub0[g_off]);
        const float sc_g1 = q4_row_bf16_to_f32(gs1[g_off]);
        const float bi_g1 = q4_row_bf16_to_f32(gb1[g_off]);
        const float sc_u1 = q4_row_bf16_to_f32(us1[g_off]);
        const float bi_u1 = q4_row_bf16_to_f32(ub1[g_off]);

        device const float* x_ptr = x + ulong(step) * 1024ul + ulong(32u * lane);
        float4 dot = float4(0.0f);
        float4 sum_x4 = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
            sum_x4 += a0 + a1;
            dot.x = q4_decode_pair_dot8(gw0[w], a0, a1, dot.x);
            dot.y = q4_decode_pair_dot8(uw0[w], a0, a1, dot.y);
            dot.z = q4_decode_pair_dot8(gw1[w], a0, a1, dot.z);
            dot.w = q4_decode_pair_dot8(uw1[w], a0, a1, dot.w);
        }
        const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
        total.x = fma(dot.x, sc_g0, fma(sum_x, bi_g0, total.x));
        total.y = fma(dot.y, sc_u0, fma(sum_x, bi_u0, total.y));
        total.z = fma(dot.z, sc_g1, fma(sum_x, bi_g1, total.z));
        total.w = fma(dot.w, sc_u1, fma(sum_x, bi_u1, total.w));
    }

    uint k_off = steps1024 * 1024u;
    uint rem_k = in_features - k_off;
    if (rem_k >= 512u) {
        const ulong w_off = ulong(k_off >> 3u) + ulong(2u * lane);
        const ulong g_off = ulong(k_off >> 6u) + ulong(lane >> 2u);
        const uint2 gw0 = *reinterpret_cast<device const uint2*>(gp0 + w_off);
        const uint2 uw0 = *reinterpret_cast<device const uint2*>(up0 + w_off);
        const uint2 gw1 = *reinterpret_cast<device const uint2*>(gp1 + w_off);
        const uint2 uw1 = *reinterpret_cast<device const uint2*>(up1 + w_off);
        const float sc_g0 = q4_row_bf16_to_f32(gs0[g_off]);
        const float bi_g0 = q4_row_bf16_to_f32(gb0[g_off]);
        const float sc_u0 = q4_row_bf16_to_f32(us0[g_off]);
        const float bi_u0 = q4_row_bf16_to_f32(ub0[g_off]);
        const float sc_g1 = q4_row_bf16_to_f32(gs1[g_off]);
        const float bi_g1 = q4_row_bf16_to_f32(gb1[g_off]);
        const float sc_u1 = q4_row_bf16_to_f32(us1[g_off]);
        const float bi_u1 = q4_row_bf16_to_f32(ub1[g_off]);

        device const float* x_ptr = x + ulong(k_off) + ulong(16u * lane);
        float4 dot = float4(0.0f);
        float4 sum_x4 = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < 2u; ++w) {
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
            sum_x4 += a0 + a1;
            dot.x = q4_decode_pair_dot8(gw0[w], a0, a1, dot.x);
            dot.y = q4_decode_pair_dot8(uw0[w], a0, a1, dot.y);
            dot.z = q4_decode_pair_dot8(gw1[w], a0, a1, dot.z);
            dot.w = q4_decode_pair_dot8(uw1[w], a0, a1, dot.w);
        }
        const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
        total.x = fma(dot.x, sc_g0, fma(sum_x, bi_g0, total.x));
        total.y = fma(dot.y, sc_u0, fma(sum_x, bi_u0, total.y));
        total.z = fma(dot.z, sc_g1, fma(sum_x, bi_g1, total.z));
        total.w = fma(dot.w, sc_u1, fma(sum_x, bi_u1, total.w));
        k_off += 512u;
        rem_k -= 512u;
    }

    if (rem_k > 0u) {
        const uint chunks8 = rem_k >> 3u;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
            const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
            device const float* x_ptr = x + ulong(k_off) + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            total.x = fma(q4_decode_pair_dot8(gp0[w_off], a0, a1, 0.0f), q4_row_bf16_to_f32(gs0[g_off]),
                          fma(sum_x, q4_row_bf16_to_f32(gb0[g_off]), total.x));
            total.y = fma(q4_decode_pair_dot8(up0[w_off], a0, a1, 0.0f), q4_row_bf16_to_f32(us0[g_off]),
                          fma(sum_x, q4_row_bf16_to_f32(ub0[g_off]), total.y));
            total.z = fma(q4_decode_pair_dot8(gp1[w_off], a0, a1, 0.0f), q4_row_bf16_to_f32(gs1[g_off]),
                          fma(sum_x, q4_row_bf16_to_f32(gb1[g_off]), total.z));
            total.w = fma(q4_decode_pair_dot8(up1[w_off], a0, a1, 0.0f), q4_row_bf16_to_f32(us1[g_off]),
                          fma(sum_x, q4_row_bf16_to_f32(ub1[g_off]), total.w));
        }
    }

    const float4 sums = simd_sum(total);
    if (lane == 0u) {
        act[row0] = (sums.x / (1.0f + exp(-sums.x))) * sums.y;
        if (has_row1) {
            act[row1] = (sums.z / (1.0f + exp(-sums.z))) * sums.w;
        }
    }
}
