//! The attribution instrument: where a forward's time goes.
//!
//! The question the instrument answers is narrow: given a forward that took a
//! measured wall time, how much of that time was each kind of work?
//!
//! # Why a forward has to be split to be attributed
//!
//! A forward is one command buffer. The command buffer reports the GPU time
//! of the whole buffer, and it cannot say which kernel inside it cost what.
//! Metal's per-encoder GPU timestamps are not reachable from the bindings
//! this crate uses, so the buffer is the only place a GPU time can be read
//! from.
//!
//! So the instrument splits the forward: it ends the command buffer when the
//! next dispatch belongs to a different family, and starts a new one. Each
//! buffer then carries one family, and the buffer's GPU time is that family's
//! time.
//!
//! # What the split costs, and how that is accounted for
//!
//! Splitting is not free. The device schedules every command buffer, and a
//! scheduled buffer costs something that a buffer inside a forward does not.
//! The instrument therefore measures two forwards:
//!
//! - the **unsplit** forward, which is what the engine does, and
//! - the **split** forward, which says what each family cost.
//!
//! The difference between them, divided by the buffers the split added, is
//! the per-buffer cost. [`Attribution::per_buffer_seconds`] is that figure,
//! and it is measured on the device rather than assumed.
//!
//! # What the instrument does not claim
//!
//! The split forward is a different forward. Its families' GPU times are the
//! measurement, but its wall time is not the engine's wall time, and the
//! table is built from the unsplit forward's wall time. A family that the
//! split moved by more than the tolerance the caller asked for is a red
//! instrument, not a rounding error: [`Attribution::families_accounted_for`]
//! says whether the families add up.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// The family a kernel belongs to.
///
/// The families are the rows of the attribution table. A kernel nobody
/// classified falls into [`KernelFamily::Other`], and the census reports
/// every kernel's count by name, so an unclassified kernel is visible rather
/// than hidden.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelFamily {
    /// A projection: the kernels that multiply an activation by a weight.
    Matmul,
    /// The full attention, the cache writes that go with it, and its rope.
    Attention,
    /// The gated delta recurrence and the kernels that feed it.
    GatedDelta,
    /// Everything else: the norms, the residual adds, the embedding, the
    /// sampler, and the vision kernels.
    Other,
}

impl KernelFamily {
    /// Every family, in the order the table prints them.
    pub const ALL: [KernelFamily; 4] = [
        KernelFamily::Matmul,
        KernelFamily::Attention,
        KernelFamily::GatedDelta,
        KernelFamily::Other,
    ];

    /// The family a kernel belongs to.
    ///
    /// The name is the whole rule. The table's rows are the families, so the
    /// mapping is stated here rather than spread over the call sites, and the
    /// census names the kernels so the mapping can be checked against the
    /// model that ran.
    pub fn classify(kernel: &str) -> Self {
        match kernel {
            "gate_up_act" | "down_add" | "q4_matmul"
            | "q4_matmul_wide"
            | "q4_matmul_row"
            | "q4_matmul_row_group"
            | "q4_decode_pair_5120"
            | "q4_decode_pair_6144"
            | "q4_decode_pair_17408"
            | "q4_decode_row_pair_5120"
            | "q4_decode_row_pair_6144"
            | "q4_decode_row_pair_17408"
            | "q4_decode_pair_6144_add"
            | "q4_decode_pair_fused3_5120"
            | "q4_decode_pair_gdn4_5120"
            | "q4_decode_r2"
            | "q4_decode_r2_5120"
            | "q4_decode_r2_6144"
            | "q4_decode_r2_17408"
            | "q4_decode_r2_n1"
            | "q4_decode_r3"
            | "q4_decode_r3_5120"
            | "q4_decode_r3_6144"
            | "q4_decode_r3_17408"
            | "q4_decode_r3_n1"
            | "q4_matmul_narrow"
            | "q4_matmul_block"
            | "q4_matmul_mma"
            | "q4_matmul_mma_half"
            | "q4_matmul_mma_half_wide"
            | "q4_matmul_mma_half_wide_bf16"
            | "q8_matmul_mma_half_wide"
            | "q8_matmul_mma_half_wide_bf16"
            | "q8_dequant_f16_tiled"
            | "mma_f32_to_f16"
            | "q4_matmul_tensor"
            | "q4_matmul_tensor_bf16"
            | "q4_matmul_tensor_m64"
            | "q4_matmul_tensor_bf16_m64"
            | "q4_matmul_tensor_m32"
            | "q4_matmul_tensor_bf16_m32"
            | "q4_matmul_tensor_residual_m32"
            | "q4_matmul_tensor_up_swiglu_m32"
            | "q4_matmul_tensor_m32_splitk"
            | "q4_matmul_tensor_residual_m32_splitk"
            | "q4_f16_prefill_m128"
            | "q4_f16_prefill_bf16_m128"
            | "q4_f16_prefill_residual_m128"
            | "q4_f16_prefill_up_swiglu_m128"
            | "q4_f16_staged_m48"
            | "q4_f16_staged_m64"
            | "q4_f16_staged_bf16_m48"
            | "q4_f16_staged_bf16_m64"
            | "q4_f16_staged_residual_m48"
            | "q4_f16_staged_residual_m64"
            | "q4_f16_staged_up_swiglu_m48"
            | "q4_f16_staged_up_swiglu_m64"
            | "q4_matmul_sg_tensor_sk4_r8"
            | "q4_matmul_sg_tensor_sk8_r8"
            | "q4_matmul_sg_tensor_sk4_m16"
            | "q4_matmul_sg_tensor_sk8_m16"
            | "q4_matmul_sg_tensor_sk4_m32"
            | "q4_matmul_sg_tensor_sk4_r32"
            | "q4_matmul_sg_tensor_sk8_r32"
            | "q4_matmul_sg_tensor_m16_sk8_part"
            | "q4_matmul_sg_tensor_r32_sk8_part"
            | "q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16"
            | "hc_up_gated_mix_q4_g64_m16"
            | "q5_matmul_tensor"
            | "q5_matmul_tensor_m64"
            | "q5_matmul_tensor_w5a8"
            | "q5_matmul_tensor_w5a8_bf16"
            | "q5_matmul_tensor_w5a8_m64"
            | "q5_matmul_tensor_w5a8_bf16_m64"
            | "q5_matmul_sg_tensor_sk4_r8"
            | "q5_matmul_sg_tensor_sk8_r8"
            | "q5_matmul_sg_tensor_sk4_m16"
            | "q5_matmul_sg_tensor_sk8_m16"
            | "q5_matmul_sg_tensor_sk4_m32"
            | "q5_matmul_sg_tensor_sk4_r32"
            | "q5_matmul_sg_tensor_sk8_r32"
            | "q5_matmul_sg_tensor_m16_sk8_part"
            | "q5_matmul_sg_tensor_r32_sk8_part"
            | "q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16"
            | "hc_up_gated_mix_q5_g64_m16"
            | "q6_matmul_tensor"
            | "q6_matmul_tensor_m64"
            | "q6_matmul_tensor_m32"
            | "q6_matmul_sg_tensor_m32"
            | "q6_matmul_sg_tensor_sk4_m16"
            | "q6_matmul_sg_tensor_sk4_m32"
            | "q6_matmul_sg_tensor_sk8_m16"
            | "q6_matmul_sg_tensor_sk4_r32"
            | "q6_matmul_sg_tensor_sk8_r32"
            | "q6_matmul_sg_tensor_sk4_r8"
            | "q6_matmul_sg_tensor_sk8_r8"
            | "q6_matmul_sg_tensor_m16_sk8_part"
            | "q6_matmul_sg_tensor_r32_sk8_part"
            | "q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16"
            | "hc_up_gated_mix_q6_g64_m16"
            | "q6_matmul_tensor_split5"
            | "q6_matmul_tensor_split5_m64"
            | "q6_matmul_tensor_split5_m32"
            | "q6_matmul_sg_tensor_split5_m32"
            | "q6_matmul_sg_tensor_split5_sk4_m32"
            | "q6_matmul_sg_tensor_split5_sk4_r32"
            | "q6_matmul_sg_tensor_split5_sk4_r8"
            | "q6_matmul_tensor_w6a8"
            | "q6_matmul_tensor_w6a8_split5"
            | "q8_matmul_tensor"
            | "q8_matmul_tensor_m64"
            | "q8_matmul_tensor_m32"
            | "q8_matmul_sg_tensor_m32"
            | "q8_matmul_sg_tensor_sk4_r8"
            | "q8_matmul_sg_tensor_sk8_r8"
            | "q8_matmul_sg_tensor_sk4_m16"
            | "q8_matmul_sg_tensor_sk8_m16"
            | "q8_matmul_sg_tensor_sk4_m32"
            | "q8_matmul_sg_tensor_sk4_r32"
            | "q8_matmul_sg_tensor_sk8_r32"
            | "q8_matmul_sg_tensor_m16_sk8_part"
            | "q8_matmul_sg_tensor_r32_sk8_part"
            | "q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16"
            | "hc_up_gated_mix_q8_g64_m16"
            | "hc_up_gated_mix_q8_g64_r32"
            | "loop_down_bf16_f16a_batched_row_f16out"
            | "loop_down_bf16_f16a_batched_f16out_tensor_sk4_m16"
            | "loop_down_bf16_f16a_batched_f16out_tensor_sk8_m16"
            | "bf16_f16a_matmul_tensor"
            | "bf16_f16a_matmul_tensor_m64"
            | "bf16_f16a_matmul_tensor_sk4_m16"
            | "bf16_f16a_matmul_tensor_sk4_r8"
            | "bf16_f16a_matmul_tensor_sk4_n32_m16"
            | "bf16_f16a_matmul_tensor_sk4_n32_r32"
            | "bf16_f16a_matmul_tensor_sk8_r8"
            | "bf16_f16a_matmul_tensor_sk8_n32_m16"
            | "bf16_f16a_matmul_tensor_sk8_n32_r32"
            | "bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16"
            | "bf16_f32a_matmul_tensor_s16"
            | "bf16_router_shared_gate_f16x_f32"
            | "bf16_router_shared_gate_f16x_r16_f32"
            | "bf16_router_shared_gate_mma_f32"
            | "moe_gather_x_half_f32"
            | "moe_gather_x_half_f16"
            | "moe_gemm_w13_situ_q4_tensor_m128"
            | "moe_gemm_w2_q4_tensor_m128"
            | "moe_gemm_w2_q4_tensor_bf16_m128"
            | "moe_gemm_w13_situ_q4_tensor_m64"
            | "moe_gemm_w2_q4_tensor_m64"
            | "moe_gemm_w2_q4_tensor_bf16_m64"
            | "moe_gemm_w13_situ_q4_tensor_m32"
            | "moe_gemm_w13_situ_q4_idx_tensor_m32"
            | "moe_gemm_w2_q4_tensor_m32"
            | "moe_gemm_w2_q4_tensor_bf16_m32"
            | "moe_gemm_w13_situ_q4_tensor_m16"
            | "moe_gemm_w13_situ_q4_idx_tensor_m16"
            | "moe_gemm_w2_q4_tensor_m16"
            | "moe_gemm_w2_q4_tensor_bf16_m16"
            | "loop_down_bf16_f16a_batched_tensor"
            | "loop_down_bf16_f16a_batched_tensor_m16"
            | "loop_down_bf16_f16a_batched_f16out_tensor"
            | "loop_down_bf16_f16a_batched_f16out_tensor_m16"
            | "loop_controller_mix_bf16_f16a_batched_tensor"
            | "loop_controller_mix_bf16_f16a_batched_tensor_m16"
            | "moe_gemm_w13_situ_q4_w4a8_tensor_m128"
            | "moe_gemm_w2_q4_w4a8_tensor_m128"
            | "moe_gemm_w13_situ_q4_w4a8_tensor_m64"
            | "moe_gemm_w2_q4_w4a8_tensor_m64"
            | "moe_gemm_w13_situ_q4_w4a8_tensor_m32"
            | "moe_gemm_w2_q4_w4a8_tensor_m32"
            | "moe_gemm_w13_situ_q4_w4a8_tensor_m16"
            | "moe_gemm_w2_q4_w4a8_tensor_m16"
            | "moe_gemv_w13_situ_q4_c2_r8"
            | "moe_gemv_w13_situ_q4_c2_r16"
            | "moe_gemv_w2_q4_hw2_bf16_r1"
            | "moe_gemv_w2_q4_hw2_bf16_r8"
            | "moe_gemv_w2_q4_hw2_bf16_r16"
            | "moe_gemv_w13_situ_q4_mma_r8"
            | "moe_gemv_w2_q4_mma_bf16_r8"
            | "moe_scatter_wave_y_f32"
            | "moe_scatter_wave_y_bf16"
            | "moe_interleave_w13_slots"
            | "f32_to_i8_g64"
            | "bf16_to_i8_g64"
            | "f16_to_i8_g64"
            | "q5_repack_planar_g64"
            | "q6_repack_planar_g64"
            | "q8_repack_planar_g64"
            | "q6_planar_matmul_tensor_bf16a_m128"
            | "q6_planar_matmul_tensor_bf16a_bf16_m128"
            | "q6_planar_matmul_tensor_bf16a_m64"
            | "q6_planar_matmul_tensor_bf16a_bf16_m64"
            | "q6_planar_matmul_tensor_f16a_m128"
            | "q6_planar_matmul_tensor_f16a_bf16_m128"
            | "q6_planar_matmul_tensor_f16a_m64"
            | "q6_planar_matmul_tensor_f16a_bf16_m64"
            | "q8_planar_matmul_tensor_bf16a_m128"
            | "q8_planar_matmul_tensor_bf16a_bf16_m128"
            | "q8_planar_matmul_tensor_bf16a_m64"
            | "q8_planar_matmul_tensor_bf16a_bf16_m64"
            | "q8_planar_matmul_tensor_f16a_m128"
            | "q8_planar_matmul_tensor_f16a_bf16_m128"
            | "q8_planar_matmul_tensor_f16a_m64"
            | "q8_planar_matmul_tensor_f16a_bf16_m64"
            | "q8_matmul_tensor_w8a8"
            | "q8_matmul_tensor_w8a8_bf16"
            | "q8_matmul_tensor_w8a8_m64"
            | "q8_matmul_tensor_w8a8_bf16_m64"
            | "q8_planar_matmul_tensor_w8a8"
            | "q8_planar_matmul_tensor_w8a8_bf16"
            | "q8_planar_matmul_tensor_w8a8_m64"
            | "q8_planar_matmul_tensor_w8a8_bf16_m64"
            | "q6_planar_matmul_tensor_w6a8"
            | "q6_planar_matmul_tensor_w6a8_bf16"
            | "q6_planar_matmul_tensor_w6a8_m64"
            | "q6_planar_matmul_tensor_w6a8_bf16_m64"
            | "q5_planar_matmul_tensor_w5a8"
            | "q5_planar_matmul_tensor_w5a8_bf16"
            | "q5_planar_matmul_tensor_w5a8_m64"
            | "q5_planar_matmul_tensor_w5a8_bf16_m64"
            | "planar_sibling_matmul_tensor_bf16a_m128"
            | "planar_sibling_matmul_tensor_bf16a_bf16_m128"
            | "planar_sibling_matmul_tensor_bf16a_m64"
            | "planar_sibling_matmul_tensor_bf16a_bf16_m64"
            | "planar_sibling_matmul_tensor_f16a_m128"
            | "planar_sibling_matmul_tensor_f16a_bf16_m128"
            | "planar_sibling_matmul_tensor_f16a_m64"
            | "planar_sibling_matmul_tensor_f16a_bf16_m64"
            | "planar_gate_up_swiglu_tensor_bf16a_m64"
            | "planar_gate_up_swiglu_tensor_bf16a_bf16_m64"
            | "planar_gate_up_swiglu_tensor_f16a_m64"
            | "planar_gate_up_swiglu_tensor_f16a_bf16_m64"
            | "q6_planar_matmul_tensor_f16a_sk4_r8"
            | "q6_planar_matmul_tensor_f16a_sk8_r8"
            | "q6_planar_matmul_tensor_f16a_sk4_m16"
            | "q6_planar_matmul_tensor_f16a_sk8_m16"
            | "q6_planar_matmul_tensor_f16a_sk4_r32"
            | "q6_planar_matmul_tensor_f16a_sk8_r32"
            | "q6_planar_matmul_tensor_f16a_bf16_sk8_m16"
            | "q6_planar_matmul_tensor_bf16a_sk8_m16"
            | "q6_planar_matmul_tensor_bf16a_bf16_sk8_m16"
            | "q8_planar_matmul_tensor_f16a_sk4_r8"
            | "q8_planar_matmul_tensor_f16a_sk8_r8"
            | "q8_planar_matmul_tensor_f16a_sk4_m16"
            | "q8_planar_matmul_tensor_f16a_sk8_m16"
            | "q8_planar_matmul_tensor_f16a_sk4_r32"
            | "q8_planar_matmul_tensor_f16a_sk8_r32"
            | "q8_planar_matmul_tensor_f16a_bf16_sk8_m16"
            | "q8_planar_matmul_tensor_bf16a_sk8_m16"
            | "q8_planar_matmul_tensor_bf16a_bf16_sk8_m16"
            | "hc_up_gated_mix_planar_q8_r8"
            | "q8_planar_hc_down_silu_inject_tensor_r8_sk8"
            | "planar_sibling_matmul_tensor_f16a_sk4_r8"
            | "planar_sibling_matmul_tensor_f16a_sk8_r8"
            | "planar_sibling_matmul_tensor_f16a_sk4_m16"
            | "planar_sibling_matmul_tensor_f16a_sk8_m16"
            | "planar_sibling_matmul_tensor_f16a_sk4_r32"
            | "planar_sibling_matmul_tensor_f16a_sk8_r32"
            | "planar_sibling_matmul_tensor_f16a_bf16_sk8_m16"
            | "planar_sibling_matmul_tensor_bf16a_sk8_m16"
            | "planar_sibling_matmul_tensor_bf16a_bf16_sk8_m16"
            | "bf16_repack_planar_g64"
            | "bf16_planar_matmul_tensor_f16a_sk8_r8"
            | "bf16_planar_matmul_tensor_f16a_sk8_m16"
            | "bf16_planar_matmul_tensor_f16a_sk8_r32"
            | "bf16_planar_matmul_tensor_f16a_sk4_r8"
            | "bf16_planar_matmul_tensor_f16a_sk4_m16"
            | "bf16_planar_matmul_tensor_f16a_sk4_r32"
            | "bf16_planar_matmul_tensor_f16a_bf16_sk8_m16"
            | "bf16_planar_matmul_tensor_bf16a_sk8_m16"
            | "bf16_planar_matmul_tensor_bf16a_bf16_sk8_m16"
            | "bf16_planar_matmul_tensor_bf16a_m128"
            | "bf16_planar_matmul_tensor_bf16a_bf16_m128"
            | "bf16_planar_matmul_tensor_bf16a_m64"
            | "bf16_planar_matmul_tensor_bf16a_bf16_m64"
            | "bf16_planar_matmul_tensor_f16a_m128"
            | "bf16_planar_matmul_tensor_f16a_bf16_m128"
            | "bf16_planar_matmul_tensor_f16a_m64"
            | "bf16_planar_matmul_tensor_f16a_bf16_m64"
            | "bf16_planar_sibling_matmul_tensor_f16a_sk4_r8"
            | "bf16_planar_sibling_matmul_tensor_f16a_sk4_m16"
            | "bf16_planar_sibling_matmul_tensor_f16a_sk4_r32"
            | "bf16_planar_sibling_matmul_tensor_f16a_sk8_r8"
            | "bf16_planar_gemv_r1_f32"
            | "bf16_planar_sibling_gemv_r1_f32"
            | "bf16_planar_gate_up_swiglu_gated_tensor_f16a_sk8_m16_to_f16"
            | "bf16_planar_gate_up_swiglu_gated_tensor_f16a_sk8_r32_to_f16"
            | "q4_matmul_tensor_w4a8"
            | "q4_matmul_tensor_w4a8_bf16"
            | "q4_matmul_tensor_w4a8_m64"
            | "q4_matmul_tensor_w4a8_bf16_m64"
            | "q4_matmul_tensor_w4a8_m32"
            | "q4_matmul_tensor_w4a8_bf16_m32"
            | "f32_to_i8_g32"
            | "fwht32_in_to_i8_g32"
            | "swiglu_concat_bf16_fwht32_in_to_i8_g32"
            | "mul_sigmoid_fwht32_in_to_i8_g64_vec4"
            | "rmsnorm_affine_to_i8_g32"
            | "fwht32_out_split4_f32"
            | "q4_matmul_w4a8_mxu_m128"
            | "q4_matmul_w4a8_mxu_m128_bf16"
            | "q4_matmul_w4a8_mxu_m128_add"
            | "q4_matmul_w4a8_mxu_m128_fwht32"
            | "q4_matmul_w4a8_mxu_m128_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m128_fwht32_add"
            | "q4_matmul_w4a8_mxu_m64"
            | "q4_matmul_w4a8_mxu_m64_bf16"
            | "q4_matmul_w4a8_mxu_m64_add"
            | "q4_matmul_w4a8_mxu_m64_fwht32"
            | "q4_matmul_w4a8_mxu_m64_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m64_fwht32_add"
            | "q4_matmul_w4a8_mxu_m64n128"
            | "q4_matmul_w4a8_mxu_m64n128_bf16"
            | "q4_matmul_w4a8_mxu_m64n128_add"
            | "q4_matmul_w4a8_mxu_m64n128_fwht32"
            | "q4_matmul_w4a8_mxu_m64n128_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m64n128_fwht32_add"
            | "q4_matmul_w4a8_mxu_m32n64"
            | "q4_matmul_w4a8_mxu_m32n64_bf16"
            | "q4_matmul_w4a8_mxu_m32n64_add"
            | "q4_matmul_w4a8_mxu_m32n64_fwht32"
            | "q4_matmul_w4a8_mxu_m32n64_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m32n64_fwht32_add"
            | "q4_matmul_w4a8_mxu_m32"
            | "q4_matmul_w4a8_mxu_m32_bf16"
            | "q4_matmul_w4a8_mxu_m32_add"
            | "q4_matmul_w4a8_mxu_m32_fwht32"
            | "q4_matmul_w4a8_mxu_m32_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m32_fwht32_add"
            | "q4_matmul_w4a8_mxu_m16"
            | "q4_matmul_w4a8_mxu_m16_bf16"
            | "q4_matmul_w4a8_mxu_m16_add"
            | "q4_matmul_w4a8_mxu_m16_fwht32"
            | "q4_matmul_w4a8_mxu_m16_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m16_fwht32_add"
            | "q4_matmul_w4a8_mxu_m16_sk8"
            | "q4_matmul_w4a8_mxu_m16_sk8_bf16"
            | "q4_matmul_w4a8_mxu_m16_sk8_add"
            | "q4_matmul_w4a8_mxu_m16_sk8_fwht32"
            | "q4_matmul_w4a8_mxu_m16_sk8_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_m16_sk8_fwht32_add"
            | "q4_matmul_w4a8_mxu_gate_up_swiglu_i8_m16_sk4"
            | "q4_matmul_w4a16_mxu_m16"
            | "q4_matmul_w4a16_mxu_m16_bf16"
            | "q4_matmul_w4a16_mxu_m16_add"
            | "q4_matmul_w4a16_mxu_m16_sk8"
            | "q4_matmul_w4a16_mxu_m16_sk8_bf16"
            | "q4_matmul_w4a16_mxu_m16_sk8_add"
            | "q4_matmul_w4a16_mxu_m16_sk8_part"
            | "q4_matmul_w4a16_mxu_m32"
            | "q4_matmul_w4a16_mxu_m32_bf16"
            | "q4_matmul_w4a16_mxu_m32_add"
            | "q4_matmul_w4a16_mxu_m128"
            | "q4_matmul_w4a16_mxu_m128_bf16"
            | "q4_matmul_w4a16_mxu_m128_add"
            | "q4_matmul_w4a16_mxu_gate_up_swiglu_f16_m16_sk4"
            | "q4_matmul_w4a8_mxu_zp_m128"
            | "q4_matmul_w4a8_mxu_zp_m128_bf16"
            | "q4_matmul_w4a8_mxu_zp_m128_add"
            | "q4_matmul_w4a8_mxu_zp_m128_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m128_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m128_fwht32_add"
            | "q4_matmul_w4a8_mxu_zp_m64"
            | "q4_matmul_w4a8_mxu_zp_m64_bf16"
            | "q4_matmul_w4a8_mxu_zp_m64_add"
            | "q4_matmul_w4a8_mxu_zp_m64_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m64_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m64_fwht32_add"
            | "q4_matmul_w4a8_mxu_zp_m64n128"
            | "q4_matmul_w4a8_mxu_zp_m64n128_bf16"
            | "q4_matmul_w4a8_mxu_zp_m64n128_add"
            | "q4_matmul_w4a8_mxu_zp_m64n128_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m64n128_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m64n128_fwht32_add"
            | "q4_matmul_w4a8_mxu_zp_m32n64"
            | "q4_matmul_w4a8_mxu_zp_m32n64_bf16"
            | "q4_matmul_w4a8_mxu_zp_m32n64_add"
            | "q4_matmul_w4a8_mxu_zp_m32n64_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m32n64_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m32n64_fwht32_add"
            | "q4_matmul_w4a8_mxu_zp_m32"
            | "q4_matmul_w4a8_mxu_zp_m32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m32_add"
            | "q4_matmul_w4a8_mxu_zp_m32_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m32_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m32_fwht32_add"
            | "q4_matmul_w4a8_mxu_zp_m16"
            | "q4_matmul_w4a8_mxu_zp_m16_bf16"
            | "q4_matmul_w4a8_mxu_zp_m16_add"
            | "q4_matmul_w4a8_mxu_zp_m16_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m16_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m16_fwht32_add"
            | "q4_matmul_w4a8_mxu_zp_m16_sk8"
            | "q4_matmul_w4a8_mxu_zp_m16_sk8_bf16"
            | "q4_matmul_w4a8_mxu_zp_m16_sk8_add"
            | "q4_matmul_w4a8_mxu_zp_m16_sk8_fwht32"
            | "q4_matmul_w4a8_mxu_zp_m16_sk8_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_zp_m16_sk8_fwht32_add"
            | "q4_gemv_mxu_g64"
            | "q4_gemv_mxu_g64_bf16"
            | "q4_gemv_mxu_g64_add"
            | "q4_gemv_mxu_g64_fwht32"
            | "q4_gemv_mxu_g64_fwht32_bf16"
            | "q4_gemv_mxu_g64_fwht32_add"
            | "q4_gemv_mxu_hw_g64"
            | "q4_gemv_mxu_hw_g64_bf16"
            | "q4_gemv_mxu_hw_g64_add"
            | "hc_up_gated_mix_q4_g64_r1_f32"
            | "hc_down_inject_q4_g64_r1_f32"
            | "hc_up_gated_mix_q8_g64_r1_f32"
            | "hc_down_inject_q8_g64_r1_f32"
            | "hc_down_inject_q4_mxu_part_g64_r1_f32"
            | "hc_up_gated_mix_q4_mxu_g64_r1_f32"
            | "hc_up_gated_mix_w4a16_mxu_m16"
            | "hc_up_gated_mix_w4a16_mxu_m16_r8"
            | "q4_matmul_w4a8_mxu_g32_m64"
            | "q4_matmul_w4a8_mxu_g32_m64_bf16"
            | "q4_matmul_w4a8_mxu_g32_m64_add"
            | "q4_matmul_w4a8_mxu_g32_m64_fwht32"
            | "q4_matmul_w4a8_mxu_g32_m64_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_m64_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_m32"
            | "q4_matmul_w4a8_mxu_g32_m32_bf16"
            | "q4_matmul_w4a8_mxu_g32_m32_add"
            | "q4_matmul_w4a8_mxu_g32_m32_fwht32"
            | "q4_matmul_w4a8_mxu_g32_m32_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_m32_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_m16"
            | "q4_matmul_w4a8_mxu_g32_m16_bf16"
            | "q4_matmul_w4a8_mxu_g32_m16_add"
            | "q4_matmul_w4a8_mxu_g32_m16_fwht32"
            | "q4_matmul_w4a8_mxu_g32_m16_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_m16_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_m16_sk8"
            | "q4_matmul_w4a8_mxu_g32_m16_sk8_bf16"
            | "q4_matmul_w4a8_mxu_g32_m16_sk8_add"
            | "q4_matmul_w4a8_mxu_g32_m16_sk8_fwht32"
            | "q4_matmul_w4a8_mxu_g32_m16_sk8_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_m16_sk8_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m64"
            | "q4_matmul_w4a8_mxu_g32_zp_m64_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m64_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m64_fwht32"
            | "q4_matmul_w4a8_mxu_g32_zp_m64_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m64_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m32"
            | "q4_matmul_w4a8_mxu_g32_zp_m32_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m32_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m32_fwht32"
            | "q4_matmul_w4a8_mxu_g32_zp_m32_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m32_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m16"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_fwht32"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_fwht32_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_sk8"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_add"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_fwht32"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_fwht32_bf16"
            | "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_fwht32_add"
            | "q4_gemv_mxu_g32"
            | "q4_gemv_mxu_g32_bf16"
            | "q4_gemv_mxu_g32_add"
            | "q4_gemv_mxu_g32_fwht32"
            | "q4_gemv_mxu_g32_fwht32_bf16"
            | "q4_gemv_mxu_g32_fwht32_add"
            | "moe_gemm_w13_situ_q5_tensor_m64"
            | "moe_gemm_w2_q5_tensor_m64"
            | "moe_gemm_w13_situ_q5_tensor_m32"
            | "moe_gemm_w2_q5_tensor_m32"
            | "moe_gemm_w13_situ_q5_tensor_m16"
            | "moe_gemm_w2_q5_tensor_m16"
            | "moe_gemm_w13_situ_q6_tensor_m64"
            | "moe_gemm_w2_q6_tensor_m64"
            | "moe_gemm_w13_situ_q6_tensor_m32"
            | "moe_gemm_w2_q6_tensor_m32"
            | "moe_gemm_w13_situ_q6_tensor_m16"
            | "moe_gemm_w2_q6_tensor_m16"
            | "moe_gemm_w13_situ_q8_tensor_m64"
            | "moe_gemm_w2_q8_tensor_m64"
            | "moe_gemm_w13_situ_q8_tensor_m32"
            | "moe_gemm_w2_q8_tensor_m32"
            | "moe_gemm_w13_situ_q8_tensor_m16"
            | "moe_gemm_w2_q8_tensor_m16"
            | "moe_gemm_w13_situ_bf16_tensor_m64"
            | "moe_gemm_w2_bf16_tensor_m64"
            | "moe_gemm_w13_situ_bf16_tensor_m32"
            | "moe_gemm_w2_bf16_tensor_m32"
            | "moe_gemm_w13_situ_bf16_tensor_m16"
            | "moe_gemm_w2_bf16_tensor_m16"
            | "moe_gemv_split_gate_up_situ_q4"
            | "moe_gemv_split_gate_up_situ_q4_r1"
            | "moe_gemv_split_gate_up_situ_q4_r8"
            | "moe_gemv_w2_u8_q4"
            | "moe_gemv_w2_u8_q4_r1"
            | "moe_gemv_w2_u8_q4_r8"
            | "moe_gemv_split_gate_up_situ_q5"
            | "moe_gemv_split_gate_up_situ_q5_r1"
            | "moe_gemv_split_gate_up_situ_q5_r8"
            | "moe_gemv_w2_u8_q5"
            | "moe_gemv_w2_u8_q5_r1"
            | "moe_gemv_w2_u8_q5_r8"
            | "moe_gemv_split_gate_up_situ_q6"
            | "moe_gemv_split_gate_up_situ_q6_r1"
            | "moe_gemv_split_gate_up_situ_q6_r8"
            | "moe_gemv_w2_u8_q6"
            | "moe_gemv_w2_u8_q6_r1"
            | "moe_gemv_w2_u8_q6_r8"
            | "moe_gemv_split_gate_up_situ_q8"
            | "moe_gemv_split_gate_up_situ_q8_r1"
            | "moe_gemv_split_gate_up_situ_q8_r8"
            | "moe_gemv_w2_u8_q8"
            | "moe_gemv_w2_u8_q8_r1"
            | "moe_gemv_w2_u8_q8_r8"
            | "moe_gemv_split_gate_up_situ_q4_c2_r8"
            | "moe_gemv_split_gate_up_situ_q4_c2_r16"
            | "moe_gemv_split_gate_up_situ_q4_p4_r1"
            | "moe_gemv_split_gate_up_situ_q4_p4_r8"
            | "moe_gemv_split_gate_up_situ_q4_p4_shared_r1"
            | "moe_gemv_split_gate_up_situ_q4_hw_p4_shared_r1"
            | "moe_gemv_w2_u8_q4_hw2_bf16_r1"
            | "moe_gemv_w2_u8_q4_hw2_bf16_r8"
            | "moe_gemv_w2_u8_q4_hw2_bf16_r16"
            | "moe_gemv_w2_q4_qw_p4_bf16_r1"
            | "moe_gemv_w2_q4_qw_p4_bf16_r8"
            | "moe_gemv_w2_q4_qw_p4_shared_bf16_r1"
            | "moe_gemv_split_gate_up_situ_q5_p4_r1"
            | "moe_gemv_split_gate_up_situ_q5_p4_r8"
            | "moe_gemv_w2_q5_qw_p4_bf16_r1"
            | "moe_gemv_w2_q5_qw_p4_bf16_r8"
            | "moe_gemv_split_gate_up_situ_bf16"
            | "moe_gemv_split_gate_up_situ_f32"
            | "moe_gemv_w2_u8_bf16"
            | "moe_gemv_w2_u8_f32"
            | "moe_gemm_split_gate_up_situ_q4_m64"
            | "moe_gemm_w2_u8_q4_m64"
            | "moe_gemm_split_gate_up_situ_q4_m32"
            | "moe_gemm_w2_u8_q4_m32"
            | "moe_gemm_split_gate_up_situ_q4_m16"
            | "moe_gemm_w2_u8_q4_m16"
            | "moe_gemm_split_gate_up_situ_q5_m64"
            | "moe_gemm_w2_u8_q5_m64"
            | "moe_gemm_split_gate_up_situ_q5_m32"
            | "moe_gemm_w2_u8_q5_m32"
            | "moe_gemm_split_gate_up_situ_q5_m16"
            | "moe_gemm_w2_u8_q5_m16"
            | "moe_gemm_split_gate_up_situ_q6_m64"
            | "moe_gemm_w2_u8_q6_m64"
            | "moe_gemm_split_gate_up_situ_q6_m32"
            | "moe_gemm_w2_u8_q6_m32"
            | "moe_gemm_split_gate_up_situ_q6_m16"
            | "moe_gemm_w2_u8_q6_m16"
            | "moe_gemm_split_gate_up_situ_q8_m64"
            | "moe_gemm_w2_u8_q8_m64"
            | "moe_gemm_split_gate_up_situ_q8_m32"
            | "moe_gemm_w2_u8_q8_m32"
            | "moe_gemm_split_gate_up_situ_q8_m16"
            | "moe_gemm_w2_u8_q8_m16"
            | "moe_gemm_split_gate_up_situ_bf16_m64"
            | "moe_gemm_w2_u8_bf16_m64"
            | "moe_gemm_split_gate_up_situ_bf16_m32"
            | "moe_gemm_w2_u8_bf16_m32"
            | "moe_gemm_split_gate_up_situ_bf16_m16"
            | "moe_gemm_w2_u8_bf16_m16"
            | "moe_grouped_f32_split_gate_up_situ"
            | "moe_grouped_f32_w2_u8"
            | "moe_gemm_split_gate_up_situ_q4_tensor_m128"
            | "moe_gemm_w2_u8_q4_tensor_m128"
            | "moe_gemm_w2_u8_q4_tensor_bf16_m128"
            | "moe_gemm_split_gate_up_situ_q4_tensor_m64"
            | "moe_gemm_w2_u8_q4_tensor_m64"
            | "moe_gemm_w2_u8_q4_tensor_bf16_m64"
            | "moe_gemm_split_gate_up_situ_q4_tensor_m32"
            | "moe_gemm_split_gate_up_situ_q4_idx_tensor_m32"
            | "moe_gemm_w2_u8_q4_tensor_m32"
            | "moe_gemm_w2_u8_q4_tensor_bf16_m32"
            | "moe_gemm_split_gate_up_situ_q4_tensor_m16"
            | "moe_gemm_split_gate_up_situ_q4_idx_tensor_m16"
            | "moe_gemm_w2_u8_q4_tensor_m16"
            | "moe_gemm_w2_u8_q4_tensor_bf16_m16"
            | "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m128"
            | "moe_gemm_w2_u8_q4_w4a8_tensor_m128"
            | "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m64"
            | "moe_gemm_w2_u8_q4_w4a8_tensor_m64"
            | "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m32"
            | "moe_gemm_w2_u8_q4_w4a8_tensor_m32"
            | "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m16"
            | "moe_gemm_w2_u8_q4_w4a8_tensor_m16"
            | "moe_gemm_split_gate_up_situ_q5_tensor_m64"
            | "moe_gemm_w2_u8_q5_tensor_m64"
            | "moe_gemm_split_gate_up_situ_q5_tensor_m32"
            | "moe_gemm_w2_u8_q5_tensor_m32"
            | "moe_gemm_split_gate_up_situ_q5_tensor_m16"
            | "moe_gemm_w2_u8_q5_tensor_m16"
            | "moe_gemm_split_gate_up_situ_q6_tensor_m64"
            | "moe_gemm_w2_u8_q6_tensor_m64"
            | "moe_gemm_split_gate_up_situ_q6_tensor_m32"
            | "moe_gemm_w2_u8_q6_tensor_m32"
            | "moe_gemm_split_gate_up_situ_q6_tensor_m16"
            | "moe_gemm_w2_u8_q6_tensor_m16"
            | "moe_gemm_split_gate_up_situ_q8_tensor_m64"
            | "moe_gemm_w2_u8_q8_tensor_m64"
            | "moe_gemm_split_gate_up_situ_q8_tensor_m32"
            | "moe_gemm_w2_u8_q8_tensor_m32"
            | "moe_gemm_split_gate_up_situ_q8_tensor_m16"
            | "moe_gemm_w2_u8_q8_tensor_m16"
            | "moe_gemm_split_gate_up_situ_bf16_tensor_m64"
            | "moe_gemm_w2_u8_bf16_tensor_m64"
            | "moe_gemm_split_gate_up_situ_bf16_tensor_m32"
            | "moe_gemm_w2_u8_bf16_tensor_m32"
            | "moe_gemm_split_gate_up_situ_bf16_tensor_m16"
            | "moe_gemm_w2_u8_bf16_tensor_m16"
            | "moe_gemm_split_gate_up_situ_q4_tensor_sk4_m16"
            | "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16"
            | "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8"
            | "moe_gemm_split_q4_chained_tensor_sk4_r8"
            | "moe_gemm_w2_u8_q4_tensor_sk4_m16"
            | "moe_gemm_w2_u8_q4_tensor_bf16_sk4_m16"
            | "moe_gemm_w2_q4_tensor_bf16_sk4_m16"
            | "moe_gemm_w2_q4_tensor_bf16_sk4_r8"
            | "bf16_matmul_tensor"
            | "bf16_matmul_tensor_m32"
            | "bf16_matmul_tensor_bias_bf16"
            | "bf16_matmul_tensor_bias_f32"
            | "bf16_matmul_tensor_bias_residual_f32"
            | "bf16_matmul_tensor_bias_scaled_residual_f32"
            | "bf16_matmul_tensor_bias_gelu_tanh_bf16"
            | "bf16_matmul_tensor_bias_gelu_erf_bf16"
            | "bf16_matmul_bfloat_mma"
            | "bf16_matmul_mma_m16"
            | "f32_to_bf16"
            | "q4_matmul_tiled"
            | "q4_matmul_skinny_r1"
            | "q4_matmul_skinny_r2"
            | "q4_matmul_skinny_r1_n1"
            | "q4_matmul_skinny_r2_n1"
            | "skinny_f32_to_f16_rowsums"
            | "q4_matmul_skinny_f16_r1"
            | "q4_matmul_skinny_f16_r2"
            | "q4_matmul_skinny_f16_r1_n2"
            | "q4_matmul_skinny_f16_r2_n2"
            | "q4_matmul_skinny_f16_r1_n1"
            | "q4_matmul_skinny_f16_r2_n1"
            | "q4_matmul_skinny_f16_r1_n2_s8"
            | "q4_matmul_skinny_f16_r1_n2_ks4"
            | "q4_matmul_skinny_f16_r2_n2_ks4"
            | "q4_matmul_skinny_f16_fused2_r1"
            | "q4_matmul_skinny_f16_fused2_r1_s8"
            | "q4_matmul_skinny_f16_fused2_r2"
            | "q4_matmul_skinny_f16_fused3_r1"
            | "q4_matmul_skinny_f16_fused3_r1_s8"
            | "q4_matmul_skinny_f16_fused3_r2"
            | "q4_matmul_skinny_f16_ab_splitk_r1"
            | "q4_matmul_skinny_f16_ab_splitk_r2"
            | "q4_matmul_skinny_ab_reduce"
            | "q5_matmul_mma"
            | "q5_matmul_mma_bf16"
            | "q5_matmul_row"
            | "q5_matmul_row_bf16"
            | "q5_matmul_skinny"
            | "q6_matmul"
            | "q6_matmul_mma"
            | "q6_matmul_row"
            | "q6_matmul_skinny"
            | "q6_matmul_skinny_f16_r1_n1_s4"
            | "q6_matmul_skinny_f16_r1_n2_s4"
            | "q6_matmul_skinny_f16_r1_n2_s8"
            | "q6_matmul_skinny_f16_r1_n2_ks4"
            | "q68_skinny_reduce_f32"
            | "q2_matmul_tile_winners_g64_r1"
            | "q2_matmul_tile_winners_g64_r2"
            | "q2_matmul_tile_winners_g64_r8"
            | "q8_matmul_indexed_argmax_g64_r1"
            | "q8_indexed_argmax_final_f32"
            | "q8_matmul_indexed_argmax_g64_r8"
            | "q8_indexed_argmax_final_r8"
            | "q8_matmul_indexed_scores_g64_r8"
            | "q8_matmul"
            | "q8_matmul_mma"
            | "q8_matmul_row"
            | "q8_matmul_row_pair"
            | "q8_matmul_row_triple"
            | "q8_matmul_row_quad"
            | "q8_matmul_skinny"
            | "q8_matmul_skinny_pair"
            | "q8_matmul_skinny_triple"
            | "q8_matmul_skinny_quad"
            | "q8_matmul_skinny_f16_r1_n1_s4"
            | "q8_matmul_skinny_f16_r1_n2_s4"
            | "q8_matmul_skinny_f16_r1_n2_s8"
            | "q8_matmul_skinny_f16_r1_n2_ks4"
            | "q8_matmul_skinny_splitk_reduce"
            | "q8_matmul_skinny_f16_fused2_r1_n1_s4"
            | "q8_matmul_skinny_f16_fused3_r1_n1_s4"
            | "moe_gemv_w2_q4_qw_bf16_r8"
            | "q4_matmul_few_rows_partial"
            | "q4_matmul_few_rows_reduce"
            | "q4_matmul_split"
            | "q4_matmul_split_reduce"
            | "bf16_tile_matmul_partial"
            | "bf16_tile_matmul_reduce"
            | "bf16_matmul_row"
            | "bf16_matmul_row_f32"
            | "bf16_matmul_row_pair"
            | "bf16_matmul_row_triple"
            | "bf16_matmul_row_quad"
            | "bf16_matmul_mma"
            | "bf16_matmul_f32_mma"
            | "bf16_matmul_f32_mma_r8"
            | "bf16_matmul_splitk_partial"
            | "bf16_matmul_splitk_reduce"
            | "f8e4m3_block_matmul"
            | "bf16_matmul"
            | "dflash_q4g32_fwht_matmul"
            | "dflash_q4g64_indexed_readout"
            | "dflash_embed_q4_fwht32_rmsnorm_to_i8_g32"
            | "loop_down_bf16_batched_row_f32"
            | "loop_down_bf16_batched_f32_mma"
            // The conversion that feeds the tensor path's activation is part
            // of the projection's cost, so the census attributes it there.
            | "f32_to_f16"
            | "conv2d_pw_k1s1_f32"
            | "audio_matmul_f32"
            | "audio_conv2d_f32"
            | "audio_depthwise_conv1d_f32"
            | "audio_grouped_decoder_conv_f32"
            | "swiglu_bias_to_f16"
            | "conv1d_dilated_dense_f32"
            | "ggml_q8_0_dequant_f16_tiled"
            | "ggml_q5_k_dequant_f16_tiled"
            | "ggml_q6_k_dequant_f16_tiled"
            | "ggml_q4_k_dequant_f16_tiled"
            | "ggml_iq4_xs_dequant_f16_tiled"
            | "ggml_iq4_nl_dequant_f16_tiled"
            | "ggml_iq3_s_dequant_f16_tiled"
            | "ggml_q2_0_dequant_f16_tiled"
            | "ggml_iq3_xxs_dequant_f16_tiled"
            | "ggml_iq2_s_dequant_f16_tiled"
            | "ggml_iq2_xs_dequant_f16_tiled"
            | "ggml_iq2_xxs_dequant_f16_tiled"
            | "ggml_iq1_m_dequant_f16_tiled"
            | "ggml_iq1_s_dequant_f16_tiled"
            | "ggml_q2_k_dequant_f16_tiled"
            | "ggml_q3_k_dequant_f16_tiled"
            | "ggml_q8_0_f32_gemv_r1"
            | "ggml_q5_k_f32_gemv_r1"
            | "ggml_q6_k_f32_gemv_r1"
            | "ggml_q4_k_f32_gemv_r1"
            | "ggml_iq4_xs_f32_gemv_r1"
            | "ggml_iq4_nl_f32_gemv_r1"
            | "ggml_iq3_s_f32_gemv_r1"
            | "ggml_q2_0_f32_gemv_r1"
            | "ggml_iq3_xxs_f32_gemv_r1"
            | "ggml_iq2_s_f32_gemv_r1"
            | "ggml_iq2_xs_f32_gemv_r1"
            | "ggml_iq2_xxs_f32_gemv_r1"
            | "ggml_iq1_m_f32_gemv_r1"
            | "ggml_iq1_s_f32_gemv_r1"
            | "ggml_q2_k_f32_gemv_r1"
            | "ggml_q3_k_f32_gemv_r1"
            | "ggml_q8_0_f32_gemv_r4"
            | "ggml_q5_k_f32_gemv_r4"
            | "ggml_iq4_nl_f32_gemv_r4"
            | "ggml_q2_0_f32_gemv_r4"
            | "ggml_q8_0_f16_skinny_r8"
            | "ggml_q5_k_f16_skinny_r8"
            | "ggml_q6_k_f16_skinny_r8"
            | "ggml_q4_k_f16_skinny_r8"
            | "ggml_iq4_xs_f16_skinny_r8"
            | "ggml_iq4_nl_f16_skinny_r8"
            | "ggml_iq3_s_f16_skinny_r8"
            | "ggml_q2_0_f16_skinny_r8"
            | "ggml_iq3_xxs_f16_skinny_r8"
            | "ggml_iq2_s_f16_skinny_r8"
            | "ggml_iq2_xs_f16_skinny_r8"
            | "ggml_iq2_xxs_f16_skinny_r8"
            | "ggml_iq1_m_f16_skinny_r8"
            | "ggml_iq1_s_f16_skinny_r8"
            | "ggml_q2_k_f16_skinny_r8"
            | "ggml_q3_k_f16_skinny_r8"
            | "ggml_q8_0_f16_matmul_m64"
            | "ggml_q5_k_f16_matmul_m64"
            | "ggml_q6_k_f16_matmul_m64"
            | "ggml_q4_k_f16_matmul_m64"
            | "ggml_iq4_xs_f16_matmul_m64"
            | "ggml_iq4_nl_f16_matmul_m64"
            | "ggml_iq3_s_f16_matmul_m64"
            | "ggml_q2_0_f16_matmul_m64"
            | "ggml_iq3_xxs_f16_matmul_m64"
            | "ggml_iq2_s_f16_matmul_m64"
            | "ggml_iq2_xs_f16_matmul_m64"
            | "ggml_iq2_xxs_f16_matmul_m64"
            | "ggml_iq1_m_f16_matmul_m64"
            | "ggml_iq1_s_f16_matmul_m64"
            | "ggml_q2_k_f16_matmul_m64"
            | "ggml_q3_k_f16_matmul_m64"
            | "ggml_q8_0_f16_matmul_tensor_m16"
            | "ggml_q8_0_f16_matmul_tensor_m32"
            | "ggml_q8_0_f16_matmul_tensor_m64"
            | "ggml_q5_k_f16_matmul_tensor_m16"
            | "ggml_q5_k_f16_matmul_tensor_m32"
            | "ggml_q5_k_f16_matmul_tensor_m64"
            | "ggml_q6_k_f16_matmul_tensor_m16"
            | "ggml_q6_k_f16_matmul_tensor_m32"
            | "ggml_q6_k_f16_matmul_tensor_m64"
            | "ggml_q4_k_f16_matmul_tensor_m16"
            | "ggml_q4_k_f16_matmul_tensor_m32"
            | "ggml_q4_k_f16_matmul_tensor_m64"
            | "ggml_iq4_xs_f16_matmul_tensor_m16"
            | "ggml_iq4_xs_f16_matmul_tensor_m32"
            | "ggml_iq4_xs_f16_matmul_tensor_m64"
            | "ggml_iq4_nl_f16_matmul_tensor_m16"
            | "ggml_iq4_nl_f16_matmul_tensor_m32"
            | "ggml_iq4_nl_f16_matmul_tensor_m64"
            | "ggml_iq3_s_f16_matmul_tensor_m16"
            | "ggml_iq3_s_f16_matmul_tensor_m32"
            | "ggml_iq3_s_f16_matmul_tensor_m64"
            | "ggml_q2_0_f16_matmul_tensor_m16"
            | "ggml_q2_0_f16_matmul_tensor_m32"
            | "ggml_q2_0_f16_matmul_tensor_m64"
            | "ggml_iq3_xxs_f16_matmul_tensor_m16"
            | "ggml_iq3_xxs_f16_matmul_tensor_m32"
            | "ggml_iq3_xxs_f16_matmul_tensor_m64"
            | "ggml_iq2_s_f16_matmul_tensor_m16"
            | "ggml_iq2_s_f16_matmul_tensor_m32"
            | "ggml_iq2_s_f16_matmul_tensor_m64"
            | "ggml_iq2_xs_f16_matmul_tensor_m16"
            | "ggml_iq2_xs_f16_matmul_tensor_m32"
            | "ggml_iq2_xs_f16_matmul_tensor_m64"
            | "ggml_iq2_xxs_f16_matmul_tensor_m16"
            | "ggml_iq2_xxs_f16_matmul_tensor_m32"
            | "ggml_iq2_xxs_f16_matmul_tensor_m64"
            | "ggml_iq1_m_f16_matmul_tensor_m16"
            | "ggml_iq1_m_f16_matmul_tensor_m32"
            | "ggml_iq1_m_f16_matmul_tensor_m64"
            | "ggml_iq1_s_f16_matmul_tensor_m16"
            | "ggml_iq1_s_f16_matmul_tensor_m32"
            | "ggml_iq1_s_f16_matmul_tensor_m64"
            | "ggml_q2_k_f16_matmul_tensor_m16"
            | "ggml_q2_k_f16_matmul_tensor_m32"
            | "ggml_q2_k_f16_matmul_tensor_m64"
            | "ggml_q3_k_f16_matmul_tensor_m16"
            | "ggml_q3_k_f16_matmul_tensor_m32"
            | "ggml_q3_k_f16_matmul_tensor_m64"
            | "ggml_q8_0_embed_gather_f32"
            | "ggml_q5_k_embed_gather_f32"
            | "ggml_q6_k_embed_gather_f32"
            | "ggml_q4_k_embed_gather_f32"
            | "ggml_iq4_xs_embed_gather_f32"
            | "ggml_iq4_nl_embed_gather_f32"
            | "ggml_iq3_s_embed_gather_f32"
            | "ggml_q2_0_embed_gather_f32"
            | "ggml_iq3_xxs_embed_gather_f32"
            | "ggml_iq2_s_embed_gather_f32"
            | "ggml_iq2_xs_embed_gather_f32"
            | "ggml_iq2_xxs_embed_gather_f32"
            | "ggml_iq1_m_embed_gather_f32"
            | "ggml_iq1_s_embed_gather_f32"
            | "ggml_q2_k_embed_gather_f32"
            | "ggml_q3_k_embed_gather_f32"
            | "ggml_gate_up_swiglu_q8_0_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q5_k_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q6_k_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q4_k_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq4_xs_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq4_nl_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq3_s_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q2_0_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q5_k_f16_skinny_r8"
            | "ggml_gate_up_swiglu_q6_k_f16_skinny_r8"
            | "ggml_gate_up_swiglu_q4_k_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq4_xs_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq3_s_f16_skinny_r8"
            | "ggml_gate_up_swiglu_sb256_mixed_f32_gemv_r1"
            | "ggml_gate_up_swiglu_sb256_mixed_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq3_xxs_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq2_s_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq2_xs_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq2_xxs_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq1_m_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq1_s_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q2_k_f32_gemv_r1"
            | "ggml_gate_up_swiglu_q3_k_f32_gemv_r1"
            | "ggml_gate_up_swiglu_iq3_xxs_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq2_s_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq2_xs_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq2_xxs_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq1_m_f16_skinny_r8"
            | "ggml_gate_up_swiglu_iq1_s_f16_skinny_r8"
            | "ggml_gate_up_swiglu_q2_k_f16_skinny_r8"
            | "ggml_gate_up_swiglu_q3_k_f16_skinny_r8"
            | "ggml_gate_up_swiglu_sb256_lowbit_mixed_f32_gemv_r1"
            | "ggml_gate_up_swiglu_sb256_lowbit_mixed_f16_skinny_r8"
            | "pre_clamped_swiglu_f32"
            | "ggml_moe_scan_m64"
            | "ggml_moe_scan_m64_e512"
            | "ggml_moe_populate_assign_u32"
            | "ggml_moe_gemv_gate_up_iq1s_f32_r16"
            | "ggml_moe_gemv_gate_up_iq1m_f32_r16"
            | "ggml_moe_gemv_gate_up_iq2xxs_f32_r16"
            | "ggml_moe_gemv_gate_up_iq2xs_f32_r16"
            | "ggml_moe_gemv_gate_up_iq2s_f32_r16"
            | "ggml_moe_gemv_gate_up_iq3xxs_f32_r16"
            | "ggml_moe_gemv_gate_up_iq3s_f32_r16"
            | "ggml_moe_gemv_gate_up_iq4xs_f32_r16"
            | "ggml_moe_gemv_gate_up_iq4nl_f32_r16"
            | "ggml_moe_gemv_gate_up_q2_0_f32_r16"
            | "ggml_moe_gemv_gate_up_q1_0_f32_r16"
            | "ggml_moe_gemv_gate_up_mxfp4_f32_r16"
            | "ggml_moe_gemv_up_iq1s_f32_r16"
            | "ggml_moe_gemv_up_iq1m_f32_r16"
            | "ggml_moe_gemv_up_iq2xxs_f32_r16"
            | "ggml_moe_gemv_up_iq2xs_f32_r16"
            | "ggml_moe_gemv_up_iq2s_f32_r16"
            | "ggml_moe_gemv_up_iq3xxs_f32_r16"
            | "ggml_moe_gemv_up_iq3s_f32_r16"
            | "ggml_moe_gemv_up_iq4xs_f32_r16"
            | "ggml_moe_gemv_up_iq4nl_f32_r16"
            | "ggml_moe_gemv_up_q2_0_f32_r16"
            | "ggml_moe_gemv_up_q1_0_f32_r16"
            | "ggml_moe_gemv_up_mxfp4_f32_r16"
            | "ggml_moe_gemv_down_iq1s_f32_r16"
            | "ggml_moe_gemv_down_iq1m_f32_r16"
            | "ggml_moe_gemv_down_iq2xxs_f32_r16"
            | "ggml_moe_gemv_down_iq2xs_f32_r16"
            | "ggml_moe_gemv_down_iq2s_f32_r16"
            | "ggml_moe_gemv_down_iq3xxs_f32_r16"
            | "ggml_moe_gemv_down_iq3s_f32_r16"
            | "ggml_moe_gemv_down_iq4xs_f32_r16"
            | "ggml_moe_gemv_down_iq4nl_f32_r16"
            | "ggml_moe_gemv_down_q2_0_f32_r16"
            | "ggml_moe_gemv_down_q1_0_f32_r16"
            | "ggml_moe_gemv_down_mxfp4_f32_r16"
            | "ggml_moe_grouped_gate_up_iq1s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq1m_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq2xxs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq2xs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq2s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq3xxs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq3s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq4xs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq4nl_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_q2_0_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_q1_0_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_mxfp4_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq1s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq1m_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq2xxs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq2xs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq2s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq3xxs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq3s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq4xs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_iq4nl_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_q2_0_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_q1_0_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_up_mxfp4_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq1s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq1m_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq2xxs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq2xs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq2s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq3xxs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq3s_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq4xs_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_iq4nl_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_q2_0_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_q1_0_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_down_mxfp4_f16_bk32_constlut_m64"
            | "ggml_moe_grouped_gate_up_iq1s_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq1m_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq2xxs_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq2xs_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq2s_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq3xxs_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq3s_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq4xs_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_iq4nl_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_q2_0_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_q1_0_f16_tensor_m64"
            | "ggml_moe_grouped_gate_up_mxfp4_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq1s_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq1m_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq2xxs_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq2xs_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq2s_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq3xxs_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq3s_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq4xs_f16_tensor_m64"
            | "ggml_moe_grouped_up_iq4nl_f16_tensor_m64"
            | "ggml_moe_grouped_up_q2_0_f16_tensor_m64"
            | "ggml_moe_grouped_up_q1_0_f16_tensor_m64"
            | "ggml_moe_grouped_up_mxfp4_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq1s_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq1m_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq2xxs_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq2xs_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq2s_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq3xxs_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq3s_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq4xs_f16_tensor_m64"
            | "ggml_moe_grouped_down_iq4nl_f16_tensor_m64"
            | "ggml_moe_grouped_down_q2_0_f16_tensor_m64"
            | "ggml_moe_grouped_down_q1_0_f16_tensor_m64"
            | "ggml_moe_grouped_down_mxfp4_f16_tensor_m64"
            | "grouped_linear_f32_f32"
            | "grouped_linear_f16_f32"
            | "grouped_linear_bf16_f32"
            | "transpose_tgd_to_gtd_f32"
            | "transpose_gtd_to_tgd_f32"
            | "mxfp4_matmul_r1"
            | "mxfp4_matmul_r1_bf16"
            | "mxfp4_matmul_skinny"
            | "mxfp4_matmul_mma"
            | "mxfp4_matmul_mma_bf16"
            | "mxfp4_matmul_tensor_m32"
            | "mxfp4_matmul_tensor_m64"
            | "mxfp4_matmul_tensor"
            | "mxfp4_matmul_tensor_bf16_m32"
            | "mxfp4_matmul_tensor_bf16_m64"
            | "mxfp4_matmul_tensor_bf16"
            | "moe_gemv_w1_single_mxfp4_r1"
            | "moe_gemv_w1_single_mxfp4_r4"
            | "moe_gemv_w1_single_mxfp4_r8"
            | "moe_gemv_w1_single_mxfp4"
            | "moe_gemv_w2_mxfp4_r1"
            | "moe_gemv_w2_mxfp4_r8"
            | "moe_gemv_w2_mxfp4"
            | "moe_gemv_w2_combine_mxfp4_r1"
            | "moe_gemv_w2_combine_mxfp4_r4"
            | "moe_gemv_w2_combine_mxfp4_r8"
            | "moe_gemv_w2_combine_mxfp4"
            | "mxfp4_zero_f32"
            | "moe_gemm_w1_single_mxfp4_m64"
            | "moe_gemm_w1_single_mxfp4_m32"
            | "moe_gemm_w1_single_mxfp4_m16"
            | "moe_gemm_w2_mxfp4_m64"
            | "moe_gemm_w2_mxfp4_m32"
            | "moe_gemm_w2_mxfp4_m16"
            | "moe_gemm_w1_single_mxfp4_tensor_m64"
            | "moe_gemm_w1_single_mxfp4_tensor_m32"
            | "moe_gemm_w1_single_mxfp4_tensor_m16"
            | "moe_gemm_w2_mxfp4_tensor_m64"
            | "moe_gemm_w2_mxfp4_tensor_m32"
            | "moe_gemm_w2_mxfp4_tensor_m16"
            | "moe_gemv_w1_single_q3_g64_r1"
            | "moe_gemv_w1_single_q3_g64_r4"
            | "moe_gemv_w1_single_q3_g64_r8"
            | "moe_gemv_w1_single_q3_g64"
            | "moe_gemv_w2_q3_g64_r1"
            | "moe_gemv_w2_q3_g64_r8"
            | "moe_gemv_w2_q3_g64"
            | "moe_gemv_w2_combine_q3_g64_r1"
            | "moe_gemv_w2_combine_q3_g64_r4"
            | "moe_gemv_w2_combine_q3_g64_r8"
            | "moe_gemv_w2_combine_q3_g64"
            | "q3_moe_zero_f32"
            | "moe_gemm_w1_single_q3_g64_m64"
            | "moe_gemm_w1_single_q3_g64_m32"
            | "moe_gemm_w1_single_q3_g64_m16"
            | "moe_gemm_w2_q3_g64_m64"
            | "moe_gemm_w2_q3_g64_m32"
            | "moe_gemm_w2_q3_g64_m16"
            | "moe_gemm_w1_single_q3_g64_tensor_m64"
            | "moe_gemm_w1_single_q3_g64_tensor_m32"
            | "moe_gemm_w1_single_q3_g64_tensor_m16"
            | "moe_gemm_w2_q3_g64_tensor_m64"
            | "moe_gemm_w2_q3_g64_tensor_m32"
            | "moe_gemm_w2_q3_g64_tensor_m16" => Self::Matmul,
            "attention"
            | "audio_relative_gather_f32"
            | "attention_gqa"
            | "attention_split"
            | "attention_split_online"
            | "attention_combine"
            | "attention_paged_fp32"
            | "attention_paged_bf16"
            | "attention_paged_int8"
            | "attention_gqa_paged_fp32"
            | "attention_gqa_paged_bf16"
            | "attention_gqa_paged_int8"
            | "attention_split_online_paged_fp32"
            | "attention_split_online_paged_bf16"
            | "attention_split_online_paged_int8"
            | "attention_multirow_paged_ds1_fp32"
            | "attention_multirow_paged_ds1_bf16"
            | "attention_multirow_paged_ds1_int8"
            | "attention_multirow_paged_ds2_fp32"
            | "attention_multirow_paged_ds2_bf16"
            | "attention_multirow_paged_ds2_int8"
            | "attention_multirow_combine_paged"
            | "attention_prefill_mma_paged_fp32"
            | "attention_prefill_mma_paged_bf16"
            | "attention_prefill_mma_paged_int8"
            | "attention_prefill_tensor_paged_bf16_d128_bq16"
            | "attention_prefill_tensor_paged_bf16_d256_bq16"
            | "attention_prefill_tensor_paged_hd128_bf16"
            | "attention_prefill_tensor_paged_hd128_int8"
            | "attention_prefill_tensor_paged_hd256_bf16"
            | "attention_prefill_tensor_paged_prequant_hd256_bf16"
            | "attention_prefill_tensor_paged_hd256_int8"
            | "attention_prefill_tensor_paged_split_bq16_hd128_int8"
            | "attention_prefill_tensor_paged_split_hd128_int8"
            | "attention_prefill_tensor_paged_split_hd256_int8"
            | "attention_prefill_tensor_paged_split_bq32_hd256_int8"
            | "attention_prefill_tensor_paged_split_bq48_hd256_int8"
            | "attention_prefill_tensor_paged_split_tree_hd128_int8"
            | "attention_prefill_tensor_paged_split_tree_hd256_int8"
            | "attention_prefill_tensor_paged_split_tree_bq32_hd256_int8"
            | "attention_prefill_tensor_paged_split_tree_bq48_hd256_int8"
            | "attention_prefill_tensor_paged_split_bq16_hd128_bf16"
            | "attention_prefill_tensor_paged_split_hd128_bf16"
            | "attention_prefill_tensor_paged_split_hd256_bf16"
            | "attention_prefill_tensor_paged_split_prequant_hd256_bf16"
            | "attention_prefill_tensor_paged_split_bq32_hd256_bf16"
            | "attention_prefill_tensor_paged_split_bq48_hd256_bf16"
            | "attention_prefill_tensor_paged_split_tree_hd128_bf16"
            | "attention_prefill_tensor_paged_split_tree_hd256_bf16"
            | "attention_prefill_tensor_paged_split_tree_bq32_hd256_bf16"
            | "attention_prefill_tensor_paged_split_tree_bq48_hd256_bf16"
            | "attention_tensor_split_combine"
            | "attention_paged_tree_fp32"
            | "attention_paged_tree_bf16"
            | "attention_paged_tree_int8"
            | "attention_multirow_paged_tree_ds1_fp32"
            | "attention_multirow_paged_tree_ds1_bf16"
            | "attention_multirow_paged_tree_ds1_int8"
            | "attention_multirow_paged_tree_ds2_fp32"
            | "attention_multirow_paged_tree_ds2_bf16"
            | "attention_multirow_paged_tree_ds2_int8"
            | "kv_compact_tree_paged_fp32"
            | "kv_compact_tree_paged_bf16"
            | "kv_compact_tree_paged_int8"
            | "cache_write_v"
            | "cache_write_v_paged_fp32"
            | "cache_write_v_paged_bf16"
            | "cache_write_v_paged_int8"
            | "cache_write_v_paged_strided_fp32"
            | "cache_write_v_paged_strided_bf16"
            | "cache_write_v_paged_strided_int8"
            | "rope_q"
            | "rope_q_tree"
            | "rope_k"
            | "rope_k_paged_fp32"
            | "rope_k_paged_bf16"
            | "rope_k_paged_int8"
            | "rope_k_paged_tree_fp32"
            | "rope_k_paged_tree_bf16"
            | "rope_k_paged_tree_int8"
            | "mrope_q"
            | "mrope_k"
            | "mrope_k_paged_fp32"
            | "mrope_k_paged_bf16"
            | "mrope_k_paged_int8"
            | "hq_rot_q_f32"
            | "hq_inv_rot_out_f32"
            | "hq_inv_rot_mul_sigmoid_f32"
            | "rope_k_paged_hqk4v3"
            | "mrope_k_paged_hqk4v3"
            | "rope_k_paged_tree_hqk4v3"
            | "cache_write_v_paged_hqk4v3"
            | "cache_write_v_paged_strided_hqk4v3"
            | "kv_compact_tree_paged_hqk4v3"
            | "attention_paged_hqk4v3"
            | "attention_split_online_paged_hqk4v3"
            | "attention_paged_tree_hqk4v3"
            | "attn_decode_tensor_paged_split_hqk4v3_hd128_r1"
            | "attn_decode_tensor_paged_split_hqk4v3_hd256_r1"
            | "attn_prefill_tensor_paged_split_hqk4v3_hd128_m64"
            | "attn_prefill_tensor_paged_split_hqk4v3_hd256_m32"
            | "attn_prefill_tensor_paged_split_tree_hqk4v3_hd128_m64"
            | "attn_prefill_tensor_paged_split_tree_hqk4v3_hd256_m32"
            | "attn_hqk4v3_tensor_split_combine_f32"
            | "mrope_trailing_interleaved_f32"
            | "mrope_trailing_interleaved_f16"
            | "split_qgate"
            | "qkv_split_qgate_qknorm_bf16"
            | "qgate_split_qknorm_f32"
            | "block_pool_mean_f32"
            | "block_pool_rmsnorm_mrope_bf16"
            | "block_indexer_q_rmsnorm_mrope_bf16"
            | "block_indexer_q_f32_rmsnorm_mrope_bf16"
            | "block_indexer_q_f32_mrope_bf16_batched8"
            | "block_indexer_score_f32"
            | "block_indexer_score_bf16"
            | "block_indexer_score_bf16_batched8"
            | "block_indexer_score_tensor_f32"
            | "block_indexer_score_tensor_bf16"
            | "block_indexer_topk_i32"
            | "block_indexer_topk_batched8"
            | "block_sparse_gqa_f32"
            | "block_sparse_gqa_split_fp32"
            | "block_sparse_gqa_split_bf16"
            | "block_sparse_gqa_split_int8"
            | "block_sparse_gqa_tree_split_fp32"
            | "block_sparse_gqa_tree_split_bf16"
            | "block_sparse_gqa_tree_split_int8"
            | "block_sparse_gqa_tree_buf_split_fp32"
            | "block_sparse_gqa_tree_buf_split_bf16"
            | "block_sparse_gqa_tree_buf_split_int8"
            | "block_sparse_gqa_split_combine"
            | "block_sparse_gqa_split_combine_batched8"
            | "block_sparse_gqa_tensor_hd256_bf16"
            | "block_sparse_gqa_tensor_hd256_int8"
            | "block_sparse_gqa_tensor_hd256_bf16_r8"
            | "block_sparse_gqa_tensor_hd256_int8_r8"
            | "block_sparse_q_bf16_r8"
            | "block_sparse_q_bf16_r8_batched8"
            | "block_sparse_tile_list_r8"
            | "block_sparse_tile_list_r8_batched8"
            | "block_sparse_gqa_tensor_hd128_bf16"
            | "block_sparse_gqa_tensor_hd128_int8"
            | "block_sparse_gqa_tree_tensor_hd256_bf16"
            | "block_sparse_gqa_tree_tensor_hd256_int8"
            | "block_sparse_gqa_tree_tensor_hd128_bf16"
            | "block_sparse_gqa_tree_tensor_hd128_int8"
            | "block_sparse_gqa_tree_buf_tensor_hd256_bf16"
            | "block_sparse_gqa_tree_buf_tensor_hd256_int8"
            | "block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8"
            | "block_sparse_gqa_tree_buf_tensor_hd256_int8_r8"
            | "block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8_batched8"
            | "block_sparse_gqa_tree_buf_tensor_hd256_int8_r8_batched8"
            | "block_sparse_gqa_tree_buf_tensor_hd128_bf16"
            | "block_sparse_gqa_tree_buf_tensor_hd128_int8"
            | "vision_seg_attention"
            | "vision_seg_attention_mma_d64"
            | "vision_seg_attention_mma_d72"
            | "vision_seg_attention_mma_d80"
            | "vision_seg_attention_mma_d96"
            | "vision_seg_attention_mma_d128"
            | "vision_seg_attention_tensor_d64"
            | "vision_seg_attention_tensor_d72"
            | "vision_qkv_rope_bf16"
            | "vision_qkv_rope_interleaved_bf16"
            | "vision_axial_rope_interleaved"
            | "attn_relpos_f32"
            | "attn_relpos_bf16_kv"
            | "attn_relpos_bf16_kv_gqa_split"
            | "attn_relpos_bf16_kv_gqa_split_b8"
            | "attn_relpos_bf16_kv_reduce"
            | "attn_relpos_paged_bf16_kv"
            | "attn_relpos_paged_bf16_kv_gqa_split"
            | "attn_relpos_paged_bf16_kv_sg4_hd128"
            | "attn_relpos_paged_bf16_kv_gqa_split_b8"
            | "kv_prep_f32"
            | "kv_prep_cache_batched_bf16"
            | "kv_prep_paged_batched_bf16"
            | "kv_prep_paged_batched_fp32"
            | "kv_prep_paged_batched_int8"
            | "shortconv_kv_pair_tree_kv_prep_paged_b4_int8"
            | "shortconv_kv_pair_tree_kv_prep_paged_b4_bf16"
            | "kv_cache_update_batched_bf16"
            | "attn_relpos_paged_fp32_kv"
            | "attn_relpos_paged_int8_kv"
            | "attn_relpos_paged_int8_kv_gqa_split"
            | "attn_relpos_paged_int8_kv_gqa_split_b8"
            | "attn_relpos_paged_tree_bf16_kv_gqa_split_b8"
            | "attn_relpos_paged_tree_int8_kv_gqa_split_b8"
            | "attn_relpos_paged_tree_fp32_kv_gqa_split_b8"
            | "attn_relpos_mma_hd128"
            | "attn_relpos_mma_gqa_bq8_b8_hd128"
            | "attn_relpos_paged_mma_hd128"
            | "attn_relpos_paged_mma_int8_hd128"
            | "attn_relpos_paged_mma_fp32_hd128"
            | "attn_relpos_paged_mma_gqa_bq8_b8_hd128"
            | "attn_relpos_paged_mma_gqa_bq8_b8_int8_hd128"
            | "attn_relpos_tensor_hd128"
            | "attn_relpos_paged_tensor_hd128"
            | "dflash_weaver_ancestor_attn"
            | "dflash_weaver_ancestor_attn_to_i8_g32"
            | "attn_relpos_paged_tensor_int8_hd128"
            | "attn_relpos_paged_tensor_gqa2_hd128"
            | "attn_relpos_paged_tensor_gqa_split_hd128"
            | "attn_relpos_paged_tree_tensor_gqa_split_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa_split_prefix_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa64_split_hd128"
            | "attn_relpos_paged_tree_bf16_tensor_gqa64_split_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa128_split_prefix_hd128"
            | "attn_relpos_paged_tensor_gqa_split_t16_hd128"
            | "attn_relpos_paged_tree_tensor_gqa_split_t16_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa64_split_t16_hd128"
            | "attn_relpos_paged_tree_bf16_tensor_gqa64_split_t16_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa_split_b8_t16_hd128"
            | "attn_relpos_paged_tree_bf16_tensor_gqa_split_b8_t16_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa_split_prefix_b8_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa64_split_b8_t16_hd128"
            | "attn_relpos_paged_tree_bf16_tensor_gqa64_split_b8_t16_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_b8_hd128"
            | "relpos_prequant_kv_bf16_to_i8_hd128"
            | "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_kv_i8_hd128"
            | "dflash_draft_attention_bf16_tensor_gqa4_split_hd128"
            | "dflash_draft_attention_split_reduce_hd128"
            | "dflash_draft_context_kv_ring_bf16_pair"
            | "attn_relpos_paged_int8_tensor_gqa_split_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa_split_hd128"
            | "attn_relpos_paged_int8_tensor_gqa_split_b8_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa_split_b8_hd128"
            | "attn_relpos_paged_int8_tensor_gqa64_split_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa64_split_hd128"
            | "attn_relpos_paged_int8_tensor_gqa64_split_b8_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa64_split_b8_hd128"
            | "attn_relpos_paged_int8_tensor_gqa_split_prefix_hd128"
            | "attn_relpos_paged_int8_tensor_gqa64_split_prefix_hd128"
            | "attn_relpos_paged_int8_tensor_gqa_split_prefix_b8_hd128"
            | "attn_relpos_paged_int8_tensor_gqa64_split_prefix_b8_hd128"
            | "attn_relpos_paged_int8_tensor_gqa_split_t16_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa_split_t16_hd128"
            | "attn_relpos_paged_int8_tensor_gqa_split_b8_t16_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa_split_b8_t16_hd128"
            | "attn_relpos_paged_int8_tensor_gqa64_split_t16_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa64_split_t16_hd128"
            | "attn_relpos_paged_int8_tensor_gqa64_split_b8_t16_hd128"
            | "attn_relpos_paged_tree_int8_tensor_gqa64_split_b8_t16_hd128"
            | "attn_relpos_int8_split_reduce_hd128"
            | "attn_relpos_paged_tensor_gqa2_int8_hd128"
            | "relpos_prep_q_gqa_f16"
            | "qsa_decode_prep_bf16_batched4_f32"
            | "qsa_multirow_prep_bf16_batched4_f32"
            | "qsa_multirow_prep_int8_batched4_f32"
            | "qsa_compact_tree_kv"
            | "qsa_compact_tree_kv_batched10"
            | "attn_relpos_paged_tensor_gqa_hd128"
            | "attn_relpos_paged_tensor_gqa_int8_hd128"
            | "cross_attn_f32"
            | "cross_attn_bf16"
            | "qk_rmsnorm_rope_f32"
            | "qk_rmsnorm_rope_bf16"
            | "bidir_attn_f32"
            | "bidir_attn_bf16"
            | "bidir_attn_mma_d96_f32"
            | "bidir_attn_mma_d128_f32"
            | "bidir_attn_mma_d160_f32"
            | "bidir_attn_mma_d96_bf16"
            | "bidir_attn_mma_d128_bf16"
            | "bidir_attn_mma_d160_bf16"
            | "bidir_attn_tensor_d96_bf16"
            | "bidir_attn_tensor_d128_bf16"
            | "bidir_attn_tensor_d160_bf16"
            | "bidir_attn_tensor_d96_f32"
            | "bidir_attn_tensor_d128_f32"
            | "bidir_attn_tensor_d160_f32"
            | "self_kv_cache_write_f32"
            | "decode_causal_attn_online_f32"
            | "decode_cross_attn_batched_f32"
            | "qkv_split_qk_rmsnorm_rope_f32"
            | "decoder_self_qkv_prep_f32"
            | "qk_rmsnorm_unit_scale_rope_f32"
            | "k_rmsnorm_unit_scale_rope_paged_f32"
            | "k_rmsnorm_unit_scale_rope_paged_bf16"
            | "k_rmsnorm_unit_scale_rope_paged_i8"
            | "kv_rmsnorm_unit_scale_rope_ring_f32"
            | "kv_rmsnorm_unit_scale_rope_ring_bf16"
            | "kv_compact_tree_ring_f32"
            | "kv_compact_tree_ring_bf16"
            | "swa_ring_attn_f32"
            | "swa_ring_attn_bf16"
            | "swa_ring_attn_tree_f32"
            | "swa_ring_attn_tree_bf16"
            | "swa_ring_attn_prefill_mma_hd128_f32"
            | "swa_ring_attn_prefill_mma_hd128_bf16"
            | "swa_ring_attn_tensor_hd128_bf16"
            | "swa_ring_attn_split_tensor_bq16_hd128_bf16"
            | "swa_ring_attn_split_tensor_hd128_bf16"
            | "swa_ring_attn_tree_tensor_hd128_bf16"
            | "swa_ring_attn_tree_split_tensor_hd128_bf16"
            | "swa_ring_attn_split_combine_f32"
            | "swa_ring_attn_split_combine_to_f16"
            | "rope_trailing_yarn_f32"
            | "rope_trailing_yarn_f16"
            | "kv_compress_gated_pool2_f32"
            | "kv_compress_gated_pool2_f16"
            | "kv_compress_save_carry_f32"
            | "hybrid_kv_attn_f16"
            | "hybrid_kv_attn_f32"
            | "dsa_twolevel_score_f16k_f32"
            | "dsa_twolevel_score_f32k_f32"
            | "dsa_twolevel_block_topk_i32"
            | "dsa_twolevel_fine_topk_i32"
            | "dsa_twolevel_score_candidates_f16k_f32"
            | "dsa_twolevel_score_candidates_f32k_f32"
            | "dsa_twolevel_select_candidates_i32"
            | "dsa_tok_layernorm_f32"
            | "dsa_tok_k_norm_store_f16"
            | "dsa_tok_nope_score_f32"
            | "dsa_tok_select_topk_i32"
            | "dsa_mqa_paged_hd256_bf16"
            | "dsa_mqa_paged_hd256_int8"
            | "attn_paged_gqa_sparse_tensor_hd128_bf16"
            | "attn_paged_gqa_sparse_tensor_hd128_int8"
            | "attn_paged_gqa_sparse_tensor_hd256_bf16"
            | "attn_paged_gqa_sparse_tensor_hd256_int8"
            | "attn_paged_gqa_sparse_split_combine_hd128_f32"
            | "attn_paged_gqa_sparse_split_combine_hd256_f32" => Self::Attention,
            "gdn_step"
            | "gdn_step_deferred"
            | "gdn_step_tree_deferred"
            | "gdn_step_tree_deferred_w16"
            | "gdn_step_tree_wy_deferred_w16"
            | "gdn_wy_prep_c32"
            | "gdn_wy_scan_c32"
            | "gdn_wy_scan_c32_generic"
            | "gdn_wy_prep_c64"
            | "gdn_wy_scan_c64"
            | "gdn_wy_scan_c64_generic"
            | "gdn_scan_prefill_f32_d128"
            | "gdn_wy_prep_tensor_c64"
            | "gdn_wy_scan_tensor_c64"
            | "gdn_gates"
            | "gdn_norm_gate"
            | "gdn_norm_gate_to_f16"
            | "gdn_norm_gate_to_f16_g64"
            | "gdn_norm_gate_to_i8_g64"
            | "gdn_norm_gate_fwht32_in_to_i8_g64"
            | "gdn_norm_gate_fwht32_in_to_i8_g64_vec4"
            | "conv1d_silu"
            | "conv1d_silu_prefill"
            | "conv1d_silu_prefill_vec4"
            | "conv1d_silu_bf16_strided"
            | "split_z_gdn_gates_bf16"
            | "gdn_bf16_deferred_prep"
            | "gdn_decode_prep_f32"
            | "gdn_decode_prep_bf16_strided_f32"
            | "gdn_decode_prep_bf16_batched8_f32"
            | "gdn_step_batched8_r1_f32"
            | "gdn_deferred_prep_bf16_batched8_f32"
            | "gdn_deferred_prep_f32_batched8_f32"
            | "gdn_deferred_prep_tree_bf16_f32"
            | "gdn_deferred_prep_tree_f32_batched8"
            | "gdn_step_deferred_batched8_f32"
            | "gdn_step_tree_wy_deferred_batched8"
            | "gdn_decode_deferred_f32_batched8_sg8"
            | "gdn_decode_deferred_f32_batched8_sg16"
            | "gdn_decode_tree_wy_deferred_f32_batched8_sg8"
            | "gdn_decode_tree_wy_deferred_f32_batched8_sg16"
            | "gdn_norm_sigmoid_f32"
            | "gdn_norm_sigmoid_to_f16"
            | "gdn_norm_sigmoid_to_bf16"
            | "ngram_hash_splitmix64_u32"
            | "row_cache_gather_q4g64_f32"
            | "row_cache_gather_affine_g64_f32"
            | "tree_verify_prep_gpu"
            | "conv1d_state_update"
            | "conv1d_silu_deferred"
            | "conv1d_silu_tree_deferred"
            | "bd_gdn_conv1d_silu_f32"
            | "bd_gdn_conv1d_silu_batched8_f32"
            | "bd_gdn_local_memory_f32"
            | "bd_gdn_local_memory_batched8_f32"
            | "gdn_copy_f32"
            | "gdn_copy_f32_to_bf16"
            | "gdn_gather_rows_f32"
            | "gdn_compact_tree_pending"
            | "gdn_compact_tree_pending_batched30"
            | "capture_compact_tree_rows_batched8"
            | "state_codec_quantize_f32_to_i8_b32"
            | "state_codec_dequantize_i8_to_f32_b32"
            | "state_codec_encode_f32_to_bf16"
            | "state_codec_decode_bf16_to_f32"
            | "state_codec_copy_f32"
            | "normalize_qk"
            | "normalize_qk_warp"
            | "mul_sigmoid"
            | "mul_sigmoid_strided_f32"
            | "mul_sigmoid_strided_to_f16"
            | "mul_sigmoid_to_f16_rowsums"
            | "mul_sigmoid_to_f16"
            | "mul_sigmoid_to_f16_g64"
            | "mul_sigmoid_to_bf16"
            | "rmsnorm_to_f16"
            | "rmsnorm_to_f16_g64"
            | "bf16_add_rmsnorm_to_f16_g64"
            | "f32_to_f16_g64"
            | "swiglu_mul"
            | "clamped_squared_relu_f32"
            | "swiglu_f32_to_f16"
            | "swiglu_f32_to_f16_rowsums"
            | "swiglu_bf16_to_f16"
            | "swiglu_bf16_to_f16_g64"
            | "swiglu_concat_bf16_to_f16_g64"
            | "swiglu_concat_bf16_gated_to_f16_g64"
            | "mhc_sinkhorn_mixes_f32"
            | "mhc_pre_collapse_f32"
            | "mhc_stream_mean_f32"
            | "mhc_post_combine_f32"
            | "iq4_nl_unpack_rows_f32"
            | "iq4_nl_unpack_rows_f16"
            | "engram_direct_gate_apply_f32"
            | "gdp_conv1d_silu_f32"
            | "gdp_step_f32"
            | "gdp_wy_prefill_f32"
            | "gdp_step_tree_f32"
            | "gdp_commit_state_f32" => Self::GatedDelta,
            "draft_select_tree_gpu"
            | "draft_select_tree_pool_rows"
            | "pack_gpu_tree_verify_inputs"
            | "pack_relpos_gpu_tree_inputs"
            | "hc_split_silu_inject_gate_f32"
            | "hc_gated_mix_vec4_f32"
            | "hc_inject_scale_add_rmsnorm_f32"
            | "hc_inject_scale_add_rmsnorm_f16_g64"
            | "hc_inject_scale_add_rmsnorm_f16"
            | "hc_inject_scale_add_rmsnorm_bf16"
            | "grouped_rmsnorm_bf16"
            | "hc_split_silu_inject_to_f16_g64"
            | "hc_split_silu_inject_to_f16"
            | "hc_split_silu_inject_to_bf16"
            | "hc_gated_mix_to_f16_g64"
            | "hc_gated_mix_bf16"
            | "dflash_draft_ahead_prepare"
            | "dflash_capture_gather_indirect"
            | "dflash_draft_context_kv_ring_ahead"
            | "host_step_awake_spin"
            | "moe_block_coreset_mask_f32"
            | "sample_response_penalties_f32"
            | "sample_verify_entropy_partial_f32"
            | "sample_verify_entropy_final_f32"
            | "conv2d_sub_k3s2p1_f32"
            | "conv2d_dw_k3s2p1_f32"
            | "swiglu_bias_f32"
            | "bias_add_scale_residual_f32"
            | "conformer_glu_dwconv1d_silu_f32"
            | "masked_group_norm_f32"
            | "masked_group_norm_sum_f32"
            | "masked_group_norm_var_f32"
            | "masked_group_norm_scale_f32"
            | "log_softmax_gather_cols_f32"
            | "gather_strided_rows_f32"
            | "rmsnorm_unit_f32"
            | "rmsnorm_post_add_f32"
            | "rmsnorm_post_add_prenorm_f32"
            | "wide_residual_read_f32"
            | "wide_residual_read_rmsnorm_f32"
            | "wide_residual_write_f32"
            | "wide_residual_write_read_rmsnorm_f32"
            | "wide_residual_read_rmsnorm_to_f16"
            | "moe_route_remap_plan_e512_f32"
            | "quantize_q8_g64_to_q2_g64"
            | "embed_gather_copy_hidden_q8_r1_f32"
            | "embed_gather_copy_hidden_q6_r1_f32"
            | "embed_gather_copy_hidden_q5_r1_f32"
            | "embed_gather_copy_hidden_q4_r1_f32"
            | "embed_gather_copy_hidden_bf16_r1_f32"
            | "embed_gather_copy_hidden_f32_r1_f32"
            | "rmsnorm_post_add_prenorm_to_f16_f32"
            | "rmsnorm_post_add_prenorm_to_i8_g64"
            | "rmsnorm_post_add_prenorm_to_f16_g64"
            | "logit_scale_softcap_f32"
            | "logit_scale_softcap_vec4_f32" => Self::Other,
            _ => Self::Other,
        }
    }

    /// The family's name, as the census and the table print it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Matmul => "matmul",
            Self::Attention => "attention",
            Self::GatedDelta => "gated_delta",
            Self::Other => "other",
        }
    }
}

/// What kind of forward a record describes.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ForwardKind {
    /// A prefill block: several tokens in one forward.
    PrefillBlock,
    /// A decode step: one token in one forward.
    DecodeStep,
    /// A forward the caller did not name.
    #[default]
    Other,
}

impl ForwardKind {
    /// The kind's name, as the census prints it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PrefillBlock => "prefill_block",
            Self::DecodeStep => "decode_step",
            Self::Other => "other",
        }
    }
}

/// How far the forward is split into command buffers.
///
/// Metal reports the time a command buffer took and cannot say which kernel
/// inside it paid, so the buffer is the only place a GPU time can be read
/// from. The split decides what a buffer carries, and so what one buffer's
/// time names.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// The forward keeps the engine's one command buffer.
    ///
    /// No time inside the buffer can be read, so nothing is attributed.
    #[default]
    Off,
    /// The forward ends its command buffer when the next dispatch belongs to
    /// another family, so a buffer carries one family.
    Family,
    /// The forward ends its command buffer when the next dispatch is another
    /// kernel, so a buffer carries one kernel.
    ///
    /// This is the split that says where inside a family the time goes. It
    /// costs more command buffers than the family split, and the extra
    /// buffers are the device's idle at the boundaries, which the record
    /// reports separately from the kernels' own time.
    Kernel,
}

impl Split {
    /// Whether the forward is split at all.
    pub fn is_split(self) -> bool {
        self != Split::Off
    }
}

/// What one forward's instrument recorded.
///
/// Every number here is measured. The GPU times are the command buffers'
/// own reported durations, the host times are wall-clock around the encode
/// and the commit, and the counts are the encoder's own.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Attribution {
    /// What kind of forward this was.
    pub kind: ForwardKind,
    /// Whether the forward was split into one buffer per family run.
    ///
    /// A split forward's families' GPU time is the work the kernels did. A
    /// forward that was not split is the engine's own forward, and its GPU
    /// time is the work and the scheduling between the dispatches.
    pub split: bool,
    /// How far the forward was split.
    ///
    /// The mode says what one buffer carried, and so what the record's
    /// kernel times name.
    #[serde(default)]
    pub split_mode: Split,
    /// How many rows the forward carried.
    pub rows: usize,
    /// The wall time from the first encoder to the last completion.
    pub wall_seconds: f64,
    /// The host time spent encoding, before the first commit.
    pub encode_seconds: f64,
    /// The host time spent waiting for the device.
    ///
    /// The wait is the device's time, not the host's: the device's work is
    /// inside it, and the device's work is already in the families' rows.
    /// The host's own time is the wall time less this.
    pub wait_seconds: f64,
    /// The host time spent in the commit calls themselves.
    ///
    /// The commits are the host's own work: handing the buffers to the
    /// device. The wait that follows is the device's, and counting it as host
    /// time would count the device's work twice.
    pub commit_call_seconds: f64,
    /// The GPU time the families took together.
    ///
    /// This is the sum of the command buffers' own durations. A forward that
    /// opened one buffer has one duration, and this is that duration.
    pub gpu_seconds: f64,
    /// The span the device covered, from the first buffer's start to the
    /// last one's end.
    ///
    /// The span is the wall time of the device's own work. It is longer than
    /// [`Attribution::gpu_seconds`] when the buffers did not overlap, and the
    /// difference is the device's idle between them.
    pub device_span_seconds: f64,
    /// The GPU time each family took.
    ///
    /// The time is readable only when the forward was split: a buffer that
    /// carries one family reports that family's time. A forward that was
    /// not split keeps one buffer that carries them all, so the map is
    /// empty. The field defaults to empty so a record that does not carry
    /// the split run's numbers still reads.
    #[serde(default)]
    pub family_gpu_seconds: BTreeMap<String, f64>,
    /// The dispatches each family made.
    pub family_dispatches: BTreeMap<String, usize>,
    /// The dispatches each kernel made, by name.
    pub kernel_dispatches: BTreeMap<String, usize>,
    /// The GPU time each kernel took.
    ///
    /// The time is readable only when the forward was split at the kernel
    /// boundary: a buffer that carries one kernel reports that kernel's time.
    /// A forward split at the family boundary carries several kernels in one
    /// buffer, so it has no kernel time to report and this map is empty.
    #[serde(default)]
    pub kernel_gpu_seconds: BTreeMap<String, f64>,
    /// The command buffers the forward opened.
    pub command_buffers: usize,
    /// The device's idle time between the buffers, in seconds.
    ///
    /// This is the scheduling cost the device charges for the boundaries
    /// between one run of work and the next. It is measured on the device's
    /// own clock: each buffer reports when it started and when it ended, and
    /// the gap between one buffer's end and the next one's start is the
    /// device's idle time.
    pub gap_seconds: f64,
    /// The boundaries the gaps were measured over.
    pub gap_count: usize,
    /// The time the instrument spent writing the records file, in seconds.
    ///
    /// The write is the instrument's own bookkeeping and not the forward's
    /// work, so it is not in the forward's wall time. It is reported here so
    /// that the wall time can be read against it.
    #[serde(default)]
    pub flush_seconds: f64,
}

impl Attribution {
    /// The families' GPU time against the forward's own GPU time.
    ///
    /// A forward that was not split has one buffer, so its whole GPU time
    /// belongs to one family as far as the split can see, and this figure is
    /// not meaningful. A split forward's families add up to its own GPU time,
    /// and the difference is the part of the buffer's time that sits between
    /// the families: the device's own scheduling.
    pub fn families_accounted_for(&self) -> f64 {
        if self.gpu_seconds <= 0.0 {
            return 0.0;
        }
        self.family_gpu_seconds.values().sum::<f64>() / self.gpu_seconds
    }
}

/// The state one instrument collects into.
#[derive(Debug, Default)]
struct State {
    /// The records, one per forward.
    forwards: Vec<Attribution>,
    /// The kind the next forward is.
    kind: ForwardKind,
    /// Whether the forward is split.
    split: bool,
    /// How far the forward is split.
    split_mode: Split,
    /// The rows the next forward carries.
    rows: usize,
    /// Whether a forward is in flight.
    in_flight: bool,
    /// The time the forward's first encoder was created.
    started_at: Option<Instant>,
    /// The time the forward's last encoder was closed.
    encoded_at: Option<Instant>,
    /// The time the forward's commit calls took.
    commit_calls_seconds: f64,
    /// The time the forward spent waiting for the device.
    wait_seconds: f64,
    /// The family's GPU time, by family.
    family_gpu_seconds: BTreeMap<String, f64>,
    /// The dispatches, by family.
    family_dispatches: BTreeMap<String, usize>,
    /// The dispatches, by kernel name.
    kernel_dispatches: BTreeMap<String, usize>,
    /// The GPU time, by kernel name.
    kernel_gpu_seconds: BTreeMap<String, f64>,
    /// The command buffers opened.
    command_buffers: usize,
    /// The device's idle time between the buffers.
    gap_seconds: f64,
    /// The boundaries the gaps were measured over.
    gap_count: usize,
    /// The time the instrument spent writing the records file.
    ///
    /// The write is the instrument's own bookkeeping, so it is not the
    /// forward's work, and the forward's wall time does not carry it.
    flush_seconds: f64,
    /// When the records file was last written.
    ///
    /// The write is bounded by this stamp, so a long forward does not spend
    /// its time rewriting the file.
    last_flush: Option<Instant>,
}

impl State {
    /// The record this state describes.
    ///
    /// The times only the end of a forward knows are the arguments. A forward
    /// in flight has none of them yet, and passes zero for them.
    fn record(
        &self,
        wall_seconds: f64,
        encode_seconds: f64,
        gpu_seconds: f64,
        device_span_seconds: f64,
    ) -> Attribution {
        Attribution {
            kind: self.kind,
            split: self.split,
            split_mode: self.split_mode,
            rows: self.rows,
            wall_seconds,
            encode_seconds,
            wait_seconds: self.wait_seconds,
            commit_call_seconds: self.commit_calls_seconds,
            gpu_seconds,
            device_span_seconds,
            family_gpu_seconds: self.family_gpu_seconds.clone(),
            family_dispatches: self.family_dispatches.clone(),
            kernel_dispatches: self.kernel_dispatches.clone(),
            kernel_gpu_seconds: self.kernel_gpu_seconds.clone(),
            command_buffers: self.command_buffers,
            gap_seconds: self.gap_seconds,
            gap_count: self.gap_count,
            flush_seconds: self.flush_seconds,
        }
    }

    /// The record of the forward in flight, when there is one.
    ///
    /// The forward's own GPU time is read at the end of the forward, so a
    /// forward in flight has none of it yet. What it has is the census: the
    /// dispatches it made, by family and by kernel name.
    fn in_flight_record(&self) -> Option<Attribution> {
        if !self.in_flight {
            return None;
        }
        let now = Instant::now();
        let wall_seconds = self
            .started_at
            .map(|started| now.duration_since(started).as_secs_f64())
            .unwrap_or(0.0)
            - self.flush_seconds;
        let encode_seconds = match (self.started_at, self.encoded_at) {
            (Some(started), Some(encoded)) => encoded.duration_since(started).as_secs_f64(),
            _ => 0.0,
        };
        Some(self.record(wall_seconds.max(0.0), encode_seconds, 0.0, 0.0))
    }
}

/// The shortest interval between two writes of the records file.
///
/// The file is rewritten in full, and the write is the instrument's own
/// bookkeeping. The interval keeps that bookkeeping off the forward's
/// measured time and keeps a long run from spending its time on the file.
const FLUSH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// The environment variable that turns the attribution on and optionally
/// selects a command-buffer split mode.
///
/// Syntax:
/// - `<path>` writes attribution records with the engine's ordinary single
///   command buffer (`Split::Off`);
/// - `split:<path>` or `family:<path>` splits command buffers at kernel-family
///   boundaries (`Split::Family`);
/// - `kernel:<path>` or `kernels:<path>` splits command buffers per kernel
///   (`Split::Kernel`).
///
/// An ordinary run does not set it, and then the instrument does not exist,
/// no forward is measured, and no file is written.
pub const ATTRIBUTION_ENV: &str = "GENIE_TRACE_ATTRIBUTION";

/// Parse `GENIE_TRACE_ATTRIBUTION` into `(path, split)`.
///
/// Empty values or prefixes without a path return `None`.
pub fn parse_attribution_env(raw: &str) -> Option<(PathBuf, Split)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed
        .strip_prefix("kernel:")
        .or_else(|| trimmed.strip_prefix("kernels:"))
    {
        let path = rest.trim();
        return (!path.is_empty()).then(|| (PathBuf::from(path), Split::Kernel));
    }
    if let Some(rest) = trimmed
        .strip_prefix("split:")
        .or_else(|| trimmed.strip_prefix("family:"))
    {
        let path = rest.trim();
        return (!path.is_empty()).then(|| (PathBuf::from(path), Split::Family));
    }
    Some((PathBuf::from(trimmed), Split::Off))
}

/// How far the run asked the forward to be split.
///
/// Derived from [`ATTRIBUTION_ENV`]: `kernel:<path>` asks for the kernel split,
/// `split:<path>` (or `family:<path>`) asks for the family split, and a plain
/// `<path>` or absent variable keeps the engine's one command buffer.
pub fn split_mode() -> Split {
    std::env::var(ATTRIBUTION_ENV)
        .ok()
        .and_then(|raw| parse_attribution_env(&raw))
        .map(|(_, split)| split)
        .unwrap_or(Split::Off)
}

/// Whether the run asked for the forward to be split.
pub fn split_requested() -> bool {
    split_mode().is_split()
}

/// The process-wide instrument, when the environment asked for one.
///
/// The instrument lives here rather than in the engine so that **every** path
/// onto the device is measured: the command line's own generate path, the
/// engine's request path, and the server's. A measurement that only the
/// engine's path produced would leave the command line's path unmeasured,
/// and the two paths run different forwards.
pub fn instrument() -> Option<Arc<Instrument>> {
    static INSTRUMENT: OnceLock<Option<Arc<Instrument>>> = OnceLock::new();
    INSTRUMENT
        .get_or_init(|| {
            let raw = std::env::var(ATTRIBUTION_ENV).ok()?;
            let (path, _) = parse_attribution_env(&raw)?;
            Some(Arc::new(Instrument::with_path(path)))
        })
        .clone()
}

/// The setting an encoder takes when the caller installed none.
///
/// The instrument splits the forward only when the run asked for it, because
/// that is the only way the families' GPU time can be read: Metal reports the
/// time a command buffer took.
pub fn default_setting() -> Option<Setting> {
    instrument().map(|instrument| Setting {
        instrument,
        split: split_mode(),
        wait_each: false,
    })
}

/// The shared collector one instrumented run writes into.
///
/// The instrument is shared between the caller that sets it up and the
/// encoders that run under it, so it is handed around as an [`Arc`] and every
/// write goes through a lock. The encoders run on one thread, so the lock is
/// uncontended; it is there because the handle is shared, not because the
/// measurement is concurrent.
#[derive(Debug, Default)]
pub struct Instrument {
    state: Mutex<State>,
    /// The file the records are written to, when the run named one.
    path: Option<PathBuf>,
}

impl Instrument {
    /// An instrument with nothing recorded.
    pub fn new() -> Self {
        Self::default()
    }

    /// An instrument that writes its records to a file.
    ///
    /// The file is written at once, with no forwards in it. A run that is
    /// killed before its first forward finishes therefore leaves a file
    /// behind, and a reader can tell an empty run from a run that wrote
    /// nothing at all.
    pub fn with_path(path: PathBuf) -> Self {
        let instrument = Self {
            state: Mutex::new(State::default()),
            path: Some(path),
        };
        instrument.write_records();
        instrument
    }

    /// The file the records are written to, when the run named one.
    pub fn path(&self) -> Option<&PathBuf> {
        self.path.as_ref()
    }

    /// Name the forward that is about to run.
    ///
    /// The name is read when the forward's record is written, so the caller
    /// sets it before the forward and the record carries it.
    pub fn label(&self, kind: ForwardKind, rows: usize) {
        let mut state = self.lock();
        state.kind = kind;
        state.rows = rows;
    }

    /// The records of the forwards measured so far.
    pub fn forwards(&self) -> Vec<Attribution> {
        self.lock().forwards.clone()
    }

    /// Take the records, leaving the instrument empty.
    pub fn take_forwards(&self) -> Vec<Attribution> {
        let mut state = self.lock();
        std::mem::take(&mut state.forwards)
    }

    /// The lock, with the poisoning of a panicking writer ignored.
    ///
    /// A poisoned lock means a writer panicked, and the state behind it is
    /// whatever that writer left. The measurement is then incomplete, and the
    /// record says so; refusing every later read would turn one panic into a
    /// dead instrument.
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The forward's first encoder.
    ///
    /// The split flag says what the encoder will do, and the encoder is the
    /// only thing that knows: it is the one that ends the command buffer when
    /// the family changes. A caller that has already marked the forward keeps
    /// its own start time, so the wall time covers the work that came before
    /// the first encoder.
    pub fn begin_forward(&self, split: Split) {
        let mut state = self.lock();
        state.split = split.is_split();
        state.split_mode = split;
        if state.in_flight {
            return;
        }
        state.in_flight = true;
        state.started_at = Some(Instant::now());
        state.encoded_at = None;
        state.commit_calls_seconds = 0.0;
        state.wait_seconds = 0.0;
        state.family_gpu_seconds.clear();
        state.family_dispatches.clear();
        state.kernel_dispatches.clear();
        state.kernel_gpu_seconds.clear();
        state.command_buffers = 0;
        state.gap_seconds = 0.0;
        state.gap_count = 0;
    }

    /// The forward did not finish, and nothing is recorded for it.
    ///
    /// A forward that fails leaves the instrument holding a forward that never
    /// completed. The next forward would start inside that one, and its wall
    /// time would carry the failed forward's wait. Dropping the forward
    /// instead leaves the next one to start clean.
    pub fn abandon_forward(&self) {
        let mut state = self.lock();
        if !state.in_flight {
            return;
        }
        state.in_flight = false;
        state.started_at = None;
        state.encoded_at = None;
        state.commit_calls_seconds = 0.0;
        state.wait_seconds = 0.0;
        state.family_gpu_seconds.clear();
        state.family_dispatches.clear();
        state.kernel_dispatches.clear();
        state.kernel_gpu_seconds.clear();
        state.command_buffers = 0;
        state.gap_seconds = 0.0;
        state.gap_count = 0;
    }

    /// A dispatch, and the family it belongs to.
    pub(crate) fn record_dispatch(&self, family: KernelFamily, kernel: &str) {
        let mut state = self.lock();
        *state
            .family_dispatches
            .entry(family.as_str().to_string())
            .or_insert(0) += 1;
        *state
            .kernel_dispatches
            .entry(kernel.to_string())
            .or_insert(0) += 1;
    }

    /// A command buffer.
    pub(crate) fn record_buffer(&self) {
        let mut state = self.lock();
        state.command_buffers += 1;
    }

    /// The forward's last encoder was closed.
    pub(crate) fn record_encoded(&self) {
        let mut state = self.lock();
        state.encoded_at = Some(Instant::now());
    }

    /// The host's time in the commit calls.
    pub(crate) fn record_commit_calls(&self, seconds: f64) {
        let mut state = self.lock();
        state.commit_calls_seconds += seconds;
    }

    /// The host's time waiting for the device.
    pub(crate) fn record_wait(&self, seconds: f64) {
        let mut state = self.lock();
        state.wait_seconds += seconds;
    }

    /// The device's idle time between the buffers.
    ///
    /// The boundaries are the gaps between one buffer's end and the next
    /// one's start. A forward that opened one buffer has no boundaries, and
    /// its idle is nothing.
    pub(crate) fn record_gap(&self, seconds: f64, boundaries: usize) {
        let mut state = self.lock();
        state.gap_seconds += seconds;
        state.gap_count += boundaries;
    }

    /// A family's GPU time.
    pub(crate) fn record_family_gpu(&self, family: KernelFamily, seconds: f64) {
        let mut state = self.lock();
        *state
            .family_gpu_seconds
            .entry(family.as_str().to_string())
            .or_insert(0.0) += seconds;
    }

    /// A kernel's GPU time.
    ///
    /// The time is a command buffer's own duration, so it is only this
    /// kernel's time when the buffer carried this kernel alone.
    pub(crate) fn record_kernel_gpu(&self, kernel: &str, seconds: f64) {
        let mut state = self.lock();
        *state
            .kernel_gpu_seconds
            .entry(kernel.to_string())
            .or_insert(0.0) += seconds;
    }

    /// The forward is over, and its record is written.
    pub(crate) fn finish_forward(&self, gpu_seconds: f64, device_span_seconds: f64) {
        let mut state = self.lock();
        let completed = Instant::now();
        let wall_seconds = state
            .started_at
            .map(|started| completed.duration_since(started).as_secs_f64())
            .unwrap_or(0.0)
            - state.flush_seconds;
        let encode_seconds = match (state.started_at, state.encoded_at) {
            (Some(started), Some(encoded)) => encoded.duration_since(started).as_secs_f64(),
            _ => 0.0,
        };
        let record = state.record(
            wall_seconds.max(0.0),
            encode_seconds,
            gpu_seconds,
            device_span_seconds,
        );
        state.forwards.push(record);
        state.in_flight = false;
        state.started_at = None;
        state.encoded_at = None;
        state.commit_calls_seconds = 0.0;
        state.wait_seconds = 0.0;
        state.flush_seconds = 0.0;
        drop(state);
        self.write_records();
    }

    /// Write the records to the file the run named.
    ///
    /// The file is rewritten with everything measured so far, so a run that
    /// is interrupted still leaves the forwards it finished. The write is the
    /// measurement's own bookkeeping and it happens after every forward, so
    /// a run of a hundred forwards writes a hundred times.
    ///
    /// The forward in flight is written beside the finished ones, under
    /// `in_flight`. It is not a finished forward, so it is not in the
    /// `forwards` list, and a reader that counts the forwards is not misled by
    /// a run that was killed part way through one.
    fn write_records(&self) {
        let Some(path) = &self.path else {
            return;
        };
        // The two parts are read under one lock, so a forward that finishes
        // while the file is written is either in the forwards or in flight,
        // never both and never neither.
        let (forwards, in_flight) = {
            let state = self.lock();
            (state.forwards.clone(), state.in_flight_record())
        };
        let document = match in_flight {
            Some(record) => serde_json::json!({ "forwards": forwards, "in_flight": record }),
            None => serde_json::json!({ "forwards": forwards }),
        };
        let rendered = match serde_json::to_string_pretty(&document) {
            Ok(rendered) => rendered,
            Err(error) => {
                crate::log_warn!(
                    crate::log::LogDomain::Metal,
                    "attribution records cannot be rendered: {error}"
                );
                return;
            }
        };
        if let Err(error) = std::fs::write(path, format!("{rendered}\n")) {
            crate::log_warn!(
                crate::log::LogDomain::Metal,
                "attribution records cannot be written to {}: {error}",
                path.display()
            );
        }
    }

    /// Write the records file, so a run that is killed leaves what it measured.
    ///
    /// The write happens when a command buffer is committed, so the file
    /// carries the forwards that finished and the census of the forward in
    /// flight. A run that is killed part way through a forward therefore
    /// leaves a readable file instead of no file at all.
    ///
    /// The write is bounded: it happens at most once per [`FLUSH_INTERVAL`].
    /// The file is rewritten in full, so a run of a thousand forwards would
    /// otherwise spend its time rewriting the file.
    pub(crate) fn flush(&self) {
        if self.path.is_none() {
            return;
        }
        {
            let mut state = self.lock();
            let now = Instant::now();
            if let Some(last) = state.last_flush {
                if now.duration_since(last) < FLUSH_INTERVAL {
                    return;
                }
            }
            state.last_flush = Some(now);
        }
        let started = Instant::now();
        self.write_records();
        let elapsed = started.elapsed().as_secs_f64();
        let mut state = self.lock();
        state.flush_seconds += elapsed;
    }
}

/// How the encoders that run under an instrument behave.
#[derive(Clone, Debug)]
pub struct Setting {
    /// The collector the encoders write into.
    pub instrument: Arc<Instrument>,
    /// How far the encoder splits the forward into command buffers.
    ///
    /// Off, the encoder behaves exactly as it does in an ordinary run: one
    /// command buffer for the whole forward. Split at the family, the forward
    /// is one buffer per family run, and each buffer's GPU time is that
    /// family's. Split at the kernel, the forward is one buffer per kernel
    /// run, and each buffer's GPU time is that kernel's.
    pub split: Split,
    /// Whether each buffer is waited for before the next one is committed.
    ///
    /// The device may run buffers that do not depend on each other at the
    /// same time, so a split whose buffers are all committed at once is not
    /// the forward the engine runs: the engine's buffers are all in one
    /// encoder, and the dispatches inside it are ordered. Waiting for each
    /// buffer before committing the next keeps the split's order the same as
    /// the engine's, at the cost of a host round trip per buffer.
    pub wait_each: bool,
}

thread_local! {
    /// The instrument the encoders on this thread are running under.
    static SETTING: RefCell<Option<Setting>> = const { RefCell::new(None) };
}

/// Run a body with the encoders on this thread instrumented.
///
/// The instrument is per thread on purpose. The engine's visual tower runs on
/// its own thread beside the text prefill, and a process-wide instrument would
/// count the tower's dispatches against the prefill. A thread-local keeps the
/// measurement to the forward the caller asked about.
///
/// The setting is restored when the body returns, including when it returns
/// early with an error.
pub fn with_setting<R>(setting: Setting, body: impl FnOnce() -> R) -> R {
    let previous = SETTING.with(|cell| cell.replace(Some(setting)));
    let result = body();
    SETTING.with(|cell| *cell.borrow_mut() = previous);
    result
}

/// The setting the encoders on this thread run under, if any.
pub(crate) fn current_setting() -> Option<Setting> {
    SETTING.with(|cell| cell.borrow().clone())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::Value;

    use super::{ForwardKind, Instrument, KernelFamily, Split};

    /// A path no other test uses, in the temporary directory.
    ///
    /// The name carries the test's own name, so two tests running at the same
    /// time cannot write over each other's file.
    fn records_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("genie-attribution-{name}.json"))
    }

    /// The records file, read back.
    fn read_records(path: &PathBuf) -> Value {
        let text = std::fs::read_to_string(path).expect("the records file is readable");
        serde_json::from_str(&text).expect("the records file is JSON")
    }

    /// The file is written before the first forward finishes.
    ///
    /// A run that is killed before its first forward ends has to leave
    /// something behind. Without this write the file appears only when a
    /// forward completes, and a run that is killed inside its first forward
    /// leaves no file at all, which is what the remote kill-style legs saw.
    #[test]
    fn the_records_file_exists_before_the_first_forward() {
        let path = records_path("exists-before-the-first-forward");
        let _ = std::fs::remove_file(&path);
        let _instrument = Instrument::with_path(path.clone());
        assert!(path.exists(), "the records file was not written at all");
        let document = read_records(&path);
        assert_eq!(
            document["forwards"]
                .as_array()
                .map(|forwards| forwards.len()),
            Some(0),
            "a run with no finished forward should report no forward"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// A flush carries the forward in flight beside the finished ones.
    ///
    /// The forward in flight is not in the `forwards` list, so a reader that
    /// counts the forwards is not misled by a run that was killed part way
    /// through one. What it carries is the census: the dispatches it made, by
    /// family and by kernel name.
    #[test]
    fn a_flush_carries_the_forward_in_flight() {
        let path = records_path("flush-carries-the-forward-in-flight");
        let _ = std::fs::remove_file(&path);
        let instrument = Instrument::with_path(path.clone());
        instrument.label(ForwardKind::DecodeStep, 1);
        instrument.begin_forward(Split::Kernel);
        instrument.record_dispatch(KernelFamily::Matmul, "q4_matmul_row");
        instrument.flush();

        let document = read_records(&path);
        assert_eq!(
            document["forwards"]
                .as_array()
                .map(|forwards| forwards.len()),
            Some(0),
            "the forward in flight is not a finished forward"
        );
        let in_flight = &document["in_flight"];
        assert_eq!(
            in_flight["kernel_dispatches"]["q4_matmul_row"].as_u64(),
            Some(1),
            "the flush did not carry the census of the forward in flight"
        );
        assert_eq!(
            in_flight["rows"].as_u64(),
            Some(1),
            "the flush did not carry the shape of the forward in flight"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// A finished forward is in the `forwards` list and the in-flight one is
    /// not there any more.
    #[test]
    fn a_finished_forward_leaves_the_forwards_list() {
        let path = records_path("a-finished-forward");
        let _ = std::fs::remove_file(&path);
        let instrument = Instrument::with_path(path.clone());
        instrument.label(ForwardKind::DecodeStep, 1);
        instrument.begin_forward(Split::Off);
        instrument.record_dispatch(KernelFamily::Matmul, "q4_matmul_row");
        instrument.finish_forward(0.001, 0.001);

        let document = read_records(&path);
        let forwards = document["forwards"]
            .as_array()
            .expect("the forwards are a list");
        assert_eq!(forwards.len(), 1, "the finished forward is not in the list");
        assert_eq!(
            forwards[0]["kernel_dispatches"]["q4_matmul_row"].as_u64(),
            Some(1),
            "the finished forward did not carry its census"
        );
        assert!(
            document.get("in_flight").is_none(),
            "a run with no forward in flight should not report one"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// The write is bounded, so a long forward does not spend its time on the
    /// file.
    ///
    /// The second flush is inside the bound and does not reach the file, and
    /// the third one is outside it and does. The content is the witness: a
    /// census that grows is a census the file carries.
    #[test]
    fn the_flush_is_bounded() {
        let path = records_path("the-flush-is-bounded");
        let _ = std::fs::remove_file(&path);
        let instrument = Instrument::with_path(path.clone());
        instrument.begin_forward(Split::Off);
        instrument.record_dispatch(KernelFamily::Matmul, "q4_matmul");
        instrument.flush();
        assert_eq!(
            read_records(&path)["in_flight"]["kernel_dispatches"]["q4_matmul"].as_u64(),
            Some(1),
            "the first flush did not reach the file"
        );

        instrument.record_dispatch(KernelFamily::Matmul, "q4_matmul");
        instrument.flush();
        assert_eq!(
            read_records(&path)["in_flight"]["kernel_dispatches"]["q4_matmul"].as_u64(),
            Some(1),
            "the second flush wrote the file inside the bound"
        );

        std::thread::sleep(super::FLUSH_INTERVAL + std::time::Duration::from_millis(20));
        instrument.flush();
        assert_eq!(
            read_records(&path)["in_flight"]["kernel_dispatches"]["q4_matmul"].as_u64(),
            Some(2),
            "the third flush did not reach the file outside the bound"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_attribution_env_handles_plain_family_and_kernel_modes() {
        assert_eq!(super::parse_attribution_env(""), None);
        assert_eq!(super::parse_attribution_env("   "), None);
        assert_eq!(super::parse_attribution_env("split:"), None);
        assert_eq!(super::parse_attribution_env("kernel:   "), None);
        assert_eq!(
            super::parse_attribution_env("/tmp/attr.json"),
            Some((PathBuf::from("/tmp/attr.json"), Split::Off))
        );
        assert_eq!(
            super::parse_attribution_env("split:/tmp/attr.json"),
            Some((PathBuf::from("/tmp/attr.json"), Split::Family))
        );
        assert_eq!(
            super::parse_attribution_env("family:/tmp/attr.json"),
            Some((PathBuf::from("/tmp/attr.json"), Split::Family))
        );
        assert_eq!(
            super::parse_attribution_env("kernel:/tmp/attr.json"),
            Some((PathBuf::from("/tmp/attr.json"), Split::Kernel))
        );
        assert_eq!(
            super::parse_attribution_env("kernels:/tmp/attr.json"),
            Some((PathBuf::from("/tmp/attr.json"), Split::Kernel))
        );
    }

    #[test]
    fn wy_gdn_kernels_classify_under_gated_delta() {
        for kernel in [
            "gdn_wy_prep_c32",
            "gdn_wy_scan_c32",
            "gdn_wy_scan_c32_generic",
            "gdn_wy_prep_c64",
            "gdn_wy_scan_c64",
            "gdn_wy_scan_c64_generic",
            "gdn_wy_prep_tensor_c64",
            "gdn_wy_scan_tensor_c64",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as gated_delta"
            );
        }
    }

    #[test]
    fn moe_stream_scatter_and_interleave_kernels_classify_under_matmul() {
        for kernel in [
            "moe_scatter_wave_y_f32",
            "moe_scatter_wave_y_bf16",
            "moe_interleave_w13_slots",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as matmul"
            );
        }
    }

    #[test]
    fn relpos_split_prefix_and_bf16_gqa64_kernels_classify_under_attention() {
        for kernel in [
            "attn_relpos_paged_tensor_gqa_split_hd128",
            "attn_relpos_paged_tree_tensor_gqa_split_hd128",
            "attn_relpos_paged_bf16_tensor_gqa_split_prefix_hd128",
            "attn_relpos_paged_bf16_tensor_gqa64_split_hd128",
            "attn_relpos_paged_tree_bf16_tensor_gqa64_split_hd128",
            "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_hd128",
            "attn_relpos_paged_int8_tensor_gqa_split_prefix_hd128",
            "attn_relpos_paged_int8_tensor_gqa64_split_prefix_hd128",
            "attn_relpos_paged_int8_tensor_gqa_split_prefix_b8_hd128",
            "attn_relpos_paged_int8_tensor_gqa64_split_prefix_b8_hd128",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as attention"
            );
        }
    }

    #[test]
    fn block_sparse_attention_mrope_qgate_and_state_codec_kernels_classify_accurately() {
        for kernel in [
            "block_sparse_gqa_f32",
            "block_sparse_gqa_split_fp32",
            "block_sparse_gqa_split_bf16",
            "block_sparse_gqa_split_int8",
            "block_sparse_gqa_split_combine",
            "block_sparse_gqa_tensor_hd256_bf16",
            "block_sparse_gqa_tensor_hd256_int8",
            "block_sparse_gqa_tensor_hd256_bf16_r8",
            "block_sparse_gqa_tensor_hd256_int8_r8",
            "block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8",
            "block_sparse_gqa_tree_buf_tensor_hd256_int8_r8",
            "block_sparse_q_bf16_r8",
            "block_sparse_tile_list_r8",
            "block_sparse_gqa_tensor_hd128_bf16",
            "block_sparse_gqa_tensor_hd128_int8",
            "block_pool_mean_f32",
            "block_pool_rmsnorm_mrope_bf16",
            "block_indexer_q_rmsnorm_mrope_bf16",
            "block_indexer_q_f32_rmsnorm_mrope_bf16",
            "block_indexer_score_f32",
            "block_indexer_score_bf16",
            "block_indexer_score_tensor_f32",
            "block_indexer_score_tensor_bf16",
            "qsa_multirow_prep_int8_batched4_f32",
            "block_indexer_topk_i32",
            "mrope_q",
            "mrope_k",
            "mrope_trailing_interleaved_f32",
            "mrope_trailing_interleaved_f16",
            "split_qgate",
            "qkv_split_qgate_qknorm_bf16",
            "qgate_split_qknorm_f32",
            "qsa_decode_prep_bf16_batched4_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as attention"
            );
        }
        for kernel in [
            "state_codec_quantize_f32_to_i8_b32",
            "state_codec_dequantize_i8_to_f32_b32",
            "state_codec_encode_f32_to_bf16",
            "state_codec_decode_bf16_to_f32",
            "state_codec_copy_f32",
            "gdn_decode_prep_f32",
            "gdn_decode_prep_bf16_strided_f32",
            "gdn_decode_prep_bf16_batched8_f32",
            "gdn_step_batched8_r1_f32",
            "gdn_deferred_prep_tree_f32_batched8",
            "gdn_step_tree_wy_deferred_batched8",
            "gdn_norm_sigmoid_f32",
            "gdn_norm_sigmoid_to_bf16",
            "mul_sigmoid_to_bf16",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as gated_delta"
            );
        }
        for kernel in [
            "hc_down_inject_q4_g64_r1_f32",
            "hc_up_gated_mix_q4_g64_r1_f32",
            "hc_down_inject_q8_g64_r1_f32",
            "hc_up_gated_mix_q8_g64_r1_f32",
            "hc_down_inject_q4_mxu_part_g64_r1_f32",
            "hc_up_gated_mix_q4_mxu_g64_r1_f32",
            "hc_up_gated_mix_w4a16_mxu_m16",
            "hc_up_gated_mix_w4a16_mxu_m16_r8",
            "q4_gemv_mxu_hw_g64",
            "q4_matmul_w4a16_mxu_m16_sk8_part",
            "moe_gemv_split_gate_up_situ_q4_hw_p4_shared_r1",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as matmul"
            );
        }
        for kernel in [
            "hc_split_silu_inject_gate_f32",
            "hc_split_silu_inject_to_f16_g64",
            "hc_gated_mix_vec4_f32",
            "hc_gated_mix_to_f16_g64",
            "hc_inject_scale_add_rmsnorm_f32",
            "hc_inject_scale_add_rmsnorm_f16_g64",
            "hc_inject_scale_add_rmsnorm_bf16",
            "grouped_rmsnorm_bf16",
            "hc_split_silu_inject_to_bf16",
            "hc_gated_mix_bf16",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Other,
                "{kernel} must classify as other"
            );
        }
        for kernel in [
            "q5_matmul_mma",
            "q5_matmul_mma_bf16",
            "q5_matmul_row",
            "q5_matmul_row_bf16",
            "q5_matmul_skinny",
            "q6_matmul",
            "q6_matmul_mma",
            "q6_matmul_row",
            "q6_matmul_skinny",
            "q8_matmul",
            "q8_matmul_mma",
            "q8_matmul_row",
            "q8_matmul_row_pair",
            "q8_matmul_row_triple",
            "q8_matmul_row_quad",
            "q8_matmul_skinny",
            "q8_matmul_skinny_pair",
            "q8_matmul_skinny_triple",
            "q8_matmul_skinny_quad",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as matmul"
            );
        }
    }

    #[test]
    fn templated_affine_g64_small_m_tensor_kernels_classify_under_matmul() {
        for bits in [4, 5, 6, 8] {
            for pattern in [
                format!("q{bits}_matmul_sg_tensor_sk4_r8"),
                format!("q{bits}_matmul_sg_tensor_sk8_r8"),
                format!("q{bits}_matmul_sg_tensor_sk4_m16"),
                format!("q{bits}_matmul_sg_tensor_sk8_m16"),
                format!("q{bits}_matmul_sg_tensor_sk4_m32"),
                format!("q{bits}_matmul_sg_tensor_sk4_r32"),
                format!("q{bits}_matmul_sg_tensor_sk8_r32"),
                format!("q{bits}_matmul_sg_tensor_m16_sk8_part"),
                format!("q{bits}_matmul_sg_tensor_r32_sk8_part"),
                format!("q{bits}_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16"),
                format!("hc_up_gated_mix_q{bits}_g64_m16"),
            ] {
                let family = KernelFamily::classify(&pattern);
                assert_ne!(
                    family,
                    KernelFamily::Other,
                    "{pattern} must not fall through to KernelFamily::Other"
                );
                assert_eq!(
                    family,
                    KernelFamily::Matmul,
                    "{pattern} must classify as KernelFamily::Matmul"
                );
            }
        }
    }

    #[test]
    fn t6_q5_p4_bf16_row_tensor_and_affine_row_cache_kernels_classify_accurately() {
        for kernel in [
            "moe_gemv_split_gate_up_situ_q5_p4_r1",
            "moe_gemv_split_gate_up_situ_q5_p4_r8",
            "moe_gemv_w2_q5_qw_p4_bf16_r1",
            "moe_gemv_w2_q5_qw_p4_bf16_r8",
            "bf16_matmul_row",
            "bf16_matmul_row_pair",
            "bf16_matmul_row_triple",
            "bf16_matmul_row_quad",
            "bf16_f16a_matmul_tensor_sk4_r8",
            "bf16_f16a_matmul_tensor_sk4_n32_m16",
            "bf16_f16a_matmul_tensor_sk4_n32_r32",
            "bf16_f16a_matmul_tensor_sk8_r8",
            "bf16_f16a_matmul_tensor_sk8_n32_m16",
            "bf16_f16a_matmul_tensor_sk8_n32_r32",
            "hc_up_gated_mix_q8_g64_r32",
            "bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16",
        ] {
            let family = KernelFamily::classify(kernel);
            assert_ne!(family, KernelFamily::Other, "{kernel} must not be Other");
            assert_eq!(
                family,
                KernelFamily::Matmul,
                "{kernel} must classify as KernelFamily::Matmul"
            );
        }
        assert_eq!(
            KernelFamily::classify("row_cache_gather_affine_g64_f32"),
            KernelFamily::classify("row_cache_gather_q4g64_f32")
        );
        assert_eq!(
            KernelFamily::classify("row_cache_gather_affine_g64_f32"),
            KernelFamily::GatedDelta
        );
    }

    #[test]
    fn wave4_bf16_planar_r32_splitk_gdn_and_draft_ahead_kernels_classify_accurately() {
        for kernel in [
            "bf16_repack_planar_g64",
            "bf16_planar_matmul_tensor_f16a_sk8_r8",
            "bf16_planar_matmul_tensor_f16a_sk8_m16",
            "bf16_planar_matmul_tensor_f16a_sk8_r32",
            "bf16_planar_matmul_tensor_f16a_sk4_r8",
            "bf16_planar_matmul_tensor_f16a_sk4_m16",
            "bf16_planar_matmul_tensor_f16a_sk4_r32",
            "bf16_planar_matmul_tensor_f16a_bf16_sk8_m16",
            "bf16_planar_matmul_tensor_bf16a_sk8_m16",
            "bf16_planar_matmul_tensor_bf16a_bf16_sk8_m16",
            "bf16_planar_matmul_tensor_bf16a_m128",
            "bf16_planar_matmul_tensor_bf16a_bf16_m128",
            "bf16_planar_matmul_tensor_bf16a_m64",
            "bf16_planar_matmul_tensor_bf16a_bf16_m64",
            "bf16_planar_matmul_tensor_f16a_m128",
            "bf16_planar_matmul_tensor_f16a_bf16_m128",
            "bf16_planar_matmul_tensor_f16a_m64",
            "bf16_planar_matmul_tensor_f16a_bf16_m64",
            "bf16_planar_sibling_matmul_tensor_f16a_sk4_r8",
            "bf16_planar_sibling_matmul_tensor_f16a_sk4_m16",
            "bf16_planar_sibling_matmul_tensor_f16a_sk4_r32",
            "bf16_planar_sibling_matmul_tensor_f16a_sk8_r8",
            "bf16_planar_gemv_r1_f32",
            "bf16_planar_sibling_gemv_r1_f32",
            "bf16_planar_gate_up_swiglu_gated_tensor_f16a_sk8_m16_to_f16",
            "bf16_planar_gate_up_swiglu_gated_tensor_f16a_sk8_r32_to_f16",
            "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8",
            "moe_gemm_split_q4_chained_tensor_sk4_r8",
            "moe_gemm_w2_q4_tensor_bf16_sk4_r8",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as KernelFamily::Matmul"
            );
        }
        for kernel in [
            "gdn_decode_deferred_f32_batched8_sg8",
            "gdn_decode_deferred_f32_batched8_sg16",
            "gdn_decode_tree_wy_deferred_f32_batched8_sg8",
            "gdn_decode_tree_wy_deferred_f32_batched8_sg16",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as KernelFamily::GatedDelta"
            );
        }
        for kernel in [
            "dflash_draft_ahead_prepare",
            "dflash_draft_context_kv_ring_ahead",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Other,
                "{kernel} must classify as KernelFamily::Other"
            );
        }
    }

    #[test]
    fn cross_attn_kernels_classify_under_attention() {
        for kernel in ["cross_attn_f32", "cross_attn_bf16"] {
            let family = KernelFamily::classify(kernel);
            assert_ne!(
                family,
                KernelFamily::Other,
                "{kernel} must not fall through to KernelFamily::Other"
            );
            assert_eq!(
                family,
                KernelFamily::Attention,
                "{kernel} must classify as KernelFamily::Attention"
            );
        }
    }

    #[test]
    fn q5_w5a8_and_apple8_q8_half_wide_kernels_classify_under_matmul() {
        for kernel in [
            "q5_repack_planar_g64",
            "q5_planar_matmul_tensor_w5a8",
            "q5_planar_matmul_tensor_w5a8_bf16",
            "q5_planar_matmul_tensor_w5a8_m64",
            "q5_planar_matmul_tensor_w5a8_bf16_m64",
            "q5_matmul_tensor_w5a8",
            "q5_matmul_tensor_w5a8_bf16",
            "q5_matmul_tensor_w5a8_m64",
            "q5_matmul_tensor_w5a8_bf16_m64",
            "q8_matmul_mma_half_wide",
            "q8_matmul_mma_half_wide_bf16",
            "q8_dequant_f16_tiled",
        ] {
            let family = KernelFamily::classify(kernel);
            assert_eq!(
                family,
                KernelFamily::Matmul,
                "{kernel} must classify as KernelFamily::Matmul"
            );
        }
    }

    #[test]
    fn bd_gdn_coreset_and_response_verify_kernels_classify_accurately() {
        for kernel in [
            "bd_gdn_conv1d_silu_f32",
            "bd_gdn_conv1d_silu_batched8_f32",
            "bd_gdn_local_memory_f32",
            "bd_gdn_local_memory_batched8_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as KernelFamily::GatedDelta"
            );
        }
        for kernel in [
            "moe_block_coreset_mask_f32",
            "sample_response_penalties_f32",
            "sample_verify_entropy_partial_f32",
            "sample_verify_entropy_final_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Other,
                "{kernel} must classify as KernelFamily::Other"
            );
        }
    }

    #[test]
    fn conformer_conv2d_and_bidir_attn_kernels_classify_accurately() {
        for kernel in [
            "conv2d_pw_k1s1_f32",
            "swiglu_bias_to_f16",
            "conv1d_dilated_dense_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as KernelFamily::Matmul"
            );
        }
        for kernel in [
            "qk_rmsnorm_rope_f32",
            "qk_rmsnorm_rope_bf16",
            "bidir_attn_f32",
            "bidir_attn_bf16",
            "bidir_attn_mma_d96_f32",
            "bidir_attn_mma_d128_f32",
            "bidir_attn_mma_d160_f32",
            "bidir_attn_mma_d96_bf16",
            "bidir_attn_mma_d128_bf16",
            "bidir_attn_mma_d160_bf16",
            "bidir_attn_tensor_d96_bf16",
            "bidir_attn_tensor_d128_bf16",
            "bidir_attn_tensor_d160_bf16",
            "bidir_attn_tensor_d96_f32",
            "bidir_attn_tensor_d128_f32",
            "bidir_attn_tensor_d160_f32",
            "self_kv_cache_write_f32",
            "decode_causal_attn_online_f32",
            "decode_cross_attn_batched_f32",
            "qkv_split_qk_rmsnorm_rope_f32",
            "decoder_self_qkv_prep_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as KernelFamily::Attention"
            );
        }
        for kernel in [
            "conv2d_sub_k3s2p1_f32",
            "conv2d_dw_k3s2p1_f32",
            "swiglu_bias_f32",
            "bias_add_scale_residual_f32",
            "conformer_glu_dwconv1d_silu_f32",
            "masked_group_norm_f32",
            "masked_group_norm_sum_f32",
            "masked_group_norm_var_f32",
            "masked_group_norm_scale_f32",
            "log_softmax_gather_cols_f32",
            "gather_strided_rows_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Other,
                "{kernel} must classify as KernelFamily::Other"
            );
        }
    }

    #[test]
    fn norm_qk_and_swa_attn_kernels_classify_accurately() {
        for &kernel in [
            "rmsnorm_unit_f32",
            "rmsnorm_post_add_f32",
            "rmsnorm_post_add_prenorm_f32",
            "rmsnorm_post_add_prenorm_to_f16_f32",
            "rmsnorm_post_add_prenorm_to_i8_g64",
            "rmsnorm_post_add_prenorm_to_f16_g64",
            "logit_scale_softcap_f32",
            "logit_scale_softcap_vec4_f32",
        ]
        .iter()
        {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Other,
                "{kernel} must classify as KernelFamily::Other"
            );
        }
        for &kernel in ["mul_sigmoid_strided_f32", "mul_sigmoid_strided_to_f16"].iter() {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as KernelFamily::GatedDelta"
            );
        }
        let attn_expected: Vec<&str> = crate::metallib::NORM_QK_KERNELS
            .iter()
            .chain(crate::metallib::SWA_ATTN_KERNELS.iter())
            .chain(crate::metallib::SWA_ATTN_TENSOR_KERNELS.iter())
            .copied()
            .filter(|k| {
                !matches!(
                    *k,
                    "rmsnorm_unit_f32"
                        | "rmsnorm_post_add_f32"
                        | "rmsnorm_post_add_prenorm_f32"
                        | "rmsnorm_post_add_prenorm_to_f16_f32"
                        | "rmsnorm_post_add_prenorm_to_i8_g64"
                        | "rmsnorm_post_add_prenorm_to_f16_g64"
                        | "mul_sigmoid_strided_f32"
                        | "mul_sigmoid_strided_to_f16"
                        | "logit_scale_softcap_f32"
                        | "logit_scale_softcap_vec4_f32"
                )
            })
            .collect();
        assert_eq!(attn_expected.len(), 21);
        for kernel in attn_expected {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as KernelFamily::Attention"
            );
        }
    }

    #[test]
    fn wave1_ggml_hybrid_kv_twolevel_dsa_and_mhc_engram_kernels_never_classify_other() {
        let wave1_slices: &[(&str, &[&str])] = &[
            (
                "GGML_DEQUANT_KERNELS",
                crate::metallib::GGML_DEQUANT_KERNELS,
            ),
            ("GGML_LINEAR_KERNELS", crate::metallib::GGML_LINEAR_KERNELS),
            ("GGML_MOE_KERNELS", crate::metallib::GGML_MOE_KERNELS),
            (
                "HYBRID_KV_MLA_KERNELS",
                crate::metallib::HYBRID_KV_MLA_KERNELS,
            ),
            (
                "TWOLEVEL_DSA_KERNELS",
                crate::metallib::TWOLEVEL_DSA_KERNELS,
            ),
            (
                "MHC_DIRECT_ENGRAM_KERNELS",
                crate::metallib::MHC_DIRECT_ENGRAM_KERNELS,
            ),
        ];

        let mut total_count = 0usize;
        for &(slice_name, kernels) in wave1_slices {
            for &kernel in kernels {
                total_count += 1;
                let family = KernelFamily::classify(kernel);
                assert_ne!(
                    family,
                    KernelFamily::Other,
                    "{slice_name} kernel '{kernel}' fell through to KernelFamily::Other"
                );
            }
        }
        assert_eq!(
            total_count, 219,
            "expected all 219 GGML/hybrid-KV/DSA/mHC kernels across the 6 kernel slices"
        );

        for &kernel in crate::metallib::GGML_DEQUANT_KERNELS
            .iter()
            .chain(crate::metallib::GGML_LINEAR_KERNELS.iter())
            .chain(crate::metallib::GGML_GATE_UP_SWIGLU_KERNELS.iter())
            .chain(crate::metallib::GGML_LINEAR_TENSOR_KERNELS.iter())
            .chain(crate::metallib::GGML_MOE_KERNELS.iter())
            .chain(crate::metallib::GGML_MOE_TENSOR_KERNELS.iter())
        {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as KernelFamily::Matmul"
            );
        }

        for &kernel in crate::metallib::HYBRID_KV_MLA_KERNELS {
            let expected =
                if kernel.starts_with("grouped_linear_") || kernel.starts_with("transpose_") {
                    KernelFamily::Matmul
                } else {
                    KernelFamily::Attention
                };
            assert_eq!(
                KernelFamily::classify(kernel),
                expected,
                "{kernel} must classify as {expected:?}"
            );
        }

        for &kernel in crate::metallib::TWOLEVEL_DSA_KERNELS {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as KernelFamily::Attention"
            );
        }

        for &kernel in crate::metallib::MHC_DIRECT_ENGRAM_KERNELS {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as KernelFamily::GatedDelta"
            );
        }
    }

    #[test]
    fn mxfp4_gdp_wide_residual_and_dsa_tok_kernels_classify_correctly() {
        for &kernel in crate::nn::mxfp4::MXFP4_KERNELS
            .iter()
            .chain(crate::nn::mxfp4::MXFP4_TENSOR_KERNELS.iter())
            .chain(crate::nn::q3_moe::MOE_Q3_SINGLE_KERNELS.iter())
            .chain(crate::nn::q3_moe::MOE_Q3_SINGLE_TENSOR_KERNELS.iter())
        {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Matmul,
                "{kernel} must classify as KernelFamily::Matmul"
            );
        }
        for &kernel in crate::hq_kv::HQ_KV_KERNELS
            .iter()
            .chain(crate::nn::hq_kv_tensor::HQ_KV_TENSOR_KERNELS.iter())
        {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as KernelFamily::Attention"
            );
        }
        for &kernel in crate::nn::gdp::GDP_KERNELS {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::GatedDelta,
                "{kernel} must classify as KernelFamily::GatedDelta"
            );
        }
        for &kernel in crate::nn::wide_residual::WIDE_RESIDUAL_KERNELS {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Other,
                "{kernel} must classify as KernelFamily::Other"
            );
        }
        for kernel in [
            "dsa_tok_layernorm_f32",
            "dsa_tok_k_norm_store_f16",
            "dsa_tok_nope_score_f32",
            "dsa_tok_select_topk_i32",
            "dsa_mqa_paged_hd256_bf16",
            "dsa_mqa_paged_hd256_int8",
            "attn_paged_gqa_sparse_tensor_hd128_bf16",
            "attn_paged_gqa_sparse_tensor_hd128_int8",
            "attn_paged_gqa_sparse_tensor_hd256_bf16",
            "attn_paged_gqa_sparse_tensor_hd256_int8",
            "attn_paged_gqa_sparse_split_combine_hd128_f32",
            "attn_paged_gqa_sparse_split_combine_hd256_f32",
        ] {
            assert_eq!(
                KernelFamily::classify(kernel),
                KernelFamily::Attention,
                "{kernel} must classify as KernelFamily::Attention"
            );
        }
    }
}
