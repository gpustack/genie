//! Checked Metal bindings and dispatch wrappers for looped-block, ShortConv, RelPos attention,
//! and SITU operators (`nn_loop_ops.metal`)
//! and sparse Mixture-of-Experts grouped execution (`nn_moe_grouped.metal`).

use mtl::{MTLComputeCommandEncoder, MTLSize};

use super::{
    rmsnorm_lanes, Buffer, Device, Encoder, GpuError, KernelFamily, Range, MAX_THREADGROUP,
    SIMDGROUP_WIDTH,
};
use crate::metallib::{LOOP_OPS_KERNELS, MOE_GROUPED_KERNEL_FUNCTIONS};

/// Maximum routed experts per layer supported by the baseline `256`-thread GPU planners.
pub const MAX_MOE_EXPERTS_BASE: usize = 256;

/// Maximum routed experts per layer supported by the single-TG GPU planners
/// (`<= 256` uses baseline `256`-thread kernels; `257..=512` uses additive `512`-thread kernels).
pub const MAX_MOE_EXPERTS: usize = 512;

/// Maximum `top_k` per token supported by `moe_route_topk_f32`.
pub const MAX_MOE_TOPK: usize = 32;

/// Maximum token batch size routed to `encode_moe_indirect_gemv` (`M = 1..=16`).
pub const MAX_MOE_INDIRECT_GEMV_TOKENS: usize = 16;

/// Maximum per-head dimension supported by `attn_relpos_f32`.
pub const MAX_RELPOS_HEAD_DIM: usize = 256;

/// Maximum per-head relative-position width supported by `attn_relpos_f32`.
pub const MAX_RELPOS_DIM: usize = 64;

/// Maximum loop-controller rank supported by `loop_controller_mix_*`.
pub const MAX_LOOP_CTRL_RANK: usize = 256;

/// Maximum depth states (`num_blocks + 1`) supported by `attn_res_mix_f32`.
pub const MAX_ATTN_RES_STATES: usize = 64;

/// Maximum query vectors mixed per call by `attn_res_mix_f32`.
pub const MAX_ATTN_RES_QUERIES: usize = 8;

const INDIRECT_ARGS_BYTES: usize = 12;

/// Maximum sequence lanes batched in a single multi-lane ShortConv or KV kernel dispatch.
pub const MAX_BATCHED_STATE_LANES: usize = 8;

/// Maximum per-lane rows handled by shift-register [`SHORTCONV_BATCHED_F32_KERNEL`].
pub const MAX_SHORTCONV_BATCHED_ROWS: usize = 32;

/// Vectorized `float4` logit softcap kernel (`nn_loop_ops.metal`).
pub const LOGIT_SOFTCAP_VEC4_F32_KERNEL: &str = "logit_softcap_vec4_f32";
/// Vectorized `float4` residual add kernel (`nn_loop_ops.metal`).
pub const ADD_VEC4_F32_KERNEL: &str = "add_vec4_f32";
/// Elementwise `f32` buffer copy kernel (`nn_loop_ops.metal`).
pub const COPY_F32_KERNEL: &str = "copy_f32";
/// Vectorized `float4` buffer copy kernel (`nn_loop_ops.metal`).
pub const COPY_VEC4_F32_KERNEL: &str = "copy_vec4_f32";
/// Vectorized `float4` ShortConv kernel (`nn_loop_ops.metal`).
pub const SHORTCONV_VEC4_F32_KERNEL: &str = "shortconv_vec4_f32";
/// Fused ShortConv + residual add kernel (`nn_loop_ops.metal`).
pub const SHORTCONV_RESIDUAL_F32_KERNEL: &str = "shortconv_residual_f32";
/// Vectorized `float4` fused ShortConv + residual add kernel (`nn_loop_ops.metal`).
pub const SHORTCONV_RESIDUAL_VEC4_F32_KERNEL: &str = "shortconv_residual_vec4_f32";
/// Vectorized `float4` ShortConv tail ring update kernel (`nn_loop_ops.metal`).
pub const SHORTCONV_UPDATE_RING_VEC4_F32_KERNEL: &str = "shortconv_update_ring_vec4_f32";
/// Multi-lane shift-register ShortConv + ring update + optional residual add (`nn_loop_ops.metal`).
pub const SHORTCONV_BATCHED_F32_KERNEL: &str = "shortconv_batched_f32";
/// Multi-lane fused KV prep + optional BF16 cache write (`nn_loop_ops.metal`).
pub const KV_PREP_CACHE_BATCHED_BF16_KERNEL: &str = "kv_prep_cache_batched_bf16";
/// Multi-lane fused KV prep + direct BF16 `KvPagePool` write (`nn_loop_ops.metal`).
pub const KV_PREP_PAGED_BATCHED_BF16_KERNEL: &str = "kv_prep_paged_batched_bf16";
/// Multi-lane post-attention BF16 KV cache/ring update (`nn_loop_ops.metal`).
pub const KV_CACHE_UPDATE_BATCHED_BF16_KERNEL: &str = "kv_cache_update_batched_bf16";
/// Coalesced single-row BF16 loop-controller mix (`nn_loop_ops.metal`).
pub const LOOP_CONTROLLER_MIX_BF16_R1_KERNEL: &str = "loop_controller_mix_bf16_r1";
/// Small-batch (`2..=16`) `simdgroup_float8x8` fused BF16 loop-controller mix (`nn_loop_ops.metal`).
pub const LOOP_CONTROLLER_MIX_BF16_MMA_R8_KERNEL: &str = "loop_controller_mix_bf16_mma_r8";
/// Many-row (`> 16`) `simdgroup_float8x8` fused BF16 loop-controller mix (`nn_loop_ops.metal`).
pub const LOOP_CONTROLLER_MIX_BF16_MMA_KERNEL: &str = "loop_controller_mix_bf16_mma";
/// Multi-core Pass-1 state RMS + query dot scores for small-batch `AttnRes` (`nn_loop_ops.metal`).
pub const ATTN_RES_SCORES_F32_KERNEL: &str = "attn_res_scores_f32";
/// Multi-core Pass-2 channel-sliced softmax blend for small-batch `AttnRes` (`nn_loop_ops.metal`).
pub const ATTN_RES_COMBINE_F32_KERNEL: &str = "attn_res_combine_f32";
/// Coalesced `float4` 3/5-way row deinterleaver (`nn_loop_ops.metal`).
pub const SPLIT_ROWS_5WAY_F32_KERNEL: &str = "split_rows_5way_f32";
/// Small-batch (`2..=16`) exact-FP32-input `simdgroup_float8x8` BF16 matmul (`nn_loop_ops.metal`).
pub const BF16_MATMUL_F32_MMA_R8_KERNEL: &str = "bf16_matmul_f32_mma_r8";
/// Many-row (`> 16`) exact-FP32-input `simdgroup_float8x8` BF16 matmul (`nn_loop_ops.metal`).
pub const BF16_MATMUL_F32_MMA_KERNEL: &str = "bf16_matmul_f32_mma";
/// Multi-lane (`1..=8`) GQA-shared Split-KV BF16 attention (`nn_loop_ops.metal`).
pub const ATTN_RELPOS_BF16_KV_GQA_SPLIT_B8_KERNEL: &str = "attn_relpos_bf16_kv_gqa_split_b8";
/// General 8-simdgroup paged BF16 attention (`nn_loop_ops.metal`).
pub const ATTN_RELPOS_PAGED_BF16_KV_KERNEL: &str = "attn_relpos_paged_bf16_kv";
/// Single-lane GQA-shared Split-KV paged BF16 attention (`nn_loop_ops.metal`).
pub const ATTN_RELPOS_PAGED_BF16_KV_GQA_SPLIT_KERNEL: &str = "attn_relpos_paged_bf16_kv_gqa_split";
/// Single-pass 4-simdgroup per-Q-head paged BF16 attention (`head_dim == 128`, `nn_loop_ops.metal`).
pub const ATTN_RELPOS_PAGED_BF16_KV_SG4_HD128_KERNEL: &str = "attn_relpos_paged_bf16_kv_sg4_hd128";
/// Multi-lane (`1..=8`) GQA-shared Split-KV paged BF16 attention (`nn_loop_ops.metal`).
pub const ATTN_RELPOS_PAGED_BF16_KV_GQA_SPLIT_B8_KERNEL: &str =
    "attn_relpos_paged_bf16_kv_gqa_split_b8";
/// Split-KV partial merge + sinks + sigmoid gate (`nn_loop_ops.metal`).
pub const ATTN_RELPOS_BF16_KV_REDUCE_KERNEL: &str = "attn_relpos_bf16_kv_reduce";
/// Predicated partial-wave `FP32` `expert_y` scatter into canonical `[total_assign, hidden_size]` (`nn_moe_grouped.metal`).
pub const MOE_SCATTER_WAVE_Y_F32_KERNEL: &str = "moe_scatter_wave_y_f32";
/// Predicated partial-wave `BF16` `expert_y` scatter into canonical `[total_assign, hidden_size]` (`nn_moe_grouped.metal`).
pub const MOE_SCATTER_WAVE_Y_BF16_KERNEL: &str = "moe_scatter_wave_y_bf16";
/// Staged split `gate`/`up` (`u16` row elements) interleave into `pool.w13` slots (`nn_moe_grouped.metal`).
pub const MOE_INTERLEAVE_W13_SLOTS_KERNEL: &str = "moe_interleave_w13_slots";
/// Additive `257..=512`-expert deterministic top-k router (`nn_moe_grouped.metal`).
pub const MOE_ROUTE_TOPK_E512_F32_KERNEL: &str = "moe_route_topk_e512_f32";
/// Additive `257..=512`-expert single-TG (`512`-thread) indirect GEMV planner (`nn_moe_grouped.metal`).
pub const MOE_PLAN_INDIRECT_GEMV_E512_KERNEL: &str = "moe_plan_indirect_gemv_e512";
/// Additive `257..=512`-expert fused single-TG (`512`-thread) router + indirect GEMV planner (`nn_moe_grouped.metal`).
pub const MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_E512_F32_KERNEL: &str =
    "moe_route_topk_plan_indirect_gemv_e512_f32";
/// Additive `257..=512`-expert 3-bucket `{64, 32, 16}` exclusive scan and indirect grid emitter (`nn_moe_grouped.metal`).
pub const MOE_SCAN_E512_KERNEL: &str = "moe_scan_and_emit_buckets_e512";
/// Additive `257..=512`-expert 4-bucket `{128, 64, 32, 16}` exclusive scan and indirect grid emitter (`nn_moe_grouped.metal`).
pub const MOE_SCAN_4B_E512_KERNEL: &str = "moe_scan_and_emit_buckets_4b_e512";
/// Additive `257..=512`-expert single-TG (`512`-thread) zero-atomic 4-bucket planner for `num_tokens <= 128` (`nn_moe_grouped.metal`).
pub const MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL: &str = "moe_plan_tensor_4b_small_e512";
/// Transactional 512-thread (`16`-SG, 1-lane-per-expert) register top-k router + `expert_to_slot`
/// lookup + indirect grouped GEMV planner (`nn_moe_grouped.metal`).
pub const MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL: &str = "moe_route_remap_plan_e512_f32";

/// All additive `257..=512`-expert MoE router/planner/scan kernels (`nn_moe_grouped.metal`).
pub const MOE_E512_KERNELS: &[&str] = &[
    MOE_ROUTE_TOPK_E512_F32_KERNEL,
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_E512_F32_KERNEL,
    MOE_SCAN_E512_KERNEL,
    MOE_SCAN_4B_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL,
];

/// Attention feature bitmask flags matching `nn_loop_ops.metal`.
pub const ATTN_FLAG_SINKS: u32 = 1 << 0;
pub const ATTN_FLAG_GATE: u32 = 1 << 1;
pub const ATTN_FLAG_Q_CLIP: u32 = 1 << 2;
pub const ATTN_FLAG_Q_SCALE: u32 = 1 << 3;
pub const ATTN_FLAG_REL_POS: u32 = 1 << 4;
pub const ATTN_FLAG_REL_CLIP: u32 = 1 << 5;
pub const ATTN_FLAG_REL_SCALE: u32 = 1 << 6;
pub const ATTN_FLAG_LOG_SCALE: u32 = 1 << 7;
pub const ATTN_FLAG_CLIP_KEYS: u32 = 1 << 8;
pub const ATTN_FLAG_NORM_V: u32 = 1 << 9;
pub const ATTN_FLAG_BF16_KV: u32 = 1 << 10;

/// Return all kernel names needed to run looped-block, RelPos attention, and sparse MoE ops on GPU.
pub fn required_loop_ops_kernels() -> Vec<&'static str> {
    let mut names = Vec::with_capacity(
        LOOP_OPS_KERNELS.len()
            + MOE_GROUPED_KERNEL_FUNCTIONS.len()
            + super::relpos_prefill::MOE_TENSOR_KERNELS.len()
            + 32,
    );
    names.extend_from_slice(LOOP_OPS_KERNELS);
    names.extend_from_slice(MOE_GROUPED_KERNEL_FUNCTIONS);
    for &extra in &[
        super::RMSNORM_KERNEL,
        "embed",
        super::EMBED_GATHER_Q4_KERNEL,
        super::EMBED_GATHER_Q5_KERNEL,
        super::EMBED_GATHER_Q6_KERNEL,
        super::EMBED_GATHER_Q8_KERNEL,
        super::EMBED_GATHER_BF16_KERNEL,
        super::Q4_MMA_KERNEL,
        super::Q4_HALF_MMA_KERNEL,
        super::Q4_HALF_MMA_WIDE_KERNEL,
        super::MMA_F32_TO_F16_KERNEL,
        super::Q4_TENSOR_KERNEL,
        super::Q4_TENSOR_M64_KERNEL,
        super::Q4_TENSOR_M32_KERNEL,
        super::Q4_TENSOR_W4A8_KERNEL,
        super::Q4_TENSOR_W4A8_M64_KERNEL,
        super::Q4_TENSOR_W4A8_M32_KERNEL,
        super::F32_TO_F16_KERNEL,
        super::F32_TO_BF16_KERNEL,
        super::F32_TO_I8_G64_KERNEL,
        super::BF16_TO_I8_G64_KERNEL,
        "kv_compact_tree_paged_fp32",
        "kv_compact_tree_paged_bf16",
        "kv_compact_tree_paged_int8",
        super::Q5_ROW_KERNEL,
        super::Q5_SKINNY_KERNEL,
        super::Q5_MMA_KERNEL,
        super::relpos_prefill::Q5_TENSOR_KERNEL,
        super::relpos_prefill::Q5_TENSOR_M64_KERNEL,
        super::Q6_ROW_KERNEL,
        super::Q6_SKINNY_KERNEL,
        super::Q6_MMA_KERNEL,
        super::Q6_TENSOR_KERNEL,
        super::Q6_TENSOR_M64_KERNEL,
        super::Q6_TENSOR_M32_KERNEL,
        super::moe::Q6_MATMUL_SG_TENSOR_M32_KERNEL,
        super::Q6_TENSOR_SPLIT5_KERNEL,
        super::Q6_TENSOR_SPLIT5_M64_KERNEL,
        super::Q6_TENSOR_SPLIT5_M32_KERNEL,
        super::moe::Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL,
        super::Q8_ROW_KERNEL,
        super::Q8_SKINNY_KERNEL,
        super::Q8_MMA_KERNEL,
        super::Q8_TENSOR_KERNEL,
        super::Q8_TENSOR_M64_KERNEL,
        super::Q8_TENSOR_M32_KERNEL,
        super::moe::Q8_MATMUL_SG_TENSOR_M32_KERNEL,
        super::moe::Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
        super::BF16_TENSOR_KERNEL,
        super::BF16_BFLOAT_MMA_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_MMA_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_MMA_GQA_BQ8_B8_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_MMA_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_TENSOR_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA2_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA128_SPLIT_PREFIX_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL,
        super::relpos_prefill::RELPOS_PREQUANT_KV_BF16_TO_I8_HD128_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL,
        super::relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL,
        super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL,
        super::moe::ATTN_RELPOS_PAGED_MMA_INT8_HD128_KERNEL,
        super::moe::ATTN_RELPOS_PAGED_MMA_FP32_HD128_KERNEL,
        super::moe::ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_INT8_HD128_KERNEL,
        super::moe::ATTN_RELPOS_PAGED_TENSOR_INT8_HD128_KERNEL,
        super::moe::ATTN_RELPOS_PAGED_TENSOR_GQA2_INT8_HD128_KERNEL,
        super::moe::ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_TENSOR_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_TENSOR_M16_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_M16_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK4_M16_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK8_M16_KERNEL,
        super::moe::LOOP_DOWN_BF16_F16A_BATCHED_ROW_F16OUT_KERNEL,
        super::moe::LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_KERNEL,
        super::moe::LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_M16_KERNEL,
        super::moe::MOE_W13_Q4_IDX_TENSOR_M32_KERNEL,
        super::moe::MOE_W13_Q4_IDX_TENSOR_M16_KERNEL,
        super::moe::MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_F32_KERNEL,
        "moe_gemm_w2_q4_tensor_bf16_m128",
        "moe_gemm_w2_q4_tensor_bf16_m64",
        "moe_gemm_w2_q4_tensor_bf16_m32",
        "moe_gemm_w2_q4_tensor_bf16_m16",
        LOGIT_SOFTCAP_VEC4_F32_KERNEL,
        ADD_VEC4_F32_KERNEL,
        COPY_F32_KERNEL,
        COPY_VEC4_F32_KERNEL,
        SHORTCONV_VEC4_F32_KERNEL,
        SHORTCONV_RESIDUAL_F32_KERNEL,
        SHORTCONV_RESIDUAL_VEC4_F32_KERNEL,
        SHORTCONV_UPDATE_RING_VEC4_F32_KERNEL,
        SHORTCONV_BATCHED_F32_KERNEL,
        KV_PREP_CACHE_BATCHED_BF16_KERNEL,
        KV_PREP_PAGED_BATCHED_BF16_KERNEL,
        KV_CACHE_UPDATE_BATCHED_BF16_KERNEL,
        LOOP_CONTROLLER_MIX_BF16_R1_KERNEL,
        LOOP_CONTROLLER_MIX_BF16_MMA_R8_KERNEL,
        LOOP_CONTROLLER_MIX_BF16_MMA_KERNEL,
        ATTN_RES_SCORES_F32_KERNEL,
        ATTN_RES_COMBINE_F32_KERNEL,
        SPLIT_ROWS_5WAY_F32_KERNEL,
        BF16_MATMUL_F32_MMA_R8_KERNEL,
        BF16_MATMUL_F32_MMA_KERNEL,
        ATTN_RELPOS_BF16_KV_GQA_SPLIT_B8_KERNEL,
        ATTN_RELPOS_PAGED_BF16_KV_KERNEL,
        ATTN_RELPOS_PAGED_BF16_KV_GQA_SPLIT_KERNEL,
        ATTN_RELPOS_PAGED_BF16_KV_SG4_HD128_KERNEL,
        ATTN_RELPOS_PAGED_BF16_KV_GQA_SPLIT_B8_KERNEL,
        MOE_SCATTER_WAVE_Y_F32_KERNEL,
        MOE_SCATTER_WAVE_Y_BF16_KERNEL,
        MOE_INTERLEAVE_W13_SLOTS_KERNEL,
    ] {
        if !names.contains(&extra) {
            names.push(extra);
        }
    }
    for &extra in super::relpos_prefill::MOE_TENSOR_KERNELS {
        if !names.contains(&extra) {
            names.push(extra);
        }
    }
    for &extra in MOE_E512_KERNELS {
        if !names.contains(&extra) {
            names.push(extra);
        }
    }
    names
}

impl Encoder<'_> {
    /// Bind a compute pipeline and dispatch whole threadgroups from a GPU-populated
    /// `MTLDispatchThreadgroupsIndirectArguments` (`[u32; 3]`, 12 bytes, 4-byte aligned)
    /// at `indirect_offset_bytes` inside `indirect_buffer`.
    ///
    /// Inserts an explicit buffer memory barrier on `indirect_buffer` before the
    /// indirect dispatch so GPU planner writes earlier in the same encoder are
    /// guaranteed visible to the command processor.
    pub fn dispatch_threadgroups_indirect(
        &self,
        kernel: &'static str,
        indirect_buffer: &Buffer,
        indirect_offset_bytes: usize,
        threads: usize,
    ) -> Result<(), GpuError> {
        if threads == 0 || !threads.is_multiple_of(SIMDGROUP_WIDTH) || threads > MAX_THREADGROUP {
            return Err(GpuError::ThreadgroupShape {
                kernel: kernel.to_string(),
                threads,
            });
        }
        if !indirect_offset_bytes.is_multiple_of(4) {
            return Err(GpuError::Encode(format!(
                "indirect dispatch offset ({indirect_offset_bytes}) must be 4-byte aligned"
            )));
        }
        Range::check(
            indirect_offset_bytes,
            INDIRECT_ARGS_BYTES,
            indirect_buffer.len(),
        )?;

        if self.setting.is_some() {
            let family = if kernel.starts_with("moe_gem") {
                KernelFamily::Matmul
            } else {
                KernelFamily::classify(kernel)
            };
            self.note_dispatch(family, kernel)?;
        }
        let pipeline = self
            .device
            .pipelines
            .get(kernel)
            .ok_or_else(|| GpuError::MissingKernel(kernel.to_string()))?;

        self.buffer_barrier(indirect_buffer);
        let open = self.open();
        open.bind_pipeline(pipeline);
        let group = MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        };
        open.encoder.dispatch_threadgroups_indirect(
            &indirect_buffer.inner,
            indirect_buffer.span.start() + indirect_offset_bytes,
            group,
        );
        Ok(())
    }
}

metal_params! {
    #[allow(dead_code)]
    struct SituParams {
        rows: u32,
        cols: u32,
        gate_softcap: f32,
        up_softcap: f32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct LogitSoftcapParams {
        count: u32,
        cap: f32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct ShortConvParams {
        tokens: u32,
        channels: u32,
        kernel_size: u32,
        ring_slots: u32,
        step_offset: u32,
        num_heads: u32,
        has_dyn: u32,
        plain_scale: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct ShortConvRingUpdateParams {
        tokens: u32,
        channels: u32,
        ring_slots: u32,
        step_offset: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct ShortConvBatchedParams {
        pub channels: u32,
        pub kernel_size: u32,
        pub num_heads: u32,
        pub has_dyn: u32,
        pub plain_scale: u32,
        pub add_residual: u32,
        pub num_lanes: u32,
        pub use_vec4: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct KvPrepParams {
        tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        k_clip_threshold: f32,
        v_rms_eps: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct KvWriteParams {
        tokens: u32,
        kv_dim: u32,
        capacity: u32,
        start_pos: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct KvPrepCacheBatchedParams {
        num_kv_heads: u32,
        head_dim: u32,
        k_clip_threshold: f32,
        v_rms_eps: f32,
        is_ring: u32,
        num_lanes: u32,
        max_lane_rows: u32,
        write_cache: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct KvWriteBatchedParams {
        kv_dim: u32,
        is_ring: u32,
        num_lanes: u32,
        max_tail_rows: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct RelPosAttnParams {
        pub num_queries: u32,
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub start_pos: u32,
        pub window_size: u32,
        pub d_rel: u32,
        pub rel_extent: u32,
        pub flags: u32,
        pub log_n_floor: u32,
        pub log_alpha: f32,
        pub qk_clip_threshold: f32,
        pub rel_clip_threshold: f32,
        pub v_rms_eps: f32,
        pub pad0: u32,
        pub pad1: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct RelPosAttnBatchedParams {
        pub num_queries: u32,
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub start_pos: u32,
        pub window_size: u32,
        pub d_rel: u32,
        pub rel_extent: u32,
        pub flags: u32,
        pub log_n_floor: u32,
        pub log_alpha: f32,
        pub qk_clip_threshold: f32,
        pub rel_clip_threshold: f32,
        pub v_rms_eps: f32,
        pub pad0: u32,
        pub pad1: u32,
        pub num_lanes: u32,
        pub max_lane_rows: u32,
        pub pad_b0: u32,
        pub pad_b1: u32,
    }
}

impl RelPosAttnBatchedParams {
    #[inline]
    pub(crate) fn from_base(base: RelPosAttnParams, num_lanes: u32, max_lane_rows: u32) -> Self {
        Self {
            num_queries: base.num_queries,
            num_q_heads: base.num_q_heads,
            num_kv_heads: base.num_kv_heads,
            head_dim: base.head_dim,
            start_pos: base.start_pos,
            window_size: base.window_size,
            d_rel: base.d_rel,
            rel_extent: base.rel_extent,
            flags: base.flags,
            log_n_floor: base.log_n_floor,
            log_alpha: base.log_alpha,
            qk_clip_threshold: base.qk_clip_threshold,
            rel_clip_threshold: base.rel_clip_threshold,
            v_rms_eps: base.v_rms_eps,
            pad0: base.pad0,
            pad1: base.pad1,
            num_lanes,
            max_lane_rows,
            pad_b0: 0,
            pad_b1: 0,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct KvPrepPagedBatchedParams {
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        page_size: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_lanes: u32,
        max_lane_rows: u32,
        k_clip_threshold: f32,
        v_rms_eps: f32,
        pad0: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct RelPosPagedAttnParams {
        pub num_queries: u32,
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub start_pos: u32,
        pub window_size: u32,
        pub d_rel: u32,
        pub rel_extent: u32,
        pub flags: u32,
        pub log_n_floor: u32,
        pub log_alpha: f32,
        pub qk_clip_threshold: f32,
        pub rel_clip_threshold: f32,
        pub v_rms_eps: f32,
        pub pad0: u32,
        pub pad1: u32,
        pub slot_bytes: u64,
        pub k_offset: u32,
        pub v_offset: u32,
        pub page_size: u32,
        pub max_pages: u32,
    }
}

impl RelPosPagedAttnParams {
    #[inline]
    pub(crate) fn from_base(
        base: RelPosAttnParams,
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        page_size: u32,
        max_pages: u32,
    ) -> Self {
        Self {
            num_queries: base.num_queries,
            num_q_heads: base.num_q_heads,
            num_kv_heads: base.num_kv_heads,
            head_dim: base.head_dim,
            start_pos: base.start_pos,
            window_size: base.window_size,
            d_rel: base.d_rel,
            rel_extent: base.rel_extent,
            flags: base.flags,
            log_n_floor: base.log_n_floor,
            log_alpha: base.log_alpha,
            qk_clip_threshold: base.qk_clip_threshold,
            rel_clip_threshold: base.rel_clip_threshold,
            v_rms_eps: base.v_rms_eps,
            pad0: base.pad0,
            pad1: base.pad1,
            slot_bytes,
            k_offset,
            v_offset,
            page_size,
            max_pages,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct RelPosPagedAttnBatchedParams {
        pub num_queries: u32,
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub start_pos: u32,
        pub window_size: u32,
        pub d_rel: u32,
        pub rel_extent: u32,
        pub flags: u32,
        pub log_n_floor: u32,
        pub log_alpha: f32,
        pub qk_clip_threshold: f32,
        pub rel_clip_threshold: f32,
        pub v_rms_eps: f32,
        pub pad0: u32,
        pub pad1: u32,
        pub slot_bytes: u64,
        pub k_offset: u32,
        pub v_offset: u32,
        pub page_size: u32,
        pub max_pages: u32,
        pub num_lanes: u32,
        pub max_lane_rows: u32,
    }
}

impl RelPosPagedAttnBatchedParams {
    #[inline]
    pub(crate) fn from_paged(
        paged: RelPosPagedAttnParams,
        num_lanes: u32,
        max_lane_rows: u32,
    ) -> Self {
        Self {
            num_queries: paged.num_queries,
            num_q_heads: paged.num_q_heads,
            num_kv_heads: paged.num_kv_heads,
            head_dim: paged.head_dim,
            start_pos: paged.start_pos,
            window_size: paged.window_size,
            d_rel: paged.d_rel,
            rel_extent: paged.rel_extent,
            flags: paged.flags,
            log_n_floor: paged.log_n_floor,
            log_alpha: paged.log_alpha,
            qk_clip_threshold: paged.qk_clip_threshold,
            rel_clip_threshold: paged.rel_clip_threshold,
            v_rms_eps: paged.v_rms_eps,
            pad0: paged.pad0,
            pad1: paged.pad1,
            slot_bytes: paged.slot_bytes,
            k_offset: paged.k_offset,
            v_offset: paged.v_offset,
            page_size: paged.page_size,
            max_pages: paged.max_pages,
            num_lanes,
            max_lane_rows,
        }
    }
}

metal_params! {
    /// Fixed-capacity `uint4[MAX_BATCHED_STATE_LANES]` per-lane metadata array
    /// passed to multi-lane (`1..=8`) kernels via `constant uint4*`.
    #[allow(dead_code)]
    pub(crate) struct BatchedLaneMeta {
        pub lanes: [[u32; 4]; MAX_BATCHED_STATE_LANES],
    }
}

impl BatchedLaneMeta {
    #[inline]
    pub(crate) fn zeroed() -> Self {
        Self {
            lanes: [[0u32; 4]; MAX_BATCHED_STATE_LANES],
        }
    }

    pub(crate) fn from_shortconv_lanes(lanes: &[ShortConvLaneSlice<'_>]) -> Self {
        let mut out = Self::zeroed();
        for (dst, l) in out.lanes.iter_mut().zip(lanes.iter()) {
            *dst = [
                l.row_offset as u32,
                l.rows as u32,
                l.ring_slots as u32,
                l.step_offset as u32,
            ];
        }
        out
    }

    pub(crate) fn from_paged_kv_lanes(lanes: &[RelPosPagedLaneSlice<'_>]) -> Self {
        let mut out = Self::zeroed();
        for (dst, l) in out.lanes.iter_mut().zip(lanes.iter()) {
            *dst = [
                l.row_offset as u32,
                l.rows as u32,
                l.start_pos as u32,
                l.max_pages as u32,
            ];
        }
        out
    }

    pub(crate) fn from_paged_attn_lanes(lanes: &[RelPosPagedLaneSlice<'_>]) -> Self {
        let mut out = Self::zeroed();
        for (dst, l) in out.lanes.iter_mut().zip(lanes.iter()) {
            *dst = [
                l.row_offset as u32,
                l.rows as u32,
                l.start_pos as u32,
                l.window_size.unwrap_or(0) as u32,
            ];
        }
        out
    }

    #[inline]
    pub(crate) fn as_bytes_for(&self, lane_count: usize) -> &[u8] {
        &self.as_bytes()[..lane_count * core::mem::size_of::<[u32; 4]>()]
    }
}

metal_params! {
    /// Fixed-capacity `uint[MAX_BATCHED_STATE_LANES]` per-lane `max_pages` array
    /// passed to multi-lane (`1..=8`) paged kernels via `constant uint*`.
    #[allow(dead_code)]
    pub(crate) struct BatchedLaneMaxPages {
        pub max_pages: [u32; MAX_BATCHED_STATE_LANES],
    }
}

impl BatchedLaneMaxPages {
    #[inline]
    pub(crate) fn zeroed() -> Self {
        Self {
            max_pages: [0u32; MAX_BATCHED_STATE_LANES],
        }
    }

    pub(crate) fn from_paged_lanes(lanes: &[RelPosPagedLaneSlice<'_>]) -> Self {
        let mut out = Self::zeroed();
        for (dst, l) in out.max_pages.iter_mut().zip(lanes.iter()) {
            *dst = l.max_pages as u32;
        }
        out
    }

    #[inline]
    pub(crate) fn as_bytes_for(&self, lane_count: usize) -> &[u8] {
        &self.as_bytes()[..lane_count * core::mem::size_of::<u32>()]
    }
}

metal_params! {
    #[allow(dead_code)]
    struct LoopConcatParams {
        rows: u32,
        hidden_size: u32,
        eps: f32,
        pad0: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct LoopControllerMixParams {
        rows: u32,
        hidden_size: u32,
        rank: u32,
        pad0: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct AttnResParams {
        pub rows: u32,
        pub hidden_size: u32,
        pub num_blocks: u32,
        pub num_queries: u32,
        pub normalize_values: u32,
        pub eps: f32,
        pub q_major: u32,
        pub fuse_flags: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct SplitRows5Params {
        rows: u32,
        total_cols4: u32,
        end0_4: u32,
        end1_4: u32,
        end2_4: u32,
        end3_4: u32,
        num_outputs: u32,
        pad0: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct MoeRouterParams {
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        scoring: u32,
        has_bias: u32,
        norm_topk_prob: u32,
        route_scale: f32,
        pad0: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct MoePlanParams {
        pub num_tokens: u32,
        pub num_experts: u32,
        pub top_k: u32,
        pub hidden_size: u32,
        pub intermediate_size: u32,
        pub w13_groups_x: u32,
        pub w2_groups_x: u32,
        pub max_tile_tokens: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct MoeExecParams {
        pub num_tokens: u32,
        pub hidden_size: u32,
        pub intermediate_size: u32,
        pub act_kind: u32,
        pub gate_softcap: f32,
        pub up_softcap: f32,
        pub shared_slot: u32,
        pub flags: u32,
    }
}

metal_params! {
    /// Mirrors `struct MoeTensorExecParams` (`nn_linear_tensor.metal`) for W4A8
    /// tensor MoE prefill where the trailing two words carry activation storage row strides.
    #[allow(dead_code)]
    pub(crate) struct MoeTensorExecParams {
        pub num_tokens: u32,
        pub hidden_size: u32,
        pub intermediate_size: u32,
        pub act_kind: u32,
        pub gate_softcap: f32,
        pub up_softcap: f32,
        pub x_storage_rows: u32,
        pub inter_storage_rows: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    pub(crate) struct MoeCombineParams {
        pub num_tokens: u32,
        pub hidden_size: u32,
        pub top_k: u32,
        pub use_vec4: u32,
    }
}

pub(crate) fn check_buf_bytes(buf: &Buffer, needed: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < needed {
        return Err(GpuError::Encode(format!(
            "{label} needs {needed} bytes, buffer has {}",
            buf.len()
        )));
    }
    Ok(())
}

pub(crate) fn check_buf_align16(buf: &Buffer, label: &str) -> Result<(), GpuError> {
    if !buf.span_offset().is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "{label} buffer span_offset ({}) must be 16-byte aligned",
            buf.span_offset()
        )));
    }
    Ok(())
}

fn checked_f32_bytes(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte size overflow")))
}

fn checked_bf16_bytes(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte size overflow")))
}

// ---------------------------------------------------------------------------
// 1. Softcapped SITU, Logit Softcap & Bounds-Checked Add
// ---------------------------------------------------------------------------

/// Dispatch `situ_f32` over separate `gate` and `up` (`[rows, cols]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_situ(
    encoder: &Encoder<'_>,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    rows: usize,
    cols: usize,
    gate_softcap: f32,
    up_softcap: f32,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 {
        return Err(GpuError::Encode(
            "SITU rows and cols must be non-zero".into(),
        ));
    }
    if !gate_softcap.is_finite()
        || gate_softcap <= 0.0
        || !up_softcap.is_finite()
        || up_softcap <= 0.0
    {
        return Err(GpuError::Encode(
            "SITU softcaps must be finite and positive".into(),
        ));
    }
    let bytes = checked_f32_bytes(rows, cols, "SITU")?;
    let count = rows * cols;
    check_buf_bytes(gate, bytes, "SITU gate")?;
    check_buf_bytes(up, bytes, "SITU up")?;
    check_buf_bytes(out, bytes, "SITU out")?;

    let params = SituParams {
        rows: u32::try_from(rows).map_err(|_| GpuError::Encode("rows > u32".into()))?,
        cols: u32::try_from(cols).map_err(|_| GpuError::Encode("cols > u32".into()))?,
        gate_softcap,
        up_softcap,
    };

    encoder.bind(0, gate);
    encoder.bind(1, up);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d("situ_f32", count)
}

/// Dispatch `situ_gate_up_f32` over interleaved `gate_up` (`[rows, 2 * cols]`) -> `out` (`[rows, cols]`).
pub fn encode_situ_gate_up(
    encoder: &Encoder<'_>,
    gate_up: &Buffer,
    out: &Buffer,
    rows: usize,
    cols: usize,
    gate_softcap: f32,
    up_softcap: f32,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 {
        return Err(GpuError::Encode(
            "SITU rows and cols must be non-zero".into(),
        ));
    }
    if !gate_softcap.is_finite()
        || gate_softcap <= 0.0
        || !up_softcap.is_finite()
        || up_softcap <= 0.0
    {
        return Err(GpuError::Encode(
            "SITU softcaps must be finite and positive".into(),
        ));
    }
    let out_bytes = checked_f32_bytes(rows, cols, "SITU out")?;
    let in_bytes = out_bytes
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode("SITU gate_up byte overflow".into()))?;
    check_buf_bytes(gate_up, in_bytes, "SITU gate_up")?;
    check_buf_bytes(out, out_bytes, "SITU out")?;

    let params = SituParams {
        rows: u32::try_from(rows).map_err(|_| GpuError::Encode("rows > u32".into()))?,
        cols: u32::try_from(cols).map_err(|_| GpuError::Encode("cols > u32".into()))?,
        gate_softcap,
        up_softcap,
    };

    encoder.bind(0, gate_up);
    encoder.bind(1, out);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch("situ_gate_up_f32", cols, rows, 1)
}

/// Dispatch `logit_softcap_f32` (`dst[i] = cap * tanh(src[i] / cap)`).
pub fn encode_logit_softcap(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
    cap: f32,
) -> Result<(), GpuError> {
    if count == 0 {
        return Err(GpuError::Encode(
            "logit softcap count must be non-zero".into(),
        ));
    }
    if !cap.is_finite() || cap <= 0.0 {
        return Err(GpuError::Encode(
            "logit softcap must be finite and positive".into(),
        ));
    }
    let bytes = checked_f32_bytes(count, 1, "logit softcap")?;
    check_buf_bytes(src, bytes, "logit softcap src")?;
    check_buf_bytes(dst, bytes, "logit softcap dst")?;

    let params = LogitSoftcapParams {
        count: u32::try_from(count).map_err(|_| GpuError::Encode("count > u32".into()))?,
        cap,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_bytes(2, params.as_bytes());
    if count.is_multiple_of(4) && count >= 256 {
        let count4 = count / 4;
        return encoder.dispatch_threadgroups(
            LOGIT_SOFTCAP_VEC4_F32_KERNEL,
            count4.div_ceil(256),
            1,
            256,
        );
    }
    encoder.dispatch_1d("logit_softcap_f32", count)
}

/// Bounds-checked elementwise `out[i] = a[i] + b[i]` over `count` floats.
pub fn encode_add_f32(
    encoder: &Encoder<'_>,
    a: &Buffer,
    b: &Buffer,
    out: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Err(GpuError::Encode("add count must be non-zero".into()));
    }
    let bytes = checked_f32_bytes(count, 1, "add_f32")?;
    check_buf_bytes(a, bytes, "add_f32 a")?;
    check_buf_bytes(b, bytes, "add_f32 b")?;
    check_buf_bytes(out, bytes, "add_f32 out")?;

    encoder.bind(0, a);
    encoder.bind(1, b);
    encoder.bind(2, out);
    if count.is_multiple_of(4) && count >= 256 {
        let count4 = count / 4;
        encoder.set_u32(
            3,
            u32::try_from(count4).map_err(|_| GpuError::Encode("count4 > u32".into()))?,
        );
        return encoder.dispatch_threadgroups(ADD_VEC4_F32_KERNEL, count4.div_ceil(256), 1, 256);
    }
    encoder.set_u32(
        3,
        u32::try_from(count).map_err(|_| GpuError::Encode("count > u32".into()))?,
    );
    encoder.dispatch_1d("add_f32", count)
}

/// Bounds-checked elementwise `dst[i] = src[i]` over `count` floats (`0 B` zero-buffer scratch).
pub fn encode_copy_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Err(GpuError::Encode("copy count must be non-zero".into()));
    }
    let bytes = checked_f32_bytes(count, 1, "copy_f32")?;
    check_buf_bytes(src, bytes, "copy_f32 src")?;
    check_buf_bytes(dst, bytes, "copy_f32 dst")?;

    encoder.bind(0, src);
    encoder.bind(1, dst);
    if count.is_multiple_of(4) && count >= 256 {
        let count4 = count / 4;
        encoder.set_u32(
            2,
            u32::try_from(count4).map_err(|_| GpuError::Encode("count4 > u32".into()))?,
        );
        return encoder.dispatch_threadgroups(COPY_VEC4_F32_KERNEL, count4.div_ceil(256), 1, 256);
    }
    encoder.set_u32(
        2,
        u32::try_from(count).map_err(|_| GpuError::Encode("count > u32".into()))?,
    );
    encoder.dispatch_1d(COPY_F32_KERNEL, count)
}

// ---------------------------------------------------------------------------
// 2. Parallel Causal Depthwise ShortConv + Speculative Ring
// ---------------------------------------------------------------------------

/// Descriptor for a batched causal `ShortConv` step + ring state update.
#[derive(Debug, Clone, Copy)]
pub struct ShortConvLaunch {
    pub tokens: usize,
    pub channels: usize,
    pub kernel_size: usize,
    pub ring_slots: usize,
    pub step_offset: usize,
    pub plain_scale: bool,
}

/// Encode `shortconv_f32` followed by `shortconv_update_ring_f32`.
///
/// `x` and `out` must not alias `ring`. Optional `dynamic_taps` provides `(dyn_buf, num_heads)`
/// where `dyn_buf` holds `[tokens, num_heads * kernel_size]` `f32` values.
pub fn encode_shortconv(
    encoder: &Encoder<'_>,
    cfg: ShortConvLaunch,
    x: &Buffer,
    ring: &Buffer,
    static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, usize)>,
    out: &Buffer,
) -> Result<(), GpuError> {
    if cfg.tokens == 0 || cfg.channels == 0 || cfg.kernel_size == 0 || cfg.ring_slots == 0 {
        return Err(GpuError::Encode(
            "ShortConv tokens, channels, kernel_size, and ring_slots must be non-zero".into(),
        ));
    }
    if cfg.ring_slots < cfg.kernel_size {
        return Err(GpuError::Encode(format!(
            "ShortConv ring_slots ({}) must be >= kernel_size ({})",
            cfg.ring_slots, cfg.kernel_size
        )));
    }
    let io_bytes = checked_f32_bytes(cfg.tokens, cfg.channels, "ShortConv io")?;
    let ring_bytes = checked_f32_bytes(cfg.ring_slots, cfg.channels, "ShortConv ring")?;
    let sw_bytes = checked_f32_bytes(cfg.channels, cfg.kernel_size, "ShortConv static_w")?;
    check_buf_bytes(x, io_bytes, "ShortConv x")?;
    check_buf_bytes(out, io_bytes, "ShortConv out")?;
    check_buf_bytes(ring, ring_bytes, "ShortConv ring")?;
    check_buf_bytes(static_weights, sw_bytes, "ShortConv static_w")?;

    let (dyn_buf, num_heads, has_dyn) = match dynamic_taps {
        Some((db, nh)) => {
            if nh == 0 || !cfg.channels.is_multiple_of(nh) {
                return Err(GpuError::Encode(format!(
                    "ShortConv channels ({}) must be divisible by num_heads ({nh})",
                    cfg.channels
                )));
            }
            let dt_bytes =
                checked_f32_bytes(cfg.tokens, nh * cfg.kernel_size, "ShortConv dyn_taps")?;
            check_buf_bytes(db, dt_bytes, "ShortConv dyn_taps")?;
            (db, nh, 1u32)
        }
        None => (static_weights, 1usize, 0u32),
    };

    let end_step = cfg
        .step_offset
        .checked_add(cfg.tokens)
        .ok_or_else(|| GpuError::Encode("ShortConv step_offset overflow".into()))?;
    let _ = u32::try_from(end_step)
        .map_err(|_| GpuError::Encode("ShortConv step_offset + tokens exceeds u32".into()))?;

    let params = ShortConvParams {
        tokens: cfg.tokens as u32,
        channels: cfg.channels as u32,
        kernel_size: cfg.kernel_size as u32,
        ring_slots: cfg.ring_slots as u32,
        step_offset: cfg.step_offset as u32,
        num_heads: num_heads as u32,
        has_dyn,
        plain_scale: u32::from(cfg.plain_scale),
    };

    encoder.bind(0, x);
    encoder.bind(1, ring);
    encoder.bind(2, static_weights);
    encoder.bind(3, dyn_buf);
    encoder.bind(4, out);
    encoder.set_bytes(5, params.as_bytes());
    let can_vec4 =
        cfg.tokens > 1 && cfg.channels.is_multiple_of(4) && cfg.kernel_size == 4 && has_dyn == 0;
    if can_vec4 {
        encoder.dispatch(SHORTCONV_VEC4_F32_KERNEL, cfg.channels / 4, cfg.tokens, 1)?;
    } else {
        encoder.dispatch("shortconv_f32", cfg.channels, cfg.tokens, 1)?;
    }
    if cfg.tokens == 1 {
        return Ok(());
    }

    let tail_len = cfg.tokens.min(cfg.ring_slots);
    let ring_params = ShortConvRingUpdateParams {
        tokens: cfg.tokens as u32,
        channels: cfg.channels as u32,
        ring_slots: cfg.ring_slots as u32,
        step_offset: cfg.step_offset as u32,
    };

    encoder.bind(0, x);
    encoder.bind(1, ring);
    encoder.set_bytes(2, ring_params.as_bytes());
    if cfg.channels.is_multiple_of(4) {
        encoder.dispatch(
            SHORTCONV_UPDATE_RING_VEC4_F32_KERNEL,
            cfg.channels / 4,
            tail_len,
            1,
        )
    } else {
        encoder.dispatch("shortconv_update_ring_f32", cfg.channels, tail_len, 1)
    }
}

/// Encode `shortconv_residual_f32` (`out = residual + shortconv(x)`) followed by ring update.
#[allow(clippy::too_many_arguments)]
pub fn encode_shortconv_residual(
    encoder: &Encoder<'_>,
    cfg: ShortConvLaunch,
    x: &Buffer,
    ring: &Buffer,
    static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, usize)>,
    residual: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if cfg.tokens == 0 || cfg.channels == 0 || cfg.kernel_size == 0 || cfg.ring_slots == 0 {
        return Err(GpuError::Encode(
            "ShortConv tokens, channels, kernel_size, and ring_slots must be non-zero".into(),
        ));
    }
    if cfg.ring_slots < cfg.kernel_size {
        return Err(GpuError::Encode(format!(
            "ShortConv ring_slots ({}) must be >= kernel_size ({})",
            cfg.ring_slots, cfg.kernel_size
        )));
    }
    let io_bytes = checked_f32_bytes(cfg.tokens, cfg.channels, "ShortConv io")?;
    let ring_bytes = checked_f32_bytes(cfg.ring_slots, cfg.channels, "ShortConv ring")?;
    let sw_bytes = checked_f32_bytes(cfg.channels, cfg.kernel_size, "ShortConv static_w")?;
    check_buf_bytes(x, io_bytes, "ShortConv x")?;
    check_buf_bytes(residual, io_bytes, "ShortConv residual")?;
    check_buf_bytes(out, io_bytes, "ShortConv out")?;
    check_buf_bytes(ring, ring_bytes, "ShortConv ring")?;
    check_buf_bytes(static_weights, sw_bytes, "ShortConv static_w")?;

    let (dyn_buf, num_heads, has_dyn) = match dynamic_taps {
        Some((db, nh)) => {
            if nh == 0 || !cfg.channels.is_multiple_of(nh) {
                return Err(GpuError::Encode(format!(
                    "ShortConv channels ({}) must be divisible by num_heads ({nh})",
                    cfg.channels
                )));
            }
            let dt_bytes =
                checked_f32_bytes(cfg.tokens, nh * cfg.kernel_size, "ShortConv dyn_taps")?;
            check_buf_bytes(db, dt_bytes, "ShortConv dyn_taps")?;
            (db, nh, 1u32)
        }
        None => (static_weights, 1usize, 0u32),
    };

    let end_step = cfg
        .step_offset
        .checked_add(cfg.tokens)
        .ok_or_else(|| GpuError::Encode("ShortConv step_offset overflow".into()))?;
    let _ = u32::try_from(end_step)
        .map_err(|_| GpuError::Encode("ShortConv step_offset + tokens exceeds u32".into()))?;

    let params = ShortConvParams {
        tokens: cfg.tokens as u32,
        channels: cfg.channels as u32,
        kernel_size: cfg.kernel_size as u32,
        ring_slots: cfg.ring_slots as u32,
        step_offset: cfg.step_offset as u32,
        num_heads: num_heads as u32,
        has_dyn,
        plain_scale: u32::from(cfg.plain_scale),
    };

    encoder.bind(0, x);
    encoder.bind(1, ring);
    encoder.bind(2, static_weights);
    encoder.bind(3, dyn_buf);
    encoder.bind(4, residual);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    let can_vec4 =
        cfg.tokens > 1 && cfg.channels.is_multiple_of(4) && cfg.kernel_size == 4 && has_dyn == 0;
    if can_vec4 {
        encoder.dispatch(
            SHORTCONV_RESIDUAL_VEC4_F32_KERNEL,
            cfg.channels / 4,
            cfg.tokens,
            1,
        )?;
    } else {
        encoder.dispatch(SHORTCONV_RESIDUAL_F32_KERNEL, cfg.channels, cfg.tokens, 1)?;
    }
    if cfg.tokens == 1 {
        return Ok(());
    }

    let tail_len = cfg.tokens.min(cfg.ring_slots);
    let ring_params = ShortConvRingUpdateParams {
        tokens: cfg.tokens as u32,
        channels: cfg.channels as u32,
        ring_slots: cfg.ring_slots as u32,
        step_offset: cfg.step_offset as u32,
    };

    encoder.bind(0, x);
    encoder.bind(1, ring);
    encoder.set_bytes(2, ring_params.as_bytes());
    if cfg.channels.is_multiple_of(4) {
        encoder.dispatch(
            SHORTCONV_UPDATE_RING_VEC4_F32_KERNEL,
            cfg.channels / 4,
            tail_len,
            1,
        )
    } else {
        encoder.dispatch("shortconv_update_ring_f32", cfg.channels, tail_len, 1)
    }
}

/// Per-lane descriptor for [`encode_shortconv_batched`].
#[derive(Clone, Copy)]
pub struct ShortConvLaneSlice<'a> {
    pub row_offset: usize,
    pub rows: usize,
    pub ring_slots: usize,
    pub step_offset: usize,
    pub ring: &'a Buffer,
}

/// Multi-lane (`1..=8`) shift-register causal `ShortConv` + fused ring state update
/// + optional `residual` add in a single dispatch (`rows <= 16`, `kernel_size <= 9`).
#[allow(clippy::too_many_arguments)]
pub fn encode_shortconv_batched(
    encoder: &Encoder<'_>,
    total_tokens: usize,
    channels: usize,
    kernel_size: usize,
    plain_scale: bool,
    x: &Buffer,
    static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, usize)>,
    residual: Option<&Buffer>,
    out: &Buffer,
    lanes: &[ShortConvLaneSlice<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty()
        || lanes.len() > MAX_BATCHED_STATE_LANES
        || total_tokens == 0
        || channels == 0
        || kernel_size == 0
        || kernel_size > 9
    {
        return Err(GpuError::Encode(
            "invalid encode_shortconv_batched dimensions or lane count".into(),
        ));
    }
    let io_bytes = checked_f32_bytes(total_tokens, channels, "ShortConv batched io")?;
    let sw_bytes = checked_f32_bytes(channels, kernel_size, "ShortConv batched static_w")?;
    check_buf_bytes(x, io_bytes, "ShortConv batched x")?;
    check_buf_bytes(out, io_bytes, "ShortConv batched out")?;
    check_buf_bytes(static_weights, sw_bytes, "ShortConv batched static_w")?;
    if let Some(res) = residual {
        check_buf_bytes(res, io_bytes, "ShortConv batched residual")?;
    }

    let (dyn_buf, num_heads, has_dyn) = match dynamic_taps {
        Some((db, nh)) => {
            if nh == 0 || !channels.is_multiple_of(nh) {
                return Err(GpuError::Encode(format!(
                    "ShortConv channels ({channels}) must be divisible by num_heads ({nh})"
                )));
            }
            let dt_bytes =
                checked_f32_bytes(total_tokens, nh * kernel_size, "ShortConv batched dyn")?;
            check_buf_bytes(db, dt_bytes, "ShortConv batched dyn")?;
            (db, nh, 1u32)
        }
        None => (static_weights, 1usize, 0u32),
    };

    for l in lanes {
        if l.rows == 0
            || l.rows > MAX_SHORTCONV_BATCHED_ROWS
            || l.ring_slots < kernel_size
            || l.row_offset.saturating_add(l.rows) > total_tokens
        {
            return Err(GpuError::Encode("invalid ShortConvLaneSlice bounds".into()));
        }
        let ring_bytes = checked_f32_bytes(l.ring_slots, channels, "ShortConv lane ring")?;
        check_buf_bytes(l.ring, ring_bytes, "ShortConv lane ring")?;
        let end_step = l
            .step_offset
            .checked_add(l.rows)
            .ok_or_else(|| GpuError::Encode("ShortConv step_offset overflow".into()))?;
        let _ = u32::try_from(end_step)
            .map_err(|_| GpuError::Encode("ShortConv step_offset exceeds u32".into()))?;
    }

    let use_vec4 = channels.is_multiple_of(4) && kernel_size == 4 && has_dyn == 0;
    let params = ShortConvBatchedParams {
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        num_heads: num_heads as u32,
        has_dyn,
        plain_scale: u32::from(plain_scale),
        add_residual: u32::from(residual.is_some()),
        num_lanes: lanes.len() as u32,
        use_vec4: u32::from(use_vec4),
    };

    let mut lane_meta = BatchedLaneMeta::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.ring_slots as u32,
            l.step_offset as u32,
        ];
    }

    encoder.bind(0, x);
    encoder.bind(1, static_weights);
    encoder.bind(2, dyn_buf);
    encoder.bind(3, residual.unwrap_or(x));
    encoder.bind(4, out);
    let fallback_ring = lanes[0].ring;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(5 + idx, lanes.get(idx).map_or(fallback_ring, |l| l.ring));
    }
    encoder.set_bytes(13, params.as_bytes());
    encoder.set_bytes(14, lane_meta.as_bytes_for(lanes.len()));
    if use_vec4 {
        let d4 = channels / 4;
        encoder.dispatch_threadgroups(
            SHORTCONV_BATCHED_F32_KERNEL,
            d4.div_ceil(32),
            lanes.len(),
            32,
        )
    } else {
        encoder.dispatch_threadgroups(
            SHORTCONV_BATCHED_F32_KERNEL,
            channels.div_ceil(256),
            lanes.len(),
            256,
        )
    }
}

// ---------------------------------------------------------------------------
// 3. KV Post-ShortConv Prep, Cache Updates & Hybrid SWA/Global Attention
// ---------------------------------------------------------------------------

/// Per-KV-head `K` L2 clipping + headless `V` RMSNorm (`[tokens, num_kv_heads * head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_prep(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    v_in: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
    tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    k_clip_threshold: f32,
    v_rms_eps: f32,
) -> Result<(), GpuError> {
    if tokens == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(GpuError::Encode(
            "KV prep dimensions must be non-zero".into(),
        ));
    }
    if !k_clip_threshold.is_finite()
        || k_clip_threshold <= 0.0
        || !v_rms_eps.is_finite()
        || v_rms_eps <= 0.0
    {
        return Err(GpuError::Encode(
            "KV prep threshold and eps must be finite and positive".into(),
        ));
    }
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("kv_dim overflow".into()))?;
    let bytes = checked_f32_bytes(tokens, kv_dim, "KV prep")?;
    check_buf_bytes(k_in, bytes, "KV prep k_in")?;
    check_buf_bytes(v_in, bytes, "KV prep v_in")?;
    check_buf_bytes(k_out, bytes, "KV prep k_out")?;
    check_buf_bytes(v_out, bytes, "KV prep v_out")?;

    let params = KvPrepParams {
        tokens: tokens as u32,
        num_kv_heads: num_kv_heads as u32,
        head_dim: head_dim as u32,
        k_clip_threshold,
        v_rms_eps,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, k_in);
    encoder.bind(1, v_in);
    encoder.bind(2, k_out);
    encoder.bind(3, v_out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups("kv_prep_f32", num_kv_heads, tokens, 32)
}

/// Per-lane BF16 KV cache/ring descriptor for [`encode_kv_prep_cache_batched_bf16`]
/// and [`encode_kv_cache_update_batched_bf16`].
#[derive(Clone, Copy)]
pub struct KvCacheLaneSlice<'a> {
    pub row_offset: usize,
    pub rows: usize,
    pub capacity: usize,
    pub start_pos: usize,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
}

/// Multi-lane (`1..=8`) fused `kv_prep` (`K` L2 clip + `V` RMSNorm) + optional BF16 cache write.
///
/// Returns `Ok(true)` when the BF16 KV cache/ring was updated inside this kernel, or `Ok(false)`
/// when `is_ring` had a multi-token wraparound (`rows > 1 && start_pos + rows > capacity`) so the
/// caller must invoke [`encode_kv_cache_update_batched_bf16`] *after* SWA attention finishes.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_prep_cache_batched_bf16(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    v_in: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
    total_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    k_clip_threshold: f32,
    v_rms_eps: f32,
    is_ring: bool,
    lanes: &[KvCacheLaneSlice<'_>],
) -> Result<bool, GpuError> {
    if lanes.is_empty()
        || lanes.len() > MAX_BATCHED_STATE_LANES
        || total_tokens == 0
        || num_kv_heads == 0
        || head_dim == 0
    {
        return Err(GpuError::Encode(
            "invalid encode_kv_prep_cache_batched_bf16 dimensions".into(),
        ));
    }
    if !k_clip_threshold.is_finite()
        || k_clip_threshold <= 0.0
        || !v_rms_eps.is_finite()
        || v_rms_eps <= 0.0
    {
        return Err(GpuError::Encode(
            "KV prep threshold and eps must be finite and positive".into(),
        ));
    }
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("kv_dim overflow".into()))?;
    let bytes = checked_f32_bytes(total_tokens, kv_dim, "KV prep batched")?;
    check_buf_bytes(k_in, bytes, "KV prep k_in")?;
    check_buf_bytes(v_in, bytes, "KV prep v_in")?;
    check_buf_bytes(k_out, bytes, "KV prep k_out")?;
    check_buf_bytes(v_out, bytes, "KV prep v_out")?;

    let mut max_lane_rows = 0usize;
    let mut safe_pre_attn_cache_write = true;
    for l in lanes {
        if l.rows == 0 || l.capacity == 0 || l.row_offset.saturating_add(l.rows) > total_tokens {
            return Err(GpuError::Encode("invalid KvCacheLaneSlice bounds".into()));
        }
        let end_pos = l
            .start_pos
            .checked_add(l.rows)
            .ok_or_else(|| GpuError::Encode("KV start_pos overflow".into()))?;
        if !is_ring && end_pos > l.capacity {
            return Err(GpuError::Encode(format!(
                "global KV end_pos ({end_pos}) exceeds capacity ({})",
                l.capacity
            )));
        }
        if is_ring && l.rows > 1 && end_pos > l.capacity {
            safe_pre_attn_cache_write = false;
        }
        let cache_bytes = checked_bf16_bytes(l.capacity, kv_dim, "KV lane cache")?;
        check_buf_bytes(l.k_cache, cache_bytes, "KV lane k_cache")?;
        check_buf_bytes(l.v_cache, cache_bytes, "KV lane v_cache")?;
        max_lane_rows = max_lane_rows.max(l.rows);
    }

    let params = KvPrepCacheBatchedParams {
        num_kv_heads: num_kv_heads as u32,
        head_dim: head_dim as u32,
        k_clip_threshold,
        v_rms_eps,
        is_ring: u32::from(is_ring),
        num_lanes: lanes.len() as u32,
        max_lane_rows: max_lane_rows as u32,
        write_cache: u32::from(safe_pre_attn_cache_write),
    };

    let mut lane_meta = BatchedLaneMeta::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.capacity as u32,
            l.start_pos as u32,
        ];
    }

    encoder.bind(0, k_in);
    encoder.bind(1, v_in);
    encoder.bind(2, k_out);
    encoder.bind(3, v_out);
    let fb_k = lanes[0].k_cache;
    let fb_v = lanes[0].v_cache;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(4 + idx, lanes.get(idx).map_or(fb_k, |l| l.k_cache));
        encoder.bind(12 + idx, lanes.get(idx).map_or(fb_v, |l| l.v_cache));
    }
    encoder.set_bytes(20, params.as_bytes());
    encoder.set_bytes(21, lane_meta.as_bytes_for(lanes.len()));
    encoder.dispatch_threadgroups(
        KV_PREP_CACHE_BATCHED_BF16_KERNEL,
        num_kv_heads,
        lanes.len() * max_lane_rows,
        32,
    )?;
    Ok(safe_pre_attn_cache_write)
}

/// Multi-lane (`1..=8`) post-attention BF16 KV cache/ring update (`kv_cache_update_batched_bf16`).
pub fn encode_kv_cache_update_batched_bf16(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    v_in: &Buffer,
    total_tokens: usize,
    kv_dim: usize,
    is_ring: bool,
    lanes: &[KvCacheLaneSlice<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES || total_tokens == 0 || kv_dim == 0
    {
        return Err(GpuError::Encode(
            "invalid encode_kv_cache_update_batched_bf16 dimensions".into(),
        ));
    }
    let bytes = checked_f32_bytes(total_tokens, kv_dim, "KV update batched")?;
    check_buf_bytes(k_in, bytes, "KV update k_in")?;
    check_buf_bytes(v_in, bytes, "KV update v_in")?;

    let mut max_tail_rows = 0usize;
    for l in lanes {
        if l.rows == 0 || l.capacity == 0 || l.row_offset.saturating_add(l.rows) > total_tokens {
            return Err(GpuError::Encode("invalid KvCacheLaneSlice bounds".into()));
        }
        let cache_bytes = checked_bf16_bytes(l.capacity, kv_dim, "KV lane cache")?;
        check_buf_bytes(l.k_cache, cache_bytes, "KV lane k_cache")?;
        check_buf_bytes(l.v_cache, cache_bytes, "KV lane v_cache")?;
        let tail = if is_ring {
            l.rows.min(l.capacity)
        } else {
            l.rows
        };
        max_tail_rows = max_tail_rows.max(tail);
    }

    let params = KvWriteBatchedParams {
        kv_dim: kv_dim as u32,
        is_ring: u32::from(is_ring),
        num_lanes: lanes.len() as u32,
        max_tail_rows: max_tail_rows as u32,
    };

    let mut lane_meta = BatchedLaneMeta::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.capacity as u32,
            l.start_pos as u32,
        ];
    }

    encoder.bind(0, k_in);
    encoder.bind(1, v_in);
    let fb_k = lanes[0].k_cache;
    let fb_v = lanes[0].v_cache;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(2 + idx, lanes.get(idx).map_or(fb_k, |l| l.k_cache));
        encoder.bind(10 + idx, lanes.get(idx).map_or(fb_v, |l| l.v_cache));
    }
    encoder.set_bytes(18, params.as_bytes());
    encoder.set_bytes(19, lane_meta.as_bytes_for(lanes.len()));
    encoder.dispatch_threadgroups(
        KV_CACHE_UPDATE_BATCHED_BF16_KERNEL,
        kv_dim.div_ceil(256),
        lanes.len() * max_tail_rows,
        256,
    )
}

/// Update trailing `min(tokens, window_size)` slots of `(k_ring, v_ring)` after SWA attention.
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_update(
    encoder: &Encoder<'_>,
    k_batch: &Buffer,
    v_batch: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    tokens: usize,
    kv_dim: usize,
    window_size: usize,
    start_pos: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || kv_dim == 0 || window_size == 0 {
        return Err(GpuError::Encode(
            "SWA ring update dimensions must be non-zero".into(),
        ));
    }
    let batch_bytes = checked_f32_bytes(tokens, kv_dim, "SWA batch KV")?;
    let ring_bytes = checked_f32_bytes(window_size, kv_dim, "SWA ring KV")?;
    check_buf_bytes(k_batch, batch_bytes, "SWA k_batch")?;
    check_buf_bytes(v_batch, batch_bytes, "SWA v_batch")?;
    check_buf_bytes(k_ring, ring_bytes, "SWA k_ring")?;
    check_buf_bytes(v_ring, ring_bytes, "SWA v_ring")?;

    let params = KvWriteParams {
        tokens: tokens as u32,
        kv_dim: kv_dim as u32,
        capacity: window_size as u32,
        start_pos: start_pos as u32,
    };

    let tail_len = tokens.min(window_size);
    encoder.bind(0, k_batch);
    encoder.bind(1, v_batch);
    encoder.bind(2, k_ring);
    encoder.bind(3, v_ring);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch("swa_ring_update_f32", kv_dim, tail_len, 1)
}

/// Append `tokens` rows of `(k_batch, v_batch)` into contiguous `(k_cache, v_cache)` at `start_pos`.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_global_append(
    encoder: &Encoder<'_>,
    k_batch: &Buffer,
    v_batch: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    tokens: usize,
    kv_dim: usize,
    capacity: usize,
    start_pos: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || kv_dim == 0 {
        return Err(GpuError::Encode(
            "global KV append dimensions must be non-zero".into(),
        ));
    }
    let end_pos = start_pos
        .checked_add(tokens)
        .ok_or_else(|| GpuError::Encode("global KV end_pos overflow".into()))?;
    if end_pos > capacity {
        return Err(GpuError::Encode(format!(
            "global KV append end_pos ({end_pos}) exceeds capacity ({capacity})"
        )));
    }
    let batch_bytes = checked_f32_bytes(tokens, kv_dim, "global KV batch")?;
    let cache_bytes = checked_f32_bytes(capacity, kv_dim, "global KV cache")?;
    check_buf_bytes(k_batch, batch_bytes, "global k_batch")?;
    check_buf_bytes(v_batch, batch_bytes, "global v_batch")?;
    check_buf_bytes(k_cache, cache_bytes, "global k_cache")?;
    check_buf_bytes(v_cache, cache_bytes, "global v_cache")?;

    let params = KvWriteParams {
        tokens: tokens as u32,
        kv_dim: kv_dim as u32,
        capacity: capacity as u32,
        start_pos: start_pos as u32,
    };

    encoder.bind(0, k_batch);
    encoder.bind(1, v_batch);
    encoder.bind(2, k_cache);
    encoder.bind(3, v_cache);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch("kv_global_append_f32", kv_dim, tokens, 1)
}

/// Update trailing `min(tokens, window_size)` slots of BF16 `(k_ring, v_ring)` (`2 B/elem`)
/// from FP32 `(k_batch, v_batch)` using IEEE round-to-nearest-even conversion.
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_update_bf16(
    encoder: &Encoder<'_>,
    k_batch: &Buffer,
    v_batch: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    tokens: usize,
    kv_dim: usize,
    window_size: usize,
    start_pos: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || kv_dim == 0 || window_size == 0 {
        return Err(GpuError::Encode(
            "SWA ring update dimensions must be non-zero".into(),
        ));
    }
    let batch_bytes = checked_f32_bytes(tokens, kv_dim, "SWA batch KV")?;
    let ring_bytes = checked_bf16_bytes(window_size, kv_dim, "SWA BF16 ring KV")?;
    check_buf_bytes(k_batch, batch_bytes, "SWA k_batch")?;
    check_buf_bytes(v_batch, batch_bytes, "SWA v_batch")?;
    check_buf_bytes(k_ring, ring_bytes, "SWA k_ring (bf16)")?;
    check_buf_bytes(v_ring, ring_bytes, "SWA v_ring (bf16)")?;

    let params = KvWriteParams {
        tokens: tokens as u32,
        kv_dim: kv_dim as u32,
        capacity: window_size as u32,
        start_pos: start_pos as u32,
    };

    let tail_len = tokens.min(window_size);
    encoder.bind(0, k_batch);
    encoder.bind(1, v_batch);
    encoder.bind(2, k_ring);
    encoder.bind(3, v_ring);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch("swa_ring_update_bf16", kv_dim, tail_len, 1)
}

/// Append `tokens` FP32 rows of `(k_batch, v_batch)` into contiguous BF16 `(k_cache, v_cache)`
/// (`2 B/elem`) at `start_pos` using IEEE round-to-nearest-even conversion.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_global_append_bf16(
    encoder: &Encoder<'_>,
    k_batch: &Buffer,
    v_batch: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    tokens: usize,
    kv_dim: usize,
    capacity: usize,
    start_pos: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || kv_dim == 0 {
        return Err(GpuError::Encode(
            "global KV append dimensions must be non-zero".into(),
        ));
    }
    let end_pos = start_pos
        .checked_add(tokens)
        .ok_or_else(|| GpuError::Encode("global KV end_pos overflow".into()))?;
    if end_pos > capacity {
        return Err(GpuError::Encode(format!(
            "global KV append end_pos ({end_pos}) exceeds capacity ({capacity})"
        )));
    }
    let batch_bytes = checked_f32_bytes(tokens, kv_dim, "global KV batch")?;
    let cache_bytes = checked_bf16_bytes(capacity, kv_dim, "global BF16 KV cache")?;
    check_buf_bytes(k_batch, batch_bytes, "global k_batch")?;
    check_buf_bytes(v_batch, batch_bytes, "global v_batch")?;
    check_buf_bytes(k_cache, cache_bytes, "global k_cache (bf16)")?;
    check_buf_bytes(v_cache, cache_bytes, "global v_cache (bf16)")?;

    let params = KvWriteParams {
        tokens: tokens as u32,
        kv_dim: kv_dim as u32,
        capacity: capacity as u32,
        start_pos: start_pos as u32,
    };

    encoder.bind(0, k_batch);
    encoder.bind(1, v_batch);
    encoder.bind(2, k_cache);
    encoder.bind(3, v_cache);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch("kv_global_append_bf16", kv_dim, tokens, 1)
}

/// Optional relative-position bias parameters for [`RelPosAttentionLaunch`].
#[derive(Clone, Copy)]
pub struct RelPosBiasLaunch<'a> {
    pub r_queries: &'a Buffer,
    pub rel_proj: &'a Buffer,
    pub rel_dim: usize,
    pub rel_extent: usize,
    pub clip_threshold: Option<f32>,
    pub clip_scale: Option<&'a Buffer>,
}

/// Launch descriptor for `attn_relpos_f32`.
#[derive(Clone, Copy)]
pub struct RelPosAttentionLaunch<'a> {
    pub num_queries: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub start_pos: usize,
    /// `Some(W)` for SWA ring attention (`k_hist` / `v_hist` hold `[W, kv_dim]`),
    /// `None` for global causal attention (`k_hist` / `v_hist` hold `[>= start_pos, kv_dim]`).
    pub window_size: Option<usize>,
    pub q: &'a Buffer,
    pub k_hist: &'a Buffer,
    pub v_hist: &'a Buffer,
    pub k_batch: &'a Buffer,
    pub v_batch: &'a Buffer,
    pub qk_clip: Option<(f32, Option<&'a Buffer>, bool)>,
    pub value_rms_norm_eps: Option<f32>,
    pub rel_pos: Option<RelPosBiasLaunch<'a>>,
    pub sinks: Option<&'a Buffer>,
    pub attn_gate: Option<&'a Buffer>,
    pub log_scale: Option<(usize, f32)>,
    pub out: &'a Buffer,
}

/// Reusable scratch buffers for split-KV relative-position BF16 decode/verify attention (`HD = 128`).
#[derive(Clone, Copy)]
pub struct RelPosAttnSplitScratch<'a> {
    /// Partial value accumulators (`[max_slots_per_head, num_q_heads, 128]` `f32`).
    pub partial_v: &'a Buffer,
    /// Partial `(max_log2, sum)` metadata (`[max_slots_per_head, num_q_heads, 2]` `f32`).
    pub partial_ml: &'a Buffer,
    /// Maximum `num_queries * splits` slots allocated per query head.
    pub max_slots_per_head: usize,
}

struct ValidatedRelPosAttn<'a> {
    params: RelPosAttnParams,
    flags: u32,
    r_queries: &'a Buffer,
    rel_proj: &'a Buffer,
    q_scale: &'a Buffer,
    r_scale: &'a Buffer,
    sinks: &'a Buffer,
    attn_gate: &'a Buffer,
}

fn validate_relpos_attention<'a>(
    cfg: RelPosAttentionLaunch<'a>,
    hist_bf16: bool,
    pad0: u32,
    pad1: u32,
) -> Result<ValidatedRelPosAttn<'a>, GpuError> {
    if cfg.num_queries == 0 || cfg.num_q_heads == 0 || cfg.num_kv_heads == 0 || cfg.head_dim == 0 {
        return Err(GpuError::Encode(
            "attention dimensions must be non-zero".into(),
        ));
    }
    if !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
            cfg.num_q_heads, cfg.num_kv_heads
        )));
    }
    if cfg.head_dim > MAX_RELPOS_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "head_dim ({}) exceeds MAX_RELPOS_HEAD_DIM ({MAX_RELPOS_HEAD_DIM})",
            cfg.head_dim
        )));
    }
    if let Some(0) = cfg.window_size {
        return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
    }

    let q_dim = cfg.num_q_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let q_bytes = checked_f32_bytes(cfg.num_queries, q_dim, "attention q")?;
    let batch_kv_bytes = checked_f32_bytes(cfg.num_queries, kv_dim, "attention k_batch")?;
    check_buf_bytes(cfg.q, q_bytes, "attention q")?;
    check_buf_bytes(cfg.out, q_bytes, "attention out")?;
    check_buf_bytes(cfg.k_batch, batch_kv_bytes, "attention k_batch")?;
    check_buf_bytes(cfg.v_batch, batch_kv_bytes, "attention v_batch")?;

    let checked_hist = |rows: usize, label: &str| -> Result<usize, GpuError> {
        if hist_bf16 {
            checked_bf16_bytes(rows, kv_dim, label)
        } else {
            checked_f32_bytes(rows, kv_dim, label)
        }
    };
    if let Some(w) = cfg.window_size {
        if cfg.start_pos > 0 {
            let ring_bytes = checked_hist(w, "attention SWA ring")?;
            check_buf_bytes(cfg.k_hist, ring_bytes, "attention k_hist")?;
            check_buf_bytes(cfg.v_hist, ring_bytes, "attention v_hist")?;
        }
    } else if cfg.start_pos > 0 {
        let hist_bytes = checked_hist(cfg.start_pos, "attention global hist")?;
        check_buf_bytes(cfg.k_hist, hist_bytes, "attention k_hist")?;
        check_buf_bytes(cfg.v_hist, hist_bytes, "attention v_hist")?;
    }

    let dummy = cfg.q;
    let mut flags = if hist_bf16 { ATTN_FLAG_BF16_KV } else { 0u32 };
    let mut qk_th = 1.0f32;
    let mut q_scale_buf = dummy;
    if let Some((th, qsc_opt, clip_keys)) = cfg.qk_clip {
        if !th.is_finite() || th <= 0.0 {
            return Err(GpuError::Encode(
                "qk_clip threshold must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_Q_CLIP;
        qk_th = th;
        if clip_keys {
            flags |= ATTN_FLAG_CLIP_KEYS;
        }
        if let Some(qsc) = qsc_opt {
            check_buf_bytes(qsc, checked_f32_bytes(q_dim, 1, "q_scale")?, "q_scale")?;
            flags |= ATTN_FLAG_Q_SCALE;
            q_scale_buf = qsc;
        }
    }

    let mut v_eps = 1.0e-6f32;
    if let Some(eps) = cfg.value_rms_norm_eps {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "value_rms_norm_eps must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_NORM_V;
        v_eps = eps;
    }

    let mut d_rel = 0usize;
    let mut rel_extent = 0usize;
    let mut rel_th = 1.0f32;
    let mut r_queries_buf = dummy;
    let mut rel_proj_buf = dummy;
    let mut r_scale_buf = dummy;
    if let Some(rp_cfg) = cfg.rel_pos {
        let dr = rp_cfg.rel_dim;
        let re = rp_cfg.rel_extent;
        if dr == 0 || re == 0 || dr > MAX_RELPOS_DIM {
            return Err(GpuError::Encode(format!(
                "invalid rel_pos dimensions d_rel={dr} (max {MAX_RELPOS_DIM}), rel_extent={re}"
            )));
        }
        let r_dim = cfg.num_q_heads * dr;
        check_buf_bytes(
            rp_cfg.r_queries,
            checked_f32_bytes(cfg.num_queries, r_dim, "r_queries")?,
            "r_queries",
        )?;
        check_buf_bytes(
            rp_cfg.rel_proj,
            checked_f32_bytes(dr, re, "rel_proj")?,
            "rel_proj",
        )?;
        flags |= ATTN_FLAG_REL_POS;
        d_rel = dr;
        rel_extent = re;
        r_queries_buf = rp_cfg.r_queries;
        rel_proj_buf = rp_cfg.rel_proj;
        if let Some(th) = rp_cfg.clip_threshold {
            if !th.is_finite() || th <= 0.0 {
                return Err(GpuError::Encode(
                    "rel_clip threshold must be finite and positive".into(),
                ));
            }
            flags |= ATTN_FLAG_REL_CLIP;
            rel_th = th;
        }
        if let Some(rsc) = rp_cfg.clip_scale {
            check_buf_bytes(rsc, checked_f32_bytes(r_dim, 1, "r_scale")?, "r_scale")?;
            flags |= ATTN_FLAG_REL_SCALE;
            r_scale_buf = rsc;
        }
    }

    let mut sinks_buf = dummy;
    if let Some(sb) = cfg.sinks {
        check_buf_bytes(
            sb,
            checked_f32_bytes(cfg.num_queries, cfg.num_q_heads, "sinks")?,
            "sinks",
        )?;
        flags |= ATTN_FLAG_SINKS;
        sinks_buf = sb;
    }

    let mut gate_buf = dummy;
    if let Some(gb) = cfg.attn_gate {
        check_buf_bytes(gb, q_bytes, "attn_gate")?;
        flags |= ATTN_FLAG_GATE;
        gate_buf = gb;
    }

    let mut log_n_floor = 1u32;
    let mut log_alpha = 0.0f32;
    if let Some((nf, alpha)) = cfg.log_scale {
        if nf == 0 || !alpha.is_finite() || alpha < 0.0 {
            return Err(GpuError::Encode("invalid log_scale parameters".into()));
        }
        flags |= ATTN_FLAG_LOG_SCALE;
        log_n_floor = nf as u32;
        log_alpha = alpha;
    }

    let params = RelPosAttnParams {
        num_queries: cfg.num_queries as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        start_pos: cfg.start_pos as u32,
        window_size: cfg.window_size.unwrap_or(0) as u32,
        d_rel: d_rel as u32,
        rel_extent: rel_extent as u32,
        flags,
        log_n_floor,
        log_alpha,
        qk_clip_threshold: qk_th,
        rel_clip_threshold: rel_th,
        v_rms_eps: v_eps,
        pad0,
        pad1,
    };

    Ok(ValidatedRelPosAttn {
        params,
        flags,
        r_queries: r_queries_buf,
        rel_proj: rel_proj_buf,
        q_scale: q_scale_buf,
        r_scale: r_scale_buf,
        sinks: sinks_buf,
        attn_gate: gate_buf,
    })
}

/// Validate and dispatch `attn_relpos_f32` (`256` threads = `8` simdgroups per `(query, head)`).
pub fn encode_relpos_attention(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    let v = validate_relpos_attention(cfg, false, 0, 0)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.k_hist);
    encoder.bind(2, cfg.v_hist);
    encoder.bind(3, cfg.k_batch);
    encoder.bind(4, cfg.v_batch);
    encoder.bind(5, v.r_queries);
    encoder.bind(6, v.rel_proj);
    encoder.bind(7, v.q_scale);
    encoder.bind(8, v.r_scale);
    encoder.bind(9, v.sinks);
    encoder.bind(10, v.attn_gate);
    encoder.bind(11, cfg.out);
    encoder.set_bytes(12, v.params.as_bytes());
    encoder.dispatch_threadgroups("attn_relpos_f32", cfg.num_q_heads, cfg.num_queries, 256)
}

/// Validate and dispatch single-pass `attn_relpos_bf16_kv` (`256` threads = `8` simdgroups
/// per `(query, head)`) reading BF16 `k_hist`/`v_hist` and FP32 `k_batch`/`v_batch` with FP32
/// accumulation and online softmax.
pub fn encode_relpos_attention_bf16_kv(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    let v = validate_relpos_attention(cfg, true, 0, 0)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.k_hist);
    encoder.bind(2, cfg.v_hist);
    encoder.bind(3, cfg.k_batch);
    encoder.bind(4, cfg.v_batch);
    encoder.bind(5, v.r_queries);
    encoder.bind(6, v.rel_proj);
    encoder.bind(7, v.q_scale);
    encoder.bind(8, v.r_scale);
    encoder.bind(9, v.sinks);
    encoder.bind(10, v.attn_gate);
    encoder.bind(11, cfg.out);
    encoder.set_bytes(12, v.params.as_bytes());
    encoder.dispatch_threadgroups("attn_relpos_bf16_kv", cfg.num_q_heads, cfg.num_queries, 256)
}

/// Validate and dispatch GQA-shared Split-KV BF16 attention for `M = 1` decode and small-batch
/// speculative verify (`HD = 128`, `1 <= GQA <= 4`, pre-clipped `K` and pre-normalized `V`).
///
/// Automatically falls back to [`encode_relpos_attention_bf16_kv`] when the shape or flags
/// fall outside the `HD = 128` GQA-shared fast path.
pub fn encode_relpos_attention_bf16_kv_split(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_attention_bf16_kv_split_configured(encoder, cfg, scratch, None)
}

/// Explicit-configuration entry point for benchmarking split factors on the
/// GQA-shared Split-KV BF16 attention kernel.
pub fn encode_relpos_attention_bf16_kv_split_configured(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    splits_override: Option<usize>,
) -> Result<(), GpuError> {
    let probe = validate_relpos_attention(cfg, true, 1, 1)?;
    let n_rep = cfg.num_q_heads / cfg.num_kv_heads;
    let eligible = cfg.head_dim == 128
        && (1..=4).contains(&n_rep)
        && (probe.flags & (ATTN_FLAG_CLIP_KEYS | ATTN_FLAG_NORM_V)) == 0;
    if !eligible {
        return encode_relpos_attention_bf16_kv(encoder, cfg);
    }

    let max_splits_from_scratch = (scratch.max_slots_per_head / cfg.num_queries).max(1);
    let pos_last = cfg.start_pos + cfg.num_queries - 1;
    let k_end_last = pos_last + 1;
    let max_visible = match cfg.window_size {
        Some(w) => k_end_last.min(w),
        None => k_end_last,
    };

    let want_splits = match splits_override {
        Some(s) => s.max(1).min(max_splits_from_scratch),
        None => {
            if max_visible < 128 {
                1
            } else if cfg.num_queries == 1 {
                // Target ~384 active simdgroups across `(num_kv_heads * splits)`
                // (9.6 SGs/core on 40-core M5 Max, 5.1 SGs/core on 76-core M2 Ultra)
                // while keeping >= 20 keys/split so reduce & Q/R-prep stay amortized.
                let target = 384usize.div_ceil(cfg.num_kv_heads).clamp(1, 48);
                target
                    .min(max_visible.div_ceil(20))
                    .min(max_splits_from_scratch)
            } else {
                // Multi-query (`M = 2..=15`, L2-cached KV broadcast): target ~768 SGs
                // (19.2 SGs/core on M5 Max, 10.1 SGs/core on M2 Ultra), capped at 12 splits.
                let target = 768usize
                    .div_ceil(cfg.num_kv_heads * cfg.num_queries)
                    .clamp(1, 12);
                target
                    .min(max_visible.div_ceil(32))
                    .min(max_splits_from_scratch)
            }
        }
    }
    .max(1);
    let chunk_keys = max_visible.div_ceil(want_splits).max(16);
    let splits = max_visible.div_ceil(chunk_keys).max(1);

    let total_slots = cfg
        .num_queries
        .checked_mul(splits)
        .ok_or_else(|| GpuError::Encode("split-KV slot count overflow".into()))?;
    if splits > 1 {
        let pv_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    let v = validate_relpos_attention(cfg, true, splits as u32, chunk_keys as u32)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.k_hist);
    encoder.bind(2, cfg.v_hist);
    encoder.bind(3, cfg.k_batch);
    encoder.bind(4, cfg.v_batch);
    encoder.bind(5, v.r_queries);
    encoder.bind(6, v.rel_proj);
    encoder.bind(7, v.q_scale);
    encoder.bind(8, v.r_scale);
    encoder.bind(9, v.sinks);
    encoder.bind(10, v.attn_gate);
    encoder.bind(11, scratch.partial_v);
    encoder.bind(12, scratch.partial_ml);
    encoder.bind(13, cfg.out);
    encoder.set_bytes(14, v.params.as_bytes());

    encoder.dispatch_threadgroups(
        "attn_relpos_bf16_kv_gqa_split",
        cfg.num_kv_heads * splits,
        cfg.num_queries,
        32,
    )?;

    if splits > 1 {
        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, v.sinks);
        encoder.bind(3, v.attn_gate);
        encoder.bind(4, cfg.out);
        encoder.set_bytes(5, v.params.as_bytes());
        encoder.dispatch_threadgroups(
            "attn_relpos_bf16_kv_reduce",
            cfg.num_q_heads,
            cfg.num_queries,
            32,
        )?;
    }
    Ok(())
}

/// Per-lane sequence slice descriptor for multi-lane relative-position BF16 attention
/// ([`encode_relpos_attention_bf16_kv_split_batched`] and
/// [`super::relpos_prefill::encode_relpos_attention_mma_gqa_bq8_batched_bf16_kv`]).
#[derive(Clone, Copy)]
pub struct RelPosAttnLaneSlice<'a> {
    pub row_offset: usize,
    pub rows: usize,
    pub start_pos: usize,
    pub window_size: Option<usize>,
    pub k_hist: &'a Buffer,
    pub v_hist: &'a Buffer,
}

/// Dispatch multi-lane (`1..=8`) GQA-shared Split-KV BF16 attention across isolated per-lane
/// KV caches in 1 (`splits == 1`) or 2 (`splits > 1`) dispatches per virtual visit.
#[allow(clippy::too_many_arguments)]
pub fn encode_relpos_attention_bf16_kv_split_batched(
    encoder: &Encoder<'_>,
    base_cfg: RelPosAttentionLaunch<'_>,
    lanes: &[RelPosAttnLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "encode_relpos_attention_bf16_kv_split_batched requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if base_cfg.head_dim != 128
        || !(1..=4).contains(&n_rep)
        || base_cfg.value_rms_norm_eps.is_some()
        || base_cfg.qk_clip.is_some_and(|(_, _, clip_keys)| clip_keys)
    {
        return Err(GpuError::Encode(
            "encode_relpos_attention_bf16_kv_split_batched requires HD=128, 1<=GQA<=4, pre-clipped K, and pre-normalized V".into(),
        ));
    }

    let kv_dim = base_cfg.num_kv_heads * 128;
    let mut max_lane_rows = 0usize;
    let mut max_visible = 1usize;
    for l in lanes {
        if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
            return Err(GpuError::Encode(
                "invalid RelPosAttnLaneSlice bounds".into(),
            ));
        }
        if let Some(0) = l.window_size {
            return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
        }
        if l.start_pos > 0 {
            let req_rows = l.window_size.unwrap_or(l.start_pos);
            let hist_bytes = checked_bf16_bytes(req_rows, kv_dim, "batched attention hist")?;
            check_buf_bytes(l.k_hist, hist_bytes, "batched attention k_hist")?;
            check_buf_bytes(l.v_hist, hist_bytes, "batched attention v_hist")?;
        }
        let k_end = l.start_pos + l.rows;
        let vis = match l.window_size {
            Some(w) => k_end.min(w),
            None => k_end,
        };
        max_visible = max_visible.max(vis);
        max_lane_rows = max_lane_rows.max(l.rows);
    }

    let mut shared_cfg = base_cfg;
    shared_cfg.start_pos = 0;
    shared_cfg.window_size = None;

    let max_splits_from_scratch = (scratch.max_slots_per_head / base_cfg.num_queries).max(1);
    let want_splits = if max_visible < 128 {
        1
    } else if base_cfg.num_queries == 1 {
        384usize
            .div_ceil(base_cfg.num_kv_heads)
            .clamp(1, 48)
            .min(max_visible.div_ceil(20))
            .min(max_splits_from_scratch)
    } else {
        768usize
            .div_ceil(base_cfg.num_kv_heads * base_cfg.num_queries)
            .clamp(1, 16)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    }
    .max(1);
    let chunk_keys = max_visible.div_ceil(want_splits).max(16);
    let splits = max_visible.div_ceil(chunk_keys).max(1);

    let total_slots = base_cfg
        .num_queries
        .checked_mul(splits)
        .ok_or_else(|| GpuError::Encode("split-KV slot count overflow".into()))?;
    if splits > 1 {
        let pv_bytes =
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes =
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    let v = validate_relpos_attention(shared_cfg, true, splits as u32, chunk_keys as u32)?;
    let bparams =
        RelPosAttnBatchedParams::from_base(v.params, lanes.len() as u32, max_lane_rows as u32);

    let mut lane_meta = BatchedLaneMeta::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.start_pos as u32,
            l.window_size.unwrap_or(0) as u32,
        ];
    }

    encoder.bind(0, base_cfg.q);
    encoder.bind(1, base_cfg.k_batch);
    encoder.bind(2, base_cfg.v_batch);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, scratch.partial_v);
    encoder.bind(10, scratch.partial_ml);
    encoder.bind(11, base_cfg.out);
    let fb_k = lanes[0].k_hist;
    let fb_v = lanes[0].v_hist;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(12 + idx, lanes.get(idx).map_or(fb_k, |l| l.k_hist));
        encoder.bind(20 + idx, lanes.get(idx).map_or(fb_v, |l| l.v_hist));
    }
    encoder.set_bytes(28, bparams.as_bytes());
    encoder.set_bytes(29, lane_meta.as_bytes_for(lanes.len()));
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_BF16_KV_GQA_SPLIT_B8_KERNEL,
        base_cfg.num_kv_heads * splits,
        lanes.len() * max_lane_rows,
        32,
    )?;

    if splits > 1 {
        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, v.sinks);
        encoder.bind(3, v.attn_gate);
        encoder.bind(4, base_cfg.out);
        encoder.set_bytes(5, v.params.as_bytes());
        encoder.dispatch_threadgroups(
            "attn_relpos_bf16_kv_reduce",
            base_cfg.num_q_heads,
            base_cfg.num_queries,
            32,
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3b. Unified Paged BF16 KV Preparation & Relative-Position Paged Attention
// ---------------------------------------------------------------------------

/// Per-lane sequence slice descriptor for paged BF16 KV preparation and attention.
#[derive(Clone, Copy)]
pub struct RelPosPagedLaneSlice<'a> {
    pub row_offset: usize,
    pub rows: usize,
    pub start_pos: usize,
    pub window_size: Option<usize>,
    pub page_table: &'a Buffer,
    pub max_pages: usize,
}

/// Launch descriptor for paged BF16 relative-position attention (`KvPagePool`).
#[derive(Clone, Copy)]
pub struct RelPosPagedAttentionLaunch<'a> {
    pub num_queries: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub start_pos: usize,
    pub window_size: Option<usize>,
    pub layout: crate::kv_pool::KvPoolLayout,
    pub attn_layer: usize,
    pub pool: &'a Buffer,
    pub page_table: &'a Buffer,
    pub max_pages: usize,
    pub q: &'a Buffer,
    pub f32_batch_kv: Option<(&'a Buffer, &'a Buffer, f32)>,
    pub qk_clip: Option<(f32, Option<&'a Buffer>, bool)>,
    pub value_rms_norm_eps: Option<f32>,
    pub rel_pos: Option<RelPosBiasLaunch<'a>>,
    pub sinks: Option<&'a Buffer>,
    pub attn_gate: Option<&'a Buffer>,
    pub log_scale: Option<(usize, f32)>,
    pub out: &'a Buffer,
}

pub(crate) struct ValidatedRelPosPagedAttn<'a> {
    pub base_params: RelPosAttnParams,
    pub paged_params: RelPosPagedAttnParams,
    pub flags: u32,
    pub r_queries: &'a Buffer,
    pub rel_proj: &'a Buffer,
    pub q_scale: &'a Buffer,
    pub r_scale: &'a Buffer,
    pub sinks: &'a Buffer,
    pub attn_gate: &'a Buffer,
}

pub(crate) fn validate_relpos_paged_attention<'a>(
    cfg: RelPosPagedAttentionLaunch<'a>,
    pad0: u32,
    pad1: u32,
) -> Result<ValidatedRelPosPagedAttn<'a>, GpuError> {
    if cfg.layout.format != crate::kv_pool::KvFormat::Bf16 {
        return Err(GpuError::Encode(format!(
            "paged relative-position attention requires Bf16 KvPoolLayout, got {}",
            cfg.layout.format
        )));
    }
    if cfg.attn_layer >= cfg.layout.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "attn_layer ({}) out of range for pool layout ({})",
            cfg.attn_layer, cfg.layout.num_attn_layers
        )));
    }
    if cfg.layout.kv_heads != cfg.num_kv_heads || cfg.layout.head_dim != cfg.head_dim {
        return Err(GpuError::Encode(
            "KvPoolLayout (kv_heads, head_dim) mismatch with RelPosPagedAttentionLaunch".into(),
        ));
    }
    if cfg.num_queries == 0 || cfg.num_q_heads == 0 || cfg.num_kv_heads == 0 || cfg.head_dim == 0 {
        return Err(GpuError::Encode(
            "paged attention dimensions must be non-zero".into(),
        ));
    }
    if !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
            cfg.num_q_heads, cfg.num_kv_heads
        )));
    }
    if cfg.head_dim > MAX_RELPOS_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "head_dim ({}) exceeds MAX_RELPOS_HEAD_DIM ({MAX_RELPOS_HEAD_DIM})",
            cfg.head_dim
        )));
    }
    if let Some(0) = cfg.window_size {
        return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
    }
    if cfg.pool.len() < cfg.layout.slot_bytes() {
        return Err(GpuError::Encode(
            "KV pool buffer smaller than 1 slot".into(),
        ));
    }
    let req_pages = (cfg.start_pos + cfg.num_queries).div_ceil(cfg.layout.page_size);
    if cfg.max_pages < req_pages {
        return Err(GpuError::Encode(format!(
            "paged attention max_pages ({}) < required pages ({req_pages})",
            cfg.max_pages
        )));
    }
    check_buf_bytes(
        cfg.page_table,
        checked_f32_bytes(cfg.max_pages, 1, "page_table")?,
        "page_table",
    )?;

    let q_dim = cfg.num_q_heads * cfg.head_dim;
    let q_bytes = checked_f32_bytes(cfg.num_queries, q_dim, "paged attention q")?;
    check_buf_bytes(cfg.q, q_bytes, "paged attention q")?;
    check_buf_bytes(cfg.out, q_bytes, "paged attention out")?;

    let dummy = cfg.q;
    let mut flags = ATTN_FLAG_BF16_KV;
    let mut qk_th = 1.0f32;
    let mut q_scale_buf = dummy;
    if let Some((th, qsc_opt, clip_keys)) = cfg.qk_clip {
        if !th.is_finite() || th <= 0.0 {
            return Err(GpuError::Encode(
                "qk_clip threshold must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_Q_CLIP;
        qk_th = th;
        if clip_keys {
            flags |= ATTN_FLAG_CLIP_KEYS;
        }
        if let Some(qsc) = qsc_opt {
            check_buf_bytes(qsc, checked_f32_bytes(q_dim, 1, "q_scale")?, "q_scale")?;
            flags |= ATTN_FLAG_Q_SCALE;
            q_scale_buf = qsc;
        }
    }

    let mut v_eps = 1.0e-6f32;
    if let Some(eps) = cfg.value_rms_norm_eps {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "value_rms_norm_eps must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_NORM_V;
        v_eps = eps;
    }

    let mut d_rel = 0usize;
    let mut rel_extent = 0usize;
    let mut rel_th = 1.0f32;
    let mut r_queries_buf = dummy;
    let mut rel_proj_buf = dummy;
    let mut r_scale_buf = dummy;
    if let Some(rp_cfg) = cfg.rel_pos {
        let dr = rp_cfg.rel_dim;
        let re = rp_cfg.rel_extent;
        if dr == 0 || re == 0 || dr > MAX_RELPOS_DIM {
            return Err(GpuError::Encode(format!(
                "invalid rel_pos dimensions d_rel={dr} (max {MAX_RELPOS_DIM}), rel_extent={re}"
            )));
        }
        let r_dim = cfg.num_q_heads * dr;
        check_buf_bytes(
            rp_cfg.r_queries,
            checked_f32_bytes(cfg.num_queries, r_dim, "r_queries")?,
            "r_queries",
        )?;
        check_buf_bytes(
            rp_cfg.rel_proj,
            checked_f32_bytes(dr, re, "rel_proj")?,
            "rel_proj",
        )?;
        flags |= ATTN_FLAG_REL_POS;
        d_rel = dr;
        rel_extent = re;
        r_queries_buf = rp_cfg.r_queries;
        rel_proj_buf = rp_cfg.rel_proj;
        if let Some(th) = rp_cfg.clip_threshold {
            if !th.is_finite() || th <= 0.0 {
                return Err(GpuError::Encode(
                    "rel_clip threshold must be finite and positive".into(),
                ));
            }
            flags |= ATTN_FLAG_REL_CLIP;
            rel_th = th;
        }
        if let Some(rsc) = rp_cfg.clip_scale {
            check_buf_bytes(rsc, checked_f32_bytes(r_dim, 1, "r_scale")?, "r_scale")?;
            flags |= ATTN_FLAG_REL_SCALE;
            r_scale_buf = rsc;
        }
    }

    let mut sinks_buf = dummy;
    if let Some(sb) = cfg.sinks {
        check_buf_bytes(
            sb,
            checked_f32_bytes(cfg.num_queries, cfg.num_q_heads, "sinks")?,
            "sinks",
        )?;
        flags |= ATTN_FLAG_SINKS;
        sinks_buf = sb;
    }

    let mut gate_buf = dummy;
    if let Some(gb) = cfg.attn_gate {
        check_buf_bytes(gb, q_bytes, "attn_gate")?;
        flags |= ATTN_FLAG_GATE;
        gate_buf = gb;
    }

    let mut log_n_floor = 1u32;
    let mut log_alpha = 0.0f32;
    if let Some((nf, alpha)) = cfg.log_scale {
        if nf == 0 || !alpha.is_finite() || alpha < 0.0 {
            return Err(GpuError::Encode("invalid log_scale parameters".into()));
        }
        flags |= ATTN_FLAG_LOG_SCALE;
        log_n_floor = nf as u32;
        log_alpha = alpha;
    }

    let base_params = RelPosAttnParams {
        num_queries: cfg.num_queries as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        start_pos: cfg.start_pos as u32,
        window_size: cfg.window_size.unwrap_or(0) as u32,
        d_rel: d_rel as u32,
        rel_extent: rel_extent as u32,
        flags,
        log_n_floor,
        log_alpha,
        qk_clip_threshold: qk_th,
        rel_clip_threshold: rel_th,
        v_rms_eps: v_eps,
        pad0,
        pad1,
    };

    let paged_params = RelPosPagedAttnParams::from_base(
        base_params,
        cfg.layout.slot_bytes() as u64,
        cfg.layout.k_offset(cfg.attn_layer),
        cfg.layout.v_offset(cfg.attn_layer),
        cfg.layout.page_size as u32,
        cfg.max_pages as u32,
    );

    Ok(ValidatedRelPosPagedAttn {
        base_params,
        paged_params,
        flags,
        r_queries: r_queries_buf,
        rel_proj: rel_proj_buf,
        q_scale: q_scale_buf,
        r_scale: r_scale_buf,
        sinks: sinks_buf,
        attn_gate: gate_buf,
    })
}

/// Multi-lane (`>= 1`, chunked in groups of `8`) fused `K` L2 clip + `V` RMSNorm +
/// direct BF16 write into `pool` (`KvPagePool`).
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_prep_paged_batched_bf16(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    v_in: &Buffer,
    pool: &Buffer,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    total_tokens: usize,
    k_clip_threshold: f32,
    v_rms_eps: f32,
    lanes: &[RelPosPagedLaneSlice<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty() || total_tokens == 0 {
        return Err(GpuError::Encode(
            "encode_kv_prep_paged_batched_bf16 requires non-empty lanes and tokens".into(),
        ));
    }
    if layout.format != crate::kv_pool::KvFormat::Bf16 {
        return Err(GpuError::Encode(
            "encode_kv_prep_paged_batched_bf16 requires Bf16 KvPoolLayout".into(),
        ));
    }
    if attn_layer >= layout.num_attn_layers {
        return Err(GpuError::Encode(
            "attn_layer out of range for KvPoolLayout".into(),
        ));
    }
    if !k_clip_threshold.is_finite()
        || k_clip_threshold <= 0.0
        || !v_rms_eps.is_finite()
        || v_rms_eps <= 0.0
    {
        return Err(GpuError::Encode(
            "KV prep clip_threshold and v_rms_eps must be finite and positive".into(),
        ));
    }
    let kv_dim = layout.kv_heads * layout.head_dim;
    let in_bytes = checked_f32_bytes(total_tokens, kv_dim, "paged KV prep in")?;
    check_buf_bytes(k_in, in_bytes, "paged KV prep k_in")?;
    check_buf_bytes(v_in, in_bytes, "paged KV prep v_in")?;
    if pool.len() < layout.slot_bytes() {
        return Err(GpuError::Encode(
            "KV pool buffer smaller than 1 slot".into(),
        ));
    }

    for chunk in lanes.chunks(MAX_BATCHED_STATE_LANES) {
        let mut max_lane_rows = 0usize;
        for l in chunk {
            if l.rows == 0 || l.row_offset.saturating_add(l.rows) > total_tokens {
                return Err(GpuError::Encode(
                    "invalid RelPosPagedLaneSlice bounds".into(),
                ));
            }
            let req_pages = (l.start_pos + l.rows).div_ceil(layout.page_size);
            if l.max_pages < req_pages {
                return Err(GpuError::Encode(format!(
                    "lane max_pages ({}) < required pages ({req_pages})",
                    l.max_pages
                )));
            }
            check_buf_bytes(
                l.page_table,
                checked_f32_bytes(l.max_pages, 1, "lane page_table")?,
                "lane page_table",
            )?;
            max_lane_rows = max_lane_rows.max(l.rows);
        }

        let params = KvPrepPagedBatchedParams {
            slot_bytes: layout.slot_bytes() as u64,
            k_offset: layout.k_offset(attn_layer),
            v_offset: layout.v_offset(attn_layer),
            page_size: layout.page_size as u32,
            num_kv_heads: layout.kv_heads as u32,
            head_dim: layout.head_dim as u32,
            num_lanes: chunk.len() as u32,
            max_lane_rows: max_lane_rows as u32,
            k_clip_threshold,
            v_rms_eps,
            pad0: 0,
        };

        let mut lane_meta = BatchedLaneMeta::zeroed();
        for (idx, l) in chunk.iter().enumerate() {
            lane_meta.lanes[idx] = [
                l.row_offset as u32,
                l.rows as u32,
                l.start_pos as u32,
                l.max_pages as u32,
            ];
        }

        encoder.bind(0, k_in);
        encoder.bind(1, v_in);
        encoder.bind(2, pool);
        let fb_pt = chunk[0].page_table;
        for idx in 0..MAX_BATCHED_STATE_LANES {
            encoder.bind(3 + idx, chunk.get(idx).map_or(fb_pt, |l| l.page_table));
        }
        encoder.set_bytes(11, params.as_bytes());
        encoder.set_bytes(12, lane_meta.as_bytes_for(chunk.len()));
        encoder.dispatch_threadgroups(
            KV_PREP_PAGED_BATCHED_BF16_KERNEL,
            layout.kv_heads,
            chunk.len() * max_lane_rows,
            32,
        )?;
    }
    Ok(())
}

/// Dispatch general 8-simdgroup `attn_relpos_paged_bf16_kv` (`head_dim <= 256`, all flags).
pub fn encode_relpos_paged_attention_bf16_kv(
    encoder: &Encoder<'_>,
    mut cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    let mut k_batch_buf = cfg.q;
    let mut v_batch_buf = cfg.q;
    let mut has_f32_batch = 0u32;
    if let Some((kb, vb, v_eps)) = cfg.f32_batch_kv {
        if !v_eps.is_finite() || v_eps <= 0.0 {
            return Err(GpuError::Encode(
                "f32_batch_kv v_rms_eps must be finite and positive".into(),
            ));
        }
        let kv_bytes = checked_f32_bytes(
            cfg.num_queries,
            cfg.num_kv_heads.saturating_mul(cfg.head_dim),
            "paged attention f32_batch_kv",
        )?;
        check_buf_bytes(kb, kv_bytes, "f32_batch_kv k")?;
        check_buf_bytes(vb, kv_bytes, "f32_batch_kv v")?;
        k_batch_buf = kb;
        v_batch_buf = vb;
        has_f32_batch = 1;
        if cfg.value_rms_norm_eps.is_none() {
            cfg.value_rms_norm_eps = Some(v_eps);
        }
    }
    let mut v = validate_relpos_paged_attention(cfg, has_f32_batch, 0)?;
    if has_f32_batch != 0 && cfg.value_rms_norm_eps.is_some() {
        // Clear `ATTN_FLAG_NORM_V` so historical BF16 rows in `pool` (`kp < start_pos`,
        // already V-normed by `kv_prep_paged_batched_bf16`) are not double-normed!
        let flags_without_hist_norm = v.flags & !ATTN_FLAG_NORM_V;
        v.base_params.flags = flags_without_hist_norm;
        v.paged_params.flags = flags_without_hist_norm;
    }
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, cfg.out);
    encoder.bind(10, k_batch_buf);
    encoder.bind(11, v_batch_buf);
    encoder.set_bytes(12, v.paged_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_BF16_KV_KERNEL,
        cfg.num_q_heads,
        cfg.num_queries,
        256,
    )
}

/// Dispatch GQA-shared Split-KV paged BF16 attention (`HD = 128`, `1 <= GQA <= 4`),
/// falling back automatically to [`encode_relpos_paged_attention_bf16_kv`] on arbitrary `HD`.
pub fn encode_relpos_paged_attention_bf16_kv_split(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
) -> Result<(), GpuError> {
    let probe = validate_relpos_paged_attention(cfg, 1, 1)?;
    let n_rep = cfg.num_q_heads / cfg.num_kv_heads;
    let eligible = cfg.head_dim == 128
        && (1..=4).contains(&n_rep)
        && (probe.flags & (ATTN_FLAG_CLIP_KEYS | ATTN_FLAG_NORM_V)) == 0;
    if !eligible {
        return encode_relpos_paged_attention_bf16_kv(encoder, cfg);
    }

    let max_splits_from_scratch = (scratch.max_slots_per_head / cfg.num_queries).max(1);
    let pos_last = cfg.start_pos + cfg.num_queries - 1;
    let k_end_last = pos_last + 1;
    let max_visible = match cfg.window_size {
        Some(w) => k_end_last.min(w),
        None => k_end_last,
    };

    // Single-pass 4-simdgroup per-Q-head fast path (`visible <= 256`, `num_queries <= 8`):
    // saturates 40+ cores (`24 x 4 = 96` warps), avoids `GQA = 3` VGPR pressure, and
    // eliminates the second `attn_relpos_bf16_kv_reduce` kernel + partial DRAM round-trip.
    // Above `256` visible keys, GQA-shared Split-KV (`gqa_split` + `reduce`) wins by reading
    // KV once per KV head instead of `n_rep` times.
    if cfg.num_queries <= 8 && max_visible <= 256 {
        let v = validate_relpos_paged_attention(cfg, 1, max_visible.max(1) as u32)?;
        encoder.bind(0, cfg.q);
        encoder.bind(1, cfg.pool);
        encoder.bind(2, cfg.page_table);
        encoder.bind(3, v.r_queries);
        encoder.bind(4, v.rel_proj);
        encoder.bind(5, v.q_scale);
        encoder.bind(6, v.r_scale);
        encoder.bind(7, v.sinks);
        encoder.bind(8, v.attn_gate);
        encoder.bind(9, cfg.out);
        encoder.set_bytes(10, v.paged_params.as_bytes());
        return encoder.dispatch_threadgroups(
            ATTN_RELPOS_PAGED_BF16_KV_SG4_HD128_KERNEL,
            cfg.num_q_heads,
            cfg.num_queries,
            128,
        );
    }

    // Apple10 Metal 4 direct-DMA `bfloat` Split-KV GQA-shared attention (`2 <= M <= 16`,
    // `max_visible > 256`, `page_size == 32`): streams whole 32-key BF16 pages directly into
    // `mpp::tensor_ops::matmul2d` (`0 B` KV TG SRAM staging, `2` barriers/page).
    if (2..=16).contains(&cfg.num_queries)
        && max_visible > 256
        && cfg.layout.page_size == 32
        && cfg
            .rel_pos
            .is_none_or(|r| r.rel_dim <= super::relpos_prefill::MAX_RELPOS_FLASH_DIM)
        && encoder
            .device()
            .max_threads_per_threadgroup(
                super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL,
            )
            .is_some()
    {
        return super::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split(
            encoder, cfg, scratch, None,
        );
    }

    let want_splits = if max_visible < 128 {
        1
    } else if cfg.num_queries == 1 {
        384usize
            .div_ceil(cfg.num_kv_heads)
            .clamp(1, 48)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    } else {
        768usize
            .div_ceil(cfg.num_kv_heads * cfg.num_queries)
            .clamp(1, 12)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    }
    .max(1);
    let chunk_keys = max_visible.div_ceil(want_splits).div_ceil(32) * 32;
    let splits = max_visible.div_ceil(chunk_keys).max(1);

    let total_slots = cfg
        .num_queries
        .checked_mul(splits)
        .ok_or_else(|| GpuError::Encode("split-KV slot count overflow".into()))?;
    if splits > 1 {
        let pv_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    let v = validate_relpos_paged_attention(cfg, splits as u32, chunk_keys as u32)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, scratch.partial_v);
    encoder.bind(10, scratch.partial_ml);
    encoder.bind(11, cfg.out);
    encoder.set_bytes(12, v.paged_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_BF16_KV_GQA_SPLIT_KERNEL,
        cfg.num_kv_heads * splits,
        cfg.num_queries,
        32,
    )?;

    if splits > 1 {
        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, v.sinks);
        encoder.bind(3, v.attn_gate);
        encoder.bind(4, cfg.out);
        encoder.set_bytes(5, v.base_params.as_bytes());
        encoder.dispatch_threadgroups(
            ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
            cfg.num_q_heads,
            cfg.num_queries,
            32,
        )?;
    }
    Ok(())
}

/// Dispatch multi-lane (`1..=8`) GQA-shared Split-KV paged BF16 attention across per-lane
/// page tables sharing one `KvPagePool`.
pub fn encode_relpos_paged_attention_bf16_kv_split_batched(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "encode_relpos_paged_attention_bf16_kv_split_batched requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if base_cfg.head_dim != 128
        || !(1..=4).contains(&n_rep)
        || base_cfg.value_rms_norm_eps.is_some()
        || base_cfg.qk_clip.is_some_and(|(_, _, clip_keys)| clip_keys)
    {
        return Err(GpuError::Encode(
            "encode_relpos_paged_attention_bf16_kv_split_batched requires HD=128, 1<=GQA<=4, pre-clipped K, and pre-normalized V".into(),
        ));
    }

    let mut max_lane_rows = 0usize;
    let mut max_visible = 1usize;
    for l in lanes {
        if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
            return Err(GpuError::Encode(
                "invalid RelPosPagedLaneSlice bounds".into(),
            ));
        }
        if let Some(0) = l.window_size {
            return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
        }
        let req_pages = (l.start_pos + l.rows).div_ceil(base_cfg.layout.page_size);
        if l.max_pages < req_pages {
            return Err(GpuError::Encode(format!(
                "lane max_pages ({}) < required pages ({req_pages})",
                l.max_pages
            )));
        }
        check_buf_bytes(
            l.page_table,
            checked_f32_bytes(l.max_pages, 1, "lane page_table")?,
            "lane page_table",
        )?;
        let k_end = l.start_pos + l.rows;
        let vis = match l.window_size {
            Some(w) => k_end.min(w),
            None => k_end,
        };
        max_visible = max_visible.max(vis);
        max_lane_rows = max_lane_rows.max(l.rows);
    }

    if lanes.len() == 1
        && lanes[0].row_offset == 0
        && lanes[0].rows == base_cfg.num_queries
        && ((lanes[0].rows <= 8 && max_visible <= 256)
            || ((2..=16).contains(&lanes[0].rows)
                && max_visible > 256
                && base_cfg.layout.page_size == 32))
    {
        let mut single_cfg = base_cfg;
        single_cfg.start_pos = lanes[0].start_pos;
        single_cfg.window_size = lanes[0].window_size;
        single_cfg.page_table = lanes[0].page_table;
        single_cfg.max_pages = lanes[0].max_pages;
        return encode_relpos_paged_attention_bf16_kv_split(encoder, single_cfg, scratch);
    }

    let mut shared_cfg = base_cfg;
    shared_cfg.start_pos = 0;
    shared_cfg.window_size = None;
    shared_cfg.page_table = lanes[0].page_table;
    shared_cfg.max_pages = base_cfg
        .num_queries
        .div_ceil(base_cfg.layout.page_size)
        .max(1);
    check_buf_bytes(
        shared_cfg.page_table,
        checked_f32_bytes(1, 1, "page_table")?,
        "page_table",
    )?;
    shared_cfg.max_pages = 1;
    shared_cfg.num_queries = base_cfg.num_queries;

    let max_splits_from_scratch = (scratch.max_slots_per_head / base_cfg.num_queries).max(1);
    let want_splits = if max_visible < 128 {
        1
    } else if base_cfg.num_queries == 1 {
        384usize
            .div_ceil(base_cfg.num_kv_heads)
            .clamp(1, 48)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    } else {
        768usize
            .div_ceil(base_cfg.num_kv_heads * base_cfg.num_queries)
            .clamp(1, 16)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    }
    .max(1);
    let chunk_keys = max_visible.div_ceil(want_splits).div_ceil(32) * 32;
    let splits = max_visible.div_ceil(chunk_keys).max(1);

    let total_slots = base_cfg
        .num_queries
        .checked_mul(splits)
        .ok_or_else(|| GpuError::Encode("split-KV slot count overflow".into()))?;
    if splits > 1 {
        let pv_bytes =
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes =
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    // Validate shared Q/R/sink/gate/out shapes using a temporary 1-query page requirement.
    let mut val_cfg = shared_cfg;
    val_cfg.max_pages = (base_cfg.num_queries)
        .div_ceil(base_cfg.layout.page_size)
        .max(1);
    // Avoid requiring `lanes[0].page_table` to cover `sum(lane.rows)` when each lane is shorter:
    // validate per-lane `page_table` above and pass `lanes[0]`'s own `max_pages` if larger.
    let dummy_pt_buf;
    if lanes[0].page_table.len() < val_cfg.max_pages * 4 {
        dummy_pt_buf = encoder.device().buffer(val_cfg.max_pages * 4)?;
        val_cfg.page_table = &dummy_pt_buf;
    }
    let v = validate_relpos_paged_attention(val_cfg, splits as u32, chunk_keys as u32)?;

    let bparams = RelPosPagedAttnBatchedParams::from_paged(
        v.paged_params,
        lanes.len() as u32,
        max_lane_rows as u32,
    );

    let mut lane_meta = BatchedLaneMeta::zeroed();
    let mut lane_max_pages = BatchedLaneMaxPages::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.start_pos as u32,
            l.window_size.unwrap_or(0) as u32,
        ];
        lane_max_pages.max_pages[idx] = l.max_pages as u32;
    }

    encoder.bind(0, base_cfg.q);
    encoder.bind(1, base_cfg.pool);
    encoder.bind(2, v.r_queries);
    encoder.bind(3, v.rel_proj);
    encoder.bind(4, v.q_scale);
    encoder.bind(5, v.r_scale);
    encoder.bind(6, v.sinks);
    encoder.bind(7, v.attn_gate);
    encoder.bind(8, scratch.partial_v);
    encoder.bind(9, scratch.partial_ml);
    encoder.bind(10, base_cfg.out);
    let fb_pt = lanes[0].page_table;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(11 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
    }
    encoder.set_bytes(19, bparams.as_bytes());
    encoder.set_bytes(20, lane_meta.as_bytes_for(lanes.len()));
    encoder.set_bytes(21, lane_max_pages.as_bytes_for(lanes.len()));
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_BF16_KV_GQA_SPLIT_B8_KERNEL,
        base_cfg.num_kv_heads * splits,
        lanes.len() * max_lane_rows,
        32,
    )?;

    if splits > 1 {
        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, v.sinks);
        encoder.bind(3, v.attn_gate);
        encoder.bind(4, base_cfg.out);
        encoder.set_bytes(5, v.base_params.as_bytes());
        encoder.dispatch_threadgroups(
            ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
            base_cfg.num_q_heads,
            base_cfg.num_queries,
            32,
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Loop Controllers & Block Depth Attention Residuals (`AttnRes`)
// ---------------------------------------------------------------------------

/// Compute `[rms_norm_no_gamma(cur, eps), rms_norm_no_gamma(msg, eps)]` -> `out[rows, 2 * hidden_size]`.
pub fn encode_loop_rms_concat(
    encoder: &Encoder<'_>,
    cur: &Buffer,
    msg: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 || hidden_size == 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "invalid loop_rms_concat parameters".into(),
        ));
    }
    let in_bytes = checked_f32_bytes(rows, hidden_size, "loop_rms_concat in")?;
    let out_bytes = checked_f32_bytes(rows, 2 * hidden_size, "loop_rms_concat out")?;
    check_buf_bytes(cur, in_bytes, "loop_rms_concat cur")?;
    check_buf_bytes(msg, in_bytes, "loop_rms_concat msg")?;
    check_buf_bytes(out, out_bytes, "loop_rms_concat out")?;

    let params = LoopConcatParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        eps,
        pad0: 0,
    };

    encoder.bind(0, cur);
    encoder.bind(1, msg);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups("loop_rms_concat_f32", rows, 1, rmsnorm_lanes(hidden_size))
}

/// Fused `forget` + `gain` low-rank (`R <= 256`) projections + tanh gated mix (`FP32` or `BF16` weights).
#[allow(clippy::too_many_arguments)]
pub fn encode_loop_controller_mix(
    encoder: &Encoder<'_>,
    cur: &Buffer,
    msg: &Buffer,
    gate: &Buffer,
    w_forget: &Buffer,
    w_gain: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    rank: usize,
    weights_bf16: bool,
) -> Result<(), GpuError> {
    if rows == 0 || hidden_size == 0 || rank == 0 || rank > MAX_LOOP_CTRL_RANK {
        return Err(GpuError::Encode(format!(
            "invalid loop_controller_mix dimensions rows={rows}, D={hidden_size}, rank={rank}"
        )));
    }
    let io_bytes = checked_f32_bytes(rows, hidden_size, "loop_controller_mix io")?;
    let gate_bytes = checked_f32_bytes(rows, rank, "loop_controller_mix gate")?;
    let w_elem = if weights_bf16 { 2 } else { 4 };
    let w_bytes = hidden_size
        .checked_mul(rank)
        .and_then(|n| n.checked_mul(w_elem))
        .ok_or_else(|| GpuError::Encode("controller weight byte overflow".into()))?;

    check_buf_bytes(cur, io_bytes, "loop_controller_mix cur")?;
    check_buf_bytes(msg, io_bytes, "loop_controller_mix msg")?;
    check_buf_bytes(gate, gate_bytes, "loop_controller_mix gate")?;
    check_buf_bytes(w_forget, w_bytes, "loop_controller_mix w_forget")?;
    check_buf_bytes(w_gain, w_bytes, "loop_controller_mix w_gain")?;
    check_buf_bytes(out, io_bytes, "loop_controller_mix out")?;

    let params = LoopControllerMixParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        rank: rank as u32,
        pad0: 0,
    };

    encoder.bind(0, cur);
    encoder.bind(1, msg);
    encoder.bind(2, gate);
    encoder.bind(3, w_forget);
    encoder.bind(4, w_gain);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    if weights_bf16 {
        if rows == 1 && rank.is_multiple_of(8) {
            return encoder.dispatch_threadgroups(
                LOOP_CONTROLLER_MIX_BF16_R1_KERNEL,
                hidden_size.div_ceil(16),
                1,
                128,
            );
        }
        if (2..=16).contains(&rows) {
            return encoder.dispatch_threadgroups(
                LOOP_CONTROLLER_MIX_BF16_MMA_R8_KERNEL,
                hidden_size.div_ceil(32),
                rows.div_ceil(8),
                128,
            );
        }
        if rows > 16 {
            return encoder.dispatch_threadgroups(
                LOOP_CONTROLLER_MIX_BF16_MMA_KERNEL,
                hidden_size.div_ceil(32),
                rows.div_ceil(32),
                128,
            );
        }
        return encoder.dispatch_threadgroups(
            "loop_controller_mix_bf16",
            hidden_size.div_ceil(64),
            rows,
            64,
        );
    }
    encoder.dispatch_threadgroups(
        "loop_controller_mix_f32",
        hidden_size.div_ceil(64),
        rows,
        64,
    )
}

/// Elementwise `(1 - tanh(forget)) * cur + tanh(gain) * msg` over `count` floats.
pub fn encode_loop_controller_apply(
    encoder: &Encoder<'_>,
    cur: &Buffer,
    msg: &Buffer,
    forget_pre: &Buffer,
    gain_pre: &Buffer,
    out: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Err(GpuError::Encode(
            "loop_controller_apply count must be non-zero".into(),
        ));
    }
    let bytes = checked_f32_bytes(count, 1, "loop_controller_apply")?;
    check_buf_bytes(cur, bytes, "cur")?;
    check_buf_bytes(msg, bytes, "msg")?;
    check_buf_bytes(forget_pre, bytes, "forget_pre")?;
    check_buf_bytes(gain_pre, bytes, "gain_pre")?;
    check_buf_bytes(out, bytes, "out")?;

    encoder.bind(0, cur);
    encoder.bind(1, msg);
    encoder.bind(2, forget_pre);
    encoder.bind(3, gain_pre);
    encoder.bind(4, out);
    encoder.set_u32(5, count as u32);
    encoder.dispatch_1d("loop_controller_apply_f32", count)
}

/// Mix `blocks[num_blocks, rows, hidden_size]` + `cur[rows, hidden_size]` against
/// `queries[num_queries, hidden_size]` -> `out[rows, num_queries, hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_res_mix(
    encoder: &Encoder<'_>,
    blocks: Option<&Buffer>,
    num_blocks: usize,
    cur: &Buffer,
    queries: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
) -> Result<(), GpuError> {
    encode_attn_res_mix_impl(
        encoder,
        blocks,
        num_blocks,
        cur,
        queries,
        out,
        rows,
        hidden_size,
        num_queries,
        normalize_values,
        eps,
        false,
    )
}

/// Mix `blocks[num_blocks, rows, hidden_size]` + `cur[rows, hidden_size]` against
/// `queries[num_queries, hidden_size]` -> `out[num_queries, rows, hidden_size]`
/// (`q_major` layout so query `qi`'s output is contiguous at `out.f32_rows(qi * rows, rows, hidden_size)`).
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_res_mix_q_major(
    encoder: &Encoder<'_>,
    blocks: Option<&Buffer>,
    num_blocks: usize,
    cur: &Buffer,
    queries: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
) -> Result<(), GpuError> {
    encode_attn_res_mix_impl(
        encoder,
        blocks,
        num_blocks,
        cur,
        queries,
        out,
        rows,
        hidden_size,
        num_queries,
        normalize_values,
        eps,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_attn_res_mix_impl(
    encoder: &Encoder<'_>,
    blocks: Option<&Buffer>,
    num_blocks: usize,
    cur: &Buffer,
    queries: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
    q_major: bool,
) -> Result<(), GpuError> {
    if rows == 0 || hidden_size == 0 || num_queries == 0 {
        return Err(GpuError::Encode(
            "AttnRes rows, hidden_size, and num_queries must be non-zero".into(),
        ));
    }
    if num_blocks + 1 > MAX_ATTN_RES_STATES {
        return Err(GpuError::Encode(format!(
            "AttnRes states ({}) exceeds MAX_ATTN_RES_STATES ({MAX_ATTN_RES_STATES})",
            num_blocks + 1
        )));
    }
    if num_queries > MAX_ATTN_RES_QUERIES {
        return Err(GpuError::Encode(format!(
            "AttnRes num_queries ({num_queries}) exceeds MAX_ATTN_RES_QUERIES ({MAX_ATTN_RES_QUERIES})"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "AttnRes eps must be finite and positive".into(),
        ));
    }

    let cur_bytes = checked_f32_bytes(rows, hidden_size, "AttnRes cur")?;
    let q_bytes = checked_f32_bytes(num_queries, hidden_size, "AttnRes queries")?;
    let out_bytes = checked_f32_bytes(rows, num_queries * hidden_size, "AttnRes out")?;
    check_buf_bytes(cur, cur_bytes, "AttnRes cur")?;
    check_buf_bytes(queries, q_bytes, "AttnRes queries")?;
    check_buf_bytes(out, out_bytes, "AttnRes out")?;

    let blocks_buf = if num_blocks > 0 {
        let b = blocks.ok_or_else(|| {
            GpuError::Encode("AttnRes blocks buffer required when num_blocks > 0".into())
        })?;
        check_buf_bytes(
            b,
            checked_f32_bytes(num_blocks, rows * hidden_size, "AttnRes blocks")?,
            "AttnRes blocks",
        )?;
        b
    } else {
        cur
    };

    let params = AttnResParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        num_blocks: num_blocks as u32,
        num_queries: num_queries as u32,
        normalize_values: u32::from(normalize_values),
        eps,
        q_major: u32::from(q_major),
        fuse_flags: 0,
    };

    encoder.bind(0, blocks_buf);
    encoder.bind(1, cur);
    encoder.bind(2, queries);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    let threads = rmsnorm_lanes(hidden_size).min(256);
    encoder.dispatch_threadgroups("attn_res_mix_f32", rows, 1, threads)
}

/// Scratch floats per row required by [`encode_attn_res_mix_with_scratch`].
pub const ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW: usize =
    (MAX_ATTN_RES_QUERIES + 1) * MAX_ATTN_RES_STATES;

/// Mix `AttnRes` depth states using multi-core 2-pass (`attn_res_scores_f32` +
/// `attn_res_combine_f32`) when `rows <= 16 && num_blocks >= 3 && hidden_size >= 512`,
/// falling back to single-pass `attn_res_mix_f32` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_res_mix_with_scratch(
    encoder: &Encoder<'_>,
    blocks: Option<&Buffer>,
    num_blocks: usize,
    cur: &Buffer,
    queries: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
    q_major: bool,
) -> Result<(), GpuError> {
    if rows > 16
        || num_blocks < 2
        || hidden_size < 512
        || !hidden_size.is_multiple_of(4)
        || scratch.len() < rows * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW * 4
    {
        return encode_attn_res_mix_impl(
            encoder,
            blocks,
            num_blocks,
            cur,
            queries,
            out,
            rows,
            hidden_size,
            num_queries,
            normalize_values,
            eps,
            q_major,
        );
    }

    if rows == 0 || num_queries == 0 {
        return Err(GpuError::Encode(
            "AttnRes rows and num_queries must be non-zero".into(),
        ));
    }
    if num_blocks + 1 > MAX_ATTN_RES_STATES || num_queries > MAX_ATTN_RES_QUERIES {
        return Err(GpuError::Encode(
            "AttnRes states or queries exceed limit".into(),
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "AttnRes eps must be finite and positive".into(),
        ));
    }

    let cur_bytes = checked_f32_bytes(rows, hidden_size, "AttnRes cur")?;
    let q_bytes = checked_f32_bytes(num_queries, hidden_size, "AttnRes queries")?;
    let out_bytes = checked_f32_bytes(rows, num_queries * hidden_size, "AttnRes out")?;
    check_buf_bytes(cur, cur_bytes, "AttnRes cur")?;
    check_buf_bytes(queries, q_bytes, "AttnRes queries")?;
    check_buf_bytes(out, out_bytes, "AttnRes out")?;
    let blocks_buf = blocks.ok_or_else(|| {
        GpuError::Encode("AttnRes blocks buffer required when num_blocks > 0".into())
    })?;
    check_buf_bytes(
        blocks_buf,
        checked_f32_bytes(num_blocks, rows * hidden_size, "AttnRes blocks")?,
        "AttnRes blocks",
    )?;

    let params = AttnResParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        num_blocks: num_blocks as u32,
        num_queries: num_queries as u32,
        normalize_values: u32::from(normalize_values),
        eps,
        q_major: u32::from(q_major),
        fuse_flags: 0,
    };

    encoder.bind(0, blocks_buf);
    encoder.bind(1, cur);
    encoder.bind(2, queries);
    encoder.bind(3, scratch);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(ATTN_RES_SCORES_F32_KERNEL, num_blocks + 1, rows, 128)?;

    encoder.bind(0, blocks_buf);
    encoder.bind(1, cur);
    encoder.bind(2, scratch);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RES_COMBINE_F32_KERNEL,
        (hidden_size / 4).div_ceil(64),
        rows,
        64,
    )
}

/// Deinterleave `src` (`[rows, sum(widths)]`, `float4`-aligned widths) into 3 or 5 contiguous outputs.
#[allow(clippy::too_many_arguments)]
pub fn encode_split_rows_5way_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    rows: usize,
    outputs: &[(&Buffer, usize)],
) -> Result<(), GpuError> {
    if rows == 0 || (outputs.len() != 3 && outputs.len() != 5) {
        return Err(GpuError::Encode(
            "encode_split_rows_5way_f32 requires rows > 0 and 3 or 5 outputs".into(),
        ));
    }
    let mut ends4 = [0u32; 5];
    let mut running = 0usize;
    for (idx, &(dst, width)) in outputs.iter().enumerate() {
        if width == 0 || !width.is_multiple_of(4) {
            return Err(GpuError::Encode(
                "split_rows_5way_f32 widths must be non-zero multiples of 4".into(),
            ));
        }
        check_buf_bytes(
            dst,
            checked_f32_bytes(rows, width, "split dst")?,
            "split dst",
        )?;
        running = running
            .checked_add(width)
            .ok_or_else(|| GpuError::Encode("split_rows total width overflow".into()))?;
        ends4[idx] = (running / 4) as u32;
    }
    check_buf_bytes(
        src,
        checked_f32_bytes(rows, running, "split src")?,
        "split src",
    )?;

    let total_cols4 = running / 4;
    let params = SplitRows5Params {
        rows: rows as u32,
        total_cols4: total_cols4 as u32,
        end0_4: ends4[0],
        end1_4: ends4[1],
        end2_4: ends4[2],
        end3_4: if outputs.len() == 5 {
            ends4[3]
        } else {
            ends4[2]
        },
        num_outputs: outputs.len() as u32,
        pad0: 0,
    };

    encoder.bind(0, src);
    let fb = outputs[0].0;
    for slot in 0..5 {
        encoder.bind(1 + slot, outputs.get(slot).map_or(fb, |(b, _)| *b));
    }
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        SPLIT_ROWS_5WAY_F32_KERNEL,
        total_cols4.div_ceil(256),
        rows,
        256,
    )
}

/// Copy the leading `cols` `f32` columns of each row from `src` (`[rows, src_row_stride]`,
/// both `float4`-aligned) into contiguous `dst` (`[rows, cols]`), reusing
/// [`SPLIT_ROWS_5WAY_F32_KERNEL`] with `num_outputs = 1` so trailing columns are never read
/// or written.
pub fn encode_slice_cols_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    rows: usize,
    src_row_stride: usize,
    cols: usize,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 || src_row_stride < cols {
        return Err(GpuError::Encode(
            "encode_slice_cols_f32 requires rows > 0, cols > 0, and src_row_stride >= cols".into(),
        ));
    }
    if !cols.is_multiple_of(4) || !src_row_stride.is_multiple_of(4) {
        return Err(GpuError::Encode(
            "encode_slice_cols_f32 requires float4-aligned cols and src_row_stride".into(),
        ));
    }
    check_buf_bytes(
        src,
        checked_f32_bytes(rows, src_row_stride, "slice_cols src")?,
        "slice_cols src",
    )?;
    check_buf_bytes(
        dst,
        checked_f32_bytes(rows, cols, "slice_cols dst")?,
        "slice_cols dst",
    )?;

    let total_cols4 = src_row_stride / 4;
    let end0_4 = cols / 4;
    let params = SplitRows5Params {
        rows: rows as u32,
        total_cols4: total_cols4 as u32,
        end0_4: end0_4 as u32,
        end1_4: end0_4 as u32,
        end2_4: end0_4 as u32,
        end3_4: end0_4 as u32,
        num_outputs: 1,
        pad0: 0,
    };

    encoder.bind(0, src);
    for slot in 0..5 {
        encoder.bind(1 + slot, dst);
    }
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(SPLIT_ROWS_5WAY_F32_KERNEL, end0_4.div_ceil(256), rows, 256)
}

// ---------------------------------------------------------------------------
// 5. General-Shape 2D Projections (`Q4G64`, `BF16`, `F32`)
// ---------------------------------------------------------------------------

/// Dispatch `q4_matmul_row_f32` (`in_features % 64 == 0`, any `rows >= 1`, `output >= 1`).
pub fn encode_q4_matmul_row_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    if rows == 0 || output == 0 || input == 0 || !input.is_multiple_of(64) {
        return Err(GpuError::Encode(
            "invalid Q4G64 projection dimensions".into(),
        ));
    }
    let groups = input / 64;
    check_buf_bytes(buffers[0], checked_f32_bytes(rows, input, "Q4 x")?, "Q4 x")?;
    check_buf_bytes(buffers[1], output * groups * 32, "Q4 packed")?;
    check_buf_bytes(buffers[2], output * groups * 2, "Q4 scales")?;
    check_buf_bytes(buffers[3], output * groups * 2, "Q4 biases")?;
    check_buf_bytes(
        buffers[4],
        checked_f32_bytes(rows, output, "Q4 out")?,
        "Q4 out",
    )?;

    for (slot, buf) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buf);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let split_k = output < 256 && input >= 256;
    let gx = if split_k { output } else { output.div_ceil(4) };
    let gy = rows.div_ceil(8);
    encoder.dispatch_threadgroups("q4_matmul_row_f32", gx, gy, 128)
}

/// Shared host/MSL `split_k` predicate for `bf16_matmul_row_f32` and `f32_matmul_row`.
const fn dense_matmul_row_uses_split_k(output: usize, input: usize) -> bool {
    (output < 256 && input >= 256) || (output <= 512 && input >= 4096)
}

/// Dispatch `bf16_matmul_row_f32` directly (exact FP32 accumulation with
/// 4-way intra-TG split-K when `(output < 256 && input >= 256) || (output <= 512 && input >= 4096)`).
pub fn encode_bf16_matmul_row_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || output == 0 || input == 0 {
        return Err(GpuError::Encode(
            "BF16 projection dimensions must be non-zero".into(),
        ));
    }
    check_buf_bytes(x, checked_f32_bytes(rows, input, "BF16 x")?, "BF16 x")?;
    check_buf_bytes(
        weight,
        output
            .checked_mul(input)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| GpuError::Encode("BF16 weight byte overflow".into()))?,
        "BF16 weight",
    )?;
    check_buf_bytes(
        out,
        checked_f32_bytes(rows, output, "BF16 out")?,
        "BF16 out",
    )?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x3(3, [rows as u32, output as u32, input as u32]);
    let split_k = dense_matmul_row_uses_split_k(output, input);
    let gx = if split_k { output } else { output.div_ceil(4) };
    encoder.dispatch_threadgroups("bf16_matmul_row_f32", gx, rows.div_ceil(8), 128)
}

/// Dispatch `bf16_matmul_f32_mma_r8` directly (`8 x 32 x 32` exact-FP32-input
/// `simdgroup_matrix<float, 8, 8>` MMA, `5,760 B` TG SRAM = `5` TGs/core on Apple8).
pub fn encode_bf16_matmul_f32_mma_r8(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || output == 0 || input == 0 {
        return Err(GpuError::Encode(
            "BF16 projection dimensions must be non-zero".into(),
        ));
    }
    check_buf_bytes(x, checked_f32_bytes(rows, input, "BF16 x")?, "BF16 x")?;
    check_buf_bytes(
        weight,
        checked_bf16_bytes(output, input, "BF16 weight")?,
        "BF16 weight",
    )?;
    check_buf_bytes(
        out,
        checked_f32_bytes(rows, output, "BF16 out")?,
        "BF16 out",
    )?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x3(3, [rows as u32, output as u32, input as u32]);
    encoder.dispatch_threadgroups(
        BF16_MATMUL_F32_MMA_R8_KERNEL,
        output.div_ceil(32),
        rows.div_ceil(8),
        128,
    )
}

/// Dispatch dense `BF16` 2D projection (`bf16_matmul_row_f32` for `rows <= 8`,
/// `bf16_matmul_tile_f32` for `rows > 8`).
pub fn encode_bf16_matmul_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows <= 8 {
        return encode_bf16_matmul_row_f32(encoder, rows, output, input, x, weight, out);
    }
    if output == 0 || input == 0 {
        return Err(GpuError::Encode(
            "BF16 projection dimensions must be non-zero".into(),
        ));
    }
    check_buf_bytes(x, checked_f32_bytes(rows, input, "BF16 x")?, "BF16 x")?;
    check_buf_bytes(
        weight,
        output
            .checked_mul(input)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| GpuError::Encode("BF16 weight byte overflow".into()))?,
        "BF16 weight",
    )?;
    check_buf_bytes(
        out,
        checked_f32_bytes(rows, output, "BF16 out")?,
        "BF16 out",
    )?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x3(3, [rows as u32, output as u32, input as u32]);
    encoder.dispatch_threadgroups(
        "bf16_matmul_tile_f32",
        output.div_ceil(64),
        rows.div_ceil(64),
        128,
    )
}

/// Dispatch exact-FP32-input dense `BF16` 2D projection (`bf16_matmul_row_f32` for `rows <= 16`
/// or ultra-tiny grids, `bf16_matmul_f32_mma` `16x16x32` for `rows > 16`).
pub fn encode_bf16_matmul_f32_mma(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if output == 0 || input == 0 {
        return Err(GpuError::Encode(
            "BF16 projection dimensions must be non-zero".into(),
        ));
    }
    if rows <= 16 || (output.div_ceil(16) * rows.div_ceil(16)) < 16 {
        return encode_bf16_matmul_row_f32(encoder, rows, output, input, x, weight, out);
    }
    check_buf_bytes(x, checked_f32_bytes(rows, input, "BF16 x")?, "BF16 x")?;
    check_buf_bytes(
        weight,
        checked_bf16_bytes(output, input, "BF16 weight")?,
        "BF16 weight",
    )?;
    check_buf_bytes(
        out,
        checked_f32_bytes(rows, output, "BF16 out")?,
        "BF16 out",
    )?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x3(3, [rows as u32, output as u32, input as u32]);
    encoder.dispatch_threadgroups(
        BF16_MATMUL_F32_MMA_KERNEL,
        output.div_ceil(16),
        rows.div_ceil(16),
        128,
    )
}

/// Dispatch dense `F32` 2D projection (`f32_matmul_row`).
pub fn encode_f32_matmul_row(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || output == 0 || input == 0 {
        return Err(GpuError::Encode(
            "F32 projection dimensions must be non-zero".into(),
        ));
    }
    check_buf_bytes(x, checked_f32_bytes(rows, input, "F32 x")?, "F32 x")?;
    check_buf_bytes(
        weight,
        checked_f32_bytes(output, input, "F32 weight")?,
        "F32 weight",
    )?;
    check_buf_bytes(out, checked_f32_bytes(rows, output, "F32 out")?, "F32 out")?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x3(3, [rows as u32, output as u32, input as u32]);
    let split_k = dense_matmul_row_uses_split_k(output, input);
    let gx = if split_k { output } else { output.div_ceil(4) };
    encoder.dispatch_threadgroups("f32_matmul_row", gx, rows.div_ceil(8), 128)
}

// ---------------------------------------------------------------------------
// 6. Sparse MoE Routing, Indirect Grouped GEMV & 3-Bucket Grouped GEMM
// ---------------------------------------------------------------------------

/// Router probability function for [`encode_moe_route_topk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeScoringKind {
    Sigmoid,
    Softmax,
}

/// Extended router probability function for additive MoE routing kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRoutingFunc {
    Sigmoid,
    Softmax,
    /// Numerically stable `sqrt(softplus(x))` probability with `1e-20f` normalization denominator.
    SqrtSoftplus,
}

impl From<MoeScoringKind> for MoeRoutingFunc {
    fn from(kind: MoeScoringKind) -> Self {
        match kind {
            MoeScoringKind::Sigmoid => Self::Sigmoid,
            MoeScoringKind::Softmax => Self::Softmax,
        }
    }
}

impl MoeRoutingFunc {
    pub(crate) const fn as_raw(self) -> u32 {
        match self {
            Self::Sigmoid => 0,
            Self::Softmax => 1,
            Self::SqrtSoftplus => 2,
        }
    }
}

/// Optional hierarchical `noaux_tc` group-limited top-k routing parameters.
///
/// Experts are partitioned into `group_count` contiguous groups of `num_experts / group_count`.
/// Each group is scored by the sum of its top-2 biased expert scores, only the top
/// `group_used_count` groups remain eligible, and final top-`k` expert selection runs over those
/// kept groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeNoAuxTcConfig {
    pub group_count: usize,
    pub group_used_count: usize,
}

impl MoeNoAuxTcConfig {
    pub fn validate(&self, num_experts: usize) -> Result<(), GpuError> {
        if self.group_count <= 1
            || self.group_count > 64
            || self.group_used_count == 0
            || self.group_used_count >= self.group_count
            || !num_experts.is_multiple_of(self.group_count)
        {
            return Err(GpuError::Encode(
                "invalid noaux_tc group routing configuration".into(),
            ));
        }
        Ok(())
    }

    pub(crate) const fn pack_u16_pair(self) -> u32 {
        (self.group_count as u32) | ((self.group_used_count as u32) << 16)
    }

    pub(crate) const fn pack_into_pad0_upper(self, pad0_flags: u32) -> u32 {
        (pad0_flags & 0xF)
            | ((self.group_count as u32) << 4)
            | ((self.group_used_count as u32) << 16)
    }
}

/// Extended MoE top-k router configuration supporting `SqrtSoftplus` and `noaux_tc`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeRouterConfig {
    pub routing: MoeRoutingFunc,
    pub route_scale: f32,
    pub norm_topk_prob: bool,
    pub noaux_tc: Option<MoeNoAuxTcConfig>,
}

impl MoeRouterConfig {
    pub const fn new(routing: MoeRoutingFunc, route_scale: f32, norm_topk_prob: bool) -> Self {
        Self {
            routing,
            route_scale,
            norm_topk_prob,
            noaux_tc: None,
        }
    }

    pub const fn with_noaux_tc(mut self, group_count: usize, group_used_count: usize) -> Self {
        self.noaux_tc = Some(MoeNoAuxTcConfig {
            group_count,
            group_used_count,
        });
        self
    }
}

/// Expert FFN activation for grouped MoE kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoeActivationKind {
    SwiGlu,
    Situ {
        gate_softcap: f32,
        up_softcap: f32,
    },
    /// Clamped SwiGLU (`min(silu(gate), limit) * clamp(up, -limit, limit)`).
    ClampedSwiGlu {
        limit: f32,
    },
    /// Pre-clamped SwiGLU (`silu(min(gate, limit)) * clamp(up, -limit, limit)`).
    PreClampedSwiGlu {
        limit: f32,
    },
    /// Clamped squared ReLU (`(tanh_clamp_scale * tanh(max(x, 0) / tanh_clamp_scale))^2`),
    /// used with 2-matrix (`Single`) MoE experts (`w1`, `w2`, no `w3` gate).
    ClampedSquaredRelu {
        tanh_clamp_scale: f32,
    },
    /// Elementwise SiLU (`x / (1 + exp(-x))`), used with 2-matrix (`Single`) MoE experts.
    Silu,
}

impl MoeActivationKind {
    pub(crate) fn as_raw(self) -> Result<(u32, f32, f32), GpuError> {
        match self {
            Self::SwiGlu => Ok((0, 1.0, 1.0)),
            Self::Situ {
                gate_softcap,
                up_softcap,
            } => {
                if !gate_softcap.is_finite()
                    || gate_softcap <= 0.0
                    || !up_softcap.is_finite()
                    || up_softcap <= 0.0
                {
                    return Err(GpuError::Encode(
                        "SITU softcaps must be finite and strictly positive".into(),
                    ));
                }
                Ok((1, gate_softcap, up_softcap))
            }
            Self::ClampedSwiGlu { limit } => {
                if !limit.is_finite() || limit <= 0.0 {
                    return Err(GpuError::Encode(
                        "ClampedSwiGlu limit must be finite and strictly positive".into(),
                    ));
                }
                Ok((2, limit, limit))
            }
            Self::PreClampedSwiGlu { limit } => {
                if !limit.is_finite() || limit <= 0.0 {
                    return Err(GpuError::Encode(
                        "PreClampedSwiGlu limit must be finite and strictly positive".into(),
                    ));
                }
                Ok((3, limit, limit))
            }
            Self::ClampedSquaredRelu { tanh_clamp_scale } => {
                if !tanh_clamp_scale.is_finite() || tanh_clamp_scale <= 0.0 {
                    return Err(GpuError::Encode(
                        "ClampedSquaredRelu tanh_clamp_scale must be finite and strictly positive"
                            .into(),
                    ));
                }
                Ok((6, tanh_clamp_scale, tanh_clamp_scale))
            }
            Self::Silu => Ok((5, 1.0, 1.0)),
        }
    }
}

/// Borrowed stacked 3D expert weight buffers (`[num_experts, out_features, in_features]`).
#[derive(Clone, Copy)]
pub enum MoeExpertWeights<'a> {
    Affine {
        bits: u32,
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    /// OCP MXFP4 (`E2M1` nibbles + per-32 `UE8M0` `u8` scales, zero biases).
    Mxfp4 {
        packed: &'a Buffer,
        scales: &'a Buffer,
    },
    Bf16 {
        weight: &'a Buffer,
    },
    F32 {
        weight: &'a Buffer,
    },
}

impl<'a> MoeExpertWeights<'a> {
    fn validate(
        &self,
        num_experts: usize,
        out_f: usize,
        in_f: usize,
        label: &str,
    ) -> Result<(), GpuError> {
        match *self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
            } => {
                if !in_f.is_multiple_of(64) {
                    return Err(GpuError::Encode(format!(
                        "{label} affine in_features ({in_f}) must be divisible by 64"
                    )));
                }
                let group_bytes = match bits {
                    3 => 6 * core::mem::size_of::<u32>(),
                    4 => 32usize,
                    5 => 40usize,
                    6 => 48usize,
                    8 => 64usize,
                    _ => {
                        return Err(GpuError::Encode(format!(
                            "unsupported affine expert bit width {bits}"
                        )))
                    }
                };
                let groups = in_f / 64;
                let total_rows = num_experts
                    .checked_mul(out_f)
                    .ok_or_else(|| GpuError::Encode("expert row count overflow".into()))?;
                check_buf_bytes(packed, total_rows * groups * group_bytes, label)?;
                check_buf_bytes(scales, total_rows * groups * 2, label)?;
                check_buf_bytes(biases, total_rows * groups * 2, label)?;
            }
            Self::Mxfp4 { packed, scales } => {
                if !in_f.is_multiple_of(32) {
                    return Err(GpuError::Encode(format!(
                        "{label} MXFP4 in_features ({in_f}) must be divisible by 32"
                    )));
                }
                let groups = in_f / 32;
                let total_rows = num_experts
                    .checked_mul(out_f)
                    .ok_or_else(|| GpuError::Encode("expert row count overflow".into()))?;
                check_buf_bytes(packed, total_rows * (in_f / 2), label)?;
                check_buf_bytes(scales, total_rows * groups, label)?;
            }
            Self::Bf16 { weight } => {
                let bytes = num_experts
                    .checked_mul(out_f)
                    .and_then(|r| r.checked_mul(in_f))
                    .and_then(|e| e.checked_mul(2))
                    .ok_or_else(|| GpuError::Encode("BF16 expert byte overflow".into()))?;
                check_buf_bytes(weight, bytes, label)?;
            }
            Self::F32 { weight } => {
                let bytes = num_experts
                    .checked_mul(out_f)
                    .and_then(|r| r.checked_mul(in_f))
                    .and_then(|e| e.checked_mul(4))
                    .ok_or_else(|| GpuError::Encode("F32 expert byte overflow".into()))?;
                check_buf_bytes(weight, bytes, label)?;
            }
        }
        Ok(())
    }
}

/// Reusable GPU scratch workspace for both Decode Indirect Grouped GEMV and
/// Virtual-Layer-First 3-Bucket Grouped GEMM.
pub struct MoeGroupedWorkspace {
    pub(crate) max_tokens: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub topk_ids: Buffer,
    pub topk_weights: Buffer,
    pub active_experts: Buffer,
    pub expert_counts: Buffer,
    pub expert_offsets: Buffer,
    pub grouped_tokens: Buffer,
    pub grouped_weights: Buffer,
    pub assign_to_grouped: Buffer,
    pub tiles_64: Buffer,
    pub tiles_32: Buffer,
    pub tiles_16: Buffer,
    pub indirect_args: Buffer,
    pub x_half: Buffer,
    pub inter_buf: Buffer,
    pub expert_y: Buffer,
}

impl MoeGroupedWorkspace {
    /// Allocate workspace buffers for up to `max_tokens` tokens.
    pub fn allocate(
        device: &Device,
        max_tokens: usize,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, GpuError> {
        if max_tokens == 0
            || num_experts == 0
            || num_experts > MAX_MOE_EXPERTS
            || top_k == 0
            || top_k > MAX_MOE_TOPK
            || top_k > num_experts
            || hidden_size == 0
            || intermediate_size == 0
        {
            return Err(GpuError::Encode(
                "invalid MoeGroupedWorkspace geometry".into(),
            ));
        }
        let max_assign = max_tokens
            .checked_mul(top_k)
            .ok_or_else(|| GpuError::Encode("max_assign overflow".into()))?;
        let max_tiles_8 = num_experts + (max_assign / 8) + 2;
        let max_tiles_64 = (max_assign / 64) + num_experts + 1;

        Ok(Self {
            max_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            topk_ids: device.buffer(max_assign * 4)?,
            topk_weights: device.buffer(max_assign * 4)?,
            active_experts: device.buffer(max_tiles_8 * 4)?,
            expert_counts: device.buffer(num_experts * 4)?,
            expert_offsets: device.buffer((max_tiles_8 + 1) * 4)?,
            grouped_tokens: device.buffer(max_assign * 4)?,
            grouped_weights: device.buffer(max_assign * 4)?,
            assign_to_grouped: device.buffer(max_assign * 4)?,
            tiles_64: device.buffer(max_tiles_64 * 16)?,
            tiles_32: device.buffer((num_experts + 1) * 16)?,
            tiles_16: device.buffer((2 * num_experts + 2) * 16)?,
            indirect_args: device.buffer(18 * 4)?,
            x_half: device.buffer(max_tokens * hidden_size * 2)?,
            inter_buf: device.buffer(max_assign * intermediate_size * 4)?,
            expert_y: device.buffer(max_assign * hidden_size * 4)?,
        })
    }

    /// Maximum token count currently allocated.
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }
}

/// Dispatch `moe_route_topk_f32` writing `topk_ids[num_tokens, top_k]` and `topk_weights[num_tokens, top_k]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_topk(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    topk_ids: &Buffer,
    topk_weights: &Buffer,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    scoring: MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
) -> Result<(), GpuError> {
    encode_moe_route_topk_configured(
        encoder,
        logits,
        bias,
        topk_ids,
        topk_weights,
        num_tokens,
        num_experts,
        top_k,
        MoeRouterConfig::new(scoring.into(), route_scale, norm_topk_prob),
    )
}

/// Dispatch `moe_route_topk_f32` / `moe_route_topk_e512_f32` using an extended [`MoeRouterConfig`].
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_topk_configured(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    topk_ids: &Buffer,
    topk_weights: &Buffer,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    config: MoeRouterConfig,
) -> Result<(), GpuError> {
    if num_tokens == 0
        || num_experts == 0
        || num_experts > MAX_MOE_EXPERTS
        || top_k == 0
        || top_k > MAX_MOE_TOPK
        || top_k > num_experts
        || !config.route_scale.is_finite()
        || config.route_scale <= 0.0
    {
        return Err(GpuError::Encode(
            "invalid moe_route_topk configuration".into(),
        ));
    }
    let noaux_packed = if let Some(noaux) = config.noaux_tc {
        noaux.validate(num_experts)?;
        noaux.pack_u16_pair()
    } else {
        0
    };
    check_buf_bytes(
        logits,
        checked_f32_bytes(num_tokens, num_experts, "router logits")?,
        "router logits",
    )?;
    let out_bytes = checked_f32_bytes(num_tokens, top_k, "router topk")?;
    check_buf_bytes(topk_ids, out_bytes, "topk_ids")?;
    check_buf_bytes(topk_weights, out_bytes, "topk_weights")?;

    let (bias_buf, has_bias) = match bias {
        Some(b) => {
            check_buf_bytes(
                b,
                checked_f32_bytes(num_experts, 1, "router bias")?,
                "router bias",
            )?;
            (b, 1u32)
        }
        None => (logits, 0u32),
    };

    let params = MoeRouterParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        scoring: config.routing.as_raw(),
        has_bias,
        norm_topk_prob: u32::from(config.norm_topk_prob),
        route_scale: config.route_scale,
        pad0: noaux_packed,
    };

    encoder.bind(0, logits);
    encoder.bind(1, bias_buf);
    encoder.bind(2, topk_ids);
    encoder.bind(3, topk_weights);
    encoder.set_bytes(4, params.as_bytes());
    let kernel = if num_experts <= MAX_MOE_EXPERTS_BASE {
        "moe_route_topk_f32"
    } else {
        MOE_ROUTE_TOPK_E512_F32_KERNEL
    };
    encoder.dispatch_threadgroups(kernel, num_tokens.div_ceil(4), 1, 128)
}

/// Encode Decode / Small-Batch (`num_tokens <= 16`) Indirect Grouped MoE GEMV
/// from `ws.topk_ids` and `ws.topk_weights` into `out[num_tokens, hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_indirect_gemv(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS || num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "encode_moe_indirect_gemv requires 1..={MAX_MOE_INDIRECT_GEMV_TOKENS} tokens (ws max {}), got {num_tokens}",
            ws.max_tokens
        )));
    }
    let d = ws.hidden_size;
    let inter = ws.intermediate_size;
    let io_bytes = checked_f32_bytes(num_tokens, d, "MoE GEMV io")?;
    check_buf_bytes(x, io_bytes, "MoE GEMV x")?;
    check_buf_bytes(out, io_bytes, "MoE GEMV out")?;
    w13.validate(ws.num_experts, 2 * inter, d, "MoE w13")?;
    w2.validate(ws.num_experts, d, inter, "MoE w2")?;

    let (act_kind, gate_sc, up_sc) = activation.as_raw()?;
    let w13_use_m1 = num_tokens == 1 && matches!(w13, MoeExpertWeights::Affine { .. });
    let w2_use_m1 = num_tokens == 1 && matches!(w2, MoeExpertWeights::Affine { .. });
    let w13_gx = if w13_use_m1 {
        inter.div_ceil(8)
    } else {
        inter.div_ceil(4)
    };
    let w2_gx = if w2_use_m1 {
        d.div_ceil(8)
    } else {
        d.div_ceil(4)
    };

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: ws.num_experts as u32,
        top_k: ws.top_k as u32,
        hidden_size: d as u32,
        intermediate_size: inter as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: 0,
    };

    // 1. Zero-atomic compaction + GPU indirect grid write:
    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.assign_to_grouped);
    encoder.bind(7, &ws.indirect_args);
    encoder.set_bytes(8, plan_params.as_bytes());
    let (plan_kernel, plan_threads) = if ws.num_experts <= MAX_MOE_EXPERTS_BASE {
        ("moe_plan_indirect_gemv", 256)
    } else {
        (MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;

    let exec_params = MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: d as u32,
        intermediate_size: inter as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        shared_slot: 0,
        flags: 0,
    };

    // 2. Indirect `w13` + fused `SITU` GEMV (`indirect_args` byte offset 0):
    match w13 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            let kname = if num_tokens == 1 {
                match bits {
                    4 => "moe_gemv_w13_situ_q4_r1",
                    5 => "moe_gemv_w13_situ_q5_r1",
                    6 => "moe_gemv_w13_situ_q6_r1",
                    8 => "moe_gemv_w13_situ_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else if num_tokens <= 8 {
                match bits {
                    4 => "moe_gemv_w13_situ_q4_r8",
                    5 => "moe_gemv_w13_situ_q5_r8",
                    6 => "moe_gemv_w13_situ_q6_r8",
                    8 => "moe_gemv_w13_situ_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else {
                match bits {
                    4 => "moe_gemv_w13_situ_q4",
                    5 => "moe_gemv_w13_situ_q5",
                    6 => "moe_gemv_w13_situ_q6",
                    8 => "moe_gemv_w13_situ_q8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            };
            encoder.bind(0, x);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_tokens);
            encoder.bind(7, &ws.inter_buf);
            encoder.set_bytes(8, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 0, 128)?;
        }
        MoeExpertWeights::Bf16 { weight } => {
            encoder.bind(0, x);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.inter_buf);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w13_situ_bf16",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeExpertWeights::F32 { weight } => {
            encoder.bind(0, x);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.inter_buf);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w13_situ_f32",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 single-matrix MoE requires encode_moe_mxfp4_single_indirect_gemv".into(),
            ));
        }
    }

    // 3. Indirect weighted `w2` GEMV (`indirect_args` byte offset 12):
    match w2 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            let kname = if num_tokens == 1 {
                match bits {
                    4 => "moe_gemv_w2_q4_r1",
                    5 => "moe_gemv_w2_q5_r1",
                    6 => "moe_gemv_w2_q6_r1",
                    8 => "moe_gemv_w2_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            } else if num_tokens <= 8 {
                match bits {
                    4 => "moe_gemv_w2_q4_r8",
                    5 => "moe_gemv_w2_q5_r8",
                    6 => "moe_gemv_w2_q6_r8",
                    8 => "moe_gemv_w2_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            } else {
                match bits {
                    4 => "moe_gemv_w2_q4",
                    5 => "moe_gemv_w2_q5",
                    6 => "moe_gemv_w2_q6",
                    8 => "moe_gemv_w2_q8",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_weights);
            encoder.bind(7, &ws.expert_y);
            encoder.set_bytes(8, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
        }
        MoeExpertWeights::Bf16 { weight } => {
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.expert_y);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w2_bf16",
                &ws.indirect_args,
                12,
                128,
            )?;
        }
        MoeExpertWeights::F32 { weight } => {
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.expert_y);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w2_f32",
                &ws.indirect_args,
                12,
                128,
            )?;
        }
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 MoE w2 requires encode_moe_mxfp4_single_indirect_gemv".into(),
            ));
        }
    }

    // 4. Zero-atomic deterministic top-k combine:
    let use_vec4 = d.is_multiple_of(4);
    let comb_params = MoeCombineParams {
        num_tokens: num_tokens as u32,
        hidden_size: d as u32,
        top_k: ws.top_k as u32,
        use_vec4: u32::from(use_vec4),
    };

    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &ws.assign_to_grouped);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    encoder.dispatch(
        "moe_combine_topk_f32",
        if use_vec4 { d / 4 } else { d },
        num_tokens,
        1,
    )
}

/// Encode Virtual-Layer-First 3-Bucket (`{64, 32, 16}`) Grouped MoE GEMM
/// from `ws.topk_ids` and `ws.topk_weights` into `out[num_tokens, hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens
        )));
    }
    let d = ws.hidden_size;
    let inter = ws.intermediate_size;
    let io_bytes = checked_f32_bytes(num_tokens, d, "MoE GEMM io")?;
    check_buf_bytes(x, io_bytes, "MoE GEMM x")?;
    check_buf_bytes(out, io_bytes, "MoE GEMM out")?;
    w13.validate(ws.num_experts, 2 * inter, d, "MoE w13")?;
    w2.validate(ws.num_experts, d, inter, "MoE w2")?;

    let (act_kind, gate_sc, up_sc) = activation.as_raw()?;
    let w13_gx = (2 * inter).div_ceil(64);
    let w2_gx = d.div_ceil(64);

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: ws.num_experts as u32,
        top_k: ws.top_k as u32,
        hidden_size: d as u32,
        intermediate_size: inter as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: 0,
    };

    // 1. Deterministic 3-pass sort (`hist -> scan/bucket -> place`):
    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_hist_experts", ws.num_experts, 1, 128)?;

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = if ws.num_experts <= MAX_MOE_EXPERTS_BASE {
        ("moe_scan_and_emit_buckets", 256)
    } else {
        (MOE_SCAN_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_place_tokens", ws.num_experts, 1, 32)?;

    let exec_params = MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: d as u32,
        intermediate_size: inter as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        shared_slot: 0,
        flags: 0,
    };

    let is_f32_dense =
        matches!(w13, MoeExpertWeights::F32 { .. }) || matches!(w2, MoeExpertWeights::F32 { .. });
    if is_f32_dense {
        let (MoeExpertWeights::F32 { weight: w13_b }, MoeExpertWeights::F32 { weight: w2_b }) =
            (w13, w2)
        else {
            return Err(GpuError::Encode(
                "F32 MoE expert mode requires both w13 and w2 in F32".into(),
            ));
        };
        let total_assign = num_tokens * ws.top_k;
        encoder.bind(0, x);
        encoder.bind(1, w13_b);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.inter_buf);
        encoder.set_bytes(5, plan_params.as_bytes());
        encoder.set_bytes(6, exec_params.as_bytes());
        encoder.dispatch("moe_grouped_f32_w13_situ", inter, total_assign, 1)?;

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, w2_b);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, plan_params.as_bytes());
        encoder.set_bytes(6, exec_params.as_bytes());
        encoder.dispatch("moe_grouped_f32_w2", d, total_assign, 1)?;
    } else {
        // Pre-convert `x[T, D]` to saturated `FP16` once across all 128 experts:
        let x_elems = num_tokens * d;
        encoder.bind(0, x);
        encoder.bind(1, &ws.x_half);
        encoder.set_u32(2, x_elems as u32);
        encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;

        let tile_bufs = [&ws.tiles_64, &ws.tiles_32, &ws.tiles_16];

        // 2. Bucketed `w13 + SITU` indirect dispatches (`offsets 0, 12, 24`):
        match w13 {
            MoeExpertWeights::Affine {
                bits,
                packed,
                scales,
                biases,
            } => {
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_w13_situ_q4_m64",
                        "moe_gemm_w13_situ_q4_m32",
                        "moe_gemm_w13_situ_q4_m16",
                    ],
                    5 => [
                        "moe_gemm_w13_situ_q5_m64",
                        "moe_gemm_w13_situ_q5_m32",
                        "moe_gemm_w13_situ_q5_m16",
                    ],
                    6 => [
                        "moe_gemm_w13_situ_q6_m64",
                        "moe_gemm_w13_situ_q6_m32",
                        "moe_gemm_w13_situ_q6_m16",
                    ],
                    8 => [
                        "moe_gemm_w13_situ_q8_m64",
                        "moe_gemm_w13_situ_q8_m32",
                        "moe_gemm_w13_situ_q8_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_tokens);
                    encoder.bind(6, &ws.inter_buf);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeExpertWeights::Bf16 { weight } => {
                let kernels = [
                    "moe_gemm_w13_situ_bf16_m64",
                    "moe_gemm_w13_situ_bf16_m32",
                    "moe_gemm_w13_situ_bf16_m16",
                ];
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, weight);
                    encoder.bind(2, tile_bufs[b_idx]);
                    encoder.bind(3, &ws.grouped_tokens);
                    encoder.bind(4, &ws.inter_buf);
                    encoder.set_bytes(5, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeExpertWeights::F32 { .. } => unreachable!(),
            MoeExpertWeights::Mxfp4 { .. } => {
                return Err(GpuError::Encode(
                    "MXFP4 single-matrix MoE GEMM requires encode_moe_mxfp4_single_bucketed_mma"
                        .into(),
                ));
            }
        }

        // 3. Bucketed weighted `w2` indirect dispatches (`offsets 36, 48, 60`):
        match w2 {
            MoeExpertWeights::Affine {
                bits,
                packed,
                scales,
                biases,
            } => {
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_w2_q4_m64",
                        "moe_gemm_w2_q4_m32",
                        "moe_gemm_w2_q4_m16",
                    ],
                    5 => [
                        "moe_gemm_w2_q5_m64",
                        "moe_gemm_w2_q5_m32",
                        "moe_gemm_w2_q5_m16",
                    ],
                    6 => [
                        "moe_gemm_w2_q6_m64",
                        "moe_gemm_w2_q6_m32",
                        "moe_gemm_w2_q6_m16",
                    ],
                    8 => [
                        "moe_gemm_w2_q8_m64",
                        "moe_gemm_w2_q8_m32",
                        "moe_gemm_w2_q8_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.inter_buf);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_weights);
                    encoder.bind(6, &ws.expert_y);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        36 + b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeExpertWeights::Bf16 { weight } => {
                let kernels = [
                    "moe_gemm_w2_bf16_m64",
                    "moe_gemm_w2_bf16_m32",
                    "moe_gemm_w2_bf16_m16",
                ];
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.inter_buf);
                    encoder.bind(1, weight);
                    encoder.bind(2, tile_bufs[b_idx]);
                    encoder.bind(3, &ws.grouped_weights);
                    encoder.bind(4, &ws.expert_y);
                    encoder.set_bytes(5, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        36 + b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeExpertWeights::F32 { .. } => unreachable!(),
            MoeExpertWeights::Mxfp4 { .. } => {
                return Err(GpuError::Encode(
                    "MXFP4 MoE w2 GEMM requires encode_moe_mxfp4_single_bucketed_mma".into(),
                ));
            }
        }
    }

    // 4. Zero-atomic deterministic top-k combine:
    let use_vec4 = d.is_multiple_of(4);
    let comb_params = MoeCombineParams {
        num_tokens: num_tokens as u32,
        hidden_size: d as u32,
        top_k: ws.top_k as u32,
        use_vec4: u32::from(use_vec4),
    };

    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &ws.assign_to_grouped);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    encoder.dispatch(
        "moe_combine_topk_f32",
        if use_vec4 { d / 4 } else { d },
        num_tokens,
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::relpos_prefill::encode_relpos_attention_mma_gqa_bq8_batched_bf16_kv;

    const TOLERANCE_ABS: f32 = 3.0e-3;
    const TOLERANCE_REL: f32 = 5.0e-3;

    fn f32_to_bf16_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn bf16_buf(dev: &Device, vals: &[f32]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        dev.buffer_from_bytes(&bytes).expect("bf16 buffer")
    }

    fn f32_buf(dev: &Device, vals: &[f32]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        dev.buffer_from_bytes(&bytes).expect("f32 buffer")
    }

    fn assert_close(actual: &[f32], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a as f64 - e).abs() as f32;
            let bound = TOLERANCE_ABS + TOLERANCE_REL * (e.abs() as f32);
            assert!(
                diff <= bound,
                "{label}[{i}]: got {a}, expected {e} (diff={diff} > bound={bound})"
            );
        }
    }

    fn test_device() -> Device {
        Device::open(&required_loop_ops_kernels()).expect("open Metal device")
    }

    #[test]
    fn bf16_matmul_f32_mma_matches_fp64_reference_and_rejects_zero_dims() {
        let dev = test_device();
        let in_f = 96usize;
        let out_f = 40usize;
        let w_f32: Vec<f32> = (0..(out_f * in_f))
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let w_buf = bf16_buf(&dev, &w_f32);

        // Negative control: zero output dimension must fail immediately.
        let dummy = dev.buffer(64).expect("dummy");
        let enc_bad = dev.encode().expect("encode");
        let bad = encode_bf16_matmul_f32_mma(&enc_bad, 4, 0, in_f, &dummy, &w_buf, &dummy);
        let _ = enc_bad.finish();
        assert!(bad.is_err(), "zero output dimension must be rejected");

        for &rows in &[1usize, 8, 19, 85] {
            let x_f32: Vec<f32> = (0..(rows * in_f))
                .map(|i| (((i * 31 + 11) % 89) as f32 - 44.0) * 0.025)
                .collect();
            let x_buf = f32_buf(&dev, &x_f32);
            let out_buf = dev.buffer(rows * out_f * 4).expect("out");

            let enc = dev.encode().expect("encode");
            encode_bf16_matmul_f32_mma(&enc, rows, out_f, in_f, &x_buf, &w_buf, &out_buf)
                .expect("dispatch bf16_matmul_f32_mma");
            enc.finish().expect("finish");

            let got = out_buf.read_f32().expect("read out");
            let mut want = vec![0.0f64; rows * out_f];
            for r in 0..rows {
                for c in 0..out_f {
                    let mut sum = 0.0f64;
                    for k in 0..in_f {
                        let xv = x_f32[r * in_f + k] as f64;
                        let wv = bf16_to_f32(f32_to_bf16_rne(w_f32[c * in_f + k])) as f64;
                        sum += xv * wv;
                    }
                    want[r * out_f + c] = sum;
                }
            }
            assert_close(&got, &want, &format!("bf16_matmul_f32_mma rows={rows}"));
        }
    }

    #[test]
    fn loop_controller_mix_bf16_schedules_match_fp64_reference() {
        let dev = test_device();
        let d = 160usize;
        let rank = 64usize;
        let wf_f32: Vec<f32> = (0..(d * rank))
            .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.02)
            .collect();
        let wg_f32: Vec<f32> = (0..(d * rank))
            .map(|i| (((i * 23 + 9) % 67) as f32 - 33.0) * 0.02)
            .collect();
        let wf = bf16_buf(&dev, &wf_f32);
        let wg = bf16_buf(&dev, &wg_f32);

        for &rows in &[1usize, 8, 35] {
            let cur: Vec<f32> = (0..(rows * d))
                .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.04)
                .collect();
            let msg: Vec<f32> = (0..(rows * d))
                .map(|i| (((i * 29 + 1) % 59) as f32 - 29.0) * 0.04)
                .collect();
            let gate: Vec<f32> = (0..(rows * rank))
                .map(|i| (((i * 11 + 5) % 43) as f32 - 21.0) * 0.05)
                .collect();
            let cur_b = f32_buf(&dev, &cur);
            let msg_b = f32_buf(&dev, &msg);
            let gate_b = f32_buf(&dev, &gate);
            let out_b = dev.buffer(rows * d * 4).expect("out");

            let enc = dev.encode().expect("encode");
            encode_loop_controller_mix(
                &enc, &cur_b, &msg_b, &gate_b, &wf, &wg, &out_b, rows, d, rank, true,
            )
            .expect("dispatch loop_controller_mix");
            enc.finish().expect("finish");

            let got = out_b.read_f32().expect("read");
            let mut want = vec![0.0f64; rows * d];
            for r in 0..rows {
                for c in 0..d {
                    let mut sf = 0.0f64;
                    let mut sg = 0.0f64;
                    for k in 0..rank {
                        let gv = gate[r * rank + k] as f64;
                        sf += gv * (bf16_to_f32(f32_to_bf16_rne(wf_f32[c * rank + k])) as f64);
                        sg += gv * (bf16_to_f32(f32_to_bf16_rne(wg_f32[c * rank + k])) as f64);
                    }
                    want[r * d + c] = (1.0 - sf.tanh()) * (cur[r * d + c] as f64)
                        + sg.tanh() * (msg[r * d + c] as f64);
                }
            }
            assert_close(&got, &want, &format!("loop_controller_mix rows={rows}"));
        }
    }

    #[test]
    fn attn_res_split_and_batched_shortconv_match_single_lane_oracles() {
        let dev = test_device();
        let d = 512usize;
        let rows = 8usize;
        let num_blocks = 5usize;
        let num_q = 3usize;
        let eps = 1.0e-6f32;

        let blocks_v: Vec<f32> = (0..(num_blocks * rows * d))
            .map(|i| (((i * 7 + 3) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let cur_v: Vec<f32> = (0..(rows * d))
            .map(|i| (((i * 17 + 1) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let q_v: Vec<f32> = (0..(num_q * d))
            .map(|i| (((i * 13 + 9) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let blocks_b = f32_buf(&dev, &blocks_v);
        let cur_b = f32_buf(&dev, &cur_v);
        let q_b = f32_buf(&dev, &q_v);
        let scratch = dev
            .buffer(16 * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW * 4)
            .expect("scratch");
        let out_ref = dev.buffer(rows * num_q * d * 4).expect("out_ref");
        let out_new = dev.buffer(rows * num_q * d * 4).expect("out_new");

        let enc = dev.encode().expect("encode");
        encode_attn_res_mix_q_major(
            &enc,
            Some(&blocks_b),
            num_blocks,
            &cur_b,
            &q_b,
            &out_ref,
            rows,
            d,
            num_q,
            true,
            eps,
        )
        .expect("ref");
        encode_attn_res_mix_with_scratch(
            &enc,
            Some(&blocks_b),
            num_blocks,
            &cur_b,
            &q_b,
            &scratch,
            &out_new,
            rows,
            d,
            num_q,
            true,
            eps,
            true,
        )
        .expect("split");
        enc.finish().expect("finish");

        let want: Vec<f64> = out_ref
            .read_f32()
            .expect("read ref")
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let got = out_new.read_f32().expect("read new");
        assert_close(&got, &want, "attn_res 2-pass vs 1-pass");

        // Multi-lane ShortConv + residual parity against per-lane ShortConv + add_f32.
        let c = 128usize;
        let k_sc = 4usize;
        let ring_slots = 12usize;
        let l0_rows = 3usize;
        let l1_rows = 5usize;
        let total_rows = l0_rows + l1_rows;
        let x_v: Vec<f32> = (0..(total_rows * c))
            .map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let res_v: Vec<f32> = (0..(total_rows * c))
            .map(|i| (((i * 11 + 2) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let sw_v: Vec<f32> = (0..(c * k_sc))
            .map(|i| (((i * 9 + 1) % 19) as f32 - 9.0) * 0.04)
            .collect();
        let r0_init: Vec<f32> = (0..(ring_slots * c))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect();
        let r1_init: Vec<f32> = (0..(ring_slots * c))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.03)
            .collect();

        let x_b = f32_buf(&dev, &x_v);
        let res_b = f32_buf(&dev, &res_v);
        let sw_b = f32_buf(&dev, &sw_v);
        let r0_a = f32_buf(&dev, &r0_init);
        let r1_a = f32_buf(&dev, &r1_init);
        let r0_b = f32_buf(&dev, &r0_init);
        let r1_b = f32_buf(&dev, &r1_init);
        let out_a = dev.buffer(total_rows * c * 4).expect("out_a");
        let out_b = dev.buffer(total_rows * c * 4).expect("out_b");

        let enc = dev.encode().expect("encode");
        encode_shortconv_batched(
            &enc,
            total_rows,
            c,
            k_sc,
            false,
            &x_b,
            &sw_b,
            None,
            Some(&res_b),
            &out_a,
            &[
                ShortConvLaneSlice {
                    row_offset: 0,
                    rows: l0_rows,
                    ring_slots,
                    step_offset: 7,
                    ring: &r0_a,
                },
                ShortConvLaneSlice {
                    row_offset: l0_rows,
                    rows: l1_rows,
                    ring_slots,
                    step_offset: 2,
                    ring: &r1_a,
                },
            ],
        )
        .expect("batched shortconv");

        for (off, rlen, step, ring) in [
            (0usize, l0_rows, 7usize, &r0_b),
            (l0_rows, l1_rows, 2usize, &r1_b),
        ] {
            let xl = x_b.f32_rows(off, rlen, c).expect("xl");
            let rl = res_b.f32_rows(off, rlen, c).expect("rl");
            let ol = out_b.f32_rows(off, rlen, c).expect("ol");
            encode_shortconv_residual(
                &enc,
                ShortConvLaunch {
                    tokens: rlen,
                    channels: c,
                    kernel_size: k_sc,
                    ring_slots,
                    step_offset: step,
                    plain_scale: false,
                },
                &xl,
                ring,
                &sw_b,
                None,
                &rl,
                &ol,
            )
            .expect("ref shortconv");
        }
        enc.finish().expect("finish");

        let exp_out: Vec<f64> = out_b
            .read_f32()
            .expect("ref")
            .into_iter()
            .map(|v| v as f64)
            .collect();
        assert_close(
            &out_a.read_f32().expect("got"),
            &exp_out,
            "shortconv_batched out",
        );
        let exp_r0: Vec<f64> = r0_b
            .read_f32()
            .expect("r0")
            .into_iter()
            .map(|v| v as f64)
            .collect();
        assert_close(
            &r0_a.read_f32().expect("r0a"),
            &exp_r0,
            "shortconv_batched ring0",
        );
        let exp_r1: Vec<f64> = r1_b
            .read_f32()
            .expect("r1")
            .into_iter()
            .map(|v| v as f64)
            .collect();
        assert_close(
            &r1_a.read_f32().expect("r1a"),
            &exp_r1,
            "shortconv_batched ring1",
        );
    }

    #[test]
    fn batched_relpos_split_and_mma_bq8_match_single_lane_oracle_and_reject_empty_lanes() {
        let dev = test_device();
        let num_q_heads = 6usize;
        let num_kv_heads = 2usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_ext = 64usize;
        let q_dim = num_q_heads * hd;
        let kv_dim = num_kv_heads * hd;
        let r_dim = num_q_heads * d_rel;

        let l0_rows = 8usize;
        let l1_rows = 8usize;
        let total = l0_rows + l1_rows;
        let l0_hist_len = 40usize;
        let l1_hist_len = 72usize;

        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * (seed * 2 + 3) + seed) % 53) as f32 - 26.0) * 0.02)
                .collect()
        };
        let q_b = f32_buf(&dev, &mk(total * q_dim, 1));
        let kb_b = f32_buf(&dev, &mk(total * kv_dim, 2));
        let vb_b = f32_buf(&dev, &mk(total * kv_dim, 3));
        let rq_b = f32_buf(&dev, &mk(total * r_dim, 4));
        let rp_b = f32_buf(&dev, &mk(d_rel * rel_ext, 5));
        let qsc_b = f32_buf(&dev, &vec![1.0f32; q_dim]);
        let rsc_b = f32_buf(&dev, &vec![1.0f32; r_dim]);
        let sk_b = f32_buf(&dev, &mk(total * num_q_heads, 6));
        let gt_b = f32_buf(&dev, &mk(total * q_dim, 7));
        let kh0 = bf16_buf(&dev, &mk(l0_hist_len * kv_dim, 8));
        let vh0 = bf16_buf(&dev, &mk(l0_hist_len * kv_dim, 9));
        let kh1 = bf16_buf(&dev, &mk(l1_hist_len * kv_dim, 10));
        let vh1 = bf16_buf(&dev, &mk(l1_hist_len * kv_dim, 11));

        let out_ref = dev.buffer(total * q_dim * 4).expect("out_ref");
        let out_split = dev.buffer(total * q_dim * 4).expect("out_split");
        let out_mma = dev.buffer(total * q_dim * 4).expect("out_mma");
        let pv = dev.buffer(128 * q_dim * 4).expect("pv");
        let pml = dev.buffer(128 * num_q_heads * 2 * 4).expect("pml");
        let sp_scratch = RelPosAttnSplitScratch {
            partial_v: &pv,
            partial_ml: &pml,
            max_slots_per_head: 128,
        };

        // Negative control: empty lane slice must be rejected.
        let base_cfg = RelPosAttentionLaunch {
            num_queries: total,
            num_q_heads,
            num_kv_heads,
            head_dim: hd,
            start_pos: 0,
            window_size: None,
            q: &q_b,
            k_hist: &kh0,
            v_hist: &vh0,
            k_batch: &kb_b,
            v_batch: &vb_b,
            qk_clip: Some((8.0, Some(&qsc_b), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &rq_b,
                rel_proj: &rp_b,
                rel_dim: d_rel,
                rel_extent: rel_ext,
                clip_threshold: Some(6.0),
                clip_scale: Some(&rsc_b),
            }),
            sinks: Some(&sk_b),
            attn_gate: Some(&gt_b),
            log_scale: Some((32, 0.25)),
            out: &out_split,
        };
        let enc_bad = dev.encode().expect("encode");
        assert!(
            encode_relpos_attention_bf16_kv_split_batched(&enc_bad, base_cfg, &[], sp_scratch)
                .is_err()
        );
        assert!(
            encode_relpos_attention_mma_gqa_bq8_batched_bf16_kv(&enc_bad, base_cfg, &[]).is_err()
        );
        let _ = enc_bad.finish();

        let lanes = [
            RelPosAttnLaneSlice {
                row_offset: 0,
                rows: l0_rows,
                start_pos: l0_hist_len,
                window_size: None,
                k_hist: &kh0,
                v_hist: &vh0,
            },
            RelPosAttnLaneSlice {
                row_offset: l0_rows,
                rows: l1_rows,
                start_pos: l1_hist_len,
                window_size: None,
                k_hist: &kh1,
                v_hist: &vh1,
            },
        ];

        let enc = dev.encode().expect("encode");
        for l in &lanes {
            let ql = q_b.f32_rows(l.row_offset, l.rows, q_dim).expect("ql");
            let kbl = kb_b.f32_rows(l.row_offset, l.rows, kv_dim).expect("kbl");
            let vbl = vb_b.f32_rows(l.row_offset, l.rows, kv_dim).expect("vbl");
            let rql = rq_b.f32_rows(l.row_offset, l.rows, r_dim).expect("rql");
            let skl = sk_b
                .f32_rows(l.row_offset, l.rows, num_q_heads)
                .expect("skl");
            let gtl = gt_b.f32_rows(l.row_offset, l.rows, q_dim).expect("gtl");
            let ol = out_ref.f32_rows(l.row_offset, l.rows, q_dim).expect("ol");
            encode_relpos_attention_bf16_kv(
                &enc,
                RelPosAttentionLaunch {
                    num_queries: l.rows,
                    num_q_heads,
                    num_kv_heads,
                    head_dim: hd,
                    start_pos: l.start_pos,
                    window_size: l.window_size,
                    q: &ql,
                    k_hist: l.k_hist,
                    v_hist: l.v_hist,
                    k_batch: &kbl,
                    v_batch: &vbl,
                    qk_clip: Some((8.0, Some(&qsc_b), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: &rql,
                        rel_proj: &rp_b,
                        rel_dim: d_rel,
                        rel_extent: rel_ext,
                        clip_threshold: Some(6.0),
                        clip_scale: Some(&rsc_b),
                    }),
                    sinks: Some(&skl),
                    attn_gate: Some(&gtl),
                    log_scale: Some((32, 0.25)),
                    out: &ol,
                },
            )
            .expect("single-lane ref");
        }
        encode_relpos_attention_bf16_kv_split_batched(&enc, base_cfg, &lanes, sp_scratch)
            .expect("batched split");
        let mut mma_cfg = base_cfg;
        mma_cfg.out = &out_mma;
        encode_relpos_attention_mma_gqa_bq8_batched_bf16_kv(&enc, mma_cfg, &lanes)
            .expect("batched mma bq8");
        enc.finish().expect("finish");

        let want: Vec<f64> = out_ref
            .read_f32()
            .expect("ref")
            .into_iter()
            .map(|v| v as f64)
            .collect();
        assert_close(
            &out_split.read_f32().expect("split"),
            &want,
            "batched split-KV vs single-lane FP32 oracle",
        );
        assert_close(
            &out_mma.read_f32().expect("mma"),
            &want,
            "batched GQA BQ=8 MMA vs single-lane FP32 oracle",
        );
    }

    #[test]
    fn gpu_slice_cols_f32_copies_leading_columns_only() {
        let Ok(dev) = Device::open(&[SPLIT_ROWS_5WAY_F32_KERNEL]) else {
            return;
        };
        // Non-multiple-of-1024 `cols` (128 floats => 32 float4 < 256 TG threads) exercises
        // the `num_outputs == 1 && c4 >= end0_4` guard as well as full-width 4096/8704 rows.
        for &(rows, src_stride, cols) in &[(5usize, 288usize, 128usize), (4, 8704, 4096)] {
            let src_host: Vec<f32> = (0..(rows * src_stride))
                .map(|i| ((i % 997) as f32) * 0.125 - 64.0)
                .collect();
            let src = f32_buf(&dev, &src_host);
            let dst = f32_buf(&dev, &vec![-999.0f32; rows * cols]);

            let enc = dev.encode().expect("encode");
            encode_slice_cols_f32(&enc, &src, &dst, rows, src_stride, cols).expect("slice_cols");
            enc.finish().expect("finish");

            let got = dst.read_f32().expect("read dst");
            let mut want = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                want.extend_from_slice(&src_host[r * src_stride..r * src_stride + cols]);
            }
            assert_eq!(
                got, want,
                "slice_cols mismatch for ({rows}, {src_stride}, {cols})"
            );
        }

        // Negative controls: bad alignment or stride < cols must fail before dispatch.
        let src = f32_buf(&dev, &vec![0.0f32; 64]);
        let dst = f32_buf(&dev, &vec![0.0f32; 64]);
        let enc = dev.encode().expect("encode");
        assert!(encode_slice_cols_f32(&enc, &src, &dst, 1, 16, 20).is_err());
        assert!(encode_slice_cols_f32(&enc, &src, &dst, 1, 16, 6).is_err());
        enc.finish().expect("finish");
    }
}
