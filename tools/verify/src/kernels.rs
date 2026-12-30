//! Shipped Metal kernel verification suite (`genie-verify kernels`).
//!
//! Opens the real Metal device with the shipped embedded `.metallib` and
//! verifies each core hot-path kernel family against an independent CPU
//! reference across standard and unaligned/tail shapes.

use std::time::Instant;

use metal::dflash::{
    self, bf16_dot, encode_bf16_matmul, encode_bf16_matmul_mma_m16_strided,
    encode_draft_context_kv_ring_bf16, encode_draft_context_kv_ring_bf16_pair,
    encode_fp8_block_matmul, fp8_block_dot, Bf16Shape, DraftAttentionShape, Fp8Shape,
};
use metal::identity::sha256_hex;
use metal::kv_pool::{
    encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPagePool, KvPoolLayout,
    PAGED_KV_KERNELS,
};
use metal::metallib::{KERNEL_METALLIB, TENSOR_METALLIB};
use metal::nn::{
    encode_attention_prefill_mma_paged, encode_bf16_to_i8_g64, encode_conv1d_silu_deferred,
    encode_embed_gather_q5, encode_f32_to_f16, encode_gdn_copy_f32, encode_gdn_step_deferred,
    encode_gdn_wy_prefill_chunk, encode_mma_f32_to_f16, encode_mul_sigmoid_to_i8_g64,
    encode_q4_decode_pair, encode_q4_decode_r2, encode_q4_matmul_mma_half,
    encode_q4_matmul_mma_half_wide, encode_q4_matmul_mma_half_wide_f16_bf16_out,
    encode_q4_matmul_skinny, encode_q4_matmul_tensor_f16, encode_q4_matmul_tensor_f16_bf16_out,
    encode_q4_matmul_tensor_w4a8, encode_q4_matmul_tensor_w4a8_i8,
    encode_q4_matmul_tensor_w4a8_i8_bf16_out, encode_q5_matmul_mma, encode_q5_matmul_row,
    encode_q5_matmul_skinny, encode_q5_matmul_tensor_w5a8_typed,
    encode_q5_planar_matmul_tensor_w5a8_typed, encode_q8_dequant_f16_tiled,
    encode_q8_matmul_mma_half_wide_f16, encode_q8_matmul_mma_half_wide_f16_bf16_out,
    encode_q8_matmul_mma_half_wide_tiled_f16, encode_q8_matmul_mma_half_wide_tiled_f16_bf16_out,
    encode_rmsnorm, encode_swiglu_bf16_to_f16, encode_swiglu_bf16_to_i8_g64,
    encode_swiglu_f32_to_f16, encode_swiglu_f32_to_i8_g64, gdn_wy_workspace_bytes,
    planar_q5_layout, q4_tensor_padded_rows, repack_q5_to_planar, w4a8_codes_bytes,
    w4a8_scales_bytes, AttentionShape, Bf16TileShape, Buffer, Device, F32Act, GdnDeferredShape,
    GdnStepShape, GdnWyChunk, GpuError, HalfMmaMatmulShape, HardwareTier, TensorMatmulShape,
    BF16_MMA_KERNEL, BF16_TO_I8_G64_KERNEL, CONV1D_SILU_DEFERRED_KERNEL, DOWN_ADD_KERNEL,
    EMBED_GATHER_Q5_KERNEL, F16_MATMUL_MMA_TILED_BF16_KERNEL, F16_MATMUL_MMA_TILED_KERNEL,
    F32_TO_I8_G64_KERNEL, GATE_UP_ACT_KERNEL, GDN_COPY_F32_KERNEL, GDN_STEP_DEFERRED_KERNEL,
    GDN_STEP_KERNEL, MMA_F32_TO_F16_KERNEL, MUL_SIGMOID_TO_I8_G64_KERNEL,
    PAGED_PREFILL_MMA_KERNELS, Q4_DECODE_PAIR_17408_KERNEL, Q4_DECODE_PAIR_5120_KERNEL,
    Q4_DECODE_PAIR_6144_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP, Q4_DECODE_ROW_PAIR_5120_KERNEL,
    Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP, Q4_ROW_GROUP_KERNEL, Q4_ROW_KERNEL, Q4_TENSOR_BF16_KERNEL,
    Q4_TENSOR_BF16_M32_KERNEL, Q4_TENSOR_BF16_M64_KERNEL, Q4_TENSOR_KERNEL, Q4_TENSOR_M32_KERNEL,
    Q4_TENSOR_M64_KERNEL, Q4_TENSOR_ROWS_PER_GROUP, Q4_TENSOR_W4A8_BF16_KERNEL,
    Q4_TENSOR_W4A8_BF16_M32_KERNEL, Q4_TENSOR_W4A8_BF16_M64_KERNEL, Q4_TENSOR_W4A8_KERNEL,
    Q4_TENSOR_W4A8_M32_KERNEL, Q4_TENSOR_W4A8_M64_KERNEL, Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL, Q5_MATMUL_TENSOR_W5A8_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_M64_KERNEL, Q5_MMA_KERNEL, Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL,
    Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL, Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL,
    Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL, Q5_REPACK_PLANAR_G64_KERNEL, Q5_ROW_KERNEL,
    Q5_SKINNY_KERNEL, Q8_DEQUANT_F16_TILED_KERNEL, Q8_HALF_MMA_WIDE_BF16_KERNEL,
    Q8_HALF_MMA_WIDE_KERNEL, SWIGLU_BF16_TO_F16_KERNEL, SWIGLU_BF16_TO_I8_G64_KERNEL,
    SWIGLU_F32_TO_F16_KERNEL, SWIGLU_F32_TO_I8_G64_KERNEL,
};
use serde::{Deserialize, Serialize};

mod bd_gdn_coreset_suites;
mod conformer_suites;
mod cross_attn_suites;
mod gated_hc_suites;
mod ggml_suites;
mod hc_bf16_suites;
mod hq_kv_suites;
mod metal4_tree_suites;
mod mla_moe_suites;
mod mtp_draft_suites;
mod mxfp4_gdp_dsa_suites;
mod planar_w8a8_suites;
mod q3_moe_suites;
mod sandwich_swa_suites;

/// Every kernel verification suite supported by `genie-verify kernels`.
pub const KERNEL_SUITES: &[&str] = &[
    "q4_decode_pair",
    "apple8_mlp",
    "q4_decode_r2_r3",
    "q4_matmul_skinny",
    "q4_matmul_mma_half",
    "bf16_activations",
    "attention_prefill_mma_paged",
    "gdn_deferred",
    "gdn_wy_chunk",
    "dflash",
    "rmsnorm",
    "q5_affine",
    "q6_q8_affine",
    "linear_matrix",
    "moe_matrix",
    "mla_absorbed",
    "dsa_indexer",
    "ihc_engram",
    "gated_hc_block_sparse",
    "q6_q8_small_m_and_gdn_f32",
    "ngram_row_cache",
    "moe_e512_clamped",
    "mxu_w4a8_w4a16",
    "int8_split_tree_attn_gdn",
    "q6_r8_and_attn_res",
    "relpos_split_t16",
    "draft_select_tree",
    "affine_g64_small_m_matrix",
    "planar_q6_q8_w8a8",
    "hc_bf16_pipeline",
    "bf16_splitk",
    "gdn_decode_fused_sg8_sg16",
    "dflash_draft_ahead",
    "cross_attn",
    "bd_gdn_coreset_verify",
    "conformer_asr",
    "sandwich_norm_swa_attn",
    // Covers all 16 GgmlWeightFormat dense/dequant/embed variants (Metal 3.1 + Metal 4).
    "ggml_dense_linear",
    // Covers all 12 GgmlMoeFormat variants (including Q1_0, 2-matrix ClampedSquaredRelu),
    // K=640 mixed-precision & RawSplit waves.
    "ggml_moe_iq_and_router",
    "hybrid_kv_twolevel_dsa_mhc_engram",
    "mxfp4_linear_moe",
    "gdp_wide_residual_dsa_mqa",
    "mtp_draft_remap_q2_q6_skinny",
    "q3_g64_moe",
    "hq_kv",
];

/// Full JSON report emitted by `genie-verify kernels`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelsReport {
    pub passed: bool,
    pub gpu: String,
    pub metallib_digest: String,
    pub tensor_metallib_digest: String,
    pub suites_run: usize,
    pub suites_failed: usize,
    pub suites_skipped: usize,
    pub results: Vec<SuiteResult>,
}

/// Per-suite verification outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteResult {
    pub name: String,
    pub status: String,
    pub cases: usize,
    pub max_abs: f32,
    pub max_rel: f32,
    pub tolerance_abs: f32,
    pub tolerance_rel: f32,
    pub elapsed_ms: f64,
    pub failure: Option<String>,
}

/// Parse `--kernel` into an ordered list of suite names, or return an error
/// naming the unknown suite and all known suites.
pub fn resolve_suites(spec: &str) -> Result<Vec<&'static str>, String> {
    if spec == "all" {
        return Ok(KERNEL_SUITES.to_vec());
    }
    let mut selected = Vec::new();
    for raw in spec.split(',') {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let found = KERNEL_SUITES
            .iter()
            .copied()
            .find(|&known| known == name)
            .ok_or_else(|| {
                format!(
                    "unknown kernel suite '{name}'; known suites: {}",
                    KERNEL_SUITES.join(", ")
                )
            })?;
        if !selected.contains(&found) {
            selected.push(found);
        }
    }
    if selected.is_empty() {
        return Err(format!(
            "no kernel suites selected; known suites: {}",
            KERNEL_SUITES.join(", ")
        ));
    }
    Ok(selected)
}

/// Run the selected kernel verification suites on the real Metal device.
pub fn run_suites(suites: &[&str], negative_control: bool) -> Result<KernelsReport, String> {
    let probe = Device::open(&[]).map_err(|err| format!("Metal GPU device unavailable: {err}"))?;
    let gpu = probe.name();
    drop(probe);

    let metallib_digest = sha256_hex(KERNEL_METALLIB);
    let tensor_metallib_digest = sha256_hex(TENSOR_METALLIB);
    let mut results = Vec::with_capacity(suites.len());
    let mut inject_pending = negative_control;

    for &suite in suites {
        let result = run_one_suite(suite, inject_pending);
        if result.status != "skipped" {
            inject_pending = false;
        }
        results.push(result);
    }

    let suites_skipped = results.iter().filter(|r| r.status == "skipped").count();
    let suites_failed = results.iter().filter(|r| r.status == "failed").count();
    let suites_run = results.len() - suites_skipped;

    Ok(KernelsReport {
        passed: suites_failed == 0,
        gpu,
        metallib_digest,
        tensor_metallib_digest,
        suites_run,
        suites_failed,
        suites_skipped,
        results,
    })
}

fn run_one_suite(name: &str, inject_perturbation: bool) -> SuiteResult {
    let start = Instant::now();
    let outcome = match name {
        "q4_decode_pair" => verify_q4_decode_pair(inject_perturbation),
        "apple8_mlp" => verify_apple8_mlp(inject_perturbation),
        "q4_decode_r2_r3" => verify_q4_decode_r2_r3(inject_perturbation),
        "q4_matmul_skinny" => verify_q4_matmul_skinny(inject_perturbation),
        "q4_matmul_mma_half" => verify_q4_matmul_mma_half(inject_perturbation),
        "bf16_activations" => verify_bf16_activations(inject_perturbation),
        "attention_prefill_mma_paged" => verify_attention_prefill_mma_paged(inject_perturbation),
        "gdn_deferred" => verify_gdn_deferred(inject_perturbation),
        "gdn_wy_chunk" => verify_gdn_wy_chunk(inject_perturbation),
        "dflash" => verify_dflash(inject_perturbation),
        "rmsnorm" => verify_rmsnorm(inject_perturbation),
        "q5_affine" => verify_q5_affine(inject_perturbation),
        "q6_q8_affine" => verify_q6_q8_affine_suite(inject_perturbation),
        "linear_matrix" => verify_linear_matrix(inject_perturbation),
        "moe_matrix" => verify_moe_matrix(inject_perturbation),
        "mla_absorbed" => mla_moe_suites::verify_mla_absorbed(inject_perturbation),
        "dsa_indexer" => mla_moe_suites::verify_dsa_indexer(inject_perturbation),
        "ihc_engram" => mla_moe_suites::verify_ihc_engram(inject_perturbation),
        "gated_hc_block_sparse" => {
            gated_hc_suites::verify_gated_hc_block_sparse(inject_perturbation)
        }
        "q6_q8_small_m_and_gdn_f32" => {
            gated_hc_suites::verify_q6_q8_small_m_and_gdn_f32(inject_perturbation)
        }
        "ngram_row_cache" => gated_hc_suites::verify_ngram_row_cache(inject_perturbation),
        "moe_e512_clamped" => mla_moe_suites::verify_moe_e512_clamped(inject_perturbation),
        "mxu_w4a8_w4a16" => metal4_tree_suites::verify_mxu_w4a8_w4a16(inject_perturbation),
        "int8_split_tree_attn_gdn" => {
            metal4_tree_suites::verify_int8_split_tree_attn_gdn(inject_perturbation)
        }
        "q6_r8_and_attn_res" => metal4_tree_suites::verify_q6_r8_and_attn_res(inject_perturbation),
        "relpos_split_t16" => metal4_tree_suites::verify_relpos_split_t16(inject_perturbation),
        "draft_select_tree" => metal4_tree_suites::verify_draft_select_tree(inject_perturbation),
        "affine_g64_small_m_matrix" => (|| -> Result<SuiteOutcome, String> {
            let base = gated_hc_suites::verify_affine_g64_small_m_matrix(inject_perturbation)?;
            let bf16 = verify_bf16_f16a_small_m_tensor(inject_perturbation)?;
            Ok(match (base, bf16) {
                (
                    SuiteOutcome::Passed {
                        cases: c1,
                        max_abs: a1,
                        max_rel: r1,
                        tol_abs: ta1,
                        tol_rel: tr1,
                    },
                    SuiteOutcome::Passed {
                        cases: c2,
                        max_abs: a2,
                        max_rel: r2,
                        tol_abs: ta2,
                        tol_rel: tr2,
                    },
                ) => SuiteOutcome::Passed {
                    cases: c1 + c2,
                    max_abs: a1.max(a2),
                    max_rel: r1.max(r2),
                    tol_abs: ta1.max(ta2),
                    tol_rel: tr1.max(tr2),
                },
                (other, SuiteOutcome::Skipped { .. }) => other,
                (SuiteOutcome::Skipped { .. }, other) => other,
            })
        })(),
        "planar_q6_q8_w8a8" => planar_w8a8_suites::verify_planar_q6_q8_w8a8(inject_perturbation),
        "hc_bf16_pipeline" => hc_bf16_suites::verify_hc_bf16_pipeline(inject_perturbation),
        "bf16_splitk" => verify_bf16_splitk(inject_perturbation),
        "gdn_decode_fused_sg8_sg16" => {
            gated_hc_suites::verify_gdn_decode_fused_sg8_sg16(inject_perturbation)
        }
        "dflash_draft_ahead" => {
            metal4_tree_suites::verify_dflash_draft_ahead_tree_and_linear(inject_perturbation)
        }
        "cross_attn" => cross_attn_suites::verify_cross_attn(inject_perturbation),
        "bd_gdn_coreset_verify" => {
            bd_gdn_coreset_suites::verify_bd_gdn_coreset_and_verify(inject_perturbation)
        }
        "conformer_asr" => conformer_suites::verify_conformer_asr(inject_perturbation),
        "sandwich_norm_swa_attn" => {
            sandwich_swa_suites::verify_sandwich_norm_swa_attn(inject_perturbation)
        }
        "ggml_dense_linear" => ggml_suites::verify_ggml_dense_linear(inject_perturbation),
        "ggml_moe_iq_and_router" => ggml_suites::verify_ggml_moe_iq_and_router(inject_perturbation),
        "hybrid_kv_twolevel_dsa_mhc_engram" => {
            ggml_suites::verify_hybrid_kv_twolevel_dsa_mhc_engram(inject_perturbation)
        }
        "mxfp4_linear_moe" => mxfp4_gdp_dsa_suites::verify_mxfp4_linear_moe(inject_perturbation),
        "gdp_wide_residual_dsa_mqa" => {
            mxfp4_gdp_dsa_suites::verify_gdp_wide_residual_dsa_mqa(inject_perturbation)
        }
        "mtp_draft_remap_q2_q6_skinny" => {
            mtp_draft_suites::verify_mtp_draft_remap_q2_q6_skinny(inject_perturbation)
        }
        "q3_g64_moe" => q3_moe_suites::verify_q3_g64_moe(inject_perturbation),
        "hq_kv" => hq_kv_suites::verify_hq_kv(inject_perturbation),
        other => Err(format!("unknown suite '{other}'")),
    };
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    match outcome {
        Ok(SuiteOutcome::Passed {
            cases,
            max_abs,
            max_rel,
            tol_abs,
            tol_rel,
        }) => SuiteResult {
            name: name.to_owned(),
            status: "passed".to_owned(),
            cases,
            max_abs,
            max_rel,
            tolerance_abs: tol_abs,
            tolerance_rel: tol_rel,
            elapsed_ms,
            failure: None,
        },
        Ok(SuiteOutcome::Skipped { tol_abs, tol_rel }) => SuiteResult {
            name: name.to_owned(),
            status: "skipped".to_owned(),
            cases: 0,
            max_abs: 0.0,
            max_rel: 0.0,
            tolerance_abs: tol_abs,
            tolerance_rel: tol_rel,
            elapsed_ms,
            failure: None,
        },
        Err(reason) => SuiteResult {
            name: name.to_owned(),
            status: "failed".to_owned(),
            cases: 0,
            max_abs: 0.0,
            max_rel: 0.0,
            tolerance_abs: 0.0,
            tolerance_rel: 0.0,
            elapsed_ms,
            failure: Some(reason),
        },
    }
}

enum SuiteOutcome {
    Passed {
        cases: usize,
        max_abs: f32,
        max_rel: f32,
        tol_abs: f32,
        tol_rel: f32,
    },
    Skipped {
        tol_abs: f32,
        tol_rel: f32,
    },
}

// ---------------------------------------------------------------------------
// Shared deterministic generators, Q4 weights, and error metrics
// ---------------------------------------------------------------------------

fn prng_f32(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn bf16_round(value: f32) -> f32 {
    f32::from_bits(value.to_bits() & 0xFFFF_0000)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct CpuQ4Weight {
    out_features: usize,
    in_features: usize,
    pattern_rows: usize,
    pattern_words: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
}

impl CpuQ4Weight {
    fn generate(out_features: usize, in_features: usize, seed: u64) -> Self {
        let groups_per_row = in_features / 64;
        let words_per_row = in_features / 8;
        let pattern_rows = out_features.min(64);
        let mut pattern_words = Vec::with_capacity(pattern_rows * words_per_row);
        let mut state = seed | 1;
        for _ in 0..pattern_rows * words_per_row {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            pattern_words.push((state >> 32) as u32);
        }

        let mut scales = Vec::with_capacity(out_features * groups_per_row);
        let mut biases = Vec::with_capacity(out_features * groups_per_row);
        for row in 0..out_features {
            let r_mod = (row % 251) as f32;
            let r_hi = ((row / 251) % 1021) as f32;
            for group in 0..groups_per_row {
                let g = (group % 97) as f32;
                scales.push(bf16_bits(
                    0.008 + r_mod * 0.0001 + r_hi * 0.00001 + g * 0.0002,
                ));
                biases.push(bf16_bits(
                    (r_mod - 125.0) * 0.0002 - r_hi * 0.00001 + g * 0.0001,
                ));
            }
        }

        Self {
            out_features,
            in_features,
            pattern_rows,
            pattern_words,
            scales,
            biases,
        }
    }

    fn upload(&self, device: &Device) -> Result<(Buffer, Buffer, Buffer), GpuError> {
        let words_per_row = self.in_features / 8;
        let pattern_bytes = u32_bytes(&self.pattern_words);
        let row_bytes = words_per_row * 4;
        let mut packed_bytes = Vec::with_capacity(self.out_features * row_bytes);
        for row in 0..self.out_features {
            let src_row = row % self.pattern_rows;
            packed_bytes
                .extend_from_slice(&pattern_bytes[src_row * row_bytes..(src_row + 1) * row_bytes]);
        }
        Ok((
            device.buffer_from_bytes(&packed_bytes)?,
            device.buffer_from_bytes(&u16_bytes(&self.scales))?,
            device.buffer_from_bytes(&u16_bytes(&self.biases))?,
        ))
    }

    fn cpu_matmul_f64(&self, x: &[f32], rows: usize) -> Vec<f64> {
        let groups_per_row = self.in_features / 64;
        let words_per_row = self.in_features / 8;
        let mut out = vec![0.0f64; rows * self.out_features];
        for row in 0..rows {
            let x_row = &x[row * self.in_features..(row + 1) * self.in_features];
            for col in 0..self.out_features {
                let pat_row = col % self.pattern_rows;
                let mut acc = 0.0f64;
                for g in 0..groups_per_row {
                    let scale =
                        f32::from_bits(u32::from(self.scales[col * groups_per_row + g]) << 16)
                            as f64;
                    let bias =
                        f32::from_bits(u32::from(self.biases[col * groups_per_row + g]) << 16)
                            as f64;
                    for w in 0..8usize {
                        let word = self.pattern_words[pat_row * words_per_row + g * 8 + w];
                        for s in 0..8usize {
                            let nib = ((word >> (4 * s)) & 0xF) as f64;
                            let xv = x_row[g * 64 + w * 8 + s] as f64;
                            acc += xv * (nib * scale + bias);
                        }
                    }
                }
                out[row * self.out_features + col] = acc;
            }
        }
        out
    }
}

fn check_parity(
    label: &str,
    reference: &[f32],
    candidate: &mut [f32],
    tol_abs: f32,
    tol_rel: f32,
    inject_perturbation: bool,
) -> Result<(f32, f32), String> {
    if reference.len() != candidate.len() {
        return Err(format!(
            "{label}: length mismatch (ref={}, got={})",
            reference.len(),
            candidate.len()
        ));
    }
    let largest = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0);
    if inject_perturbation && !candidate.is_empty() {
        candidate[0] += 10.0 + largest;
    }

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let rel_floor = (largest * 1.0e-3).max(1.0e-3);
    for (idx, (&exp, &got)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !exp.is_finite() || !got.is_finite() {
            return Err(format!(
                "{label}: non-finite value at {idx} (exp={exp}, got={got})"
            ));
        }
        let abs_err = (got - exp).abs();
        max_abs = max_abs.max(abs_err);
        if exp.abs() >= rel_floor {
            max_rel = max_rel.max(abs_err / exp.abs());
        }
        let val_rel = abs_err / exp.abs().max(f32::MIN_POSITIVE);
        if abs_err > tol_abs * largest && val_rel > tol_rel {
            return Err(format!(
                "{label}: error at {idx} (exp={exp}, got={got}, abs={abs_err:.3e}, rel={val_rel:.3e}) \
                 exceeded tol_abs={tol_abs:.3e} and tol_rel={tol_rel:.3e}"
            ));
        }
    }
    Ok((max_abs, max_rel))
}

fn open_device(kernels: &[&'static str]) -> Result<Device, String> {
    Device::open(kernels).map_err(|err| format!("Device::open failed: {err}"))
}

fn gpu_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

// ---------------------------------------------------------------------------
// 1. q4_decode_pair
// ---------------------------------------------------------------------------

fn verify_q4_decode_pair(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-3;
    const TOL_REL: f32 = 1.0e-3;

    let device = open_device(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL])?;
    let cases = [
        (
            Q4_DECODE_PAIR_5120_KERNEL,
            Q4_DECODE_PAIR_ROWS_PER_GROUP,
            128usize,
            5120usize,
        ),
        (
            Q4_DECODE_PAIR_6144_KERNEL,
            Q4_DECODE_PAIR_ROWS_PER_GROUP,
            128,
            6144,
        ),
        (
            Q4_DECODE_PAIR_17408_KERNEL,
            Q4_DECODE_PAIR_ROWS_PER_GROUP,
            128,
            17408,
        ),
        (
            Q4_DECODE_ROW_PAIR_5120_KERNEL,
            Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP,
            47,
            5120,
        ),
        (
            Q4_DECODE_PAIR_5120_KERNEL,
            Q4_DECODE_PAIR_ROWS_PER_GROUP,
            259,
            5120,
        ),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (idx, &(kernel, rows_per_group, out_features, in_features)) in cases.iter().enumerate() {
        let weight = CpuQ4Weight::generate(out_features, in_features, 100 + idx as u64);
        let (packed, scales, biases) = weight
            .upload(&device)
            .map_err(|e| gpu_err("upload weight", e))?;
        let x_vals = prng_f32(in_features, 200 + in_features as u64, 1.5);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_vals))
            .map_err(|e| gpu_err("upload x", e))?;
        let out_buf = device
            .buffer(out_features * 4)
            .map_err(|e| gpu_err("alloc out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
        encode_q4_decode_pair(
            &enc,
            kernel,
            rows_per_group,
            1,
            out_features,
            in_features,
            &x_buf,
            &packed,
            &scales,
            &biases,
            &out_buf,
        )
        .map_err(|e| gpu_err(kernel, e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
        let want: Vec<f32> = weight
            .cpu_matmul_f64(&x_vals, 1)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (a, r) = check_parity(
            &format!("{kernel}(O={out_features},K={in_features})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
    }

    Ok(SuiteOutcome::Passed {
        cases: cases.len(),
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 2. apple8_mlp
// ---------------------------------------------------------------------------

fn verify_apple8_mlp(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-3;
    const TOL_REL: f32 = 1.0e-3;
    const HIDDEN: usize = 5120;
    const INTERMEDIATE: usize = 17408;

    let mut device = open_device(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL])?;
    if !device.supports_fused_mlp() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }
    device
        .prepare_fused_mlp()
        .map_err(|e| gpu_err("prepare_fused_mlp", e))?;

    let gate = CpuQ4Weight::generate(INTERMEDIATE, HIDDEN, 301);
    let up = CpuQ4Weight::generate(INTERMEDIATE, HIDDEN, 302);
    let down = CpuQ4Weight::generate(HIDDEN, INTERMEDIATE, 303);
    let (gate_p, gate_s, gate_b) = gate.upload(&device).map_err(|e| gpu_err("gate", e))?;
    let (up_p, up_s, up_b) = up.upload(&device).map_err(|e| gpu_err("up", e))?;
    let (down_p, down_s, down_b) = down.upload(&device).map_err(|e| gpu_err("down", e))?;

    let normed_vals = prng_f32(HIDDEN, 311, 1.5);
    let residual_vals = prng_f32(HIDDEN, 317, 1.5);
    let normed = device
        .buffer_from_bytes(&f32_bytes(&normed_vals))
        .map_err(|e| gpu_err("normed", e))?;
    let act = device
        .buffer(INTERMEDIATE * 4)
        .map_err(|e| gpu_err("act", e))?;
    let x = device
        .buffer_from_bytes(&f32_bytes(&residual_vals))
        .map_err(|e| gpu_err("x", e))?;

    let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
    for (slot, buf) in [
        &normed, &gate_p, &gate_s, &gate_b, &up_p, &up_s, &up_b, &act,
    ]
    .into_iter()
    .enumerate()
    {
        enc.bind(slot, buf);
    }
    enc.dispatch_threadgroups(GATE_UP_ACT_KERNEL, INTERMEDIATE / 4, 1, 64)
        .map_err(|e| gpu_err("gate_up_act", e))?;
    enc.buffer_barrier(&act);
    for (slot, buf) in [&act, &down_p, &down_s, &down_b, &x]
        .into_iter()
        .enumerate()
    {
        enc.bind(slot, buf);
    }
    enc.dispatch_threadgroups(DOWN_ADD_KERNEL, HIDDEN / 8, 1, 64)
        .map_err(|e| gpu_err("down_add", e))?;
    enc.finish().map_err(|e| gpu_err("finish", e))?;

    let gate_ref = gate.cpu_matmul_f64(&normed_vals, 1);
    let up_ref = up.cpu_matmul_f64(&normed_vals, 1);
    let act_ref: Vec<f32> = gate_ref
        .iter()
        .zip(up_ref.iter())
        .map(|(&g, &u)| {
            let silu = g / (1.0 + (-g).exp());
            (silu * u) as f32
        })
        .collect();
    let down_ref = down.cpu_matmul_f64(&act_ref, 1);
    let want: Vec<f32> = residual_vals
        .iter()
        .zip(down_ref.iter())
        .map(|(&r, &d)| (r as f64 + d) as f32)
        .collect();

    let mut got = x.read_f32().map_err(|e| gpu_err("read x", e))?;
    let (max_abs, max_rel) = check_parity(
        "apple8_mlp",
        &want,
        &mut got,
        TOL_ABS,
        TOL_REL,
        inject_perturbation,
    )?;

    Ok(SuiteOutcome::Passed {
        cases: 1,
        max_abs,
        max_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 3. q4_decode_r2_r3
// ---------------------------------------------------------------------------

fn verify_q4_decode_r2_r3(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-3;
    const TOL_REL: f32 = 1.0e-3;

    let device = open_device(&[Q4_ROW_KERNEL])?;
    let cases = [
        (2usize, 259usize, 5120usize),
        (2, 47, 5120),
        (3, 259, 6144),
        (3, 47, 17408),
        (3, 513, 256),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (idx, &(rows, out_features, in_features)) in cases.iter().enumerate() {
        let weight = CpuQ4Weight::generate(out_features, in_features, 400 + idx as u64);
        let (packed, scales, biases) = weight
            .upload(&device)
            .map_err(|e| gpu_err("upload weight", e))?;
        let x_vals = prng_f32(rows * in_features, 500 + idx as u64, 1.0);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_vals))
            .map_err(|e| gpu_err("upload x", e))?;
        let out_buf = device
            .buffer(rows * out_features * 4)
            .map_err(|e| gpu_err("alloc out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
        encode_q4_decode_r2(
            &enc,
            rows,
            out_features,
            in_features,
            &x_buf,
            &packed,
            &scales,
            &biases,
            &out_buf,
        )
        .map_err(|e| gpu_err("encode_q4_decode_r2", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
        let want: Vec<f32> = weight
            .cpu_matmul_f64(&x_vals, rows)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (a, r) = check_parity(
            &format!("q4_decode_r{rows}(O={out_features},K={in_features})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
    }

    Ok(SuiteOutcome::Passed {
        cases: cases.len(),
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 4. q4_matmul_skinny
// ---------------------------------------------------------------------------

fn verify_q4_matmul_skinny(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-3;
    const TOL_REL: f32 = 1.0e-3;

    let device = open_device(&[Q4_ROW_KERNEL])?;
    let cases = [
        (4usize, 47usize, 5120usize),
        (8, 515, 5120),
        (12, 47, 6144),
        (16, 515, 17408),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (idx, &(rows, out_features, in_features)) in cases.iter().enumerate() {
        let weight = CpuQ4Weight::generate(out_features, in_features, 600 + idx as u64);
        let (packed, scales, biases) = weight
            .upload(&device)
            .map_err(|e| gpu_err("upload weight", e))?;
        let x_vals = prng_f32(rows * in_features, 700 + idx as u64, 1.0);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_vals))
            .map_err(|e| gpu_err("upload x", e))?;
        let out_buf = device
            .buffer(rows * out_features * 4)
            .map_err(|e| gpu_err("alloc out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
        encode_q4_matmul_skinny(
            &enc,
            rows,
            out_features,
            in_features,
            &x_buf,
            &packed,
            &scales,
            &biases,
            &out_buf,
        )
        .map_err(|e| gpu_err("encode_q4_matmul_skinny", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
        let want: Vec<f32> = weight
            .cpu_matmul_f64(&x_vals, rows)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (a, r) = check_parity(
            &format!("q4_matmul_skinny(M={rows},N={out_features},K={in_features})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
    }

    Ok(SuiteOutcome::Passed {
        cases: cases.len(),
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 5. q4_matmul_mma_half (+ wide_gemm)
// ---------------------------------------------------------------------------

fn verify_q4_matmul_mma_half(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 2.0e-3;
    const TOL_REL: f32 = 8.0e-2;

    let device = open_device(&["q4_matmul", "q4_matmul_mma_half", "q4_matmul_narrow"])?;
    let cases = [
        (17usize, 65usize, 128usize, false),
        (64, 129, 256, false),
        (128, 256, 5120, false),
        (64, 128, 5120, true),
        (128, 256, 256, true),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (idx, &(rows, out_features, in_features, wide)) in cases.iter().enumerate() {
        let weight = CpuQ4Weight::generate(out_features, in_features, 800 + idx as u64);
        let (packed, scales, biases) = weight
            .upload(&device)
            .map_err(|e| gpu_err("upload weight", e))?;
        let x_vals = prng_f32(rows * in_features, 900 + idx as u64, 1.0);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_vals))
            .map_err(|e| gpu_err("upload x", e))?;
        let out_buf = device
            .buffer(rows * out_features * 4)
            .map_err(|e| gpu_err("alloc out", e))?;
        let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)
            .map_err(|e| gpu_err("HalfMmaMatmulShape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
        if wide {
            let x_half = device
                .buffer(rows * in_features * 2)
                .map_err(|e| gpu_err("alloc x_half", e))?;
            encode_q4_matmul_mma_half_wide(
                &enc, shape, &x_buf, &x_half, &packed, &scales, &biases, &out_buf,
            )
            .map_err(|e| gpu_err("encode_q4_matmul_mma_half_wide", e))?;
        } else {
            encode_q4_matmul_mma_half(&enc, shape, &x_buf, &packed, &scales, &biases, &out_buf)
                .map_err(|e| gpu_err("encode_q4_matmul_mma_half", e))?;
        }
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
        let want: Vec<f32> = weight
            .cpu_matmul_f64(&x_vals, rows)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (a, r) = check_parity(
            &format!("q4_matmul_mma_half(wide={wide},M={rows},N={out_features},K={in_features})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
    }

    Ok(SuiteOutcome::Passed {
        cases: cases.len(),
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 6. attention_prefill_mma_paged
// ---------------------------------------------------------------------------

fn quantize_int8_per_token_head(
    data: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    for t in 0..tokens {
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            let slice = &data[base..base + head_dim];
            let max_abs = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            for d in 0..head_dim {
                let q = (slice[d] / scale).round().clamp(-127.0, 127.0);
                out[base + d] = q * scale;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_causal_gqa_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    offset: usize,
    qheads: usize,
    kheads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let kv_len = offset + tokens;
    let group_size = qheads / kheads;
    let mut out = vec![0.0f32; tokens * qheads * head_dim];

    for t in 0..tokens {
        let causal_limit = offset + t;
        for qh in 0..qheads {
            let kh = qh / group_size;
            let q_base = (t * qheads + qh) * head_dim;
            let mut scores = Vec::with_capacity(causal_limit + 1);
            let mut max_score = f64::NEG_INFINITY;
            for kv_t in 0..=causal_limit.min(kv_len - 1) {
                let k_base = (kv_t * kheads + kh) * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += (q[q_base + d] as f64) * (k[k_base + d] as f64);
                }
                let s = dot * (scale as f64);
                max_score = max_score.max(s);
                scores.push(s);
            }
            let mut sum_exp = 0.0f64;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / sum_exp;
            let out_base = (t * qheads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (kv_t, &w) in scores.iter().enumerate() {
                    let v_base = (kv_t * kheads + kh) * head_dim;
                    acc += (w * inv_sum) * (v[v_base + d] as f64);
                }
                out[out_base + d] = acc as f32;
            }
        }
    }
    out
}

fn shuffled_page_table(num_pages: usize, seed: u64) -> Vec<u32> {
    let mut slots: Vec<u32> = (0..num_pages as u32).collect();
    let mut state = seed | 1;
    for i in (1..slots.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = (state >> 32) as usize % (i + 1);
        slots.swap(i, j);
    }
    slots
}

fn verify_attention_prefill_mma_paged(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 3.0e-3;
    const TOL_REL: f32 = 3.0e-3;

    let mut kernels: Vec<&'static str> = PAGED_KV_KERNELS.to_vec();
    kernels.extend_from_slice(PAGED_PREFILL_MMA_KERNELS);
    let device = open_device(&kernels)?;

    let page_size = 32usize;
    let tokens = 64usize;
    let offset = 64usize;
    let kv_len = offset + tokens;
    let num_pages = kv_len.div_ceil(page_size);

    let geometries = [(128usize, 8usize, 2usize), (256usize, 12usize, 2usize)];
    let formats = [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut case_idx = 0usize;

    for &(head_dim, qheads, kheads) in &geometries {
        let scale = (head_dim as f32).powf(-0.5);
        let q_data = prng_f32(tokens * qheads * head_dim, 1001 + head_dim as u64, 1.0);
        let k_data = prng_f32(kv_len * kheads * head_dim, 2002 + head_dim as u64, 1.0);
        let v_data = prng_f32(kv_len * kheads * head_dim, 3003 + head_dim as u64, 1.0);

        let q_buf = device
            .buffer_from_bytes(&f32_bytes(&q_data))
            .map_err(|e| gpu_err("q_buf", e))?;
        let k_buf = device
            .buffer_from_bytes(&f32_bytes(&k_data))
            .map_err(|e| gpu_err("k_buf", e))?;
        let v_buf = device
            .buffer_from_bytes(&f32_bytes(&v_data))
            .map_err(|e| gpu_err("v_buf", e))?;

        let page_table = shuffled_page_table(num_pages, 0x9E37_79B9 + head_dim as u64);
        let pt_buf = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(|e| gpu_err("pt_buf", e))?;

        for &fmt in &formats {
            let layout = KvPoolLayout::new(fmt, 2, page_size, kheads, head_dim)
                .map_err(|e| gpu_err("KvPoolLayout", e))?;
            let pool = KvPagePool::new(&device, layout, num_pages)
                .map_err(|e| gpu_err("KvPagePool", e))?;
            let attn_layer = 1usize;

            let enc = device.encode().map_err(|e| gpu_err("encode write", e))?;
            encode_rope_k_paged(
                &enc,
                layout,
                attn_layer,
                &k_buf,
                0,
                pool.buffer(),
                &pt_buf,
                kv_len,
                0,
                0,
                0,
                10_000_000.0,
            )
            .map_err(|e| gpu_err("encode_rope_k_paged", e))?;
            encode_cache_write_v_paged(
                &enc,
                layout,
                attn_layer,
                &v_buf,
                0,
                pool.buffer(),
                &pt_buf,
                kv_len,
                0,
            )
            .map_err(|e| gpu_err("encode_cache_write_v_paged", e))?;
            enc.finish().map_err(|e| gpu_err("finish write", e))?;

            let shape =
                AttentionShape::new(tokens, qheads, head_dim, kheads, offset, kv_len, scale)
                    .map_err(|e| gpu_err("AttentionShape", e))?;
            let out_buf = device
                .buffer(tokens * qheads * head_dim * 4)
                .map_err(|e| gpu_err("out_buf", e))?;

            let enc = device.encode().map_err(|e| gpu_err("encode attn", e))?;
            encode_attention_prefill_mma_paged(
                &enc,
                layout,
                attn_layer,
                shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_buf,
            )
            .map_err(|e| gpu_err("encode_attention_prefill_mma_paged", e))?;
            enc.finish().map_err(|e| gpu_err("finish attn", e))?;

            let (k_ref, v_ref) = match fmt {
                KvFormat::Fp32 => (k_data.clone(), v_data.clone()),
                KvFormat::Bf16 => (
                    k_data.iter().map(|&x| bf16_round(x)).collect(),
                    v_data.iter().map(|&x| bf16_round(x)).collect(),
                ),
                KvFormat::Int8 => (
                    quantize_int8_per_token_head(&k_data, kv_len, kheads, head_dim),
                    quantize_int8_per_token_head(&v_data, kv_len, kheads, head_dim),
                ),
                KvFormat::HqK4V3 => unreachable!("prefill_mma suite covers Fp32/Bf16/Int8 only"),
            };
            let want = cpu_causal_gqa_attention(
                &q_data, &k_ref, &v_ref, tokens, offset, qheads, kheads, head_dim, scale,
            );
            let mut got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
            let (a, r) = check_parity(
                &format!("attention_prefill_mma_paged(fmt={fmt},hd={head_dim})"),
                &want,
                &mut got,
                TOL_ABS,
                TOL_REL,
                inject_perturbation && case_idx == 0,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            case_idx += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases: case_idx,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 7. gdn_deferred
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_sequential_gdn(
    k_heads: usize,
    k_dim: usize,
    v_heads: usize,
    v_dim: usize,
    conv_w_bf16: &[u16],
    all_qkv: &[f32],
    all_g: &[f32],
    all_beta: &[f32],
    steps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let key_total = k_heads * k_dim;
    let val_total = v_heads * v_dim;
    let conv_dim = 2 * key_total + val_total;
    let mut conv_state = vec![0.0f32; 3 * conv_dim];
    let mut rec_state = vec![0.0f32; v_heads * v_dim * k_dim];
    let mut outputs = Vec::with_capacity(steps * val_total);

    for t in 0..steps {
        let qkv = &all_qkv[t * conv_dim..(t + 1) * conv_dim];
        let mut conv_out = vec![0.0f32; conv_dim];
        for c in 0..conv_dim {
            let mut sum = 0.0f32;
            for tap in 0..3 {
                let w = f32::from_bits(u32::from(conv_w_bf16[c * 4 + tap]) << 16);
                sum += conv_state[tap * conv_dim + c] * w;
            }
            let w3 = f32::from_bits(u32::from(conv_w_bf16[c * 4 + 3]) << 16);
            sum += qkv[c] * w3;
            conv_out[c] = sum / (1.0 + (-sum).exp());
        }
        conv_state.copy_within(conv_dim..3 * conv_dim, 0);
        conv_state[2 * conv_dim..3 * conv_dim].copy_from_slice(&qkv[..conv_dim]);

        // normalize_qk
        let q_scale = (k_dim as f32).powf(-0.5);
        for h in 0..k_heads {
            let q_slice = &mut conv_out[h * k_dim..(h + 1) * k_dim];
            let sum_sq: f32 = q_slice.iter().map(|v| v * v).sum();
            let inv = q_scale / (sum_sq + 1e-6).sqrt();
            for v in q_slice.iter_mut() {
                *v *= inv;
            }
        }
        for h in 0..k_heads {
            let base = key_total + h * k_dim;
            let k_slice = &mut conv_out[base..base + k_dim];
            let sum_sq: f32 = k_slice.iter().map(|v| v * v).sum();
            let inv = 1.0 / (sum_sq + 1e-6).sqrt();
            for v in k_slice.iter_mut() {
                *v *= inv;
            }
        }

        // gdn_step
        let g_row = &all_g[t * v_heads..(t + 1) * v_heads];
        let b_row = &all_beta[t * v_heads..(t + 1) * v_heads];
        let heads_per_k = v_heads / k_heads;
        for vh in 0..v_heads {
            let kh = vh / heads_per_k;
            let q_vec = &conv_out[kh * k_dim..(kh + 1) * k_dim];
            let k_vec = &conv_out[key_total + kh * k_dim..key_total + (kh + 1) * k_dim];
            let v_vec = &conv_out[2 * key_total + vh * v_dim..2 * key_total + (vh + 1) * v_dim];
            let g_val = g_row[vh];
            let beta = b_row[vh];
            let state_base = vh * v_dim * k_dim;

            for vd in 0..v_dim {
                let mut pred = 0.0f32;
                for kd in 0..k_dim {
                    let s = rec_state[state_base + vd * k_dim + kd] * g_val;
                    rec_state[state_base + vd * k_dim + kd] = s;
                    pred += s * k_vec[kd];
                }
                let delta = (v_vec[vd] - pred) * beta;
                let mut out_val = 0.0f32;
                for kd in 0..k_dim {
                    let s = rec_state[state_base + vd * k_dim + kd] + delta * k_vec[kd];
                    rec_state[state_base + vd * k_dim + kd] = s;
                    out_val += s * q_vec[kd];
                }
                outputs.push(out_val);
            }
        }
    }

    (outputs, conv_state, rec_state)
}

fn verify_gdn_deferred(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-4;
    const TOL_REL: f32 = 1.0e-4;

    let device = open_device(&[
        "conv1d_silu",
        CONV1D_SILU_DEFERRED_KERNEL,
        "normalize_qk",
        GDN_STEP_DEFERRED_KERNEL,
        GDN_COPY_F32_KERNEL,
    ])?;

    let (k_heads, k_dim, v_heads, v_dim) = (2usize, 16usize, 4usize, 16usize);
    let key_total = k_heads * k_dim;
    let val_total = v_heads * v_dim;
    let conv_dim = 2 * key_total + val_total;
    let block_size = 8usize;
    let surviving_per_round = [1usize, 3, 5, 2];
    let total_true_tokens: usize = surviving_per_round.iter().sum();

    let conv_w_f32 = prng_f32(conv_dim * 4, 1101, 0.5);
    let conv_w_bf16: Vec<u16> = conv_w_f32.iter().map(|&v| bf16_bits(v)).collect();
    let conv_weight = device
        .buffer_from_bytes(&u16_bytes(&conv_w_bf16))
        .map_err(|e| gpu_err("conv_weight", e))?;

    let true_qkv = prng_f32(total_true_tokens * conv_dim, 1202, 0.5);
    let raw_g = prng_f32(total_true_tokens * v_heads, 1303, 0.5);
    let raw_b = prng_f32(total_true_tokens * v_heads, 1404, 0.5);
    let true_g: Vec<f32> = raw_g.iter().map(|x| (-x.abs() - 0.05).exp()).collect();
    let true_beta: Vec<f32> = raw_b.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();

    let (want_out, want_conv, want_rec) = cpu_sequential_gdn(
        k_heads,
        k_dim,
        v_heads,
        v_dim,
        &conv_w_bf16,
        &true_qkv,
        &true_g,
        &true_beta,
        total_true_tokens,
    );

    let conv_state = device
        .buffer(3 * conv_dim * 4)
        .map_err(|e| gpu_err("conv_state", e))?;
    let rec_state = device
        .buffer(v_heads * v_dim * k_dim * 4)
        .map_err(|e| gpu_err("rec_state", e))?;
    let pending_qkv = device
        .buffer(block_size * conv_dim * 4)
        .map_err(|e| gpu_err("pqkv", e))?;
    let pending_conv = device
        .buffer(block_size * conv_dim * 4)
        .map_err(|e| gpu_err("pconv", e))?;
    let pending_g = device
        .buffer(block_size * v_heads * 4)
        .map_err(|e| gpu_err("pg", e))?;
    let pending_beta = device
        .buffer(block_size * v_heads * 4)
        .map_err(|e| gpu_err("pb", e))?;
    let mut scratch_qkv = device
        .buffer(block_size * conv_dim * 4)
        .map_err(|e| gpu_err("sqkv", e))?;
    let scratch_conv = device
        .buffer(block_size * conv_dim * 4)
        .map_err(|e| gpu_err("sconv", e))?;
    let mut scratch_g = device
        .buffer(block_size * v_heads * 4)
        .map_err(|e| gpu_err("sg", e))?;
    let mut scratch_beta = device
        .buffer(block_size * v_heads * 4)
        .map_err(|e| gpu_err("sb", e))?;
    let scratch_out = device
        .buffer(block_size * val_total * 4)
        .map_err(|e| gpu_err("sout", e))?;

    let mut got_out = Vec::with_capacity(total_true_tokens * val_total);
    let mut cursor = 0usize;
    let mut pending_rows = 0usize;

    for (round_idx, &surviving) in surviving_per_round.iter().enumerate() {
        let mut round_qkv = prng_f32(block_size * conv_dim, 9000 + round_idx as u64, 0.5);
        round_qkv[..surviving * conv_dim]
            .copy_from_slice(&true_qkv[cursor * conv_dim..(cursor + surviving) * conv_dim]);
        let mut round_g = vec![0.5f32; block_size * v_heads];
        round_g[..surviving * v_heads]
            .copy_from_slice(&true_g[cursor * v_heads..(cursor + surviving) * v_heads]);
        let mut round_beta = vec![0.5f32; block_size * v_heads];
        round_beta[..surviving * v_heads]
            .copy_from_slice(&true_beta[cursor * v_heads..(cursor + surviving) * v_heads]);

        scratch_qkv
            .write_f32(&round_qkv)
            .map_err(|e| gpu_err("write qkv", e))?;
        scratch_g
            .write_f32(&round_g)
            .map_err(|e| gpu_err("write g", e))?;
        scratch_beta
            .write_f32(&round_beta)
            .map_err(|e| gpu_err("write beta", e))?;

        let encoder = device.encode().map_err(|e| gpu_err("encode", e))?;
        encode_conv1d_silu_deferred(
            &encoder,
            pending_rows,
            block_size,
            conv_dim,
            &pending_qkv,
            &scratch_qkv,
            &conv_weight,
            &scratch_conv,
            &conv_state,
        )
        .map_err(|e| gpu_err("conv1d_silu_deferred", e))?;
        encode_gdn_copy_f32(&encoder, &scratch_qkv, &pending_qkv, block_size * conv_dim)
            .map_err(|e| gpu_err("copy pending_qkv", e))?;

        encoder.bind(0, &scratch_conv);
        encoder.bind_at(1, &scratch_conv, key_total * 4);
        encoder.set_u32x4(
            2,
            [
                block_size as u32,
                k_heads as u32,
                k_dim as u32,
                conv_dim as u32,
            ],
        );
        encoder.set_f32x2(3, [(k_dim as f32).powf(-0.5), 1e-6]);
        encoder
            .dispatch("normalize_qk", block_size, k_heads, 1)
            .map_err(|e| gpu_err("normalize_qk", e))?;

        let shape = GdnDeferredShape::new(
            pending_rows,
            block_size,
            v_heads,
            v_dim,
            k_dim,
            k_heads,
            key_total,
        )
        .map_err(|e| gpu_err("GdnDeferredShape", e))?;
        encode_gdn_step_deferred(
            &encoder,
            shape,
            &pending_conv,
            &pending_g,
            &pending_beta,
            &scratch_conv,
            &scratch_g,
            &scratch_beta,
            &rec_state,
            &scratch_out,
        )
        .map_err(|e| gpu_err("gdn_step_deferred", e))?;
        encode_gdn_copy_f32(
            &encoder,
            &scratch_conv,
            &pending_conv,
            block_size * conv_dim,
        )
        .map_err(|e| gpu_err("copy pending_conv", e))?;
        encode_gdn_copy_f32(&encoder, &scratch_g, &pending_g, block_size * v_heads)
            .map_err(|e| gpu_err("copy pending_g", e))?;
        encode_gdn_copy_f32(&encoder, &scratch_beta, &pending_beta, block_size * v_heads)
            .map_err(|e| gpu_err("copy pending_beta", e))?;
        encoder.finish().map_err(|e| gpu_err("finish", e))?;

        let round_out = scratch_out.read_f32().map_err(|e| gpu_err("read out", e))?;
        got_out.extend_from_slice(&round_out[..surviving * val_total]);
        pending_rows = surviving;
        cursor += surviving;
    }

    // Commit-only flush (tokens = 0).
    let encoder = device.encode().map_err(|e| gpu_err("flush encode", e))?;
    encode_conv1d_silu_deferred(
        &encoder,
        pending_rows,
        0,
        conv_dim,
        &pending_qkv,
        &scratch_qkv,
        &conv_weight,
        &scratch_conv,
        &conv_state,
    )
    .map_err(|e| gpu_err("flush conv", e))?;
    let flush_shape =
        GdnDeferredShape::new(pending_rows, 0, v_heads, v_dim, k_dim, k_heads, key_total)
            .map_err(|e| gpu_err("flush shape", e))?;
    encode_gdn_step_deferred(
        &encoder,
        flush_shape,
        &pending_conv,
        &pending_g,
        &pending_beta,
        &scratch_conv,
        &scratch_g,
        &scratch_beta,
        &rec_state,
        &scratch_out,
    )
    .map_err(|e| gpu_err("flush gdn", e))?;
    encoder.finish().map_err(|e| gpu_err("flush finish", e))?;

    let mut got_conv = conv_state.read_f32().map_err(|e| gpu_err("read conv", e))?;
    let mut got_rec = rec_state.read_f32().map_err(|e| gpu_err("read rec", e))?;

    let (a1, r1) = check_parity(
        "gdn_deferred(outputs)",
        &want_out,
        &mut got_out,
        TOL_ABS,
        TOL_REL,
        inject_perturbation,
    )?;
    let (a2, r2) = check_parity(
        "gdn_deferred(conv_state)",
        &want_conv,
        &mut got_conv,
        TOL_ABS,
        TOL_REL,
        false,
    )?;
    let (a3, r3) = check_parity(
        "gdn_deferred(rec_state)",
        &want_rec,
        &mut got_rec,
        TOL_ABS,
        TOL_REL,
        false,
    )?;

    Ok(SuiteOutcome::Passed {
        cases: surviving_per_round.len(),
        max_abs: a1.max(a2).max(a3),
        max_rel: r1.max(r2).max(r3),
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 7b. gdn_wy_chunk (`gdn_wy_prep_c32/c64`, `gdn_wy_scan_c32/c64` + `_generic`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cpu_gdn_step_sequence(
    tokens: usize,
    k_heads: usize,
    k_dim: usize,
    v_heads: usize,
    v_dim: usize,
    conv: &[f32],
    g: &[f32],
    beta: &[f32],
    s0: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let key_total = k_heads * k_dim;
    let val_total = v_heads * v_dim;
    let conv_stride = 2 * key_total + val_total;
    let heads_per_k = v_heads / k_heads;
    let mut rec_state = s0.to_vec();
    let mut outputs = vec![0.0f32; tokens * val_total];

    for t in 0..tokens {
        let row = &conv[t * conv_stride..(t + 1) * conv_stride];
        let g_row = &g[t * v_heads..(t + 1) * v_heads];
        let b_row = &beta[t * v_heads..(t + 1) * v_heads];
        for vh in 0..v_heads {
            let kh = vh / heads_per_k;
            let q_vec = &row[kh * k_dim..(kh + 1) * k_dim];
            let k_vec = &row[key_total + kh * k_dim..key_total + (kh + 1) * k_dim];
            let v_vec = &row[2 * key_total + vh * v_dim..2 * key_total + (vh + 1) * v_dim];
            let g_val = g_row[vh];
            let b_val = b_row[vh];
            let state_base = vh * v_dim * k_dim;

            for vd in 0..v_dim {
                let mut pred = 0.0f32;
                for kd in 0..k_dim {
                    let s = rec_state[state_base + vd * k_dim + kd] * g_val;
                    rec_state[state_base + vd * k_dim + kd] = s;
                    pred += s * k_vec[kd];
                }
                let delta = (v_vec[vd] - pred) * b_val;
                let mut out_val = 0.0f32;
                for kd in 0..k_dim {
                    let s = rec_state[state_base + vd * k_dim + kd] + delta * k_vec[kd];
                    rec_state[state_base + vd * k_dim + kd] = s;
                    out_val += s * q_vec[kd];
                }
                outputs[t * val_total + vh * v_dim + vd] = out_val;
            }
        }
    }

    (outputs, rec_state)
}

fn build_normalized_gdn_conv(
    tokens: usize,
    k_heads: usize,
    k_dim: usize,
    v_heads: usize,
    v_dim: usize,
    seed: u64,
) -> Vec<f32> {
    let key_total = k_heads * k_dim;
    let val_total = v_heads * v_dim;
    let conv_stride = 2 * key_total + val_total;
    let mut conv = prng_f32(tokens * conv_stride, seed, 1.0);
    let q_scale = (k_dim as f32).powf(-0.5);
    for t in 0..tokens {
        let base = t * conv_stride;
        for kh in 0..k_heads {
            let q_slice = &mut conv[base + kh * k_dim..base + (kh + 1) * k_dim];
            let q_norm = (q_slice.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            for x in q_slice {
                *x = *x * q_scale / q_norm;
            }
            let k_off = base + key_total + kh * k_dim;
            let k_slice = &mut conv[k_off..k_off + k_dim];
            let k_norm = (k_slice.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            for x in k_slice {
                *x /= k_norm;
            }
        }
    }
    conv
}

fn verify_gdn_wy_chunk(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-4;
    const TOL_REL: f32 = 1.0e-4;

    let device = open_device(&[GDN_STEP_KERNEL])?;
    let cases = [
        (64usize, 2usize, 16usize, 4usize, 16usize, GdnWyChunk::C32),
        (95, 2, 16, 4, 16, GdnWyChunk::C64),
        (33, 16, 128, 48, 128, GdnWyChunk::C32),
        (64, 16, 128, 48, 128, GdnWyChunk::C32),
        (95, 16, 128, 48, 128, GdnWyChunk::C32),
        (128, 16, 128, 48, 128, GdnWyChunk::C64),
        (130, 16, 128, 48, 128, GdnWyChunk::C32),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (idx, &(tokens, k_heads, k_dim, v_heads, v_dim, chunk)) in cases.iter().enumerate() {
        let key_total = k_heads * k_dim;
        let val_total = v_heads * v_dim;
        let shape = GdnStepShape::new(tokens, v_heads, v_dim, k_dim, k_heads, key_total)
            .map_err(|e| gpu_err("GdnStepShape", e))?;

        let conv = build_normalized_gdn_conv(
            tokens,
            k_heads,
            k_dim,
            v_heads,
            v_dim,
            3100 + idx as u64 * 17,
        );
        let raw_g = prng_f32(tokens * v_heads, 3200 + idx as u64 * 19, 1.2);
        let mut g_vals: Vec<f32> = raw_g.iter().map(|x| (-x.abs() - 0.02).exp()).collect();
        // Exercise hard state reset (`g == 0.0`) inside a chunk.
        if tokens > 19 {
            g_vals[19 * v_heads] = 0.0;
        }
        let raw_b = prng_f32(tokens * v_heads, 3300 + idx as u64 * 23, 1.5);
        let beta_vals: Vec<f32> = raw_b.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        let s0_vals = prng_f32(v_heads * v_dim * k_dim, 3400 + idx as u64 * 29, 0.25);

        let (want_out, want_state) = cpu_gdn_step_sequence(
            tokens, k_heads, k_dim, v_heads, v_dim, &conv, &g_vals, &beta_vals, &s0_vals,
        );

        let conv_buf = device
            .buffer_from_bytes(&f32_bytes(&conv))
            .map_err(|e| gpu_err("conv_buf", e))?;
        let g_buf = device
            .buffer_from_bytes(&f32_bytes(&g_vals))
            .map_err(|e| gpu_err("g_buf", e))?;
        let beta_buf = device
            .buffer_from_bytes(&f32_bytes(&beta_vals))
            .map_err(|e| gpu_err("beta_buf", e))?;
        let state_buf = device
            .buffer_from_bytes(&f32_bytes(&s0_vals))
            .map_err(|e| gpu_err("state_buf", e))?;
        let out_buf = device
            .buffer(tokens * val_total * 4)
            .map_err(|e| gpu_err("out_buf", e))?;
        let ws_bytes = gdn_wy_workspace_bytes(tokens, v_heads, v_dim, k_dim, k_heads, key_total)
            .map_err(|e| gpu_err("gdn_wy_workspace_bytes", e))?;
        let ws_buf = device.buffer(ws_bytes).map_err(|e| gpu_err("ws_buf", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode wy", e))?;
        encode_gdn_wy_prefill_chunk(
            &enc, shape, chunk, &conv_buf, &g_buf, &beta_buf, &state_buf, &out_buf, &ws_buf,
        )
        .map_err(|e| gpu_err("encode_gdn_wy_prefill_chunk", e))?;
        enc.finish().map_err(|e| gpu_err("finish wy", e))?;

        let mut got_out = out_buf.read_f32().map_err(|e| gpu_err("read wy out", e))?;
        let mut got_state = state_buf
            .read_f32()
            .map_err(|e| gpu_err("read wy state", e))?;
        let (ao, ro) = check_parity(
            &format!("gdn_wy_chunk(out,T={tokens},d={k_dim},C={})", chunk.len()),
            &want_out,
            &mut got_out,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        let (as_, rs_) = check_parity(
            &format!("gdn_wy_chunk(state,T={tokens},d={k_dim},C={})", chunk.len()),
            &want_state,
            &mut got_state,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(ao).max(as_);
        worst_rel = worst_rel.max(ro).max(rs_);
    }

    Ok(SuiteOutcome::Passed {
        cases: cases.len(),
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 8. dflash
// ---------------------------------------------------------------------------

fn verify_dflash(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-4;
    const TOL_REL: f32 = 1.0e-4;

    let device = open_device(&[
        dflash::FP8_KERNEL,
        dflash::BF16_KERNEL,
        dflash::BF16_MMA_M16_KERNEL,
        dflash::CONTEXT_KV_KERNEL,
        dflash::CONTEXT_KV_RING_BF16_PAIR_KERNEL,
        dflash::DRAFT_ATTENTION_KERNEL,
        dflash::DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
        dflash::DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
    ])?;

    // Case 1: f8e4m3_block_matmul
    let rows = 4usize;
    let block_rows = 2usize;
    let block_cols = 16usize;
    let out_features = 16usize;
    let fp8_shape = Fp8Shape::new(rows, 2 * block_cols, out_features, block_rows, block_cols)
        .map_err(|e| gpu_err("Fp8Shape", e))?;
    let x_fp8 = prng_f32(rows * fp8_shape.in_features, 1501, 1.0);
    let weight_fp8: Vec<u8> = (0..fp8_shape.weight_bytes())
        .map(|i| 0x20 + (i % 7) as u8)
        .collect();
    let scales_fp8: Vec<f32> = (0..fp8_shape.scale_bytes() / 4)
        .map(|i| 0.031 + i as f32 * 0.017)
        .collect();

    let x_buf = device
        .buffer_from_bytes(&f32_bytes(&x_fp8))
        .map_err(|e| gpu_err("x_fp8", e))?;
    let w_buf = device
        .buffer_from_bytes(&weight_fp8)
        .map_err(|e| gpu_err("w_fp8", e))?;
    let s_buf = device
        .buffer_from_bytes(&f32_bytes(&scales_fp8))
        .map_err(|e| gpu_err("s_fp8", e))?;
    let out_fp8 = device
        .buffer(fp8_shape.output_bytes())
        .map_err(|e| gpu_err("out_fp8", e))?;

    let enc = device.encode().map_err(|e| gpu_err("encode fp8", e))?;
    encode_fp8_block_matmul(&enc, fp8_shape, &x_buf, &w_buf, &s_buf, &out_fp8, 0)
        .map_err(|e| gpu_err("encode_fp8_block_matmul", e))?;
    enc.finish().map_err(|e| gpu_err("finish fp8", e))?;

    let mut want_fp8 = Vec::with_capacity(rows * out_features);
    for r in 0..rows {
        for c in 0..out_features {
            want_fp8.push(fp8_block_dot(
                &x_fp8,
                &weight_fp8,
                &scales_fp8,
                &fp8_shape,
                r,
                c,
            ));
        }
    }
    let mut got_fp8 = out_fp8.read_f32().map_err(|e| gpu_err("read fp8", e))?;
    let (a1, r1) = check_parity(
        "dflash(f8e4m3_block_matmul)",
        &want_fp8,
        &mut got_fp8,
        TOL_ABS,
        TOL_REL,
        inject_perturbation,
    )?;

    // Case 2: bf16_matmul
    let bf16_shape = Bf16Shape::new(rows, 64, out_features).map_err(|e| gpu_err("Bf16Shape", e))?;
    let x_bf16 = prng_f32(rows * bf16_shape.in_features, 1602, 1.0);
    let w_bf16: Vec<u16> = prng_f32(out_features * bf16_shape.in_features, 1603, 1.0)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let x_b_buf = device
        .buffer_from_bytes(&f32_bytes(&x_bf16))
        .map_err(|e| gpu_err("x_bf16", e))?;
    let w_b_buf = device
        .buffer_from_bytes(&u16_bytes(&w_bf16))
        .map_err(|e| gpu_err("w_bf16", e))?;
    let out_bf16 = device
        .buffer(bf16_shape.output_bytes())
        .map_err(|e| gpu_err("out_bf16", e))?;

    let enc = device.encode().map_err(|e| gpu_err("encode bf16", e))?;
    encode_bf16_matmul(&enc, bf16_shape, &x_b_buf, &w_b_buf, &out_bf16, 0)
        .map_err(|e| gpu_err("encode_bf16_matmul", e))?;
    enc.finish().map_err(|e| gpu_err("finish bf16", e))?;

    let mut want_bf16 = Vec::with_capacity(rows * out_features);
    for r in 0..rows {
        for c in 0..out_features {
            want_bf16.push(bf16_dot(&x_bf16, &w_bf16, &bf16_shape, r, c));
        }
    }
    let mut got_bf16 = out_bf16.read_f32().map_err(|e| gpu_err("read bf16", e))?;
    let (a2, r2) = check_parity(
        "dflash(bf16_matmul)",
        &want_bf16,
        &mut got_bf16,
        TOL_ABS,
        TOL_REL,
        false,
    )?;

    // Case 3: bf16_matmul_mma_m16 (`rows = 16`, `BM = 16` c=2 tile)
    let m16_rows = 16usize;
    let m16_in = 256usize;
    let m16_out = 64usize;
    let m16_shape = Bf16Shape::new(m16_rows, m16_in, m16_out).map_err(|e| gpu_err("Bf16M16", e))?;
    let x_m16 = prng_f32(m16_rows * m16_in, 1610, 0.5);
    let w_m16: Vec<u16> = prng_f32(m16_out * m16_in, 1611, 0.5)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let x_m16_buf = device
        .buffer_from_bytes(&f32_bytes(&x_m16))
        .map_err(|e| gpu_err("x_m16", e))?;
    let w_m16_buf = device
        .buffer_from_bytes(&u16_bytes(&w_m16))
        .map_err(|e| gpu_err("w_m16", e))?;
    let out_m16_buf = device
        .buffer(m16_shape.output_bytes())
        .map_err(|e| gpu_err("out_m16", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode m16", e))?;
    encode_bf16_matmul_mma_m16_strided(
        &enc,
        m16_shape,
        &x_m16_buf,
        &w_m16_buf,
        &out_m16_buf,
        0,
        m16_out,
    )
    .map_err(|e| gpu_err("encode_bf16_matmul_mma_m16_strided", e))?;
    enc.finish().map_err(|e| gpu_err("finish m16", e))?;
    let mut want_m16 = Vec::with_capacity(m16_rows * m16_out);
    for r in 0..m16_rows {
        for c in 0..m16_out {
            want_m16.push(bf16_dot(&x_m16, &w_m16, &m16_shape, r, c));
        }
    }
    let mut got_m16 = out_m16_buf.read_f32().map_err(|e| gpu_err("read m16", e))?;
    let (a3, r3) = check_parity(
        "dflash(bf16_matmul_mma_m16)",
        &want_m16,
        &mut got_m16,
        2.0e-3,
        2.0e-3,
        false,
    )?;

    // Case 4: dflash_draft_context_kv_ring_bf16_pair vs single-lane reference
    let hd = 128usize;
    let qh = 8usize;
    let kvh = 2usize;
    let kv_dim = kvh * hd;
    let win = 32usize;
    let rows0 = 5usize;
    let rows1 = 7usize;
    let total_r = rows0 + rows1;
    let shape0 = DraftAttentionShape::new(rows0, qh, kvh, hd, win, 0)
        .map_err(|e| gpu_err("pair shape0", e))?;
    let shape1 = DraftAttentionShape::new(rows1, qh, kvh, hd, win, 0)
        .map_err(|e| gpu_err("pair shape1", e))?;
    let qkv_w = 2 * kv_dim;
    let kn_bf16: Vec<u16> = prng_f32(hd, 1620, 0.5)
        .into_iter()
        .map(|v| bf16_bits(1.0 + v))
        .collect();
    let cos_v: Vec<f32> = prng_f32(total_r * (hd / 2), 1621, 1.0);
    let sin_v: Vec<f32> = prng_f32(total_r * (hd / 2), 1622, 1.0);
    let qkv_v: Vec<f32> = prng_f32(total_r * qkv_w, 1623, 1.0);
    let kn_buf = device
        .buffer_from_bytes(&u16_bytes(&kn_bf16))
        .map_err(|e| gpu_err("pair kn", e))?;
    let cos_buf = device
        .buffer_from_bytes(&f32_bytes(&cos_v))
        .map_err(|e| gpu_err("pair cos", e))?;
    let sin_buf = device
        .buffer_from_bytes(&f32_bytes(&sin_v))
        .map_err(|e| gpu_err("pair sin", e))?;
    let qkv_buf = device
        .buffer_from_bytes(&f32_bytes(&qkv_v))
        .map_err(|e| gpu_err("pair qkv", e))?;
    let ring_bytes = win * kv_dim * 2;
    let rk0_p = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rk0p", e))?;
    let rv0_p = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rv0p", e))?;
    let rk1_p = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rk1p", e))?;
    let rv1_p = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rv1p", e))?;
    let rk0_r = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rk0r", e))?;
    let rv0_r = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rv0r", e))?;
    let rk1_r = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rk1r", e))?;
    let rv1_r = device
        .buffer_from_bytes(&vec![0u8; ring_bytes])
        .map_err(|e| gpu_err("rv1r", e))?;

    let enc = device.encode().map_err(|e| gpu_err("encode pair", e))?;
    encode_draft_context_kv_ring_bf16_pair(
        &enc, shape0, shape1, &kn_buf, &cos_buf, &sin_buf, &qkv_buf, &rk0_p, &rv0_p, &rk1_p,
        &rv1_p, 0, kv_dim, qkv_w, 3, 29,
    )
    .map_err(|e| gpu_err("encode_draft_context_kv_ring_bf16_pair", e))?;
    let qkv0 = device
        .buffer_view(&qkv_buf, 0, rows0 * qkv_w * 4)
        .map_err(|e| gpu_err("qkv0", e))?;
    let qkv1 = device
        .buffer_view(&qkv_buf, rows0 * qkv_w * 4, rows1 * qkv_w * 4)
        .map_err(|e| gpu_err("qkv1", e))?;
    let cos0 = device
        .buffer_view(&cos_buf, 0, rows0 * (hd / 2) * 4)
        .map_err(|e| gpu_err("cos0", e))?;
    let sin0 = device
        .buffer_view(&sin_buf, 0, rows0 * (hd / 2) * 4)
        .map_err(|e| gpu_err("sin0", e))?;
    let cos1 = device
        .buffer_view(&cos_buf, rows0 * (hd / 2) * 4, rows1 * (hd / 2) * 4)
        .map_err(|e| gpu_err("cos1", e))?;
    let sin1 = device
        .buffer_view(&sin_buf, rows0 * (hd / 2) * 4, rows1 * (hd / 2) * 4)
        .map_err(|e| gpu_err("sin1", e))?;
    encode_draft_context_kv_ring_bf16(
        &enc, shape0, &kn_buf, &cos0, &sin0, &qkv0, &rk0_r, &rv0_r, 0, kv_dim, qkv_w, 3,
    )
    .map_err(|e| gpu_err("encode_draft_context_kv_ring_bf16 lane0", e))?;
    encode_draft_context_kv_ring_bf16(
        &enc, shape1, &kn_buf, &cos1, &sin1, &qkv1, &rk1_r, &rv1_r, 0, kv_dim, qkv_w, 29,
    )
    .map_err(|e| gpu_err("encode_draft_context_kv_ring_bf16 lane1", e))?;
    enc.finish().map_err(|e| gpu_err("finish pair", e))?;

    let read_bf16_f32 = |b: &metal::nn::Buffer| -> Result<Vec<f32>, String> {
        let raw = b.read_bytes();
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect())
    };
    let mut want_pair = read_bf16_f32(&rk0_r)?;
    want_pair.extend(read_bf16_f32(&rv0_r)?);
    want_pair.extend(read_bf16_f32(&rk1_r)?);
    want_pair.extend(read_bf16_f32(&rv1_r)?);
    let mut got_pair = read_bf16_f32(&rk0_p)?;
    got_pair.extend(read_bf16_f32(&rv0_p)?);
    got_pair.extend(read_bf16_f32(&rk1_p)?);
    got_pair.extend(read_bf16_f32(&rv1_p)?);
    let (a4, r4) = check_parity(
        "dflash(context_kv_ring_bf16_pair)",
        &want_pair,
        &mut got_pair,
        0.0,
        0.0,
        false,
    )?;

    // Case 5: dflash_draft_attention_bf16_tensor_gqa4_split_hd128 at rows=16 and rows=32
    let mut cases = 4usize;
    let mut max_abs = a1.max(a2).max(a3).max(a4);
    let mut max_rel = r1.max(r2).max(r3).max(r4);
    let mut worst_tol_abs = 2.0e-3f32;
    let mut worst_tol_rel = 2.0e-3f32;
    if device.supports_tensor_matmul() {
        let qh5 = 32usize;
        let kvh5 = 8usize;
        let hd5 = 128usize;
        let ctx5 = 512usize;
        let win5 = 512usize;
        let repeat5 = qh5 / kvh5;
        let rk_f32 = prng_f32(win5 * kvh5 * hd5, 1701, 0.7);
        let rv_f32 = prng_f32(win5 * kvh5 * hd5, 1702, 0.7);
        let rk_bits: Vec<u16> = rk_f32.iter().map(|&x| bf16_bits(x)).collect();
        let rv_bits: Vec<u16> = rv_f32.iter().map(|&x| bf16_bits(x)).collect();
        let rk_bf16_f32: Vec<f32> = rk_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let rv_bf16_f32: Vec<f32> = rv_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let rk_buf = device
            .buffer_from_bytes(&u16_bytes(&rk_bits))
            .map_err(|e| gpu_err("dflash split rk", e))?;
        let rv_buf = device
            .buffer_from_bytes(&u16_bytes(&rv_bits))
            .map_err(|e| gpu_err("dflash split rv", e))?;
        for &r5 in &[16usize, 32usize] {
            for &causal in &[false, true] {
                let mut shape5 = DraftAttentionShape::new(r5, qh5, kvh5, hd5, win5, ctx5)
                    .map_err(|e| gpu_err("dflash split shape", e))?;
                shape5.causal = causal;
                let q5 = prng_f32(r5 * qh5 * hd5, 1710 + r5 as u64 + u64::from(causal), 0.7);
                let bk5 = prng_f32(r5 * kvh5 * hd5, 1720 + r5 as u64 + u64::from(causal), 0.7);
                let bv5 = prng_f32(r5 * kvh5 * hd5, 1730 + r5 as u64 + u64::from(causal), 0.7);
                let q5_bf16: Vec<f32> = q5
                    .iter()
                    .map(|&x| f32::from_bits(u32::from(bf16_bits(x)) << 16))
                    .collect();
                let bk5_bf16: Vec<f32> = bk5
                    .iter()
                    .map(|&x| f32::from_bits(u32::from(bf16_bits(x)) << 16))
                    .collect();
                let bv5_bf16: Vec<f32> = bv5
                    .iter()
                    .map(|&x| f32::from_bits(u32::from(bf16_bits(x)) << 16))
                    .collect();
                let q5_buf = device
                    .buffer_from_bytes(&f32_bytes(&q5))
                    .map_err(|e| gpu_err("dflash split q", e))?;
                let bk5_buf = device
                    .buffer_from_bytes(&f32_bytes(&bk5))
                    .map_err(|e| gpu_err("dflash split bk", e))?;
                let bv5_buf = device
                    .buffer_from_bytes(&f32_bytes(&bv5))
                    .map_err(|e| gpu_err("dflash split bv", e))?;
                let out5_buf = device
                    .buffer(r5 * qh5 * hd5 * 4)
                    .map_err(|e| gpu_err("dflash split out", e))?;
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("dflash split enc", e))?;
                dflash::encode_draft_attention_bf16(
                    &enc, shape5, &q5_buf, &rk_buf, &rv_buf, &bk5_buf, &bv5_buf, &out5_buf,
                )
                .map_err(|e| gpu_err("dflash split encode", e))?;
                enc.finish().map_err(|e| gpu_err("dflash split fin", e))?;
                let mut got5 = out5_buf
                    .read_f32()
                    .map_err(|e| gpu_err("dflash split rd", e))?;
                let visible = ctx5 + r5;
                let scale5 = 1.0f64 / (hd5 as f64).sqrt();
                let mut want5 = vec![0.0f32; r5 * qh5 * hd5];
                for qi in 0..r5 {
                    let row_limit = if causal { ctx5 + qi + 1 } else { visible };
                    for h in 0..qh5 {
                        let kvh_i = h / repeat5;
                        let qr = &q5_bf16[(qi * qh5 + h) * hd5..(qi * qh5 + h + 1) * hd5];
                        let mut scores = vec![0.0f64; row_limit];
                        let mut m = f64::NEG_INFINITY;
                        for (j, slot) in scores.iter_mut().enumerate().take(row_limit) {
                            let kr = if j < ctx5 {
                                &rk_bf16_f32[(j * kvh5 + kvh_i) * hd5..(j * kvh5 + kvh_i + 1) * hd5]
                            } else {
                                let bj = j - ctx5;
                                &bk5_bf16[(bj * kvh5 + kvh_i) * hd5..(bj * kvh5 + kvh_i + 1) * hd5]
                            };
                            let mut dot = 0.0f64;
                            for d in 0..hd5 {
                                dot += qr[d] as f64 * kr[d] as f64;
                            }
                            let s = dot * scale5;
                            *slot = s;
                            m = m.max(s);
                        }
                        let mut denom = 0.0f64;
                        for s in &mut scores {
                            *s = (*s - m).exp();
                            denom += *s;
                        }
                        let out_row = &mut want5[(qi * qh5 + h) * hd5..(qi * qh5 + h + 1) * hd5];
                        for d in 0..hd5 {
                            let mut acc = 0.0f64;
                            for (j, &p) in scores.iter().enumerate() {
                                let vv = if j < ctx5 {
                                    rv_bf16_f32[(j * kvh5 + kvh_i) * hd5 + d]
                                } else {
                                    bv5_bf16[((j - ctx5) * kvh5 + kvh_i) * hd5 + d]
                                };
                                acc += p * vv as f64;
                            }
                            out_row[d] = (acc / denom) as f32;
                        }
                    }
                }
                let (a5, r5_err) = check_parity(
                    &format!("dflash(draft_attn_split_r{r5}_causal_{causal})"),
                    &want5,
                    &mut got5,
                    5.0e-3,
                    5.0e-3,
                    false,
                )?;
                cases += 1;
                max_abs = max_abs.max(a5);
                max_rel = max_rel.max(r5_err);
                worst_tol_abs = worst_tol_abs.max(5.0e-3);
                worst_tol_rel = worst_tol_rel.max(5.0e-3);
            }
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs,
        max_rel,
        tol_abs: worst_tol_abs,
        tol_rel: worst_tol_rel,
    })
}

// ---------------------------------------------------------------------------
// 9. rmsnorm
// ---------------------------------------------------------------------------

fn verify_rmsnorm(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.0e-3;
    const TOL_REL: f32 = 1.0e-3;
    const EPS: f32 = 1.0e-6;

    let device = open_device(&["rmsnorm"])?;
    let shapes = [(1usize, 5120usize), (16, 5120), (4, 131), (3, 17)];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (idx, &(rows, width)) in shapes.iter().enumerate() {
        let x_vals = prng_f32(rows * width, 1700 + idx as u64, 2.0);
        let w_vals = prng_f32(width, 1800 + width as u64, 2.0);

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_vals))
            .map_err(|e| gpu_err("x_buf", e))?;
        let w_buf = device
            .buffer_from_bytes(&f32_bytes(&w_vals))
            .map_err(|e| gpu_err("w_buf", e))?;
        let out_buf = device
            .buffer(rows * width * 4)
            .map_err(|e| gpu_err("out_buf", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
        encode_rmsnorm(&enc, &x_buf, &w_buf, &out_buf, width, rows, EPS)
            .map_err(|e| gpu_err("encode_rmsnorm", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want = vec![0.0f32; rows * width];
        for r in 0..rows {
            let slice = &x_vals[r * width..(r + 1) * width];
            let sum_sq: f64 = slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let scale = 1.0 / (sum_sq / width as f64 + EPS as f64).sqrt();
            for c in 0..width {
                want[r * width + c] = ((slice[c] as f64) * scale * (w_vals[c] as f64)) as f32;
            }
        }
        let mut got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
        let (a, r) = check_parity(
            &format!("rmsnorm(rows={rows},width={width})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
    }

    Ok(SuiteOutcome::Passed {
        cases: shapes.len(),
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 10. bf16_activations (`q4_matmul_mma_half_wide_bf16`, `q4_matmul_tensor_bf16`, `swiglu_bf16_to_f16`)
// ---------------------------------------------------------------------------

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 {
                -val
            } else {
                val
            }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn verify_bf16_activations(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 2.5e-2;
    const TOL_REL: f32 = 8.0e-2;

    let device = open_device(&[
        "q4_matmul",
        "q4_matmul_mma_half",
        "q4_matmul_narrow",
        Q4_TENSOR_KERNEL,
        Q4_TENSOR_M64_KERNEL,
        Q4_TENSOR_M32_KERNEL,
        Q4_TENSOR_BF16_KERNEL,
        Q4_TENSOR_BF16_M64_KERNEL,
        Q4_TENSOR_BF16_M32_KERNEL,
        "f32_to_f16",
        SWIGLU_F32_TO_F16_KERNEL,
        SWIGLU_BF16_TO_F16_KERNEL,
        F32_TO_I8_G64_KERNEL,
        BF16_TO_I8_G64_KERNEL,
        SWIGLU_F32_TO_I8_G64_KERNEL,
        SWIGLU_BF16_TO_I8_G64_KERNEL,
        MUL_SIGMOID_TO_I8_G64_KERNEL,
        Q4_TENSOR_W4A8_KERNEL,
        Q4_TENSOR_W4A8_BF16_KERNEL,
        Q4_TENSOR_W4A8_M64_KERNEL,
        Q4_TENSOR_W4A8_BF16_M64_KERNEL,
        Q4_TENSOR_W4A8_M32_KERNEL,
        Q4_TENSOR_W4A8_BF16_M32_KERNEL,
    ])?;

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;

    // Case 1: `q4_matmul_mma_half_wide_bf16`
    let (rows, out_features, in_features) = (64usize, 128usize, 256usize);
    let weight = CpuQ4Weight::generate(out_features, in_features, 1901);
    let (packed, scales, biases) = weight
        .upload(&device)
        .map_err(|e| gpu_err("upload weight", e))?;
    let x_vals = prng_f32(rows * in_features, 1902, 1.0);
    let x_buf = device
        .buffer_from_bytes(&f32_bytes(&x_vals))
        .map_err(|e| gpu_err("x_buf", e))?;
    let x_half = device
        .buffer(rows * in_features * 2)
        .map_err(|e| gpu_err("x_half", e))?;
    let out_bf16 = device
        .buffer(rows * out_features * 2)
        .map_err(|e| gpu_err("out_bf16", e))?;
    let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)
        .map_err(|e| gpu_err("HalfMmaMatmulShape", e))?;

    let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
    encode_mma_f32_to_f16(&enc, rows, in_features, &x_buf, &x_half)
        .map_err(|e| gpu_err("encode_mma_f32_to_f16", e))?;
    encode_q4_matmul_mma_half_wide_f16_bf16_out(
        &enc, shape, &x_half, &packed, &scales, &biases, &out_bf16,
    )
    .map_err(|e| gpu_err("encode_q4_matmul_mma_half_wide_f16_bf16_out", e))?;
    enc.finish().map_err(|e| gpu_err("finish", e))?;

    let raw_bytes = out_bf16.read_bytes();
    let mut got: Vec<f32> = raw_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
        .collect();
    let want: Vec<f32> = weight
        .cpu_matmul_f64(&x_vals, rows)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let (a, r) = check_parity(
        "q4_matmul_mma_half_wide_bf16",
        &want,
        &mut got,
        TOL_ABS,
        TOL_REL,
        inject_perturbation,
    )?;
    worst_abs = worst_abs.max(a);
    worst_rel = worst_rel.max(r);
    cases += 1;

    // Case 2: `q4_matmul_tensor_bf16` (Metal 4 devices such as M5)
    if device.supports_tensor_matmul() {
        let padded_rows = rows.div_ceil(Q4_TENSOR_ROWS_PER_GROUP) * Q4_TENSOR_ROWS_PER_GROUP;
        let x_half_padded = device
            .buffer(padded_rows * in_features * 2)
            .map_err(|e| gpu_err("x_half_padded", e))?;
        let out_t = device
            .buffer(rows * out_features * 2)
            .map_err(|e| gpu_err("out_t", e))?;
        let tshape = TensorMatmulShape::new(rows, out_features, in_features)
            .map_err(|e| gpu_err("TensorMatmulShape", e))?;
        let enc = device.encode().map_err(|e| gpu_err("encode tensor", e))?;
        encode_f32_to_f16(&enc, &x_buf, &x_half_padded, rows, in_features)
            .map_err(|e| gpu_err("encode_f32_to_f16", e))?;
        encode_q4_matmul_tensor_f16_bf16_out(
            &enc,
            tshape,
            &x_half_padded,
            &packed,
            &scales,
            &biases,
            &out_t,
        )
        .map_err(|e| gpu_err("encode_q4_matmul_tensor_f16_bf16_out", e))?;
        enc.finish().map_err(|e| gpu_err("finish tensor", e))?;

        let raw_t = out_t.read_bytes();
        let mut got_t: Vec<f32> = raw_t
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect();
        let (at, rt) = check_parity(
            "q4_matmul_tensor_bf16",
            &want,
            &mut got_t,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(at);
        worst_rel = worst_rel.max(rt);
        cases += 1;

        // `q4_matmul_tensor_m32` + `q4_matmul_tensor_bf16_m32` (`M <= 16` and `17 <= M <= 32`)
        for &m32_rows in &[16usize, 29usize] {
            let (m32_out, m32_in) = (131usize, 256usize);
            let m32_weight = CpuQ4Weight::generate(m32_out, m32_in, 1910 + m32_rows as u64);
            let (m32_p, m32_s, m32_b) = m32_weight
                .upload(&device)
                .map_err(|e| gpu_err("m32 upload weight", e))?;
            let m32_x = prng_f32(m32_rows * m32_in, 1920 + m32_rows as u64, 1.0);
            let m32_x_buf = device
                .buffer_from_bytes(&f32_bytes(&m32_x))
                .map_err(|e| gpu_err("m32_x_buf", e))?;
            let m32_half = device
                .buffer(q4_tensor_padded_rows(m32_rows) * m32_in * 2)
                .map_err(|e| gpu_err("m32_half", e))?;
            let m32_out_f32 = device
                .buffer(m32_rows * m32_out * 4)
                .map_err(|e| gpu_err("m32_out_f32", e))?;
            let m32_out_bf16 = device
                .buffer(m32_rows * m32_out * 2)
                .map_err(|e| gpu_err("m32_out_bf16", e))?;
            let m32_shape = TensorMatmulShape::new(m32_rows, m32_out, m32_in)
                .map_err(|e| gpu_err("m32 TensorMatmulShape", e))?;

            let enc = device.encode().map_err(|e| gpu_err("encode m32", e))?;
            encode_f32_to_f16(&enc, &m32_x_buf, &m32_half, m32_rows, m32_in)
                .map_err(|e| gpu_err("m32 f32_to_f16", e))?;
            encode_q4_matmul_tensor_f16(
                &enc,
                m32_shape,
                &m32_half,
                &m32_p,
                &m32_s,
                &m32_b,
                &m32_out_f32,
            )
            .map_err(|e| gpu_err("encode_q4_matmul_tensor_f16 m32", e))?;
            encode_q4_matmul_tensor_f16_bf16_out(
                &enc,
                m32_shape,
                &m32_half,
                &m32_p,
                &m32_s,
                &m32_b,
                &m32_out_bf16,
            )
            .map_err(|e| gpu_err("encode_q4_matmul_tensor_f16_bf16_out m32", e))?;
            enc.finish().map_err(|e| gpu_err("finish m32", e))?;

            let m32_want: Vec<f32> = m32_weight
                .cpu_matmul_f64(&m32_x, m32_rows)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let mut got_f32 = m32_out_f32
                .read_f32()
                .map_err(|e| gpu_err("read m32 f32", e))?;
            let (af, rf) = check_parity(
                &format!("q4_matmul_tensor_m32(M={m32_rows})"),
                &m32_want,
                &mut got_f32,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(af);
            worst_rel = worst_rel.max(rf);
            cases += 1;

            let raw_m32_bf = m32_out_bf16.read_bytes();
            let mut got_bf: Vec<f32> = raw_m32_bf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect();
            let (ab, rb) = check_parity(
                &format!("q4_matmul_tensor_bf16_m32(M={m32_rows})"),
                &m32_want,
                &mut got_bf,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(ab);
            worst_rel = worst_rel.max(rb);
            cases += 1;
        }
    }

    // Case 3: `swiglu_bf16_to_f16` (including zero-padded tail rows & overflow clamping)
    let (s_rows, s_cols, s_padded) = (37usize, 131usize, 64usize);
    let mut gate_f = prng_f32(s_rows * s_cols, 1903, 4.0);
    let mut up_f = prng_f32(s_rows * s_cols, 1904, 4.0);
    // Inject an extreme value to confirm finite FP16 clamping (no Inf/NaN).
    gate_f[0] = 400.0;
    up_f[0] = 400.0;
    let gate_bf: Vec<u16> = gate_f.iter().map(|&v| bf16_bits(v)).collect();
    let up_bf: Vec<u16> = up_f.iter().map(|&v| bf16_bits(v)).collect();
    let gate_buf = device
        .buffer_from_bytes(&u16_bytes(&gate_bf))
        .map_err(|e| gpu_err("gate_buf", e))?;
    let up_buf = device
        .buffer_from_bytes(&u16_bytes(&up_bf))
        .map_err(|e| gpu_err("up_buf", e))?;
    let out_half = device
        .buffer(s_padded * s_cols * 2)
        .map_err(|e| gpu_err("out_half", e))?;
    let enc = device.encode().map_err(|e| gpu_err("encode swiglu", e))?;
    encode_swiglu_bf16_to_f16(
        &enc, s_rows, s_cols, s_padded, &gate_buf, &up_buf, &out_half,
    )
    .map_err(|e| gpu_err("encode_swiglu_bf16_to_f16", e))?;
    enc.finish().map_err(|e| gpu_err("finish swiglu", e))?;

    let raw_s = out_half.read_bytes();
    let mut got_s: Vec<f32> = raw_s
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
        .collect();
    let mut want_s = vec![0.0f32; s_padded * s_cols];
    for i in 0..(s_rows * s_cols) {
        let g = f32::from_bits(u32::from(gate_bf[i]) << 16) as f64;
        let u = f32::from_bits(u32::from(up_bf[i]) << 16) as f64;
        let v = (g / (1.0 + (-g).exp())) * u;
        want_s[i] = (v as f32).clamp(-65504.0, 65504.0);
    }
    let (asw, rsw) = check_parity(
        "swiglu_bf16_to_f16",
        &want_s,
        &mut got_s,
        TOL_ABS,
        TOL_REL,
        false,
    )?;
    worst_abs = worst_abs.max(asw);
    worst_rel = worst_rel.max(rsw);
    cases += 1;

    // Case 4: `swiglu_f32_to_f16` (vectorized float4 -> half4 with tail padding & clamping)
    let gate_f_buf = device
        .buffer_from_bytes(&f32_bytes(&gate_f))
        .map_err(|e| gpu_err("gate_f_buf", e))?;
    let up_f_buf = device
        .buffer_from_bytes(&f32_bytes(&up_f))
        .map_err(|e| gpu_err("up_f_buf", e))?;
    let out_half_f = device
        .buffer(s_padded * s_cols * 2)
        .map_err(|e| gpu_err("out_half_f", e))?;
    let enc = device
        .encode()
        .map_err(|e| gpu_err("encode swiglu f32", e))?;
    encode_swiglu_f32_to_f16(
        &enc,
        s_rows,
        s_cols,
        s_padded,
        &gate_f_buf,
        &up_f_buf,
        &out_half_f,
    )
    .map_err(|e| gpu_err("encode_swiglu_f32_to_f16", e))?;
    enc.finish().map_err(|e| gpu_err("finish swiglu f32", e))?;
    let raw_sf = out_half_f.read_bytes();
    let mut got_sf: Vec<f32> = raw_sf
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
        .collect();
    let mut want_sf = vec![0.0f32; s_padded * s_cols];
    for i in 0..(s_rows * s_cols) {
        let g = gate_f[i] as f64;
        let u = up_f[i] as f64;
        let v = (g / (1.0 + (-g).exp())) * u;
        want_sf[i] = (v as f32).clamp(-65504.0, 65504.0);
    }
    let (asf, rsf) = check_parity(
        "swiglu_f32_to_f16",
        &want_sf,
        &mut got_sf,
        TOL_ABS,
        TOL_REL,
        false,
    )?;
    worst_abs = worst_abs.max(asf);
    worst_rel = worst_rel.max(rsf);
    cases += 1;

    // Cases 5..10: Apple10 Metal 4 W4A8 (`f32_to_i8_g64`, `bf16_to_i8_g64`,
    // `swiglu_f32_to_i8_g64`, `swiglu_bf16_to_i8_g64`, `mul_sigmoid_to_i8_g64`,
    // `q4_matmul_tensor_w4a8`, `q4_matmul_tensor_w4a8_bf16`, `_m64`, and `_m32` tails).
    if device.supports_w4a8_tensor_matmul() {
        for &(w_rows, w_out, w_in) in &[
            (29usize, 131usize, 256usize),
            (45, 193, 256),
            (133, 193, 256),
        ] {
            let w_weight = CpuQ4Weight::generate(w_out, w_in, 1950 + w_rows as u64);
            let (w_packed, w_scales, w_biases) = w_weight
                .upload(&device)
                .map_err(|e| gpu_err("w4a8 upload weight", e))?;
            let wx = prng_f32(w_rows * w_in, 1960 + w_rows as u64, 1.5);
            let wx_buf = device
                .buffer_from_bytes(&f32_bytes(&wx))
                .map_err(|e| gpu_err("wx_buf", e))?;
            let codes = device
                .buffer(w4a8_codes_bytes(w_rows, w_in))
                .map_err(|e| gpu_err("w4a8 codes", e))?;
            let x_sc = device
                .buffer(w4a8_scales_bytes(w_rows, w_in))
                .map_err(|e| gpu_err("w4a8 scales", e))?;
            let out_f32 = device
                .buffer(w_rows * w_out * 4)
                .map_err(|e| gpu_err("w4a8 out_f32", e))?;
            let out_bf = device
                .buffer(w_rows * w_out * 2)
                .map_err(|e| gpu_err("w4a8 out_bf", e))?;
            let w_shape = TensorMatmulShape::new(w_rows, w_out, w_in)
                .map_err(|e| gpu_err("w4a8 shape", e))?;

            let enc = device.encode().map_err(|e| gpu_err("encode w4a8", e))?;
            encode_q4_matmul_tensor_w4a8(
                &enc, w_shape, &wx_buf, &codes, &x_sc, &w_packed, &w_scales, &w_biases, &out_f32,
            )
            .map_err(|e| gpu_err("encode_q4_matmul_tensor_w4a8", e))?;
            encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                &enc, w_shape, &codes, &x_sc, &w_packed, &w_scales, &w_biases, &out_bf,
            )
            .map_err(|e| gpu_err("encode_q4_matmul_tensor_w4a8_i8_bf16_out", e))?;
            enc.finish().map_err(|e| gpu_err("finish w4a8", e))?;

            let w_want: Vec<f32> = w_weight
                .cpu_matmul_f64(&wx, w_rows)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let mut got_w = out_f32.read_f32().map_err(|e| gpu_err("read w4a8", e))?;
            let (aw, rw) = check_parity(
                "q4_matmul_tensor_w4a8",
                &w_want,
                &mut got_w,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(aw);
            worst_rel = worst_rel.max(rw);
            cases += 1;

            let raw_wbf = out_bf.read_bytes();
            let mut got_wbf: Vec<f32> = raw_wbf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect();
            let (awb, rwb) = check_parity(
                "q4_matmul_tensor_w4a8_bf16",
                &w_want,
                &mut got_wbf,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(awb);
            worst_rel = worst_rel.max(rwb);
            cases += 1;
        }

        // Fused `bf16_to_i8_g64`, `swiglu_f32_to_i8_g64`, `swiglu_bf16_to_i8_g64`,
        // and `mul_sigmoid_to_i8_g64` feeding `q4_matmul_tensor_w4a8_i8`.
        let (f_rows, f_out, f_in) = (35usize, 128usize, 128usize);
        let f_weight = CpuQ4Weight::generate(f_out, f_in, 1975);
        let (f_packed, f_scales, f_biases) = f_weight
            .upload(&device)
            .map_err(|e| gpu_err("w4a8 fused weight", e))?;
        let g_f32 = prng_f32(f_rows * f_in, 1976, 2.0);
        let u_f32 = prng_f32(f_rows * f_in, 1977, 2.0);
        let g_bf16: Vec<u16> = g_f32.iter().map(|&v| bf16_bits(v)).collect();
        let u_bf16: Vec<u16> = u_f32.iter().map(|&v| bf16_bits(v)).collect();
        let g_f_buf = device
            .buffer_from_bytes(&f32_bytes(&g_f32))
            .map_err(|e| gpu_err("g_f_buf", e))?;
        let u_f_buf = device
            .buffer_from_bytes(&f32_bytes(&u_f32))
            .map_err(|e| gpu_err("u_f_buf", e))?;
        let g_bf_buf = device
            .buffer_from_bytes(&u16_bytes(&g_bf16))
            .map_err(|e| gpu_err("g_bf_buf", e))?;
        let u_bf_buf = device
            .buffer_from_bytes(&u16_bytes(&u_bf16))
            .map_err(|e| gpu_err("u_bf_buf", e))?;
        let f_codes = device
            .buffer(w4a8_codes_bytes(f_rows, f_in))
            .map_err(|e| gpu_err("f_codes", e))?;
        let f_sc = device
            .buffer(w4a8_scales_bytes(f_rows, f_in))
            .map_err(|e| gpu_err("f_sc", e))?;
        let f_out_buf = device
            .buffer(f_rows * f_out * 4)
            .map_err(|e| gpu_err("f_out_buf", e))?;
        let f_shape =
            TensorMatmulShape::new(f_rows, f_out, f_in).map_err(|e| gpu_err("f_shape", e))?;

        // 1) bf16_to_i8_g64
        let enc = device.encode().map_err(|e| gpu_err("enc bf16_to_i8", e))?;
        encode_bf16_to_i8_g64(&enc, f_rows, f_in, &g_bf_buf, &f_codes, &f_sc)
            .map_err(|e| gpu_err("encode_bf16_to_i8_g64", e))?;
        encode_q4_matmul_tensor_w4a8_i8(
            &enc, f_shape, &f_codes, &f_sc, &f_packed, &f_scales, &f_biases, &f_out_buf,
        )
        .map_err(|e| gpu_err("w4a8 after bf16_to_i8", e))?;
        enc.finish().map_err(|e| gpu_err("finish bf16_to_i8", e))?;
        let g_bf_f32: Vec<f32> = g_bf16
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let want_bf: Vec<f32> = f_weight
            .cpu_matmul_f64(&g_bf_f32, f_rows)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut got_bf = f_out_buf.read_f32().map_err(|e| gpu_err("read bf", e))?;
        let (abf, rbf) = check_parity(
            "bf16_to_i8_g64+w4a8",
            &want_bf,
            &mut got_bf,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(abf);
        worst_rel = worst_rel.max(rbf);
        cases += 1;

        // 2) swiglu_f32_to_i8_g64 + swiglu_bf16_to_i8_g64 + mul_sigmoid_to_i8_g64
        let swiglu_f32_ref: Vec<f32> = g_f32
            .iter()
            .zip(u_f32.iter())
            .map(|(&g, &u)| ((g as f64 / (1.0 + (-g as f64).exp())) * u as f64) as f32)
            .collect();
        let swiglu_bf_ref: Vec<f32> = g_bf16
            .iter()
            .zip(u_bf16.iter())
            .map(|(&gb, &ub)| {
                let g = f32::from_bits(u32::from(gb) << 16) as f64;
                let u = f32::from_bits(u32::from(ub) << 16) as f64;
                ((g / (1.0 + (-g).exp())) * u) as f32
            })
            .collect();
        let mulsig_ref: Vec<f32> = u_f32
            .iter()
            .zip(g_f32.iter())
            .map(|(&p, &g)| ((p as f64) / (1.0 + (-g as f64).exp())) as f32)
            .collect();

        for (label, mode, ref_act) in [
            ("swiglu_f32_to_i8_g64+w4a8", 0u8, &swiglu_f32_ref),
            ("swiglu_bf16_to_i8_g64+w4a8", 1u8, &swiglu_bf_ref),
            ("mul_sigmoid_to_i8_g64+w4a8", 2u8, &mulsig_ref),
        ] {
            let enc = device.encode().map_err(|e| gpu_err(label, e))?;
            match mode {
                0 => encode_swiglu_f32_to_i8_g64(
                    &enc, f_rows, f_in, &g_f_buf, &u_f_buf, &f_codes, &f_sc,
                ),
                1 => encode_swiglu_bf16_to_i8_g64(
                    &enc, f_rows, f_in, &g_bf_buf, &u_bf_buf, &f_codes, &f_sc,
                ),
                _ => encode_mul_sigmoid_to_i8_g64(
                    &enc, f_rows, f_in, &u_f_buf, &g_f_buf, &f_codes, &f_sc,
                ),
            }
            .map_err(|e| gpu_err(label, e))?;
            encode_q4_matmul_tensor_w4a8_i8(
                &enc, f_shape, &f_codes, &f_sc, &f_packed, &f_scales, &f_biases, &f_out_buf,
            )
            .map_err(|e| gpu_err(label, e))?;
            enc.finish().map_err(|e| gpu_err(label, e))?;

            let want_m: Vec<f32> = f_weight
                .cpu_matmul_f64(ref_act, f_rows)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let mut got_m = f_out_buf.read_f32().map_err(|e| gpu_err(label, e))?;
            let (am, rm) = check_parity(label, &want_m, &mut got_m, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(am);
            worst_rel = worst_rel.max(rm);
            cases += 1;
        }

        // Apple10 MXU-repacked W4A8 (`q4_repack_w4a8_mxu_g64`, `rmsnorm_to_i8_g64`,
        // `q4_matmul_w4a8_mxu_{m16,m32,m64}`) across verify and prefill row counts.
        if device.supports_w4a8_mxu() {
            for &(m_rows, m_out, m_in, sched, label) in &[
                (
                    13usize,
                    131usize,
                    256usize,
                    metal::nn::MxuSchedule::M16Sk4,
                    "q4_matmul_w4a8_mxu_m16",
                ),
                (
                    29,
                    193,
                    256,
                    metal::nn::MxuSchedule::M32Sk2,
                    "q4_matmul_w4a8_mxu_m32",
                ),
                (
                    71,
                    193,
                    256,
                    metal::nn::MxuSchedule::M64,
                    "q4_matmul_w4a8_mxu_m64",
                ),
            ] {
                let m_weight = CpuQ4Weight::generate(m_out, m_in, 2950 + m_rows as u64);
                let (m_packed, m_scales, m_biases) = m_weight
                    .upload(&device)
                    .map_err(|e| gpu_err("mxu upload weight", e))?;
                let mxu_w = metal::nn::repack_q4_slices_to_mxu(
                    &device,
                    m_in,
                    metal::nn::MxuGroupSize::G64,
                    &[(m_out, &m_packed, &m_scales, &m_biases)],
                )
                .map_err(|e| gpu_err("mxu repack", e))?;
                let mx = prng_f32(m_rows * m_in, 2960 + m_rows as u64, 1.5);
                let mx_buf = device
                    .buffer_from_bytes(&f32_bytes(&mx))
                    .map_err(|e| gpu_err("mx_buf", e))?;
                let m_codes = device
                    .buffer(w4a8_codes_bytes(m_rows, m_in))
                    .map_err(|e| gpu_err("mxu codes", e))?;
                let m_sc = device
                    .buffer(w4a8_scales_bytes(m_rows, m_in))
                    .map_err(|e| gpu_err("mxu scales", e))?;
                let m_out_buf = device
                    .buffer(m_rows * m_out * 4)
                    .map_err(|e| gpu_err("mxu out", e))?;

                let enc = device.encode().map_err(|e| gpu_err("encode mxu", e))?;
                metal::nn::encode_f32_to_i8_g64(&enc, m_rows, m_in, &mx_buf, &m_codes, &m_sc)
                    .map_err(|e| gpu_err("mxu f32_to_i8", e))?;
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    &enc,
                    m_rows,
                    m_in,
                    &m_codes,
                    &m_sc,
                    &mxu_w,
                    &m_out_buf,
                    m_out,
                    None,
                    metal::nn::MxuEpilogue::F32,
                    sched,
                )
                .map_err(|e| gpu_err(label, e))?;
                enc.finish().map_err(|e| gpu_err("finish mxu", e))?;

                let m_want: Vec<f32> = m_weight
                    .cpu_matmul_f64(&mx, m_rows)
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                let mut got_mxu = m_out_buf.read_f32().map_err(|e| gpu_err(label, e))?;
                let (amx, rmx) = check_parity(
                    label,
                    &m_want,
                    &mut got_mxu,
                    TOL_ABS,
                    TOL_REL,
                    inject_perturbation && m_rows == 13,
                )?;
                worst_abs = worst_abs.max(amx);
                worst_rel = worst_rel.max(rmx);
                cases += 1;
            }
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 11. q5_affine (`q5_matmul_row`, `q5_matmul_mma`, `embed_gather_q5`)
// ---------------------------------------------------------------------------

fn pack_q5_words(values: &[u8]) -> Vec<u32> {
    let mut bytes = Vec::with_capacity(values.len() * 5 / 8);
    for chunk in values.as_chunks::<8>().0 {
        let q0 = chunk[0] & 0x1F;
        let q1 = chunk[1] & 0x1F;
        let q2 = chunk[2] & 0x1F;
        let q3 = chunk[3] & 0x1F;
        let q4 = chunk[4] & 0x1F;
        let q5 = chunk[5] & 0x1F;
        let q6 = chunk[6] & 0x1F;
        let q7 = chunk[7] & 0x1F;
        bytes.push(q0 | ((q1 & 0x07) << 5));
        bytes.push((q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7));
        bytes.push((q3 >> 1) | ((q4 & 0x0F) << 4));
        bytes.push((q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6));
        bytes.push((q6 >> 2) | (q7 << 3));
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn verify_q5_affine(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 2.0e-2;
    const TOL_REL: f32 = 5.0e-3;
    let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let device = open_device(&[
        Q5_ROW_KERNEL,
        Q5_SKINNY_KERNEL,
        Q5_MMA_KERNEL,
        EMBED_GATHER_Q5_KERNEL,
    ])?;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut cases = 0usize;

    let shapes: &[(&str, usize, usize, usize, u8)] = &[
        ("q5_row_decode", 1, 131, 256, 0),
        ("q5_row_decode_wide", 1, 1027, 512, 0),
        ("q5_row_multi", 5, 260, 192, 0),
        ("q5_skinny_unaligned", 5, 260, 192, 1),
        ("q5_skinny_m8_wide", 8, 1027, 512, 1),
        ("q5_mma_unaligned", 19, 131, 256, 2),
        ("q5_mma_aligned", 64, 128, 128, 2),
    ];

    for (idx, &(label, rows, out_features, in_features, mode)) in shapes.iter().enumerate() {
        let groups = in_features / 64;
        let mut codes = vec![0u8; out_features * in_features];
        let mut rng =
            0x517C_C1B7_2722_0A95u64 ^ (idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for c in &mut codes {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *c = ((rng >> 33) as u8) & 0x1F;
        }
        let packed_words = pack_q5_words(&codes);
        let scales_f32 = prng_f32(out_features * groups, 5100 + idx as u64, 0.08);
        let biases_f32 = prng_f32(out_features * groups, 5200 + idx as u64, 0.25);
        let scales_u16: Vec<u16> = scales_f32
            .iter()
            .map(|&v| bf16_bits(v.abs() + 0.01))
            .collect();
        let biases_u16: Vec<u16> = biases_f32.iter().map(|&v| bf16_bits(v)).collect();
        let x = prng_f32(rows * in_features, 5300 + idx as u64, 1.0);

        let mut expected = vec![0.0f32; rows * out_features];
        for r in 0..rows {
            for o in 0..out_features {
                let mut acc = 0.0f64;
                for g in 0..groups {
                    let s = bf16_val(scales_u16[o * groups + g]) as f64;
                    let b = bf16_val(biases_u16[o * groups + g]) as f64;
                    for k in 0..64 {
                        let col = g * 64 + k;
                        let w = (codes[o * in_features + col] as f64) * s + b;
                        acc += w * (x[r * in_features + col] as f64);
                    }
                }
                expected[r * out_features + o] = acc as f32;
            }
        }

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| format!("{label} x_buf: {e}"))?;
        let p_buf = device
            .buffer_from_bytes(&u32_bytes(&packed_words))
            .map_err(|e| format!("{label} p_buf: {e}"))?;
        let s_buf = device
            .buffer_from_bytes(&u16_bytes(&scales_u16))
            .map_err(|e| format!("{label} s_buf: {e}"))?;
        let b_buf = device
            .buffer_from_bytes(&u16_bytes(&biases_u16))
            .map_err(|e| format!("{label} b_buf: {e}"))?;
        let out_buf = device
            .buffer(rows * out_features * 4)
            .map_err(|e| format!("{label} out_buf: {e}"))?;

        let enc = device.encode().map_err(|e| format!("{label} enc: {e}"))?;
        match mode {
            2 => encode_q5_matmul_mma(
                &enc,
                rows,
                out_features,
                in_features,
                [&x_buf, &p_buf, &s_buf, &b_buf, &out_buf],
            )
            .map_err(|e| format!("{label} encode_mma: {e}"))?,
            1 => encode_q5_matmul_skinny(
                &enc,
                rows,
                out_features,
                in_features,
                [&x_buf, &p_buf, &s_buf, &b_buf, &out_buf],
            )
            .map_err(|e| format!("{label} encode_skinny: {e}"))?,
            _ => encode_q5_matmul_row(
                &enc,
                rows,
                out_features,
                in_features,
                [&x_buf, &p_buf, &s_buf, &b_buf, &out_buf],
            )
            .map_err(|e| format!("{label} encode_row: {e}"))?,
        }
        enc.finish().map_err(|e| format!("{label} finish: {e}"))?;
        let mut got = out_buf
            .read_f32()
            .map_err(|e| format!("{label} read_f32: {e}"))?;
        let (a, r) = check_parity(
            label,
            &expected,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && idx == 0,
        )?;
        max_abs = max_abs.max(a);
        max_rel = max_rel.max(r);
        cases += 1;
    }

    // Also verify `embed_gather_q5` against the exact CPU reference.
    let (vocab, hidden, count) = (17usize, 192usize, 4usize);
    let groups = hidden / 64;
    let mut codes = vec![0u8; vocab * hidden];
    for (i, c) in codes.iter_mut().enumerate() {
        *c = ((i * 7 + 3) % 32) as u8;
    }
    let packed_words = pack_q5_words(&codes);
    let scales_u16: Vec<u16> = prng_f32(vocab * groups, 5401, 0.08)
        .into_iter()
        .map(|v| bf16_bits(v.abs() + 0.02))
        .collect();
    let biases_u16: Vec<u16> = prng_f32(vocab * groups, 5402, 0.25)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let tokens: Vec<u32> = vec![0, 5, 16, 3];
    let mut expected = vec![0.0f32; count * hidden];
    for (t, &tok) in tokens.iter().enumerate() {
        let row = tok as usize;
        for h in 0..hidden {
            let s = bf16_val(scales_u16[row * groups + h / 64]);
            let b = bf16_val(biases_u16[row * groups + h / 64]);
            expected[t * hidden + h] = (codes[row * hidden + h] as f32) * s + b;
        }
    }
    let p_buf = device
        .buffer_from_bytes(&u32_bytes(&packed_words))
        .map_err(|e| format!("embed_q5 p_buf: {e}"))?;
    let s_buf = device
        .buffer_from_bytes(&u16_bytes(&scales_u16))
        .map_err(|e| format!("embed_q5 s_buf: {e}"))?;
    let b_buf = device
        .buffer_from_bytes(&u16_bytes(&biases_u16))
        .map_err(|e| format!("embed_q5 b_buf: {e}"))?;
    let tok_buf = device
        .buffer_from_bytes(&u32_bytes(&tokens))
        .map_err(|e| format!("embed_q5 tok_buf: {e}"))?;
    let out_buf = device
        .buffer(count * hidden * 4)
        .map_err(|e| format!("embed_q5 out_buf: {e}"))?;
    let enc = device.encode().map_err(|e| format!("embed_q5 enc: {e}"))?;
    encode_embed_gather_q5(
        &enc, count, vocab, hidden, &p_buf, &s_buf, &b_buf, &tok_buf, &out_buf,
    )
    .map_err(|e| format!("embed_q5 encode: {e}"))?;
    enc.finish().map_err(|e| format!("embed_q5 finish: {e}"))?;
    let mut got = out_buf
        .read_f32()
        .map_err(|e| format!("embed_q5 read_f32: {e}"))?;
    let (a, r) = check_parity(
        "embed_gather_q5",
        &expected,
        &mut got,
        1.0e-5,
        1.0e-5,
        false,
    )?;
    max_abs = max_abs.max(a);
    max_rel = max_rel.max(r);
    cases += 1;

    // On Apple10 TensorOps, also verify centered `q5_matmul_tensor_w5a8{,_bf16,_m64,_bf16_m64}`
    // starting with the 32x32x64 one-hot identity lane bijection probe.
    if HardwareTier::from_device(&device) == HardwareTier::TensorOps {
        let w5a8_dev = open_device(&[
            F32_TO_I8_G64_KERNEL,
            Q5_REPACK_PLANAR_G64_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_M64_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
        ])?;
        let layout64 = planar_q5_layout(64, 64).map_err(|e| format!("q5_planar layout64: {e}"))?;
        if layout64.total_bytes != 2816 {
            return Err(format!(
                "q5_planar layout expected 2816 B (0.0% bloat), got {}",
                layout64.total_bytes
            ));
        }
        // 1. 32x32x64 one-hot lane bijection probe across both K halves.
        for half_idx in 0..2usize {
            let (rows, out_f, in_f) = (32usize, 32usize, 64usize);
            let mut x_hot = vec![0.0f32; rows * in_f];
            for r in 0..rows {
                x_hot[r * in_f + half_idx * 32 + r] = 1.0f32;
            }
            let mut q_codes = vec![0u8; out_f * in_f];
            let mut s_u16 = vec![0u16; out_f];
            let mut b_u16 = vec![0u16; out_f];
            for o in 0..out_f {
                for k in 0..in_f {
                    q_codes[o * in_f + k] = ((o * 7 + k * 3 + 5) % 32) as u8;
                }
                s_u16[o] = bf16_bits(0.25 + 0.015625 * (o as f32));
                b_u16[o] = bf16_bits(-0.5 + 0.03125 * ((o % 16) as f32));
            }
            let packed_words = pack_q5_words(&q_codes);
            let x_buf = w5a8_dev
                .buffer_from_bytes(&f32_bytes(&x_hot))
                .map_err(|e| format!("q5_w5a8 bijection x_buf: {e}"))?;
            let p_buf = w5a8_dev
                .buffer_from_bytes(&u32_bytes(&packed_words))
                .map_err(|e| format!("q5_w5a8 bijection p_buf: {e}"))?;
            let s_buf = w5a8_dev
                .buffer_from_bytes(&u16_bytes(&s_u16))
                .map_err(|e| format!("q5_w5a8 bijection s_buf: {e}"))?;
            let b_buf = w5a8_dev
                .buffer_from_bytes(&u16_bytes(&b_u16))
                .map_err(|e| format!("q5_w5a8 bijection b_buf: {e}"))?;
            let c_buf = w5a8_dev
                .buffer(w4a8_codes_bytes(rows, in_f))
                .map_err(|e| format!("q5_w5a8 bijection c_buf: {e}"))?;
            let xs_buf = w5a8_dev
                .buffer(w4a8_scales_bytes(rows, in_f))
                .map_err(|e| format!("q5_w5a8 bijection xs_buf: {e}"))?;
            let out_buf = w5a8_dev
                .buffer(rows * out_f * 4)
                .map_err(|e| format!("q5_w5a8 bijection out_buf: {e}"))?;

            let x_act = F32Act::new(x_buf, rows, in_f)
                .map_err(|e| format!("q5_w5a8 bijection act: {e}"))?;
            let enc = w5a8_dev
                .encode()
                .map_err(|e| format!("q5_w5a8 bijection enc: {e}"))?;
            let w4a8_act =
                metal::nn::quant_tensor::encode_f32_to_i8_g64_typed(&enc, &x_act, &c_buf, &xs_buf)
                    .map_err(|e| format!("q5_w5a8 bijection quant: {e}"))?;
            encode_q5_matmul_tensor_w5a8_typed(
                &enc, &w4a8_act, out_f, in_f, &p_buf, &s_buf, &b_buf, &out_buf, false,
            )
            .map_err(|e| format!("q5_w5a8 bijection matmul: {e}"))?;
            enc.finish()
                .map_err(|e| format!("q5_w5a8 bijection finish: {e}"))?;

            let mut expected_hot = vec![0.0f32; rows * out_f];
            for r in 0..rows {
                let k_hot = half_idx * 32 + r;
                for o in 0..out_f {
                    expected_hot[r * out_f + o] = bf16_val(s_u16[o])
                        * f32::from(q_codes[o * in_f + k_hot])
                        + bf16_val(b_u16[o]);
                }
            }
            let mut got_hot = out_buf
                .read_f32()
                .map_err(|e| format!("q5_w5a8 bijection read: {e}"))?;
            let (a, r) = check_parity(
                &format!("q5_matmul_tensor_w5a8_bijection_half{half_idx}"),
                &expected_hot,
                &mut got_hot,
                1.0e-4,
                1.0e-5,
                false,
            )?;
            max_abs = max_abs.max(a);
            max_rel = max_rel.max(r);
            cases += 1;

            // Verify PlanarQ5 bijection on the exact same 32x32x64 one-hot fixture.
            let planar_hot =
                repack_q5_to_planar(&w5a8_dev, out_f, in_f, 64, &p_buf, &s_buf, &b_buf)
                    .map_err(|e| format!("q5_planar bijection repack: {e}"))?;
            let out_planar_hot = w5a8_dev
                .buffer(rows * out_f * 4)
                .map_err(|e| format!("q5_planar bijection out_buf: {e}"))?;
            let x_act2 = F32Act::new(
                w5a8_dev
                    .buffer_from_bytes(&f32_bytes(&x_hot))
                    .map_err(|e| format!("q5_planar bijection x_buf2: {e}"))?,
                rows,
                in_f,
            )
            .map_err(|e| format!("q5_planar bijection act: {e}"))?;
            let enc2 = w5a8_dev
                .encode()
                .map_err(|e| format!("q5_planar bijection enc: {e}"))?;
            let w4a8_2 = metal::nn::quant_tensor::encode_f32_to_i8_g64_typed(
                &enc2, &x_act2, &c_buf, &xs_buf,
            )
            .map_err(|e| format!("q5_planar bijection quant: {e}"))?;
            encode_q5_planar_matmul_tensor_w5a8_typed(
                &enc2,
                &w4a8_2,
                &planar_hot,
                &out_planar_hot,
                0,
                false,
            )
            .map_err(|e| format!("q5_planar bijection matmul: {e}"))?;
            enc2.finish()
                .map_err(|e| format!("q5_planar bijection finish: {e}"))?;
            let mut got_planar_hot = out_planar_hot
                .read_f32()
                .map_err(|e| format!("q5_planar bijection read: {e}"))?;
            let (ap, rp) = check_parity(
                &format!("q5_planar_matmul_tensor_w5a8_bijection_half{half_idx}"),
                &expected_hot,
                &mut got_planar_hot,
                1.0e-4,
                1.0e-5,
                false,
            )?;
            max_abs = max_abs.max(ap);
            max_rel = max_rel.max(rp);
            cases += 1;
        }

        // 2. Canonical and unaligned m64/m128 F32/BF16 shapes vs exact quantized W5A8 CPU reference.
        for &(label, rows, out_f, in_f, bf16_out) in &[
            ("q5_w5a8_m64_f32", 48usize, 96usize, 192usize, false),
            ("q5_w5a8_m64_bf16", 64, 96, 128, true),
            ("q5_w5a8_m128_f32", 131, 130, 256, false),
            ("q5_w5a8_m128_bf16", 129, 160, 128, true),
        ] {
            let groups = in_f / 64;
            let mut q_codes = vec![0u8; out_f * in_f];
            let mut rng = 0x1357_9BDF_2468_ACE0u64 ^ (rows as u64);
            for c in &mut q_codes {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *c = ((rng >> 33) as u8) & 0x1F;
            }
            let packed_words = pack_q5_words(&q_codes);
            let s_u16: Vec<u16> = prng_f32(out_f * groups, 5500 + rows as u64, 0.04)
                .into_iter()
                .map(|v| bf16_bits(v.abs() + 0.01))
                .collect();
            let b_u16: Vec<u16> = prng_f32(out_f * groups, 5600 + rows as u64, 0.20)
                .into_iter()
                .map(bf16_bits)
                .collect();
            let x = prng_f32(rows * in_f, 5700 + rows as u64, 0.8);

            let x_buf = w5a8_dev
                .buffer_from_bytes(&f32_bytes(&x))
                .map_err(|e| format!("{label} x_buf: {e}"))?;
            let p_buf = w5a8_dev
                .buffer_from_bytes(&u32_bytes(&packed_words))
                .map_err(|e| format!("{label} p_buf: {e}"))?;
            let s_buf = w5a8_dev
                .buffer_from_bytes(&u16_bytes(&s_u16))
                .map_err(|e| format!("{label} s_buf: {e}"))?;
            let b_buf = w5a8_dev
                .buffer_from_bytes(&u16_bytes(&b_u16))
                .map_err(|e| format!("{label} b_buf: {e}"))?;
            let c_buf = w5a8_dev
                .buffer(w4a8_codes_bytes(rows, in_f))
                .map_err(|e| format!("{label} c_buf: {e}"))?;
            let xs_buf = w5a8_dev
                .buffer(w4a8_scales_bytes(rows, in_f))
                .map_err(|e| format!("{label} xs_buf: {e}"))?;
            let out_buf = w5a8_dev
                .buffer(rows * out_f * if bf16_out { 2 } else { 4 })
                .map_err(|e| format!("{label} out_buf: {e}"))?;

            let x_act = F32Act::new(x_buf, rows, in_f).map_err(|e| format!("{label} act: {e}"))?;
            let enc = w5a8_dev.encode().map_err(|e| format!("{label} enc: {e}"))?;
            let w4a8_act =
                metal::nn::quant_tensor::encode_f32_to_i8_g64_typed(&enc, &x_act, &c_buf, &xs_buf)
                    .map_err(|e| format!("{label} quant: {e}"))?;
            encode_q5_matmul_tensor_w5a8_typed(
                &enc, &w4a8_act, out_f, in_f, &p_buf, &s_buf, &b_buf, &out_buf, bf16_out,
            )
            .map_err(|e| format!("{label} matmul: {e}"))?;
            enc.finish().map_err(|e| format!("{label} finish: {e}"))?;

            let x_codes_bytes = c_buf.read_bytes();
            let x_scales_f32 = xs_buf
                .read_f32()
                .map_err(|e| format!("{label} read scales: {e}"))?;
            let storage_rows = w4a8_act.storage_rows();
            let mut expected_w5a8 = vec![0.0f32; rows * out_f];
            for r in 0..rows {
                for o in 0..out_f {
                    let mut acc = 0.0f64;
                    for g in 0..groups {
                        let sx = f64::from(x_scales_f32[(g * storage_rows + r) * 2]);
                        let sum_x = f64::from(x_scales_f32[(g * storage_rows + r) * 2 + 1]);
                        let sw = f64::from(bf16_val(s_u16[o * groups + g]));
                        let bw_adj = f64::from(bf16_val(b_u16[o * groups + g])) + 16.0 * sw;
                        let mut dot_i32 = 0i32;
                        for k in 0..64 {
                            let col = g * 64 + k;
                            // `nn_w4a8_quantize_group64` stores each 8-element block as
                            // `[q0, q2, q4, q6, q1, q3, q5, q7]` for Metal 4 int8 matmul2d.
                            let swizzled_col = g * 64 + (k & !7) + ((k & 1) << 2) + ((k & 7) >> 1);
                            let xq = i32::from(x_codes_bytes[r * in_f + swizzled_col] as i8);
                            let wq = i32::from(q_codes[o * in_f + col]) - 16;
                            dot_i32 += xq * wq;
                        }
                        acc += f64::from(dot_i32) * (sx * sw) + bw_adj * sum_x;
                    }
                    expected_w5a8[r * out_f + o] = if bf16_out {
                        bf16_val(bf16_bits(acc as f32))
                    } else {
                        acc as f32
                    };
                }
            }
            let mut got = if bf16_out {
                out_buf
                    .read_bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_val(u16::from_le_bytes(c)))
                    .collect()
            } else {
                out_buf
                    .read_f32()
                    .map_err(|e| format!("{label} read_f32: {e}"))?
            };
            let (t_abs, t_rel) = if bf16_out {
                (5.0e-2f32, 1.0e-2f32)
            } else {
                (1.0e-3f32, 5.0e-4f32)
            };
            let (a, r) = check_parity(label, &expected_w5a8, &mut got, t_abs, t_rel, false)?;
            max_abs = max_abs.max(a);
            max_rel = max_rel.max(r);
            cases += 1;

            // Verify PlanarQ5 on the exact same tensor and quantized activations.
            let planar = repack_q5_to_planar(&w5a8_dev, out_f, in_f, 64, &p_buf, &s_buf, &b_buf)
                .map_err(|e| format!("{label} planar repack: {e}"))?;
            let out_planar = w5a8_dev
                .buffer(rows * out_f * if bf16_out { 2 } else { 4 })
                .map_err(|e| format!("{label} planar out_buf: {e}"))?;
            let x_act_p = F32Act::new(
                w5a8_dev
                    .buffer_from_bytes(&f32_bytes(&x))
                    .map_err(|e| format!("{label} planar x_buf: {e}"))?,
                rows,
                in_f,
            )
            .map_err(|e| format!("{label} planar act: {e}"))?;
            let enc_p = w5a8_dev
                .encode()
                .map_err(|e| format!("{label} planar enc: {e}"))?;
            let w4a8_p = metal::nn::quant_tensor::encode_f32_to_i8_g64_typed(
                &enc_p, &x_act_p, &c_buf, &xs_buf,
            )
            .map_err(|e| format!("{label} planar quant: {e}"))?;
            encode_q5_planar_matmul_tensor_w5a8_typed(
                &enc_p,
                &w4a8_p,
                &planar,
                &out_planar,
                0,
                bf16_out,
            )
            .map_err(|e| format!("{label} planar matmul: {e}"))?;
            enc_p
                .finish()
                .map_err(|e| format!("{label} planar finish: {e}"))?;
            let mut got_planar = if bf16_out {
                out_planar
                    .read_bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_val(u16::from_le_bytes(c)))
                    .collect()
            } else {
                out_planar
                    .read_f32()
                    .map_err(|e| format!("{label} planar read_f32: {e}"))?
            };
            let planar_label = format!("planar_{label}");
            let (ap, rp) = check_parity(
                &planar_label,
                &expected_w5a8,
                &mut got_planar,
                t_abs,
                t_rel,
                false,
            )?;
            max_abs = max_abs.max(ap);
            max_rel = max_rel.max(rp);
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs,
        max_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 12. q6_q8_affine (`q6_matmul*`, `q8_matmul*`, `embed_gather_q6/q8/bf16`,
//     plus Apple8 `q8_dequant_f16_tiled` & `q8_matmul_mma_half_wide{,_bf16}`)
// ---------------------------------------------------------------------------

fn f32_to_f16_bits_exact_verify(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let sig = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let halfway = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut sub = sig >> shift;
        if rem > halfway || (rem == halfway && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let rem = mant & 0x1FFF;
    let mut h_mant = (mant >> 13) as u16;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
    }
    sign | (h_exp + h_mant)
}

fn f16_bits_to_f32_verify(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = i32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let v = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        f32::NAN
    } else {
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits((sign << 31) | f_exp | (mant << 13))
    }
}

fn verify_q6_q8_affine_suite(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    let outcome = metal::validation::q6_q8_affine::verify_q6_q8_affine(inject_perturbation)?;
    let mut cases = outcome.cases;
    let mut max_abs = outcome.max_abs;
    let mut max_rel = outcome.max_rel;
    let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);

    let dev = open_device(&[
        MMA_F32_TO_F16_KERNEL,
        Q8_DEQUANT_F16_TILED_KERNEL,
        F16_MATMUL_MMA_TILED_KERNEL,
        F16_MATMUL_MMA_TILED_BF16_KERNEL,
        Q8_HALF_MMA_WIDE_KERNEL,
        Q8_HALF_MMA_WIDE_BF16_KERNEL,
    ])?;

    // 1. Exact 0.0-ULP bitwise parity of `q8_dequant_f16_tiled` vs FP32 fma -> f16.
    {
        let (out_f, in_f) = (128usize, 128usize);
        let groups = in_f / 64;
        let packed_bytes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();
        let s_u16: Vec<u16> = prng_f32(out_f * groups, 6101, 0.04)
            .into_iter()
            .map(|v| bf16_bits(v.abs() + 0.005))
            .collect();
        let b_u16: Vec<u16> = prng_f32(out_f * groups, 6102, 0.5)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let p_buf = dev
            .buffer_from_bytes(&packed_bytes)
            .map_err(|e| format!("q8_dequant p_buf: {e}"))?;
        let s_buf = dev
            .buffer_from_bytes(&u16_bytes(&s_u16))
            .map_err(|e| format!("q8_dequant s_buf: {e}"))?;
        let b_buf = dev
            .buffer_from_bytes(&u16_bytes(&b_u16))
            .map_err(|e| format!("q8_dequant b_buf: {e}"))?;
        let tiled_buf = dev
            .buffer(out_f * in_f * 2)
            .map_err(|e| format!("q8_dequant tiled_buf: {e}"))?;
        let enc = dev.encode().map_err(|e| format!("q8_dequant enc: {e}"))?;
        encode_q8_dequant_f16_tiled(&enc, out_f, in_f, &p_buf, &s_buf, &b_buf, &tiled_buf)
            .map_err(|e| format!("q8_dequant encode: {e}"))?;
        enc.finish()
            .map_err(|e| format!("q8_dequant finish: {e}"))?;

        let got_u16: Vec<u16> = tiled_buf
            .read_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        for col_tile in 0..(out_f / 64) {
            for k in 0..in_f {
                let g = k / 64;
                for c_in in 0..64 {
                    let col = col_tile * 64 + c_in;
                    let expected_bits = f32_to_f16_bits_exact_verify(
                        f32::from(packed_bytes[col * in_f + k]).mul_add(
                            bf16_val(s_u16[col * groups + g]),
                            bf16_val(b_u16[col * groups + g]),
                        ),
                    );
                    let idx = (col_tile * in_f + k) * 64 + c_in;
                    if got_u16[idx] != expected_bits {
                        return Err(format!(
                            "q8_dequant_f16_tiled 0-ULP mismatch at col={col} k={k}: got=0x{:04x} expected=0x{:04x}",
                            got_u16[idx], expected_bits
                        ));
                    }
                }
            }
        }
        cases += 1;
    }

    // 2. End-to-end `q8_matmul_mma_half_wide{,_bf16}` and tiled `f16_matmul_mma_tiled{,_bf16}`.
    for &(label, rows, out_f, in_f, use_tiled, bf16_out) in &[
        (
            "q8_half_wide_f32",
            64usize,
            128usize,
            128usize,
            false,
            false,
        ),
        ("q8_half_wide_narrow_n", 127, 48, 128, false, false),
        ("q8_half_wide_bf16", 127, 128, 128, false, true),
        ("q8_tiled_f32", 320, 128, 128, true, false),
        ("q8_tiled_bf16", 325, 128, 128, true, true),
    ] {
        let groups = in_f / 64;
        let x = prng_f32(rows * in_f, 6200 + rows as u64, 0.5);
        let packed_bytes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 37 + rows * 13) & 0xFF) as u8)
            .collect();
        let s_u16: Vec<u16> = prng_f32(out_f * groups, 6300 + rows as u64, 0.008)
            .into_iter()
            .map(|v| bf16_bits(v.abs() + 0.002))
            .collect();
        let b_u16: Vec<u16> = prng_f32(out_f * groups, 6400 + rows as u64, 0.25)
            .into_iter()
            .map(bf16_bits)
            .collect();

        let x_buf = dev
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| format!("{label} x_buf: {e}"))?;
        let x_half = dev
            .buffer(rows * in_f * 2)
            .map_err(|e| format!("{label} x_half: {e}"))?;
        let p_buf = dev
            .buffer_from_bytes(&packed_bytes)
            .map_err(|e| format!("{label} p_buf: {e}"))?;
        let s_buf = dev
            .buffer_from_bytes(&u16_bytes(&s_u16))
            .map_err(|e| format!("{label} s_buf: {e}"))?;
        let b_buf = dev
            .buffer_from_bytes(&u16_bytes(&b_u16))
            .map_err(|e| format!("{label} b_buf: {e}"))?;
        let out_buf = dev
            .buffer(rows * out_f * if bf16_out { 2 } else { 4 })
            .map_err(|e| format!("{label} out_buf: {e}"))?;
        let shape = HalfMmaMatmulShape::new(rows, out_f, in_f)
            .map_err(|e| format!("{label} shape: {e}"))?;

        let enc = dev.encode().map_err(|e| format!("{label} enc: {e}"))?;
        encode_mma_f32_to_f16(&enc, rows, in_f, &x_buf, &x_half)
            .map_err(|e| format!("{label} f32_to_f16: {e}"))?;
        if use_tiled {
            let w_tiled = dev
                .buffer(out_f * in_f * 2)
                .map_err(|e| format!("{label} w_tiled: {e}"))?;
            if bf16_out {
                encode_q8_matmul_mma_half_wide_tiled_f16_bf16_out(
                    &enc, shape, &x_half, &w_tiled, &p_buf, &s_buf, &b_buf, &out_buf,
                )
            } else {
                encode_q8_matmul_mma_half_wide_tiled_f16(
                    &enc, shape, &x_half, &w_tiled, &p_buf, &s_buf, &b_buf, &out_buf,
                )
            }
            .map_err(|e| format!("{label} tiled: {e}"))?;
        } else if bf16_out {
            encode_q8_matmul_mma_half_wide_f16_bf16_out(
                &enc, shape, &x_half, &p_buf, &s_buf, &b_buf, &out_buf,
            )
            .map_err(|e| format!("{label} wide_bf16: {e}"))?;
        } else {
            encode_q8_matmul_mma_half_wide_f16(
                &enc, shape, &x_half, &p_buf, &s_buf, &b_buf, &out_buf,
            )
            .map_err(|e| format!("{label} wide: {e}"))?;
        }
        enc.finish().map_err(|e| format!("{label} finish: {e}"))?;

        let mut expected = vec![0.0f32; rows * out_f];
        for r in 0..rows {
            for o in 0..out_f {
                let mut acc = 0.0f64;
                for g in 0..groups {
                    let s = bf16_val(s_u16[o * groups + g]);
                    let b = bf16_val(b_u16[o * groups + g]);
                    for k_off in 0..64 {
                        let k = g * 64 + k_off;
                        let xh =
                            f16_bits_to_f32_verify(f32_to_f16_bits_exact_verify(x[r * in_f + k]));
                        let wh = f16_bits_to_f32_verify(f32_to_f16_bits_exact_verify(
                            f32::from(packed_bytes[o * in_f + k]).mul_add(s, b),
                        ));
                        acc += f64::from(xh) * f64::from(wh);
                    }
                }
                expected[r * out_f + o] = if bf16_out {
                    bf16_val(bf16_bits(acc as f32))
                } else {
                    acc as f32
                };
            }
        }
        let mut got = if bf16_out {
            out_buf
                .read_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_val(u16::from_le_bytes(c)))
                .collect()
        } else {
            out_buf
                .read_f32()
                .map_err(|e| format!("{label} read_f32: {e}"))?
        };
        let (t_abs, t_rel) = if bf16_out {
            (4.0e-2f32, 1.0e-2f32)
        } else {
            (2.0e-3f32, 1.0e-3f32)
        };
        let (a, r) = check_parity(label, &expected, &mut got, t_abs, t_rel, false)?;
        max_abs = max_abs.max(a);
        max_rel = max_rel.max(r);
        cases += 1;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs,
        max_rel,
        tol_abs: outcome.tol_abs,
        tol_rel: outcome.tol_rel,
    })
}

// ---------------------------------------------------------------------------
// 13. linear_matrix (unified LINEAR_DISPATCH_TABLE × EMBED_DISPATCH_TABLE gate)
// ---------------------------------------------------------------------------

fn fwht32_block_f64(data: &mut [f64]) {
    let inv_sqrt32 = 1.0f64 / (32.0f64).sqrt();
    for chunk in data.as_chunks_mut::<32>().0 {
        let mut stride = 1usize;
        while stride < 32 {
            let step = stride * 2;
            for base in (0..32).step_by(step) {
                for i in 0..stride {
                    let a = chunk[base + i];
                    let b = chunk[base + i + stride];
                    chunk[base + i] = a + b;
                    chunk[base + i + stride] = a - b;
                }
            }
            stride = step;
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt32;
        }
    }
}

fn verify_linear_matrix(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    use metal::nn::{
        encode_embed_gather, encode_linear_typed, pack_fwht32_signs, required_embed_kernels,
        required_linear_kernels, skinny_row_sums_bytes, EmbedWeight, EmbedWeightFormat, F32Act,
        HardwareTier, LinearInput, LinearParams, LinearScratch, LinearWeight, WeightFormat,
        EMBED_DISPATCH_TABLE, LINEAR_DISPATCH_TABLE,
    };
    use metal::validation::q6_q8_affine::{pack_q6_words, pack_q8_words};

    const N: usize = 128;
    const K: usize = 512;
    const GROUPS: usize = K / 64;
    const MAX_ROWS: usize = 97;
    const TOL_ABS: f32 = 2.5e-2;
    const TOL_REL: f32 = 8.0e-2;

    let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);

    let probe = open_device(&[])?;
    let local_tier = HardwareTier::from_device(&probe);
    drop(probe);

    let mut kernels = required_linear_kernels(&WeightFormat::ALL, local_tier, true);
    for k in required_embed_kernels(&EmbedWeightFormat::ALL) {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = open_device(&kernels)?;

    // Deterministic shared activation buffer for up to MAX_ROWS = 97.
    let x_all = prng_f32(MAX_ROWS * K, 7101, 1.0);
    let x_buf_full = device
        .buffer_from_bytes(&f32_bytes(&x_all))
        .map_err(|e| gpu_err("linear_matrix x_buf", e))?;
    let out_buf_full = device
        .buffer(MAX_ROWS * N * 4)
        .map_err(|e| gpu_err("linear_matrix out_buf", e))?;

    // Reusable scratch buffers sized for MAX_ROWS = 97, K = 512.
    let act_scratch_bytes = (q4_tensor_padded_rows(MAX_ROWS) * K * 2).max(MAX_ROWS * K * 4);
    let act_scratch = device
        .buffer(act_scratch_bytes)
        .map_err(|e| gpu_err("linear_matrix act_scratch", e))?;
    let row_sums_scratch = device
        .buffer(skinny_row_sums_bytes(K))
        .map_err(|e| gpu_err("linear_matrix row_sums", e))?;
    let w4a8_codes_scratch = device
        .buffer(w4a8_codes_bytes(MAX_ROWS, K))
        .map_err(|e| gpu_err("linear_matrix w4a8_codes", e))?;
    let w4a8_scales_scratch = device
        .buffer(w4a8_scales_bytes(MAX_ROWS, K))
        .map_err(|e| gpu_err("linear_matrix w4a8_scales", e))?;
    let scratch = LinearScratch::new()
        .with_activation(Some(&act_scratch))
        .with_skinny_row_sums(Some(&row_sums_scratch))
        .with_w4a8_codes(Some(&w4a8_codes_scratch))
        .with_mxu_or_w4a8_scales(Some(&w4a8_scales_scratch));

    // Prepare deterministic weights for all 8 WeightFormats once.
    // 1. Q4G64
    let q4_w = CpuQ4Weight::generate(N, K, 7201);
    let (q4_p, q4_s, q4_b) = q4_w.upload(&device).map_err(|e| gpu_err("q4 upload", e))?;

    // 2. Q5G64
    let mut q5_codes = vec![0u8; N * K];
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    for c in &mut q5_codes {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *c = ((rng >> 33) as u8) & 0x1F;
    }
    let q5_scales_u16: Vec<u16> = prng_f32(N * GROUPS, 7202, 0.06)
        .into_iter()
        .map(|v| bf16_bits(v.abs() + 0.01))
        .collect();
    let q5_biases_u16: Vec<u16> = prng_f32(N * GROUPS, 7203, 0.2)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let q5_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q5_words(&q5_codes)))
        .map_err(|e| gpu_err("q5 packed", e))?;
    let q5_s = device
        .buffer_from_bytes(&u16_bytes(&q5_scales_u16))
        .map_err(|e| gpu_err("q5 scales", e))?;
    let q5_b = device
        .buffer_from_bytes(&u16_bytes(&q5_biases_u16))
        .map_err(|e| gpu_err("q5 biases", e))?;

    // 3. Q6G64
    let mut q6_codes = vec![0u8; N * K];
    for c in &mut q6_codes {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *c = ((rng >> 33) as u8) & 0x3F;
    }
    let q6_scales_u16: Vec<u16> = prng_f32(N * GROUPS, 7204, 0.03)
        .into_iter()
        .map(|v| bf16_bits(v.abs() + 0.005))
        .collect();
    let q6_biases_u16: Vec<u16> = prng_f32(N * GROUPS, 7205, 0.2)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let q6_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q6_words(&q6_codes)))
        .map_err(|e| gpu_err("q6 packed", e))?;
    let q6_s = device
        .buffer_from_bytes(&u16_bytes(&q6_scales_u16))
        .map_err(|e| gpu_err("q6 scales", e))?;
    let q6_b = device
        .buffer_from_bytes(&u16_bytes(&q6_biases_u16))
        .map_err(|e| gpu_err("q6 biases", e))?;

    // 4. Q8G64
    let mut q8_codes = vec![0u8; N * K];
    for c in &mut q8_codes {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *c = (rng >> 33) as u8;
    }
    let q8_scales_u16: Vec<u16> = prng_f32(N * GROUPS, 7206, 0.008)
        .into_iter()
        .map(|v| bf16_bits(v.abs() + 0.002))
        .collect();
    let q8_biases_u16: Vec<u16> = prng_f32(N * GROUPS, 7207, 0.2)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let q8_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q8_words(&q8_codes)))
        .map_err(|e| gpu_err("q8 packed", e))?;
    let q8_s = device
        .buffer_from_bytes(&u16_bytes(&q8_scales_u16))
        .map_err(|e| gpu_err("q8 scales", e))?;
    let q8_b = device
        .buffer_from_bytes(&u16_bytes(&q8_biases_u16))
        .map_err(|e| gpu_err("q8 biases", e))?;

    // 5. BF16
    let bf16_w_u16: Vec<u16> = prng_f32(N * K, 7208, 0.5)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let bf16_w_buf = device
        .buffer_from_bytes(&u16_bytes(&bf16_w_u16))
        .map_err(|e| gpu_err("bf16 weight", e))?;

    // 6. FP8 E4M3 (64x64 blocks)
    const FP8_BLK: usize = 64;
    let mut fp8_bytes = vec![0u8; N * K];
    for b in &mut fp8_bytes {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut v = (rng >> 33) as u8;
        // Avoid E4M3 NaN encodings (0x7F, 0xFF) and huge exponents (>= 14).
        if (v & 0x78) >= 0x60 {
            v &= 0x9F;
        }
        *b = v;
    }
    let fp8_scales: Vec<f32> = prng_f32((N / FP8_BLK) * (K / FP8_BLK), 7209, 0.1)
        .into_iter()
        .map(|v| v.abs() + 0.05)
        .collect();
    let fp8_w_buf = device
        .buffer_from_bytes(&fp8_bytes)
        .map_err(|e| gpu_err("fp8 weight", e))?;
    let fp8_s_buf = device
        .buffer_from_bytes(&f32_bytes(&fp8_scales))
        .map_err(|e| gpu_err("fp8 scales", e))?;

    // 7. F32
    let f32_w = prng_f32(N * K, 7210, 0.5);
    let f32_w_buf = device
        .buffer_from_bytes(&f32_bytes(&f32_w))
        .map_err(|e| gpu_err("f32 weight", e))?;

    // 8. FWHT32 + Q4G64
    let in_signs_i32: Vec<i32> = (0..K)
        .map(|i| {
            if (i.wrapping_mul(2654435761) >> 31) & 1 == 0 {
                1
            } else {
                -1
            }
        })
        .collect();
    let out_signs_i32: Vec<i32> = (0..N)
        .map(|i| {
            if (i.wrapping_mul(2246822519) >> 31) & 1 == 0 {
                1
            } else {
                -1
            }
        })
        .collect();
    let in_signs_buf = device
        .buffer_from_bytes(&u32_bytes(
            &pack_fwht32_signs(&in_signs_i32).map_err(|e| gpu_err("in_signs", e))?,
        ))
        .map_err(|e| gpu_err("in_signs_buf", e))?;
    let out_signs_buf = device
        .buffer_from_bytes(&u32_bytes(
            &pack_fwht32_signs(&out_signs_i32).map_err(|e| gpu_err("out_signs", e))?,
        ))
        .map_err(|e| gpu_err("out_signs_buf", e))?;

    // Precompute FP64 references once for all MAX_ROWS = 97 rows per format.
    let q4_ref_full = q4_w.cpu_matmul_f64(&x_all, MAX_ROWS);
    let affine_ref_full = |codes: &[u8], scales_u16: &[u16], biases_u16: &[u16]| -> Vec<f64> {
        let mut out = vec![0.0f64; MAX_ROWS * N];
        for r in 0..MAX_ROWS {
            let xr = &x_all[r * K..(r + 1) * K];
            for o in 0..N {
                let mut acc = 0.0f64;
                for g in 0..GROUPS {
                    let s = bf16_val(scales_u16[o * GROUPS + g]) as f64;
                    let b = bf16_val(biases_u16[o * GROUPS + g]) as f64;
                    let base = g * 64;
                    for j in 0..64 {
                        let w = (codes[o * K + base + j] as f64) * s + b;
                        acc += (xr[base + j] as f64) * w;
                    }
                }
                out[r * N + o] = acc;
            }
        }
        out
    };
    let q5_ref_full = affine_ref_full(&q5_codes, &q5_scales_u16, &q5_biases_u16);
    let q6_ref_full = affine_ref_full(&q6_codes, &q6_scales_u16, &q6_biases_u16);
    let q8_ref_full = affine_ref_full(&q8_codes, &q8_scales_u16, &q8_biases_u16);

    let bf16_ref_full = {
        let mut out = vec![0.0f64; MAX_ROWS * N];
        for r in 0..MAX_ROWS {
            let xr = &x_all[r * K..(r + 1) * K];
            for o in 0..N {
                let wr = &bf16_w_u16[o * K..(o + 1) * K];
                let mut acc = 0.0f64;
                for j in 0..K {
                    acc += (xr[j] as f64) * (bf16_val(wr[j]) as f64);
                }
                out[r * N + o] = acc;
            }
        }
        out
    };

    let fp8_shape_full =
        Fp8Shape::new(MAX_ROWS, K, N, FP8_BLK, FP8_BLK).map_err(|e| format!("fp8 shape: {e}"))?;
    let fp8_ref_full = {
        let mut out = vec![0.0f64; MAX_ROWS * N];
        for r in 0..MAX_ROWS {
            for o in 0..N {
                out[r * N + o] =
                    fp8_block_dot(&x_all, &fp8_bytes, &fp8_scales, &fp8_shape_full, r, o) as f64;
            }
        }
        out
    };

    let f32_ref_full = {
        let mut out = vec![0.0f64; MAX_ROWS * N];
        for r in 0..MAX_ROWS {
            let xr = &x_all[r * K..(r + 1) * K];
            for o in 0..N {
                let wr = &f32_w[o * K..(o + 1) * K];
                let mut acc = 0.0f64;
                for j in 0..K {
                    acc += (xr[j] as f64) * (wr[j] as f64);
                }
                out[r * N + o] = acc;
            }
        }
        out
    };

    let fwht32_ref_full = {
        let mut x_rot_f64 = vec![0.0f64; MAX_ROWS * K];
        for r in 0..MAX_ROWS {
            for j in 0..K {
                x_rot_f64[r * K + j] = (x_all[r * K + j] as f64) * (in_signs_i32[j] as f64);
            }
            fwht32_block_f64(&mut x_rot_f64[r * K..(r + 1) * K]);
        }
        let x_rot_f32: Vec<f32> = x_rot_f64.iter().map(|&v| v as f32).collect();
        let mut y_rot = q4_w.cpu_matmul_f64(&x_rot_f32, MAX_ROWS);
        for r in 0..MAX_ROWS {
            fwht32_block_f64(&mut y_rot[r * N..(r + 1) * N]);
            for o in 0..N {
                y_rot[r * N + o] *= out_signs_i32[o] as f64;
            }
        }
        y_rot
    };

    // Deterministic OCP MXFP4 weight (group_size = 32, E2M1 + UE8M0).
    let (mxfp4_p_bytes, mxfp4_s_bytes) = {
        let groups = K / 32;
        let packed_row = K / 2;
        let mut p = vec![0u8; N * packed_row];
        let mut s = vec![127u8; N * groups];
        for r in 0..N {
            for b in 0..packed_row {
                let lo = ((r * 7 + b * 3 + 1) & 0xF) as u8;
                let hi = ((r * 5 + b * 11 + 2) & 0xF) as u8;
                p[r * packed_row + b] = lo | (hi << 4);
            }
            for g in 0..groups {
                s[r * groups + g] = 124 + ((r + g * 3) % 5) as u8;
            }
        }
        (p, s)
    };
    let mxfp4_p = device
        .buffer_from_bytes(&mxfp4_p_bytes)
        .map_err(|e| gpu_err("mxfp4_p", e))?;
    let mxfp4_s = device
        .buffer_from_bytes(&mxfp4_s_bytes)
        .map_err(|e| gpu_err("mxfp4_s", e))?;
    let x_all_f64: Vec<f64> = x_all.iter().map(|&v| f64::from(v)).collect();
    let mxfp4_ref_full = metal::nn::mxfp4::mxfp4_matmul_reference_f64(
        &x_all_f64,
        &mxfp4_p_bytes,
        &mxfp4_s_bytes,
        MAX_ROWS,
        N,
        K,
    );

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    for entry in LINEAR_DISPATCH_TABLE
        .iter()
        .filter(|entry| entry.tier == local_tier)
    {
        let rep_rows = [entry.regime.representative_rows()];
        let row_set: &[usize] = if entry.regime == metal::nn::RowRegime::Skinny {
            &[4, 8]
        } else {
            &rep_rows
        };
        for &rows in row_set {
            let x_view = x_buf_full
                .f32_rows(0, rows, K)
                .map_err(|e| gpu_err("x_view", e))?;
            let out_view = out_buf_full
                .f32_rows(0, rows, N)
                .map_err(|e| gpu_err("out_view", e))?;
            let params = LinearParams::with_w4a8(rows, N, K, true);
            let weight = match entry.weight {
                WeightFormat::Q4G64 => LinearWeight::Q4G64 {
                    packed: &q4_p,
                    scales: &q4_s,
                    biases: &q4_b,
                },
                WeightFormat::Q5G64 => LinearWeight::Q5G64 {
                    packed: &q5_p,
                    scales: &q5_s,
                    biases: &q5_b,
                },
                WeightFormat::Q6G64 => LinearWeight::Q6G64 {
                    packed: &q6_p,
                    scales: &q6_s,
                    biases: &q6_b,
                },
                WeightFormat::Q8G64 => LinearWeight::Q8G64 {
                    packed: &q8_p,
                    scales: &q8_s,
                    biases: &q8_b,
                },
                WeightFormat::Bf16 => LinearWeight::Bf16 {
                    weight: &bf16_w_buf,
                },
                WeightFormat::Fp8E4M3 => LinearWeight::Fp8E4M3 {
                    weight: &fp8_w_buf,
                    scales: &fp8_s_buf,
                    block_rows: FP8_BLK,
                    block_cols: FP8_BLK,
                },
                WeightFormat::F32 => LinearWeight::F32 { weight: &f32_w_buf },
                WeightFormat::Fwht32Q4G64 => LinearWeight::Fwht32Q4G64 {
                    packed: &q4_p,
                    scales: &q4_s,
                    biases: &q4_b,
                    in_signs: &in_signs_buf,
                    out_signs: Some(&out_signs_buf),
                },
                WeightFormat::Mxfp4 => LinearWeight::Mxfp4 {
                    packed: &mxfp4_p,
                    scales: &mxfp4_s,
                },
            };
            let label = format!(
                "linear_matrix({},{},{:?},M={rows})",
                entry.weight.as_str(),
                entry.regime.as_str(),
                entry.backend
            );
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            let x_act = F32Act::new(x_view.clone(), rows, K).map_err(|e| gpu_err(&label, e))?;
            let actual_backend = encode_linear_typed(
                &enc,
                params,
                LinearInput::F32(x_act),
                weight,
                &out_view,
                scratch,
            )
            .map_err(|e| gpu_err(&label, e))?;
            if actual_backend != entry.backend {
                return Err(format!(
                    "{label}: backend drift (expected {:?}, actual {:?})",
                    entry.backend, actual_backend
                ));
            }
            enc.finish().map_err(|e| gpu_err(&label, e))?;

            let ref_slice = match entry.weight {
                WeightFormat::Q4G64 => &q4_ref_full[..rows * N],
                WeightFormat::Q5G64 => &q5_ref_full[..rows * N],
                WeightFormat::Q6G64 => &q6_ref_full[..rows * N],
                WeightFormat::Q8G64 => &q8_ref_full[..rows * N],
                WeightFormat::Bf16 => &bf16_ref_full[..rows * N],
                WeightFormat::Fp8E4M3 => &fp8_ref_full[..rows * N],
                WeightFormat::F32 => &f32_ref_full[..rows * N],
                WeightFormat::Fwht32Q4G64 => &fwht32_ref_full[..rows * N],
                WeightFormat::Mxfp4 => &mxfp4_ref_full[..rows * N],
            };
            let want: Vec<f32> = ref_slice.iter().map(|&v| v as f32).collect();
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
            let (cell_tol_abs, cell_tol_rel) = match entry.activation {
                metal::nn::linear_dispatch::ActivationFormat::Int8G64 => (TOL_ABS, TOL_REL),
                metal::nn::linear_dispatch::ActivationFormat::Bf16 => (2.0e-2, 5.0e-2),
                metal::nn::linear_dispatch::ActivationFormat::F16 => (1.0e-2, 3.0e-2),
                metal::nn::linear_dispatch::ActivationFormat::F32 => (2.0e-2, 3.0e-2),
            };
            let (a, r) = check_parity(
                &label,
                &want,
                &mut got,
                cell_tol_abs,
                cell_tol_rel,
                inject_perturbation && cases == 0,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    // Verify all 6 EMBED_DISPATCH_TABLE formats (`Q4/Q5/Q6/Q8/BF16/F32`).
    const VOCAB: usize = 32;
    const HIDDEN: usize = 256;
    const E_GROUPS: usize = HIDDEN / 64;
    let tokens = [0u32, 7, 31, 15, 3];
    let tok_buf = device
        .buffer_from_bytes(&u32_bytes(&tokens))
        .map_err(|e| gpu_err("embed tokens", e))?;
    let emb_out = device
        .buffer(tokens.len() * HIDDEN * 4)
        .map_err(|e| gpu_err("embed out", e))?;

    let eq4 = CpuQ4Weight::generate(VOCAB, HIDDEN, 7301);
    let (eq4_p, eq4_s, eq4_b) = eq4.upload(&device).map_err(|e| gpu_err("eq4", e))?;
    let eq5_codes: Vec<u8> = (0..VOCAB * HIDDEN)
        .map(|i| ((i * 7 + 3) % 32) as u8)
        .collect();
    let eq6_codes: Vec<u8> = (0..VOCAB * HIDDEN)
        .map(|i| ((i * 11 + 5) % 64) as u8)
        .collect();
    let eq8_codes: Vec<u8> = (0..VOCAB * HIDDEN)
        .map(|i| ((i * 13 + 7) % 256) as u8)
        .collect();
    let e_scales: Vec<u16> = prng_f32(VOCAB * E_GROUPS, 7302, 0.05)
        .into_iter()
        .map(|v| bf16_bits(v.abs() + 0.01))
        .collect();
    let e_biases: Vec<u16> = prng_f32(VOCAB * E_GROUPS, 7303, 0.2)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let e_s_buf = device
        .buffer_from_bytes(&u16_bytes(&e_scales))
        .map_err(|e| gpu_err("e_s_buf", e))?;
    let e_b_buf = device
        .buffer_from_bytes(&u16_bytes(&e_biases))
        .map_err(|e| gpu_err("e_b_buf", e))?;
    let eq5_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q5_words(&eq5_codes)))
        .map_err(|e| gpu_err("eq5_p", e))?;
    let eq6_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q6_words(&eq6_codes)))
        .map_err(|e| gpu_err("eq6_p", e))?;
    let eq8_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q8_words(&eq8_codes)))
        .map_err(|e| gpu_err("eq8_p", e))?;
    let e_bf16: Vec<u16> = prng_f32(VOCAB * HIDDEN, 7304, 1.0)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let e_bf16_buf = device
        .buffer_from_bytes(&u16_bytes(&e_bf16))
        .map_err(|e| gpu_err("e_bf16_buf", e))?;
    let e_f32 = prng_f32(VOCAB * HIDDEN, 7305, 1.0);
    let e_f32_buf = device
        .buffer_from_bytes(&f32_bytes(&e_f32))
        .map_err(|e| gpu_err("e_f32_buf", e))?;

    for entry in EMBED_DISPATCH_TABLE {
        let label = format!("embed_matrix({})", entry.weight.as_str());
        let (weight, want): (EmbedWeight<'_>, Vec<f32>) = match entry.weight {
            EmbedWeightFormat::Q4G64 => {
                let mut ref_out = vec![0.0f32; tokens.len() * HIDDEN];
                let words_per_row = HIDDEN / 8;
                for (t, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    let pat_row = row % eq4.pattern_rows;
                    for g in 0..E_GROUPS {
                        let s = bf16_val(eq4.scales[row * E_GROUPS + g]);
                        let b = bf16_val(eq4.biases[row * E_GROUPS + g]);
                        for w in 0..8 {
                            let word = eq4.pattern_words[pat_row * words_per_row + g * 8 + w];
                            for n in 0..8 {
                                let nib = ((word >> (4 * n)) & 0xF) as f32;
                                ref_out[t * HIDDEN + g * 64 + w * 8 + n] = nib * s + b;
                            }
                        }
                    }
                }
                (
                    EmbedWeight::Q4G64 {
                        packed: &eq4_p,
                        scales: &eq4_s,
                        biases: &eq4_b,
                    },
                    ref_out,
                )
            }
            EmbedWeightFormat::Q5G64 => {
                let mut ref_out = vec![0.0f32; tokens.len() * HIDDEN];
                for (t, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    for h in 0..HIDDEN {
                        let s = bf16_val(e_scales[row * E_GROUPS + h / 64]);
                        let b = bf16_val(e_biases[row * E_GROUPS + h / 64]);
                        ref_out[t * HIDDEN + h] = (eq5_codes[row * HIDDEN + h] as f32) * s + b;
                    }
                }
                (
                    EmbedWeight::Q5G64 {
                        packed: &eq5_p,
                        scales: &e_s_buf,
                        biases: &e_b_buf,
                    },
                    ref_out,
                )
            }
            EmbedWeightFormat::Q6G64 => {
                let mut ref_out = vec![0.0f32; tokens.len() * HIDDEN];
                for (t, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    for h in 0..HIDDEN {
                        let s = bf16_val(e_scales[row * E_GROUPS + h / 64]);
                        let b = bf16_val(e_biases[row * E_GROUPS + h / 64]);
                        ref_out[t * HIDDEN + h] = (eq6_codes[row * HIDDEN + h] as f32) * s + b;
                    }
                }
                (
                    EmbedWeight::Q6G64 {
                        packed: &eq6_p,
                        scales: &e_s_buf,
                        biases: &e_b_buf,
                    },
                    ref_out,
                )
            }
            EmbedWeightFormat::Q8G64 => {
                let mut ref_out = vec![0.0f32; tokens.len() * HIDDEN];
                for (t, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    for h in 0..HIDDEN {
                        let s = bf16_val(e_scales[row * E_GROUPS + h / 64]);
                        let b = bf16_val(e_biases[row * E_GROUPS + h / 64]);
                        ref_out[t * HIDDEN + h] = (eq8_codes[row * HIDDEN + h] as f32) * s + b;
                    }
                }
                (
                    EmbedWeight::Q8G64 {
                        packed: &eq8_p,
                        scales: &e_s_buf,
                        biases: &e_b_buf,
                    },
                    ref_out,
                )
            }
            EmbedWeightFormat::Bf16 => {
                let mut ref_out = vec![0.0f32; tokens.len() * HIDDEN];
                for (t, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    for h in 0..HIDDEN {
                        ref_out[t * HIDDEN + h] = bf16_val(e_bf16[row * HIDDEN + h]);
                    }
                }
                (EmbedWeight::Bf16 { table: &e_bf16_buf }, ref_out)
            }
            EmbedWeightFormat::F32 => {
                let mut ref_out = vec![0.0f32; tokens.len() * HIDDEN];
                for (t, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    ref_out[t * HIDDEN..(t + 1) * HIDDEN]
                        .copy_from_slice(&e_f32[row * HIDDEN..(row + 1) * HIDDEN]);
                }
                (EmbedWeight::F32 { table: &e_f32_buf }, ref_out)
            }
        };

        let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
        let actual_kernel = encode_embed_gather(
            &enc,
            tokens.len(),
            VOCAB,
            HIDDEN,
            weight,
            &tok_buf,
            &emb_out,
        )
        .map_err(|e| gpu_err(&label, e))?;
        if actual_kernel != entry.kernel {
            return Err(format!(
                "{label}: kernel drift (expected '{}', actual '{}')",
                entry.kernel, actual_kernel
            ));
        }
        enc.finish().map_err(|e| gpu_err(&label, e))?;
        let mut got = emb_out.read_f32().map_err(|e| gpu_err(&label, e))?;
        let (a, r) = check_parity(&label, &want, &mut got, 1.0e-5, 1.0e-5, false)?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

// ---------------------------------------------------------------------------
// 14. moe_matrix (unified MOE_DISPATCH_TABLE gate across IndirectGemv & BucketedGemm)
// ---------------------------------------------------------------------------

fn pack_q4_codes(values: &[u8]) -> Vec<u32> {
    values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            let mut word = 0u32;
            for (i, &v) in chunk.iter().enumerate() {
                word |= u32::from(v & 0x0F) << (i * 4);
            }
            word
        })
        .collect()
}

fn moe_situ_f64(gate: f64, up: f64, beta: f64, lb: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-gate).exp());
    let gt = (gate / beta).clamp(-15.0, 15.0).tanh();
    let ut = (up / lb).clamp(-15.0, 15.0).tanh();
    (beta * gt * sig) * (lb * ut)
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_situ_ref_f64(
    x: &[f32],
    w13: &[f32],
    w2: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
    top_k: usize,
    d: usize,
    inter: usize,
    gate_softcap: f64,
    up_softcap: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_tokens * d];
    let w13_stride = 2 * inter * d;
    let w2_stride = d * inter;
    let mut act = vec![0.0f64; inter];
    let mut accum = vec![0.0f64; d];
    for t in 0..num_tokens {
        let xt = &x[t * d..(t + 1) * d];
        accum.fill(0.0);
        for k in 0..top_k {
            let eid = topk_ids[t * top_k + k] as usize;
            let rw = f64::from(topk_weights[t * top_k + k]);
            let w13_e = &w13[eid * w13_stride..(eid + 1) * w13_stride];
            let w2_e = &w2[eid * w2_stride..(eid + 1) * w2_stride];
            for j in 0..inter {
                let g: f64 = w13_e[2 * j * d..(2 * j + 1) * d]
                    .iter()
                    .zip(xt.iter())
                    .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                    .sum();
                let u: f64 = w13_e[(2 * j + 1) * d..(2 * j + 2) * d]
                    .iter()
                    .zip(xt.iter())
                    .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                    .sum();
                act[j] = moe_situ_f64(g, u, gate_softcap, up_softcap);
            }
            for col in 0..d {
                let y: f64 = w2_e[col * inter..(col + 1) * inter]
                    .iter()
                    .zip(act.iter())
                    .map(|(&w, &av)| f64::from(w) * av)
                    .sum();
                accum[col] += rw * y;
            }
        }
        for col in 0..d {
            out[t * d + col] = accum[col] as f32;
        }
    }
    out
}

fn verify_moe_matrix(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    use metal::nn::loop_ops::{
        encode_moe_bucketed_gemm, encode_moe_indirect_gemv, MoeActivationKind, MoeExpertWeights,
        MoeGroupedWorkspace,
    };
    use metal::nn::relpos_prefill::{encode_moe_bucketed_gemm_tensor, MoeTensorPrefillScratch};
    use metal::nn::{
        required_moe_kernels, HardwareTier, MoeBackend, MoeRegime, MoeWeightFormat,
        MOE_DISPATCH_TABLE,
    };
    use metal::validation::q6_q8_affine::{pack_q6_words, pack_q8_words};

    const NUM_EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const D: usize = 128;
    const INTER: usize = 128;
    const MAX_T: usize = 19;
    const GATE_CAP: f32 = 4.0;
    const UP_CAP: f32 = 25.0;
    const TOL_ABS: f32 = 3.0e-2;
    const TOL_REL: f32 = 5.0e-2;

    let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);

    let probe = open_device(&[])?;
    let local_tier = HardwareTier::from_device(&probe);
    drop(probe);

    let mut kernels = required_moe_kernels(&MoeWeightFormat::ALL, local_tier);
    for &k in metal::metallib::MOE_GROUPED_KERNEL_FUNCTIONS
        .iter()
        .chain(metal::metallib::MOE_SPLIT_GROUPED_KERNELS.iter())
    {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    if local_tier == HardwareTier::TensorOps {
        for &k in metal::nn::moe::EXTRA_SMALL_M_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
    }
    let device = open_device(&kernels)?;

    let mut ws = MoeGroupedWorkspace::allocate(&device, MAX_T, NUM_EXPERTS, TOP_K, D, INTER)
        .map_err(|e| gpu_err("moe_matrix workspace", e))?;
    let tensor_scratch = if device.supports_moe_tensor_gemm() {
        Some(
            MoeTensorPrefillScratch::allocate(&device, MAX_T, TOP_K, D)
                .map_err(|e| gpu_err("moe_matrix tensor_scratch", e))?,
        )
    } else {
        None
    };

    let x_all = prng_f32(MAX_T * D, 8101, 0.8);
    let x_buf_full = device
        .buffer_from_bytes(&f32_bytes(&x_all))
        .map_err(|e| gpu_err("moe_matrix x_buf", e))?;
    let out_buf_full = device
        .buffer(MAX_T * D * 4)
        .map_err(|e| gpu_err("moe_matrix out_buf", e))?;

    // Helper to synthesize deterministic affine expert weights `(packed, scales, biases, dequant_f32)`.
    let make_affine = |bits: u32,
                       total_rows: usize,
                       in_f: usize,
                       seed: u64,
                       scale_amp: f32|
     -> Result<(Buffer, Buffer, Buffer, Vec<f32>), String> {
        let groups = in_f / 64;
        let max_code = (1u32 << bits) - 1;
        let mut codes = vec![0u8; total_rows * in_f];
        let mut rng = seed | 1;
        for c in &mut codes {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *c = (((rng >> 33) as u32) & max_code) as u8;
        }
        let scales_u16: Vec<u16> = prng_f32(total_rows * groups, seed + 1, scale_amp)
            .into_iter()
            .map(|v| bf16_bits(v.abs() + scale_amp * 0.25))
            .collect();
        let half_range = 0.5 * (max_code as f32);
        let biases_u16: Vec<u16> = scales_u16
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let jitter = if i % 2 == 0 { 0.02 } else { -0.02 };
                bf16_bits(-half_range * bf16_val(s) + jitter)
            })
            .collect();
        let mut dequant = vec![0.0f32; total_rows * in_f];
        for r in 0..total_rows {
            for g in 0..groups {
                let s = bf16_val(scales_u16[r * groups + g]);
                let b = bf16_val(biases_u16[r * groups + g]);
                let base = r * in_f + g * 64;
                for j in 0..64 {
                    dequant[base + j] = (codes[base + j] as f32) * s + b;
                }
            }
        }
        let packed_words = match bits {
            4 => pack_q4_codes(&codes),
            5 => pack_q5_words(&codes),
            6 => pack_q6_words(&codes),
            8 => pack_q8_words(&codes),
            _ => return Err(format!("unsupported affine bits {bits}")),
        };
        let p_buf = device
            .buffer_from_bytes(&u32_bytes(&packed_words))
            .map_err(|e| gpu_err("moe affine packed", e))?;
        let s_buf = device
            .buffer_from_bytes(&u16_bytes(&scales_u16))
            .map_err(|e| gpu_err("moe affine scales", e))?;
        let b_buf = device
            .buffer_from_bytes(&u16_bytes(&biases_u16))
            .map_err(|e| gpu_err("moe affine biases", e))?;
        Ok((p_buf, s_buf, b_buf, dequant))
    };

    let w13_rows = NUM_EXPERTS * 2 * INTER;
    let w2_rows = NUM_EXPERTS * D;

    let (q4_w13_p, q4_w13_s, q4_w13_b, q4_w13_f) = make_affine(4, w13_rows, D, 8201, 0.025)?;
    let (q4_w2_p, q4_w2_s, q4_w2_b, q4_w2_f) = make_affine(4, w2_rows, INTER, 8203, 0.025)?;

    let (q5_w13_p, q5_w13_s, q5_w13_b, q5_w13_f) = make_affine(5, w13_rows, D, 8211, 0.012)?;
    let (q5_w2_p, q5_w2_s, q5_w2_b, q5_w2_f) = make_affine(5, w2_rows, INTER, 8213, 0.012)?;

    let (q6_w13_p, q6_w13_s, q6_w13_b, q6_w13_f) = make_affine(6, w13_rows, D, 8221, 0.006)?;
    let (q6_w2_p, q6_w2_s, q6_w2_b, q6_w2_f) = make_affine(6, w2_rows, INTER, 8223, 0.006)?;

    let (q8_w13_p, q8_w13_s, q8_w13_b, q8_w13_f) = make_affine(8, w13_rows, D, 8231, 0.0015)?;
    let (q8_w2_p, q8_w2_s, q8_w2_b, q8_w2_f) = make_affine(8, w2_rows, INTER, 8233, 0.0015)?;

    let bf16_w13_u16: Vec<u16> = prng_f32(w13_rows * D, 8241, 0.25)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let bf16_w2_u16: Vec<u16> = prng_f32(w2_rows * INTER, 8242, 0.25)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let bf16_w13_f: Vec<f32> = bf16_w13_u16.iter().map(|&b| bf16_val(b)).collect();
    let bf16_w2_f: Vec<f32> = bf16_w2_u16.iter().map(|&b| bf16_val(b)).collect();
    let bf16_w13_buf = device
        .buffer_from_bytes(&u16_bytes(&bf16_w13_u16))
        .map_err(|e| gpu_err("moe bf16 w13", e))?;
    let bf16_w2_buf = device
        .buffer_from_bytes(&u16_bytes(&bf16_w2_u16))
        .map_err(|e| gpu_err("moe bf16 w2", e))?;

    let f32_w13_f = prng_f32(w13_rows * D, 8251, 0.25);
    let f32_w2_f = prng_f32(w2_rows * INTER, 8252, 0.25);
    let f32_w13_buf = device
        .buffer_from_bytes(&f32_bytes(&f32_w13_f))
        .map_err(|e| gpu_err("moe f32 w13", e))?;
    let f32_w2_buf = device
        .buffer_from_bytes(&f32_bytes(&f32_w2_f))
        .map_err(|e| gpu_err("moe f32 w2", e))?;

    // Single-matrix MXFP4 MoE weights for `MoeWeightFormat::Mxfp4` cells.
    let (mxfp4_w1_p_bytes, mxfp4_w1_s_bytes) = {
        let rows_w1 = NUM_EXPERTS * INTER;
        let groups = D / 32;
        let packed_row = D / 2;
        let mut p = vec![0u8; rows_w1 * packed_row];
        let mut s = vec![127u8; rows_w1 * groups];
        for r in 0..rows_w1 {
            for b in 0..packed_row {
                let lo = ((r * 3 + b * 5 + 1) & 0xF) as u8;
                let hi = ((r * 7 + b * 11 + 2) & 0xF) as u8;
                p[r * packed_row + b] = lo | (hi << 4);
            }
            for g in 0..groups {
                s[r * groups + g] = 125 + ((r + g) % 3) as u8;
            }
        }
        (p, s)
    };
    let (mxfp4_w2_p_bytes, mxfp4_w2_s_bytes) = {
        let rows_w2 = NUM_EXPERTS * D;
        let groups = INTER / 32;
        let packed_row = INTER / 2;
        let mut p = vec![0u8; rows_w2 * packed_row];
        let mut s = vec![127u8; rows_w2 * groups];
        for r in 0..rows_w2 {
            for b in 0..packed_row {
                let lo = ((r * 5 + b * 3 + 2) & 0xF) as u8;
                let hi = ((r * 11 + b * 7 + 1) & 0xF) as u8;
                p[r * packed_row + b] = lo | (hi << 4);
            }
            for g in 0..groups {
                s[r * groups + g] = 123 + ((r + g) % 3) as u8;
            }
        }
        (p, s)
    };
    let mxfp4_w1_p = device
        .buffer_from_bytes(&mxfp4_w1_p_bytes)
        .map_err(|e| gpu_err("moe mxfp4 w1_p", e))?;
    let mxfp4_w1_s = device
        .buffer_from_bytes(&mxfp4_w1_s_bytes)
        .map_err(|e| gpu_err("moe mxfp4 w1_s", e))?;
    let mxfp4_w2_p = device
        .buffer_from_bytes(&mxfp4_w2_p_bytes)
        .map_err(|e| gpu_err("moe mxfp4 w2_p", e))?;
    let mxfp4_w2_s = device
        .buffer_from_bytes(&mxfp4_w2_s_bytes)
        .map_err(|e| gpu_err("moe mxfp4 w2_s", e))?;

    let make_routing = |t_count: usize| -> (Vec<u32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(t_count * TOP_K);
        let mut wts = Vec::with_capacity(t_count * TOP_K);
        for t in 0..t_count {
            let (e0, e1) = if t_count == MAX_T {
                // Expert 0 gets 19 tokens (`tiles_32`), experts 1/2/3 get 12/5/2 (`tiles_16`).
                let second = if t < 12 {
                    1
                } else if t < 17 {
                    2
                } else {
                    3
                };
                (0u32, second)
            } else {
                let first = (t % NUM_EXPERTS) as u32;
                let second = ((t + 1) % NUM_EXPERTS) as u32;
                (first, second)
            };
            let w0 = 0.55 + 0.05 * ((t % 4) as f32);
            let w1 = 1.0 - w0;
            ids.push(e0);
            ids.push(e1);
            wts.push(w0);
            wts.push(w1);
        }
        (ids, wts)
    };

    let situ = MoeActivationKind::Situ {
        gate_softcap: GATE_CAP,
        up_softcap: UP_CAP,
    };

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    for entry in MOE_DISPATCH_TABLE
        .iter()
        .filter(|entry| entry.tier == local_tier)
    {
        if entry.weight == MoeWeightFormat::Mxfp4 {
            let mxfp4_act = MoeActivationKind::ClampedSquaredRelu {
                tanh_clamp_scale: 16.0,
            };
            let token_counts: &[usize] = match entry.regime {
                MoeRegime::IndirectGemv => &[1, 8],
                MoeRegime::BucketedGemm => &[MAX_T],
            };
            for &t_count in token_counts {
                let (topk_ids, topk_weights) = make_routing(t_count);
                ws.topk_ids
                    .write_u32(&topk_ids)
                    .map_err(|e| gpu_err("moe_matrix mxfp4 topk_ids", e))?;
                ws.topk_weights
                    .write_f32(&topk_weights)
                    .map_err(|e| gpu_err("moe_matrix mxfp4 topk_weights", e))?;
                let x_view = x_buf_full
                    .f32_rows(0, t_count, D)
                    .map_err(|e| gpu_err("moe_matrix mxfp4 x_view", e))?;
                let out_view = out_buf_full
                    .f32_rows(0, t_count, D)
                    .map_err(|e| gpu_err("moe_matrix mxfp4 out_view", e))?;
                let label = format!(
                    "moe_matrix({},{},{:?},T={t_count})",
                    entry.weight.as_str(),
                    entry.regime.as_str(),
                    entry.backend
                );
                let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                match entry.backend {
                    MoeBackend::IndirectGemvMxfp4 => {
                        metal::nn::mxfp4::encode_moe_mxfp4_single_indirect_gemv(
                            &enc,
                            &x_view,
                            &mxfp4_w1_p,
                            &mxfp4_w1_s,
                            &mxfp4_w2_p,
                            &mxfp4_w2_s,
                            &ws,
                            &out_view,
                            t_count,
                            mxfp4_act,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                    }
                    MoeBackend::BucketedGemmMxfp4 => {
                        metal::nn::mxfp4::encode_moe_mxfp4_single_bucketed_mma(
                            &enc,
                            &x_view,
                            &mxfp4_w1_p,
                            &mxfp4_w1_s,
                            &mxfp4_w2_p,
                            &mxfp4_w2_s,
                            &ws,
                            &out_view,
                            t_count,
                            mxfp4_act,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                    }
                    MoeBackend::BucketedTensorGemmMxfp4 => {
                        let ts = tensor_scratch.as_ref().ok_or_else(|| {
                            format!("{label}: Apple10 tensor MoE scratch unavailable")
                        })?;
                        metal::nn::mxfp4::encode_moe_mxfp4_single_bucketed_tensor(
                            &enc,
                            &x_view,
                            &mxfp4_w1_p,
                            &mxfp4_w1_s,
                            &mxfp4_w2_p,
                            &mxfp4_w2_s,
                            &ws,
                            ts,
                            &out_view,
                            t_count,
                            mxfp4_act,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                    }
                    other => {
                        return Err(format!("{label}: unexpected Mxfp4 backend {other:?}"));
                    }
                }
                enc.finish().map_err(|e| gpu_err(&label, e))?;
                let w1_ps = INTER * (D / 2);
                let w1_ss = INTER * (D / 32);
                let w2_ps = D * (INTER / 2);
                let w2_ss = D * (INTER / 32);
                let mut want_f64 = vec![0.0f64; t_count * D];
                for t in 0..t_count {
                    let xr: Vec<f64> = x_all[t * D..(t + 1) * D]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect();
                    for k in 0..TOP_K {
                        let e = topk_ids[t * TOP_K + k] as usize;
                        let wt = f64::from(topk_weights[t * TOP_K + k]);
                        let pre = metal::nn::mxfp4::mxfp4_matmul_reference_f64(
                            &xr,
                            &mxfp4_w1_p_bytes[e * w1_ps..(e + 1) * w1_ps],
                            &mxfp4_w1_s_bytes[e * w1_ss..(e + 1) * w1_ss],
                            1,
                            INTER,
                            D,
                        );
                        let inter: Vec<f64> = pre
                            .iter()
                            .map(|&v| metal::nn::mxfp4::clamped_squared_relu_f64(v, 16.0))
                            .collect();
                        let ye = metal::nn::mxfp4::mxfp4_matmul_reference_f64(
                            &inter,
                            &mxfp4_w2_p_bytes[e * w2_ps..(e + 1) * w2_ps],
                            &mxfp4_w2_s_bytes[e * w2_ss..(e + 1) * w2_ss],
                            1,
                            D,
                            INTER,
                        );
                        for d in 0..D {
                            want_f64[t * D + d] += wt * ye[d];
                        }
                    }
                }
                let want: Vec<f32> = want_f64.into_iter().map(|v| v as f32).collect();
                let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (a, r) = check_parity(
                    &label,
                    &want,
                    &mut got,
                    TOL_ABS,
                    TOL_REL,
                    inject_perturbation && cases == 0,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
            continue;
        }

        let (w13_view, w2_view, w13_ref, w2_ref): (
            MoeExpertWeights<'_>,
            MoeExpertWeights<'_>,
            &[f32],
            &[f32],
        ) = match entry.weight {
            MoeWeightFormat::Q4G64 => (
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &q4_w13_p,
                    scales: &q4_w13_s,
                    biases: &q4_w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &q4_w2_p,
                    scales: &q4_w2_s,
                    biases: &q4_w2_b,
                },
                &q4_w13_f,
                &q4_w2_f,
            ),
            MoeWeightFormat::Q5G64 => (
                MoeExpertWeights::Affine {
                    bits: 5,
                    packed: &q5_w13_p,
                    scales: &q5_w13_s,
                    biases: &q5_w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 5,
                    packed: &q5_w2_p,
                    scales: &q5_w2_s,
                    biases: &q5_w2_b,
                },
                &q5_w13_f,
                &q5_w2_f,
            ),
            MoeWeightFormat::Q6G64 => (
                MoeExpertWeights::Affine {
                    bits: 6,
                    packed: &q6_w13_p,
                    scales: &q6_w13_s,
                    biases: &q6_w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 6,
                    packed: &q6_w2_p,
                    scales: &q6_w2_s,
                    biases: &q6_w2_b,
                },
                &q6_w13_f,
                &q6_w2_f,
            ),
            MoeWeightFormat::Q8G64 => (
                MoeExpertWeights::Affine {
                    bits: 8,
                    packed: &q8_w13_p,
                    scales: &q8_w13_s,
                    biases: &q8_w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 8,
                    packed: &q8_w2_p,
                    scales: &q8_w2_s,
                    biases: &q8_w2_b,
                },
                &q8_w13_f,
                &q8_w2_f,
            ),
            MoeWeightFormat::Bf16 => (
                MoeExpertWeights::Bf16 {
                    weight: &bf16_w13_buf,
                },
                MoeExpertWeights::Bf16 {
                    weight: &bf16_w2_buf,
                },
                &bf16_w13_f,
                &bf16_w2_f,
            ),
            MoeWeightFormat::F32 => (
                MoeExpertWeights::F32 {
                    weight: &f32_w13_buf,
                },
                MoeExpertWeights::F32 {
                    weight: &f32_w2_buf,
                },
                &f32_w13_f,
                &f32_w2_f,
            ),
            MoeWeightFormat::Mxfp4 => unreachable!("handled above"),
        };

        let token_counts: &[usize] = match entry.regime {
            MoeRegime::IndirectGemv => &[1, 8],
            MoeRegime::BucketedGemm => &[MAX_T],
        };

        for &t_count in token_counts {
            let (topk_ids, topk_weights) = make_routing(t_count);
            ws.topk_ids
                .write_u32(&topk_ids)
                .map_err(|e| gpu_err("moe_matrix write topk_ids", e))?;
            ws.topk_weights
                .write_f32(&topk_weights)
                .map_err(|e| gpu_err("moe_matrix write topk_weights", e))?;

            let x_view = x_buf_full
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("moe_matrix x_view", e))?;
            let out_view = out_buf_full
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("moe_matrix out_view", e))?;

            let label = format!(
                "moe_matrix({},{},{:?},T={t_count})",
                entry.weight.as_str(),
                entry.regime.as_str(),
                entry.backend
            );

            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            match entry.backend {
                MoeBackend::IndirectGemvQ4
                | MoeBackend::IndirectGemvQ5
                | MoeBackend::IndirectGemvQ6
                | MoeBackend::IndirectGemvQ8
                | MoeBackend::IndirectGemvBf16
                | MoeBackend::IndirectGemvF32 => {
                    encode_moe_indirect_gemv(
                        &enc, &x_view, w13_view, w2_view, &ws, &out_view, t_count, situ,
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                }
                MoeBackend::BucketedTensorGemmQ4
                | MoeBackend::BucketedTensorGemmQ5
                | MoeBackend::BucketedTensorGemmQ6
                | MoeBackend::BucketedTensorGemmQ8
                | MoeBackend::BucketedTensorGemmBf16 => {
                    let ts = tensor_scratch.as_ref().ok_or_else(|| {
                        format!("{label}: Apple10 tensor MoE scratch unavailable")
                    })?;
                    encode_moe_bucketed_gemm_tensor(
                        &enc,
                        &x_view,
                        w13_view,
                        w2_view,
                        &ws,
                        ts,
                        &out_view,
                        t_count,
                        NUM_EXPERTS,
                        TOP_K,
                        D,
                        INTER,
                        situ,
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                }
                MoeBackend::BucketedGemmQ4
                | MoeBackend::BucketedGemmQ5
                | MoeBackend::BucketedGemmQ6
                | MoeBackend::BucketedGemmQ8
                | MoeBackend::BucketedGemmBf16
                | MoeBackend::GroupedF32 => {
                    encode_moe_bucketed_gemm(
                        &enc, &x_view, w13_view, w2_view, &ws, &out_view, t_count, situ,
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                }
                MoeBackend::IndirectGemvMxfp4
                | MoeBackend::BucketedGemmMxfp4
                | MoeBackend::BucketedTensorGemmMxfp4 => unreachable!("handled above"),
            }
            enc.finish().map_err(|e| gpu_err(&label, e))?;

            let want = cpu_moe_situ_ref_f64(
                &x_all[..t_count * D],
                w13_ref,
                w2_ref,
                &topk_ids,
                &topk_weights,
                t_count,
                TOP_K,
                D,
                INTER,
                f64::from(GATE_CAP),
                f64::from(UP_CAP),
            );
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
            let (a, r) = check_parity(
                &label,
                &want,
                &mut got,
                TOL_ABS,
                TOL_REL,
                inject_perturbation && cases == 0,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    // Shipped `Q5G64` `p4` + quarter-warp `w2_q5_qw_p4_bf16` indirect & tiled-`r8` matrix
    // (`M in {1, 2, 5, 8, 17, 32}`, `I in {256, 512}`, plus 1-bit weight negative control).
    {
        use metal::nn::loop_ops::MoeScoringKind;
        use metal::nn::moe::{
            encode_moe_indirect_gemv_w13_with_epilogue,
            encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue, MoeCombineEpilogue,
            MoeW13Weights, MOE_SPLIT_Q5_P4_KERNELS,
        };

        for &k in MOE_SPLIT_Q5_P4_KERNELS {
            if device.max_threads_per_threadgroup(k).is_none() {
                return Err(format!(
                    "moe_matrix missing shipped Q5 p4 kernel {k:?} in genie.metallib"
                ));
            }
        }

        const Q5_P4_EXPERTS: usize = 8;
        const Q5_P4_TOPK: usize = 2;
        const Q5_P4_H: usize = 256;
        const Q5_P4_MAX_M: usize = 32;
        let x_p4 = prng_f32(Q5_P4_MAX_M * Q5_P4_H, 8601, 0.45);
        let x_p4_buf = device
            .buffer_from_bytes(&f32_bytes(&x_p4))
            .map_err(|e| gpu_err("moe_matrix q5_p4 x", e))?;
        let out_p4_buf = device
            .buffer(Q5_P4_MAX_M * Q5_P4_H * 4)
            .map_err(|e| gpu_err("moe_matrix q5_p4 out", e))?;

        struct SplitQ5Weight {
            packed: Buffer,
            scales: Buffer,
            biases: Buffer,
            words: Vec<u32>,
            dequant: Vec<f32>,
        }

        let make_split_q5 =
            |total_rows: usize, in_f: usize, seed: u64| -> Result<SplitQ5Weight, String> {
                let groups = in_f / 64;
                let mut codes = vec![0u8; total_rows * in_f];
                let mut rng = seed | 1;
                for c in &mut codes {
                    rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    *c = ((rng >> 33) as u32 & 31) as u8;
                }
                let scales_u16: Vec<u16> = prng_f32(total_rows * groups, seed + 1, 0.012)
                    .into_iter()
                    .map(|v| bf16_bits(v.abs() + 0.003))
                    .collect();
                let biases_u16: Vec<u16> = scales_u16
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| {
                        let jitter = if i % 2 == 0 { 0.015 } else { -0.015 };
                        bf16_bits(-15.5 * bf16_val(s) + jitter)
                    })
                    .collect();
                let mut dequant = vec![0.0f32; total_rows * in_f];
                for r in 0..total_rows {
                    for g in 0..groups {
                        let s = bf16_val(scales_u16[r * groups + g]);
                        let b = bf16_val(biases_u16[r * groups + g]);
                        let base = r * in_f + g * 64;
                        for j in 0..64 {
                            dequant[base + j] = (codes[base + j] as f32) * s + b;
                        }
                    }
                }
                let packed_words = pack_q5_words(&codes);
                let p_buf = device
                    .buffer_from_bytes(&u32_bytes(&packed_words))
                    .map_err(|e| gpu_err("moe q5_p4 packed", e))?;
                let s_buf = device
                    .buffer_from_bytes(&u16_bytes(&scales_u16))
                    .map_err(|e| gpu_err("moe q5_p4 scales", e))?;
                let b_buf = device
                    .buffer_from_bytes(&u16_bytes(&biases_u16))
                    .map_err(|e| gpu_err("moe q5_p4 biases", e))?;
                Ok(SplitQ5Weight {
                    packed: p_buf,
                    scales: s_buf,
                    biases: b_buf,
                    words: packed_words,
                    dequant,
                })
            };

        for &inter in &[256usize, 512usize] {
            let mut p4_ws = MoeGroupedWorkspace::allocate(
                &device,
                Q5_P4_MAX_M,
                Q5_P4_EXPERTS,
                Q5_P4_TOPK,
                Q5_P4_H,
                inter,
            )
            .map_err(|e| gpu_err("moe_matrix q5_p4 workspace", e))?;
            let gate_w = make_split_q5(Q5_P4_EXPERTS * inter, Q5_P4_H, 8701 + inter as u64)?;
            let up_w = make_split_q5(Q5_P4_EXPERTS * inter, Q5_P4_H, 8711 + inter as u64)?;
            let down_w = make_split_q5(Q5_P4_EXPERTS * Q5_P4_H, inter, 8721 + inter as u64)?;
            let (gp, gs, gb, gp_words, gate_f) = (
                &gate_w.packed,
                &gate_w.scales,
                &gate_w.biases,
                &gate_w.words,
                &gate_w.dequant,
            );
            let (up, us, ub, up_f) = (&up_w.packed, &up_w.scales, &up_w.biases, &up_w.dequant);
            let (dp, ds, db, down_f) = (
                &down_w.packed,
                &down_w.scales,
                &down_w.biases,
                &down_w.dequant,
            );

            let w13_split = MoeW13Weights::SplitAffine {
                bits: 5,
                gate_packed: gp,
                gate_scales: gs,
                gate_biases: gb,
                up_packed: up,
                up_scales: us,
                up_biases: ub,
            };
            let w2_q5 = MoeExpertWeights::Affine {
                bits: 5,
                packed: dp,
                scales: ds,
                biases: db,
            };

            let cpu_split_swiglu = |m: usize, topk_ids: &[u32], topk_weights: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; m * Q5_P4_H];
                for t in 0..m {
                    let x_row = &x_p4[t * Q5_P4_H..(t + 1) * Q5_P4_H];
                    let mut acc_out = vec![0.0f64; Q5_P4_H];
                    for slot in 0..Q5_P4_TOPK {
                        let e = topk_ids[t * Q5_P4_TOPK + slot] as usize;
                        let rw = topk_weights[t * Q5_P4_TOPK + slot] as f64;
                        let mut act = vec![0.0f64; inter];
                        for col in 0..inter {
                            let g_row = &gate_f[(e * inter + col) * Q5_P4_H..][..Q5_P4_H];
                            let u_row = &up_f[(e * inter + col) * Q5_P4_H..][..Q5_P4_H];
                            let mut gv = 0.0f64;
                            let mut uv = 0.0f64;
                            for k in 0..Q5_P4_H {
                                let xv = x_row[k] as f64;
                                gv += xv * (g_row[k] as f64);
                                uv += xv * (u_row[k] as f64);
                            }
                            act[col] = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                        for col in 0..Q5_P4_H {
                            let d_row = &down_f[(e * Q5_P4_H + col) * inter..][..inter];
                            let mut dv = 0.0f64;
                            for k in 0..inter {
                                dv += act[k] * (d_row[k] as f64);
                            }
                            acc_out[col] += rw * dv;
                        }
                    }
                    for col in 0..Q5_P4_H {
                        out[t * Q5_P4_H + col] = acc_out[col] as f32;
                    }
                }
                out
            };

            for &m in &[1usize, 2, 5, 8, 17, 32] {
                let x_view = x_p4_buf
                    .f32_rows(0, m, Q5_P4_H)
                    .map_err(|e| gpu_err("moe_matrix q5_p4 x_view", e))?;
                let out_view = out_p4_buf
                    .f32_rows(0, m, Q5_P4_H)
                    .map_err(|e| gpu_err("moe_matrix q5_p4 out_view", e))?;
                let label = format!("moe_matrix(q5g64_p4,I={inter},M={m})");

                let (topk_ids, topk_weights) = if m <= 8 {
                    let mut ids = Vec::with_capacity(m * Q5_P4_TOPK);
                    let mut wts = Vec::with_capacity(m * Q5_P4_TOPK);
                    for t in 0..m {
                        let e0 = (t % 3) as u32;
                        let e1 = ((t + 3) % Q5_P4_EXPERTS) as u32;
                        ids.push(e0);
                        ids.push(e1);
                        wts.push(0.625);
                        wts.push(0.375);
                    }
                    p4_ws
                        .topk_ids
                        .write_u32(&ids)
                        .map_err(|e| gpu_err(&label, e))?;
                    p4_ws
                        .topk_weights
                        .write_f32(&wts)
                        .map_err(|e| gpu_err(&label, e))?;
                    let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                    encode_moe_indirect_gemv_w13_with_epilogue(
                        &enc,
                        &x_view,
                        w13_split,
                        w2_q5,
                        &p4_ws,
                        m,
                        Q5_P4_EXPERTS,
                        Q5_P4_TOPK,
                        Q5_P4_H,
                        inter,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_view),
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                    enc.finish().map_err(|e| gpu_err(&label, e))?;
                    (ids, wts)
                } else {
                    let mut logits = vec![-6.0f32; m * Q5_P4_EXPERTS];
                    let mut ids = Vec::with_capacity(m * Q5_P4_TOPK);
                    let mut wts = Vec::with_capacity(m * Q5_P4_TOPK);
                    for t in 0..m {
                        // Force expert 0 to receive > 8 tokens so tiled_r8 splits across >= 2 tiles.
                        let e0 = if t < 11 {
                            0usize
                        } else {
                            (t % Q5_P4_EXPERTS).max(1)
                        };
                        let e1 = (e0 + 2 + (t % 3)) % Q5_P4_EXPERTS;
                        let l0 = 2.5f32 + 0.05 * ((t % 5) as f32);
                        let l1 = 1.4f32 + 0.03 * ((t % 4) as f32);
                        logits[t * Q5_P4_EXPERTS + e0] = l0;
                        logits[t * Q5_P4_EXPERTS + e1] = l1;
                        let max_l = l0.max(l1);
                        let mut sum_exp = 0.0f64;
                        for &lv in &logits[t * Q5_P4_EXPERTS..(t + 1) * Q5_P4_EXPERTS] {
                            sum_exp += ((lv - max_l) as f64).exp();
                        }
                        let p0 = ((l0 - max_l) as f64).exp() / sum_exp;
                        let p1 = ((l1 - max_l) as f64).exp() / sum_exp;
                        let norm = p0 + p1;
                        ids.push(e0 as u32);
                        ids.push(e1 as u32);
                        wts.push((p0 / norm) as f32);
                        wts.push((p1 / norm) as f32);
                    }
                    let logits_buf = device
                        .buffer_from_bytes(&f32_bytes(&logits))
                        .map_err(|e| gpu_err(&label, e))?;
                    let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                    encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue(
                        &enc,
                        &logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &x_view,
                        w13_split,
                        w2_q5,
                        &p4_ws,
                        m,
                        Q5_P4_EXPERTS,
                        Q5_P4_TOPK,
                        Q5_P4_H,
                        inter,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_view),
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                    enc.finish().map_err(|e| gpu_err(&label, e))?;
                    (ids, wts)
                };

                let want = cpu_split_swiglu(m, &topk_ids, &topk_weights);
                let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;

                // Dedicated negative-control check on `q5_p4_r8`: corrupting Q5 gate
                // words across the packed buffer must be rejected against the clean
                // FP64 reference.
                if inter == 256 && m == 8 {
                    let mut bad_words = gp_words.clone();
                    for w in &mut bad_words {
                        *w ^= 0x10_8421;
                    }
                    let bad_gp = device
                        .buffer_from_bytes(&u32_bytes(&bad_words))
                        .map_err(|e| gpu_err("moe q5_p4 neg_ctrl", e))?;
                    let bad_w13 = MoeW13Weights::SplitAffine {
                        bits: 5,
                        gate_packed: &bad_gp,
                        gate_scales: gs,
                        gate_biases: gb,
                        up_packed: up,
                        up_scales: us,
                        up_biases: ub,
                    };
                    let enc = device
                        .encode()
                        .map_err(|e| gpu_err("moe q5_p4 neg_ctrl enc", e))?;
                    encode_moe_indirect_gemv_w13_with_epilogue(
                        &enc,
                        &x_view,
                        bad_w13,
                        w2_q5,
                        &p4_ws,
                        m,
                        Q5_P4_EXPERTS,
                        Q5_P4_TOPK,
                        Q5_P4_H,
                        inter,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_view),
                    )
                    .map_err(|e| gpu_err("moe q5_p4 neg_ctrl dispatch", e))?;
                    enc.finish()
                        .map_err(|e| gpu_err("moe q5_p4 neg_ctrl finish", e))?;
                    let mut bad_got = out_view
                        .read_f32()
                        .map_err(|e| gpu_err("moe q5_p4 neg_ctrl read", e))?;
                    if check_parity(
                        "moe_matrix(q5g64_p4_neg_ctrl)",
                        &want,
                        &mut bad_got,
                        TOL_ABS,
                        TOL_REL,
                        false,
                    )
                    .is_ok()
                    {
                        return Err(
                            "moe_matrix q5g64_p4 corrupted-weight negative control unexpectedly passed"
                                .to_owned(),
                        );
                    }
                }
            }
        }
    }

    // Apple10 `_r8` (`HAS_UPPER_HALF = false`, `ALIGNED = true`, `4.0 KiB` TG SRAM -> `8` TGs/core)
    // Split-Affine indexed `Q4G64` w13 (`moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8`, aligned
    // fast path with misaligned fallback to `sk4_m16`), aligned `Q4G64` BF16-output w2
    // (`moe_gemm_w2_q4_tensor_bf16_sk4_r8`), and single-dispatch chained `w13 -> w2`
    // (`moe_gemm_split_q4_chained_tensor_sk4_r8`) for `num_tokens in 2..=8`.
    if let Some(ref ts) = tensor_scratch {
        use metal::nn::activation::RawF16Act;
        use metal::nn::loop_ops::MoeScoringKind;
        use metal::nn::moe::{
            encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue,
            encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_epilogue,
            moe_chained_r8_counters_bytes, MoeCombineEpilogue, MoeW13Weights,
        };

        let (g_p, g_s, g_b, g_deq) = make_affine(4, NUM_EXPERTS * INTER, D, 9101, 0.25)?;
        let (u_p, u_s, u_b, u_deq) = make_affine(4, NUM_EXPERTS * INTER, D, 9102, 0.25)?;
        let (w2_p, w2_s, w2_b, w2_deq) = make_affine(4, NUM_EXPERTS * D, INTER, 9103, 0.25)?;

        let mis_pad = |buf: &Buffer| -> Result<Buffer, String> {
            let src = buf.read_bytes();
            let mut padded = vec![0u8; src.len() + 16];
            padded[1..1 + src.len()].copy_from_slice(&src);
            let full = device
                .buffer_from_bytes(&padded)
                .map_err(|e| gpu_err("moe_sk4_r8 mis buf", e))?;
            full.byte_slice(1, src.len())
                .map_err(|e| gpu_err("moe_sk4_r8 mis slice", e))
        };
        let g_p_mis = mis_pad(&g_p)?;
        let g_s_mis = mis_pad(&g_s)?;

        for &m in &[2usize, 5, 8] {
            let mut logits = vec![-8.0f32; m * NUM_EXPERTS];
            let mut ids = Vec::with_capacity(m * TOP_K);
            let mut wts = Vec::with_capacity(m * TOP_K);
            for t in 0..m {
                let e0 = t % NUM_EXPERTS;
                let e1 = (t + 1) % NUM_EXPERTS;
                let l0 = 2.4f32 + 0.05 * (t as f32);
                let l1 = 1.3f32 + 0.03 * (t as f32);
                logits[t * NUM_EXPERTS + e0] = l0;
                logits[t * NUM_EXPERTS + e1] = l1;
                let max_l = l0.max(l1);
                let mut sum_exp = 0.0f64;
                for &lv in &logits[t * NUM_EXPERTS..(t + 1) * NUM_EXPERTS] {
                    sum_exp += ((lv - max_l) as f64).exp();
                }
                let p0 = ((l0 - max_l) as f64).exp() / sum_exp;
                let p1 = ((l1 - max_l) as f64).exp() / sum_exp;
                let norm = p0 + p1;
                ids.push(e0 as u32);
                ids.push(e1 as u32);
                wts.push((p0 / norm) as f32);
                wts.push((p1 / norm) as f32);
            }
            let logits_buf = device
                .buffer_from_bytes(&f32_bytes(&logits))
                .map_err(|e| gpu_err("moe_sk4_r8 logits", e))?;

            let x_slice = &x_all[..m * D];
            let x_f16_bits: Vec<u16> = x_slice
                .iter()
                .map(|&v| gated_hc_suites::f32_to_f16_bits(v))
                .collect();
            let x_f16_f32: Vec<f32> = x_f16_bits.iter().map(|&b| f16_to_f32(b)).collect();
            let x_half_buf = device
                .buffer_from_bytes(&u16_bytes(&x_f16_bits))
                .map_err(|e| gpu_err("moe_sk4_r8 x_half", e))?;
            let x_half_act = RawF16Act::unpadded(x_half_buf, m, D)
                .map_err(|e| gpu_err("moe_sk4_r8 x_half_act", e))?;
            let x_view = x_buf_full
                .f32_rows(0, m, D)
                .map_err(|e| gpu_err("moe_sk4_r8 x_view", e))?;
            let out_view = out_buf_full
                .f32_rows(0, m, D)
                .map_err(|e| gpu_err("moe_sk4_r8 out_view", e))?;

            let mut want = vec![0.0f32; m * D];
            for t in 0..m {
                let xr = &x_f16_f32[t * D..(t + 1) * D];
                let mut acc = vec![0.0f64; D];
                for s in 0..TOP_K {
                    let e = ids[t * TOP_K + s] as usize;
                    let rw = f64::from(wts[t * TOP_K + s]);
                    let mut inter = vec![0.0f64; INTER];
                    for c in 0..INTER {
                        let gr = &g_deq[(e * INTER + c) * D..][..D];
                        let ur = &u_deq[(e * INTER + c) * D..][..D];
                        let mut gv = 0.0f64;
                        let mut uv = 0.0f64;
                        for k in 0..D {
                            let xv = f64::from(xr[k]);
                            gv += xv * f64::from(gr[k]);
                            uv += xv * f64::from(ur[k]);
                        }
                        let a = (gv / (1.0 + (-gv).exp())) * uv;
                        inter[c] =
                            f64::from(f16_to_f32(gated_hc_suites::f32_to_f16_bits(a as f32)));
                    }
                    for c in 0..D {
                        let dr = &w2_deq[(e * D + c) * INTER..][..INTER];
                        let mut dv = 0.0f64;
                        for k in 0..INTER {
                            dv += inter[k] * f64::from(dr[k]);
                        }
                        acc[c] += rw * dv;
                    }
                }
                for c in 0..D {
                    want[t * D + c] = acc[c] as f32;
                }
            }

            let w2_q4 = MoeExpertWeights::Affine {
                bits: 4,
                packed: &w2_p,
                scales: &w2_s,
                biases: &w2_b,
            };
            for &(aligned_tag, gp_ref, gs_ref) in
                &[("aligned", &g_p, &g_s), ("misaligned", &g_p_mis, &g_s_mis)]
            {
                let w13_split = MoeW13Weights::SplitAffine {
                    bits: 4,
                    gate_packed: gp_ref,
                    gate_scales: gs_ref,
                    gate_biases: &g_b,
                    up_packed: &u_p,
                    up_scales: &u_s,
                    up_biases: &u_b,
                };
                let label = format!("moe_matrix(split_q4_sk4_r8_{aligned_tag},M={m})");
                let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_epilogue(
                    &enc,
                    &logits_buf,
                    None,
                    MoeScoringKind::Softmax,
                    1.0,
                    true,
                    &x_view,
                    Some(x_half_act.clone()),
                    w13_split,
                    w2_q4,
                    &ws,
                    ts,
                    m,
                    NUM_EXPERTS,
                    TOP_K,
                    D,
                    INTER,
                    MoeActivationKind::SwiGlu,
                    MoeCombineEpilogue::PlainOut(&out_view),
                )
                .map_err(|e| gpu_err(&label, e))?;
                enc.finish().map_err(|e| gpu_err(&label, e))?;

                let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;

                if m == 8 && aligned_tag == "aligned" {
                    let mut pert = out_view
                        .read_f32()
                        .map_err(|e| gpu_err("moe_sk4_r8 neg_ctrl read", e))?;
                    if check_parity(
                        "moe_matrix(split_q4_sk4_r8_neg_ctrl)",
                        &want,
                        &mut pert,
                        TOL_ABS,
                        TOL_REL,
                        true,
                    )
                    .is_ok()
                    {
                        return Err(
                            "moe_matrix split_q4_sk4_r8 negative control was not rejected".into(),
                        );
                    }
                }
            }
        }

        // Single-dispatch chained `w13 -> w2` (`moe_gemm_split_q4_chained_tensor_sk4_r8`):
        // explicitly exercises heterogeneous per-expert `row_count in {1, 2, 3, 5, 8}` across
        // multiple experts (`E = 8, top_k = 2, D = 256, INTER = 128`), exact parity against
        // separate `sk4_r8` `w13 + w2`, FP64 reference parity, both normal (`polls = 4096`) and
        // forced-`GivenUp` (`polls = 0`) handoff modes, back-to-back multi-layer counter
        // self-reset verification, and a corrupted-weight negative control.
        const CH_EXPERTS: usize = 8;
        const CH_TOPK: usize = 2;
        const CH_D: usize = 256;
        const CH_INTER: usize = 128;
        const CH_MAX_M: usize = 8;

        let ch_ws =
            MoeGroupedWorkspace::allocate(&device, CH_MAX_M, CH_EXPERTS, CH_TOPK, CH_D, CH_INTER)
                .map_err(|e| gpu_err("moe_chained_r8 ws", e))?;
        let ch_ts = MoeTensorPrefillScratch::allocate_with_inter(
            &device, CH_MAX_M, CH_TOPK, CH_D, CH_INTER,
        )
        .map_err(|e| gpu_err("moe_chained_r8 scratch", e))?;
        let ctrs_bytes = moe_chained_r8_counters_bytes(CH_EXPERTS, CH_D)
            .ok_or_else(|| "moe_chained_r8_counters_bytes returned None".to_owned())?;
        let mut ch_ctrs = device
            .buffer(ctrs_bytes)
            .map_err(|e| gpu_err("moe_chained_r8 counters", e))?;
        ch_ctrs.zero();

        let (ch_gp, ch_gs, ch_gb, ch_g_deq) =
            make_affine(4, CH_EXPERTS * CH_INTER, CH_D, 9201, 0.25)?;
        let (ch_up, ch_us, ch_ub, ch_u_deq) =
            make_affine(4, CH_EXPERTS * CH_INTER, CH_D, 9202, 0.25)?;
        let (ch_w2p, ch_w2s, ch_w2b, ch_w2_deq) =
            make_affine(4, CH_EXPERTS * CH_D, CH_INTER, 9203, 0.25)?;
        let ch_x_all = prng_f32(CH_MAX_M * CH_D, 9204, 0.75);
        let ch_x_buf = device
            .buffer_from_bytes(&f32_bytes(&ch_x_all))
            .map_err(|e| gpu_err("moe_chained_r8 x_buf", e))?;
        let ch_out_sep = device
            .buffer(CH_MAX_M * CH_D * 4)
            .map_err(|e| gpu_err("moe_chained_r8 out_sep", e))?;
        let ch_out_chained = device
            .buffer(CH_MAX_M * CH_D * 4)
            .map_err(|e| gpu_err("moe_chained_r8 out_chained", e))?;

        let ch_w13 = MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed: &ch_gp,
            gate_scales: &ch_gs,
            gate_biases: &ch_gb,
            up_packed: &ch_up,
            up_scales: &ch_us,
            up_biases: &ch_ub,
        };
        let ch_w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &ch_w2p,
            scales: &ch_w2s,
            biases: &ch_w2b,
        };

        // Routing plans hitting every target `row_count in {1, 2, 3, 5, 8}`:
        // - M=2: E0=2 (GEMV r2), E1=1, E2=1 (GEMV r1)
        // - M=3: E0=3 (MMA r8),  E1=1, E2=1, E3=1 (GEMV r1)
        // - M=5: E0=5 (MMA r8),  E1=2 (GEMV r2), E2=1, E3=1, E4=1 (GEMV r1)
        // - M=8: E0=8 (MMA r8),  E1=3 (MMA r8),  E2=2 (GEMV r2), E3=1, E4=1, E5=1 (GEMV r1)
        let ch_plans: &[(usize, &[(usize, usize)])] = &[
            (2, &[(0, 1), (0, 2)]),
            (3, &[(0, 1), (0, 2), (0, 3)]),
            (5, &[(0, 1), (0, 1), (0, 2), (0, 3), (0, 4)]),
            (
                8,
                &[
                    (0, 1),
                    (0, 1),
                    (0, 1),
                    (0, 2),
                    (0, 2),
                    (0, 3),
                    (0, 4),
                    (0, 5),
                ],
            ),
        ];

        for &(m, pairs) in ch_plans {
            let mut logits = vec![-9.0f32; m * CH_EXPERTS];
            let mut ids = Vec::with_capacity(m * CH_TOPK);
            let mut wts = Vec::with_capacity(m * CH_TOPK);
            for (t, &(e0, e1)) in pairs.iter().enumerate() {
                let l0 = 2.6f32 + 0.04 * (t as f32);
                let l1 = 1.4f32 + 0.03 * (t as f32);
                logits[t * CH_EXPERTS + e0] = l0;
                logits[t * CH_EXPERTS + e1] = l1;
                let max_l = l0.max(l1);
                let mut sum_exp = 0.0f64;
                for &lv in &logits[t * CH_EXPERTS..(t + 1) * CH_EXPERTS] {
                    sum_exp += ((lv - max_l) as f64).exp();
                }
                let p0 = ((l0 - max_l) as f64).exp() / sum_exp;
                let p1 = ((l1 - max_l) as f64).exp() / sum_exp;
                let norm = p0 + p1;
                ids.push(e0 as u32);
                ids.push(e1 as u32);
                wts.push((p0 / norm) as f32);
                wts.push((p1 / norm) as f32);
            }
            let logits_buf = device
                .buffer_from_bytes(&f32_bytes(&logits))
                .map_err(|e| gpu_err("moe_chained_r8 logits", e))?;
            let x_f16_bits: Vec<u16> = ch_x_all[..m * CH_D]
                .iter()
                .map(|&v| gated_hc_suites::f32_to_f16_bits(v))
                .collect();
            let x_f16_f32: Vec<f32> = x_f16_bits.iter().map(|&b| f16_to_f32(b)).collect();
            let x_half_buf = device
                .buffer_from_bytes(&u16_bytes(&x_f16_bits))
                .map_err(|e| gpu_err("moe_chained_r8 x_half", e))?;
            let x_half_act = RawF16Act::unpadded(x_half_buf, m, CH_D)
                .map_err(|e| gpu_err("moe_chained_r8 x_half_act", e))?;
            let x_view = ch_x_buf
                .f32_rows(0, m, CH_D)
                .map_err(|e| gpu_err("moe_chained_r8 x_view", e))?;
            let out_sep_view = ch_out_sep
                .f32_rows(0, m, CH_D)
                .map_err(|e| gpu_err("moe_chained_r8 out_sep_view", e))?;
            let out_ch_view = ch_out_chained
                .f32_rows(0, m, CH_D)
                .map_err(|e| gpu_err("moe_chained_r8 out_ch_view", e))?;

            let mut want = vec![0.0f32; m * CH_D];
            for t in 0..m {
                let xr = &x_f16_f32[t * CH_D..(t + 1) * CH_D];
                let mut acc = vec![0.0f64; CH_D];
                for s in 0..CH_TOPK {
                    let e = ids[t * CH_TOPK + s] as usize;
                    let rw = f64::from(wts[t * CH_TOPK + s]);
                    let mut inter = vec![0.0f64; CH_INTER];
                    for c in 0..CH_INTER {
                        let gr = &ch_g_deq[(e * CH_INTER + c) * CH_D..][..CH_D];
                        let ur = &ch_u_deq[(e * CH_INTER + c) * CH_D..][..CH_D];
                        let mut gv = 0.0f64;
                        let mut uv = 0.0f64;
                        for k in 0..CH_D {
                            let xv = f64::from(xr[k]);
                            gv += xv * f64::from(gr[k]);
                            uv += xv * f64::from(ur[k]);
                        }
                        let a = (gv / (1.0 + (-gv).exp())) * uv;
                        inter[c] =
                            f64::from(f16_to_f32(gated_hc_suites::f32_to_f16_bits(a as f32)));
                    }
                    for c in 0..CH_D {
                        let dr = &ch_w2_deq[(e * CH_D + c) * CH_INTER..][..CH_INTER];
                        let mut dv = 0.0f64;
                        for k in 0..CH_INTER {
                            dv += inter[k] * f64::from(dr[k]);
                        }
                        acc[c] += rw * dv;
                    }
                }
                for c in 0..CH_D {
                    want[t * CH_D + c] = acc[c] as f32;
                }
            }

            // Reference separate `sk4_r8` `w13 + w2` dispatch.
            let sep_label = format!("moe_matrix(split_q4_sep_sk4_r8,M={m})");
            let enc_sep = device.encode().map_err(|e| gpu_err(&sep_label, e))?;
            encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_epilogue(
                &enc_sep,
                &logits_buf,
                None,
                MoeScoringKind::Softmax,
                1.0,
                true,
                &x_view,
                Some(x_half_act.clone()),
                ch_w13,
                ch_w2,
                &ch_ws,
                &ch_ts,
                m,
                CH_EXPERTS,
                CH_TOPK,
                CH_D,
                CH_INTER,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::PlainOut(&out_sep_view),
            )
            .map_err(|e| gpu_err(&sep_label, e))?;
            enc_sep.finish().map_err(|e| gpu_err(&sep_label, e))?;
            let mut got_sep = out_sep_view
                .read_f32()
                .map_err(|e| gpu_err(&sep_label, e))?;
            let (a, r) = check_parity(&sep_label, &want, &mut got_sep, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            // Single-dispatch chained `w13 -> w2` under BOTH normal polling (`None` -> 4096)
            // and `Some(0)` (forcing the deadlock-free `GivenUp` fallback handoff path).
            for &(mode_tag, polls_opt) in &[("ready", None), ("given_up", Some(0u32))] {
                let ch_label = format!("moe_matrix(split_q4_chained_sk4_r8_{mode_tag},M={m})");
                let enc_ch = device.encode().map_err(|e| gpu_err(&ch_label, e))?;
                // Run two consecutive chained dispatches back-to-back in one encoder to prove
                // zero stale counter state across layers.
                for _layer in 0..2 {
                    encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue(
                        &enc_ch,
                        &logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &x_view,
                        Some(x_half_act.clone()),
                        ch_w13,
                        ch_w2,
                        &ch_ws,
                        &ch_ts,
                        Some(&ch_ctrs),
                        polls_opt,
                        m,
                        CH_EXPERTS,
                        CH_TOPK,
                        CH_D,
                        CH_INTER,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_ch_view),
                    )
                    .map_err(|e| gpu_err(&ch_label, e))?;
                }
                enc_ch.finish().map_err(|e| gpu_err(&ch_label, e))?;

                // Verify planner emitted a strict 1D grid `((G + D) * live, 1, 1)` in
                // `indirect_args[6..9]` (critical for Apple Silicon linear TG launch order).
                let ia_bytes = ch_ws.indirect_args.read_bytes();
                let ia6 = u32::from_le_bytes(ia_bytes[24..28].try_into().unwrap());
                let ia7 = u32::from_le_bytes(ia_bytes[28..32].try_into().unwrap());
                let ia8 = u32::from_le_bytes(ia_bytes[32..36].try_into().unwrap());
                let gd = ((CH_INTER / 16) + (CH_D / 32)) as u32;
                if ia6 == 0 || ia6 % gd != 0 || ia7 != 1 || ia8 != 1 {
                    return Err(format!(
                        "{ch_label}: expected strict 1D indirect grid ((G+D)*live, 1, 1) with G+D={gd}, got ({ia6}, {ia7}, {ia8})"
                    ));
                }

                // Every handoff counter word must self-reset cleanly to 0 after the dispatch.
                let ctr_bytes = ch_ctrs.read_bytes();
                if ctr_bytes.iter().any(|&b| b != 0) {
                    return Err(format!(
                        "{ch_label}: chained handoff counters did not self-reset to 0"
                    ));
                }

                let mut got_ch = out_ch_view.read_f32().map_err(|e| gpu_err(&ch_label, e))?;
                // 1. Parity against FP64 CPU reference.
                let (a_fp64, r_fp64) =
                    check_parity(&ch_label, &want, &mut got_ch, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(a_fp64);
                worst_rel = worst_rel.max(r_fp64);
                // 2. Tight parity against separate `sk4_r8` `w13 + w2` (exact same math).
                let vs_sep_label = format!("{ch_label}_vs_sep");
                let _ = check_parity(&vs_sep_label, &got_sep, &mut got_ch, 1.0e-5, 1.0e-5, false)?;
                cases += 1;

                if m == 8 && mode_tag == "ready" {
                    let mut pert = out_ch_view
                        .read_f32()
                        .map_err(|e| gpu_err("moe_chained_r8 neg_ctrl read", e))?;
                    if check_parity(
                        "moe_matrix(split_q4_chained_sk4_r8_neg_ctrl)",
                        &want,
                        &mut pert,
                        TOL_ABS,
                        TOL_REL,
                        true,
                    )
                    .is_ok()
                    {
                        return Err(
                            "moe_matrix split_q4_chained_sk4_r8 negative control was not rejected"
                                .into(),
                        );
                    }
                }
            }
        }
    }

    let (stream_cases, stream_abs, stream_rel) =
        verify_moe_split_w13_streaming(&device, inject_perturbation)?;
    cases += stream_cases;
    worst_abs = worst_abs.max(stream_abs);
    worst_rel = worst_rel.max(stream_rel);

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

/// Verify native zero-staging `SplitAffine` (`Q4G64`) and `SplitBf16` partial-wave
/// `MoeLayerSlotPool::allocate_split` execution (`slots == top_k`, multi-wave scatter +
/// `encode_moe_combine_canonical`), 100%-hit `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1`,
/// and negative controls on `wave_assign`, `slot_ids`, corrupted `wave_slot_ids`, and output.
fn verify_moe_split_w13_streaming(
    device: &Device,
    inject_perturbation: bool,
) -> Result<(usize, f32, f32), String> {
    use metal::nn::activation::RawF16Act;
    use metal::nn::loop_ops::{
        encode_moe_route_topk, MoeActivationKind, MoeGroupedWorkspace, MoeScoringKind,
    };
    use metal::nn::moe::{
        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue,
        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave,
        encode_moe_bucketed_gemm_tensor_w4a8_w13_wave,
        encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue, encode_moe_bucketed_gemm_w13_wave,
        encode_moe_bucketed_gemm_w13_with_epilogue, encode_moe_combine_canonical,
        encode_moe_indirect_gemv_w13_wave, encode_moe_indirect_gemv_w13_with_epilogue,
        encode_moe_preplanned_indirect_gemv_w13_with_shared_r1, MoeCombineEpilogue,
        MoeSharedQ4Weights,
    };
    use metal::nn::moe_pool::{
        MoeLayerSlotPool, MoeSlotPrecision, MoeSlotWriteTarget, MoeStreamWorkspace, MoeW13Layout,
        SLOT_ABSENT,
    };
    use metal::nn::relpos_prefill::MoeTensorPrefillScratch;

    const D: usize = 256;
    const INTER: usize = 128;
    const NUM_EXPERTS: usize = 16;
    const TOP_K: usize = 4;
    const SLOT_COUNT_MULTI: usize = TOP_K;
    const MAX_TOKENS: usize = 19;
    const GATE_CAP: f32 = 4.0;
    const UP_CAP: f32 = 25.0;
    const TOL_ABS: f32 = 3.0e-2;
    const TOL_REL: f32 = 5.0e-2;

    let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let situ = MoeActivationKind::Situ {
        gate_softcap: GATE_CAP,
        up_softcap: UP_CAP,
    };

    let make_q4_raw = |experts: usize,
                       rows: usize,
                       cols: usize,
                       seed: u64,
                       scale_amp: f32|
     -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
        let total_rows = experts * rows;
        let groups = cols / 64;
        let mut codes = vec![0u8; total_rows * cols];
        let mut rng = seed | 1;
        for c in &mut codes {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *c = ((rng >> 33) as u32 & 0x0F) as u8;
        }
        let scales_u16: Vec<u16> = prng_f32(total_rows * groups, seed + 1, scale_amp)
            .into_iter()
            .map(|v| bf16_bits(v.abs() + scale_amp * 0.25))
            .collect();
        let biases_u16: Vec<u16> = scales_u16
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let jitter = if i % 2 == 0 { 0.015 } else { -0.015 };
                bf16_bits(-7.5 * bf16_val(s) + jitter)
            })
            .collect();
        let mut dequant = vec![0.0f32; total_rows * cols];
        for r in 0..total_rows {
            for g in 0..groups {
                let s = bf16_val(scales_u16[r * groups + g]);
                let b = bf16_val(biases_u16[r * groups + g]);
                let base = r * cols + g * 64;
                for j in 0..64 {
                    dequant[base + j] = (codes[base + j] as f32) * s + b;
                }
            }
        }
        let packed = u32_bytes(&pack_q4_codes(&codes));
        (
            packed,
            u16_bytes(&scales_u16),
            u16_bytes(&biases_u16),
            dequant,
        )
    };

    let check_target_align16 =
        |target: MoeSlotWriteTarget<'_>, label: &str| -> Result<(), String> {
            let aligned = match target {
                MoeSlotWriteTarget::Affine {
                    packed_offset,
                    scales_offset,
                    biases_offset,
                    ..
                } => {
                    packed_offset.is_multiple_of(16)
                        && scales_offset.is_multiple_of(16)
                        && biases_offset.is_multiple_of(16)
                }
                MoeSlotWriteTarget::Dense { weight_offset, .. } => weight_offset.is_multiple_of(16),
                MoeSlotWriteTarget::Mxfp4 {
                    packed_offset,
                    scales_offset,
                    ..
                } => packed_offset.is_multiple_of(16) && scales_offset.is_multiple_of(16),
            };
            if !aligned {
                return Err(format!(
                    "{label}: slot write target offset is not 16-byte aligned"
                ));
            }
            Ok(())
        };

    let ws_full = MoeGroupedWorkspace::allocate(device, MAX_TOKENS, NUM_EXPERTS, TOP_K, D, INTER)
        .map_err(|e| gpu_err("moe_split_stream ws_full", e))?;
    let mut ws_stream =
        MoeGroupedWorkspace::allocate(device, MAX_TOKENS, NUM_EXPERTS, TOP_K, D, INTER)
            .map_err(|e| gpu_err("moe_split_stream ws_stream", e))?;
    let tensor_pair = if device.supports_moe_tensor_gemm() {
        Some((
            MoeTensorPrefillScratch::allocate_with_inter(device, MAX_TOKENS, TOP_K, D, INTER)
                .map_err(|e| gpu_err("moe_split_stream ts_full", e))?,
            MoeTensorPrefillScratch::allocate_with_inter(device, MAX_TOKENS, TOP_K, D, INTER)
                .map_err(|e| gpu_err("moe_split_stream ts_stream", e))?,
        ))
    } else {
        None
    };
    let mut stream_ws = MoeStreamWorkspace::allocate(device, MAX_TOKENS, TOP_K, D)
        .map_err(|e| gpu_err("moe_split_stream stream_ws", e))?;

    let x_all = prng_f32(MAX_TOKENS * D, 12_101, 0.75);
    let mut logits_all = prng_f32(MAX_TOKENS * NUM_EXPERTS, 12_102, 0.85);
    for t in 0..MAX_TOKENS {
        for k in 0..TOP_K {
            let fav = (t * 3 + k * 5) % NUM_EXPERTS;
            logits_all[t * NUM_EXPERTS + fav] += 4.5;
        }
    }
    let x_buf = device
        .buffer_from_bytes(&f32_bytes(&x_all))
        .map_err(|e| gpu_err("moe_split_stream x_buf", e))?;
    let x_f16_bits: Vec<u16> = x_all
        .iter()
        .map(|&v| gated_hc_suites::f32_to_f16_bits(v))
        .collect();
    let x_half_buf = device
        .buffer_from_bytes(&u16_bytes(&x_f16_bits))
        .map_err(|e| gpu_err("moe_split_stream x_half_buf", e))?;
    let logits_buf = device
        .buffer_from_bytes(&f32_bytes(&logits_all))
        .map_err(|e| gpu_err("moe_split_stream logits_buf", e))?;

    #[derive(Clone, Copy, Debug)]
    enum StreamPrec {
        SplitQ4G64,
        SplitBf16,
    }

    #[derive(Clone, Copy, Debug)]
    enum StreamPath {
        IndirectGemv,
        BucketedHmma,
        TensorF16,
        TensorW4A8,
    }

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    for prec_kind in [StreamPrec::SplitQ4G64, StreamPrec::SplitBf16] {
        let (
            slot_prec,
            gate_p,
            up_p,
            gate_s,
            up_s,
            gate_b,
            up_b,
            w2_p,
            w2_s,
            w2_b,
            hp,
            hsb,
            w2p,
            w2sb,
            w13_ref,
            w2_ref,
        ) = match prec_kind {
            StreamPrec::SplitQ4G64 => {
                let sp = MoeSlotPrecision::from_affine_geometry(4, D, INTER)
                    .map_err(|e| gpu_err("moe_split_stream q4 prec", e))?;
                let (gp, gs, gb, gdq) = make_q4_raw(NUM_EXPERTS, INTER, D, 12_201, 0.025);
                let (up, us, ub, udq) = make_q4_raw(NUM_EXPERTS, INTER, D, 12_202, 0.025);
                let (wp, ws, wb, wdq) = make_q4_raw(NUM_EXPERTS, D, INTER, 12_203, 0.025);
                let mut w13_dq = Vec::with_capacity(NUM_EXPERTS * 2 * INTER * D);
                for e in 0..NUM_EXPERTS {
                    for r in 0..INTER {
                        let off = (e * INTER + r) * D;
                        w13_dq.extend_from_slice(&gdq[off..off + D]);
                        w13_dq.extend_from_slice(&udq[off..off + D]);
                    }
                }
                (
                    sp,
                    gp,
                    up,
                    gs,
                    us,
                    gb,
                    ub,
                    wp,
                    ws,
                    wb,
                    INTER * (D / 64) * 32,
                    INTER * (D / 64) * 2,
                    D * (INTER / 64) * 32,
                    D * (INTER / 64) * 2,
                    w13_dq,
                    wdq,
                )
            }
            StreamPrec::SplitBf16 => {
                let sp = MoeSlotPrecision::from_bf16_geometry(D, INTER)
                    .map_err(|e| gpu_err("moe_split_stream bf16 prec", e))?;
                let gu16: Vec<u16> = prng_f32(NUM_EXPERTS * INTER * D, 12_301, 0.15)
                    .into_iter()
                    .map(bf16_bits)
                    .collect();
                let uu16: Vec<u16> = prng_f32(NUM_EXPERTS * INTER * D, 12_302, 0.15)
                    .into_iter()
                    .map(bf16_bits)
                    .collect();
                let w2u16: Vec<u16> = prng_f32(NUM_EXPERTS * D * INTER, 12_303, 0.15)
                    .into_iter()
                    .map(bf16_bits)
                    .collect();
                let mut w13_dq = Vec::with_capacity(NUM_EXPERTS * 2 * INTER * D);
                for e in 0..NUM_EXPERTS {
                    for r in 0..INTER {
                        let off = (e * INTER + r) * D;
                        for k in 0..D {
                            w13_dq.push(bf16_val(gu16[off + k]));
                        }
                        for k in 0..D {
                            w13_dq.push(bf16_val(uu16[off + k]));
                        }
                    }
                }
                let w2_dq: Vec<f32> = w2u16.iter().map(|&b| bf16_val(b)).collect();
                (
                    sp,
                    u16_bytes(&gu16),
                    u16_bytes(&uu16),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    u16_bytes(&w2u16),
                    Vec::new(),
                    Vec::new(),
                    INTER * D * 2,
                    0usize,
                    D * INTER * 2,
                    0usize,
                    w13_dq,
                    w2_dq,
                )
            }
        };

        let load_pairs =
            |pool: &mut MoeLayerSlotPool, pairs: &[(u32, u32)]| -> Result<(), String> {
                for &(eid, slot) in pairs {
                    let e = eid as usize;
                    let s = slot as usize;
                    let g_sb = (hsb > 0).then(|| {
                        (
                            &gate_s[e * hsb..(e + 1) * hsb],
                            &gate_b[e * hsb..(e + 1) * hsb],
                        )
                    });
                    let u_sb = (hsb > 0)
                        .then(|| (&up_s[e * hsb..(e + 1) * hsb], &up_b[e * hsb..(e + 1) * hsb]));
                    let w_sb = (w2sb > 0).then(|| {
                        (
                            &w2_s[e * w2sb..(e + 1) * w2sb],
                            &w2_b[e * w2sb..(e + 1) * w2sb],
                        )
                    });
                    pool.write_w13_gate_slot_bytes(s, &gate_p[e * hp..(e + 1) * hp], g_sb)
                        .map_err(|err| gpu_err("moe_split_stream write gate", err))?;
                    pool.write_w13_up_slot_bytes(s, &up_p[e * hp..(e + 1) * hp], u_sb)
                        .map_err(|err| gpu_err("moe_split_stream write up", err))?;
                    pool.write_w2_slot_bytes(s, &w2_p[e * w2p..(e + 1) * w2p], w_sb)
                        .map_err(|err| gpu_err("moe_split_stream write w2", err))?;
                }
                Ok(())
            };

        let mut full_pool = MoeLayerSlotPool::allocate_split(device, NUM_EXPERTS, slot_prec)
            .map_err(|e| gpu_err("moe_split_stream full_pool", e))?;
        let mut multi_pool = MoeLayerSlotPool::allocate_split(device, SLOT_COUNT_MULTI, slot_prec)
            .map_err(|e| gpu_err("moe_split_stream multi_pool", e))?;
        if full_pool.w13_layout() != MoeW13Layout::Split
            || multi_pool.w13_layout() != MoeW13Layout::Split
        {
            return Err("moe_split_stream: expected MoeW13Layout::Split".into());
        }
        for s in 0..SLOT_COUNT_MULTI {
            check_target_align16(
                multi_pool
                    .w13_gate_slot_target(s)
                    .map_err(|e| gpu_err("moe_split_stream gate target", e))?,
                "moe_split_stream gate_target",
            )?;
            check_target_align16(
                multi_pool
                    .w13_up_slot_target(s)
                    .map_err(|e| gpu_err("moe_split_stream up target", e))?,
                "moe_split_stream up_target",
            )?;
            check_target_align16(
                multi_pool
                    .w2_slot_target(s)
                    .map_err(|e| gpu_err("moe_split_stream w2 target", e))?,
                "moe_split_stream w2_target",
            )?;
        }
        let all_pairs: Vec<(u32, u32)> = (0..NUM_EXPERTS).map(|e| (e as u32, e as u32)).collect();
        load_pairs(&mut full_pool, &all_pairs)?;

        let mut paths = vec![
            (1usize, StreamPath::IndirectGemv),
            (7usize, StreamPath::IndirectGemv),
            (MAX_TOKENS, StreamPath::BucketedHmma),
        ];
        if tensor_pair.is_some() {
            paths.push((MAX_TOKENS, StreamPath::TensorF16));
            if matches!(prec_kind, StreamPrec::SplitQ4G64) {
                paths.push((MAX_TOKENS, StreamPath::TensorW4A8));
            }
        }

        for (tokens, path) in paths {
            let total_assign = tokens * TOP_K;
            let x_view = x_buf
                .byte_slice(0, tokens * D * 4)
                .map_err(|e| gpu_err("moe_split_stream x_view", e))?;
            let xh_view = x_half_buf
                .byte_slice(0, tokens * D * 2)
                .map_err(|e| gpu_err("moe_split_stream xh_view", e))?;
            let logits_view = logits_buf
                .byte_slice(0, tokens * NUM_EXPERTS * 4)
                .map_err(|e| gpu_err("moe_split_stream logits_view", e))?;
            let label = format!("moe_split_w13({prec_kind:?},{path:?},M={tokens})");

            let enc_r = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_moe_route_topk(
                &enc_r,
                &logits_view,
                None,
                &ws_full.topk_ids,
                &ws_full.topk_weights,
                tokens,
                NUM_EXPERTS,
                TOP_K,
                MoeScoringKind::Sigmoid,
                1.0,
                true,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc_r.finish().map_err(|e| gpu_err(&label, e))?;

            let ids = ws_full
                .topk_ids
                .read_u32()
                .map_err(|e| gpu_err(&label, e))?[..total_assign]
                .to_vec();
            let wts = ws_full
                .topk_weights
                .read_f32()
                .map_err(|e| gpu_err(&label, e))?[..total_assign]
                .to_vec();
            ws_stream
                .topk_weights
                .write_f32(&wts)
                .map_err(|e| gpu_err(&label, e))?;

            // FullResident reference over native split-w13 pool.
            let out_full = device
                .buffer(tokens * D * 4)
                .map_err(|e| gpu_err(&label, e))?;
            let full_w13 = full_pool.w13_split_view().map_err(|e| gpu_err(&label, e))?;
            let full_w2 = full_pool.w2_view();
            let enc_f = device.encode().map_err(|e| gpu_err(&label, e))?;
            match path {
                StreamPath::IndirectGemv => encode_moe_indirect_gemv_w13_with_epilogue(
                    &enc_f,
                    &x_view,
                    full_w13,
                    full_w2,
                    &ws_full,
                    tokens,
                    NUM_EXPERTS,
                    TOP_K,
                    D,
                    INTER,
                    situ,
                    MoeCombineEpilogue::PlainOut(&out_full),
                ),
                StreamPath::BucketedHmma => encode_moe_bucketed_gemm_w13_with_epilogue(
                    &enc_f,
                    &x_view,
                    full_w13,
                    full_w2,
                    &ws_full,
                    tokens,
                    NUM_EXPERTS,
                    TOP_K,
                    D,
                    INTER,
                    situ,
                    MoeCombineEpilogue::PlainOut(&out_full),
                ),
                StreamPath::TensorF16 => {
                    let (ref ts_full, _) = tensor_pair.as_ref().expect("checked");
                    let xh_act = RawF16Act::unpadded(xh_view.clone(), tokens, D)
                        .map_err(|e| gpu_err(&label, e))?;
                    encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                        &enc_f,
                        &x_view,
                        Some(xh_act),
                        full_w13,
                        full_w2,
                        &ws_full,
                        ts_full,
                        tokens,
                        NUM_EXPERTS,
                        TOP_K,
                        D,
                        INTER,
                        situ,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                }
                StreamPath::TensorW4A8 => {
                    let (ref ts_full, _) = tensor_pair.as_ref().expect("checked");
                    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                        &enc_f,
                        &x_view,
                        full_w13,
                        full_w2,
                        &ws_full,
                        ts_full,
                        tokens,
                        NUM_EXPERTS,
                        TOP_K,
                        D,
                        INTER,
                        situ,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                }
            }
            .map_err(|e| gpu_err(&label, e))?;
            enc_f.finish().map_err(|e| gpu_err(&label, e))?;
            let full_out = out_full.read_f32().map_err(|e| gpu_err(&label, e))?;

            // Helper to encode one wave on a given pool and return `expert_y_bf16`.
            let encode_wave = |enc: &metal::nn::Encoder<'_>,
                               wave_topk: &Buffer,
                               pool: &MoeLayerSlotPool,
                               slot_count: usize,
                               wave_assign: usize|
             -> Result<bool, String> {
                let w13 = pool.w13_split_view().map_err(|e| gpu_err(&label, e))?;
                let w2 = pool.w2_view();
                match path {
                    StreamPath::IndirectGemv => encode_moe_indirect_gemv_w13_wave(
                        enc,
                        wave_topk,
                        &x_view,
                        w13,
                        w2,
                        &ws_stream,
                        tokens,
                        slot_count,
                        TOP_K,
                        wave_assign,
                        D,
                        INTER,
                        situ,
                    ),
                    StreamPath::BucketedHmma => encode_moe_bucketed_gemm_w13_wave(
                        enc,
                        wave_topk,
                        &x_view,
                        w13,
                        w2,
                        &ws_stream,
                        tokens,
                        slot_count,
                        TOP_K,
                        wave_assign,
                        D,
                        INTER,
                        situ,
                    ),
                    StreamPath::TensorF16 => {
                        let (_, ref ts_stream) = tensor_pair.as_ref().expect("checked");
                        let xh_act = RawF16Act::unpadded(xh_view.clone(), tokens, D)
                            .map_err(|e| gpu_err(&label, e))?;
                        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
                            enc,
                            wave_topk,
                            &x_view,
                            Some(xh_act),
                            w13,
                            w2,
                            &ws_stream,
                            ts_stream,
                            tokens,
                            slot_count,
                            TOP_K,
                            wave_assign,
                            D,
                            INTER,
                            situ,
                        )
                    }
                    StreamPath::TensorW4A8 => {
                        let (_, ref ts_stream) = tensor_pair.as_ref().expect("checked");
                        encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
                            enc,
                            wave_topk,
                            &x_view,
                            w13,
                            w2,
                            &ws_stream,
                            ts_stream,
                            tokens,
                            slot_count,
                            TOP_K,
                            wave_assign,
                            D,
                            INTER,
                            situ,
                        )
                    }
                }
                .map_err(|e| gpu_err(&label, e))
            };

            // 1. Pre-dispatch `wave_assign` out-of-bounds negative control.
            {
                let enc_bad = device.encode().map_err(|e| gpu_err(&label, e))?;
                if encode_wave(
                    &enc_bad,
                    stream_ws.wave_topk_buffer(0),
                    &multi_pool,
                    SLOT_COUNT_MULTI,
                    total_assign + 1,
                )
                .is_ok()
                {
                    let _ = enc_bad.finish();
                    return Err(format!(
                        "{label}: out-of-bounds wave_assign ({}) was not rejected",
                        total_assign + 1
                    ));
                }
                let _ = enc_bad.finish();
            }

            // 2. Single-wave 100%-hit dispatch must be bit-exact vs FullResident.
            stream_ws
                .write_wave_topk_ids(0, &ids)
                .map_err(|e| gpu_err(&label, e))?;
            let out_single = device
                .buffer(tokens * D * 4)
                .map_err(|e| gpu_err(&label, e))?;
            let enc_s = device.encode().map_err(|e| gpu_err(&label, e))?;
            let ey_bf16_single = encode_wave(
                &enc_s,
                stream_ws.wave_topk_buffer(0),
                &full_pool,
                NUM_EXPERTS,
                total_assign,
            )?;
            stream_ws
                .encode_scatter_wave_y(
                    &enc_s,
                    stream_ws.wave_topk_buffer(0),
                    &ws_stream.assign_to_grouped,
                    &ws_stream.expert_y,
                    total_assign,
                    D,
                    ey_bf16_single,
                )
                .map_err(|e| gpu_err(&label, e))?;
            encode_moe_combine_canonical(
                &enc_s,
                &stream_ws.wave_expert_y,
                &stream_ws.identity_assign_to_grouped,
                tokens,
                D,
                TOP_K,
                ey_bf16_single,
                MoeCombineEpilogue::PlainOut(&out_single),
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc_s.finish().map_err(|e| gpu_err(&label, e))?;
            let got_single = out_single.read_f32().map_err(|e| gpu_err(&label, e))?;
            let single_diff = got_single
                .iter()
                .zip(full_out.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if single_diff != 0.0 {
                return Err(format!(
                    "{label}: single-wave split-w13 diverged from FullResident (max_abs={single_diff})"
                ));
            }

            // 3. Multi-wave (`4` waves, `slots == top_k`, permuted slot mapping) + scatter + combine.
            let mut ey_bf16_multi = false;
            for wave_idx in 0..(NUM_EXPERTS / SLOT_COUNT_MULTI) {
                let base_e = wave_idx * SLOT_COUNT_MULTI;
                let pairs: Vec<(u32, u32)> = (0..SLOT_COUNT_MULTI)
                    .map(|s| {
                        (
                            (base_e + s) as u32,
                            ((s + wave_idx) % SLOT_COUNT_MULTI) as u32,
                        )
                    })
                    .collect();
                load_pairs(&mut multi_pool, &pairs)?;
                let mut wave_slots = vec![SLOT_ABSENT; total_assign];
                let mut wave_assign = 0usize;
                for (a, &eid) in ids.iter().enumerate() {
                    if let Some(&(_, dst_s)) = pairs.iter().find(|&&(e, _)| e == eid) {
                        wave_slots[a] = dst_s;
                        wave_assign += 1;
                    }
                }
                stream_ws
                    .write_wave_topk_ids(wave_idx, &wave_slots)
                    .map_err(|e| gpu_err(&label, e))?;

                let enc_w = device.encode().map_err(|e| gpu_err(&label, e))?;
                ey_bf16_multi = encode_wave(
                    &enc_w,
                    stream_ws.wave_topk_buffer(wave_idx),
                    &multi_pool,
                    SLOT_COUNT_MULTI,
                    wave_assign,
                )?;
                if wave_assign > 0 {
                    stream_ws
                        .encode_scatter_wave_y(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &ws_stream.assign_to_grouped,
                            &ws_stream.expert_y,
                            total_assign,
                            D,
                            ey_bf16_multi,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                }
                enc_w.finish().map_err(|e| gpu_err(&label, e))?;
            }

            let out_multi = device
                .buffer(tokens * D * 4)
                .map_err(|e| gpu_err(&label, e))?;
            let enc_c = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_moe_combine_canonical(
                &enc_c,
                &stream_ws.wave_expert_y,
                &stream_ws.identity_assign_to_grouped,
                tokens,
                D,
                TOP_K,
                ey_bf16_multi,
                MoeCombineEpilogue::PlainOut(&out_multi),
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc_c.finish().map_err(|e| gpu_err(&label, e))?;

            let mut got_multi = out_multi.read_f32().map_err(|e| gpu_err(&label, e))?;
            // Honor caller `inject_perturbation` on the first split-w13 streaming case.
            let _ = check_parity(
                &format!("{label}_vs_full"),
                &full_out,
                &mut got_multi,
                1.0e-5,
                1.0e-5,
                inject_perturbation && cases == 0,
            )?;

            let want_fp64 = cpu_moe_situ_ref_f64(
                &x_all[..tokens * D],
                &w13_ref,
                &w2_ref,
                &ids,
                &wts,
                tokens,
                TOP_K,
                D,
                INTER,
                f64::from(GATE_CAP),
                f64::from(UP_CAP),
            );
            let (a, r) = check_parity(&label, &want_fp64, &mut got_multi, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            // 4. Inline negative control: perturbed wave output & corrupted in-bounds `wave_slot_ids`.
            if matches!(prec_kind, StreamPrec::SplitQ4G64)
                && matches!(path, StreamPath::IndirectGemv)
                && tokens == 7
            {
                let mut pert = got_multi.clone();
                if check_parity(
                    &format!("{label}_out_neg_ctrl"),
                    &want_fp64,
                    &mut pert,
                    TOL_ABS,
                    TOL_REL,
                    true,
                )
                .is_ok()
                {
                    return Err(format!(
                        "{label}: output perturbation negative control passed"
                    ));
                }

                // Re-run the last wave with a valid but wrong in-bounds `wave_slot_ids` mapping.
                let last_wave = (NUM_EXPERTS / SLOT_COUNT_MULTI) - 1;
                let base_e = last_wave * SLOT_COUNT_MULTI;
                let mut bad_slots = vec![SLOT_ABSENT; total_assign];
                let mut bad_assign = 0usize;
                for (a_idx, &eid) in ids.iter().enumerate() {
                    if (eid as usize) >= base_e && (eid as usize) < base_e + SLOT_COUNT_MULTI {
                        let s = (eid as usize) - base_e;
                        let true_slot = (s + last_wave) % SLOT_COUNT_MULTI;
                        bad_slots[a_idx] = ((true_slot + 1) % SLOT_COUNT_MULTI) as u32;
                        bad_assign += 1;
                    }
                }
                if bad_assign > 0 {
                    stream_ws
                        .write_wave_topk_ids(last_wave, &bad_slots)
                        .map_err(|e| gpu_err(&label, e))?;
                    let enc_bad = device.encode().map_err(|e| gpu_err(&label, e))?;
                    let ey_bad = encode_wave(
                        &enc_bad,
                        stream_ws.wave_topk_buffer(last_wave),
                        &multi_pool,
                        SLOT_COUNT_MULTI,
                        bad_assign,
                    )?;
                    stream_ws
                        .encode_scatter_wave_y(
                            &enc_bad,
                            stream_ws.wave_topk_buffer(last_wave),
                            &ws_stream.assign_to_grouped,
                            &ws_stream.expert_y,
                            total_assign,
                            D,
                            ey_bad,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                    encode_moe_combine_canonical(
                        &enc_bad,
                        &stream_ws.wave_expert_y,
                        &stream_ws.identity_assign_to_grouped,
                        tokens,
                        D,
                        TOP_K,
                        ey_bad,
                        MoeCombineEpilogue::PlainOut(&out_multi),
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                    enc_bad.finish().map_err(|e| gpu_err(&label, e))?;
                    let mut bad_got = out_multi.read_f32().map_err(|e| gpu_err(&label, e))?;
                    if check_parity(
                        &format!("{label}_slot_ids_neg_ctrl"),
                        &full_out,
                        &mut bad_got,
                        1.0e-4,
                        1.0e-4,
                        false,
                    )
                    .is_ok()
                    {
                        return Err(format!(
                            "{label}: corrupted wave_slot_ids negative control passed"
                        ));
                    }
                }
            }
        }
    }

    // 5. 100%-hit `encode_moe_preplanned_indirect_gemv_w13_with_shared_r1` (`p4_shared_r1` and
    //    `hw_p4_shared_r1`), poisoned planner workspace, non-identity `slot_ids`, and bounds checks.
    {
        const P_TOP_K: usize = 8;
        const P_SLOTS: usize = 12;
        let slot_ids = [7u32, 2, 11, 0, 5, 9, 1, 4];
        let raw_weights = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
        let act = MoeActivationKind::SwiGlu;

        for inter in [128usize, 256usize] {
            let prec = MoeSlotPrecision::from_affine_geometry(4, D, inter)
                .map_err(|e| gpu_err("moe_preplanned prec", e))?;
            let mut pool = MoeLayerSlotPool::allocate_split(device, P_SLOTS, prec)
                .map_err(|e| gpu_err("moe_preplanned pool", e))?;

            let (gp, gs, gb, gdq) = make_q4_raw(P_SLOTS, inter, D, 12_400 + inter as u64, 0.025);
            let (up, us, ub, udq) = make_q4_raw(P_SLOTS, inter, D, 12_500 + inter as u64, 0.025);
            let (wp, ws_b, wb, wdq) = make_q4_raw(P_SLOTS, D, inter, 12_600 + inter as u64, 0.025);
            let (sgp, sgs, sgb, sgdq) = make_q4_raw(1, inter, D, 12_700 + inter as u64, 0.025);
            let (sup, sus, sub, sudq) = make_q4_raw(1, inter, D, 12_800 + inter as u64, 0.025);
            let (sdp, sds, sdb, sddq) = make_q4_raw(1, D, inter, 12_900 + inter as u64, 0.025);

            let hp = inter * (D / 64) * 32;
            let hsb = inter * (D / 64) * 2;
            let w2p = D * (inter / 64) * 32;
            let w2sb = D * (inter / 64) * 2;
            for s in 0..P_SLOTS {
                pool.write_w13_gate_slot_bytes(
                    s,
                    &gp[s * hp..(s + 1) * hp],
                    Some((&gs[s * hsb..(s + 1) * hsb], &gb[s * hsb..(s + 1) * hsb])),
                )
                .map_err(|e| gpu_err("moe_preplanned write gate", e))?;
                pool.write_w13_up_slot_bytes(
                    s,
                    &up[s * hp..(s + 1) * hp],
                    Some((&us[s * hsb..(s + 1) * hsb], &ub[s * hsb..(s + 1) * hsb])),
                )
                .map_err(|e| gpu_err("moe_preplanned write up", e))?;
                pool.write_w2_slot_bytes(
                    s,
                    &wp[s * w2p..(s + 1) * w2p],
                    Some((
                        &ws_b[s * w2sb..(s + 1) * w2sb],
                        &wb[s * w2sb..(s + 1) * w2sb],
                    )),
                )
                .map_err(|e| gpu_err("moe_preplanned write w2", e))?;
            }

            let sg_pb = device
                .buffer_from_bytes(&sgp)
                .map_err(|e| gpu_err("moe_preplanned sg_p", e))?;
            let sg_sb = device
                .buffer_from_bytes(&sgs)
                .map_err(|e| gpu_err("moe_preplanned sg_s", e))?;
            let sg_bb = device
                .buffer_from_bytes(&sgb)
                .map_err(|e| gpu_err("moe_preplanned sg_b", e))?;
            let su_pb = device
                .buffer_from_bytes(&sup)
                .map_err(|e| gpu_err("moe_preplanned su_p", e))?;
            let su_sb = device
                .buffer_from_bytes(&sus)
                .map_err(|e| gpu_err("moe_preplanned su_s", e))?;
            let su_bb = device
                .buffer_from_bytes(&sub)
                .map_err(|e| gpu_err("moe_preplanned su_b", e))?;
            let sd_pb = device
                .buffer_from_bytes(&sdp)
                .map_err(|e| gpu_err("moe_preplanned sd_p", e))?;
            let sd_sb = device
                .buffer_from_bytes(&sds)
                .map_err(|e| gpu_err("moe_preplanned sd_s", e))?;
            let sd_bb = device
                .buffer_from_bytes(&sdb)
                .map_err(|e| gpu_err("moe_preplanned sd_b", e))?;
            let shared = MoeSharedQ4Weights {
                gate_packed: &sg_pb,
                gate_scales: &sg_sb,
                gate_biases: &sg_bb,
                up_packed: &su_pb,
                up_scales: &su_sb,
                up_biases: &su_bb,
                down_packed: &sd_pb,
                down_scales: &sd_sb,
                down_biases: &sd_bb,
            };

            let x_r1 = prng_f32(D, 13_000 + inter as u64, 0.85);
            let x_r1_buf = device
                .buffer_from_bytes(&f32_bytes(&x_r1))
                .map_err(|e| gpu_err("moe_preplanned x", e))?;
            let mut ws_p = MoeGroupedWorkspace::allocate(device, 2, P_SLOTS, P_TOP_K, D, inter)
                .map_err(|e| gpu_err("moe_preplanned ws", e))?;

            // Bounds negative controls on `slot_ids` (OOB, duplicate, wrong length).
            {
                let out_tmp = device
                    .buffer(D * 4)
                    .map_err(|e| gpu_err("moe_preplanned tmp", e))?;
                let mut oob_ids = slot_ids;
                oob_ids[0] = P_SLOTS as u32;
                let mut dup_ids = slot_ids;
                dup_ids[3] = dup_ids[0];
                for (tag, bad_ids) in [
                    ("oob_slot_id", oob_ids.as_slice()),
                    ("dup_slot_id", dup_ids.as_slice()),
                    ("short_slot_ids", &slot_ids[..P_TOP_K - 1]),
                ] {
                    let enc_neg = device.encode().map_err(|e| gpu_err(tag, e))?;
                    let res = encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                        &enc_neg,
                        &x_r1_buf,
                        pool.w13_split_view()
                            .map_err(|e| gpu_err("moe_preplanned view", e))?,
                        pool.w2_view(),
                        shared,
                        &mut ws_p,
                        bad_ids,
                        &raw_weights,
                        Some(0.75),
                        P_SLOTS,
                        P_TOP_K,
                        D,
                        inter,
                        act,
                        Some(MoeCombineEpilogue::PlainOut(&out_tmp)),
                    );
                    let _ = enc_neg.finish();
                    if res.is_ok() {
                        return Err(format!("moe_preplanned {tag} negative control passed"));
                    }
                }
            }

            for shared_gate_logit in [Some(0.75f32), None] {
                ws_p.active_experts
                    .write_u32(&vec![0xDEAD_BEEF; ws_p.active_experts.len() / 4])
                    .map_err(|e| gpu_err("moe_preplanned poison active", e))?;
                ws_p.expert_offsets
                    .write_u32(&vec![0xBAD0_CAFE; ws_p.expert_offsets.len() / 4])
                    .map_err(|e| gpu_err("moe_preplanned poison offsets", e))?;
                ws_p.grouped_tokens
                    .write_u32(&vec![0x1234_5678; ws_p.grouped_tokens.len() / 4])
                    .map_err(|e| gpu_err("moe_preplanned poison gtok", e))?;
                ws_p.grouped_weights
                    .write_f32(&vec![f32::NAN; ws_p.grouped_weights.len() / 4])
                    .map_err(|e| gpu_err("moe_preplanned poison gwt", e))?;
                ws_p.assign_to_grouped
                    .write_u32(&vec![0xFFFF_0001; ws_p.assign_to_grouped.len() / 4])
                    .map_err(|e| gpu_err("moe_preplanned poison a2g", e))?;
                ws_p.indirect_args
                    .write_u32(&vec![0x9999_9999; ws_p.indirect_args.len() / 4])
                    .map_err(|e| gpu_err("moe_preplanned poison iargs", e))?;

                let out_p = device
                    .buffer(D * 4)
                    .map_err(|e| gpu_err("moe_preplanned out", e))?;
                let label = format!(
                    "moe_preplanned_shared_r1(I={inter},gated={})",
                    shared_gate_logit.is_some()
                );
                let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                    &enc,
                    &x_r1_buf,
                    pool.w13_split_view().map_err(|e| gpu_err(&label, e))?,
                    pool.w2_view(),
                    shared,
                    &mut ws_p,
                    &slot_ids,
                    &raw_weights,
                    shared_gate_logit,
                    P_SLOTS,
                    P_TOP_K,
                    D,
                    inter,
                    act,
                    Some(MoeCombineEpilogue::PlainOut(&out_p)),
                )
                .map_err(|e| gpu_err(&label, e))?;
                enc.finish().map_err(|e| gpu_err(&label, e))?;

                let mut ref_out = vec![0.0f64; D];
                for (&sid, &rw) in slot_ids.iter().zip(raw_weights.iter()) {
                    let s = sid as usize;
                    let mut h = vec![0.0f64; inter];
                    for (j, hv) in h.iter_mut().enumerate().take(inter) {
                        let off = (s * inter + j) * D;
                        let g: f64 = gdq[off..off + D]
                            .iter()
                            .zip(x_r1.iter())
                            .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                            .sum();
                        let u: f64 = udq[off..off + D]
                            .iter()
                            .zip(x_r1.iter())
                            .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                            .sum();
                        *hv = (g / (1.0 + (-g).exp())) * u;
                    }
                    for (c, ov) in ref_out.iter_mut().enumerate().take(D) {
                        let off = (s * D + c) * inter;
                        let y: f64 = wdq[off..off + inter]
                            .iter()
                            .zip(h.iter())
                            .map(|(&w, &hv)| f64::from(w) * hv)
                            .sum();
                        *ov += f64::from(rw) * y;
                    }
                }
                let sw = match shared_gate_logit {
                    Some(l) => 1.0f64 / (1.0 + (-f64::from(l)).exp()),
                    None => 1.0f64,
                };
                let mut sh = vec![0.0f64; inter];
                for (j, hv) in sh.iter_mut().enumerate().take(inter) {
                    let off = j * D;
                    let g: f64 = sgdq[off..off + D]
                        .iter()
                        .zip(x_r1.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    let u: f64 = sudq[off..off + D]
                        .iter()
                        .zip(x_r1.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    *hv = (g / (1.0 + (-g).exp())) * u;
                }
                for (c, ov) in ref_out.iter_mut().enumerate().take(D) {
                    let off = c * inter;
                    let y: f64 = sddq[off..off + inter]
                        .iter()
                        .zip(sh.iter())
                        .map(|(&w, &hv)| f64::from(w) * hv)
                        .sum();
                    *ov += sw * y;
                }
                let want: Vec<f32> = ref_out.into_iter().map(|v| v as f32).collect();
                let mut got = out_p.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    Ok((cases, worst_abs, worst_rel))
}

fn verify_bf16_splitk(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    use metal::nn::{
        bf16_matmul_splitk_partials_bytes, encode_bf16_matmul_row, encode_bf16_matmul_row_pair,
        encode_bf16_matmul_row_quad, encode_bf16_matmul_row_triple, encode_bf16_matmul_splitk,
        encode_linear_typed, required_linear_kernels, Bf16Projection, F32Act, HardwareTier,
        LinearBackend, LinearInput, LinearParams, LinearScratch, LinearWeight, WeightFormat,
        BF16_ROW_KERNELS,
    };

    const TOL_ABS: f32 = 1.0e-3;
    const TOL_REL: f32 = 1.0e-3;

    let probe = open_device(&[])?;
    let tier = HardwareTier::from_device(&probe);
    drop(probe);
    let mut kernels = required_linear_kernels(&[WeightFormat::Bf16], tier, false);
    for &k in BF16_ROW_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    if !kernels.contains(&BF16_MMA_KERNEL) {
        kernels.push(BF16_MMA_KERNEL);
    }
    let device = open_device(&kernels)?;
    if !device.supports_bf16_splitk() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }

    let cases_spec: &[(usize, usize, usize, usize)] = &[
        (1, 4, 8192, 4),
        (8, 4, 8192, 4),
        (16, 4, 8192, 4),
        (5, 7, 1028, 16),
        (24, 32, 2048, 32),
    ];

    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;

    for (idx, &(rows, out_f, in_f, out_stride)) in cases_spec.iter().enumerate() {
        let x = prng_f32(rows * in_f, 8800 + idx as u64, 0.5);
        let w: Vec<u16> = prng_f32(out_f * in_f, 8900 + idx as u64, 0.5)
            .into_iter()
            .map(bf16_bits)
            .collect();

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("bf16_splitk x", e))?;
        let w_buf = device
            .buffer_from_bytes(&u16_bytes(&w))
            .map_err(|e| gpu_err("bf16_splitk w", e))?;
        let partials_buf = device
            .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f))
            .map_err(|e| gpu_err("bf16_splitk partials", e))?;
        let out_buf = device
            .buffer(rows * out_stride * 4)
            .map_err(|e| gpu_err("bf16_splitk out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
        encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_stride,
        )
        .map_err(|e| gpu_err("encode_bf16_matmul_splitk", e))?;
        enc.finish().map_err(|e| gpu_err("finish", e))?;

        let mut want = Vec::with_capacity(rows * out_f);
        for r in 0..rows {
            for n in 0..out_f {
                let mut acc = 0.0f64;
                for k in 0..in_f {
                    let wv = f32::from_bits(u32::from(w[n * in_f + k]) << 16) as f64;
                    acc += (x[r * in_f + k] as f64) * wv;
                }
                want.push(acc as f32);
            }
        }
        let raw_got = out_buf.read_f32().map_err(|e| gpu_err("read out", e))?;
        let mut got = Vec::with_capacity(rows * out_f);
        for r in 0..rows {
            got.extend_from_slice(&raw_got[r * out_stride..r * out_stride + out_f]);
        }
        let (a, r) = check_parity(
            &format!("bf16_splitk(r={rows},n={out_f},k={in_f},stride={out_stride})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && cases == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        // Also verify unified linear dispatch routes narrow-N wide-K BF16 cleanly.
        if out_stride == out_f && rows == 8 && out_f == 4 {
            let out_lin = device
                .buffer(rows * out_f * 4)
                .map_err(|e| gpu_err("bf16_splitk lin out", e))?;
            let enc = device.encode().map_err(|e| gpu_err("encode lin", e))?;
            let backend = encode_linear_typed(
                &enc,
                LinearParams::f32_out(rows, out_f, in_f),
                LinearInput::F32(
                    F32Act::new(x_buf.clone(), rows, in_f).map_err(|e| gpu_err("F32Act", e))?,
                ),
                LinearWeight::Bf16 { weight: &w_buf },
                &out_lin,
                LinearScratch::new().with_activation(Some(&partials_buf)),
            )
            .map_err(|e| gpu_err("encode_linear_typed bf16_splitk", e))?;
            enc.finish().map_err(|e| gpu_err("finish lin", e))?;
            if backend != LinearBackend::Bf16Row {
                return Err(format!(
                    "expected LinearBackend::Bf16Row for narrow-N BF16 splitk, got {backend:?}"
                ));
            }
            let mut got_lin = out_lin.read_f32().map_err(|e| gpu_err("read lin", e))?;
            let (al, rl) = check_parity(
                "bf16_splitk(encode_linear_typed)",
                &want,
                &mut got_lin,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(al);
            worst_rel = worst_rel.max(rl);
            cases += 1;
        }
    }

    // Low-SRAM coalesced `bf16_matmul_row` and multi-projection `_pair`/`_triple`/`_quad`.
    if !device.supports_bf16_row() || !device.supports_bf16_multi_proj() {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }

    let cpu_bf16_ref = |x: &[f32], w: &[u16], rows: usize, n: usize, k: usize| -> Vec<f32> {
        let mut want = Vec::with_capacity(rows * n);
        for r in 0..rows {
            for col in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    let wv = f32::from_bits(u32::from(w[col * k + i]) << 16) as f64;
                    acc += (x[r * k + i] as f64) * wv;
                }
                want.push(acc as f32);
            }
        }
        want
    };

    for (idx, &(out_f, in_f)) in [
        (1usize, 512usize),
        (32, 512),
        (256, 512),
        (512, 512),
        (513, 516),
        (1024, 512),
    ]
    .iter()
    .enumerate()
    {
        let x = prng_f32(in_f, 9100 + idx as u64, 0.5);
        let w: Vec<u16> = prng_f32(out_f * in_f, 9200 + idx as u64, 0.5)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("bf16_row x", e))?;
        let w_buf = device
            .buffer_from_bytes(&u16_bytes(&w))
            .map_err(|e| gpu_err("bf16_row w", e))?;
        let out_buf = device
            .buffer(out_f * 4)
            .map_err(|e| gpu_err("bf16_row out", e))?;
        let enc = device.encode().map_err(|e| gpu_err("bf16_row enc", e))?;
        encode_bf16_matmul_row(&enc, 1, out_f, in_f, &x_buf, &w_buf, &out_buf)
            .map_err(|e| gpu_err("encode_bf16_matmul_row", e))?;
        enc.finish().map_err(|e| gpu_err("bf16_row finish", e))?;

        let want = cpu_bf16_ref(&x, &w, 1, out_f, in_f);
        let mut got = out_buf
            .read_f32()
            .map_err(|e| gpu_err("bf16_row read", e))?;
        let (a, r) = check_parity(
            &format!("bf16_matmul_row(1x{out_f}x{in_f})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        if idx == 0
            && check_parity(
                "bf16_matmul_row(neg_ctrl)",
                &want,
                &mut got,
                TOL_ABS,
                TOL_REL,
                true,
            )
            .is_ok()
        {
            return Err("bf16_matmul_row negative control unexpectedly passed".to_owned());
        }
    }

    for (case_idx, leg_outs) in [
        vec![512usize, 256usize],
        vec![512, 256, 32],
        vec![256, 512, 512, 1],
        vec![1024, 512, 32, 32],
    ]
    .iter()
    .enumerate()
    {
        let k = 512usize;
        let x = prng_f32(k, 9300 + case_idx as u64, 0.5);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("bf16_row_sib x", e))?;
        let mut w_host = Vec::with_capacity(leg_outs.len());
        let mut w_bufs = Vec::with_capacity(leg_outs.len());
        let mut o_bufs = Vec::with_capacity(leg_outs.len());
        for (li, &n) in leg_outs.iter().enumerate() {
            let w: Vec<u16> = prng_f32(n * k, 9400 + (case_idx * 16 + li) as u64, 0.5)
                .into_iter()
                .map(bf16_bits)
                .collect();
            w_bufs.push(
                device
                    .buffer_from_bytes(&u16_bytes(&w))
                    .map_err(|e| gpu_err("bf16_row_sib w", e))?,
            );
            o_bufs.push(
                device
                    .buffer(n * 4)
                    .map_err(|e| gpu_err("bf16_row_sib o", e))?,
            );
            w_host.push(w);
        }
        let projs: Vec<Bf16Projection<'_>> = leg_outs
            .iter()
            .enumerate()
            .map(|(i, &n)| Bf16Projection {
                out_features: n,
                weight: &w_bufs[i],
                out: &o_bufs[i],
            })
            .collect();
        let enc = device
            .encode()
            .map_err(|e| gpu_err("bf16_row_sib enc", e))?;
        match projs.len() {
            2 => encode_bf16_matmul_row_pair(&enc, 1, k, &x_buf, [projs[0], projs[1]]),
            3 => encode_bf16_matmul_row_triple(&enc, 1, k, &x_buf, [projs[0], projs[1], projs[2]]),
            4 => encode_bf16_matmul_row_quad(
                &enc,
                1,
                k,
                &x_buf,
                [projs[0], projs[1], projs[2], projs[3]],
            ),
            _ => unreachable!(),
        }
        .map_err(|e| gpu_err("encode_bf16_matmul_row_siblings", e))?;
        enc.finish()
            .map_err(|e| gpu_err("bf16_row_sib finish", e))?;

        for (i, &n) in leg_outs.iter().enumerate() {
            let want = cpu_bf16_ref(&x, &w_host[i], 1, n, k);
            let mut got = o_bufs[i]
                .read_f32()
                .map_err(|e| gpu_err("bf16_row_sib read", e))?;
            let (a, r) = check_parity(
                &format!(
                    "bf16_matmul_row_sib(legs={},leg={i},n={n},k={k})",
                    leg_outs.len()
                ),
                &want,
                &mut got,
                TOL_ABS,
                TOL_REL,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    // Verify `bf16_matmul_mma` narrow-N (`N = 32, 48`, aligned & unaligned M/K) decoupled
    // vectorization against exact FP16-operand CPU reference.
    let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    for &(rows, out_f, in_f) in &[
        (64usize, 32usize, 128usize),
        (127, 48, 128),
        (128, 32, 256),
        (64, 33, 66),
    ] {
        let x = prng_f32(rows * in_f, 9000 + rows as u64 + out_f as u64, 0.5);
        let w: Vec<u16> = prng_f32(out_f * in_f, 9100 + rows as u64 + out_f as u64, 0.5)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .map_err(|e| gpu_err("bf16_mma_narrow x", e))?;
        let w_buf = device
            .buffer_from_bytes(&u16_bytes(&w))
            .map_err(|e| gpu_err("bf16_mma_narrow w", e))?;
        let out_buf = device
            .buffer(rows * out_f * 4)
            .map_err(|e| gpu_err("bf16_mma_narrow out", e))?;
        let shape = Bf16TileShape::new(rows, in_f, out_f)
            .map_err(|e| gpu_err("bf16_mma_narrow shape", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("bf16_mma_narrow enc", e))?;
        metal::nn::encode_bf16_matmul_mma(&enc, shape, &x_buf, &w_buf, &out_buf)
            .map_err(|e| gpu_err("bf16_mma_narrow encode", e))?;
        enc.finish()
            .map_err(|e| gpu_err("bf16_mma_narrow finish", e))?;
        let mut want = vec![0.0f32; rows * out_f];
        for r in 0..rows {
            for o in 0..out_f {
                let mut acc = 0.0f64;
                for k in 0..in_f {
                    let xh = f16_bits_to_f32_verify(f32_to_f16_bits_exact_verify(x[r * in_f + k]));
                    let wh = f16_bits_to_f32_verify(f32_to_f16_bits_exact_verify(bf16_val(
                        w[o * in_f + k],
                    )));
                    acc += f64::from(xh) * f64::from(wh);
                }
                want[r * out_f + o] = acc as f32;
            }
        }
        let mut got = out_buf
            .read_f32()
            .map_err(|e| gpu_err("bf16_mma_narrow read", e))?;
        let (a, r) = check_parity(
            &format!("bf16_matmul_mma_narrow(m={rows},n={out_f},k={in_f})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

fn verify_bf16_f16a_small_m_tensor(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    use metal::nn::{
        encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16,
        encode_bf16_f16a_matmul_tensor_f16, encode_f32_to_f16, q4_tensor_padded_rows, HardwareTier,
        BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
        BF16_F16A_TENSOR_SK4_M16_KERNEL, BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
        BF16_F16A_TENSOR_SK4_N32_R32_KERNEL, BF16_F16A_TENSOR_SK4_R8_KERNEL,
        BF16_F16A_TENSOR_SK8_N32_M16_KERNEL, BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
        BF16_F16A_TENSOR_SK8_R8_KERNEL, F32_TO_F16_KERNEL,
    };

    const TOL_ABS: f32 = 8.0e-3;
    const TOL_REL: f32 = 8.0e-3;

    let probe = open_device(&[])?;
    let tier = HardwareTier::from_device(&probe);
    drop(probe);
    if tier != HardwareTier::TensorOps {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }

    let device = open_device(&[
        F32_TO_F16_KERNEL,
        BF16_F16A_TENSOR_SK4_M16_KERNEL,
        BF16_F16A_TENSOR_SK4_R8_KERNEL,
        BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
        BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
        BF16_F16A_TENSOR_SK8_R8_KERNEL,
        BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
        BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
        BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
    ])?;
    for k in [
        BF16_F16A_TENSOR_SK4_R8_KERNEL,
        BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
        BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
        BF16_F16A_TENSOR_SK8_R8_KERNEL,
        BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
        BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
        BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
    ] {
        if device.max_threads_per_threadgroup(k).is_none() {
            return Err(format!(
                "affine_g64_small_m_matrix missing shipped Apple10 kernel {k:?}"
            ));
        }
    }

    let make_x_f16 = |rows: usize, cols: usize, seed: u64| -> Result<(Buffer, Vec<f64>), String> {
        let x_f32 = prng_f32(rows * cols, seed, 0.45);
        let x_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32))
            .map_err(|e| gpu_err("bf16_f16a x_f32", e))?;
        let padded_rows = q4_tensor_padded_rows(rows);
        let x_f16_buf = device
            .buffer(padded_rows * cols * 2)
            .map_err(|e| gpu_err("bf16_f16a x_f16", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("bf16_f16a cvt enc", e))?;
        encode_f32_to_f16(&enc, &x_f32_buf, &x_f16_buf, rows, cols)
            .map_err(|e| gpu_err("bf16_f16a cvt", e))?;
        enc.finish()
            .map_err(|e| gpu_err("bf16_f16a cvt finish", e))?;
        let raw = x_f16_buf.read_bytes();
        let mut vals = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
            vals.push(f16_to_f32(bits) as f64);
        }
        Ok((x_f16_buf, vals))
    };

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // 1. `bf16_f16a_matmul_tensor_sk{4,8}_r8`, `sk{4,8}_n32_m16`, `sk{4,8}_n32_r32`,
    //    and preserved `sk4_m16` (`N = 128`).
    for (idx, &(rows, n, k)) in [
        (2usize, 256usize, 512usize),
        (5, 300, 520),
        (8, 256, 512),
        (8, 640, 512),
        (9, 256, 512),
        (16, 300, 512),
        (16, 640, 512),
        (25, 256, 512),
        (25, 640, 512),
        (32, 256, 512),
        (32, 640, 512),
        (25, 4128, 512),
        (8, 128, 512),
    ]
    .iter()
    .enumerate()
    {
        let (x_buf, x_f64) = make_x_f16(rows, k, 9500 + idx as u64)?;
        let w_u16: Vec<u16> = prng_f32(n * k, 9600 + idx as u64, 0.4)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let w_buf = device
            .buffer_from_bytes(&u16_bytes(&w_u16))
            .map_err(|e| gpu_err("bf16_f16a w", e))?;
        let out_buf = device
            .buffer(rows * n * 4)
            .map_err(|e| gpu_err("bf16_f16a out", e))?;
        let enc = device.encode().map_err(|e| gpu_err("bf16_f16a enc", e))?;
        encode_bf16_f16a_matmul_tensor_f16(&enc, rows, n, k, &x_buf, &w_buf, &out_buf)
            .map_err(|e| gpu_err("encode_bf16_f16a_matmul_tensor_f16", e))?;
        enc.finish().map_err(|e| gpu_err("bf16_f16a finish", e))?;

        let mut want = Vec::with_capacity(rows * n);
        for r in 0..rows {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    let wv = f32::from_bits(u32::from(w_u16[c * k + i]) << 16) as f64;
                    acc += x_f64[r * k + i] * wv;
                }
                want.push(acc as f32);
            }
        }
        let mut got = out_buf
            .read_f32()
            .map_err(|e| gpu_err("bf16_f16a read", e))?;
        let (a, r) = check_parity(
            &format!("bf16_f16a_small_m(m={rows},n={n},k={k})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            inject_perturbation && cases == 0,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        if idx == 0 && !inject_perturbation {
            let mut bad_w = w_u16.clone();
            for v in &mut bad_w {
                *v ^= 0x0080;
            }
            let bad_w_buf = device
                .buffer_from_bytes(&u16_bytes(&bad_w))
                .map_err(|e| gpu_err("bf16_f16a neg_ctrl w", e))?;
            let enc = device
                .encode()
                .map_err(|e| gpu_err("bf16_f16a neg_ctrl enc", e))?;
            encode_bf16_f16a_matmul_tensor_f16(&enc, rows, n, k, &x_buf, &bad_w_buf, &out_buf)
                .map_err(|e| gpu_err("bf16_f16a neg_ctrl dispatch", e))?;
            enc.finish()
                .map_err(|e| gpu_err("bf16_f16a neg_ctrl finish", e))?;
            let mut bad_got = out_buf
                .read_f32()
                .map_err(|e| gpu_err("bf16_f16a neg_ctrl read", e))?;
            if check_parity(
                "bf16_f16a_small_m.neg_ctrl",
                &want,
                &mut bad_got,
                TOL_ABS,
                TOL_REL,
                false,
            )
            .is_ok()
            {
                return Err("bf16_f16a_small_m negative control unexpectedly passed".to_owned());
            }
        }
    }

    // 2. `bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16` (plain + sigmoid-gated).
    for (idx, &(rows, n, k, with_gate)) in [
        (2usize, 64usize, 512usize, false),
        (8, 512, 512, true),
        (17, 64, 512, true),
        (32, 512, 512, false),
    ]
    .iter()
    .enumerate()
    {
        let (x_buf, x_f64) = make_x_f16(rows, k, 9700 + idx as u64)?;
        let wg_u16: Vec<u16> = prng_f32(n * k, 9800 + idx as u64, 0.25)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let wu_u16: Vec<u16> = prng_f32(n * k, 9900 + idx as u64, 0.25)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let gate_f32 = prng_f32(rows, 9950 + idx as u64, 1.5);
        let wg_buf = device
            .buffer_from_bytes(&u16_bytes(&wg_u16))
            .map_err(|e| gpu_err("bf16_gu wg", e))?;
        let wu_buf = device
            .buffer_from_bytes(&u16_bytes(&wu_u16))
            .map_err(|e| gpu_err("bf16_gu wu", e))?;
        let gate_buf = device
            .buffer_from_bytes(&f32_bytes(&gate_f32))
            .map_err(|e| gpu_err("bf16_gu gate", e))?;
        let out_h_buf = device
            .buffer(rows * n * 2)
            .map_err(|e| gpu_err("bf16_gu out_h", e))?;

        let enc = device.encode().map_err(|e| gpu_err("bf16_gu enc", e))?;
        encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16(
            &enc,
            rows,
            n,
            k,
            &x_buf,
            &wg_buf,
            &wu_buf,
            with_gate.then_some(&gate_buf),
            &out_h_buf,
        )
        .map_err(|e| gpu_err("encode_bf16_f16a_matmul_gate_up_swiglu_gated", e))?;
        enc.finish().map_err(|e| gpu_err("bf16_gu finish", e))?;

        let mut want = Vec::with_capacity(rows * n);
        for r in 0..rows {
            let row_scale = if with_gate {
                1.0 / (1.0 + (-(gate_f32[r] as f64)).exp())
            } else {
                1.0
            };
            for c in 0..n {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for i in 0..k {
                    let xv = x_f64[r * k + i];
                    g_acc += xv * (f32::from_bits(u32::from(wg_u16[c * k + i]) << 16) as f64);
                    u_acc += xv * (f32::from_bits(u32::from(wu_u16[c * k + i]) << 16) as f64);
                }
                let y = (g_acc / (1.0 + (-g_acc).exp())) * u_acc * row_scale;
                want.push(y as f32);
            }
        }
        let raw_out = out_h_buf.read_bytes();
        let mut got = Vec::with_capacity(rows * n);
        for i in 0..(rows * n) {
            let bits = u16::from_le_bytes([raw_out[2 * i], raw_out[2 * i + 1]]);
            got.push(f16_to_f32(bits));
        }
        let (a, r) = check_parity(
            &format!("bf16_f16a_gate_up_swiglu(m={rows},n={n},k={k},gated={with_gate})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        if idx == 1 && !inject_perturbation {
            let mut bad_got = got.clone();
            if check_parity(
                "bf16_f16a_gate_up_swiglu.neg_ctrl",
                &want,
                &mut bad_got,
                TOL_ABS,
                TOL_REL,
                true,
            )
            .is_ok()
            {
                return Err(
                    "bf16_f16a_gate_up_swiglu negative control unexpectedly passed".to_owned(),
                );
            }
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

#[cfg(test)]
mod w4a8_verify_tests {
    use super::*;

    #[test]
    fn w4a8_parity_gate_rejects_perturbed_output() {
        let device = open_device(&[
            F32_TO_I8_G64_KERNEL,
            Q4_TENSOR_W4A8_KERNEL,
            Q4_TENSOR_W4A8_M64_KERNEL,
            Q4_TENSOR_W4A8_M32_KERNEL,
        ])
        .expect("device opens");
        if !device.supports_w4a8_tensor_matmul() {
            return;
        }
        let (rows, out_features, in_features) = (35usize, 131usize, 256usize);
        let weight = CpuQ4Weight::generate(out_features, in_features, 2101);
        let (packed, scales, biases) = weight.upload(&device).expect("upload");
        let x = prng_f32(rows * in_features, 2102, 1.5);
        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).expect("x_buf");
        let codes = device
            .buffer(w4a8_codes_bytes(rows, in_features))
            .expect("codes");
        let x_sc = device
            .buffer(w4a8_scales_bytes(rows, in_features))
            .expect("x_sc");
        let out = device.buffer(rows * out_features * 4).expect("out");
        let shape = TensorMatmulShape::new(rows, out_features, in_features).expect("shape");

        let enc = device.encode().expect("enc");
        encode_q4_matmul_tensor_w4a8(
            &enc, shape, &x_buf, &codes, &x_sc, &packed, &scales, &biases, &out,
        )
        .expect("w4a8");
        enc.finish().expect("finish");

        let want: Vec<f32> = weight
            .cpu_matmul_f64(&x, rows)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut got = out.read_f32().expect("read");
        assert!(
            check_parity("w4a8_clean", &want, &mut got, 2.5e-2, 8.0e-2, false).is_ok(),
            "clean W4A8 output must pass parity check"
        );
        assert!(
            check_parity("w4a8_perturbed", &want, &mut got, 2.5e-2, 8.0e-2, true).is_err(),
            "negative control perturbation on W4A8 output must be rejected"
        );
    }

    #[test]
    fn gdn_wy_chunk_parity_gate_rejects_perturbed_output() {
        assert!(
            verify_gdn_wy_chunk(false).is_ok(),
            "clean WY-chunked GDN suite must pass parity check"
        );
        assert!(
            verify_gdn_wy_chunk(true).is_err(),
            "negative control perturbation on WY-chunked GDN suite must be rejected"
        );
    }

    #[test]
    fn linear_matrix_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            verify_linear_matrix(false).is_ok(),
            "clean linear_matrix suite must pass parity and backend checks"
        );
        assert!(
            verify_linear_matrix(true).is_err(),
            "negative control perturbation on linear_matrix suite must be rejected"
        );
    }

    #[test]
    fn moe_matrix_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            verify_moe_matrix(false).is_ok(),
            "clean moe_matrix suite must pass parity checks"
        );
        assert!(
            verify_moe_matrix(true).is_err(),
            "negative control perturbation on moe_matrix suite must be rejected"
        );
    }

    #[test]
    fn moe_split_w13_streaming_gate_passes_clean_and_rejects_perturbation() {
        let probe = open_device(&[]).expect("open probe");
        let tier = metal::nn::HardwareTier::from_device(&probe);
        drop(probe);
        let mut kernels = metal::nn::required_moe_kernels(&metal::nn::MoeWeightFormat::ALL, tier);
        for &k in metal::metallib::MOE_GROUPED_KERNEL_FUNCTIONS
            .iter()
            .chain(metal::metallib::MOE_SPLIT_GROUPED_KERNELS.iter())
        {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        if tier == metal::nn::HardwareTier::TensorOps {
            for &k in metal::nn::moe::EXTRA_SMALL_M_KERNELS {
                if !kernels.contains(&k) {
                    kernels.push(k);
                }
            }
        }
        let device = open_device(&kernels).expect("open device for split-w13 streaming");
        assert!(
            verify_moe_split_w13_streaming(&device, false).is_ok(),
            "clean split-w13 streaming gate must pass parity and inline negative controls"
        );
        assert!(
            verify_moe_split_w13_streaming(&device, true).is_err(),
            "negative control perturbation on split-w13 streaming gate must be rejected"
        );
    }

    #[test]
    fn mla_absorbed_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            mla_moe_suites::verify_mla_absorbed(false).is_ok(),
            "clean mla_absorbed suite must pass parity checks"
        );
        assert!(
            mla_moe_suites::verify_mla_absorbed(true).is_err(),
            "negative control perturbation on mla_absorbed suite must be rejected"
        );
    }

    #[test]
    fn dsa_indexer_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            mla_moe_suites::verify_dsa_indexer(false).is_ok(),
            "clean dsa_indexer suite must pass parity checks"
        );
        assert!(
            mla_moe_suites::verify_dsa_indexer(true).is_err(),
            "negative control perturbation on dsa_indexer suite must be rejected"
        );
    }

    #[test]
    fn ihc_engram_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            mla_moe_suites::verify_ihc_engram(false).is_ok(),
            "clean ihc_engram suite must pass parity checks"
        );
        assert!(
            mla_moe_suites::verify_ihc_engram(true).is_err(),
            "negative control perturbation on ihc_engram suite must be rejected"
        );
    }

    #[test]
    fn gated_hc_block_sparse_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            gated_hc_suites::verify_gated_hc_block_sparse(false).is_ok(),
            "clean gated_hc_block_sparse suite must pass parity checks"
        );
        assert!(
            gated_hc_suites::verify_gated_hc_block_sparse(true).is_err(),
            "negative control perturbation on gated_hc_block_sparse suite must be rejected"
        );
    }

    #[test]
    fn ngram_row_cache_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            gated_hc_suites::verify_ngram_row_cache(false).is_ok(),
            "clean ngram_row_cache suite must pass parity checks"
        );
        assert!(
            gated_hc_suites::verify_ngram_row_cache(true).is_err(),
            "negative control perturbation on ngram_row_cache suite must be rejected"
        );
    }

    #[test]
    fn moe_e512_clamped_gate_passes_clean_and_rejects_unclamped_swiglu() {
        assert!(
            mla_moe_suites::verify_moe_e512_clamped(false).is_ok(),
            "clean moe_e512_clamped suite must pass parity checks"
        );
        assert!(
            mla_moe_suites::verify_moe_e512_clamped(true).is_err(),
            "negative control unclamped SwiGLU on moe_e512_clamped suite must be rejected"
        );
    }

    #[test]
    fn affine_g64_small_m_matrix_gate_passes_clean_and_rejects_q5_bitshift() {
        let report = run_suites(&["affine_g64_small_m_matrix"], false)
            .expect("affine_g64_small_m_matrix clean report");
        assert!(
            report.passed,
            "clean affine_g64_small_m_matrix suite must pass: {:?}",
            report.results
        );
        assert_eq!(report.metallib_digest, sha256_hex(KERNEL_METALLIB));
        assert_eq!(report.tensor_metallib_digest, sha256_hex(TENSOR_METALLIB));
        assert!(
            gated_hc_suites::verify_affine_g64_small_m_matrix(true).is_err(),
            "negative control 1-bit-shifted Q5 bitstream on affine_g64_small_m_matrix must be rejected"
        );
    }

    #[test]
    fn bf16_splitk_gate_passes_clean_and_rejects_perturbed_output() {
        assert!(
            verify_bf16_splitk(false).is_ok(),
            "clean bf16_splitk suite must pass parity checks"
        );
        assert!(
            verify_bf16_splitk(true).is_err(),
            "negative control perturbation on bf16_splitk suite must be rejected"
        );
    }

    #[test]
    fn f32_to_f16_bits_exact_verify_matches_ieee754_subnormal_rne_boundaries() {
        // Exact halfway 2^-25 (unbiased = -25, mant = 0) ties to even -> +0.0 / -0.0.
        let half_min_subnormal = f32::from_bits((127 - 25) << 23);
        assert_eq!(f32_to_f16_bits_exact_verify(half_min_subnormal), 0x0000);
        assert_eq!(f32_to_f16_bits_exact_verify(-half_min_subnormal), 0x8000);

        // Strictly above 2^-25 (unbiased = -25, mant = 1) MUST round up to 0x0001 (2^-24).
        let just_above_half = f32::from_bits(((127 - 25) << 23) | 1);
        assert_eq!(f32_to_f16_bits_exact_verify(just_above_half), 0x0001);
        assert_eq!(f32_to_f16_bits_exact_verify(-just_above_half), 0x8001);

        // Largest value with unbiased = -26 (< 2^-25 strictly) MUST round to 0x0000.
        let largest_unbiased_neg26 = f32::from_bits(((127 - 26) << 23) | 0x007F_FFFF);
        assert_eq!(f32_to_f16_bits_exact_verify(largest_unbiased_neg26), 0x0000);
        assert_eq!(
            f32_to_f16_bits_exact_verify(-largest_unbiased_neg26),
            0x8000
        );

        // Exact smallest subnormal 2^-24 -> 0x0001.
        let min_subnormal = f32::from_bits((127 - 24) << 23);
        assert_eq!(f32_to_f16_bits_exact_verify(min_subnormal), 0x0001);
        assert_eq!(f32_to_f16_bits_exact_verify(-min_subnormal), 0x8001);
    }

    #[test]
    fn ggml_dense_linear_gate_passes_clean_and_rejects_perturbed_output() {
        let report =
            run_suites(&["ggml_dense_linear"], false).expect("ggml_dense_linear clean report");
        assert!(
            report.passed,
            "clean ggml_dense_linear suite must pass: {:?}",
            report.results
        );
        let neg = run_suites(&["ggml_dense_linear"], true)
            .expect("ggml_dense_linear negative control report");
        assert!(
            !neg.passed,
            "negative control perturbation on ggml_dense_linear must be rejected"
        );
    }

    #[test]
    fn ggml_moe_iq_and_router_gate_passes_clean_and_rejects_perturbed_output() {
        let report = run_suites(&["ggml_moe_iq_and_router"], false)
            .expect("ggml_moe_iq_and_router clean report");
        assert!(
            report.passed,
            "clean ggml_moe_iq_and_router suite must pass: {:?}",
            report.results
        );
        let neg = run_suites(&["ggml_moe_iq_and_router"], true)
            .expect("ggml_moe_iq_and_router negative control report");
        assert!(
            !neg.passed,
            "negative control perturbation on ggml_moe_iq_and_router must be rejected"
        );
    }

    #[test]
    fn hybrid_kv_twolevel_dsa_mhc_engram_gate_passes_clean_and_rejects_perturbed_output() {
        let report = run_suites(&["hybrid_kv_twolevel_dsa_mhc_engram"], false)
            .expect("hybrid_kv_twolevel_dsa_mhc_engram clean report");
        assert!(
            report.passed,
            "clean hybrid_kv_twolevel_dsa_mhc_engram suite must pass: {:?}",
            report.results
        );
        let neg = run_suites(&["hybrid_kv_twolevel_dsa_mhc_engram"], true)
            .expect("hybrid_kv_twolevel_dsa_mhc_engram negative control report");
        assert!(
            !neg.passed,
            "negative control perturbation on hybrid_kv_twolevel_dsa_mhc_engram must be rejected"
        );
    }
}
