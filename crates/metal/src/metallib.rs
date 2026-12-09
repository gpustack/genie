//! The build-time compiled artifacts for the kernel libraries.
//!
//! `crates/metal/build.rs` runs `hack/lib/build-metallib.sh` into
//! `$OUT_DIR/kernels-build/` from the committed `.metal` sources and family
//! sidecars, and the constants below embed those artifacts directly into the
//! binary so one `genie` executable runs across Apple Silicon generations.

/// Platform code for `METALLIB_PLATFORM_MACOS` in the binary `MTLB` header.
pub const METALLIB_PLATFORM_MACOS: u8 = 1;

/// Parsed binary header of a compiled `.metallib` (`MTLB`) container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetallibHeader {
    /// Whether the header marks a macOS target.
    pub macos_target: bool,
    /// Container format major version.
    pub file_major: u16,
    /// Container format minor version.
    pub file_minor: u16,
    /// Container format bugfix version (7 = Metal 3.1 / AIR 2.6, 8 = Metal 3.2 / AIR 2.7, 9 = Metal 4.0 / AIR 2.8).
    pub file_bugfix: u16,
    /// Whether the library targets 64-bit AIR (`air64`).
    pub arch_64bit: bool,
    /// Target OS platform identifier (`1` = macOS).
    pub platform: u8,
    /// Minimum OS deployment target major version (e.g. `14` for macOS 14.0, `26` for macOS 26.0).
    pub platform_major: u16,
    /// Minimum OS deployment target minor version.
    pub platform_minor: u8,
    /// Minimum OS deployment target patch/update version.
    pub platform_update: u8,
}

/// Parse the 16-byte `MTLB` container header prefix from raw metallib bytes.
///
/// Returns `None` when `bytes` is shorter than 16 bytes or does not begin with
/// the `MTLB` magic word.
pub fn parse_metallib_header(bytes: &[u8]) -> Option<MetallibHeader> {
    if bytes.len() < 16 || &bytes[0..4] != b"MTLB" {
        return None;
    }
    let file_major_flags = u16::from_le_bytes([bytes[4], bytes[5]]);
    let file_minor = u16::from_le_bytes([bytes[6], bytes[7]]);
    let file_bugfix = u16::from_le_bytes([bytes[8], bytes[9]]);
    let platform_flags = bytes[11];
    let platform_major = u16::from_le_bytes([bytes[12], bytes[13]]);
    Some(MetallibHeader {
        macos_target: (file_major_flags & 0x8000) != 0,
        file_major: file_major_flags & 0x7FFF,
        file_minor,
        file_bugfix,
        arch_64bit: (platform_flags & 0x80) != 0,
        platform: platform_flags & 0x7F,
        platform_major,
        platform_minor: bytes[14],
        platform_update: bytes[15],
    })
}

/// The linked metallib carrying every committed kernel that runs everywhere.
pub const KERNEL_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/kernels-build/genie.metallib"));

/// Stem used by the optional fused decode MLP library and its machine and family declarations.
pub const FUSED_MLP_STEM: &str = "nn_mlp_fused";

/// Separately embedded kernels for the opt-in fused single-token MLP.
pub const FUSED_MLP_METALLIB: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/kernels-build/genie-mlp-fused.metallib"
));

/// The linked metallib carrying the kernels that need the Metal 4 tensor
/// operations.
///
/// It is a separate library because the Metal driver compiles a library's
/// functions when the library is loaded, and a device without the M5's matrix
/// units may not be able to compile a function that uses those operations. A
/// library that carried one could then fail to load as a whole and leave the
/// device with no kernels at all. So the runtime loads this library only when
/// the device reports a family the kernel's own sidecar declares, and every
/// other device loads only [`KERNEL_METALLIB`].
pub const TENSOR_METALLIB: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/kernels-build/genie-tensor.metallib"
));

/// Descriptor for one compiled Metal library embedded in the binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedMetallib {
    /// Stable label printed by `genie --version` (`"<label> sha256 <hex>"`).
    pub label: &'static str,
    /// Output filename emitted under `kernels-build/` by `hack/lib/build-metallib.sh`.
    pub file_name: &'static str,
    /// Embedded compiled metallib bytes.
    pub bytes: &'static [u8],
}

/// Complete manifest of compiled Metal libraries embedded in the Genie binary.
///
/// Any new metallib produced by `hack/lib/build-metallib.sh` must be registered
/// here so `genie --version`, unit tests, and standalone packaging checks
/// automatically report and verify its SHA-256 digest.
pub const EMBEDDED_METALLIBS: &[EmbeddedMetallib] = &[
    EmbeddedMetallib {
        label: "metallib",
        file_name: "genie.metallib",
        bytes: KERNEL_METALLIB,
    },
    EmbeddedMetallib {
        label: "mlp-fused metallib",
        file_name: "genie-mlp-fused.metallib",
        bytes: FUSED_MLP_METALLIB,
    },
    EmbeddedMetallib {
        label: "tensor metallib",
        file_name: "genie-tensor.metallib",
        bytes: TENSOR_METALLIB,
    },
];

/// The kernel selection table, generated from the committed family sidecars.
///
/// Every entry names a kernel and the GPU families its sidecar declares. The
/// table is a property of the committed tree, never a reading of the build
/// machine's device. At runtime the caller keeps only the entries whose family
/// the current device reports through `supports_family`.
pub const KERNEL_SELECTION_TABLE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/kernels-build/kernels.table"));

/// The per-machine kernel selection table.
///
/// This is the primary routing table. It is committed by hand, because it is
/// policy: it says which kernel each machine runs, and no reading of a device
/// can decide that. The family sidecar of a kernel is the secondary gate.
///
/// Each section names the device architecture and the Metal version of one
/// machine, and the kernels that machine runs. A machine that matches no
/// section is resolved by the fallback, which is the newest kernel set the
/// machine's own Metal version supports.
pub const MACHINE_SELECTION_TABLE: &str = include_str!("../kernels/machines.table");

/// The table's entries: a kernel name and the families it declares.
fn entries() -> Vec<(String, Vec<String>)> {
    let mut entries: Vec<(String, Vec<String>)> = Vec::new();
    for line in KERNEL_SELECTION_TABLE.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix("kernel ") {
            entries.push((name.trim().to_owned(), Vec::new()));
            continue;
        }
        if let Some(family) = line.strip_prefix("family ") {
            let (_, families) = entries
                .last_mut()
                .expect("a family line follows a kernel line");
            families.push(family.trim().to_owned());
        }
    }
    entries
}

/// The machine table's sections: an architecture, a Metal version, and the
/// kernels that machine runs.
pub fn machine_sections() -> Vec<(String, String, Vec<String>)> {
    let mut sections: Vec<(String, String, Vec<String>)> = Vec::new();
    for line in MACHINE_SELECTION_TABLE.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("machine ") {
            let mut fields = rest.split_whitespace();
            let architecture = fields.next().unwrap_or_default().to_owned();
            let metal_version = fields.next().unwrap_or_default().to_owned();
            sections.push((architecture, metal_version, Vec::new()));
            continue;
        }
        if let Some(kernel) = line.strip_prefix("kernel ") {
            let (_, _, kernels) = sections
                .last_mut()
                .expect("a kernel line follows a machine line");
            kernels.push(kernel.trim().to_owned());
        }
    }
    sections
}

/// The file stem whose sidecar declares the tensor library's family set.
///
/// The selection table names kernels by their file, because that is what the
/// sidecars name. The tensor library's kernels are all in one file, so one
/// stem stands for all of them.
pub const TENSOR_KERNEL_STEM: &str = "nn_linear_tensor";

/// The MSL functions that live in the tensor library.
///
/// The runtime looks a function up in this list to decide which library to
/// build it from.
pub const TENSOR_KERNEL_FUNCTIONS: &[&str] = &[
    "q4_matmul_tensor",
    "q4_matmul_tensor_bf16",
    "q4_matmul_tensor_m64",
    "q4_matmul_tensor_bf16_m64",
    "q4_matmul_tensor_m32",
    "q4_matmul_tensor_bf16_m32",
    "q4_matmul_tensor_residual_m32",
    "q4_matmul_tensor_up_swiglu_m32",
    "q4_matmul_tensor_m32_splitk",
    "q4_matmul_tensor_residual_m32_splitk",
    "q4_f16_prefill_m128",
    "q4_f16_prefill_bf16_m128",
    "q4_f16_prefill_residual_m128",
    "q4_f16_prefill_up_swiglu_m128",
    "q4_f16_staged_m48",
    "q4_f16_staged_m64",
    "q4_f16_staged_bf16_m48",
    "q4_f16_staged_bf16_m64",
    "q4_f16_staged_residual_m48",
    "q4_f16_staged_residual_m64",
    "q4_f16_staged_up_swiglu_m48",
    "q4_f16_staged_up_swiglu_m64",
    "attention_prefill_tensor_paged_bf16_d128_bq16",
    "attention_prefill_tensor_paged_bf16_d256_bq16",
    "q5_matmul_tensor",
    "q5_matmul_tensor_m64",
    "q6_matmul_tensor",
    "q6_matmul_tensor_m64",
    "q6_matmul_tensor_m32",
    "q6_matmul_sg_tensor_m32",
    "q6_matmul_sg_tensor_sk4_r8",
    "q6_matmul_sg_tensor_sk8_r8",
    "q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
    "q6_matmul_tensor_split5",
    "q6_matmul_tensor_split5_m64",
    "q6_matmul_tensor_split5_m32",
    "q6_matmul_sg_tensor_split5_m32",
    "q6_matmul_sg_tensor_split5_sk4_r8",
    "q6_matmul_tensor_w6a8",
    "q6_matmul_tensor_w6a8_split5",
    "q8_matmul_tensor",
    "q8_matmul_tensor_m64",
    "q8_matmul_tensor_m32",
    "q8_matmul_sg_tensor_m32",
    "q8_matmul_sg_tensor_sk4_m16",
    "q8_matmul_sg_tensor_m16_sk8_part",
    "hc_up_gated_mix_q8_g64_m16",
    "bf16_f16a_matmul_tensor",
    "bf16_f16a_matmul_tensor_m64",
    "bf16_f16a_matmul_tensor_sk4_m16",
    "bf16_f32a_matmul_tensor_s16",
    "bf16_matmul_tensor",
    "bf16_matmul_tensor_m32",
    "bf16_matmul_tensor_bias_bf16",
    "bf16_matmul_tensor_bias_f32",
    "bf16_matmul_tensor_bias_residual_f32",
    "bf16_matmul_tensor_bias_scaled_residual_f32",
    "bf16_matmul_tensor_bias_gelu_tanh_bf16",
    "bf16_matmul_tensor_bias_gelu_erf_bf16",
    "vision_seg_attention_tensor_d72",
    "vision_seg_attention_tensor_d64",
    "bf16_matmul_bfloat_mma",
    "f32_to_f16",
    "f32_to_bf16",
    "f32_to_i8_g64",
    "bf16_to_i8_g64",
    "swiglu_f32_to_i8_g64",
    "swiglu_bf16_to_i8_g64",
    "mul_sigmoid_to_i8_g64",
    "q4_matmul_tensor_w4a8",
    "q4_matmul_tensor_w4a8_bf16",
    "q4_matmul_tensor_w4a8_m64",
    "q4_matmul_tensor_w4a8_bf16_m64",
    "q4_matmul_tensor_w4a8_m32",
    "q4_matmul_tensor_w4a8_bf16_m32",
    "moe_gather_x_half_f32",
    "moe_gather_x_half_f16",
    "loop_down_bf16_f16a_batched_tensor",
    "loop_down_bf16_f16a_batched_tensor_m16",
    "loop_down_bf16_f16a_batched_f16out_tensor",
    "loop_down_bf16_f16a_batched_f16out_tensor_m16",
    "loop_down_bf16_f16a_batched_f16out_tensor_sk4_m16",
    "loop_down_bf16_f16a_batched_f16out_tensor_sk8_m16",
    "loop_controller_mix_bf16_f16a_batched_tensor",
    "loop_controller_mix_bf16_f16a_batched_tensor_m16",
    "moe_gemm_w13_situ_q4_tensor_m128",
    "moe_gemm_w2_q4_tensor_m128",
    "moe_gemm_w2_q4_tensor_bf16_m128",
    "moe_gemm_w13_situ_q4_tensor_m64",
    "moe_gemm_w2_q4_tensor_m64",
    "moe_gemm_w2_q4_tensor_bf16_m64",
    "moe_gemm_w13_situ_q4_tensor_m32",
    "moe_gemm_w13_situ_q4_idx_tensor_m32",
    "moe_gemm_w2_q4_tensor_m32",
    "moe_gemm_w2_q4_tensor_bf16_m32",
    "moe_gemm_w13_situ_q4_tensor_m16",
    "moe_gemm_w13_situ_q4_idx_tensor_m16",
    "moe_gemm_w2_q4_tensor_m16",
    "moe_gemm_w2_q4_tensor_bf16_m16",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m128",
    "moe_gemm_w2_q4_w4a8_tensor_m128",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m64",
    "moe_gemm_w2_q4_w4a8_tensor_m64",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m32",
    "moe_gemm_w2_q4_w4a8_tensor_m32",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m16",
    "moe_gemm_w2_q4_w4a8_tensor_m16",
    "moe_gemm_w13_situ_q5_tensor_m64",
    "moe_gemm_w2_q5_tensor_m64",
    "moe_gemm_w13_situ_q5_tensor_m32",
    "moe_gemm_w2_q5_tensor_m32",
    "moe_gemm_w13_situ_q5_tensor_m16",
    "moe_gemm_w2_q5_tensor_m16",
    "moe_gemm_w13_situ_q6_tensor_m64",
    "moe_gemm_w2_q6_tensor_m64",
    "moe_gemm_w13_situ_q6_tensor_m32",
    "moe_gemm_w2_q6_tensor_m32",
    "moe_gemm_w13_situ_q6_tensor_m16",
    "moe_gemm_w2_q6_tensor_m16",
    "moe_gemm_w13_situ_q8_tensor_m64",
    "moe_gemm_w2_q8_tensor_m64",
    "moe_gemm_w13_situ_q8_tensor_m32",
    "moe_gemm_w2_q8_tensor_m32",
    "moe_gemm_w13_situ_q8_tensor_m16",
    "moe_gemm_w2_q8_tensor_m16",
    "moe_gemm_w13_situ_bf16_tensor_m64",
    "moe_gemm_w2_bf16_tensor_m64",
    "moe_gemm_w13_situ_bf16_tensor_m32",
    "moe_gemm_w2_bf16_tensor_m32",
    "moe_gemm_w13_situ_bf16_tensor_m16",
    "moe_gemm_w2_bf16_tensor_m16",
    "moe_gemm_split_gate_up_situ_q4_tensor_m128",
    "moe_gemm_w2_u8_q4_tensor_m128",
    "moe_gemm_w2_u8_q4_tensor_bf16_m128",
    "moe_gemm_split_gate_up_situ_q4_tensor_m64",
    "moe_gemm_w2_u8_q4_tensor_m64",
    "moe_gemm_w2_u8_q4_tensor_bf16_m64",
    "moe_gemm_split_gate_up_situ_q4_tensor_m32",
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_m32",
    "moe_gemm_w2_u8_q4_tensor_m32",
    "moe_gemm_w2_u8_q4_tensor_bf16_m32",
    "moe_gemm_split_gate_up_situ_q4_tensor_m16",
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_m16",
    "moe_gemm_w2_u8_q4_tensor_m16",
    "moe_gemm_w2_u8_q4_tensor_bf16_m16",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m128",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m128",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m64",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m64",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m32",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m32",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m16",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m16",
    "moe_gemm_split_gate_up_situ_q5_tensor_m64",
    "moe_gemm_w2_u8_q5_tensor_m64",
    "moe_gemm_split_gate_up_situ_q5_tensor_m32",
    "moe_gemm_w2_u8_q5_tensor_m32",
    "moe_gemm_split_gate_up_situ_q5_tensor_m16",
    "moe_gemm_w2_u8_q5_tensor_m16",
    "moe_gemm_split_gate_up_situ_q6_tensor_m64",
    "moe_gemm_w2_u8_q6_tensor_m64",
    "moe_gemm_split_gate_up_situ_q6_tensor_m32",
    "moe_gemm_w2_u8_q6_tensor_m32",
    "moe_gemm_split_gate_up_situ_q6_tensor_m16",
    "moe_gemm_w2_u8_q6_tensor_m16",
    "moe_gemm_split_gate_up_situ_q8_tensor_m64",
    "moe_gemm_w2_u8_q8_tensor_m64",
    "moe_gemm_split_gate_up_situ_q8_tensor_m32",
    "moe_gemm_w2_u8_q8_tensor_m32",
    "moe_gemm_split_gate_up_situ_q8_tensor_m16",
    "moe_gemm_w2_u8_q8_tensor_m16",
    "moe_gemm_split_gate_up_situ_bf16_tensor_m64",
    "moe_gemm_w2_u8_bf16_tensor_m64",
    "moe_gemm_split_gate_up_situ_bf16_tensor_m32",
    "moe_gemm_w2_u8_bf16_tensor_m32",
    "moe_gemm_split_gate_up_situ_bf16_tensor_m16",
    "moe_gemm_w2_u8_bf16_tensor_m16",
    "moe_gemm_split_gate_up_situ_q4_tensor_sk4_m16",
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16",
    "moe_gemm_w2_u8_q4_tensor_sk4_m16",
    "moe_gemm_w2_u8_q4_tensor_bf16_sk4_m16",
    "attn_relpos_tensor_hd128",
    "attn_relpos_paged_tensor_hd128",
    "attn_relpos_paged_tensor_int8_hd128",
    "attn_relpos_paged_tensor_gqa2_hd128",
    "attn_relpos_paged_tensor_gqa_split_hd128",
    "attn_relpos_paged_tree_tensor_gqa_split_hd128",
    "attn_relpos_paged_bf16_tensor_gqa_split_prefix_hd128",
    "attn_relpos_paged_bf16_tensor_gqa64_split_hd128",
    "attn_relpos_paged_tree_bf16_tensor_gqa64_split_hd128",
    "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_hd128",
    "attn_relpos_paged_bf16_tensor_gqa128_split_prefix_hd128",
    "attn_relpos_paged_tensor_gqa_split_t16_hd128",
    "attn_relpos_paged_tree_tensor_gqa_split_t16_hd128",
    "attn_relpos_paged_bf16_tensor_gqa64_split_t16_hd128",
    "attn_relpos_paged_tree_bf16_tensor_gqa64_split_t16_hd128",
    "attn_relpos_paged_bf16_tensor_gqa_split_b8_t16_hd128",
    "attn_relpos_paged_tree_bf16_tensor_gqa_split_b8_t16_hd128",
    "attn_relpos_paged_bf16_tensor_gqa_split_prefix_b8_hd128",
    "attn_relpos_paged_bf16_tensor_gqa64_split_b8_t16_hd128",
    "attn_relpos_paged_tree_bf16_tensor_gqa64_split_b8_t16_hd128",
    "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_b8_hd128",
    "relpos_prequant_kv_bf16_to_i8_hd128",
    "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_kv_i8_hd128",
    "dflash_draft_attention_bf16_tensor_gqa4_split_hd128",
    "dflash_draft_attention_split_reduce_hd128",
    "attn_relpos_paged_tensor_gqa2_int8_hd128",
    "relpos_prep_q_gqa_f16",
    "attn_relpos_paged_tensor_gqa_hd128",
    "attn_relpos_paged_tensor_gqa_int8_hd128",
    "mla_attend_tensor_f16",
    "mla_attend_tensor_tree_f16",
    "mla_attend_tensor_splitk_part_f16",
    "mla_attend_tensor_splitk_part_tree_f16",
    "mla_prep_q_q8_tensor",
    "mla_prep_q_q4_tensor",
    "mla_prep_q_bf16_tensor",
    "mla_vup_gate_q8_tensor",
    "mla_vup_gate_q4_tensor",
    "mla_vup_gate_bf16_tensor",
];

/// The MSL functions committed unconditionally in `nn_linear.metal`.
pub const SHIPPED_LINEAR_KERNEL_FUNCTIONS: &[&str] = &[
    "q4_matmul",
    "q4_matmul_wide",
    "q4_matmul_block",
    "q4_matmul_tiled",
    "embed_q4",
    "q4_matmul_few_rows_partial",
    "q4_matmul_few_rows_reduce",
    "q4_matmul_mma",
    "q4_matmul_split",
    "q4_matmul_split_reduce",
    "q4_matmul_narrow",
];

/// The MSL functions committed unconditionally in `nn_linear_half.metal`.
pub const HALF_MMA_KERNEL_FUNCTIONS: &[&str] = &[
    "q4_matmul_mma_half",
    "mma_f32_to_f16",
    "q4_matmul_mma_half_wide",
    "q4_matmul_mma_half_wide_bf16",
    "q4_dequant_f16_tiled",
    "f16_matmul_mma_tiled",
    "f16_matmul_mma_tiled_bf16",
];

/// The MSL functions committed unconditionally in `nn_bf16.metal`.
pub const BF16_KERNEL_FUNCTIONS: &[&str] = &[
    "bf16_tile_matmul_partial",
    "bf16_tile_matmul_reduce",
    "bf16_matmul_mma",
];

/// The linear projection MSL functions committed unconditionally in `dflash.metal`.
pub const DFLASH_LINEAR_KERNEL_FUNCTIONS: &[&str] =
    &["f8e4m3_block_matmul", "bf16_matmul", "bf16_matmul_mma_m16"];

/// Additional DFlash2 drafter ring-commit MSL functions committed in `dflash.metal`.
pub const DFLASH_COMMIT_KERNEL_FUNCTIONS: &[&str] = &["dflash_draft_context_kv_ring_bf16_pair"];

/// The embedding gather MSL function committed in `nn_core.metal`.
pub const CORE_EMBED_KERNEL_FUNCTIONS: &[&str] = &["embed"];

/// The file stem whose sidecar declares the one-row kernel's family set.
///
/// The selection table names kernels by their file, because that is what the
/// sidecars name. This kernel's file declares a narrower family set than the
/// tree's, so the table routes a device to it or to the shipped kernel.
pub const ROW_KERNEL_STEM: &str = "nn_linear_row";

/// The MSL functions committed unconditionally in `nn_linear_row.metal`.
pub const ROW_KERNEL_FUNCTIONS: &[&str] = &[
    "q4_matmul_row",
    "q4_matmul_row_group",
    "q4_decode_pair_5120",
    "q4_decode_pair_6144",
    "q4_decode_pair_17408",
    "q4_decode_row_pair_5120",
    "q4_decode_row_pair_6144",
    "q4_decode_row_pair_17408",
    "q4_decode_pair_6144_add",
    "q4_decode_pair_fused3_5120",
    "q4_decode_pair_gdn4_5120",
    "q4_decode_g64_f32",
    "q4_decode_g64_add_f32",
    "q4_decode_g64_fused3_f32",
    "q4_decode_g64_gate_up_swiglu_f32",
    "q4_matmul_skinny_r1",
    "q4_matmul_skinny_r2",
    "q4_matmul_skinny_r1_n1",
    "q4_matmul_skinny_r2_n1",
    "skinny_f32_to_f16_rowsums",
    "swiglu_f32_to_f16_rowsums",
    "q4_matmul_skinny_f16_r1",
    "q4_matmul_skinny_f16_r2",
    "q4_matmul_skinny_f16_r1_n2",
    "q4_matmul_skinny_f16_r2_n2",
    "q4_matmul_skinny_f16_r1_n1",
    "q4_matmul_skinny_f16_r2_n1",
    "q4_matmul_skinny_f16_r1_n2_s8",
    "q4_matmul_skinny_f16_r1_n2_ks4",
    "q4_matmul_skinny_f16_r2_n2_ks4",
    "q4_matmul_skinny_f16_fused2_r1",
    "q4_matmul_skinny_f16_fused2_r1_s8",
    "q4_matmul_skinny_f16_fused2_r2",
    "q4_matmul_skinny_f16_fused3_r1",
    "q4_matmul_skinny_f16_fused3_r1_s8",
    "q4_matmul_skinny_f16_fused3_r2",
    "q4_matmul_skinny_f16_ab_splitk_r1",
    "q4_matmul_skinny_f16_ab_splitk_r2",
    "q4_matmul_skinny_ab_reduce",
    "q4_decode_r2",
    "q4_decode_r2_5120",
    "q4_decode_r2_6144",
    "q4_decode_r2_17408",
    "q4_decode_r2_n1",
    "q4_decode_r3",
    "q4_decode_r3_5120",
    "q4_decode_r3_6144",
    "q4_decode_r3_17408",
    "q4_decode_r3_n1",
];

/// The file stem whose sidecar declares the half-operand matmul's family set.
///
/// The selection table names kernels by their file, because that is what the
/// sidecars name. This kernel's file declares a narrower family set than the
/// tree's, so the table routes a device to it or to the shipped kernel.
pub const HALF_MMA_KERNEL_STEM: &str = "nn_linear_half";

/// The file stem whose sidecar declares the shipped kernels' family set.
///
/// This is the file the shipped kernels live in: the wide one-row kernel for
/// the decode and the matrix kernel for the block. Its sidecar names the
/// architectures and no Metal version, so it excludes no Metal version, and
/// it is the family fallback when nothing newer is admitted.
pub const SHIPPED_KERNEL_STEM: &str = "nn_linear";

/// The file stem whose sidecar declares the affine Q5G64 linear kernels.
pub const Q5_KERNEL_STEM: &str = "nn_linear_q5";

/// The MSL functions committed unconditionally in `nn_linear_q5.metal`.
pub const Q5_KERNEL_FUNCTIONS: &[&str] = &[
    "embed_gather_q5",
    "q5_matmul_row",
    "q5_matmul_row_bf16",
    "q5_matmul_skinny",
    "q5_matmul_mma",
    "q5_matmul_mma_bf16",
];

/// The file stem whose sidecar declares the mixed-precision Q6G64/Q8G64/BF16
/// linear and embedding gather kernels.
pub const Q6_Q8_KERNEL_STEM: &str = "nn_linear_q6_q8";

/// The MSL functions committed unconditionally in `nn_linear_q6_q8.metal`.
pub const Q6_Q8_KERNEL_FUNCTIONS: &[&str] = &[
    "embed_gather_q6",
    "embed_gather_q8",
    "embed_gather_bf16",
    "q6_matmul",
    "q6_matmul_row",
    "q6_matmul_skinny",
    "q6_matmul_mma",
    "q8_matmul",
    "q8_matmul_row",
    "q8_matmul_row_pair",
    "q8_matmul_row_triple",
    "q8_matmul_row_quad",
    "q8_matmul_skinny",
    "q8_matmul_skinny_pair",
    "q8_matmul_skinny_triple",
    "q8_matmul_skinny_quad",
    "q8_matmul_mma",
    "q8_matmul_skinny_f16_r1_n1_s4",
    "q8_matmul_skinny_f16_r1_n2_s4",
    "q8_matmul_skinny_f16_r1_n2_s8",
    "q8_matmul_skinny_f16_r1_n2_ks4",
    "q8_matmul_skinny_splitk_reduce",
    "q8_matmul_skinny_f16_fused2_r1_n1_s4",
    "q8_matmul_skinny_f16_fused3_r1_n1_s4",
];

/// The file stem whose sidecar declares the looped-block, ShortConv, RelPos attention, and SITU kernels.
pub const LOOP_OPS_KERNEL_STEM: &str = "nn_loop_ops";

/// The MSL functions committed unconditionally in `nn_loop_ops.metal`.
pub const LOOP_OPS_KERNELS: &[&str] = &[
    "situ_gate_up_f32",
    "situ_f32",
    "logit_softcap_f32",
    "add_f32",
    "copy_f32",
    "copy_vec4_f32",
    "shortconv_f32",
    "shortconv_vec4_f32",
    "shortconv_residual_vec4_f32",
    "shortconv_update_ring_f32",
    "shortconv_update_ring_vec4_f32",
    "kv_prep_f32",
    "kv_prep_paged_batched_bf16",
    "swa_ring_update_f32",
    "kv_global_append_f32",
    "swa_ring_update_bf16",
    "kv_global_append_bf16",
    "attn_relpos_f32",
    "attn_relpos_bf16_kv",
    "attn_relpos_bf16_kv_gqa_split",
    "attn_relpos_bf16_kv_reduce",
    "attn_relpos_paged_bf16_kv",
    "attn_relpos_paged_bf16_kv_gqa_split",
    "attn_relpos_paged_bf16_kv_sg4_hd128",
    "attn_relpos_paged_bf16_kv_gqa_split_b8",
    "loop_rms_concat_f32",
    "loop_controller_mix_f32",
    "loop_controller_mix_bf16",
    "loop_controller_apply_f32",
    "attn_res_mix_f32",
    "q4_matmul_row_f32",
    "bf16_matmul_row_f32",
    "f32_matmul_row",
    "bf16_matmul_tile_f32",
    "shortconv_tree_batched_f32",
    "shortconv_compact_tree_f32",
    "loop_rms_concat_batched_f32",
    "loop_rms_concat_batched_f16",
    "loop_down_bf16_batched_row_f32",
    "loop_down_bf16_batched_f32_mma",
    "loop_controller_mix_bf16_batched_r1",
    "loop_controller_mix_bf16_batched_mma_r8",
    "loop_controller_mix_bf16_batched_mma",
    "rmsnorm_batched_f32",
    "rmsnorm_batched_f16_padded",
    "kv_prep_paged_batched_fp32",
    "kv_prep_paged_batched_int8",
    "attn_relpos_paged_fp32_kv",
    "attn_relpos_paged_int8_kv",
    "attn_relpos_paged_int8_kv_gqa_split",
    "attn_relpos_paged_int8_kv_gqa_split_b8",
    "attn_relpos_paged_tree_bf16_kv_gqa_split_b8",
    "attn_relpos_paged_tree_int8_kv_gqa_split_b8",
    "attn_relpos_paged_tree_fp32_kv_gqa_split_b8",
    "copy_f32_to_bf16_vec4",
    "copy_bf16_vec4",
    "shortconv_kv_pair_batched_f32",
    "attn_res_mix_bf16_f32",
    "attn_res_scores_bf16_f32",
    "attn_res_combine_bf16_f32",
    "loop_down_bf16_f16a_batched_row_f16out",
];

/// The file stem whose sidecar declares the universal FlashAttention-2 relative-position prefill kernel.
pub const ATTN_RELPOS_PREFILL_KERNEL_STEM: &str = "nn_attn_relpos_prefill";

/// The MSL functions committed unconditionally in `nn_attn_relpos_prefill.metal`.
pub const ATTN_RELPOS_PREFILL_KERNELS: &[&str] = &[
    "attn_relpos_mma_hd128",
    "attn_relpos_paged_mma_hd128",
    "attn_relpos_paged_mma_gqa_bq8_b8_hd128",
    "attn_relpos_paged_mma_int8_hd128",
    "attn_relpos_paged_mma_fp32_hd128",
    "attn_relpos_paged_mma_gqa_bq8_b8_int8_hd128",
];

/// The file stem whose sidecar declares the sparse MoE grouped execution kernels.
pub const MOE_GROUPED_KERNEL_STEM: &str = "nn_moe_grouped";

/// The MSL functions committed unconditionally in `nn_moe_grouped.metal`.
pub const MOE_GROUPED_KERNEL_FUNCTIONS: &[&str] = &[
    "moe_route_topk_f32",
    "moe_plan_indirect_gemv",
    "moe_route_topk_plan_indirect_gemv_f32",
    "moe_route_topk_plan_indirect_gemv_r1_f32",
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    "moe_scan_and_emit_buckets_4b",
    "moe_place_tokens",
    "moe_f32_to_f16_sat",
    "moe_combine_topk_f32",
    "moe_combine_topk_bf16",
    "moe_combine_topk_f32_add",
    "moe_combine_topk_bf16_add",
    "moe_combine_topk_f32_add_rmsnorm",
    "moe_combine_topk_bf16_add_rmsnorm",
    "moe_combine_shortconv_batched_f32",
    "moe_combine_shortconv_batched_bf16",
    "moe_combine_shortconv_prefill_f32",
    "moe_combine_shortconv_prefill_bf16",
    "moe_combine_update_ring_f32",
    "moe_combine_update_ring_bf16",
    "moe_gemv_w13_situ_q4",
    "moe_gemv_w2_q4",
    "moe_gemv_w13_situ_q5",
    "moe_gemv_w2_q5",
    "moe_gemv_w13_situ_q6",
    "moe_gemv_w2_q6",
    "moe_gemv_w13_situ_q8",
    "moe_gemv_w2_q8",
    "moe_gemv_w13_situ_q4_r1",
    "moe_gemv_w2_q4_r1",
    "moe_gemv_w13_situ_q5_r1",
    "moe_gemv_w2_q5_r1",
    "moe_gemv_w13_situ_q6_r1",
    "moe_gemv_w2_q6_r1",
    "moe_gemv_w13_situ_q8_r1",
    "moe_gemv_w2_q8_r1",
    "moe_gemv_w13_situ_q4_r8",
    "moe_gemv_w2_q4_r8",
    "moe_gemv_w13_situ_q5_r8",
    "moe_gemv_w2_q5_r8",
    "moe_gemv_w13_situ_q6_r8",
    "moe_gemv_w2_q6_r8",
    "moe_gemv_w13_situ_q8_r8",
    "moe_gemv_w2_q8_r8",
    "moe_gemv_w13_situ_bf16",
    "moe_gemv_w2_bf16",
    "moe_gemv_w13_situ_f32",
    "moe_gemv_w2_f32",
    "moe_gemm_w13_situ_q4_m64",
    "moe_gemm_w2_q4_m64",
    "moe_gemm_w13_situ_q4_m32",
    "moe_gemm_w2_q4_m32",
    "moe_gemm_w13_situ_q4_m16",
    "moe_gemm_w2_q4_m16",
    "moe_gemm_w13_situ_q5_m64",
    "moe_gemm_w2_q5_m64",
    "moe_gemm_w13_situ_q5_m32",
    "moe_gemm_w2_q5_m32",
    "moe_gemm_w13_situ_q5_m16",
    "moe_gemm_w2_q5_m16",
    "moe_gemm_w13_situ_q6_m64",
    "moe_gemm_w2_q6_m64",
    "moe_gemm_w13_situ_q6_m32",
    "moe_gemm_w2_q6_m32",
    "moe_gemm_w13_situ_q6_m16",
    "moe_gemm_w2_q6_m16",
    "moe_gemm_w13_situ_q8_m64",
    "moe_gemm_w2_q8_m64",
    "moe_gemm_w13_situ_q8_m32",
    "moe_gemm_w2_q8_m32",
    "moe_gemm_w13_situ_q8_m16",
    "moe_gemm_w2_q8_m16",
    "moe_gemm_w13_situ_bf16_m64",
    "moe_gemm_w2_bf16_m64",
    "moe_gemm_w13_situ_bf16_m32",
    "moe_gemm_w2_bf16_m32",
    "moe_gemm_w13_situ_bf16_m16",
    "moe_gemm_w2_bf16_m16",
    "moe_grouped_f32_w13_situ",
    "moe_grouped_f32_w2",
    "moe_plan_tensor_4b_small",
    "moe_gemv_w13_situ_q4_c2_r8",
    "moe_gemv_w13_situ_q4_c2_r16",
    "moe_gemv_w2_q4_hw2_bf16_r1",
    "moe_gemv_w2_q4_hw2_bf16_r8",
    "moe_gemv_w2_q4_hw2_bf16_r16",
    "moe_gemv_w13_situ_q4_mma_r8",
    "moe_gemv_w2_q4_mma_bf16_r8",
    "moe_gemv_w2_q4_qw_bf16_r8",
    "moe_scatter_wave_y_f32",
    "moe_scatter_wave_y_bf16",
    "moe_interleave_w13_slots",
];

/// Zero-copy split gate/up and byte-addressed (`u8`) MoE kernels in `nn_moe_grouped.metal`.
pub const MOE_SPLIT_GROUPED_KERNELS: &[&str] = &[
    "moe_gemv_split_gate_up_situ_q4",
    "moe_gemv_split_gate_up_situ_q4_r1",
    "moe_gemv_split_gate_up_situ_q4_r8",
    "moe_gemv_w2_u8_q4",
    "moe_gemv_w2_u8_q4_r1",
    "moe_gemv_w2_u8_q4_r8",
    "moe_gemv_split_gate_up_situ_q5",
    "moe_gemv_split_gate_up_situ_q5_r1",
    "moe_gemv_split_gate_up_situ_q5_r8",
    "moe_gemv_w2_u8_q5",
    "moe_gemv_w2_u8_q5_r1",
    "moe_gemv_w2_u8_q5_r8",
    "moe_gemv_split_gate_up_situ_q6",
    "moe_gemv_split_gate_up_situ_q6_r1",
    "moe_gemv_split_gate_up_situ_q6_r8",
    "moe_gemv_w2_u8_q6",
    "moe_gemv_w2_u8_q6_r1",
    "moe_gemv_w2_u8_q6_r8",
    "moe_gemv_split_gate_up_situ_q8",
    "moe_gemv_split_gate_up_situ_q8_r1",
    "moe_gemv_split_gate_up_situ_q8_r8",
    "moe_gemv_w2_u8_q8",
    "moe_gemv_w2_u8_q8_r1",
    "moe_gemv_w2_u8_q8_r8",
    "moe_gemv_split_gate_up_situ_q4_c2_r8",
    "moe_gemv_split_gate_up_situ_q4_c2_r16",
    "moe_gemv_split_gate_up_situ_q4_p4_r1",
    "moe_gemv_split_gate_up_situ_q4_p4_r8",
    "moe_gemv_split_gate_up_situ_q4_p4_shared_r1",
    "moe_gemv_split_gate_up_situ_q4_hw_p4_shared_r1",
    "moe_gemv_w2_u8_q4_hw2_bf16_r1",
    "moe_gemv_w2_u8_q4_hw2_bf16_r8",
    "moe_gemv_w2_u8_q4_hw2_bf16_r16",
    "moe_gemv_w2_q4_qw_p4_bf16_r1",
    "moe_gemv_w2_q4_qw_p4_bf16_r8",
    "moe_gemv_w2_q4_qw_p4_shared_bf16_r1",
    "moe_gemv_split_gate_up_situ_bf16",
    "moe_gemv_split_gate_up_situ_f32",
    "moe_gemv_w2_u8_bf16",
    "moe_gemv_w2_u8_f32",
    "moe_gemm_split_gate_up_situ_q4_m64",
    "moe_gemm_w2_u8_q4_m64",
    "moe_gemm_split_gate_up_situ_q4_m32",
    "moe_gemm_w2_u8_q4_m32",
    "moe_gemm_split_gate_up_situ_q4_m16",
    "moe_gemm_w2_u8_q4_m16",
    "moe_gemm_split_gate_up_situ_q5_m64",
    "moe_gemm_w2_u8_q5_m64",
    "moe_gemm_split_gate_up_situ_q5_m32",
    "moe_gemm_w2_u8_q5_m32",
    "moe_gemm_split_gate_up_situ_q5_m16",
    "moe_gemm_w2_u8_q5_m16",
    "moe_gemm_split_gate_up_situ_q6_m64",
    "moe_gemm_w2_u8_q6_m64",
    "moe_gemm_split_gate_up_situ_q6_m32",
    "moe_gemm_w2_u8_q6_m32",
    "moe_gemm_split_gate_up_situ_q6_m16",
    "moe_gemm_w2_u8_q6_m16",
    "moe_gemm_split_gate_up_situ_q8_m64",
    "moe_gemm_w2_u8_q8_m64",
    "moe_gemm_split_gate_up_situ_q8_m32",
    "moe_gemm_w2_u8_q8_m32",
    "moe_gemm_split_gate_up_situ_q8_m16",
    "moe_gemm_w2_u8_q8_m16",
    "moe_gemm_split_gate_up_situ_bf16_m64",
    "moe_gemm_w2_u8_bf16_m64",
    "moe_gemm_split_gate_up_situ_bf16_m32",
    "moe_gemm_w2_u8_bf16_m32",
    "moe_gemm_split_gate_up_situ_bf16_m16",
    "moe_gemm_w2_u8_bf16_m16",
    "moe_grouped_f32_split_gate_up_situ",
    "moe_grouped_f32_w2_u8",
];

/// The file stem whose sidecar declares the Block-32 Walsh-Hadamard (FWHT32)
/// online incoherence kernels.
pub const FWHT32_KERNEL_STEM: &str = "nn_fwht32";

/// The MSL functions committed unconditionally in `nn_fwht32.metal`.
pub const FWHT32_KERNEL_FUNCTIONS: &[&str] = &[
    "fwht32_in_f32",
    "fwht32_out_f32",
    "fwht32_out_add_f32",
    "fwht32_out_split_ba_f32",
    "fwht32_in_to_f16",
    "fwht32_in_to_f16_rowsums",
    "fwht32_in_to_i8_g64",
    "fwht32_swiglu_fwht32_f32",
    "fwht32_swiglu_fwht32_to_f16",
    "fwht32_swiglu_fwht32_to_f16_rowsums",
    "fwht32_bf16_swiglu_fwht32_to_i8_g64",
    "mul_sigmoid_fwht32_in_to_f16_rowsums",
    "mul_sigmoid_fwht32_in_to_i8_g64",
];

/// The file stem whose sidecar declares the gated-delta recurrence kernels.
pub const GDN_KERNEL_STEM: &str = "nn_gdn";

/// Equal-width best-first tree verification kernels in `nn_gdn.metal`.
pub const GDN_TREE_KERNEL_FUNCTIONS: &[&str] = &[
    "conv1d_silu_tree_deferred",
    "gdn_step_tree_deferred",
    "gdn_step_tree_deferred_w16",
    "gdn_compact_tree_pending",
    "gdn_gather_rows_f32",
];

/// Equal-width best-first tree RoPE, attention, and KV compaction kernels in
/// `nn_core.metal` and `nn_attn_paged.metal`.
pub const TREE_ATTN_KERNEL_FUNCTIONS: &[&str] = &[
    "rope_q_tree",
    "rope_k_paged_tree_fp32",
    "rope_k_paged_tree_bf16",
    "rope_k_paged_tree_int8",
    "attention_paged_tree_fp32",
    "attention_paged_tree_bf16",
    "attention_paged_tree_int8",
    "attention_multirow_paged_tree_ds1_fp32",
    "attention_multirow_paged_tree_ds1_bf16",
    "attention_multirow_paged_tree_ds1_int8",
    "attention_multirow_paged_tree_ds2_fp32",
    "attention_multirow_paged_tree_ds2_bf16",
    "attention_multirow_paged_tree_ds2_int8",
    "kv_compact_tree_paged_fp32",
    "kv_compact_tree_paged_bf16",
    "kv_compact_tree_paged_int8",
];

/// The file stem whose sidecar declares the universal absorbed MLA and
/// trailing interleaved RoPE/MRoPE kernels.
pub const MLA_KERNEL_STEM: &str = "nn_mla";

/// The file stem whose sidecar declares the Apple10+ Metal 4 `matmul2d`
/// absorbed MLA kernels.
pub const MLA_TENSOR_KERNEL_STEM: &str = "nn_mla_tensor";

/// The file stem whose sidecar declares the compressed IndexPool DSA kernels.
pub const DSA_INDEXER_KERNEL_STEM: &str = "nn_dsa_indexer";

/// The file stem whose sidecar declares the 4-stream iHC and Engram kernels.
pub const IHC_ENGRAM_KERNEL_STEM: &str = "nn_ihc_engram";

/// The file stem whose sidecar declares the grouped RMSNorm, gated
/// hyper-connection, dilated Conv1d, and block-sparse GQA kernels.
pub const GATED_HC_KERNEL_STEM: &str = "nn_gated_hc";

/// The file stem whose sidecar declares the Apple10+ Metal 4 `matmul2d`
/// block-sparse causal GQA kernels (`nn_block_sparse_tensor.metal`).
pub const BLOCK_SPARSE_TENSOR_KERNEL_STEM: &str = "nn_block_sparse_tensor";

/// The file stem whose sidecar declares the portable single-threadgroup GPU
/// speculative draft tree selector (`nn_draft_select_tree.metal`).
pub const DRAFT_SELECT_TREE_KERNEL_STEM: &str = "nn_draft_select_tree";

/// The MSL functions committed unconditionally in `nn_draft_select_tree.metal`.
pub const DRAFT_SELECT_TREE_KERNEL_FUNCTIONS: &[&str] = &["draft_select_tree_gpu"];

/// The file stem whose sidecar declares the Apple10+ Metal 4 Split-KV paged
/// INT8 relative-position attention and GPU tree topology packing kernels
/// (`nn_relpos_attention_split.metal`).
pub const RELPOS_ATTENTION_SPLIT_KERNEL_STEM: &str = "nn_relpos_attention_split";

/// The GPU tree topology packing function committed in `nn_relpos_attention_split.metal`.
pub const RELPOS_ATTENTION_SPLIT_TREE_PACK_FUNCTIONS: &[&str] = &["pack_relpos_gpu_tree_inputs"];

/// The GPU families the selection table declares for one kernel.
///
/// The families are the ones the kernel's own sidecar declares, so this is a
/// property of the committed tree rather than a reading of the device. A
/// kernel the table does not name declares no family, and therefore serves
/// no device.
pub fn kernel_families(kernel: &str) -> Vec<String> {
    entries()
        .into_iter()
        .find(|(name, _)| name == kernel)
        .map(|(_, families)| families)
        .unwrap_or_default()
}

/// Whether the selection table serves one kernel on one GPU family.
///
/// This is the sidecar's own answer: the kernel's sidecar declares the
/// families it is served on, and this says whether the family is one of them.
pub fn kernel_serves_family(kernel: &str, family: &str) -> bool {
    kernel_families(kernel)
        .iter()
        .any(|declared| declared == family)
}

/// Whether a family name names a chip architecture.
///
/// The `apple` families name the chip's own generation. The deprecated `mac`
/// families name a chip too, and Metal documents each of them as a
/// replacement for an older `apple` family, so a device that reports one
/// reports that `apple` family as well.
pub fn family_names_an_architecture(family: &str) -> bool {
    family.starts_with("apple") || family.starts_with("mac")
}

/// Whether a family name names a Metal version.
pub fn family_names_a_metal_version(family: &str) -> bool {
    family.starts_with("metal")
}

/// Whether the kernel's own family sidecar accepts one device.
///
/// This is the secondary gate. A sidecar's families are of two kinds that bear
/// on a routing. The architecture families name the chip, and the Metal version
/// families name the Metal version. A sidecar that declares no family of a
/// kind does not exclude the device on that kind. The deprecated `common`
/// families name a feature-set baseline rather than a chip or a Metal version,
/// so they exclude neither.
pub fn kernel_serves_device(kernel: &str, architecture: &str, metal_version: &str) -> bool {
    let families = kernel_families(kernel);
    let architectures: Vec<&String> = families
        .iter()
        .filter(|family| family_names_an_architecture(family))
        .collect();
    let metal_versions: Vec<&String> = families
        .iter()
        .filter(|family| family_names_a_metal_version(family))
        .collect();
    (architectures.is_empty() || architectures.iter().any(|family| *family == architecture))
        && (metal_versions.is_empty()
            || metal_versions.iter().any(|family| *family == metal_version))
}

/// The table's section for one machine, when the table names it.
///
/// The machine is the architecture and the Metal version the device reports.
/// The section that names it is the one whose architecture and Metal version
/// are both the machine's own, and the section names the kernels that machine
/// runs. A machine the table does not name has no section, and the caller
/// resolves it by the fallback rather than by this table.
pub fn machine_section(architecture: &str, metal_version: &str) -> Option<Vec<String>> {
    machine_sections()
        .into_iter()
        .find(|(declared_architecture, declared_metal_version, _)| {
            declared_architecture == architecture && declared_metal_version == metal_version
        })
        .map(|(_, _, kernels)| kernels)
}

/// Whether the per-machine selection table routes one machine to one kernel.
///
/// The machine is the architecture and the Metal version the device reports.
/// The table names no section for a machine it does not route, and the
/// routing resolves such a machine by the fallback.
pub fn machine_serves_kernel(architecture: &str, metal_version: &str, kernel: &str) -> bool {
    machine_section(architecture, metal_version)
        .is_some_and(|kernels| kernels.iter().any(|declared| declared == kernel))
}

/// The Metal version a kernel's sidecar needs, as a rank.
///
/// The sidecar names the Metal versions the kernel is served on, and the
/// highest of them is the version the kernel needs. A kernel whose sidecar
/// names no Metal version needs none, and its rank is the lowest, so the
/// shipped kernel is the oldest candidate in every family.
///
/// The rank counts the Metal versions the crate can name, from the oldest. It
/// is a rank and not a version, so two kernels that need the same Metal
/// version compare equal.
pub fn kernel_newest_metal_rank(kernel: &str) -> usize {
    kernel_families(kernel)
        .iter()
        .filter(|family| family_names_a_metal_version(family))
        .filter_map(|family| crate::identity::GpuFamily::from_name(family))
        .map(|family| {
            crate::identity::GpuFamily::METAL_VERSIONS
                .iter()
                .position(|candidate| *candidate == family)
                .map_or(0, |position| position + 1)
        })
        .max()
        .unwrap_or(0)
}

/// Whether one kernel is served on one device.
///
/// The primary gate is the per-machine selection table: the device's
/// architecture and Metal version, and the kernel the table names for that
/// machine. The secondary gate is the kernel's own family sidecar: the
/// families the kernel declares, read as the chip and the Metal version they
/// name.
///
/// The shipped kernels are the fallback and the table does not name them, so
/// this answers false for them. This is the table's own gate, and the
/// routing's answer for a machine the table does not name comes from the
/// fallback rather than from this table.
pub fn device_serves_kernel(kernel: &str, architecture: &str, metal_version: &str) -> bool {
    machine_serves_kernel(architecture, metal_version, kernel)
        && kernel_serves_device(kernel, architecture, metal_version)
}

#[cfg(test)]
mod tests {
    use super::{
        kernel_families, kernel_serves_family, HALF_MMA_KERNEL_STEM, KERNEL_SELECTION_TABLE,
        ROW_KERNEL_STEM, TENSOR_KERNEL_STEM,
    };

    /// The table's entries: a kernel name and the families it declares.
    fn entries() -> Vec<(String, Vec<String>)> {
        let mut entries: Vec<(String, Vec<String>)> = Vec::new();
        for line in KERNEL_SELECTION_TABLE.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(name) = line.strip_prefix("kernel ") {
                entries.push((name.trim().to_owned(), Vec::new()));
                continue;
            }
            if let Some(family) = line.strip_prefix("family ") {
                let (_, families) = entries
                    .last_mut()
                    .expect("a family line follows a kernel line");
                families.push(family.trim().to_owned());
            }
        }
        entries
    }

    #[test]
    fn the_table_routes_by_family() {
        // The table routes, and it routes by the GPU family the device
        // reports. Most kernels declare every family the tree names, so a
        // device cannot be routed to a different kernel by its family for
        // them. The kernel that needs the Metal 4 tensor operations declares
        // one family only, and that is what the fallback is: a device that
        // reports another family keeps the kernel that declares them all.
        let entries = entries();
        assert!(!entries.is_empty(), "the table names no kernel");
        let families = &entries[0].1;
        assert!(!families.is_empty(), "the first kernel declares no family");

        let mut restricted = Vec::new();
        for (kernel, declared) in &entries {
            if declared != families {
                restricted.push(kernel.clone());
            }
        }
        assert!(
            !restricted.is_empty(),
            "no kernel declares a narrower family set, so the table cannot route a device to a fallback"
        );
        // The families the tree names are the union of every entry's, so a
        // restricted entry may name a family the common set does not: the
        // tensor kernel names the Metal 4 family, which no other kernel does.
        let declared_by_the_tree: Vec<&String> = entries
            .iter()
            .flat_map(|(_, families)| families.iter())
            .collect();
        for kernel in &restricted {
            let declared = kernel_families(kernel);
            assert!(
                declared.len() < families.len(),
                "the kernel {kernel} declares the whole family set, so it is not a restricted entry"
            );
            assert!(
                declared
                    .iter()
                    .all(|family| declared_by_the_tree.contains(&family)),
                "the kernel {kernel} declares a family the tree does not name"
            );
        }
    }

    #[test]
    fn the_tensor_kernel_is_gated_to_the_metal_four_family() {
        // The kernel that needs the Apple10+ matrix units requires both Metal 4
        // and an Apple10/Apple11 architecture so Apple7/Apple8/Apple9 devices on
        // Metal 4 can never route to it via fallback.
        assert!(kernel_serves_family(TENSOR_KERNEL_STEM, "metal4"));
        assert!(kernel_serves_family(TENSOR_KERNEL_STEM, "apple10"));
        assert!(kernel_serves_family(TENSOR_KERNEL_STEM, "apple11"));
        assert!(!kernel_serves_family(TENSOR_KERNEL_STEM, "mac2"));
        assert!(!kernel_serves_family(TENSOR_KERNEL_STEM, "apple7"));
        assert!(!kernel_serves_family(TENSOR_KERNEL_STEM, "apple8"));
        assert!(!kernel_serves_family(TENSOR_KERNEL_STEM, "apple9"));
    }

    #[test]
    fn the_row_kernel_is_gated_to_the_families_its_sidecar_names() {
        // The simdgroup-per-row kernel is behind the per-machine table the way
        // the tensor kernel is, and its sidecar declares a narrower family set
        // than the tree's. That sidecar is the secondary gate: it says which
        // Metal versions the kernel is offered on, and it names no
        // architecture, so it admits any chip on those versions.
        assert!(
            !kernel_families(ROW_KERNEL_STEM).is_empty(),
            "the table does not name the one-row kernel, so nothing routes to it"
        );
        assert!(kernel_serves_family(ROW_KERNEL_STEM, "metal3"));
        assert!(kernel_serves_family(ROW_KERNEL_STEM, "metal4"));
        // A device outside that set keeps the kernel that declares the whole
        // set, which is the shipped one-row kernel.
        assert!(!kernel_serves_family(ROW_KERNEL_STEM, "apple7"));
    }

    #[test]
    fn the_half_kernel_is_gated_to_the_families_its_sidecar_names() {
        // The half-operand kernel is behind the per-machine table the way the
        // tensor kernel is, and its sidecar declares a narrower family set than
        // the tree's. That sidecar is the secondary gate: it says which Metal
        // versions the kernel is offered on, and it names no architecture, so
        // it admits any chip on those versions.
        assert!(
            !kernel_families(HALF_MMA_KERNEL_STEM).is_empty(),
            "the table does not name the half-operand kernel, so nothing routes to it"
        );
        assert!(kernel_serves_family(HALF_MMA_KERNEL_STEM, "metal4"));
        // Metal 3 is not named: the schedule is measured on the Metal 4
        // machine only, and a Metal 3 declaration would put it on the older
        // stack's machines through the fallback.
        assert!(!kernel_serves_family(HALF_MMA_KERNEL_STEM, "metal3"));
        // A device outside that set keeps the kernel that declares the whole
        // set, which is the shipped float32 kernel.
        assert!(!kernel_serves_family(HALF_MMA_KERNEL_STEM, "apple7"));
    }

    #[test]
    fn the_shipped_kernel_serves_every_family_the_tree_declares() {
        // The fallback the gated kernel falls back to declares every family,
        // so no device is left without a projection.
        for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
            assert!(
                kernel_serves_family("nn_linear", family),
                "the shipped kernel does not serve the family {family}"
            );
        }
    }

    #[test]
    fn the_table_names_every_family_the_tree_declares() {
        let entries = entries();
        let families = &entries[0].1;
        for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
            assert!(
                families.iter().any(|declared| declared == family),
                "the table does not name the family {family}"
            );
        }
        assert!(
            kernel_families(TENSOR_KERNEL_STEM)
                .iter()
                .any(|f| f == "metal4"),
            "the table does not name the family metal4"
        );
    }

    #[test]
    fn mla_dsa_and_ihc_sidecars_gate_universal_vs_tensor_families() {
        for stem in [
            super::MLA_KERNEL_STEM,
            super::DSA_INDEXER_KERNEL_STEM,
            super::IHC_ENGRAM_KERNEL_STEM,
            super::GATED_HC_KERNEL_STEM,
            super::DRAFT_SELECT_TREE_KERNEL_STEM,
        ] {
            for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
                assert!(
                    kernel_serves_family(stem, family),
                    "universal stem {stem} does not serve {family}"
                );
            }
        }
        assert!(kernel_serves_family(
            super::MLA_TENSOR_KERNEL_STEM,
            "metal4"
        ));
        assert!(kernel_serves_family(
            super::MLA_TENSOR_KERNEL_STEM,
            "apple10"
        ));
        assert!(kernel_serves_family(
            super::MLA_TENSOR_KERNEL_STEM,
            "apple11"
        ));
        for excluded in ["apple7", "apple8", "apple9", "mac2"] {
            assert!(
                !kernel_serves_family(super::MLA_TENSOR_KERNEL_STEM, excluded),
                "nn_mla_tensor must not serve {excluded}"
            );
        }
    }

    #[test]
    fn embedded_metallibs_target_macos14_metal31_and_macos26_metal40() {
        let main = super::parse_metallib_header(super::KERNEL_METALLIB)
            .expect("KERNEL_METALLIB carries a valid MTLB header");
        assert!(main.macos_target && main.arch_64bit);
        assert_eq!(main.platform, super::METALLIB_PLATFORM_MACOS);
        assert_eq!(
            (main.platform_major, main.platform_minor),
            (14, 0),
            "genie.metallib must target macOS 14.0 (Metal 3.1 / AIR 2.6)"
        );
        assert_eq!(main.file_bugfix, 7);

        let mlp = super::parse_metallib_header(super::FUSED_MLP_METALLIB)
            .expect("FUSED_MLP_METALLIB carries a valid MTLB header");
        assert!(mlp.macos_target && mlp.arch_64bit);
        assert_eq!(mlp.platform, super::METALLIB_PLATFORM_MACOS);
        assert_eq!(
            (mlp.platform_major, mlp.platform_minor),
            (14, 0),
            "genie-mlp-fused.metallib must target macOS 14.0 (Metal 3.1 / AIR 2.6)"
        );
        assert_eq!(mlp.file_bugfix, 7);

        let tensor = super::parse_metallib_header(super::TENSOR_METALLIB)
            .expect("TENSOR_METALLIB carries a valid MTLB header");
        assert!(tensor.macos_target && tensor.arch_64bit);
        assert_eq!(tensor.platform, super::METALLIB_PLATFORM_MACOS);
        assert_eq!(
            (tensor.platform_major, tensor.platform_minor),
            (26, 0),
            "genie-tensor.metallib must target macOS 26.0 (Metal 4.0 / AIR 2.8)"
        );
        assert_eq!(tensor.file_bugfix, 9);

        // Negative controls for the parser.
        assert!(super::parse_metallib_header(&[]).is_none());
        assert!(super::parse_metallib_header(b"MTLBshort").is_none());
        assert!(super::parse_metallib_header(b"NOPE0123456789ab").is_none());
    }

    #[test]
    fn embedded_metallib_manifest_covers_every_built_metallib_file() {
        let mut labels = std::collections::BTreeSet::new();
        let mut manifest_files = std::collections::BTreeSet::new();
        for lib in super::EMBEDDED_METALLIBS {
            assert!(
                labels.insert(lib.label),
                "duplicate embedded metallib label '{}'",
                lib.label
            );
            assert!(
                manifest_files.insert(lib.file_name.to_owned()),
                "duplicate embedded metallib file '{}'",
                lib.file_name
            );
            assert!(
                super::parse_metallib_header(lib.bytes).is_some(),
                "embedded metallib '{}' must carry a valid MTLB header",
                lib.file_name
            );
        }

        let build_dir = std::path::Path::new(env!("OUT_DIR")).join("kernels-build");
        let built_files: std::collections::BTreeSet<String> = std::fs::read_dir(&build_dir)
            .expect("kernels-build directory must exist in OUT_DIR")
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                if path.extension().and_then(|e| e.to_str()) == Some("metallib") {
                    Some(path.file_name()?.to_string_lossy().into_owned())
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(
            manifest_files, built_files,
            "EMBEDDED_METALLIBS must list every .metallib produced in OUT_DIR/kernels-build"
        );
    }

    /// Returns `true` when `name` contains a forbidden `_m1`..=`_m15` token
    /// (`_m` followed by digits `1..=15` and then `_` or end-of-string).
    ///
    /// Row/token counts must use `_r<rows>` so they cannot be confused with
    /// Apple Silicon chip generations (`M1`..`M5`); `_m<tile>` is reserved
    /// strictly for matrix tile dimensions `>= 16`.
    fn has_forbidden_small_m_token(name: &str) -> bool {
        name.split('_').skip(1).any(|seg| {
            seg.strip_prefix('m').is_some_and(|digits| {
                !digits.is_empty()
                    && digits.bytes().all(|b| b.is_ascii_digit())
                    && digits.parse::<u32>().is_ok_and(|n| (1..=15).contains(&n))
            })
        })
    }

    #[test]
    fn shipped_kernel_names_forbid_small_m_row_count_tokens() {
        // Negative controls: the checker itself must reject `_m1..=_m15`.
        for bad in ["foo_m1_f32", "q4_decode_m2", "moe_gemv_m8", "bar_m15"] {
            assert!(
                has_forbidden_small_m_token(bad),
                "guardrail failed to reject forbidden small-m token in {bad:?}"
            );
        }
        // Positive controls: `_r<rows>` and matrix tiles `_m<tile>=16..` are valid.
        for good in [
            "foo_r1_f32",
            "q4_decode_r2",
            "foo_m16",
            "foo_m32",
            "foo_m64",
            "foo_m128",
        ] {
            assert!(
                !has_forbidden_small_m_token(good),
                "guardrail falsely rejected valid kernel name {good:?}"
            );
        }

        let tables: &[(&str, &[&str])] = &[
            ("TENSOR_KERNEL_FUNCTIONS", super::TENSOR_KERNEL_FUNCTIONS),
            (
                "SHIPPED_LINEAR_KERNEL_FUNCTIONS",
                super::SHIPPED_LINEAR_KERNEL_FUNCTIONS,
            ),
            (
                "HALF_MMA_KERNEL_FUNCTIONS",
                super::HALF_MMA_KERNEL_FUNCTIONS,
            ),
            ("BF16_KERNEL_FUNCTIONS", super::BF16_KERNEL_FUNCTIONS),
            (
                "DFLASH_LINEAR_KERNEL_FUNCTIONS",
                super::DFLASH_LINEAR_KERNEL_FUNCTIONS,
            ),
            (
                "DFLASH_COMMIT_KERNEL_FUNCTIONS",
                super::DFLASH_COMMIT_KERNEL_FUNCTIONS,
            ),
            (
                "CORE_EMBED_KERNEL_FUNCTIONS",
                super::CORE_EMBED_KERNEL_FUNCTIONS,
            ),
            ("ROW_KERNEL_FUNCTIONS", super::ROW_KERNEL_FUNCTIONS),
            ("Q5_KERNEL_FUNCTIONS", super::Q5_KERNEL_FUNCTIONS),
            ("Q6_Q8_KERNEL_FUNCTIONS", super::Q6_Q8_KERNEL_FUNCTIONS),
            ("LOOP_OPS_KERNELS", super::LOOP_OPS_KERNELS),
            (
                "ATTN_RELPOS_PREFILL_KERNELS",
                super::ATTN_RELPOS_PREFILL_KERNELS,
            ),
            (
                "MOE_GROUPED_KERNEL_FUNCTIONS",
                super::MOE_GROUPED_KERNEL_FUNCTIONS,
            ),
            (
                "MOE_SPLIT_GROUPED_KERNELS",
                super::MOE_SPLIT_GROUPED_KERNELS,
            ),
            ("FWHT32_KERNEL_FUNCTIONS", super::FWHT32_KERNEL_FUNCTIONS),
            (
                "GDN_TREE_KERNEL_FUNCTIONS",
                super::GDN_TREE_KERNEL_FUNCTIONS,
            ),
            (
                "TREE_ATTN_KERNEL_FUNCTIONS",
                super::TREE_ATTN_KERNEL_FUNCTIONS,
            ),
            (
                "DRAFT_SELECT_TREE_KERNEL_FUNCTIONS",
                super::DRAFT_SELECT_TREE_KERNEL_FUNCTIONS,
            ),
            (
                "RELPOS_ATTENTION_SPLIT_TREE_PACK_FUNCTIONS",
                super::RELPOS_ATTENTION_SPLIT_TREE_PACK_FUNCTIONS,
            ),
            ("GATED_HC_KERNELS", crate::nn::gated_hc::GATED_HC_KERNELS),
            (
                "BLOCK_SPARSE_TENSOR_KERNELS",
                crate::nn::gated_hc::BLOCK_SPARSE_TENSOR_KERNELS,
            ),
        ];

        for &(table_name, kernels) in tables {
            for &kernel in kernels {
                assert!(
                    !has_forbidden_small_m_token(kernel),
                    "shipped kernel {kernel:?} in {table_name} uses forbidden _m1.._m15 token; rename to _r<rows>"
                );
            }
        }
    }
}
