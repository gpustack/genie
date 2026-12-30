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
    "q4_matmul_sg_tensor_sk4_r8",
    "q4_matmul_sg_tensor_sk8_r8",
    "q4_matmul_sg_tensor_sk4_m16",
    "q4_matmul_sg_tensor_sk8_m16",
    "q4_matmul_sg_tensor_sk4_m32",
    "q4_matmul_sg_tensor_sk4_r32",
    "q4_matmul_sg_tensor_sk8_r32",
    "q4_matmul_sg_tensor_m16_sk8_part",
    "q4_matmul_sg_tensor_r32_sk8_part",
    "q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
    "hc_up_gated_mix_q4_g64_m16",
    "attention_prefill_tensor_paged_bf16_d128_bq16",
    "attention_prefill_tensor_paged_bf16_d256_bq16",
    "q5_matmul_tensor",
    "q5_matmul_tensor_m64",
    "q5_matmul_tensor_w5a8",
    "q5_matmul_tensor_w5a8_bf16",
    "q5_matmul_tensor_w5a8_m64",
    "q5_matmul_tensor_w5a8_bf16_m64",
    "q5_matmul_sg_tensor_sk4_r8",
    "q5_matmul_sg_tensor_sk8_r8",
    "q5_matmul_sg_tensor_sk4_m16",
    "q5_matmul_sg_tensor_sk8_m16",
    "q5_matmul_sg_tensor_sk4_m32",
    "q5_matmul_sg_tensor_sk4_r32",
    "q5_matmul_sg_tensor_sk8_r32",
    "q5_matmul_sg_tensor_m16_sk8_part",
    "q5_matmul_sg_tensor_r32_sk8_part",
    "q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
    "hc_up_gated_mix_q5_g64_m16",
    "q6_matmul_tensor",
    "q6_matmul_tensor_m64",
    "q6_matmul_tensor_m32",
    "q6_matmul_sg_tensor_m32",
    "q6_matmul_sg_tensor_sk4_r8",
    "q6_matmul_sg_tensor_sk8_r8",
    "q6_matmul_sg_tensor_sk4_m16",
    "q6_matmul_sg_tensor_sk8_m16",
    "q6_matmul_sg_tensor_sk4_m32",
    "q6_matmul_sg_tensor_sk4_r32",
    "q6_matmul_sg_tensor_sk8_r32",
    "q6_matmul_sg_tensor_m16_sk8_part",
    "q6_matmul_sg_tensor_r32_sk8_part",
    "q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
    "hc_up_gated_mix_q6_g64_m16",
    "q6_matmul_tensor_split5",
    "q6_matmul_tensor_split5_m64",
    "q6_matmul_tensor_split5_m32",
    "q6_matmul_sg_tensor_split5_m32",
    "q6_matmul_sg_tensor_split5_sk4_r8",
    "q6_matmul_sg_tensor_split5_sk4_m32",
    "q6_matmul_sg_tensor_split5_sk4_r32",
    "q6_matmul_tensor_w6a8",
    "q6_matmul_tensor_w6a8_split5",
    "q8_matmul_tensor",
    "q8_matmul_tensor_m64",
    "q8_matmul_tensor_m32",
    "q8_matmul_sg_tensor_m32",
    "q8_matmul_sg_tensor_sk4_r8",
    "q8_matmul_sg_tensor_sk8_r8",
    "q8_matmul_sg_tensor_sk4_m16",
    "q8_matmul_sg_tensor_sk8_m16",
    "q8_matmul_sg_tensor_sk4_m32",
    "q8_matmul_sg_tensor_sk4_r32",
    "q8_matmul_sg_tensor_sk8_r32",
    "q8_matmul_sg_tensor_m16_sk8_part",
    "q8_matmul_sg_tensor_r32_sk8_part",
    "q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
    "hc_up_gated_mix_q8_g64_m16",
    "hc_up_gated_mix_q8_g64_r32",
    "bf16_f16a_matmul_tensor",
    "bf16_f16a_matmul_tensor_m64",
    "bf16_f16a_matmul_tensor_sk4_m16",
    "bf16_f16a_matmul_tensor_sk4_r8",
    "bf16_f16a_matmul_tensor_sk4_n32_m16",
    "bf16_f16a_matmul_tensor_sk4_n32_r32",
    "bf16_f16a_matmul_tensor_sk8_r8",
    "bf16_f16a_matmul_tensor_sk8_n32_m16",
    "bf16_f16a_matmul_tensor_sk8_n32_r32",
    "bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16",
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
    "f16_to_i8_g64",
    "q5_repack_planar_g64",
    "q6_repack_planar_g64",
    "q8_repack_planar_g64",
    "q6_planar_matmul_tensor_bf16a_m128",
    "q6_planar_matmul_tensor_bf16a_bf16_m128",
    "q6_planar_matmul_tensor_bf16a_m64",
    "q6_planar_matmul_tensor_bf16a_bf16_m64",
    "q6_planar_matmul_tensor_f16a_m128",
    "q6_planar_matmul_tensor_f16a_bf16_m128",
    "q6_planar_matmul_tensor_f16a_m64",
    "q6_planar_matmul_tensor_f16a_bf16_m64",
    "q8_planar_matmul_tensor_bf16a_m128",
    "q8_planar_matmul_tensor_bf16a_bf16_m128",
    "q8_planar_matmul_tensor_bf16a_m64",
    "q8_planar_matmul_tensor_bf16a_bf16_m64",
    "q8_planar_matmul_tensor_f16a_m128",
    "q8_planar_matmul_tensor_f16a_bf16_m128",
    "q8_planar_matmul_tensor_f16a_m64",
    "q8_planar_matmul_tensor_f16a_bf16_m64",
    "q8_matmul_tensor_w8a8",
    "q8_matmul_tensor_w8a8_bf16",
    "q8_matmul_tensor_w8a8_m64",
    "q8_matmul_tensor_w8a8_bf16_m64",
    "q8_planar_matmul_tensor_w8a8",
    "q8_planar_matmul_tensor_w8a8_bf16",
    "q8_planar_matmul_tensor_w8a8_m64",
    "q8_planar_matmul_tensor_w8a8_bf16_m64",
    "q6_planar_matmul_tensor_w6a8",
    "q6_planar_matmul_tensor_w6a8_bf16",
    "q6_planar_matmul_tensor_w6a8_m64",
    "q6_planar_matmul_tensor_w6a8_bf16_m64",
    "q5_planar_matmul_tensor_w5a8",
    "q5_planar_matmul_tensor_w5a8_bf16",
    "q5_planar_matmul_tensor_w5a8_m64",
    "q5_planar_matmul_tensor_w5a8_bf16_m64",
    "planar_sibling_matmul_tensor_bf16a_m128",
    "planar_sibling_matmul_tensor_bf16a_bf16_m128",
    "planar_sibling_matmul_tensor_bf16a_m64",
    "planar_sibling_matmul_tensor_bf16a_bf16_m64",
    "planar_sibling_matmul_tensor_f16a_m128",
    "planar_sibling_matmul_tensor_f16a_bf16_m128",
    "planar_sibling_matmul_tensor_f16a_m64",
    "planar_sibling_matmul_tensor_f16a_bf16_m64",
    "planar_gate_up_swiglu_tensor_bf16a_m64",
    "planar_gate_up_swiglu_tensor_bf16a_bf16_m64",
    "planar_gate_up_swiglu_tensor_f16a_m64",
    "planar_gate_up_swiglu_tensor_f16a_bf16_m64",
    "q6_planar_matmul_tensor_f16a_sk4_r8",
    "q6_planar_matmul_tensor_f16a_sk8_r8",
    "q6_planar_matmul_tensor_f16a_sk4_m16",
    "q6_planar_matmul_tensor_f16a_sk8_m16",
    "q6_planar_matmul_tensor_f16a_sk4_r32",
    "q6_planar_matmul_tensor_f16a_sk8_r32",
    "q6_planar_matmul_tensor_f16a_bf16_sk8_m16",
    "q6_planar_matmul_tensor_bf16a_sk8_m16",
    "q6_planar_matmul_tensor_bf16a_bf16_sk8_m16",
    "q8_planar_matmul_tensor_f16a_sk4_r8",
    "q8_planar_matmul_tensor_f16a_sk8_r8",
    "q8_planar_matmul_tensor_f16a_sk4_m16",
    "q8_planar_matmul_tensor_f16a_sk8_m16",
    "q8_planar_matmul_tensor_f16a_sk4_r32",
    "q8_planar_matmul_tensor_f16a_sk8_r32",
    "q8_planar_matmul_tensor_f16a_bf16_sk8_m16",
    "q8_planar_matmul_tensor_bf16a_sk8_m16",
    "q8_planar_matmul_tensor_bf16a_bf16_sk8_m16",
    "hc_up_gated_mix_planar_q8_r8",
    "q8_planar_hc_down_silu_inject_tensor_r8_sk8",
    "planar_sibling_matmul_tensor_f16a_sk4_r8",
    "planar_sibling_matmul_tensor_f16a_sk8_r8",
    "planar_sibling_matmul_tensor_f16a_sk4_m16",
    "planar_sibling_matmul_tensor_f16a_sk8_m16",
    "planar_sibling_matmul_tensor_f16a_sk4_r32",
    "planar_sibling_matmul_tensor_f16a_sk8_r32",
    "planar_sibling_matmul_tensor_f16a_bf16_sk8_m16",
    "planar_sibling_matmul_tensor_bf16a_sk8_m16",
    "planar_sibling_matmul_tensor_bf16a_bf16_sk8_m16",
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
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8",
    "moe_gemm_split_q4_chained_tensor_sk4_r8",
    "moe_gemm_w2_u8_q4_tensor_sk4_m16",
    "moe_gemm_w2_u8_q4_tensor_bf16_sk4_m16",
    "moe_gemm_w2_q4_tensor_bf16_sk4_r8",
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
    "ggml_q8_0_f16_matmul_tensor_m16",
    "ggml_q8_0_f16_matmul_tensor_m32",
    "ggml_q8_0_f16_matmul_tensor_m64",
    "ggml_q5_k_f16_matmul_tensor_m16",
    "ggml_q5_k_f16_matmul_tensor_m32",
    "ggml_q5_k_f16_matmul_tensor_m64",
    "ggml_q6_k_f16_matmul_tensor_m16",
    "ggml_q6_k_f16_matmul_tensor_m32",
    "ggml_q6_k_f16_matmul_tensor_m64",
    "ggml_q4_k_f16_matmul_tensor_m16",
    "ggml_q4_k_f16_matmul_tensor_m32",
    "ggml_q4_k_f16_matmul_tensor_m64",
    "ggml_iq4_xs_f16_matmul_tensor_m16",
    "ggml_iq4_xs_f16_matmul_tensor_m32",
    "ggml_iq4_xs_f16_matmul_tensor_m64",
    "ggml_iq4_nl_f16_matmul_tensor_m16",
    "ggml_iq4_nl_f16_matmul_tensor_m32",
    "ggml_iq4_nl_f16_matmul_tensor_m64",
    "ggml_iq3_s_f16_matmul_tensor_m16",
    "ggml_iq3_s_f16_matmul_tensor_m32",
    "ggml_iq3_s_f16_matmul_tensor_m64",
    "ggml_q2_0_f16_matmul_tensor_m16",
    "ggml_q2_0_f16_matmul_tensor_m32",
    "ggml_q2_0_f16_matmul_tensor_m64",
    "ggml_iq3_xxs_f16_matmul_tensor_m16",
    "ggml_iq3_xxs_f16_matmul_tensor_m32",
    "ggml_iq3_xxs_f16_matmul_tensor_m64",
    "ggml_iq2_s_f16_matmul_tensor_m16",
    "ggml_iq2_s_f16_matmul_tensor_m32",
    "ggml_iq2_s_f16_matmul_tensor_m64",
    "ggml_iq2_xs_f16_matmul_tensor_m16",
    "ggml_iq2_xs_f16_matmul_tensor_m32",
    "ggml_iq2_xs_f16_matmul_tensor_m64",
    "ggml_iq2_xxs_f16_matmul_tensor_m16",
    "ggml_iq2_xxs_f16_matmul_tensor_m32",
    "ggml_iq2_xxs_f16_matmul_tensor_m64",
    "ggml_iq1_m_f16_matmul_tensor_m16",
    "ggml_iq1_m_f16_matmul_tensor_m32",
    "ggml_iq1_m_f16_matmul_tensor_m64",
    "ggml_iq1_s_f16_matmul_tensor_m16",
    "ggml_iq1_s_f16_matmul_tensor_m32",
    "ggml_iq1_s_f16_matmul_tensor_m64",
    "ggml_q2_k_f16_matmul_tensor_m16",
    "ggml_q2_k_f16_matmul_tensor_m32",
    "ggml_q2_k_f16_matmul_tensor_m64",
    "ggml_q3_k_f16_matmul_tensor_m16",
    "ggml_q3_k_f16_matmul_tensor_m32",
    "ggml_q3_k_f16_matmul_tensor_m64",
    "ggml_moe_grouped_gate_up_iq1s_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq1m_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq2xxs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq2xs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq2s_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq3xxs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq3s_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq4xs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq4nl_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_q2_0_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_q1_0_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_mxfp4_f16_tensor_m64",
    "ggml_moe_grouped_up_iq1s_f16_tensor_m64",
    "ggml_moe_grouped_up_iq1m_f16_tensor_m64",
    "ggml_moe_grouped_up_iq2xxs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq2xs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq2s_f16_tensor_m64",
    "ggml_moe_grouped_up_iq3xxs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq3s_f16_tensor_m64",
    "ggml_moe_grouped_up_iq4xs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq4nl_f16_tensor_m64",
    "ggml_moe_grouped_up_q2_0_f16_tensor_m64",
    "ggml_moe_grouped_up_q1_0_f16_tensor_m64",
    "ggml_moe_grouped_up_mxfp4_f16_tensor_m64",
    "ggml_moe_grouped_down_iq1s_f16_tensor_m64",
    "ggml_moe_grouped_down_iq1m_f16_tensor_m64",
    "ggml_moe_grouped_down_iq2xxs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq2xs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq2s_f16_tensor_m64",
    "ggml_moe_grouped_down_iq3xxs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq3s_f16_tensor_m64",
    "ggml_moe_grouped_down_iq4xs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq4nl_f16_tensor_m64",
    "ggml_moe_grouped_down_q2_0_f16_tensor_m64",
    "ggml_moe_grouped_down_q1_0_f16_tensor_m64",
    "ggml_moe_grouped_down_mxfp4_f16_tensor_m64",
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
    "q8_matmul_mma_half_wide",
    "q8_matmul_mma_half_wide_bf16",
    "q8_dequant_f16_tiled",
];

/// The MSL functions committed unconditionally in `nn_bf16.metal`.
pub const BF16_KERNEL_FUNCTIONS: &[&str] = &[
    "bf16_tile_matmul_partial",
    "bf16_tile_matmul_reduce",
    "bf16_matmul_row",
    "bf16_matmul_row_pair",
    "bf16_matmul_row_triple",
    "bf16_matmul_row_quad",
    "bf16_matmul_mma",
    "bf16_matmul_splitk_partial",
    "bf16_matmul_splitk_reduce",
];

/// The linear projection MSL functions committed unconditionally in `dflash.metal`.
pub const DFLASH_LINEAR_KERNEL_FUNCTIONS: &[&str] =
    &["f8e4m3_block_matmul", "bf16_matmul", "bf16_matmul_mma_m16"];

/// Additional DFlash2 drafter ring-commit MSL functions committed in `dflash.metal`.
pub const DFLASH_COMMIT_KERNEL_FUNCTIONS: &[&str] = &[
    "dflash_draft_context_kv_ring_bf16_pair",
    "dflash_draft_ahead_prepare",
    "dflash_capture_gather_indirect",
    "dflash_draft_context_kv_ring_ahead",
];

/// The embedding gather MSL functions committed in `nn_core.metal`.
pub const CORE_EMBED_KERNEL_FUNCTIONS: &[&str] = &[
    "embed",
    "embed_gather_copy_hidden_q8_r1_f32",
    "embed_gather_copy_hidden_q6_r1_f32",
    "embed_gather_copy_hidden_q5_r1_f32",
    "embed_gather_copy_hidden_q4_r1_f32",
    "embed_gather_copy_hidden_bf16_r1_f32",
    "embed_gather_copy_hidden_f32_r1_f32",
];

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
    "q6_matmul_skinny_f16_r1_n1_s4",
    "q6_matmul_skinny_f16_r1_n2_s4",
    "q6_matmul_skinny_f16_r1_n2_s8",
    "q6_matmul_skinny_f16_r1_n2_ks4",
    "q68_skinny_reduce_f32",
    "quantize_q8_g64_to_q2_g64",
    "q2_matmul_tile_winners_g64_r1",
    "q2_matmul_tile_winners_g64_r2",
    "q2_matmul_tile_winners_g64_r8",
    "q8_matmul_indexed_argmax_g64_r1",
    "q8_indexed_argmax_final_f32",
    "q8_matmul_indexed_argmax_g64_r8",
    "q8_indexed_argmax_final_r8",
    "q8_matmul_indexed_scores_g64_r8",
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
    "bf16_matmul_f32_mma_r8",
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
    "moe_route_remap_plan_e512_f32",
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
    "moe_block_coreset_mask_f32",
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
    "moe_gemv_split_gate_up_situ_q5_p4_r1",
    "moe_gemv_split_gate_up_situ_q5_p4_r8",
    "moe_gemv_w2_q5_qw_p4_bf16_r1",
    "moe_gemv_w2_q5_qw_p4_bf16_r8",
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

// ---- BEGIN T4 ADDITIVE BLOCK: GGML IQ1/IQ2 MoE Kernels ----

/// The file stem whose sidecar declares the GGML IQ1/IQ2 MoE kernels.
pub const GGML_MOE_KERNEL_STEM: &str = "nn_ggml_moe";

/// The MSL functions committed unconditionally in `nn_ggml_moe.metal`.
pub const GGML_MOE_KERNELS: &[&str] = &[
    "pre_clamped_swiglu_f32",
    "ggml_moe_scan_m64",
    "ggml_moe_scan_m64_e512",
    "ggml_moe_populate_assign_u32",
    "ggml_moe_gemv_gate_up_iq1s_f32_r16",
    "ggml_moe_gemv_gate_up_iq1m_f32_r16",
    "ggml_moe_gemv_gate_up_iq2xxs_f32_r16",
    "ggml_moe_gemv_gate_up_iq2xs_f32_r16",
    "ggml_moe_gemv_gate_up_iq2s_f32_r16",
    "ggml_moe_gemv_gate_up_iq3xxs_f32_r16",
    "ggml_moe_gemv_gate_up_iq3s_f32_r16",
    "ggml_moe_gemv_gate_up_iq4xs_f32_r16",
    "ggml_moe_gemv_gate_up_iq4nl_f32_r16",
    "ggml_moe_gemv_gate_up_q2_0_f32_r16",
    "ggml_moe_gemv_gate_up_q1_0_f32_r16",
    "ggml_moe_gemv_gate_up_mxfp4_f32_r16",
    "ggml_moe_gemv_up_iq1s_f32_r16",
    "ggml_moe_gemv_up_iq1m_f32_r16",
    "ggml_moe_gemv_up_iq2xxs_f32_r16",
    "ggml_moe_gemv_up_iq2xs_f32_r16",
    "ggml_moe_gemv_up_iq2s_f32_r16",
    "ggml_moe_gemv_up_iq3xxs_f32_r16",
    "ggml_moe_gemv_up_iq3s_f32_r16",
    "ggml_moe_gemv_up_iq4xs_f32_r16",
    "ggml_moe_gemv_up_iq4nl_f32_r16",
    "ggml_moe_gemv_up_q2_0_f32_r16",
    "ggml_moe_gemv_up_q1_0_f32_r16",
    "ggml_moe_gemv_up_mxfp4_f32_r16",
    "ggml_moe_gemv_down_iq1s_f32_r16",
    "ggml_moe_gemv_down_iq1m_f32_r16",
    "ggml_moe_gemv_down_iq2xxs_f32_r16",
    "ggml_moe_gemv_down_iq2xs_f32_r16",
    "ggml_moe_gemv_down_iq2s_f32_r16",
    "ggml_moe_gemv_down_iq3xxs_f32_r16",
    "ggml_moe_gemv_down_iq3s_f32_r16",
    "ggml_moe_gemv_down_iq4xs_f32_r16",
    "ggml_moe_gemv_down_iq4nl_f32_r16",
    "ggml_moe_gemv_down_q2_0_f32_r16",
    "ggml_moe_gemv_down_q1_0_f32_r16",
    "ggml_moe_gemv_down_mxfp4_f32_r16",
    "ggml_moe_grouped_gate_up_iq1s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq1m_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq2xxs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq2xs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq2s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq3xxs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq3s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq4xs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_iq4nl_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_q2_0_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_q1_0_f16_bk32_constlut_m64",
    "ggml_moe_grouped_gate_up_mxfp4_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq1s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq1m_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq2xxs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq2xs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq2s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq3xxs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq3s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq4xs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_iq4nl_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_q2_0_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_q1_0_f16_bk32_constlut_m64",
    "ggml_moe_grouped_up_mxfp4_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq1s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq1m_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq2xxs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq2xs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq2s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq3xxs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq3s_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq4xs_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_iq4nl_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_q2_0_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_q1_0_f16_bk32_constlut_m64",
    "ggml_moe_grouped_down_mxfp4_f16_bk32_constlut_m64",
];

/// The file stem whose sidecar declares Apple10+ Metal 4 grouped
/// GGML MoE `matmul2d` kernels (`nn_ggml_moe_tensor.metal`).
pub const GGML_MOE_TENSOR_KERNEL_STEM: &str = "nn_ggml_moe_tensor";

/// The Apple10+ Metal 4 MSL functions compiled into `genie-tensor.metallib`
/// from `nn_ggml_moe_tensor.metal`.
pub const GGML_MOE_TENSOR_KERNELS: &[&str] = &[
    "ggml_moe_grouped_gate_up_iq1s_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq1m_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq2xxs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq2xs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq2s_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq3xxs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq3s_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq4xs_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_iq4nl_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_q2_0_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_q1_0_f16_tensor_m64",
    "ggml_moe_grouped_gate_up_mxfp4_f16_tensor_m64",
    "ggml_moe_grouped_up_iq1s_f16_tensor_m64",
    "ggml_moe_grouped_up_iq1m_f16_tensor_m64",
    "ggml_moe_grouped_up_iq2xxs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq2xs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq2s_f16_tensor_m64",
    "ggml_moe_grouped_up_iq3xxs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq3s_f16_tensor_m64",
    "ggml_moe_grouped_up_iq4xs_f16_tensor_m64",
    "ggml_moe_grouped_up_iq4nl_f16_tensor_m64",
    "ggml_moe_grouped_up_q2_0_f16_tensor_m64",
    "ggml_moe_grouped_up_q1_0_f16_tensor_m64",
    "ggml_moe_grouped_up_mxfp4_f16_tensor_m64",
    "ggml_moe_grouped_down_iq1s_f16_tensor_m64",
    "ggml_moe_grouped_down_iq1m_f16_tensor_m64",
    "ggml_moe_grouped_down_iq2xxs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq2xs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq2s_f16_tensor_m64",
    "ggml_moe_grouped_down_iq3xxs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq3s_f16_tensor_m64",
    "ggml_moe_grouped_down_iq4xs_f16_tensor_m64",
    "ggml_moe_grouped_down_iq4nl_f16_tensor_m64",
    "ggml_moe_grouped_down_q2_0_f16_tensor_m64",
    "ggml_moe_grouped_down_q1_0_f16_tensor_m64",
    "ggml_moe_grouped_down_mxfp4_f16_tensor_m64",
];

// ---- END T4 ADDITIVE BLOCK ----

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

/// Bidirectional block-diffusion GDN (`BD-GDN`) preview kernels in `nn_gdn.metal`.
pub const BD_GDN_KERNEL_FUNCTIONS: &[&str] = &[
    "bd_gdn_conv1d_silu_f32",
    "bd_gdn_conv1d_silu_batched8_f32",
    "bd_gdn_local_memory_f32",
    "bd_gdn_local_memory_batched8_f32",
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

/// Re-exported `nn_paged_gqa_sparse_tensor` stem and kernel constants.
pub use crate::nn::dsa::{
    ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD128_F32_KERNEL,
    ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD256_F32_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_BF16_KERNEL, ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_INT8_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_BF16_KERNEL, ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_INT8_KERNEL,
    PAGED_GQA_SPARSE_TENSOR_KERNELS, PAGED_GQA_SPARSE_TENSOR_KERNEL_STEM,
};

/// Re-exported `nn_hq_kv` and `nn_hq_kv_tensor` stems and kernel manifests.
pub use crate::hq_kv::{HQ_KV_KERNELS, HQ_KV_KERNEL_STEM};
pub use crate::nn::hq_kv_tensor::{HQ_KV_TENSOR_KERNELS, HQ_KV_TENSOR_KERNEL_STEM};

/// Re-exported `nn_moe_q3` and `nn_moe_q3_tensor` stems and kernel manifests.
pub use crate::nn::q3_moe::{
    MOE_Q3_SINGLE_KERNELS, MOE_Q3_SINGLE_KERNEL_STEM, MOE_Q3_SINGLE_TENSOR_KERNELS,
    MOE_Q3_SINGLE_TENSOR_KERNEL_STEM,
};

/// The file stem whose sidecar declares the portable single-threadgroup GPU
/// speculative draft tree selector (`nn_draft_select_tree.metal`).
pub const DRAFT_SELECT_TREE_KERNEL_STEM: &str = "nn_draft_select_tree";

/// The MSL functions committed unconditionally in `nn_draft_select_tree.metal`.
pub const DRAFT_SELECT_TREE_KERNEL_FUNCTIONS: &[&str] =
    &["draft_select_tree_gpu", "draft_select_tree_pool_rows"];

/// The file stem whose sidecar declares the Apple10+ Metal 4 Split-KV paged
/// INT8 relative-position attention and GPU tree topology packing kernels
/// (`nn_relpos_attention_split.metal`).
pub const RELPOS_ATTENTION_SPLIT_KERNEL_STEM: &str = "nn_relpos_attention_split";

/// The GPU tree topology packing function committed in `nn_relpos_attention_split.metal`.
pub const RELPOS_ATTENTION_SPLIT_TREE_PACK_FUNCTIONS: &[&str] = &["pack_relpos_gpu_tree_inputs"];

/// The file stem whose sidecar declares the portable bidirectional multi-head
/// cross-attention kernels (`nn_cross_attn.metal`).
pub const CROSS_ATTN_KERNEL_STEM: &str = "nn_cross_attn";

/// The MSL functions committed unconditionally in `nn_cross_attn.metal`.
pub const CROSS_ATTN_KERNEL_FUNCTIONS: &[&str] = &["cross_attn_f32", "cross_attn_bf16"];

/// The file stem whose sidecar declares Conv2d subsampling kernels (`nn_conv2d.metal`).
pub const CONV2D_KERNEL_STEM: &str = "nn_conv2d";

/// The file stem whose sidecar declares Conformer, QK-Norm/RoPE, dilated Conv1d,
/// and masked GroupNorm kernels (`nn_conformer.metal`).
pub const CONFORMER_KERNEL_STEM: &str = "nn_conformer";

/// The file stem whose sidecar declares portable bidirectional attention kernels
/// (`nn_bidir_attn.metal`).
pub const BIDIR_ATTN_KERNEL_STEM: &str = "nn_bidir_attn";

/// The file stem whose sidecar declares Metal 4 TensorOps bidirectional attention
/// kernels (`nn_bidir_attn_tensor.metal`).
pub const BIDIR_ATTN_TENSOR_KERNEL_STEM: &str = "nn_bidir_attn_tensor";

/// Re-exported `nn_norm_qk` stem and kernel constants.
pub use crate::nn::norm_qk::{
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL, K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL, LOGIT_SCALE_SOFTCAP_F32_KERNEL,
    LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL, MUL_SIGMOID_STRIDED_F32_KERNEL,
    MUL_SIGMOID_STRIDED_TO_F16_KERNEL, NORM_QK_KERNELS, NORM_QK_KERNEL_STEM,
    QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL, RMSNORM_POST_ADD_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_F32_KERNEL, RMSNORM_POST_ADD_PRENORM_TO_F16_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_TO_F16_G64_KERNEL, RMSNORM_POST_ADD_PRENORM_TO_I8_G64_KERNEL,
    RMSNORM_UNIT_F32_KERNEL,
};

/// Re-exported `nn_swa_attn` and `nn_swa_attn_tensor` stems and kernel constants.
pub use crate::nn::swa_attn::{
    KV_COMPACT_TREE_RING_BF16_KERNEL, KV_COMPACT_TREE_RING_F32_KERNEL,
    KV_RMSNORM_UNIT_SCALE_ROPE_RING_BF16_KERNEL, KV_RMSNORM_UNIT_SCALE_ROPE_RING_F32_KERNEL,
    SWA_ATTN_KERNELS, SWA_ATTN_KERNEL_STEM, SWA_ATTN_TENSOR_KERNELS, SWA_ATTN_TENSOR_KERNEL_STEM,
    SWA_RING_ATTN_BF16_KERNEL, SWA_RING_ATTN_F32_KERNEL,
    SWA_RING_ATTN_PREFILL_MMA_HD128_BF16_KERNEL, SWA_RING_ATTN_PREFILL_MMA_HD128_F32_KERNEL,
    SWA_RING_ATTN_SPLIT_COMBINE_F32_KERNEL, SWA_RING_ATTN_SPLIT_COMBINE_TO_F16_KERNEL,
    SWA_RING_ATTN_SPLIT_TENSOR_BQ16_HD128_BF16_KERNEL,
    SWA_RING_ATTN_SPLIT_TENSOR_HD128_BF16_KERNEL, SWA_RING_ATTN_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_ATTN_TREE_BF16_KERNEL, SWA_RING_ATTN_TREE_F32_KERNEL,
    SWA_RING_ATTN_TREE_SPLIT_TENSOR_HD128_BF16_KERNEL, SWA_RING_ATTN_TREE_TENSOR_HD128_BF16_KERNEL,
};

// --- Additive hybrid SWA+compressed-KV, two-level GPU DSA, and Sinkhorn-20 mHC / direct Engram kernels ---
pub use crate::nn::dsa::{
    DSA_TWOLEVEL_BLOCK_TOPK_KERNEL, DSA_TWOLEVEL_FINE_TOPK_KERNEL,
    DSA_TWOLEVEL_SCORE_CANDIDATES_F16K_KERNEL, DSA_TWOLEVEL_SCORE_CANDIDATES_F32K_KERNEL,
    DSA_TWOLEVEL_SCORE_F16K_KERNEL, DSA_TWOLEVEL_SCORE_F32K_KERNEL,
    DSA_TWOLEVEL_SELECT_CANDIDATES_KERNEL, TWOLEVEL_DSA_KERNELS,
};
pub use crate::nn::ihc_engram::{
    ENGRAM_DIRECT_GATE_APPLY_KERNEL, IQ4_NL_UNPACK_ROWS_F16_KERNEL, IQ4_NL_UNPACK_ROWS_F32_KERNEL,
    MHC_DIRECT_ENGRAM_KERNELS, MHC_POST_COMBINE_KERNEL, MHC_PRE_COLLAPSE_KERNEL,
    MHC_SINKHORN_MIXES_KERNEL, MHC_STREAM_MEAN_KERNEL,
};
pub use crate::nn::mla::{
    GROUPED_LINEAR_BF16_KERNEL, GROUPED_LINEAR_F16_KERNEL, GROUPED_LINEAR_F32_KERNEL,
    HYBRID_KV_ATTN_F16_KERNEL, HYBRID_KV_ATTN_F32_KERNEL, HYBRID_KV_MLA_KERNELS,
    KV_COMPRESS_GATED_POOL2_F16_KERNEL, KV_COMPRESS_GATED_POOL2_F32_KERNEL,
    KV_COMPRESS_SAVE_CARRY_F32_KERNEL, ROPE_TRAILING_YARN_F16_KERNEL,
    ROPE_TRAILING_YARN_F32_KERNEL, TRANSPOSE_GTD_TO_TGD_F32_KERNEL,
    TRANSPOSE_TGD_TO_GTD_F32_KERNEL,
};

/// The file stem whose sidecar declares the GPU sampling and verification kernels (`sampling.metal`).
pub const SAMPLING_KERNEL_STEM: &str = "sampling";

/// Response-only penalty and single-pass entropy/exact verification kernels in `sampling.metal`.
pub const RESPONSE_VERIFY_KERNEL_FUNCTIONS: &[&str] = &[
    "sample_response_penalties_f32",
    "sample_verify_entropy_partial_f32",
    "sample_verify_entropy_final_f32",
];

// ---------------------------------------------------------------------------
// GGML dense dequantization & linear kernels (isolated additive block)
// ---------------------------------------------------------------------------

/// The file stem whose sidecar declares GGML dense FP16-tiled dequantization
/// kernels (`nn_ggml_dequant.metal`).
pub const GGML_DEQUANT_KERNEL_STEM: &str = "nn_ggml_dequant";

/// The MSL functions committed unconditionally in `nn_ggml_dequant.metal`.
pub const GGML_DEQUANT_KERNELS: &[&str] = &[
    "ggml_q8_0_dequant_f16_tiled",
    "ggml_q5_k_dequant_f16_tiled",
    "ggml_q6_k_dequant_f16_tiled",
    "ggml_q4_k_dequant_f16_tiled",
    "ggml_iq4_xs_dequant_f16_tiled",
    "ggml_iq4_nl_dequant_f16_tiled",
    "ggml_iq3_s_dequant_f16_tiled",
    "ggml_q2_0_dequant_f16_tiled",
    "ggml_iq3_xxs_dequant_f16_tiled",
    "ggml_iq2_s_dequant_f16_tiled",
    "ggml_iq2_xs_dequant_f16_tiled",
    "ggml_iq2_xxs_dequant_f16_tiled",
    "ggml_iq1_m_dequant_f16_tiled",
    "ggml_iq1_s_dequant_f16_tiled",
    "ggml_q2_k_dequant_f16_tiled",
    "ggml_q3_k_dequant_f16_tiled",
];

/// The file stem whose sidecar declares GGML dense linear and embedding gather
/// kernels (`nn_ggml_linear.metal`).
pub const GGML_LINEAR_KERNEL_STEM: &str = "nn_ggml_linear";

/// The MSL functions committed unconditionally in `nn_ggml_linear.metal`.
pub const GGML_LINEAR_KERNELS: &[&str] = &[
    "ggml_q8_0_f32_gemv_r1",
    "ggml_q5_k_f32_gemv_r1",
    "ggml_q6_k_f32_gemv_r1",
    "ggml_q4_k_f32_gemv_r1",
    "ggml_iq4_xs_f32_gemv_r1",
    "ggml_iq4_nl_f32_gemv_r1",
    "ggml_iq3_s_f32_gemv_r1",
    "ggml_q2_0_f32_gemv_r1",
    "ggml_iq3_xxs_f32_gemv_r1",
    "ggml_iq2_s_f32_gemv_r1",
    "ggml_iq2_xs_f32_gemv_r1",
    "ggml_iq2_xxs_f32_gemv_r1",
    "ggml_iq1_m_f32_gemv_r1",
    "ggml_iq1_s_f32_gemv_r1",
    "ggml_q2_k_f32_gemv_r1",
    "ggml_q3_k_f32_gemv_r1",
    "ggml_q8_0_f32_gemv_r4",
    "ggml_q5_k_f32_gemv_r4",
    "ggml_iq4_nl_f32_gemv_r4",
    "ggml_q2_0_f32_gemv_r4",
    "ggml_q8_0_f16_skinny_r8",
    "ggml_q5_k_f16_skinny_r8",
    "ggml_q6_k_f16_skinny_r8",
    "ggml_q4_k_f16_skinny_r8",
    "ggml_iq4_xs_f16_skinny_r8",
    "ggml_iq4_nl_f16_skinny_r8",
    "ggml_iq3_s_f16_skinny_r8",
    "ggml_q2_0_f16_skinny_r8",
    "ggml_iq3_xxs_f16_skinny_r8",
    "ggml_iq2_s_f16_skinny_r8",
    "ggml_iq2_xs_f16_skinny_r8",
    "ggml_iq2_xxs_f16_skinny_r8",
    "ggml_iq1_m_f16_skinny_r8",
    "ggml_iq1_s_f16_skinny_r8",
    "ggml_q2_k_f16_skinny_r8",
    "ggml_q3_k_f16_skinny_r8",
    "ggml_q8_0_f16_matmul_m64",
    "ggml_q5_k_f16_matmul_m64",
    "ggml_q6_k_f16_matmul_m64",
    "ggml_q4_k_f16_matmul_m64",
    "ggml_iq4_xs_f16_matmul_m64",
    "ggml_iq4_nl_f16_matmul_m64",
    "ggml_iq3_s_f16_matmul_m64",
    "ggml_q2_0_f16_matmul_m64",
    "ggml_iq3_xxs_f16_matmul_m64",
    "ggml_iq2_s_f16_matmul_m64",
    "ggml_iq2_xs_f16_matmul_m64",
    "ggml_iq2_xxs_f16_matmul_m64",
    "ggml_iq1_m_f16_matmul_m64",
    "ggml_iq1_s_f16_matmul_m64",
    "ggml_q2_k_f16_matmul_m64",
    "ggml_q3_k_f16_matmul_m64",
    "ggml_q8_0_embed_gather_f32",
    "ggml_q5_k_embed_gather_f32",
    "ggml_q6_k_embed_gather_f32",
    "ggml_q4_k_embed_gather_f32",
    "ggml_iq4_xs_embed_gather_f32",
    "ggml_iq4_nl_embed_gather_f32",
    "ggml_iq3_s_embed_gather_f32",
    "ggml_q2_0_embed_gather_f32",
    "ggml_iq3_xxs_embed_gather_f32",
    "ggml_iq2_s_embed_gather_f32",
    "ggml_iq2_xs_embed_gather_f32",
    "ggml_iq2_xxs_embed_gather_f32",
    "ggml_iq1_m_embed_gather_f32",
    "ggml_iq1_s_embed_gather_f32",
    "ggml_q2_k_embed_gather_f32",
    "ggml_q3_k_embed_gather_f32",
    "ggml_gate_up_swiglu_q8_0_f32_gemv_r1",
    "ggml_gate_up_swiglu_q5_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_q6_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_q4_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq4_xs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq4_nl_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq3_s_f32_gemv_r1",
    "ggml_gate_up_swiglu_q2_0_f32_gemv_r1",
    "ggml_gate_up_swiglu_q5_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_q6_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_q4_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq4_xs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq3_s_f16_skinny_r8",
    "ggml_gate_up_swiglu_sb256_mixed_f32_gemv_r1",
    "ggml_gate_up_swiglu_sb256_mixed_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq3_xxs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq2_s_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq2_xs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq2_xxs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq1_m_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq1_s_f32_gemv_r1",
    "ggml_gate_up_swiglu_q2_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_q3_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq3_xxs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq2_s_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq2_xs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq2_xxs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq1_m_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq1_s_f16_skinny_r8",
    "ggml_gate_up_swiglu_q2_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_q3_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_sb256_lowbit_mixed_f32_gemv_r1",
    "ggml_gate_up_swiglu_sb256_lowbit_mixed_f16_skinny_r8",
];

/// Fused dense `gate + up + SwiGLU` GGML linear kernels in `nn_ggml_linear.metal`.
pub const GGML_GATE_UP_SWIGLU_KERNELS: &[&str] = &[
    "ggml_gate_up_swiglu_q8_0_f32_gemv_r1",
    "ggml_gate_up_swiglu_q5_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_q6_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_q4_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq4_xs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq4_nl_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq3_s_f32_gemv_r1",
    "ggml_gate_up_swiglu_q2_0_f32_gemv_r1",
    "ggml_gate_up_swiglu_q5_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_q6_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_q4_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq4_xs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq3_s_f16_skinny_r8",
    "ggml_gate_up_swiglu_sb256_mixed_f32_gemv_r1",
    "ggml_gate_up_swiglu_sb256_mixed_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq3_xxs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq2_s_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq2_xs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq2_xxs_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq1_m_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq1_s_f32_gemv_r1",
    "ggml_gate_up_swiglu_q2_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_q3_k_f32_gemv_r1",
    "ggml_gate_up_swiglu_iq3_xxs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq2_s_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq2_xs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq2_xxs_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq1_m_f16_skinny_r8",
    "ggml_gate_up_swiglu_iq1_s_f16_skinny_r8",
    "ggml_gate_up_swiglu_q2_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_q3_k_f16_skinny_r8",
    "ggml_gate_up_swiglu_sb256_lowbit_mixed_f32_gemv_r1",
    "ggml_gate_up_swiglu_sb256_lowbit_mixed_f16_skinny_r8",
];

/// The file stem whose sidecar declares Apple10+ Metal 4 dense GGML
/// `matmul2d` kernels (`nn_ggml_linear_tensor.metal`).
pub const GGML_LINEAR_TENSOR_KERNEL_STEM: &str = "nn_ggml_linear_tensor";

/// The Apple10+ Metal 4 MSL functions compiled into `genie-tensor.metallib`
/// from `nn_ggml_linear_tensor.metal`.
pub const GGML_LINEAR_TENSOR_KERNELS: &[&str] = &[
    "ggml_q8_0_f16_matmul_tensor_m16",
    "ggml_q8_0_f16_matmul_tensor_m32",
    "ggml_q8_0_f16_matmul_tensor_m64",
    "ggml_q5_k_f16_matmul_tensor_m16",
    "ggml_q5_k_f16_matmul_tensor_m32",
    "ggml_q5_k_f16_matmul_tensor_m64",
    "ggml_q6_k_f16_matmul_tensor_m16",
    "ggml_q6_k_f16_matmul_tensor_m32",
    "ggml_q6_k_f16_matmul_tensor_m64",
    "ggml_q4_k_f16_matmul_tensor_m16",
    "ggml_q4_k_f16_matmul_tensor_m32",
    "ggml_q4_k_f16_matmul_tensor_m64",
    "ggml_iq4_xs_f16_matmul_tensor_m16",
    "ggml_iq4_xs_f16_matmul_tensor_m32",
    "ggml_iq4_xs_f16_matmul_tensor_m64",
    "ggml_iq4_nl_f16_matmul_tensor_m16",
    "ggml_iq4_nl_f16_matmul_tensor_m32",
    "ggml_iq4_nl_f16_matmul_tensor_m64",
    "ggml_iq3_s_f16_matmul_tensor_m16",
    "ggml_iq3_s_f16_matmul_tensor_m32",
    "ggml_iq3_s_f16_matmul_tensor_m64",
    "ggml_q2_0_f16_matmul_tensor_m16",
    "ggml_q2_0_f16_matmul_tensor_m32",
    "ggml_q2_0_f16_matmul_tensor_m64",
    "ggml_iq3_xxs_f16_matmul_tensor_m16",
    "ggml_iq3_xxs_f16_matmul_tensor_m32",
    "ggml_iq3_xxs_f16_matmul_tensor_m64",
    "ggml_iq2_s_f16_matmul_tensor_m16",
    "ggml_iq2_s_f16_matmul_tensor_m32",
    "ggml_iq2_s_f16_matmul_tensor_m64",
    "ggml_iq2_xs_f16_matmul_tensor_m16",
    "ggml_iq2_xs_f16_matmul_tensor_m32",
    "ggml_iq2_xs_f16_matmul_tensor_m64",
    "ggml_iq2_xxs_f16_matmul_tensor_m16",
    "ggml_iq2_xxs_f16_matmul_tensor_m32",
    "ggml_iq2_xxs_f16_matmul_tensor_m64",
    "ggml_iq1_m_f16_matmul_tensor_m16",
    "ggml_iq1_m_f16_matmul_tensor_m32",
    "ggml_iq1_m_f16_matmul_tensor_m64",
    "ggml_iq1_s_f16_matmul_tensor_m16",
    "ggml_iq1_s_f16_matmul_tensor_m32",
    "ggml_iq1_s_f16_matmul_tensor_m64",
    "ggml_q2_k_f16_matmul_tensor_m16",
    "ggml_q2_k_f16_matmul_tensor_m32",
    "ggml_q2_k_f16_matmul_tensor_m64",
    "ggml_q3_k_f16_matmul_tensor_m16",
    "ggml_q3_k_f16_matmul_tensor_m32",
    "ggml_q3_k_f16_matmul_tensor_m64",
];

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
            super::CROSS_ATTN_KERNEL_STEM,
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
    fn conformer_conv2d_and_bidir_attn_sidecars_gate_universal_vs_tensor_families() {
        for stem in [
            super::CONV2D_KERNEL_STEM,
            super::CONFORMER_KERNEL_STEM,
            super::BIDIR_ATTN_KERNEL_STEM,
        ] {
            for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
                assert!(
                    kernel_serves_family(stem, family),
                    "universal stem {stem} does not serve {family}"
                );
            }
        }
        for family in ["apple10", "apple11", "metal4"] {
            assert!(
                kernel_serves_family(super::BIDIR_ATTN_TENSOR_KERNEL_STEM, family),
                "nn_bidir_attn_tensor must serve {family}"
            );
        }
        for excluded in ["apple7", "apple8", "apple9", "mac2"] {
            assert!(
                !kernel_serves_family(super::BIDIR_ATTN_TENSOR_KERNEL_STEM, excluded),
                "nn_bidir_attn_tensor must not serve {excluded}"
            );
        }
        for stem in [super::NORM_QK_KERNEL_STEM, super::SWA_ATTN_KERNEL_STEM] {
            for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
                assert!(
                    kernel_serves_family(stem, family),
                    "universal stem {stem} does not serve {family}"
                );
            }
        }
        for family in ["apple10", "apple11", "metal4"] {
            assert!(
                kernel_serves_family(super::SWA_ATTN_TENSOR_KERNEL_STEM, family),
                "nn_swa_attn_tensor must serve {family}"
            );
        }
        for excluded in ["apple7", "apple8", "apple9", "mac2"] {
            assert!(
                !kernel_serves_family(super::SWA_ATTN_TENSOR_KERNEL_STEM, excluded),
                "nn_swa_attn_tensor must not serve {excluded}"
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
            // ---- BEGIN T4 ADDITIVE BLOCK: GGML_MOE_KERNELS check ----
            ("GGML_MOE_KERNELS", super::GGML_MOE_KERNELS),
            ("GGML_MOE_TENSOR_KERNELS", super::GGML_MOE_TENSOR_KERNELS),
            // ---- END T4 ADDITIVE BLOCK ----
            ("FWHT32_KERNEL_FUNCTIONS", super::FWHT32_KERNEL_FUNCTIONS),
            (
                "GDN_TREE_KERNEL_FUNCTIONS",
                super::GDN_TREE_KERNEL_FUNCTIONS,
            ),
            ("BD_GDN_KERNEL_FUNCTIONS", super::BD_GDN_KERNEL_FUNCTIONS),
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
            (
                "CROSS_ATTN_KERNEL_FUNCTIONS",
                super::CROSS_ATTN_KERNEL_FUNCTIONS,
            ),
            (
                "RESPONSE_VERIFY_KERNEL_FUNCTIONS",
                super::RESPONSE_VERIFY_KERNEL_FUNCTIONS,
            ),
            ("GATED_HC_KERNELS", crate::nn::gated_hc::GATED_HC_KERNELS),
            (
                "BLOCK_SPARSE_TENSOR_KERNELS",
                crate::nn::gated_hc::BLOCK_SPARSE_TENSOR_KERNELS,
            ),
            (
                "RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS",
                crate::nn::relpos_attention_split::RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS,
            ),
            (
                "QUANT_TENSOR_KERNELS",
                crate::nn::quant_tensor::QUANT_TENSOR_KERNELS,
            ),
            ("CONV2D_KERNELS", crate::nn::conformer::CONV2D_KERNELS),
            ("CONFORMER_KERNELS", crate::nn::conformer::CONFORMER_KERNELS),
            (
                "BIDIR_ATTN_KERNELS",
                crate::nn::conformer::BIDIR_ATTN_KERNELS,
            ),
            (
                "BIDIR_ATTN_TENSOR_KERNELS",
                crate::nn::conformer::BIDIR_ATTN_TENSOR_KERNELS,
            ),
            ("NORM_QK_KERNELS", super::NORM_QK_KERNELS),
            ("SWA_ATTN_KERNELS", super::SWA_ATTN_KERNELS),
            ("SWA_ATTN_TENSOR_KERNELS", super::SWA_ATTN_TENSOR_KERNELS),
            ("GGML_DEQUANT_KERNELS", super::GGML_DEQUANT_KERNELS),
            ("GGML_LINEAR_KERNELS", super::GGML_LINEAR_KERNELS),
            ("HQ_KV_KERNELS", super::HQ_KV_KERNELS),
            ("HQ_KV_TENSOR_KERNELS", super::HQ_KV_TENSOR_KERNELS),
            (
                "GGML_LINEAR_TENSOR_KERNELS",
                super::GGML_LINEAR_TENSOR_KERNELS,
            ),
            ("MXFP4_KERNELS", crate::nn::mxfp4::MXFP4_KERNELS),
            (
                "MXFP4_TENSOR_KERNELS",
                crate::nn::mxfp4::MXFP4_TENSOR_KERNELS,
            ),
            ("MOE_Q3_SINGLE_KERNELS", super::MOE_Q3_SINGLE_KERNELS),
            (
                "MOE_Q3_SINGLE_TENSOR_KERNELS",
                super::MOE_Q3_SINGLE_TENSOR_KERNELS,
            ),
            ("GDP_KERNELS", crate::nn::gdp::GDP_KERNELS),
            (
                "WIDE_RESIDUAL_KERNELS",
                crate::nn::wide_residual::WIDE_RESIDUAL_KERNELS,
            ),
            ("DSA_INDEXER_KERNELS", crate::nn::dsa::DSA_INDEXER_KERNELS),
            (
                "DSA_MQA_PAGED_KERNELS",
                crate::nn::dsa::DSA_MQA_PAGED_KERNELS,
            ),
            (
                "PAGED_GQA_SPARSE_TENSOR_KERNELS",
                super::PAGED_GQA_SPARSE_TENSOR_KERNELS,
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

    const AFFINE_G64_SMALL_M_TENSOR_KERNELS: &[&str] = &[
        "q4_matmul_sg_tensor_sk4_r8",
        "q4_matmul_sg_tensor_sk8_r8",
        "q4_matmul_sg_tensor_sk4_m16",
        "q4_matmul_sg_tensor_sk8_m16",
        "q4_matmul_sg_tensor_sk4_m32",
        "q4_matmul_sg_tensor_sk4_r32",
        "q4_matmul_sg_tensor_sk8_r32",
        "q4_matmul_sg_tensor_m16_sk8_part",
        "q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
        "hc_up_gated_mix_q4_g64_m16",
        "q5_matmul_sg_tensor_sk4_r8",
        "q5_matmul_sg_tensor_sk8_r8",
        "q5_matmul_sg_tensor_sk4_m16",
        "q5_matmul_sg_tensor_sk8_m16",
        "q5_matmul_sg_tensor_sk4_m32",
        "q5_matmul_sg_tensor_sk4_r32",
        "q5_matmul_sg_tensor_sk8_r32",
        "q5_matmul_sg_tensor_m16_sk8_part",
        "q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
        "hc_up_gated_mix_q5_g64_m16",
        "q6_matmul_sg_tensor_sk4_r8",
        "q6_matmul_sg_tensor_sk8_r8",
        "q6_matmul_sg_tensor_sk4_m16",
        "q6_matmul_sg_tensor_sk8_m16",
        "q6_matmul_sg_tensor_sk4_m32",
        "q6_matmul_sg_tensor_sk4_r32",
        "q6_matmul_sg_tensor_sk8_r32",
        "q6_matmul_sg_tensor_m16_sk8_part",
        "q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
        "hc_up_gated_mix_q6_g64_m16",
        "q8_matmul_sg_tensor_sk4_r8",
        "q8_matmul_sg_tensor_sk8_r8",
        "q8_matmul_sg_tensor_sk4_m16",
        "q8_matmul_sg_tensor_sk8_m16",
        "q8_matmul_sg_tensor_sk4_m32",
        "q8_matmul_sg_tensor_sk4_r32",
        "q8_matmul_sg_tensor_sk8_r32",
        "q8_matmul_sg_tensor_m16_sk8_part",
        "q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16",
        "hc_up_gated_mix_q8_g64_m16",
    ];

    #[test]
    fn tensor_kernel_registry_contains_uniform_affine_g64_small_m_matrix_without_duplicates() {
        let mut seen = std::collections::BTreeSet::new();
        for &k in super::TENSOR_KERNEL_FUNCTIONS {
            assert!(
                seen.insert(k),
                "duplicate kernel symbol {k:?} in TENSOR_KERNEL_FUNCTIONS"
            );
        }
        for &expected in AFFINE_G64_SMALL_M_TENSOR_KERNELS {
            assert!(
                seen.contains(expected),
                "TENSOR_KERNEL_FUNCTIONS is missing small-M affine-g64 TensorOps symbol {expected:?}"
            );
        }
        for preserved in [
            "q6_matmul_sg_tensor_m32",
            "q6_matmul_sg_tensor_split5_m32",
            "q6_matmul_sg_tensor_split5_sk4_r8",
            "q6_matmul_sg_tensor_split5_sk4_m32",
            "q6_matmul_sg_tensor_split5_sk4_r32",
            "q8_matmul_sg_tensor_m32",
            "hc_up_gated_mix_q8_g64_r32",
            "bf16_f16a_matmul_tensor_sk4_n32_r32",
            "bf16_f16a_matmul_tensor_sk8_n32_r32",
        ] {
            assert!(
                seen.contains(preserved),
                "TENSOR_KERNEL_FUNCTIONS is missing preserved small-M symbol {preserved:?}"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn templated_affine_g64_small_m_tensor_kernels_compile_stay_under_vgpr_cliff_and_match_fp64() {
        fn f32_to_f16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32;
            let mant = bits & 0x7f_ffff;
            if exp == 0xff {
                return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
            }
            let new_exp = exp - 127 + 15;
            if new_exp >= 31 {
                return sign | 0x7c00;
            }
            if new_exp <= 0 {
                if new_exp < -10 {
                    return sign;
                }
                let m = mant | 0x80_0000;
                let shift = (14 - new_exp) as u32;
                let half_m = (m >> shift) as u16;
                return sign | half_m;
            }
            let round = (mant >> 12) & 1;
            let sticky = if (mant & 0x0fff) != 0 { 1 } else { 0 };
            let lsb = (mant >> 13) & 1;
            let inc = if round != 0 && (sticky != 0 || lsb != 0) {
                1u32
            } else {
                0u32
            };
            let mut h = ((new_exp as u32) << 10) | (mant >> 13);
            h += inc;
            sign | (h as u16)
        }

        fn f16_bits_to_f32(h: u16) -> f32 {
            let sign = ((h & 0x8000) as u32) << 16;
            let exp = ((h >> 10) & 0x1f) as u32;
            let mant = (h & 0x03ff) as u32;
            if exp == 0 {
                if mant == 0 {
                    return f32::from_bits(sign);
                }
                let mut m = mant;
                let mut e = -14i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                let f_exp = ((e + 127) as u32) << 23;
                return f32::from_bits(sign | f_exp | (m << 13));
            }
            if exp == 31 {
                return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
            }
            let f_exp = (exp + 127 - 15) << 23;
            f32::from_bits(sign | f_exp | (mant << 13))
        }

        fn f32_to_bf16_bits(v: f32) -> u16 {
            let b = v.to_bits();
            let lsb = (b >> 16) & 1;
            ((b.wrapping_add(0x7fff + lsb)) >> 16) as u16
        }

        fn bf16_bits_to_f32(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }

        fn pack_affine_g64(
            bits: usize,
            out_features: usize,
            in_features: usize,
            seed: u64,
        ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f64>) {
            assert!(in_features.is_multiple_of(64));
            let groups = in_features / 64;
            let words_per_group = bits * 2;
            let max_q = (1u32 << bits) - 1;
            let mut packed_u32 = Vec::with_capacity(out_features * groups * words_per_group);
            let mut scales_u16 = Vec::with_capacity(out_features * groups);
            let mut biases_u16 = Vec::with_capacity(out_features * groups);
            let mut dequant_f64 = vec![0.0f64; out_features * in_features];

            let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
            let mut next_u32 = || -> u32 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 32) as u32
            };

            for n in 0..out_features {
                for g in 0..groups {
                    let s_raw = (0.20f32 + ((next_u32() % 23) as f32) * 0.02f32) / (max_q as f32);
                    let b_raw = (((next_u32() % 41) as i32 - 20) as f32) * 0.008f32;
                    let su = f32_to_bf16_bits(s_raw);
                    let bu = f32_to_bf16_bits(b_raw);
                    scales_u16.push(su);
                    biases_u16.push(bu);
                    // Match hardware half-precision scale/bias conversion in kernel.
                    let s_h = f16_bits_to_f32(f32_to_f16_bits(bf16_bits_to_f32(su))) as f64;
                    let b_h = f16_bits_to_f32(f32_to_f16_bits(bf16_bits_to_f32(bu))) as f64;

                    let mut grp_words = vec![0u32; words_per_group];
                    for i in 0..64 {
                        let q = next_u32() & max_q;
                        let bit_pos = i * bits;
                        let w_idx = bit_pos / 32;
                        let b_off = bit_pos % 32;
                        grp_words[w_idx] |= q << b_off;
                        if b_off + bits > 32 {
                            grp_words[w_idx + 1] |= q >> (32 - b_off);
                        }
                        dequant_f64[n * in_features + g * 64 + i] = (q as f64) * s_h + b_h;
                    }
                    packed_u32.extend_from_slice(&grp_words);
                }
            }

            let packed_bytes = packed_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
            let scale_bytes = scales_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let bias_bytes = biases_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            (packed_bytes, scale_bytes, bias_bytes, dequant_f64)
        }

        fn make_poisoned_x_half(
            rows: usize,
            alloc_rows: usize,
            cols: usize,
            seed: u64,
        ) -> (Vec<u8>, Vec<f64>) {
            assert!(alloc_rows >= rows);
            let mut bytes = Vec::with_capacity(alloc_rows * cols * 2);
            let mut vals = vec![0.0f64; rows * cols];
            let mut state = seed ^ 0xd1b5_4a32_d192_ed03;
            for r in 0..alloc_rows {
                for c in 0..cols {
                    if r < rows {
                        state = state
                            .wrapping_mul(2862933555777941757)
                            .wrapping_add(3037000493);
                        let raw = (((state >> 33) % 201) as i32 - 100) as f32 * 0.0125f32;
                        let h = f32_to_f16_bits(raw);
                        bytes.extend_from_slice(&h.to_le_bytes());
                        vals[r * cols + c] = f16_bits_to_f32(h) as f64;
                    } else {
                        // Poison unpadded tail rows with f16::NAN (`0x7E00`).
                        bytes.extend_from_slice(&0x7e00u16.to_le_bytes());
                    }
                }
            }
            (bytes, vals)
        }

        let Ok(dev) = crate::nn::Device::open(AFFINE_G64_SMALL_M_TENSOR_KERNELS) else {
            return;
        };
        if dev
            .max_threads_per_threadgroup("q5_matmul_sg_tensor_sk8_r32")
            .is_none()
        {
            eprintln!("skipping Apple10 Metal 4 small-M matrix GPU test on non-Apple10 device");
            return;
        }

        // 1. Verify PSO compilation and < 104 VGPR occupancy ceiling (`max_threads >= 768`)
        //    across all 40 templated small-M kernels.
        for &kernel in AFFINE_G64_SMALL_M_TENSOR_KERNELS {
            let max_tg = dev
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("missing PSO for {kernel} in TENSOR_METALLIB"));
            assert!(
                max_tg >= 768,
                "{kernel} crossed the Apple10 104-VGPR occupancy cliff (max_threads_per_threadgroup={max_tg} < 768)"
            );
        }

        // 2. Numerical parity vs exact FP64 CPU reference across Q4, Q5, Q6, and Q8
        //    (with 0x7E00 NaN-poisoned tail rows and unaligned M, N).
        const TOLERANCE_ABS: f64 = 5.0e-3;
        const TOLERANCE_REL: f64 = 3.0e-3;
        let check_close = |label: &str, r: usize, c: usize, actual: f64, expected: f64| {
            let tol = TOLERANCE_ABS + TOLERANCE_REL * expected.abs();
            assert!(
                actual.is_finite() && (actual - expected).abs() <= tol,
                "{label} mismatch at ({r}, {c}): got={actual}, ref={expected}, tol={tol}"
            );
        };
        for bits in [4usize, 5, 6, 8] {
            // 2a. Linear GEMMs (`sk4_r8`, `sk8_r8`, `sk4_m16`, `sk8_m16`, `sk4_m32`, `sk4_r32`, `sk8_r32`).
            let n_unaligned = 35usize;
            let k_linear = 128usize;
            let (w_bytes, s_bytes, b_bytes, w_f64) =
                pack_affine_g64(bits, n_unaligned, k_linear, 0x1000 + bits as u64);
            let w_buf = dev.buffer_from_bytes(&w_bytes).unwrap();
            let s_buf = dev.buffer_from_bytes(&s_bytes).unwrap();
            let b_buf = dev.buffer_from_bytes(&b_bytes).unwrap();

            let linear_cases: &[(&str, usize, usize, bool)] = &[
                (&format!("q{bits}_matmul_sg_tensor_sk4_r8"), 7, 128, false),
                (&format!("q{bits}_matmul_sg_tensor_sk8_r8"), 7, 256, false),
                (&format!("q{bits}_matmul_sg_tensor_sk4_m16"), 14, 128, false),
                (&format!("q{bits}_matmul_sg_tensor_sk8_m16"), 14, 256, false),
                (&format!("q{bits}_matmul_sg_tensor_sk4_m32"), 23, 128, true),
                (&format!("q{bits}_matmul_sg_tensor_sk4_r32"), 23, 128, false),
                (&format!("q{bits}_matmul_sg_tensor_sk8_r32"), 23, 256, false),
            ];
            for &(k_name, m_rows, tg_threads, tiled_m) in linear_cases {
                let (x_bytes, x_f64) =
                    make_poisoned_x_half(m_rows, 32, k_linear, 0x2000 + m_rows as u64);
                let x_buf = dev.buffer_from_bytes(&x_bytes).unwrap();
                let out_buf = dev.buffer(m_rows * n_unaligned * 4).unwrap();
                let groups_x = if tiled_m {
                    n_unaligned.div_ceil(32) * m_rows.div_ceil(16)
                } else {
                    n_unaligned.div_ceil(32)
                };
                let enc = dev.encode().unwrap();
                enc.bind(0, &x_buf);
                enc.bind(1, &w_buf);
                enc.bind(2, &s_buf);
                enc.bind(3, &b_buf);
                enc.bind(4, &out_buf);
                enc.set_u32x4(5, [m_rows as u32, n_unaligned as u32, k_linear as u32, 0]);
                // Resolve `'static` str from registry.
                let static_name = *AFFINE_G64_SMALL_M_TENSOR_KERNELS
                    .iter()
                    .find(|&&s| s == k_name)
                    .unwrap();
                enc.dispatch_threadgroups(static_name, groups_x, 1, tg_threads)
                    .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                for r in 0..m_rows {
                    for c in 0..n_unaligned {
                        let mut ref_sum = 0.0f64;
                        for k in 0..k_linear {
                            ref_sum += x_f64[r * k_linear + k] * w_f64[c * k_linear + k];
                        }
                        check_close(k_name, r, c, got[r * n_unaligned + c] as f64, ref_sum);
                    }
                }
            }

            // 2b. 2D Split-K `m16_sk8_part` (`K = 512`, `M = 11`, `N = 35`, `out_stride = 40`).
            {
                let m_part = 11usize;
                let k_part = 512usize;
                let out_stride = 40usize;
                let (wp_b, sp_b, bp_b, wp_f64) =
                    pack_affine_g64(bits, n_unaligned, k_part, 0x3000 + bits as u64);
                let (xp_b, xp_f64) = make_poisoned_x_half(m_part, 32, k_part, 0x3100);
                let xp_buf = dev.buffer_from_bytes(&xp_b).unwrap();
                let wp_buf = dev.buffer_from_bytes(&wp_b).unwrap();
                let sp_buf = dev.buffer_from_bytes(&sp_b).unwrap();
                let bp_buf = dev.buffer_from_bytes(&bp_b).unwrap();
                let part_buf = dev.buffer(8 * m_part * out_stride * 4).unwrap();
                let k_str = format!("q{bits}_matmul_sg_tensor_m16_sk8_part");
                let static_name = *AFFINE_G64_SMALL_M_TENSOR_KERNELS
                    .iter()
                    .find(|&&s| s == k_str)
                    .unwrap();
                let enc = dev.encode().unwrap();
                enc.bind(0, &xp_buf);
                enc.bind(1, &wp_buf);
                enc.bind(2, &sp_buf);
                enc.bind(3, &bp_buf);
                enc.bind(4, &part_buf);
                enc.set_u32x4(
                    5,
                    [
                        m_part as u32,
                        n_unaligned as u32,
                        k_part as u32,
                        out_stride as u32,
                    ],
                );
                enc.dispatch_threadgroups(static_name, n_unaligned.div_ceil(32), 8, 128)
                    .unwrap();
                enc.finish().unwrap();

                let partials = part_buf.read_f32().unwrap();
                for r in 0..m_part {
                    for c in 0..n_unaligned {
                        let mut gpu_sum = 0.0f64;
                        for ks in 0..8 {
                            gpu_sum += partials[(ks * m_part + r) * out_stride + c] as f64;
                        }
                        let mut ref_sum = 0.0f64;
                        for k in 0..k_part {
                            ref_sum += xp_f64[r * k_part + k] * wp_f64[c * k_part + k];
                        }
                        check_close(&k_str, r, c, gpu_sum, ref_sum);
                    }
                }
            }

            // 2c. Fused `gate_up_swiglu_sg_tensor_sk8_m16_to_f16` (`M = 13, N = 35, K = 128`).
            {
                let m_gu = 13usize;
                let (ug_b, sg_b, bg_b, wg_f64) =
                    pack_affine_g64(bits, n_unaligned, k_linear, 0x4000 + bits as u64);
                let (uu_b, su_b, bu_b, wu_f64) =
                    pack_affine_g64(bits, n_unaligned, k_linear, 0x4500 + bits as u64);
                let (xg_b, xg_f64) = make_poisoned_x_half(m_gu, 32, k_linear, 0x4900);
                let xg_buf = dev.buffer_from_bytes(&xg_b).unwrap();
                let wg_buf = dev.buffer_from_bytes(&ug_b).unwrap();
                let sg_buf = dev.buffer_from_bytes(&sg_b).unwrap();
                let bg_buf = dev.buffer_from_bytes(&bg_b).unwrap();
                let wu_buf = dev.buffer_from_bytes(&uu_b).unwrap();
                let su_buf = dev.buffer_from_bytes(&su_b).unwrap();
                let bu_buf = dev.buffer_from_bytes(&bu_b).unwrap();
                let out_h_buf = dev.buffer(m_gu * n_unaligned * 2).unwrap();
                let k_str = format!("q{bits}_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16");
                let static_name = *AFFINE_G64_SMALL_M_TENSOR_KERNELS
                    .iter()
                    .find(|&&s| s == k_str)
                    .unwrap();
                let enc = dev.encode().unwrap();
                enc.bind(0, &xg_buf);
                enc.bind(1, &wg_buf);
                enc.bind(2, &sg_buf);
                enc.bind(3, &bg_buf);
                enc.bind(4, &wu_buf);
                enc.bind(5, &su_buf);
                enc.bind(6, &bu_buf);
                enc.bind(7, &out_h_buf);
                enc.set_u32x4(8, [m_gu as u32, n_unaligned as u32, k_linear as u32, 0]);
                enc.dispatch_threadgroups(static_name, n_unaligned.div_ceil(16), 1, 256)
                    .unwrap();
                enc.finish().unwrap();

                let raw_bytes = out_h_buf.read_bytes();
                for r in 0..m_gu {
                    for c in 0..n_unaligned {
                        let idx = (r * n_unaligned + c) * 2;
                        let h = u16::from_le_bytes([raw_bytes[idx], raw_bytes[idx + 1]]);
                        let actual = f16_bits_to_f32(h) as f64;
                        let mut g_ref = 0.0f64;
                        let mut u_ref = 0.0f64;
                        for k in 0..k_linear {
                            let xv = xg_f64[r * k_linear + k];
                            g_ref += xv * wg_f64[c * k_linear + k];
                            u_ref += xv * wu_f64[c * k_linear + k];
                        }
                        let y_ref = (g_ref / (1.0 + (-g_ref).exp())) * u_ref;
                        check_close(&k_str, r, c, actual, y_ref);
                    }
                }
            }

            // 2d. Fused 4-stream `hc_up_gated_mix_q{4,5,6,8}_g64_m16` (`M = 19, H = 64, L = 128`).
            {
                let m_hc = 19usize;
                let hidden = 64usize;
                let lowrank = 128usize;
                let total_out = 4 * hidden;
                let (wh_b, sh_b, bh_b, wh_f64) =
                    pack_affine_g64(bits, total_out, lowrank, 0x5000 + bits as u64);
                let (dh_b, dh_f64) = make_poisoned_x_half(m_hc, 32, lowrank, 0x5100);
                let normed_f32: Vec<f32> = (0..(m_hc * total_out))
                    .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.02)
                    .collect();
                let normed_bytes: Vec<u8> =
                    normed_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
                let dh_buf = dev.buffer_from_bytes(&dh_b).unwrap();
                let wh_buf = dev.buffer_from_bytes(&wh_b).unwrap();
                let sh_buf = dev.buffer_from_bytes(&sh_b).unwrap();
                let bh_buf = dev.buffer_from_bytes(&bh_b).unwrap();
                let normed_buf = dev.buffer_from_bytes(&normed_bytes).unwrap();
                let mixed_out_buf = dev.buffer(m_hc * hidden * 4).unwrap();
                let mixed_half_buf = dev.buffer(m_hc * hidden * 2).unwrap();
                let k_str = format!("hc_up_gated_mix_q{bits}_g64_m16");
                let static_name = *AFFINE_G64_SMALL_M_TENSOR_KERNELS
                    .iter()
                    .find(|&&s| s == k_str)
                    .unwrap();
                let inv_streams = 0.25f32;
                let enc = dev.encode().unwrap();
                enc.bind(0, &dh_buf);
                enc.bind(1, &wh_buf);
                enc.bind(2, &sh_buf);
                enc.bind(3, &bh_buf);
                enc.bind(4, &normed_buf);
                enc.bind(5, &mixed_out_buf);
                enc.bind(6, &mixed_half_buf);
                enc.set_u32x4(7, [m_hc as u32, hidden as u32, lowrank as u32, 1]);
                enc.set_f32(8, inv_streams);
                enc.dispatch_threadgroups(static_name, hidden / 32, m_hc.div_ceil(16), 128)
                    .unwrap();
                enc.finish().unwrap();

                let got_f32 = mixed_out_buf.read_f32().unwrap();
                let got_h_bytes = mixed_half_buf.read_bytes();
                for r in 0..m_hc {
                    for h in 0..hidden {
                        let mut acc_streams = 0.0f64;
                        for s in 0..4 {
                            let out_col = s * hidden + h;
                            let mut up_val = 0.0f64;
                            for k in 0..lowrank {
                                up_val += dh_f64[r * lowrank + k] * wh_f64[out_col * lowrank + k];
                            }
                            let gate = 1.0 / (1.0 + (-up_val).exp());
                            let n_val = normed_f32[(r * 4 + s) * hidden + h] as f64;
                            acc_streams += gate * n_val;
                        }
                        let ref_mix = acc_streams * (inv_streams as f64);
                        let actual_f32 = got_f32[r * hidden + h] as f64;
                        let h_off = (r * hidden + h) * 2;
                        let h_u16 =
                            u16::from_le_bytes([got_h_bytes[h_off], got_h_bytes[h_off + 1]]);
                        let actual_f16 = f16_bits_to_f32(h_u16) as f64;
                        check_close(&format!("{k_str}(f32)"), r, h, actual_f32, ref_mix);
                        check_close(&format!("{k_str}(f16)"), r, h, actual_f16, ref_mix);
                    }
                }
            }
        }

        // 3. Negative control: a 1-bit-shifted Q5 bitstream must fail the FP64 parity gate.
        {
            let m_rows = 23usize;
            let n_cols = 35usize;
            let k_cols = 128usize;
            let (w_bytes, s_bytes, b_bytes, w_f64) = pack_affine_g64(5, n_cols, k_cols, 0x7777);
            let shifted_w_bytes: Vec<u8> = w_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|chunk| u32::from_le_bytes(*chunk).rotate_left(1).to_le_bytes())
                .collect();
            let (x_bytes, x_f64) = make_poisoned_x_half(m_rows, 32, k_cols, 0x8888);
            let x_buf = dev.buffer_from_bytes(&x_bytes).unwrap();
            let w_bad_buf = dev.buffer_from_bytes(&shifted_w_bytes).unwrap();
            let s_buf = dev.buffer_from_bytes(&s_bytes).unwrap();
            let b_buf = dev.buffer_from_bytes(&b_bytes).unwrap();
            let out_buf = dev.buffer(m_rows * n_cols * 4).unwrap();

            let enc = dev.encode().unwrap();
            enc.bind(0, &x_buf);
            enc.bind(1, &w_bad_buf);
            enc.bind(2, &s_buf);
            enc.bind(3, &b_buf);
            enc.bind(4, &out_buf);
            enc.set_u32x4(5, [m_rows as u32, n_cols as u32, k_cols as u32, 0]);
            enc.dispatch_threadgroups("q5_matmul_sg_tensor_sk8_r32", n_cols.div_ceil(32), 1, 256)
                .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            let mut max_err = 0.0f64;
            for r in 0..m_rows {
                for c in 0..n_cols {
                    let mut ref_sum = 0.0f64;
                    for k in 0..k_cols {
                        ref_sum += x_f64[r * k_cols + k] * w_f64[c * k_cols + k];
                    }
                    max_err = max_err.max((got[r * n_cols + c] as f64 - ref_sum).abs());
                }
            }
            assert!(
                max_err > TOLERANCE_ABS * 5.0,
                "negative control failed: 1-bit-shifted Q5 bitstream produced max_err={max_err}"
            );
        }
    }

    #[test]
    fn bd_gdn_coreset_and_verify_kernels_exist_in_table() {
        for stem in [
            super::GDN_KERNEL_STEM,
            super::MOE_GROUPED_KERNEL_STEM,
            super::SAMPLING_KERNEL_STEM,
            crate::nn::mxfp4::MXFP4_KERNEL_STEM,
            crate::nn::q3_moe::MOE_Q3_SINGLE_KERNEL_STEM,
            crate::nn::gdp::GDP_KERNEL_STEM,
            crate::nn::wide_residual::WIDE_RESIDUAL_KERNEL_STEM,
            crate::nn::dsa::DSA_INDEXER_KERNEL_STEM,
            crate::hq_kv::HQ_KV_KERNEL_STEM,
        ] {
            for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
                assert!(
                    kernel_serves_family(stem, family),
                    "universal stem {stem} must serve {family}"
                );
            }
        }

        assert!(super::MOE_GROUPED_KERNEL_FUNCTIONS.contains(&"moe_block_coreset_mask_f32"));
        for &kernel in super::BD_GDN_KERNEL_FUNCTIONS
            .iter()
            .chain(super::RESPONSE_VERIFY_KERNEL_FUNCTIONS.iter())
            .chain(std::iter::once(&"moe_block_coreset_mask_f32"))
        {
            assert!(
                !super::TENSOR_KERNEL_FUNCTIONS.contains(&kernel),
                "Metal 3.1 kernel {kernel:?} must not be listed in TENSOR_KERNEL_FUNCTIONS"
            );
        }
    }

    #[test]
    fn ggml_dense_sidecars_are_universal_and_outside_tensor_library() {
        for stem in [
            super::GGML_DEQUANT_KERNEL_STEM,
            super::GGML_LINEAR_KERNEL_STEM,
        ] {
            for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
                assert!(
                    kernel_serves_family(stem, family),
                    "universal stem {stem} must serve {family}"
                );
            }
        }
        for &kernel in super::GGML_DEQUANT_KERNELS
            .iter()
            .chain(super::GGML_LINEAR_KERNELS.iter())
        {
            assert!(
                !super::TENSOR_KERNEL_FUNCTIONS.contains(&kernel),
                "Metal 3.1 GGML kernel {kernel:?} must not be listed in TENSOR_KERNEL_FUNCTIONS"
            );
        }
    }

    #[test]
    fn ggml_linear_tensor_sidecar_is_strictly_apple10_metal4() {
        use crate::nn::{is_tensor_kernel_name, Device};

        assert!(kernel_serves_family(
            super::GGML_LINEAR_TENSOR_KERNEL_STEM,
            "apple10"
        ));
        assert!(kernel_serves_family(
            super::GGML_LINEAR_TENSOR_KERNEL_STEM,
            "apple11"
        ));
        assert!(kernel_serves_family(
            super::GGML_LINEAR_TENSOR_KERNEL_STEM,
            "metal4"
        ));
        for excluded in ["apple7", "apple8", "apple9", "mac2"] {
            assert!(
                !kernel_serves_family(super::GGML_LINEAR_TENSOR_KERNEL_STEM, excluded),
                "Apple10+ Metal 4 GGML linear tensor stem must exclude {excluded}"
            );
        }

        for &kernel in super::GGML_LINEAR_TENSOR_KERNELS {
            assert!(
                super::TENSOR_KERNEL_FUNCTIONS.contains(&kernel),
                "GGML linear tensor kernel {kernel:?} must be listed in TENSOR_KERNEL_FUNCTIONS"
            );
            assert!(
                is_tensor_kernel_name(kernel),
                "GGML linear tensor kernel {kernel:?} must return true from is_tensor_kernel_name"
            );
        }

        let mut all_ggml: Vec<&'static str> = Vec::new();
        all_ggml.extend_from_slice(super::GGML_LINEAR_KERNELS);
        all_ggml.extend_from_slice(super::GGML_DEQUANT_KERNELS);
        all_ggml.extend_from_slice(super::GGML_LINEAR_TENSOR_KERNELS);
        if let Ok(dev) = Device::open(&all_ggml) {
            if dev.routing().runs(super::TENSOR_KERNEL_STEM) {
                assert!(
                    dev.supports_ggml_linear_tensor(),
                    "Apple10 Device must report supports_ggml_linear_tensor() == true"
                );
                for &kernel in super::GGML_LINEAR_TENSOR_KERNELS {
                    let max_tg = dev
                        .max_threads_per_threadgroup(kernel)
                        .expect("Apple10 GGML linear tensor PSO compiled");
                    assert!(
                        max_tg >= 256,
                        "{kernel} maxTotalThreadsPerThreadgroup={max_tg} < 256"
                    );
                    let sram = dev
                        .kernel_static_threadgroup_memory_length(kernel)
                        .expect("Apple10 GGML linear tensor PSO static TG memory");
                    assert!(
                        sram <= 4_608,
                        "{kernel} static_threadgroup_memory_length={sram} > 4608"
                    );
                }
            } else {
                assert!(
                    !dev.supports_ggml_linear_tensor(),
                    "non-Apple10 Device must report supports_ggml_linear_tensor() == false"
                );
            }
        }
    }

    #[test]
    fn ggml_moe_tensor_sidecar_is_strictly_apple10_metal4() {
        use crate::nn::{is_tensor_kernel_name, Device};

        assert!(kernel_serves_family(
            super::GGML_MOE_TENSOR_KERNEL_STEM,
            "apple10"
        ));
        assert!(kernel_serves_family(
            super::GGML_MOE_TENSOR_KERNEL_STEM,
            "apple11"
        ));
        assert!(kernel_serves_family(
            super::GGML_MOE_TENSOR_KERNEL_STEM,
            "metal4"
        ));
        for excluded in ["apple7", "apple8", "apple9", "mac2"] {
            assert!(
                !kernel_serves_family(super::GGML_MOE_TENSOR_KERNEL_STEM, excluded),
                "Apple10+ Metal 4 GGML MoE tensor stem must exclude {excluded}"
            );
        }

        for &kernel in super::GGML_MOE_TENSOR_KERNELS {
            assert!(
                super::TENSOR_KERNEL_FUNCTIONS.contains(&kernel),
                "GGML MoE tensor kernel {kernel:?} must be listed in TENSOR_KERNEL_FUNCTIONS"
            );
            assert!(
                is_tensor_kernel_name(kernel),
                "GGML MoE tensor kernel {kernel:?} must return true from is_tensor_kernel_name"
            );
        }
        for &kernel in super::GGML_MOE_KERNELS {
            assert!(
                !is_tensor_kernel_name(kernel),
                "Metal 3.1 GGML MoE kernel {kernel:?} must return false from is_tensor_kernel_name"
            );
        }

        let kernels = crate::nn::moe::required_ggml_moe_kernels();
        if let Ok(dev) = Device::open(&kernels) {
            if dev.routing().runs(super::TENSOR_KERNEL_STEM) {
                assert!(
                    dev.supports_ggml_moe_tensor(),
                    "Apple10 Device must report supports_ggml_moe_tensor() == true"
                );
                for &kernel in super::GGML_MOE_TENSOR_KERNELS {
                    let max_tg = dev
                        .max_threads_per_threadgroup(kernel)
                        .expect("Apple10 GGML MoE tensor PSO compiled");
                    assert!(
                        max_tg >= 256,
                        "{kernel} maxTotalThreadsPerThreadgroup={max_tg} < 256"
                    );
                    let sram = dev
                        .kernel_static_threadgroup_memory_length(kernel)
                        .expect("Apple10 GGML MoE tensor PSO static TG memory");
                    assert!(
                        sram <= 4_608,
                        "{kernel} static_threadgroup_memory_length={sram} > 4608"
                    );
                }
            } else {
                assert!(
                    !dev.supports_ggml_moe_tensor(),
                    "non-Apple10 Device must report supports_ggml_moe_tensor() == false"
                );
            }
        }
    }

    #[test]
    fn mxfp4_dual_tier_registry_and_non_tensor_device_safety() {
        use crate::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};
        use crate::nn::{
            is_tensor_kernel_name, Device, DSA_INDEXER_KERNELS, DSA_MQA_PAGED_KERNELS, GDP_KERNELS,
            MXFP4_KERNELS, MXFP4_TENSOR_KERNELS, MXFP4_TENSOR_KERNEL_STEM, WIDE_RESIDUAL_KERNELS,
        };
        use crate::routing::{DeviceFacts, RoutingPlan};

        // `nn_mxfp4_tensor` and `nn_paged_gqa_sparse_tensor` must be gated strictly to Apple10+ / Metal 4.
        for stem in [
            MXFP4_TENSOR_KERNEL_STEM,
            super::MOE_Q3_SINGLE_TENSOR_KERNEL_STEM,
            super::PAGED_GQA_SPARSE_TENSOR_KERNEL_STEM,
            super::HQ_KV_TENSOR_KERNEL_STEM,
        ] {
            assert!(kernel_serves_family(stem, "apple10"));
            assert!(kernel_serves_family(stem, "apple11"));
            assert!(kernel_serves_family(stem, "metal4"));
            assert!(!kernel_serves_family(stem, "apple7"));
            assert!(!kernel_serves_family(stem, "apple8"));
            assert!(!kernel_serves_family(stem, "apple9"));
            assert!(!kernel_serves_family(stem, "mac2"));
        }

        // Every MXFP4 and paged GQA sparse tensor kernel must be recognized by
        // `is_tensor_kernel_name`, so Apple8/Apple9 `Device::open` skips it cleanly
        // instead of failing with `GpuError::MissingKernel` against `genie.metallib`.
        for &k in MXFP4_TENSOR_KERNELS
            .iter()
            .chain(super::MOE_Q3_SINGLE_TENSOR_KERNELS.iter())
            .chain(super::PAGED_GQA_SPARSE_TENSOR_KERNELS.iter())
            .chain(super::HQ_KV_TENSOR_KERNELS.iter())
        {
            assert!(
                is_tensor_kernel_name(k),
                "tensor kernel {k:?} must return true from is_tensor_kernel_name"
            );
        }
        for &k in MXFP4_KERNELS
            .iter()
            .chain(super::MOE_Q3_SINGLE_KERNELS.iter())
            .chain(GDP_KERNELS.iter())
            .chain(WIDE_RESIDUAL_KERNELS.iter())
            .chain(DSA_INDEXER_KERNELS.iter())
            .chain(DSA_MQA_PAGED_KERNELS.iter())
            .chain(super::HQ_KV_KERNELS.iter())
        {
            assert!(
                !is_tensor_kernel_name(k),
                "universal kernel {k:?} must return false from is_tensor_kernel_name"
            );
        }

        // Verify Apple7/Apple8/Apple9 routing plans never enable TENSOR_KERNEL_STEM,
        // and therefore `Device::open` skips every `is_tensor_kernel_name` entry.
        for facts in [
            DeviceFacts::stated(Apple7, Metal3),
            DeviceFacts::stated(Apple8, Metal4),
            DeviceFacts::stated(Apple9, Metal4),
        ] {
            let plan = RoutingPlan::resolve(facts).unwrap();
            assert!(
                !plan.runs(super::TENSOR_KERNEL_STEM),
                "{facts:?} must not enable TENSOR_KERNEL_STEM"
            );
        }
        let apple10_plan = RoutingPlan::resolve(DeviceFacts::stated(Apple10, Metal4)).unwrap();
        assert!(apple10_plan.runs(super::TENSOR_KERNEL_STEM));

        // On an actual GPU host, opening a Device with ALL universal + tensor kernels
        // must succeed with zero `GpuError::MissingKernel` errors.
        let mut all_new: Vec<&'static str> = Vec::new();
        all_new.extend_from_slice(MXFP4_KERNELS);
        all_new.extend_from_slice(MXFP4_TENSOR_KERNELS);
        all_new.extend_from_slice(super::MOE_Q3_SINGLE_KERNELS);
        all_new.extend_from_slice(super::MOE_Q3_SINGLE_TENSOR_KERNELS);
        all_new.extend_from_slice(GDP_KERNELS);
        all_new.extend_from_slice(WIDE_RESIDUAL_KERNELS);
        all_new.extend_from_slice(DSA_INDEXER_KERNELS);
        all_new.extend_from_slice(DSA_MQA_PAGED_KERNELS);
        all_new.extend_from_slice(super::PAGED_GQA_SPARSE_TENSOR_KERNELS);
        if let Ok(dev) = Device::open(&all_new) {
            for &k in MXFP4_KERNELS
                .iter()
                .chain(super::MOE_Q3_SINGLE_KERNELS.iter())
                .chain(GDP_KERNELS.iter())
                .chain(WIDE_RESIDUAL_KERNELS.iter())
                .chain(DSA_INDEXER_KERNELS.iter())
                .chain(DSA_MQA_PAGED_KERNELS.iter())
            {
                assert!(
                    dev.max_threads_per_threadgroup(k).is_some(),
                    "universal kernel {k:?} missing compiled pipeline on open Device"
                );
            }
            if dev.routing().runs(super::TENSOR_KERNEL_STEM) {
                for &k in MXFP4_TENSOR_KERNELS
                    .iter()
                    .chain(super::MOE_Q3_SINGLE_TENSOR_KERNELS.iter())
                    .chain(super::PAGED_GQA_SPARSE_TENSOR_KERNELS.iter())
                {
                    assert!(
                        dev.max_threads_per_threadgroup(k).is_some(),
                        "Apple10 tensor kernel {k:?} missing compiled pipeline on open Device"
                    );
                }
                assert!(
                    dev.supports_paged_gqa_sparse_tensor(),
                    "Apple10 Device must report supports_paged_gqa_sparse_tensor() == true"
                );
            }
        }
    }
}
