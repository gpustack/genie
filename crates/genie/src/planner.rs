//! Hardware-aware automatic runtime configuration planner (`genie plan` and
//! smart defaults for `genie serve` / `start` / `attach`).
//!
//! Solves `(context, kv_format, activation_format, cached_state_format,
//! concurrency, expert_streaming)` jointly from physical host UMA headroom,
//! GPU family capabilities, and exact per-architecture model memory geometry —
//! both for local checkpoints and remote Hugging Face repos (without
//! downloading weight blobs).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use engine::{ActivationFormat, CachedStateFormat};
use joint_schema::{
    detect_joint_head, joint_head_weights_size_bytes, JointHeadDetection, JOINT_HEAD_CONFIG_FILE,
    JOINT_HEAD_WEIGHTS_FILE,
};
use metal::identity::GpuFamily;
use metal::kv_pool::KvFormat;
use serde_json::{json, Value};
use server::engine::ModelKind;

use crate::hub::{self, HfRepoSpec, RemoteModelMetadata, RemoteRepoFile};

/// Default subdirectory inside `--model` probed for a bundled DFlash2 drafter.
pub(crate) const MODEL_SPECULATOR_SUBDIR: &str = "speculator";
/// Upstream subdirectory inside `--model` probed for a bundled DFlash2 drafter.
pub(crate) const MODEL_DFLASH2_SUBDIR: &str = "dflash2";
/// Default subdirectory inside a `Hy4-flash` `--model` probed for a bundled `DFly2` drafter.
pub(crate) const HY4_DFLY_SUBDIR: &str = "dfly";

/// Discovered local bundled speculative drafter directory and its validated weight size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BundledSpeculator {
    pub dir: PathBuf,
    pub label: String,
    pub bytes: u64,
}

/// 1 MiB in bytes.
const MIB: u64 = 1024 * 1024;
/// 1 GiB in bytes.
const GIB: u64 = 1024 * 1024 * 1024;

/// Context alignment granularity (1024 tokens).
pub const PLANNER_CONTEXT_ALIGN: usize = 1024;

/// Default target context (`256K` tokens) for generative models when a model's
/// `config.json` does not declare `max_position_embeddings` / `model_max_length`
/// (or declares a larger upper bound such as `1M`).
pub const DEFAULT_TARGET_CONTEXT: usize = 262_144;

/// Default target context (`64K` tokens) for non-autoregressive decision models
/// (matching the SystemOne/Jev per-request default window while avoiding
/// multi-gigabyte KV over-allocation; explicit `--context` still scales up to
/// `max_position_embeddings`).
pub const DEFAULT_DECISION_TARGET_CONTEXT: usize = 65_536;

/// Upper bound on displayed configurable context in the capacity matrix (`1M`).
const MAX_MATRIX_CONTEXT_CAP: usize = 1_048_576;

/// Runtime scratch reserve in bytes (`512 MiB`).
const SCRATCH_RESERVE_BYTES: u64 = 512 * MIB;

/// Default prefix-cache page size (tokens) used for minimum-prefix budgeting.
const DEFAULT_PAGE_SIZE: usize = 32;

/// Concurrency ladder tried from highest to lowest within each precision tier.
const CONCURRENCY_LADDER: &[usize] = &[8, 4, 2, 1];

/// Matrix concurrency columns shown by `genie plan`.
const MATRIX_CONCURRENCIES: &[usize] = &[1, 2, 4, 8];

/// Subcommand mode controlling the KV pool multiplier (`1` for single-request
/// `generate`, `2` for `serve` without prefix cache, `3` for `serve` with
/// prefix cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerMode {
    Generate,
    Serve,
}

/// Physical Apple Silicon host capabilities used by the planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostProfile {
    pub chip_name: String,
    pub gpu_family_label: String,
    pub supports_tensor_ops: bool,
    pub total_uma_bytes: u64,
    pub working_set_bytes: u64,
}

impl HostProfile {
    /// Probe the current Apple Silicon host without compiling any Metal pipelines.
    pub fn probe_current() -> Self {
        let total_uma_bytes = metal::os::total_memory_bytes().unwrap_or(0);
        let fallback_ws = ((u128::from(total_uma_bytes) * 3) / 4) as u64;
        match metal::nn::Device::open(&[]) {
            Ok(device) => {
                let arch = device.architecture();
                let metal_ver = device.metal_version();
                let supports_tensor_ops =
                    arch == Some(GpuFamily::Apple10) && metal_ver == Some(GpuFamily::Metal4);
                let gpu_family_label = match (arch, metal_ver) {
                    (Some(a), Some(m)) => format!("{}, {}", a.name(), m.name()),
                    (Some(a), None) => a.name().to_string(),
                    (None, Some(m)) => m.name().to_string(),
                    (None, None) => "apple-silicon".to_string(),
                };
                Self {
                    chip_name: device.name(),
                    gpu_family_label,
                    supports_tensor_ops,
                    total_uma_bytes,
                    working_set_bytes: device.recommended_max_working_set_bytes().max(1),
                }
            }
            Err(_) => Self {
                chip_name: "Apple Silicon".to_string(),
                gpu_family_label: "unknown".to_string(),
                supports_tensor_ops: false,
                total_uma_bytes,
                working_set_bytes: fallback_ws,
            },
        }
    }

    /// Metal working set bounded to at most 75% of total UMA.
    pub fn usable_uma_bytes(&self) -> u64 {
        let three_quarters = ((u128::from(self.total_uma_bytes) * 3) / 4) as u64;
        if self.total_uma_bytes == 0 {
            self.working_set_bytes
        } else if self.working_set_bytes == 0 {
            three_quarters
        } else {
            self.working_set_bytes.min(three_quarters)
        }
    }

    /// Explicit OS and concurrent desktop-application memory reserve (`max(10% UMA, 2 GiB)`),
    /// stacked on top of the 25% outside `usable_uma_bytes` so at least 35% of
    /// total UMA stays free for macOS, IDEs, browsers, and other workloads.
    pub fn os_reserve_bytes(&self) -> u64 {
        (self.total_uma_bytes / 10).max(2 * GIB)
    }

    /// Maximum total GPU/UMA memory the planner will allocate to Genie
    /// (excluding runtime scratch reserve).
    pub fn safe_budget_bytes(&self) -> u64 {
        self.usable_uma_bytes()
            .saturating_sub(self.os_reserve_bytes())
            .saturating_sub(SCRATCH_RESERVE_BYTES)
    }

    /// Total memory guaranteed to remain reserved for macOS and other applications.
    pub fn reserved_for_system_bytes(&self) -> u64 {
        self.total_uma_bytes
            .saturating_sub(self.safe_budget_bytes())
    }
}

/// Supported Genie model architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    Qwen4Moe,
    Qwen35,
    Inkling2Loop,
    Hy4Flash,
    MiniCpm5Moe,
    CloverMoe,
    CohereAsrV2,
    MuseGlimmer,
}

impl ModelArchitecture {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Moe => "qwen4_moe",
            Self::Qwen35 => "qwen3_5",
            Self::Inkling2Loop => "inkling2_loop",
            Self::Hy4Flash => "hy_v4_flash",
            Self::MiniCpm5Moe => "minicpm5_moe",
            Self::CloverMoe => "clover_moe",
            Self::CohereAsrV2 => "cohere_asr_v2",
            Self::MuseGlimmer => "muse_glimmer",
        }
    }

    pub fn supports_int8_kv(self) -> bool {
        !matches!(self, Self::Hy4Flash | Self::CohereAsrV2)
    }

    pub fn has_gdn_cached_state(self) -> bool {
        matches!(self, Self::Qwen4Moe | Self::Qwen35 | Self::CloverMoe)
    }

    pub fn supports_expert_streaming(self) -> bool {
        matches!(self, Self::Inkling2Loop | Self::Hy4Flash | Self::CloverMoe)
    }
}

/// Architecture-exact memory geometry extracted from either a local directory
/// or lightweight remote Hugging Face metadata (without downloading weights).
#[derive(Debug, Clone)]
pub struct ModelProfile {
    pub source_label: String,
    pub is_remote: bool,
    pub kind: ModelKind,
    pub architecture: ModelArchitecture,
    pub quant_label: String,
    pub max_position_embeddings: usize,
    pub full_attention_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Fixed per-token KV bytes override for architectures whose KV layout is
    /// not `2 * layers * kv_heads * head_dim * elem_bytes` (e.g. `hy_v4_flash` DSA).
    pub fixed_kv_bytes_per_token: Option<u64>,
    pub gdn_layers: usize,
    pub gdn_state_bytes_per_layer_bf16: u64,
    pub gdn_state_bytes_per_layer_int8: u64,
    /// Per-lane self-speculative staging buffers (`clover_moe` deferred GDN staging
    /// + GPU response penalty count table; `0` for non-Clover architectures).
    pub self_spec_staging_bytes_per_lane: u64,
    /// GPU-resident model weights (excluding disk-backed PLE / NVMe Engrams,
    /// including `joint_head_weight_bytes` when `kind == ModelKind::Decision`).
    pub resident_weight_bytes: u64,
    /// Verbatim BF16 `joint_head.safetensors` bytes for `ModelKind::Decision` checkpoints.
    pub joint_head_weight_bytes: u64,
    /// Disk-backed weights streamed on demand (Qwen4 PLE or Hy4 NVMe Engrams).
    pub disk_backed_weight_bytes: u64,
    pub disk_backed_label: Option<&'static str>,
    /// Optional MoE split for streamable architectures (`inkling2_loop`, `hy_v4_flash`).
    pub non_expert_weight_bytes: Option<u64>,
    pub routed_expert_weight_bytes: Option<u64>,
    pub bundled_speculator_bytes: u64,
    pub bundled_speculator_label: Option<String>,
    pub total_download_bytes: u64,
    /// Per-chunk FastConformer encoder, alignment, and decoder self/cross-KV workspace bytes
    /// (`0` for non-ASR models).
    pub asr_per_chunk_workspace_bytes: u64,
    /// Fixed single-stream ASR decoder scratch bytes (`0` for non-ASR models;
    /// self-KV and cross-KV scale per chunk in `asr_per_chunk_workspace_bytes`).
    pub asr_per_stream_decoder_bytes: u64,
}

impl ModelProfile {
    /// Default target context for the planner: capped at `64K` (`65_536`) for
    /// [`ModelKind::Decision`] models, `DEFAULT_MAX_LENGTH` (`512`) for
    /// [`ModelKind::Transcription`] models, and `256K` (`262_144`) for generative
    /// models (or the model's declared `max_position_embeddings` when smaller).
    pub fn default_target_context(&self) -> usize {
        match self.kind {
            ModelKind::Transcription => {
                if self.max_position_embeddings > 0 {
                    self.max_position_embeddings
                } else {
                    cohere_asr_v2::DEFAULT_MAX_LENGTH
                }
            }
            ModelKind::Decision | ModelKind::Generation => {
                let cap = if self.kind == ModelKind::Decision {
                    DEFAULT_DECISION_TARGET_CONTEXT
                } else {
                    DEFAULT_TARGET_CONTEXT
                };
                let raw = if self.max_position_embeddings == 0 {
                    cap
                } else {
                    self.max_position_embeddings.min(cap)
                };
                if raw < PLANNER_CONTEXT_ALIGN {
                    raw.max(1)
                } else {
                    (raw / PLANNER_CONTEXT_ALIGN) * PLANNER_CONTEXT_ALIGN
                }
            }
        }
    }

    /// Maximum configurable context supported by the model architecture
    /// (capped at 1M for capacity matrix reporting).
    pub fn max_configurable_context(&self) -> usize {
        let raw = if self.max_position_embeddings == 0 {
            DEFAULT_TARGET_CONTEXT
        } else {
            self.max_position_embeddings.min(MAX_MATRIX_CONTEXT_CAP)
        };
        if raw < PLANNER_CONTEXT_ALIGN {
            raw.max(1)
        } else {
            (raw / PLANNER_CONTEXT_ALIGN) * PLANNER_CONTEXT_ALIGN
        }
    }

    /// Exact full-attention KV bytes per token for a given `kv_format`.
    pub fn kv_bytes_per_token(&self, kv_format: KvFormat) -> u64 {
        if let Some(fixed) = self.fixed_kv_bytes_per_token {
            return fixed;
        }
        let elem = kv_format.element_bytes() as u64;
        let base = (self.full_attention_layers as u64)
            .saturating_mul(2)
            .saturating_mul(self.kv_heads as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(elem);
        if kv_format == KvFormat::Int8 && self.full_attention_layers > 0 {
            // Per-head (k_scale, v_scale) float2 pairs = 8 bytes per head per layer.
            let scale_bytes = (self.full_attention_layers as u64)
                .saturating_mul(self.kv_heads as u64)
                .saturating_mul(8);
            base.saturating_add(scale_bytes)
        } else {
            base
        }
    }

    /// Per-layer recurrent/SWA state bytes per concurrent lane.
    pub fn state_bytes_per_layer(&self, kv_format: KvFormat) -> u64 {
        if kv_format == KvFormat::Int8 {
            self.gdn_state_bytes_per_layer_int8
        } else {
            self.gdn_state_bytes_per_layer_bf16
        }
    }

    /// Inspect a local checkpoint directory.
    pub fn from_local_dir(model_dir: &Path) -> Result<Self, String> {
        let config_path = model_dir.join("config.json");
        let config_json = std::fs::read_to_string(&config_path)
            .map_err(|err| format!("cannot read '{}': {err}", config_path.display()))?;
        let parsed: Value = serde_json::from_str(&config_json)
            .map_err(|err| format!("invalid JSON in '{}': {err}", config_path.display()))?;
        let arch = detect_architecture(&parsed)?;
        let quant_label = detect_quant_label(&parsed);

        let (kind, joint_head_weight_bytes) = if arch == ModelArchitecture::CohereAsrV2 {
            (ModelKind::Transcription, 0u64)
        } else {
            match detect_joint_head(model_dir) {
                Ok(JointHeadDetection::Absent) => (ModelKind::Generation, 0u64),
                Ok(JointHeadDetection::Present(head_cfg)) => {
                    head_cfg
                        .validate_against_backbone_config(&parsed)
                        .map_err(|err| format!("invalid Clef decision checkpoint: {err}"))?;
                    let head_bytes = joint_head_weights_size_bytes(model_dir).ok_or_else(|| {
                        format!(
                            "cannot stat '{}' in '{}'",
                            joint_schema::JOINT_HEAD_WEIGHTS_FILE,
                            model_dir.display()
                        )
                    })?;
                    (ModelKind::Decision, head_bytes)
                }
                Ok(JointHeadDetection::Incomplete(reason)) => {
                    return Err(format!("incomplete Clef decision checkpoint: {reason}"));
                }
                Err(err) => {
                    return Err(format!("invalid Clef decision head: {err}"));
                }
            }
        };

        let top_safetensors = local_safetensors_bytes_for_arch(model_dir, arch);
        let (bundled_spec_bytes, bundled_spec_label) =
            if matches!(kind, ModelKind::Decision | ModelKind::Transcription) {
                (0u64, None)
            } else {
                detect_local_bundled_speculator(model_dir)
            };

        let mut resident_weight_bytes = top_safetensors;
        let mut disk_backed_weight_bytes = 0u64;
        let mut disk_backed_label = None;
        let mut non_expert_weight_bytes = None;
        let mut routed_expert_weight_bytes = None;
        let mut asr_per_chunk_workspace_bytes = 0u64;
        let mut asr_per_stream_decoder_bytes = 0u64;

        match arch {
            ModelArchitecture::Qwen4Moe => {
                disk_backed_label = Some("PLE (mmap)");
                if let Ok(weights) = qwen4::Qwen4Weights::open(model_dir) {
                    let gpu_bytes = weights.gpu_weight_bytes();
                    let ple_bytes = weights.ple_disk_bytes();
                    resident_weight_bytes = gpu_bytes;
                    disk_backed_weight_bytes = ple_bytes;
                }
            }
            ModelArchitecture::Hy4Flash => {
                disk_backed_label = Some("Engrams (NVMe)");
                let engram_dir = model_dir.join("engrams");
                if engram_dir.is_dir() {
                    disk_backed_weight_bytes = local_safetensors_bytes(&engram_dir);
                }
                if let Ok(cfg) = hy4_flash::Hy4Config::from_json(&config_json) {
                    if let Ok(weights) = hy4_flash::Hy4Weights::open(model_dir) {
                        if let (Ok(index), Ok(total_expert)) = (
                            weights.build_expert_disk_index(&cfg),
                            weights.total_routed_expert_bytes(&cfg),
                        ) {
                            let non_expert = weights
                                .non_expert_weight_bytes_from_index(&index)
                                .saturating_sub(weights.vision_weight_bytes())
                                as u64;
                            let expert = total_expert as u64;
                            resident_weight_bytes = non_expert.saturating_add(expert);
                            non_expert_weight_bytes = Some(non_expert);
                            routed_expert_weight_bytes = Some(expert);
                        }
                    }
                }
            }
            ModelArchitecture::Inkling2Loop => {
                if let Ok(weights) = inkling2::Inkling2Weights::open(model_dir) {
                    if let Ok(index) = weights.build_expert_disk_index() {
                        if let (Ok(total_expert), Ok(non_expert)) = (
                            weights.total_routed_expert_bytes_from_index(&index),
                            weights.non_expert_weight_bytes_from_index(&index),
                        ) {
                            non_expert_weight_bytes = Some(non_expert as u64);
                            routed_expert_weight_bytes = Some(total_expert as u64);
                        }
                    }
                }
            }
            ModelArchitecture::MiniCpm5Moe => {
                if let Ok(cfg) = minicpm5::MiniCpm5Config::load(model_dir) {
                    if let Ok(weights) = minicpm5::MiniCpm5Weights::open(model_dir, cfg) {
                        resident_weight_bytes = weights.total_weight_bytes();
                    }
                }
            }
            ModelArchitecture::CloverMoe => {
                if let Ok(weights) = clover::CloverWeights::open(model_dir) {
                    resident_weight_bytes = weights.gpu_weight_bytes();
                    if let Ok(specs) = weights.moe_stream_specs() {
                        let expert_bytes: u64 =
                            specs.iter().map(|s| s.total_expert_bytes as u64).sum();
                        routed_expert_weight_bytes = Some(expert_bytes);
                        non_expert_weight_bytes =
                            Some(resident_weight_bytes.saturating_sub(expert_bytes));
                    }
                }
            }
            ModelArchitecture::CohereAsrV2 => {
                let planning = cohere_asr_v2::planning_bytes(model_dir)
                    .map_err(|err| format!("cannot inspect cohere_asr_v2 weights: {err}"))?;
                resident_weight_bytes = planning.weight_bytes;
                asr_per_chunk_workspace_bytes = planning.per_chunk_workspace_bytes;
                asr_per_stream_decoder_bytes = planning.per_stream_decoder_bytes;
            }
            ModelArchitecture::Qwen35 | ModelArchitecture::MuseGlimmer => {}
        }

        resident_weight_bytes = resident_weight_bytes.saturating_add(joint_head_weight_bytes);
        let total_download_bytes = top_safetensors
            .saturating_add(joint_head_weight_bytes)
            .saturating_add(if matches!(arch, ModelArchitecture::Hy4Flash) {
                disk_backed_weight_bytes
            } else {
                0
            })
            .saturating_add(bundled_spec_bytes);

        build_profile_from_config(
            model_dir.display().to_string(),
            false,
            kind,
            arch,
            quant_label,
            &config_json,
            &parsed,
            resident_weight_bytes,
            joint_head_weight_bytes,
            disk_backed_weight_bytes,
            disk_backed_label,
            non_expert_weight_bytes,
            routed_expert_weight_bytes,
            bundled_spec_bytes,
            bundled_spec_label,
            total_download_bytes,
            asr_per_chunk_workspace_bytes,
            asr_per_stream_decoder_bytes,
        )
    }

    /// Inspect a remote Hugging Face repository from lightweight metadata
    /// (`config.json` + exact `.safetensors` sizes + optional shard headers),
    /// downloading zero weight blobs.
    pub fn from_remote_metadata(meta: &RemoteModelMetadata) -> Result<Self, String> {
        let parsed: Value = serde_json::from_str(&meta.config_json)
            .map_err(|err| format!("invalid remote config.json for '{}': {err}", meta.spec))?;
        let arch = detect_architecture(&parsed)?;
        let quant_label = detect_quant_label(&parsed);

        let active_top_shards = meta
            .index_json
            .as_deref()
            .and_then(parse_index_referenced_shards);
        let mut top_safetensors = 0u64;
        let mut engram_safetensors = 0u64;
        let mut has_joint_head_config = false;
        let mut joint_head_file_bytes: Option<u64> = None;
        for f in &meta.files {
            if !f.path.contains('/') {
                if f.path == JOINT_HEAD_CONFIG_FILE {
                    has_joint_head_config = true;
                    continue;
                }
                if f.path == JOINT_HEAD_WEIGHTS_FILE {
                    joint_head_file_bytes = Some(f.size_bytes);
                    continue;
                }
            }
            if !f.path.ends_with(".safetensors") {
                continue;
            }
            if !f.path.contains('/') {
                if arch == ModelArchitecture::CohereAsrV2
                    && f.path == cohere_asr_v2::IGNORED_FP8_SCALES_FILENAME
                {
                    continue;
                }
                if active_top_shards
                    .as_ref()
                    .is_none_or(|set| set.contains(&f.path))
                {
                    top_safetensors = top_safetensors.saturating_add(f.size_bytes);
                }
            } else if f.path.starts_with("engrams/") {
                engram_safetensors = engram_safetensors.saturating_add(f.size_bytes);
            }
        }

        let (kind, joint_head_weight_bytes) = if arch == ModelArchitecture::CohereAsrV2 {
            (ModelKind::Transcription, 0u64)
        } else {
            match (has_joint_head_config, joint_head_file_bytes) {
                (false, None) => (ModelKind::Generation, 0u64),
                (true, Some(bytes)) => (ModelKind::Decision, bytes),
                (true, None) => {
                    return Err(format!(
                        "incomplete remote Clef decision checkpoint '{}': found {JOINT_HEAD_CONFIG_FILE} without {JOINT_HEAD_WEIGHTS_FILE}",
                        meta.spec
                    ));
                }
                (false, Some(_)) => {
                    return Err(format!(
                        "incomplete remote Clef decision checkpoint '{}': found {JOINT_HEAD_WEIGHTS_FILE} without {JOINT_HEAD_CONFIG_FILE}",
                        meta.spec
                    ));
                }
            }
        };

        let (bundled_spec_bytes, bundled_spec_label) =
            if matches!(kind, ModelKind::Decision | ModelKind::Transcription) {
                (0u64, None)
            } else {
                detect_remote_bundled_speculator(meta, &parsed, arch)
            };

        let mut resident_weight_bytes = top_safetensors;
        let mut disk_backed_weight_bytes = 0u64;
        let mut disk_backed_label = None;
        let mut non_expert_weight_bytes = None;
        let mut routed_expert_weight_bytes = None;
        let mut asr_per_chunk_workspace_bytes = 0u64;
        let mut asr_per_stream_decoder_bytes = 0u64;

        match arch {
            ModelArchitecture::Qwen4Moe => {
                disk_backed_label = Some("PLE (mmap)");
                let ple_bytes = sum_matching_tensor_bytes(&meta.safetensors_headers, |name| {
                    name.contains(".ple.ple_embedding.ngram_embedding.")
                        || name.contains("ple_embedding")
                        || name.contains("ngram_embedding")
                });
                if ple_bytes > 0 && ple_bytes < top_safetensors {
                    disk_backed_weight_bytes = ple_bytes;
                    resident_weight_bytes = top_safetensors.saturating_sub(ple_bytes);
                }
            }
            ModelArchitecture::Hy4Flash => {
                disk_backed_label = Some("Engrams (NVMe)");
                disk_backed_weight_bytes = engram_safetensors;
            }
            ModelArchitecture::Inkling2Loop => {
                let expert_bytes = sum_matching_tensor_bytes(&meta.safetensors_headers, |name| {
                    name.contains(".experts.") || name.contains("switch_mlp")
                });
                if expert_bytes > 0 && expert_bytes < top_safetensors {
                    routed_expert_weight_bytes = Some(expert_bytes);
                    non_expert_weight_bytes = Some(top_safetensors.saturating_sub(expert_bytes));
                }
            }
            ModelArchitecture::CloverMoe => {
                let header_expert_bytes =
                    sum_matching_tensor_bytes(&meta.safetensors_headers, |name| {
                        name.contains(".mlp.experts.") || name.contains(".switch_mlp.")
                    });
                let expert_bytes =
                    if header_expert_bytes > 0 && header_expert_bytes < top_safetensors {
                        header_expert_bytes
                    } else {
                        estimate_clover_routed_expert_bytes(&meta.config_json, top_safetensors)
                    };
                if expert_bytes > 0 && expert_bytes < top_safetensors {
                    routed_expert_weight_bytes = Some(expert_bytes);
                    non_expert_weight_bytes = Some(top_safetensors.saturating_sub(expert_bytes));
                }
            }
            ModelArchitecture::CohereAsrV2 => {
                let cfg = cohere_asr_v2::CohereAsrV2Config::from_json_str(
                    &meta.config_json,
                    "config.json",
                )
                .map_err(|err| format!("invalid cohere_asr_v2 remote config.json: {err}"))?;
                let enc_d = cfg.encoder_config.hidden_size as u64;
                let aln_h = cfg.alignment_head_config.hidden_size as u64;
                // Account for the 8x pre-tiled `aux_ctc.boundary_head.enc_proj` BF16 table (+7 copies).
                resident_weight_bytes = resident_weight_bytes.saturating_add(
                    7u64.saturating_mul(aln_h)
                        .saturating_mul(enc_d)
                        .saturating_mul(2),
                );
                // On zero-copy quantized shards, tiny decoder sibling projections are stacked
                // into contiguous GPU buffers on load; mirror `CohereAsrV2Weights::planning_bytes`.
                if cfg.quantization.is_some() {
                    let stacked_decoder_bytes = sum_matching_tensor_bytes(
                        &meta.safetensors_headers,
                        cohere_asr_v2::is_stacked_decoder_tensor,
                    );
                    resident_weight_bytes =
                        resident_weight_bytes.saturating_add(stacked_decoder_bytes);
                }
                let fe = cohere_asr_v2::CohereFeatureExtractorConfig::default();
                let max_mel_frames = ((fe.max_audio_clip_s * f64::from(fe.sampling_rate))
                    / (fe.hop_length as f64))
                    .ceil()
                    .max(8.0) as usize;
                let max_mel_t = max_mel_frames.div_ceil(8).saturating_mul(8);
                let max_enc_t = max_mel_t / 8;
                let max_len = cohere_asr_v2::DEFAULT_MAX_LENGTH
                    .min(cfg.decoder_config.max_position_embeddings);
                asr_per_chunk_workspace_bytes =
                    cohere_asr_v2::encoder_workspace_bytes(&cfg, 1, max_mel_t, true, true)
                        .saturating_add(cohere_asr_v2::decoder_per_chunk_workspace_bytes(
                            &cfg, max_enc_t, max_len,
                        ));
                asr_per_stream_decoder_bytes = cohere_asr_v2::decoder_fixed_overhead_bytes(&cfg);
            }
            ModelArchitecture::MiniCpm5Moe
            | ModelArchitecture::Qwen35
            | ModelArchitecture::MuseGlimmer => {}
        }

        resident_weight_bytes = resident_weight_bytes.saturating_add(joint_head_weight_bytes);
        let total_download_bytes = top_safetensors
            .saturating_add(joint_head_weight_bytes)
            .saturating_add(engram_safetensors)
            .saturating_add(bundled_spec_bytes);

        build_profile_from_config(
            format!("hf:{}", meta.spec),
            true,
            kind,
            arch,
            quant_label,
            &meta.config_json,
            &parsed,
            resident_weight_bytes,
            joint_head_weight_bytes,
            disk_backed_weight_bytes,
            disk_backed_label,
            non_expert_weight_bytes,
            routed_expert_weight_bytes,
            bundled_spec_bytes,
            bundled_spec_label,
            total_download_bytes,
            asr_per_chunk_workspace_bytes,
            asr_per_stream_decoder_bytes,
        )
    }

    /// Resolve a Hugging Face spec: uses the local HF cache snapshot when
    /// already downloaded (0 ms, offline-safe), otherwise fetches lightweight
    /// remote metadata without downloading any weights.
    pub fn from_hf_spec(spec: &HfRepoSpec) -> Result<Self, String> {
        if let Some(cached_dir) = hub::resolve_cached_hf_snapshot(spec) {
            let mut profile = Self::from_local_dir(&cached_dir)?;
            profile.source_label = format!("hf:{spec} (cached)");
            return Ok(profile);
        }
        let meta = hub::fetch_remote_repo_metadata_blocking(spec).map_err(|err| err.to_string())?;
        Self::from_remote_metadata(&meta)
    }
}

/// Optional user-specified hard constraints. `None` means "let the planner pick
/// the best value for this host and model".
#[derive(Debug, Clone)]
pub struct PlannerConstraints {
    pub context: Option<usize>,
    pub kv_format: Option<KvFormat>,
    pub activation_format: Option<ActivationFormat>,
    pub cached_state_format: Option<CachedStateFormat>,
    pub concurrency: Option<usize>,
    pub prefix_cache_enabled: bool,
    pub speculative_disabled: bool,
    pub external_drafter_bytes: u64,
    pub lookup_window_tokens: usize,
    pub expert_residency: inkling2::ExpertResidencyPolicy,
    pub mode: PlannerMode,
}

impl Default for PlannerConstraints {
    fn default() -> Self {
        Self {
            context: None,
            kv_format: None,
            activation_format: None,
            cached_state_format: None,
            concurrency: None,
            prefix_cache_enabled: true,
            speculative_disabled: false,
            external_drafter_bytes: 0,
            lookup_window_tokens: 131_072,
            expert_residency: inkling2::ExpertResidencyPolicy::Auto,
            mode: PlannerMode::Serve,
        }
    }
}

/// One cell of the achievable context capacity matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextMatrixCell {
    pub concurrency: usize,
    pub max_context: usize,
    pub estimated_peak_uma_bytes: u64,
    pub hits_target: bool,
}

/// One precision row (`BF16 KV` or `INT8 KV`) of the capacity matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextMatrixRow {
    pub kv_format: KvFormat,
    pub kv_bytes_per_token: u64,
    pub cells: Vec<ContextMatrixCell>,
}

/// Complete resolved runtime plan for a `(HostProfile, ModelProfile, PlannerConstraints)` triple.
#[derive(Debug, Clone)]
pub struct RuntimePlan {
    pub host: HostProfile,
    pub model: ModelProfile,
    pub target_context: usize,
    pub context: usize,
    pub kv_format: KvFormat,
    pub activation_format: ActivationFormat,
    pub cached_state_format: CachedStateFormat,
    pub concurrency: usize,
    pub expert_streaming_expected: bool,
    pub effective_weight_bytes: u64,
    pub drafter_weight_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub prefix_cache_budget_bytes: u64,
    pub estimated_peak_uma_bytes: u64,
    pub remaining_system_uma_bytes: u64,
    pub fits_safe_budget: bool,
    pub hits_target_context: bool,
    pub rationale: Vec<String>,
    pub warning: Option<String>,
    pub context_matrix: Vec<ContextMatrixRow>,
}

/// Pure, deterministic physical solver for Genie's runtime configuration.
pub fn plan_runtime(
    host: &HostProfile,
    model: &ModelProfile,
    constraints: &PlannerConstraints,
) -> RuntimePlan {
    if model.kind == ModelKind::Transcription {
        return plan_asr_runtime(host, model, constraints);
    }
    let is_decision = model.kind == ModelKind::Decision;
    let target_context = constraints
        .context
        .unwrap_or_else(|| model.default_target_context());
    let drafter_weight_bytes = if is_decision || constraints.speculative_disabled {
        0
    } else if constraints.external_drafter_bytes > 0 {
        constraints.external_drafter_bytes
    } else {
        model.bundled_speculator_bytes
    };
    let effective_lookup_window = if is_decision {
        0
    } else {
        constraints.lookup_window_tokens
    };

    let (effective_weight_bytes, expert_streaming_expected) = resolve_effective_weights(
        host,
        model,
        drafter_weight_bytes,
        constraints.expert_residency,
    );

    let safe_budget = host.safe_budget_bytes();
    let weights_total = effective_weight_bytes.saturating_add(drafter_weight_bytes);

    let kv_candidates: Vec<KvFormat> = match constraints.kv_format {
        Some(explicit) => vec![explicit],
        None if model.architecture.supports_int8_kv() => vec![KvFormat::Bf16, KvFormat::Int8],
        None => vec![KvFormat::Bf16],
    };

    let conc_candidates: Vec<usize> = match constraints.concurrency {
        Some(explicit) => vec![explicit.max(1)],
        None if constraints.mode == PlannerMode::Generate => vec![1],
        None => CONCURRENCY_LADDER.to_vec(),
    };

    // Build the quality-preserving candidate list:
    // 1. Prefer BF16 KV + Exact cached state across concurrency ladder (8->4->2->1)
    // 2. For hybrid GDN, try BF16 KV + Int8 cached state across concurrency ladder
    // 3. Step down to Int8 KV (+ Int8 cached state) across concurrency ladder
    let mut tiers: Vec<(KvFormat, CachedStateFormat, ActivationFormat)> = Vec::new();
    for &kv in &kv_candidates {
        let act = constraints.activation_format.unwrap_or_else(|| {
            if host.supports_tensor_ops
                && (kv == KvFormat::Int8 || model.kind == ModelKind::Decision)
            {
                ActivationFormat::Auto
            } else {
                ActivationFormat::Bf16
            }
        });
        let cached_list: Vec<CachedStateFormat> = match constraints.cached_state_format {
            Some(explicit) => vec![explicit],
            None if !model.architecture.has_gdn_cached_state() => {
                vec![if kv == KvFormat::Int8 {
                    CachedStateFormat::Int8
                } else {
                    CachedStateFormat::Exact
                }]
            }
            None if kv == KvFormat::Bf16 => {
                vec![CachedStateFormat::Exact, CachedStateFormat::Int8]
            }
            None => vec![CachedStateFormat::Int8],
        };
        for cached in cached_list {
            tiers.push((kv, cached, act));
        }
    }

    let max_cap = constraints
        .context
        .map_or_else(|| model.max_configurable_context(), |c| c.max(1));

    let mut chosen: Option<(KvFormat, CachedStateFormat, ActivationFormat, usize, usize)> = None;
    let mut fallback: Option<(KvFormat, CachedStateFormat, ActivationFormat, usize, usize)> = None;

    for &(kv, cached, act) in &tiers {
        for &conc in &conc_candidates {
            let max_ctx = max_context_for_config(
                host,
                model,
                effective_weight_bytes,
                drafter_weight_bytes,
                kv,
                cached,
                conc,
                constraints.prefix_cache_enabled,
                constraints.speculative_disabled,
                constraints.mode,
                effective_lookup_window,
                max_cap,
            );
            let effective_ctx = if let Some(explicit_ctx) = constraints.context {
                explicit_ctx
            } else {
                max_ctx.min(target_context)
            };
            let fits_target = max_ctx >= target_context && weights_total <= safe_budget;
            if fits_target && chosen.is_none() {
                chosen = Some((kv, cached, act, conc, effective_ctx));
                break;
            }
            // Track best fallback (highest positive context, breaking ties by higher concurrency).
            if max_ctx > 0 {
                let replace_fallback = match fallback {
                    None => true,
                    Some((_, _, _, prev_c, prev_ctx)) => {
                        max_ctx > prev_ctx || (max_ctx == prev_ctx && conc > prev_c)
                    }
                };
                if replace_fallback {
                    fallback = Some((kv, cached, act, conc, effective_ctx));
                }
            }
        }
        if chosen.is_some() {
            break;
        }
    }

    let min_kv = constraints.kv_format.unwrap_or_else(|| {
        if model.architecture.supports_int8_kv() {
            KvFormat::Int8
        } else {
            KvFormat::Bf16
        }
    });
    let min_cached = constraints.cached_state_format.unwrap_or_else(|| {
        if model.architecture.has_gdn_cached_state() && min_kv == KvFormat::Int8 {
            CachedStateFormat::Int8
        } else {
            CachedStateFormat::Exact
        }
    });
    let min_act = constraints.activation_format.unwrap_or_else(|| {
        if host.supports_tensor_ops
            && (min_kv == KvFormat::Int8 || model.kind == ModelKind::Decision)
        {
            ActivationFormat::Auto
        } else {
            ActivationFormat::Bf16
        }
    });
    let (kv_format, cached_state_format, activation_format, concurrency, context) =
        chosen.or(fallback).unwrap_or((
            min_kv,
            min_cached,
            min_act,
            constraints.concurrency.unwrap_or(1).max(1),
            constraints.context.unwrap_or(PLANNER_CONTEXT_ALIGN).max(1),
        ));

    let kv_bytes_per_token = model.kv_bytes_per_token(kv_format);
    let prefix_cache_budget_bytes = compute_prefix_cache_budget(
        host,
        model,
        effective_weight_bytes,
        drafter_weight_bytes,
        kv_format,
        cached_state_format,
        concurrency,
        context,
        constraints.speculative_disabled,
        constraints.mode,
        effective_lookup_window,
    );
    let estimated_peak_uma_bytes = estimate_peak_uma_bytes(
        model,
        effective_weight_bytes,
        drafter_weight_bytes,
        kv_format,
        cached_state_format,
        concurrency,
        context,
        constraints.prefix_cache_enabled,
        constraints.speculative_disabled,
        constraints.mode,
        effective_lookup_window,
    );
    let fits_safe_budget = estimated_peak_uma_bytes
        <= safe_budget.saturating_add(SCRATCH_RESERVE_BYTES)
        && weights_total <= safe_budget;
    let hits_target_context = context >= target_context && fits_safe_budget;
    let remaining_system_uma_bytes = host
        .total_uma_bytes
        .saturating_sub(estimated_peak_uma_bytes);

    let mut rationale = Vec::new();
    if hits_target_context {
        if kv_format == KvFormat::Bf16 {
            rationale.push(format!(
                "BF16 KV fits target context {} while reserving {} for macOS & other apps",
                format_context_tokens(target_context),
                hub::format_bytes(remaining_system_uma_bytes),
            ));
        } else {
            rationale.push(format!(
                "Stepped down to INT8 KV to hit target context {} within safe UMA budget ({} reserved for macOS)",
                format_context_tokens(target_context),
                hub::format_bytes(host.reserved_for_system_bytes()),
            ));
        }
    } else if weights_total <= safe_budget {
        rationale.push(format!(
            "Tight UMA: stepped down to {} KV, concurrency {} to maximize context at {} (target was {})",
            kv_format,
            concurrency,
            format_context_tokens(context),
            format_context_tokens(target_context),
        ));
    }
    if activation_format == ActivationFormat::Auto && host.supports_tensor_ops {
        rationale
            .push("Selected auto activations (Apple10 Metal 4 TensorOps W4A8 prefill)".to_string());
    }
    if expert_streaming_expected {
        rationale
            .push("Enabled MoE expert streaming so routed experts stay within UMA".to_string());
    }
    if model.architecture == ModelArchitecture::CloverMoe
        && !constraints.speculative_disabled
        && model.kind != ModelKind::Decision
    {
        rationale.push(format!(
            "Budgeted built-in self-speculative staging ({}/lane, zero external drafter weights)",
            hub::format_bytes(model.self_spec_staging_bytes_per_lane),
        ));
    }
    if model.architecture == ModelArchitecture::MuseGlimmer {
        let swa_per_lane =
            (model.gdn_layers as u64).saturating_mul(model.state_bytes_per_layer(kv_format));
        rationale.push(format!(
            "Split KV: {} global NoPE paged layers + {} local SWA rings ({}/lane)",
            model.full_attention_layers,
            model.gdn_layers,
            hub::format_bytes(swa_per_lane),
        ));
    }
    if model.kind == ModelKind::Decision {
        rationale.push(format!(
            "Decision model: budgeted {} BF16 JointSchemaHead weights with zero decode/speculator reserves",
            hub::format_bytes(model.joint_head_weight_bytes),
        ));
    }
    if model.disk_backed_weight_bytes > 0 {
        if let Some(label) = model.disk_backed_label {
            rationale.push(format!(
                "Excluded {} disk-backed {} from GPU UMA budget",
                hub::format_bytes(model.disk_backed_weight_bytes),
                label,
            ));
        }
    }

    let warning = if weights_total > safe_budget {
        let shortfall = weights_total.saturating_sub(safe_budget);
        if model.architecture == ModelArchitecture::MuseGlimmer
            && drafter_weight_bytes > 0
            && effective_weight_bytes <= safe_budget
        {
            Some(format!(
                "Resident weights + drafter ({}) exceed safe UMA budget ({}) by {}; retry with --no-speculative to omit the {} drafter and fit within UMA.",
                hub::format_bytes(weights_total),
                hub::format_bytes(safe_budget),
                hub::format_bytes(shortfall),
                hub::format_bytes(drafter_weight_bytes),
            ))
        } else {
            Some(format!(
                "Resident weights ({}) exceed safe UMA budget ({}) by {}; running this model will pressure macOS memory.",
                hub::format_bytes(weights_total),
                hub::format_bytes(safe_budget),
                hub::format_bytes(shortfall),
            ))
        }
    } else if !fits_safe_budget {
        Some(format!(
            "Requested configuration peaks at {}, exceeding safe UMA budget ({}).",
            hub::format_bytes(estimated_peak_uma_bytes),
            hub::format_bytes(safe_budget.saturating_add(SCRATCH_RESERVE_BYTES)),
        ))
    } else {
        None
    };

    // Build full achievable context matrix across BF16 & INT8 KV × c=1,2,4,8.
    let matrix_kv_formats: &[KvFormat] = if model.architecture.supports_int8_kv() {
        &[KvFormat::Bf16, KvFormat::Int8]
    } else {
        &[KvFormat::Bf16]
    };
    let matrix_cap = model.max_configurable_context();
    let mut context_matrix = Vec::with_capacity(matrix_kv_formats.len());
    for &m_kv in matrix_kv_formats {
        let m_cached = if m_kv == KvFormat::Int8 {
            CachedStateFormat::Int8
        } else {
            CachedStateFormat::Exact
        };
        let mut cells = Vec::with_capacity(MATRIX_CONCURRENCIES.len());
        for &m_conc in MATRIX_CONCURRENCIES {
            let m_ctx = max_context_for_config(
                host,
                model,
                effective_weight_bytes,
                drafter_weight_bytes,
                m_kv,
                m_cached,
                m_conc,
                constraints.prefix_cache_enabled,
                constraints.speculative_disabled,
                constraints.mode,
                effective_lookup_window,
                matrix_cap,
            );
            let m_peak = estimate_peak_uma_bytes(
                model,
                effective_weight_bytes,
                drafter_weight_bytes,
                m_kv,
                m_cached,
                m_conc,
                m_ctx,
                constraints.prefix_cache_enabled,
                constraints.speculative_disabled,
                constraints.mode,
                effective_lookup_window,
            );
            cells.push(ContextMatrixCell {
                concurrency: m_conc,
                max_context: m_ctx,
                estimated_peak_uma_bytes: m_peak,
                hits_target: m_ctx >= target_context && weights_total <= safe_budget,
            });
        }
        context_matrix.push(ContextMatrixRow {
            kv_format: m_kv,
            kv_bytes_per_token: model.kv_bytes_per_token(m_kv),
            cells,
        });
    }

    RuntimePlan {
        host: host.clone(),
        model: model.clone(),
        target_context,
        context,
        kv_format,
        activation_format,
        cached_state_format,
        concurrency,
        expert_streaming_expected,
        effective_weight_bytes,
        drafter_weight_bytes,
        kv_bytes_per_token,
        prefix_cache_budget_bytes,
        estimated_peak_uma_bytes,
        remaining_system_uma_bytes,
        fits_safe_budget,
        hits_target_context,
        rationale,
        warning,
        context_matrix,
    }
}

/// Exact UMA planner for encoder-decoder ASR models (`cohere_asr_v2`).
///
/// Accounts directly for resident weights (excluding `fp8_scales.safetensors`
/// and CPU Mel buffers), batched 35 s FastConformer encoder + alignment
/// scratch (`batch_chunks × per_chunk_workspace_bytes`), and static decoder
/// self-KV + cross-KV (`per_stream_decoder_bytes`), with `prefix_cache_budget = 0`
/// and `lookup_window = 0`.
fn plan_asr_runtime(
    host: &HostProfile,
    model: &ModelProfile,
    constraints: &PlannerConstraints,
) -> RuntimePlan {
    let target_context = constraints
        .context
        .unwrap_or_else(|| model.default_target_context());
    let context = target_context.max(1);
    let safe_budget = host.safe_budget_bytes();
    let effective_weight_bytes = model.resident_weight_bytes;
    let planning = cohere_asr_v2::CohereAsrV2PlanningBytes {
        weight_bytes: effective_weight_bytes,
        per_chunk_workspace_bytes: model.asr_per_chunk_workspace_bytes,
        per_stream_decoder_bytes: model.asr_per_stream_decoder_bytes,
    };

    let requested_conc = constraints.concurrency.unwrap_or(match constraints.mode {
        PlannerMode::Generate => 1,
        PlannerMode::Serve => cohere_asr_v2::DEFAULT_MAX_BATCH_CHUNKS,
    });
    let post_os_uma_budget = safe_budget.saturating_add(SCRATCH_RESERVE_BYTES);
    let max_batch_chunks =
        engine::compute_max_batch_chunks(post_os_uma_budget, planning, requested_conc);
    let concurrency = if let Some(explicit) = constraints.concurrency {
        explicit.max(1)
    } else {
        max_batch_chunks.min(requested_conc).max(1)
    };

    let batch_workspace_bytes =
        (max_batch_chunks as u64).saturating_mul(model.asr_per_chunk_workspace_bytes);
    let decoder_fixed_bytes = model.asr_per_stream_decoder_bytes;
    let estimated_peak_uma_bytes = effective_weight_bytes
        .saturating_add(batch_workspace_bytes)
        .saturating_add(decoder_fixed_bytes);
    let fits_safe_budget =
        estimated_peak_uma_bytes <= post_os_uma_budget && effective_weight_bytes <= safe_budget;
    let remaining_system_uma_bytes = host
        .total_uma_bytes
        .saturating_sub(estimated_peak_uma_bytes);

    let mut rationale = vec![
        format!(
            "ASR encoder-decoder: {} weights + {} batched workspace ({}x 35s chunks) + {} fixed decoder scratch",
            hub::format_bytes(effective_weight_bytes),
            hub::format_bytes(batch_workspace_bytes),
            max_batch_chunks,
            hub::format_bytes(decoder_fixed_bytes),
        ),
        "Prefix cache disabled (prefix_cache_budget = 0) and speculative lookup disabled (lookup_window = 0)".to_string(),
    ];
    if fits_safe_budget {
        rationale.push(format!(
            "Fits comfortably within safe UMA budget (leaves {} for macOS & other apps)",
            hub::format_bytes(remaining_system_uma_bytes),
        ));
    }

    let warning = if effective_weight_bytes > safe_budget {
        let shortfall = effective_weight_bytes.saturating_sub(safe_budget);
        Some(format!(
            "Resident ASR weights ({}) exceed safe UMA budget ({}) by {}; running this model will pressure macOS memory.",
            hub::format_bytes(effective_weight_bytes),
            hub::format_bytes(safe_budget),
            hub::format_bytes(shortfall),
        ))
    } else if !fits_safe_budget {
        Some(format!(
            "Estimated peak ASR UMA ({}) exceeds safe UMA budget ({}).",
            hub::format_bytes(estimated_peak_uma_bytes),
            hub::format_bytes(safe_budget.saturating_add(SCRATCH_RESERVE_BYTES)),
        ))
    } else {
        None
    };

    RuntimePlan {
        host: host.clone(),
        model: model.clone(),
        target_context,
        context,
        kv_format: constraints.kv_format.unwrap_or(KvFormat::Fp32),
        activation_format: constraints
            .activation_format
            .unwrap_or(ActivationFormat::Fp32),
        cached_state_format: CachedStateFormat::Exact,
        concurrency,
        expert_streaming_expected: false,
        effective_weight_bytes,
        drafter_weight_bytes: 0,
        kv_bytes_per_token: 0,
        prefix_cache_budget_bytes: 0,
        estimated_peak_uma_bytes,
        remaining_system_uma_bytes,
        fits_safe_budget,
        hits_target_context: fits_safe_budget,
        rationale,
        warning,
        context_matrix: Vec::new(),
    }
}

/// Format a human-readable `genie plan` dashboard showing host budget, model
/// footprint, recommended settings, achievable context matrix, and copy-ready
/// `genie attach` / `genie start` commands.
pub fn format_plan_report(plan: &RuntimePlan, cli_source_flags: &str) -> String {
    let mut out = String::new();
    let rule = "─".repeat(78);

    out.push_str(&format!(
        "Genie Runtime Plan  •  {} ({})  •  {} UMA\n",
        plan.host.chip_name,
        plan.host.gpu_family_label,
        hub::format_bytes(plan.host.total_uma_bytes),
    ));
    out.push_str(&rule);
    out.push('\n');

    // Host budget block
    out.push_str(&format!(
        "  HOST    Safe budget {}  •  Reserved for macOS/apps {} ({:.0}%)\n",
        hub::format_bytes(plan.host.safe_budget_bytes()),
        hub::format_bytes(plan.host.reserved_for_system_bytes()),
        if plan.host.total_uma_bytes > 0 {
            100.0 * plan.host.reserved_for_system_bytes() as f64 / plan.host.total_uma_bytes as f64
        } else {
            0.0
        },
    ));

    // Model footprint block
    let disk_note = match (
        plan.model.disk_backed_weight_bytes,
        plan.model.disk_backed_label,
    ) {
        (b, Some(lbl)) if b > 0 => format!(" + {} {lbl}", hub::format_bytes(b)),
        _ => String::new(),
    };
    let spec_note = if plan.drafter_weight_bytes > 0 {
        let label = plan
            .model
            .bundled_speculator_label
            .as_deref()
            .unwrap_or("speculator");
        format!(
            " + {} {label}",
            hub::format_bytes(plan.drafter_weight_bytes)
        )
    } else {
        String::new()
    };
    let head_note = if plan.model.joint_head_weight_bytes > 0 {
        format!(
            " (incl. {} joint_head)",
            hub::format_bytes(plan.model.joint_head_weight_bytes)
        )
    } else {
        String::new()
    };
    out.push_str(&format!(
        "  MODEL   {}  [{} · {} · {}]\n",
        plan.model.source_label,
        plan.model.architecture.as_str(),
        plan.model.quant_label,
        plan.model.kind.as_str(),
    ));
    out.push_str(&format!(
        "          GPU resident {}{}{}{}  •  Target ctx {} (model max {})\n",
        hub::format_bytes(plan.effective_weight_bytes),
        head_note,
        spec_note,
        disk_note,
        format_context_tokens(plan.target_context),
        if plan.model.max_position_embeddings > 0 {
            format_context_tokens(plan.model.max_position_embeddings)
        } else {
            "undeclared".to_string()
        },
    ));
    if plan.model.is_remote && plan.model.total_download_bytes > 0 {
        out.push_str(&format!(
            "          Download size {} (metadata fetched without downloading weights)\n",
            hub::format_bytes(plan.model.total_download_bytes),
        ));
    }

    if let Some(ref warn) = plan.warning {
        out.push_str(&format!("\n  WARNING {warn}\n"));
    }

    // Recommended config block
    out.push_str("\n  RECOMMENDED CONFIGURATION\n");
    if plan.model.kind == ModelKind::Transcription {
        out.push_str(&format!(
            "    decoder max-length  : {} tokens\n",
            plan.context,
        ));
        out.push_str(&format!(
            "    concurrency         : {} (multi-chunk encoder batching)\n",
            plan.concurrency
        ));
        out.push_str(&format!(
            "    encoder scratch     : {} / 35s chunk\n",
            hub::format_bytes(plan.model.asr_per_chunk_workspace_bytes),
        ));
        out.push_str(&format!(
            "    decoder scratch     : {} (fixed FP32; self/cross-KV in per-chunk workspace)\n",
            hub::format_bytes(plan.model.asr_per_stream_decoder_bytes),
        ));
        out.push_str(&format!(
            "    prefix-cache hot    : {}\n",
            hub::format_bytes(plan.prefix_cache_budget_bytes),
        ));
        out.push_str(&format!(
            "    est. peak UMA       : {}  (leaves {} free for macOS/apps)\n",
            hub::format_bytes(plan.estimated_peak_uma_bytes),
            hub::format_bytes(plan.remaining_system_uma_bytes),
        ));
        for line in &plan.rationale {
            out.push_str(&format!("    • {line}\n"));
        }

        out.push_str("\n  READY COMMANDS\n");
        out.push_str(&format!(
            "    genie transcribe {cli_source_flags} <audio-file>\n"
        ));
        out.push_str(&format!(
            "    genie attach --served-model-name <name> {cli_source_flags} --concurrency {}\n",
            plan.concurrency
        ));
        out.push_str(&format!(
            "    genie start {cli_source_flags} --concurrency {}\n",
            plan.concurrency
        ));
        out.push_str(&rule);
        out.push('\n');
        return out;
    }

    out.push_str(&format!(
        "    context             : {} ({} tokens)\n",
        format_context_tokens(plan.context),
        plan.context,
    ));
    out.push_str(&format!(
        "    kv-format           : {} ({:.1} KiB/tok)\n",
        plan.kv_format,
        plan.kv_bytes_per_token as f64 / 1024.0,
    ));
    out.push_str(&format!(
        "    activation-format   : {}\n",
        plan.activation_format,
    ));
    if plan.model.architecture.has_gdn_cached_state() {
        out.push_str(&format!(
            "    cached-state-format : {}\n",
            plan.cached_state_format,
        ));
    }
    out.push_str(&format!("    concurrency         : {}\n", plan.concurrency));
    out.push_str(&format!(
        "    prefix-cache hot    : {}\n",
        hub::format_bytes(plan.prefix_cache_budget_bytes),
    ));
    out.push_str(&format!(
        "    est. peak UMA       : {}  (leaves {} free for macOS/apps)\n",
        hub::format_bytes(plan.estimated_peak_uma_bytes),
        hub::format_bytes(plan.remaining_system_uma_bytes),
    ));
    for line in &plan.rationale {
        out.push_str(&format!("    • {line}\n"));
    }

    // Achievable context matrix
    out.push_str("\n  MAX CONFIGURABLE CONTEXT (within safe UMA budget)\n");
    out.push_str(&format!(
        "    {:<10} {:>10}   {:>10}   {:>10}   {:>10}   {:>10}\n",
        "KV FORMAT", "KV/TOK", "c=1", "c=2", "c=4", "c=8"
    ));
    for row in &plan.context_matrix {
        let mut cols = Vec::with_capacity(row.cells.len());
        for cell in &row.cells {
            if cell.max_context == 0 {
                cols.push("n/a".to_string());
            } else {
                cols.push(format_context_tokens(cell.max_context));
            }
        }
        while cols.len() < 4 {
            cols.push("-".to_string());
        }
        out.push_str(&format!(
            "    {:<10} {:>8.1}KiB  {:>10}   {:>10}   {:>10}   {:>10}\n",
            row.kv_format.to_string(),
            row.kv_bytes_per_token as f64 / 1024.0,
            cols[0],
            cols[1],
            cols[2],
            cols[3],
        ));
    }

    // Copy-ready commands
    let mut flags = format!(
        "--context {} --kv-format {} --activation-format {} --concurrency {}",
        plan.context, plan.kv_format, plan.activation_format, plan.concurrency
    );
    if plan.model.architecture.has_gdn_cached_state() {
        flags.push_str(&format!(
            " --cached-state-format {}",
            plan.cached_state_format
        ));
    }
    out.push_str("\n  READY COMMANDS (or omit tuning flags to auto-apply on startup)\n");
    out.push_str(&format!(
        "    genie attach --served-model-name <name> {cli_source_flags} {flags}\n"
    ));
    out.push_str(&format!("    genie start {cli_source_flags} {flags}\n"));
    out.push_str(&rule);
    out.push('\n');
    out
}

/// Format structured JSON output for `genie plan --json`.
pub fn format_plan_json(plan: &RuntimePlan) -> String {
    let matrix: Vec<Value> = plan
        .context_matrix
        .iter()
        .map(|row| {
            let cells: Vec<Value> = row
                .cells
                .iter()
                .map(|c| {
                    json!({
                        "concurrency": c.concurrency,
                        "max_context": c.max_context,
                        "estimated_peak_uma_bytes": c.estimated_peak_uma_bytes,
                        "hits_target": c.hits_target,
                    })
                })
                .collect();
            json!({
                "kv_format": row.kv_format.to_string(),
                "kv_bytes_per_token": row.kv_bytes_per_token,
                "cells": cells,
            })
        })
        .collect();
    let payload = json!({
        "host": {
            "chip_name": plan.host.chip_name,
            "gpu_family": plan.host.gpu_family_label,
            "supports_tensor_ops": plan.host.supports_tensor_ops,
            "total_uma_bytes": plan.host.total_uma_bytes,
            "working_set_bytes": plan.host.working_set_bytes,
            "safe_budget_bytes": plan.host.safe_budget_bytes(),
            "reserved_for_system_bytes": plan.host.reserved_for_system_bytes(),
        },
        "model": {
            "source": plan.model.source_label,
            "is_remote": plan.model.is_remote,
            "kind": plan.model.kind.as_str(),
            "architecture": plan.model.architecture.as_str(),
            "quant": plan.model.quant_label,
            "max_position_embeddings": plan.model.max_position_embeddings,
            "resident_weight_bytes": plan.effective_weight_bytes,
            "joint_head_weight_bytes": plan.model.joint_head_weight_bytes,
            "disk_backed_weight_bytes": plan.model.disk_backed_weight_bytes,
            "drafter_weight_bytes": plan.drafter_weight_bytes,
            "total_download_bytes": plan.model.total_download_bytes,
        },
        "recommended": {
            "target_context": plan.target_context,
            "context": plan.context,
            "kv_format": plan.kv_format.to_string(),
            "activation_format": plan.activation_format.to_string(),
            "cached_state_format": plan.cached_state_format.to_string(),
            "concurrency": plan.concurrency,
            "expert_streaming": plan.expert_streaming_expected,
            "kv_bytes_per_token": plan.kv_bytes_per_token,
            "prefix_cache_budget_bytes": plan.prefix_cache_budget_bytes,
            "estimated_peak_uma_bytes": plan.estimated_peak_uma_bytes,
            "remaining_system_uma_bytes": plan.remaining_system_uma_bytes,
            "fits_safe_budget": plan.fits_safe_budget,
            "hits_target_context": plan.hits_target_context,
            "rationale": plan.rationale,
            "warning": plan.warning,
        },
        "context_matrix": matrix,
    });
    serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string())
}

/// Format token counts compactly (`262144` -> `"256k"`, `131072` -> `"128k"`).
pub fn format_context_tokens(tokens: usize) -> String {
    if tokens >= 1_048_576 && tokens.is_multiple_of(1_048_576) {
        format!("{}M", tokens / 1_048_576)
    } else if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}k", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

// ---------------------------------------------------------------------------
// Internal physics & geometry helpers
// ---------------------------------------------------------------------------

fn pool_factor(kind: ModelKind, mode: PlannerMode, prefix_cache_enabled: bool) -> u64 {
    if kind == ModelKind::Decision {
        // Non-autoregressive decision models execute one GPU prefill at a time
        // (zero decode-token reserve): 1x active KV + 1x hot prefix cache.
        return if prefix_cache_enabled { 2 } else { 1 };
    }
    match (mode, prefix_cache_enabled) {
        (PlannerMode::Generate, _) => 1,
        (PlannerMode::Serve, false) => 2,
        (PlannerMode::Serve, true) => 3,
    }
}

fn live_state_lanes(kind: ModelKind, concurrency: usize) -> u64 {
    if kind == ModelKind::Decision {
        1
    } else {
        concurrency as u64
    }
}

fn lookup_index_bytes(lookup_window_tokens: usize, concurrency: usize, context: usize) -> u64 {
    if lookup_window_tokens == 0 || concurrency == 0 || context == 0 {
        return 0;
    }
    let effective = lookup_window_tokens.min(context);
    let per_slot = spec::LookupIndex::max_estimated_bytes_for_window(effective) as u64;
    (concurrency as u64).saturating_mul(per_slot)
}

fn self_spec_staging_bytes(
    model: &ModelProfile,
    concurrency: usize,
    speculative_disabled: bool,
) -> u64 {
    if speculative_disabled
        || model.kind == ModelKind::Decision
        || model.self_spec_staging_bytes_per_lane == 0
    {
        0
    } else {
        live_state_lanes(model.kind, concurrency)
            .saturating_mul(model.self_spec_staging_bytes_per_lane)
    }
}

fn cached_gdn_snapshot_bytes(model: &ModelProfile, cached_state_format: CachedStateFormat) -> u64 {
    if !model.architecture.has_gdn_cached_state() || model.gdn_layers == 0 {
        return 0;
    }
    let live_per_lane =
        (model.gdn_layers as u64).saturating_mul(model.gdn_state_bytes_per_layer_bf16);
    match (model.architecture, cached_state_format) {
        // Clover stores ExactF32 snapshots at 1.0x FP32 (vs 0.5x BF16 on Qwen) and
        // Int8B32 snapshots at ~0.30x (FP32 conv + block-32 INT8 + BF16 scale SSM).
        (ModelArchitecture::CloverMoe, CachedStateFormat::Exact) => live_per_lane,
        (ModelArchitecture::CloverMoe, CachedStateFormat::Int8) => {
            live_per_lane.saturating_mul(3) / 10
        }
        (_, CachedStateFormat::Exact) => live_per_lane / 2,
        (_, CachedStateFormat::Int8) => live_per_lane / 4,
    }
}

fn gdn_cache_overhead_bytes(
    model: &ModelProfile,
    cached_state_format: CachedStateFormat,
    prefix_cache_enabled: bool,
    concurrency: usize,
) -> u64 {
    if !prefix_cache_enabled || !model.architecture.has_gdn_cached_state() || model.gdn_layers == 0
    {
        return 0;
    }
    cached_gdn_snapshot_bytes(model, cached_state_format).saturating_mul(concurrency.max(1) as u64)
}

fn resolve_effective_weights(
    host: &HostProfile,
    model: &ModelProfile,
    drafter_weight_bytes: u64,
    residency: inkling2::ExpertResidencyPolicy,
) -> (u64, bool) {
    if !model.architecture.supports_expert_streaming() {
        return (model.resident_weight_bytes, false);
    }
    let (Some(non_expert), Some(routed_expert)) = (
        model.non_expert_weight_bytes,
        model.routed_expert_weight_bytes,
    ) else {
        return (model.resident_weight_bytes, false);
    };
    let full = non_expert.saturating_add(routed_expert);
    let safe_budget = host.safe_budget_bytes();
    let keep_resident = match residency {
        inkling2::ExpertResidencyPolicy::ForceResident => true,
        inkling2::ExpertResidencyPolicy::CappedBytes(cap) => (cap as u64) >= routed_expert,
        inkling2::ExpertResidencyPolicy::Auto => {
            full.saturating_add(drafter_weight_bytes)
                .saturating_add(4 * GIB)
                <= safe_budget
        }
    };
    if keep_resident {
        (full, false)
    } else {
        // Streaming holds non-expert weights + active expert LRU cache in UMA.
        let cache_cap = match residency {
            inkling2::ExpertResidencyPolicy::CappedBytes(cap) => cap as u64,
            _ => safe_budget
                .saturating_sub(non_expert)
                .saturating_sub(drafter_weight_bytes)
                .saturating_sub(4 * GIB)
                .min(routed_expert / 2)
                .max(GIB),
        };
        (
            non_expert.saturating_add(cache_cap.min(routed_expert)),
            true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn max_context_for_config(
    host: &HostProfile,
    model: &ModelProfile,
    effective_weight_bytes: u64,
    drafter_weight_bytes: u64,
    kv_format: KvFormat,
    cached_state_format: CachedStateFormat,
    concurrency: usize,
    prefix_cache_enabled: bool,
    speculative_disabled: bool,
    mode: PlannerMode,
    lookup_window_tokens: usize,
    cap: usize,
) -> usize {
    let safe_budget = host.safe_budget_bytes();
    let live_state_bytes = live_state_lanes(model.kind, concurrency)
        .saturating_mul(model.gdn_layers as u64)
        .saturating_mul(model.state_bytes_per_layer(kv_format));
    let lane_spec_staging = self_spec_staging_bytes(model, concurrency, speculative_disabled);
    let cached_gdn_bytes = gdn_cache_overhead_bytes(
        model,
        cached_state_format,
        prefix_cache_enabled,
        concurrency,
    );
    let fixed_bytes = effective_weight_bytes
        .saturating_add(drafter_weight_bytes)
        .saturating_add(live_state_bytes)
        .saturating_add(lane_spec_staging)
        .saturating_add(cached_gdn_bytes);
    if fixed_bytes >= safe_budget {
        return 0;
    }
    let remaining = safe_budget - fixed_bytes;
    let kv_per_tok = model.kv_bytes_per_token(kv_format);
    if model.full_attention_layers == 0 || kv_per_tok == 0 {
        return if cap < PLANNER_CONTEXT_ALIGN {
            cap.max(1)
        } else {
            (cap / PLANNER_CONTEXT_ALIGN) * PLANNER_CONTEXT_ALIGN
        };
    }
    if cap < PLANNER_CONTEXT_ALIGN {
        let needed = lookup_index_bytes(lookup_window_tokens, concurrency, cap)
            .saturating_add((cap as u64).saturating_mul(kv_per_tok));
        return if needed <= remaining { cap } else { 0 };
    }

    let denom = kv_per_tok
        .saturating_mul(pool_factor(model.kind, mode, prefix_cache_enabled))
        .max(1);
    let max_steps = (cap / PLANNER_CONTEXT_ALIGN).max(1);
    let mut lo = 1usize;
    let mut hi = max_steps;
    let mut best = 0usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_ctx = mid * PLANNER_CONTEXT_ALIGN;
        let needed = lookup_index_bytes(lookup_window_tokens, concurrency, cand_ctx)
            .saturating_add((cand_ctx as u64).saturating_mul(denom));
        if needed <= remaining {
            best = mid;
            lo = mid + 1;
        } else if mid == 1 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best * PLANNER_CONTEXT_ALIGN
}

#[allow(clippy::too_many_arguments)]
fn estimate_peak_uma_bytes(
    model: &ModelProfile,
    effective_weight_bytes: u64,
    drafter_weight_bytes: u64,
    kv_format: KvFormat,
    cached_state_format: CachedStateFormat,
    concurrency: usize,
    context: usize,
    prefix_cache_enabled: bool,
    speculative_disabled: bool,
    mode: PlannerMode,
    lookup_window_tokens: usize,
) -> u64 {
    let live_state_bytes = live_state_lanes(model.kind, concurrency)
        .saturating_mul(model.gdn_layers as u64)
        .saturating_mul(model.state_bytes_per_layer(kv_format));
    let lane_spec_staging = self_spec_staging_bytes(model, concurrency, speculative_disabled);
    let cached_gdn_bytes = gdn_cache_overhead_bytes(
        model,
        cached_state_format,
        prefix_cache_enabled,
        concurrency,
    );
    let lookup_bytes = lookup_index_bytes(lookup_window_tokens, concurrency, context);
    let kv_pool_bytes = (context as u64)
        .saturating_mul(model.kv_bytes_per_token(kv_format))
        .saturating_mul(pool_factor(model.kind, mode, prefix_cache_enabled));
    effective_weight_bytes
        .saturating_add(drafter_weight_bytes)
        .saturating_add(live_state_bytes)
        .saturating_add(lane_spec_staging)
        .saturating_add(cached_gdn_bytes)
        .saturating_add(lookup_bytes)
        .saturating_add(kv_pool_bytes)
        .saturating_add(SCRATCH_RESERVE_BYTES)
}

#[allow(clippy::too_many_arguments)]
fn compute_prefix_cache_budget(
    host: &HostProfile,
    model: &ModelProfile,
    effective_weight_bytes: u64,
    drafter_weight_bytes: u64,
    kv_format: KvFormat,
    cached_state_format: CachedStateFormat,
    concurrency: usize,
    context: usize,
    speculative_disabled: bool,
    mode: PlannerMode,
    lookup_window_tokens: usize,
) -> u64 {
    let safe_budget = host.safe_budget_bytes();
    let live_state_bytes = live_state_lanes(model.kind, concurrency)
        .saturating_mul(model.gdn_layers as u64)
        .saturating_mul(model.state_bytes_per_layer(kv_format));
    let lane_spec_staging = self_spec_staging_bytes(model, concurrency, speculative_disabled);
    let lookup_bytes = lookup_index_bytes(lookup_window_tokens, concurrency, context);
    let fixed = effective_weight_bytes
        .saturating_add(drafter_weight_bytes)
        .saturating_add(live_state_bytes)
        .saturating_add(lane_spec_staging)
        .saturating_add(lookup_bytes);
    let remaining = safe_budget.saturating_sub(fixed);
    let divisor = if mode == PlannerMode::Serve && concurrency >= 2 {
        2
    } else {
        3
    };
    let base = (remaining / divisor).clamp(GIB, 16 * GIB);
    let one_prefix_kv = (context.div_ceil(DEFAULT_PAGE_SIZE) as u64)
        .saturating_mul(DEFAULT_PAGE_SIZE as u64)
        .saturating_mul(model.kv_bytes_per_token(kv_format));
    let one_prefix_state = cached_gdn_snapshot_bytes(model, cached_state_format);
    base.max(one_prefix_kv.saturating_add(one_prefix_state))
}

fn detect_architecture(config: &Value) -> Result<ModelArchitecture, String> {
    let top_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("");
    let text_type = config
        .get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let archs = config
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect::<Vec<_>>())
        .unwrap_or_default();

    if top_type == muse_glimmer::MODEL_TYPE
        || top_type == muse_glimmer::TEXT_MODEL_TYPE
        || text_type == muse_glimmer::TEXT_MODEL_TYPE
        || archs.contains(&muse_glimmer::ARCHITECTURE)
    {
        return Ok(ModelArchitecture::MuseGlimmer);
    }
    if top_type == cohere_asr_v2::MODEL_TYPE || archs.contains(&cohere_asr_v2::ARCHITECTURE) {
        return Ok(ModelArchitecture::CohereAsrV2);
    }
    if top_type == "clover_moe" || text_type == "clover_moe" || archs.contains(&"CloverMoeModelLM")
    {
        return Ok(ModelArchitecture::CloverMoe);
    }
    if top_type == "qwen4_moe"
        || text_type == "qwen4_moe"
        || archs.iter().any(|a| a.contains("Qwen4"))
    {
        return Ok(ModelArchitecture::Qwen4Moe);
    }
    if top_type == "hy_v4_flash"
        || text_type == "hy_v4_flash"
        || archs
            .iter()
            .any(|a| a.contains("Hy4") || a.contains("HunYuan"))
    {
        return Ok(ModelArchitecture::Hy4Flash);
    }
    if top_type == "minicpm5_moe"
        || text_type == "minicpm5_moe"
        || archs.iter().any(|a| a.contains("MiniCPM5"))
    {
        return Ok(ModelArchitecture::MiniCpm5Moe);
    }
    if top_type == "inkling2_loop"
        || text_type == "inkling2_loop"
        || archs.iter().any(|a| a.contains("Inkling2"))
    {
        return Ok(ModelArchitecture::Inkling2Loop);
    }
    if top_type.starts_with("qwen3_5")
        || text_type.starts_with("qwen3_5")
        || archs
            .iter()
            .any(|a| a.contains("Qwen3_5") || a.contains("Qwen35"))
    {
        return Ok(ModelArchitecture::Qwen35);
    }
    Err(format!(
        "unsupported model architecture (model_type={top_type:?}, text_model_type={text_type:?})"
    ))
}

fn detect_quant_label(config: &Value) -> String {
    let q = config
        .get("quantization")
        .or_else(|| config.get("quantization_config"));
    let Some(obj) = q.and_then(Value::as_object) else {
        return "BF16".to_string();
    };
    let bits = obj.get("bits").and_then(Value::as_u64);
    let group_size = obj.get("group_size").and_then(Value::as_u64);
    let has_per_layer_overrides = obj.values().any(Value::is_object);
    match (bits, group_size) {
        (Some(b), Some(g)) if has_per_layer_overrides => format!("Q{b}G{g}-dynamic"),
        (Some(b), Some(g)) => format!("Q{b}G{g}"),
        (Some(b), None) => format!("Q{b}"),
        _ => "quantized".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_profile_from_config(
    source_label: String,
    is_remote: bool,
    kind: ModelKind,
    architecture: ModelArchitecture,
    quant_label: String,
    config_json: &str,
    parsed_json: &Value,
    resident_weight_bytes: u64,
    joint_head_weight_bytes: u64,
    disk_backed_weight_bytes: u64,
    disk_backed_label: Option<&'static str>,
    non_expert_weight_bytes: Option<u64>,
    routed_expert_weight_bytes: Option<u64>,
    bundled_speculator_bytes: u64,
    bundled_speculator_label: Option<String>,
    total_download_bytes: u64,
    asr_per_chunk_workspace_bytes: u64,
    asr_per_stream_decoder_bytes: u64,
) -> Result<ModelProfile, String> {
    match architecture {
        ModelArchitecture::Qwen4Moe => {
            let cfg = qwen4::Qwen4Config::from_json_str(config_json)
                .map_err(|err| format!("cannot parse Qwen4 config: {err}"))?;
            let qsa_layers = cfg
                .text
                .layer_types
                .iter()
                .filter(|t| matches!(t, qwen4::Qwen4LayerType::QwenSparseAttention))
                .count();
            let gdn_layers = cfg
                .text
                .layer_types
                .iter()
                .filter(|t| matches!(t, qwen4::Qwen4LayerType::LinearAttention))
                .count();
            let conv_dim = cfg.text.gdn_conv_dim();
            let conv_state_elems =
                conv_dim.saturating_mul(cfg.text.linear_conv_kernel_dim.saturating_sub(1));
            let rec_state_elems = cfg
                .text
                .linear_num_value_heads
                .saturating_mul(cfg.text.linear_key_head_dim)
                .saturating_mul(cfg.text.linear_value_head_dim);
            let gdn_state_bytes =
                (conv_state_elems.saturating_add(rec_state_elems) as u64).saturating_mul(4);
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: cfg.text.max_position_embeddings,
                full_attention_layers: qsa_layers,
                kv_heads: cfg.text.num_key_value_heads,
                head_dim: cfg.text.head_dim,
                fixed_kv_bytes_per_token: None,
                gdn_layers,
                gdn_state_bytes_per_layer_bf16: gdn_state_bytes,
                gdn_state_bytes_per_layer_int8: gdn_state_bytes,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::Hy4Flash => {
            let cfg = hy4_flash::Hy4Config::from_json(config_json)
                .map_err(|err| format!("cannot parse Hy4 config: {err}"))?;
            let swa_layers = (0..cfg.text.num_hidden_layers)
                .filter(|&idx| cfg.text.is_swa_layer(idx))
                .count();
            let dsa_layers = cfg.text.num_hidden_layers.saturating_sub(swa_layers);
            let dsa_kv_per_tok = hy4_flash::hy4_kv_bytes_per_token(&cfg) as u64;
            let swa_bytes_per_layer = hy4_flash::hy4_swa_fixed_bytes_per_lane(&cfg, 2048)
                .checked_div(swa_layers)
                .unwrap_or(0) as u64;
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: cfg.text.max_position_embeddings,
                full_attention_layers: dsa_layers,
                kv_heads: 1,
                head_dim: (dsa_kv_per_tok as usize)
                    .checked_div(dsa_layers.max(1) * 4)
                    .unwrap_or(0),
                fixed_kv_bytes_per_token: Some(dsa_kv_per_tok),
                gdn_layers: swa_layers,
                gdn_state_bytes_per_layer_bf16: swa_bytes_per_layer,
                gdn_state_bytes_per_layer_int8: swa_bytes_per_layer,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::MiniCpm5Moe => {
            let cfg = minicpm5::MiniCpm5Config::from_json(parsed_json)
                .map_err(|err| format!("cannot parse MiniCPM5 config: {err}"))?;
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: cfg.max_position_embeddings,
                full_attention_layers: cfg.num_hidden_layers,
                kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                fixed_kv_bytes_per_token: None,
                gdn_layers: 0,
                gdn_state_bytes_per_layer_bf16: 0,
                gdn_state_bytes_per_layer_int8: 0,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::Inkling2Loop => {
            let cfg = inkling2::Inkling2Config::from_json(config_json)
                .map_err(|err| format!("cannot parse Inkling2 config: {err}"))?;
            let schedule = cfg
                .loop_schedule()
                .map_err(|err| format!("cannot parse Inkling2 loop schedule: {err}"))?;
            let total_visits = schedule
                .total_virtual_layers()
                .map_err(|err| format!("cannot parse Inkling2 virtual layers: {err}"))?;
            let global_visits = (0..total_visits)
                .filter(|&v| {
                    schedule
                        .physical_layer(v)
                        .map(|p| !cfg.text.is_local_layer(p))
                        .unwrap_or(false)
                })
                .count();
            let local_visits = total_visits.saturating_sub(global_visits);
            let sconv_slots = (cfg.text.sconv_kernel_size + 16) as u64;
            let sconv_bytes_per_visit = sconv_slots
                .saturating_mul((2 * cfg.text.kv_dim() + 2 * cfg.text.hidden_size) as u64)
                .saturating_mul(4);
            let swa_bf16 = (cfg.text.sliding_window_size as u64)
                .saturating_mul(
                    2u64.saturating_mul(cfg.text.kv_dim() as u64)
                        .saturating_mul(2),
                )
                .saturating_add(sconv_bytes_per_visit);
            let swa_int8 = (cfg.text.sliding_window_size as u64)
                .saturating_mul(
                    2u64.saturating_mul(cfg.text.kv_dim() as u64)
                        .saturating_add((cfg.text.num_key_value_heads as u64).saturating_mul(8)),
                )
                .saturating_add(sconv_bytes_per_visit);
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: cfg.text.model_max_length,
                full_attention_layers: global_visits,
                kv_heads: cfg.text.num_key_value_heads,
                head_dim: cfg.text.head_dim,
                fixed_kv_bytes_per_token: None,
                gdn_layers: local_visits,
                gdn_state_bytes_per_layer_bf16: swa_bf16,
                gdn_state_bytes_per_layer_int8: swa_int8,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::Qwen35 => {
            let cfg = qwen3_5::config::Config::from_json(config_json)
                .map_err(|err| format!("cannot parse Qwen3.5 config: {err}"))?;
            let full_attention_layers = cfg.text.full_attention_count();
            let gdn_layers = cfg
                .text
                .num_hidden_layers
                .saturating_sub(full_attention_layers);
            let conv_dim = cfg.text.linear_num_key_heads * cfg.text.linear_key_head_dim * 2
                + cfg.text.linear_num_value_heads * cfg.text.linear_value_head_dim;
            let conv_elems =
                conv_dim.saturating_mul(cfg.text.linear_conv_kernel_dim.saturating_sub(1));
            let rec_elems = cfg
                .text
                .linear_num_value_heads
                .saturating_mul(cfg.text.linear_key_head_dim)
                .saturating_mul(cfg.text.linear_value_head_dim);
            let gdn_bytes = (conv_elems.saturating_add(rec_elems) as u64).saturating_mul(4);
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: cfg.text.max_position_embeddings,
                full_attention_layers,
                kv_heads: cfg.text.num_key_value_heads,
                head_dim: cfg.text.head_dim,
                fixed_kv_bytes_per_token: None,
                gdn_layers,
                gdn_state_bytes_per_layer_bf16: gdn_bytes,
                gdn_state_bytes_per_layer_int8: gdn_bytes,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::CloverMoe => {
            let cfg = clover::CloverMoeConfig::from_json_str(config_json)
                .map_err(|err| format!("cannot parse Clover config: {err}"))?;
            let planning = clover::planning_bytes(&cfg);
            let full_attention_layers = planning.full_attention_layers;
            let gdn_layers = planning.gdn_layers;
            let gdn_state_bytes = planning.live_gdn_bytes_per_layer;
            let self_spec_staging_bytes_per_lane = planning.self_spec_staging_bytes_per_lane;

            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: cfg.max_position_embeddings,
                full_attention_layers,
                kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                fixed_kv_bytes_per_token: None,
                gdn_layers,
                gdn_state_bytes_per_layer_bf16: gdn_state_bytes,
                gdn_state_bytes_per_layer_int8: gdn_state_bytes,
                self_spec_staging_bytes_per_lane,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::MuseGlimmer => {
            let cfg = muse_glimmer::MuseGlimmerConfig::parse_json(config_json)
                .map_err(|err| format!("cannot parse muse_glimmer config: {err}"))?;
            let tc = &cfg.text_config;
            let global_layers = tc.global_layer_count();
            let local_layers = tc.local_layer_count();
            // Exact split-KV geometry: ONLY global NoPE layers (13 on 30B) are paged in
            // `KvPagePool`, while local SWA layers (39 on 30B) use per-sequence BF16 ring
            // buffers sized `sliding_window + DEFAULT_MAX_BATCH_TOKENS` (~117 MiB/seq on 30B).
            let swa_ring_cap = (tc.sliding_window as u64)
                .saturating_add(muse_glimmer::DEFAULT_MAX_BATCH_TOKENS as u64);
            let swa_bytes_per_layer = swa_ring_cap
                .saturating_mul(tc.kv_dim() as u64)
                .saturating_mul(2)
                .saturating_mul(2);
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: tc.max_position_embeddings,
                full_attention_layers: global_layers,
                kv_heads: tc.num_key_value_heads,
                head_dim: tc.head_dim,
                fixed_kv_bytes_per_token: None,
                gdn_layers: local_layers,
                gdn_state_bytes_per_layer_bf16: swa_bytes_per_layer,
                gdn_state_bytes_per_layer_int8: swa_bytes_per_layer,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
            })
        }
        ModelArchitecture::CohereAsrV2 => {
            let cfg = cohere_asr_v2::CohereAsrV2Config::from_json_str(config_json, &source_label)
                .map_err(|err| format!("cannot parse cohere_asr_v2 config: {err}"))?;
            let max_len =
                cohere_asr_v2::DEFAULT_MAX_LENGTH.min(cfg.decoder_config.max_position_embeddings);
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                quant_label,
                max_position_embeddings: max_len,
                full_attention_layers: 0,
                kv_heads: cfg.decoder_config.num_key_value_heads,
                head_dim: cfg.decoder_config.head_dim,
                fixed_kv_bytes_per_token: Some(0),
                gdn_layers: 0,
                gdn_state_bytes_per_layer_bf16: 0,
                gdn_state_bytes_per_layer_int8: 0,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes: 0,
                disk_backed_weight_bytes: 0,
                disk_backed_label: None,
                non_expert_weight_bytes: None,
                routed_expert_weight_bytes: None,
                bundled_speculator_bytes: 0,
                bundled_speculator_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes,
                asr_per_stream_decoder_bytes,
            })
        }
    }
}

/// Analytical fallback estimating Clover routed-expert weight bytes from
/// `config.json` when remote safetensors JSON headers are absent.
fn estimate_clover_routed_expert_bytes(config_json: &str, top_safetensors: u64) -> u64 {
    if top_safetensors <= 1 {
        return 0;
    }
    let Ok(cfg) = clover::CloverMoeConfig::from_json_str(config_json) else {
        return 0;
    };
    let elements = (cfg.num_hidden_layers as u128)
        .saturating_mul(cfg.num_experts as u128)
        .saturating_mul(3)
        .saturating_mul(cfg.moe_intermediate_size as u128)
        .saturating_mul(cfg.hidden_size as u128);
    let est: u128 = match &cfg.quantization {
        Some(q) => {
            let group_size = q.group_size.max(1) as u128;
            let packed_bytes = elements.saturating_mul(u128::from(q.bits)) / 8;
            // BF16 scales + BF16 biases = 4 bytes per group.
            let meta_bytes = (elements / group_size).saturating_mul(4);
            packed_bytes.saturating_add(meta_bytes)
        }
        None => elements.saturating_mul(2),
    };
    let clamped = est.min(u128::from(top_safetensors.saturating_sub(1)));
    clamped as u64
}

fn parse_index_referenced_shards(index_json: &str) -> Option<std::collections::HashSet<String>> {
    let val: Value = serde_json::from_str(index_json).ok()?;
    let weight_map = val.get("weight_map")?.as_object()?;
    let mut shards = std::collections::HashSet::new();
    for v in weight_map.values() {
        if let Some(name) = v.as_str() {
            shards.insert(name.to_string());
        }
    }
    if shards.is_empty() {
        None
    } else {
        Some(shards)
    }
}

fn local_safetensors_bytes(dir: &Path) -> u64 {
    local_safetensors_bytes_inner(dir, false)
}

fn local_safetensors_bytes_for_arch(dir: &Path, arch: ModelArchitecture) -> u64 {
    local_safetensors_bytes_inner(dir, arch == ModelArchitecture::CohereAsrV2)
}

fn local_safetensors_bytes_inner(dir: &Path, ignore_fp8_scales: bool) -> u64 {
    let active_shards = std::fs::read_to_string(dir.join("model.safetensors.index.json"))
        .ok()
        .and_then(|raw| parse_index_referenced_shards(&raw));
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            let fname = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if fname == JOINT_HEAD_WEIGHTS_FILE {
                continue;
            }
            if ignore_fp8_scales && fname == cohere_asr_v2::IGNORED_FP8_SCALES_FILENAME {
                continue;
            }
            if let Some(ref set) = active_shards {
                if !set.contains(fname) {
                    continue;
                }
            }
            // Follow symlinks (HF Hub snapshots symlink every weight file to `../../blobs/<sha256>`).
            if let Ok(meta) = std::fs::metadata(&path) {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Validate that `dir` is a directory containing `config.json` and at least one
/// non-empty `.safetensors` file.
pub(crate) fn has_valid_drafter_weights(dir: &Path) -> bool {
    dir.is_dir() && dir.join("config.json").is_file() && local_safetensors_bytes(dir) > 0
}

/// Extract and normalize a safe relative subdirectory from `config.json`'s
/// `speculative_config.model`, rejecting empty strings, backslashes, absolute
/// paths, `.`-only paths, and any `..` traversal components.
fn read_safe_speculative_subdir_name(config: &Value) -> Option<String> {
    let raw = config.get("speculative_config")?.get("model")?.as_str()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\\') {
        return None;
    }
    let rel = Path::new(trimmed);
    if rel.is_absolute() {
        return None;
    }
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            std::path::Component::Normal(seg) => {
                let s = seg.to_str()?;
                if !s.is_empty() {
                    parts.push(s);
                }
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn read_speculative_subdir_from_config(model_dir: &Path) -> Option<(PathBuf, String)> {
    let raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let norm = read_safe_speculative_subdir_name(&val)?;
    let candidate = model_dir.join(&norm);
    let root_canon = std::fs::canonicalize(model_dir).ok()?;
    let cand_canon = std::fs::canonicalize(&candidate).ok()?;
    if cand_canon == root_canon || !cand_canon.starts_with(&root_canon) {
        return None;
    }
    Some((candidate, format!("{norm}/")))
}

/// Discover a local bundled speculative drafter directory in strict precedence order:
/// 1. `<model>/speculator/`
/// 2. safe relative `config.json:speculative_config.model`
/// 3. `<model>/dflash2/`
/// 4. `<model>/dfly/` (for `hy_v4_flash`)
///
/// Every candidate requires `config.json` and at least one non-empty `.safetensors` file.
pub(crate) fn discover_local_bundled_speculator(model_dir: &Path) -> Option<BundledSpeculator> {
    let root_canon = std::fs::canonicalize(model_dir).ok()?;
    let check_candidate = |dir: PathBuf, label: String| -> Option<BundledSpeculator> {
        let cand_canon = std::fs::canonicalize(&dir).ok()?;
        if cand_canon == root_canon || !cand_canon.starts_with(&root_canon) {
            return None;
        }
        if cand_canon.is_dir() && cand_canon.join("config.json").is_file() {
            let bytes = local_safetensors_bytes(&cand_canon);
            if bytes > 0 {
                return Some(BundledSpeculator { dir, label, bytes });
            }
        }
        None
    };

    if let Some(found) = check_candidate(
        model_dir.join(MODEL_SPECULATOR_SUBDIR),
        format!("{MODEL_SPECULATOR_SUBDIR}/"),
    ) {
        return Some(found);
    }
    if let Some((cfg_candidate, label)) = read_speculative_subdir_from_config(model_dir) {
        if let Some(found) = check_candidate(cfg_candidate, label) {
            return Some(found);
        }
    }
    if let Some(found) = check_candidate(
        model_dir.join(MODEL_DFLASH2_SUBDIR),
        format!("{MODEL_DFLASH2_SUBDIR}/"),
    ) {
        return Some(found);
    }
    if engine::is_hy4_flash_directory(model_dir) {
        return check_candidate(
            model_dir.join(HY4_DFLY_SUBDIR),
            format!("{HY4_DFLY_SUBDIR}/"),
        );
    }
    None
}

fn detect_local_bundled_speculator(model_dir: &Path) -> (u64, Option<String>) {
    match discover_local_bundled_speculator(model_dir) {
        Some(found) => (found.bytes, Some(found.label)),
        None => (0, None),
    }
}

fn remote_subdir_safetensors_bytes(files: &[RemoteRepoFile], subdir: &str) -> Option<u64> {
    let cfg_path = format!("{subdir}/config.json");
    if !files.iter().any(|f| f.path == cfg_path) {
        return None;
    }
    let prefix = format!("{subdir}/");
    let total: u64 = files
        .iter()
        .filter(|f| {
            f.path.strip_prefix(&prefix).is_some_and(|rest| {
                !rest.contains('/') && rest.to_ascii_lowercase().ends_with(".safetensors")
            })
        })
        .fold(0u64, |acc, f| acc.saturating_add(f.size_bytes));
    (total > 0).then_some(total)
}

fn detect_remote_bundled_speculator(
    meta: &RemoteModelMetadata,
    parsed_config: &Value,
    arch: ModelArchitecture,
) -> (u64, Option<String>) {
    if let Some(bytes) = remote_subdir_safetensors_bytes(&meta.files, MODEL_SPECULATOR_SUBDIR) {
        return (bytes, Some(format!("{MODEL_SPECULATOR_SUBDIR}/")));
    }
    if let Some(custom) = read_safe_speculative_subdir_name(parsed_config) {
        if let Some(bytes) = remote_subdir_safetensors_bytes(&meta.files, &custom) {
            return (bytes, Some(format!("{custom}/")));
        }
    }
    if let Some(bytes) = remote_subdir_safetensors_bytes(&meta.files, MODEL_DFLASH2_SUBDIR) {
        return (bytes, Some(format!("{MODEL_DFLASH2_SUBDIR}/")));
    }
    if arch == ModelArchitecture::Hy4Flash {
        return remote_subdir_safetensors_bytes(&meta.files, HY4_DFLY_SUBDIR)
            .map(|bytes| (bytes, Some(format!("{HY4_DFLY_SUBDIR}/"))))
            .unwrap_or((0, None));
    }
    (0, None)
}

fn sum_matching_tensor_bytes(
    headers: &HashMap<String, Value>,
    predicate: impl Fn(&str) -> bool,
) -> u64 {
    let mut total = 0u64;
    for header in headers.values() {
        let Some(obj) = header.as_object() else {
            continue;
        };
        for (tensor_name, meta) in obj {
            if tensor_name == "__metadata__" || !predicate(tensor_name) {
                continue;
            }
            if let Some(offsets) = meta.get("data_offsets").and_then(Value::as_array) {
                if offsets.len() == 2 {
                    if let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64()) {
                        total = total.saturating_add(end.saturating_sub(start));
                    }
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_host(uma_gib: u64, supports_tensor_ops: bool) -> HostProfile {
        let total = uma_gib * GIB;
        HostProfile {
            chip_name: format!("Mock Apple {uma_gib}G"),
            gpu_family_label: if supports_tensor_ops {
                "apple10, metal4".to_string()
            } else {
                "apple9, metal3".to_string()
            },
            supports_tensor_ops,
            total_uma_bytes: total,
            working_set_bytes: (total * 3) / 4,
        }
    }

    fn mock_qwen4_profile(resident_gib: u64) -> ModelProfile {
        ModelProfile {
            source_label: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            is_remote: true,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::Qwen4Moe,
            quant_label: "Q4G64-dynamic".to_string(),
            max_position_embeddings: 1_048_576,
            full_attention_layers: 10,
            kv_heads: 2,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            gdn_layers: 30,
            gdn_state_bytes_per_layer_bf16: 13 * MIB,
            gdn_state_bytes_per_layer_int8: 13 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: resident_gib * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 11 * GIB,
            disk_backed_label: Some("PLE (mmap)"),
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            bundled_speculator_bytes: 750 * MIB,
            bundled_speculator_label: Some("speculator/".to_string()),
            total_download_bytes: (resident_gib + 11) * GIB + 750 * MIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
        }
    }

    fn mock_qwen35_27b_profile() -> ModelProfile {
        ModelProfile {
            source_label: "hf:mlx-community/Qwen3.8-27B-4bit".to_string(),
            is_remote: true,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::Qwen35,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            gdn_layers: 48,
            gdn_state_bytes_per_layer_bf16: 16 * MIB,
            gdn_state_bytes_per_layer_int8: 16 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: 15 * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            total_download_bytes: 15 * GIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
        }
    }

    #[test]
    fn prefers_bf16_at_256k_target_on_64g_qwen4_while_reserving_system_uma() {
        let host = mock_host(64, true);
        let model = mock_qwen4_profile(20);
        let plan = plan_runtime(&host, &model, &PlannerConstraints::default());

        assert!(plan.fits_safe_budget);
        assert!(plan.hits_target_context);
        assert_eq!(plan.target_context, DEFAULT_TARGET_CONTEXT);
        assert_eq!(plan.context, DEFAULT_TARGET_CONTEXT);
        assert_eq!(plan.kv_format, KvFormat::Bf16);
        assert_eq!(plan.activation_format, ActivationFormat::Bf16);
        assert!(plan.concurrency >= 2);
        // Must leave >= 35% of 64 GiB (~22.4 GiB) for macOS + other workloads.
        assert!(
            plan.remaining_system_uma_bytes >= 22 * GIB,
            "expected >= 22 GiB reserved for OS/apps, got {:.2} GiB",
            plan.remaining_system_uma_bytes as f64 / GIB as f64
        );
    }

    #[test]
    fn steps_down_kv_and_concurrency_on_tight_uma_to_reach_target_context() {
        // 64 GiB Mac running Qwen3.8-27B (64 KiB/tok BF16 KV -> 256K * 3 = 48 GiB > safe 41 GiB):
        // BF16 cannot fit 256K, so planner must step down to INT8 KV (+ Auto act on Apple10).
        let host = mock_host(64, true);
        let model = mock_qwen35_27b_profile();
        let plan = plan_runtime(&host, &model, &PlannerConstraints::default());

        assert!(plan.fits_safe_budget);
        assert!(plan.hits_target_context);
        assert_eq!(plan.context, 262_144);
        assert_eq!(plan.kv_format, KvFormat::Int8);
        assert_eq!(plan.activation_format, ActivationFormat::Auto);
        assert_eq!(plan.cached_state_format, CachedStateFormat::Int8);

        // On Apple9 (no TensorOps), INT8 KV still keeps activation_format = Bf16.
        let host_m4 = mock_host(64, false);
        let plan_m4 = plan_runtime(&host_m4, &model, &PlannerConstraints::default());
        assert_eq!(plan_m4.kv_format, KvFormat::Int8);
        assert_eq!(plan_m4.activation_format, ActivationFormat::Bf16);
    }

    #[test]
    fn tight_32g_mac_maximizes_context_at_int8_c1_and_never_exceeds_safe_budget() {
        let host = mock_host(32, true);
        let model = mock_qwen35_27b_profile();
        let plan = plan_runtime(&host, &model, &PlannerConstraints::default());

        assert!(plan.fits_safe_budget);
        assert!(!plan.hits_target_context);
        assert_eq!(plan.kv_format, KvFormat::Int8);
        assert_eq!(plan.concurrency, 1);
        assert!(plan.context >= 16_384 && plan.context < 262_144);
        assert!(
            plan.remaining_system_uma_bytes >= 11 * GIB,
            "32 GiB host must reserve >= 11 GiB for macOS/apps"
        );
    }

    #[test]
    fn explicit_user_overrides_are_strictly_honored() {
        let host = mock_host(64, true);
        let model = mock_qwen35_27b_profile();
        let constraints = PlannerConstraints {
            kv_format: Some(KvFormat::Bf16),
            concurrency: Some(2),
            ..Default::default()
        };
        let plan = plan_runtime(&host, &model, &constraints);

        assert_eq!(plan.kv_format, KvFormat::Bf16);
        assert_eq!(plan.concurrency, 2);
        // Must still maximize BF16 context within safe UMA budget without flipping to INT8.
        assert!(plan.context >= 65_536 && plan.context < 262_144);
        assert!(plan.fits_safe_budget);
    }

    #[test]
    fn warns_clearly_when_weights_alone_exceed_safe_budget() {
        let host = mock_host(24, true);
        let model = mock_qwen4_profile(20);
        let plan = plan_runtime(&host, &model, &PlannerConstraints::default());

        assert!(!plan.fits_safe_budget);
        assert!(plan.warning.is_some());
    }

    #[test]
    fn remote_metadata_separates_qwen4_ple_from_resident_weights() {
        let spec = hub::parse_hf_repo_spec("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic").unwrap();
        let mut headers = HashMap::new();
        headers.insert(
            "model-00001-of-00007.safetensors".to_string(),
            json!({
                "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight": {
                    "dtype": "U32",
                    "shape": [1000, 1000],
                    "data_offsets": [0, 10_737_418_240u64]
                },
                "model.layers.0.self_attn.q_proj.weight": {
                    "dtype": "U32",
                    "shape": [100, 100],
                    "data_offsets": [10_737_418_240u64, 10_737_500_000u64]
                }
            }),
        );
        let config_json = json!({
            "model_type": "qwen4_moe",
            "quantization": { "bits": 4, "group_size": 64, "lm_head": { "bits": 8, "group_size": 64 } },
            "text_config": {
                "model_type": "qwen4_moe",
                "hidden_size": 2048,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512
            }
        })
        .to_string();
        let meta = RemoteModelMetadata {
            spec,
            config_json,
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model-00001-of-00007.safetensors".to_string(),
                    size_bytes: 31 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "speculator/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "speculator/model.safetensors".to_string(),
                    size_bytes: 750 * MIB,
                },
            ],
            safetensors_headers: headers,
        };
        let profile = ModelProfile::from_remote_metadata(&meta).unwrap();
        assert_eq!(profile.architecture, ModelArchitecture::Qwen4Moe);
        assert_eq!(profile.quant_label, "Q4G64-dynamic");
        assert_eq!(profile.disk_backed_weight_bytes, 10 * GIB);
        assert_eq!(profile.resident_weight_bytes, 21 * GIB);
        assert_eq!(profile.bundled_speculator_bytes, 750 * MIB);
        assert_eq!(profile.default_target_context(), 262_144);
    }

    #[test]
    fn undeclared_max_position_defaults_to_256k_target() {
        let mut model = mock_qwen35_27b_profile();
        model.max_position_embeddings = 0;
        assert_eq!(model.default_target_context(), 262_144);
        assert_eq!(model.max_configurable_context(), 262_144);
    }

    #[test]
    fn format_plan_report_and_json_include_matrix_and_commands() {
        let host = mock_host(64, true);
        let model = mock_qwen4_profile(20);
        let plan = plan_runtime(&host, &model, &PlannerConstraints::default());
        let report =
            format_plan_report(&plan, "--model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic");
        assert!(report.contains("RECOMMENDED CONFIGURATION"));
        assert!(report.contains("MAX CONFIGURABLE CONTEXT"));
        assert!(report.contains("genie attach --served-model-name"));
        assert!(report.contains("Reserved for macOS/apps"));

        let js: Value = serde_json::from_str(&format_plan_json(&plan)).unwrap();
        assert_eq!(js["recommended"]["context"], 262_144);
        assert_eq!(js["recommended"]["kv_format"], "bf16");
        assert_eq!(js["context_matrix"].as_array().unwrap().len(), 2);
    }

    fn qwen4_minimal_config(spec_model: Option<&str>) -> String {
        let mut val = json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe",
                "hidden_size": 2048,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512
            }
        });
        if let Some(m) = spec_model {
            val["speculative_config"] = json!({ "model": m });
        }
        val.to_string()
    }

    fn write_sparse_file(path: &Path, len: u64) {
        let f = std::fs::File::create(path).expect("create sparse file");
        f.set_len(len).expect("set sparse file len");
    }

    #[test]
    fn local_bundled_speculator_enforces_precedence_and_non_empty_weights() {
        let root = std::env::temp_dir().join(format!(
            "genie-planner-dflash2-local-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Base qwen4_moe model with weightless/empty `speculator/` and valid `dflash2/` (754 MiB).
        std::fs::write(root.join("config.json"), qwen4_minimal_config(None)).unwrap();
        write_sparse_file(&root.join("model.safetensors"), 1024);

        // 1. Corrupt/weightless `speculator/` (config.json only, and 0-byte .safetensors) must fall through to `dflash2/`.
        std::fs::create_dir_all(root.join("speculator")).unwrap();
        std::fs::write(root.join("speculator/config.json"), b"{}").unwrap();
        write_sparse_file(&root.join("speculator/model.safetensors"), 0);

        std::fs::create_dir_all(root.join("dflash2")).unwrap();
        std::fs::write(root.join("dflash2/config.json"), b"{}").unwrap();
        write_sparse_file(&root.join("dflash2/model.safetensors"), 754 * MIB);

        // Also add `dfly/` to confirm `dflash2/` beats `dfly/` and `dfly/` is hy4-only.
        std::fs::create_dir_all(root.join("dfly")).unwrap();
        std::fs::write(root.join("dfly/config.json"), b"{}").unwrap();
        write_sparse_file(&root.join("dfly/model.safetensors"), 128 * MIB);

        let profile = ModelProfile::from_local_dir(&root).unwrap();
        assert_eq!(profile.bundled_speculator_bytes, 754 * MIB);
        assert_eq!(
            profile.bundled_speculator_label.as_deref(),
            Some("dflash2/")
        );

        // 2. Traversal / absolute paths in `speculative_config.model` are rejected and fall through to `dflash2/`.
        let outside = root.join("outside_draft");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("config.json"), b"{}").unwrap();
        write_sparse_file(&outside.join("model.safetensors"), 512 * MIB);
        let model_sub = root.join("model_sub");
        std::fs::create_dir_all(model_sub.join("dflash2")).unwrap();
        std::fs::write(model_sub.join("dflash2/config.json"), b"{}").unwrap();
        write_sparse_file(&model_sub.join("dflash2/model.safetensors"), 754 * MIB);
        write_sparse_file(&model_sub.join("model.safetensors"), 1024);

        for unsafe_path in [
            "../outside_draft",
            "sub/../../outside_draft",
            outside.to_str().unwrap(),
            ".",
        ] {
            std::fs::write(
                model_sub.join("config.json"),
                qwen4_minimal_config(Some(unsafe_path)),
            )
            .unwrap();
            let p = ModelProfile::from_local_dir(&model_sub).unwrap();
            assert_eq!(
                p.bundled_speculator_label.as_deref(),
                Some("dflash2/"),
                "unsafe path {unsafe_path:?} must be rejected"
            );
            assert_eq!(p.bundled_speculator_bytes, 754 * MIB);
        }

        // 3. Safe relative `speculative_config.model` beats `dflash2/` when valid.
        std::fs::create_dir_all(model_sub.join("custom_draft")).unwrap();
        std::fs::write(model_sub.join("custom_draft/config.json"), b"{}").unwrap();
        write_sparse_file(&model_sub.join("custom_draft/model.safetensors"), 600 * MIB);
        std::fs::write(
            model_sub.join("config.json"),
            qwen4_minimal_config(Some("custom_draft")),
        )
        .unwrap();
        let p_custom = ModelProfile::from_local_dir(&model_sub).unwrap();
        assert_eq!(
            p_custom.bundled_speculator_label.as_deref(),
            Some("custom_draft/")
        );
        assert_eq!(p_custom.bundled_speculator_bytes, 600 * MIB);

        // 4. Valid `speculator/` beats `speculative_config.model` and `dflash2/`.
        std::fs::create_dir_all(model_sub.join("speculator")).unwrap();
        std::fs::write(model_sub.join("speculator/config.json"), b"{}").unwrap();
        write_sparse_file(&model_sub.join("speculator/model.safetensors"), 700 * MIB);
        let p_spec = ModelProfile::from_local_dir(&model_sub).unwrap();
        assert_eq!(
            p_spec.bundled_speculator_label.as_deref(),
            Some("speculator/")
        );
        assert_eq!(p_spec.bundled_speculator_bytes, 700 * MIB);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn remote_metadata_mirrors_bundled_speculator_precedence_and_budgets_dflash2() {
        let spec = hub::parse_hf_repo_spec("Blackfrost-AI/Cyber-Frost-35B").unwrap();

        // 1. Remote `dflash2/` with `dflash2/config.json` + `754 MiB` weights, while weightless/configless
        // `speculator/` and unsafe `../escape` in `speculative_config.model` are ignored.
        let meta = RemoteModelMetadata {
            spec: spec.clone(),
            config_json: qwen4_minimal_config(Some("../escape")),
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model-00001-of-00007.safetensors".to_string(),
                    size_bytes: 31 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "speculator/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "speculator/model.safetensors".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/model.safetensors".to_string(),
                    size_bytes: 754 * MIB,
                },
                hub::RemoteRepoFile {
                    path: "dfly/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "dfly/model.safetensors".to_string(),
                    size_bytes: 200 * MIB,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let profile = ModelProfile::from_remote_metadata(&meta).unwrap();
        assert_eq!(profile.bundled_speculator_bytes, 754 * MIB);
        assert_eq!(
            profile.bundled_speculator_label.as_deref(),
            Some("dflash2/")
        );

        // 2. Missing `dflash2/config.json` rejects `dflash2/` even if `.safetensors` is present.
        let no_cfg_meta = RemoteModelMetadata {
            spec: spec.clone(),
            config_json: qwen4_minimal_config(None),
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: 31 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/model.safetensors".to_string(),
                    size_bytes: 754 * MIB,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let no_cfg_profile = ModelProfile::from_remote_metadata(&no_cfg_meta).unwrap();
        assert_eq!(no_cfg_profile.bundled_speculator_bytes, 0);
        assert_eq!(no_cfg_profile.bundled_speculator_label, None);

        // 3. Safe relative `speculative_config.model` beats `dflash2/`, and valid `speculator/` beats both.
        let custom_meta = RemoteModelMetadata {
            spec: spec.clone(),
            config_json: qwen4_minimal_config(Some("./custom_draft/")),
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: 31 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "custom_draft/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "custom_draft/model.safetensors".to_string(),
                    size_bytes: 600 * MIB,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/model.safetensors".to_string(),
                    size_bytes: 754 * MIB,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let custom_profile = ModelProfile::from_remote_metadata(&custom_meta).unwrap();
        assert_eq!(custom_profile.bundled_speculator_bytes, 600 * MIB);
        assert_eq!(
            custom_profile.bundled_speculator_label.as_deref(),
            Some("custom_draft/")
        );

        let spec_meta = RemoteModelMetadata {
            spec: spec.clone(),
            config_json: qwen4_minimal_config(Some("custom_draft")),
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: 31 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "speculator/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "speculator/model.safetensors".to_string(),
                    size_bytes: 750 * MIB,
                },
                hub::RemoteRepoFile {
                    path: "custom_draft/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "custom_draft/model.safetensors".to_string(),
                    size_bytes: 600 * MIB,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let spec_profile = ModelProfile::from_remote_metadata(&spec_meta).unwrap();
        assert_eq!(spec_profile.bundled_speculator_bytes, 750 * MIB);
        assert_eq!(
            spec_profile.bundled_speculator_label.as_deref(),
            Some("speculator/")
        );

        // 4. Remote subdir ignores nested `.safetensors` files (matching local direct-child scan).
        let nested_meta = RemoteModelMetadata {
            spec,
            config_json: qwen4_minimal_config(None),
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: 31 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/config.json".to_string(),
                    size_bytes: 0,
                },
                hub::RemoteRepoFile {
                    path: "dflash2/nested/model.safetensors".to_string(),
                    size_bytes: 754 * MIB,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let nested_profile = ModelProfile::from_remote_metadata(&nested_meta).unwrap();
        assert_eq!(nested_profile.bundled_speculator_bytes, 0);
        assert_eq!(nested_profile.bundled_speculator_label, None);

        // 5. Local directory symlink `dflash2 -> ../outside` must be rejected (canonical containment).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let root =
                std::env::temp_dir().join(format!("genie-planner-symlink-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let outside = root.join("outside");
            let model_dir = root.join("model");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::create_dir_all(&model_dir).unwrap();
            std::fs::write(outside.join("config.json"), b"{}").unwrap();
            std::fs::write(outside.join("model.safetensors"), b"weights").unwrap();
            std::fs::write(model_dir.join("config.json"), qwen4_minimal_config(None)).unwrap();
            symlink(&outside, model_dir.join("dflash2")).unwrap();
            assert_eq!(discover_local_bundled_speculator(&model_dir), None);
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn remote_clef_decision_budgets_joint_head_and_zero_speculator_reserves() {
        let spec = hub::parse_hf_repo_spec("Cloudflare/clef-flash").unwrap();
        let qwen35_cfg = json!({
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "full_attention_interval": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "vocab_size": 248320,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000000.0
            }
        })
        .to_string();
        let index_json = json!({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        })
        .to_string();
        let joint_bytes: u64 = 243_540_000; // ~232.26 MiB
        let meta = RemoteModelMetadata {
            spec: spec.clone(),
            config_json: qwen35_cfg.clone(),
            index_json: Some(index_json.clone()),
            files: vec![
                hub::RemoteRepoFile {
                    path: "model-00001-of-00002.safetensors".to_string(),
                    size_bytes: 4 * GIB,
                },
                hub::RemoteRepoFile {
                    path: "model-00002-of-00002.safetensors".to_string(),
                    size_bytes: 3 * GIB,
                },
                hub::RemoteRepoFile {
                    path: JOINT_HEAD_CONFIG_FILE.to_string(),
                    size_bytes: 160,
                },
                hub::RemoteRepoFile {
                    path: JOINT_HEAD_WEIGHTS_FILE.to_string(),
                    size_bytes: joint_bytes,
                },
            ],
            safetensors_headers: HashMap::new(),
        };

        let profile = ModelProfile::from_remote_metadata(&meta).expect("valid remote clef");
        assert_eq!(profile.kind, ModelKind::Decision);
        assert_eq!(profile.joint_head_weight_bytes, joint_bytes);
        assert_eq!(profile.resident_weight_bytes, 7 * GIB + joint_bytes);
        assert_eq!(profile.total_download_bytes, 7 * GIB + joint_bytes);
        assert_eq!(profile.bundled_speculator_bytes, 0);

        let host = mock_host(64, true);
        let plan = plan_runtime(
            &host,
            &profile,
            &PlannerConstraints {
                external_drafter_bytes: 512 * MIB,
                lookup_window_tokens: 131_072,
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            plan.drafter_weight_bytes, 0,
            "Decision model must have zero speculator/drafter weight reserve"
        );
        assert_eq!(
            plan.context, DEFAULT_DECISION_TARGET_CONTEXT,
            "Decision model must default to 64K target context"
        );
        assert_eq!(
            profile.max_configurable_context(),
            262_144,
            "Decision model must retain full native max_configurable_context"
        );
        let plan_explicit_256k = plan_runtime(
            &host,
            &profile,
            &PlannerConstraints {
                context: Some(262_144),
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            plan_explicit_256k.context, 262_144,
            "Explicit --context 262144 must still be honored for Decision models"
        );
        assert_eq!(
            plan.activation_format,
            ActivationFormat::Auto,
            "Apple10 Decision model must default to ActivationFormat::Auto even with BF16 KV"
        );
        let host_apple8 = mock_host(64, false);
        let plan_apple8 = plan_runtime(&host_apple8, &profile, &PlannerConstraints::default());
        assert_eq!(
            plan_apple8.activation_format,
            ActivationFormat::Bf16,
            "Apple8 Decision model must remain on ActivationFormat::Bf16"
        );
        let mut gen_profile = profile.clone();
        gen_profile.kind = ModelKind::Generation;
        let plan_gen = plan_runtime(&host, &gen_profile, &PlannerConstraints::default());
        assert_eq!(
            plan_gen.kv_format,
            KvFormat::Bf16,
            "64 GiB Apple10 fits BF16 KV for generative profile"
        );
        assert_eq!(
            plan_gen.activation_format,
            ActivationFormat::Bf16,
            "Generative BF16 KV model on Apple10 must remain on ActivationFormat::Bf16"
        );
        let report = format_plan_report(&plan, "--model-hf Cloudflare/clef-flash");
        assert!(report.contains("decision"));
        assert!(report.contains("joint_head"));
        let json_out: Value = serde_json::from_str(&format_plan_json(&plan)).unwrap();
        assert_eq!(json_out["model"]["kind"], "decision");
        assert_eq!(json_out["model"]["joint_head_weight_bytes"], joint_bytes);
        assert_eq!(json_out["model"]["drafter_weight_bytes"], 0);

        // Incomplete remote Clef repo (config without weights) MUST be refused.
        let incomplete_meta = RemoteModelMetadata {
            spec,
            config_json: qwen35_cfg,
            index_json: Some(index_json),
            files: vec![
                hub::RemoteRepoFile {
                    path: "model-00001-of-00002.safetensors".to_string(),
                    size_bytes: 4 * GIB,
                },
                hub::RemoteRepoFile {
                    path: JOINT_HEAD_CONFIG_FILE.to_string(),
                    size_bytes: 160,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let err = ModelProfile::from_remote_metadata(&incomplete_meta).unwrap_err();
        assert!(
            err.contains("incomplete"),
            "expected incomplete refusal, got: {err}"
        );
    }

    #[test]
    fn clover_35b_a3b_remote_and_local_uma_geometry_and_tight_uma_streaming() {
        let clover_q4_cfg = r#"{
            "model_type": "clover_moe",
            "architectures": ["CloverMoeModelLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_shared_experts": 1,
            "block_size": 32,
            "mask_token_id": 151669,
            "moe_block_coreset_enabled": true,
            "moe_block_coreset_top_p": 0.9,
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            }
        }"#;

        let spec =
            hub::parse_hf_repo_spec("gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic").unwrap();
        let mut headers = HashMap::new();
        headers.insert(
            "model-00001-of-00004.safetensors".to_string(),
            json!({
                "model.layers.0.mlp.experts.gate_up_proj.weight": {
                    "dtype": "U32",
                    "shape": [256, 1024, 256],
                    "data_offsets": [0, 18 * GIB]
                },
                "model.embed_tokens.weight": {
                    "dtype": "BF16",
                    "shape": [248320, 2048],
                    "data_offsets": [18 * GIB, 22 * GIB]
                }
            }),
        );
        let remote_q4 = RemoteModelMetadata {
            spec: spec.clone(),
            config_json: clover_q4_cfg.to_string(),
            index_json: Some(
                json!({
                    "weight_map": {
                        "model.layers.0.mlp.experts.gate_up_proj.weight": "model-00001-of-00004.safetensors",
                        "model.embed_tokens.weight": "model-00001-of-00004.safetensors"
                    }
                })
                .to_string(),
            ),
            files: vec![hub::RemoteRepoFile {
                path: "model-00001-of-00004.safetensors".to_string(),
                size_bytes: 22 * GIB,
            }],
            safetensors_headers: headers,
        };

        let profile = ModelProfile::from_remote_metadata(&remote_q4).expect("remote clover q4");
        assert_eq!(profile.architecture, ModelArchitecture::CloverMoe);
        assert_eq!(profile.architecture.as_str(), "clover_moe");
        assert_eq!(profile.kind, ModelKind::Generation);
        assert_eq!(profile.full_attention_layers, 10);
        assert_eq!(profile.gdn_layers, 30);
        // Exact FP32 GDN live state = 30 * 2,195,456 = 65,863,680 B (~62.8 MiB/lane).
        assert_eq!(profile.gdn_state_bytes_per_layer_bf16, 2_195_456);
        assert_eq!(
            (profile.gdn_layers as u64) * profile.gdn_state_bytes_per_layer_bf16,
            65_863_680
        );
        // Exact self-speculative ping-pong staging = 30 * 2,105,344 + 993,280 = 64,153,600 B (~61.2 MiB/lane).
        assert_eq!(profile.self_spec_staging_bytes_per_lane, 64_153_600);
        assert_eq!(profile.routed_expert_weight_bytes, Some(18 * GIB));
        assert_eq!(profile.non_expert_weight_bytes, Some(4 * GIB));

        // (a) 64 GiB M5 Max + Q4G64 fits resident with GDN + self-spec staging budgeted.
        let host_64g = mock_host(64, true);
        let plan_64g = plan_runtime(&host_64g, &profile, &PlannerConstraints::default());
        assert!(!plan_64g.expert_streaming_expected);
        assert!(plan_64g.fits_safe_budget);
        assert!(plan_64g
            .rationale
            .iter()
            .any(|line| line.contains("self-speculative staging")));

        // (c) `--no-speculative` removes the 61.2 MiB/lane staging overhead cleanly.
        let plan_fixed_spec = plan_runtime(
            &host_64g,
            &profile,
            &PlannerConstraints {
                context: Some(65_536),
                concurrency: Some(4),
                kv_format: Some(KvFormat::Bf16),
                cached_state_format: Some(CachedStateFormat::Exact),
                speculative_disabled: false,
                ..PlannerConstraints::default()
            },
        );
        let plan_fixed_no_spec = plan_runtime(
            &host_64g,
            &profile,
            &PlannerConstraints {
                context: Some(65_536),
                concurrency: Some(4),
                kv_format: Some(KvFormat::Bf16),
                cached_state_format: Some(CachedStateFormat::Exact),
                speculative_disabled: true,
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            plan_fixed_spec.estimated_peak_uma_bytes - plan_fixed_no_spec.estimated_peak_uma_bytes,
            4 * profile.self_spec_staging_bytes_per_lane,
            "--no-speculative must remove exactly concurrency * self_spec_staging_bytes_per_lane"
        );

        // (b) Tight 32 GiB UMA + Q4 triggers expert streaming while staying accurate.
        let host_32g = mock_host(32, false);
        let plan_32g = plan_runtime(&host_32g, &profile, &PlannerConstraints::default());
        assert!(
            plan_32g.expert_streaming_expected,
            "tight 32 GiB UMA must trigger MoE expert streaming for 22 GiB Clover Q4"
        );
        assert!(plan_32g.effective_weight_bytes < 22 * GIB);
        assert!(plan_32g.fits_safe_budget);

        // Analytical remote fallback when safetensors_headers is empty still computes routed split.
        let remote_no_headers = RemoteModelMetadata {
            safetensors_headers: HashMap::new(),
            ..remote_q4
        };
        let profile_fallback =
            ModelProfile::from_remote_metadata(&remote_no_headers).expect("analytical fallback");
        assert!(
            profile_fallback
                .routed_expert_weight_bytes
                .is_some_and(|b| b > 15 * GIB && b < 22 * GIB),
            "analytical fallback routed_expert_weight_bytes={:?}",
            profile_fallback.routed_expert_weight_bytes
        );

        // Tight 32 GiB UMA + BF16 (64.58 GiB) also triggers expert streaming.
        let clover_bf16_cfg = clover_q4_cfg.replace(
            r#""quantization": { "bits": 4, "group_size": 64, "mode": "affine" },"#,
            "",
        );
        let remote_bf16 = RemoteModelMetadata {
            spec,
            config_json: clover_bf16_cfg,
            index_json: None,
            files: vec![hub::RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: 69_342_247_000, // ~64.58 GiB
            }],
            safetensors_headers: HashMap::new(),
        };
        let profile_bf16 = ModelProfile::from_remote_metadata(&remote_bf16).expect("bf16 remote");
        let plan_bf16_32g = plan_runtime(&host_32g, &profile_bf16, &PlannerConstraints::default());
        assert!(plan_bf16_32g.expert_streaming_expected);

        // detect_architecture positive & negative controls.
        assert_eq!(
            detect_architecture(&json!({"model_type": "clover_moe"})).unwrap(),
            ModelArchitecture::CloverMoe
        );
        assert_eq!(
            detect_architecture(&json!({"architectures": ["CloverMoeModelLM"]})).unwrap(),
            ModelArchitecture::CloverMoe
        );
        assert!(detect_architecture(&json!({"model_type": "unknown_arch"})).is_err());
    }

    #[test]
    fn cohere_asr_v2_planner_excludes_fp8_scales_and_sets_zero_prefix_cache() {
        let dir =
            std::env::temp_dir().join(format!("genie-plan-cohere-asr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp asr dir");

        let nano_cfg = r#"{
            "model_type": "cohere_asr_v2",
            "architectures": ["CohereAsrV2ForConditionalGeneration"],
            "vocab_size": 16384,
            "tie_word_embeddings": true,
            "is_encoder_decoder": true,
            "pad_token_id": 2,
            "bos_token_id": 4,
            "eos_token_id": 3,
            "decoder_start_token_id": 13764,
            "encoder_config": {
                "model_type": "cohere_asr_v2_encoder",
                "hidden_size": 768,
                "intermediate_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "num_mel_bins": 128,
                "subsampling_conv_channels": 256,
                "conv_kernel_size": 9
            },
            "decoder_config": {
                "model_type": "cohere_asr_v2_decoder",
                "vocab_size": 16384,
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "max_position_embeddings": 4096,
                "pad_token_id": 2,
                "bos_token_id": 4,
                "eos_token_id": 3,
                "encoder_hidden_size": 768
            },
            "alignment_head_config": {
                "model_type": "cohere_asr_v2_alignment_head",
                "hidden_size": 256,
                "vocab_size": 14965,
                "word_timestamp_layer": 8,
                "word_boundary_layer": 18,
                "kernel_size": 5,
                "word_boundary_dilations": [1, 2, 4, 8]
            }
        }"#;
        std::fs::write(dir.join("config.json"), nano_cfg).expect("write config.json");

        // Write a tiny valid safetensors file containing one weight tensor (`4096` bytes).
        let header = r#"{"encoder.final_norm.weight":{"dtype":"BF16","shape":[2048],"data_offsets":[0,4096]}}"#;
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(header.as_bytes());
        st_bytes.resize(st_bytes.len() + 4096, 0u8);
        std::fs::write(dir.join("model.safetensors"), &st_bytes).expect("write model.safetensors");

        // Write a huge sibling `fp8_scales.safetensors` that MUST be ignored by planner accounting.
        std::fs::write(
            dir.join("fp8_scales.safetensors"),
            vec![0u8; 4 * 1024 * 1024],
        )
        .expect("write fp8_scales.safetensors");

        let profile = ModelProfile::from_local_dir(&dir).expect("cohere_asr_v2 local profile");
        assert_eq!(profile.architecture, ModelArchitecture::CohereAsrV2);
        assert_eq!(profile.kind, ModelKind::Transcription);
        assert_eq!(
            profile.max_position_embeddings,
            cohere_asr_v2::DEFAULT_MAX_LENGTH
        );
        assert!(profile.asr_per_chunk_workspace_bytes > 0);
        assert!(profile.asr_per_stream_decoder_bytes > 0);
        assert_eq!(
            profile.total_download_bytes,
            st_bytes.len() as u64,
            "fp8_scales.safetensors must be excluded from total_download_bytes"
        );
        assert!(
            profile.resident_weight_bytes < 4 * 1024 * 1024,
            "fp8_scales.safetensors must be excluded from resident_weight_bytes"
        );

        let host = mock_host(64, true);
        let plan = plan_runtime(&host, &profile, &PlannerConstraints::default());
        assert_eq!(plan.prefix_cache_budget_bytes, 0);
        assert_eq!(plan.drafter_weight_bytes, 0);
        assert_eq!(plan.kv_bytes_per_token, 0);
        assert!(plan.fits_safe_budget);
        assert!(plan.estimated_peak_uma_bytes > profile.resident_weight_bytes);
        assert!(
            plan.rationale
                .iter()
                .any(|r| r.contains("lookup_window = 0")),
            "expected lookup_window = 0 rationale, got {:?}",
            plan.rationale
        );

        let rendered = format_plan_report(&plan, "--model /tmp/asr");
        assert!(rendered.contains("cohere_asr_v2"), "{rendered}");
        assert!(rendered.contains("transcription"), "{rendered}");
        assert!(
            rendered.contains("genie transcribe --model /tmp/asr"),
            "{rendered}"
        );
        assert!(rendered.contains("prefix-cache hot    : 0 B"), "{rendered}");

        // Remote metadata also ignores `fp8_scales.safetensors` and detects Transcription.
        let spec = hub::parse_hf_repo_spec("CohereLabs/cohere-transcribe-2.0-nano").unwrap();
        let remote = RemoteModelMetadata {
            spec,
            config_json: nano_cfg.to_string(),
            index_json: None,
            files: vec![
                hub::RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: 900 * MIB,
                },
                hub::RemoteRepoFile {
                    path: "fp8_scales.safetensors".to_string(),
                    size_bytes: 50 * MIB,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let remote_profile =
            ModelProfile::from_remote_metadata(&remote).expect("cohere_asr_v2 remote profile");
        assert_eq!(remote_profile.architecture, ModelArchitecture::CohereAsrV2);
        assert_eq!(remote_profile.kind, ModelKind::Transcription);
        assert_eq!(remote_profile.total_download_bytes, 900 * MIB);
        let remote_plan = plan_runtime(&host, &remote_profile, &PlannerConstraints::default());
        assert_eq!(remote_plan.prefix_cache_budget_bytes, 0);
        assert!(remote_plan.fits_safe_budget);

        // Tight 8 GiB Mac: OS reserve is 2 GiB (usable = 6 GiB, post_os = 4 GiB, safe = 3.5 GiB).
        // Auto-selected batch size for a 2.8 GiB ASR model must scale down so `fits_safe_budget` holds.
        let tight_8g_host = mock_host(8, false);
        let mut tight_asr = remote_profile.clone();
        tight_asr.resident_weight_bytes = 2800 * MIB;
        let tight_plan = plan_runtime(&tight_8g_host, &tight_asr, &PlannerConstraints::default());
        assert!(
            tight_plan.fits_safe_budget,
            "8 GiB tight-UMA auto batch selection must never violate fits_safe_budget (peak={}, budget={})",
            tight_plan.estimated_peak_uma_bytes,
            tight_8g_host
                .safe_budget_bytes()
                .saturating_add(SCRATCH_RESERVE_BYTES),
        );
        assert!(
            tight_plan.concurrency < cohere_asr_v2::DEFAULT_MAX_BATCH_CHUNKS,
            "tight 8 GiB Mac should scale down auto batch concurrency below default {}, got {}",
            cohere_asr_v2::DEFAULT_MAX_BATCH_CHUNKS,
            tight_plan.concurrency
        );
        assert!(
            tight_plan.estimated_peak_uma_bytes
                <= tight_8g_host
                    .safe_budget_bytes()
                    .saturating_add(SCRATCH_RESERVE_BYTES)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remote_cohere_asr_v2_rejects_malformed_config_instead_of_zero_workspace() {
        let spec = hub::parse_hf_repo_spec("CohereLabs/cohere-transcribe-2.0-nano").unwrap();
        // Valid top-level architecture detection, but missing required encoder/decoder/alignment blocks.
        let malformed = RemoteModelMetadata {
            spec,
            config_json: r#"{"model_type":"cohere_asr_v2","architectures":["CohereAsrV2ForConditionalGeneration"]}"#.to_string(),
            index_json: None,
            files: vec![hub::RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: 900 * MIB,
            }],
            safetensors_headers: HashMap::new(),
        };
        let err = ModelProfile::from_remote_metadata(&malformed).expect_err(
            "malformed cohere_asr_v2 remote config.json must fail instead of returning 0 workspace",
        );
        assert!(
            err.contains("cohere_asr_v2"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn muse_glimmer_split_kv_and_36gb_vs_64gb_feasibility() {
        let layer_types: Vec<&str> = (0..52)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let layer_rope_theta: Vec<f64> = layer_types
            .iter()
            .map(|&k| {
                if k == "full_attention" {
                    0.0
                } else {
                    500_000.0
                }
            })
            .collect();
        let cfg_json = json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" },
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "layer_types": layer_types,
                "layer_rope_theta": layer_rope_theta,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "hidden_activation": "silu",
                "attention_bias": false,
                "tie_word_embeddings": false,
                "bos_token_id": 200000,
                "eos_token_id": [200001, 200008],
                "pad_token_id": 200018
            }
        })
        .to_string();

        let spec = hub::parse_hf_repo_spec("gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic")
            .expect("valid repo spec");
        // Realistic 4bit-dynamic: ~17.5 GiB text + ~3.6 GiB BF16 vision = ~21.1 GiB, plus 5.16 GiB bundled drafter.
        let model_bytes = 21 * GIB + 100 * MIB;
        let drafter_bytes = 5 * GIB + 164 * MIB;
        let remote = RemoteModelMetadata {
            spec,
            config_json: cfg_json,
            index_json: None,
            files: vec![
                RemoteRepoFile {
                    path: "model-00001.safetensors".to_string(),
                    size_bytes: model_bytes,
                },
                RemoteRepoFile {
                    path: "speculator/config.json".to_string(),
                    size_bytes: 1024,
                },
                RemoteRepoFile {
                    path: "speculator/model.safetensors".to_string(),
                    size_bytes: drafter_bytes,
                },
            ],
            safetensors_headers: HashMap::new(),
        };

        let profile =
            ModelProfile::from_remote_metadata(&remote).expect("muse_glimmer remote profile");
        assert_eq!(profile.architecture, ModelArchitecture::MuseGlimmer);
        assert_eq!(
            profile.full_attention_layers, 13,
            "ONLY 13 global NoPE layers should be paged in KvPagePool, not all 52!"
        );
        assert_eq!(profile.gdn_layers, 39, "39 local SWA-2048 ring layers");
        // 13 * 2 (K+V) * 2 (kv_heads) * 128 (head_dim) * 2 (BF16) = 13,312 bytes/tok (13 KiB/tok).
        assert_eq!(profile.kv_bytes_per_token(KvFormat::Bf16), 13_312);
        // 39 local SWA rings at ring_cap = 2048 + 1024 = 3072: 39 * 3 MiB = 117 MiB/seq!
        let swa_per_seq =
            (profile.gdn_layers as u64) * profile.state_bytes_per_layer(KvFormat::Bf16);
        assert_eq!(swa_per_seq, 39 * 3 * MIB);
        assert_eq!(profile.bundled_speculator_bytes, drafter_bytes);

        // 1. 64 GB Mac: full weights + 5.16 GiB drafter fits comfortably!
        let host_64g = mock_host(64, true);
        let plan_64g = plan_runtime(&host_64g, &profile, &PlannerConstraints::default());
        assert!(
            plan_64g.fits_safe_budget,
            "64 GB Mac should fit 4bit-dynamic + drafter cleanly"
        );
        assert!(plan_64g.warning.is_none());
        assert!(
            plan_64g.context >= 131_072,
            "64 GB Mac should achieve >= 128k context, got {}",
            plan_64g.context
        );
        assert!(plan_64g
            .rationale
            .iter()
            .any(|r| r.contains("Split KV: 13")));

        // 2. 36 GB Mac WITH drafter: safe budget is ~22.9 GiB, weights + drafter = ~26.3 GiB -> warns with --no-speculative!
        let host_36g = mock_host(36, false);
        let plan_36g_with_spec = plan_runtime(&host_36g, &profile, &PlannerConstraints::default());
        assert!(!plan_36g_with_spec.fits_safe_budget);
        let warn = plan_36g_with_spec
            .warning
            .as_deref()
            .expect("36 GB Mac with drafter must emit warning");
        assert!(
            warn.contains("--no-speculative"),
            "36 GB warning must recommend --no-speculative, got: {warn}"
        );

        // 3. 36 GB Mac WITHOUT drafter (--no-speculative): 21.1 GiB fits within ~22.9 GiB safe budget!
        let constraints_no_spec = PlannerConstraints {
            speculative_disabled: true,
            ..Default::default()
        };
        let plan_36g_no_spec = plan_runtime(&host_36g, &profile, &constraints_no_spec);
        assert_eq!(plan_36g_no_spec.drafter_weight_bytes, 0);
        assert!(
            plan_36g_no_spec.fits_safe_budget,
            "36 GB Mac with --no-speculative should fit within safe UMA budget"
        );
        assert!(plan_36g_no_spec.warning.is_none());
    }
}
