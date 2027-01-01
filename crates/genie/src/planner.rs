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

use blocks::{
    self, ExpertHotsetProfile, ExpertResidencyPolicy, HotsetKneeInputs, LayerExpertSpec,
    MoeStepWorkload,
};
use engine::{ActivationFormat, CachedStateFormat};
use joint_schema::{
    detect_joint_head, joint_head_weights_size_bytes, JointHeadDetection, JOINT_HEAD_CONFIG_FILE,
    JOINT_HEAD_WEIGHTS_FILE,
};
use metal::identity::GpuFamily;
use metal::kv_pool::KvFormat;
use metal::nn::moe_pool::MoeSlotPrecision;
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

/// 1 MiB in bytes (used in planner test fixtures).
#[cfg(test)]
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

/// Runtime scratch reserve in bytes (`512 MiB`), mirrored from `blocks::moe_cache`.
const SCRATCH_RESERVE_BYTES: u64 = blocks::DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES;

/// Speculative burst verify width (`MAX_SPEC_WIDTH = 16`) for coupon-collector
/// `B_moe_sustain` working-set sizing.
const MAX_SPEC_BURST_WIDTH: usize = 16;

/// Viable multi-turn context window (`32K`) below which the planner steps
/// `B_moe_sustain` down only if it cannot fit even [`MINIMAL_SESSION_CONTEXT`].
const VIABLE_MULTITURN_CONTEXT: usize = 32_768;

/// Minimal session context window (`16 * PLANNER_CONTEXT_ALIGN = 16K`) triggering
/// linear MoE reservation step-down from `B_moe_sustain` toward `B_moe_min`.
const MINIMAL_SESSION_CONTEXT: usize = 16 * PLANNER_CONTEXT_ALIGN;

/// Number of linear step-down intervals between `B_moe_sustain` and `B_moe_min`
/// when `B_moe_sustain` cannot fit [`MINIMAL_SESSION_CONTEXT`] or exceeds budget.
const MOE_STEPDOWN_STEPS: usize = 16;

/// Single-model co-residency divisor (`1`) passed to `blocks::post_context_auto_pool_budget_bytes`.
/// Each model plans against the full host UMA budget; `ModelManager` eviction
/// arbitrates multi-model co-residency dynamically when combined footprints exceed safe UMA.
const PLANNER_SINGLE_MODEL_CO_RESIDENCY: usize = 1;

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

/// Bounded count of Genie-owned resident bytes that will actually be reclaimed
/// before or when the target model runs (for example, evictable loaded models
/// tracked by [`crate::registry::ModelManager`], capped by this process's live
/// kernel `phys_footprint`).
///
/// # Safety / OOM Contract
///
/// [`HostProfile::live_genie_ceiling_bytes_from_snapshot`] and
/// [`HostProfile::live_genie_ceiling_bytes_with_held`] subtract this value
/// unconditionally from both `wired_bytes` and `occupied_other` inside
/// `metal::os::compute_live_wireable_genie_ceiling_for_device`. Callers MUST
/// only construct a non-zero value via [`EvictableBytes::bounded`] using bytes
/// belonging to genuinely evictable Genie models — never the unbounded daemon
/// footprint or non-evictable co-resident models — or the live UMA ceiling will
/// overstate available host memory and risk Metal allocation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictableBytes(u64);

impl EvictableBytes {
    /// Zero reclaimable bytes (use when no evictable models are held or after
    /// victim eviction has already completed).
    pub const ZERO: Self = Self(0);

    /// Construct a bounded evictable-byte credit clamped to the smaller of the
    /// daemon's measured kernel physical footprint (`process_footprint_bytes`)
    /// and the scheduler's tracked evictable model footprint
    /// (`reclaimable_model_bytes`).
    ///
    /// Clamping by both terms prevents over-crediting unallocated peak KV
    /// reserves (`reclaimable_model_bytes > process_footprint_bytes`) as well
    /// as crediting persistent daemon heap when no evictable model is loaded
    /// (`reclaimable_model_bytes == 0`).
    pub const fn bounded(process_footprint_bytes: u64, reclaimable_model_bytes: u64) -> Self {
        if process_footprint_bytes < reclaimable_model_bytes {
            Self(process_footprint_bytes)
        } else {
            Self(reclaimable_model_bytes)
        }
    }

    /// Return the bounded byte count.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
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
        blocks::usable_uma_bytes(self.working_set_bytes, self.total_uma_bytes) as u64
    }

    /// macOS XNU anonymous VM compressor ceiling `B_anon_ceil = min(B_usable, 3/5 * B_UMA)`.
    pub fn anon_vm_ceiling_bytes(&self) -> u64 {
        blocks::anon_vm_ceiling_bytes(self.working_set_bytes, self.total_uma_bytes) as u64
    }

    /// Explicit OS and concurrent desktop-application memory reserve (`max(10% UMA, 2 GiB)`),
    /// stacked on top of the 25% outside `usable_uma_bytes` so at least 35% of
    /// total UMA stays free for macOS, IDEs, browsers, and other workloads.
    pub fn os_reserve_bytes(&self) -> u64 {
        blocks::os_reserve_bytes(self.total_uma_bytes)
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

    /// Compute the live wireable UMA ceiling from a caller-supplied [`metal::os::HostVmSnapshot`],
    /// crediting back `evictable_bytes` currently wired/allocated by evictable
    /// Genie models that can be reclaimed before the target model runs.
    ///
    /// See [`EvictableBytes`] for the OOM-safety precondition on `evictable_bytes`.
    pub fn live_genie_ceiling_bytes_from_snapshot(
        &self,
        snapshot: metal::os::HostVmSnapshot,
        evictable_bytes: EvictableBytes,
        is_streaming_shards: bool,
    ) -> Option<u64> {
        metal::os::compute_live_wireable_genie_ceiling_for_device(
            snapshot,
            evictable_bytes.as_u64(),
            self.os_reserve_bytes(),
            Some(self.working_set_bytes),
            is_streaming_shards,
        )
    }

    /// Query the live wireable UMA ceiling on the current macOS host via
    /// `metal::os::live_wireable_genie_ceiling_for_device`, crediting back
    /// `evictable_bytes` held by evictable Genie models, while bounding against
    /// XNU's managed page pool (`vm.pages`), Metal's `working_set_bytes`, and
    /// XNU's VFS UBC file-cache floor when `is_streaming_shards` is true.
    ///
    /// See [`EvictableBytes`] for the OOM-safety precondition on `evictable_bytes`.
    pub fn live_genie_ceiling_bytes_with_held(
        &self,
        evictable_bytes: EvictableBytes,
        is_streaming_shards: bool,
    ) -> Option<u64> {
        let snapshot = metal::os::host_vm_snapshot()?;
        self.live_genie_ceiling_bytes_from_snapshot(snapshot, evictable_bytes, is_streaming_shards)
    }

    /// Query the live wireable UMA ceiling on the current macOS host without
    /// crediting back any in-process Genie allocations ([`EvictableBytes::ZERO`]).
    /// Return whether the host should reserve `B_ubc_reserve` (`is_streaming_shards = true`)
    /// when computing its live wireable UMA ceiling for `model`.
    ///
    /// Zero-copy `MAP_PRIVATE` GGUF backbones consist of read-only file-backed clean pages
    /// rather than anonymous `SlotPool` allocations; when their full-resident weights plus
    /// minimal single-lane session state fit inside the non-streaming physical safe ceiling,
    /// they run zero-copy full-resident and must not incur the `10%` `B_ubc_reserve` penalty.
    pub fn should_reserve_streaming_ubc(
        &self,
        model: &ModelProfile,
        constraints: &PlannerConstraints,
        evictable_bytes: EvictableBytes,
    ) -> bool {
        if !model.architecture.supports_expert_streaming()
            || constraints.expert_residency == ExpertResidencyPolicy::ForceResident
        {
            return false;
        }
        if model.is_zero_copy_gguf && constraints.expert_residency == ExpertResidencyPolicy::Auto {
            let non_stream_live = self.live_genie_ceiling_bytes_with_held(evictable_bytes, false);
            let non_stream_safe = match non_stream_live {
                Some(live) => self
                    .safe_budget_bytes()
                    .min(live.saturating_sub(SCRATCH_RESERVE_BYTES)),
                None => self.safe_budget_bytes(),
            };
            let min_ctx = constraints
                .context
                .unwrap_or_else(|| MINIMAL_SESSION_CONTEXT.min(model.default_target_context()))
                .max(1);
            let probe_conc = constraints.concurrency.unwrap_or(1).max(1) as u64;
            let min_kv =
                constraints
                    .kv_format
                    .unwrap_or(if model.architecture.supports_int8_kv() {
                        KvFormat::Int8
                    } else {
                        KvFormat::Bf16
                    });
            let min_session = model
                .session_state_bytes_per_lane(min_ctx, min_kv)
                .saturating_mul(probe_conc);
            let drafter_bytes = if constraints.speculative_disabled {
                0
            } else if constraints.external_drafter_bytes > 0 {
                constraints.external_drafter_bytes
            } else {
                model.bundled_speculator_bytes
            };
            let full_weights = model.resident_weight_bytes.saturating_add(drafter_bytes);
            if full_weights.saturating_add(min_session) <= non_stream_safe {
                return false;
            }
        }
        true
    }

    pub fn live_genie_ceiling_bytes_for_streaming(&self, is_streaming_shards: bool) -> Option<u64> {
        self.live_genie_ceiling_bytes_with_held(EvictableBytes::ZERO, is_streaming_shards)
    }

    /// Hardware-derived `(uma_bandwidth_bytes_per_sec, nvme_bandwidth_bytes_per_sec)`
    /// pair for empirical [`ExpertHotsetProfile`] v2 mass-knee sizing.
    pub fn estimated_uma_and_nvme_bandwidth_bytes_per_sec(&self) -> (f64, f64) {
        let chip = self.chip_name.to_ascii_lowercase();
        let is_ultra = chip.contains("ultra");
        let is_max = chip.contains("max");
        let is_pro = chip.contains("pro");
        let uma_bw = if is_ultra {
            if chip.contains("m5") || chip.contains("m4") {
                1092.0e9
            } else if chip.contains("m3") {
                819.0e9
            } else {
                800.0e9
            }
        } else if is_max {
            if chip.contains("m5") || chip.contains("m4") {
                if self.total_uma_bytes > 0 && self.total_uma_bytes <= 36 * GIB {
                    410.0e9
                } else {
                    546.0e9
                }
            } else if chip.contains("m3") {
                if self.total_uma_bytes > 0 && self.total_uma_bytes <= 36 * GIB {
                    300.0e9
                } else {
                    400.0e9
                }
            } else {
                400.0e9
            }
        } else if is_pro {
            if chip.contains("m5") || chip.contains("m4") {
                273.0e9
            } else if chip.contains("m3") {
                150.0e9
            } else {
                200.0e9
            }
        } else if chip.contains("m5") {
            153.0e9
        } else if chip.contains("m4") {
            120.0e9
        } else if chip.contains("m3") || chip.contains("m2") {
            100.0e9
        } else if chip.contains("m1") {
            68.25e9
        } else if self.supports_tensor_ops {
            273.0e9
        } else if self.gpu_family_label.contains("apple9") {
            150.0e9
        } else {
            100.0e9
        };
        let nvme_bw = if is_ultra || is_max || is_pro {
            6.0e9
        } else {
            3.0e9
        };
        (uma_bw, nvme_bw)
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
    TinyAsr,
    MuseGlimmer,
    DeepSeekV4Flash,
    MistralLarge5,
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
            Self::TinyAsr => "tinyasr",
            Self::MuseGlimmer => "muse_glimmer",
            Self::DeepSeekV4Flash => deepseek_v4_flash::ARCHITECTURE,
            Self::MistralLarge5 => "mistral_large5",
        }
    }

    pub fn supports_int8_kv(self) -> bool {
        !matches!(
            self,
            Self::Hy4Flash | Self::CohereAsrV2 | Self::TinyAsr | Self::DeepSeekV4Flash
        )
    }

    pub fn has_gdn_cached_state(self) -> bool {
        matches!(self, Self::Qwen4Moe | Self::Qwen35 | Self::CloverMoe)
    }

    pub fn supports_expert_streaming(self) -> bool {
        matches!(
            self,
            Self::Inkling2Loop
                | Self::Hy4Flash
                | Self::CloverMoe
                | Self::Qwen4Moe
                | Self::MiniCpm5Moe
                | Self::DeepSeekV4Flash
                | Self::MistralLarge5
        )
    }
}

/// Architecture-exact memory geometry extracted from either a local directory
/// or lightweight remote Hugging Face metadata (without downloading weights).
#[derive(Debug, Clone)]
pub struct ModelProfile {
    pub source_label: String,
    pub is_remote: bool,
    /// True when the checkpoint is a zero-copy `MAP_PRIVATE` GGUF backbone whose
    /// full-resident weight footprint consists of read-only file-backed clean pages
    /// rather than anonymous `StorageModeShared` `SlotPool` allocations.
    pub is_zero_copy_gguf: bool,
    pub kind: ModelKind,
    pub architecture: ModelArchitecture,
    /// True when the checkpoint exposes an active multimodal vision encoder
    /// (not disabled via `--no-vision`, and with a compatible `mmproj` for GGUF).
    pub supports_vision: bool,
    /// True when the checkpoint exposes active video input support
    /// (`supports_vision && architecture == ModelArchitecture::MuseGlimmer`).
    pub supports_video: bool,
    pub quant_label: String,
    pub max_position_embeddings: usize,
    pub full_attention_layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Fixed per-token KV bytes override for architectures whose KV layout is
    /// not `2 * layers * kv_heads * head_dim * elem_bytes` (e.g. `hy_v4_flash` DSA).
    pub fixed_kv_bytes_per_token: Option<u64>,
    /// Additional per-token KV-side bytes (e.g. `mistral_large5` FP16 DSA indexer
    /// keys across full-attention layers) added on top of `kv_bytes_per_token(kv_format)`.
    pub extra_kv_bytes_per_token: u64,
    /// Lazy-loaded vision tower weight reserve (e.g. `~3.11 GiB` Pixtral ViT on
    /// `mistral_large5`, excluded from text-only GPU UMA and transparently displayed).
    pub lazy_vision_weight_bytes: u64,
    pub gdn_layers: usize,
    /// Per-layer FP32 GDN convolution state bytes (`0` for non-GDN architectures).
    pub gdn_conv_bytes_per_layer: u64,
    /// Per-layer live recurrent or SWA ring-buffer bytes when `kv_format == KvFormat::Bf16`.
    /// For GDN architectures (`architecture.has_gdn_cached_state()`), this holds total
    /// FP32 live state bytes (`conv + recurrent`); `cached_gdn_snapshot_bytes` subtracts
    /// `gdn_conv_bytes_per_layer` from it to recover exact FP32 recurrent state bytes.
    pub gdn_state_bytes_per_layer_bf16: u64,
    /// Per-layer live recurrent or SWA ring-buffer bytes when `kv_format == KvFormat::Int8`
    /// (equals `gdn_state_bytes_per_layer_bf16` for FP32 GDN architectures; differs for
    /// architectures with Int8-quantized SWA ring buffers such as `inkling2_loop`).
    pub gdn_state_bytes_per_layer_int8: u64,
    /// Per-lane self-speculative staging buffers (`clover_moe` deferred GDN staging
    /// + GPU response penalty count table; `0` for non-Clover architectures).
    pub self_spec_staging_bytes_per_lane: u64,
    /// GPU-resident model weights (excluding disk-backed PLE / NVMe Engrams,
    /// including `joint_head_weight_bytes` when `kind == ModelKind::Decision`
    /// and post-normalization routed expert GPU bytes for MoE architectures).
    pub resident_weight_bytes: u64,
    /// Verbatim BF16 `joint_head.safetensors` bytes for `ModelKind::Decision` checkpoints.
    pub joint_head_weight_bytes: u64,
    /// Disk-backed weights streamed on demand (Qwen4 PLE or Hy4 NVMe Engrams).
    pub disk_backed_weight_bytes: u64,
    pub disk_backed_label: Option<&'static str>,
    /// Optional MoE split for streamable architectures (`inkling2_loop`,
    /// `hy_v4_flash`, `clover_moe`, `qwen4_moe`, `minicpm5_moe`).
    /// `non_expert_weight_bytes` includes `joint_head_weight_bytes` for
    /// `ModelKind::Decision` and excludes disk-backed PLE / Engram tables.
    pub non_expert_weight_bytes: Option<u64>,
    /// Exact post-normalization GPU slot bytes across all routed experts
    /// (`sum_l num_experts * MoeSlotPrecision::bytes_per_expert()`).
    pub routed_expert_weight_bytes: Option<u64>,
    /// Per-MoE-layer geometry (`num_experts`, `top_k`, post-normalization GPU
    /// `bytes_per_expert`, `visit_weight`) for streamable MoE architectures.
    pub moe_layer_specs: Vec<LayerExpertSpec>,
    /// Shared cross-layer split-interleave staging bytes required when streamed
    /// (`0` for native `SplitAffine`/`SplitBf16`/`SplitF32` or fused-interleaved layouts).
    pub moe_shared_staging_bytes: u64,
    pub bundled_speculator_bytes: u64,
    pub bundled_speculator_label: Option<String>,
    /// True when `bundled_speculator_bytes` / `bundled_speculator_label`
    /// describe built-in native MTP weights (already inside top-level shards)
    /// rather than an external bundled drafter directory.
    pub bundled_speculator_is_native_mtp: bool,
    /// Optional built-in native MTP fallback bytes/label when a dual-speculator
    /// checkpoint carries BOTH `mtp.*` weights and a bundled external drafter
    /// (`speculator/`). On hosts where the bundled drafter cannot stay 100%
    /// `FullResident` alongside all routed MoE experts under static physical UMA,
    /// `plan_runtime` automatically selects this built-in MTP fallback.
    pub native_mtp_fallback_bytes: u64,
    pub native_mtp_fallback_label: Option<String>,
    pub total_download_bytes: u64,
    /// Per-chunk FastConformer encoder, alignment, and decoder self/cross-KV workspace bytes
    /// (`0` for non-ASR models).
    pub asr_per_chunk_workspace_bytes: u64,
    /// Fixed single-stream ASR decoder scratch bytes (`0` for non-ASR models;
    /// self-KV and cross-KV scale per chunk in `asr_per_chunk_workspace_bytes`).
    pub asr_per_stream_decoder_bytes: u64,
}

/// Merge auto-resolved Hugging Face GGUF auxiliary paths (`ple_path`, `mmproj_path`)
/// with explicit CLI flags, keeping explicit CLI overrides (`--ple` / `--gguf-shard`,
/// `--mmproj`, `--no-vision`) authoritative.
pub(crate) fn merge_resolved_hf_aux(
    resolved: &hub::ResolvedHfModel,
    extra_gguf_shards: &[PathBuf],
    mmproj_path: Option<&Path>,
    disable_vision: bool,
) -> (Vec<PathBuf>, Option<PathBuf>) {
    let mut merged_shards = extra_gguf_shards.to_vec();
    if let Some(ref ple) = resolved.ple_path {
        let explicit_has_ple = merged_shards
            .iter()
            .any(|p| p == ple || matches!(blocks::gguf::is_ple_only_shard(p), Ok(true)));
        if !explicit_has_ple {
            merged_shards.push(ple.clone());
        }
    }
    let merged_mmproj = if disable_vision {
        None
    } else if let Some(explicit) = mmproj_path {
        Some(explicit.to_path_buf())
    } else {
        resolved.mmproj_path.clone()
    };
    (merged_shards, merged_mmproj)
}

/// Merge an auto-resolved Hugging Face GGUF drafter path (`dfly-*.gguf` /
/// `dspark-*.gguf`) when no explicit drafter override is active and
/// `--no-speculative` is unset.
pub(crate) fn merge_resolved_hf_drafter(
    resolved: &hub::ResolvedHfModel,
    explicit_drafter: Option<&Path>,
    explicit_drafter_hf: Option<&hub::HfRepoSpec>,
    speculative_disabled: bool,
) -> Option<PathBuf> {
    if speculative_disabled || explicit_drafter.is_some() || explicit_drafter_hf.is_some() {
        return None;
    }
    resolved.drafter_path.clone()
}

fn is_trailing_qwen4_mtp_tensor(name: &str, num_hidden_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((idx_str, _)) = rest.split_once('.') else {
        return false;
    };
    idx_str
        .parse::<usize>()
        .is_ok_and(|layer_idx| layer_idx >= num_hidden_layers)
}

pub(crate) fn validate_qwen4_mmproj_header(
    path: &Path,
    meta: &blocks::gguf::MmprojHeaderMetadata,
    hidden_size: usize,
) -> Result<blocks::gguf::GgufFile, String> {
    if meta.projector_type != qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE {
        return Err(format!(
            "incompatible --mmproj '{}': expected clip.projector_type '{}', got '{}'",
            path.display(),
            qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE,
            meta.projector_type
        ));
    }
    if meta.projection_dim != hidden_size {
        return Err(format!(
            "incompatible --mmproj '{}': projection_dim ({}) != backbone hidden_size ({hidden_size})",
            path.display(),
            meta.projection_dim
        ));
    }
    let file = blocks::gguf::GgufFile::open(path)
        .map_err(|err| format!("cannot open --mmproj '{}': {err}", path.display()))?;
    if qwen4::has_deepstack_features(&file) {
        return Err(format!(
            "incompatible --mmproj '{}': Qwen4 does not support deepstack visual features",
            path.display()
        ));
    }
    Ok(file)
}

pub(crate) fn open_local_gguf_shard_set(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
) -> Result<blocks::gguf::GgufShardSet, String> {
    let discovered =
        blocks::gguf::discover_gguf_shards_with_auxiliary(model_path, extra_gguf_shards)
            .map_err(|err| format_gguf_discovery_error(&err))?;
    let mut aux_shards = extra_gguf_shards.to_vec();
    if let Some(ple) = discovered.ple_shard {
        if !aux_shards.contains(&ple) {
            aux_shards.push(ple);
        }
    }
    blocks::gguf::GgufShardSet::open_explicit(&discovered.backbone_shards, &aux_shards)
        .map_err(|err| format_gguf_discovery_error(&err))
}

fn remote_mmproj_compatible_bytes(
    file: &blocks::gguf::GgufFile,
    expected_projector: &str,
    expected_hidden_size: usize,
) -> u64 {
    let projector = match (
        file.metadata_str("clip.projector_type"),
        file.metadata_str("clip.vision.projector_type"),
    ) {
        (Some(a), Some(b)) if a != b => return 0,
        (Some(a), _) | (None, Some(a)) => a,
        (None, None) => return 0,
    };
    if projector != expected_projector {
        return 0;
    }
    let Some(proj_dim) = file
        .metadata("clip.vision.projection_dim")
        .and_then(blocks::gguf::GgufMetadataValue::as_u64_lossless)
        .and_then(|v| usize::try_from(v).ok())
    else {
        return 0;
    };
    if proj_dim != expected_hidden_size {
        return 0;
    }
    if expected_projector == qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE
        && qwen4::has_deepstack_features(file)
    {
        return 0;
    }
    file.tensor_bytes()
}

pub(crate) fn format_speculator_draft_as_model_error(
    path_display: &str,
    file: &blocks::gguf::GgufFile,
) -> String {
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("drafter");
    let kind = if arch == hy4_flash::HY4_DFLY_GGUF_ARCHITECTURE {
        "DFly2.1 speculative drafter"
    } else {
        "DSpark/DFlash speculative drafter"
    };
    format!(
        "'{path_display}' is a {kind} GGUF file (general.architecture='{arch}'); pass the backbone .gguf shard to --model and this file to --speculative"
    )
}

fn is_routed_moe_gguf_tensor(name: &str) -> bool {
    name.contains("ffn_gate_exps")
        || name.contains("ffn_up_exps")
        || name.contains("ffn_gate_up_exps")
        || name.contains("ffn_down_exps")
}

fn is_float_ggml_type(ty: blocks::gguf::GgmlType) -> bool {
    matches!(
        ty,
        blocks::gguf::GgmlType::F32 | blocks::gguf::GgmlType::F16 | blocks::gguf::GgmlType::Bf16
    )
}

fn validate_gguf_ple_tensor_type(arch: &str, ty: blocks::gguf::GgmlType) -> Result<(), String> {
    let supported = match arch {
        qwen4::GGUF_ARCHITECTURE => matches!(
            ty,
            blocks::gguf::GgmlType::Iq4Nl
                | blocks::gguf::GgmlType::Q8_0
                | blocks::gguf::GgmlType::Bf16
        ),
        hy4_flash::HY4_GGUF_ARCHITECTURE => matches!(ty, blocks::gguf::GgmlType::Bf16),
        deepseek_v4_flash::ARCHITECTURE => matches!(ty, blocks::gguf::GgmlType::Iq4Nl),
        _ => false,
    };
    if supported {
        Ok(())
    } else {
        Err(format!(
            "unsupported PLE/Engram GGUF tensor '{}' with ggml_type {} for architecture '{arch}'",
            blocks::gguf::PLE_TENSOR_NAME,
            ty.name().to_ascii_uppercase(),
        ))
    }
}

/// Fail fast on unsupported `(tensor_class, ggml_type)` pairs across all
/// supported GGUF architectures using the real 16-format `GgmlWeightFormat`
/// and 12-format `GgmlMoeFormat` sets, naming both the exact tensor name and
/// its `GgmlType`.
fn validate_gguf_backbone_tensor_types(
    shards: &blocks::gguf::GgufShardSet,
    arch: &str,
    num_hidden_layers: Option<usize>,
) -> Result<(), String> {
    for name in shards.tensor_names() {
        let Some(tensor) = shards.tensor(name) else {
            continue;
        };
        let ty = tensor.info.ggml_type;
        if name == blocks::gguf::PLE_TENSOR_NAME {
            validate_gguf_ple_tensor_type(arch, ty)?;
            continue;
        }
        if tensor.is_auxiliary {
            continue;
        }
        if arch == qwen4::GGUF_ARCHITECTURE
            && num_hidden_layers.is_some_and(|n| is_trailing_qwen4_mtp_tensor(name, n))
        {
            continue;
        }
        if is_routed_moe_gguf_tensor(name) {
            if mistral_large5::ggml_type_to_moe_format(ty).is_none() {
                return Err(format!(
                    "unsupported routed MoE GGUF tensor '{name}' with ggml_type {} (supported MoE formats: Q1_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, MXFP4)",
                    ty.name().to_ascii_uppercase(),
                ));
            }
        } else if tensor.info.dims.len() >= 2 {
            if !is_float_ggml_type(ty) && mistral_large5::ggml_type_to_weight_format(ty).is_none() {
                return Err(format!(
                    "unsupported dense GGUF tensor '{name}' with ggml_type {} (not supported by Genie dense GGML Metal kernels)",
                    ty.name().to_ascii_uppercase(),
                ));
            }
        } else if !is_float_ggml_type(ty) {
            return Err(format!(
                "unsupported 1D GGUF tensor '{name}' with ggml_type {} (expected F32, F16, or BF16)",
                ty.name().to_ascii_uppercase(),
            ));
        }
    }
    Ok(())
}

fn qwen4_ple_disk_label(ty: Option<blocks::gguf::GgmlType>) -> Option<&'static str> {
    match ty {
        Some(blocks::gguf::GgmlType::Bf16) => Some("PLE (NVMe BF16)"),
        Some(blocks::gguf::GgmlType::Q8_0) => Some("PLE (NVMe Q8_0)"),
        Some(blocks::gguf::GgmlType::Iq4Nl) => Some("PLE (NVMe IQ4_NL)"),
        Some(_) => Some("PLE (NVMe)"),
        None => None,
    }
}

pub(crate) fn discover_local_hy4_dfly_gguf(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    cfg: &hy4_flash::Hy4Config,
) -> Option<(PathBuf, blocks::gguf::DflyHeaderMetadata)> {
    match hy4_flash::discover_dfly2_gguf(model_path, extra_gguf_shards, cfg) {
        hy4_flash::Dfly2GgufDiscovery::Found { path, meta, .. } => return Some((path, meta)),
        hy4_flash::Dfly2GgufDiscovery::Invalid { path, reason } => {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                "ignoring incompatible local DFly2.1 GGUF '{}' during planning: {reason}",
                path.display()
            );
            return None;
        }
        hy4_flash::Dfly2GgufDiscovery::Absent => {}
    }
    // Check parent directory for subdir-repo layouts (`snapshots/<sha>/<variant>/model.gguf`
    // paired with root `snapshots/<sha>/dfly-Hy4.1-flash-BF16.gguf`).
    let base_dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let parent = base_dir.parent()?;
    match hy4_flash::discover_dfly2_gguf(parent, &[], cfg) {
        hy4_flash::Dfly2GgufDiscovery::Found { path, meta, .. } => Some((path, meta)),
        hy4_flash::Dfly2GgufDiscovery::Invalid { path, reason } => {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                "ignoring incompatible parent-dir DFly2.1 GGUF '{}' during planning: {reason}",
                path.display()
            );
            None
        }
        hy4_flash::Dfly2GgufDiscovery::Absent => None,
    }
}

fn discover_local_hy4_dfly_gguf_summary(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    cfg: &hy4_flash::Hy4Config,
) -> Option<(u64, String)> {
    let (path, meta) = discover_local_hy4_dfly_gguf(model_path, extra_gguf_shards, cfg)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dfly.gguf")
        .to_string();
    Some((meta.file_size_bytes, label))
}

fn remote_hy4_dfly_speculator(
    meta: &hub::RemoteGgufMetadata,
    cfg: &hy4_flash::Hy4Config,
) -> (Option<(u64, String)>, u64) {
    let Some(ref drafter_file) = meta.drafter_file else {
        return (None, 0);
    };
    let label_ref = meta.drafter_path.as_deref().unwrap_or("dfly.gguf");
    let dfly_cfg = match hy4_flash::Dfly2Config::from_gguf(drafter_file) {
        Ok(c) => c,
        Err(err) => {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                "ignoring incompatible remote DFly2.1 GGUF '{label_ref}' header during planning: {err}"
            );
            return (None, 0);
        }
    };
    if let Err(err) = dfly_cfg.validate_against_target(cfg) {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "ignoring incompatible remote DFly2.1 GGUF '{label_ref}' target match during planning: {err}"
        );
        return (None, 0);
    }
    let bytes = meta
        .drafter_size_bytes
        .unwrap_or_else(|| drafter_file.tensor_bytes());
    let label = meta
        .drafter_path
        .as_deref()
        .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
        .unwrap_or("dfly.gguf")
        .to_string();
    (Some((bytes, label)), bytes)
}

fn remote_dspark_speculator(
    meta: &hub::RemoteGgufMetadata,
    expected_hidden_size: usize,
    expected_num_layers: usize,
) -> (Option<(u64, String)>, u64) {
    let Some(ref drafter_file) = meta.drafter_file else {
        return (None, 0);
    };
    let label_ref = meta.drafter_path.as_deref().unwrap_or("dspark.gguf");
    if drafter_file.metadata_str("general.architecture") != Some("dflash") {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "ignoring remote DSpark GGUF '{label_ref}' with non-dflash architecture during planning"
        );
        return (None, 0);
    }
    let single_pass = drafter_file
        .metadata("dflash.hyper_connection.single_pass")
        .and_then(blocks::gguf::GgufMetadataValue::as_bool)
        .unwrap_or(false);
    if !single_pass {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "ignoring remote DSpark GGUF '{label_ref}' missing single_pass=true during planning"
        );
        return (None, 0);
    }
    let Some(dim) = drafter_file
        .metadata("dflash.embedding_length")
        .and_then(blocks::gguf::GgufMetadataValue::as_u64_lossless)
        .and_then(|v| usize::try_from(v).ok())
    else {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "ignoring remote DSpark GGUF '{label_ref}' missing dflash.embedding_length during planning"
        );
        return (None, 0);
    };
    if dim != expected_hidden_size {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "ignoring remote DSpark GGUF '{label_ref}' hidden_size mismatch ({dim} != {expected_hidden_size})"
        );
        return (None, 0);
    }
    let target_layers_ok = drafter_file
        .metadata("dflash.target_layers")
        .and_then(blocks::gguf::GgufMetadataValue::as_array)
        .is_some_and(|arr| {
            use blocks::gguf::GgufMetadataArray;
            match arr {
                GgufMetadataArray::U32(v) => {
                    !v.is_empty() && v.iter().all(|&l| (l as usize) < expected_num_layers)
                }
                GgufMetadataArray::I32(v) => {
                    !v.is_empty()
                        && v.iter()
                            .all(|&l| l >= 0 && (l as usize) < expected_num_layers)
                }
                GgufMetadataArray::U64(v) => {
                    !v.is_empty()
                        && v.iter()
                            .all(|&l| usize::try_from(l).is_ok_and(|x| x < expected_num_layers))
                }
                GgufMetadataArray::I64(v) => {
                    !v.is_empty()
                        && v.iter()
                            .all(|&l| usize::try_from(l).is_ok_and(|x| x < expected_num_layers))
                }
                _ => false,
            }
        });
    if !target_layers_ok {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "ignoring remote DSpark GGUF '{label_ref}' with invalid or out-of-range dflash.target_layers (expected < {expected_num_layers})"
        );
        return (None, 0);
    }
    let bytes = meta
        .drafter_size_bytes
        .unwrap_or_else(|| drafter_file.tensor_bytes());
    let label = meta
        .drafter_path
        .as_deref()
        .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
        .unwrap_or("dspark.gguf")
        .to_string();
    (Some((bytes, label)), bytes)
}

fn build_qwen4_gguf_moe_specs(
    cfg: &qwen4::Qwen4Config,
    shards: &blocks::gguf::GgufShardSet,
) -> (Vec<LayerExpertSpec>, u64) {
    let num_experts = cfg.text.num_experts;
    let top_k = cfg.text.num_experts_per_tok;
    let h = cfg.text.hidden_size;
    let moe_inter = cfg.text.moe_intermediate_size;
    if num_experts == 0 || top_k == 0 || moe_inter == 0 {
        return (Vec::new(), 0);
    }

    let mut specs = Vec::with_capacity(cfg.text.num_hidden_layers);
    let mut raw_routed_bytes = 0u64;
    for layer_idx in 0..cfg.text.num_hidden_layers {
        let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
        let Some(down_entry) = shards.tensor(&down_name).filter(|t| !t.is_auxiliary) else {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                model = qwen4::GGUF_ARCHITECTURE,
                "incomplete MoE layout in GGUF planner: missing '{down_name}' (falling back to non-split resident accounting)"
            );
            return (Vec::new(), 0);
        };
        let Ok(down_row_bytes) = down_entry.info.row_bytes() else {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                model = qwen4::GGUF_ARCHITECTURE,
                "incomplete MoE layout in GGUF planner: invalid row_bytes for '{down_name}' (falling back to non-split resident accounting)"
            );
            return (Vec::new(), 0);
        };
        let Some(down_raw_exp) = down_row_bytes
            .checked_mul(h as u64)
            .and_then(|v| usize::try_from(v).ok())
        else {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                model = qwen4::GGUF_ARCHITECTURE,
                "incomplete MoE layout in GGUF planner: byte-size overflow for '{down_name}' (falling back to non-split resident accounting)"
            );
            return (Vec::new(), 0);
        };

        let merged_name = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
        let (gate_raw_exp, up_raw_exp, layer_raw_bytes) =
            if let Some(merged_entry) = shards.tensor(&merged_name).filter(|t| !t.is_auxiliary) {
                let Ok(row_bytes) = merged_entry.info.row_bytes() else {
                    return (Vec::new(), 0);
                };
                let Some(half_exp) = row_bytes
                    .checked_mul(moe_inter as u64)
                    .and_then(|v| usize::try_from(v).ok())
                else {
                    return (Vec::new(), 0);
                };
                (
                    half_exp,
                    half_exp,
                    merged_entry
                        .info
                        .byte_len
                        .saturating_add(down_entry.info.byte_len),
                )
            } else {
                let gate_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
                let up_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
                let (Some(gate_entry), Some(up_entry)) = (
                    shards.tensor(&gate_name).filter(|t| !t.is_auxiliary),
                    shards.tensor(&up_name).filter(|t| !t.is_auxiliary),
                ) else {
                    return (Vec::new(), 0);
                };
                let (Ok(gate_row), Ok(up_row)) =
                    (gate_entry.info.row_bytes(), up_entry.info.row_bytes())
                else {
                    return (Vec::new(), 0);
                };
                let (Some(g_exp), Some(u_exp)) = (
                    gate_row
                        .checked_mul(moe_inter as u64)
                        .and_then(|v| usize::try_from(v).ok()),
                    up_row
                        .checked_mul(moe_inter as u64)
                        .and_then(|v| usize::try_from(v).ok()),
                ) else {
                    return (Vec::new(), 0);
                };
                (
                    g_exp,
                    u_exp,
                    gate_entry
                        .info
                        .byte_len
                        .saturating_add(up_entry.info.byte_len)
                        .saturating_add(down_entry.info.byte_len),
                )
            };

        let precision = MoeSlotPrecision::RawSplit {
            gate_stride: gate_raw_exp.next_multiple_of(16),
            up_stride: up_raw_exp.next_multiple_of(16),
            down_stride: down_raw_exp.next_multiple_of(16),
        };
        let Ok(bytes_per_expert) = precision.bytes_per_expert() else {
            return (Vec::new(), 0);
        };
        raw_routed_bytes = raw_routed_bytes.saturating_add(layer_raw_bytes);
        specs.push(LayerExpertSpec {
            num_experts,
            top_k,
            bytes_per_expert,
            visit_weight: 1,
        });
    }
    (specs, raw_routed_bytes)
}

fn build_deepseek_v4_gguf_profile(
    shards: &blocks::gguf::GgufShardSet,
    cfg: &deepseek_v4_flash::DeepSeekV4FlashConfig,
    mmproj_bytes: u64,
    bundled_speculator: Option<(u64, String)>,
    source_label: String,
    is_remote: bool,
    total_download_bytes: Option<u64>,
) -> ModelProfile {
    let (bundled_speculator_bytes, bundled_speculator_label) = match bundled_speculator {
        Some((bytes, label)) => (bytes, Some(label)),
        None => (0u64, None),
    };
    let backbone_bytes = deepseek_v4_flash::DeepSeekV4FlashConfig::backbone_weight_bytes(shards);
    let resident_weight_bytes = backbone_bytes.saturating_add(mmproj_bytes);
    let engram_nvme_bytes = deepseek_v4_flash::DeepSeekV4FlashConfig::engram_nvme_bytes(shards);
    let moe_layer_specs = cfg.moe_layer_specs(shards).unwrap_or_default();
    let (non_expert_weight_bytes, routed_expert_weight_bytes) = if moe_layer_specs.is_empty() {
        (None, None)
    } else {
        (
            Some(
                deepseek_v4_flash::DeepSeekV4FlashConfig::non_expert_backbone_bytes(shards)
                    .saturating_add(mmproj_bytes),
            ),
            Some(deepseek_v4_flash::DeepSeekV4FlashConfig::routed_expert_backbone_bytes(shards)),
        )
    };
    let headroom = deepseek_v4_flash::DEFAULT_SWA_CHUNK_HEADROOM;
    let swa_and_carry_bytes = cfg.session_state_bytes(0, headroom);
    let comp_bytes_1024 = cfg
        .session_state_bytes(PLANNER_CONTEXT_ALIGN, headroom)
        .saturating_sub(swa_and_carry_bytes);
    let fixed_kv_bytes_per_token = comp_bytes_1024.div_ceil(PLANNER_CONTEXT_ALIGN as u64);
    let quant_label = detect_gguf_quant_label(shards);
    let download_bytes = total_download_bytes.unwrap_or_else(|| {
        resident_weight_bytes
            .saturating_add(engram_nvme_bytes)
            .saturating_add(bundled_speculator_bytes)
    });

    ModelProfile {
        source_label,
        is_remote,
        kind: ModelKind::Generation,
        architecture: ModelArchitecture::DeepSeekV4Flash,
        supports_vision: mmproj_bytes > 0,
        supports_video: false,
        quant_label,
        max_position_embeddings: cfg.max_context_length,
        full_attention_layers: cfg.kv_source_layers.len(),
        kv_heads: 1,
        head_dim: cfg.head_dim,
        fixed_kv_bytes_per_token: Some(fixed_kv_bytes_per_token),
        extra_kv_bytes_per_token: 0,
        lazy_vision_weight_bytes: 0,
        gdn_layers: 1,
        gdn_conv_bytes_per_layer: 0,
        gdn_state_bytes_per_layer_bf16: swa_and_carry_bytes,
        gdn_state_bytes_per_layer_int8: swa_and_carry_bytes,
        self_spec_staging_bytes_per_lane: 0,
        resident_weight_bytes,
        joint_head_weight_bytes: 0,
        disk_backed_weight_bytes: engram_nvme_bytes,
        disk_backed_label: Some("Engram (NVMe IQ4_NL)"),
        non_expert_weight_bytes,
        routed_expert_weight_bytes,
        moe_layer_specs,
        moe_shared_staging_bytes: 0,
        bundled_speculator_bytes,
        bundled_speculator_label,
        bundled_speculator_is_native_mtp: false,
        native_mtp_fallback_bytes: 0,
        native_mtp_fallback_label: None,
        total_download_bytes: download_bytes,
        asr_per_chunk_workspace_bytes: 0,
        asr_per_stream_decoder_bytes: 0,
        is_zero_copy_gguf: true,
    }
}

fn build_qwen4_gguf_profile(
    shards: &blocks::gguf::GgufShardSet,
    cfg: &qwen4::Qwen4Config,
    mmproj_bytes: u64,
    source_label: String,
    is_remote: bool,
    total_download_bytes: Option<u64>,
) -> ModelProfile {
    let num_layers = cfg.text.num_hidden_layers;
    let mut backbone_bytes = 0u64;
    for name in shards.tensor_names() {
        if name == blocks::gguf::PLE_TENSOR_NAME || is_trailing_qwen4_mtp_tensor(name, num_layers) {
            continue;
        }
        if let Some(tensor) = shards.tensor(name) {
            if !tensor.is_auxiliary {
                backbone_bytes = backbone_bytes.saturating_add(tensor.info.byte_len);
            }
        }
    }
    let ple_tensor = shards.tensor(blocks::gguf::PLE_TENSOR_NAME);
    let ple_nvme_bytes = ple_tensor.map_or(0, |t| t.info.byte_len);
    let ple_type = ple_tensor.map(|t| t.info.ggml_type);
    let resident_weight_bytes = backbone_bytes.saturating_add(mmproj_bytes);
    let (moe_layer_specs, raw_routed_bytes) = build_qwen4_gguf_moe_specs(cfg, shards);
    let (non_expert_weight_bytes, routed_expert_weight_bytes) = if moe_layer_specs.is_empty() {
        (None, None)
    } else {
        (
            Some(
                backbone_bytes
                    .saturating_sub(raw_routed_bytes)
                    .saturating_add(mmproj_bytes),
            ),
            Some(raw_routed_bytes),
        )
    };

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
    let conv_bytes = (conv_state_elems as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
    let gdn_state_bytes =
        (conv_state_elems.saturating_add(rec_state_elems) as u64).saturating_mul(4);
    let quant_label = detect_gguf_quant_label(shards);
    let disk_backed_label = if ple_nvme_bytes > 0 {
        qwen4_ple_disk_label(ple_type)
    } else {
        None
    };
    let download_bytes = total_download_bytes
        .unwrap_or_else(|| resident_weight_bytes.saturating_add(ple_nvme_bytes));

    ModelProfile {
        source_label,
        is_remote,
        kind: ModelKind::Generation,
        architecture: ModelArchitecture::Qwen4Moe,
        supports_vision: mmproj_bytes > 0,
        supports_video: false,
        quant_label,
        max_position_embeddings: cfg.text.max_position_embeddings,
        full_attention_layers: qsa_layers,
        kv_heads: cfg.text.num_key_value_heads,
        head_dim: cfg.text.head_dim,
        fixed_kv_bytes_per_token: None,
        extra_kv_bytes_per_token: 0,
        lazy_vision_weight_bytes: 0,
        gdn_layers,
        gdn_conv_bytes_per_layer: conv_bytes,
        gdn_state_bytes_per_layer_bf16: gdn_state_bytes,
        gdn_state_bytes_per_layer_int8: gdn_state_bytes,
        self_spec_staging_bytes_per_lane: 0,
        resident_weight_bytes,
        joint_head_weight_bytes: 0,
        disk_backed_weight_bytes: ple_nvme_bytes,
        disk_backed_label,
        non_expert_weight_bytes,
        routed_expert_weight_bytes,
        moe_layer_specs,
        moe_shared_staging_bytes: 0,
        bundled_speculator_bytes: 0,
        bundled_speculator_label: None,
        bundled_speculator_is_native_mtp: false,
        native_mtp_fallback_bytes: 0,
        native_mtp_fallback_label: None,
        total_download_bytes: download_bytes,
        asr_per_chunk_workspace_bytes: 0,
        asr_per_stream_decoder_bytes: 0,
        is_zero_copy_gguf: true,
    }
}

fn gguf_3d_single_expert_bytes(info: &blocks::gguf::GgufTensorInfo) -> Option<usize> {
    if info.dims.len() < 3 {
        return None;
    }
    let row_bytes = info.row_bytes().ok()?;
    let rows_per_expert = info.dims[1];
    row_bytes
        .checked_mul(rows_per_expert)
        .and_then(|v| usize::try_from(v).ok())
}

fn build_hy4_flash_gguf_moe_specs(
    cfg: &hy4_flash::Hy4Config,
    shards: &blocks::gguf::GgufShardSet,
) -> (Vec<LayerExpertSpec>, u64) {
    let tc = &cfg.text;
    let num_experts = tc.n_routed_experts;
    let top_k = tc.num_experts_per_tok;
    if num_experts == 0 || top_k == 0 {
        return (Vec::new(), 0);
    }
    let mut specs = Vec::new();
    let mut raw_routed_bytes = 0u64;
    for layer_idx in 0..tc.num_hidden_layers {
        if tc.layer_mlp_kind(layer_idx) != Some(hy4_flash::Hy4MlpKind::Sparse) {
            continue;
        }
        let gate_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
        let up_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
        let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
        let (Some(gate_entry), Some(up_entry), Some(down_entry)) = (
            shards.tensor(&gate_name).filter(|t| !t.is_auxiliary),
            shards.tensor(&up_name).filter(|t| !t.is_auxiliary),
            shards.tensor(&down_name).filter(|t| !t.is_auxiliary),
        ) else {
            return (Vec::new(), 0);
        };
        let (Some(gate_raw_exp), Some(up_raw_exp), Some(down_raw_exp)) = (
            gguf_3d_single_expert_bytes(&gate_entry.info),
            gguf_3d_single_expert_bytes(&up_entry.info),
            gguf_3d_single_expert_bytes(&down_entry.info),
        ) else {
            return (Vec::new(), 0);
        };
        let Ok(precision) =
            MoeSlotPrecision::from_raw_split_bytes(gate_raw_exp, up_raw_exp, down_raw_exp)
        else {
            return (Vec::new(), 0);
        };
        let Ok(bytes_per_expert) = precision.bytes_per_expert() else {
            return (Vec::new(), 0);
        };
        raw_routed_bytes = raw_routed_bytes
            .saturating_add(gate_entry.info.byte_len)
            .saturating_add(up_entry.info.byte_len)
            .saturating_add(down_entry.info.byte_len);
        specs.push(LayerExpertSpec {
            num_experts,
            top_k,
            bytes_per_expert,
            visit_weight: 1,
        });
    }
    (specs, raw_routed_bytes)
}

fn build_hy4_flash_gguf_profile(
    shards: &blocks::gguf::GgufShardSet,
    cfg: &hy4_flash::Hy4Config,
    mmproj_bytes: u64,
    bundled_speculator: Option<(u64, String)>,
    source_label: String,
    is_remote: bool,
    total_download_bytes: Option<u64>,
) -> ModelProfile {
    let (bundled_speculator_bytes, bundled_speculator_label) = match bundled_speculator {
        Some((bytes, label)) => (bytes, Some(label)),
        None => (0u64, None),
    };
    let mut backbone_bytes = 0u64;
    for name in shards.tensor_names() {
        if name == blocks::gguf::PLE_TENSOR_NAME {
            continue;
        }
        if let Some(tensor) = shards.tensor(name) {
            if !tensor.is_auxiliary {
                backbone_bytes = backbone_bytes.saturating_add(tensor.info.byte_len);
            }
        }
    }
    let engram_nvme_bytes = shards
        .tensor(blocks::gguf::PLE_TENSOR_NAME)
        .map_or(0, |t| t.info.byte_len);
    let (moe_layer_specs, raw_routed_bytes) = build_hy4_flash_gguf_moe_specs(cfg, shards);
    let (non_expert_weight_bytes, routed_expert_weight_bytes) = if moe_layer_specs.is_empty() {
        (None, None)
    } else {
        (
            Some(backbone_bytes.saturating_sub(raw_routed_bytes)),
            Some(raw_routed_bytes),
        )
    };

    let swa_layers = (0..cfg.text.num_hidden_layers)
        .filter(|&idx| cfg.text.is_swa_layer(idx))
        .count();
    let dsa_layers = cfg.text.num_hidden_layers.saturating_sub(swa_layers);
    let dsa_kv_per_tok = hy4_flash::hy4_kv_bytes_per_token(cfg) as u64;
    let swa_bytes_per_layer = hy4_flash::hy4_swa_fixed_bytes_per_lane(cfg, 2048)
        .checked_div(swa_layers)
        .unwrap_or(0) as u64;
    let quant_label = detect_gguf_quant_label(shards);
    let disk_backed_label = (engram_nvme_bytes > 0).then_some("Engram (NVMe BF16)");
    let download_bytes = total_download_bytes.unwrap_or_else(|| {
        backbone_bytes
            .saturating_add(engram_nvme_bytes)
            .saturating_add(mmproj_bytes)
            .saturating_add(bundled_speculator_bytes)
    });

    ModelProfile {
        source_label,
        is_remote,
        kind: ModelKind::Generation,
        architecture: ModelArchitecture::Hy4Flash,
        supports_vision: mmproj_bytes > 0,
        supports_video: false,
        quant_label,
        max_position_embeddings: cfg.text.max_position_embeddings,
        full_attention_layers: dsa_layers,
        kv_heads: 1,
        head_dim: (dsa_kv_per_tok as usize)
            .checked_div(dsa_layers.max(1) * 4)
            .unwrap_or(0),
        fixed_kv_bytes_per_token: Some(dsa_kv_per_tok),
        extra_kv_bytes_per_token: 0,
        lazy_vision_weight_bytes: mmproj_bytes,
        gdn_layers: swa_layers,
        gdn_conv_bytes_per_layer: 0,
        gdn_state_bytes_per_layer_bf16: swa_bytes_per_layer,
        gdn_state_bytes_per_layer_int8: swa_bytes_per_layer,
        self_spec_staging_bytes_per_lane: 0,
        resident_weight_bytes: backbone_bytes,
        joint_head_weight_bytes: 0,
        disk_backed_weight_bytes: engram_nvme_bytes,
        disk_backed_label,
        non_expert_weight_bytes,
        routed_expert_weight_bytes,
        moe_layer_specs,
        moe_shared_staging_bytes: 0,
        bundled_speculator_bytes,
        bundled_speculator_label,
        bundled_speculator_is_native_mtp: false,
        native_mtp_fallback_bytes: 0,
        native_mtp_fallback_label: None,
        total_download_bytes: download_bytes,
        asr_per_chunk_workspace_bytes: 0,
        asr_per_stream_decoder_bytes: 0,
        is_zero_copy_gguf: true,
    }
}

fn build_nemochonk_gguf_moe_specs(
    cfg: &mistral_large5::MistralLarge5Config,
    shards: &blocks::gguf::GgufShardSet,
) -> (Vec<LayerExpertSpec>, u64) {
    let tc = &cfg.text_config;
    let num_experts = tc.n_routed_experts;
    let top_k = tc.num_experts_per_tok;
    if num_experts == 0 || top_k == 0 {
        return (Vec::new(), 0);
    }
    let mut specs = Vec::new();
    let mut raw_routed_bytes = 0u64;
    for layer_idx in 0..tc.num_hidden_layers {
        if tc.ffn_layer_types.get(layer_idx).copied() != Some(mistral_large5::FfnLayerType::Moe) {
            continue;
        }
        let up_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
        let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
        let (Some(up_entry), Some(down_entry)) = (
            shards.tensor(&up_name).filter(|t| !t.is_auxiliary),
            shards.tensor(&down_name).filter(|t| !t.is_auxiliary),
        ) else {
            return (Vec::new(), 0);
        };
        let (Some(up_raw_exp), Some(down_raw_exp)) = (
            gguf_3d_single_expert_bytes(&up_entry.info),
            gguf_3d_single_expert_bytes(&down_entry.info),
        ) else {
            return (Vec::new(), 0);
        };
        let gate_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
        let (precision, layer_raw_bytes) = if let Some(gate_entry) =
            shards.tensor(&gate_name).filter(|t| !t.is_auxiliary)
        {
            let Some(gate_raw_exp) = gguf_3d_single_expert_bytes(&gate_entry.info) else {
                return (Vec::new(), 0);
            };
            let Ok(prec) =
                MoeSlotPrecision::from_raw_split_bytes(gate_raw_exp, up_raw_exp, down_raw_exp)
            else {
                return (Vec::new(), 0);
            };
            (
                prec,
                gate_entry
                    .info
                    .byte_len
                    .saturating_add(up_entry.info.byte_len)
                    .saturating_add(down_entry.info.byte_len),
            )
        } else {
            // Canonical 2-matrix ClampedSquaredRelu NemoChonk (`up` + `down`, no `gate`):
            // use `from_raw_single_bytes` so slot bytes match 2 matrices rather than 3.
            let Ok(prec) = MoeSlotPrecision::from_raw_single_bytes(up_raw_exp, down_raw_exp) else {
                return (Vec::new(), 0);
            };
            (
                prec,
                up_entry
                    .info
                    .byte_len
                    .saturating_add(down_entry.info.byte_len),
            )
        };
        let Ok(bytes_per_expert) = precision.bytes_per_expert() else {
            return (Vec::new(), 0);
        };
        raw_routed_bytes = raw_routed_bytes.saturating_add(layer_raw_bytes);
        specs.push(LayerExpertSpec {
            num_experts,
            top_k,
            bytes_per_expert,
            visit_weight: 1,
        });
    }
    (specs, raw_routed_bytes)
}

fn build_nemochonk_gguf_profile(
    shards: &blocks::gguf::GgufShardSet,
    cfg: &mistral_large5::MistralLarge5Config,
    mmproj_bytes: u64,
    source_label: String,
    is_remote: bool,
    total_download_bytes: Option<u64>,
) -> ModelProfile {
    let tc = &cfg.text_config;
    let mut backbone_bytes = 0u64;
    for name in shards.tensor_names() {
        if name == blocks::gguf::PLE_TENSOR_NAME {
            continue;
        }
        if let Some(tensor) = shards.tensor(name) {
            if !tensor.is_auxiliary {
                backbone_bytes = backbone_bytes.saturating_add(tensor.info.byte_len);
            }
        }
    }
    let default_ctx = tc
        .max_position_embeddings
        .clamp(PLANNER_CONTEXT_ALIGN, DEFAULT_TARGET_CONTEXT);
    let scratch_bytes = mistral_large5::MistralLarge5Model::estimate_scratch_arena_bytes(
        cfg,
        default_ctx,
        mistral_large5::DEFAULT_MAX_BATCH_TOKENS,
        metal::nn::dsa::DEFAULT_DSA_TOK_MICRO_BATCH,
        true,
    ) as u64;
    let extra_scratch = scratch_bytes.saturating_sub(SCRATCH_RESERVE_BYTES);
    let (moe_layer_specs, raw_routed_bytes) = build_nemochonk_gguf_moe_specs(cfg, shards);
    let resident_weight_bytes = backbone_bytes.saturating_add(extra_scratch);
    let (non_expert_weight_bytes, routed_expert_weight_bytes) = if moe_layer_specs.is_empty() {
        (None, None)
    } else {
        (
            Some(
                backbone_bytes
                    .saturating_sub(raw_routed_bytes)
                    .saturating_add(extra_scratch),
            ),
            Some(raw_routed_bytes),
        )
    };
    let full_attention_layers = tc.full_attention_layer_count();
    let gdp_layers = tc.linear_layer_count();
    let conv_bytes = (tc.gdp_conv_history_elems_per_layer() as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    let gdp_per_layer = (tc.total_gdp_state_bytes() as u64)
        .checked_div(gdp_layers.max(1) as u64)
        .unwrap_or(0);
    let dsa_bytes_per_tok = tc.dsa_indexer_bytes_per_token() as u64;
    let quant_label = detect_gguf_quant_label(shards);
    let download_bytes =
        total_download_bytes.unwrap_or_else(|| backbone_bytes.saturating_add(mmproj_bytes));

    ModelProfile {
        source_label,
        is_remote,
        kind: ModelKind::Generation,
        architecture: ModelArchitecture::MistralLarge5,
        supports_vision: mmproj_bytes > 0,
        supports_video: false,
        quant_label,
        max_position_embeddings: tc.max_position_embeddings,
        full_attention_layers,
        kv_heads: tc.num_key_value_heads,
        head_dim: tc.head_dim,
        fixed_kv_bytes_per_token: None,
        extra_kv_bytes_per_token: dsa_bytes_per_tok,
        lazy_vision_weight_bytes: mmproj_bytes,
        gdn_layers: gdp_layers,
        gdn_conv_bytes_per_layer: conv_bytes,
        gdn_state_bytes_per_layer_bf16: gdp_per_layer,
        gdn_state_bytes_per_layer_int8: gdp_per_layer,
        self_spec_staging_bytes_per_lane: 0,
        resident_weight_bytes,
        joint_head_weight_bytes: 0,
        disk_backed_weight_bytes: 0,
        disk_backed_label: None,
        non_expert_weight_bytes,
        routed_expert_weight_bytes,
        moe_layer_specs,
        moe_shared_staging_bytes: 0,
        bundled_speculator_bytes: 0,
        bundled_speculator_label: None,
        bundled_speculator_is_native_mtp: false,
        native_mtp_fallback_bytes: 0,
        native_mtp_fallback_label: None,
        total_download_bytes: download_bytes,
        asr_per_chunk_workspace_bytes: 0,
        asr_per_stream_decoder_bytes: 0,
        is_zero_copy_gguf: true,
    }
}

fn build_muse_glimmer_gguf_profile(
    shards: &blocks::gguf::GgufShardSet,
    cfg: &muse_glimmer::MuseGlimmerConfig,
    mmproj_bytes: u64,
    source_label: String,
    is_remote: bool,
    total_download_bytes: Option<u64>,
) -> ModelProfile {
    let tc = &cfg.text_config;
    let mut backbone_bytes = 0u64;
    for name in shards.tensor_names() {
        if name == blocks::gguf::PLE_TENSOR_NAME {
            continue;
        }
        if let Some(tensor) = shards.tensor(name) {
            if !tensor.is_auxiliary {
                backbone_bytes = backbone_bytes.saturating_add(tensor.info.byte_len);
            }
        }
    }
    let resident_weight_bytes = backbone_bytes.saturating_add(mmproj_bytes);
    let global_layers = tc.global_layer_count();
    let local_layers = tc.local_layer_count();
    let swa_ring_cap =
        (tc.sliding_window as u64).saturating_add(muse_glimmer::DEFAULT_MAX_BATCH_TOKENS as u64);
    let swa_bytes_per_layer = swa_ring_cap
        .saturating_mul(tc.kv_dim() as u64)
        .saturating_mul(2)
        .saturating_mul(2);
    let quant_label = detect_gguf_quant_label(shards);
    let download_bytes = total_download_bytes.unwrap_or(resident_weight_bytes);

    ModelProfile {
        source_label,
        is_remote,
        kind: ModelKind::Generation,
        architecture: ModelArchitecture::MuseGlimmer,
        supports_vision: mmproj_bytes > 0,
        supports_video: mmproj_bytes > 0,
        quant_label,
        max_position_embeddings: tc.max_position_embeddings,
        full_attention_layers: global_layers,
        kv_heads: tc.num_key_value_heads,
        head_dim: tc.head_dim,
        fixed_kv_bytes_per_token: None,
        extra_kv_bytes_per_token: 0,
        lazy_vision_weight_bytes: 0,
        gdn_layers: local_layers,
        gdn_conv_bytes_per_layer: 0,
        gdn_state_bytes_per_layer_bf16: swa_bytes_per_layer,
        gdn_state_bytes_per_layer_int8: swa_bytes_per_layer,
        self_spec_staging_bytes_per_lane: 0,
        resident_weight_bytes,
        joint_head_weight_bytes: 0,
        disk_backed_weight_bytes: 0,
        disk_backed_label: None,
        non_expert_weight_bytes: None,
        routed_expert_weight_bytes: None,
        moe_layer_specs: Vec::new(),
        moe_shared_staging_bytes: 0,
        bundled_speculator_bytes: 0,
        bundled_speculator_label: None,
        bundled_speculator_is_native_mtp: false,
        native_mtp_fallback_bytes: 0,
        native_mtp_fallback_label: None,
        total_download_bytes: download_bytes,
        asr_per_chunk_workspace_bytes: 0,
        asr_per_stream_decoder_bytes: 0,
        is_zero_copy_gguf: true,
    }
}

/// Optional auxiliary GGUF inputs passed to
/// [`ModelProfile::from_local_path_with_gguf_options`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GgufAuxOptions<'a> {
    /// Explicit auxiliary GGUF shards (`--gguf-shard` / `--ple`).
    pub extra_gguf_shards: &'a [PathBuf],
    /// Optional explicit multimodal vision projector GGUF file (`--mmproj`).
    pub mmproj_path: Option<&'a Path>,
    /// Disable multimodal vision projector loading and auto-discovery (`--no-vision`).
    pub disable_vision: bool,
    /// Omit bundled GGUF drafters (`dfly-*.gguf` / `dspark-*.gguf`) from planning
    /// and remote header fetches (`--no-speculative` or explicit drafter override).
    pub skip_bundled_drafter: bool,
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

    /// Whether this model profile supports `KvFormat::HqK4V3` (`head_dim in {128, 256}`
    /// on architectures wired to paged `HqK4V3` full-attention kernels).
    pub fn supports_hqk4v3_kv(&self) -> bool {
        matches!(
            self.architecture,
            ModelArchitecture::Qwen35 | ModelArchitecture::MuseGlimmer
        ) && self.full_attention_layers > 0
            && metal::hq_kv::is_supported_hq_head_dim(self.head_dim)
    }

    /// User-facing diagnostic explaining why `--kv-format hqk4v3` is unsupported
    /// for this model profile.
    pub fn hqk4v3_unsupported_message(&self) -> String {
        format!(
            "Requested --kv-format hqk4v3 is unsupported for {} (head_dim={}); HqK4V3 requires Qwen3.5 or MuseGlimmer dense paged KV with head_dim in {{128, 256}}.",
            self.architecture.as_str(),
            self.head_dim,
        )
    }

    /// Exact full-attention KV bytes per token for a given `kv_format`.
    ///
    /// When `kv_format == KvFormat::HqK4V3` is queried on an unsupported
    /// `head_dim` (outside `{128, 256}`), falls back to `KvFormat::Int8` byte
    /// accounting so planner sizing never relies on truncated `hq_v3_row_bytes`.
    pub fn kv_bytes_per_token(&self, kv_format: KvFormat) -> u64 {
        if let Some(fixed) = self.fixed_kv_bytes_per_token {
            return fixed;
        }
        let effective_format = if kv_format == KvFormat::HqK4V3
            && !metal::hq_kv::is_supported_hq_head_dim(self.head_dim)
        {
            KvFormat::Int8
        } else {
            kv_format
        };
        let kv_with_scales = (self.full_attention_layers as u64)
            .saturating_mul(self.kv_heads as u64)
            .saturating_mul(effective_format.bytes_per_token_per_head(self.head_dim) as u64);
        kv_with_scales.saturating_add(self.extra_kv_bytes_per_token)
    }

    /// Per-layer recurrent/SWA state bytes per concurrent lane.
    pub fn state_bytes_per_layer(&self, kv_format: KvFormat) -> u64 {
        if kv_format == KvFormat::Int8 {
            self.gdn_state_bytes_per_layer_int8
        } else {
            self.gdn_state_bytes_per_layer_bf16
        }
    }

    /// Total per-lane session state bytes (fixed SWA/recurrent state + per-token
    /// KV/indexer state at `context`).
    pub fn session_state_bytes_per_lane(&self, context: usize, kv_format: KvFormat) -> u64 {
        let fixed = (self.gdn_layers as u64).saturating_mul(self.state_bytes_per_layer(kv_format));
        let kv = (context as u64).saturating_mul(self.kv_bytes_per_token(kv_format));
        fixed.saturating_add(kv)
    }

    /// Inspect a local checkpoint directory (or GGUF shard file / directory).
    #[allow(dead_code)]
    pub fn from_local_dir(model_dir: &Path) -> Result<Self, String> {
        Self::from_local_path(model_dir, &[])
    }

    /// Inspect a local checkpoint path (either a safetensors directory with
    /// `config.json`, a `.gguf` shard file, or a directory containing `.gguf`
    /// shards) with optional explicit auxiliary GGUF shards (`--gguf-shard` /
    /// `--ple`).
    #[allow(dead_code)]
    pub fn from_local_path(
        model_path: &Path,
        extra_gguf_shards: &[PathBuf],
    ) -> Result<Self, String> {
        Self::from_local_path_with_gguf_options(
            model_path,
            GgufAuxOptions {
                extra_gguf_shards,
                mmproj_path: None,
                disable_vision: false,
                skip_bundled_drafter: false,
            },
        )
    }

    /// Inspect a local checkpoint path (either a safetensors directory with
    /// `config.json`, a `.gguf` shard file, or a directory containing `.gguf`
    /// shards) with explicit auxiliary GGUF options (`--gguf-shard` / `--ple`,
    /// `--mmproj`, `--no-vision`).
    pub fn from_local_path_with_gguf_options(
        model_path: &Path,
        aux: GgufAuxOptions<'_>,
    ) -> Result<Self, String> {
        if is_gguf_file_path(model_path)
            || (model_path.is_dir()
                && !model_path.join("config.json").is_file()
                && dir_contains_gguf_files(model_path))
        {
            return Self::from_local_gguf(model_path, aux);
        }
        let model_dir = model_path;
        let config_path = model_dir.join("config.json");
        let config_json = std::fs::read_to_string(&config_path)
            .map_err(|err| format!("cannot read '{}': {err}", config_path.display()))?;
        let parsed: Value = serde_json::from_str(&config_json)
            .map_err(|err| format!("invalid JSON in '{}': {err}", config_path.display()))?;
        let arch = detect_architecture(&parsed)?;
        let quant_label = detect_quant_label(&parsed);

        let (kind, joint_head_weight_bytes) = if matches!(
            arch,
            ModelArchitecture::CohereAsrV2 | ModelArchitecture::TinyAsr
        ) {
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
        let (mut bundled_spec_bytes, mut bundled_spec_label) =
            if matches!(kind, ModelKind::Decision | ModelKind::Transcription) {
                (0u64, None)
            } else {
                detect_local_bundled_speculator(model_dir)
            };
        let mut bundled_spec_download_bytes = bundled_spec_bytes;
        let mut bundled_spec_is_native_mtp = false;
        let mut native_mtp_fallback_bytes = 0u64;
        let mut native_mtp_fallback_label = None;

        let mut resident_weight_bytes = top_safetensors;
        let mut disk_backed_weight_bytes = 0u64;
        let mut disk_backed_label = None;
        let mut lazy_vision_weight_bytes = 0u64;
        let mut non_expert_weight_bytes = None;
        let mut routed_expert_weight_bytes = None;
        let mut moe_layer_specs = Vec::new();
        let mut moe_shared_staging_bytes = 0u64;
        let mut asr_per_chunk_workspace_bytes = 0u64;
        let mut asr_per_stream_decoder_bytes = 0u64;

        match arch {
            ModelArchitecture::Qwen4Moe => {
                disk_backed_label = Some("PLE (mmap)");
                if let Ok(weights) = qwen4::Qwen4Weights::open(model_dir) {
                    let ple_bytes = weights.ple_disk_bytes();
                    disk_backed_weight_bytes = ple_bytes;
                    if let Ok(index) = weights.build_expert_disk_index() {
                        if let (Ok(routed_gpu), Ok(non_expert)) = (
                            weights.routed_expert_weight_bytes_from_index(&index),
                            weights.non_expert_weight_bytes_from_index(&index),
                        ) {
                            let non_expert_u64 = non_expert as u64;
                            let routed_u64 = routed_gpu as u64;
                            let top_k = weights.config().text.num_experts_per_tok;
                            moe_layer_specs = index
                                .iter()
                                .map(|layer| LayerExpertSpec {
                                    num_experts: layer.num_experts,
                                    top_k,
                                    bytes_per_expert: layer.bytes_per_expert,
                                    visit_weight: 1,
                                })
                                .collect();
                            moe_shared_staging_bytes = 0;
                            non_expert_weight_bytes = Some(non_expert_u64);
                            routed_expert_weight_bytes = Some(routed_u64);
                            resident_weight_bytes = non_expert_u64.saturating_add(routed_u64);
                        } else {
                            resident_weight_bytes = weights.gpu_weight_bytes();
                        }
                    } else {
                        resident_weight_bytes = weights.gpu_weight_bytes();
                    }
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
                        if let Ok(index) = weights.build_expert_disk_index(&cfg) {
                            let total_expert = index.total_routed_expert_bytes();
                            let non_expert = weights
                                .non_expert_weight_bytes_from_index(&index)
                                .saturating_sub(weights.vision_weight_bytes())
                                as u64;
                            let expert = total_expert as u64;
                            let top_k = cfg.text.num_experts_per_tok;
                            moe_layer_specs = index
                                .moe_layers()
                                .map(|layer| LayerExpertSpec {
                                    num_experts: layer.num_experts,
                                    top_k,
                                    bytes_per_expert: layer.bytes_per_expert,
                                    visit_weight: 1,
                                })
                                .collect();
                            moe_shared_staging_bytes = index.max_split_staging_bytes() as u64;
                            resident_weight_bytes = non_expert.saturating_add(expert);
                            non_expert_weight_bytes = Some(non_expert);
                            routed_expert_weight_bytes = Some(expert);
                        }
                    }
                }
            }
            ModelArchitecture::Inkling2Loop => {
                if let Ok(cfg) = inkling2::Inkling2Config::from_json(&config_json) {
                    if let Ok(weights) = inkling2::Inkling2Weights::open(model_dir) {
                        if let Ok(index) = weights.build_expert_disk_index() {
                            if let (Ok(total_expert), Ok(non_expert)) = (
                                weights.total_routed_expert_bytes_from_index(&index),
                                weights.non_expert_weight_bytes_from_index(&index),
                            ) {
                                let visit_weights = cfg
                                    .loop_schedule()
                                    .map(|s| blocks::visit_weights_from_schedule(&s))
                                    .unwrap_or_else(|_| vec![1; index.len()]);
                                let top_k = cfg.text.num_experts_per_tok;
                                moe_layer_specs = index
                                    .iter()
                                    .enumerate()
                                    .map(|(idx, layer)| LayerExpertSpec {
                                        num_experts: layer.num_experts,
                                        top_k,
                                        bytes_per_expert: layer.bytes_per_expert,
                                        visit_weight: visit_weights
                                            .get(idx)
                                            .copied()
                                            .unwrap_or(1)
                                            .max(1),
                                    })
                                    .collect();
                                moe_shared_staging_bytes =
                                    inkling2::Inkling2Weights::max_split_expert_staging_bytes_from_index(
                                        &index,
                                    ) as u64;
                                let non_expert_u64 = non_expert as u64;
                                let routed_u64 = total_expert as u64;
                                non_expert_weight_bytes = Some(non_expert_u64);
                                routed_expert_weight_bytes = Some(routed_u64);
                                resident_weight_bytes = non_expert_u64.saturating_add(routed_u64);
                            }
                        }
                    }
                }
            }
            ModelArchitecture::MiniCpm5Moe => {
                if let Ok(cfg) = minicpm5::MiniCpm5Config::load(model_dir) {
                    if let Ok(weights) = minicpm5::MiniCpm5Weights::open(model_dir, cfg) {
                        let non_expert = weights.non_expert_weight_bytes;
                        let routed = weights.routed_expert_weight_bytes;
                        resident_weight_bytes = non_expert.saturating_add(routed);
                        moe_shared_staging_bytes = 0;
                        if let Ok(index) = weights.build_expert_disk_index() {
                            moe_layer_specs = index
                                .iter()
                                .map(|layer| LayerExpertSpec {
                                    num_experts: layer.num_experts,
                                    top_k: layer.top_k,
                                    bytes_per_expert: layer.bytes_per_expert,
                                    visit_weight: 1,
                                })
                                .collect();
                            non_expert_weight_bytes = Some(non_expert);
                            routed_expert_weight_bytes = Some(routed);
                        }
                    }
                }
            }
            ModelArchitecture::CloverMoe => {
                if let Ok(weights) = clover::CloverWeights::open(model_dir) {
                    resident_weight_bytes = weights.gpu_weight_bytes();
                    if let Ok(specs) = weights.moe_stream_specs() {
                        let expert_bytes: u64 =
                            specs.iter().map(|s| s.total_expert_bytes as u64).sum();
                        moe_layer_specs = specs
                            .iter()
                            .map(|s| LayerExpertSpec {
                                num_experts: s.num_experts,
                                top_k: s.top_k,
                                bytes_per_expert: s.bytes_per_expert,
                                visit_weight: 1,
                            })
                            .collect();
                        moe_shared_staging_bytes = 0;
                        routed_expert_weight_bytes = Some(expert_bytes);
                        non_expert_weight_bytes =
                            Some(resident_weight_bytes.saturating_sub(expert_bytes));
                    }
                }
            }
            ModelArchitecture::TinyAsr => {}
            ModelArchitecture::CohereAsrV2 => {
                let planning = cohere_asr_v2::planning_bytes(model_dir)
                    .map_err(|err| format!("cannot inspect cohere_asr_v2 weights: {err}"))?;
                resident_weight_bytes = planning.weight_bytes;
                asr_per_chunk_workspace_bytes = planning.per_chunk_workspace_bytes;
                asr_per_stream_decoder_bytes = planning.per_stream_decoder_bytes;
            }
            ModelArchitecture::MistralLarge5 => {
                if let Ok(cfg) = mistral_large5::MistralLarge5Config::from_dir(model_dir) {
                    let tc = &cfg.text_config;
                    if let Ok(weights) = mistral_large5::MistralLarge5Weights::open_dir(model_dir) {
                        lazy_vision_weight_bytes = weights.estimate_vision_bytes() as u64;
                        let default_ctx = tc
                            .max_position_embeddings
                            .clamp(PLANNER_CONTEXT_ALIGN, DEFAULT_TARGET_CONTEXT);
                        let scratch_bytes =
                            mistral_large5::MistralLarge5Model::estimate_scratch_arena_bytes(
                                &cfg,
                                default_ctx,
                                mistral_large5::DEFAULT_MAX_BATCH_TOKENS,
                                metal::nn::dsa::DEFAULT_DSA_TOK_MICRO_BATCH,
                                true,
                            ) as u64;
                        let extra_scratch = scratch_bytes.saturating_sub(SCRATCH_RESERVE_BYTES);
                        let non_expert = (weights.estimate_non_expert_trunk_bytes() as u64)
                            .saturating_add(extra_scratch);
                        if let Ok(index) = weights.build_expert_disk_index(&cfg) {
                            let routed_trunk = index.total_trunk_expert_bytes() as u64;
                            let top_k = tc.num_experts_per_tok;
                            moe_layer_specs = index
                                .trunk_layers
                                .iter()
                                .flatten()
                                .map(|bank| LayerExpertSpec {
                                    num_experts: bank.num_experts,
                                    top_k,
                                    bytes_per_expert: bank.bytes_per_expert(),
                                    visit_weight: 1,
                                })
                                .collect();
                            moe_shared_staging_bytes = 0;
                            non_expert_weight_bytes = Some(non_expert);
                            routed_expert_weight_bytes = Some(routed_trunk);
                            resident_weight_bytes = non_expert.saturating_add(routed_trunk);

                            // Dual-speculator metadata: record both bundled external drafter
                            // (`speculator/` / `dflash2/`) and built-in native MTP when both
                            // exist so `plan_runtime` can auto-select DFlash2 on static
                            // FullResident hosts and native MTP on streamed hosts.
                            let native_mtp_info = if cfg.has_mtp() && weights.has_mtp_weights() {
                                let mtp_experts = index.total_mtp_expert_bytes() as u64;
                                let mtp_total = (weights.estimate_mtp_non_expert_bytes() as u64)
                                    .saturating_add(mtp_experts);
                                Some((mtp_total, format!("native mtp (depth={})", cfg.mtp_depth())))
                            } else {
                                None
                            };
                            if let Some(found) = discover_local_bundled_speculator(model_dir) {
                                let default_ctx = tc
                                    .max_position_embeddings
                                    .clamp(PLANNER_CONTEXT_ALIGN, DEFAULT_TARGET_CONTEXT);
                                bundled_spec_download_bytes = found.bytes;
                                bundled_spec_bytes =
                                    estimate_local_drafter_bytes(&found.dir, default_ctx);
                                bundled_spec_label = Some(found.label);
                                if let Some((mtp_total, mtp_lbl)) = native_mtp_info {
                                    native_mtp_fallback_bytes = mtp_total;
                                    native_mtp_fallback_label = Some(mtp_lbl);
                                }
                            } else if let Some((mtp_total, mtp_lbl)) = native_mtp_info {
                                bundled_spec_download_bytes = 0;
                                bundled_spec_bytes = mtp_total;
                                bundled_spec_label = Some(mtp_lbl);
                                bundled_spec_is_native_mtp = true;
                            }
                        }
                    }
                }
            }
            ModelArchitecture::Qwen35
            | ModelArchitecture::MuseGlimmer
            | ModelArchitecture::DeepSeekV4Flash => {}
        }

        resident_weight_bytes = resident_weight_bytes.saturating_add(joint_head_weight_bytes);
        if joint_head_weight_bytes > 0 {
            if let Some(ref mut non_expert) = non_expert_weight_bytes {
                *non_expert = non_expert.saturating_add(joint_head_weight_bytes);
            }
        }
        let total_download_bytes = top_safetensors
            .saturating_add(joint_head_weight_bytes)
            .saturating_add(if matches!(arch, ModelArchitecture::Hy4Flash) {
                disk_backed_weight_bytes
            } else {
                0
            })
            .saturating_add(bundled_spec_download_bytes);

        build_profile_from_config(
            model_dir.display().to_string(),
            false,
            aux.disable_vision,
            kind,
            arch,
            quant_label,
            &config_json,
            &parsed,
            resident_weight_bytes,
            joint_head_weight_bytes,
            disk_backed_weight_bytes,
            disk_backed_label,
            lazy_vision_weight_bytes,
            non_expert_weight_bytes,
            routed_expert_weight_bytes,
            moe_layer_specs,
            moe_shared_staging_bytes,
            bundled_spec_bytes,
            bundled_spec_label,
            bundled_spec_is_native_mtp,
            native_mtp_fallback_bytes,
            native_mtp_fallback_label,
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

        let (kind, joint_head_weight_bytes) = if matches!(
            arch,
            ModelArchitecture::CohereAsrV2 | ModelArchitecture::TinyAsr
        ) {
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

        let (mut bundled_spec_bytes, mut bundled_spec_label) =
            if matches!(kind, ModelKind::Decision | ModelKind::Transcription) {
                (0u64, None)
            } else {
                detect_remote_bundled_speculator(meta, &parsed, arch)
            };
        let mut bundled_spec_is_native_mtp = false;
        let mut native_mtp_fallback_bytes = 0u64;
        let mut native_mtp_fallback_label = None;

        let mut resident_weight_bytes = top_safetensors;
        let mut disk_backed_weight_bytes = 0u64;
        let mut disk_backed_label = None;
        let mut lazy_vision_weight_bytes = 0u64;
        let mut non_expert_weight_bytes = None;
        let mut routed_expert_weight_bytes = None;
        let mut moe_layer_specs = Vec::new();
        let mut moe_shared_staging_bytes = 0u64;
        let mut asr_per_chunk_workspace_bytes = 0u64;
        let mut asr_per_stream_decoder_bytes = 0u64;

        match arch {
            ModelArchitecture::Qwen4Moe => {
                disk_backed_label = Some("PLE (mmap)");
                let inspected = inspect_remote_qwen4_weights(
                    &meta.config_json,
                    &parsed,
                    &meta.safetensors_headers,
                    top_safetensors,
                );
                resident_weight_bytes = inspected.resident_weight_bytes;
                disk_backed_weight_bytes = inspected.disk_backed_weight_bytes;
                non_expert_weight_bytes = inspected.non_expert_weight_bytes;
                routed_expert_weight_bytes = inspected.routed_expert_weight_bytes;
                moe_layer_specs = inspected.moe_layer_specs;
                moe_shared_staging_bytes = 0;
            }
            ModelArchitecture::Hy4Flash => {
                disk_backed_label = Some("Engrams (NVMe)");
                disk_backed_weight_bytes = engram_safetensors;
                let inspected = inspect_remote_hy4_weights(
                    &meta.config_json,
                    &parsed,
                    &meta.safetensors_headers,
                    top_safetensors,
                );
                if let (Some(non_exp), Some(routed)) = (
                    inspected.non_expert_weight_bytes,
                    inspected.routed_expert_weight_bytes,
                ) {
                    non_expert_weight_bytes = Some(non_exp);
                    routed_expert_weight_bytes = Some(routed);
                    moe_layer_specs = inspected.moe_layer_specs;
                    moe_shared_staging_bytes = inspected.moe_shared_staging_bytes;
                }
            }
            ModelArchitecture::Inkling2Loop => {
                let inspected = inspect_remote_inkling2_weights(
                    &meta.config_json,
                    &parsed,
                    &meta.safetensors_headers,
                    top_safetensors,
                );
                non_expert_weight_bytes = inspected.non_expert_weight_bytes;
                routed_expert_weight_bytes = inspected.routed_expert_weight_bytes;
                moe_layer_specs = inspected.moe_layer_specs;
                moe_shared_staging_bytes = inspected.moe_shared_staging_bytes;
            }
            ModelArchitecture::MiniCpm5Moe => {
                let inspected = inspect_remote_minicpm5_weights(
                    &parsed,
                    &meta.safetensors_headers,
                    top_safetensors,
                );
                resident_weight_bytes = inspected.resident_weight_bytes;
                non_expert_weight_bytes = inspected.non_expert_weight_bytes;
                routed_expert_weight_bytes = inspected.routed_expert_weight_bytes;
                moe_layer_specs = inspected.moe_layer_specs;
                moe_shared_staging_bytes = 0;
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
                    moe_layer_specs =
                        build_remote_clover_layer_specs(&meta.config_json, expert_bytes);
                    moe_shared_staging_bytes = 0;
                }
            }
            ModelArchitecture::TinyAsr => {}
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
            ModelArchitecture::MistralLarge5 => {
                if let Ok(cfg) = mistral_large5::MistralLarge5Config::from_json_str(
                    &meta.config_json,
                    Path::new("config.json"),
                ) {
                    let tc = &cfg.text_config;
                    let header_vision =
                        sum_matching_tensor_bytes(&meta.safetensors_headers, |name| {
                            name.contains("vision_tower.")
                                || name.contains("multi_modal_projector.")
                        });
                    lazy_vision_weight_bytes = if header_vision > 0 {
                        header_vision
                    } else {
                        estimate_pixtral_vision_bf16_bytes(&cfg)
                    };
                    let header_mtp = sum_matching_tensor_bytes(&meta.safetensors_headers, |name| {
                        name.starts_with("mtp.") || name.contains(".mtp.")
                    });
                    let moe_layers = tc.moe_layer_count();
                    let bytes_per_expert = cfg.estimated_trunk_bytes_per_expert();
                    let trunk_routed_geo = (moe_layers as u64)
                        .saturating_mul(tc.n_routed_experts as u64)
                        .saturating_mul(bytes_per_expert as u64);
                    let header_trunk_routed =
                        sum_matching_tensor_bytes(&meta.safetensors_headers, |name| {
                            !(name.starts_with("mtp.") || name.contains(".mtp."))
                                && (name.contains(".switch_mlp.") || name.contains(".experts."))
                        });
                    let routed = if header_trunk_routed > 0 {
                        header_trunk_routed
                    } else {
                        trunk_routed_geo
                    };
                    let effective_bytes_per_expert =
                        if header_trunk_routed > 0 && moe_layers > 0 && tc.n_routed_experts > 0 {
                            let denom =
                                (moe_layers as u64).saturating_mul(tc.n_routed_experts as u64);
                            (header_trunk_routed / denom).max(1) as usize
                        } else {
                            bytes_per_expert
                        };
                    let mtp_bytes = if header_mtp > 0 {
                        header_mtp
                    } else if cfg.has_mtp() {
                        (tc.n_routed_experts as u64)
                            .saturating_mul(cfg.estimated_mtp_bytes_per_expert() as u64)
                    } else {
                        0
                    };
                    let non_expert = top_safetensors
                        .saturating_sub(routed)
                        .saturating_sub(lazy_vision_weight_bytes)
                        .saturating_sub(mtp_bytes);
                    moe_layer_specs = (0..moe_layers)
                        .map(|_| LayerExpertSpec {
                            num_experts: tc.n_routed_experts,
                            top_k: tc.num_experts_per_tok,
                            bytes_per_expert: effective_bytes_per_expert,
                            visit_weight: 1,
                        })
                        .collect();
                    moe_shared_staging_bytes = 0;
                    non_expert_weight_bytes = Some(non_expert);
                    routed_expert_weight_bytes = Some(routed);
                    resident_weight_bytes = non_expert.saturating_add(routed);
                    if cfg.has_mtp() && mtp_bytes > 0 {
                        let mtp_lbl = format!("native mtp (depth={})", cfg.mtp_depth());
                        if bundled_spec_bytes == 0 {
                            bundled_spec_bytes = mtp_bytes;
                            bundled_spec_label = Some(mtp_lbl);
                            bundled_spec_is_native_mtp = true;
                        } else {
                            native_mtp_fallback_bytes = mtp_bytes;
                            native_mtp_fallback_label = Some(mtp_lbl);
                        }
                    }
                }
            }
            ModelArchitecture::Qwen35
            | ModelArchitecture::MuseGlimmer
            | ModelArchitecture::DeepSeekV4Flash => {}
        }

        resident_weight_bytes = resident_weight_bytes.saturating_add(joint_head_weight_bytes);
        if joint_head_weight_bytes > 0 {
            if let Some(ref mut non_expert) = non_expert_weight_bytes {
                *non_expert = non_expert.saturating_add(joint_head_weight_bytes);
            }
        }
        let total_download_bytes = top_safetensors
            .saturating_add(joint_head_weight_bytes)
            .saturating_add(engram_safetensors)
            .saturating_add(if bundled_spec_is_native_mtp {
                0
            } else {
                bundled_spec_bytes
            });

        build_profile_from_config(
            format!("hf:{}", meta.spec),
            true,
            false,
            kind,
            arch,
            quant_label,
            &meta.config_json,
            &parsed,
            resident_weight_bytes,
            joint_head_weight_bytes,
            disk_backed_weight_bytes,
            disk_backed_label,
            lazy_vision_weight_bytes,
            non_expert_weight_bytes,
            routed_expert_weight_bytes,
            moe_layer_specs,
            moe_shared_staging_bytes,
            bundled_spec_bytes,
            bundled_spec_label,
            bundled_spec_is_native_mtp,
            native_mtp_fallback_bytes,
            native_mtp_fallback_label,
            total_download_bytes,
            asr_per_chunk_workspace_bytes,
            asr_per_stream_decoder_bytes,
        )
    }

    /// Inspect a local GGUF v3 checkpoint (`.gguf` shard file or directory)
    /// routed by `general.architecture` (`"deepseek41"`, `"qwen4exp"`,
    /// `"hy_v4_flash"`, `"nemochonk"`, or `"muse-glimmer"`),
    /// without requiring `config.json` or touching GPU memory.
    ///
    /// GPU UMA weight budget includes backbone weight bytes plus any eager
    /// `mmproj` GPU weight bytes, strictly excluding external NVMe
    /// `per_layer_token_embd.weight` (Engram / PLE) bytes.
    fn from_local_gguf(model_path: &Path, aux: GgufAuxOptions<'_>) -> Result<Self, String> {
        if aux.disable_vision && aux.mmproj_path.is_some() {
            return Err("cannot specify both --mmproj and --no-vision".to_string());
        }
        if model_path.is_file() {
            if matches!(blocks::gguf::is_ple_only_shard(model_path), Ok(true)) {
                return Err(format!(
                    "'{}' is a PLE-only Engram shard ({}); pass the backbone .gguf shard to --model and this file to --ple / --gguf-shard",
                    model_path.display(),
                    blocks::gguf::PLE_TENSOR_NAME,
                ));
            }
            if let Ok(file) = blocks::gguf::GgufFile::open(model_path) {
                if file.is_mmproj() {
                    return Err(format!(
                        "'{}' is a multimodal vision projector (mmproj) GGUF file; pass the backbone .gguf shard to --model and this file to --mmproj",
                        model_path.display(),
                    ));
                }
                if file.is_speculator_draft() {
                    return Err(format_speculator_draft_as_model_error(
                        &model_path.display().to_string(),
                        &file,
                    ));
                }
            }
        }

        let shards = open_local_gguf_shard_set(model_path, aux.extra_gguf_shards)?;

        let arch = shards
            .primary()
            .metadata_str("general.architecture")
            .unwrap_or("unknown");

        match arch {
            deepseek_v4_flash::ARCHITECTURE => {
                let cfg = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards)
                    .map_err(|err| {
                        format!("cannot parse DeepSeek-V4.1-Flash GGUF metadata: {err}")
                    })?;
                validate_gguf_backbone_tensor_types(&shards, arch, Some(cfg.num_layers))?;

                let mmproj_bytes = if aux.disable_vision {
                    0u64
                } else if let Some(explicit) = aux.mmproj_path {
                    let meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    deepseek_v4_flash::DeepSeekV4VisionConfig::from_mmproj_metadata(
                        &meta,
                        cfg.hidden_size,
                    )
                    .map_err(|err| {
                        format!("incompatible --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    deepseek_v4_flash::DeepSeekV4VisionConfig::mmproj_resident_bytes(&file)
                } else {
                    match blocks::gguf::discover_compatible_mmproj(
                        model_path,
                        deepseek_v4_flash::VISION_PROJECTOR_TYPE,
                        cfg.hidden_size,
                    )
                    .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
                    {
                        blocks::gguf::MmprojDiscovery::Disabled => 0u64,
                        blocks::gguf::MmprojDiscovery::Selected { path, .. } => {
                            let file = blocks::gguf::GgufFile::open(&path).map_err(|err| {
                                format!("cannot open discovered mmproj '{}': {err}", path.display())
                            })?;
                            deepseek_v4_flash::DeepSeekV4VisionConfig::mmproj_resident_bytes(&file)
                        }
                    }
                };

                let bundled_speculator = if aux.skip_bundled_drafter {
                    None
                } else {
                    match blocks::gguf::discover_compatible_dspark(
                        model_path,
                        cfg.hidden_size,
                        cfg.num_layers,
                    ) {
                        Ok(blocks::gguf::DsparkDiscovery::Selected { path, .. }) => {
                            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                            let label = path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("dspark.gguf")
                                .to_string();
                            Some((bytes, label))
                        }
                        _ => None,
                    }
                };

                Ok(build_deepseek_v4_gguf_profile(
                    &shards,
                    &cfg,
                    mmproj_bytes,
                    bundled_speculator,
                    model_path.display().to_string(),
                    false,
                    None,
                ))
            }
            qwen4::GGUF_ARCHITECTURE => {
                let cfg = qwen4::Qwen4Config::from_gguf_shard_set(&shards)
                    .map_err(|err| format!("cannot parse qwen4exp GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    &shards,
                    arch,
                    Some(cfg.text.num_hidden_layers),
                )?;

                let mmproj_bytes = if aux.disable_vision {
                    0u64
                } else if let Some(explicit) = aux.mmproj_path {
                    let meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = validate_qwen4_mmproj_header(explicit, &meta, cfg.text.hidden_size)?;
                    file.tensor_bytes()
                } else {
                    match blocks::gguf::discover_compatible_mmproj(
                        model_path,
                        qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE,
                        cfg.text.hidden_size,
                    )
                    .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
                    {
                        blocks::gguf::MmprojDiscovery::Disabled => 0u64,
                        blocks::gguf::MmprojDiscovery::Selected { path, .. } => {
                            let file = blocks::gguf::GgufFile::open(&path).map_err(|err| {
                                format!("cannot open discovered mmproj '{}': {err}", path.display())
                            })?;
                            if qwen4::has_deepstack_features(&file) {
                                metal::log_warn!(
                                    metal::log::LogDomain::Engine,
                                    model = qwen4::GGUF_ARCHITECTURE,
                                    "ignoring auto-discovered mmproj '{}': Qwen4 does not support deepstack visual features",
                                    path.display()
                                );
                                0u64
                            } else {
                                file.tensor_bytes()
                            }
                        }
                    }
                };

                Ok(build_qwen4_gguf_profile(
                    &shards,
                    &cfg,
                    mmproj_bytes,
                    model_path.display().to_string(),
                    false,
                    None,
                ))
            }
            hy4_flash::HY4_GGUF_ARCHITECTURE => {
                let cfg = hy4_flash::Hy4Config::from_gguf(&shards)
                    .map_err(|err| format!("cannot parse hy_v4_flash GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    &shards,
                    arch,
                    Some(cfg.text.num_hidden_layers),
                )?;

                let mmproj_bytes = if aux.disable_vision {
                    0u64
                } else if let Some(explicit) = aux.mmproj_path {
                    let meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    hy4_flash::Hy4VisionConfig::from_mmproj_gguf(&file, &meta, cfg.text.hidden_size)
                        .map_err(|err| {
                            format!("incompatible --mmproj '{}': {err}", explicit.display())
                        })?;
                    file.tensor_bytes()
                } else {
                    match blocks::gguf::discover_compatible_mmproj(
                        model_path,
                        hy4_flash::HY4_MMPROJ_PROJECTOR_TYPE,
                        cfg.text.hidden_size,
                    )
                    .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
                    {
                        blocks::gguf::MmprojDiscovery::Disabled => 0u64,
                        blocks::gguf::MmprojDiscovery::Selected { path, .. } => {
                            let file = blocks::gguf::GgufFile::open(&path).map_err(|err| {
                                format!("cannot open discovered mmproj '{}': {err}", path.display())
                            })?;
                            file.tensor_bytes()
                        }
                    }
                };

                let bundled_speculator = if aux.skip_bundled_drafter {
                    None
                } else {
                    discover_local_hy4_dfly_gguf_summary(model_path, aux.extra_gguf_shards, &cfg)
                };

                Ok(build_hy4_flash_gguf_profile(
                    &shards,
                    &cfg,
                    mmproj_bytes,
                    bundled_speculator,
                    model_path.display().to_string(),
                    false,
                    None,
                ))
            }
            mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE => {
                let cfg = mistral_large5::MistralLarge5Config::from_gguf_shard_set(&shards)
                    .map_err(|err| format!("cannot parse nemochonk GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    &shards,
                    arch,
                    Some(cfg.text_config.num_hidden_layers),
                )?;

                let mmproj_bytes = if aux.disable_vision {
                    0u64
                } else if let Some(explicit) = aux.mmproj_path {
                    let meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    mistral_large5::MistralLarge5VisionConfig::from_mmproj_metadata(
                        &meta,
                        &file,
                        cfg.text_config.hidden_size,
                    )
                    .map_err(|err| {
                        format!("incompatible --mmproj '{}': {err}", explicit.display())
                    })?;
                    file.tensor_bytes()
                } else {
                    match blocks::gguf::discover_compatible_mmproj(
                        model_path,
                        mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE,
                        cfg.text_config.hidden_size,
                    )
                    .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
                    {
                        blocks::gguf::MmprojDiscovery::Disabled => 0u64,
                        blocks::gguf::MmprojDiscovery::Selected { path, .. } => {
                            let file = blocks::gguf::GgufFile::open(&path).map_err(|err| {
                                format!("cannot open discovered mmproj '{}': {err}", path.display())
                            })?;
                            file.tensor_bytes()
                        }
                    }
                };

                Ok(build_nemochonk_gguf_profile(
                    &shards,
                    &cfg,
                    mmproj_bytes,
                    model_path.display().to_string(),
                    false,
                    None,
                ))
            }
            muse_glimmer::GGUF_ARCHITECTURE => {
                let cfg = muse_glimmer::MuseGlimmerConfig::from_gguf_shard_set(&shards)
                    .map_err(|err| format!("cannot parse muse-glimmer GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    &shards,
                    arch,
                    Some(cfg.text_config.num_hidden_layers),
                )?;

                let mmproj_bytes = if aux.disable_vision {
                    0u64
                } else if let Some(explicit) = aux.mmproj_path {
                    let meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    muse_glimmer::MuseGlimmerVisionConfig::from_mmproj_gguf_with_metadata(
                        &file,
                        &meta,
                        cfg.text_config.hidden_size,
                    )
                    .map_err(|err| {
                        format!("incompatible --mmproj '{}': {err}", explicit.display())
                    })?;
                    file.tensor_bytes()
                } else {
                    match blocks::gguf::discover_compatible_mmproj(
                        model_path,
                        muse_glimmer::GGUF_VISION_PROJECTOR_TYPE,
                        cfg.text_config.hidden_size,
                    )
                    .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
                    {
                        blocks::gguf::MmprojDiscovery::Disabled => 0u64,
                        blocks::gguf::MmprojDiscovery::Selected { path, .. } => {
                            let file = blocks::gguf::GgufFile::open(&path).map_err(|err| {
                                format!("cannot open discovered mmproj '{}': {err}", path.display())
                            })?;
                            file.tensor_bytes()
                        }
                    }
                };

                Ok(build_muse_glimmer_gguf_profile(
                    &shards,
                    &cfg,
                    mmproj_bytes,
                    model_path.display().to_string(),
                    false,
                    None,
                ))
            }
            other => Err(format!(
                "unsupported GGUF architecture '{other}' in '{}'; Genie supports '{}', '{}', '{}', '{}', and '{}'",
                model_path.display(),
                deepseek_v4_flash::ARCHITECTURE,
                qwen4::GGUF_ARCHITECTURE,
                hy4_flash::HY4_GGUF_ARCHITECTURE,
                mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE,
                muse_glimmer::GGUF_ARCHITECTURE,
            )),
        }
    }

    /// Build a [`ModelProfile`] from uncached remote GGUF headers fetched via
    /// bounded HTTP `Range` requests (`0` tensor payload bytes fetched).
    pub fn from_remote_gguf_metadata(
        meta: &hub::RemoteGgufMetadata,
        aux: GgufAuxOptions<'_>,
    ) -> Result<Self, String> {
        if aux.disable_vision && aux.mmproj_path.is_some() {
            return Err("cannot specify both --mmproj and --no-vision".to_string());
        }
        let shards = &meta.shard_set;
        if shards.primary().is_speculator_draft() {
            return Err(format_speculator_draft_as_model_error(
                &format!("hf:{}", meta.spec),
                shards.primary(),
            ));
        }
        let arch = shards
            .primary()
            .metadata_str("general.architecture")
            .unwrap_or("unknown");
        let source_label = format!("hf:{}", meta.spec);
        let backbone_download_bytes: u64 = meta
            .backbone_shards
            .iter()
            .map(|(_, size)| *size)
            .fold(0u64, u64::saturating_add);
        let mut explicit_ple: Option<(u64, blocks::gguf::GgmlType)> = None;
        for extra_shard in aux.extra_gguf_shards {
            let file = blocks::gguf::GgufFile::open(extra_shard).map_err(|err| {
                format!(
                    "cannot open --gguf-shard '{}': {err}",
                    extra_shard.display()
                )
            })?;
            if file.is_ple_only() {
                if let Some(tensor) = file.tensor(blocks::gguf::PLE_TENSOR_NAME) {
                    explicit_ple = Some((tensor.byte_len, tensor.ggml_type));
                }
            }
        }
        let ple_download_bytes = if explicit_ple.is_some() {
            0u64
        } else {
            meta.ple_size_bytes.unwrap_or(0)
        };

        match arch {
            deepseek_v4_flash::ARCHITECTURE => {
                let cfg = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(shards)
                    .map_err(|err| {
                        format!("cannot parse DeepSeek-V4.1-Flash GGUF metadata: {err}")
                    })?;
                validate_gguf_backbone_tensor_types(shards, arch, Some(cfg.num_layers))?;
                if let Some((_, ple_ty)) = explicit_ple {
                    validate_gguf_ple_tensor_type(arch, ple_ty)?;
                }
                let (mmproj_bytes, mmproj_download_bytes) = if aux.disable_vision {
                    (0u64, 0u64)
                } else if let Some(explicit) = aux.mmproj_path {
                    let mm_meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    deepseek_v4_flash::DeepSeekV4VisionConfig::from_mmproj_metadata(
                        &mm_meta,
                        cfg.hidden_size,
                    )
                    .map_err(|err| {
                        format!("incompatible --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    (
                        deepseek_v4_flash::DeepSeekV4VisionConfig::mmproj_resident_bytes(&file),
                        0u64,
                    )
                } else if let Some(ref mmproj_file) = meta.mmproj_file {
                    let bytes = remote_mmproj_compatible_bytes(
                        mmproj_file,
                        deepseek_v4_flash::VISION_PROJECTOR_TYPE,
                        cfg.hidden_size,
                    );
                    if bytes == 0 {
                        metal::log_warn!(
                            metal::log::LogDomain::Engine,
                            model = deepseek_v4_flash::ARCHITECTURE,
                            "ignoring remote mmproj '{}' for '{}': incompatible projector metadata for hidden_size={}",
                            meta.mmproj_path.as_deref().unwrap_or("<unknown>"),
                            meta.spec,
                            cfg.hidden_size
                        );
                    }
                    let dl = if bytes > 0 {
                        meta.mmproj_size_bytes.unwrap_or(bytes)
                    } else {
                        0
                    };
                    (bytes, dl)
                } else {
                    (0u64, 0u64)
                };
                let (bundled_speculator, drafter_download_bytes) = if aux.skip_bundled_drafter {
                    (None, 0u64)
                } else {
                    remote_dspark_speculator(meta, cfg.hidden_size, cfg.num_layers)
                };
                let total_download = backbone_download_bytes
                    .saturating_add(ple_download_bytes)
                    .saturating_add(mmproj_download_bytes)
                    .saturating_add(drafter_download_bytes);
                let mut profile = build_deepseek_v4_gguf_profile(
                    shards,
                    &cfg,
                    mmproj_bytes,
                    bundled_speculator,
                    source_label,
                    true,
                    Some(total_download),
                );
                if let Some((ple_bytes, _)) = explicit_ple {
                    profile.disk_backed_weight_bytes = ple_bytes;
                }
                Ok(profile)
            }
            qwen4::GGUF_ARCHITECTURE => {
                let cfg = qwen4::Qwen4Config::from_gguf_shard_set(shards)
                    .map_err(|err| format!("cannot parse qwen4exp GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    shards,
                    arch,
                    Some(cfg.text.num_hidden_layers),
                )?;
                if let Some((_, ple_ty)) = explicit_ple {
                    validate_gguf_ple_tensor_type(arch, ple_ty)?;
                }
                let (mmproj_bytes, mmproj_download_bytes) = if aux.disable_vision {
                    (0u64, 0u64)
                } else if let Some(explicit) = aux.mmproj_path {
                    let mm_meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file =
                        validate_qwen4_mmproj_header(explicit, &mm_meta, cfg.text.hidden_size)?;
                    (file.tensor_bytes(), 0u64)
                } else if let Some(ref mmproj_file) = meta.mmproj_file {
                    let bytes = remote_mmproj_compatible_bytes(
                        mmproj_file,
                        qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE,
                        cfg.text.hidden_size,
                    );
                    if bytes == 0 {
                        metal::log_warn!(
                            metal::log::LogDomain::Engine,
                            model = qwen4::GGUF_ARCHITECTURE,
                            "ignoring remote mmproj '{}' for '{}': incompatible projector metadata for hidden_size={}",
                            meta.mmproj_path.as_deref().unwrap_or("<unknown>"),
                            meta.spec,
                            cfg.text.hidden_size
                        );
                    }
                    let dl = if bytes > 0 {
                        meta.mmproj_size_bytes.unwrap_or(bytes)
                    } else {
                        0
                    };
                    (bytes, dl)
                } else {
                    (0u64, 0u64)
                };
                let total_download = backbone_download_bytes
                    .saturating_add(ple_download_bytes)
                    .saturating_add(mmproj_download_bytes);
                let mut profile = build_qwen4_gguf_profile(
                    shards,
                    &cfg,
                    mmproj_bytes,
                    source_label,
                    true,
                    Some(total_download),
                );
                if let Some((ple_bytes, ple_ty)) = explicit_ple {
                    profile.disk_backed_weight_bytes = ple_bytes;
                    if ple_bytes > 0 {
                        profile.disk_backed_label = qwen4_ple_disk_label(Some(ple_ty));
                    }
                }
                Ok(profile)
            }
            hy4_flash::HY4_GGUF_ARCHITECTURE => {
                let cfg = hy4_flash::Hy4Config::from_gguf(shards)
                    .map_err(|err| format!("cannot parse hy_v4_flash GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    shards,
                    arch,
                    Some(cfg.text.num_hidden_layers),
                )?;
                if let Some((_, ple_ty)) = explicit_ple {
                    validate_gguf_ple_tensor_type(arch, ple_ty)?;
                }
                let (mmproj_bytes, mmproj_download_bytes) = if aux.disable_vision {
                    (0u64, 0u64)
                } else if let Some(explicit) = aux.mmproj_path {
                    let mm_meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    hy4_flash::Hy4VisionConfig::from_mmproj_gguf(&file, &mm_meta, cfg.text.hidden_size)
                        .map_err(|err| {
                            format!("incompatible --mmproj '{}': {err}", explicit.display())
                        })?;
                    (file.tensor_bytes(), 0u64)
                } else if let Some(ref mmproj_file) = meta.mmproj_file {
                    let bytes = remote_mmproj_compatible_bytes(
                        mmproj_file,
                        hy4_flash::HY4_MMPROJ_PROJECTOR_TYPE,
                        cfg.text.hidden_size,
                    );
                    if bytes == 0 {
                        metal::log_warn!(
                            metal::log::LogDomain::Engine,
                            model = hy4_flash::HY4_GGUF_ARCHITECTURE,
                            "ignoring remote mmproj '{}' for '{}': incompatible projector metadata for hidden_size={}",
                            meta.mmproj_path.as_deref().unwrap_or("<unknown>"),
                            meta.spec,
                            cfg.text.hidden_size
                        );
                    }
                    let dl = if bytes > 0 {
                        meta.mmproj_size_bytes.unwrap_or(bytes)
                    } else {
                        0
                    };
                    (bytes, dl)
                } else {
                    (0u64, 0u64)
                };
                let (bundled_speculator, drafter_download_bytes) = if aux.skip_bundled_drafter {
                    (None, 0u64)
                } else {
                    remote_hy4_dfly_speculator(meta, &cfg)
                };
                let total_download = backbone_download_bytes
                    .saturating_add(ple_download_bytes)
                    .saturating_add(mmproj_download_bytes)
                    .saturating_add(drafter_download_bytes);
                let mut profile = build_hy4_flash_gguf_profile(
                    shards,
                    &cfg,
                    mmproj_bytes,
                    bundled_speculator,
                    source_label,
                    true,
                    Some(total_download),
                );
                if let Some((ple_bytes, _)) = explicit_ple {
                    profile.disk_backed_weight_bytes = ple_bytes;
                    if ple_bytes > 0 {
                        profile.disk_backed_label = Some("Engram (NVMe BF16)");
                    }
                }
                Ok(profile)
            }
            mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE => {
                let cfg = mistral_large5::MistralLarge5Config::from_gguf_shard_set(shards)
                    .map_err(|err| format!("cannot parse nemochonk GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    shards,
                    arch,
                    Some(cfg.text_config.num_hidden_layers),
                )?;
                let (mmproj_bytes, mmproj_download_bytes) = if aux.disable_vision {
                    (0u64, 0u64)
                } else if let Some(explicit) = aux.mmproj_path {
                    let mm_meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    mistral_large5::MistralLarge5VisionConfig::from_mmproj_metadata(
                        &mm_meta,
                        &file,
                        cfg.text_config.hidden_size,
                    )
                    .map_err(|err| {
                        format!("incompatible --mmproj '{}': {err}", explicit.display())
                    })?;
                    (file.tensor_bytes(), 0u64)
                } else if let Some(ref mmproj_file) = meta.mmproj_file {
                    let bytes = remote_mmproj_compatible_bytes(
                        mmproj_file,
                        mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE,
                        cfg.text_config.hidden_size,
                    );
                    if bytes == 0 {
                        metal::log_warn!(
                            metal::log::LogDomain::Engine,
                            model = mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE,
                            "ignoring remote mmproj '{}' for '{}': incompatible projector metadata for hidden_size={}",
                            meta.mmproj_path.as_deref().unwrap_or("<unknown>"),
                            meta.spec,
                            cfg.text_config.hidden_size
                        );
                    }
                    let dl = if bytes > 0 {
                        meta.mmproj_size_bytes.unwrap_or(bytes)
                    } else {
                        0
                    };
                    (bytes, dl)
                } else {
                    (0u64, 0u64)
                };
                let total_download = backbone_download_bytes.saturating_add(mmproj_download_bytes);
                Ok(build_nemochonk_gguf_profile(
                    shards,
                    &cfg,
                    mmproj_bytes,
                    source_label,
                    true,
                    Some(total_download),
                ))
            }
            muse_glimmer::GGUF_ARCHITECTURE => {
                let cfg = muse_glimmer::MuseGlimmerConfig::from_gguf_shard_set(shards)
                    .map_err(|err| format!("cannot parse muse-glimmer GGUF metadata: {err}"))?;
                validate_gguf_backbone_tensor_types(
                    shards,
                    arch,
                    Some(cfg.text_config.num_hidden_layers),
                )?;
                let (mmproj_bytes, mmproj_download_bytes) = if aux.disable_vision {
                    (0u64, 0u64)
                } else if let Some(explicit) = aux.mmproj_path {
                    let mm_meta = blocks::gguf::inspect_mmproj_gguf(explicit).map_err(|err| {
                        format!("invalid --mmproj '{}': {err}", explicit.display())
                    })?;
                    let file = blocks::gguf::GgufFile::open(explicit).map_err(|err| {
                        format!("cannot open --mmproj '{}': {err}", explicit.display())
                    })?;
                    muse_glimmer::MuseGlimmerVisionConfig::from_mmproj_gguf_with_metadata(
                        &file,
                        &mm_meta,
                        cfg.text_config.hidden_size,
                    )
                    .map_err(|err| {
                        format!("incompatible --mmproj '{}': {err}", explicit.display())
                    })?;
                    (file.tensor_bytes(), 0u64)
                } else if let Some(ref mmproj_file) = meta.mmproj_file {
                    let bytes = remote_mmproj_compatible_bytes(
                        mmproj_file,
                        muse_glimmer::GGUF_VISION_PROJECTOR_TYPE,
                        cfg.text_config.hidden_size,
                    );
                    if bytes == 0 {
                        metal::log_warn!(
                            metal::log::LogDomain::Engine,
                            model = muse_glimmer::GGUF_ARCHITECTURE,
                            "ignoring remote mmproj '{}' for '{}': incompatible projector metadata for hidden_size={}",
                            meta.mmproj_path.as_deref().unwrap_or("<unknown>"),
                            meta.spec,
                            cfg.text_config.hidden_size
                        );
                    }
                    let dl = if bytes > 0 {
                        meta.mmproj_size_bytes.unwrap_or(bytes)
                    } else {
                        0
                    };
                    (bytes, dl)
                } else {
                    (0u64, 0u64)
                };
                let total_download = backbone_download_bytes.saturating_add(mmproj_download_bytes);
                Ok(build_muse_glimmer_gguf_profile(
                    shards,
                    &cfg,
                    mmproj_bytes,
                    source_label,
                    true,
                    Some(total_download),
                ))
            }
            other => Err(format!(
                "unsupported GGUF architecture '{other}' in 'hf:{}'; Genie supports '{}', '{}', '{}', '{}', and '{}'",
                meta.spec,
                deepseek_v4_flash::ARCHITECTURE,
                qwen4::GGUF_ARCHITECTURE,
                hy4_flash::HY4_GGUF_ARCHITECTURE,
                mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE,
                muse_glimmer::GGUF_ARCHITECTURE,
            )),
        }
    }

    /// Resolve a Hugging Face spec: uses the local HF cache snapshot when
    /// already downloaded (0 ms, offline-safe), otherwise fetches lightweight
    /// remote metadata without downloading any weights.
    #[allow(dead_code)]
    pub fn from_hf_spec(spec: &HfRepoSpec) -> Result<Self, String> {
        Self::from_hf_spec_with_gguf_options(spec, GgufAuxOptions::default())
    }

    /// Resolve a Hugging Face spec with explicit GGUF auxiliary overrides
    /// (`--ple` / `--gguf-shard`, `--mmproj`, `--no-vision`), routing GGUF
    /// repositories through bounded HTTP `Range` header inspection when uncached.
    pub fn from_hf_spec_with_gguf_options(
        spec: &HfRepoSpec,
        aux: GgufAuxOptions<'_>,
    ) -> Result<Self, String> {
        Self::from_hf_spec_with_gguf_options_classified(spec, aux).map(|(profile, _)| profile)
    }

    /// Like [`Self::from_hf_spec_with_gguf_options`], additionally reporting
    /// whether the resolved checkpoint is a GGUF checkpoint (`true`) or a
    /// SafeTensors checkpoint (`false`).
    pub(crate) fn from_hf_spec_with_gguf_options_classified(
        spec: &HfRepoSpec,
        aux: GgufAuxOptions<'_>,
    ) -> Result<(Self, bool), String> {
        if aux.disable_vision && aux.mmproj_path.is_some() {
            return Err("cannot specify both --mmproj and --no-vision".to_string());
        }
        if let Some(resolved) = hub::resolve_cached_hf_model(spec) {
            let (merged_shards, merged_mmproj) = merge_resolved_hf_aux(
                &resolved,
                aux.extra_gguf_shards,
                aux.mmproj_path,
                aux.disable_vision,
            );
            let is_gguf = is_gguf_file_path(&resolved.primary_path)
                || (resolved.primary_path.is_dir()
                    && !resolved.primary_path.join("config.json").is_file()
                    && dir_contains_gguf_files(&resolved.primary_path));
            let mut profile = Self::from_local_path_with_gguf_options(
                &resolved.primary_path,
                GgufAuxOptions {
                    extra_gguf_shards: &merged_shards,
                    mmproj_path: merged_mmproj.as_deref(),
                    disable_vision: aux.disable_vision,
                    skip_bundled_drafter: aux.skip_bundled_drafter,
                },
            )?;
            profile.source_label = format!("hf:{spec} (cached)");
            return Ok((profile, is_gguf));
        }
        if spec.variant().is_some() {
            let gguf_meta = hub::fetch_remote_gguf_metadata_blocking_with_options(
                spec,
                aux.skip_bundled_drafter,
            )
            .map_err(|err| err.to_string())?;
            return Ok((Self::from_remote_gguf_metadata(&gguf_meta, aux)?, true));
        }
        match hub::fetch_remote_repo_metadata_blocking(spec) {
            Ok(meta) => {
                let mut profile = Self::from_remote_metadata(&meta)?;
                if aux.disable_vision {
                    profile.supports_vision = false;
                    profile.supports_video = false;
                }
                Ok((profile, false))
            }
            Err(hub::HfDownloadError::GgufOnlyRepo { .. }) => {
                let gguf_meta = hub::fetch_remote_gguf_metadata_blocking_with_options(
                    spec,
                    aux.skip_bundled_drafter,
                )
                .map_err(|err| err.to_string())?;
                Ok((Self::from_remote_gguf_metadata(&gguf_meta, aux)?, true))
            }
            Err(err) => Err(err.to_string()),
        }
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
    pub expert_residency: ExpertResidencyPolicy,
    pub mode: PlannerMode,
    /// Optional validated local `ExpertHotsetProfile` v2 used to compute the
    /// empirical mass-knee `B_moe_sustain` working set when paired with
    /// `hotset_knee_bandwidths`.
    pub hotset_profile: Option<ExpertHotsetProfile>,
    /// Optional `(uma_bandwidth_bytes_per_sec, nvme_bandwidth_bytes_per_sec)` pair
    /// for empirical hotset mass-knee `B_moe_sustain` sizing.
    pub hotset_knee_bandwidths: Option<(f64, f64)>,
    /// Optional live host wireable UMA ceiling (`B_live_genie_ceil`) sensed
    /// via Darwin `host_statistics64`. When set, clamps both `Auto` and
    /// `CappedBytes` budgets to live wireable headroom.
    pub live_genie_ceiling_bytes: Option<u64>,
}

impl PlannerConstraints {
    /// Fail-open probe for a validated cold-tier v2 `expert-hotset.json` for `model_dir`,
    /// populating `hotset_profile` and hardware-derived `hotset_knee_bandwidths` when found.
    pub fn apply_local_expert_hotset(
        &mut self,
        host: &HostProfile,
        model_dir: &Path,
        extra_gguf_shards: &[PathBuf],
        profile: &ModelProfile,
        cold_dir: Option<&Path>,
    ) {
        if let Some(hotset) = probe_local_expert_hotset(
            model_dir,
            extra_gguf_shards,
            profile,
            self.expert_residency,
            cold_dir,
        ) {
            self.hotset_profile = Some(hotset);
            self.hotset_knee_bandwidths =
                Some(host.estimated_uma_and_nvme_bandwidth_bytes_per_sec());
        }
    }
}

/// Fail-open probe for a validated local cold-tier v2 [`ExpertHotsetProfile`]
/// (`expert-hotset.json`) matching `model_dir`'s `weights_digest` and MoE geometry.
///
/// Active only when `!matches!(expert_residency, ExpertResidencyPolicy::ForceResident)`,
/// `cold_dir` is enabled, and the model supports expert streaming.
pub fn probe_local_expert_hotset(
    model_dir: &Path,
    extra_gguf_shards: &[PathBuf],
    profile: &ModelProfile,
    expert_residency: ExpertResidencyPolicy,
    cold_dir: Option<&Path>,
) -> Option<ExpertHotsetProfile> {
    if matches!(expert_residency, ExpertResidencyPolicy::ForceResident)
        || !profile.architecture.supports_expert_streaming()
        || profile.moe_layer_specs.is_empty()
    {
        return None;
    }
    let cold_root = cold_dir.filter(|p| !p.as_os_str().is_empty())?;
    if !cold_root.is_dir() {
        return None;
    }

    const MAX_COLD_NAMESPACE_DIRS: usize = 256;
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    let direct = cold_root.join(blocks::EXPERT_HOTSET_FILENAME);
    if direct.is_file() {
        let mtime = std::fs::metadata(&direct)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        candidates.push((mtime, direct));
    }
    if let Ok(entries) = std::fs::read_dir(cold_root) {
        let mut scanned = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            scanned += 1;
            if scanned > MAX_COLD_NAMESPACE_DIRS {
                break;
            }
            let hotset_path = path.join(blocks::EXPERT_HOTSET_FILENAME);
            if hotset_path.is_file() {
                let mtime = std::fs::metadata(&hotset_path)
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                candidates.push((mtime, hotset_path));
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    // Check most recently modified profiles first (deterministic path tie-breaker).
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let num_layers = profile.moe_layer_specs.len();
    let num_experts = profile.moe_layer_specs[0].num_experts;
    let top_k = profile.moe_layer_specs[0].top_k;
    if num_layers == 0 || num_experts == 0 || top_k == 0 {
        return None;
    }

    // Prefilter candidate JSON files by size (<= 64 MiB) and `(version >= 2,
    // num_layers, num_experts)` across all streaming MoE architectures before
    // computing weight digests, avoiding unbounded JSON parsing or multi-GB
    // shard hashing when no valid v2 candidate matches.
    let any_geometry_match = candidates.iter().any(|(_, path)| {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        const MAX_HOTSET_PREFILTER_BYTES: u64 = 64 * 1024 * 1024;
        if meta.len() > MAX_HOTSET_PREFILTER_BYTES {
            return false;
        }
        let Ok(raw) = std::fs::read_to_string(path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        val.get("version").and_then(Value::as_u64).unwrap_or(0) >= 2
            && val.get("num_layers").and_then(Value::as_u64) == Some(num_layers as u64)
            && val.get("num_experts").and_then(Value::as_u64) == Some(num_experts as u64)
    });
    if !any_geometry_match {
        return None;
    }

    let weights_digest = resolve_local_weights_digest_for_hotset(
        model_dir,
        extra_gguf_shards,
        profile.architecture,
    )?;
    for (_, path) in candidates {
        if let Some(loaded) = ExpertHotsetProfile::load_validated_with_top_k(
            &path,
            &weights_digest,
            num_layers,
            num_experts,
            top_k,
        ) {
            if loaded.layers.iter().any(|l| !l.sorted_mass.is_empty()) {
                return Some(loaded);
            }
        }
    }
    None
}

fn resolve_local_weights_digest_for_hotset(
    model_dir: &Path,
    extra_gguf_shards: &[PathBuf],
    arch: ModelArchitecture,
) -> Option<String> {
    match arch {
        ModelArchitecture::Qwen4Moe => qwen4::Qwen4Weights::open(model_dir)
            .ok()
            .map(|w| w.weight_identity().to_string())
            .or_else(|| {
                qwen4::Qwen4GgufWeights::open_with_auxiliary(model_dir, extra_gguf_shards)
                    .ok()
                    .map(|w| engine::derive_qwen4_gguf_weights_key(&w))
            }),
        ModelArchitecture::MiniCpm5Moe => minicpm5::MiniCpm5Config::load(model_dir)
            .ok()
            .and_then(|cfg| minicpm5::MiniCpm5Weights::open(model_dir, cfg).ok())
            .map(|w| {
                let mut hex = String::with_capacity(64);
                for byte in w.header_digest() {
                    use std::fmt::Write as _;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                hex
            }),
        ModelArchitecture::CloverMoe => clover::CloverWeights::open(model_dir)
            .ok()
            .map(|w| w.weight_identity().to_string()),
        ModelArchitecture::Inkling2Loop => inkling2::Inkling2Weights::open(model_dir)
            .ok()
            .and_then(|w| w.weight_identity().ok()),
        ModelArchitecture::Hy4Flash => hy4_flash::Hy4Weights::open(model_dir)
            .ok()
            .and_then(|w| w.weight_identity().ok()),
        ModelArchitecture::MistralLarge5 => {
            mistral_large5::MistralLarge5Weights::open_dir(model_dir)
                .ok()
                .map(|w| w.weight_identity().to_string())
        }
        _ => None,
    }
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
            expert_residency: ExpertResidencyPolicy::Auto,
            mode: PlannerMode::Serve,
            hotset_profile: None,
            hotset_knee_bandwidths: None,
            live_genie_ceiling_bytes: None,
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
    /// Planned MoE expert slot pool + shared staging budget (`Some(bytes)` when
    /// streamed under `Auto` or `CappedBytes`; `None` for non-MoE models or
    /// `ForceResident`).
    pub expert_pool_budget_bytes: Option<u64>,
    /// Optional `Auto`-only expert pool cap to forward into
    /// `EngineOpenOptions::with_auto_expert_pool_cap_bytes(...)`.
    pub auto_expert_pool_cap_bytes: Option<usize>,
    /// Whether an `Auto` streamed plan achieves full Identity-Slot capacity
    /// (`pool_bytes >= routed_expert_weight_bytes + shared_staging_bytes`) and
    /// promotes in-place to `FullResident` once populated.
    pub expert_identity_full_capacity: bool,
    pub effective_weight_bytes: u64,
    pub drafter_weight_bytes: u64,
    /// Active speculator label selected for this plan (e.g. `"speculator/"` or
    /// `"native mtp (depth=3)"`, or `None` when disabled/absent).
    pub active_speculator_label: Option<String>,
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

/// Resolved physical MoE geometry bounds for a streamable MoE [`ModelProfile`].
struct MoeGeometryBounds {
    non_expert_bytes: u64,
    routed_expert_bytes: u64,
    shared_staging_bytes: u64,
    moe_min_bytes: u64,
    layer_specs: Vec<LayerExpertSpec>,
}

impl MoeGeometryBounds {
    fn from_model(model: &ModelProfile) -> Option<Self> {
        if !model.architecture.supports_expert_streaming() {
            return None;
        }
        let non_expert_bytes = model.non_expert_weight_bytes?;
        let routed_expert_bytes = model.routed_expert_weight_bytes?;
        if routed_expert_bytes == 0 {
            return None;
        }
        let shared_staging_bytes = model.moe_shared_staging_bytes;
        if model.moe_layer_specs.is_empty() {
            // Without per-layer geometry (num_experts/top_k), wave and B_moe_min
            // sizing cannot be derived cleanly; fall back to non-streamed planning
            // rather than inventing a degenerate 1-expert floor.
            return None;
        }
        let layer_specs = model.moe_layer_specs.clone();
        let routed_plus_staging = routed_expert_bytes.saturating_add(shared_staging_bytes);
        let moe_min_bytes =
            blocks::moe_min_working_set_bytes(&layer_specs, shared_staging_bytes as usize)
                .map(|b| (b as u64).min(routed_plus_staging))
                .unwrap_or(routed_plus_staging);
        Some(Self {
            non_expert_bytes,
            routed_expert_bytes,
            shared_staging_bytes,
            moe_min_bytes,
            layer_specs,
        })
    }

    fn routed_plus_staging_bytes(&self) -> u64 {
        self.routed_expert_bytes
            .saturating_add(self.shared_staging_bytes)
    }

    /// Physical pool bytes required so every routed MoE layer holds at least
    /// `ceil(E_l / target_waves)` slots (clamped to `[top_k_l, E_l]`).
    fn wave_target_pool_bytes(&self, target_waves: usize) -> u64 {
        let w = target_waves.max(1);
        let routed_plus_staging = self.routed_plus_staging_bytes();
        if w == 1 {
            return routed_plus_staging;
        }
        let mut sum = self.shared_staging_bytes;
        for spec in &self.layer_specs {
            let slots = spec
                .num_experts
                .div_ceil(w)
                .clamp(spec.top_k, spec.num_experts);
            let layer_bytes = (slots as u64).saturating_mul(spec.bytes_per_expert as u64);
            sum = sum.saturating_add(layer_bytes);
        }
        sum.clamp(self.moe_min_bytes, routed_plus_staging)
    }

    /// Worst-case cold prefill wave count `W_prefill = max_l ceil(E_l / S_l)`
    /// for a candidate expert-pool budget (`1` when full Identity-Slot capacity
    /// fits, `usize::MAX` if below `B_moe_min`).
    fn estimate_prefill_waves(&self, pool_budget_bytes: u64) -> usize {
        let routed_plus_staging = self.routed_plus_staging_bytes();
        if pool_budget_bytes >= routed_plus_staging {
            return 1;
        }
        if pool_budget_bytes < self.moe_min_bytes {
            return usize::MAX;
        }
        let slot_budget =
            usize::try_from(pool_budget_bytes.saturating_sub(self.shared_staging_bytes))
                .unwrap_or(usize::MAX);
        let slots = blocks::distribute_layer_slots(&self.layer_specs, slot_budget);
        self.layer_specs
            .iter()
            .zip(slots.iter())
            .map(|(spec, &s)| spec.num_experts.div_ceil(s.max(1)))
            .max()
            .unwrap_or(1)
    }

    fn sustain_bytes(
        &self,
        model: &ModelProfile,
        drafter_weight_bytes: u64,
        constraints: &PlannerConstraints,
        concurrency: usize,
    ) -> u64 {
        let workload = if model.kind == ModelKind::Decision {
            MoeStepWorkload::Decision
        } else if !constraints.speculative_disabled
            && (drafter_weight_bytes > 0 || model.architecture == ModelArchitecture::CloverMoe)
        {
            MoeStepWorkload::SpeculativeGeneration {
                max_spec_width: MAX_SPEC_BURST_WIDTH,
            }
        } else {
            MoeStepWorkload::Generation {
                concurrency: concurrency.max(1),
            }
        };
        let hotset_knee = constraints.hotset_profile.as_ref().and_then(|profile| {
            constraints
                .hotset_knee_bandwidths
                .map(|(uma_bw, nvme_bw)| HotsetKneeInputs {
                    profile,
                    trunk_bytes: usize::try_from(
                        self.non_expert_bytes.saturating_add(drafter_weight_bytes),
                    )
                    .unwrap_or(usize::MAX),
                    uma_bandwidth_bytes_per_sec: uma_bw,
                    nvme_bandwidth_bytes_per_sec: nvme_bw,
                })
        });
        let routed_plus_staging = self.routed_plus_staging_bytes();
        blocks::moe_sustain_working_set_bytes(
            &self.layer_specs,
            self.shared_staging_bytes as usize,
            workload.step_width(),
            hotset_knee,
        )
        .map(|b| (b as u64).clamp(self.moe_min_bytes, routed_plus_staging))
        .unwrap_or(self.moe_min_bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpeculativeBudgetMode {
    disabled: bool,
    native_mtp_active: bool,
}

/// Pure, deterministic Context-First Default-Lazy two-phase solver for Genie's
/// runtime configuration.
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
    let effective_lookup_window = if is_decision {
        0
    } else {
        constraints.lookup_window_tokens
    };
    let mut bundled_local_drafter_dir = if !is_decision
        && !constraints.speculative_disabled
        && constraints.external_drafter_bytes == 0
        && !model.is_remote
        && !model.bundled_speculator_is_native_mtp
    {
        discover_local_bundled_speculator(Path::new(&model.source_label)).map(|f| f.dir)
    } else {
        None
    };
    let drafter_pricing_ctx = constraints.context.unwrap_or(target_context);
    let mut dual_spec_selected_dflash2 = false;
    let mut dual_spec_fell_back_to_mtp = false;
    let (mut drafter_weight_bytes, mut active_speculator_label, native_mtp_active) =
        if is_decision || constraints.speculative_disabled {
            bundled_local_drafter_dir = None;
            (0u64, None, false)
        } else if constraints.external_drafter_bytes > 0 {
            bundled_local_drafter_dir = None;
            (
                constraints.external_drafter_bytes,
                Some("speculator".to_string()),
                false,
            )
        } else {
            let candidate_bytes = if let Some(ref dir) = bundled_local_drafter_dir {
                estimate_local_drafter_bytes(dir, drafter_pricing_ctx)
            } else {
                model.bundled_speculator_bytes
            };
            if let Some(ref fallback_label) = model.native_mtp_fallback_label {
                // Conservative static-UMA probe matching `mistral_large5_resident.rs`
                // (`Bf16` KV unless explicitly constrained, `concurrency >= 1`) so
                // `genie plan` and `genie serve` select the exact same speculator.
                let probe_kv = constraints.kv_format.unwrap_or(KvFormat::Bf16);
                let probe_cached =
                    constraints
                        .cached_state_format
                        .unwrap_or(if probe_kv == KvFormat::Int8 {
                            CachedStateFormat::Int8
                        } else {
                            CachedStateFormat::Exact
                        });
                let probe_conc = constraints.concurrency.unwrap_or(1).max(1);
                let probe_ctx = constraints.context.unwrap_or(target_context);
                let probe_spec_mode = SpeculativeBudgetMode {
                    disabled: false,
                    native_mtp_active: false,
                };
                let non_expert = model
                    .non_expert_weight_bytes
                    .unwrap_or(model.resident_weight_bytes);
                let routed_experts = model.routed_expert_weight_bytes.unwrap_or(0);
                let probe_fixed_non_expert = estimate_non_moe_runtime_bytes(
                    model,
                    non_expert,
                    0,
                    probe_kv,
                    probe_cached,
                    probe_conc,
                    probe_ctx,
                    constraints.prefix_cache_enabled,
                    probe_spec_mode,
                    constraints.mode,
                    effective_lookup_window,
                );
                let dflash2_fits = blocks::static_full_resident_moe_fits(
                    host.working_set_bytes,
                    host.total_uma_bytes,
                    constraints.expert_residency,
                    probe_fixed_non_expert,
                    routed_experts,
                    candidate_bytes,
                );
                if dflash2_fits {
                    dual_spec_selected_dflash2 = true;
                    (
                        candidate_bytes,
                        model.bundled_speculator_label.clone(),
                        false,
                    )
                } else {
                    dual_spec_fell_back_to_mtp = true;
                    bundled_local_drafter_dir = None;
                    (
                        model.native_mtp_fallback_bytes,
                        Some(fallback_label.clone()),
                        true,
                    )
                }
            } else {
                let lbl = if candidate_bytes > 0 {
                    model.bundled_speculator_label.clone()
                } else {
                    None
                };
                let is_mtp = lbl.is_some() && model.bundled_speculator_is_native_mtp;
                (candidate_bytes, lbl, is_mtp)
            }
        };
    let spec_mode = SpeculativeBudgetMode {
        disabled: constraints.speculative_disabled,
        native_mtp_active,
    };

    let mut safe_budget = host.safe_budget_bytes();
    let mut anon_ceil = host.anon_vm_ceiling_bytes();
    let mut usable_uma = host.usable_uma_bytes();
    if let Some(live_ceil) = constraints.live_genie_ceiling_bytes {
        safe_budget = safe_budget.min(live_ceil.saturating_sub(SCRATCH_RESERVE_BYTES));
        anon_ceil = anon_ceil.min(live_ceil);
        usable_uma = usable_uma.min(live_ceil);
    }
    // Plan each model against the full host UMA budget without static 1/N
    // halving under `--max-loaded-models >= 2`: when combined footprints fit
    // (e.g. a 35B MoE + a small ASR/decision model, or models with explicit
    // `GENIE_EXPERT_CACHE_BYTES` caps), ModelManager keeps both resident;
    // when two large models exceed safe UMA, ModelManager evicts the idle
    // model cleanly so the active model retains full context and W=1 speed.
    let moe_bounds = MoeGeometryBounds::from_model(model);
    let explicit_hqk4v3_unsupported =
        constraints.kv_format == Some(KvFormat::HqK4V3) && !model.supports_hqk4v3_kv();
    let kv_candidates: Vec<KvFormat> = match constraints.kv_format {
        Some(explicit) => vec![explicit],
        None if model.supports_hqk4v3_kv() => {
            vec![KvFormat::Bf16, KvFormat::Int8, KvFormat::HqK4V3]
        }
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
    // 4. On HqK4V3-capable architectures under tight UMA, step down to HqK4V3 KV
    //    (4.41x-4.49x smaller than BF16) to preserve long-context capacity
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

    // Zero-copy `MAP_PRIVATE` GGUF MoE checkpoints consist of read-only file-backed
    // clean pages (`0 B` anonymous `SlotPool`). When all routed experts plus a viable
    // session fit inside `safe_budget` (still respecting any live wireable ceiling),
    // promote directly to zero-copy full-resident instead of clamping to the 60%
    // anonymous `SlotPool` ceiling (`anon_ceil`) or spilling into NVMe streaming.
    let zero_copy_gguf_auto_full_resident = if model.is_zero_copy_gguf
        && matches!(constraints.expert_residency, ExpertResidencyPolicy::Auto)
    {
        if let Some(ref bounds) = moe_bounds {
            let full_weights = bounds
                .non_expert_bytes
                .saturating_add(bounds.routed_expert_bytes);
            let min_ctx = constraints
                .context
                .unwrap_or_else(|| MINIMAL_SESSION_CONTEXT.min(target_context))
                .max(1);
            let probe_conc = constraints.concurrency.unwrap_or(1).max(1);
            let weights_total = full_weights.saturating_add(drafter_weight_bytes);
            weights_total <= safe_budget
                && tiers.iter().any(|&(kv, cached, _)| {
                    let peak = estimate_peak_uma_bytes(
                        model,
                        full_weights,
                        drafter_weight_bytes,
                        kv,
                        cached,
                        probe_conc,
                        min_ctx,
                        constraints.prefix_cache_enabled,
                        spec_mode,
                        constraints.mode,
                        effective_lookup_window,
                    );
                    peak <= safe_budget.saturating_add(SCRATCH_RESERVE_BYTES)
                })
        } else {
            false
        }
    } else {
        false
    };

    let is_auto_streamed = moe_bounds.is_some()
        && matches!(constraints.expert_residency, ExpertResidencyPolicy::Auto)
        && !zero_copy_gguf_auto_full_resident;
    let base_budget = if is_auto_streamed {
        safe_budget.min(anon_ceil)
    } else {
        safe_budget
    };
    let phase1_budget = base_budget;

    // Physical UMA auto-admission gate for DeepSeek-V4.1-Flash auto-discovered
    // DSpark sidecars: omit auto-DSpark when reserving its bytes would shrink
    // `MoeSlotPool` below one verify working set (`moe_min_bytes`).
    let mut dspark_auto_omitted_reason: Option<String> = None;
    if model.architecture == ModelArchitecture::DeepSeekV4Flash
        && !constraints.speculative_disabled
        && constraints.external_drafter_bytes == 0
        && drafter_weight_bytes > 0
    {
        if let Some(bounds) = &moe_bounds {
            let probe_conc = constraints.concurrency.unwrap_or(1).max(1);
            let probe_ctx = constraints.context.unwrap_or(target_context);
            let probe_sessions = model
                .session_state_bytes_per_lane(probe_ctx, KvFormat::Bf16)
                .saturating_mul(probe_conc as u64);
            let (moe_required_bytes, residency_label) = match constraints.expert_residency {
                ExpertResidencyPolicy::ForceResident => {
                    (bounds.routed_plus_staging_bytes(), "FullResident MoE")
                }
                ExpertResidencyPolicy::CappedBytes(cap) => {
                    ((cap as u64).max(bounds.moe_min_bytes), "MoeSlotPool")
                }
                ExpertResidencyPolicy::Auto if zero_copy_gguf_auto_full_resident => {
                    (bounds.routed_expert_bytes, "FullResident GGUF MoE")
                }
                ExpertResidencyPolicy::Auto => (bounds.moe_min_bytes, "MoeSlotPool"),
            };
            let min_required_with_dspark = bounds
                .non_expert_bytes
                .saturating_add(moe_required_bytes)
                .saturating_add(probe_sessions)
                .saturating_add(drafter_weight_bytes);
            if min_required_with_dspark > phase1_budget {
                dspark_auto_omitted_reason = Some(format!(
                    "Auto-DSpark ({}, {}) omitted on this UMA budget ({}) to preserve required {} residency ({}); pass --speculative <path.gguf> or GENIE_SPEC_FORCE=1 to force",
                    active_speculator_label.as_deref().unwrap_or("dspark.gguf"),
                    hub::format_bytes(drafter_weight_bytes),
                    hub::format_bytes(phase1_budget),
                    residency_label,
                    hub::format_bytes(moe_required_bytes),
                ));
                drafter_weight_bytes = 0;
                active_speculator_label = None;
                bundled_local_drafter_dir = None;
            }
        }
    }

    let max_cap = constraints
        .context
        .map_or_else(|| model.max_configurable_context(), |c| c.max(1));

    // Phase 1: Solve (kv_format, cached_state_format, activation_format, concurrency, context).
    let (kv_format, cached_state_format, activation_format, concurrency, context) =
        match (&moe_bounds, constraints.expert_residency) {
            (Some(bounds), ExpertResidencyPolicy::Auto) if zero_copy_gguf_auto_full_resident => {
                let full_weights = bounds
                    .non_expert_bytes
                    .saturating_add(bounds.routed_expert_bytes);
                search_phase1_tiers(
                    phase1_budget,
                    host.supports_tensor_ops,
                    model,
                    full_weights,
                    drafter_weight_bytes,
                    spec_mode,
                    &tiers,
                    &conc_candidates,
                    constraints,
                    effective_lookup_window,
                    max_cap,
                    target_context,
                    constraints.context,
                )
            }
            (Some(bounds), ExpertResidencyPolicy::Auto) => solve_auto_moe_joint(
                bounds,
                host,
                model,
                drafter_weight_bytes,
                spec_mode,
                &tiers,
                &conc_candidates,
                constraints,
                effective_lookup_window,
                phase1_budget,
                safe_budget,
                anon_ceil,
                max_cap,
                target_context,
            ),
            (Some(bounds), ExpertResidencyPolicy::CappedBytes(cap)) => {
                let moe_reserve =
                    (cap as u64).clamp(bounds.moe_min_bytes, bounds.routed_plus_staging_bytes());
                let phase1_weights = bounds.non_expert_bytes.saturating_add(moe_reserve);
                search_phase1_tiers(
                    phase1_budget,
                    host.supports_tensor_ops,
                    model,
                    phase1_weights,
                    drafter_weight_bytes,
                    spec_mode,
                    &tiers,
                    &conc_candidates,
                    constraints,
                    effective_lookup_window,
                    max_cap,
                    target_context,
                    constraints.context,
                )
            }
            (Some(bounds), ExpertResidencyPolicy::ForceResident) => {
                let full_weights = bounds
                    .non_expert_bytes
                    .saturating_add(bounds.routed_expert_bytes);
                search_phase1_tiers(
                    phase1_budget,
                    host.supports_tensor_ops,
                    model,
                    full_weights,
                    drafter_weight_bytes,
                    spec_mode,
                    &tiers,
                    &conc_candidates,
                    constraints,
                    effective_lookup_window,
                    max_cap,
                    target_context,
                    constraints.context,
                )
            }
            (None, _) => search_phase1_tiers(
                phase1_budget,
                host.supports_tensor_ops,
                model,
                model.resident_weight_bytes,
                drafter_weight_bytes,
                spec_mode,
                &tiers,
                &conc_candidates,
                constraints,
                effective_lookup_window,
                max_cap,
                target_context,
                constraints.context,
            ),
        };

    // Re-price local bundled DFlash2 Layer-4 full-attention KV against the solved
    // `context` (matching external `--speculative <dir>` pricing).
    if let Some(ref dir) = bundled_local_drafter_dir {
        drafter_weight_bytes = estimate_local_drafter_bytes(dir, context);
    }

    // Phase 2: Post-Context Elastic Pool Expansion.
    let non_moe_runtime_bytes = if let Some(ref bounds) = moe_bounds {
        estimate_non_moe_runtime_bytes(
            model,
            bounds.non_expert_bytes,
            drafter_weight_bytes,
            kv_format,
            cached_state_format,
            concurrency,
            context,
            constraints.prefix_cache_enabled,
            spec_mode,
            constraints.mode,
            effective_lookup_window,
        )
    } else {
        0
    };

    let (
        effective_weight_bytes,
        expert_streaming_expected,
        expert_pool_budget_bytes,
        auto_expert_pool_cap_bytes,
        expert_identity_full_capacity,
        cap_below_moe_min,
        auto_pool_underflow,
    ) = match (&moe_bounds, constraints.expert_residency) {
        (Some(bounds), ExpertResidencyPolicy::ForceResident) => (
            bounds
                .non_expert_bytes
                .saturating_add(bounds.routed_expert_bytes),
            false,
            None,
            None,
            false,
            false,
            false,
        ),
        (Some(bounds), ExpertResidencyPolicy::CappedBytes(cap)) => {
            let cap_u64 = cap as u64;
            let routed_plus_staging = bounds.routed_plus_staging_bytes();
            let usable_headroom = usable_uma.saturating_sub(non_moe_runtime_bytes);
            let effective_cap = cap_u64.min(routed_plus_staging).min(usable_headroom);
            let below_min = effective_cap < bounds.moe_min_bytes;
            let pool_bytes = if below_min {
                bounds.moe_min_bytes
            } else {
                effective_cap
            };
            (
                bounds.non_expert_bytes.saturating_add(pool_bytes),
                true,
                Some(pool_bytes),
                None,
                false,
                below_min,
                false,
            )
        }
        (Some(bounds), ExpertResidencyPolicy::Auto) if zero_copy_gguf_auto_full_resident => (
            bounds
                .non_expert_bytes
                .saturating_add(bounds.routed_expert_bytes),
            false,
            None,
            None,
            false,
            false,
            false,
        ),
        (Some(bounds), ExpertResidencyPolicy::Auto) => {
            let b_sustain_final =
                bounds.sustain_bytes(model, drafter_weight_bytes, constraints, concurrency);
            let routed_plus_staging = bounds.routed_plus_staging_bytes();
            match blocks::post_context_auto_pool_budget_bytes(
                usize::try_from(safe_budget).unwrap_or(usize::MAX),
                usize::try_from(anon_ceil).unwrap_or(usize::MAX),
                usize::try_from(non_moe_runtime_bytes).unwrap_or(usize::MAX),
                usize::try_from(bounds.moe_min_bytes).unwrap_or(usize::MAX),
                usize::try_from(b_sustain_final).unwrap_or(usize::MAX),
                usize::try_from(routed_plus_staging).unwrap_or(usize::MAX),
                PLANNER_SINGLE_MODEL_CO_RESIDENCY,
            ) {
                Some(target) => {
                    let pool_u64 = target as u64;
                    let is_identity_full = pool_u64 >= routed_plus_staging;
                    (
                        bounds.non_expert_bytes.saturating_add(pool_u64),
                        true,
                        Some(pool_u64),
                        Some(target),
                        is_identity_full,
                        false,
                        false,
                    )
                }
                None => (
                    bounds.non_expert_bytes.saturating_add(bounds.moe_min_bytes),
                    true,
                    Some(bounds.moe_min_bytes),
                    Some(usize::try_from(bounds.moe_min_bytes).unwrap_or(usize::MAX)),
                    false,
                    false,
                    true,
                ),
            }
        }
        (None, _) => (
            model.resident_weight_bytes,
            false,
            None,
            None,
            false,
            false,
            false,
        ),
    };

    let weights_total = effective_weight_bytes.saturating_add(drafter_weight_bytes);
    let kv_bytes_per_token = effective_kv_bytes_per_token(model, kv_format, spec_mode);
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
        spec_mode,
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
        spec_mode,
        constraints.mode,
        effective_lookup_window,
    );
    let effective_peak_budget = base_budget.saturating_add(SCRATCH_RESERVE_BYTES);
    let fits_safe_budget = !explicit_hqk4v3_unsupported
        && !cap_below_moe_min
        && !auto_pool_underflow
        && estimated_peak_uma_bytes <= effective_peak_budget
        && weights_total <= phase1_budget;
    let hits_target_context = context >= target_context && fits_safe_budget;
    let remaining_system_uma_bytes = host
        .total_uma_bytes
        .saturating_sub(estimated_peak_uma_bytes);

    let mut rationale = Vec::new();
    if explicit_hqk4v3_unsupported {
        rationale.push(model.hqk4v3_unsupported_message());
    } else if hits_target_context {
        if kv_format == KvFormat::Bf16 {
            rationale.push(format!(
                "BF16 KV fits target context {} while reserving {} for macOS & other apps",
                format_context_tokens(target_context),
                hub::format_bytes(remaining_system_uma_bytes),
            ));
        } else if kv_format == KvFormat::Fp32 {
            rationale.push(format!(
                "FP32 KV fits target context {} while reserving {} for macOS & other apps",
                format_context_tokens(target_context),
                hub::format_bytes(remaining_system_uma_bytes),
            ));
        } else {
            rationale.push(format!(
                "Stepped down to {} KV to hit target context {} within safe UMA budget ({} reserved for macOS)",
                kv_format.as_str().to_ascii_uppercase(),
                format_context_tokens(target_context),
                hub::format_bytes(host.reserved_for_system_bytes()),
            ));
        }
    } else if weights_total <= phase1_budget && !auto_pool_underflow && !cap_below_moe_min {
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
        if let (Some(pool_bytes), Some(ref bounds)) = (expert_pool_budget_bytes, &moe_bounds) {
            if expert_identity_full_capacity {
                rationale.push(format!(
                    "Default-lazy MoE streaming (Identity-Slot full capacity {}; promotes in-place to FullResident once populated)",
                    hub::format_bytes(pool_bytes),
                ));
            } else {
                rationale.push(format!(
                    "Context-first MoE expert streaming ({} pool / {} routed experts)",
                    hub::format_bytes(pool_bytes),
                    hub::format_bytes(bounds.routed_expert_bytes),
                ));
            }
        } else {
            rationale
                .push("Enabled MoE expert streaming so routed experts stay within UMA".to_string());
        }
    }
    if dual_spec_fell_back_to_mtp {
        rationale.push(format!(
            "Auto-selected built-in {} over bundled {} (streamed MoE under static UMA)",
            active_speculator_label.as_deref().unwrap_or("native mtp"),
            model
                .bundled_speculator_label
                .as_deref()
                .unwrap_or("speculator/"),
        ));
    } else if dual_spec_selected_dflash2 {
        rationale.push(format!(
            "Auto-selected bundled {} over built-in {} (FullResident MoE fits static UMA)",
            active_speculator_label.as_deref().unwrap_or("speculator/"),
            model
                .native_mtp_fallback_label
                .as_deref()
                .unwrap_or("native mtp"),
        ));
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
    if model.architecture == ModelArchitecture::DeepSeekV4Flash {
        let session_bytes = model.session_state_bytes_per_lane(context, kv_format);
        rationale.push(format!(
            "Session state: {}/lane at {} ctx (SWA rings + compressed KV + indexer)",
            hub::format_bytes(session_bytes),
            format_context_tokens(context),
        ));
        if let Some(reason) = dspark_auto_omitted_reason {
            rationale.push(reason);
        }
    }
    if model.architecture == ModelArchitecture::MistralLarge5 {
        let gdp_per_lane =
            (model.gdn_layers as u64).saturating_mul(model.state_bytes_per_layer(kv_format));
        rationale.push(format!(
            "Hybrid state: {} MQA+DSA layers ({:.1} KiB/tok incl. {:.1} KiB/tok DSA) + {} GDP layers ({}/lane)",
            model.full_attention_layers,
            kv_bytes_per_token as f64 / 1024.0,
            model.extra_kv_bytes_per_token as f64 / 1024.0,
            model.gdn_layers,
            hub::format_bytes(gdp_per_lane),
        ));
        if model.lazy_vision_weight_bytes > 0 {
            rationale.push(format!(
                "Lazy Pixtral vision reserve: {} (0 B UMA for text-only serving; loaded on first image request)",
                hub::format_bytes(model.lazy_vision_weight_bytes),
            ));
        }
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

    let warning = if explicit_hqk4v3_unsupported {
        Some(model.hqk4v3_unsupported_message())
    } else if cap_below_moe_min {
        let req = moe_bounds.as_ref().map_or(0, |b| b.moe_min_bytes);
        Some(format!(
            "Expert cache cap cannot fit the single-wave MoE floor ({}); raise GENIE_EXPERT_CACHE_BYTES or lower context/concurrency.",
            hub::format_bytes(req),
        ))
    } else if weights_total > phase1_budget {
        let shortfall = weights_total.saturating_sub(phase1_budget);
        if model.architecture == ModelArchitecture::MuseGlimmer
            && drafter_weight_bytes > 0
            && effective_weight_bytes <= phase1_budget
        {
            Some(format!(
                "Resident weights + drafter ({}) exceed safe UMA budget ({}) by {}; retry with --no-speculative to omit the {} drafter and fit within UMA.",
                hub::format_bytes(weights_total),
                hub::format_bytes(phase1_budget),
                hub::format_bytes(shortfall),
                hub::format_bytes(drafter_weight_bytes),
            ))
        } else {
            Some(format!(
                "Resident weights ({}) exceed safe UMA budget ({}) by {}; running this model will pressure macOS memory.",
                hub::format_bytes(weights_total),
                hub::format_bytes(phase1_budget),
                hub::format_bytes(shortfall),
            ))
        }
    } else if !fits_safe_budget {
        Some(format!(
            "Requested configuration peaks at {}, exceeding safe UMA budget ({}).",
            hub::format_bytes(estimated_peak_uma_bytes),
            hub::format_bytes(effective_peak_budget),
        ))
    } else {
        None
    };

    // Build full achievable context matrix across BF16, INT8, and (when supported) HQK4V3 × c=1,2,4,8.
    let matrix_kv_formats: &[KvFormat] = if model.supports_hqk4v3_kv() {
        &[KvFormat::Bf16, KvFormat::Int8, KvFormat::HqK4V3]
    } else if model.architecture.supports_int8_kv() {
        &[KvFormat::Bf16, KvFormat::Int8]
    } else {
        &[KvFormat::Bf16]
    };
    let matrix_cap = model.max_configurable_context();
    let mut context_matrix = Vec::with_capacity(matrix_kv_formats.len());
    for &m_kv in matrix_kv_formats {
        let m_cached = if m_kv == KvFormat::Int8
            || (m_kv == KvFormat::HqK4V3 && model.architecture.has_gdn_cached_state())
        {
            CachedStateFormat::Int8
        } else {
            CachedStateFormat::Exact
        };
        let mut cells = Vec::with_capacity(MATRIX_CONCURRENCIES.len());
        for &m_conc in MATRIX_CONCURRENCIES {
            let (m_ctx, m_weights) = match (&moe_bounds, constraints.expert_residency) {
                (Some(bounds), ExpertResidencyPolicy::Auto)
                    if !zero_copy_gguf_auto_full_resident =>
                {
                    let b_sustain =
                        bounds.sustain_bytes(model, drafter_weight_bytes, constraints, m_conc);
                    let cell_ctx = max_context_for_budget(
                        phase1_budget,
                        model,
                        bounds.non_expert_bytes.saturating_add(bounds.moe_min_bytes),
                        drafter_weight_bytes,
                        m_kv,
                        m_cached,
                        m_conc,
                        constraints.prefix_cache_enabled,
                        spec_mode,
                        constraints.mode,
                        effective_lookup_window,
                        matrix_cap,
                    );
                    let cell_non_moe = estimate_non_moe_runtime_bytes(
                        model,
                        bounds.non_expert_bytes,
                        drafter_weight_bytes,
                        m_kv,
                        m_cached,
                        m_conc,
                        cell_ctx,
                        constraints.prefix_cache_enabled,
                        spec_mode,
                        constraints.mode,
                        effective_lookup_window,
                    );
                    let cell_pool = blocks::post_context_auto_pool_budget_bytes(
                        usize::try_from(safe_budget).unwrap_or(usize::MAX),
                        usize::try_from(anon_ceil).unwrap_or(usize::MAX),
                        usize::try_from(cell_non_moe).unwrap_or(usize::MAX),
                        usize::try_from(bounds.moe_min_bytes).unwrap_or(usize::MAX),
                        usize::try_from(b_sustain).unwrap_or(usize::MAX),
                        usize::try_from(bounds.routed_plus_staging_bytes()).unwrap_or(usize::MAX),
                        PLANNER_SINGLE_MODEL_CO_RESIDENCY,
                    )
                    .map(|p| p as u64)
                    .unwrap_or(bounds.moe_min_bytes);
                    (cell_ctx, bounds.non_expert_bytes.saturating_add(cell_pool))
                }
                _ => {
                    let cell_ctx = max_context_for_budget(
                        phase1_budget,
                        model,
                        effective_weight_bytes,
                        drafter_weight_bytes,
                        m_kv,
                        m_cached,
                        m_conc,
                        constraints.prefix_cache_enabled,
                        spec_mode,
                        constraints.mode,
                        effective_lookup_window,
                        matrix_cap,
                    );
                    (cell_ctx, effective_weight_bytes)
                }
            };
            let m_peak = estimate_peak_uma_bytes(
                model,
                m_weights,
                drafter_weight_bytes,
                m_kv,
                m_cached,
                m_conc,
                m_ctx,
                constraints.prefix_cache_enabled,
                spec_mode,
                constraints.mode,
                effective_lookup_window,
            );
            cells.push(ContextMatrixCell {
                concurrency: m_conc,
                max_context: m_ctx,
                estimated_peak_uma_bytes: m_peak,
                hits_target: m_ctx >= target_context
                    && m_weights.saturating_add(drafter_weight_bytes) <= phase1_budget,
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
        expert_pool_budget_bytes,
        auto_expert_pool_cap_bytes,
        expert_identity_full_capacity,
        effective_weight_bytes,
        drafter_weight_bytes,
        active_speculator_label,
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

fn fallback_minimal_choice(
    supports_tensor_ops: bool,
    model: &ModelProfile,
    constraints: &PlannerConstraints,
) -> (KvFormat, CachedStateFormat, ActivationFormat, usize, usize) {
    let min_kv = constraints.kv_format.unwrap_or_else(|| {
        if model.supports_hqk4v3_kv() {
            KvFormat::HqK4V3
        } else if model.architecture.supports_int8_kv() {
            KvFormat::Int8
        } else {
            KvFormat::Bf16
        }
    });
    let min_cached = constraints.cached_state_format.unwrap_or_else(|| {
        if model.architecture.has_gdn_cached_state()
            && matches!(min_kv, KvFormat::Int8 | KvFormat::HqK4V3)
        {
            CachedStateFormat::Int8
        } else {
            CachedStateFormat::Exact
        }
    });
    let min_act = constraints.activation_format.unwrap_or_else(|| {
        if supports_tensor_ops && (min_kv == KvFormat::Int8 || model.kind == ModelKind::Decision) {
            ActivationFormat::Auto
        } else {
            ActivationFormat::Bf16
        }
    });
    (
        min_kv,
        min_cached,
        min_act,
        constraints.concurrency.unwrap_or(1).max(1),
        constraints.context.unwrap_or(PLANNER_CONTEXT_ALIGN).max(1),
    )
}

#[allow(clippy::too_many_arguments)]
/// Wave-First Joint UMA solver for `ExpertResidencyPolicy::Auto` sparse MoE models.
///
/// Jointly evaluates `(kv_format, cached_state_format, activation_format, concurrency,
/// context)` against the real Phase-2 expert-pool budget (`post_context_auto_pool_budget_bytes`)
/// and physical prefill wave count (`W_prefill = max_l ceil(E_l / S_l)`), prioritizing:
/// 1. Context viability (exact explicit `--context`, or `>= 32K` viable / `>= 16K` minimal session)
/// 2. Single-wave decode/verify burst sustainability (`pool_bytes >= B_moe_sustain(concurrency)`)
/// 3. Minimum prefill wave count `W_prefill` (`1` = Identity-Slot full residency, trading down
///    `concurrency` / precision when needed to avoid multi-wave compute fragmentation)
/// 4. Maximum context window up to `target_context`
/// 5. Highest KV/state precision (`BF16+Exact` > `BF16+Int8` > `Int8`)
/// 6. Highest `concurrency` (`8 > 4 > 2 > 1`) and largest expert-pool budget.
fn solve_auto_moe_joint(
    bounds: &MoeGeometryBounds,
    host: &HostProfile,
    model: &ModelProfile,
    drafter_weight_bytes: u64,
    spec_mode: SpeculativeBudgetMode,
    tiers: &[(KvFormat, CachedStateFormat, ActivationFormat)],
    conc_candidates: &[usize],
    constraints: &PlannerConstraints,
    effective_lookup_window: usize,
    phase1_budget: u64,
    safe_budget: u64,
    anon_ceil: u64,
    max_cap: usize,
    target_context: usize,
) -> (KvFormat, CachedStateFormat, ActivationFormat, usize, usize) {
    use std::cmp::Reverse;

    const DISCRETE_WAVE_TARGETS: [usize; 4] = [1, 2, 3, 4];

    let routed_plus_staging = bounds.routed_plus_staging_bytes();
    let safe_usize = usize::try_from(safe_budget).unwrap_or(usize::MAX);
    let anon_usize = usize::try_from(anon_ceil).unwrap_or(usize::MAX);
    let moe_min_usize = usize::try_from(bounds.moe_min_bytes).unwrap_or(usize::MAX);
    let routed_usize = usize::try_from(routed_plus_staging).unwrap_or(usize::MAX);
    let minimal_ctx = MINIMAL_SESSION_CONTEXT.min(target_context);
    let viable_ctx = VIABLE_MULTITURN_CONTEXT.min(target_context);

    type RankKey = (
        usize,          // viability bucket (explicit fit, or 2: >=32K, 1: >=16K, 0: >0)
        bool,           // meets_sustain (pool >= B_moe_sustain(conc))
        Reverse<usize>, // fewer prefill waves (1 = Identity-Slot full residency)
        usize,          // effective_ctx (up to target_context)
        Reverse<usize>, // higher precision tier (0 = BF16+Exact best)
        usize,          // higher concurrency (8 > 4 > 2 > 1)
        u64,            // larger expert pool tie-breaker
    );
    type Choice = (KvFormat, CachedStateFormat, ActivationFormat, usize, usize);

    let mut best: Option<(RankKey, Choice)> = None;

    let mut consider = |tier_idx: usize,
                        kv: KvFormat,
                        cached: CachedStateFormat,
                        act: ActivationFormat,
                        conc: usize,
                        ctx: usize,
                        fits_budget_check: bool| {
        if ctx == 0 {
            return;
        }
        let non_moe = estimate_non_moe_runtime_bytes(
            model,
            bounds.non_expert_bytes,
            drafter_weight_bytes,
            kv,
            cached,
            conc,
            ctx,
            constraints.prefix_cache_enabled,
            spec_mode,
            constraints.mode,
            effective_lookup_window,
        );
        let b_sustain = bounds.sustain_bytes(model, drafter_weight_bytes, constraints, conc);
        let pool_opt = blocks::post_context_auto_pool_budget_bytes(
            safe_usize,
            anon_usize,
            usize::try_from(non_moe).unwrap_or(usize::MAX),
            moe_min_usize,
            usize::try_from(b_sustain).unwrap_or(usize::MAX),
            routed_usize,
            PLANNER_SINGLE_MODEL_CO_RESIDENCY,
        );
        let (pool_u64, pool_fits) = match pool_opt {
            Some(p) => (p as u64, true),
            None => (bounds.moe_min_bytes, false),
        };
        let total_fits = fits_budget_check && pool_fits;
        let viability = if let Some(explicit_ctx) = constraints.context {
            usize::from(total_fits && ctx >= explicit_ctx)
        } else if !total_fits {
            0
        } else if ctx >= viable_ctx {
            3
        } else if ctx >= minimal_ctx {
            2
        } else {
            1
        };
        let meets_sustain = total_fits && pool_u64 >= b_sustain;
        let waves = if total_fits {
            bounds.estimate_prefill_waves(pool_u64)
        } else {
            usize::MAX
        };
        let chosen_ctx = constraints.context.unwrap_or(ctx);
        let key: RankKey = (
            viability,
            meets_sustain,
            Reverse(waves),
            ctx,
            Reverse(tier_idx),
            conc,
            pool_u64,
        );
        let replace = match &best {
            None => true,
            Some((prev_key, _)) => key > *prev_key,
        };
        if replace {
            best = Some((key, (kv, cached, act, conc, chosen_ctx)));
        }
    };

    if let Some(explicit_ctx) = constraints.context {
        let min_weights = bounds.non_expert_bytes.saturating_add(bounds.moe_min_bytes);
        let min_weights_total = min_weights.saturating_add(drafter_weight_bytes);
        for (tier_idx, &(kv, cached, act)) in tiers.iter().enumerate() {
            for &conc in conc_candidates {
                let max_ctx = max_context_for_budget(
                    phase1_budget,
                    model,
                    min_weights,
                    drafter_weight_bytes,
                    kv,
                    cached,
                    conc,
                    constraints.prefix_cache_enabled,
                    spec_mode,
                    constraints.mode,
                    effective_lookup_window,
                    max_cap,
                );
                let fits = max_ctx >= explicit_ctx && min_weights_total <= phase1_budget;
                consider(
                    tier_idx,
                    kv,
                    cached,
                    act,
                    conc,
                    if fits { explicit_ctx } else { max_ctx.max(1) },
                    fits,
                );
            }
        }
    } else {
        let wave_reserves: [u64; 4] =
            DISCRETE_WAVE_TARGETS.map(|w| bounds.wave_target_pool_bytes(w));
        for (tier_idx, &(kv, cached, act)) in tiers.iter().enumerate() {
            for &conc in conc_candidates {
                let b_sustain =
                    bounds.sustain_bytes(model, drafter_weight_bytes, constraints, conc);

                // Collect unique physical MoE pool reservations to probe:
                // discrete wave targets W in {1, 2, 3, 4}, B_moe_sustain, and
                // linear step-down points toward B_moe_min for ultra-tight hosts.
                let mut probe_reserves: Vec<u64> = Vec::with_capacity(6 + MOE_STEPDOWN_STEPS);
                for &r in &wave_reserves {
                    probe_reserves.push(r);
                }
                probe_reserves.push(b_sustain);
                probe_reserves.push(bounds.moe_min_bytes);
                let span = b_sustain.saturating_sub(bounds.moe_min_bytes);
                if span > 0 {
                    for step in 1..MOE_STEPDOWN_STEPS {
                        let r = bounds.moe_min_bytes.saturating_add(
                            span.saturating_mul(step as u64) / (MOE_STEPDOWN_STEPS as u64),
                        );
                        probe_reserves.push(r);
                    }
                }
                probe_reserves.sort_unstable();
                probe_reserves.dedup();

                for moe_res in probe_reserves {
                    let w = bounds.non_expert_bytes.saturating_add(moe_res);
                    let w_total = w.saturating_add(drafter_weight_bytes);
                    if w_total > phase1_budget {
                        continue;
                    }
                    let max_ctx = max_context_for_budget(
                        phase1_budget,
                        model,
                        w,
                        drafter_weight_bytes,
                        kv,
                        cached,
                        conc,
                        constraints.prefix_cache_enabled,
                        spec_mode,
                        constraints.mode,
                        effective_lookup_window,
                        max_cap,
                    );
                    let effective_ctx = max_ctx.min(target_context);
                    if effective_ctx > 0 {
                        consider(tier_idx, kv, cached, act, conc, effective_ctx, true);
                    }
                }
            }
        }
    }

    best.map(|(_, choice)| choice)
        .unwrap_or_else(|| fallback_minimal_choice(host.supports_tensor_ops, model, constraints))
}

#[allow(clippy::too_many_arguments)]
fn search_phase1_tiers(
    budget_bytes: u64,
    supports_tensor_ops: bool,
    model: &ModelProfile,
    fixed_weight_bytes: u64,
    drafter_weight_bytes: u64,
    spec_mode: SpeculativeBudgetMode,
    tiers: &[(KvFormat, CachedStateFormat, ActivationFormat)],
    conc_candidates: &[usize],
    constraints: &PlannerConstraints,
    effective_lookup_window: usize,
    max_cap: usize,
    target_context: usize,
    explicit_context: Option<usize>,
) -> (KvFormat, CachedStateFormat, ActivationFormat, usize, usize) {
    let weights_total = fixed_weight_bytes.saturating_add(drafter_weight_bytes);
    let mut chosen: Option<(KvFormat, CachedStateFormat, ActivationFormat, usize, usize)> = None;
    let mut fallback: Option<(KvFormat, CachedStateFormat, ActivationFormat, usize, usize)> = None;

    for &(kv, cached, act) in tiers {
        for &conc in conc_candidates {
            let max_ctx = max_context_for_budget(
                budget_bytes,
                model,
                fixed_weight_bytes,
                drafter_weight_bytes,
                kv,
                cached,
                conc,
                constraints.prefix_cache_enabled,
                spec_mode,
                constraints.mode,
                effective_lookup_window,
                max_cap,
            );
            let effective_ctx = explicit_context.unwrap_or_else(|| max_ctx.min(target_context));
            let fits_target = max_ctx >= target_context && weights_total <= budget_bytes;
            if fits_target && chosen.is_none() {
                chosen = Some((kv, cached, act, conc, effective_ctx));
                break;
            }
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

    chosen
        .or(fallback)
        .unwrap_or_else(|| fallback_minimal_choice(supports_tensor_ops, model, constraints))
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
        expert_pool_budget_bytes: None,
        auto_expert_pool_cap_bytes: None,
        expert_identity_full_capacity: false,
        effective_weight_bytes,
        drafter_weight_bytes: 0,
        active_speculator_label: None,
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
            .active_speculator_label
            .as_deref()
            .or(plan.model.bundled_speculator_label.as_deref())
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
    let lazy_vision_note = if plan.model.lazy_vision_weight_bytes > 0 {
        format!(
            " [+ {} lazy vision]",
            hub::format_bytes(plan.model.lazy_vision_weight_bytes)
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
        "          GPU resident {}{}{}{}{}  •  Target ctx {} (model max {})\n",
        hub::format_bytes(plan.effective_weight_bytes),
        head_note,
        spec_note,
        disk_note,
        lazy_vision_note,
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
    if plan.model.architecture == ModelArchitecture::DeepSeekV4Flash {
        let session_bytes = plan
            .model
            .session_state_bytes_per_lane(plan.context, plan.kv_format);
        out.push_str(&format!(
            "    session-state       : {} / lane (SWA rings + compressed KV + indexer)\n",
            hub::format_bytes(session_bytes),
        ));
        if plan.model.disk_backed_weight_bytes > 0 {
            out.push_str(&format!(
                "    engram (NVMe)       : {} (external IQ4_NL; excluded from GPU UMA)\n",
                hub::format_bytes(plan.model.disk_backed_weight_bytes),
            ));
        } else {
            out.push_str("    engram (NVMe)       : none (no PLE shard discovered)\n");
        }
    }
    if let Some(pool_bytes) = plan.expert_pool_budget_bytes {
        if plan.expert_identity_full_capacity {
            out.push_str(&format!(
                "    expert-pool         : {} (lazy Identity-Slot -> FullResident)\n",
                hub::format_bytes(pool_bytes),
            ));
        } else if let Some(total_routed) = plan.model.routed_expert_weight_bytes {
            out.push_str(&format!(
                "    expert-pool         : {} / {} routed experts (streamed)\n",
                hub::format_bytes(pool_bytes),
                hub::format_bytes(total_routed),
            ));
        } else {
            out.push_str(&format!(
                "    expert-pool         : {} (streamed)\n",
                hub::format_bytes(pool_bytes),
            ));
        }
    }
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
            "anon_vm_ceiling_bytes": plan.host.anon_vm_ceiling_bytes(),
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
            "non_expert_weight_bytes": plan.model.non_expert_weight_bytes,
            "routed_expert_weight_bytes": plan.model.routed_expert_weight_bytes,
            "joint_head_weight_bytes": plan.model.joint_head_weight_bytes,
            "disk_backed_weight_bytes": plan.model.disk_backed_weight_bytes,
            "engram_nvme_bytes": if plan.model.architecture == ModelArchitecture::DeepSeekV4Flash {
                Some(plan.model.disk_backed_weight_bytes)
            } else {
                None
            },
            "lazy_vision_weight_bytes": plan.model.lazy_vision_weight_bytes,
            "drafter_weight_bytes": plan.drafter_weight_bytes,
            "active_speculator": plan.active_speculator_label,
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
            "expert_pool_budget_bytes": plan.expert_pool_budget_bytes,
            "expert_identity_full_capacity": plan.expert_identity_full_capacity,
            "kv_bytes_per_token": plan.kv_bytes_per_token,
            "session_state_bytes": plan
                .model
                .session_state_bytes_per_lane(plan.context, plan.kv_format),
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
    let conv_per_layer = model.gdn_conv_bytes_per_layer;
    let rec_bytes_f32 = model
        .gdn_state_bytes_per_layer_bf16
        .saturating_sub(conv_per_layer);
    let rec_elems = (rec_bytes_f32 / (std::mem::size_of::<f32>() as u64)) as usize;
    let cached_rec_per_layer = match (model.architecture, cached_state_format) {
        // Clover and Qwen4 retain Exact snapshots in raw FP32; Qwen3.5 encodes Exact as BF16.
        (ModelArchitecture::CloverMoe | ModelArchitecture::Qwen4Moe, CachedStateFormat::Exact) => {
            rec_bytes_f32
        }
        (_, CachedStateFormat::Exact) => {
            (rec_elems as u64).saturating_mul(std::mem::size_of::<u16>() as u64)
        }
        (_, CachedStateFormat::Int8) => {
            // Exact block-32 symmetric INT8 codes + BF16 scales matching `StateLayout`.
            metal::nn::state_codec_i8_b32_layer_bytes(rec_elems) as u64
        }
    };
    (model.gdn_layers as u64).saturating_mul(conv_per_layer.saturating_add(cached_rec_per_layer))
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

fn effective_kv_bytes_per_token(
    model: &ModelProfile,
    kv_format: KvFormat,
    spec_mode: SpeculativeBudgetMode,
) -> u64 {
    let base = model.kv_bytes_per_token(kv_format);
    if !spec_mode.disabled
        && spec_mode.native_mtp_active
        && model.architecture == ModelArchitecture::MistralLarge5
    {
        // Account for active native MTP 9th MQA+DSA layer KV pool identically
        // to `MistralLarge5Resident` (`mtp_kv_pool` + `mtp.dsa_k_cache`).
        let mtp_kv = (model.kv_heads as u64)
            .saturating_mul(kv_format.bytes_per_token_per_head(model.head_dim) as u64);
        let mtp_dsa = model
            .extra_kv_bytes_per_token
            .checked_div(model.full_attention_layers.max(1) as u64)
            .unwrap_or(0);
        base.saturating_add(mtp_kv).saturating_add(mtp_dsa)
    } else {
        base
    }
}

#[allow(clippy::too_many_arguments)]
fn max_context_for_budget(
    budget_bytes: u64,
    model: &ModelProfile,
    effective_weight_bytes: u64,
    drafter_weight_bytes: u64,
    kv_format: KvFormat,
    cached_state_format: CachedStateFormat,
    concurrency: usize,
    prefix_cache_enabled: bool,
    spec_mode: SpeculativeBudgetMode,
    mode: PlannerMode,
    lookup_window_tokens: usize,
    cap: usize,
) -> usize {
    let live_state_bytes = live_state_lanes(model.kind, concurrency)
        .saturating_mul(model.gdn_layers as u64)
        .saturating_mul(model.state_bytes_per_layer(kv_format));
    let lane_spec_staging = self_spec_staging_bytes(model, concurrency, spec_mode.disabled);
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
    if fixed_bytes >= budget_bytes {
        return 0;
    }
    let remaining = budget_bytes - fixed_bytes;
    let kv_per_tok = effective_kv_bytes_per_token(model, kv_format, spec_mode);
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
fn estimate_non_moe_runtime_bytes(
    model: &ModelProfile,
    non_expert_weight_bytes: u64,
    drafter_weight_bytes: u64,
    kv_format: KvFormat,
    cached_state_format: CachedStateFormat,
    concurrency: usize,
    context: usize,
    prefix_cache_enabled: bool,
    spec_mode: SpeculativeBudgetMode,
    mode: PlannerMode,
    lookup_window_tokens: usize,
) -> u64 {
    let live_state_bytes = live_state_lanes(model.kind, concurrency)
        .saturating_mul(model.gdn_layers as u64)
        .saturating_mul(model.state_bytes_per_layer(kv_format));
    let lane_spec_staging = self_spec_staging_bytes(model, concurrency, spec_mode.disabled);
    let cached_gdn_bytes = gdn_cache_overhead_bytes(
        model,
        cached_state_format,
        prefix_cache_enabled,
        concurrency,
    );
    let lookup_bytes = lookup_index_bytes(lookup_window_tokens, concurrency, context);
    let kv_pool_bytes = (context as u64)
        .saturating_mul(effective_kv_bytes_per_token(model, kv_format, spec_mode))
        .saturating_mul(pool_factor(model.kind, mode, prefix_cache_enabled));
    non_expert_weight_bytes
        .saturating_add(drafter_weight_bytes)
        .saturating_add(live_state_bytes)
        .saturating_add(lane_spec_staging)
        .saturating_add(cached_gdn_bytes)
        .saturating_add(lookup_bytes)
        .saturating_add(kv_pool_bytes)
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
    spec_mode: SpeculativeBudgetMode,
    mode: PlannerMode,
    lookup_window_tokens: usize,
) -> u64 {
    estimate_non_moe_runtime_bytes(
        model,
        effective_weight_bytes,
        drafter_weight_bytes,
        kv_format,
        cached_state_format,
        concurrency,
        context,
        prefix_cache_enabled,
        spec_mode,
        mode,
        lookup_window_tokens,
    )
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
    spec_mode: SpeculativeBudgetMode,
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
        .saturating_mul(effective_kv_bytes_per_token(model, kv_format, spec_mode));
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

    if top_type == mistral_large5::MODEL_TYPE
        || text_type == mistral_large5::MODEL_TYPE
        || archs.contains(&mistral_large5::ARCHITECTURE)
        || archs.contains(&mistral_large5::TEXT_ONLY_ARCHITECTURE)
    {
        return Ok(ModelArchitecture::MistralLarge5);
    }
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
    if top_type == tinyasr::MODEL_TYPE || archs.contains(&"TinyASRForConditionalGeneration") {
        return Ok(ModelArchitecture::TinyAsr);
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
    disable_vision: bool,
    kind: ModelKind,
    architecture: ModelArchitecture,
    quant_label: String,
    config_json: &str,
    parsed_json: &Value,
    resident_weight_bytes: u64,
    joint_head_weight_bytes: u64,
    disk_backed_weight_bytes: u64,
    disk_backed_label: Option<&'static str>,
    lazy_vision_weight_bytes: u64,
    non_expert_weight_bytes: Option<u64>,
    routed_expert_weight_bytes: Option<u64>,
    moe_layer_specs: Vec<LayerExpertSpec>,
    moe_shared_staging_bytes: u64,
    bundled_speculator_bytes: u64,
    bundled_speculator_label: Option<String>,
    bundled_speculator_is_native_mtp: bool,
    native_mtp_fallback_bytes: u64,
    native_mtp_fallback_label: Option<String>,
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
            let conv_bytes =
                (conv_state_elems as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
            let gdn_state_bytes =
                (conv_state_elems.saturating_add(rec_state_elems) as u64).saturating_mul(4);
            let supports_vision = !disable_vision && cfg.vision.is_some();
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision,
                supports_video: false,
                quant_label,
                max_position_embeddings: cfg.text.max_position_embeddings,
                full_attention_layers: qsa_layers,
                kv_heads: cfg.text.num_key_value_heads,
                head_dim: cfg.text.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers,
                gdn_conv_bytes_per_layer: conv_bytes,
                gdn_state_bytes_per_layer_bf16: gdn_state_bytes,
                gdn_state_bytes_per_layer_int8: gdn_state_bytes,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs,
                moe_shared_staging_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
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
            let supports_vision = !disable_vision && cfg.vision.is_some();
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision,
                supports_video: false,
                quant_label,
                max_position_embeddings: cfg.text.max_position_embeddings,
                full_attention_layers: dsa_layers,
                kv_heads: 1,
                head_dim: (dsa_kv_per_tok as usize)
                    .checked_div(dsa_layers.max(1) * 4)
                    .unwrap_or(0),
                fixed_kv_bytes_per_token: Some(dsa_kv_per_tok),
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers: swa_layers,
                gdn_conv_bytes_per_layer: 0,
                gdn_state_bytes_per_layer_bf16: swa_bytes_per_layer,
                gdn_state_bytes_per_layer_int8: swa_bytes_per_layer,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs,
                moe_shared_staging_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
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
                supports_vision: false,
                supports_video: false,
                quant_label,
                max_position_embeddings: cfg.max_position_embeddings,
                full_attention_layers: cfg.num_hidden_layers,
                kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers: 0,
                gdn_conv_bytes_per_layer: 0,
                gdn_state_bytes_per_layer_bf16: 0,
                gdn_state_bytes_per_layer_int8: 0,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs,
                moe_shared_staging_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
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
            let supports_vision = !disable_vision && cfg.vision.is_some();
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision,
                supports_video: false,
                quant_label,
                max_position_embeddings: cfg.text.model_max_length,
                full_attention_layers: global_visits,
                kv_heads: cfg.text.num_key_value_heads,
                head_dim: cfg.text.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers: local_visits,
                gdn_conv_bytes_per_layer: 0,
                gdn_state_bytes_per_layer_bf16: swa_bf16,
                gdn_state_bytes_per_layer_int8: swa_int8,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs,
                moe_shared_staging_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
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
            let conv_bytes = (conv_elems as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
            let gdn_bytes = (conv_elems.saturating_add(rec_elems) as u64).saturating_mul(4);
            let supports_vision = !disable_vision && cfg.vision.is_some();
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision,
                supports_video: false,
                quant_label,
                max_position_embeddings: cfg.text.max_position_embeddings,
                full_attention_layers,
                kv_heads: cfg.text.num_key_value_heads,
                head_dim: cfg.text.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers,
                gdn_conv_bytes_per_layer: conv_bytes,
                gdn_state_bytes_per_layer_bf16: gdn_bytes,
                gdn_state_bytes_per_layer_int8: gdn_bytes,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs: Vec::new(),
                moe_shared_staging_bytes: 0,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
            })
        }
        ModelArchitecture::CloverMoe => {
            let cfg = clover::CloverMoeConfig::from_json_str(config_json)
                .map_err(|err| format!("cannot parse Clover config: {err}"))?;
            let planning = clover::planning_bytes(&cfg);
            let full_attention_layers = planning.full_attention_layers;
            let gdn_layers = planning.gdn_layers;
            let conv_elems = cfg
                .gdn_conv_dim()
                .saturating_mul(cfg.linear_conv_kernel_dim.saturating_sub(1));
            let conv_bytes = (conv_elems as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
            let gdn_state_bytes = planning.live_gdn_bytes_per_layer;
            let self_spec_staging_bytes_per_lane = planning.self_spec_staging_bytes_per_lane;

            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision: false,
                supports_video: false,
                quant_label,
                max_position_embeddings: cfg.max_position_embeddings,
                full_attention_layers,
                kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers,
                gdn_conv_bytes_per_layer: conv_bytes,
                gdn_state_bytes_per_layer_bf16: gdn_state_bytes,
                gdn_state_bytes_per_layer_int8: gdn_state_bytes,
                self_spec_staging_bytes_per_lane,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs,
                moe_shared_staging_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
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
            let supports_vision = !disable_vision && cfg.vision_config.is_some();
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision,
                supports_video: supports_vision,
                quant_label,
                max_position_embeddings: tc.max_position_embeddings,
                full_attention_layers: global_layers,
                kv_heads: tc.num_key_value_heads,
                head_dim: tc.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers: local_layers,
                gdn_conv_bytes_per_layer: 0,
                gdn_state_bytes_per_layer_bf16: swa_bytes_per_layer,
                gdn_state_bytes_per_layer_int8: swa_bytes_per_layer,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs: Vec::new(),
                moe_shared_staging_bytes: 0,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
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
                supports_vision: false,
                supports_video: false,
                quant_label,
                max_position_embeddings: max_len,
                full_attention_layers: 0,
                kv_heads: cfg.decoder_config.num_key_value_heads,
                head_dim: cfg.decoder_config.head_dim,
                fixed_kv_bytes_per_token: Some(0),
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers: 0,
                gdn_conv_bytes_per_layer: 0,
                gdn_state_bytes_per_layer_bf16: 0,
                gdn_state_bytes_per_layer_int8: 0,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes: 0,
                disk_backed_weight_bytes: 0,
                disk_backed_label: None,
                non_expert_weight_bytes: None,
                routed_expert_weight_bytes: None,
                moe_layer_specs: Vec::new(),
                moe_shared_staging_bytes: 0,
                bundled_speculator_bytes: 0,
                bundled_speculator_label: None,
                bundled_speculator_is_native_mtp: false,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes,
                asr_per_chunk_workspace_bytes,
                asr_per_stream_decoder_bytes,
                is_zero_copy_gguf: false,
            })
        }
        ModelArchitecture::TinyAsr => Ok(ModelProfile {
            source_label,
            is_remote,
            kind,
            architecture,
            supports_vision: false,
            supports_video: false,
            quant_label,
            max_position_embeddings: cohere_asr_v2::DEFAULT_MAX_LENGTH,
            full_attention_layers: 0,
            kv_heads: 0,
            head_dim: 0,
            fixed_kv_bytes_per_token: Some(0),
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 0,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 0,
            gdn_state_bytes_per_layer_int8: 0,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes,
            asr_per_chunk_workspace_bytes,
            asr_per_stream_decoder_bytes,
            is_zero_copy_gguf: false,
        }),
        ModelArchitecture::DeepSeekV4Flash => Err(
            "DeepSeek-V4.1-Flash GGUF checkpoints are inspected directly from GGUF metadata, not config.json"
                .to_string(),
        ),
        ModelArchitecture::MistralLarge5 => {
            let cfg = mistral_large5::MistralLarge5Config::from_json_str(
                config_json,
                Path::new("config.json"),
            )
            .map_err(|err| format!("cannot parse mistral_large5 config: {err}"))?;
            let tc = &cfg.text_config;
            let full_attention_layers = tc.full_attention_layer_count();
            let gdp_layers = tc.linear_layer_count();
            let conv_bytes = (tc.gdp_conv_history_elems_per_layer() as u64)
                .saturating_mul(std::mem::size_of::<f32>() as u64);
            let gdp_per_layer = (tc.total_gdp_state_bytes() as u64)
                .checked_div(gdp_layers.max(1) as u64)
                .unwrap_or(0);
            let dsa_bytes_per_tok = tc.dsa_indexer_bytes_per_token() as u64;
            let supports_vision = !disable_vision && cfg.vision_config.is_some();
            Ok(ModelProfile {
                source_label,
                is_remote,
                kind,
                architecture,
                supports_vision,
                supports_video: false,
                quant_label,
                max_position_embeddings: tc.max_position_embeddings,
                full_attention_layers,
                kv_heads: tc.num_key_value_heads,
                head_dim: tc.head_dim,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: dsa_bytes_per_tok,
                lazy_vision_weight_bytes,
                gdn_layers: gdp_layers,
                gdn_conv_bytes_per_layer: conv_bytes,
                gdn_state_bytes_per_layer_bf16: gdp_per_layer,
                gdn_state_bytes_per_layer_int8: gdp_per_layer,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes,
                joint_head_weight_bytes,
                disk_backed_weight_bytes,
                disk_backed_label,
                non_expert_weight_bytes,
                routed_expert_weight_bytes,
                moe_layer_specs,
                moe_shared_staging_bytes,
                bundled_speculator_bytes,
                bundled_speculator_label,
                bundled_speculator_is_native_mtp,
                native_mtp_fallback_bytes,
                native_mtp_fallback_label,
                total_download_bytes,
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
            })
        }
    }
}

fn is_gguf_file_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn dir_contains_gguf_files(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|entry| is_gguf_file_path(&entry.path()))
}

/// Format a [`blocks::gguf::GgufError`] with actionable candidate instructions
/// when multiple GGUF backbone builds coexist in the same directory.
pub(crate) fn format_gguf_discovery_error(err: &blocks::gguf::GgufError) -> String {
    match err {
        blocks::gguf::GgufError::AmbiguousBackbone { dir, candidates } => {
            let mut msg = format!(
                "multiple GGUF backbone builds found in '{}':\n",
                dir.display()
            );
            for cand in candidates {
                msg.push_str(&format!("  - \"{}\"\n", cand.display()));
            }
            msg.push_str(
                "Pass a specific backbone shard with `--model <path-to-shard-1.gguf>` \
                 (and optionally `--ple <engram.gguf>`).",
            );
            msg
        }
        other => other.to_string(),
    }
}

/// Infer a concise quantization label (e.g. `IQ1_M`, `IQ3_S`, `IQ3_XXS`, `IQ2_XS`,
/// `Q2_0`, `IQ4_NL`, `IQ4_XS`, `Q6_K`, `Q4_K`, `Q8_0`, or `GGUF`) from a loaded
/// GGUF shard set by picking the byte-dominant routed MoE format (or byte-dominant
/// quantized backbone format when no MoE tensors exist), without reading payload bytes.
pub(crate) fn detect_gguf_quant_label(shards: &blocks::gguf::GgufShardSet) -> String {
    let pick_dominant = |bytes_by_type: HashMap<blocks::gguf::GgmlType, u64>| -> Option<String> {
        bytes_by_type
            .into_iter()
            .max_by(|(ty_a, bytes_a), (ty_b, bytes_b)| {
                bytes_a
                    .cmp(bytes_b)
                    .then_with(|| ty_b.name().cmp(ty_a.name()))
            })
            .map(|(ty, _)| ty.name().to_ascii_uppercase())
    };

    let mut moe_bytes: HashMap<blocks::gguf::GgmlType, u64> = HashMap::new();
    for name in shards.tensor_names() {
        if name.contains("ffn_gate_exps")
            || name.contains("ffn_up_exps")
            || name.contains("ffn_gate_up_exps")
            || name.contains("ffn_down_exps")
        {
            if let Some(tensor) = shards.tensor(name) {
                if !tensor.is_auxiliary {
                    let entry = moe_bytes.entry(tensor.info.ggml_type).or_insert(0);
                    *entry = entry.saturating_add(tensor.info.byte_len);
                }
            }
        }
    }
    if let Some(label) = pick_dominant(moe_bytes) {
        return label;
    }

    let mut quant_bytes: HashMap<blocks::gguf::GgmlType, u64> = HashMap::new();
    let mut float_bytes: HashMap<blocks::gguf::GgmlType, u64> = HashMap::new();
    for name in shards.tensor_names() {
        if name == blocks::gguf::PLE_TENSOR_NAME {
            continue;
        }
        if let Some(tensor) = shards.tensor(name) {
            if tensor.is_auxiliary {
                continue;
            }
            if tensor.info.ggml_type.is_quantized() {
                let entry = quant_bytes.entry(tensor.info.ggml_type).or_insert(0);
                *entry = entry.saturating_add(tensor.info.byte_len);
            } else if matches!(
                tensor.info.ggml_type,
                blocks::gguf::GgmlType::Bf16 | blocks::gguf::GgmlType::F16
            ) {
                let entry = float_bytes.entry(tensor.info.ggml_type).or_insert(0);
                *entry = entry.saturating_add(tensor.info.byte_len);
            }
        }
    }
    if let Some(label) = pick_dominant(quant_bytes) {
        return label;
    }
    if let Some(label) = pick_dominant(float_bytes) {
        return label;
    }
    "GGUF".to_string()
}

/// Estimate active-context resident GPU bytes for a local speculative drafter directory.
///
/// For valid DFlash2 drafters (including mixed sliding + full-attention Layer 4),
/// uses [`dflash2::Drafter::planned_resident_bytes_with_max_context`] so Layer 4
/// full-attention KV scales accurately with `max_context`. Falls back to raw
/// `.safetensors` byte sum for non-DFlash2 drafters (e.g. `dfly/`).
pub(crate) fn estimate_local_drafter_bytes(drafter_path: &Path, max_context: usize) -> u64 {
    if is_gguf_file_path(drafter_path) {
        return std::fs::metadata(drafter_path)
            .map(|m| m.len())
            .unwrap_or(0);
    }
    if let Ok(drafter) = dflash2::Drafter::open(drafter_path) {
        if let Ok(bytes) = drafter.planned_resident_bytes_with_max_context(max_context) {
            return bytes as u64;
        }
    }
    local_safetensors_bytes(drafter_path)
}

/// Estimate BF16 Pixtral vision encoder + projector weight bytes from `vision_config`
/// when remote safetensors headers omit vision tensors (`~3.11 GiB` for 30L Pixtral).
fn estimate_pixtral_vision_bf16_bytes(cfg: &mistral_large5::MistralLarge5Config) -> u64 {
    let Some(vc) = &cfg.vision_config else {
        return 0;
    };
    let vh = vc.hidden_size as u64;
    let vi = vc.intermediate_size as u64;
    let th = cfg.text_config.hidden_size as u64;
    let p = vc.patch_size as u64;
    let patch_conv = vh.saturating_mul(3).saturating_mul(p).saturating_mul(p);
    let per_layer = 4u64
        .saturating_mul(vh)
        .saturating_mul(vh)
        .saturating_add(3u64.saturating_mul(vh).saturating_mul(vi))
        .saturating_add(2u64.saturating_mul(vh));
    let merged_in = vc.merged_hidden_size() as u64;
    let projector = vh
        .saturating_mul(merged_in)
        .saturating_add(th.saturating_mul(vh))
        .saturating_add(th.saturating_mul(th))
        .saturating_add(vh);
    let total_params = patch_conv
        .saturating_add(vh)
        .saturating_add((vc.num_hidden_layers as u64).saturating_mul(per_layer))
        .saturating_add(projector);
    total_params.saturating_mul(2)
}

/// Parsed tensor entry extracted from remote safetensors JSON headers.
struct RemoteTensorEntry<'a> {
    dtype: &'a str,
    shape: Vec<usize>,
    byte_len: u64,
}

fn flatten_remote_headers<'a>(
    headers: &'a HashMap<String, Value>,
) -> HashMap<&'a str, RemoteTensorEntry<'a>> {
    let mut out = HashMap::new();
    for header in headers.values() {
        let Some(obj) = header.as_object() else {
            continue;
        };
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let Some(offsets) = meta.get("data_offsets").and_then(Value::as_array) else {
                continue;
            };
            if offsets.len() != 2 {
                continue;
            }
            let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64()) else {
                continue;
            };
            let dtype = meta.get("dtype").and_then(Value::as_str).unwrap_or("");
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                        .collect()
                })
                .unwrap_or_default();
            out.insert(
                name.as_str(),
                RemoteTensorEntry {
                    dtype,
                    shape,
                    byte_len: end.saturating_sub(start),
                },
            );
        }
    }
    out
}

fn infer_affine_bits_from_packed_cols(packed_cols: usize, in_features: usize) -> Option<u32> {
    if in_features == 0 || packed_cols == 0 {
        return None;
    }
    let numerator = packed_cols.checked_mul(32)?;
    if !numerator.is_multiple_of(in_features) {
        return None;
    }
    let bits = u32::try_from(numerator / in_features).ok()?;
    matches!(bits, 4 | 5 | 6 | 8).then_some(bits)
}

fn config_default_quant_bits(parsed_config: &Value) -> Option<u32> {
    let q = parsed_config
        .get("quantization")
        .or_else(|| parsed_config.get("quantization_config"))?;
    let bits = q.get("bits")?.as_u64()?;
    let bits_u32 = u32::try_from(bits).ok()?;
    matches!(bits_u32, 4 | 5 | 6 | 8).then_some(bits_u32)
}

fn slot_precision_from_config(
    parsed_config: &Value,
    hidden_size: usize,
    intermediate_size: usize,
) -> Option<MoeSlotPrecision> {
    match config_default_quant_bits(parsed_config) {
        Some(bits) => {
            MoeSlotPrecision::from_affine_geometry(bits, hidden_size, intermediate_size).ok()
        }
        None => MoeSlotPrecision::from_bf16_geometry(hidden_size, intermediate_size).ok(),
    }
}

struct RemoteMoeInspection {
    resident_weight_bytes: u64,
    disk_backed_weight_bytes: u64,
    non_expert_weight_bytes: Option<u64>,
    routed_expert_weight_bytes: Option<u64>,
    moe_layer_specs: Vec<LayerExpertSpec>,
    moe_shared_staging_bytes: u64,
}

fn infer_remote_proj_precision(
    entry: &RemoteTensorEntry<'_>,
    has_scales: bool,
    in_features: usize,
    hidden_size: usize,
    intermediate_size: usize,
    allow_f16: bool,
    allow_f32: bool,
) -> Option<MoeSlotPrecision> {
    match entry.dtype {
        "U32" if has_scales => entry
            .shape
            .last()
            .copied()
            .and_then(|cols| infer_affine_bits_from_packed_cols(cols, in_features))
            .and_then(|bits| {
                MoeSlotPrecision::from_affine_geometry(bits, hidden_size, intermediate_size).ok()
            }),
        "BF16" => MoeSlotPrecision::from_bf16_geometry(hidden_size, intermediate_size).ok(),
        "F16" if allow_f16 => {
            MoeSlotPrecision::from_bf16_geometry(hidden_size, intermediate_size).ok()
        }
        "F32" if allow_f32 => {
            MoeSlotPrecision::from_f32_geometry(hidden_size, intermediate_size).ok()
        }
        _ => None,
    }
}

fn inspect_remote_qwen4_weights(
    config_json: &str,
    parsed_config: &Value,
    headers: &HashMap<String, Value>,
    top_safetensors: u64,
) -> RemoteMoeInspection {
    let tensors = flatten_remote_headers(headers);
    let mut ple_bytes = 0u64;
    let mut gpu_raw_bytes = 0u64;
    let mut raw_routed_bytes = 0u64;
    for (name, entry) in &tensors {
        if name.starts_with(qwen4::PAD_PREFIX) || name.starts_with("mtp.") {
            continue;
        }
        if name.contains(".ple.ple_embedding.ngram_embedding.") {
            ple_bytes = ple_bytes.saturating_add(entry.byte_len);
        } else {
            gpu_raw_bytes = gpu_raw_bytes.saturating_add(entry.byte_len);
            if name.contains(".mlp.switch_mlp.") || name.contains(".mlp.experts.") {
                raw_routed_bytes = raw_routed_bytes.saturating_add(entry.byte_len);
            }
        }
    }

    if let Ok(cfg) = qwen4::Qwen4Config::from_json_str(config_json) {
        let num_layers = cfg.text.num_hidden_layers;
        let num_experts = cfg.text.num_experts;
        let top_k = cfg.text.num_experts_per_tok;
        let h = cfg.text.hidden_size;
        let inter = cfg.text.moe_intermediate_size;
        let prefixes = [
            "model.language_model.",
            "language_model.model.",
            "model.",
            "language_model.",
            "",
        ];

        let mut header_specs = Vec::with_capacity(num_layers);
        let mut all_layers_found = num_layers > 0 && raw_routed_bytes > 0;
        let mut mixed_intra_layer_quant = false;
        if all_layers_found {
            for layer_idx in 0..num_layers {
                let mut layer_precision: Option<MoeSlotPrecision> = None;
                let mut layout_matched = false;
                for p in prefixes {
                    let switch_gate =
                        format!("{p}layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight");
                    let fused_gate_up_w =
                        format!("{p}layers.{layer_idx}.mlp.experts.gate_up_proj.weight");
                    let fused_gate_up = format!("{p}layers.{layer_idx}.mlp.experts.gate_up_proj");
                    let per_exp_gate =
                        format!("{p}layers.{layer_idx}.mlp.experts.0.gate_proj.weight");

                    if let Some(gate) = tensors.get(switch_gate.as_str()) {
                        layout_matched = true;
                        let up_key = format!("{p}layers.{layer_idx}.mlp.switch_mlp.up_proj.weight");
                        let down_key =
                            format!("{p}layers.{layer_idx}.mlp.switch_mlp.down_proj.weight");
                        let p_gate =
                            infer_remote_proj_precision(gate, true, h, h, inter, true, false);
                        match (tensors.get(up_key.as_str()), tensors.get(down_key.as_str())) {
                            (Some(up), Some(down)) => {
                                let p_up =
                                    infer_remote_proj_precision(up, true, h, h, inter, true, false);
                                let p_down = infer_remote_proj_precision(
                                    down, true, inter, h, inter, true, false,
                                );
                                if let (Some(pg), Some(pu), Some(pd)) = (p_gate, p_up, p_down) {
                                    if pg == pu && pg == pd {
                                        layer_precision = Some(pg);
                                    } else {
                                        mixed_intra_layer_quant = true;
                                    }
                                } else {
                                    mixed_intra_layer_quant = true;
                                }
                            }
                            _ => {
                                all_layers_found = false;
                            }
                        }
                        break;
                    } else if let Some(gate_up) = tensors
                        .get(fused_gate_up_w.as_str())
                        .or_else(|| tensors.get(fused_gate_up.as_str()))
                    {
                        layout_matched = true;
                        let down_w_key =
                            format!("{p}layers.{layer_idx}.mlp.experts.down_proj.weight");
                        let down_key = format!("{p}layers.{layer_idx}.mlp.experts.down_proj");
                        let p_gate_up =
                            infer_remote_proj_precision(gate_up, true, h, h, inter, true, false);
                        if let Some(down) = tensors
                            .get(down_w_key.as_str())
                            .or_else(|| tensors.get(down_key.as_str()))
                        {
                            let p_down = infer_remote_proj_precision(
                                down, true, inter, h, inter, true, false,
                            );
                            if let (Some(pg), Some(pd)) = (p_gate_up, p_down) {
                                if pg == pd {
                                    layer_precision = Some(pg);
                                } else {
                                    mixed_intra_layer_quant = true;
                                }
                            } else {
                                mixed_intra_layer_quant = true;
                            }
                        } else {
                            all_layers_found = false;
                        }
                        break;
                    } else if let Some(gate) = tensors.get(per_exp_gate.as_str()) {
                        layout_matched = true;
                        let up_key = format!("{p}layers.{layer_idx}.mlp.experts.0.up_proj.weight");
                        let down_key =
                            format!("{p}layers.{layer_idx}.mlp.experts.0.down_proj.weight");
                        let p_gate =
                            infer_remote_proj_precision(gate, true, h, h, inter, true, false);
                        match (tensors.get(up_key.as_str()), tensors.get(down_key.as_str())) {
                            (Some(up), Some(down)) => {
                                let p_up =
                                    infer_remote_proj_precision(up, true, h, h, inter, true, false);
                                let p_down = infer_remote_proj_precision(
                                    down, true, inter, h, inter, true, false,
                                );
                                if let (Some(pg), Some(pu), Some(pd)) = (p_gate, p_up, p_down) {
                                    if pg == pu && pg == pd {
                                        layer_precision = Some(pg);
                                    } else {
                                        mixed_intra_layer_quant = true;
                                    }
                                } else {
                                    mixed_intra_layer_quant = true;
                                }
                            }
                            _ => {
                                all_layers_found = false;
                            }
                        }
                        break;
                    }
                }
                if mixed_intra_layer_quant || !layout_matched || !all_layers_found {
                    all_layers_found = false;
                    break;
                }
                let Some(bytes_per_expert) =
                    layer_precision.and_then(|p| p.bytes_per_expert().ok())
                else {
                    all_layers_found = false;
                    break;
                };
                header_specs.push(LayerExpertSpec {
                    num_experts,
                    top_k,
                    bytes_per_expert,
                    visit_weight: 1,
                });
            }
        }

        if mixed_intra_layer_quant {
            let disk_backed = if ple_bytes > 0 && ple_bytes < top_safetensors {
                ple_bytes
            } else {
                0
            };
            let resident = if gpu_raw_bytes > 0 {
                gpu_raw_bytes
            } else {
                top_safetensors.saturating_sub(disk_backed)
            };
            return RemoteMoeInspection {
                resident_weight_bytes: resident,
                disk_backed_weight_bytes: disk_backed,
                non_expert_weight_bytes: None,
                routed_expert_weight_bytes: None,
                moe_layer_specs: Vec::new(),
                moe_shared_staging_bytes: 0,
            };
        }

        if all_layers_found && header_specs.len() == num_layers {
            let routed_gpu: u64 = header_specs
                .iter()
                .map(|s| (s.num_experts as u64).saturating_mul(s.bytes_per_expert as u64))
                .fold(0u64, u64::saturating_add);
            let non_expert = gpu_raw_bytes.saturating_sub(raw_routed_bytes);
            return RemoteMoeInspection {
                resident_weight_bytes: non_expert.saturating_add(routed_gpu),
                disk_backed_weight_bytes: ple_bytes,
                non_expert_weight_bytes: Some(non_expert),
                routed_expert_weight_bytes: Some(routed_gpu),
                moe_layer_specs: header_specs,
                moe_shared_staging_bytes: 0,
            };
        }

        // Partial or absent safetensors headers: keep top_safetensors - ple_bytes
        // and analytically derive layer geometry when it fits within resident bytes.
        let disk_backed = if ple_bytes > 0 && ple_bytes < top_safetensors {
            ple_bytes
        } else {
            0
        };
        let resident = top_safetensors.saturating_sub(disk_backed);
        if let Some(bytes_per_expert) = slot_precision_from_config(parsed_config, h, inter)
            .and_then(|p| p.bytes_per_expert().ok())
        {
            let specs: Vec<LayerExpertSpec> = (0..num_layers)
                .map(|_| LayerExpertSpec {
                    num_experts,
                    top_k,
                    bytes_per_expert,
                    visit_weight: 1,
                })
                .collect();
            let routed_gpu: u64 = specs
                .iter()
                .map(|s| (s.num_experts as u64).saturating_mul(s.bytes_per_expert as u64))
                .fold(0u64, u64::saturating_add);
            if routed_gpu > 0 && routed_gpu < resident {
                return RemoteMoeInspection {
                    resident_weight_bytes: resident,
                    disk_backed_weight_bytes: disk_backed,
                    non_expert_weight_bytes: Some(resident.saturating_sub(routed_gpu)),
                    routed_expert_weight_bytes: Some(routed_gpu),
                    moe_layer_specs: specs,
                    moe_shared_staging_bytes: 0,
                };
            }
        }
        return RemoteMoeInspection {
            resident_weight_bytes: resident,
            disk_backed_weight_bytes: disk_backed,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
        };
    }

    let disk_backed = if ple_bytes > 0 && ple_bytes < top_safetensors {
        ple_bytes
    } else {
        0
    };
    RemoteMoeInspection {
        resident_weight_bytes: top_safetensors.saturating_sub(disk_backed),
        disk_backed_weight_bytes: disk_backed,
        non_expert_weight_bytes: None,
        routed_expert_weight_bytes: None,
        moe_layer_specs: Vec::new(),
        moe_shared_staging_bytes: 0,
    }
}

fn remote_minicpm5_linear2d_gpu_bytes(
    tensors: &HashMap<&str, RemoteTensorEntry<'_>>,
    base: &str,
    out_features: usize,
    in_features: usize,
) -> Option<u64> {
    let w = tensors.get(format!("{base}.weight").as_str())?;
    let has_scales = tensors.contains_key(format!("{base}.scales").as_str());
    let has_biases = tensors.contains_key(format!("{base}.biases").as_str());
    if has_scales && has_biases {
        // Post-normalization G64 BF16 scales + biases, mirroring `MiniCpm5 Linear2d::gpu_bytes()`.
        let g64_sb = (out_features as u64)
            .saturating_mul((in_features / 64) as u64)
            .saturating_mul(2);
        Some(w.byte_len.saturating_add(g64_sb.saturating_mul(2)))
    } else {
        Some(w.byte_len)
    }
}

fn inspect_remote_minicpm5_weights(
    parsed_config: &Value,
    headers: &HashMap<String, Value>,
    top_safetensors: u64,
) -> RemoteMoeInspection {
    let Ok(cfg) = minicpm5::MiniCpm5Config::from_json(parsed_config) else {
        return RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
        };
    };

    let tensors = flatten_remote_headers(headers);
    let prefix_opt = if tensors.contains_key("model.embed_tokens.weight") {
        Some(("model.", ""))
    } else if tensors.contains_key("language_model.model.embed_tokens.weight") {
        Some(("language_model.model.", "language_model."))
    } else {
        None
    };

    if let Some((prefix, lm_head_prefix)) = prefix_opt {
        let mut exact_ok = true;
        let mut mixed_intra_layer_quant = false;
        let mut non_expert_bytes = 0u64;
        let mut routed_bytes = 0u64;
        let mut layer_specs = Vec::new();

        let embed = remote_minicpm5_linear2d_gpu_bytes(
            &tensors,
            &format!("{prefix}embed_tokens"),
            cfg.vocab_size,
            cfg.hidden_size,
        );
        let final_norm = tensors
            .get(format!("{prefix}norm.weight").as_str())
            .map(|t| t.byte_len);
        let lm_head_base = format!("{lm_head_prefix}lm_head");
        let explicit_lm_head = tensors.contains_key(format!("{lm_head_base}.weight").as_str());
        let lm_head_bytes = if explicit_lm_head {
            remote_minicpm5_linear2d_gpu_bytes(
                &tensors,
                &lm_head_base,
                cfg.vocab_size,
                cfg.hidden_size,
            )
        } else if cfg.tie_word_embeddings {
            Some(0)
        } else {
            None
        };

        if let (Some(e), Some(n), Some(lm)) = (embed, final_norm, lm_head_bytes) {
            non_expert_bytes = non_expert_bytes
                .saturating_add(e)
                .saturating_add(n)
                .saturating_add(lm);
        } else {
            exact_ok = false;
        }

        let q_out = cfg.q_proj_out_features();
        let kv_out = cfg.kv_proj_out_features();
        let attn_in = cfg.num_attention_heads * cfg.head_dim;

        if exact_ok {
            for layer_idx in 0..cfg.num_hidden_layers {
                let lp = format!("{prefix}layers.{layer_idx}");
                let norm_in = tensors.get(format!("{lp}.input_layernorm.weight").as_str());
                let norm_post =
                    tensors.get(format!("{lp}.post_attention_layernorm.weight").as_str());
                let q = remote_minicpm5_linear2d_gpu_bytes(
                    &tensors,
                    &format!("{lp}.self_attn.q_proj"),
                    q_out,
                    cfg.hidden_size,
                );
                let k = remote_minicpm5_linear2d_gpu_bytes(
                    &tensors,
                    &format!("{lp}.self_attn.k_proj"),
                    kv_out,
                    cfg.hidden_size,
                );
                let v = remote_minicpm5_linear2d_gpu_bytes(
                    &tensors,
                    &format!("{lp}.self_attn.v_proj"),
                    kv_out,
                    cfg.hidden_size,
                );
                let o = remote_minicpm5_linear2d_gpu_bytes(
                    &tensors,
                    &format!("{lp}.self_attn.o_proj"),
                    cfg.hidden_size,
                    attn_in,
                );
                let (Some(ni), Some(np), Some(qb), Some(kb), Some(vb), Some(ob)) =
                    (norm_in, norm_post, q, k, v, o)
                else {
                    exact_ok = false;
                    break;
                };
                non_expert_bytes = non_expert_bytes
                    .saturating_add(ni.byte_len)
                    .saturating_add(np.byte_len)
                    .saturating_add(qb)
                    .saturating_add(kb)
                    .saturating_add(vb)
                    .saturating_add(ob);

                match cfg.layer_mlp_kind(layer_idx) {
                    minicpm5::MiniCpm5MlpKind::Dense => {
                        let g = remote_minicpm5_linear2d_gpu_bytes(
                            &tensors,
                            &format!("{lp}.mlp.gate_proj"),
                            cfg.intermediate_size,
                            cfg.hidden_size,
                        );
                        let u = remote_minicpm5_linear2d_gpu_bytes(
                            &tensors,
                            &format!("{lp}.mlp.up_proj"),
                            cfg.intermediate_size,
                            cfg.hidden_size,
                        );
                        let d = remote_minicpm5_linear2d_gpu_bytes(
                            &tensors,
                            &format!("{lp}.mlp.down_proj"),
                            cfg.hidden_size,
                            cfg.intermediate_size,
                        );
                        if let (Some(gb), Some(ub), Some(db)) = (g, u, d) {
                            non_expert_bytes = non_expert_bytes
                                .saturating_add(gb)
                                .saturating_add(ub)
                                .saturating_add(db);
                        } else {
                            exact_ok = false;
                            break;
                        }
                    }
                    minicpm5::MiniCpm5MlpKind::Moe => {
                        let router = remote_minicpm5_linear2d_gpu_bytes(
                            &tensors,
                            &format!("{lp}.mlp.gate"),
                            cfg.n_routed_experts,
                            cfg.hidden_size,
                        );
                        let bias = tensors
                            .get(format!("{lp}.mlp.gate.e_score_correction_bias").as_str())
                            .map(|t| t.byte_len);
                        if let (Some(rb), Some(bb)) = (router, bias) {
                            non_expert_bytes =
                                non_expert_bytes.saturating_add(rb).saturating_add(bb);
                        } else {
                            exact_ok = false;
                            break;
                        }

                        if cfg.n_shared_experts > 0 {
                            let si = cfg.shared_intermediate_size();
                            let sg = remote_minicpm5_linear2d_gpu_bytes(
                                &tensors,
                                &format!("{lp}.mlp.shared_experts.gate_proj"),
                                si,
                                cfg.hidden_size,
                            );
                            let su = remote_minicpm5_linear2d_gpu_bytes(
                                &tensors,
                                &format!("{lp}.mlp.shared_experts.up_proj"),
                                si,
                                cfg.hidden_size,
                            );
                            let sd = remote_minicpm5_linear2d_gpu_bytes(
                                &tensors,
                                &format!("{lp}.mlp.shared_experts.down_proj"),
                                cfg.hidden_size,
                                si,
                            );
                            if let (Some(gb), Some(ub), Some(db)) = (sg, su, sd) {
                                non_expert_bytes = non_expert_bytes
                                    .saturating_add(gb)
                                    .saturating_add(ub)
                                    .saturating_add(db);
                            } else {
                                exact_ok = false;
                                break;
                            }
                        }

                        let stacked_gate_w = format!("{lp}.mlp.switch_mlp.gate_proj.weight");
                        let stacked_gate_s = format!("{lp}.mlp.switch_mlp.gate_proj.scales");
                        let stacked_up_w = format!("{lp}.mlp.switch_mlp.up_proj.weight");
                        let stacked_up_s = format!("{lp}.mlp.switch_mlp.up_proj.scales");
                        let stacked_down_w = format!("{lp}.mlp.switch_mlp.down_proj.weight");
                        let stacked_down_s = format!("{lp}.mlp.switch_mlp.down_proj.scales");
                        let unstacked_gate_w = format!("{lp}.mlp.experts.0.gate_proj.weight");
                        let unstacked_up_w = format!("{lp}.mlp.experts.0.up_proj.weight");
                        let unstacked_down_w = format!("{lp}.mlp.experts.0.down_proj.weight");
                        let precision = if let Some(gw) = tensors.get(stacked_gate_w.as_str()) {
                            let p_gate = infer_remote_proj_precision(
                                gw,
                                tensors.contains_key(stacked_gate_s.as_str()),
                                cfg.hidden_size,
                                cfg.hidden_size,
                                cfg.moe_intermediate_size,
                                false,
                                true,
                            );
                            match (
                                tensors.get(stacked_up_w.as_str()),
                                tensors.get(stacked_down_w.as_str()),
                            ) {
                                (Some(uw), Some(dw)) => {
                                    let p_up = infer_remote_proj_precision(
                                        uw,
                                        tensors.contains_key(stacked_up_s.as_str()),
                                        cfg.hidden_size,
                                        cfg.hidden_size,
                                        cfg.moe_intermediate_size,
                                        false,
                                        true,
                                    );
                                    let p_down = infer_remote_proj_precision(
                                        dw,
                                        tensors.contains_key(stacked_down_s.as_str()),
                                        cfg.moe_intermediate_size,
                                        cfg.hidden_size,
                                        cfg.moe_intermediate_size,
                                        false,
                                        true,
                                    );
                                    if let (Some(pg), Some(pu), Some(pd)) = (p_gate, p_up, p_down) {
                                        if pg == pu && pg == pd {
                                            Some(pg)
                                        } else {
                                            mixed_intra_layer_quant = true;
                                            None
                                        }
                                    } else {
                                        mixed_intra_layer_quant = true;
                                        None
                                    }
                                }
                                _ => None,
                            }
                        } else if let Some(gw) = tensors.get(unstacked_gate_w.as_str()) {
                            let p_gate = infer_remote_proj_precision(
                                gw,
                                false,
                                cfg.hidden_size,
                                cfg.hidden_size,
                                cfg.moe_intermediate_size,
                                false,
                                true,
                            );
                            match (
                                tensors.get(unstacked_up_w.as_str()),
                                tensors.get(unstacked_down_w.as_str()),
                            ) {
                                (Some(uw), Some(dw)) => {
                                    let p_up = infer_remote_proj_precision(
                                        uw,
                                        false,
                                        cfg.hidden_size,
                                        cfg.hidden_size,
                                        cfg.moe_intermediate_size,
                                        false,
                                        true,
                                    );
                                    let p_down = infer_remote_proj_precision(
                                        dw,
                                        false,
                                        cfg.moe_intermediate_size,
                                        cfg.hidden_size,
                                        cfg.moe_intermediate_size,
                                        false,
                                        true,
                                    );
                                    if let (Some(pg), Some(pu), Some(pd)) = (p_gate, p_up, p_down) {
                                        if pg == pu && pg == pd {
                                            Some(pg)
                                        } else {
                                            mixed_intra_layer_quant = true;
                                            None
                                        }
                                    } else {
                                        mixed_intra_layer_quant = true;
                                        None
                                    }
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };

                        let Some(bytes_per_expert) =
                            precision.and_then(|p| p.bytes_per_expert().ok())
                        else {
                            exact_ok = false;
                            break;
                        };
                        routed_bytes = routed_bytes.saturating_add(
                            (cfg.n_routed_experts as u64).saturating_mul(bytes_per_expert as u64),
                        );
                        layer_specs.push(LayerExpertSpec {
                            num_experts: cfg.n_routed_experts,
                            top_k: cfg.num_experts_per_tok,
                            bytes_per_expert,
                            visit_weight: 1,
                        });
                    }
                }
            }
        }

        if mixed_intra_layer_quant {
            return RemoteMoeInspection {
                resident_weight_bytes: top_safetensors,
                disk_backed_weight_bytes: 0,
                non_expert_weight_bytes: None,
                routed_expert_weight_bytes: None,
                moe_layer_specs: Vec::new(),
                moe_shared_staging_bytes: 0,
            };
        }

        if exact_ok && !layer_specs.is_empty() {
            return RemoteMoeInspection {
                resident_weight_bytes: non_expert_bytes.saturating_add(routed_bytes),
                disk_backed_weight_bytes: 0,
                non_expert_weight_bytes: Some(non_expert_bytes),
                routed_expert_weight_bytes: Some(routed_bytes),
                moe_layer_specs: layer_specs,
                moe_shared_staging_bytes: 0,
            };
        }
    }

    // Analytical fallback when safetensors headers are absent or partial.
    let moe_layer_count = (0..cfg.num_hidden_layers)
        .filter(|&l| cfg.layer_mlp_kind(l) == minicpm5::MiniCpm5MlpKind::Moe)
        .count();
    if moe_layer_count > 0 {
        if let Some(bytes_per_expert) =
            slot_precision_from_config(parsed_config, cfg.hidden_size, cfg.moe_intermediate_size)
                .and_then(|p| p.bytes_per_expert().ok())
        {
            let specs: Vec<LayerExpertSpec> = (0..moe_layer_count)
                .map(|_| LayerExpertSpec {
                    num_experts: cfg.n_routed_experts,
                    top_k: cfg.num_experts_per_tok,
                    bytes_per_expert,
                    visit_weight: 1,
                })
                .collect();
            let routed: u64 = specs
                .iter()
                .map(|s| (s.num_experts as u64).saturating_mul(s.bytes_per_expert as u64))
                .fold(0u64, u64::saturating_add);
            if routed > 0 && routed < top_safetensors {
                return RemoteMoeInspection {
                    resident_weight_bytes: top_safetensors,
                    disk_backed_weight_bytes: 0,
                    non_expert_weight_bytes: Some(top_safetensors.saturating_sub(routed)),
                    routed_expert_weight_bytes: Some(routed),
                    moe_layer_specs: specs,
                    moe_shared_staging_bytes: 0,
                };
            }
        }
    }

    RemoteMoeInspection {
        resident_weight_bytes: top_safetensors,
        disk_backed_weight_bytes: 0,
        non_expert_weight_bytes: None,
        routed_expert_weight_bytes: None,
        moe_layer_specs: Vec::new(),
        moe_shared_staging_bytes: 0,
    }
}

fn inspect_remote_inkling2_weights(
    config_json: &str,
    parsed_config: &Value,
    headers: &HashMap<String, Value>,
    top_safetensors: u64,
) -> RemoteMoeInspection {
    let header_expert_bytes = sum_matching_tensor_bytes(headers, |name| {
        name.contains(".experts.") || name.contains("switch_mlp")
    });
    let Ok(cfg) = inkling2::Inkling2Config::from_json(config_json) else {
        if header_expert_bytes > 0 && header_expert_bytes < top_safetensors {
            return RemoteMoeInspection {
                resident_weight_bytes: top_safetensors,
                disk_backed_weight_bytes: 0,
                non_expert_weight_bytes: Some(top_safetensors.saturating_sub(header_expert_bytes)),
                routed_expert_weight_bytes: Some(header_expert_bytes),
                moe_layer_specs: Vec::new(),
                moe_shared_staging_bytes: 0,
            };
        }
        return RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
        };
    };

    let num_layers = cfg.text.num_hidden_layers;
    let num_experts = cfg.text.n_routed_experts;
    let top_k = cfg.text.num_experts_per_tok;
    let visit_weights = cfg
        .loop_schedule()
        .map(|s| blocks::visit_weights_from_schedule(&s))
        .unwrap_or_else(|_| vec![1; num_layers]);

    let (routed_bytes, bytes_per_expert) = if header_expert_bytes > 0
        && header_expert_bytes < top_safetensors
        && num_layers > 0
        && num_experts > 0
    {
        let bpe = (header_expert_bytes as usize)
            .checked_div(num_layers.saturating_mul(num_experts))
            .unwrap_or(0);
        (header_expert_bytes, bpe)
    } else if let Some(bpe) = slot_precision_from_config(
        parsed_config,
        cfg.text.hidden_size,
        cfg.text.intermediate_size,
    )
    .and_then(|p| p.bytes_per_expert().ok())
    {
        let est = (num_layers as u64)
            .saturating_mul(num_experts as u64)
            .saturating_mul(bpe as u64);
        if est > 0 && est < top_safetensors {
            (est, bpe)
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };

    if routed_bytes > 0 && bytes_per_expert > 0 {
        let specs = (0..num_layers)
            .map(|l| LayerExpertSpec {
                num_experts,
                top_k,
                bytes_per_expert,
                visit_weight: visit_weights.get(l).copied().unwrap_or(1).max(1),
            })
            .collect();
        RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: Some(top_safetensors.saturating_sub(routed_bytes)),
            routed_expert_weight_bytes: Some(routed_bytes),
            moe_layer_specs: specs,
            moe_shared_staging_bytes: 0,
        }
    } else {
        RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
        }
    }
}

fn inspect_remote_hy4_weights(
    config_json: &str,
    parsed_config: &Value,
    headers: &HashMap<String, Value>,
    top_safetensors: u64,
) -> RemoteMoeInspection {
    let Ok(cfg) = hy4_flash::Hy4Config::from_json(config_json) else {
        return RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
        };
    };
    let sparse_layers = (0..cfg.text.num_hidden_layers)
        .filter(|&l| cfg.text.layer_mlp_kind(l) == Some(hy4_flash::Hy4MlpKind::Sparse))
        .count();
    let num_experts = cfg.text.n_routed_experts;
    let top_k = cfg.text.num_experts_per_tok;
    let header_expert_bytes = sum_matching_tensor_bytes(headers, |name| {
        name.contains(".switch_mlp.") || name.contains(".mlp.experts.")
    });

    let (routed_bytes, bytes_per_expert) = if header_expert_bytes > 0
        && header_expert_bytes < top_safetensors
        && sparse_layers > 0
        && num_experts > 0
    {
        let bpe = (header_expert_bytes as usize)
            .checked_div(sparse_layers.saturating_mul(num_experts))
            .unwrap_or(0);
        (header_expert_bytes, bpe)
    } else if sparse_layers > 0 {
        let latent_dim = cfg.text.latent_expert_dim();
        if let Some(bpe) =
            slot_precision_from_config(parsed_config, latent_dim, cfg.text.moe_intermediate_size)
                .and_then(|p| p.bytes_per_expert().ok())
        {
            let est = (sparse_layers as u64)
                .saturating_mul(num_experts as u64)
                .saturating_mul(bpe as u64);
            if est > 0 && est < top_safetensors {
                (est, bpe)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };

    if routed_bytes > 0 && bytes_per_expert > 0 {
        let specs = (0..sparse_layers)
            .map(|_| LayerExpertSpec {
                num_experts,
                top_k,
                bytes_per_expert,
                visit_weight: 1,
            })
            .collect();
        RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: Some(top_safetensors.saturating_sub(routed_bytes)),
            routed_expert_weight_bytes: Some(routed_bytes),
            moe_layer_specs: specs,
            moe_shared_staging_bytes: 0,
        }
    } else {
        RemoteMoeInspection {
            resident_weight_bytes: top_safetensors,
            disk_backed_weight_bytes: 0,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
        }
    }
}

fn build_remote_clover_layer_specs(config_json: &str, expert_bytes: u64) -> Vec<LayerExpertSpec> {
    let Ok(cfg) = clover::CloverMoeConfig::from_json_str(config_json) else {
        return Vec::new();
    };
    let num_layers = cfg.num_hidden_layers;
    let num_experts = cfg.num_experts;
    let top_k = cfg.num_experts_per_tok;
    let total_slots = num_layers.saturating_mul(num_experts);
    let bpe = (expert_bytes as usize)
        .checked_div(total_slots)
        .unwrap_or(0);
    if bpe == 0 {
        return Vec::new();
    }
    (0..num_layers)
        .map(|_| LayerExpertSpec {
            num_experts,
            top_k,
            bytes_per_expert: bpe,
            visit_weight: 1,
        })
        .collect()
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
pub(crate) mod tests {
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
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64-dynamic".to_string(),
            max_position_embeddings: 1_048_576,
            full_attention_layers: 10,
            kv_heads: 2,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 30,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 13 * MIB,
            gdn_state_bytes_per_layer_int8: 13 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: resident_gib * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 11 * GIB,
            disk_backed_label: Some("PLE (mmap)"),
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 750 * MIB,
            bundled_speculator_label: Some("speculator/".to_string()),
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: (resident_gib + 11) * GIB + 750 * MIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        }
    }

    fn mock_qwen35_27b_profile() -> ModelProfile {
        ModelProfile {
            source_label: "hf:mlx-community/Qwen3.8-27B-4bit".to_string(),
            is_remote: true,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::Qwen35,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 48,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 16 * MIB,
            gdn_state_bytes_per_layer_int8: 16 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: 15 * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: 15 * GIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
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
    fn tight_32g_mac_maximizes_context_at_hqk4v3_c1_and_never_exceeds_safe_budget() {
        let host = mock_host(32, true);
        let model = mock_qwen35_27b_profile();
        let plan = plan_runtime(&host, &model, &PlannerConstraints::default());

        assert!(plan.fits_safe_budget);
        assert_eq!(plan.kv_format, KvFormat::HqK4V3);
        assert_eq!(plan.concurrency, 1);
        assert!(plan.context >= 65_536);
        assert!(
            plan.remaining_system_uma_bytes >= 11 * GIB,
            "32 GiB host must reserve >= 11 GiB for macOS/apps"
        );

        let plan_int8 = plan_runtime(
            &host,
            &model,
            &PlannerConstraints {
                kv_format: Some(KvFormat::Int8),
                ..Default::default()
            },
        );
        assert!(plan_int8.fits_safe_budget);
        assert!(!plan_int8.hits_target_context);
        assert_eq!(plan_int8.kv_format, KvFormat::Int8);
        assert!(
            plan.context > plan_int8.context,
            "Tier 4 HqK4V3 ({}) must unlock strictly more context than INT8 ({}) on a 32 GiB host",
            plan.context,
            plan_int8.context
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

        // (a) 64 GiB M5 Max + Q4G64 under default Auto opens in demand-paged lazy
        // Identity-Slot Mode with full 18 GiB routed capacity (promoting in-place
        // to FullResident once populated), while ForceResident opts out cleanly.
        let host_64g = mock_host(64, true);
        let plan_64g = plan_runtime(&host_64g, &profile, &PlannerConstraints::default());
        assert!(plan_64g.expert_streaming_expected);
        assert!(plan_64g.expert_identity_full_capacity);
        assert_eq!(plan_64g.expert_pool_budget_bytes, Some(18 * GIB));
        assert!(plan_64g.fits_safe_budget);
        assert!(plan_64g
            .rationale
            .iter()
            .any(|line| line.contains("self-speculative staging")));
        let plan_64g_force = plan_runtime(
            &host_64g,
            &profile,
            &PlannerConstraints {
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..PlannerConstraints::default()
            },
        );
        assert!(!plan_64g_force.expert_streaming_expected);
        assert_eq!(plan_64g_force.expert_pool_budget_bytes, None);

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

    #[allow(clippy::too_many_arguments)]
    fn make_moe_profile(
        arch: ModelArchitecture,
        kind: ModelKind,
        non_expert_bytes: u64,
        num_moe_layers: usize,
        num_experts: usize,
        top_k: usize,
        bytes_per_expert: usize,
        visit_weights: Option<Vec<usize>>,
        shared_staging_bytes: u64,
        full_attention_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        gdn_layers: usize,
        gdn_state_per_layer: u64,
        bundled_speculator_bytes: u64,
        joint_head_weight_bytes: u64,
        disk_backed_weight_bytes: u64,
    ) -> ModelProfile {
        let specs: Vec<LayerExpertSpec> = (0..num_moe_layers)
            .map(|l| LayerExpertSpec {
                num_experts,
                top_k,
                bytes_per_expert,
                visit_weight: visit_weights
                    .as_ref()
                    .and_then(|w| w.get(l).copied())
                    .unwrap_or(1),
            })
            .collect();
        let routed: u64 = specs
            .iter()
            .map(|s| (s.num_experts as u64).saturating_mul(s.bytes_per_expert as u64))
            .sum();
        let non_expert_with_head = non_expert_bytes.saturating_add(joint_head_weight_bytes);
        ModelProfile {
            source_label: format!("mock:{}", arch.as_str()),
            is_remote: false,
            kind,
            architecture: arch,
            supports_vision: false,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers,
            kv_heads,
            head_dim,
            fixed_kv_bytes_per_token: if arch == ModelArchitecture::Hy4Flash {
                Some(20 * 1728)
            } else {
                None
            },
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: gdn_state_per_layer,
            gdn_state_bytes_per_layer_int8: gdn_state_per_layer,
            self_spec_staging_bytes_per_lane: if arch == ModelArchitecture::CloverMoe {
                64_153_600
            } else {
                0
            },
            resident_weight_bytes: non_expert_with_head.saturating_add(routed),
            joint_head_weight_bytes,
            disk_backed_weight_bytes,
            disk_backed_label: if disk_backed_weight_bytes > 0 {
                Some("PLE (mmap)")
            } else {
                None
            },
            non_expert_weight_bytes: Some(non_expert_with_head),
            routed_expert_weight_bytes: Some(routed),
            moe_layer_specs: specs,
            moe_shared_staging_bytes: shared_staging_bytes,
            bundled_speculator_bytes: if kind == ModelKind::Decision {
                0
            } else {
                bundled_speculator_bytes
            },
            bundled_speculator_label: (bundled_speculator_bytes > 0 && kind != ModelKind::Decision)
                .then(|| "speculator/".to_string()),
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: non_expert_with_head
                .saturating_add(routed)
                .saturating_add(disk_backed_weight_bytes)
                .saturating_add(bundled_speculator_bytes),
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        }
    }

    #[test]
    fn context_first_default_lazy_two_phase_solver_across_hosts_and_all_five_moe_architectures() {
        // 1. All 5 MoE architectures support expert streaming; non-MoE architectures do not.
        for moe_arch in [
            ModelArchitecture::Inkling2Loop,
            ModelArchitecture::Hy4Flash,
            ModelArchitecture::CloverMoe,
            ModelArchitecture::Qwen4Moe,
            ModelArchitecture::MiniCpm5Moe,
        ] {
            assert!(
                moe_arch.supports_expert_streaming(),
                "{} must support expert streaming",
                moe_arch.as_str()
            );
        }
        for dense_arch in [
            ModelArchitecture::Qwen35,
            ModelArchitecture::CohereAsrV2,
            ModelArchitecture::MuseGlimmer,
        ] {
            assert!(
                !dense_arch.supports_expert_streaming(),
                "{} must not support expert streaming",
                dense_arch.as_str()
            );
        }

        // Canonical Q4G64 expert sizes:
        // Qwen4-35B-A3B: 40L x 256E, k=8, H=2048, I=512 -> b_l = 1,769,472 B (~16.88 GiB total).
        let qwen4_bpe = MoeSlotPrecision::from_affine_geometry(4, 2048, 512)
            .unwrap()
            .bytes_per_expert()
            .unwrap();
        let qwen4_gen = make_moe_profile(
            ModelArchitecture::Qwen4Moe,
            ModelKind::Generation,
            3584 * MIB,
            40,
            256,
            8,
            qwen4_bpe,
            None,
            0,
            10,
            2,
            256,
            30,
            13 * MIB,
            750 * MIB,
            0,
            11 * GIB,
        );
        let clef2_dec = make_moe_profile(
            ModelArchitecture::Qwen4Moe,
            ModelKind::Decision,
            3584 * MIB,
            40,
            256,
            8,
            qwen4_bpe,
            None,
            0,
            10,
            2,
            256,
            30,
            13 * MIB,
            0,
            218 * MIB,
            11 * GIB,
        );
        // MiniCPM5-15B-A2.5B: 27 MoE layers x 160E, k=16, H=2048, I=512 (~7.12 GiB routed).
        let minicpm5_bpe = MoeSlotPrecision::from_affine_geometry(4, 2048, 512)
            .unwrap()
            .bytes_per_expert()
            .unwrap();
        let minicpm5 = make_moe_profile(
            ModelArchitecture::MiniCpm5Moe,
            ModelKind::Generation,
            1536 * MIB,
            27,
            160,
            16,
            minicpm5_bpe,
            None,
            0,
            28,
            2,
            128,
            0,
            0,
            0,
            0,
            0,
        );
        // Clover-35B-A3B: 40L x 256E, k=8, H=2048, I=512 (~16.88 GiB routed).
        let clover = make_moe_profile(
            ModelArchitecture::CloverMoe,
            ModelKind::Generation,
            3800 * MIB,
            40,
            256,
            8,
            qwen4_bpe,
            None,
            0,
            10,
            2,
            256,
            30,
            2_195_456,
            0,
            0,
            0,
        );
        // Inkling-2-Mini: 24L x 128E, k=8, H=2304, I=1152 (~13.7 GiB routed, looped core).
        let inkling_bpe = MoeSlotPrecision::from_affine_geometry(4, 2304, 1152)
            .unwrap()
            .bytes_per_expert()
            .unwrap();
        let inkling_visits: Vec<usize> = (0..24)
            .map(|l| if (6..18).contains(&l) { 3 } else { 1 })
            .collect();
        let inkling2 = make_moe_profile(
            ModelArchitecture::Inkling2Loop,
            ModelKind::Generation,
            2 * GIB,
            24,
            128,
            8,
            inkling_bpe,
            Some(inkling_visits),
            0,
            8,
            8,
            128,
            40,
            4 * MIB,
            750 * MIB,
            0,
            0,
        );
        // Hy4-Flash: 60 sparse layers x 512E, k=16, latent=1024, I=1536 (~77.5 GiB routed).
        let hy4_bpe = MoeSlotPrecision::from_affine_geometry(4, 1024, 1536)
            .unwrap()
            .bytes_per_expert()
            .unwrap();
        let hy4 = make_moe_profile(
            ModelArchitecture::Hy4Flash,
            ModelKind::Generation,
            8 * GIB,
            60,
            512,
            16,
            hy4_bpe,
            None,
            0,
            20,
            1,
            432,
            40,
            16 * MIB,
            1500 * MIB,
            0,
            118 * GIB,
        );

        let hosts = [
            mock_host(16, false),
            mock_host(24, false),
            mock_host(32, false),
            mock_host(64, true),
            mock_host(192, true),
        ];

        // 2. Qwen4-35B-A3B across 16 / 24 / 32 / 64 / 192 GiB:
        //    - 16 GiB: B_moe_sustain (~6.72 GiB) + trunk (~4.25 GiB) > B_safe (9.5 GiB),
        //      so Phase 1 steps down linearly toward B_moe_min (~0.53 GiB) and STILL fits
        //      a viable multi-turn context (`>= 32K`) within safe UMA!
        let p_qwen4_16 = plan_runtime(&hosts[0], &qwen4_gen, &PlannerConstraints::default());
        assert!(p_qwen4_16.expert_streaming_expected);
        assert!(p_qwen4_16.fits_safe_budget);
        assert!(
            p_qwen4_16.context >= VIABLE_MULTITURN_CONTEXT,
            "16 GiB Qwen4 must step down toward B_moe_min and achieve >= 32K context, got {}",
            p_qwen4_16.context
        );
        assert!(
            p_qwen4_16.expert_pool_budget_bytes.unwrap()
                < qwen4_gen.routed_expert_weight_bytes.unwrap()
        );
        assert!(!p_qwen4_16.expert_identity_full_capacity);

        //    - 24 GiB & 32 GiB: Wave-first joint solver fits >= 32K viable context while
        //      maximizing expert-pool wave efficiency (minimizing W_prefill, trading concurrency
        //      and precision before fragmenting compute into extra waves).
        let p_qwen4_24 = plan_runtime(&hosts[1], &qwen4_gen, &PlannerConstraints::default());
        let p_qwen4_32 = plan_runtime(&hosts[2], &qwen4_gen, &PlannerConstraints::default());
        assert!(p_qwen4_24.fits_safe_budget && p_qwen4_24.expert_streaming_expected);
        assert!(p_qwen4_32.fits_safe_budget && p_qwen4_32.expert_streaming_expected);
        assert!(
            p_qwen4_24.context >= VIABLE_MULTITURN_CONTEXT,
            "24 GiB Qwen4 must keep >= 32K viable context while minimizing waves, got {}",
            p_qwen4_24.context
        );
        assert!(
            p_qwen4_32.context >= VIABLE_MULTITURN_CONTEXT,
            "32 GiB Qwen4 must keep >= 32K viable context while minimizing waves, got {}",
            p_qwen4_32.context
        );
        assert!(
            p_qwen4_32.context >= p_qwen4_24.context,
            "32 GiB Qwen4 must achieve >= context of 24 GiB at equal or fewer waves (24G={} vs 32G={})",
            p_qwen4_24.context,
            p_qwen4_32.context
        );
        let qwen4_bounds = MoeGeometryBounds::from_model(&qwen4_gen).expect("qwen4 bounds");
        let w24 = qwen4_bounds.estimate_prefill_waves(p_qwen4_24.expert_pool_budget_bytes.unwrap());
        let w32 = qwen4_bounds.estimate_prefill_waves(p_qwen4_32.expert_pool_budget_bytes.unwrap());
        assert!(
            w32 <= w24,
            "32 GiB Qwen4 waves ({w32}) must be <= 24 GiB Qwen4 waves ({w24})"
        );

        //    - Explicit `--context 131072` on 24 GiB jointly optimizes `(waves, precision,
        //      concurrency)` against `B_trunk + B_moe_min`, stepping concurrency down so the
        //      expert pool is strictly larger (fewer waves) than pinning `--concurrency 8`.
        let p_qwen4_24_explicit = plan_runtime(
            &hosts[1],
            &qwen4_gen,
            &PlannerConstraints {
                context: Some(131_072),
                ..PlannerConstraints::default()
            },
        );
        let p_qwen4_24_explicit_c8 = plan_runtime(
            &hosts[1],
            &qwen4_gen,
            &PlannerConstraints {
                context: Some(131_072),
                concurrency: Some(8),
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(p_qwen4_24_explicit.context, 131_072);
        assert!(p_qwen4_24_explicit.fits_safe_budget);
        assert!(p_qwen4_24_explicit.expert_streaming_expected);
        assert!(
            p_qwen4_24_explicit.expert_pool_budget_bytes.unwrap()
                >= p_qwen4_24_explicit_c8.expert_pool_budget_bytes.unwrap(),
            "auto concurrency must yield >= expert pool bytes vs pinned c=8 at explicit 128K"
        );

        //    - 48 GiB & 64 GiB single-model `serve`: wave-first joint solver steps concurrency
        //      as needed to unlock full Identity-Slot capacity (`W_prefill = 1`, 16.88 GiB)
        //      alongside full 256K BF16 KV!
        let host_48 = mock_host(48, true);
        let p_qwen4_48 = plan_runtime(&host_48, &qwen4_gen, &PlannerConstraints::default());
        assert!(p_qwen4_48.fits_safe_budget);
        assert!(
            p_qwen4_48.context >= 131_072,
            "48 GiB Qwen4 must reach >= 128K context alongside W=1 Identity-Slot, got {}",
            p_qwen4_48.context
        );
        assert!(
            p_qwen4_48.expert_identity_full_capacity,
            "48 GiB Qwen4 must jointly trade concurrency/kv to reach W=1 Identity-Slot full residency"
        );

        let p_qwen4_64 = plan_runtime(&hosts[3], &qwen4_gen, &PlannerConstraints::default());
        assert!(p_qwen4_64.fits_safe_budget);
        assert_eq!(p_qwen4_64.context, DEFAULT_TARGET_CONTEXT);
        assert_eq!(p_qwen4_64.kv_format, KvFormat::Bf16);
        assert!(p_qwen4_64.concurrency >= 1);
        assert!(p_qwen4_64.expert_streaming_expected);
        assert!(
            p_qwen4_64.expert_identity_full_capacity,
            "64 GiB Qwen4 must jointly optimize concurrency to unlock W=1 Identity-Slot full residency"
        );
        assert_eq!(
            p_qwen4_64.expert_pool_budget_bytes,
            qwen4_gen.routed_expert_weight_bytes
        );

        let p_qwen4_64_gen = plan_runtime(
            &hosts[3],
            &qwen4_gen,
            &PlannerConstraints {
                mode: PlannerMode::Generate,
                prefix_cache_enabled: false,
                ..PlannerConstraints::default()
            },
        );
        assert!(p_qwen4_64_gen.fits_safe_budget);
        assert_eq!(p_qwen4_64_gen.context, DEFAULT_TARGET_CONTEXT);
        assert!(p_qwen4_64_gen.expert_identity_full_capacity);
        assert_eq!(
            p_qwen4_64_gen.expert_pool_budget_bytes,
            qwen4_gen.routed_expert_weight_bytes
        );

        let p_qwen4_192 = plan_runtime(&hosts[4], &qwen4_gen, &PlannerConstraints::default());
        assert!(p_qwen4_192.fits_safe_budget && p_qwen4_192.expert_identity_full_capacity);
        assert_eq!(p_qwen4_192.context, DEFAULT_TARGET_CONTEXT);
        assert_eq!(
            p_qwen4_192.expert_pool_budget_bytes,
            qwen4_gen.routed_expert_weight_bytes
        );

        // 3. Clef-2 (`ModelKind::Decision` on Qwen4Moe): W_step = 1 -> B_moe_sustain = B_moe_min (~0.53 GiB),
        //    target context = 64K, BF16 + Auto activations on Apple10, full Identity-Slot on 64 GiB!
        //    On 16 GiB, wave-first joint solver keeps >= 32K viable context while minimizing waves.
        let p_clef_16 = plan_runtime(&hosts[0], &clef2_dec, &PlannerConstraints::default());
        assert!(p_clef_16.fits_safe_budget);
        assert!(p_clef_16.context >= VIABLE_MULTITURN_CONTEXT);
        assert!(p_clef_16.expert_streaming_expected);

        let p_clef_64 = plan_runtime(&hosts[3], &clef2_dec, &PlannerConstraints::default());
        assert!(p_clef_64.fits_safe_budget);
        assert_eq!(p_clef_64.context, DEFAULT_DECISION_TARGET_CONTEXT);
        assert_eq!(p_clef_64.kv_format, KvFormat::Bf16);
        assert_eq!(p_clef_64.activation_format, ActivationFormat::Auto);
        assert!(p_clef_64.expert_identity_full_capacity);
        assert_eq!(
            p_clef_64.expert_pool_budget_bytes,
            clef2_dec.routed_expert_weight_bytes
        );

        // 4. MiniCPM5, Clover, Inkling2 on 16/24/32/64 GiB & Hy4-Flash on 64/192 GiB:
        let p_mini_16 = plan_runtime(&hosts[0], &minicpm5, &PlannerConstraints::default());
        let p_mini_64 = plan_runtime(&hosts[3], &minicpm5, &PlannerConstraints::default());
        assert!(p_mini_16.fits_safe_budget && p_mini_16.expert_streaming_expected);
        assert!(p_mini_64.fits_safe_budget && p_mini_64.expert_identity_full_capacity);

        let p_clover_24 = plan_runtime(&hosts[1], &clover, &PlannerConstraints::default());
        let p_clover_64 = plan_runtime(&hosts[3], &clover, &PlannerConstraints::default());
        assert!(p_clover_24.fits_safe_budget && p_clover_24.expert_streaming_expected);
        assert!(p_clover_64.fits_safe_budget && p_clover_64.expert_identity_full_capacity);

        let p_ink_16 = plan_runtime(&hosts[0], &inkling2, &PlannerConstraints::default());
        let p_ink_64 = plan_runtime(&hosts[3], &inkling2, &PlannerConstraints::default());
        let p_ink_64_gen = plan_runtime(
            &hosts[3],
            &inkling2,
            &PlannerConstraints {
                mode: PlannerMode::Generate,
                prefix_cache_enabled: false,
                ..PlannerConstraints::default()
            },
        );
        let p_ink_192 = plan_runtime(&hosts[4], &inkling2, &PlannerConstraints::default());
        assert!(p_ink_16.fits_safe_budget && p_ink_16.expert_streaming_expected);
        assert!(p_ink_64.fits_safe_budget && p_ink_64.expert_streaming_expected);
        assert!(p_ink_64_gen.fits_safe_budget && p_ink_64_gen.expert_identity_full_capacity);
        assert!(p_ink_192.fits_safe_budget && p_ink_192.expert_identity_full_capacity);

        let p_hy4_64 = plan_runtime(&hosts[3], &hy4, &PlannerConstraints::default());
        let p_hy4_192 = plan_runtime(&hosts[4], &hy4, &PlannerConstraints::default());
        let p_hy4_192_gen = plan_runtime(
            &hosts[4],
            &hy4,
            &PlannerConstraints {
                mode: PlannerMode::Generate,
                prefix_cache_enabled: false,
                ..PlannerConstraints::default()
            },
        );
        assert!(p_hy4_64.fits_safe_budget && p_hy4_64.expert_streaming_expected);
        assert!(!p_hy4_64.expert_identity_full_capacity);
        assert!(p_hy4_192.fits_safe_budget && p_hy4_192.expert_streaming_expected);
        assert!(p_hy4_192.expert_pool_budget_bytes.unwrap() >= 70 * GIB);
        assert!(p_hy4_192_gen.fits_safe_budget && p_hy4_192_gen.expert_identity_full_capacity);

        // 5. Dense (non-MoE) 30B model retains full 256K context under Auto planning.
        let mut dense_30b = qwen4_gen.clone();
        dense_30b.architecture = ModelArchitecture::Qwen35;
        dense_30b.resident_weight_bytes = 18 * GIB;
        dense_30b.routed_expert_weight_bytes = None;
        dense_30b.non_expert_weight_bytes = None;
        dense_30b.moe_layer_specs.clear();
        let p_dense = plan_runtime(
            &hosts[3],
            &dense_30b,
            &PlannerConstraints {
                kv_format: Some(KvFormat::Int8),
                concurrency: Some(4),
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            p_dense.context, DEFAULT_TARGET_CONTEXT,
            "dense 30B model must keep full 256K context"
        );

        // 6. ForceResident (--no-expert-streaming) & CappedBytes (GENIE_EXPERT_CACHE_BYTES):
        let p_force_64 = plan_runtime(
            &hosts[3],
            &qwen4_gen,
            &PlannerConstraints {
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..PlannerConstraints::default()
            },
        );
        assert!(!p_force_64.expert_streaming_expected);
        assert_eq!(p_force_64.expert_pool_budget_bytes, None);
        assert_eq!(p_force_64.auto_expert_pool_cap_bytes, None);

        let p_cap_64 = plan_runtime(
            &hosts[3],
            &qwen4_gen,
            &PlannerConstraints {
                expert_residency: ExpertResidencyPolicy::CappedBytes(4 * GIB as usize),
                ..PlannerConstraints::default()
            },
        );
        assert!(p_cap_64.expert_streaming_expected);
        assert_eq!(p_cap_64.expert_pool_budget_bytes, Some(4 * GIB));
        assert_eq!(p_cap_64.auto_expert_pool_cap_bytes, None);

        // 7. Empirical ExpertHotsetProfile v2 mass-knee override: concentrated hotset
        //    (99% mass in top 16 experts) produces a strictly smaller B_moe_sustain than
        //    uniform coupon-collector (102 experts) and allows higher context on tight UMA!
        let concentrated_layers: Vec<blocks::LayerHotset> = (0..40)
            .map(|l| {
                let mut mass = vec![0.0f32; 256];
                for m in mass.iter_mut().take(16) {
                    *m = 8.0 / 16.0;
                }
                blocks::LayerHotset {
                    layer: l,
                    hot_experts: (0..16).collect(),
                    sorted_mass: mass,
                }
            })
            .collect();
        let hotset_v2 = blocks::ExpertHotsetProfile {
            version: blocks::EXPERT_HOTSET_VERSION,
            weights_digest: "mock-digest".to_string(),
            num_layers: 40,
            num_experts: 256,
            layers: concentrated_layers,
        };
        let bounds = MoeGeometryBounds::from_model(&qwen4_gen).unwrap();
        let coupon_sustain =
            bounds.sustain_bytes(&qwen4_gen, 750 * MIB, &PlannerConstraints::default(), 1);
        let knee_constraints = PlannerConstraints {
            hotset_profile: Some(hotset_v2),
            hotset_knee_bandwidths: Some((546.0e9, 6.0e9)),
            ..PlannerConstraints::default()
        };
        let knee_sustain = bounds.sustain_bytes(&qwen4_gen, 750 * MIB, &knee_constraints, 1);
        assert!(
            knee_sustain < coupon_sustain,
            "concentrated v2 hotset knee ({knee_sustain}) must be strictly smaller than uniform coupon-collector ({coupon_sustain})"
        );
    }

    fn write_safetensors_file(
        path: &Path,
        specs: &[(&str, &str, Vec<usize>, usize)],
    ) -> (u64, Value) {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, byte_len) in specs {
            header_map.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len],
                }),
            );
            offset += byte_len;
        }
        let header_val = Value::Object(header_map);
        let header_bytes = serde_json::to_vec(&header_val).expect("serialize safetensors header");
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.resize(8 + header_bytes.len() + offset, 0u8);
        std::fs::write(path, &file_bytes).expect("write safetensors");
        (file_bytes.len() as u64, header_val)
    }

    #[test]
    fn local_vs_remote_zero_byte_delta_for_qwen4_g64_g128_f32_clef2_and_minicpm5() {
        let base = std::env::temp_dir().join(format!(
            "genie-planner-parity-zero-delta-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);

        // --- Case 1: Qwen4Moe Q4G64 & Q4G128 (F32 scales/biases) & Clef-2 (+joint_head, -ple_disk) ---
        for (tag, group_size, scale_dtype, scale_elem_bytes, with_clef) in [
            ("qwen4-q4g64", 64usize, "BF16", 2usize, false),
            ("qwen4-q4g128-f32", 128usize, "F32", 4usize, false),
            ("clef2-q4g128-f32", 128usize, "F32", 4usize, true),
        ] {
            let dir = base.join(tag);
            std::fs::create_dir_all(&dir).unwrap();
            let h = 256usize;
            let inter = 128usize;
            let e = 8usize;
            let top_k = 2usize;
            let cfg_json = json!({
                "model_type": "qwen4_moe",
                "quantization": { "bits": 4, "group_size": group_size },
                "text_config": {
                    "model_type": "qwen4_moe",
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "vocab_size": 128,
                    "max_position_embeddings": 65536,
                    "rms_norm_eps": 1e-6,
                    "layer_types": ["linear_attention", "qwen_sparse_attention"],
                    "linear_num_key_heads": 4,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 64,
                    "linear_value_head_dim": 64,
                    "linear_conv_kernel_dim": 4,
                    "num_experts": e,
                    "num_experts_per_tok": top_k,
                    "moe_intermediate_size": inter,
                    "shared_expert_intermediate_size": inter
                }
            })
            .to_string();
            std::fs::write(dir.join("config.json"), &cfg_json).unwrap();

            let packed_h = h / 8; // Q4: 8 values per u32
            let packed_inter = inter / 8;
            let groups_h = h / group_size;
            let groups_inter = inter / group_size;

            let mut tensor_specs: Vec<(String, &'static str, Vec<usize>, usize)> = vec![
                (
                    "model.embed_tokens.weight".into(),
                    "BF16",
                    vec![128, h],
                    128 * h * 2,
                ),
                (
                    "model.layers.0.ple.ple_embedding.ngram_embedding.0.weight".into(),
                    "BF16",
                    vec![64, h],
                    64 * h * 2,
                ),
            ];
            for l in 0..2 {
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.gate_proj.weight"),
                    "U32",
                    vec![e, inter, packed_h],
                    e * inter * packed_h * 4,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.gate_proj.scales"),
                    scale_dtype,
                    vec![e, inter, groups_h],
                    e * inter * groups_h * scale_elem_bytes,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.gate_proj.biases"),
                    scale_dtype,
                    vec![e, inter, groups_h],
                    e * inter * groups_h * scale_elem_bytes,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.up_proj.weight"),
                    "U32",
                    vec![e, inter, packed_h],
                    e * inter * packed_h * 4,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.up_proj.scales"),
                    scale_dtype,
                    vec![e, inter, groups_h],
                    e * inter * groups_h * scale_elem_bytes,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.up_proj.biases"),
                    scale_dtype,
                    vec![e, inter, groups_h],
                    e * inter * groups_h * scale_elem_bytes,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.down_proj.weight"),
                    "U32",
                    vec![e, h, packed_inter],
                    e * h * packed_inter * 4,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.down_proj.scales"),
                    scale_dtype,
                    vec![e, h, groups_inter],
                    e * h * groups_inter * scale_elem_bytes,
                ));
                tensor_specs.push((
                    format!("model.layers.{l}.mlp.switch_mlp.down_proj.biases"),
                    scale_dtype,
                    vec![e, h, groups_inter],
                    e * h * groups_inter * scale_elem_bytes,
                ));
            }
            let spec_refs: Vec<(&str, &str, Vec<usize>, usize)> = tensor_specs
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), *b))
                .collect();
            let (file_len, header_val) =
                write_safetensors_file(&dir.join("model.safetensors"), &spec_refs);

            let mut remote_files = vec![RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: file_len,
            }];
            let mut expected_joint_bytes = 0u64;
            if with_clef {
                let head_cfg = joint_schema::JointHeadConfig {
                    hidden_size: h,
                    width: 64,
                    routing_layers: 2,
                    layers: 2,
                    heads: 4,
                    feedforward: 128,
                };
                std::fs::write(
                    dir.join(JOINT_HEAD_CONFIG_FILE),
                    serde_json::to_string_pretty(&head_cfg).unwrap(),
                )
                .unwrap();
                let expected = head_cfg.expected_tensors();
                let joint_specs: Vec<(&str, &str, Vec<usize>, usize)> = expected
                    .iter()
                    .map(|(name, shape)| {
                        let count: usize = shape.iter().product::<usize>().max(1);
                        (name.as_str(), "BF16", shape.clone(), count * 2)
                    })
                    .collect();
                let (joint_file_len, _) =
                    write_safetensors_file(&dir.join(JOINT_HEAD_WEIGHTS_FILE), &joint_specs);
                expected_joint_bytes = joint_file_len;
                remote_files.push(RemoteRepoFile {
                    path: JOINT_HEAD_CONFIG_FILE.to_string(),
                    size_bytes: 128,
                });
                remote_files.push(RemoteRepoFile {
                    path: JOINT_HEAD_WEIGHTS_FILE.to_string(),
                    size_bytes: joint_file_len,
                });
            }

            let mut headers = HashMap::new();
            headers.insert("model.safetensors".to_string(), header_val);
            let meta = RemoteModelMetadata {
                spec: hub::parse_hf_repo_spec(&format!("test/{tag}")).unwrap(),
                config_json: cfg_json,
                index_json: None,
                files: remote_files,
                safetensors_headers: headers,
            };

            let local = ModelProfile::from_local_dir(&dir).expect("local qwen4 profile");
            let remote = ModelProfile::from_remote_metadata(&meta).expect("remote qwen4 profile");

            let expected_bpe = MoeSlotPrecision::from_affine_geometry(4, h, inter)
                .unwrap()
                .bytes_per_expert()
                .unwrap();
            let expected_routed = (2 * e * expected_bpe) as u64;

            assert_eq!(
                local.routed_expert_weight_bytes,
                Some(expected_routed),
                "{tag}"
            );
            assert_eq!(
                local.routed_expert_weight_bytes, remote.routed_expert_weight_bytes,
                "{tag}: routed_expert_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.non_expert_weight_bytes, remote.non_expert_weight_bytes,
                "{tag}: non_expert_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.resident_weight_bytes, remote.resident_weight_bytes,
                "{tag}: resident_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.disk_backed_weight_bytes, remote.disk_backed_weight_bytes,
                "{tag}: disk_backed_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.joint_head_weight_bytes, remote.joint_head_weight_bytes,
                "{tag}: joint_head_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.total_download_bytes, remote.total_download_bytes,
                "{tag}: total_download_bytes delta must be 0"
            );
            assert_eq!(local.moe_layer_specs, remote.moe_layer_specs, "{tag}");
            if with_clef {
                assert_eq!(local.kind, ModelKind::Decision);
                assert_eq!(remote.kind, ModelKind::Decision);
                assert_eq!(local.joint_head_weight_bytes, expected_joint_bytes);
                assert_eq!(
                    local.non_expert_weight_bytes.unwrap(),
                    (128 * h * 2) as u64 + expected_joint_bytes
                );
            }
        }

        // --- Case 2: MiniCpm5Moe Q4G128 (F32 scales/biases) & F32 ---
        for (tag, is_affine_g128_f32) in [("minicpm5-q4g128-f32", true), ("minicpm5-f32", false)] {
            let dir = base.join(tag);
            std::fs::create_dir_all(&dir).unwrap();
            let h = 256usize;
            let dense_inter = 256usize;
            let moe_inter = 128usize;
            let vocab = 128usize;
            let n_heads = 4usize;
            let kv_heads = 2usize;
            let head_dim = 64usize;
            let q_out = n_heads * head_dim * 2; // use_gated_attention = true
            let kv_out = kv_heads * head_dim;
            let e = 4usize;
            let top_k = 2usize;

            let mut cfg_val = json!({
                "architectures": ["MiniCPM5MoEForCausalLM"],
                "model_type": "minicpm5_moe",
                "hidden_act": "silu",
                "hidden_size": h,
                "intermediate_size": dense_inter,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 32768,
                "vocab_size": vocab,
                "n_routed_experts": e,
                "n_shared_experts": 1,
                "num_experts_per_tok": top_k,
                "first_k_dense_replace": 1,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "use_gated_attention": true,
                "tie_word_embeddings": false
            });
            if is_affine_g128_f32 {
                cfg_val["quantization"] = json!({ "bits": 4, "group_size": 128 });
            }
            let cfg_json = cfg_val.to_string();
            std::fs::write(dir.join("config.json"), &cfg_json).unwrap();

            let mut tensor_specs: Vec<(String, &'static str, Vec<usize>, usize)> = Vec::new();
            let push_lin2d = |specs: &mut Vec<(String, &'static str, Vec<usize>, usize)>,
                              base_name: &str,
                              out_f: usize,
                              in_f: usize| {
                if is_affine_g128_f32 {
                    let packed_in = in_f / 8;
                    let groups_in = in_f / 128;
                    specs.push((
                        format!("{base_name}.weight"),
                        "U32",
                        vec![out_f, packed_in],
                        out_f * packed_in * 4,
                    ));
                    specs.push((
                        format!("{base_name}.scales"),
                        "F32",
                        vec![out_f, groups_in],
                        out_f * groups_in * 4,
                    ));
                    specs.push((
                        format!("{base_name}.biases"),
                        "F32",
                        vec![out_f, groups_in],
                        out_f * groups_in * 4,
                    ));
                } else {
                    specs.push((
                        format!("{base_name}.weight"),
                        "F32",
                        vec![out_f, in_f],
                        out_f * in_f * 4,
                    ));
                }
            };

            push_lin2d(&mut tensor_specs, "model.embed_tokens", vocab, h);
            tensor_specs.push(("model.norm.weight".into(), "BF16", vec![h], h * 2));
            push_lin2d(&mut tensor_specs, "lm_head", vocab, h);

            for l in 0..2 {
                let lp = format!("model.layers.{l}");
                tensor_specs.push((
                    format!("{lp}.input_layernorm.weight"),
                    "BF16",
                    vec![h],
                    h * 2,
                ));
                tensor_specs.push((
                    format!("{lp}.post_attention_layernorm.weight"),
                    "BF16",
                    vec![h],
                    h * 2,
                ));
                push_lin2d(
                    &mut tensor_specs,
                    &format!("{lp}.self_attn.q_proj"),
                    q_out,
                    h,
                );
                push_lin2d(
                    &mut tensor_specs,
                    &format!("{lp}.self_attn.k_proj"),
                    kv_out,
                    h,
                );
                push_lin2d(
                    &mut tensor_specs,
                    &format!("{lp}.self_attn.v_proj"),
                    kv_out,
                    h,
                );
                push_lin2d(
                    &mut tensor_specs,
                    &format!("{lp}.self_attn.o_proj"),
                    h,
                    n_heads * head_dim,
                );
                if l == 0 {
                    // Dense layer (`first_k_dense_replace = 1`).
                    push_lin2d(
                        &mut tensor_specs,
                        &format!("{lp}.mlp.gate_proj"),
                        dense_inter,
                        h,
                    );
                    push_lin2d(
                        &mut tensor_specs,
                        &format!("{lp}.mlp.up_proj"),
                        dense_inter,
                        h,
                    );
                    push_lin2d(
                        &mut tensor_specs,
                        &format!("{lp}.mlp.down_proj"),
                        h,
                        dense_inter,
                    );
                } else {
                    // Sparse MoE layer.
                    tensor_specs.push((
                        format!("{lp}.mlp.gate.weight"),
                        "BF16",
                        vec![e, h],
                        e * h * 2,
                    ));
                    tensor_specs.push((
                        format!("{lp}.mlp.gate.e_score_correction_bias"),
                        "F32",
                        vec![e],
                        e * 4,
                    ));
                    push_lin2d(
                        &mut tensor_specs,
                        &format!("{lp}.mlp.shared_experts.gate_proj"),
                        moe_inter,
                        h,
                    );
                    push_lin2d(
                        &mut tensor_specs,
                        &format!("{lp}.mlp.shared_experts.up_proj"),
                        moe_inter,
                        h,
                    );
                    push_lin2d(
                        &mut tensor_specs,
                        &format!("{lp}.mlp.shared_experts.down_proj"),
                        h,
                        moe_inter,
                    );
                    if is_affine_g128_f32 {
                        for (proj, out_f, in_f) in [
                            ("gate_proj", moe_inter, h),
                            ("up_proj", moe_inter, h),
                            ("down_proj", h, moe_inter),
                        ] {
                            let packed_in = in_f / 8;
                            let groups_in = in_f / 128;
                            tensor_specs.push((
                                format!("{lp}.mlp.switch_mlp.{proj}.weight"),
                                "U32",
                                vec![e, out_f, packed_in],
                                e * out_f * packed_in * 4,
                            ));
                            tensor_specs.push((
                                format!("{lp}.mlp.switch_mlp.{proj}.scales"),
                                "F32",
                                vec![e, out_f, groups_in],
                                e * out_f * groups_in * 4,
                            ));
                            tensor_specs.push((
                                format!("{lp}.mlp.switch_mlp.{proj}.biases"),
                                "F32",
                                vec![e, out_f, groups_in],
                                e * out_f * groups_in * 4,
                            ));
                        }
                    } else {
                        for (proj, out_f, in_f) in [
                            ("gate_proj", moe_inter, h),
                            ("up_proj", moe_inter, h),
                            ("down_proj", h, moe_inter),
                        ] {
                            tensor_specs.push((
                                format!("{lp}.mlp.switch_mlp.{proj}.weight"),
                                "F32",
                                vec![e, out_f, in_f],
                                e * out_f * in_f * 4,
                            ));
                        }
                    }
                }
            }

            let spec_refs: Vec<(&str, &str, Vec<usize>, usize)> = tensor_specs
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), *b))
                .collect();
            let (file_len, header_val) =
                write_safetensors_file(&dir.join("model.safetensors"), &spec_refs);

            let mut headers = HashMap::new();
            headers.insert("model.safetensors".to_string(), header_val);
            let meta = RemoteModelMetadata {
                spec: hub::parse_hf_repo_spec(&format!("test/{tag}")).unwrap(),
                config_json: cfg_json,
                index_json: None,
                files: vec![RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: file_len,
                }],
                safetensors_headers: headers,
            };

            let local = ModelProfile::from_local_dir(&dir).expect("local minicpm5 profile");
            let remote =
                ModelProfile::from_remote_metadata(&meta).expect("remote minicpm5 profile");

            let expected_bpe = if is_affine_g128_f32 {
                MoeSlotPrecision::from_affine_geometry(4, h, moe_inter)
                    .unwrap()
                    .bytes_per_expert()
                    .unwrap()
            } else {
                MoeSlotPrecision::from_f32_geometry(h, moe_inter)
                    .unwrap()
                    .bytes_per_expert()
                    .unwrap()
            };
            assert_eq!(
                local.routed_expert_weight_bytes,
                Some((e * expected_bpe) as u64),
                "{tag}"
            );
            assert_eq!(
                local.routed_expert_weight_bytes, remote.routed_expert_weight_bytes,
                "{tag}: routed_expert_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.non_expert_weight_bytes, remote.non_expert_weight_bytes,
                "{tag}: non_expert_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.resident_weight_bytes, remote.resident_weight_bytes,
                "{tag}: resident_weight_bytes delta must be 0"
            );
            assert_eq!(
                local.total_download_bytes, remote.total_download_bytes,
                "{tag}: total_download_bytes delta must be 0"
            );
            assert_eq!(local.moe_layer_specs, remote.moe_layer_specs, "{tag}");
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn co_residency_phase1_prefix_cache_and_16g_scratch_accounting() {
        let host_64g = mock_host(64, true);
        let qwen4_bpe = MoeSlotPrecision::from_affine_geometry(4, 2048, 512)
            .unwrap()
            .bytes_per_expert()
            .unwrap();
        let qwen4 = make_moe_profile(
            ModelArchitecture::Qwen4Moe,
            ModelKind::Generation,
            3584 * MIB,
            40,
            256,
            8,
            qwen4_bpe,
            None,
            0,
            10,
            2,
            256,
            30,
            13 * MIB,
            750 * MIB,
            0,
            11 * GIB,
        );
        let clef2 = make_moe_profile(
            ModelArchitecture::Qwen4Moe,
            ModelKind::Decision,
            3584 * MIB + 218 * MIB,
            40,
            256,
            8,
            qwen4_bpe,
            None,
            0,
            10,
            2,
            256,
            30,
            13 * MIB,
            0,
            218 * MIB,
            11 * GIB,
        );

        // Explicit `CappedBytes` lets users pin two large MoE models simultaneously
        // inside `safe_budget_bytes()` when co-residency without eviction is desired.
        let capped_constraints = PlannerConstraints {
            expert_residency: ExpertResidencyPolicy::CappedBytes(2 * GIB as usize),
            ..PlannerConstraints::default()
        };
        let c_qwen4 = plan_runtime(&host_64g, &qwen4, &capped_constraints);
        let c_clef2 = plan_runtime(&host_64g, &clef2, &capped_constraints);
        let sum_peak = c_qwen4
            .estimated_peak_uma_bytes
            .saturating_add(c_clef2.estimated_peak_uma_bytes);
        assert!(
            sum_peak <= host_64g.safe_budget_bytes(),
            "capped sum(peak)={sum_peak} must fit inside safe_budget={}",
            host_64g.safe_budget_bytes()
        );

        // 16 GiB host (`B_safe = 9.5 GiB < B_anon_ceil = 9.6 GiB`) keeps full safe_budget
        // planning without static halving while staying within safe UMA.
        let host_16g = mock_host(16, false);
        assert!(host_16g.safe_budget_bytes() < host_16g.anon_vm_ceiling_bytes());
        let small_moe = make_moe_profile(
            ModelArchitecture::MiniCpm5Moe,
            ModelKind::Generation,
            1024 * MIB,
            4,
            32,
            2,
            2 * MIB as usize,
            None,
            0,
            4,
            2,
            128,
            0,
            0,
            0,
            0,
            0,
        );
        let co_16g = plan_runtime(&host_16g, &small_moe, &PlannerConstraints::default());
        assert!(
            co_16g.estimated_peak_uma_bytes <= host_16g.safe_budget_bytes(),
            "16G peak ({}) must stay <= safe_budget ({})",
            co_16g.estimated_peak_uma_bytes,
            host_16g.safe_budget_bytes()
        );

        // 24 GiB host with Qwen4-35B-A3B under Auto: MAX CONFIGURABLE CONTEXT matrix evaluates
        // against `bounds.moe_min_bytes`, matching explicit `--context 131072` feasibility.
        let host_24g = mock_host(24, false);
        let plan_24g = plan_runtime(&host_24g, &qwen4, &PlannerConstraints::default());
        let int8_row = plan_24g
            .context_matrix
            .iter()
            .find(|r| r.kv_format == KvFormat::Int8)
            .expect("INT8 row in context_matrix");
        let c1_cell = int8_row
            .cells
            .iter()
            .find(|c| c.concurrency == 1)
            .expect("c=1 cell");
        let explicit_128k = plan_runtime(
            &host_24g,
            &qwen4,
            &PlannerConstraints {
                context: Some(131_072),
                kv_format: Some(KvFormat::Int8),
                concurrency: Some(1),
                ..PlannerConstraints::default()
            },
        );
        assert!(explicit_128k.fits_safe_budget);
        assert!(
            c1_cell.max_context >= 131_072,
            "24 GiB INT8 c=1 MAX CONFIGURABLE CONTEXT ({}) must reflect explicit --context 131072 feasibility via B_moe_min",
            c1_cell.max_context
        );
    }

    #[test]
    fn multishard_qwen4_language_model_prefix_pad_ple_metadata_and_minicpm5_remote_parity_plus_mixed_quant(
    ) {
        let base = std::env::temp_dir().join(format!(
            "genie_planner_multishard_parity_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let write_shard = |path: &Path,
                           entries: Vec<(String, &'static str, Vec<usize>, usize)>|
         -> (Value, u64) {
            let mut header_map = serde_json::Map::new();
            let mut off = 0usize;
            for (name, dtype, shape, nbytes) in entries {
                header_map.insert(
                    name,
                    json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [off, off + nbytes],
                    }),
                );
                off += nbytes;
            }
            let header_val = Value::Object(header_map);
            let hb = header_val.to_string().into_bytes();
            let mut bytes = Vec::with_capacity(8 + hb.len() + off);
            bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&hb);
            bytes.resize(8 + hb.len() + off, 0u8);
            std::fs::write(path, &bytes).unwrap();
            (header_val, bytes.len() as u64)
        };

        // 1. Multi-shard Qwen4 with `"language_model."` prefix, `qwen4::PAD_PREFIX`,
        //    `ple_embedding.layer_multipliers` (non-expert!), and `ngram_embedding.weight` (PLE disk!).
        let q4_dir = base.join("qwen4_multishard");
        std::fs::create_dir_all(&q4_dir).unwrap();
        let h = 128usize;
        let inter = 128usize;
        let e = 4usize;
        let q4_cfg = format!(
            r#"{{
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "quantization": {{ "group_size": 64, "bits": 4 }},
                "text_config": {{
                    "model_type": "qwen4_moe_text",
                    "hidden_size": {h},
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 32,
                    "vocab_size": 64,
                    "max_position_embeddings": 65536,
                    "rms_norm_eps": 1e-6,
                    "full_attention_interval": 4,
                    "layer_types": ["linear_attention"],
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "indexer_num_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 32,
                    "indexer_budget": 128,
                    "indexer_compress_ratio": 4,
                    "num_experts": {e},
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": {inter},
                    "shared_expert_intermediate_size": {inter},
                    "norm_topk_prob": true,
                    "hc_count": 2,
                    "hc_lowrank": 32,
                    "ple_layer_ids": [1],
                    "ple_embed_dim": 64,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 32,
                    "make_ngram_vocab_size_divisible_by": 16,
                    "split_ngram_parts": 1,
                    "seed": 42,
                    "output_gate_type": "sigmoid",
                    "eos_token_id": [1],
                    "rope_parameters": {{
                        "rope_theta": 1000000.0,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [2, 1, 1],
                        "mrope_interleaved": true
                    }}
                }}
            }}"#
        );
        std::fs::write(q4_dir.join("config.json"), &q4_cfg).unwrap();

        let s1_name = "model-00001-of-00003.safetensors";
        let s2_name = "model-00002-of-00003.safetensors";
        let s3_name = "model-00003-of-00003.safetensors";
        let (h1, len1) = write_shard(
            &q4_dir.join(s1_name),
            vec![
                (
                    "language_model.embed_tokens.weight".to_string(),
                    "BF16",
                    vec![64, h],
                    64 * h * 2,
                ),
                (format!("{}000001", qwen4::PAD_PREFIX), "U8", vec![256], 256),
                (
                    "language_model.layers.0.ple.ple_embedding.layer_multipliers".to_string(),
                    "F32",
                    vec![2],
                    8,
                ),
            ],
        );
        let packed_cols = (h * 4) / 32;
        let sb_cols = h / 64;
        let w_bytes = e * inter * packed_cols * 4;
        let sb_bytes = e * inter * sb_cols * 2;
        let (h2, len2) = write_shard(
            &q4_dir.join(s2_name),
            vec![
                (
                    "language_model.layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.gate_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.gate_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.up_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.up_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.up_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.down_proj.weight".to_string(),
                    "U32",
                    vec![e, h, packed_cols],
                    w_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.down_proj.scales".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.down_proj.biases".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
            ],
        );
        let ple_table_bytes = 256 * 64 * 2;
        let (h3, len3) = write_shard(
            &q4_dir.join(s3_name),
            vec![(
                "language_model.layers.0.ple.ple_embedding.ngram_embedding.weight".to_string(),
                "BF16",
                vec![256, 64],
                ple_table_bytes,
            )],
        );
        let mut weight_map = serde_json::Map::new();
        for (shard_name, hdr) in [(s1_name, &h1), (s2_name, &h2), (s3_name, &h3)] {
            for k in hdr.as_object().unwrap().keys() {
                weight_map.insert(k.clone(), Value::String(shard_name.to_string()));
            }
        }
        let idx_json = json!({
            "metadata": { "total_size": len1 + len2 + len3 },
            "weight_map": weight_map,
        })
        .to_string();
        std::fs::write(q4_dir.join("model.safetensors.index.json"), &idx_json).unwrap();

        let files = vec![
            RemoteRepoFile {
                path: s1_name.to_string(),
                size_bytes: len1,
            },
            RemoteRepoFile {
                path: s2_name.to_string(),
                size_bytes: len2,
            },
            RemoteRepoFile {
                path: s3_name.to_string(),
                size_bytes: len3,
            },
        ];
        let selected = hub::select_remote_header_shards(&q4_cfg, Some(&idx_json), &files);
        assert_eq!(selected, vec![s1_name, s2_name, s3_name]);

        let mut headers = HashMap::new();
        headers.insert(s1_name.to_string(), h1);
        headers.insert(s2_name.to_string(), h2);
        headers.insert(s3_name.to_string(), h3);
        let meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec("test/qwen4-multishard").unwrap(),
            config_json: q4_cfg.clone(),
            index_json: Some(idx_json),
            files,
            safetensors_headers: headers,
        };
        let local_q4 = ModelProfile::from_local_dir(&q4_dir).expect("local multishard qwen4");
        let remote_q4 = ModelProfile::from_remote_metadata(&meta).expect("remote multishard qwen4");
        assert_eq!(
            local_q4.disk_backed_weight_bytes, ple_table_bytes as u64,
            "ple_embedding.layer_multipliers must NOT be classified as PLE disk bytes"
        );
        assert_eq!(
            local_q4.disk_backed_weight_bytes,
            remote_q4.disk_backed_weight_bytes
        );
        assert_eq!(
            local_q4.non_expert_weight_bytes,
            remote_q4.non_expert_weight_bytes
        );
        assert_eq!(
            local_q4.routed_expert_weight_bytes,
            remote_q4.routed_expert_weight_bytes
        );
        assert_eq!(
            local_q4.resident_weight_bytes,
            remote_q4.resident_weight_bytes
        );
        assert_eq!(local_q4.moe_layer_specs, remote_q4.moe_layer_specs);

        // 2. Local cold-tier `expert-hotset.json` v2 probe on `q4_dir`:
        let weights_digest = qwen4::Qwen4Weights::open(&q4_dir)
            .unwrap()
            .weight_identity()
            .to_string();
        let cold_dir = base.join("cold_cache");
        let ns_dir = cold_dir.join("0123456789abcdef");
        std::fs::create_dir_all(&ns_dir).unwrap();
        let hotset = ExpertHotsetProfile {
            version: 2,
            weights_digest: weights_digest.clone(),
            num_layers: 1,
            num_experts: e,
            layers: vec![blocks::LayerHotset {
                layer: 0,
                hot_experts: vec![0, 1],
                sorted_mass: vec![0.99, 0.99, 0.01, 0.01],
            }],
        };
        hotset
            .save_atomic(&ns_dir.join(blocks::EXPERT_HOTSET_FILENAME))
            .unwrap();

        let probed = probe_local_expert_hotset(
            &q4_dir,
            &[],
            &local_q4,
            ExpertResidencyPolicy::Auto,
            Some(&cold_dir),
        )
        .expect("must load validated v2 expert-hotset.json from namespace subdir");
        assert_eq!(probed.weights_digest, weights_digest);
        assert!(
            probe_local_expert_hotset(
                &q4_dir,
                &[],
                &local_q4,
                ExpertResidencyPolicy::ForceResident,
                Some(&cold_dir),
            )
            .is_none(),
            "ForceResident must never load expert-hotset.json"
        );
        assert!(
            probe_local_expert_hotset(&q4_dir, &[], &local_q4, ExpertResidencyPolicy::Auto, None)
                .is_none(),
            "disabled cold_dir must not load expert-hotset.json"
        );

        let mut host_m5 = mock_host(64, true);
        host_m5.chip_name = "Apple M5 Max".to_string();
        let mut constraints = PlannerConstraints::default();
        constraints.apply_local_expert_hotset(&host_m5, &q4_dir, &[], &local_q4, Some(&cold_dir));
        assert!(constraints.hotset_profile.is_some());
        assert_eq!(constraints.hotset_knee_bandwidths, Some((546.0e9, 6.0e9)));

        // 2b. Multi-shard MiniCPM5 (`model-00001-of-00002` trunk + `model-00002-of-00002` experts):
        //     verify `select_remote_header_shards` fetches ALL active shards and 0-byte local-vs-remote parity.
        let m5_multi_dir = base.join("minicpm5_multishard");
        std::fs::create_dir_all(&m5_multi_dir).unwrap();
        let m5_multi_cfg = json!({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "hidden_size": h,
            "intermediate_size": inter,
            "moe_intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 65536,
            "vocab_size": 64,
            "n_routed_experts": e,
            "n_shared_experts": 0,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 0,
            "routed_scaling_factor": 1.0,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "use_gated_attention": true,
            "tie_word_embeddings": true,
            "quantization": { "group_size": 64, "bits": 4 }
        })
        .to_string();
        std::fs::write(m5_multi_dir.join("config.json"), &m5_multi_cfg).unwrap();
        let m5_s1 = "model-00001-of-00002.safetensors";
        let m5_s2 = "model-00002-of-00002.safetensors";
        let (m5_h1, m5_len1) = write_shard(
            &m5_multi_dir.join(m5_s1),
            vec![
                (
                    "model.embed_tokens.weight".to_string(),
                    "BF16",
                    vec![64, h],
                    64 * h * 2,
                ),
                ("model.norm.weight".to_string(), "BF16", vec![h], h * 2),
                (
                    "model.layers.0.input_layernorm.weight".to_string(),
                    "BF16",
                    vec![h],
                    h * 2,
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight".to_string(),
                    "BF16",
                    vec![h],
                    h * 2,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight".to_string(),
                    "BF16",
                    vec![4 * 32 * 2, h],
                    4 * 32 * 2 * h * 2,
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight".to_string(),
                    "BF16",
                    vec![2 * 32, h],
                    2 * 32 * h * 2,
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight".to_string(),
                    "BF16",
                    vec![2 * 32, h],
                    2 * 32 * h * 2,
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight".to_string(),
                    "BF16",
                    vec![h, 4 * 32],
                    h * 4 * 32 * 2,
                ),
                (
                    "model.layers.0.mlp.gate.weight".to_string(),
                    "BF16",
                    vec![e, h],
                    e * h * 2,
                ),
                (
                    "model.layers.0.mlp.gate.e_score_correction_bias".to_string(),
                    "F32",
                    vec![e],
                    e * 4,
                ),
            ],
        );
        let (m5_h2, m5_len2) = write_shard(
            &m5_multi_dir.join(m5_s2),
            vec![
                (
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.gate_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.gate_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.up_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.up_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.up_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.down_proj.weight".to_string(),
                    "U32",
                    vec![e, h, packed_cols],
                    w_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.down_proj.scales".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.down_proj.biases".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
            ],
        );
        let mut m5_wmap = serde_json::Map::new();
        for (sn, hdr) in [(m5_s1, &m5_h1), (m5_s2, &m5_h2)] {
            for k in hdr.as_object().unwrap().keys() {
                m5_wmap.insert(k.clone(), Value::String(sn.to_string()));
            }
        }
        let m5_idx_json = json!({
            "metadata": { "total_size": m5_len1 + m5_len2 },
            "weight_map": m5_wmap,
        })
        .to_string();
        std::fs::write(
            m5_multi_dir.join("model.safetensors.index.json"),
            &m5_idx_json,
        )
        .unwrap();
        let m5_files = vec![
            RemoteRepoFile {
                path: m5_s1.to_string(),
                size_bytes: m5_len1,
            },
            RemoteRepoFile {
                path: m5_s2.to_string(),
                size_bytes: m5_len2,
            },
        ];
        assert_eq!(
            hub::select_remote_header_shards(&m5_multi_cfg, Some(&m5_idx_json), &m5_files),
            vec![m5_s1, m5_s2]
        );
        let mut m5_multi_headers = HashMap::new();
        m5_multi_headers.insert(m5_s1.to_string(), m5_h1);
        m5_multi_headers.insert(m5_s2.to_string(), m5_h2);
        let m5_multi_meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec("test/minicpm5-multishard").unwrap(),
            config_json: m5_multi_cfg,
            index_json: Some(m5_idx_json),
            files: m5_files,
            safetensors_headers: m5_multi_headers,
        };
        let local_m5_multi = ModelProfile::from_local_dir(&m5_multi_dir).unwrap();
        let remote_m5_multi = ModelProfile::from_remote_metadata(&m5_multi_meta).unwrap();
        assert_eq!(
            local_m5_multi.non_expert_weight_bytes,
            remote_m5_multi.non_expert_weight_bytes
        );
        assert_eq!(
            local_m5_multi.routed_expert_weight_bytes,
            remote_m5_multi.routed_expert_weight_bytes
        );
        assert_eq!(
            local_m5_multi.resident_weight_bytes,
            remote_m5_multi.resident_weight_bytes
        );
        assert_eq!(
            local_m5_multi.moe_layer_specs,
            remote_m5_multi.moe_layer_specs
        );

        // 3. Intra-layer mixed quant bit-widths (`gate/up = Q4`, `down = Q8`) disable streaming
        //    cleanly in BOTH local and remote profiles for Qwen4 and MiniCPM5.
        let q4_mixed_dir = base.join("qwen4_mixed_quant");
        std::fs::create_dir_all(&q4_mixed_dir).unwrap();
        std::fs::write(q4_mixed_dir.join("config.json"), &q4_cfg).unwrap();
        let packed_q8 = (inter * 8) / 32;
        let w_q8_bytes = e * h * packed_q8 * 4;
        let (hm, lenm) = write_shard(
            &q4_mixed_dir.join("model.safetensors"),
            vec![
                (
                    "language_model.embed_tokens.weight".to_string(),
                    "BF16",
                    vec![64, h],
                    64 * h * 2,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.gate_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.gate_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.up_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.up_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.up_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.down_proj.weight".to_string(),
                    "U32",
                    vec![e, h, packed_q8],
                    w_q8_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.down_proj.scales".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
                (
                    "language_model.layers.0.mlp.switch_mlp.down_proj.biases".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
            ],
        );
        let mut mixed_headers = HashMap::new();
        mixed_headers.insert("model.safetensors".to_string(), hm);
        let mixed_meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec("test/qwen4-mixed").unwrap(),
            config_json: q4_cfg,
            index_json: None,
            files: vec![RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: lenm,
            }],
            safetensors_headers: mixed_headers,
        };
        let local_mixed_q4 = ModelProfile::from_local_dir(&q4_mixed_dir).unwrap();
        let remote_mixed_q4 = ModelProfile::from_remote_metadata(&mixed_meta).unwrap();
        for (label, prof) in [("local", &local_mixed_q4), ("remote", &remote_mixed_q4)] {
            assert_eq!(
                prof.non_expert_weight_bytes, None,
                "qwen4 {label} mixed quant"
            );
            assert_eq!(
                prof.routed_expert_weight_bytes, None,
                "qwen4 {label} mixed quant"
            );
            assert!(prof.moe_layer_specs.is_empty(), "qwen4 {label} mixed quant");
            let p = plan_runtime(&host_m5, prof, &PlannerConstraints::default());
            assert!(
                !p.expert_streaming_expected,
                "qwen4 {label} mixed quant must disable streaming"
            );
        }
        assert_eq!(
            local_mixed_q4.resident_weight_bytes,
            remote_mixed_q4.resident_weight_bytes
        );

        // MiniCPM5 intra-layer mixed quant (`gate/up = Q4`, `down = Q8`) local & remote:
        let m5_dir = base.join("minicpm5_mixed_quant");
        std::fs::create_dir_all(&m5_dir).unwrap();
        let m5_cfg = json!({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "hidden_size": h,
            "intermediate_size": inter,
            "moe_intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 65536,
            "vocab_size": 64,
            "n_routed_experts": e,
            "n_shared_experts": 0,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 0,
            "routed_scaling_factor": 1.0,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "use_gated_attention": true,
            "tie_word_embeddings": true,
            "quantization": { "group_size": 64, "bits": 4 },
            "quantization_config": {
                "group_size": 64,
                "bits": 4,
                "model.layers.0.mlp.switch_mlp.down_proj": { "group_size": 64, "bits": 8 }
            }
        })
        .to_string();
        std::fs::write(m5_dir.join("config.json"), &m5_cfg).unwrap();
        let (hm5, lenm5) = write_shard(
            &m5_dir.join("model.safetensors"),
            vec![
                (
                    "model.embed_tokens.weight".to_string(),
                    "BF16",
                    vec![64, h],
                    64 * h * 2,
                ),
                ("model.norm.weight".to_string(), "BF16", vec![h], h * 2),
                (
                    "model.layers.0.input_layernorm.weight".to_string(),
                    "BF16",
                    vec![h],
                    h * 2,
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight".to_string(),
                    "BF16",
                    vec![h],
                    h * 2,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight".to_string(),
                    "BF16",
                    vec![4 * 32 * 2, h],
                    4 * 32 * 2 * h * 2,
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight".to_string(),
                    "BF16",
                    vec![2 * 32, h],
                    2 * 32 * h * 2,
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight".to_string(),
                    "BF16",
                    vec![2 * 32, h],
                    2 * 32 * h * 2,
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight".to_string(),
                    "BF16",
                    vec![h, 4 * 32],
                    h * 4 * 32 * 2,
                ),
                (
                    "model.layers.0.mlp.gate.weight".to_string(),
                    "BF16",
                    vec![e, h],
                    e * h * 2,
                ),
                (
                    "model.layers.0.mlp.gate.e_score_correction_bias".to_string(),
                    "F32",
                    vec![e],
                    e * 4,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.gate_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.gate_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.up_proj.weight".to_string(),
                    "U32",
                    vec![e, inter, packed_cols],
                    w_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.up_proj.scales".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.up_proj.biases".to_string(),
                    "BF16",
                    vec![e, inter, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.down_proj.weight".to_string(),
                    "U32",
                    vec![e, h, packed_q8],
                    w_q8_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.down_proj.scales".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
                (
                    "model.layers.0.mlp.switch_mlp.down_proj.biases".to_string(),
                    "BF16",
                    vec![e, h, sb_cols],
                    sb_bytes,
                ),
            ],
        );
        let mut m5_headers = HashMap::new();
        m5_headers.insert("model.safetensors".to_string(), hm5);
        let m5_meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec("test/minicpm5-mixed").unwrap(),
            config_json: m5_cfg,
            index_json: None,
            files: vec![RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: lenm5,
            }],
            safetensors_headers: m5_headers,
        };
        let local_mixed_m5 = ModelProfile::from_local_dir(&m5_dir).unwrap();
        let remote_mixed_m5 = ModelProfile::from_remote_metadata(&m5_meta).unwrap();
        for (label, prof) in [("local", &local_mixed_m5), ("remote", &remote_mixed_m5)] {
            assert_eq!(
                prof.non_expert_weight_bytes, None,
                "minicpm5 {label} mixed quant"
            );
            assert_eq!(
                prof.routed_expert_weight_bytes, None,
                "minicpm5 {label} mixed quant"
            );
            assert!(
                prof.moe_layer_specs.is_empty(),
                "minicpm5 {label} mixed quant"
            );
            let p = plan_runtime(&host_m5, prof, &PlannerConstraints::default());
            assert!(
                !p.expert_streaming_expected,
                "minicpm5 {label} mixed quant must disable streaming"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn qwen35_27b_cached_gdn_snapshot_bytes_matches_state_layout_with_zero_residual() {
        let cfg_json = json!({
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "full_attention_interval": 4
            }
        });
        let raw_cfg = cfg_json.to_string();
        let dir = std::env::temp_dir().join(format!(
            "genie-planner-qwen35-gdn-exact-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), &raw_cfg).unwrap();
        // Minimal valid safetensors header so `from_local_dir` parses the profile.
        let hdr = br#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[0,512]}}"#;
        let mut st = Vec::new();
        st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st.extend_from_slice(hdr);
        st.resize(st.len() + 512, 0);
        std::fs::write(dir.join("model.safetensors"), &st).unwrap();

        let mut profile = ModelProfile::from_local_dir(&dir).unwrap();
        profile.resident_weight_bytes = 15 * GIB;
        let parsed = qwen3_5::config::Config::from_json(&raw_cfg).unwrap();

        let layout_int8 = qwen3_5::prefix::StateLayout::new_with_formats(
            &parsed.text,
            262_144,
            DEFAULT_PAGE_SIZE,
            KvFormat::Int8,
            CachedStateFormat::Int8,
        )
        .unwrap();
        let layout_exact = qwen3_5::prefix::StateLayout::new_with_formats(
            &parsed.text,
            262_144,
            DEFAULT_PAGE_SIZE,
            KvFormat::Bf16,
            CachedStateFormat::Exact,
        )
        .unwrap();

        assert_eq!(
            cached_gdn_snapshot_bytes(&profile, CachedStateFormat::Int8),
            layout_int8.snapshot_bytes() as u64,
            "planner Int8 GDN snapshot bytes must match StateLayout with 0-byte residual"
        );
        assert_eq!(
            cached_gdn_snapshot_bytes(&profile, CachedStateFormat::Exact),
            layout_exact.snapshot_bytes() as u64,
            "planner Exact GDN snapshot bytes must match StateLayout with 0-byte residual"
        );

        // Exercise the exact `one_prefix_kv + one_prefix_state` floor branch on a tight
        // 48 GiB host where `remaining / 3` (~4.8 GiB) is below one full 256K prefix (~8.17 GiB).
        let tight_host = mock_host(48, true);
        let hot_bytes = compute_prefix_cache_budget(
            &tight_host,
            &profile,
            profile.resident_weight_bytes,
            3_850_000_000, // ~3.58 GiB DFlash2 drafter
            KvFormat::Int8,
            CachedStateFormat::Int8,
            1,
            262_144,
            false,
            SpeculativeBudgetMode {
                disabled: false,
                native_mtp_active: false,
            },
            PlannerMode::Serve,
            131_072,
        );
        let one_full_prefix = (layout_int8.pages() as u64)
            .saturating_mul(layout_int8.page_bytes() as u64)
            .saturating_add(layout_int8.snapshot_bytes() as u64);
        assert_eq!(
            hot_bytes, one_full_prefix,
            "auto hot_bytes {hot_bytes} must hit the exact one-prefix floor ({one_full_prefix})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    pub(crate) mod gguf_test_fixtures {
        use std::fs::File;
        use std::io::Write;
        use std::path::{Path, PathBuf};

        pub(crate) const GGML_TYPE_F32: u32 = blocks::gguf::GgmlType::F32.as_u32();
        pub(crate) const GGML_TYPE_Q5_0: u32 = blocks::gguf::GgmlType::Q5_0.as_u32();
        pub(crate) const GGML_TYPE_Q2_K: u32 = blocks::gguf::GgmlType::Q2_K.as_u32();
        pub(crate) const GGML_TYPE_Q3_K: u32 = blocks::gguf::GgmlType::Q3_K.as_u32();
        pub(crate) const GGML_TYPE_Q4_K: u32 = blocks::gguf::GgmlType::Q4_K.as_u32();
        pub(crate) const GGML_TYPE_Q1_0: u32 = blocks::gguf::GgmlType::Q1_0.as_u32();
        pub(crate) const GGML_TYPE_Q6_K: u32 = blocks::gguf::GgmlType::Q6_K.as_u32();
        pub(crate) const GGML_TYPE_Q8_0: u32 = blocks::gguf::GgmlType::Q8_0.as_u32();
        pub(crate) const GGML_TYPE_IQ2_XXS: u32 = blocks::gguf::GgmlType::Iq2Xxs.as_u32();
        pub(crate) const GGML_TYPE_IQ2_XS: u32 = blocks::gguf::GgmlType::Iq2Xs.as_u32();
        pub(crate) const GGML_TYPE_IQ3_XXS: u32 = blocks::gguf::GgmlType::Iq3Xxs.as_u32();
        pub(crate) const GGML_TYPE_IQ1_S: u32 = blocks::gguf::GgmlType::Iq1S.as_u32();
        pub(crate) const GGML_TYPE_IQ4_NL: u32 = blocks::gguf::GgmlType::Iq4Nl.as_u32();
        pub(crate) const GGML_TYPE_IQ3_S: u32 = blocks::gguf::GgmlType::Iq3S.as_u32();
        #[allow(dead_code)]
        pub(crate) const GGML_TYPE_IQ4_XS: u32 = blocks::gguf::GgmlType::Iq4Xs.as_u32();
        pub(crate) const GGML_TYPE_IQ1_M: u32 = blocks::gguf::GgmlType::Iq1M.as_u32();
        pub(crate) const GGML_TYPE_BF16: u32 = blocks::gguf::GgmlType::Bf16.as_u32();
        pub(crate) const GGML_TYPE_MXFP4: u32 = blocks::gguf::GgmlType::Mxfp4.as_u32();
        pub(crate) const GGML_TYPE_Q2_0: u32 = blocks::gguf::GgmlType::Q2_0.as_u32();

        enum KvVal {
            U16(u16),
            U32(u32),
            I32(i32),
            F32(f32),
            Bool(bool),
            Str(String),
            ArrBool(Vec<bool>),
            ArrU32(Vec<u32>),
            ArrI32(Vec<i32>),
            ArrF32(Vec<f32>),
            ArrU64(Vec<u64>),
            ArrI64(Vec<i64>),
            ArrStr(Vec<String>),
        }

        struct TensorSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            byte_len: usize,
        }

        fn write_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn write_kv(buf: &mut Vec<u8>, key: &str, val: &KvVal) {
            write_str(buf, key);
            match val {
                KvVal::U16(v) => {
                    buf.extend_from_slice(&2u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::U32(v) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::I32(v) => {
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::F32(v) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::Bool(v) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                KvVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_str(buf, s);
                }
                KvVal::ArrBool(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.push(u8::from(*x));
                    }
                }
                KvVal::ArrU32(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::ArrI32(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::ArrF32(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::ArrU64(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&10u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::ArrI64(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&11u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvVal::ArrStr(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for s in v {
                        write_str(buf, s);
                    }
                }
            }
        }

        fn build_gguf_bytes(kvs: &[(&str, KvVal)], tensors: &[TensorSpec]) -> Vec<u8> {
            let alignment: usize = 32;
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for (k, v) in kvs {
                write_kv(&mut out, k, v);
            }

            let mut rel_offset = 0usize;
            let mut offsets = Vec::with_capacity(tensors.len());
            for t in tensors {
                let aligned = rel_offset.div_ceil(alignment) * alignment;
                offsets.push(aligned);
                rel_offset = aligned + t.byte_len;
            }

            for (t, &off) in tensors.iter().zip(offsets.iter()) {
                write_str(&mut out, &t.name);
                out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
                for &d in &t.dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&t.ggml_type.to_le_bytes());
                out.extend_from_slice(&(off as u64).to_le_bytes());
            }

            let data_start = out.len().div_ceil(alignment) * alignment;
            out.resize(data_start, 0);
            let mut cursor = 0usize;
            for (t, &off) in tensors.iter().zip(offsets.iter()) {
                if off > cursor {
                    out.resize(out.len() + (off - cursor), 0);
                    cursor = off;
                }
                out.resize(out.len() + t.byte_len, 0);
                cursor += t.byte_len;
            }
            out
        }

        fn write_gguf(path: &Path, kvs: &[(&str, KvVal)], tensors: &[TensorSpec]) {
            let bytes = build_gguf_bytes(kvs, tensors);
            let mut file = File::create(path).expect("create synthetic GGUF");
            file.write_all(&bytes).expect("write GGUF bytes");
            file.flush().unwrap();
        }

        fn deepseek41_base_kvs(
            split_no: Option<u16>,
            split_count: Option<u16>,
            split_tensors_count: Option<i32>,
        ) -> Vec<(&'static str, KvVal)> {
            let vocab = 32usize;
            let tokens: Vec<String> = (0..vocab).map(|i| format!("tok_{i}")).collect();
            let token_types = vec![1i32; vocab];
            let token_map: Vec<i32> = (0..vocab as i32).collect();
            let small_primes: [u64; 24] = [
                17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
                103, 107, 109, 113,
            ];
            let mut head_offsets = Vec::with_capacity(48);
            let mut head_vocab_sizes = Vec::with_capacity(48);
            let mut total_rows = 0u64;
            for _ in 0..2 {
                for &p in &small_primes {
                    head_offsets.push(total_rows);
                    head_vocab_sizes.push(p);
                    total_rows += p;
                }
            }

            let mut kvs = vec![
                ("general.architecture", KvVal::Str("deepseek41".to_owned())),
                ("general.alignment", KvVal::U32(32)),
            ];
            if let Some(no) = split_no {
                kvs.push(("split.no", KvVal::U16(no)));
            }
            if let Some(cnt) = split_count {
                kvs.push(("split.count", KvVal::U16(cnt)));
            }
            if let Some(tc) = split_tensors_count {
                kvs.push(("split.tensors.count", KvVal::I32(tc)));
            }
            kvs.extend([
                ("deepseek41.context_length", KvVal::U32(131_072)),
                ("deepseek41.embedding_length", KvVal::U32(256)),
                ("deepseek41.block_count", KvVal::U32(6)),
                ("deepseek41.feed_forward_length", KvVal::U32(0)),
                ("deepseek41.attention.head_count", KvVal::U32(8)),
                ("deepseek41.attention.head_count_kv", KvVal::U32(1)),
                ("deepseek41.attention.key_length", KvVal::U32(64)),
                ("deepseek41.attention.value_length", KvVal::U32(64)),
                (
                    "deepseek41.attention.layer_norm_rms_epsilon",
                    KvVal::F32(1e-20),
                ),
                ("deepseek41.attention.q_lora_rank", KvVal::U32(256)),
                ("deepseek41.attention.sliding_window", KvVal::U32(128)),
                ("deepseek41.attention.output_group_count", KvVal::U32(4)),
                ("deepseek41.attention.output_lora_rank", KvVal::U32(64)),
                (
                    "deepseek41.attention.compress_ratios",
                    KvVal::ArrU32(vec![0, 0, 2, 2, 1, 1]),
                ),
                (
                    "deepseek41.attention.compress_rope_freq_base",
                    KvVal::F32(100_000.0),
                ),
                (
                    "deepseek41.attention.kv_source_layers",
                    KvVal::ArrU32(vec![2, 4]),
                ),
                ("deepseek41.attention.indexer.head_count", KvVal::U32(4)),
                ("deepseek41.attention.indexer.key_length", KvVal::U32(32)),
                ("deepseek41.attention.indexer.top_k", KvVal::U32(16)),
                (
                    "deepseek41.attention.indexer.source_layers",
                    KvVal::ArrU32(vec![2, 4]),
                ),
                (
                    "deepseek41.attention.indexer.candidate_source_layer",
                    KvVal::I32(4),
                ),
                (
                    "deepseek41.attention.indexer.candidate_top_k_blocks",
                    KvVal::U32(8),
                ),
                (
                    "deepseek41.attention.indexer.candidate_block_size",
                    KvVal::U32(8),
                ),
                ("deepseek41.hyper_connection.count", KvVal::U32(4)),
                (
                    "deepseek41.hyper_connection.sinkhorn_iterations",
                    KvVal::U32(20),
                ),
                ("deepseek41.hyper_connection.epsilon", KvVal::F32(1e-6)),
                ("deepseek41.hash_layer_count", KvVal::U32(0)),
                ("deepseek41.expert_count", KvVal::U32(8)),
                ("deepseek41.expert_used_count", KvVal::U32(2)),
                ("deepseek41.expert_feed_forward_length", KvVal::U32(256)),
                ("deepseek41.expert_shared_count", KvVal::U32(1)),
                ("deepseek41.expert_gating_func", KvVal::U32(4)),
                ("deepseek41.expert_weights_norm", KvVal::Bool(true)),
                ("deepseek41.expert_weights_scale", KvVal::F32(1.5)),
                ("deepseek41.expert_group_count", KvVal::U32(2)),
                ("deepseek41.expert_group_used_count", KvVal::U32(1)),
                ("deepseek41.swiglu_clamp_exp", KvVal::F32(10.0)),
                ("deepseek41.swiglu_clamp_shexp", KvVal::F32(10.0)),
                ("deepseek41.rope.dimension_count", KvVal::U32(32)),
                ("deepseek41.rope.freq_base", KvVal::F32(10_000.0)),
                (
                    "deepseek41.rope.scaling.type",
                    KvVal::Str("yarn".to_owned()),
                ),
                ("deepseek41.rope.scaling.factor", KvVal::F32(4.0)),
                (
                    "deepseek41.rope.scaling.original_context_length",
                    KvVal::U32(128),
                ),
                ("deepseek41.rope.scaling.finetuned", KvVal::Bool(true)),
                ("deepseek41.rope.scaling.yarn_ext_factor", KvVal::F32(1.0)),
                ("deepseek41.rope.scaling.yarn_attn_factor", KvVal::F32(1.0)),
                ("deepseek41.rope.scaling.yarn_beta_fast", KvVal::F32(32.0)),
                ("deepseek41.rope.scaling.yarn_beta_slow", KvVal::F32(1.0)),
                ("deepseek41.ple.layers", KvVal::ArrU32(vec![1, 4])),
                ("deepseek41.ple.ngram_size", KvVal::U32(4)),
                ("deepseek41.ple.heads_per_ngram", KvVal::U32(8)),
                (
                    "deepseek41.embedding_length_per_layer_input",
                    KvVal::U32(256),
                ),
                (
                    "deepseek41.ple.layer_multipliers",
                    KvVal::ArrU64(vec![101, 211, 307, 401, 503, 601, 701, 809]),
                ),
                ("deepseek41.ple.head_offsets", KvVal::ArrU64(head_offsets)),
                (
                    "deepseek41.ple.head_vocab_sizes",
                    KvVal::ArrU64(head_vocab_sizes),
                ),
                ("deepseek41.engram.pad_token_id", KvVal::U32(0)),
                ("deepseek41.engram.token_map", KvVal::ArrI32(token_map)),
                ("tokenizer.ggml.model", KvVal::Str("gpt2".to_owned())),
                ("tokenizer.ggml.tokens", KvVal::ArrStr(tokens)),
                ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
                ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
                ("tokenizer.ggml.bos_token_id", KvVal::U32(0)),
                ("tokenizer.ggml.eos_token_id", KvVal::U32(1)),
            ]);
            kvs
        }

        fn make_tensor(name: &str, dims: &[u64], ggml_type: u32) -> TensorSpec {
            let ty = blocks::gguf::GgmlType::from_u32(ggml_type).unwrap();
            let byte_len = ty.tensor_bytes(dims).unwrap() as usize;
            TensorSpec {
                name: name.to_owned(),
                dims: dims.to_vec(),
                ggml_type,
                byte_len,
            }
        }

        /// Write a single-file synthetic `deepseek41` backbone GGUF shard.
        pub(crate) fn write_single_backbone(path: &Path, expert_type: u32) -> u64 {
            let kvs = deepseek41_base_kvs(None, None, None);
            let tensors = vec![
                make_tensor("token_embd.weight", &[256, 32], GGML_TYPE_Q8_0),
                make_tensor("blk.0.ffn_gate_exps.weight", &[256, 256, 8], expert_type),
            ];
            let bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            write_gguf(path, &kvs, &tensors);
            bytes
        }

        /// Write a 2-shard split synthetic `deepseek41` backbone (`<prefix>-00001-of-00002.gguf`
        /// and `<prefix>-00002-of-00002.gguf`) and return `(shard1_path, shard2_path, total_backbone_bytes)`.
        pub(crate) fn write_split_backbone(
            dir: &Path,
            prefix: &str,
            expert_type: u32,
        ) -> (PathBuf, PathBuf, u64) {
            std::fs::create_dir_all(dir).unwrap();
            let shard1_path = dir.join(format!("{prefix}-00001-of-00002.gguf"));
            let shard2_path = dir.join(format!("{prefix}-00002-of-00002.gguf"));
            let t1 = vec![make_tensor("token_embd.weight", &[256, 32], GGML_TYPE_Q8_0)];
            let t2 = vec![make_tensor(
                "blk.0.ffn_gate_exps.weight",
                &[256, 256, 8],
                expert_type,
            )];
            let kvs1 = deepseek41_base_kvs(Some(0), Some(2), Some(2));
            let kvs2 = vec![
                ("general.architecture", KvVal::Str("deepseek41".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                ("split.no", KvVal::U16(1)),
                ("split.count", KvVal::U16(2)),
                ("split.tensors.count", KvVal::I32(2)),
            ];
            write_gguf(&shard1_path, &kvs1, &t1);
            write_gguf(&shard2_path, &kvs2, &t2);
            let total_bytes: u64 = t1.iter().chain(t2.iter()).map(|t| t.byte_len as u64).sum();
            (shard1_path, shard2_path, total_bytes)
        }

        /// Write a standalone PLE-only GGUF file containing ONLY `per_layer_token_embd.weight`
        /// (`IQ4_NL`) with `num_rows` rows (`144` bytes per 256-dim row) and return its exact byte size.
        pub(crate) fn write_ple_shard(path: &Path, num_rows: u64) -> u64 {
            let kvs = vec![
                ("general.architecture", KvVal::Str("deepseek41".to_owned())),
                ("general.alignment", KvVal::U32(32)),
            ];
            let tensor = make_tensor(
                blocks::gguf::PLE_TENSOR_NAME,
                &[256, num_rows],
                GGML_TYPE_IQ4_NL,
            );
            let bytes = tensor.byte_len as u64;
            write_gguf(path, &kvs, &[tensor]);
            bytes
        }

        /// Write a synthetic `mmproj` GGUF file matching `blocks::gguf::inspect_mmproj_gguf`
        /// and return its exact tensor payload byte size (`GgufFile::tensor_bytes()`).
        pub(crate) fn write_mmproj(
            path: &Path,
            projector_type: &str,
            projection_dim: u32,
            matrix_type: u32,
            matrix_rows: u64,
        ) -> u64 {
            let kvs = vec![
                ("general.architecture", KvVal::Str("clip".to_owned())),
                ("general.type", KvVal::Str("mmproj".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                ("clip.projector_type", KvVal::Str(projector_type.to_owned())),
                ("clip.has_vision_encoder", KvVal::Bool(true)),
                ("clip.vision.embedding_length", KvVal::U32(64)),
                ("clip.vision.block_count", KvVal::U32(2)),
                ("clip.vision.attention.head_count", KvVal::U32(4)),
                ("clip.vision.feed_forward_length", KvVal::U32(128)),
                ("clip.vision.patch_size", KvVal::U32(14)),
                ("clip.vision.image_size", KvVal::U32(672)),
                ("clip.vision.image_min_pixels", KvVal::U32(295_936)),
                ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
                ("clip.vision.projector.scale_factor", KvVal::U32(3)),
                ("clip.vision.projection_dim", KvVal::U32(projection_dim)),
                ("clip.use_silu", KvVal::Bool(true)),
            ];
            let tensors = vec![
                make_tensor("v.blk.0.attn_qkv.weight", &[64, matrix_rows], matrix_type),
                make_tensor("v.post_ln.weight", &[64], GGML_TYPE_F32),
            ];
            let bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            write_gguf(path, &kvs, &tensors);
            bytes
        }

        /// Write a synthetic DSpark (`general.architecture = "dflash"`) GGUF file matching
        /// `blocks::gguf::inspect_dspark_gguf` and return its exact tensor payload byte size.
        pub(crate) fn write_dspark(
            path: &Path,
            embedding_length: u32,
            target_layers: &[u32],
            matrix_type: u32,
        ) -> u64 {
            let kvs = vec![
                ("general.architecture", KvVal::Str("dflash".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                ("dflash.embedding_length", KvVal::U32(embedding_length)),
                ("dflash.block_count", KvVal::U32(3)),
                ("dflash.block_size", KvVal::U32(5)),
                (
                    "dflash.target_layers",
                    KvVal::ArrU32(target_layers.to_vec()),
                ),
                ("dflash.hyper_connection.single_pass", KvVal::Bool(true)),
                ("dflash.expert_gating_func", KvVal::U32(4)),
            ];
            let tensors = vec![
                make_tensor(
                    "dflash.fc.weight",
                    &[u64::from(embedding_length) * 3, u64::from(embedding_length)],
                    matrix_type,
                ),
                make_tensor(
                    "dflash.hidden_norm.weight",
                    &[u64::from(embedding_length)],
                    GGML_TYPE_F32,
                ),
            ];
            let bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            write_gguf(path, &kvs, &tensors);
            bytes
        }

        fn qwen4exp_base_kvs(
            split_no: Option<u16>,
            split_count: Option<u16>,
            split_tensors_count: Option<i32>,
            context_length: u32,
            ple_rows_per_head: u64,
        ) -> Vec<(&'static str, KvVal)> {
            let head_vocab_sizes: Vec<u64> = (0..16).map(|_| ple_rows_per_head).collect();
            let mut head_offsets = Vec::with_capacity(16);
            let mut acc = 0u64;
            for &sz in &head_vocab_sizes {
                head_offsets.push(acc);
                acc += sz;
            }
            let mut kvs = vec![
                ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
                ("general.alignment", KvVal::U32(32)),
            ];
            if let Some(no) = split_no {
                kvs.push(("split.no", KvVal::U16(no)));
            }
            if let Some(cnt) = split_count {
                kvs.push(("split.count", KvVal::U16(cnt)));
            }
            if let Some(tc) = split_tensors_count {
                kvs.push(("split.tensors.count", KvVal::I32(tc)));
            }
            kvs.extend([
                ("qwen4exp.embedding_length", KvVal::U32(256)),
                ("qwen4exp.block_count", KvVal::U32(4)),
                ("qwen4exp.context_length", KvVal::U32(context_length)),
                ("qwen4exp.vocab_size", KvVal::U32(64)),
                ("qwen4exp.attention.head_count", KvVal::U32(4)),
                ("qwen4exp.attention.head_count_kv", KvVal::U32(2)),
                ("qwen4exp.attention.key_length", KvVal::U32(64)),
                (
                    "qwen4exp.attention.layer_norm_rms_epsilon",
                    KvVal::F32(1e-6),
                ),
                ("qwen4exp.full_attention_interval", KvVal::U32(4)),
                (
                    "qwen4exp.attention.recurrent_layers",
                    KvVal::ArrBool(vec![true, true, true, false]),
                ),
                (
                    "qwen4exp.attention.compress_ratios",
                    KvVal::ArrU32(vec![0, 0, 0, 4]),
                ),
                ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
                ("qwen4exp.ssm.inner_size", KvVal::U32(256)),
                ("qwen4exp.ssm.state_size", KvVal::U32(64)),
                ("qwen4exp.ssm.time_step_rank", KvVal::U32(4)),
                ("qwen4exp.ssm.group_count", KvVal::U32(2)),
                ("qwen4exp.attention.indexer.head_count", KvVal::U32(2)),
                ("qwen4exp.attention.indexer.key_length", KvVal::U32(64)),
                ("qwen4exp.attention.indexer.top_k", KvVal::U32(16)),
                ("qwen4exp.expert_count", KvVal::U32(8)),
                ("qwen4exp.expert_used_count", KvVal::U32(2)),
                ("qwen4exp.expert_feed_forward_length", KvVal::U32(256)),
                (
                    "qwen4exp.expert_shared_feed_forward_length",
                    KvVal::U32(256),
                ),
                ("qwen4exp.expert_weights_norm", KvVal::Bool(true)),
                ("qwen4exp.hyper_connection.count", KvVal::U32(4)),
                ("qwen4exp.hyper_connection.low_rank", KvVal::U32(64)),
                ("qwen4exp.rope.freq_base", KvVal::F32(10_000_000.0)),
                ("qwen4exp.rope.dimension_count", KvVal::U32(64)),
                (
                    "qwen4exp.rope.dimension_sections",
                    KvVal::ArrU32(vec![11, 11, 10, 0]),
                ),
                ("qwen4exp.ple.layers", KvVal::ArrU32(vec![1])),
                ("qwen4exp.ple.ngram_size", KvVal::U32(3)),
                ("qwen4exp.ple.heads_per_ngram", KvVal::U32(8)),
                ("qwen4exp.ple.conv_kernel", KvVal::U32(4)),
                ("qwen4exp.embedding_length_per_layer_input", KvVal::U32(160)),
                ("qwen4exp.ple.eos_token_id", KvVal::U32(1)),
                ("qwen4exp.ple.image_token_id", KvVal::U32(2)),
                ("tokenizer.ggml.eos_token_id", KvVal::U32(1)),
                (
                    "qwen4exp.ple.layer_multipliers",
                    KvVal::ArrI64(vec![111_111, 222_223, 333_335]),
                ),
                ("qwen4exp.ple.head_offsets", KvVal::ArrU64(head_offsets)),
                (
                    "qwen4exp.ple.head_vocab_sizes",
                    KvVal::ArrU64(head_vocab_sizes),
                ),
            ]);
            kvs
        }

        /// Build raw GGUF bytes for a synthetic 2-shard split-PLE `qwen4exp` checkpoint:
        /// Shard 1 holds backbone tensors (`token_embd`, `output`, and per-layer MoE
        /// `gate`/`up`/`down`), and Shard 2 holds ONLY `per_layer_token_embd.weight` (`IQ4_NL`).
        pub(crate) fn build_qwen4exp_split_ple_bytes(
            gate_up_type: u32,
            down_type: u32,
            ple_rows_per_head: u64,
        ) -> (Vec<u8>, Vec<u8>, u64, u64) {
            let mut t1 = vec![
                make_tensor("token_embd.weight", &[256, 64], GGML_TYPE_Q8_0),
                make_tensor("output.weight", &[256, 64], GGML_TYPE_Q6_K),
            ];
            for layer in 0..4 {
                t1.push(make_tensor(
                    &format!("blk.{layer}.ffn_down_exps.weight"),
                    &[256, 256, 8],
                    down_type,
                ));
                t1.push(make_tensor(
                    &format!("blk.{layer}.ffn_gate_exps.weight"),
                    &[256, 256, 8],
                    gate_up_type,
                ));
                t1.push(make_tensor(
                    &format!("blk.{layer}.ffn_up_exps.weight"),
                    &[256, 256, 8],
                    gate_up_type,
                ));
            }
            let total_tensors = (t1.len() + 1) as i32;
            let kvs1 = qwen4exp_base_kvs(
                Some(0),
                Some(2),
                Some(total_tensors),
                262_144,
                ple_rows_per_head,
            );
            let total_ple_rows = ple_rows_per_head * 16;
            let t2 = vec![make_tensor(
                blocks::gguf::PLE_TENSOR_NAME,
                &[160, total_ple_rows],
                GGML_TYPE_IQ4_NL,
            )];
            let kvs2 = vec![
                ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                ("split.no", KvVal::U16(1)),
                ("split.count", KvVal::U16(2)),
                ("split.tensors.count", KvVal::I32(total_tensors)),
            ];
            let backbone_bytes: u64 = t1.iter().map(|t| t.byte_len as u64).sum();
            let ple_bytes: u64 = t2.iter().map(|t| t.byte_len as u64).sum();
            let shard1_bytes = build_gguf_bytes(&kvs1, &t1);
            let shard2_bytes = build_gguf_bytes(&kvs2, &t2);
            (shard1_bytes, shard2_bytes, backbone_bytes, ple_bytes)
        }

        /// Write a synthetic 2-shard split-PLE `qwen4exp` checkpoint to `dir`
        /// (`<prefix>-00001-of-00002.gguf` + `<prefix>-00002-of-00002.gguf`) and return
        /// `(shard1_path, shard2_path, backbone_bytes, ple_bytes)`.
        pub(crate) fn write_qwen4exp_split_ple_backbone(
            dir: &Path,
            prefix: &str,
            gate_up_type: u32,
            down_type: u32,
        ) -> (PathBuf, PathBuf, u64, u64) {
            std::fs::create_dir_all(dir).unwrap();
            let (s1_bytes, s2_bytes, backbone_bytes, ple_bytes) =
                build_qwen4exp_split_ple_bytes(gate_up_type, down_type, 2_048);
            let shard1 = dir.join(format!("{prefix}-00001-of-00002.gguf"));
            let shard2 = dir.join(format!("{prefix}-00002-of-00002.gguf"));
            std::fs::write(&shard1, s1_bytes).unwrap();
            std::fs::write(&shard2, s2_bytes).unwrap();
            (shard1, shard2, backbone_bytes, ple_bytes)
        }

        /// Build raw GGUF bytes for a `qwen3vl_merger` `mmproj` file and return `(bytes, tensor_bytes)`.
        pub(crate) fn build_qwen4exp_mmproj_bytes(
            projection_dim: u32,
            matrix_type: u32,
            matrix_rows: u64,
        ) -> (Vec<u8>, u64) {
            let kvs = vec![
                ("general.architecture", KvVal::Str("clip".to_owned())),
                ("general.type", KvVal::Str("mmproj".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                (
                    "clip.projector_type",
                    KvVal::Str(qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE.to_owned()),
                ),
                ("clip.has_vision_encoder", KvVal::Bool(true)),
                ("clip.vision.embedding_length", KvVal::U32(64)),
                ("clip.vision.block_count", KvVal::U32(2)),
                ("clip.vision.attention.head_count", KvVal::U32(4)),
                ("clip.vision.feed_forward_length", KvVal::U32(128)),
                ("clip.vision.patch_size", KvVal::U32(16)),
                ("clip.vision.image_size", KvVal::U32(768)),
                ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.spatial_merge_size", KvVal::U32(2)),
                ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
                ("clip.vision.projection_dim", KvVal::U32(projection_dim)),
            ];
            let tensors = vec![
                make_tensor("v.blk.0.attn_qkv.weight", &[64, matrix_rows], matrix_type),
                make_tensor("v.position_embd.weight", &[64, 16], GGML_TYPE_F32),
                make_tensor("v.post_ln.weight", &[64], GGML_TYPE_F32),
            ];
            let tensor_bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            (build_gguf_bytes(&kvs, &tensors), tensor_bytes)
        }

        /// Write a `qwen3vl_merger` `mmproj` GGUF file and return its exact tensor bytes.
        pub(crate) fn write_qwen4exp_mmproj(
            path: &Path,
            projection_dim: u32,
            matrix_type: u32,
            matrix_rows: u64,
        ) -> u64 {
            let (bytes, tensor_bytes) =
                build_qwen4exp_mmproj_bytes(projection_dim, matrix_type, matrix_rows);
            std::fs::write(path, bytes).unwrap();
            tensor_bytes
        }

        /// Write a standalone `qwen4exp` PLE-only GGUF shard (`per_layer_token_embd.weight`) with an arbitrary `ggml_type`.
        pub(crate) fn write_qwen4exp_ple_shard_with_type(
            path: &Path,
            total_rows: u64,
            ggml_type: u32,
        ) -> u64 {
            let kvs = vec![
                ("general.architecture", KvVal::Str("qwen4exp".to_owned())),
                ("general.alignment", KvVal::U32(32)),
            ];
            let tensor = make_tensor(blocks::gguf::PLE_TENSOR_NAME, &[160, total_rows], ggml_type);
            let bytes = tensor.byte_len as u64;
            write_gguf(path, &kvs, &[tensor]);
            bytes
        }

        /// Write a standalone `qwen4exp` PLE-only GGUF shard (`per_layer_token_embd.weight`, `IQ4_NL`, `160` dim).
        pub(crate) fn write_qwen4exp_ple_shard(path: &Path, total_rows: u64) -> u64 {
            write_qwen4exp_ple_shard_with_type(path, total_rows, GGML_TYPE_IQ4_NL)
        }

        /// Build raw bytes for a minimal valid `hy_v4_flash` GGUF backbone (`4` layers: 1 dense + 3 MoE).
        pub(crate) fn build_hy4_flash_gguf_bytes(
            expert_type: u32,
            dense_type: u32,
        ) -> (Vec<u8>, u64, u64) {
            let kvs = vec![
                (
                    "general.architecture",
                    KvVal::Str(hy4_flash::HY4_GGUF_ARCHITECTURE.to_owned()),
                ),
                ("general.alignment", KvVal::U32(32)),
                ("hy_v4_flash.context_length", KvVal::U32(262_144)),
                ("hy_v4_flash.embedding_length", KvVal::U32(256)),
                ("hy_v4_flash.block_count", KvVal::U32(4)),
                ("hy_v4_flash.leading_dense_block_count", KvVal::U32(1)),
                ("hy_v4_flash.feed_forward_length", KvVal::U32(512)),
                ("hy_v4_flash.expert_feed_forward_length", KvVal::U32(256)),
                ("hy_v4_flash.expert_latent_length", KvVal::U32(256)),
                ("hy_v4_flash.expert_count", KvVal::U32(8)),
                ("hy_v4_flash.expert_used_count", KvVal::U32(2)),
                ("hy_v4_flash.expert_shared_count", KvVal::U32(1)),
                (
                    "hy_v4_flash.expert_shared_feed_forward_length",
                    KvVal::U32(256),
                ),
                (
                    "hy_v4_flash.attention.sliding_window_pattern",
                    KvVal::ArrBool(vec![true, false, true, false]),
                ),
                (
                    "hy_v4_flash.attention.head_count",
                    KvVal::ArrU32(vec![4, 4, 4, 4]),
                ),
                (
                    "hy_v4_flash.attention.head_count_kv",
                    KvVal::ArrU32(vec![1, 1, 1, 1]),
                ),
                ("hy_v4_flash.rope.dimension_count", KvVal::U32(64)),
                ("hy_v4_flash.attention.key_length_mla", KvVal::U32(128)),
                ("hy_v4_flash.attention.value_length_mla", KvVal::U32(128)),
                ("hy_v4_flash.attention.q_lora_rank", KvVal::U32(128)),
                ("hy_v4_flash.attention.kv_lora_rank", KvVal::U32(64)),
                (
                    "hy_v4_flash.attention.layer_norm_rms_epsilon",
                    KvVal::F32(1e-5),
                ),
                ("hy_v4_flash.attention.sliding_window", KvVal::U32(2048)),
                ("hy_v4_flash.attention.indexer.head_size", KvVal::U32(128)),
                ("hy_v4_flash.attention.indexer.n_head", KvVal::U32(4)),
                ("hy_v4_flash.attention.indexer.top_k", KvVal::U32(128)),
                ("hy_v4_flash.attention.indexer.kpool", KvVal::U32(4)),
                ("hy_v4_flash.rope.freq_base", KvVal::F32(10_000_000.0)),
                ("hy_v4_flash.hyper_connection.n_streams", KvVal::U32(2)),
                ("hy_v4_flash.vocab_size", KvVal::U32(1024)),
            ];
            let mut tensors = vec![
                make_tensor("token_embd.weight", &[256, 1024], dense_type),
                make_tensor("output_norm.weight", &[256], GGML_TYPE_F32),
                make_tensor("blk.0.attn_norm.weight", &[256], GGML_TYPE_F32),
                make_tensor("blk.0.attn_q.weight", &[256, 256], dense_type),
            ];
            let mut routed_bytes = 0u64;
            for layer in 1..4 {
                for suffix in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                    let t = make_tensor(
                        &format!("blk.{layer}.{suffix}.weight"),
                        &[256, 256, 8],
                        expert_type,
                    );
                    routed_bytes += t.byte_len as u64;
                    tensors.push(t);
                }
            }
            let total_bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            (build_gguf_bytes(&kvs, &tensors), total_bytes, routed_bytes)
        }

        /// Build raw bytes for a standalone `hy_v4_flash` BF16 Engram GGUF shard (`per_layer_token_embd.weight`).
        pub(crate) fn build_hy4_engram_bf16_bytes(total_rows: u64) -> (Vec<u8>, u64) {
            let kvs = vec![
                (
                    "general.architecture",
                    KvVal::Str(hy4_flash::HY4_GGUF_ARCHITECTURE.to_owned()),
                ),
                ("general.alignment", KvVal::U32(32)),
            ];
            let t = make_tensor(
                blocks::gguf::PLE_TENSOR_NAME,
                &[96, total_rows],
                GGML_TYPE_BF16,
            );
            let bytes = t.byte_len as u64;
            (build_gguf_bytes(&kvs, &[t]), bytes)
        }

        /// Build raw bytes for a valid `DFly2.1` (`hy_v4_next_dfly`) speculative drafter GGUF file.
        pub(crate) fn build_hy4_dfly_bytes(hidden_size: u32, weight_type: u32) -> Vec<u8> {
            let kvs = vec![
                (
                    "general.architecture",
                    KvVal::Str(hy4_flash::HY4_DFLY_GGUF_ARCHITECTURE.to_owned()),
                ),
                ("general.alignment", KvVal::U32(32)),
                ("hy_v4_next_dfly.schema_version", KvVal::U32(2)),
                (
                    "hy_v4_next_dfly.mtp_fusion",
                    KvVal::Str("fuse012".to_owned()),
                ),
                (
                    "hy_v4_next_dfly.rope_layout",
                    KvVal::Str("norm_adjacent".to_owned()),
                ),
                ("hy_v4_next_dfly.has_confidence_head", KvVal::Bool(true)),
                ("hy_v4_next_dfly.attention.causal", KvVal::Bool(true)),
                ("hy_v4_next_dfly.attention.head_count_kv", KvVal::U32(1)),
                ("hy_v4_next_dfly.block_size", KvVal::U32(8)),
                ("hy_v4_next_dfly.block_count", KvVal::U32(2)),
                ("hy_v4_next_dfly.logit_correction_rank", KvVal::U32(128)),
                ("hy_v4_next_dfly.context_length", KvVal::U32(262_144)),
                ("hy_v4_next_dfly.embedding_length", KvVal::U32(hidden_size)),
                ("hy_v4_next_dfly.feed_forward_length", KvVal::U32(512)),
                ("hy_v4_next_dfly.attention.head_count", KvVal::U32(4)),
                ("hy_v4_next_dfly.attention.q_lora_rank", KvVal::U32(128)),
                ("hy_v4_next_dfly.attention.kv_lora_rank", KvVal::U32(64)),
                ("hy_v4_next_dfly.rope.dimension_count", KvVal::U32(64)),
                ("hy_v4_next_dfly.attention.key_length_mla", KvVal::U32(128)),
                (
                    "hy_v4_next_dfly.attention.value_length_mla",
                    KvVal::U32(128),
                ),
                (
                    "hy_v4_next_dfly.attention.layer_norm_rms_epsilon",
                    KvVal::F32(1e-5),
                ),
                ("hy_v4_next_dfly.rope.freq_base", KvVal::F32(10_000_000.0)),
                (
                    "hy_v4_next_dfly.source_mrope_sections",
                    KvVal::ArrU32(vec![12, 10, 10]),
                ),
                (
                    "hy_v4_next_dfly.target_kv_layers",
                    KvVal::ArrU32(vec![1, 3]),
                ),
                (
                    "hy_v4_next_dfly.target_index_layers",
                    KvVal::ArrU32(vec![1, 3]),
                ),
                ("hy_v4_next_dfly.target_index_top_k", KvVal::U32(128)),
                ("hy_v4_next_dfly.indexer.kpool", KvVal::U32(4)),
                ("hy_v4_next_dfly.indexer.head_size", KvVal::U32(128)),
                ("hy_v4_next_dfly.indexer.n_head", KvVal::U32(4)),
                ("hy_v4_next_dfly.mask_token_id", KvVal::U32(10)),
                ("hy_v4_next_dfly.vocab_size", KvVal::U32(1024)),
            ];
            let h = u64::from(hidden_size);
            let tensors = vec![make_tensor("blk.0.attn_q.weight", &[h, h], weight_type)];
            build_gguf_bytes(&kvs, &tensors)
        }

        /// Build raw bytes for a minimal valid `nemochonk` GGUF backbone (`4` layers, 2-matrix MoE on layers 2..4).
        pub(crate) fn build_nemochonk_gguf_bytes(
            up_type: u32,
            down_type: u32,
            dense_type: u32,
        ) -> (Vec<u8>, u64, u64) {
            let kvs = vec![
                (
                    "general.architecture",
                    KvVal::Str(mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE.to_owned()),
                ),
                ("general.alignment", KvVal::U32(32)),
                ("nemochonk.block_count", KvVal::U32(4)),
                ("nemochonk.context_length", KvVal::U32(262_144)),
                ("nemochonk.embedding_length", KvVal::U32(256)),
                ("nemochonk.vocab_size", KvVal::U32(1024)),
                ("nemochonk.hyper_connection.count", KvVal::U32(3)),
                (
                    "nemochonk.attention.layer_norm_rms_epsilon",
                    KvVal::F32(1e-5),
                ),
                ("nemochonk.attention.head_count", KvVal::U32(4)),
                (
                    "nemochonk.attention.head_count_kv",
                    KvVal::ArrU32(vec![0, 0, 1, 0]),
                ),
                ("nemochonk.attention.key_length", KvVal::U32(64)),
                ("nemochonk.attention.value_length", KvVal::U32(64)),
                ("nemochonk.attention.indexer.head_count", KvVal::U32(4)),
                ("nemochonk.attention.indexer.key_length", KvVal::U32(64)),
                ("nemochonk.attention.indexer.top_k", KvVal::U32(128)),
                ("nemochonk.ssm.conv_kernel", KvVal::U32(4)),
                ("nemochonk.ssm.group_count", KvVal::U32(4)),
                ("nemochonk.ssm.time_step_rank", KvVal::U32(4)),
                ("nemochonk.ssm.state_size", KvVal::U32(32)),
                ("nemochonk.ssm.inner_size", KvVal::U32(128)),
                (
                    "nemochonk.feed_forward_length",
                    KvVal::ArrU32(vec![512, 0, 0, 0]),
                ),
                (
                    "nemochonk.expert_feed_forward_length",
                    KvVal::ArrU32(vec![0, 0, 256, 256]),
                ),
                ("nemochonk.expert_count", KvVal::U32(8)),
                ("nemochonk.expert_used_count", KvVal::U32(2)),
                ("nemochonk.expert_shared_count", KvVal::U32(1)),
                ("nemochonk.moe_latent_size", KvVal::U32(256)),
                ("nemochonk.expert_weights_scale", KvVal::F32(1.0)),
                ("nemochonk.expert_weights_norm", KvVal::Bool(true)),
                ("nemochonk.expert_gating_func", KvVal::U32(2)),
                (
                    "nemochonk.router_bias_space",
                    KvVal::Str("score".to_owned()),
                ),
            ];
            let mut tensors = vec![
                make_tensor("token_embd.weight", &[256, 1024], dense_type),
                make_tensor("output_norm.weight", &[256], GGML_TYPE_F32),
                make_tensor("blk.0.attn_norm.weight", &[256], GGML_TYPE_F32),
                make_tensor("blk.0.attn_q.weight", &[256, 256], dense_type),
                make_tensor("blk.0.attn_v.weight", &[256, 384], dense_type),
                make_tensor("blk.0.attn_k.weight", &[256, 384], dense_type),
                make_tensor("blk.0.ssm_beta.weight", &[256, 12], dense_type),
                make_tensor("blk.0.ssm_conv1d.weight", &[4, 896], GGML_TYPE_F32),
            ];
            let mut routed_bytes = 0u64;
            for layer in 2..4 {
                let up = make_tensor(
                    &format!("blk.{layer}.ffn_up_exps.weight"),
                    &[256, 256, 8],
                    up_type,
                );
                let down = make_tensor(
                    &format!("blk.{layer}.ffn_down_exps.weight"),
                    &[256, 256, 8],
                    down_type,
                );
                routed_bytes += (up.byte_len + down.byte_len) as u64;
                tensors.push(up);
                tensors.push(down);
            }
            let total_bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            (build_gguf_bytes(&kvs, &tensors), total_bytes, routed_bytes)
        }

        /// Build raw bytes for a minimal valid `muse-glimmer` dense GGUF backbone (`4` layers: 3 SWA + 1 global NoPE).
        pub(crate) fn build_muse_glimmer_gguf_bytes(dense_type: u32) -> (Vec<u8>, u64) {
            let kvs = vec![
                (
                    "general.architecture",
                    KvVal::Str(muse_glimmer::GGUF_ARCHITECTURE.to_owned()),
                ),
                ("general.alignment", KvVal::U32(32)),
                ("muse-glimmer.block_count", KvVal::U32(4)),
                ("muse-glimmer.embedding_length", KvVal::U32(256)),
                ("muse-glimmer.feed_forward_length", KvVal::U32(512)),
                ("muse-glimmer.attention.head_count", KvVal::U32(4)),
                ("muse-glimmer.attention.head_count_kv", KvVal::U32(2)),
                ("muse-glimmer.attention.key_length", KvVal::U32(64)),
                ("muse-glimmer.attention.value_length", KvVal::U32(64)),
                ("muse-glimmer.attention.sliding_window", KvVal::U32(2048)),
                (
                    "muse-glimmer.attention.sliding_window_pattern",
                    KvVal::ArrBool(vec![true, true, true, false]),
                ),
                ("muse-glimmer.context_length", KvVal::U32(262_144)),
                ("muse-glimmer.rope.freq_base_swa", KvVal::F32(10_000.0)),
                (
                    "muse-glimmer.attention.layer_norm_rms_epsilon",
                    KvVal::F32(1e-5),
                ),
                ("muse-glimmer.logit_scale", KvVal::F32(0.0625)),
                ("muse-glimmer.final_logit_softcapping", KvVal::F32(20.0)),
                ("muse-glimmer.vocab_size", KvVal::U32(1024)),
            ];
            let tensors = vec![
                make_tensor("token_embd.weight", &[256, 1024], dense_type),
                make_tensor("blk.0.attn_q.weight", &[256, 256], dense_type),
                make_tensor("output.weight", &[256, 1024], dense_type),
            ];
            let total_bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            (build_gguf_bytes(&kvs, &tensors), total_bytes)
        }

        /// Build raw bytes for an `mmproj` GGUF with configurable projector key
        /// (`"clip.projector_type"` or `"clip.vision.projector_type"`).
        pub(crate) fn build_mmproj_with_key_bytes(
            projector_key: &'static str,
            projector_type: &str,
            projection_dim: u32,
            weight_type: u32,
        ) -> (Vec<u8>, u64) {
            let mut kvs = vec![
                ("general.architecture", KvVal::Str("clip".to_owned())),
                ("general.type", KvVal::Str("mmproj".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                (projector_key, KvVal::Str(projector_type.to_owned())),
                ("clip.has_vision_encoder", KvVal::Bool(true)),
                ("clip.vision.embedding_length", KvVal::U32(64)),
                ("clip.vision.block_count", KvVal::U32(2)),
                ("clip.vision.attention.head_count", KvVal::U32(4)),
                ("clip.vision.feed_forward_length", KvVal::U32(128)),
                ("clip.vision.patch_size", KvVal::U32(14)),
                ("clip.vision.image_size", KvVal::U32(224)),
                ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
                ("clip.vision.spatial_merge_size", KvVal::U32(2)),
                ("clip.vision.projection_dim", KvVal::U32(projection_dim)),
            ];
            if projector_type == mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE {
                kvs.push(("clip.use_silu", KvVal::Bool(true)));
            } else {
                kvs.push(("clip.use_gelu", KvVal::Bool(true)));
            }
            let mut tensors = vec![
                make_tensor("v.blk.0.attn_qkv.weight", &[64, 256], weight_type),
                make_tensor("v.post_ln.weight", &[64], GGML_TYPE_F32),
            ];
            if projector_type == muse_glimmer::GGUF_VISION_PROJECTOR_TYPE {
                tensors.push(make_tensor(
                    "v.patch_embd.weight",
                    &[14, 14, 3, 64],
                    GGML_TYPE_F32,
                ));
                tensors.push(make_tensor(
                    "v.patch_embd.weight.1",
                    &[14, 14, 3, 64],
                    GGML_TYPE_F32,
                ));
                tensors.push(make_tensor(
                    "v.position_embd.weight",
                    &[64, 16],
                    GGML_TYPE_F32,
                ));
                tensors.push(make_tensor("mm.0.weight", &[256, 64], weight_type));
                tensors.push(make_tensor("mm.1.weight", &[64, 64], weight_type));
                tensors.push(make_tensor(
                    "mm.2.weight",
                    &[64, u64::from(projection_dim)],
                    weight_type,
                ));
            }
            let tensor_bytes: u64 = tensors.iter().map(|t| t.byte_len as u64).sum();
            (build_gguf_bytes(&kvs, &tensors), tensor_bytes)
        }

        /// Build raw bytes for a single-shard `deepseek41` backbone, standalone PLE, and `deepseek41v` `mmproj`.
        pub(crate) fn build_deepseek41_remote_fixture_bytes(
            expert_type: u32,
        ) -> (Vec<u8>, Vec<u8>, Vec<u8>, u64, u64, u64) {
            let bb_kvs = deepseek41_base_kvs(None, None, None);
            let bb_tensors = vec![
                make_tensor("token_embd.weight", &[256, 32], GGML_TYPE_Q8_0),
                make_tensor("blk.0.ffn_gate_exps.weight", &[256, 256, 8], expert_type),
            ];
            let bb_tensor_bytes: u64 = bb_tensors.iter().map(|t| t.byte_len as u64).sum();
            let bb_bytes = build_gguf_bytes(&bb_kvs, &bb_tensors);

            let ple_kvs = vec![
                ("general.architecture", KvVal::Str("deepseek41".to_owned())),
                ("general.alignment", KvVal::U32(32)),
            ];
            let ple_tensor = make_tensor(
                blocks::gguf::PLE_TENSOR_NAME,
                &[256, 16_384],
                GGML_TYPE_IQ4_NL,
            );
            let ple_tensor_bytes = ple_tensor.byte_len as u64;
            let ple_bytes = build_gguf_bytes(&ple_kvs, &[ple_tensor]);

            let mm_kvs = vec![
                ("general.architecture", KvVal::Str("clip".to_owned())),
                ("general.type", KvVal::Str("mmproj".to_owned())),
                ("general.alignment", KvVal::U32(32)),
                (
                    "clip.projector_type",
                    KvVal::Str(deepseek_v4_flash::VISION_PROJECTOR_TYPE.to_owned()),
                ),
                ("clip.has_vision_encoder", KvVal::Bool(true)),
                ("clip.vision.embedding_length", KvVal::U32(64)),
                ("clip.vision.block_count", KvVal::U32(2)),
                ("clip.vision.attention.head_count", KvVal::U32(4)),
                ("clip.vision.feed_forward_length", KvVal::U32(128)),
                ("clip.vision.patch_size", KvVal::U32(14)),
                ("clip.vision.image_size", KvVal::U32(672)),
                ("clip.vision.image_min_pixels", KvVal::U32(295_936)),
                ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
                ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
                ("clip.vision.projector.scale_factor", KvVal::U32(3)),
                ("clip.vision.projection_dim", KvVal::U32(256)),
                ("clip.use_silu", KvVal::Bool(true)),
            ];
            let mm_tensors = vec![
                make_tensor("v.blk.0.attn_qkv.weight", &[64, 256], GGML_TYPE_BF16),
                make_tensor("v.post_ln.weight", &[64], GGML_TYPE_F32),
            ];
            let mm_tensor_bytes: u64 = mm_tensors.iter().map(|t| t.byte_len as u64).sum();
            let mm_bytes = build_gguf_bytes(&mm_kvs, &mm_tensors);

            (
                bb_bytes,
                ple_bytes,
                mm_bytes,
                bb_tensor_bytes,
                ple_tensor_bytes,
                mm_tensor_bytes,
            )
        }
    }

    #[test]
    fn deepseek_v4_flash_plan_reads_gguf_without_config_json_and_excludes_nvme_engram() {
        let dir =
            std::env::temp_dir().join(format!("genie-planner-dsv4-gguf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (shard1, _shard2, expected_backbone_bytes) = gguf_test_fixtures::write_split_backbone(
            &dir,
            "DeepSeek-V4.1-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        // Deliberately write a huge 32,768-row (`~4.7 MiB`) external NVMe PLE shard
        // compared to the tiny backbone so any leakage into GPU UMA is unmistakable.
        let ple_path = dir.join("Engram-IQ4_NL.gguf");
        let expected_engram_bytes = gguf_test_fixtures::write_ple_shard(&ple_path, 32_768);
        assert!(
            expected_engram_bytes > expected_backbone_bytes * 10,
            "PLE shard must dwarf backbone in fixture"
        );
        assert!(!dir.join("config.json").exists());

        // Inspect directly via shard-1 `.gguf` (auto-discovers shard-2 + sibling PLE).
        let profile = ModelProfile::from_local_path(&shard1, &[])
            .expect("planner reads GGUF directly without config.json");
        assert_eq!(profile.architecture, ModelArchitecture::DeepSeekV4Flash);
        assert_eq!(profile.quant_label, "IQ1_M");
        assert_eq!(profile.resident_weight_bytes, expected_backbone_bytes);
        assert_eq!(profile.disk_backed_weight_bytes, expected_engram_bytes);
        assert_eq!(profile.disk_backed_label, Some("Engram (NVMe IQ4_NL)"));

        // Verify parity against `DeepSeekV4FlashConfig` helpers.
        let shards = deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(&shard1, &[])
            .expect("open shard set");
        let cfg = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards)
            .expect("parse deepseek41 config");
        assert_eq!(
            profile.resident_weight_bytes,
            deepseek_v4_flash::DeepSeekV4FlashConfig::backbone_weight_bytes(&shards)
        );
        assert_eq!(
            profile.disk_backed_weight_bytes,
            deepseek_v4_flash::DeepSeekV4FlashConfig::engram_nvme_bytes(&shards)
        );

        let host = mock_host(64, false);
        let plan = plan_runtime(&host, &profile, &PlannerConstraints::default());
        assert_eq!(
            plan.effective_weight_bytes, expected_backbone_bytes,
            "GPU UMA weight budget MUST exclude external NVMe per_layer_token_embd.weight bytes"
        );
        let expected_session_bytes =
            cfg.session_state_bytes(plan.context, deepseek_v4_flash::DEFAULT_SWA_CHUNK_HEADROOM);
        assert_eq!(
            profile.session_state_bytes_per_lane(plan.context, plan.kv_format),
            expected_session_bytes
        );

        let report = format_plan_report(&plan, &format!("--model {}", shard1.display()));
        assert!(report.contains("deepseek41"), "report:\n{report}");
        assert!(report.contains("IQ1_M"), "report:\n{report}");
        assert!(report.contains("session-state"), "report:\n{report}");
        assert!(report.contains("engram (NVMe)"), "report:\n{report}");
        assert!(
            report.contains("excluded from GPU UMA"),
            "report:\n{report}"
        );

        let json_val: Value = serde_json::from_str(&format_plan_json(&plan)).unwrap();
        assert_eq!(
            json_val["model"]["resident_weight_bytes"].as_u64(),
            Some(expected_backbone_bytes)
        );
        assert_eq!(
            json_val["model"]["engram_nvme_bytes"].as_u64(),
            Some(expected_engram_bytes)
        );
        assert_eq!(
            json_val["recommended"]["session_state_bytes"].as_u64(),
            Some(expected_session_bytes)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_flash_plan_parent_root_ple_and_explicit_override() {
        let root = std::env::temp_dir().join(format!(
            "genie-planner-dsv4-parent-ple-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let build_dir = root.join("IQ1_M");
        let custom_dir = root.join("custom");
        std::fs::create_dir_all(&build_dir).unwrap();
        std::fs::create_dir_all(&custom_dir).unwrap();

        let (shard1, _shard2, backbone_bytes) = gguf_test_fixtures::write_split_backbone(
            &build_dir,
            "DeepSeek-V4.1-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        let parent_ple = root.join("Engram-IQ4_NL.gguf");
        let parent_ple_bytes = gguf_test_fixtures::write_ple_shard(&parent_ple, 4_096);
        let override_ple = custom_dir.join("Custom-Engram-IQ4_NL.gguf");
        let override_ple_bytes = gguf_test_fixtures::write_ple_shard(&override_ple, 8_192);

        // Directory auto-resolve finds parent-root PLE shard.
        let auto_profile = ModelProfile::from_local_path(&build_dir, &[])
            .expect("single-build dir auto-resolves backbone + parent PLE");
        assert_eq!(auto_profile.resident_weight_bytes, backbone_bytes);
        assert_eq!(auto_profile.disk_backed_weight_bytes, parent_ple_bytes);

        // Explicit `--ple` / `--gguf-shard` overrides parent-root PLE auto-discovery.
        let override_profile = ModelProfile::from_local_path(&shard1, &[override_ple])
            .expect("explicit extra_gguf_shards overrides auto-discovered PLE");
        assert_eq!(override_profile.resident_weight_bytes, backbone_bytes);
        assert_eq!(
            override_profile.disk_backed_weight_bytes,
            override_ple_bytes
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn deepseek_v4_flash_plan_multi_build_dir_fails_fast_with_candidate_list() {
        let dir = std::env::temp_dir().join(format!(
            "genie-planner-dsv4-ambiguous-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let iq1 = dir.join("DeepSeek-V4.1-IQ1_M.gguf");
        let iq2 = dir.join("DeepSeek-V4.1-IQ2_XXS.gguf");
        gguf_test_fixtures::write_single_backbone(&iq1, gguf_test_fixtures::GGML_TYPE_IQ1_M);
        gguf_test_fixtures::write_single_backbone(&iq2, gguf_test_fixtures::GGML_TYPE_IQ2_XXS);

        let err = ModelProfile::from_local_path(&dir, &[])
            .expect_err("multi-build GGUF dir must fail fast");
        assert!(err.contains("multiple GGUF backbone builds"), "err: {err}");
        assert!(err.contains("DeepSeek-V4.1-IQ1_M.gguf"), "err: {err}");
        assert!(err.contains("DeepSeek-V4.1-IQ2_XXS.gguf"), "err: {err}");
        assert!(err.contains("--model"), "err: {err}");

        // Selecting one explicit shard succeeds cleanly.
        let selected = ModelProfile::from_local_path(&iq2, &[])
            .expect("explicit shard-1 bypasses directory ambiguity");
        assert_eq!(selected.quant_label, "IQ2_XXS");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_flash_plan_streams_moe_slot_pool_on_64gib_host() {
        // Synthetic 40-layer DeepSeek-V4.1-Flash IQ1_M profile matching production geometry:
        // ~7.5 GiB dense trunk + ~105.2 GiB routed experts (40L x 384E x ~7.2 MiB) + 103 GiB NVMe Engram.
        let bytes_per_expert = 7_549_744usize;
        let num_layers = 40usize;
        let num_experts = 384usize;
        let top_k = 6usize;
        let layer_specs: Vec<LayerExpertSpec> = (0..num_layers)
            .map(|_| LayerExpertSpec {
                num_experts,
                top_k,
                bytes_per_expert,
                visit_weight: 1,
            })
            .collect();
        let non_expert_bytes = 7_500_000_000u64;
        let routed_expert_bytes = (num_layers * num_experts * bytes_per_expert) as u64;
        let profile = ModelProfile {
            source_label: "DeepSeek-V4.1-Flash-1214-IQ1_M".to_string(),
            is_remote: false,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::DeepSeekV4Flash,
            supports_vision: false,
            supports_video: false,
            quant_label: "IQ1_M".to_string(),
            max_position_embeddings: 131_072,
            full_attention_layers: 4,
            kv_heads: 1,
            head_dim: 512,
            fixed_kv_bytes_per_token: Some(4_608),
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 1,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 64 * 1024 * 1024,
            gdn_state_bytes_per_layer_int8: 64 * 1024 * 1024,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: non_expert_bytes + routed_expert_bytes,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 110_600_000_000,
            disk_backed_label: Some("Engram (NVMe IQ4_NL)"),
            non_expert_weight_bytes: Some(non_expert_bytes),
            routed_expert_weight_bytes: Some(routed_expert_bytes),
            moe_layer_specs: layer_specs,
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: non_expert_bytes + routed_expert_bytes + 110_600_000_000,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };

        // 1. On 64 GiB M5 Max, Auto plans Streamed `MoeSlotPool` fitting cleanly inside safe UMA!
        let host_64 = mock_host(64, true);
        let plan_64 = plan_runtime(&host_64, &profile, &PlannerConstraints::default());
        assert!(
            plan_64.warning.is_none(),
            "64 GiB streamed plan must fit without UMA warning, got: {:?}",
            plan_64.warning
        );
        assert!(
            plan_64.effective_weight_bytes < host_64.safe_budget_bytes(),
            "64 GiB effective weights ({}) must stay under safe UMA ({})",
            plan_64.effective_weight_bytes,
            host_64.safe_budget_bytes()
        );
        assert!(
            plan_64.expert_streaming_expected && plan_64.expert_pool_budget_bytes.is_some(),
            "64 GiB plan must enable MoeSlotPool streamed expert residency"
        );

        // 1b. With auto-discovered 7.92 GiB DSpark sidecar:
        // - Admitted cleanly on 64 GiB host (leaves ample MoeSlotPool headroom).
        // - Cleanly omitted on 16 GiB host where reserving 7.92 GiB would starve MoeSlotPool
        //   below its single verify working set floor.
        let mut profile_with_dspark = profile.clone();
        profile_with_dspark.bundled_speculator_bytes = 8_506_280_032;
        profile_with_dspark.bundled_speculator_label =
            Some("dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf".to_string());
        let plan_64_dspark = plan_runtime(
            &host_64,
            &profile_with_dspark,
            &PlannerConstraints::default(),
        );
        assert_eq!(plan_64_dspark.drafter_weight_bytes, 8_506_280_032);
        assert!(plan_64_dspark.warning.is_none());

        let host_16 = mock_host(16, true);
        let plan_16_dspark = plan_runtime(
            &host_16,
            &profile_with_dspark,
            &PlannerConstraints::default(),
        );
        assert_eq!(
            plan_16_dspark.drafter_weight_bytes, 0,
            "16 GiB UMA gate must disable auto-DSpark when MoeSlotPool would shrink below verify floor"
        );
        assert!(
            plan_16_dspark
                .rationale
                .iter()
                .any(|line| line.contains("Auto-DSpark") && line.contains("MoeSlotPool")),
            "expected explicit Auto-DSpark UMA gate rationale, got: {:?}",
            plan_16_dspark.rationale
        );

        // 2. Under ForceResident (--no-expert-streaming) on 64 GiB, planner warns about UMA overflow.
        let plan_64_forced = plan_runtime(
            &host_64,
            &profile,
            &PlannerConstraints {
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..PlannerConstraints::default()
            },
        );
        assert!(
            plan_64_forced.warning.is_some(),
            "64 GiB ForceResident must warn about exceeding UMA"
        );

        // 3. On 192 GiB M2 Ultra, ForceResident fits cleanly with zero warning!
        let host_192 = mock_host(192, false);
        let plan_192 = plan_runtime(
            &host_192,
            &profile,
            &PlannerConstraints {
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..PlannerConstraints::default()
            },
        );
        assert!(
            plan_192.warning.is_none(),
            "192 GiB M2 Ultra must fit DeepSeek-V4.1-Flash without warning: {:?}",
            plan_192.warning
        );
    }

    #[test]
    fn mistral_large5_planner_geometry_lazy_vision_and_dflash2_layer4_pricing() {
        // 1. Canonical 40-layer Mistral 5 Nano (95B/A7B) remote metadata with 28 MoE layers,
        //    8 MQA+DSA layers, 32 GDP layers, 30L Pixtral vision, and native MTP.
        let mut layer_types = Vec::with_capacity(40);
        let mut ffn_types = Vec::with_capacity(40);
        for l in 0..40usize {
            let is_full = matches!(l, 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39);
            layer_types.push(if is_full {
                "full_attention"
            } else {
                "linear_attention"
            });
            ffn_types.push(if l < 4 {
                "dense"
            } else if l < 12 {
                "none"
            } else {
                "moe"
            });
        }
        assert_eq!(
            layer_types
                .iter()
                .filter(|&&t| t == "full_attention")
                .count(),
            8
        );
        assert_eq!(ffn_types.iter().filter(|&&t| t == "moe").count(), 28);

        let cfg_val = json!({
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_type": "mistral_large5",
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
            "text_config": {
                "model_type": "mistral_large5",
                "vocab_size": 262_144,
                "hidden_size": 3072,
                "num_hidden_layers": 40,
                "layer_types": layer_types,
                "ffn_layer_types": ffn_types,
                "num_residual_streams": 3,
                "linear_num_key_heads": 24,
                "linear_num_value_heads": 24,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_num_householder": 3,
                "linear_conv_kernel_dim": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "v_head_dim": 256,
                "index_topk": 2048,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "n_routed_experts": 512,
                "num_experts_per_tok": 10,
                "n_shared_experts": 1,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "intermediate_size": 12288,
                "max_position_embeddings": 1_048_576,
                "tie_word_embeddings": false,
                "mtp_config": {
                    "num_nextn_predict_layers": 1,
                    "depth": 3,
                    "shortcut_moe": true,
                    "index_topk": 2048
                }
            },
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "head_dim": 128,
                "patch_size": 14,
                "max_image_size": 1540,
                "spatial_merge_size": 2,
                "rope_theta": 10000.0
            }
        });
        let cfg_str = cfg_val.to_string();
        let parsed_ml5 =
            mistral_large5::MistralLarge5Config::from_json_str(&cfg_str, Path::new("config.json"))
                .expect("parse canonical mistral_large5 config");
        let tc = &parsed_ml5.text_config;

        let remote_meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec(
                "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic",
            )
            .unwrap(),
            config_json: cfg_str,
            index_json: None,
            files: vec![RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: 54 * GIB,
            }],
            safetensors_headers: HashMap::new(),
        };
        let profile = ModelProfile::from_remote_metadata(&remote_meta)
            .expect("build remote mistral_large5 profile");

        assert_eq!(profile.architecture, ModelArchitecture::MistralLarge5);
        assert!(profile.architecture.supports_expert_streaming());
        assert!(profile.architecture.supports_int8_kv());
        assert_eq!(profile.moe_layer_specs.len(), 28);
        assert_eq!(profile.moe_layer_specs[0].num_experts, 512);
        assert_eq!(profile.moe_layer_specs[0].top_k, 10);
        assert_eq!(
            profile.moe_layer_specs[0].bytes_per_expert,
            tc.mxfp4_bytes_per_expert()
        );
        assert_eq!(profile.moe_shared_staging_bytes, 0);

        // Exact 8 MQA + DSA per-token KV bytes (Bf16 and Int8) and 32 GDP state bytes.
        assert_eq!(
            profile.kv_bytes_per_token(KvFormat::Bf16),
            8 * 2 * 256 * 2 + tc.dsa_indexer_bytes_per_token() as u64
        );
        assert_eq!(
            profile.kv_bytes_per_token(KvFormat::Int8),
            8 * 2 * 256 + 8 * 8 + tc.dsa_indexer_bytes_per_token() as u64
        );
        assert_eq!(
            (profile.gdn_layers as u64) * profile.gdn_state_bytes_per_layer_bf16,
            tc.total_gdp_state_bytes() as u64
        );

        // Lazy Pixtral vision (~3.11 GiB) is excluded from text-only resident_weight_bytes
        // and transparently displayed in report + JSON.
        assert!(
            profile.lazy_vision_weight_bytes > 3 * GIB
                && profile.lazy_vision_weight_bytes < 4 * GIB,
            "expected ~3.11 GiB lazy Pixtral vision reserve, got {}",
            profile.lazy_vision_weight_bytes
        );
        let non_exp = profile.non_expert_weight_bytes.expect("non-expert bytes");
        let routed = profile.routed_expert_weight_bytes.expect("routed bytes");
        assert_eq!(profile.resident_weight_bytes, non_exp + routed);
        assert!(profile.bundled_speculator_bytes > 0);
        assert!(profile
            .bundled_speculator_label
            .as_deref()
            .is_some_and(|l| l.contains("native mtp")));

        let host = mock_host(64, true);
        let plan_with_spec = plan_runtime(&host, &profile, &PlannerConstraints::default());
        assert!(plan_with_spec.expert_streaming_expected);
        assert!(plan_with_spec.drafter_weight_bytes > 0);
        let report_txt = format_plan_report(&plan_with_spec, "--model-hf test/ml5");
        assert!(report_txt.contains("lazy vision"), "{report_txt}");
        let report_json: Value = serde_json::from_str(&format_plan_json(&plan_with_spec)).unwrap();
        assert_eq!(
            report_json["model"]["lazy_vision_weight_bytes"].as_u64(),
            Some(profile.lazy_vision_weight_bytes)
        );

        let plan_no_spec = plan_runtime(
            &host,
            &profile,
            &PlannerConstraints {
                speculative_disabled: true,
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(plan_no_spec.drafter_weight_bytes, 0);

        // 2. Verify DFlash2 Layer 4 full_attention active-context pricing grows with max_context.
        let dflash_dir = std::env::temp_dir().join(format!(
            "genie-planner-ml5-dflash2-l4-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dflash_dir);
        std::fs::create_dir_all(&dflash_dir).unwrap();
        let h = 128usize;
        let inter = 256usize;
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 128usize;
        let conv_k = 4usize;
        let conv_g = 16usize;
        let conv_proj_out = 2 * conv_k * (h / conv_g);
        let sel_rank = 64usize;
        let vocab = 64usize;
        let dflash_cfg = json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "torch_dtype": "bfloat16",
            "dtype": "bfloat16",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_target_layers": 4,
            "vocab_size": vocab,
            "draft_vocab_size": vocab,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "sliding_window": 4096,
            "layer_types": ["sliding_attention", "full_attention"],
            "no_rope_layers": [1],
            "is_causal": true,
            "has_embed_tokens": false,
            "rms_norm_eps": 1e-6,
            "rope_theta": 500000.0,
            "dflash_config": {
                "block_size": 16,
                "target_layer_ids": [0, 3],
                "num_target_layers": 4,
                "mask_token_id": 63,
                "tap_mode": "block_readout",
                "attention_mode": "gqa",
                "conv_kernel_size": conv_k,
                "conv_group_size": conv_g,
                "selector_rank": sel_rank,
                "selector_top_k": 8,
                "output_multiplier": 1.0,
                "attention_sink_bias": false
            }
        });
        std::fs::write(dflash_dir.join("config.json"), dflash_cfg.to_string()).unwrap();
        let mut st_tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_zero = |name: String, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            st_tensors.push((name, "BF16", shape, vec![0u8; n * 2]));
        };
        push_zero("fc.weight".into(), vec![h, 2 * h]);
        push_zero("hidden_norm.weight".into(), vec![h]);
        push_zero("norm.weight".into(), vec![h]);
        push_zero(
            "candidate_selector.hidden_projection.weight".into(),
            vec![sel_rank, h],
        );
        push_zero(
            "candidate_selector.predecessor_codebook".into(),
            vec![vocab, sel_rank],
        );
        push_zero(
            "candidate_selector.successor_codebook".into(),
            vec![vocab, sel_rank],
        );
        for l in 0..2 {
            let p = format!("layers.{l}");
            push_zero(format!("{p}.input_layernorm.weight"), vec![h]);
            push_zero(format!("{p}.post_attention_layernorm.weight"), vec![h]);
            for cname in ["attention_conv", "mlp_conv"] {
                push_zero(format!("{p}.{cname}.base_kernel"), vec![2, conv_k, h]);
                push_zero(
                    format!("{p}.{cname}.kernel_projection.weight"),
                    vec![conv_proj_out, h],
                );
            }
            push_zero(
                format!("{p}.self_attn.q_proj.weight"),
                vec![q_heads * head_dim, h],
            );
            push_zero(
                format!("{p}.self_attn.k_proj.weight"),
                vec![kv_heads * head_dim, h],
            );
            push_zero(
                format!("{p}.self_attn.v_proj.weight"),
                vec![kv_heads * head_dim, h],
            );
            push_zero(
                format!("{p}.self_attn.o_proj.weight"),
                vec![h, q_heads * head_dim],
            );
            push_zero(format!("{p}.self_attn.q_norm.weight"), vec![head_dim]);
            push_zero(format!("{p}.self_attn.k_norm.weight"), vec![head_dim]);
            push_zero(format!("{p}.mlp.gate_proj.weight"), vec![inter, h]);
            push_zero(format!("{p}.mlp.up_proj.weight"), vec![inter, h]);
            push_zero(format!("{p}.mlp.down_proj.weight"), vec![h, inter]);
        }
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        let mut payload = Vec::new();
        for (name, dt, shape, bytes) in &st_tensors {
            let start = off;
            off += bytes.len();
            hdr.insert(
                name.clone(),
                json!({ "dtype": dt, "shape": shape, "data_offsets": [start, off] }),
            );
            payload.extend_from_slice(bytes);
        }
        let mut hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        while !(8 + hb.len()).is_multiple_of(16) {
            hb.push(b' ');
        }
        let mut file_out = Vec::with_capacity(8 + hb.len() + payload.len());
        file_out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        file_out.extend_from_slice(&hb);
        file_out.extend_from_slice(&payload);
        std::fs::write(dflash_dir.join("model.safetensors"), file_out).unwrap();

        let bytes_4k = estimate_local_drafter_bytes(&dflash_dir, 4096);
        let bytes_32k = estimate_local_drafter_bytes(&dflash_dir, 32_768);
        assert!(
            bytes_32k > bytes_4k,
            "full_attention layer KV must grow active drafter pricing at 32K ({bytes_32k}) > 4K ({bytes_4k})"
        );
        // Exact delta: 1 full_attention layer * 2 (K+V) * (32768 - 4096) rows * kv_dim(256) * 2 B.
        let expected_delta = 2u64 * (32_768 - 4096) * (kv_heads * head_dim) as u64 * 2;
        assert_eq!(bytes_32k - bytes_4k, expected_delta);

        // Verify local bundled `speculator/` DFlash2:
        // 1. `total_download_bytes` uses pure disk `.safetensors` bytes (NOT runtime KV+scratch RAM).
        // 2. `plan_runtime` re-prices bundled DFlash2 Layer-4 KV against explicit `--context`.
        let local_ml5_dir =
            std::env::temp_dir().join(format!("genie-planner-ml5-bundled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&local_ml5_dir);
        let bundled_spec = local_ml5_dir.join("speculator");
        std::fs::create_dir_all(&bundled_spec).unwrap();
        std::fs::write(local_ml5_dir.join("config.json"), cfg_val.to_string()).unwrap();
        // Minimal valid safetensors file for the target trunk + copy DFlash2 into `speculator/`.
        let empty_hdr = b"{}      ";
        let mut empty_st = Vec::with_capacity(8 + empty_hdr.len());
        empty_st.extend_from_slice(&(empty_hdr.len() as u64).to_le_bytes());
        empty_st.extend_from_slice(empty_hdr);
        std::fs::write(local_ml5_dir.join("model.safetensors"), &empty_st).unwrap();
        std::fs::copy(
            dflash_dir.join("config.json"),
            bundled_spec.join("config.json"),
        )
        .unwrap();
        std::fs::copy(
            dflash_dir.join("model.safetensors"),
            bundled_spec.join("model.safetensors"),
        )
        .unwrap();

        let local_profile =
            ModelProfile::from_local_dir(&local_ml5_dir).expect("inspect local ml5");
        let expected_disk = (empty_st.len() as u64)
            + std::fs::metadata(bundled_spec.join("model.safetensors"))
                .unwrap()
                .len();
        assert_eq!(
            local_profile.total_download_bytes, expected_disk,
            "total_download_bytes must equal disk safetensors bytes, not runtime KV+scratch"
        );
        let host_128 = HostProfile {
            chip_name: "Apple M5 Max".to_string(),
            gpu_family_label: "apple10".to_string(),
            total_uma_bytes: 128 * GIB,
            working_set_bytes: 96 * GIB,
            supports_tensor_ops: true,
        };
        let make_c = |ctx: usize| PlannerConstraints {
            context: Some(ctx),
            kv_format: Some(KvFormat::Bf16),
            activation_format: None,
            cached_state_format: None,
            concurrency: Some(1),
            prefix_cache_enabled: false,
            speculative_disabled: false,
            external_drafter_bytes: 0,
            lookup_window_tokens: 0,
            expert_residency: ExpertResidencyPolicy::ForceResident,
            mode: PlannerMode::Generate,
            hotset_profile: None,
            hotset_knee_bandwidths: None,
            live_genie_ceiling_bytes: None,
        };
        let plan_4k = plan_runtime(&host_128, &local_profile, &make_c(4096));
        let plan_32k = plan_runtime(&host_128, &local_profile, &make_c(32_768));
        assert_eq!(
            plan_32k.drafter_weight_bytes - plan_4k.drafter_weight_bytes,
            expected_delta,
            "plan_runtime must re-price bundled DFlash2 Layer-4 KV against requested --context"
        );

        let _ = std::fs::remove_dir_all(&local_ml5_dir);
        let _ = std::fs::remove_dir_all(&dflash_dir);
    }

    #[test]
    fn mistral_large5_q3_g64_planner_prices_routed_experts_at_q3_bytes() {
        let mut layer_types = Vec::with_capacity(40);
        let mut ffn_types = Vec::with_capacity(40);
        for l in 0..40usize {
            let is_full = matches!(l, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36);
            layer_types.push(if is_full {
                "full_attention"
            } else {
                "linear_attention"
            });
            ffn_types.push(if matches!(l, 0 | 1 | 38 | 39) {
                "dense"
            } else if matches!(l, 2 | 6 | 11 | 16 | 21 | 26 | 31 | 35) {
                "none"
            } else {
                "moe"
            });
        }
        assert_eq!(ffn_types.iter().filter(|&&t| t == "moe").count(), 28);

        let cfg_val = json!({
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_type": "mistral_large5",
            "quantization": {
                "bits": 3,
                "group_size": 64,
                "mode": "affine",
                "language_model.model.layers.0.mlp.w1": { "bits": 8, "group_size": 64, "mode": "affine" },
                "language_model.mtp.layers.0.mlp.switch_mlp.w1": { "bits": 4, "group_size": 32, "mode": "mxfp4" },
                "language_model.mtp.layers.0.mlp.switch_mlp.w2": { "bits": 4, "group_size": 32, "mode": "mxfp4" }
            },
            "text_config": {
                "model_type": "mistral_large5",
                "vocab_size": 262_144,
                "hidden_size": 3072,
                "num_hidden_layers": 40,
                "layer_types": layer_types,
                "ffn_layer_types": ffn_types,
                "num_residual_streams": 3,
                "linear_num_key_heads": 24,
                "linear_num_value_heads": 24,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_num_householder": 3,
                "linear_conv_kernel_dim": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "v_head_dim": 256,
                "index_topk": 2048,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "n_routed_experts": 512,
                "num_experts_per_tok": 10,
                "n_shared_experts": 1,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "intermediate_size": 12288,
                "max_position_embeddings": 1_048_576,
                "tie_word_embeddings": false,
                "mtp_config": {
                    "num_nextn_predict_layers": 1,
                    "depth": 3,
                    "shortcut_moe": true,
                    "index_topk": 2048
                }
            },
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "head_dim": 128,
                "patch_size": 14,
                "image_size": 1540,
                "spatial_merge_size": 2,
                "rope_theta": 10000.0
            }
        });
        let cfg_str = cfg_val.to_string();
        let parsed =
            mistral_large5::MistralLarge5Config::from_json_str(&cfg_str, Path::new("config.json"))
                .expect("parse oQ3e-mtp config");
        let tc = &parsed.text_config;

        let remote_meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec("mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp")
                .unwrap(),
            config_json: cfg_str,
            index_json: None,
            files: vec![RemoteRepoFile {
                path: "model.safetensors".to_string(),
                size_bytes: 49 * GIB,
            }],
            safetensors_headers: HashMap::new(),
        };
        let profile = ModelProfile::from_remote_metadata(&remote_meta)
            .expect("build oQ3e-mtp remote profile");

        assert_eq!(profile.quant_label, "Q3G64-dynamic");
        assert_eq!(profile.moe_layer_specs.len(), 28);
        assert_eq!(
            profile.moe_layer_specs[0].bytes_per_expert,
            tc.q3_g64_bytes_per_expert()
        );
        assert_eq!(profile.moe_layer_specs[0].bytes_per_expert, 2_752_512);
        assert_ne!(
            profile.moe_layer_specs[0].bytes_per_expert,
            tc.mxfp4_bytes_per_expert()
        );
        assert_eq!(
            profile.routed_expert_weight_bytes,
            Some(39_460_012_032) // 28 * 512 * 2_752_512 = 36.75 GiB
        );
        assert_eq!(
            profile.bundled_speculator_bytes,
            (tc.n_routed_experts as u64) * (tc.mxfp4_bytes_per_expert() as u64)
        );
    }

    #[test]
    fn mistral_large5_dual_speculator_selects_mtp_on_streamed_and_dflash2_on_full_resident() {
        let mut layer_types = Vec::with_capacity(40);
        let mut ffn_types = Vec::with_capacity(40);
        for i in 0..40 {
            if i % 5 == 4 {
                layer_types.push("full_attention");
            } else {
                layer_types.push("linear_attention");
            }
            if !(4..32).contains(&i) {
                ffn_types.push("dense");
            } else {
                ffn_types.push("moe");
            }
        }
        let cfg = json!({
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_type": "mistral_large5",
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" },
            "text_config": {
                "model_type": "mistral_large5",
                "vocab_size": 262_144,
                "hidden_size": 3072,
                "num_hidden_layers": 40,
                "layer_types": layer_types,
                "ffn_layer_types": ffn_types,
                "num_residual_streams": 3,
                "linear_num_key_heads": 24,
                "linear_num_value_heads": 24,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_num_householder": 3,
                "linear_conv_kernel_dim": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "v_head_dim": 256,
                "index_topk": 2048,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "n_routed_experts": 512,
                "num_experts_per_tok": 10,
                "n_shared_experts": 1,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "intermediate_size": 12288,
                "max_position_embeddings": 1_048_576,
                "tie_word_embeddings": false,
                "mtp_config": {
                    "num_nextn_predict_layers": 1,
                    "depth": 3,
                    "shortcut_moe": true,
                    "index_topk": 2048
                }
            },
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "head_dim": 128,
                "patch_size": 14,
                "image_size": 1540,
                "spatial_merge_size": 2,
                "rope_theta": 10000.0
            }
        });
        let dflash2_bytes = 2700 * MIB;
        let remote_meta = RemoteModelMetadata {
            spec: hub::parse_hf_repo_spec("gpustack/NemoChonk-Nano-95B-MLX-4bit-dynamic").unwrap(),
            config_json: cfg.to_string(),
            index_json: None,
            files: vec![
                RemoteRepoFile {
                    path: "model.safetensors".to_string(),
                    size_bytes: 53 * GIB,
                },
                RemoteRepoFile {
                    path: "speculator/config.json".to_string(),
                    size_bytes: 1024,
                },
                RemoteRepoFile {
                    path: "speculator/model.safetensors".to_string(),
                    size_bytes: dflash2_bytes,
                },
            ],
            safetensors_headers: HashMap::new(),
        };
        let profile =
            ModelProfile::from_remote_metadata(&remote_meta).expect("dual mistral_large5 profile");

        assert_eq!(profile.bundled_speculator_bytes, dflash2_bytes);
        assert_eq!(
            profile.bundled_speculator_label.as_deref(),
            Some("speculator/")
        );
        assert!(profile.native_mtp_fallback_bytes > 0);
        assert_eq!(
            profile.native_mtp_fallback_label.as_deref(),
            Some("native mtp (depth=3)")
        );
        assert_eq!(profile.total_download_bytes, 53 * GIB + dflash2_bytes);

        // 1. 64 GiB streamed host: auto-falls back to built-in native MTP.
        let host_64 = mock_host(64, true);
        let plan_64 = plan_runtime(&host_64, &profile, &PlannerConstraints::default());
        assert_eq!(
            plan_64.active_speculator_label.as_deref(),
            Some("native mtp (depth=3)")
        );
        assert_eq!(
            plan_64.drafter_weight_bytes,
            profile.native_mtp_fallback_bytes
        );
        let report_64 = format_plan_report(&plan_64, "--model-hf test/ml5-dual");
        assert!(report_64.contains("native mtp (depth=3)"), "{report_64}");

        // 2. 192 GiB FullResident host: auto-selects bundled speculator/ (DFlash2).
        let host_192 = mock_host(192, true);
        let plan_192 = plan_runtime(&host_192, &profile, &PlannerConstraints::default());
        assert_eq!(
            plan_192.active_speculator_label.as_deref(),
            Some("speculator/")
        );
        assert_eq!(plan_192.drafter_weight_bytes, dflash2_bytes);
        let report_192 = format_plan_report(&plan_192, "--model-hf test/ml5-dual");
        assert!(report_192.contains("speculator/"), "{report_192}");

        // 3. Volatile live vm_stat ceiling MUST NOT flip speculator selection on a 192 GiB host.
        let plan_192_noisy = plan_runtime(
            &host_192,
            &profile,
            &PlannerConstraints {
                live_genie_ceiling_bytes: Some(30 * GIB),
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            plan_192_noisy.active_speculator_label.as_deref(),
            Some("speculator/")
        );
        assert_eq!(plan_192_noisy.drafter_weight_bytes, dflash2_bytes);

        // 4. Explicit ExpertResidencyPolicy::CappedBytes forces streaming -> native MTP even on 192 GiB.
        let plan_192_capped = plan_runtime(
            &host_192,
            &profile,
            &PlannerConstraints {
                expert_residency: ExpertResidencyPolicy::CappedBytes((24 * GIB) as usize),
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            plan_192_capped.active_speculator_label.as_deref(),
            Some("native mtp (depth=3)")
        );
        assert_eq!(
            plan_192_capped.drafter_weight_bytes,
            profile.native_mtp_fallback_bytes
        );

        // 5. Explicit --speculative override always uses external DFlash2 even on 64 GiB.
        let plan_64_explicit = plan_runtime(
            &host_64,
            &profile,
            &PlannerConstraints {
                external_drafter_bytes: 2 * GIB,
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(
            plan_64_explicit.active_speculator_label.as_deref(),
            Some("speculator")
        );
        assert_eq!(plan_64_explicit.drafter_weight_bytes, 2 * GIB);
    }

    #[test]
    fn deepseek_v4_flash_plan_accounts_for_mmproj_and_respects_disable_vision() {
        let root =
            std::env::temp_dir().join(format!("genie-planner-dsv4-mmproj-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let build_dir = root.join("IQ1_M");
        std::fs::create_dir_all(&build_dir).unwrap();

        let (shard1, _shard2, backbone_bytes) = gguf_test_fixtures::write_split_backbone(
            &build_dir,
            "DeepSeek-V4.1-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        // Synthetic backbone has hidden_size = 256.
        // Place both BF16 (higher precision, auto-selected) and Q8_0 in parent dir.
        let bf16_mmproj = root.join("mmproj-DeepSeek-V4.1-BF16.gguf");
        let bf16_bytes = gguf_test_fixtures::write_mmproj(
            &bf16_mmproj,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            512,
        );
        let q8_mmproj = root.join("mmproj-DeepSeek-V4.1-Q8_0.gguf");
        let q8_bytes = gguf_test_fixtures::write_mmproj(
            &q8_mmproj,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
            256,
        );
        assert_ne!(bf16_bytes, q8_bytes);

        let shards =
            deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(&shard1, &[]).unwrap();
        let base_non_expert =
            deepseek_v4_flash::DeepSeekV4FlashConfig::non_expert_backbone_bytes(&shards);

        // 1. Auto-discovery prefers BF16 and adds exact BF16 mmproj tensor bytes.
        let auto_profile =
            ModelProfile::from_local_path_with_gguf_options(&shard1, GgufAuxOptions::default())
                .expect("auto-discovered BF16 mmproj profile");
        assert_eq!(
            auto_profile.resident_weight_bytes,
            backbone_bytes + bf16_bytes
        );
        if let Some(non_expert) = auto_profile.non_expert_weight_bytes {
            assert_eq!(non_expert, base_non_expert + bf16_bytes);
        }

        // 2. Explicit Q8_0 override adds exact Q8_0 mmproj tensor bytes instead.
        let q8_profile = ModelProfile::from_local_path_with_gguf_options(
            &shard1,
            GgufAuxOptions {
                extra_gguf_shards: &[],
                mmproj_path: Some(&q8_mmproj),
                disable_vision: false,
                ..GgufAuxOptions::default()
            },
        )
        .expect("explicit Q8_0 mmproj profile");
        assert_eq!(q8_profile.resident_weight_bytes, backbone_bytes + q8_bytes);
        if let Some(non_expert) = q8_profile.non_expert_weight_bytes {
            assert_eq!(non_expert, base_non_expert + q8_bytes);
        }

        // 3. disable_vision = true excludes mmproj bytes completely (0 vision overhead).
        let disabled_profile = ModelProfile::from_local_path_with_gguf_options(
            &shard1,
            GgufAuxOptions {
                extra_gguf_shards: &[],
                mmproj_path: None,
                disable_vision: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("disable_vision profile");
        assert_eq!(disabled_profile.resident_weight_bytes, backbone_bytes);
        if let Some(non_expert) = disabled_profile.non_expert_weight_bytes {
            assert_eq!(non_expert, base_non_expert);
        }

        // 4. Passing an mmproj file directly as --model is rejected with clear guidance.
        let direct_err = ModelProfile::from_local_path(&bf16_mmproj, &[])
            .expect_err("passing mmproj directly as --model must fail");
        assert!(
            direct_err.contains("mmproj") && direct_err.contains("--mmproj"),
            "unexpected error: {direct_err}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn live_ceiling_with_held_credits_evictable_genie_footprint_and_preserves_context() {
        let host = mock_host(64, true);
        // Synthetic Qwen4-like 35B MoE profile (24 GiB resident weights, 256K native ctx,
        // hybrid GDN + full attention so 256K BF16 fits comfortably on an idle 64 GiB Mac).
        let qwen4 = ModelProfile {
            source_label: "mock-qwen4".to_string(),
            is_remote: false,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::Qwen4Moe,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 10,
            kv_heads: 2,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 30,
            gdn_conv_bytes_per_layer: 128 * 1024,
            gdn_state_bytes_per_layer_bf16: 4 * MIB,
            gdn_state_bytes_per_layer_int8: 2 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: 24 * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 750 * MIB,
            bundled_speculator_label: Some("speculator/".to_string()),
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: 24 * GIB + 750 * MIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };

        // Baseline idle 64 GiB host (macOS + apps occupy 10 GiB wired + 4 GiB anon + 1 GiB comp).
        let idle_snap = metal::os::HostVmSnapshot {
            page_size_bytes: 16_384,
            total_bytes: 64 * GIB,
            managed_ram_bytes: 62 * GIB,
            wired_bytes: 10 * GIB,
            compressor_bytes: GIB,
            free_bytes: 35 * GIB,
            external_file_bytes: 12 * GIB,
            internal_anon_bytes: 4 * GIB,
            purgeable_reclaimable_bytes: 0,
        };

        // Same host while Genie already holds a 25 GiB evictable model in wired Metal buffers
        // (and 18 GiB external app pressure for the clamp regression check).
        let loaded_genie_bytes = 25 * GIB;
        let busy_snap = metal::os::HostVmSnapshot {
            wired_bytes: idle_snap.wired_bytes + loaded_genie_bytes,
            free_bytes: idle_snap.free_bytes - loaded_genie_bytes,
            ..idle_snap
        };
        let moderate_external_snap = metal::os::HostVmSnapshot {
            wired_bytes: idle_snap.wired_bytes + 12 * GIB,
            free_bytes: idle_snap.free_bytes - 12 * GIB,
            ..idle_snap
        };

        // `EvictableBytes::bounded` clamps to both process footprint and tracked evictable bytes,
        // and returns 0 when no evictable model is loaded (never crediting persistent daemon heap).
        assert_eq!(EvictableBytes::bounded(80 * MIB, 0), EvictableBytes::ZERO);
        assert_eq!(
            EvictableBytes::bounded(loaded_genie_bytes, 30 * GIB).as_u64(),
            loaded_genie_bytes
        );
        assert_eq!(
            EvictableBytes::bounded(loaded_genie_bytes + 80 * MIB, loaded_genie_bytes).as_u64(),
            loaded_genie_bytes
        );

        // Verify both non-streaming and `is_streaming_shards = true` (UBC reserve interaction).
        for is_streaming_shards in [false, true] {
            let idle_ceil = host
                .live_genie_ceiling_bytes_from_snapshot(
                    idle_snap,
                    EvictableBytes::ZERO,
                    is_streaming_shards,
                )
                .expect("idle ceiling");
            let credited_ceil = host
                .live_genie_ceiling_bytes_from_snapshot(
                    busy_snap,
                    EvictableBytes::bounded(loaded_genie_bytes, 30 * GIB),
                    is_streaming_shards,
                )
                .expect("credited ceiling");
            let uncredited_ceil = host
                .live_genie_ceiling_bytes_from_snapshot(
                    busy_snap,
                    EvictableBytes::ZERO,
                    is_streaming_shards,
                )
                .expect("uncredited ceiling");
            assert_eq!(
                credited_ceil, idle_ceil,
                "credited ceiling must match idle ceiling (streaming={is_streaming_shards})"
            );
            assert!(
                uncredited_ceil < idle_ceil,
                "uncredited ceiling must shrink under 25 GiB pressure (streaming={is_streaming_shards})"
            );
        }

        let idle_ceil = host
            .live_genie_ceiling_bytes_from_snapshot(idle_snap, EvictableBytes::ZERO, false)
            .expect("idle ceiling");
        let credited_ceil = host
            .live_genie_ceiling_bytes_from_snapshot(
                busy_snap,
                EvictableBytes::bounded(loaded_genie_bytes, 30 * GIB),
                false,
            )
            .expect("credited ceiling");
        let moderate_external_ceil = host
            .live_genie_ceiling_bytes_from_snapshot(
                moderate_external_snap,
                EvictableBytes::ZERO,
                false,
            )
            .expect("moderate external ceiling");

        let plan_first = plan_runtime(
            &host,
            &qwen4,
            &PlannerConstraints {
                live_genie_ceiling_bytes: Some(idle_ceil),
                ..PlannerConstraints::default()
            },
        );
        let plan_last_credited = plan_runtime(
            &host,
            &qwen4,
            &PlannerConstraints {
                live_genie_ceiling_bytes: Some(credited_ceil),
                ..PlannerConstraints::default()
            },
        );
        let plan_external_pressure = plan_runtime(
            &host,
            &qwen4,
            &PlannerConstraints {
                live_genie_ceiling_bytes: Some(moderate_external_ceil),
                ..PlannerConstraints::default()
            },
        );

        assert_eq!(plan_first.context, 262_144);
        assert!(plan_first.fits_safe_budget);
        assert_eq!(
            plan_last_credited.context, plan_first.context,
            "attaching qwen4 last while an evictable Genie model is loaded must keep 256k context"
        );
        assert_eq!(plan_last_credited.kv_format, plan_first.kv_format);
        assert_eq!(plan_last_credited.concurrency, plan_first.concurrency);
        assert!(
            plan_external_pressure.context < plan_first.context,
            "when 12 GiB is genuinely held by an external app (EvictableBytes::ZERO), \
             planner must strictly clamp context below 256k (got {})",
            plan_external_pressure.context
        );
        assert!(
            plan_external_pressure.fits_safe_budget,
            "clamped plan under moderate external pressure should still fit within safe budget"
        );
    }

    #[test]
    fn qwen4exp_gguf_local_plan_separates_backbone_mmproj_and_nvme_ple_and_respects_no_vision() {
        let dir = std::env::temp_dir().join(format!(
            "genie-planner-qwen4exp-gguf-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let variant_dir = dir.join("IQ3_XXS");
        std::fs::create_dir_all(&variant_dir).unwrap();

        let (shard1, shard2, expected_backbone_bytes, expected_ple_bytes) =
            gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
                &variant_dir,
                "Qwen3.8-Flash-Next-IQ3_XXS",
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
                gguf_test_fixtures::GGML_TYPE_Q2_0,
            );
        // Put compatible `qwen3vl_merger` mmproj in parent dir (real HF repo layout).
        let mmproj_path = dir.join("mmproj-Qwen3.8-Flash-Next-BF16.gguf");
        let expected_mmproj_bytes = gguf_test_fixtures::write_qwen4exp_mmproj(
            &mmproj_path,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            256,
        );
        assert!(
            expected_ple_bytes > expected_backbone_bytes,
            "NVMe PLE Shard 2 must be large enough that any UMA leakage is unmistakable"
        );

        // 1. Default inspection auto-discovers Shard 2 PLE (excluded from GPU UMA) + parent mmproj (included in GPU UMA).
        let profile = ModelProfile::from_local_path(&shard1, &[])
            .expect("from_local_path succeeds on 2-shard split-PLE qwen4exp GGUF");
        assert_eq!(profile.architecture, ModelArchitecture::Qwen4Moe);
        assert_eq!(profile.quant_label, "IQ3_XXS");
        assert_eq!(profile.full_attention_layers, 1);
        assert_eq!(profile.gdn_layers, 3);
        assert_eq!(profile.max_position_embeddings, 262_144);
        assert_eq!(
            profile.resident_weight_bytes,
            expected_backbone_bytes + expected_mmproj_bytes,
            "resident GPU UMA weights must equal Shard 1 backbone + active mmproj (NEVER Shard 2 PLE)"
        );
        assert_eq!(profile.disk_backed_weight_bytes, expected_ple_bytes);
        assert_eq!(profile.disk_backed_label, Some("PLE (NVMe IQ4_NL)"));
        assert_eq!(profile.moe_layer_specs.len(), 4);
        assert_eq!(
            profile.non_expert_weight_bytes.unwrap() + profile.routed_expert_weight_bytes.unwrap(),
            profile.resident_weight_bytes
        );

        // 2. `--no-vision` removes mmproj GPU bytes while keeping Shard 1 backbone and NVMe PLE intact.
        let text_only = ModelProfile::from_local_path_with_gguf_options(
            &shard1,
            GgufAuxOptions {
                extra_gguf_shards: &[],
                mmproj_path: None,
                disable_vision: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("from_local_path_with_gguf_options with --no-vision succeeds");
        assert_eq!(text_only.resident_weight_bytes, expected_backbone_bytes);
        assert_eq!(text_only.disk_backed_weight_bytes, expected_ple_bytes);

        // 3. Removing trailing Shard 2 + passing explicit `--ple` override succeeds cleanly.
        std::fs::remove_file(&shard2).unwrap();
        let override_ple = dir.join("custom-ple.gguf");
        let override_ple_bytes =
            gguf_test_fixtures::write_qwen4exp_ple_shard(&override_ple, 32_768);
        let with_override = ModelProfile::from_local_path_with_gguf_options(
            &shard1,
            GgufAuxOptions {
                extra_gguf_shards: std::slice::from_ref(&override_ple),
                mmproj_path: Some(&mmproj_path),
                disable_vision: false,
                ..GgufAuxOptions::default()
            },
        )
        .expect("missing trailing Shard 2 + explicit --ple must plan cleanly");
        assert_eq!(
            with_override.resident_weight_bytes,
            expected_backbone_bytes + expected_mmproj_bytes
        );
        assert_eq!(with_override.disk_backed_weight_bytes, override_ple_bytes);

        // 4. Incompatible `--mmproj` (wrong projection_dim) is rejected.
        let bad_mmproj = dir.join("mmproj-wrong-dim.gguf");
        gguf_test_fixtures::write_qwen4exp_mmproj(
            &bad_mmproj,
            512,
            gguf_test_fixtures::GGML_TYPE_BF16,
            64,
        );
        let err = ModelProfile::from_local_path_with_gguf_options(
            &shard1,
            GgufAuxOptions {
                extra_gguf_shards: std::slice::from_ref(&override_ple),
                mmproj_path: Some(&bad_mmproj),
                disable_vision: false,
                ..GgufAuxOptions::default()
            },
        )
        .expect_err("incompatible mmproj projection_dim must fail");
        assert!(err.contains("projection_dim"), "got: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_gguf_quant_label_picks_byte_dominant_moe_format() {
        let dir = std::env::temp_dir().join(format!(
            "genie-planner-gguf-quant-label-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Notice in `build_qwen4exp_split_ple_bytes`, `ffn_down_exps` is written BEFORE
        // `ffn_gate_exps` and `ffn_up_exps`! Because `gate + up` has 2x the elements of
        // `down`, byte-dominant selection must report the gate/up format cleanly whenever
        // `gate + up` bytes exceed `down` bytes, regardless of tensor order.
        let cases = [
            (
                "iq1m",
                gguf_test_fixtures::GGML_TYPE_IQ1_M,
                gguf_test_fixtures::GGML_TYPE_IQ1_M,
                "IQ1_M",
            ),
            (
                "iq3s",
                gguf_test_fixtures::GGML_TYPE_IQ3_S,
                gguf_test_fixtures::GGML_TYPE_IQ4_NL,
                "IQ3_S",
            ),
            (
                "iq3xxs",
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
                gguf_test_fixtures::GGML_TYPE_Q2_0,
                "IQ3_XXS",
            ),
            (
                "iq2xs",
                gguf_test_fixtures::GGML_TYPE_IQ2_XS,
                gguf_test_fixtures::GGML_TYPE_Q2_0,
                "IQ2_XS",
            ),
        ];

        for (tag, gate_up_ty, down_ty, expected) in cases {
            let sub = dir.join(tag);
            let (shard1, shard2, _, _) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
                &sub,
                &format!("Qwen3.8-{tag}"),
                gate_up_ty,
                down_ty,
            );
            let shards = blocks::gguf::GgufShardSet::open_explicit(&[shard1, shard2], &[]).unwrap();
            assert_eq!(
                detect_gguf_quant_label(&shards),
                expected,
                "case {tag} must pick byte-dominant MoE quant label {expected}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remote_gguf_range_header_plan_separates_qwen4exp_and_deepseek41_with_zero_payload_fetched() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            Arc, Mutex,
        };

        struct RangeMockServer {
            endpoint: String,
            stop: Arc<AtomicBool>,
            addr: std::net::SocketAddr,
            bytes_served_by_path: Arc<Mutex<HashMap<String, u64>>>,
            range_headers: Arc<Mutex<Vec<(String, String)>>>,
            full_get_count: Arc<AtomicU64>,
            join: Option<std::thread::JoinHandle<()>>,
        }

        impl RangeMockServer {
            fn start(repo_id: &str, sha: &str, files: HashMap<String, Vec<u8>>) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let stop = Arc::new(AtomicBool::new(false));
                let bytes_served_by_path = Arc::new(Mutex::new(HashMap::new()));
                let range_headers = Arc::new(Mutex::new(Vec::new()));
                let full_get_count = Arc::new(AtomicU64::new(0));

                let s_repo = repo_id.to_string();
                let s_sha = sha.to_string();
                let s_files = Arc::new(files);
                let s_stop = Arc::clone(&stop);
                let s_served = Arc::clone(&bytes_served_by_path);
                let s_ranges = Arc::clone(&range_headers);
                let s_full = Arc::clone(&full_get_count);

                let join = std::thread::spawn(move || {
                    for stream in listener.incoming() {
                        if s_stop.load(Ordering::SeqCst) {
                            break;
                        }
                        let Ok(mut stream) = stream else {
                            continue;
                        };
                        let mut req_buf = vec![0u8; 8192];
                        let Ok(n) = stream.read(&mut req_buf) else {
                            continue;
                        };
                        if n == 0 {
                            continue;
                        }
                        let req_str = String::from_utf8_lossy(&req_buf[..n]);
                        let (head_part, body_part) = req_str
                            .split_once("\r\n\r\n")
                            .unwrap_or((req_str.as_ref(), ""));
                        let mut lines = head_part.lines();
                        let Some(first_line) = lines.next() else {
                            continue;
                        };
                        let mut parts = first_line.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let raw_path = parts.next().unwrap_or("/");
                        let path = raw_path.split('?').next().unwrap_or(raw_path);
                        let mut range_hdr: Option<String> = None;
                        let mut content_len: usize = 0;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("range") {
                                    range_hdr = Some(v.trim().to_string());
                                } else if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        let mut req_body = body_part.as_bytes().to_vec();
                        while req_body.len() < content_len {
                            let mut extra = vec![0u8; content_len - req_body.len()];
                            match stream.read(&mut extra) {
                                Ok(0) | Err(_) => break,
                                Ok(m) => req_body.extend_from_slice(&extra[..m]),
                            }
                        }

                        if method == "POST"
                            && path.starts_with(&format!("/api/models/{s_repo}/paths-info/"))
                        {
                            let parsed = serde_json::from_slice::<Value>(&req_body).ok();
                            let req_paths: Vec<String> = parsed
                                .as_ref()
                                .and_then(|v| v.get("paths"))
                                .and_then(Value::as_array)
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|v| v.as_str().map(str::to_string))
                                        .collect()
                                })
                                .unwrap_or_default();
                            let entries: Vec<Value> = req_paths
                                .iter()
                                .filter_map(|p| {
                                    let data = s_files.get(p)?;
                                    Some(json!({
                                        "type": "file",
                                        "oid": format!("etag-{}", p.len()),
                                        "size": data.len() as u64,
                                        "path": p,
                                    }))
                                })
                                .collect();
                            let body = Value::Array(entries).to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }

                        if path.starts_with(&format!("/api/models/{s_repo}"))
                            && !path.contains("/tree/")
                            && !path.contains("/paths-info/")
                        {
                            let siblings: Vec<Value> = s_files
                                .iter()
                                .map(|(name, data)| {
                                    json!({
                                        "rfilename": name,
                                        "size": data.len() as u64,
                                    })
                                })
                                .collect();
                            let body = json!({
                                "id": s_repo,
                                "sha": s_sha,
                                "siblings": siblings,
                            })
                            .to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }

                        if let Some(tree_rest) =
                            path.strip_prefix(&format!("/api/models/{s_repo}/tree/{s_sha}"))
                        {
                            let prefix = tree_rest.trim_matches('/');
                            let mut entries = Vec::new();
                            let mut seen_dirs = std::collections::HashSet::new();
                            for (name, data) in s_files.iter() {
                                let rel = if prefix.is_empty() {
                                    Some(name.as_str())
                                } else {
                                    name.strip_prefix(&format!("{prefix}/"))
                                };
                                let Some(rel) = rel else {
                                    continue;
                                };
                                if let Some((dir_name, _)) = rel.split_once('/') {
                                    let dir_path = if prefix.is_empty() {
                                        dir_name.to_string()
                                    } else {
                                        format!("{prefix}/{dir_name}")
                                    };
                                    if seen_dirs.insert(dir_path.clone()) {
                                        entries.push(json!({
                                            "type": "directory",
                                            "path": dir_path,
                                        }));
                                    }
                                } else {
                                    entries.push(json!({
                                        "type": "file",
                                        "path": name,
                                        "size": data.len() as u64,
                                    }));
                                }
                            }
                            let body = Value::Array(entries).to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }

                        let resolve_prefix = format!("/{s_repo}/resolve/{s_sha}/");
                        if let Some(file_rel) = path.strip_prefix(&resolve_prefix) {
                            if let Some(data) = s_files.get(file_rel) {
                                let total = data.len();
                                if let Some(ref rh) = range_hdr {
                                    s_ranges
                                        .lock()
                                        .unwrap()
                                        .push((file_rel.to_string(), rh.clone()));
                                    let rest = rh.strip_prefix("bytes=").unwrap_or("0-0");
                                    let (a, b) = rest.split_once('-').unwrap_or(("0", "0"));
                                    let start: usize = a.parse().unwrap_or(0);
                                    let end_req: usize = b.parse().unwrap_or(total - 1);
                                    let end = end_req.min(total.saturating_sub(1));
                                    let slice = &data[start..=end];
                                    *s_served
                                        .lock()
                                        .unwrap()
                                        .entry(file_rel.to_string())
                                        .or_insert(0) += slice.len() as u64;
                                    let head = format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        slice.len()
                                    );
                                    let _ = stream.write_all(head.as_bytes());
                                    let _ = stream.write_all(slice);
                                } else {
                                    s_full.fetch_add(1, Ordering::SeqCst);
                                    *s_served
                                        .lock()
                                        .unwrap()
                                        .entry(file_rel.to_string())
                                        .or_insert(0) += total as u64;
                                    let head = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                                    );
                                    let _ = stream.write_all(head.as_bytes());
                                    let _ = stream.write_all(data);
                                }
                                continue;
                            }
                        }

                        let _ = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                });

                Self {
                    endpoint: format!("http://{addr}"),
                    stop,
                    addr,
                    bytes_served_by_path,
                    range_headers,
                    full_get_count,
                    join: Some(join),
                }
            }
        }

        impl Drop for RangeMockServer {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::SeqCst);
                let _ = std::net::TcpStream::connect(self.addr);
                if let Some(j) = self.join.take() {
                    let _ = j.join();
                }
            }
        }

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        // --- Part 1: 2-shard split-PLE qwen4exp (`:IQ3_XXS`) + root qwen3vl_merger mmproj ---
        // Use 2,048 rows/head * 16 heads = 32,768 rows (~2.95 MiB) for PLE Shard 2 so
        // Shard 2 exceeds the 1 MiB initial Range window and proves 0 payload tail bytes are fetched.
        let (q_s1_bytes, q_s2_bytes, q_bb_tensor_bytes, q_ple_tensor_bytes) =
            gguf_test_fixtures::build_qwen4exp_split_ple_bytes(
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
                gguf_test_fixtures::GGML_TYPE_Q2_0,
                2_048,
            );
        let (q_mm_bytes, q_mm_tensor_bytes) = gguf_test_fixtures::build_qwen4exp_mmproj_bytes(
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            256,
        );
        assert!(
            q_s2_bytes.len() > 2 * 1024 * 1024,
            "Shard 2 PLE must exceed 2 MiB to prove bounded Range header fetch skips payload tail"
        );

        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut q_files = HashMap::new();
        q_files.insert(
            "IQ3_XXS/Qwen3.8-IQ3_XXS-00001-of-00002.gguf".to_string(),
            q_s1_bytes.clone(),
        );
        q_files.insert(
            "IQ3_XXS/Qwen3.8-IQ3_XXS-00002-of-00002.gguf".to_string(),
            q_s2_bytes.clone(),
        );
        q_files.insert("mmproj-Qwen3.8-BF16.gguf".to_string(), q_mm_bytes.clone());

        let q_server = RangeMockServer::start("owner/qwen4exp-gguf", sha, q_files);
        let q_cache = std::env::temp_dir().join(format!(
            "genie-planner-remote-qwen4-cache-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&q_cache);
        let q_client = hf_hub::HFClient::builder()
            .endpoint(&q_server.endpoint)
            .cache_dir(&q_cache)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let q_spec = hub::parse_hf_repo_spec("owner/qwen4exp-gguf:IQ3_XXS").unwrap();
        let q_meta = rt
            .block_on(hub::fetch_remote_gguf_metadata_with_client_async(
                &q_client, &q_spec,
            ))
            .expect("remote qwen4exp GGUF metadata fetch succeeds");

        assert_eq!(
            q_server.full_get_count.load(Ordering::SeqCst),
            0,
            "uncached remote GGUF planning must NEVER issue a full-file GET"
        );
        let served = q_server.bytes_served_by_path.lock().unwrap().clone();
        let s2_served = served
            .get("IQ3_XXS/Qwen3.8-IQ3_XXS-00002-of-00002.gguf")
            .copied()
            .unwrap_or(0);
        assert!(
            s2_served <= 1024 * 1024 && s2_served < q_s2_bytes.len() as u64,
            "Shard 2 PLE Range fetch must stop at bounded header window (served={s2_served}, file_len={})",
            q_s2_bytes.len()
        );
        assert!(
            !q_server.range_headers.lock().unwrap().is_empty(),
            "Range header requests must be recorded"
        );

        let q_profile = ModelProfile::from_remote_gguf_metadata(&q_meta, GgufAuxOptions::default())
            .expect("from_remote_gguf_metadata for qwen4exp succeeds");
        assert!(q_profile.is_remote);
        assert_eq!(q_profile.architecture, ModelArchitecture::Qwen4Moe);
        assert_eq!(q_profile.quant_label, "IQ3_XXS");
        assert_eq!(
            q_profile.resident_weight_bytes,
            q_bb_tensor_bytes + q_mm_tensor_bytes
        );
        assert_eq!(q_profile.disk_backed_weight_bytes, q_ple_tensor_bytes);
        assert_eq!(q_profile.disk_backed_label, Some("PLE (NVMe IQ4_NL)"));
        assert_eq!(
            q_profile.total_download_bytes,
            q_s1_bytes.len() as u64 + q_s2_bytes.len() as u64 + q_mm_bytes.len() as u64
        );

        // `--no-vision` drops remote mmproj bytes from GPU UMA and download bytes.
        let q_no_vision = ModelProfile::from_remote_gguf_metadata(
            &q_meta,
            GgufAuxOptions {
                extra_gguf_shards: &[],
                mmproj_path: None,
                disable_vision: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("from_remote_gguf_metadata with --no-vision succeeds");
        assert_eq!(q_no_vision.resident_weight_bytes, q_bb_tensor_bytes);
        assert_eq!(q_no_vision.disk_backed_weight_bytes, q_ple_tensor_bytes);
        assert_eq!(
            q_no_vision.total_download_bytes,
            q_s1_bytes.len() as u64 + q_s2_bytes.len() as u64
        );

        // --- Part 2: Flat multi-quant deepseek41 (`:IQ1_S`) + shared Engram + mmproj ---
        let (d_bb_bytes, d_ple_bytes, d_mm_bytes, d_bb_tensor, d_ple_tensor, d_mm_tensor) =
            gguf_test_fixtures::build_deepseek41_remote_fixture_bytes(
                gguf_test_fixtures::GGML_TYPE_IQ1_S,
            );
        let mut d_files = HashMap::new();
        d_files.insert("DeepSeek-IQ1_S.gguf".to_string(), d_bb_bytes.clone());
        d_files.insert("DeepSeek-IQ2_XXS.gguf".to_string(), d_bb_bytes.clone());
        d_files.insert("Engram-IQ4_NL.gguf".to_string(), d_ple_bytes.clone());
        d_files.insert("mmproj-DeepSeek-BF16.gguf".to_string(), d_mm_bytes.clone());

        let d_server = RangeMockServer::start("owner/dsv4-gguf", sha, d_files);
        let d_cache = std::env::temp_dir().join(format!(
            "genie-planner-remote-dsv4-cache-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d_cache);
        let d_client = hf_hub::HFClient::builder()
            .endpoint(&d_server.endpoint)
            .cache_dir(&d_cache)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let d_spec = hub::parse_hf_repo_spec("owner/dsv4-gguf:IQ1_S").unwrap();
        let d_meta = rt
            .block_on(hub::fetch_remote_gguf_metadata_with_client_async(
                &d_client, &d_spec,
            ))
            .expect("remote deepseek41 GGUF metadata fetch succeeds");
        assert_eq!(d_server.full_get_count.load(Ordering::SeqCst), 0);

        let d_profile = ModelProfile::from_remote_gguf_metadata(&d_meta, GgufAuxOptions::default())
            .expect("from_remote_gguf_metadata for deepseek41 succeeds");
        assert!(d_profile.is_remote);
        assert_eq!(d_profile.architecture, ModelArchitecture::DeepSeekV4Flash);
        assert_eq!(d_profile.quant_label, "IQ1_S");
        assert_eq!(d_profile.resident_weight_bytes, d_bb_tensor + d_mm_tensor);
        assert_eq!(d_profile.disk_backed_weight_bytes, d_ple_tensor);

        let _ = std::fs::remove_dir_all(&q_cache);
        let _ = std::fs::remove_dir_all(&d_cache);
    }

    #[test]
    fn qwen4_gguf_hotset_weights_digest_matches_engine_derive_key() {
        let base = std::env::temp_dir().join(format!(
            "genie-planner-qwen4-gguf-hotset-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let model_dir = base.join("IQ3_XXS");
        let aux_dir = base.join("aux");
        let cold_dir = base.join("cold");
        let ns_dir = cold_dir.join("ns-qwen4-gguf");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&aux_dir).unwrap();
        std::fs::create_dir_all(&ns_dir).unwrap();

        let (shard1, shard2, _, _) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &model_dir,
            "Qwen3.8-IQ3_XXS",
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q2_0,
        );
        // Move Shard 2 into an explicit auxiliary directory to prove `extra_gguf_shards`
        // is threaded into `resolve_local_weights_digest_for_hotset` and `probe_local_expert_hotset`.
        let external_ple = aux_dir.join("external-ple.gguf");
        std::fs::rename(&shard2, &external_ple).unwrap();

        let weights = qwen4::Qwen4GgufWeights::open_with_auxiliary(
            &shard1,
            std::slice::from_ref(&external_ple),
        )
        .expect("open synthetic qwen4exp GGUF with external PLE");
        let expected_key = engine::derive_qwen4_gguf_weights_key(&weights);
        let planner_key = resolve_local_weights_digest_for_hotset(
            &shard1,
            std::slice::from_ref(&external_ple),
            ModelArchitecture::Qwen4Moe,
        )
        .expect("resolve_local_weights_digest_for_hotset must succeed for qwen4exp GGUF");
        assert_eq!(
            planner_key, expected_key,
            "planner hotset weights_digest must match engine::derive_qwen4_gguf_weights_key verbatim"
        );

        let profile = ModelProfile::from_local_path_with_gguf_options(
            &shard1,
            GgufAuxOptions {
                extra_gguf_shards: std::slice::from_ref(&external_ple),
                mmproj_path: None,
                disable_vision: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("from_local_path_with_gguf_options must succeed");
        assert!(!profile.moe_layer_specs.is_empty());
        let num_layers = profile.moe_layer_specs.len();
        let num_experts = profile.moe_layer_specs[0].num_experts;
        let top_k = profile.moe_layer_specs[0].top_k;
        let hotset = blocks::ExpertHotsetProfile {
            version: 2,
            weights_digest: expected_key.clone(),
            num_layers,
            num_experts,
            layers: (0..num_layers)
                .map(|layer| blocks::LayerHotset {
                    layer,
                    hot_experts: (0..top_k.min(num_experts) as u32).collect(),
                    sorted_mass: vec![1.0 / (num_experts as f32); num_experts],
                })
                .collect(),
        };
        hotset
            .save_atomic(&ns_dir.join(blocks::EXPERT_HOTSET_FILENAME))
            .unwrap();

        let probed = probe_local_expert_hotset(
            &shard1,
            std::slice::from_ref(&external_ple),
            &profile,
            ExpertResidencyPolicy::Auto,
            Some(&cold_dir),
        )
        .expect("probe_local_expert_hotset must match persisted qwen4exp GGUF hotset");
        assert_eq!(probed.weights_digest, expected_key);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn remote_gguf_metadata_honors_explicit_local_ple_and_rejects_deepstack_mmproj() {
        let base = std::env::temp_dir().join(format!(
            "genie-planner-remote-ple-deepstack-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // Build synthetic remote qwen4exp Shard 1 + Shard 2 (PLE).
        let (s1_bytes, s2_bytes, bb_tensor_bytes, _remote_ple_tensor_bytes) =
            gguf_test_fixtures::build_qwen4exp_split_ple_bytes(
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
                gguf_test_fixtures::GGML_TYPE_Q2_0,
                128,
            );
        let s1_file = blocks::gguf::GgufFile::from_bytes(&s1_bytes).unwrap();
        let s2_file = blocks::gguf::GgufFile::from_bytes(&s2_bytes).unwrap();
        let shard_set =
            blocks::gguf::GgufShardSet::from_files(vec![s1_file], vec![s2_file]).unwrap();

        // Write an explicit local PLE-only shard with a distinct row count so its byte_len differs.
        let local_ple_path = base.join("local-ple.gguf");
        let local_ple_tensor_bytes =
            gguf_test_fixtures::write_qwen4exp_ple_shard(&local_ple_path, 4_096);

        let remote_meta = hub::RemoteGgufMetadata {
            spec: hub::parse_hf_repo_spec("owner/qwen4exp-gguf:IQ3_XXS").unwrap(),
            revision: "main".to_string(),
            primary_path: "IQ3_XXS/Qwen3.8-IQ3_XXS-00001-of-00002.gguf".to_string(),
            primary_size_bytes: s1_bytes.len() as u64,
            shard_set,
            backbone_shards: vec![(
                "IQ3_XXS/Qwen3.8-IQ3_XXS-00001-of-00002.gguf".to_string(),
                s1_bytes.len() as u64,
            )],
            ple_path: Some("IQ3_XXS/Qwen3.8-IQ3_XXS-00002-of-00002.gguf".to_string()),
            ple_size_bytes: Some(s2_bytes.len() as u64),
            mmproj_path: None,
            mmproj_file: None,
            mmproj_size_bytes: None,
            drafter_path: None,
            drafter_size_bytes: None,
            drafter_file: None,
        };

        let profile = ModelProfile::from_remote_gguf_metadata(
            &remote_meta,
            GgufAuxOptions {
                extra_gguf_shards: std::slice::from_ref(&local_ple_path),
                mmproj_path: None,
                disable_vision: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("from_remote_gguf_metadata with explicit local --ple succeeds");
        assert_eq!(profile.resident_weight_bytes, bb_tensor_bytes);
        assert_eq!(profile.disk_backed_weight_bytes, local_ple_tensor_bytes);
        assert_eq!(profile.disk_backed_label, Some("PLE (NVMe IQ4_NL)"));
        assert_eq!(
            profile.total_download_bytes,
            s1_bytes.len() as u64,
            "explicit local --ple must zero out remote ple_download_bytes"
        );

        // Build a qwen3vl_merger mmproj with a `v.deepstack.0.weight` tensor and verify
        // both `validate_qwen4_mmproj_header` and `remote_mmproj_compatible_bytes` reject it.
        let deepstack_path = base.join("mmproj-deepstack.gguf");
        let mut ds_bytes = Vec::new();
        {
            use blocks::gguf::{GGUF_MAGIC, GGUF_VERSION_3};
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            };
            let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
                push_str(buf, k);
                buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
                push_str(buf, v);
            };
            let push_kv_u64 = |buf: &mut Vec<u8>, k: &str, v: u64| {
                push_str(buf, k);
                buf.extend_from_slice(&10u32.to_le_bytes()); // UINT64 (tests as_u64_lossless!)
                buf.extend_from_slice(&v.to_le_bytes());
            };
            let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
                push_str(buf, k);
                buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
                buf.push(u8::from(v));
            };
            let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
                push_str(buf, k);
                buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
                buf.extend_from_slice(&v.to_le_bytes());
            };
            let push_kv_arr_f32 = |buf: &mut Vec<u8>, k: &str, vs: &[f32]| {
                push_str(buf, k);
                buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
                buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
                buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for v in vs {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            };
            ds_bytes.extend_from_slice(&GGUF_MAGIC);
            ds_bytes.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
            ds_bytes.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
            ds_bytes.extend_from_slice(&15u64.to_le_bytes()); // 15 KV entries
            push_kv_str(&mut ds_bytes, "general.type", "mmproj");
            push_kv_str(&mut ds_bytes, "general.architecture", "clip");
            push_kv_bool(&mut ds_bytes, "clip.has_vision_encoder", true);
            push_kv_str(
                &mut ds_bytes,
                "clip.projector_type",
                qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE,
            );
            push_kv_u64(&mut ds_bytes, "clip.vision.projection_dim", 256);
            push_kv_u64(&mut ds_bytes, "clip.vision.embedding_length", 128);
            push_kv_u64(&mut ds_bytes, "clip.vision.feed_forward_length", 256);
            push_kv_u64(&mut ds_bytes, "clip.vision.patch_size", 16);
            push_kv_u64(&mut ds_bytes, "clip.vision.image_size", 768);
            push_kv_arr_f32(&mut ds_bytes, "clip.vision.image_mean", &[0.5, 0.5, 0.5]);
            push_kv_arr_f32(&mut ds_bytes, "clip.vision.image_std", &[0.5, 0.5, 0.5]);
            push_kv_f32(
                &mut ds_bytes,
                "clip.vision.attention.layer_norm_epsilon",
                1e-6,
            );
            push_kv_u64(&mut ds_bytes, "clip.vision.block_count", 1);
            push_kv_u64(&mut ds_bytes, "clip.vision.attention.head_count", 4);
            push_kv_u64(&mut ds_bytes, "clip.vision.spatial_merge_size", 2);
            // Tensor 1: 2D vision matrix `v.blk.0.attn_qkv.weight`, shape [16, 16], BF16 (512 bytes), offset 0
            push_str(&mut ds_bytes, "v.blk.0.attn_qkv.weight");
            ds_bytes.extend_from_slice(&2u32.to_le_bytes());
            ds_bytes.extend_from_slice(&16u64.to_le_bytes());
            ds_bytes.extend_from_slice(&16u64.to_le_bytes());
            ds_bytes.extend_from_slice(&gguf_test_fixtures::GGML_TYPE_BF16.to_le_bytes());
            ds_bytes.extend_from_slice(&0u64.to_le_bytes());
            // Tensor 2: `v.deepstack.0.weight`, shape [16], F32 (64 bytes), offset 512
            push_str(&mut ds_bytes, "v.deepstack.0.weight");
            ds_bytes.extend_from_slice(&1u32.to_le_bytes());
            ds_bytes.extend_from_slice(&16u64.to_le_bytes());
            ds_bytes.extend_from_slice(&0u32.to_le_bytes());
            ds_bytes.extend_from_slice(&512u64.to_le_bytes());
            let pad = (32 - (ds_bytes.len() % 32)) % 32;
            ds_bytes.resize(ds_bytes.len() + pad, 0);
            ds_bytes.resize(ds_bytes.len() + 512 + 64, 0);
        }
        std::fs::write(&deepstack_path, &ds_bytes).unwrap();

        let ds_file = blocks::gguf::GgufFile::open(&deepstack_path).unwrap();
        assert_eq!(
            remote_mmproj_compatible_bytes(&ds_file, qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE, 256),
            0,
            "remote_mmproj_compatible_bytes must reject deepstack mmproj"
        );
        let ds_meta = blocks::gguf::inspect_mmproj_gguf(&deepstack_path).unwrap();
        let ds_err = validate_qwen4_mmproj_header(&deepstack_path, &ds_meta, 256)
            .expect_err("validate_qwen4_mmproj_header must reject deepstack mmproj");
        assert!(ds_err.contains("deepstack"), "got: {ds_err}");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn auto_planner_steps_down_to_hqk4v3_only_under_tight_uma_on_supported_architectures() {
        let mut q35 = mock_qwen35_27b_profile();
        assert!(q35.supports_hqk4v3_kv());

        // 1. Generous 128 GiB host: stays on lossless BF16 KV (no regression to default).
        let host_128 = mock_host(128, true);
        let plan_128 = plan_runtime(&host_128, &q35, &PlannerConstraints::default());
        assert_eq!(plan_128.kv_format, KvFormat::Bf16);
        assert!(
            plan_128
                .context_matrix
                .iter()
                .any(|r| r.kv_format == KvFormat::HqK4V3),
            "HqK4V3-capable profile must include an HqK4V3 row in context_matrix"
        );

        // 2. Tight UMA where BF16 and INT8 cannot hit 256K target context, but HqK4V3 can:
        //    size resident weights so remaining safe budget fits HqK4V3 (~2.28x smaller than INT8)
        //    while remaining below INT8's 256K requirement.
        let host_36 = mock_host(36, true);
        let safe_36 = host_36.safe_budget_bytes();
        let req_int8 = estimate_non_moe_runtime_bytes(
            &q35,
            0,
            0,
            KvFormat::Int8,
            CachedStateFormat::Int8,
            1,
            262_144,
            false,
            SpeculativeBudgetMode {
                disabled: true,
                native_mtp_active: false,
            },
            PlannerMode::Serve,
            0,
        );
        let req_hq = estimate_non_moe_runtime_bytes(
            &q35,
            0,
            0,
            KvFormat::HqK4V3,
            CachedStateFormat::Int8,
            1,
            262_144,
            false,
            SpeculativeBudgetMode {
                disabled: true,
                native_mtp_active: false,
            },
            PlannerMode::Serve,
            0,
        );
        assert!(req_int8 > req_hq, "HqK4V3 must use less UMA than INT8");
        // Pick weights midway between (safe_36 - req_int8) and (safe_36 - req_hq).
        let midpoint = (req_int8 + req_hq) / 2;
        q35.resident_weight_bytes = safe_36.saturating_sub(midpoint);
        let tight_constraints = PlannerConstraints {
            context: Some(262_144),
            concurrency: Some(1),
            prefix_cache_enabled: false,
            speculative_disabled: true,
            ..Default::default()
        };
        let plan_tight = plan_runtime(&host_36, &q35, &tight_constraints);
        assert_eq!(
            plan_tight.kv_format,
            KvFormat::HqK4V3,
            "expected Tier 4 HqK4V3 fallback when BF16 and INT8 cannot fit 256K"
        );
        assert!(plan_tight.hits_target_context);
        assert!(
            plan_tight
                .rationale
                .iter()
                .any(|line| line.contains("HQK4V3")),
            "rationale must report HQK4V3 step-down: {:?}",
            plan_tight.rationale
        );

        // 3. Explicit --kv-format int8 overrides Tier 4 auto selection.
        let explicit_int8 = PlannerConstraints {
            kv_format: Some(KvFormat::Int8),
            ..tight_constraints.clone()
        };
        let plan_explicit = plan_runtime(&host_36, &q35, &explicit_int8);
        assert_eq!(plan_explicit.kv_format, KvFormat::Int8);

        // 4. Unsupported head_dim (64) or unsupported architecture (Qwen4Moe) never select HqK4V3.
        let mut bad_hd = q35.clone();
        bad_hd.head_dim = 64;
        assert!(!bad_hd.supports_hqk4v3_kv());
        let plan_bad_hd = plan_runtime(&host_36, &bad_hd, &tight_constraints);
        assert_ne!(plan_bad_hd.kv_format, KvFormat::HqK4V3);

        let mut q4 = mock_qwen4_profile(20);
        q4.resident_weight_bytes = q35.resident_weight_bytes;
        assert!(!q4.supports_hqk4v3_kv());
        let plan_q4 = plan_runtime(&host_36, &q4, &tight_constraints);
        assert_ne!(plan_q4.kv_format, KvFormat::HqK4V3);
        assert!(!plan_q4
            .context_matrix
            .iter()
            .any(|r| r.kv_format == KvFormat::HqK4V3));

        // 5. Explicit --kv-format hqk4v3 on unsupported head_dim or architecture fails budget
        //    and emits a clear diagnostic warning and rationale.
        let explicit_hq = PlannerConstraints {
            kv_format: Some(KvFormat::HqK4V3),
            ..tight_constraints
        };
        let plan_bad_hd_hq = plan_runtime(&host_128, &bad_hd, &explicit_hq);
        assert!(!plan_bad_hd_hq.fits_safe_budget);
        assert!(!plan_bad_hd_hq.hits_target_context);
        assert!(
            plan_bad_hd_hq
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("hqk4v3") && w.contains("head_dim=64")),
            "expected hqk4v3 unsupported warning for head_dim=64, got: {:?}",
            plan_bad_hd_hq.warning
        );
        assert!(
            plan_bad_hd_hq
                .rationale
                .iter()
                .any(|line| line.contains("hqk4v3")),
            "expected hqk4v3 diagnostic in rationale: {:?}",
            plan_bad_hd_hq.rationale
        );

        let plan_q4_hq = plan_runtime(&host_128, &q4, &explicit_hq);
        assert!(!plan_q4_hq.fits_safe_budget);
        assert!(!plan_q4_hq.hits_target_context);
        assert!(
            plan_q4_hq
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("hqk4v3") && w.contains("qwen4_moe")),
            "expected hqk4v3 unsupported warning for qwen4_moe, got: {:?}",
            plan_q4_hq.warning
        );
        assert!(
            plan_q4_hq
                .rationale
                .iter()
                .any(|line| line.contains("hqk4v3")),
            "expected hqk4v3 diagnostic in rationale: {:?}",
            plan_q4_hq.rationale
        );
    }

    #[test]
    fn gguf_planner_local_and_remote_range_parity_across_all_five_architectures() {
        let root =
            std::env::temp_dir().join(format!("genie-planner-5arch-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let assert_local_remote_parity =
            |label: &str, local: &ModelProfile, remote: &ModelProfile| {
                assert_eq!(
                    local.architecture, remote.architecture,
                    "{label}: architecture"
                );
                assert_eq!(
                    local.quant_label, remote.quant_label,
                    "{label}: quant_label"
                );
                assert_eq!(
                    local.resident_weight_bytes, remote.resident_weight_bytes,
                    "{label}: resident_weight_bytes"
                );
                assert_eq!(
                    local.non_expert_weight_bytes, remote.non_expert_weight_bytes,
                    "{label}: non_expert_weight_bytes"
                );
                assert_eq!(
                    local.routed_expert_weight_bytes, remote.routed_expert_weight_bytes,
                    "{label}: routed_expert_weight_bytes"
                );
                assert_eq!(
                    local.moe_layer_specs.len(),
                    remote.moe_layer_specs.len(),
                    "{label}: moe_layer_specs len"
                );
                for (i, (a, b)) in local
                    .moe_layer_specs
                    .iter()
                    .zip(remote.moe_layer_specs.iter())
                    .enumerate()
                {
                    assert_eq!(
                        a.num_experts, b.num_experts,
                        "{label} layer {i}: num_experts"
                    );
                    assert_eq!(a.top_k, b.top_k, "{label} layer {i}: top_k");
                    assert_eq!(
                        a.bytes_per_expert, b.bytes_per_expert,
                        "{label} layer {i}: bytes_per_expert"
                    );
                }
                assert_eq!(
                    local.disk_backed_weight_bytes, remote.disk_backed_weight_bytes,
                    "{label}: disk_backed_weight_bytes"
                );
                assert_eq!(
                    local.disk_backed_label, remote.disk_backed_label,
                    "{label}: disk_backed_label"
                );
                assert_eq!(
                    local.lazy_vision_weight_bytes, remote.lazy_vision_weight_bytes,
                    "{label}: lazy_vision_weight_bytes"
                );
                assert_eq!(
                    local.bundled_speculator_bytes, remote.bundled_speculator_bytes,
                    "{label}: bundled_speculator_bytes"
                );
                assert_eq!(
                    local.full_attention_layers, remote.full_attention_layers,
                    "{label}: full_attention_layers"
                );
                assert_eq!(local.gdn_layers, remote.gdn_layers, "{label}: gdn_layers");
                assert_eq!(
                    local.kv_bytes_per_token(KvFormat::Bf16),
                    remote.kv_bytes_per_token(KvFormat::Bf16),
                    "{label}: kv_bytes_per_token"
                );
                assert_eq!(
                    local.session_state_bytes_per_lane(8192, KvFormat::Bf16),
                    remote.session_state_bytes_per_lane(8192, KvFormat::Bf16),
                    "{label}: session_state_bytes_per_lane"
                );
            };

        // 1. deepseek41
        {
            let dir = root.join("dsv4");
            std::fs::create_dir_all(&dir).unwrap();
            let (bb, ple, mm, _, _, _) = gguf_test_fixtures::build_deepseek41_remote_fixture_bytes(
                gguf_test_fixtures::GGML_TYPE_IQ1_M,
            );
            let bb_path = dir.join("DeepSeek-V4.1-IQ1_M.gguf");
            let ple_path = dir.join("DeepSeek-V4.1-Engram-IQ4_NL.gguf");
            let mm_path = dir.join("mmproj-DeepSeek-V4.1-BF16.gguf");
            std::fs::write(&bb_path, &bb).unwrap();
            std::fs::write(&ple_path, &ple).unwrap();
            std::fs::write(&mm_path, &mm).unwrap();

            let local = ModelProfile::from_local_path_with_gguf_options(
                &bb_path,
                GgufAuxOptions::default(),
            )
            .expect("local deepseek41");
            let shard_set = blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&bb).unwrap()],
                vec![blocks::gguf::GgufFile::from_bytes(&ple).unwrap()],
            )
            .unwrap();
            let remote_meta = hub::RemoteGgufMetadata {
                spec: hub::parse_hf_repo_spec("owner/deepseek41:IQ1_M").unwrap(),
                revision: "main".to_string(),
                primary_path: "DeepSeek-V4.1-IQ1_M.gguf".to_string(),
                primary_size_bytes: bb.len() as u64,
                backbone_shards: vec![("DeepSeek-V4.1-IQ1_M.gguf".to_string(), bb.len() as u64)],
                shard_set,
                ple_path: Some("DeepSeek-V4.1-Engram-IQ4_NL.gguf".to_string()),
                ple_size_bytes: Some(ple.len() as u64),
                mmproj_path: Some("mmproj-DeepSeek-V4.1-BF16.gguf".to_string()),
                mmproj_size_bytes: Some(mm.len() as u64),
                mmproj_file: Some(blocks::gguf::GgufFile::from_bytes(&mm).unwrap()),
                drafter_path: None,
                drafter_size_bytes: None,
                drafter_file: None,
            };
            let remote =
                ModelProfile::from_remote_gguf_metadata(&remote_meta, GgufAuxOptions::default())
                    .expect("remote deepseek41");
            assert_local_remote_parity("deepseek41", &local, &remote);
        }

        // 2. qwen4exp (BF16 PLE & Q8_0 PLE)
        for (tag, ple_ty, expected_label) in [
            (
                "bf16",
                gguf_test_fixtures::GGML_TYPE_BF16,
                "PLE (NVMe BF16)",
            ),
            (
                "q8_0",
                gguf_test_fixtures::GGML_TYPE_Q8_0,
                "PLE (NVMe Q8_0)",
            ),
        ] {
            let dir = root.join(format!("qwen4-{tag}"));
            std::fs::create_dir_all(&dir).unwrap();
            let (s1, _s2_iq4, bb_bytes, _) = gguf_test_fixtures::build_qwen4exp_split_ple_bytes(
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
                gguf_test_fixtures::GGML_TYPE_Q2_0,
                2_048,
            );
            let s1_path = dir.join("Swift-Qwen4-IQ3_XXS-00001-of-00002.gguf");
            let ple_path = dir.join("Swift-Qwen4-PLE.gguf");
            let mm_path = dir.join("mmproj-Qwen4-BF16.gguf");
            std::fs::write(&s1_path, &s1).unwrap();
            let ple_bytes =
                gguf_test_fixtures::write_qwen4exp_ple_shard_with_type(&ple_path, 2_048, ple_ty);
            let (mm, mm_bytes) = gguf_test_fixtures::build_qwen4exp_mmproj_bytes(
                256,
                gguf_test_fixtures::GGML_TYPE_BF16,
                32,
            );
            std::fs::write(&mm_path, &mm).unwrap();

            let local = ModelProfile::from_local_path_with_gguf_options(
                &s1_path,
                GgufAuxOptions {
                    extra_gguf_shards: std::slice::from_ref(&ple_path),
                    mmproj_path: None,
                    disable_vision: false,
                    ..GgufAuxOptions::default()
                },
            )
            .expect("local qwen4exp");
            assert_eq!(local.resident_weight_bytes, bb_bytes + mm_bytes);
            assert_eq!(local.disk_backed_weight_bytes, ple_bytes);
            assert_eq!(local.disk_backed_label, Some(expected_label));

            let ple_raw = std::fs::read(&ple_path).unwrap();
            let shard_set = blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&s1).unwrap()],
                vec![blocks::gguf::GgufFile::from_bytes(&ple_raw).unwrap()],
            )
            .unwrap();
            let remote_meta = hub::RemoteGgufMetadata {
                spec: hub::parse_hf_repo_spec("ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS")
                    .unwrap(),
                revision: "main".to_string(),
                primary_path: "Swift-Qwen4-IQ3_XXS-00001-of-00002.gguf".to_string(),
                primary_size_bytes: s1.len() as u64,
                backbone_shards: vec![(
                    "Swift-Qwen4-IQ3_XXS-00001-of-00002.gguf".to_string(),
                    s1.len() as u64,
                )],
                shard_set,
                ple_path: Some("Swift-Qwen4-PLE.gguf".to_string()),
                ple_size_bytes: Some(ple_raw.len() as u64),
                mmproj_path: Some("mmproj-Qwen4-BF16.gguf".to_string()),
                mmproj_size_bytes: Some(mm.len() as u64),
                mmproj_file: Some(blocks::gguf::GgufFile::from_bytes(&mm).unwrap()),
                drafter_path: None,
                drafter_size_bytes: None,
                drafter_file: None,
            };
            let remote =
                ModelProfile::from_remote_gguf_metadata(&remote_meta, GgufAuxOptions::default())
                    .expect("remote qwen4exp");
            assert_local_remote_parity(&format!("qwen4exp-{tag}"), &local, &remote);
        }

        // 3. hy_v4_flash (Q1_0 MoE + BF16 Engram NVMe + hy_v4_flash mmproj + DFly2.1 GGUF)
        {
            let dir = root.join("hy4");
            std::fs::create_dir_all(&dir).unwrap();
            let (bb, bb_bytes, routed_bytes) = gguf_test_fixtures::build_hy4_flash_gguf_bytes(
                gguf_test_fixtures::GGML_TYPE_Q1_0,
                gguf_test_fixtures::GGML_TYPE_Q8_0,
            );
            let (engram, engram_bytes) = gguf_test_fixtures::build_hy4_engram_bf16_bytes(4_096);
            let (mm, mm_bytes) = gguf_test_fixtures::build_mmproj_with_key_bytes(
                "clip.projector_type",
                hy4_flash::HY4_MMPROJ_PROJECTOR_TYPE,
                256,
                gguf_test_fixtures::GGML_TYPE_BF16,
            );
            let dfly =
                gguf_test_fixtures::build_hy4_dfly_bytes(256, gguf_test_fixtures::GGML_TYPE_BF16);
            let bb_path = dir.join("Hy4.1-flash-IQ2_S.gguf");
            let engram_path = dir.join("Hy4.1-flash-Engram-BF16.gguf");
            let mm_path = dir.join("mmproj-Hy4.1-flash-BF16.gguf");
            let dfly_path = dir.join("dfly-Hy4.1-flash-BF16.gguf");
            std::fs::write(&bb_path, &bb).unwrap();
            std::fs::write(&engram_path, &engram).unwrap();
            std::fs::write(&mm_path, &mm).unwrap();
            std::fs::write(&dfly_path, &dfly).unwrap();

            let local = ModelProfile::from_local_path_with_gguf_options(
                &bb_path,
                GgufAuxOptions::default(),
            )
            .expect("local hy_v4_flash");
            assert_eq!(local.architecture, ModelArchitecture::Hy4Flash);
            assert_eq!(local.quant_label, "Q1_0");
            assert_eq!(local.resident_weight_bytes, bb_bytes);
            assert_eq!(local.routed_expert_weight_bytes, Some(routed_bytes));
            assert_eq!(local.disk_backed_weight_bytes, engram_bytes);
            assert_eq!(local.disk_backed_label, Some("Engram (NVMe BF16)"));
            assert_eq!(local.lazy_vision_weight_bytes, mm_bytes);
            assert_eq!(local.bundled_speculator_bytes, dfly.len() as u64);

            let shard_set = blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&bb).unwrap()],
                vec![blocks::gguf::GgufFile::from_bytes(&engram).unwrap()],
            )
            .unwrap();
            let remote_meta = hub::RemoteGgufMetadata {
                spec: hub::parse_hf_repo_spec("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S")
                    .unwrap(),
                revision: "main".to_string(),
                primary_path: "Hy4.1-flash-IQ2_S.gguf".to_string(),
                primary_size_bytes: bb.len() as u64,
                backbone_shards: vec![("Hy4.1-flash-IQ2_S.gguf".to_string(), bb.len() as u64)],
                shard_set,
                ple_path: Some("Hy4.1-flash-Engram-BF16.gguf".to_string()),
                ple_size_bytes: Some(engram.len() as u64),
                mmproj_path: Some("mmproj-Hy4.1-flash-BF16.gguf".to_string()),
                mmproj_size_bytes: Some(mm.len() as u64),
                mmproj_file: Some(blocks::gguf::GgufFile::from_bytes(&mm).unwrap()),
                drafter_path: Some("dfly-Hy4.1-flash-BF16.gguf".to_string()),
                drafter_size_bytes: Some(dfly.len() as u64),
                drafter_file: Some(blocks::gguf::GgufFile::from_bytes(&dfly).unwrap()),
            };
            let remote =
                ModelProfile::from_remote_gguf_metadata(&remote_meta, GgufAuxOptions::default())
                    .expect("remote hy_v4_flash");
            assert_local_remote_parity("hy_v4_flash", &local, &remote);
        }

        // 4. nemochonk (2-matrix IQ3_XXS/IQ3_S MoE + lazy pixtral mmproj)
        {
            let dir = root.join("nemochonk");
            std::fs::create_dir_all(&dir).unwrap();
            let (bb, bb_bytes, routed_bytes) = gguf_test_fixtures::build_nemochonk_gguf_bytes(
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
                gguf_test_fixtures::GGML_TYPE_IQ3_S,
                gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            );
            let (mm, mm_bytes) = gguf_test_fixtures::build_mmproj_with_key_bytes(
                "clip.projector_type",
                mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE,
                256,
                gguf_test_fixtures::GGML_TYPE_BF16,
            );
            let bb_path = dir.join("NemoChonk-IQ3_XXS.gguf");
            let mm_path = dir.join("mmproj-NemoChonk-BF16.gguf");
            std::fs::write(&bb_path, &bb).unwrap();
            std::fs::write(&mm_path, &mm).unwrap();

            let local = ModelProfile::from_local_path_with_gguf_options(
                &bb_path,
                GgufAuxOptions::default(),
            )
            .expect("local nemochonk");
            assert_eq!(local.architecture, ModelArchitecture::MistralLarge5);
            assert_eq!(local.routed_expert_weight_bytes, Some(routed_bytes));
            assert_eq!(local.lazy_vision_weight_bytes, mm_bytes);
            assert!(
                local.resident_weight_bytes >= bb_bytes
                    && local.resident_weight_bytes < bb_bytes + mm_bytes,
                "pixtral mmproj must remain lazy (excluded from resident_weight_bytes)"
            );

            let shard_set = blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&bb).unwrap()],
                Vec::new(),
            )
            .unwrap();
            let remote_meta = hub::RemoteGgufMetadata {
                spec: hub::parse_hf_repo_spec(
                    "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS",
                )
                .unwrap(),
                revision: "main".to_string(),
                primary_path: "NemoChonk-IQ3_XXS.gguf".to_string(),
                primary_size_bytes: bb.len() as u64,
                backbone_shards: vec![("NemoChonk-IQ3_XXS.gguf".to_string(), bb.len() as u64)],
                shard_set,
                ple_path: None,
                ple_size_bytes: None,
                mmproj_path: Some("mmproj-NemoChonk-BF16.gguf".to_string()),
                mmproj_size_bytes: Some(mm.len() as u64),
                mmproj_file: Some(blocks::gguf::GgufFile::from_bytes(&mm).unwrap()),
                drafter_path: None,
                drafter_size_bytes: None,
                drafter_file: None,
            };
            let remote =
                ModelProfile::from_remote_gguf_metadata(&remote_meta, GgufAuxOptions::default())
                    .expect("remote nemochonk");
            assert_local_remote_parity("nemochonk", &local, &remote);
        }

        // 5. muse-glimmer (dense Q2_K / IQ3_XXS + dual-key `clip.vision.projector_type` mmproj)
        {
            let dir = root.join("muse");
            std::fs::create_dir_all(&dir).unwrap();
            let (bb, bb_bytes) = gguf_test_fixtures::build_muse_glimmer_gguf_bytes(
                gguf_test_fixtures::GGML_TYPE_Q2_K,
            );
            let (mm, mm_bytes) = gguf_test_fixtures::build_mmproj_with_key_bytes(
                "clip.vision.projector_type",
                muse_glimmer::GGUF_VISION_PROJECTOR_TYPE,
                256,
                gguf_test_fixtures::GGML_TYPE_BF16,
            );
            let bb_path = dir.join("Muse-Glimmer-1.5-30B-IQ3_XXS.gguf");
            let mm_path = dir.join("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf");
            std::fs::write(&bb_path, &bb).unwrap();
            std::fs::write(&mm_path, &mm).unwrap();

            let local = ModelProfile::from_local_path_with_gguf_options(
                &bb_path,
                GgufAuxOptions::default(),
            )
            .expect("local muse-glimmer");
            assert_eq!(local.architecture, ModelArchitecture::MuseGlimmer);
            assert_eq!(local.quant_label, "Q2_K");
            assert_eq!(local.resident_weight_bytes, bb_bytes + mm_bytes);
            assert_eq!(local.full_attention_layers, 1);
            assert_eq!(local.gdn_layers, 3);

            let shard_set = blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&bb).unwrap()],
                Vec::new(),
            )
            .unwrap();
            let remote_meta = hub::RemoteGgufMetadata {
                spec: hub::parse_hf_repo_spec(
                    "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS",
                )
                .unwrap(),
                revision: "main".to_string(),
                primary_path: "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf".to_string(),
                primary_size_bytes: bb.len() as u64,
                backbone_shards: vec![(
                    "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf".to_string(),
                    bb.len() as u64,
                )],
                shard_set,
                ple_path: None,
                ple_size_bytes: None,
                mmproj_path: Some("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf".to_string()),
                mmproj_size_bytes: Some(mm.len() as u64),
                mmproj_file: Some(blocks::gguf::GgufFile::from_bytes(&mm).unwrap()),
                drafter_path: None,
                drafter_size_bytes: None,
                drafter_file: None,
            };
            let remote =
                ModelProfile::from_remote_gguf_metadata(&remote_meta, GgufAuxOptions::default())
                    .expect("remote muse-glimmer");
            assert_local_remote_parity("muse-glimmer", &local, &remote);
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gguf_planner_rejects_dfly_as_target_model_and_unsupported_tensor_types() {
        let root =
            std::env::temp_dir().join(format!("genie-planner-gguf-errors-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // 1. Passing `dfly-*.gguf` as `--model` emits a drafter-specific error (local & remote).
        let dfly_bytes =
            gguf_test_fixtures::build_hy4_dfly_bytes(256, gguf_test_fixtures::GGML_TYPE_BF16);
        let dfly_path = root.join("dfly-Hy4.1-flash-BF16.gguf");
        std::fs::write(&dfly_path, &dfly_bytes).unwrap();
        let local_dfly_err =
            ModelProfile::from_local_path_with_gguf_options(&dfly_path, GgufAuxOptions::default())
                .expect_err("passing dfly-*.gguf as --model must fail");
        assert!(
            local_dfly_err.contains("DFly2.1 speculative drafter")
                && local_dfly_err.contains("hy_v4_next_dfly")
                && local_dfly_err.contains("--speculative"),
            "unexpected dfly local error: {local_dfly_err}"
        );
        let remote_dfly_meta = hub::RemoteGgufMetadata {
            spec: hub::parse_hf_repo_spec("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF").unwrap(),
            revision: "main".to_string(),
            primary_path: "dfly-Hy4.1-flash-BF16.gguf".to_string(),
            primary_size_bytes: dfly_bytes.len() as u64,
            backbone_shards: vec![(
                "dfly-Hy4.1-flash-BF16.gguf".to_string(),
                dfly_bytes.len() as u64,
            )],
            shard_set: blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&dfly_bytes).unwrap()],
                Vec::new(),
            )
            .unwrap(),
            ple_path: None,
            ple_size_bytes: None,
            mmproj_path: None,
            mmproj_size_bytes: None,
            mmproj_file: None,
            drafter_path: None,
            drafter_size_bytes: None,
            drafter_file: None,
        };
        let remote_dfly_err =
            ModelProfile::from_remote_gguf_metadata(&remote_dfly_meta, GgufAuxOptions::default())
                .expect_err("remote dfly-*.gguf as target must fail");
        assert!(
            remote_dfly_err.contains("DFly2.1 speculative drafter")
                && remote_dfly_err.contains("--speculative"),
            "unexpected dfly remote error: {remote_dfly_err}"
        );

        // 2. Dense `Q5_0` tensor fails fast naming BOTH tensor name and `Q5_0` (local & remote).
        let (bad_dense_bytes, _) =
            gguf_test_fixtures::build_muse_glimmer_gguf_bytes(gguf_test_fixtures::GGML_TYPE_Q5_0);
        let bad_dense_path = root.join("Muse-Bad-Q5_0.gguf");
        std::fs::write(&bad_dense_path, &bad_dense_bytes).unwrap();
        let dense_err = ModelProfile::from_local_path_with_gguf_options(
            &bad_dense_path,
            GgufAuxOptions::default(),
        )
        .expect_err("dense Q5_0 tensor must fail fast");
        assert!(
            dense_err.contains("Q5_0") && dense_err.contains("weight"),
            "expected tensor name + Q5_0 in error: {dense_err}"
        );

        // 3. Routed MoE `Q4_K` tensor fails fast naming BOTH `blk.2.ffn_down_exps.weight` and `Q4_K`.
        let (bad_moe_bytes, _, _) = gguf_test_fixtures::build_nemochonk_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q4_K,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let bad_moe_path = root.join("NemoChonk-Bad-MoE-Q4_K.gguf");
        std::fs::write(&bad_moe_path, &bad_moe_bytes).unwrap();
        let moe_err = ModelProfile::from_local_path_with_gguf_options(
            &bad_moe_path,
            GgufAuxOptions::default(),
        )
        .expect_err("routed MoE Q4_K tensor must fail fast");
        assert!(
            moe_err.contains("ffn_down_exps.weight") && moe_err.contains("Q4_K"),
            "expected exact routed MoE tensor name + Q4_K in error: {moe_err}"
        );

        // 4. Unsupported PLE `Q5_0` fails fast naming `per_layer_token_embd.weight` and `Q5_0`.
        let (s1, _, _, _) = gguf_test_fixtures::build_qwen4exp_split_ple_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q2_0,
            1_024,
        );
        let s1_path = root.join("Qwen4-IQ3_XXS-00001-of-00002.gguf");
        let bad_ple_path = root.join("Qwen4-Bad-PLE-Q5_0.gguf");
        std::fs::write(&s1_path, &s1).unwrap();
        gguf_test_fixtures::write_qwen4exp_ple_shard_with_type(
            &bad_ple_path,
            1024,
            gguf_test_fixtures::GGML_TYPE_Q5_0,
        );
        let ple_err = ModelProfile::from_local_path_with_gguf_options(
            &s1_path,
            GgufAuxOptions {
                extra_gguf_shards: std::slice::from_ref(&bad_ple_path),
                mmproj_path: None,
                disable_vision: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect_err("PLE Q5_0 must fail fast");
        assert!(
            ple_err.contains(blocks::gguf::PLE_TENSOR_NAME) && ple_err.contains("Q5_0"),
            "expected PLE tensor name + Q5_0 in error: {ple_err}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gguf_planner_nemochonk_2_matrix_slot_sizing_and_hybrid_dflash2_dfly_uma_accounting() {
        let root = std::env::temp_dir().join(format!(
            "genie-planner-2mat-and-spec-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // 1. NemoChonk 2-matrix `MoeSlotPrecision::from_raw_single_bytes` sizing:
        //    no 33% over-estimate from a phantom third `ffn_gate_exps` matrix.
        let (nemo_bytes, _, _) = gguf_test_fixtures::build_nemochonk_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q3_K,
        );
        let nemo_path = root.join("NemoChonk-IQ3_XXS.gguf");
        std::fs::write(&nemo_path, &nemo_bytes).unwrap();
        let nemo_profile =
            ModelProfile::from_local_path_with_gguf_options(&nemo_path, GgufAuxOptions::default())
                .expect("nemochonk profile");
        assert_eq!(nemo_profile.moe_layer_specs.len(), 2);
        let iq3_xxs_row_bytes = blocks::gguf::GgmlType::Iq3Xxs.row_bytes(256).unwrap() as usize;
        let single_mat_bytes = iq3_xxs_row_bytes * 256;
        let expected_2mat =
            MoeSlotPrecision::from_raw_single_bytes(single_mat_bytes, single_mat_bytes)
                .unwrap()
                .bytes_per_expert()
                .unwrap();
        let bloated_3mat = MoeSlotPrecision::from_raw_split_bytes(
            single_mat_bytes,
            single_mat_bytes,
            single_mat_bytes,
        )
        .unwrap()
        .bytes_per_expert()
        .unwrap();
        assert_eq!(
            nemo_profile.moe_layer_specs[0].bytes_per_expert,
            expected_2mat
        );
        assert!(
            expected_2mat * 3 == bloated_3mat * 2,
            "2-matrix NemoChonk slot ({expected_2mat}) must be exactly 2/3 of 3-matrix ({bloated_3mat})"
        );

        // 2. SafeTensors DFlash2 bytes accounted in `genie plan` UMA totals for GGUF targets
        //    (and excluded when `--no-speculative` is set).
        let host = mock_host(64, true);
        let dflash2_bytes = 2 * GIB;
        let plan_with_dflash2 = plan_runtime(
            &host,
            &nemo_profile,
            &PlannerConstraints {
                context: Some(16_384),
                concurrency: Some(1),
                speculative_disabled: false,
                external_drafter_bytes: dflash2_bytes,
                ..PlannerConstraints::default()
            },
        );
        let plan_no_spec = plan_runtime(
            &host,
            &nemo_profile,
            &PlannerConstraints {
                context: Some(16_384),
                concurrency: Some(1),
                speculative_disabled: true,
                external_drafter_bytes: dflash2_bytes,
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(plan_with_dflash2.drafter_weight_bytes, dflash2_bytes);
        assert_eq!(plan_no_spec.drafter_weight_bytes, 0);
        assert!(
            plan_with_dflash2.estimated_peak_uma_bytes
                >= plan_no_spec.estimated_peak_uma_bytes + dflash2_bytes,
            "DFlash2 bytes must be included in GGUF target UMA budget"
        );

        // 3. Bundled DFly2.1 GGUF bytes on `hy_v4_flash` accounted when active, 0 when `--no-speculative`.
        let hy4_dir = root.join("hy4-dfly");
        std::fs::create_dir_all(&hy4_dir).unwrap();
        let (hy4_bb, _, _) = gguf_test_fixtures::build_hy4_flash_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_Q1_0,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let hy4_dfly =
            gguf_test_fixtures::build_hy4_dfly_bytes(256, gguf_test_fixtures::GGML_TYPE_BF16);
        let hy4_path = hy4_dir.join("Hy4.1-flash-IQ2_S.gguf");
        std::fs::write(&hy4_path, &hy4_bb).unwrap();
        std::fs::write(hy4_dir.join("dfly-Hy4.1-flash-BF16.gguf"), &hy4_dfly).unwrap();
        let hy4_profile =
            ModelProfile::from_local_path_with_gguf_options(&hy4_path, GgufAuxOptions::default())
                .expect("hy4 profile");
        let hy4_plan_on = plan_runtime(
            &host,
            &hy4_profile,
            &PlannerConstraints {
                context: Some(16_384),
                concurrency: Some(1),
                speculative_disabled: false,
                ..PlannerConstraints::default()
            },
        );
        let hy4_plan_off = plan_runtime(
            &host,
            &hy4_profile,
            &PlannerConstraints {
                context: Some(16_384),
                concurrency: Some(1),
                speculative_disabled: true,
                ..PlannerConstraints::default()
            },
        );
        assert_eq!(hy4_plan_on.drafter_weight_bytes, hy4_dfly.len() as u64);
        assert_eq!(hy4_plan_off.drafter_weight_bytes, 0);
        assert!(
            hy4_plan_on.estimated_peak_uma_bytes
                >= hy4_plan_off.estimated_peak_uma_bytes + hy4_dfly.len() as u64,
            "active bundled DFly2.1 GGUF bytes must be included in UMA totals"
        );

        // 4. `skip_bundled_drafter` suppresses bundled DFly2.1 accounting on both local and remote plans.
        let hy4_profile_no_spec = ModelProfile::from_local_path_with_gguf_options(
            &hy4_path,
            GgufAuxOptions {
                skip_bundled_drafter: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("hy4 profile with skip_bundled_drafter");
        assert_eq!(hy4_profile_no_spec.bundled_speculator_bytes, 0);
        assert!(hy4_profile_no_spec.bundled_speculator_label.is_none());

        let hy4_remote_meta = hub::RemoteGgufMetadata {
            spec: hub::parse_hf_repo_spec("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S").unwrap(),
            revision: "deadbeef".to_string(),
            shard_set: blocks::gguf::GgufShardSet::from_files(
                vec![blocks::gguf::GgufFile::from_bytes(&hy4_bb).unwrap()],
                Vec::new(),
            )
            .unwrap(),
            backbone_shards: vec![("Hy4.1-flash-IQ2_S.gguf".to_string(), hy4_bb.len() as u64)],
            primary_path: "Hy4.1-flash-IQ2_S.gguf".to_string(),
            primary_size_bytes: hy4_bb.len() as u64,
            ple_path: None,
            ple_size_bytes: None,
            mmproj_path: None,
            mmproj_size_bytes: None,
            mmproj_file: None,
            drafter_path: Some("dfly-Hy4.1-flash-BF16.gguf".to_string()),
            drafter_size_bytes: Some(hy4_dfly.len() as u64),
            drafter_file: Some(blocks::gguf::GgufFile::from_bytes(&hy4_dfly).unwrap()),
        };
        let remote_with_dfly =
            ModelProfile::from_remote_gguf_metadata(&hy4_remote_meta, GgufAuxOptions::default())
                .expect("remote hy4 profile with dfly");
        let remote_skip_dfly = ModelProfile::from_remote_gguf_metadata(
            &hy4_remote_meta,
            GgufAuxOptions {
                skip_bundled_drafter: true,
                ..GgufAuxOptions::default()
            },
        )
        .expect("remote hy4 profile skipping dfly");
        assert_eq!(
            remote_with_dfly.bundled_speculator_bytes,
            hy4_dfly.len() as u64
        );
        assert_eq!(remote_skip_dfly.bundled_speculator_bytes, 0);
        assert_eq!(
            remote_with_dfly.total_download_bytes - remote_skip_dfly.total_download_bytes,
            hy4_dfly.len() as u64
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gsq_rco_four_repo_tensor_class_ggml_type_header_census() {
        use blocks::gguf::GgmlType;

        // Per-variant `(arch, tensor_class, ggml_type)` census recorded across all four
        // target GSQ-RCO GGUF repositories:
        //   1. `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` & `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
        //   2. `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`
        //   3. `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`
        //   4. `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`
        #[derive(Clone, Copy)]
        enum TensorClass {
            Dense2D,
            RoutedMoe3D,
            Ple,
            Norm1D,
        }
        let supported_census: &[(&str, &str, TensorClass, &[GgmlType])] = &[
            // Swift-Qwen4 / Qwen4-35B-A3B (`qwen4exp`) IQ3_S / IQ3_XXS / IQ2_S
            (
                qwen4::GGUF_ARCHITECTURE,
                "Swift-Qwen4-35B-A3B:IQ3_S/IQ3_XXS/IQ2_S",
                TensorClass::Dense2D,
                &[
                    GgmlType::Bf16,
                    GgmlType::F16,
                    GgmlType::Q8_0,
                    GgmlType::Q6_K,
                    GgmlType::Q5_K,
                    GgmlType::Q4_K,
                    GgmlType::Iq4Nl,
                    GgmlType::Iq4Xs,
                    GgmlType::Iq3S,
                ],
            ),
            (
                qwen4::GGUF_ARCHITECTURE,
                "Swift-Qwen4-35B-A3B:IQ3_S/IQ3_XXS/IQ2_S",
                TensorClass::RoutedMoe3D,
                &[
                    GgmlType::Iq3S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq2S,
                    GgmlType::Iq2Xs,
                    GgmlType::Iq2Xxs,
                    GgmlType::Iq1M,
                    GgmlType::Iq1S,
                    GgmlType::Q2_0,
                ],
            ),
            (
                qwen4::GGUF_ARCHITECTURE,
                "Swift-Qwen4 / ISTA-Qwen4 PLE",
                TensorClass::Ple,
                &[GgmlType::Bf16, GgmlType::Q8_0, GgmlType::Iq4Nl],
            ),
            // Hy4.1-Flash (`hy_v4_flash`) IQ2_S / IQ2_XXS
            (
                hy4_flash::HY4_GGUF_ARCHITECTURE,
                "Hy4.1-Flash:IQ2_S/IQ2_XXS",
                TensorClass::Dense2D,
                &[
                    GgmlType::F32,
                    GgmlType::Bf16,
                    GgmlType::F16,
                    GgmlType::Q8_0,
                    GgmlType::Q6_K,
                    GgmlType::Q5_K,
                    GgmlType::Q4_K,
                    GgmlType::Iq4Nl,
                    GgmlType::Iq4Xs,
                    GgmlType::Iq3S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq2S,
                ],
            ),
            (
                hy4_flash::HY4_GGUF_ARCHITECTURE,
                "Hy4.1-Flash:IQ2_S/IQ2_XXS",
                TensorClass::RoutedMoe3D,
                &[
                    GgmlType::Q1_0,
                    GgmlType::Iq1S,
                    GgmlType::Iq1M,
                    GgmlType::Iq2Xxs,
                    GgmlType::Iq2Xs,
                    GgmlType::Iq2S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq3S,
                    GgmlType::Iq4Xs,
                    GgmlType::Iq4Nl,
                    GgmlType::Q2_0,
                ],
            ),
            (
                hy4_flash::HY4_GGUF_ARCHITECTURE,
                "Hy4.1-Flash Engram",
                TensorClass::Ple,
                &[GgmlType::Bf16],
            ),
            // NemoChonk-Nano-95B-A7B-Preview (`nemochonk`) IQ3_S / IQ3_XXS / IQ2_S
            (
                mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE,
                "NemoChonk-Nano-95B:IQ3_S/IQ3_XXS/IQ2_S",
                TensorClass::Dense2D,
                &[
                    GgmlType::F32,
                    GgmlType::Bf16,
                    GgmlType::F16,
                    GgmlType::Q8_0,
                    GgmlType::Q6_K,
                    GgmlType::Q5_K,
                    GgmlType::Q4_K,
                    GgmlType::Iq4Nl,
                    GgmlType::Iq4Xs,
                    GgmlType::Iq3S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq2S,
                    GgmlType::Iq2Xs,
                    GgmlType::Iq2Xxs,
                    GgmlType::Iq1M,
                    GgmlType::Iq1S,
                ],
            ),
            (
                mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE,
                "NemoChonk-Nano-95B:IQ3_S/IQ3_XXS/IQ2_S",
                TensorClass::RoutedMoe3D,
                &[
                    GgmlType::Iq3S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq2S,
                    GgmlType::Iq2Xs,
                    GgmlType::Iq2Xxs,
                    GgmlType::Iq1M,
                    GgmlType::Iq1S,
                    GgmlType::Q2_0,
                    GgmlType::Mxfp4,
                ],
            ),
            // Muse-Glimmer-1.5-30B (`muse-glimmer`) IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS
            (
                muse_glimmer::GGUF_ARCHITECTURE,
                "Muse-Glimmer-1.5-30B:IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS",
                TensorClass::Dense2D,
                &[
                    GgmlType::F32,
                    GgmlType::Bf16,
                    GgmlType::F16,
                    GgmlType::Q8_0,
                    GgmlType::Q6_K,
                    GgmlType::Q5_K,
                    GgmlType::Q4_K,
                    GgmlType::Q3_K,
                    GgmlType::Q2_K,
                    GgmlType::Iq4Nl,
                    GgmlType::Iq4Xs,
                    GgmlType::Iq3S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq2S,
                    GgmlType::Iq2Xs,
                    GgmlType::Iq2Xxs,
                    GgmlType::Iq1M,
                    GgmlType::Iq1S,
                    GgmlType::Q2_0,
                ],
            ),
            (
                muse_glimmer::GGUF_ARCHITECTURE,
                "Muse-Glimmer-1.5-30B norms",
                TensorClass::Norm1D,
                &[GgmlType::F32, GgmlType::F16, GgmlType::Bf16],
            ),
        ];

        for &(arch, label, class, types) in supported_census {
            for &ty in types {
                match class {
                    TensorClass::Dense2D => {
                        assert!(
                            is_float_ggml_type(ty)
                                || mistral_large5::ggml_type_to_weight_format(ty).is_some(),
                            "{label} dense {ty:?} must be supported"
                        );
                    }
                    TensorClass::RoutedMoe3D => {
                        assert!(
                            mistral_large5::ggml_type_to_moe_format(ty).is_some(),
                            "{label} routed MoE {ty:?} must be supported"
                        );
                    }
                    TensorClass::Ple => {
                        validate_gguf_ple_tensor_type(arch, ty)
                            .unwrap_or_else(|e| panic!("{label} PLE {ty:?} must pass: {e}"));
                    }
                    TensorClass::Norm1D => {
                        assert!(
                            is_float_ggml_type(ty),
                            "{label} 1D norm {ty:?} must be float"
                        );
                    }
                }
            }
        }

        // Negative controls: unsupported `(tensor_class, ggml_type)` pairs must fail fast.
        assert!(mistral_large5::ggml_type_to_weight_format(GgmlType::Q5_0).is_none());
        assert!(mistral_large5::ggml_type_to_moe_format(GgmlType::Q4_K).is_none());
        assert!(validate_gguf_ple_tensor_type(qwen4::GGUF_ARCHITECTURE, GgmlType::Q5_0).is_err());
        assert!(
            validate_gguf_ple_tensor_type(hy4_flash::HY4_GGUF_ARCHITECTURE, GgmlType::Iq4Nl)
                .is_err()
        );
    }

    #[test]
    fn zero_copy_gguf_moe_promotes_full_resident_on_64g_and_streams_under_tight_uma() {
        let host_64g = HostProfile {
            chip_name: "Apple M5 Max".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let host_48g = HostProfile {
            total_uma_bytes: 48 * GIB,
            working_set_bytes: 36 * GIB,
            ..host_64g.clone()
        };
        let non_expert = 4 * GIB;
        let routed = 30 * GIB + 512 * MIB;
        let per_expert = (routed as usize) / (28 * 512);
        let moe_layer_specs = vec![
            LayerExpertSpec {
                num_experts: 512,
                top_k: 10,
                bytes_per_expert: per_expert,
                visit_weight: 1,
            };
            28
        ];
        let profile = ModelProfile {
            source_label: "mock:nemochonk-iq3-xxs".to_string(),
            is_remote: false,
            is_zero_copy_gguf: true,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::MistralLarge5,
            supports_vision: true,
            supports_video: false,
            quant_label: "IQ3_XXS".to_string(),
            max_position_embeddings: 1_048_576,
            full_attention_layers: 8,
            kv_heads: 1,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 2048,
            lazy_vision_weight_bytes: 3 * GIB,
            gdn_layers: 32,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 960 * 1024,
            gdn_state_bytes_per_layer_int8: 960 * 1024,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: non_expert + routed,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: Some(non_expert),
            routed_expert_weight_bytes: Some(routed),
            moe_layer_specs,
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: non_expert + routed,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
        };

        // Positive control: 34.5 GiB zero-copy GGUF fits 64 GiB safe_budget (41.1 GiB)
        // even though 34.5 GiB + runtime exceeds 60% anon_ceil (38.4 GiB) at c=8.
        let plan_64g = plan_runtime(
            &host_64g,
            &profile,
            &PlannerConstraints {
                context: Some(8192),
                kv_format: Some(KvFormat::Int8),
                prefix_cache_enabled: false,
                speculative_disabled: true,
                expert_residency: ExpertResidencyPolicy::Auto,
                ..PlannerConstraints::default()
            },
        );
        assert!(
            !plan_64g.expert_streaming_expected,
            "64 GiB host must promote fitting zero-copy GGUF to FullResident, not stream"
        );
        assert!(plan_64g.auto_expert_pool_cap_bytes.is_none());
        assert!(plan_64g.fits_safe_budget);

        // Negative control 1: tight live ceiling (28 GiB) must fall back to streamed MoE.
        let plan_tight = plan_runtime(
            &host_64g,
            &profile,
            &PlannerConstraints {
                context: Some(8192),
                kv_format: Some(KvFormat::Int8),
                prefix_cache_enabled: false,
                speculative_disabled: true,
                expert_residency: ExpertResidencyPolicy::Auto,
                live_genie_ceiling_bytes: Some(28 * GIB),
                ..PlannerConstraints::default()
            },
        );
        assert!(
            plan_tight.expert_streaming_expected,
            "tight live UMA ceiling (28 GiB < 34.5 GiB) must fall back to streamed MoE"
        );

        // Negative control 2: 48 GiB host (safe_budget < 34.5 GiB) must stream.
        let plan_48g = plan_runtime(
            &host_48g,
            &profile,
            &PlannerConstraints {
                context: Some(8192),
                kv_format: Some(KvFormat::Int8),
                prefix_cache_enabled: false,
                speculative_disabled: true,
                expert_residency: ExpertResidencyPolicy::Auto,
                ..PlannerConstraints::default()
            },
        );
        assert!(
            plan_48g.expert_streaming_expected,
            "48 GiB host cannot fit 34.5 GiB full-resident and must fall back to streamed MoE"
        );
    }

    #[test]
    fn model_profile_detects_vision_and_video_across_safetensors_and_gguf() {
        let root =
            std::env::temp_dir().join(format!("genie-planner-vision-video-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let no_vision = GgufAuxOptions {
            disable_vision: true,
            ..GgufAuxOptions::default()
        };

        // 1. SafeTensors Qwen4Moe VLM + Clef Decision VLM + text-only Qwen4Moe.
        let qwen4_text_cfg = json!({
            "model_type": "qwen4_moe",
            "hidden_size": 256,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 128,
            "max_position_embeddings": 65536,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "qwen_sparse_attention"],
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128
        });
        let qwen4_vision_cfg = json!({
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": 256,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": []
        });
        let qwen4_vlm_dir = root.join("qwen4_vlm");
        std::fs::create_dir_all(&qwen4_vlm_dir).unwrap();
        std::fs::write(
            qwen4_vlm_dir.join("config.json"),
            json!({
                "model_type": "qwen4_moe",
                "text_config": qwen4_text_cfg,
                "vision_config": qwen4_vision_cfg,
            })
            .to_string(),
        )
        .unwrap();
        let qwen4_vlm = ModelProfile::from_local_path_with_gguf_options(
            &qwen4_vlm_dir,
            GgufAuxOptions::default(),
        )
        .expect("qwen4 vlm profile");
        assert_eq!(qwen4_vlm.kind, ModelKind::Generation);
        assert!(qwen4_vlm.supports_vision);
        assert!(!qwen4_vlm.supports_video);
        let qwen4_vlm_disabled =
            ModelProfile::from_local_path_with_gguf_options(&qwen4_vlm_dir, no_vision)
                .expect("qwen4 vlm --no-vision profile");
        assert!(!qwen4_vlm_disabled.supports_vision);
        assert!(!qwen4_vlm_disabled.supports_video);

        // Clef Decision VLM (`Qwen4Moe` + `joint_head.json` + `joint_head.safetensors` + `vision_config`).
        let clef_vlm_dir = root.join("clef_vlm");
        std::fs::create_dir_all(&clef_vlm_dir).unwrap();
        std::fs::write(
            clef_vlm_dir.join("config.json"),
            json!({
                "model_type": "qwen4_moe",
                "text_config": qwen4_text_cfg,
                "vision_config": qwen4_vision_cfg,
            })
            .to_string(),
        )
        .unwrap();
        let head_cfg = joint_schema::JointHeadConfig {
            hidden_size: 256,
            width: 64,
            routing_layers: 2,
            layers: 2,
            heads: 4,
            feedforward: 128,
        };
        std::fs::write(
            clef_vlm_dir.join(JOINT_HEAD_CONFIG_FILE),
            serde_json::to_string(&head_cfg).unwrap(),
        )
        .unwrap();
        let expected_joint = head_cfg.expected_tensors();
        let joint_specs: Vec<(&str, &str, Vec<usize>, usize)> = expected_joint
            .iter()
            .map(|(name, shape)| {
                let count: usize = shape.iter().product::<usize>().max(1);
                (name.as_str(), "BF16", shape.clone(), count * 2)
            })
            .collect();
        write_safetensors_file(&clef_vlm_dir.join(JOINT_HEAD_WEIGHTS_FILE), &joint_specs);
        let clef_vlm = ModelProfile::from_local_path_with_gguf_options(
            &clef_vlm_dir,
            GgufAuxOptions::default(),
        )
        .expect("clef decision vlm profile");
        assert_eq!(clef_vlm.kind, ModelKind::Decision);
        assert!(clef_vlm.supports_vision);
        assert!(!clef_vlm.supports_video);
        let clef_vlm_disabled =
            ModelProfile::from_local_path_with_gguf_options(&clef_vlm_dir, no_vision)
                .expect("clef decision vlm --no-vision");
        assert!(!clef_vlm_disabled.supports_vision);
        assert!(!clef_vlm_disabled.supports_video);

        // 2. SafeTensors Qwen35 VLM vs `language_model_only: true`.
        let qwen35_text = json!({
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "vocab_size": 1024,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0
        });
        let qwen35_vision = json!({
            "model_type": "qwen3_5_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": 256,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
            "rope_parameters": { "rope_theta": 10000.0, "rope_type": "axial" }
        });
        let qwen35_vlm_dir = root.join("qwen35_vlm");
        std::fs::create_dir_all(&qwen35_vlm_dir).unwrap();
        std::fs::write(
            qwen35_vlm_dir.join("config.json"),
            json!({
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "language_model_only": false,
                "text_config": qwen35_text,
                "vision_config": qwen35_vision,
            })
            .to_string(),
        )
        .unwrap();
        let qwen35_vlm = ModelProfile::from_local_path_with_gguf_options(
            &qwen35_vlm_dir,
            GgufAuxOptions::default(),
        )
        .expect("qwen35 vlm");
        assert!(qwen35_vlm.supports_vision);
        assert!(!qwen35_vlm.supports_video);
        let qwen35_vlm_disabled =
            ModelProfile::from_local_path_with_gguf_options(&qwen35_vlm_dir, no_vision)
                .expect("qwen35 vlm --no-vision");
        assert!(!qwen35_vlm_disabled.supports_vision);

        let qwen35_text_only_dir = root.join("qwen35_text_only");
        std::fs::create_dir_all(&qwen35_text_only_dir).unwrap();
        std::fs::write(
            qwen35_text_only_dir.join("config.json"),
            json!({
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "language_model_only": true,
                "text_config": qwen35_text,
                "vision_config": qwen35_vision,
            })
            .to_string(),
        )
        .unwrap();
        let qwen35_text_only = ModelProfile::from_local_dir(&qwen35_text_only_dir)
            .expect("qwen35 language_model_only");
        assert!(!qwen35_text_only.supports_vision);
        assert!(!qwen35_text_only.supports_video);

        // 3. SafeTensors Inkling2Loop, Hy4Flash, MistralLarge5 VLMs.
        let inkling_dir = root.join("inkling2_vlm");
        std::fs::create_dir_all(&inkling_dir).unwrap();
        std::fs::write(
            inkling_dir.join("config.json"),
            r#"{
                "model_type": "inkling2_loop",
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "eos_token_id": 200006,
                "text_config": {
                    "model_type": "inkling2_loop_text",
                    "model_max_length": 1048576,
                    "hidden_size": 2304,
                    "num_hidden_layers": 24,
                    "vocab_size": 201024,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "d_rel": 16,
                    "rel_extent": 1024,
                    "q_bias": false,
                    "o_bias": false,
                    "log_scaling_n_floor": 8192,
                    "log_scaling_alpha": 0.1,
                    "rms_norm_eps": 1e-6,
                    "use_value_norm_no_gamma": true,
                    "qk_l2_clip_threshold": 22.627416997969522,
                    "rel_l2_clip_threshold": 8.0,
                    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                    "sconv_kernel_size": 4,
                    "unpadded_vocab_size": 200058,
                    "final_logit_softcapping": 30.0,
                    "swa_head_dim": 128,
                    "swa_num_attention_heads": 24,
                    "swa_num_key_value_heads": 8,
                    "sliding_window_size": 1024,
                    "n_layers_per_attn_res_block": 6,
                    "attn_res_normalize_values": true,
                    "n_routed_experts": 128,
                    "num_experts_per_tok": 8,
                    "n_shared_experts": 0,
                    "intermediate_size": 1152,
                    "mlp_gate_softcap": 4.0,
                    "mlp_up_softcap": 25.0,
                    "route_scale": 8.0,
                    "use_gate_bias": true,
                    "loop_config": {
                        "core_start": 6,
                        "core_end": 18,
                        "num_passes": 3,
                        "gate_rank": 64,
                        "is_varloop": false
                    }
                },
                "vision_config": {
                    "model_type": "inkling2_vision",
                    "text_hidden_size": 2304,
                    "temporal_patch_size": 2,
                    "native_patch_size": 20,
                    "adapter_merge_size": 2,
                    "projection_hidden_dim": 4096,
                    "projector_bias": false,
                    "hidden_size": 1024,
                    "num_hidden_layers": 23,
                    "num_attention_heads": 16,
                    "mlp_ratio": 4.0,
                    "posemb_grid_size": 32,
                    "layer_norm_eps": 1e-5
                }
            }"#,
        )
        .unwrap();
        let inkling_vlm = ModelProfile::from_local_path_with_gguf_options(
            &inkling_dir,
            GgufAuxOptions::default(),
        )
        .expect("inkling2 vlm");
        assert!(inkling_vlm.supports_vision);
        assert!(!inkling_vlm.supports_video);
        assert!(
            !ModelProfile::from_local_path_with_gguf_options(&inkling_dir, no_vision)
                .unwrap()
                .supports_vision
        );

        let hy4_dir = root.join("hy4_vlm");
        std::fs::create_dir_all(&hy4_dir).unwrap();
        std::fs::write(
            hy4_dir.join("config.json"),
            r#"{
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "eos_token_id": 120025,
                "tie_word_embeddings": false,
                "text_config": {
                    "model_type": "hy_v4_flash",
                    "architectures": ["HYV4FlashForCausalLM"],
                    "hidden_size": 3072,
                    "intermediate_size": 13824,
                    "moe_intermediate_size": 1536,
                    "routed_expert_hidden_size": 1536,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "swa_num_attention_heads": 64,
                    "head_dim": 64,
                    "qk_nope_head_dim": 192,
                    "qk_rope_head_dim": 64,
                    "qk_head_dim": 256,
                    "v_head_dim": 256,
                    "q_lora_rank": 1024,
                    "kv_lora_rank": 512,
                    "sliding_window": 512,
                    "max_position_embeddings": 1048576,
                    "vocab_size": 120832,
                    "rms_norm_eps": 1e-5,
                    "swa_pattern": [1, 0],
                    "layer_types": ["sliding_attention", "deepseek_sparse_attention"],
                    "mlp_layer_types": ["dense", "sparse"],
                    "rope_parameters": {
                        "sliding_attention": {
                            "mrope_interleaved": true,
                            "mrope_section": [12, 10, 10],
                            "rope_theta": 10000,
                            "rope_type": "default"
                        },
                        "deepseek_sparse_attention": {
                            "mrope_interleaved": true,
                            "mrope_section": [12, 10, 10],
                            "rope_theta": 10000000,
                            "rope_type": "default"
                        }
                    },
                    "use_mla": true,
                    "use_dsa": true,
                    "use_compressed_indexer": true,
                    "index_n_heads": 16,
                    "index_head_dim": 128,
                    "index_topk": 2048,
                    "compressed_indexer_compress_ratio": 4,
                    "gated_mla": true,
                    "learnable_sink": true,
                    "sandwich_norm": true,
                    "qk_norm": true,
                    "enable_ihc": true,
                    "hc_mult": 4,
                    "n_routed_experts": 16,
                    "num_experts_per_tok": 2,
                    "n_shared_experts": 1,
                    "swiglu_limit": 10.0,
                    "routed_scaling_factor": 3.998,
                    "norm_topk_prob": true,
                    "moe_router_use_sigmoid": true,
                    "moe_router_enable_expert_bias": true
                },
                "vision_config": {
                    "model_type": "hy_v4_flash",
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 16,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "out_hidden_size": 3072,
                    "interpolate_mode": "bilinear",
                    "rope_2d_theta": 10000.0,
                    "perceive_pre_norm": true,
                    "perceive_post_norm": false,
                    "min_image_size": 512,
                    "max_image_size": 2048
                }
            }"#,
        )
        .unwrap();
        let hy4_vlm =
            ModelProfile::from_local_path_with_gguf_options(&hy4_dir, GgufAuxOptions::default())
                .expect("hy4 vlm");
        assert!(hy4_vlm.supports_vision);
        assert!(!hy4_vlm.supports_video);
        assert!(
            !ModelProfile::from_local_path_with_gguf_options(&hy4_dir, no_vision)
                .unwrap()
                .supports_vision
        );

        let ml5_dir = root.join("ml5_vlm");
        std::fs::create_dir_all(&ml5_dir).unwrap();
        std::fs::write(
            ml5_dir.join("config.json"),
            r#"{
                "architectures": ["MistralLarge5ForConditionalGeneration"],
                "model_type": "mistral_large5",
                "image_token_index": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13,
                "text_config": {
                    "model_type": "mistral_large5",
                    "vocab_size": 262144,
                    "hidden_size": 3072,
                    "num_hidden_layers": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "ffn_layer_types": ["dense", "dense", "none", "moe"],
                    "num_residual_streams": 3,
                    "wide_residual_max_forget": 0.1,
                    "linear_num_key_heads": 24,
                    "linear_num_value_heads": 24,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 64,
                    "linear_num_householder": 3,
                    "linear_conv_kernel_dim": 4,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 1,
                    "head_dim": 256,
                    "v_head_dim": 256,
                    "index_topk": 2048,
                    "index_n_heads": 4,
                    "index_head_dim": 128,
                    "indexer_norm_eps": 1e-6,
                    "n_routed_experts": 512,
                    "num_experts_per_tok": 10,
                    "n_shared_experts": 1,
                    "moe_latent_size": 768,
                    "moe_intermediate_size": 4096,
                    "intermediate_size": 12288,
                    "routed_scaling_factor": 3.16,
                    "activation_tanh_clamp_scale": 16.0,
                    "scoring_func": "sigmoid",
                    "router_bias_space": "score",
                    "norm_topk_prob": true,
                    "use_load_balancing_bias": true,
                    "shortcut_moe_pos1": true,
                    "rms_norm_eps": 1e-5,
                    "tie_word_embeddings": false,
                    "unemb_logits_in_fp32": true
                },
                "vision_config": {
                    "model_type": "pixtral",
                    "hidden_size": 2048,
                    "intermediate_size": 6144,
                    "num_hidden_layers": 30,
                    "num_attention_heads": 16,
                    "head_dim": 128,
                    "patch_size": 14,
                    "image_size": 1540,
                    "spatial_merge_size": 2,
                    "rope_theta": 10000.0
                }
            }"#,
        )
        .unwrap();
        let ml5_vlm =
            ModelProfile::from_local_path_with_gguf_options(&ml5_dir, GgufAuxOptions::default())
                .expect("mistral_large5 vlm");
        assert!(ml5_vlm.supports_vision);
        assert!(!ml5_vlm.supports_video);
        assert!(
            !ModelProfile::from_local_path_with_gguf_options(&ml5_dir, no_vision)
                .unwrap()
                .supports_vision
        );

        // 4. SafeTensors MuseGlimmer VLM (supports_vision && supports_video) vs text-only vs `--no-vision`.
        let muse_text_cfg = json!({
            "model_type": "muse_glimmer_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "max_position_embeddings": 65536,
            "sliding_window": 512,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.25,
            "final_logit_softcapping": 20.0,
            "hidden_activation": "silu",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "bos_token_id": 1,
            "eos_token_id": [2],
            "pad_token_id": 0
        });
        let muse_vlm_dir = root.join("muse_vlm");
        std::fs::create_dir_all(&muse_vlm_dir).unwrap();
        std::fs::write(
            muse_vlm_dir.join("config.json"),
            json!({
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "model_type": "muse_glimmer",
                "text_config": muse_text_cfg,
                "vision_config": {
                    "model_type": "muse_glimmer_vision",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "patch_size": 14,
                    "patch_temporal": 2,
                    "merge_size": 2,
                    "pos_emb_height": 8,
                    "pos_emb_width": 8,
                    "max_position_embeddings": 64,
                    "layer_norm_eps": 1e-5,
                    "hidden_act": "gelu",
                    "use_ij_pos_encoding": true,
                    "video_compression_ratio": 4,
                    "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
                    "layer_types": ["full_attention", "full_attention"]
                }
            })
            .to_string(),
        )
        .unwrap();
        let muse_vlm = ModelProfile::from_local_path_with_gguf_options(
            &muse_vlm_dir,
            GgufAuxOptions::default(),
        )
        .expect("muse_glimmer vlm");
        assert!(muse_vlm.supports_vision);
        assert!(muse_vlm.supports_video);
        let muse_vlm_disabled =
            ModelProfile::from_local_path_with_gguf_options(&muse_vlm_dir, no_vision)
                .expect("muse_glimmer --no-vision");
        assert!(!muse_vlm_disabled.supports_vision);
        assert!(!muse_vlm_disabled.supports_video);

        let muse_text_dir = root.join("muse_text");
        std::fs::create_dir_all(&muse_text_dir).unwrap();
        std::fs::write(
            muse_text_dir.join("config.json"),
            json!({
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "model_type": "muse_glimmer",
                "text_config": muse_text_cfg,
            })
            .to_string(),
        )
        .unwrap();
        let muse_text = ModelProfile::from_local_dir(&muse_text_dir).expect("muse_glimmer text");
        assert!(!muse_text.supports_vision);
        assert!(!muse_text.supports_video);

        // 5. Text-only architectures (`CloverMoe`, `MiniCpm5Moe`, `CohereAsrV2`).
        let clover_dir = root.join("clover");
        std::fs::create_dir_all(&clover_dir).unwrap();
        std::fs::write(
            clover_dir.join("config.json"),
            json!({
                "model_type": "clover_moe",
                "architectures": ["CloverMoeModelLM"],
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 1024,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "num_shared_experts": 1,
                "block_size": 32,
                "mask_token_id": 100
            })
            .to_string(),
        )
        .unwrap();
        let clover_profile = ModelProfile::from_local_dir(&clover_dir).expect("clover profile");
        assert!(!clover_profile.supports_vision);
        assert!(!clover_profile.supports_video);

        let minicpm_dir = root.join("minicpm5");
        std::fs::create_dir_all(&minicpm_dir).unwrap();
        std::fs::write(
            minicpm_dir.join("config.json"),
            r#"{
                "architectures": ["MiniCPM5MoEForCausalLM"],
                "model_type": "minicpm5_moe",
                "hidden_act": "silu",
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "max_position_embeddings": 32768,
                "vocab_size": 1024,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "use_gated_attention": true,
                "tie_word_embeddings": false
            }"#,
        )
        .unwrap();
        let minicpm_profile = ModelProfile::from_local_dir(&minicpm_dir).expect("minicpm5 profile");
        assert!(!minicpm_profile.supports_vision);
        assert!(!minicpm_profile.supports_video);

        let asr_dir = root.join("cohere_asr");
        std::fs::create_dir_all(&asr_dir).unwrap();
        std::fs::write(
            asr_dir.join("config.json"),
            json!({
                "model_type": "cohere_asr_v2",
                "architectures": ["CohereAsrV2ForConditionalGeneration"],
                "vocab_size": 1024,
                "tie_word_embeddings": true,
                "is_encoder_decoder": true,
                "pad_token_id": 2,
                "bos_token_id": 4,
                "eos_token_id": 3,
                "decoder_start_token_id": 5,
                "encoder_config": {
                    "model_type": "cohere_asr_v2_encoder",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_mel_bins": 128,
                    "subsampling_conv_channels": 64,
                    "conv_kernel_size": 9
                },
                "decoder_config": {
                    "model_type": "cohere_asr_v2_decoder",
                    "vocab_size": 1024,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "max_position_embeddings": 1024,
                    "pad_token_id": 2,
                    "bos_token_id": 4,
                    "eos_token_id": 3,
                    "encoder_hidden_size": 64
                },
                "alignment_head_config": {
                    "model_type": "cohere_asr_v2_alignment_head",
                    "hidden_size": 64,
                    "vocab_size": 1024,
                    "word_timestamp_layer": 0,
                    "word_boundary_layer": 1,
                    "kernel_size": 5,
                    "word_boundary_dilations": [1, 2]
                }
            })
            .to_string(),
        )
        .unwrap();
        write_safetensors_file(
            &asr_dir.join("model.safetensors"),
            &[("encoder.final_norm.weight", "BF16", vec![64], 128)],
        );
        let asr_profile = ModelProfile::from_local_dir(&asr_dir).expect("cohere_asr_v2 profile");
        assert_eq!(asr_profile.kind, ModelKind::Transcription);
        assert!(!asr_profile.supports_vision);
        assert!(!asr_profile.supports_video);

        // 6. GGUF with mmproj vs without mmproj vs `--no-vision` (DeepSeekV4 + MuseGlimmer).
        let gguf_ds_dir = root.join("gguf_ds");
        std::fs::create_dir_all(&gguf_ds_dir).unwrap();
        let (ds_shard, _, _) = gguf_test_fixtures::write_split_backbone(
            &gguf_ds_dir,
            "DeepSeek-V4.1-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        let ds_no_mmproj =
            ModelProfile::from_local_path_with_gguf_options(&ds_shard, GgufAuxOptions::default())
                .expect("ds gguf without mmproj");
        assert!(!ds_no_mmproj.supports_vision);
        assert!(!ds_no_mmproj.supports_video);

        let ds_mmproj = gguf_ds_dir.join("mmproj-DeepSeek-V4.1-BF16.gguf");
        gguf_test_fixtures::write_mmproj(
            &ds_mmproj,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            256,
        );
        let ds_with_mmproj =
            ModelProfile::from_local_path_with_gguf_options(&ds_shard, GgufAuxOptions::default())
                .expect("ds gguf with mmproj");
        assert!(ds_with_mmproj.supports_vision);
        assert!(!ds_with_mmproj.supports_video);
        let ds_disabled = ModelProfile::from_local_path_with_gguf_options(&ds_shard, no_vision)
            .expect("ds gguf --no-vision");
        assert!(!ds_disabled.supports_vision);
        assert!(!ds_disabled.supports_video);

        let gguf_muse_dir = root.join("gguf_muse");
        std::fs::create_dir_all(&gguf_muse_dir).unwrap();
        let (muse_bb, _) =
            gguf_test_fixtures::build_muse_glimmer_gguf_bytes(gguf_test_fixtures::GGML_TYPE_Q2_K);
        let muse_bb_path = gguf_muse_dir.join("Muse-Glimmer-1.5-30B-IQ3_XXS.gguf");
        std::fs::write(&muse_bb_path, &muse_bb).unwrap();

        // MuseGlimmer GGUF without mmproj MUST report supports_vision=false, supports_video=false.
        let muse_gguf_no_mm = ModelProfile::from_local_path_with_gguf_options(
            &muse_bb_path,
            GgufAuxOptions::default(),
        )
        .expect("muse gguf without mmproj");
        assert!(!muse_gguf_no_mm.supports_vision);
        assert!(!muse_gguf_no_mm.supports_video);

        let (muse_mm, _) = gguf_test_fixtures::build_mmproj_with_key_bytes(
            "clip.vision.projector_type",
            muse_glimmer::GGUF_VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
        );
        std::fs::write(
            gguf_muse_dir.join("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
            &muse_mm,
        )
        .unwrap();
        let muse_gguf_with_mm = ModelProfile::from_local_path_with_gguf_options(
            &muse_bb_path,
            GgufAuxOptions::default(),
        )
        .expect("muse gguf with mmproj");
        assert!(muse_gguf_with_mm.supports_vision);
        assert!(muse_gguf_with_mm.supports_video);
        let muse_gguf_disabled =
            ModelProfile::from_local_path_with_gguf_options(&muse_bb_path, no_vision)
                .expect("muse gguf --no-vision");
        assert!(!muse_gguf_disabled.supports_vision);
        assert!(!muse_gguf_disabled.supports_video);

        let _ = std::fs::remove_dir_all(&root);
    }
}
