#![forbid(unsafe_code)]

//! Bundled `DFly2` (`hy_v4_flash_dfly`) speculative drafter runtime for `Hy4-flash`:
//! - Fail-open discovery of `<model>/dfly/` (`config.json` + `model.safetensors`).
//! - Slot-0 `mtp_fusion`: `H[0] += gate * eh_proj(concat(RMSNorm(E(x_a), enorm), RMSNorm(h_{a-1}, hnorm)))`
//!   (raw `gate`, no sigmoid).
//! - 5-layer single-stream Absorbed MLA (`32` heads, `theta = 1e7`, `gated_mla`,
//!   `learnable_sink_param`, `post_proj_norm`, Q4G64 `embed_q`/`unembed_out`) + Dense SwiGLU MLP
//!   (`intermediate = 9216`), reusing target KV caches and captured IndexPool key lists on
//!   `target_kv_layers` (`[25, 29, 33, 37, 41]`).
//! - Batched `K`-row target `lm_head` + GPU `rv = 256` top-k candidate shortlist.
//! - Autoregressive `hidden_correction` (`[hidden_norm(Hf[j]); embed_norm(E(prev))]`) with
//!   zero-copy UMA candidate readout against target `lm_head`, optional `confidence_head`, and
//!   best-first Tree-8 (`<= 8` nodes) draft builder.

use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::time::Instant;

use blocks::gguf::{
    inspect_dfly_gguf, is_dfly_filename_hint, DflyHeaderMetadata, GgmlType, GgufFile,
    GgufTensorInfo,
};
use metal::dflash::encode_top_k_pool_with_workspace;
use metal::nn::loop_ops::{encode_add_f32, encode_copy_f32};
use metal::nn::mla::{
    encode_mla_attend, encode_mla_prep_q, encode_mla_prep_q_mrope, encode_mla_vup_gate,
    encode_mla_write_kv, encode_mla_write_kv_mrope, mla_splitk_workspace_bytes, MlaAttendMode,
    MlaAttendShape, MlaPrepQShape, MlaVupGateShape, MlaWriteKvShape, MAX_MLA_TREE_NODES,
};
use metal::nn::{
    encode_concat2_f32, encode_rmsnorm, encode_vision_scaled_residual_add, Buffer, Device, Encoder,
    GpuError,
};

use crate::config::{
    Dfly2Config, Dfly2CorrectionKind, Dfly2FusionMode, Hy4Config, Hy4LayerAttentionKind,
    MAX_DFLY_LAYERS, QUANT_GROUP,
};
use crate::model::{
    f32_slice_to_bytes, GpuLinear2d, GpuMla3d, Hy4FlashModel, Hy4ModelError, Hy4Session,
    SessionLayerCache, ShardBuffers, UploadContext, SWIGLU_MUL_KERNEL,
};
use crate::weights::{
    map_gguf_shard_zero_copy, read_gguf_tensor_f32_from_path, validate_gguf_norm_values,
    Dfly2Weights, GgufNormClass, MappedDfly2HiddenCorrection, MappedDfly2LayerWeights,
    MappedDfly2MtpFusion, MappedDfly2Weights, WeightsError,
};

/// Default shortlist candidate pool size (`rv = 256`).
pub const DEFAULT_DFLY2_SHORTLIST_SIZE: usize = 256;

/// Default minimum reachability cutoff (`0.0` disables early cutoff).
pub const DEFAULT_DFLY2_EARLY_CUT: f32 = 0.0;

const MAX_DFLY_SPLITS: usize = 8;

/// Runtime knobs controlling one `DFly2` speculative draft call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dfly2DraftOptions {
    /// Maximum total nodes in the returned tree including root `0` (`2..=8`).
    pub max_verify_nodes: usize,
    /// Enable Tree-8 branching on uncertain slots (automatically forced `false` if `rope_delta != 0`).
    pub enable_tree: bool,
    /// Radix shortlist pool size (`rv`, typically `256`, capped at `512`).
    pub shortlist_size: usize,
    /// Optional reachability threshold below which frontier expansion stops early (`0.0` = off).
    pub early_cut: f32,
    /// Optional EOS token IDs masked to `-inf` during candidate selection (`eos_mask_ids[..eos_mask_len]`).
    pub eos_mask_ids: [u32; 8],
    /// Number of active entries in `eos_mask_ids` (`0..=8`).
    pub eos_mask_len: usize,
}

impl Default for Dfly2DraftOptions {
    fn default() -> Self {
        Self {
            max_verify_nodes: MAX_MLA_TREE_NODES,
            enable_tree: true,
            shortlist_size: DEFAULT_DFLY2_SHORTLIST_SIZE,
            early_cut: DEFAULT_DFLY2_EARLY_CUT,
            eos_mask_ids: [0; 8],
            eos_mask_len: 0,
        }
    }
}

/// Topologically sorted speculative draft tree (or linear chain) ready for
/// [`Hy4FlashModel::forward_tree_verify_gpu`] / [`Hy4FlashModel::forward_multi_lane_verify_gpu`].
///
/// Node `0` is always the anchor token `x_a` (`parents[0] == -1`, `depths[0] == 0`).
/// Every subsequent node `1..len()` is a speculative draft token with `0 <= parents[i] < i`.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly2DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i8>,
    pub depths: Vec<u8>,
    pub node_conf: Vec<f32>,
    pub node_reach: Vec<f32>,
    pub is_branched: bool,
    pub draft_elapsed_ms: f64,
}

impl Dfly2DraftTree {
    /// Total node count (`1..=MAX_MLA_TREE_NODES`) including root `0`.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of speculative draft tokens (`len() - 1`).
    pub fn draft_token_count(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// Greedy tree verification walk matching `verify_tree_greedy_with_stops`:
    ///
    /// Given `argmax_tokens` (`len() == self.len()`), where `argmax_tokens[u]` is the target
    /// model's greedy next token predicted after consuming node `u`, walk from root `0`:
    /// - At each node `u`, let `target_next = argmax_tokens[u]`.
    /// - If `stop_tokens` contains `target_next`, stop walking (do not chase children past EOS).
    /// - Otherwise, if any child `c` of `u` has `self.tokens[c] == target_next`, accept `c` and
    ///   continue from `c`.
    /// - Returns `(accepted_nodes, emitted_tokens)` where:
    ///   - `accepted_nodes` starts with `0` and lists the strictly increasing node indices whose
    ///     KV entries should be committed via [`Hy4FlashModel::commit_tree_path`].
    ///   - `emitted_tokens` lists every newly produced target token (`target_next` after each
    ///     accepted node, length `accepted_nodes.len()`, i.e. `(accepted_nodes.len() - 1)` accepted
    ///     draft tokens plus `1` bonus token).
    pub fn verify_greedy(
        &self,
        argmax_tokens: &[u32],
        is_stop: impl Fn(u32) -> bool,
    ) -> (Vec<u8>, Vec<u32>) {
        if argmax_tokens.len() != self.tokens.len() || self.tokens.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut accepted_nodes = Vec::with_capacity(self.tokens.len());
        let mut emitted = Vec::with_capacity(self.tokens.len());
        let mut cur = 0usize;
        accepted_nodes.push(0u8);

        loop {
            let next_tok = argmax_tokens[cur];
            emitted.push(next_tok);
            if is_stop(next_tok) {
                break;
            }
            let mut matched_child = None;
            for child in (cur + 1)..self.tokens.len() {
                if self.parents[child] == cur as i8 && self.tokens[child] == next_tok {
                    matched_child = Some(child);
                    break;
                }
            }
            if let Some(child) = matched_child {
                accepted_nodes.push(child as u8);
                cur = child;
            } else {
                break;
            }
        }
        (accepted_nodes, emitted)
    }
}

/// Fail-open discovery result for `<model_dir>/dfly/`.
#[derive(Debug, Clone)]
pub enum Dfly2Discovery {
    /// Found a valid `dfly/config.json` with `model_type == "hy_v4_flash_dfly"` and weight shards.
    Found {
        dir: PathBuf,
        config: Box<Dfly2Config>,
        estimated_weight_bytes: usize,
    },
    /// No `dfly/` subdirectory exists under the model directory.
    Absent,
    /// `dfly/` exists but failed config or shard validation (caller must fail open with warning).
    Invalid { dir: PathBuf, reason: String },
}

fn read_speculative_subdir_from_config(model_dir: &Path) -> Option<PathBuf> {
    let raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let subdir = val.get("speculative_config")?.get("model")?.as_str()?;
    let rel = Path::new(subdir);
    if subdir.is_empty()
        || rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }
    Some(model_dir.join(rel))
}

/// Fail-open discovery of a `DFly2` drafter without loading GPU weights.
///
/// Accepts either an explicit drafter directory (whose `config.json` parses as [`Dfly2Config`])
/// or a model root directory, probing in order:
/// 1. `<dir>/speculator/` (Genie convention),
/// 2. `<dir>/<speculative_config.model>` when declared in `<dir>/config.json` as a directory,
/// 3. `<dir>/dfly/` (bundled subdirectory layout),
/// 4. Inline `model.dfly_layers.*` in `<dir>/model.safetensors.index.json` or standalone
///    `<dir>/dfly.safetensors` backed by `dfly_*` fields in `<dir>/config.json`.
pub fn discover_dfly2_dir(model_or_dfly_dir: &Path) -> Dfly2Discovery {
    let direct_cfg = model_or_dfly_dir.join("config.json");
    let candidate_dir = if direct_cfg.is_file() && Dfly2Config::from_file(&direct_cfg).is_ok() {
        Some(model_or_dfly_dir.to_path_buf())
    } else if model_or_dfly_dir.join("speculator").is_dir() {
        Some(model_or_dfly_dir.join("speculator"))
    } else if let Some(cfg_sub) =
        read_speculative_subdir_from_config(model_or_dfly_dir).filter(|p| p.is_dir())
    {
        Some(cfg_sub)
    } else if model_or_dfly_dir.join("dfly").is_dir() {
        Some(model_or_dfly_dir.join("dfly"))
    } else {
        None
    };

    if let Some(candidate_dir) = candidate_dir {
        let cfg_path = candidate_dir.join("config.json");
        if !cfg_path.is_file() {
            return Dfly2Discovery::Invalid {
                dir: candidate_dir,
                reason: "missing dfly/config.json".to_string(),
            };
        }
        let config = match Dfly2Config::from_file(&cfg_path) {
            Ok(c) => c,
            Err(err) => {
                return Dfly2Discovery::Invalid {
                    dir: candidate_dir,
                    reason: format!("invalid dfly/config.json: {err}"),
                };
            }
        };
        let weights = match Dfly2Weights::open(&candidate_dir) {
            Ok(w) => w,
            Err(err) => {
                return Dfly2Discovery::Invalid {
                    dir: candidate_dir,
                    reason: format!("invalid dfly safetensors: {err}"),
                };
            }
        };
        if let Err(err) = weights.map_architecture(&config) {
            return Dfly2Discovery::Invalid {
                dir: candidate_dir,
                reason: format!("dfly tensor validation failed: {err}"),
            };
        }
        return Dfly2Discovery::Found {
            dir: candidate_dir,
            config: Box::new(config),
            estimated_weight_bytes: weights.total_weight_bytes(),
        };
    }

    // Fallback: inline `model.dfly_layers.*` in `model.safetensors.index.json`
    // or standalone root `dfly.safetensors` alongside target `config.json`.
    let weights = match Dfly2Weights::open_inline_or_root(model_or_dfly_dir) {
        Ok(Some(w)) => w,
        Ok(None) => return Dfly2Discovery::Absent,
        Err(err) => {
            return Dfly2Discovery::Invalid {
                dir: model_or_dfly_dir.to_path_buf(),
                reason: format!("invalid inline dfly safetensors: {err}"),
            };
        }
    };
    let target_cfg = match Hy4Config::from_file(&direct_cfg) {
        Ok(c) => c,
        Err(err) => {
            return Dfly2Discovery::Invalid {
                dir: model_or_dfly_dir.to_path_buf(),
                reason: format!("invalid target config.json for inline dfly: {err}"),
            };
        }
    };
    let config = match Dfly2Config::from_target_config(&target_cfg) {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Dfly2Discovery::Invalid {
                dir: model_or_dfly_dir.to_path_buf(),
                reason: "inline dfly tensors present without dfly_* fields in config.json"
                    .to_string(),
            };
        }
        Err(err) => {
            return Dfly2Discovery::Invalid {
                dir: model_or_dfly_dir.to_path_buf(),
                reason: format!("invalid inline dfly config in config.json: {err}"),
            };
        }
    };
    if let Err(err) = weights.map_architecture(&config) {
        return Dfly2Discovery::Invalid {
            dir: model_or_dfly_dir.to_path_buf(),
            reason: format!("inline dfly tensor validation failed: {err}"),
        };
    }
    Dfly2Discovery::Found {
        dir: model_or_dfly_dir.to_path_buf(),
        config: Box::new(config),
        estimated_weight_bytes: weights.total_weight_bytes(),
    }
}

/// Fail-open discovery result for GGUF `DFly2.1` (`dfly-Hy4.1-flash-{BF16,Q8_0}.gguf`).
#[derive(Debug, Clone)]
pub enum Dfly2GgufDiscovery {
    /// Found a compatible header-validated `DFly2.1` GGUF drafter (`BF16` preferred over `Q8_0`).
    Found {
        path: PathBuf,
        meta: DflyHeaderMetadata,
        config: Box<Dfly2Config>,
    },
    /// No `dfly-*.gguf` candidate exists alongside the checkpoint.
    Absent,
    /// An explicit or discovered `dfly-*.gguf` failed validation.
    Invalid { path: PathBuf, reason: String },
}

/// Inspect `auxiliary_paths` first, then sibling `*.gguf` files next to `model_path`,
/// returning the best compatible `DFly2.1` (`hy_v4_next_dfly`) GGUF sidecar (`BF16 > Q8_0`).
pub fn discover_dfly2_gguf(
    model_path: &Path,
    auxiliary_paths: &[PathBuf],
    target_cfg: &Hy4Config,
) -> Dfly2GgufDiscovery {
    let mut valid_aux: Vec<(bool, PathBuf, DflyHeaderMetadata, Dfly2Config)> = Vec::new();
    let mut first_invalid_aux: Option<(PathBuf, String)> = None;
    for aux in auxiliary_paths {
        let is_dfly_name = aux
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(is_dfly_filename_hint);
        let parsed = match GgufFile::open(aux) {
            Ok(f) => f,
            Err(err) if is_dfly_name => {
                if first_invalid_aux.is_none() {
                    first_invalid_aux =
                        Some((aux.clone(), format!("cannot open dfly GGUF: {err}")));
                }
                continue;
            }
            Err(_) => continue,
        };
        if parsed
            .metadata("general.architecture")
            .and_then(|v| v.as_str())
            != Some(crate::config::HY4_DFLY_GGUF_ARCHITECTURE)
            && !is_dfly_name
        {
            continue;
        }
        let meta = match inspect_dfly_gguf(aux) {
            Ok(m) => m,
            Err(err) => {
                if first_invalid_aux.is_none() {
                    first_invalid_aux =
                        Some((aux.clone(), format!("invalid dfly GGUF header: {err}")));
                }
                continue;
            }
        };
        let config = match Dfly2Config::from_dfly_metadata(&meta, &parsed) {
            Ok(c) => c,
            Err(err) => {
                if first_invalid_aux.is_none() {
                    first_invalid_aux =
                        Some((aux.clone(), format!("invalid DFly2.1 config: {err}")));
                }
                continue;
            }
        };
        if let Err(err) = config.validate_against_target(target_cfg) {
            if first_invalid_aux.is_none() {
                first_invalid_aux = Some((aux.clone(), format!("DFly2.1 target mismatch: {err}")));
            }
            continue;
        }
        let prefer_bf16 = meta.weight_type == GgmlType::Bf16;
        valid_aux.push((prefer_bf16, aux.clone(), meta, config));
    }
    if !valid_aux.is_empty() {
        valid_aux.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let (_, path, meta, config) = valid_aux.into_iter().next().expect("non-empty");
        return Dfly2GgufDiscovery::Found {
            path,
            meta,
            config: Box::new(config),
        };
    }
    if let Some((path, reason)) = first_invalid_aux {
        return Dfly2GgufDiscovery::Invalid { path, reason };
    }

    let base_dir = if model_path.is_dir() {
        model_path.to_path_buf()
    } else {
        model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    };
    let Ok(entries) = std::fs::read_dir(&base_dir) else {
        return Dfly2GgufDiscovery::Absent;
    };

    let mut valid: Vec<(bool, PathBuf, DflyHeaderMetadata, Dfly2Config)> = Vec::new();
    let mut first_invalid: Option<(PathBuf, String)> = None;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !path.is_file()
            || !name.to_ascii_lowercase().ends_with(".gguf")
            || !is_dfly_filename_hint(name)
        {
            continue;
        }
        let meta = match inspect_dfly_gguf(&path) {
            Ok(m) => m,
            Err(err) => {
                if first_invalid.is_none() {
                    first_invalid = Some((path, format!("invalid dfly GGUF header: {err}")));
                }
                continue;
            }
        };
        let file = match GgufFile::open(&path) {
            Ok(f) => f,
            Err(err) => {
                if first_invalid.is_none() {
                    first_invalid = Some((path, format!("cannot open dfly GGUF: {err}")));
                }
                continue;
            }
        };
        let cfg = match Dfly2Config::from_dfly_metadata(&meta, &file) {
            Ok(c) => c,
            Err(err) => {
                if first_invalid.is_none() {
                    first_invalid = Some((path, format!("invalid DFly2.1 config: {err}")));
                }
                continue;
            }
        };
        if let Err(err) = cfg.validate_against_target(target_cfg) {
            if first_invalid.is_none() {
                first_invalid = Some((path, format!("DFly2.1 target mismatch: {err}")));
            }
            continue;
        }
        let prefer_bf16 = meta.weight_type == GgmlType::Bf16;
        valid.push((prefer_bf16, path, meta, cfg));
    }

    valid.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if let Some((_, path, meta, cfg)) = valid.into_iter().next() {
        Dfly2GgufDiscovery::Found {
            path,
            meta,
            config: Box::new(cfg),
        }
    } else if let Some((path, reason)) = first_invalid {
        Dfly2GgufDiscovery::Invalid { path, reason }
    } else {
        Dfly2GgufDiscovery::Absent
    }
}

/// Detailed diagnostic output from [`Dfly2Drafter::inspect_v2_proposals`] for
/// verifying exact full-vocab `DFly2.1` logits, confidences, and draft tokens.
#[derive(Debug, Clone)]
pub struct Dfly2ProposalInspection {
    pub draft_tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    pub logits: Vec<Vec<f32>>,
}

struct GpuDfly2MtpFusion {
    eh_proj: GpuLinear2d,
    enorm: Buffer,
    hnorm: Buffer,
    gate: Buffer,
    gate1: Option<Buffer>,
    gate2: Option<Buffer>,
}

impl GpuDfly2MtpFusion {
    fn upload(
        ctx: &UploadContext<'_>,
        mapped: &MappedDfly2MtpFusion,
    ) -> Result<Self, Hy4ModelError> {
        Ok(Self {
            eh_proj: GpuLinear2d::upload(ctx, &mapped.eh_proj)?,
            enorm: ctx.upload_f32(&mapped.enorm)?,
            hnorm: ctx.upload_f32(&mapped.hnorm)?,
            gate: ctx.upload_f32(&mapped.gate)?,
            gate1: None,
            gate2: None,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.eh_proj.resident_bytes()
            + self.enorm.len()
            + self.hnorm.len()
            + self.gate.len()
            + self.gate1.as_ref().map_or(0, Buffer::len)
            + self.gate2.as_ref().map_or(0, Buffer::len)
    }
}

struct GpuDfly2LogitCorrection {
    embed_norm: Buffer,
    hidden_norm: Buffer,
    gate_proj: GpuLinear2d,
    up_proj: GpuLinear2d,
    down_proj: GpuLinear2d,
    out_proj: GpuLinear2d,
    scale_vecs: Vec<Buffer>,
    rank: usize,
}

impl GpuDfly2LogitCorrection {
    fn resident_bytes(&self) -> usize {
        self.embed_norm.len()
            + self.hidden_norm.len()
            + self.gate_proj.resident_bytes()
            + self.up_proj.resident_bytes()
            + self.down_proj.resident_bytes()
            + self.out_proj.resident_bytes()
            + self.scale_vecs.iter().map(Buffer::len).sum::<usize>()
    }
}

struct GpuDfly2BiasedConfidence {
    weight_f32: Vec<f32>,
    bias: f32,
}

impl GpuDfly2BiasedConfidence {
    fn resident_bytes(&self) -> usize {
        self.weight_f32.len() * size_of::<f32>() + size_of::<f32>()
    }

    fn eval_prob(&self, h_row: &[f32], delta_row: &[f32]) -> f32 {
        let h = h_row.len();
        let mut acc = f64::from(self.bias);
        for (&w, &x) in self.weight_f32[..h].iter().zip(h_row.iter()) {
            acc += f64::from(w) * f64::from(x);
        }
        for (&w, &d) in self.weight_f32[h..h + delta_row.len()]
            .iter()
            .zip(delta_row.iter())
        {
            acc += f64::from(w) * f64::from(d);
        }
        let prob = if acc >= 0.0 {
            1.0 / (1.0 + (-acc).exp())
        } else {
            let e = acc.exp();
            e / (1.0 + e)
        };
        prob as f32
    }
}

struct GpuDfly2HiddenCorrection {
    embed_norm: Buffer,
    hidden_norm: Buffer,
    gate_proj: GpuLinear2d,
    up_proj: GpuLinear2d,
    down_proj: GpuLinear2d,
}

impl GpuDfly2HiddenCorrection {
    fn upload(
        ctx: &UploadContext<'_>,
        mapped: &MappedDfly2HiddenCorrection,
    ) -> Result<Self, Hy4ModelError> {
        Ok(Self {
            embed_norm: ctx.upload_f32(&mapped.embed_norm)?,
            hidden_norm: ctx.upload_f32(&mapped.hidden_norm)?,
            gate_proj: GpuLinear2d::upload(ctx, &mapped.gate_proj)?,
            up_proj: GpuLinear2d::upload(ctx, &mapped.up_proj)?,
            down_proj: GpuLinear2d::upload(ctx, &mapped.down_proj)?,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.embed_norm.len()
            + self.hidden_norm.len()
            + self.gate_proj.resident_bytes()
            + self.up_proj.resident_bytes()
            + self.down_proj.resident_bytes()
    }
}

struct GpuDfly2Layer {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    q_a_proj: GpuLinear2d,
    q_a_layernorm: Buffer,
    q_b_proj: GpuLinear2d,
    kv_a_proj_with_mqa: GpuLinear2d,
    kv_a_layernorm: Buffer,
    embed_q: GpuMla3d,
    unembed_out: GpuMla3d,
    linear_gate: GpuLinear2d,
    o_proj: GpuLinear2d,
    post_proj_norm: Option<Buffer>,
    learnable_sink: Buffer,
    mlp_gate: GpuLinear2d,
    mlp_up: GpuLinear2d,
    mlp_down: GpuLinear2d,
}

impl GpuDfly2Layer {
    fn upload(
        ctx: &UploadContext<'_>,
        mapped: &MappedDfly2LayerWeights,
        num_heads: usize,
    ) -> Result<Self, Hy4ModelError> {
        let linear_gate_meta = mapped.self_attn.linear_gate.as_ref().ok_or_else(|| {
            Hy4ModelError::InvalidState("DFly2 layer missing gated MLA linear_gate".to_string())
        })?;
        let post_proj_norm = match &mapped.self_attn.post_proj_norm {
            Some(m) => Some(ctx.upload_f32(m)?),
            None => None,
        };
        let learnable_sink = match &mapped.self_attn.learnable_sink_param {
            Some(m) => ctx.upload_f32(m)?,
            None => ctx
                .device
                .buffer_from_bytes(&f32_slice_to_bytes(&vec![f32::NEG_INFINITY; num_heads]))?,
        };
        let (embed_q, unembed_out) = GpuMla3d::upload_kv_b(ctx, &mapped.self_attn.kv_b)?;
        Ok(Self {
            input_layernorm: ctx.upload_f32(&mapped.input_layernorm)?,
            post_attention_layernorm: ctx.upload_f32(&mapped.post_attention_layernorm)?,
            q_a_proj: GpuLinear2d::upload(ctx, &mapped.self_attn.q_a_proj)?,
            q_a_layernorm: ctx.upload_f32(&mapped.self_attn.q_a_layernorm)?,
            q_b_proj: GpuLinear2d::upload(ctx, &mapped.self_attn.q_b_proj)?,
            kv_a_proj_with_mqa: GpuLinear2d::upload(ctx, &mapped.self_attn.kv_a_proj_with_mqa)?,
            kv_a_layernorm: ctx.upload_f32(&mapped.self_attn.kv_a_layernorm)?,
            embed_q,
            unembed_out,
            linear_gate: GpuLinear2d::upload(ctx, linear_gate_meta)?,
            o_proj: GpuLinear2d::upload(ctx, &mapped.self_attn.o_proj)?,
            post_proj_norm,
            learnable_sink,
            mlp_gate: GpuLinear2d::upload(ctx, &mapped.mlp.gate_proj)?,
            mlp_up: GpuLinear2d::upload(ctx, &mapped.mlp.up_proj)?,
            mlp_down: GpuLinear2d::upload(ctx, &mapped.mlp.down_proj)?,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.input_layernorm.len()
            + self.post_attention_layernorm.len()
            + self.q_a_proj.resident_bytes()
            + self.q_a_layernorm.len()
            + self.q_b_proj.resident_bytes()
            + self.kv_a_proj_with_mqa.resident_bytes()
            + self.kv_a_layernorm.len()
            + self.embed_q.resident_bytes()
            + self.unembed_out.resident_bytes()
            + self.linear_gate.resident_bytes()
            + self.o_proj.resident_bytes()
            + self.post_proj_norm.as_ref().map_or(0, Buffer::len)
            + self.learnable_sink.len()
            + self.mlp_gate.resident_bytes()
            + self.mlp_up.resident_bytes()
            + self.mlp_down.resident_bytes()
    }
}

struct Dfly2Workspace {
    max_block: usize,
    max_shortlist: usize,
    list_stride: usize,
    tokens_u32: Buffer,
    prev_tok_u32: Buffer,
    mrope_positions: Buffer,
    h_prev: Buffer,
    hidden: Buffer,
    normed: Buffer,
    act_half: Buffer,
    cat_a: Buffer,
    cat_b: Buffer,
    cat_2h: Buffer,
    eh_out: Buffer,
    q_a: Buffer,
    qr: Buffer,
    q_b: Buffer,
    kv_a: Buffer,
    qa_f16: Buffer,
    attn_ctx_f16: Buffer,
    attn_gate: Buffer,
    attn_vup: Buffer,
    mla_splitk: Buffer,
    sub_raw: Buffer,
    sub_out: Buffer,
    mlp_gate: Buffer,
    mlp_up: Buffer,
    mlp_act: Buffer,
    hf_out: Buffer,
    base_logits: Buffer,
    topk_ws: Buffer,
    cand_ids: Buffer,
    cand_scores: Buffer,
    prev_embed: Buffer,
    hc_gate: Buffer,
    hc_up: Buffer,
    hc_act: Buffer,
    hc_down: Buffer,
    hc_out: Buffer,
    conf_out: Buffer,
    h_corr_norm: Buffer,
    lc_delta_raw: Buffer,
    lc_delta_scaled: Buffer,
    lc_logits_delta: Buffer,
    lc_logits_total: Buffer,
    lc_top_ids: Buffer,
    lc_top_scores: Buffer,
    dfly_key_indices: Vec<Buffer>,
    dfly_key_counts: Vec<Buffer>,
    host_list_scratch: Vec<i32>,
    host_cand_scores: Vec<f32>,
    host_h_corr: Vec<f32>,
    host_delta_scratch: Vec<f32>,
}

impl Dfly2Workspace {
    fn allocate(
        device: &Device,
        config: &Dfly2Config,
        vocab_size: usize,
    ) -> Result<Self, Hy4ModelError> {
        let is_v2 = config.schema_version == 2;
        let max_block = if is_v2 {
            config
                .block_size
                .saturating_sub(1)
                .clamp(1, MAX_MLA_TREE_NODES)
        } else {
            (config.block_size + 1).clamp(2, MAX_MLA_TREE_NODES)
        };
        let max_k = if is_v2 { max_block } else { max_block - 1 };
        let max_shortlist = 512usize;
        let h = config.hidden_size;
        let nh = config.num_attention_heads;
        let qk_dim = config.qk_nope_head_dim + config.qk_rope_head_dim;
        let kv_row = config.kv_lora_rank + config.qk_rope_head_dim;
        let v_total = nh * config.v_head_dim;
        let lc_rank = config.logit_correction_rank().unwrap_or(0);
        let max_in = (2 * h)
            .max(v_total)
            .max(config.intermediate_size)
            .max(lc_rank);
        let list_stride = config.target_index_topk + MAX_MLA_TREE_NODES;

        let mut dfly_key_indices = Vec::with_capacity(config.num_hidden_layers);
        let mut dfly_key_counts = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            dfly_key_indices
                .push(device.buffer_untracked(max_block * list_stride * size_of::<i32>())?);
            dfly_key_counts.push(device.buffer_untracked(max_block * size_of::<i32>())?);
        }

        let mla_splitk =
            device.buffer_untracked(mla_splitk_workspace_bytes(max_block, nh, MAX_DFLY_SPLITS))?;
        let topk_ws_bytes = max_k * 4 * max_shortlist * 8;
        let lc_buf_elems = lc_rank.max(4);
        let lc_logits_bytes = if lc_rank > 0 {
            (vocab_size * 4).max(16)
        } else {
            16
        };

        Ok(Self {
            max_block,
            max_shortlist,
            list_stride,
            tokens_u32: device.buffer_untracked(max_block * 4)?,
            prev_tok_u32: device.buffer_untracked(16)?,
            mrope_positions: device.buffer_untracked(max_block * 3 * size_of::<i32>())?,
            h_prev: device.buffer_untracked(h * 4)?,
            hidden: device.buffer_untracked(max_block * h * 4)?,
            normed: device.buffer_untracked(max_block * h * 4)?,
            act_half: device.buffer_untracked(
                (max_block.max(16) * max_in * 2).div_ceil(16) * 16
                    + max_in.div_ceil(QUANT_GROUP) * 16 * size_of::<f32>()
                    + 4096,
            )?,
            cat_a: device.buffer_untracked(h * 4)?,
            cat_b: device.buffer_untracked(h * 4)?,
            cat_2h: device.buffer_untracked(2 * h * 4)?,
            eh_out: device.buffer_untracked(h * 4)?,
            q_a: device.buffer_untracked(max_block * config.q_lora_rank * 4)?,
            qr: device.buffer_untracked(max_block * config.q_lora_rank * 4)?,
            q_b: device.buffer_untracked(max_block * nh * qk_dim * 4)?,
            kv_a: device.buffer_untracked(max_block * kv_row * 4)?,
            qa_f16: device.buffer_untracked(max_block * nh * kv_row * 2)?,
            attn_ctx_f16: device.buffer_untracked(max_block * nh * config.kv_lora_rank * 2)?,
            attn_gate: device.buffer_untracked(max_block * v_total * 4)?,
            attn_vup: device.buffer_untracked(max_block * v_total * 4)?,
            mla_splitk,
            sub_raw: device.buffer_untracked(max_block * h * 4)?,
            sub_out: device.buffer_untracked(max_block * h * 4)?,
            mlp_gate: device.buffer_untracked(max_block * config.intermediate_size * 4)?,
            mlp_up: device.buffer_untracked(max_block * config.intermediate_size * 4)?,
            mlp_act: device.buffer_untracked(max_block * config.intermediate_size * 4)?,
            hf_out: device.buffer_untracked(max_block * h * 4)?,
            base_logits: device.buffer_untracked(max_k * vocab_size * 4)?,
            topk_ws: device.buffer_untracked(topk_ws_bytes.max(16))?,
            cand_ids: device.buffer_untracked(max_k * max_shortlist * 4)?,
            cand_scores: device.buffer_untracked(max_k * max_shortlist * 4)?,
            prev_embed: device.buffer_untracked(h * 4)?,
            hc_gate: device.buffer_untracked(h * 4)?,
            hc_up: device.buffer_untracked(h * 4)?,
            hc_act: device.buffer_untracked(h * 4)?,
            hc_down: device.buffer_untracked(h * 4)?,
            hc_out: device.buffer_untracked(h * 4)?,
            conf_out: device.buffer_untracked(16)?,
            h_corr_norm: device.buffer_untracked((max_block * h * 4).max(16))?,
            lc_delta_raw: device.buffer_untracked(lc_buf_elems * 4)?,
            lc_delta_scaled: device.buffer_untracked(lc_buf_elems * 4)?,
            lc_logits_delta: device.buffer_untracked(lc_logits_bytes)?,
            lc_logits_total: device.buffer_untracked(lc_logits_bytes)?,
            lc_top_ids: device.buffer_untracked(16 * 4)?,
            lc_top_scores: device.buffer_untracked(16 * 4)?,
            dfly_key_indices,
            dfly_key_counts,
            host_list_scratch: vec![0i32; max_block * list_stride],
            host_cand_scores: vec![0.0f32; max_shortlist],
            host_h_corr: vec![0.0f32; h],
            host_delta_scratch: vec![0.0f32; lc_rank],
        })
    }
}

/// GPU-resident `DFly2` (`schema_version = 1`) / `DFly2.1` (`schema_version = 2`)
/// speculative drafter paired with a [`Hy4FlashModel`] target.
pub struct Dfly2Drafter {
    config: Dfly2Config,
    mtp_fusion: GpuDfly2MtpFusion,
    layers: Vec<GpuDfly2Layer>,
    final_norm: Buffer,
    hidden_correction: Option<GpuDfly2HiddenCorrection>,
    logit_correction: Option<GpuDfly2LogitCorrection>,
    confidence_head: Option<GpuLinear2d>,
    biased_confidence: Option<GpuDfly2BiasedConfidence>,
    ws: Dfly2Workspace,
    resident_weight_bytes: usize,
}

impl Dfly2Drafter {
    /// Open and upload a `DFly2` drafter from `dfly_dir` (`config.json` + `model.safetensors`),
    /// validating full geometric compatibility with `target_config`.
    pub fn open(
        device: &Device,
        dfly_dir: impl AsRef<Path>,
        target_config: &Hy4Config,
    ) -> Result<Self, Hy4ModelError> {
        let dir = dfly_dir.as_ref();
        let cfg_path = dir.join("config.json");
        let (config, weights) = if let Ok(standalone) = Dfly2Config::from_file(&cfg_path) {
            (standalone, Dfly2Weights::open(dir)?)
        } else {
            let inline_cfg = Dfly2Config::from_target_config(target_config)?.ok_or_else(|| {
                Hy4ModelError::InvalidState(format!(
                    "directory {} has neither dfly/config.json nor inline dfly_* config",
                    dir.display()
                ))
            })?;
            let inline_weights = Dfly2Weights::open_inline_or_root(dir)?.ok_or_else(|| {
                Hy4ModelError::InvalidState(format!(
                    "directory {} has no inline model.dfly_layers.* or dfly.safetensors weights",
                    dir.display()
                ))
            })?;
            (inline_cfg, inline_weights)
        };
        Self::validate_target_compatibility(&config, target_config)?;
        let mapped = weights.map_architecture(&config)?;
        Self::from_mapped(device, config, &weights, &mapped, target_config)
    }

    /// Construct a `Dfly2Drafter` directly from pre-mapped weights (also used by synthetic tests).
    pub fn from_mapped(
        device: &Device,
        config: Dfly2Config,
        weights: &Dfly2Weights,
        mapped: &MappedDfly2Weights,
        target_config: &Hy4Config,
    ) -> Result<Self, Hy4ModelError> {
        Self::validate_target_compatibility(&config, target_config)?;
        let shards = ShardBuffers::from_weights(device, weights.inner());
        let nocache = weights.inner().open_nocache_readers()?;
        let ctx = UploadContext {
            device,
            weights: weights.inner(),
            shards: &shards,
            nocache: &nocache,
        };

        let mtp_fusion = GpuDfly2MtpFusion::upload(&ctx, &mapped.mtp_fusion)?;
        let mut layers = Vec::with_capacity(mapped.layers.len());
        for layer in &mapped.layers {
            layers.push(GpuDfly2Layer::upload(
                &ctx,
                layer,
                config.num_attention_heads,
            )?);
        }
        let final_norm = ctx.upload_f32(&mapped.final_norm)?;
        let hidden_correction = match &mapped.hidden_correction {
            Some(hc) => Some(GpuDfly2HiddenCorrection::upload(&ctx, hc)?),
            None => None,
        };
        let confidence_head = match &mapped.confidence_head {
            Some(ch) => Some(GpuLinear2d::upload(&ctx, ch)?),
            None => None,
        };

        let mut resident_weight_bytes = mtp_fusion.resident_bytes() + final_norm.len();
        for layer in &layers {
            resident_weight_bytes += layer.resident_bytes();
        }
        if let Some(hc) = &hidden_correction {
            resident_weight_bytes += hc.resident_bytes();
        }
        if let Some(ch) = &confidence_head {
            resident_weight_bytes += ch.resident_bytes();
        }

        let ws = Dfly2Workspace::allocate(device, &config, target_config.text.vocab_size)?;

        Ok(Self {
            config,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            logit_correction: None,
            confidence_head,
            biased_confidence: None,
            ws,
            resident_weight_bytes,
        })
    }

    /// Open and bind a `DFly2.1` (`hy_v4_next_dfly`, `schema_version = 2`) GGUF
    /// (`BF16` or `Q8_0`) drafter against `target`, enforcing all 12 T2 fail-closed
    /// contract rules and load-time per-class RMSNorm centering checks.
    pub fn open_gguf(
        device: &Device,
        path: impl AsRef<Path>,
        target: &Hy4FlashModel,
    ) -> Result<Self, Hy4ModelError> {
        Self::open_gguf_for_config(device, path, target.config())
    }

    /// Open and bind a `DFly2.1` GGUF drafter against a validated target [`Hy4Config`].
    pub fn open_gguf_for_config(
        device: &Device,
        path: impl AsRef<Path>,
        target_config: &Hy4Config,
    ) -> Result<Self, Hy4ModelError> {
        let path = path.as_ref();
        let meta = inspect_dfly_gguf(path).map_err(WeightsError::from)?;
        let file = GgufFile::open(path).map_err(WeightsError::from)?;
        let config = Dfly2Config::from_dfly_metadata(&meta, &file)?;
        config.validate_against_target(target_config)?;
        Self::validate_target_compatibility(&config, target_config)?;

        let Dfly2CorrectionKind::LogitSpace { rank } = config.correction_kind else {
            return Err(Hy4ModelError::InvalidState(
                "DFly2.1 GGUF requires LogitSpace correction_kind".to_string(),
            ));
        };
        let vocab_size = target_config.text.vocab_size;
        let h = config.hidden_size;
        let f = config.intermediate_size;
        let nh = config.num_attention_heads;
        let q_lora = config.q_lora_rank;
        let kv_lora = config.kv_lora_rank;
        let qk_nope = config.qk_nope_head_dim;
        let qk_rope = config.qk_rope_head_dim;
        let qk_dim = qk_nope + qk_rope;
        let v_dim = config.v_head_dim;
        let max_props = config.block_size - 1;

        let shard_buf = map_gguf_shard_zero_copy(device, path);
        let req_tensor = |name: &str, expected: &[u64]| -> Result<&GgufTensorInfo, Hy4ModelError> {
            let t = file
                .tensor(name)
                .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
            if t.dims.as_slice() != expected {
                return Err(WeightsError::ShapeDisagreement {
                    key: name.to_string(),
                    reason: format!("expected dims {expected:?}, got {:?}", t.dims),
                }
                .into());
            }
            Ok(t)
        };
        let upload_norm = |name: &str,
                           expected_len: usize,
                           class: GgufNormClass|
         -> Result<Buffer, Hy4ModelError> {
            let t = req_tensor(name, &[expected_len as u64])?;
            let vals = read_gguf_tensor_f32_from_path(path, t)?;
            validate_gguf_norm_values(name, &vals, class)?;
            Ok(device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
        };
        let upload_vec = |name: &str, expected: &[u64]| -> Result<Buffer, Hy4ModelError> {
            let t = req_tensor(name, expected)?;
            let vals = read_gguf_tensor_f32_from_path(path, t)?;
            Ok(device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
        };
        let upload_linear =
            |name: &str, out_f: usize, in_f: usize| -> Result<GpuLinear2d, Hy4ModelError> {
                let t = req_tensor(name, &[in_f as u64, out_f as u64])?;
                GpuLinear2d::upload_gguf(device, path, shard_buf.as_ref(), t, out_f, in_f)
            };

        // Top-level fusion (`fuse012` — raw gates, NOT RMSNorms!).
        let mtp_fusion = GpuDfly2MtpFusion {
            enorm: upload_norm(
                "dfly_fusion_enorm.weight",
                h,
                GgufNormClass::UnitScalePositive,
            )?,
            hnorm: upload_norm(
                "dfly_fusion_hnorm.weight",
                h,
                GgufNormClass::UnitScalePositive,
            )?,
            eh_proj: upload_linear("dfly_fusion_eh.weight", h, 2 * h)?,
            gate: upload_vec("dfly_fusion_gate.weight", &[h as u64])?,
            gate1: Some(upload_vec("dfly_fusion_gate1.weight", &[h as u64])?),
            gate2: Some(upload_vec("dfly_fusion_gate2.weight", &[h as u64])?),
        };

        let final_norm = upload_norm("output_norm.weight", h, GgufNormClass::UnitScalePositive)?;

        // Rank-R logit correction (all 7 required tensors).
        let scale_info = req_tensor("dfly_correction_scale.weight", &[max_props as u64])?;
        let scale_vals = read_gguf_tensor_f32_from_path(path, scale_info)?;
        let mut scale_vecs = Vec::with_capacity(max_props);
        for &s in &scale_vals {
            scale_vecs.push(device.buffer_from_bytes(&f32_slice_to_bytes(&vec![s; rank]))?);
        }
        let logit_correction = GpuDfly2LogitCorrection {
            hidden_norm: upload_norm(
                "dfly_correction_hnorm.weight",
                h,
                GgufNormClass::UnitScalePositive,
            )?,
            embed_norm: upload_norm(
                "dfly_correction_enorm.weight",
                h,
                GgufNormClass::UnitScalePositive,
            )?,
            gate_proj: upload_linear("dfly_correction_gate.weight", h, 2 * h)?,
            up_proj: upload_linear("dfly_correction_up.weight", h, 2 * h)?,
            down_proj: upload_linear("dfly_correction_down.weight", rank, h)?,
            out_proj: upload_linear("dfly_correction_out.weight", vocab_size, rank)?,
            scale_vecs,
            rank,
        };

        // Biased `[H + R -> 1]` confidence head (both weight and bias required).
        let conf_w_info = req_tensor("dfly_confidence.weight", &[(h + rank) as u64, 1])?;
        let conf_b_info = req_tensor("dfly_confidence.bias", &[1])?;
        let conf_w = read_gguf_tensor_f32_from_path(path, conf_w_info)?;
        let conf_b = read_gguf_tensor_f32_from_path(path, conf_b_info)?;
        let biased_confidence = GpuDfly2BiasedConfidence {
            weight_f32: conf_w,
            bias: conf_b[0],
        };

        // 5 MLA + Dense SwiGLU layers (respecting Landmine A norm mapping!).
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let input_layernorm = upload_norm(
                &format!("blk.{l}.attn_norm.weight"),
                h,
                GgufNormClass::SmallPositivePreNorm,
            )?;
            let q_a_proj = upload_linear(&format!("blk.{l}.attn_q_a.weight"), q_lora, h)?;
            let q_a_layernorm = upload_norm(
                &format!("blk.{l}.attn_q_a_norm.weight"),
                q_lora,
                GgufNormClass::SmallPositivePreNorm,
            )?;
            let q_b_proj = upload_linear(&format!("blk.{l}.attn_q_b.weight"), nh * qk_dim, q_lora)?;
            let kv_a_proj_with_mqa = upload_linear(
                &format!("blk.{l}.attn_kv_a_mqa.weight"),
                kv_lora + qk_rope,
                h,
            )?;
            let kv_a_layernorm = upload_norm(
                &format!("blk.{l}.attn_kv_a_norm.weight"),
                kv_lora,
                GgufNormClass::SmallPositivePreNorm,
            )?;
            let kb_info = req_tensor(
                &format!("blk.{l}.attn_k_b.weight"),
                &[qk_nope as u64, kv_lora as u64, nh as u64],
            )?;
            let vb_info = req_tensor(
                &format!("blk.{l}.attn_v_b.weight"),
                &[kv_lora as u64, v_dim as u64, nh as u64],
            )?;
            let embed_q = GpuMla3d::upload_gguf(device, path, shard_buf.as_ref(), kb_info)?;
            let unembed_out = GpuMla3d::upload_gguf(device, path, shard_buf.as_ref(), vb_info)?;
            let linear_gate = upload_linear(&format!("blk.{l}.attn_gate.weight"), nh * v_dim, h)?;
            let o_proj = upload_linear(&format!("blk.{l}.attn_output.weight"), h, nh * v_dim)?;
            // Landmine A: `post_attention_norm` = post-`o_proj` sandwich norm!
            let post_proj_norm = Some(upload_norm(
                &format!("blk.{l}.post_attention_norm.weight"),
                h,
                GgufNormClass::UnitScalePositive,
            )?);
            let learnable_sink = upload_vec(&format!("blk.{l}.attn_sinks.weight"), &[nh as u64])?;
            // Landmine A: `ffn_norm` = pre-MLP norm (`post_attention_layernorm` field)!
            let post_attention_layernorm = upload_norm(
                &format!("blk.{l}.ffn_norm.weight"),
                h,
                GgufNormClass::SmallPositivePreNorm,
            )?;
            let mlp_gate = upload_linear(&format!("blk.{l}.ffn_gate.weight"), f, h)?;
            let mlp_up = upload_linear(&format!("blk.{l}.ffn_up.weight"), f, h)?;
            let mlp_down = upload_linear(&format!("blk.{l}.ffn_down.weight"), h, f)?;

            layers.push(GpuDfly2Layer {
                input_layernorm,
                post_attention_layernorm,
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
                kv_a_proj_with_mqa,
                kv_a_layernorm,
                embed_q,
                unembed_out,
                linear_gate,
                o_proj,
                post_proj_norm,
                learnable_sink,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
        }

        let mut resident_weight_bytes = mtp_fusion.resident_bytes()
            + final_norm.len()
            + logit_correction.resident_bytes()
            + biased_confidence.resident_bytes();
        for layer in &layers {
            resident_weight_bytes += layer.resident_bytes();
        }
        let ws = Dfly2Workspace::allocate(device, &config, vocab_size)?;

        Ok(Self {
            config,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction: None,
            logit_correction: Some(logit_correction),
            confidence_head: None,
            biased_confidence: Some(biased_confidence),
            ws,
            resident_weight_bytes,
        })
    }

    fn validate_target_compatibility(
        dfly: &Dfly2Config,
        target: &Hy4Config,
    ) -> Result<(), Hy4ModelError> {
        let tc = &target.text;
        if dfly.hidden_size != tc.hidden_size {
            return Err(Hy4ModelError::InvalidState(format!(
                "DFly2 hidden_size ({}) != target hidden_size ({})",
                dfly.hidden_size, tc.hidden_size
            )));
        }
        if dfly.kv_lora_rank != tc.kv_lora_rank
            || dfly.qk_nope_head_dim != tc.qk_nope_head_dim
            || dfly.qk_rope_head_dim != tc.qk_rope_head_dim
            || dfly.v_head_dim != tc.v_head_dim
            || dfly.num_attention_heads != tc.num_attention_heads
        {
            return Err(Hy4ModelError::InvalidState(
                "DFly2 MLA dimensions disagree with target text_config".to_string(),
            ));
        }
        if (dfly.mask_token_id as usize) >= tc.vocab_size {
            return Err(Hy4ModelError::InvalidState(format!(
                "DFly2 mask_token_id ({}) >= target vocab_size ({})",
                dfly.mask_token_id, tc.vocab_size
            )));
        }
        for &layer_idx in &dfly.target_kv_layers {
            if layer_idx >= tc.num_hidden_layers {
                return Err(Hy4ModelError::InvalidState(format!(
                    "DFly2 target_kv_layer {layer_idx} >= target num_hidden_layers {}",
                    tc.num_hidden_layers
                )));
            }
            if tc.layer_attention_kind(layer_idx) != Some(Hy4LayerAttentionKind::Dsa) {
                return Err(Hy4ModelError::InvalidState(format!(
                    "DFly2 target_kv_layer {layer_idx} is not a DSA layer"
                )));
            }
        }
        Ok(())
    }

    /// Borrow validated [`Dfly2Config`].
    pub const fn config(&self) -> &Dfly2Config {
        &self.config
    }

    /// Total GPU-resident weight bytes of the `DFly2` drafter.
    pub const fn resident_weight_bytes(&self) -> usize {
        self.resident_weight_bytes
    }

    /// Target DSA layer indices whose IndexPool key lists should be captured per session.
    pub fn target_index_layers(&self) -> &[usize] {
        &self.config.target_index_layer
    }

    /// Whether `self` can draft at least 1 speculative token for `session` under `max_verify_nodes`.
    pub fn can_draft(&self, session: &Hy4Session, max_verify_nodes: usize) -> bool {
        if max_verify_nodes < 2 || session.pos() == 0 {
            return false;
        }
        if session.last_final_hidden.len() != self.config.hidden_size {
            return false;
        }
        let max_nodes = max_verify_nodes.min(MAX_MLA_TREE_NODES);
        session.pos() + max_nodes <= session.max_context_tokens()
    }

    /// Run `DFly2` speculative drafting from anchor token `anchor_token` (`x_a` at position `a = session.pos()`),
    /// returning a topologically sorted [`Dfly2DraftTree`] (either branched Tree-8 or linear chain).
    pub fn draft_tree(
        &mut self,
        target: &Hy4FlashModel,
        session: &Hy4Session,
        anchor_token: u32,
        options: Dfly2DraftOptions,
    ) -> Result<Dfly2DraftTree, Hy4ModelError> {
        let t0 = Instant::now();
        let max_nodes = options.max_verify_nodes.clamp(2, MAX_MLA_TREE_NODES);
        if !self.can_draft(session, max_nodes) {
            return Err(Hy4ModelError::InvalidState(format!(
                "DFly2 cannot draft at pos={} (max_context={}, last_hidden_len={}, max_nodes={max_nodes})",
                session.pos(),
                session.max_context_tokens(),
                session.last_final_hidden.len()
            )));
        }

        // Multimodal `rope_delta != 0` falls back to linear chains because target Tree-8 DSA
        // pooling uses unshifted `p0`.
        let enable_tree = options.enable_tree && session.rope_delta() == 0;
        let is_v2 = self.config.schema_version == 2;
        let max_k_from_cfg = if is_v2 {
            self.config
                .block_size
                .saturating_sub(1)
                .min(self.ws.max_block)
        } else {
            self.config.block_size.min(self.ws.max_block - 1)
        };
        let k_depth = if enable_tree {
            max_k_from_cfg.min(
                session
                    .max_context_tokens()
                    .saturating_sub(session.pos() + 1),
            )
        } else {
            max_k_from_cfg.min(max_nodes - 1).min(
                session
                    .max_context_tokens()
                    .saturating_sub(session.pos() + 1),
            )
        };
        if k_depth == 0 {
            return Ok(Dfly2DraftTree {
                tokens: vec![anchor_token],
                parents: vec![-1],
                depths: vec![0],
                node_conf: vec![1.0],
                node_reach: vec![1.0],
                is_branched: false,
                draft_elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            });
        }

        let vocab_size = target.trunk.config.text.vocab_size;
        let pool_size =
            choose_shortlist_size(options.shortlist_size, vocab_size, self.ws.max_shortlist);

        // Stage 1: 5-layer DFly2/DFly2.1 backbone + batched target `lm_head`.
        let (cand_ids_host, cand_scores_host) = if is_v2 {
            self.run_v2_backbone_and_base_logits(target, session, anchor_token, k_depth)?;
            (Vec::new(), Vec::new())
        } else {
            self.run_backbone_and_shortlist(target, session, anchor_token, k_depth, pool_size)?
        };

        // Stage 2: Autoregressive correction + readout + best-first Tree-8 builder.
        struct FrontierCand {
            parent: usize,
            depth: usize,
            tok: u32,
            conf: f32,
            reach: f32,
        }

        let mut tokens = Vec::with_capacity(max_nodes);
        let mut parents = Vec::with_capacity(max_nodes);
        let mut depths = Vec::with_capacity(max_nodes);
        let mut node_conf = Vec::with_capacity(max_nodes);
        let mut node_reach = Vec::with_capacity(max_nodes);
        tokens.push(anchor_token);
        parents.push(-1i8);
        depths.push(0u8);
        node_conf.push(1.0f32);
        node_reach.push(1.0f32);

        let mut frontier: Vec<FrontierCand> = Vec::with_capacity(max_nodes * 2);

        let expand = |this: &mut Self,
                      u: usize,
                      tokens: &[u32],
                      depths: &[u8],
                      node_reach: &[f32],
                      frontier: &mut Vec<FrontierCand>|
         -> Result<(), Hy4ModelError> {
            let d_next = (depths[u] as usize) + 1;
            if d_next > k_depth {
                return Ok(());
            }
            let slot = d_next - 1;
            let eos_mask = &options.eos_mask_ids[..options.eos_mask_len.min(8)];
            let (id1, id2, s1, s2, conf) = if this.logit_correction.is_some() {
                this.eval_logit_correction_slot(target, slot, tokens[u], eos_mask)?
            } else if this.hidden_correction.is_some() {
                let cids = &cand_ids_host[slot * pool_size..(slot + 1) * pool_size];
                this.eval_hidden_correction_slot(target, d_next, tokens[u], cids, eos_mask)?
            } else {
                let cids = &cand_ids_host[slot * pool_size..(slot + 1) * pool_size];
                let cscores = &cand_scores_host[slot * pool_size..(slot + 1) * pool_size];
                score_top2_and_softmax_p1(cids, cscores, eos_mask)
            };

            let p_acc = if this.confidence_head.is_some() || this.biased_confidence.is_some() {
                conf.clamp(0.02, 0.995)
            } else {
                conf.clamp(0.01, 0.995).powf(0.35).clamp(0.05, 0.995)
            };
            let r_u = node_reach[u];
            frontier.push(FrontierCand {
                parent: u,
                depth: d_next,
                tok: id1,
                conf,
                reach: r_u * p_acc,
            });
            if enable_tree {
                if let Some(tok2) = id2 {
                    if tok2 != id1 {
                        let gap = f64::from((s1 - s2).max(0.0));
                        let p2 =
                            (1.0 - f64::from(p_acc)).min(f64::from(p_acc) * (-gap).exp() * 0.85);
                        if p2 > 0.05 {
                            let p2_f = p2 as f32;
                            frontier.push(FrontierCand {
                                parent: u,
                                depth: d_next,
                                tok: tok2,
                                conf: p2_f.clamp(0.01, 0.95),
                                reach: r_u * p2_f,
                            });
                        }
                    }
                }
            }
            Ok(())
        };

        expand(self, 0, &tokens, &depths, &node_reach, &mut frontier)?;

        while tokens.len() < max_nodes && !frontier.is_empty() {
            let mut best_i = 0usize;
            for i in 1..frontier.len() {
                if frontier[i].reach > frontier[best_i].reach {
                    best_i = i;
                }
            }
            if options.early_cut > 0.0
                && tokens.len() > 1
                && frontier[best_i].reach < options.early_cut
            {
                break;
            }
            let chosen = frontier.swap_remove(best_i);
            let idx = tokens.len();
            tokens.push(chosen.tok);
            parents.push(chosen.parent as i8);
            depths.push(chosen.depth as u8);
            node_conf.push(chosen.conf);
            node_reach.push(chosen.reach);

            if tokens.len() < max_nodes
                && chosen.depth < k_depth
                && (options.early_cut <= 0.0 || chosen.reach >= options.early_cut)
            {
                expand(self, idx, &tokens, &depths, &node_reach, &mut frontier)?;
            }
        }

        let is_branched = parents
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, &p)| p != (i - 1) as i8);
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;

        Ok(Dfly2DraftTree {
            tokens,
            parents,
            depths,
            node_conf,
            node_reach,
            is_branched,
            draft_elapsed_ms: total_ms,
        })
    }

    fn run_backbone_and_shortlist(
        &mut self,
        target: &Hy4FlashModel,
        session: &Hy4Session,
        anchor_token: u32,
        k_depth: usize,
        pool_size: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), Hy4ModelError> {
        let block_len = k_depth + 1;
        let a = session.pos();
        let h = self.config.hidden_size;
        let nh = self.config.num_attention_heads;
        let kv_lora = self.config.kv_lora_rank;
        let qk_nope = self.config.qk_nope_head_dim;
        let qk_rope = self.config.qk_rope_head_dim;
        let v_head_dim = self.config.v_head_dim;
        let rms_eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta as f32;
        let attn_scale = 1.0f32 / ((qk_nope + qk_rope) as f32).sqrt();
        let vocab_size = target.trunk.config.text.vocab_size;

        // 1. Upload draft block token IDs `[x_a, mask, ..., mask]` and `h_{a-1}`.
        let mut block_ids = Vec::with_capacity(block_len);
        block_ids.push(anchor_token);
        block_ids.resize(block_len, self.config.mask_token_id);
        let block_id_bytes: Vec<u8> = block_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.ws.tokens_u32.write_range(0, &block_id_bytes)?;
        self.ws
            .h_prev
            .write_range(0, &f32_slice_to_bytes(&session.last_final_hidden))?;

        let use_mrope = session.rope_delta() != 0;
        if use_mrope {
            let mut pos_bytes = Vec::with_capacity(block_len * 12);
            for j in 0..block_len {
                let p = (a + j) as i32 + session.rope_delta();
                pos_bytes.extend_from_slice(&p.to_le_bytes());
                pos_bytes.extend_from_slice(&p.to_le_bytes());
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
            self.ws.mrope_positions.write_range(0, &pos_bytes)?;
        }

        // 2. Build per-layer sparse key lists `[captured_keys[0..n], a, ..., a+j]` when active.
        let mut layer_use_sparse = [false; MAX_DFLY_LAYERS];
        let lstride = self.ws.list_stride;
        if let Some(cap) = &session.dfly_capture {
            for (d, &idx_layer) in self.config.target_index_layer.iter().enumerate() {
                let Some(slot) = cap.layer_slot(idx_layer) else {
                    continue;
                };
                if !cap.active[slot] {
                    continue;
                }
                let n = (cap.key_counts[slot].max(0) as usize).min(cap.max_keys);
                if n == 0 {
                    continue;
                }
                let base_keys = &cap.key_indices[slot][..n];
                let mut counts = Vec::with_capacity(block_len);
                for j in 0..block_len {
                    let row = &mut self.ws.host_list_scratch[j * lstride..(j + 1) * lstride];
                    row[..n].copy_from_slice(base_keys);
                    for s in 0..=j {
                        row[n + s] = (a + s) as i32;
                    }
                    counts.push((n + j + 1) as i32);
                }
                let idx_bytes: Vec<u8> = self.ws.host_list_scratch[..block_len * lstride]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let cnt_bytes: Vec<u8> = counts.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.ws.dfly_key_indices[d].write_range(0, &idx_bytes)?;
                self.ws.dfly_key_counts[d].write_range(0, &cnt_bytes)?;
                layer_use_sparse[d] = true;
            }
        }

        // 3. Encode full 5-layer DFly2 backbone + batched `k_depth`-row target `lm_head` + shortlist
        //    in a SINGLE Metal command buffer.
        let enc = target.device().encode()?;

        // Target embedding lookup for all `block_len` rows.
        target
            .trunk
            .embed_tokens
            .encode(&enc, block_len, &self.ws.tokens_u32, &self.ws.hidden)?;

        // Slot-0 `mtp_fusion`:
        //   hcin = [RMSNorm(H[0], enorm); RMSNorm(h_{a-1}, hnorm)]
        //   H[0] += gate * eh_proj(hcin)   (raw gate, NO sigmoid)
        let h0_slice = self.ws.hidden.byte_slice(0, h * 4)?;
        encode_rmsnorm(
            &enc,
            &h0_slice,
            &self.mtp_fusion.enorm,
            &self.ws.cat_a,
            h,
            1,
            rms_eps,
        )?;
        encode_rmsnorm(
            &enc,
            &self.ws.h_prev,
            &self.mtp_fusion.hnorm,
            &self.ws.cat_b,
            h,
            1,
            rms_eps,
        )?;
        encode_concat2_f32(&enc, 1, h, &self.ws.cat_a, &self.ws.cat_b, &self.ws.cat_2h)?;
        self.mtp_fusion.eh_proj.encode(
            &enc,
            1,
            &self.ws.cat_2h,
            &self.ws.eh_out,
            Some(&self.ws.act_half),
        )?;
        encode_vision_scaled_residual_add(
            &enc,
            1,
            h,
            &self.ws.eh_out,
            &self.mtp_fusion.gate,
            &h0_slice,
        )
        .map_err(|err| {
            Hy4ModelError::InvalidState(format!("DFly2 mtp_fusion gate failed: {err}"))
        })?;

        // 5 DFly2 single-stream MLA + Dense SwiGLU MLP layers.
        let mlp_elems = block_len * self.config.intermediate_size;
        let hidden_elems = block_len * h;
        for (d, layer) in self.layers.iter().enumerate() {
            let target_l = self.config.target_kv_layers[d];
            let kv_cache = match &session.layers[target_l] {
                SessionLayerCache::Dsa { kv_cache, .. } => kv_cache,
                SessionLayerCache::Swa { .. } => {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "DFly2 layer {d} expected target DSA cache at layer {target_l}"
                    )));
                }
            };

            encode_rmsnorm(
                &enc,
                &self.ws.hidden,
                &layer.input_layernorm,
                &self.ws.normed,
                h,
                block_len,
                rms_eps,
            )?;

            layer.q_a_proj.encode(
                &enc,
                block_len,
                &self.ws.normed,
                &self.ws.q_a,
                Some(&self.ws.act_half),
            )?;
            encode_rmsnorm(
                &enc,
                &self.ws.q_a,
                &layer.q_a_layernorm,
                &self.ws.qr,
                self.config.q_lora_rank,
                block_len,
                rms_eps,
            )?;
            layer.q_b_proj.encode(
                &enc,
                block_len,
                &self.ws.qr,
                &self.ws.q_b,
                Some(&self.ws.act_half),
            )?;
            layer.kv_a_proj_with_mqa.encode(
                &enc,
                block_len,
                &self.ws.normed,
                &self.ws.kv_a,
                Some(&self.ws.act_half),
            )?;

            let write_shape =
                MlaWriteKvShape::new(block_len, kv_lora, qk_rope, a, 0, theta, rms_eps)?;
            let prep_shape = MlaPrepQShape::from_interleaved_q_b(
                block_len, nh, kv_lora, qk_nope, qk_rope, a, theta,
            )?;
            if use_mrope {
                encode_mla_write_kv_mrope(
                    &enc,
                    write_shape,
                    &self.ws.kv_a,
                    &layer.kv_a_layernorm,
                    &self.ws.mrope_positions,
                    target.mrope_selector(),
                    kv_cache,
                )?;
                encode_mla_prep_q_mrope(
                    &enc,
                    prep_shape,
                    &self.ws.q_b,
                    0,
                    &self.ws.q_b,
                    qk_nope * 4,
                    &self.ws.mrope_positions,
                    target.mrope_selector(),
                    layer.embed_q.as_view(),
                    &self.ws.qa_f16,
                )?;
            } else {
                encode_mla_write_kv(
                    &enc,
                    write_shape,
                    &self.ws.kv_a,
                    &layer.kv_a_layernorm,
                    kv_cache,
                )?;
                encode_mla_prep_q(
                    &enc,
                    prep_shape,
                    &self.ws.q_b,
                    0,
                    &self.ws.q_b,
                    qk_nope * 4,
                    layer.embed_q.as_view(),
                    &self.ws.qa_f16,
                )?;
            }

            let attend_mode = if layer_use_sparse[d] {
                MlaAttendMode::SparseKeyList {
                    key_indices: &self.ws.dfly_key_indices[d],
                    key_counts: &self.ws.dfly_key_counts[d],
                    max_keys: lstride,
                    ring_capacity: 0,
                }
            } else {
                MlaAttendMode::Causal { ring_capacity: 0 }
            };
            encode_mla_attend(
                &enc,
                MlaAttendShape::new(block_len, nh, kv_lora, qk_rope, a, attn_scale)?,
                attend_mode,
                &self.ws.qa_f16,
                kv_cache,
                &layer.learnable_sink,
                Some(&self.ws.mla_splitk),
                &self.ws.attn_ctx_f16,
            )?;

            layer.linear_gate.encode(
                &enc,
                block_len,
                &self.ws.normed,
                &self.ws.attn_gate,
                Some(&self.ws.act_half),
            )?;
            encode_mla_vup_gate(
                &enc,
                MlaVupGateShape::contiguous(block_len, nh, kv_lora, v_head_dim)?,
                &self.ws.attn_ctx_f16,
                layer.unembed_out.as_view(),
                &self.ws.attn_gate,
                &self.ws.attn_vup,
            )?;
            layer.o_proj.encode(
                &enc,
                block_len,
                &self.ws.attn_vup,
                &self.ws.sub_raw,
                Some(&self.ws.act_half),
            )?;
            if let Some(ppn) = &layer.post_proj_norm {
                encode_rmsnorm(
                    &enc,
                    &self.ws.sub_raw,
                    ppn,
                    &self.ws.sub_out,
                    h,
                    block_len,
                    rms_eps,
                )?;
            } else {
                encode_copy_f32(&enc, &self.ws.sub_raw, &self.ws.sub_out, hidden_elems)?;
            }
            encode_add_f32(
                &enc,
                &self.ws.hidden,
                &self.ws.sub_out,
                &self.ws.hidden,
                hidden_elems,
            )?;

            // Dense SwiGLU MLP (no clamping, no post_fc2_norm).
            encode_rmsnorm(
                &enc,
                &self.ws.hidden,
                &layer.post_attention_layernorm,
                &self.ws.normed,
                h,
                block_len,
                rms_eps,
            )?;
            layer.mlp_gate.encode(
                &enc,
                block_len,
                &self.ws.normed,
                &self.ws.mlp_gate,
                Some(&self.ws.act_half),
            )?;
            layer.mlp_up.encode(
                &enc,
                block_len,
                &self.ws.normed,
                &self.ws.mlp_up,
                Some(&self.ws.act_half),
            )?;
            encode_swiglu_mul(
                &enc,
                &self.ws.mlp_gate,
                &self.ws.mlp_up,
                &self.ws.mlp_act,
                mlp_elems,
            )?;
            layer.mlp_down.encode(
                &enc,
                block_len,
                &self.ws.mlp_act,
                &self.ws.sub_raw,
                Some(&self.ws.act_half),
            )?;
            encode_add_f32(
                &enc,
                &self.ws.hidden,
                &self.ws.sub_raw,
                &self.ws.hidden,
                hidden_elems,
            )?;
        }

        // Final RMSNorm across all `block_len` rows -> `ws.hf_out`.
        encode_rmsnorm(
            &enc,
            &self.ws.hidden,
            &self.final_norm,
            &self.ws.hf_out,
            h,
            block_len,
            rms_eps,
        )?;

        // Batched `k_depth`-row target `lm_head` on `hf_out[1..=k_depth]` for shortlist extraction.
        let hf_draft_slice = self.ws.hf_out.byte_slice(h * 4, k_depth * h * 4)?;
        target.trunk.lm_head.encode(
            &enc,
            k_depth,
            &hf_draft_slice,
            &self.ws.base_logits,
            Some(&self.ws.act_half),
        )?;

        let use_gpu_topk =
            pool_size >= 16 && pool_size.is_power_of_two() && vocab_size >= pool_size;
        if use_gpu_topk {
            encode_top_k_pool_with_workspace(
                &enc,
                k_depth,
                vocab_size,
                pool_size,
                &self.ws.base_logits,
                Some(&self.ws.topk_ws),
                &self.ws.cand_ids,
                &self.ws.cand_scores,
            )
            .map_err(|err| {
                Hy4ModelError::InvalidState(format!("DFly2 top_k_pool failed: {err}"))
            })?;
        }
        enc.finish()?;

        // Read top-`pool_size` candidate IDs and scores per draft slot `0..k_depth`.
        if use_gpu_topk {
            let total = k_depth * pool_size;
            let ids_raw = &self.ws.cand_ids.as_bytes()[..total * 4];
            let scores_raw = &self.ws.cand_scores.as_bytes()[..total * 4];
            let mut ids = Vec::with_capacity(total);
            let mut scores = Vec::with_capacity(total);
            for c in ids_raw.as_chunks::<4>().0 {
                ids.push(u32::from_le_bytes(*c));
            }
            for c in scores_raw.as_chunks::<4>().0 {
                scores.push(f32::from_le_bytes(*c));
            }
            Ok((ids, scores))
        } else {
            // Tiny synthetic vocab fallback: host sort directly over `base_logits`.
            let mut ids = Vec::with_capacity(k_depth * pool_size);
            let mut scores = Vec::with_capacity(k_depth * pool_size);
            let raw = &self.ws.base_logits.as_bytes()[..k_depth * vocab_size * 4];
            let all_logits: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            for r in 0..k_depth {
                let row = &all_logits[r * vocab_size..(r + 1) * vocab_size];
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (i as u32, s))
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for &(id, sc) in pairs.iter().take(pool_size) {
                    ids.push(id);
                    scores.push(sc);
                }
            }
            Ok((ids, scores))
        }
    }

    fn eval_hidden_correction_slot(
        &mut self,
        target: &Hy4FlashModel,
        slot_index_1based: usize,
        prev_token: u32,
        candidate_ids: &[u32],
        eos_mask: &[u32],
    ) -> Result<(u32, Option<u32>, f32, f32, f32), Hy4ModelError> {
        let hc = self
            .hidden_correction
            .as_ref()
            .expect("caller checks hidden_correction.is_some()");
        let h = self.config.hidden_size;
        let rms_eps = self.config.rms_norm_eps;

        self.ws
            .prev_tok_u32
            .write_range(0, &prev_token.to_le_bytes())?;

        let enc = target.device().encode()?;
        target
            .trunk
            .embed_tokens
            .encode(&enc, 1, &self.ws.prev_tok_u32, &self.ws.prev_embed)?;

        // Exact concatenation order: `[RMSNorm(Hf[j], hidden_norm) ; RMSNorm(E(prev), embed_norm)]`!
        let hf_row = self
            .ws
            .hf_out
            .byte_slice(slot_index_1based * h * 4, h * 4)?;
        encode_rmsnorm(
            &enc,
            &hf_row,
            &hc.hidden_norm,
            &self.ws.cat_a,
            h,
            1,
            rms_eps,
        )?;
        encode_rmsnorm(
            &enc,
            &self.ws.prev_embed,
            &hc.embed_norm,
            &self.ws.cat_b,
            h,
            1,
            rms_eps,
        )?;
        encode_concat2_f32(&enc, 1, h, &self.ws.cat_a, &self.ws.cat_b, &self.ws.cat_2h)?;
        hc.gate_proj.encode(
            &enc,
            1,
            &self.ws.cat_2h,
            &self.ws.hc_gate,
            Some(&self.ws.act_half),
        )?;
        hc.up_proj.encode(
            &enc,
            1,
            &self.ws.cat_2h,
            &self.ws.hc_up,
            Some(&self.ws.act_half),
        )?;
        encode_swiglu_mul(&enc, &self.ws.hc_gate, &self.ws.hc_up, &self.ws.hc_act, h)?;
        hc.down_proj.encode(
            &enc,
            1,
            &self.ws.hc_act,
            &self.ws.hc_down,
            Some(&self.ws.act_half),
        )?;
        encode_add_f32(&enc, &hf_row, &self.ws.hc_down, &self.ws.hc_out, h)?;

        if let Some(conf_head) = &self.confidence_head {
            conf_head.encode(
                &enc,
                1,
                &self.ws.hc_out,
                &self.ws.conf_out,
                Some(&self.ws.act_half),
            )?;
        }
        enc.finish()?;

        // Zero-copy UMA readout of `h_corr` against the `rv` shortlisted target `lm_head` rows.
        let hc_raw = &self.ws.hc_out.as_bytes()[..h * 4];
        for (dst, c) in self
            .ws
            .host_h_corr
            .iter_mut()
            .zip(hc_raw.as_chunks::<4>().0)
        {
            *dst = f32::from_le_bytes(*c);
        }
        let nc = candidate_ids.len();
        target.trunk.lm_head.score_candidates_host(
            &self.ws.host_h_corr,
            candidate_ids,
            &mut self.ws.host_cand_scores[..nc],
        )?;

        let (id1, id2, s1, s2, softmax_p1) =
            score_top2_and_softmax_p1(candidate_ids, &self.ws.host_cand_scores[..nc], eos_mask);

        let conf = if self.confidence_head.is_some() {
            let b = &self.ws.conf_out.as_bytes()[..4];
            let logit = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            1.0 / (1.0 + (-logit).exp())
        } else {
            softmax_p1
        };
        Ok((id1, id2, s1, s2, conf))
    }

    /// Run `DFly2.1` (`schema_version = 2`) linear-chain proposal and return exact
    /// full-vocabulary logits, confidences, and draft tokens for parity verification.
    pub fn inspect_v2_proposals(
        &mut self,
        target: &Hy4FlashModel,
        session: &Hy4Session,
        anchor_token: u32,
        n_draft: usize,
    ) -> Result<Dfly2ProposalInspection, Hy4ModelError> {
        if self.config.schema_version != 2 || self.logit_correction.is_none() {
            return Err(Hy4ModelError::InvalidState(
                "inspect_v2_proposals requires a schema_version 2 DFly2.1 drafter".to_string(),
            ));
        }
        let max_props = self
            .config
            .block_size
            .saturating_sub(1)
            .min(self.ws.max_block);
        if n_draft == 0 || n_draft > max_props {
            return Err(Hy4ModelError::InvalidState(format!(
                "n_draft ({n_draft}) must be in 1..={max_props}"
            )));
        }
        if !self.can_draft(session, n_draft + 1) {
            return Err(Hy4ModelError::InvalidState(format!(
                "DFly2.1 cannot draft {n_draft} tokens at pos={}",
                session.pos()
            )));
        }
        self.run_v2_backbone_and_base_logits(target, session, anchor_token, n_draft)?;

        let vocab_size = target.trunk.config.text.vocab_size;
        let mut draft_tokens = Vec::with_capacity(n_draft);
        let mut confidences = Vec::with_capacity(n_draft);
        let mut logits = Vec::with_capacity(n_draft);
        let mut prev_tok = anchor_token;
        for j in 0..n_draft {
            let (tok, _id2, _s1, _s2, conf) =
                self.eval_logit_correction_slot(target, j, prev_tok, &[])?;
            let raw_l = &self.ws.lc_logits_total.as_bytes()[..vocab_size * 4];
            let l_vec: Vec<f32> = raw_l
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            draft_tokens.push(tok);
            confidences.push(conf);
            logits.push(l_vec);
            prev_tok = tok;
        }
        Ok(Dfly2ProposalInspection {
            draft_tokens,
            confidences,
            logits,
        })
    }

    /// Stage 1 for `DFly2.1` (`schema_version = 2`):
    /// - Anchor-first block width `W = n_draft` (`tokens = [x_a, mask, ..., mask]`).
    /// - 3-slot `fuse012` input fusion (`gate`, `gate1`, `gate2`) onto slots `0, 1, 2`.
    /// - 5-layer causal MLA + SwiGLU backbone with zero target-KV mutation.
    /// - Batched `W`-row target `lm_head(Hf[0..W])` + `rms_norm(Hf[0..W], dfly_correction_hnorm)`.
    fn run_v2_backbone_and_base_logits(
        &mut self,
        target: &Hy4FlashModel,
        session: &Hy4Session,
        anchor_token: u32,
        w_width: usize,
    ) -> Result<(), Hy4ModelError> {
        let a = session.pos();
        let h = self.config.hidden_size;
        let nh = self.config.num_attention_heads;
        let kv_lora = self.config.kv_lora_rank;
        let qk_nope = self.config.qk_nope_head_dim;
        let qk_rope = self.config.qk_rope_head_dim;
        let v_head_dim = self.config.v_head_dim;
        let kv_row_bytes = (kv_lora + qk_rope) * size_of::<u16>();
        let rms_eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta as f32;
        let attn_scale = 1.0f32 / ((qk_nope + qk_rope) as f32).sqrt();

        // Save the unallocated-past-pos `[a .. a + w_width]` KV bytes per target layer so
        // `session` KV buffers remain 100% bit-for-bit unmutated after drafting finishes.
        let tail_start = a * kv_row_bytes;
        let tail_len = w_width * kv_row_bytes;
        let mut saved_kv_tails: Vec<(usize, Vec<u8>)> =
            Vec::with_capacity(self.config.num_hidden_layers);
        for &target_l in &self.config.target_kv_layers {
            let kv_cache = match &session.layers[target_l] {
                SessionLayerCache::Dsa { kv_cache, .. } => kv_cache,
                SessionLayerCache::Swa { .. } => {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "DFly2.1 expected target DSA cache at layer {target_l}"
                    )));
                }
            };
            if tail_start + tail_len > kv_cache.len() {
                return Err(Hy4ModelError::ContextExceeded {
                    requested: a + w_width,
                    limit: kv_cache.len() / kv_row_bytes.max(1),
                });
            }
            saved_kv_tails.push((
                target_l,
                kv_cache.as_bytes()[tail_start..tail_start + tail_len].to_vec(),
            ));
        }

        // 1. Upload draft tokens `[x_a, mask, ..., mask]` (len = W) and `h_{a-1}`.
        let mut block_ids = Vec::with_capacity(w_width);
        block_ids.push(anchor_token);
        block_ids.resize(w_width, self.config.mask_token_id);
        let block_id_bytes: Vec<u8> = block_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.ws.tokens_u32.write_range(0, &block_id_bytes)?;
        self.ws
            .h_prev
            .write_range(0, &f32_slice_to_bytes(&session.last_final_hidden))?;

        let use_mrope = session.rope_delta() != 0;
        if use_mrope {
            let mut pos_bytes = Vec::with_capacity(w_width * 12);
            for j in 0..w_width {
                let p = (a + j) as i32 + session.rope_delta();
                pos_bytes.extend_from_slice(&p.to_le_bytes());
                pos_bytes.extend_from_slice(&p.to_le_bytes());
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
            self.ws.mrope_positions.write_range(0, &pos_bytes)?;
        }

        // 2. Build per-layer causal sparse key lists `[captured_keys[0..n], a, ..., a+j]`.
        let mut layer_use_sparse = [false; MAX_DFLY_LAYERS];
        let lstride = self.ws.list_stride;
        if let Some(cap) = &session.dfly_capture {
            for (d, &idx_layer) in self.config.target_index_layer.iter().enumerate() {
                let Some(slot) = cap.layer_slot(idx_layer) else {
                    continue;
                };
                if !cap.active[slot] {
                    continue;
                }
                let n = (cap.key_counts[slot].max(0) as usize).min(cap.max_keys);
                if n == 0 {
                    continue;
                }
                let base_keys = &cap.key_indices[slot][..n];
                let mut counts = Vec::with_capacity(w_width);
                for j in 0..w_width {
                    let row = &mut self.ws.host_list_scratch[j * lstride..(j + 1) * lstride];
                    row[..n].copy_from_slice(base_keys);
                    for s in 0..=j {
                        row[n + s] = (a + s) as i32;
                    }
                    counts.push((n + j + 1) as i32);
                }
                let idx_bytes: Vec<u8> = self.ws.host_list_scratch[..w_width * lstride]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let cnt_bytes: Vec<u8> = counts.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.ws.dfly_key_indices[d].write_range(0, &idx_bytes)?;
                self.ws.dfly_key_counts[d].write_range(0, &cnt_bytes)?;
                layer_use_sparse[d] = true;
            }
        }

        let lc = self.logit_correction.as_ref().ok_or_else(|| {
            Hy4ModelError::InvalidState("DFly2.1 drafter is missing logit_correction".to_string())
        })?;

        let mut run_result: Result<(), Hy4ModelError> = (|| {
            let enc = target.device().encode()?;

            // Target embedding lookup for all `w_width` rows.
            target.trunk.embed_tokens.encode(
                &enc,
                w_width,
                &self.ws.tokens_u32,
                &self.ws.hidden,
            )?;

            // 3-slot `fuse012`:
            //   f = eh_proj([RMSNorm(E(x_a), enorm); RMSNorm(h_{a-1}, hnorm)])
            //   H[0] += gate  * f
            //   H[1] += gate1 * f  (if W >= 2)
            //   H[2] += gate2 * f  (if W >= 3)
            let h0_slice = self.ws.hidden.byte_slice(0, h * 4)?;
            encode_rmsnorm(
                &enc,
                &h0_slice,
                &self.mtp_fusion.enorm,
                &self.ws.cat_a,
                h,
                1,
                rms_eps,
            )?;
            encode_rmsnorm(
                &enc,
                &self.ws.h_prev,
                &self.mtp_fusion.hnorm,
                &self.ws.cat_b,
                h,
                1,
                rms_eps,
            )?;
            encode_concat2_f32(&enc, 1, h, &self.ws.cat_a, &self.ws.cat_b, &self.ws.cat_2h)?;
            self.mtp_fusion.eh_proj.encode(
                &enc,
                1,
                &self.ws.cat_2h,
                &self.ws.eh_out,
                Some(&self.ws.act_half),
            )?;
            encode_vision_scaled_residual_add(
                &enc,
                1,
                h,
                &self.ws.eh_out,
                &self.mtp_fusion.gate,
                &h0_slice,
            )
            .map_err(|err| {
                Hy4ModelError::InvalidState(format!("DFly2.1 fuse012 gate0 failed: {err}"))
            })?;
            if self.config.fusion_mode == Dfly2FusionMode::Fuse012 {
                if w_width >= 2 {
                    if let Some(g1) = &self.mtp_fusion.gate1 {
                        let h1_slice = self.ws.hidden.byte_slice(h * 4, h * 4)?;
                        encode_vision_scaled_residual_add(
                            &enc,
                            1,
                            h,
                            &self.ws.eh_out,
                            g1,
                            &h1_slice,
                        )
                        .map_err(|err| {
                            Hy4ModelError::InvalidState(format!(
                                "DFly2.1 fuse012 gate1 failed: {err}"
                            ))
                        })?;
                    }
                }
                if w_width >= 3 {
                    if let Some(g2) = &self.mtp_fusion.gate2 {
                        let h2_slice = self.ws.hidden.byte_slice(2 * h * 4, h * 4)?;
                        encode_vision_scaled_residual_add(
                            &enc,
                            1,
                            h,
                            &self.ws.eh_out,
                            g2,
                            &h2_slice,
                        )
                        .map_err(|err| {
                            Hy4ModelError::InvalidState(format!(
                                "DFly2.1 fuse012 gate2 failed: {err}"
                            ))
                        })?;
                    }
                }
            }

            // 5 DFly2.1 single-stream causal MLA + Dense SwiGLU layers.
            let mlp_elems = w_width * self.config.intermediate_size;
            let hidden_elems = w_width * h;
            for (d, layer) in self.layers.iter().enumerate() {
                let target_l = self.config.target_kv_layers[d];
                let kv_cache = match &session.layers[target_l] {
                    SessionLayerCache::Dsa { kv_cache, .. } => kv_cache,
                    SessionLayerCache::Swa { .. } => {
                        return Err(Hy4ModelError::InvalidState(format!(
                            "DFly2.1 layer {d} expected target DSA cache at layer {target_l}"
                        )));
                    }
                };

                encode_rmsnorm(
                    &enc,
                    &self.ws.hidden,
                    &layer.input_layernorm,
                    &self.ws.normed,
                    h,
                    w_width,
                    rms_eps,
                )?;
                layer.q_a_proj.encode(
                    &enc,
                    w_width,
                    &self.ws.normed,
                    &self.ws.q_a,
                    Some(&self.ws.act_half),
                )?;
                encode_rmsnorm(
                    &enc,
                    &self.ws.q_a,
                    &layer.q_a_layernorm,
                    &self.ws.qr,
                    self.config.q_lora_rank,
                    w_width,
                    rms_eps,
                )?;
                layer.q_b_proj.encode(
                    &enc,
                    w_width,
                    &self.ws.qr,
                    &self.ws.q_b,
                    Some(&self.ws.act_half),
                )?;
                layer.kv_a_proj_with_mqa.encode(
                    &enc,
                    w_width,
                    &self.ws.normed,
                    &self.ws.kv_a,
                    Some(&self.ws.act_half),
                )?;

                let write_shape =
                    MlaWriteKvShape::new(w_width, kv_lora, qk_rope, a, 0, theta, rms_eps)?;
                let prep_shape = MlaPrepQShape::from_interleaved_q_b(
                    w_width, nh, kv_lora, qk_nope, qk_rope, a, theta,
                )?;
                if use_mrope {
                    encode_mla_write_kv_mrope(
                        &enc,
                        write_shape,
                        &self.ws.kv_a,
                        &layer.kv_a_layernorm,
                        &self.ws.mrope_positions,
                        target.mrope_selector(),
                        kv_cache,
                    )?;
                    encode_mla_prep_q_mrope(
                        &enc,
                        prep_shape,
                        &self.ws.q_b,
                        0,
                        &self.ws.q_b,
                        qk_nope * 4,
                        &self.ws.mrope_positions,
                        target.mrope_selector(),
                        layer.embed_q.as_view(),
                        &self.ws.qa_f16,
                    )?;
                } else {
                    encode_mla_write_kv(
                        &enc,
                        write_shape,
                        &self.ws.kv_a,
                        &layer.kv_a_layernorm,
                        kv_cache,
                    )?;
                    encode_mla_prep_q(
                        &enc,
                        prep_shape,
                        &self.ws.q_b,
                        0,
                        &self.ws.q_b,
                        qk_nope * 4,
                        layer.embed_q.as_view(),
                        &self.ws.qa_f16,
                    )?;
                }

                let attend_mode = if layer_use_sparse[d] {
                    MlaAttendMode::SparseKeyList {
                        key_indices: &self.ws.dfly_key_indices[d],
                        key_counts: &self.ws.dfly_key_counts[d],
                        max_keys: lstride,
                        ring_capacity: 0,
                    }
                } else {
                    MlaAttendMode::Causal { ring_capacity: 0 }
                };
                encode_mla_attend(
                    &enc,
                    MlaAttendShape::new(w_width, nh, kv_lora, qk_rope, a, attn_scale)?,
                    attend_mode,
                    &self.ws.qa_f16,
                    kv_cache,
                    &layer.learnable_sink,
                    Some(&self.ws.mla_splitk),
                    &self.ws.attn_ctx_f16,
                )?;

                layer.linear_gate.encode(
                    &enc,
                    w_width,
                    &self.ws.normed,
                    &self.ws.attn_gate,
                    Some(&self.ws.act_half),
                )?;
                encode_mla_vup_gate(
                    &enc,
                    MlaVupGateShape::contiguous(w_width, nh, kv_lora, v_head_dim)?,
                    &self.ws.attn_ctx_f16,
                    layer.unembed_out.as_view(),
                    &self.ws.attn_gate,
                    &self.ws.attn_vup,
                )?;
                layer.o_proj.encode(
                    &enc,
                    w_width,
                    &self.ws.attn_vup,
                    &self.ws.sub_raw,
                    Some(&self.ws.act_half),
                )?;
                if let Some(ppn) = &layer.post_proj_norm {
                    encode_rmsnorm(
                        &enc,
                        &self.ws.sub_raw,
                        ppn,
                        &self.ws.sub_out,
                        h,
                        w_width,
                        rms_eps,
                    )?;
                } else {
                    encode_copy_f32(&enc, &self.ws.sub_raw, &self.ws.sub_out, hidden_elems)?;
                }
                encode_add_f32(
                    &enc,
                    &self.ws.hidden,
                    &self.ws.sub_out,
                    &self.ws.hidden,
                    hidden_elems,
                )?;

                encode_rmsnorm(
                    &enc,
                    &self.ws.hidden,
                    &layer.post_attention_layernorm,
                    &self.ws.normed,
                    h,
                    w_width,
                    rms_eps,
                )?;
                layer.mlp_gate.encode(
                    &enc,
                    w_width,
                    &self.ws.normed,
                    &self.ws.mlp_gate,
                    Some(&self.ws.act_half),
                )?;
                layer.mlp_up.encode(
                    &enc,
                    w_width,
                    &self.ws.normed,
                    &self.ws.mlp_up,
                    Some(&self.ws.act_half),
                )?;
                encode_swiglu_mul(
                    &enc,
                    &self.ws.mlp_gate,
                    &self.ws.mlp_up,
                    &self.ws.mlp_act,
                    mlp_elems,
                )?;
                layer.mlp_down.encode(
                    &enc,
                    w_width,
                    &self.ws.mlp_act,
                    &self.ws.sub_raw,
                    Some(&self.ws.act_half),
                )?;
                encode_add_f32(
                    &enc,
                    &self.ws.hidden,
                    &self.ws.sub_raw,
                    &self.ws.hidden,
                    hidden_elems,
                )?;
            }

            // Final RMSNorm across all `w_width` rows -> `ws.hf_out[0..w_width]`.
            encode_rmsnorm(
                &enc,
                &self.ws.hidden,
                &self.final_norm,
                &self.ws.hf_out,
                h,
                w_width,
                rms_eps,
            )?;

            // Stage 1 batched base logits `W_lm @ Hf[0..w_width]` AND pre-normed
            // `rms_norm(Hf[0..w_width], dfly_correction_hnorm)` for ALL `w_width` slots (`first = 0`).
            let hf_slice = self.ws.hf_out.byte_slice(0, w_width * h * 4)?;
            target.trunk.lm_head.encode(
                &enc,
                w_width,
                &hf_slice,
                &self.ws.base_logits,
                Some(&self.ws.act_half),
            )?;
            encode_rmsnorm(
                &enc,
                &hf_slice,
                &lc.hidden_norm,
                &self.ws.h_corr_norm,
                h,
                w_width,
                rms_eps,
            )?;
            enc.finish()?;
            Ok(())
        })();

        // Always restore target KV tail bytes so target KV buffers suffer ZERO mutation.
        for (target_l, orig) in saved_kv_tails {
            if let SessionLayerCache::Dsa { kv_cache, .. } = &session.layers[target_l] {
                let mut buf = kv_cache.clone();
                if let Err(err) = buf.write_range(tail_start, &orig) {
                    if run_result.is_ok() {
                        run_result = Err(Hy4ModelError::InvalidState(format!(
                            "DFly2.1 KV tail restore failed at layer {target_l}: {err}"
                        )));
                    }
                }
            }
        }
        run_result
    }

    /// Stage 2 for `DFly2.1` (`schema_version = 2`):
    /// Exact full-vocabulary rank-`R` logit correction `(W_lm @ Hf[j]) + (W_corr_out @ delta_j)`
    /// and biased `[H + R -> 1]` confidence `sigmoid(w · [Hf[j]; delta_j] + b)`.
    fn eval_logit_correction_slot(
        &mut self,
        target: &Hy4FlashModel,
        slot_0based: usize,
        prev_token: u32,
        eos_mask: &[u32],
    ) -> Result<(u32, Option<u32>, f32, f32, f32), Hy4ModelError> {
        let lc = self.logit_correction.as_ref().ok_or_else(|| {
            Hy4ModelError::InvalidState("DFly2.1 drafter is missing logit_correction".to_string())
        })?;
        let h = self.config.hidden_size;
        let rank = lc.rank;
        let vocab_size = target.trunk.config.text.vocab_size;
        let rms_eps = self.config.rms_norm_eps;

        self.ws
            .prev_tok_u32
            .write_range(0, &prev_token.to_le_bytes())?;
        // Zero the `rank`-element destination so `scaled_residual_add` computes `scale[j] * delta_raw`.
        let zeros = vec![0u8; rank * 4];
        self.ws.lc_delta_scaled.write_range(0, &zeros)?;

        let use_gpu_top16 = vocab_size >= 16 && eos_mask.len() <= 8;
        let enc = target.device().encode()?;
        target
            .trunk
            .embed_tokens
            .encode(&enc, 1, &self.ws.prev_tok_u32, &self.ws.prev_embed)?;
        encode_rmsnorm(
            &enc,
            &self.ws.prev_embed,
            &lc.embed_norm,
            &self.ws.cat_b,
            h,
            1,
            rms_eps,
        )?;
        // Exact T2 concatenation order: `[RMSNorm(Hf[j], hnorm); RMSNorm(E(prev), enorm)]`!
        let h_norm_row = self.ws.h_corr_norm.byte_slice(slot_0based * h * 4, h * 4)?;
        encode_concat2_f32(&enc, 1, h, &h_norm_row, &self.ws.cat_b, &self.ws.cat_2h)?;
        lc.gate_proj.encode(
            &enc,
            1,
            &self.ws.cat_2h,
            &self.ws.hc_gate,
            Some(&self.ws.act_half),
        )?;
        lc.up_proj.encode(
            &enc,
            1,
            &self.ws.cat_2h,
            &self.ws.hc_up,
            Some(&self.ws.act_half),
        )?;
        encode_swiglu_mul(&enc, &self.ws.hc_gate, &self.ws.hc_up, &self.ws.hc_act, h)?;
        lc.down_proj.encode(
            &enc,
            1,
            &self.ws.hc_act,
            &self.ws.lc_delta_raw,
            Some(&self.ws.act_half),
        )?;
        encode_vision_scaled_residual_add(
            &enc,
            1,
            rank,
            &self.ws.lc_delta_raw,
            &lc.scale_vecs[slot_0based],
            &self.ws.lc_delta_scaled,
        )
        .map_err(|err| {
            Hy4ModelError::InvalidState(format!("DFly2.1 logit_correction scale failed: {err}"))
        })?;
        lc.out_proj.encode(
            &enc,
            1,
            &self.ws.lc_delta_scaled,
            &self.ws.lc_logits_delta,
            Some(&self.ws.act_half),
        )?;
        let base_row = self
            .ws
            .base_logits
            .byte_slice(slot_0based * vocab_size * 4, vocab_size * 4)?;
        encode_add_f32(
            &enc,
            &base_row,
            &self.ws.lc_logits_delta,
            &self.ws.lc_logits_total,
            vocab_size,
        )?;
        if use_gpu_top16 {
            encode_top_k_pool_with_workspace(
                &enc,
                1,
                vocab_size,
                16,
                &self.ws.lc_logits_total,
                Some(&self.ws.topk_ws),
                &self.ws.lc_top_ids,
                &self.ws.lc_top_scores,
            )
            .map_err(|err| {
                Hy4ModelError::InvalidState(format!("DFly2.1 top-16 readout failed: {err}"))
            })?;
        }
        enc.finish()?;

        // Read `Hf[j]` and scaled `delta_j` directly from UMA shared memory for biased confidence.
        let hf_raw = &self.ws.hf_out.as_bytes()[slot_0based * h * 4..(slot_0based + 1) * h * 4];
        for (dst, c) in self
            .ws
            .host_h_corr
            .iter_mut()
            .zip(hf_raw.as_chunks::<4>().0)
        {
            *dst = f32::from_le_bytes(*c);
        }
        let delta_raw = &self.ws.lc_delta_scaled.as_bytes()[..rank * 4];
        for (dst, c) in self
            .ws
            .host_delta_scratch
            .iter_mut()
            .zip(delta_raw.as_chunks::<4>().0)
        {
            *dst = f32::from_le_bytes(*c);
        }

        let (id1, id2, s1, s2, softmax_p1) = if use_gpu_top16 {
            let mut ids = [0u32; 16];
            let mut scores = [0.0f32; 16];
            for (dst, c) in ids
                .iter_mut()
                .zip(self.ws.lc_top_ids.as_bytes()[..16 * 4].as_chunks::<4>().0)
            {
                *dst = u32::from_le_bytes(*c);
            }
            for (dst, c) in scores.iter_mut().zip(
                self.ws.lc_top_scores.as_bytes()[..16 * 4]
                    .as_chunks::<4>()
                    .0,
            ) {
                *dst = f32::from_le_bytes(*c);
            }
            score_top2_and_softmax_p1(&ids, &scores, eos_mask)
        } else {
            let raw = &self.ws.lc_logits_total.as_bytes()[..vocab_size * 4];
            let ids: Vec<u32> = (0..vocab_size as u32).collect();
            let scores: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            score_top2_and_softmax_p1(&ids, &scores, eos_mask)
        };

        let conf = match &self.biased_confidence {
            Some(bc) => bc.eval_prob(&self.ws.host_h_corr, &self.ws.host_delta_scratch),
            None => softmax_p1,
        };
        Ok((id1, id2, s1, s2, conf))
    }
}

fn choose_shortlist_size(requested: usize, vocab_size: usize, max_shortlist: usize) -> usize {
    let cap = requested.clamp(1, max_shortlist).min(vocab_size);
    if cap >= 16 {
        let pow2 = cap.next_power_of_two();
        if pow2 <= vocab_size && pow2 <= max_shortlist {
            pow2
        } else {
            (pow2 / 2).max(16).min(vocab_size)
        }
    } else {
        cap
    }
}

fn score_top2_and_softmax_p1(
    ids: &[u32],
    scores: &[f32],
    eos_mask: &[u32],
) -> (u32, Option<u32>, f32, f32, f32) {
    let mut id1 = ids[0];
    let mut id2: Option<u32> = None;
    let mut s1 = f32::NEG_INFINITY;
    let mut s2 = f32::NEG_INFINITY;

    for (&id, &raw_sc) in ids.iter().zip(scores.iter()) {
        let sc = if !eos_mask.is_empty() && eos_mask.contains(&id) {
            f32::NEG_INFINITY
        } else {
            raw_sc
        };
        if sc > s1 || (sc == s1 && id < id1) {
            if s1 > f32::NEG_INFINITY && id1 != id {
                s2 = s1;
                id2 = Some(id1);
            }
            s1 = sc;
            id1 = id;
        } else if id != id1 && (sc > s2 || (sc == s2 && id2.is_none_or(|cur| id < cur))) {
            s2 = sc;
            id2 = Some(id);
        }
    }

    let mut denom = 0.0f64;
    for (&id, &raw_sc) in ids.iter().zip(scores.iter()) {
        if !eos_mask.is_empty() && eos_mask.contains(&id) {
            continue;
        }
        denom += f64::from(raw_sc - s1).exp();
    }
    let p1 = if denom > 0.0 {
        (1.0 / denom) as f32
    } else {
        0.5
    };
    (id1, id2, s1, s2, p1.clamp(0.0, 1.0))
}

fn encode_swiglu_mul(
    enc: &Encoder<'_>,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    enc.bind(0, gate);
    enc.bind(1, up);
    enc.bind(2, out);
    enc.set_u32(3, count as u32);
    enc.dispatch(SWIGLU_MUL_KERNEL, count, 1, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_greedy_walks_branched_tree_and_stops_at_eos() {
        // Tree:
        //   0 (root, tok=10)
        //   ├── 1 (tok=20)
        //   │   └── 3 (tok=30)
        //   └── 2 (tok=25)
        //       └── 4 (tok=40)
        let tree = Dfly2DraftTree {
            tokens: vec![10, 20, 25, 30, 40],
            parents: vec![-1, 0, 0, 1, 2],
            depths: vec![0, 1, 1, 2, 2],
            node_conf: vec![1.0, 0.7, 0.25, 0.8, 0.6],
            node_reach: vec![1.0, 0.7, 0.25, 0.56, 0.15],
            is_branched: true,
            draft_elapsed_ms: 0.0,
        };

        // Target chooses second branch `25` at root, then `40` at node 2, then bonus `99` at node 4.
        let (acc, emitted) = tree.verify_greedy(&[25, 99, 40, 88, 99], |t| t == 1);
        assert_eq!(acc, vec![0, 2, 4]);
        assert_eq!(emitted, vec![25, 40, 99]);

        // Target emits EOS (1) at node 2 -> must stop without chasing node 4 even if node 4 matched!
        let (acc_eos, emitted_eos) = tree.verify_greedy(&[25, 99, 1, 88, 99], |t| t == 1);
        assert_eq!(acc_eos, vec![0, 2]);
        assert_eq!(emitted_eos, vec![25, 1]);

        // Mismatched argmax length returns empty without panicking.
        let (acc_bad, emitted_bad) = tree.verify_greedy(&[25], |_| false);
        assert!(acc_bad.is_empty() && emitted_bad.is_empty());
    }

    #[test]
    fn discover_dfly2_dir_is_fail_open_on_absent_and_invalid() {
        let dir = std::env::temp_dir().join(format!("genie-dfly2-disc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert!(matches!(discover_dfly2_dir(&dir), Dfly2Discovery::Absent));

        // Corrupt dfly/config.json -> Invalid (never panics).
        let dfly = dir.join("dfly");
        std::fs::create_dir_all(&dfly).unwrap();
        std::fs::write(dfly.join("config.json"), "{bad json").unwrap();
        assert!(matches!(
            discover_dfly2_dir(&dir),
            Dfly2Discovery::Invalid { .. }
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_test_dfly_safetensors(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut total_bytes = 0usize;
        for &(name, dtype, shape) in tensors {
            let elems: usize = shape.iter().product();
            let elem_bytes = match dtype {
                "BF16" => 2,
                "F32" => 4,
                _ => unreachable!(),
            };
            let len = elems * elem_bytes;
            let start = offset;
            let end = start + len;
            offset = end;
            total_bytes += len;
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut raw = Vec::with_capacity(8 + header_bytes.len() + total_bytes);
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header_bytes);
        raw.resize(raw.len() + total_bytes, 0);
        std::fs::write(path, raw).unwrap();
    }

    #[test]
    fn discovers_inline_index_and_root_dfly_safetensors_with_fused_kv_b_proj() {
        let base = std::env::temp_dir().join(format!("genie-dfly2-inline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);

        // Minimal 2-layer target config with inline 1-layer DFly2 metadata (nace-ai style).
        let target_cfg_json = serde_json::json!({
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForCausalLM"],
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32,
            "v_head_dim": 64,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "sliding_window": 128,
            "max_position_embeddings": 1024,
            "vocab_size": 256,
            "swa_pattern": [0, 0],
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "rope_parameters": {
                "deepseek_sparse_attention": {
                    "rope_theta": 10000000.0,
                    "mrope_interleaved": true,
                    "mrope_section": [6, 5, 5]
                }
            },
            "use_mla": true,
            "use_dsa": true,
            "gated_mla": true,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "speculative_config": {
                "method": "dfly",
                "model": "dfly",
                "num_speculative_tokens": 5
            },
            "dfly_num_hidden_layers": 1,
            "dfly_target_kv_layers": [1],
            "dfly_target_index_layer": [1],
            "dfly_target_index_topk": 64,
            "dfly_mask_token_id": 10,
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": true
        })
        .to_string();

        // Fused `kv_b_proj` (`[heads*(qk_nope+v_dim), kv_lora_rank]` = `[2*(32+64), 64]` = `[192, 64]`)
        // under `model.dfly_layers.*` (matching `nace-ai/model-dfly.safetensors`).
        let dfly_tensors: Vec<(&str, &str, &[usize])> = vec![
            (
                "model.dfly_layers.mtp_fusion.eh_proj.weight",
                "BF16",
                &[128, 256],
            ),
            ("model.dfly_layers.mtp_fusion.enorm.weight", "BF16", &[128]),
            ("model.dfly_layers.mtp_fusion.hnorm.weight", "BF16", &[128]),
            ("model.dfly_layers.mtp_fusion.gate", "BF16", &[128]),
            (
                "model.dfly_layers.hidden_correction.embed_norm.weight",
                "BF16",
                &[128],
            ),
            (
                "model.dfly_layers.hidden_correction.hidden_norm.weight",
                "BF16",
                &[128],
            ),
            (
                "model.dfly_layers.hidden_correction.gate_proj.weight",
                "BF16",
                &[128, 256],
            ),
            (
                "model.dfly_layers.hidden_correction.up_proj.weight",
                "BF16",
                &[128, 256],
            ),
            (
                "model.dfly_layers.hidden_correction.down_proj.weight",
                "BF16",
                &[128, 128],
            ),
            ("model.dfly_layers.final_norm.weight", "BF16", &[128]),
            (
                "model.dfly_layers.confidence_head.proj.weight",
                "BF16",
                &[1, 128],
            ),
            ("model.dfly_layers.0.input_layernorm.weight", "BF16", &[128]),
            (
                "model.dfly_layers.0.post_attention_layernorm.weight",
                "BF16",
                &[128],
            ),
            (
                "model.dfly_layers.0.self_attn.q_a_proj.weight",
                "BF16",
                &[64, 128],
            ),
            (
                "model.dfly_layers.0.self_attn.q_a_layernorm.weight",
                "BF16",
                &[64],
            ),
            (
                "model.dfly_layers.0.self_attn.q_b_proj.weight",
                "BF16",
                &[128, 64],
            ),
            (
                "model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight",
                "BF16",
                &[96, 128],
            ),
            (
                "model.dfly_layers.0.self_attn.kv_a_layernorm.weight",
                "BF16",
                &[64],
            ),
            (
                "model.dfly_layers.0.self_attn.kv_b_proj.weight",
                "BF16",
                &[192, 64],
            ),
            (
                "model.dfly_layers.0.self_attn.linear_gate.weight",
                "BF16",
                &[128, 128],
            ),
            (
                "model.dfly_layers.0.self_attn.o_proj.weight",
                "BF16",
                &[128, 128],
            ),
            (
                "model.dfly_layers.0.self_attn.post_proj_norm.weight",
                "BF16",
                &[128],
            ),
            (
                "model.dfly_layers.0.self_attn.learnable_sink_param",
                "BF16",
                &[2],
            ),
            (
                "model.dfly_layers.0.mlp.gate_proj.weight",
                "BF16",
                &[256, 128],
            ),
            (
                "model.dfly_layers.0.mlp.up_proj.weight",
                "BF16",
                &[256, 128],
            ),
            (
                "model.dfly_layers.0.mlp.down_proj.weight",
                "BF16",
                &[128, 256],
            ),
        ];

        // 1. Inline `model.safetensors.index.json` layout (`nace-ai` style).
        let inline_dir = base.join("inline");
        std::fs::create_dir_all(&inline_dir).unwrap();
        std::fs::write(inline_dir.join("config.json"), &target_cfg_json).unwrap();
        write_test_dfly_safetensors(&inline_dir.join("model-dfly.safetensors"), &dfly_tensors);
        write_test_dfly_safetensors(
            &inline_dir.join("model-00001.safetensors"),
            &[("model.norm.weight", "BF16", &[128])],
        );
        let mut weight_map = serde_json::Map::new();
        for &(name, _, _) in &dfly_tensors {
            weight_map.insert(
                name.to_string(),
                serde_json::Value::String("model-dfly.safetensors".to_string()),
            );
        }
        weight_map.insert(
            "model.norm.weight".to_string(),
            serde_json::Value::String("model-00001.safetensors".to_string()),
        );
        std::fs::write(
            inline_dir.join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": weight_map }).to_string(),
        )
        .unwrap();

        let disc_inline = discover_dfly2_dir(&inline_dir);
        let (found_cfg, est_bytes) = match disc_inline {
            Dfly2Discovery::Found {
                dir,
                config,
                estimated_weight_bytes,
            } => {
                assert_eq!(dir, inline_dir);
                (config, estimated_weight_bytes)
            }
            other => panic!("expected inline Found, got {other:?}"),
        };
        assert_eq!(found_cfg.block_size, 6);
        assert_eq!(found_cfg.num_hidden_layers, 1);
        assert!(est_bytes > 0);
        let w = Dfly2Weights::open_inline_or_root(&inline_dir)
            .unwrap()
            .unwrap();
        let mapped = w.map_architecture(&found_cfg).unwrap();
        assert!(matches!(
            mapped.layers[0].self_attn.kv_b,
            crate::weights::MappedMlaKvB::Fused { .. }
        ));
        assert!(mapped.confidence_head.is_some());

        // 2. Standalone root `dfly.safetensors` layout.
        let root_dir = base.join("root_dfly");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::write(root_dir.join("config.json"), &target_cfg_json).unwrap();
        write_test_dfly_safetensors(&root_dir.join("dfly.safetensors"), &dfly_tensors);
        assert!(matches!(
            discover_dfly2_dir(&root_dir),
            Dfly2Discovery::Found { .. }
        ));

        // 3. Negative control: `dfly_*` in config.json but NO dfly tensors anywhere -> Absent.
        let absent_dir = base.join("absent_dfly");
        std::fs::create_dir_all(&absent_dir).unwrap();
        std::fs::write(absent_dir.join("config.json"), &target_cfg_json).unwrap();
        write_test_dfly_safetensors(
            &absent_dir.join("model-00001.safetensors"),
            &[("model.norm.weight", "BF16", &[128])],
        );
        std::fs::write(
            absent_dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": { "model.norm.weight": "model-00001.safetensors" }
            })
            .to_string(),
        )
        .unwrap();
        assert!(matches!(
            discover_dfly2_dir(&absent_dir),
            Dfly2Discovery::Absent
        ));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn score_top2_and_softmax_p1_masks_eos_ids_and_renormalizes() {
        let ids = [2u32, 10, 20, 30];
        let scores = [10.0f32, 4.0, 2.0, 0.0];
        let (raw_id1, _, _, _, _) = score_top2_and_softmax_p1(&ids, &scores, &[]);
        assert_eq!(raw_id1, 2);

        let (id1, id2, s1, s2, p1) = score_top2_and_softmax_p1(&ids, &scores, &[2]);
        assert_eq!(id1, 10);
        assert_eq!(id2, Some(20));
        assert!((s1 - 4.0).abs() < 1e-6);
        assert!((s2 - 2.0).abs() < 1e-6);
        let expected_p1 = 1.0 / (1.0 + (-2.0f64).exp() + (-4.0f64).exp());
        assert!((f64::from(p1) - expected_p1).abs() < 1e-5);
    }
}
