//! Native loader and single-command-buffer executor for bundled `uzu`
//! (`DFlashSpeculatorConfig`) 4-bit `Q4G32 + FWHT32` DFlash2 drafters and
//! optional `Weaver` tree builders (`<uzu_model>/speculator/`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use metal::dflash::{
    encode_capture_gather_at, encode_conv_residual_stage, encode_conv_stage,
    encode_draft_attention_bf16, encode_draft_context_kv_ring_bf16, encode_draft_split_qkv_rope,
    encode_embed_q4_fwht32_rmsnorm_to_i8_g32, encode_q4g32_fwht_matmul,
    encode_q4g64_indexed_readout, encode_rmsnorm_affine_f32, encode_swiglu_concat_f32,
    encode_top_k_pool_with_workspace, encode_weaver_ancestor_attn,
    encode_weaver_ancestor_attn_to_i8_g32, encode_weaver_init, encode_weaver_prefix_kv,
    encode_weaver_select_fused, ConvBuffers, ConvShape, DraftAttentionShape, NormShortcut,
};
use metal::nn::{
    encode_f32_to_i8_g32, encode_fwht32_in_to_i8_g32, encode_q4_gemv_mxu_ext,
    encode_q4_matmul_w4a8_mxu, encode_rmsnorm_affine_to_i8_g32,
    encode_swiglu_concat_bf16_fwht32_in_to_i8_g32, repack_q4_zp_slices_to_mxu, w4a8_storage_rows,
    Buffer, Device, Encoder, MxuEpilogue, MxuGroupSize, MxuNormShortcut, MxuQ4Weight, MxuSchedule,
};

use crate::config::{AttentionHeads, ConfigError, DflashConfig, Quantization, SelectorSoftcapMode};
use crate::ledger::LedgerError;
use crate::model::{
    AttentionSplit, DrafterContext, DrafterError, DrafterGeometry, DrafterScratch, TargetVocabulary,
};
use crate::selector::{DraftTree, SelectorGeometry};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UzuDtype {
    F32,
    Bf16,
    U8,
    I32,
}

#[derive(Debug, Clone)]
struct UzuHeaderTensor {
    dtype: UzuDtype,
    shape: Vec<usize>,
    offsets: [usize; 2],
}

#[derive(Debug, Clone)]
struct UzuHeader {
    tensors: BTreeMap<String, UzuHeaderTensor>,
    header_bytes: usize,
}

#[derive(Debug, serde::Deserialize)]
struct RawSafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, serde::Deserialize)]
struct RawSafetensorHeader {
    #[serde(default)]
    __metadata__: Option<serde_json::Value>,
    #[serde(flatten)]
    tensors: BTreeMap<String, RawSafetensorEntry>,
}

impl UzuHeader {
    fn read(path: &Path) -> Result<Self, DrafterError> {
        let mut file = File::open(path).map_err(|source| {
            DrafterError::Ledger(LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })
        })?;
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(|source| {
            DrafterError::Ledger(LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })
        })?;
        let header_len_u64 = u64::from_le_bytes(len_bytes);
        if header_len_u64 > 32 * 1024 * 1024 {
            return Err(DrafterError::Ledger(LedgerError::HeaderTooLarge {
                declared: header_len_u64,
            }));
        }
        let header_bytes = header_len_u64 as usize;
        let mut raw_json = vec![0u8; header_bytes];
        file.read_exact(&mut raw_json).map_err(|source| {
            DrafterError::Ledger(LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })
        })?;
        let parsed: RawSafetensorHeader = serde_json::from_slice(&raw_json).map_err(|err| {
            DrafterError::Ledger(LedgerError::MalformedHeader {
                message: err.to_string(),
            })
        })?;
        let _ = parsed.__metadata__;
        let mut tensors = BTreeMap::new();
        for (name, entry) in parsed.tensors {
            let dtype = match entry.dtype.as_str() {
                "F32" => UzuDtype::F32,
                "BF16" => UzuDtype::Bf16,
                "U8" => UzuDtype::U8,
                "I32" => UzuDtype::I32,
                other => {
                    return Err(DrafterError::Ledger(LedgerError::UnknownDtype {
                        name,
                        found: other.to_string(),
                    }));
                }
            };
            tensors.insert(
                name,
                UzuHeaderTensor {
                    dtype,
                    shape: entry.shape,
                    offsets: entry.data_offsets,
                },
            );
        }
        Ok(Self {
            tensors,
            header_bytes,
        })
    }
}

const CONFIG_FILE: &str = "config.json";
const SHAPES_FILE: &str = "shapes.json";
const CHECKPOINT_FILE: &str = "model.safetensors";

const WEAVER_MAX_CANDIDATES: usize = 512;
const WEAVER_MAX_ROUNDS: usize = 16;
const WEAVER_MAX_EXPAND_PER_ROUND: usize = 4;
const WEAVER_MAX_EXPAND_WIDTH: usize = 4;
const WEAVER_MAX_TREE_SLOTS: usize = 1 + (WEAVER_MAX_ROUNDS - 1) * WEAVER_MAX_EXPAND_PER_ROUND; // 61
const WEAVER_MAX_FRONTIER_SLOTS: usize = WEAVER_MAX_TREE_SLOTS * WEAVER_MAX_EXPAND_WIDTH; // 244

/// Return `true` when `directory/config.json` declares `"type": "DFlashSpeculatorConfig"`.
pub fn is_uzu_speculator_dir(directory: &Path) -> bool {
    let Ok(bytes) = std::fs::read(directory.join(CONFIG_FILE)) else {
        return false;
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    val.get("type").and_then(|v| v.as_str()) == Some("DFlashSpeculatorConfig")
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawSpeculatorProbe {
    #[serde(rename = "type")]
    kind: String,
    draft_config: RawUzuDraftConfig,
    #[serde(default)]
    weaver_config: Option<RawUzuWeaverConfig>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuDraftConfig {
    model_dim: usize,
    hidden_dim: usize,
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    num_target_layers: usize,
    vocab_size: usize,
    context_norm_config: RawUzuNormConfig,
    rope_config: RawUzuRopeConfig,
    layer_configs: Vec<RawUzuLayerConfig>,
    output_norm_config: RawUzuNormConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuNormConfig {
    epsilon: f32,
    #[serde(default)]
    has_biases: bool,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuRopeConfig {
    base: f32,
    head_dim: usize,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuLayerConfig {
    mixer: RawUzuMixerConfig,
    mlp: RawUzuMlpWrapperConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuMixerConfig {
    pre_norm_config: RawUzuNormConfig,
    conv_config: RawUzuConvWrapperConfig,
    body_config: RawUzuAttentionBodyConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuConvWrapperConfig {
    conv_kernel_size: usize,
    conv_group_size: usize,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuAttentionBodyConfig {
    num_heads: usize,
    num_groups: usize,
    head_dim: usize,
    is_causal: bool,
    sliding_window_size: usize,
    #[serde(default)]
    has_gate: bool,
    #[serde(default)]
    has_qkvg_biases: bool,
    #[serde(default)]
    has_out_biases: bool,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuMlpWrapperConfig {
    pre_norm_config: RawUzuNormConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawUzuWeaverConfig {
    model_dim: usize,
    target_model_dim: usize,
    target_embedding_dim: usize,
    num_layers: usize,
    num_heads: usize,
    hidden_dim: usize,
    max_depth: usize,
    candidate_pool_size: usize,
    norm_config: RawUzuNormConfig,
    rope_config: RawUzuRopeConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(tag = "type")]
pub enum UzuTreeConstructionMethod {
    Argmax,
    Weaver {
        rounds: usize,
        expand_per_round: usize,
        expand_width: usize,
    },
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct UzuTreeShape {
    pub tree_budget: usize,
    pub max_tree_depth: usize,
    #[serde(default)]
    pub dflash_depth_override: Option<usize>,
    pub construction_method: UzuTreeConstructionMethod,
}

enum UzuWeightStorage {
    Mxu(MxuQ4Weight),
    Raw {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
}

struct UzuLinear {
    storage: UzuWeightStorage,
    in_signs: Option<Buffer>,
    out_signs: Option<Buffer>,
    linear_bias: Option<Buffer>,
    out_features: usize,
    in_features: usize,
}

struct UzuDraftLayer {
    attn_norm: Buffer,
    attn_norm_eps: f32,
    attn_kernel_proj: UzuLinear,
    attn_conv_base: Buffer,
    qkv_proj: UzuLinear,
    q_norm_bf16: Buffer,
    k_norm_bf16: Buffer,
    o_proj: UzuLinear,
    mlp_norm: Buffer,
    mlp_norm_eps: f32,
    mlp_kernel_proj: UzuLinear,
    mlp_conv_base: Buffer,
    up_proj: UzuLinear,
    down_proj: UzuLinear,
}

struct UzuWeaverBlock {
    pre_attn_norm_s: Buffer,
    pre_attn_norm_b: Option<Buffer>,
    qkv_proj: UzuLinear,
    out_proj: UzuLinear,
    pre_mlp_norm_s: Buffer,
    pre_mlp_norm_b: Option<Buffer>,
    mlp_up_proj: UzuLinear,
    mlp_down_proj: UzuLinear,
}

struct UzuWeaverWeights {
    embed_norm_s: Buffer,
    embed_norm_b: Option<Buffer>,
    embed_proj: UzuLinear,
    hidden_state_norm_s: Buffer,
    hidden_state_norm_b: Option<Buffer>,
    hidden_state_proj: UzuLinear,
    blocks: Vec<UzuWeaverBlock>,
    output_norm_s: Buffer,
    output_norm_b: Option<Buffer>,
    query_proj: UzuLinear,
    inv_freq: Buffer,
    norm_eps: f32,
    model_dim: usize,
    num_heads: usize,
    head_dim: usize,
    hidden_dim: usize,
    max_depth: usize,
    candidate_pool_size: usize,
}

struct UzuUploadedWeights {
    context_proj: UzuLinear,
    context_norm: Buffer,
    context_norm_eps: f32,
    state_kv_proj: UzuLinear,
    layers: Vec<UzuDraftLayer>,
    output_norm: Buffer,
    output_norm_eps: f32,
    weaver: Option<UzuWeaverWeights>,
}

/// Additional scratch buffers owned by [`DrafterScratch`] when running [`UzuSpeculator`].
pub struct UzuScratch {
    pub state_kv: Buffer,
    pub gate_up_bf16: Buffer,
    pub w4a8_codes: Buffer,
    pub w4a8_scales: Buffer,
    pub head_workspace: Buffer,
    pub candidate_pool_ids: Buffer,
    pub candidate_pool_logits: Buffer,
    pub prefix_hidden: Buffer,
    pub weaver_tmp_5120: Buffer,
    pub weaver_tmp_5120_b: Buffer,
    pub weaver_residual: Buffer,
    pub weaver_state: Buffer,
    pub weaver_norm: Buffer,
    pub weaver_qkv: Buffer,
    pub weaver_attn_out: Buffer,
    pub weaver_proj_out: Buffer,
    pub weaver_mlp_gate_up: Buffer,
    pub weaver_mlp_act: Buffer,
    pub prefix_k: Vec<Buffer>,
    pub prefix_v: Vec<Buffer>,
    pub node_k: Vec<Buffer>,
    pub node_v: Vec<Buffer>,
    pub packed_tree: Buffer,
    pub frontier: Buffer,
    pub slot_ancestors: Buffer,
    pub node_token_ids: Buffer,
    pub node_metadata: Buffer,
    pub node_ancestor_indices: Buffer,
    pub node_valid: Buffer,
    pub node_candidate_ids: Buffer,
    pub node_candidate_logits: Buffer,
    pub residual_logits: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct UzuScratchLayout {
    state_kv: usize,
    gate_up_bf16: usize,
    w4a8_codes: usize,
    w4a8_scales: usize,
    head_workspace: usize,
    candidate_pool_ids: usize,
    candidate_pool_logits: usize,
    prefix_hidden: usize,
    weaver_tmp_5120: usize,
    weaver_tmp_5120_b: usize,
    weaver_residual: usize,
    weaver_state: usize,
    weaver_norm: usize,
    weaver_qkv: usize,
    weaver_attn_out: usize,
    weaver_proj_out: usize,
    weaver_mlp_gate_up: usize,
    weaver_mlp_act: usize,
    weaver_layers: usize,
    prefix_kv_each: usize,
    node_kv_each: usize,
    packed_tree: usize,
    frontier: usize,
    slot_ancestors: usize,
    node_token_ids: usize,
    node_metadata: usize,
    node_ancestor_indices: usize,
    node_valid: usize,
    node_candidate_ids: usize,
    node_candidate_logits: usize,
    residual_logits: usize,
}

fn alloc_floor(bytes: usize) -> usize {
    bytes.max(16)
}

impl UzuScratchLayout {
    fn from_configs(
        draft: &RawUzuDraftConfig,
        weaver: Option<&RawUzuWeaverConfig>,
        draft_capture_layers: usize,
    ) -> Self {
        let rows = draft.block_size.max(16);
        let model_dim = draft.model_dim;
        let inter = draft.intermediate_dim();
        let kv_heads = draft.layer_configs[0].mixer.body_config.num_groups;
        let head_dim = draft.layer_configs[0].mixer.body_config.head_dim;
        let kv_dim = kv_heads * head_dim;
        let num_layers = draft.layer_configs.len();
        let max_in = (draft_capture_layers * model_dim).max(inter).max(model_dim);
        let storage_rows = w4a8_storage_rows(rows);

        let (weaver_layers, w_dim, w_hidden, pool_size, anc_stride) = match weaver {
            Some(w) => (
                w.num_layers,
                w.model_dim,
                w.hidden_dim,
                w.candidate_pool_size.max(WEAVER_MAX_CANDIDATES),
                w.max_depth.max(15),
            ),
            None => (0, 2048, 2048, WEAVER_MAX_CANDIDATES, 15),
        };
        let w_rows = rows.max(WEAVER_MAX_EXPAND_PER_ROUND);
        let head_mxu_bytes = (storage_rows * model_dim).div_ceil(16) * 16
            + (model_dim / 64).max(1) * storage_rows * 8;

        Self {
            state_kv: alloc_floor(rows * num_layers * 2 * kv_dim * 4),
            gate_up_bf16: alloc_floor(rows * 2 * inter * 2),
            w4a8_codes: alloc_floor(metal::nn::w4a8_codes_bytes(rows, max_in)),
            w4a8_scales: alloc_floor((max_in / 32) * storage_rows * 8),
            head_workspace: alloc_floor(
                (rows * model_dim * 4)
                    .max(head_mxu_bytes)
                    .max(rows * 4 * pool_size * 8),
            ),
            candidate_pool_ids: alloc_floor(rows * pool_size * 4),
            candidate_pool_logits: alloc_floor(rows * pool_size * 4),
            prefix_hidden: alloc_floor(rows * model_dim * 4),
            weaver_tmp_5120: alloc_floor(w_rows * model_dim * 4),
            weaver_tmp_5120_b: alloc_floor(w_rows * model_dim * 4),
            weaver_residual: alloc_floor(w_rows * w_dim * 4),
            weaver_state: alloc_floor(w_rows * w_dim * 4),
            weaver_norm: alloc_floor(w_rows * w_dim * 4),
            weaver_qkv: alloc_floor(w_rows * 3 * w_dim * 4),
            weaver_attn_out: alloc_floor(w_rows * w_dim * 4),
            weaver_proj_out: alloc_floor(w_rows * w_dim * 4),
            weaver_mlp_gate_up: alloc_floor(w_rows * 2 * w_hidden * 4),
            weaver_mlp_act: alloc_floor(w_rows * w_hidden * 4),
            weaver_layers,
            prefix_kv_each: alloc_floor(rows * w_dim * 2),
            node_kv_each: alloc_floor(WEAVER_MAX_TREE_SLOTS * w_dim * 2),
            packed_tree: alloc_floor(6 * WEAVER_MAX_TREE_SLOTS * 4),
            frontier: alloc_floor(7 * WEAVER_MAX_FRONTIER_SLOTS * 4),
            slot_ancestors: alloc_floor(WEAVER_MAX_TREE_SLOTS * anc_stride * 4),
            node_token_ids: alloc_floor(WEAVER_MAX_EXPAND_PER_ROUND * 4),
            node_metadata: alloc_floor(3 * WEAVER_MAX_EXPAND_PER_ROUND * 4),
            node_ancestor_indices: alloc_floor(WEAVER_MAX_EXPAND_PER_ROUND * anc_stride * 4),
            node_valid: alloc_floor(WEAVER_MAX_EXPAND_PER_ROUND * 4),
            node_candidate_ids: alloc_floor(WEAVER_MAX_EXPAND_PER_ROUND * pool_size * 4),
            node_candidate_logits: alloc_floor(WEAVER_MAX_EXPAND_PER_ROUND * pool_size * 4),
            residual_logits: alloc_floor(WEAVER_MAX_EXPAND_PER_ROUND * pool_size * 4),
        }
    }

    pub fn total(&self) -> usize {
        self.state_kv
            + self.gate_up_bf16
            + self.w4a8_codes
            + self.w4a8_scales
            + self.head_workspace
            + self.candidate_pool_ids
            + self.candidate_pool_logits
            + self.prefix_hidden
            + self.weaver_tmp_5120
            + self.weaver_tmp_5120_b
            + self.weaver_residual
            + self.weaver_state
            + self.weaver_norm
            + self.weaver_qkv
            + self.weaver_attn_out
            + self.weaver_proj_out
            + self.weaver_mlp_gate_up
            + self.weaver_mlp_act
            + self.weaver_layers * 2 * (self.prefix_kv_each + self.node_kv_each)
            + self.packed_tree
            + self.frontier
            + self.slot_ancestors
            + self.node_token_ids
            + self.node_metadata
            + self.node_ancestor_indices
            + self.node_valid
            + self.node_candidate_ids
            + self.node_candidate_logits
            + self.residual_logits
    }
}

impl UzuScratch {
    pub fn allocate(device: &Device, layout: UzuScratchLayout) -> Result<Self, DrafterError> {
        let mut prefix_k = Vec::with_capacity(layout.weaver_layers);
        let mut prefix_v = Vec::with_capacity(layout.weaver_layers);
        let mut node_k = Vec::with_capacity(layout.weaver_layers);
        let mut node_v = Vec::with_capacity(layout.weaver_layers);
        for _ in 0..layout.weaver_layers {
            prefix_k.push(device.buffer(layout.prefix_kv_each)?);
            prefix_v.push(device.buffer(layout.prefix_kv_each)?);
            node_k.push(device.buffer(layout.node_kv_each)?);
            node_v.push(device.buffer(layout.node_kv_each)?);
        }
        Ok(Self {
            state_kv: device.buffer(layout.state_kv)?,
            gate_up_bf16: device.buffer(layout.gate_up_bf16)?,
            w4a8_codes: device.buffer(layout.w4a8_codes)?,
            w4a8_scales: device.buffer(layout.w4a8_scales)?,
            head_workspace: device.buffer(layout.head_workspace)?,
            candidate_pool_ids: device.buffer(layout.candidate_pool_ids)?,
            candidate_pool_logits: device.buffer(layout.candidate_pool_logits)?,
            prefix_hidden: device.buffer(layout.prefix_hidden)?,
            weaver_tmp_5120: device.buffer(layout.weaver_tmp_5120)?,
            weaver_tmp_5120_b: device.buffer(layout.weaver_tmp_5120_b)?,
            weaver_residual: device.buffer(layout.weaver_residual)?,
            weaver_state: device.buffer(layout.weaver_state)?,
            weaver_norm: device.buffer(layout.weaver_norm)?,
            weaver_qkv: device.buffer(layout.weaver_qkv)?,
            weaver_attn_out: device.buffer(layout.weaver_attn_out)?,
            weaver_proj_out: device.buffer(layout.weaver_proj_out)?,
            weaver_mlp_gate_up: device.buffer(layout.weaver_mlp_gate_up)?,
            weaver_mlp_act: device.buffer(layout.weaver_mlp_act)?,
            prefix_k,
            prefix_v,
            node_k,
            node_v,
            packed_tree: device.buffer(layout.packed_tree)?,
            frontier: device.buffer(layout.frontier)?,
            slot_ancestors: device.buffer(layout.slot_ancestors)?,
            node_token_ids: device.buffer(layout.node_token_ids)?,
            node_metadata: device.buffer(layout.node_metadata)?,
            node_ancestor_indices: device.buffer(layout.node_ancestor_indices)?,
            node_valid: device.buffer(layout.node_valid)?,
            node_candidate_ids: device.buffer(layout.node_candidate_ids)?,
            node_candidate_logits: device.buffer(layout.node_candidate_logits)?,
            residual_logits: device.buffer(layout.residual_logits)?,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let kv_sum: usize = self
            .prefix_k
            .iter()
            .chain(self.prefix_v.iter())
            .chain(self.node_k.iter())
            .chain(self.node_v.iter())
            .map(Buffer::len)
            .sum();
        self.state_kv.len()
            + self.gate_up_bf16.len()
            + self.w4a8_codes.len()
            + self.w4a8_scales.len()
            + self.head_workspace.len()
            + self.candidate_pool_ids.len()
            + self.candidate_pool_logits.len()
            + self.prefix_hidden.len()
            + self.weaver_tmp_5120.len()
            + self.weaver_tmp_5120_b.len()
            + self.weaver_residual.len()
            + self.weaver_state.len()
            + self.weaver_norm.len()
            + self.weaver_qkv.len()
            + self.weaver_attn_out.len()
            + self.weaver_proj_out.len()
            + self.weaver_mlp_gate_up.len()
            + self.weaver_mlp_act.len()
            + kv_sum
            + self.packed_tree.len()
            + self.frontier.len()
            + self.slot_ancestors.len()
            + self.node_token_ids.len()
            + self.node_metadata.len()
            + self.node_ancestor_indices.len()
            + self.node_valid.len()
            + self.node_candidate_ids.len()
            + self.node_candidate_logits.len()
            + self.residual_logits.len()
    }
}

impl RawUzuDraftConfig {
    fn intermediate_dim(&self) -> usize {
        self.hidden_dim
    }
}

struct UzuBatchedCommitScratch {
    chunk_cap: usize,
    capture_buf: Buffer,
    committed_buf: Buffer,
    hidden_buf: Buffer,
    state_kv_buf: Buffer,
    codes_buf: Buffer,
    scales_buf: Buffer,
}

pub struct UzuSpeculator {
    directory: PathBuf,
    raw_draft: RawUzuDraftConfig,
    raw_weaver: Option<RawUzuWeaverConfig>,
    shapes: HashMap<String, UzuTreeShape>,
    header: UzuHeader,
    draft_capture_layers: usize,
    extra_final_layer_slot: Option<usize>,
    planned_weight_bytes: usize,
    scratch_layout: UzuScratchLayout,
    weights: Option<UzuUploadedWeights>,
    batched_commit_scratch: std::sync::Mutex<Option<UzuBatchedCommitScratch>>,
}

impl std::fmt::Debug for UzuSpeculator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "UzuSpeculator {{ layers: {}, block_size: {}, has_weaver: {}, loaded: {} }}",
            self.raw_draft.layer_configs.len(),
            self.raw_draft.block_size,
            self.raw_weaver.is_some(),
            self.weights.is_some()
        )
    }
}

#[inline]
pub(crate) fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        return ((bits >> 16) as u16) | if (bits & 0x007f_ffff) != 0 { 0x0040 } else { 0 };
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(crate) fn pack_fwht32_signs_i32(
    raw: &[u8],
    expected_len: usize,
    name: &str,
) -> Result<Vec<u32>, DrafterError> {
    if !expected_len.is_multiple_of(32) || raw.len() != expected_len * 4 {
        return Err(DrafterError::UnexpectedShape {
            name: name.to_string(),
            found: vec![raw.len() / 4],
            wanted: vec![expected_len],
        });
    }
    let blocks = expected_len / 32;
    let mut packed = vec![0u32; blocks];
    for (b, slot) in packed.iter_mut().enumerate().take(blocks) {
        let mut mask = 0u32;
        for lane in 0..32 {
            let off = (b * 32 + lane) * 4;
            let s = i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if s < 0 {
                mask |= 1u32 << lane;
            }
        }
        *slot = mask;
    }
    Ok(packed)
}

pub(crate) fn pack_conv_base_from_uzu(
    pre_bytes: &[u8],
    post_bytes: &[u8],
    hidden: usize,
    taps: usize,
    name: &str,
) -> Result<Vec<u8>, DrafterError> {
    let want_bytes = hidden * taps * 2;
    if pre_bytes.len() != want_bytes || post_bytes.len() != want_bytes || taps != 2 {
        return Err(DrafterError::UnexpectedShape {
            name: name.to_string(),
            found: vec![pre_bytes.len() / 2, post_bytes.len() / 2],
            wanted: vec![hidden * taps, hidden * taps],
        });
    }
    // `uzu` stores `[channel, tap_oldest_to_newest]` (`index 1` = `t`, `index 0` = `t - 1`),
    // while Genie's `dflash_conv_stage` reads `[stage, tap_newest_to_oldest, channel]`.
    let mut out = vec![0u8; 2 * taps * hidden * 2];
    for (stage_idx, src) in [pre_bytes, post_bytes].into_iter().enumerate() {
        for c in 0..hidden {
            for tap_genie in 0..taps {
                let tap_uzu = (taps - 1) - tap_genie;
                let src_off = (c * taps + tap_uzu) * 2;
                let dst_off = ((stage_idx * taps + tap_genie) * hidden + c) * 2;
                out[dst_off] = src[src_off];
                out[dst_off + 1] = src[src_off + 1];
            }
        }
    }
    Ok(out)
}

impl UzuSpeculator {
    pub fn open(
        directory: &Path,
    ) -> Result<(Self, DflashConfig, DrafterGeometry, SelectorGeometry), DrafterError> {
        let config_path = directory.join(CONFIG_FILE);
        let config_text = std::fs::read_to_string(&config_path).map_err(|source| {
            DrafterError::Config(ConfigError::Io {
                path: config_path.clone(),
                source,
            })
        })?;
        let parsed: RawSpeculatorProbe = serde_json::from_str(&config_text).map_err(|error| {
            DrafterError::Config(ConfigError::Parse {
                path: config_path.clone(),
                message: error.to_string(),
            })
        })?;
        if parsed.kind != "DFlashSpeculatorConfig" {
            return Err(DrafterError::Config(ConfigError::Unsupported {
                field: "type",
                found: parsed.kind,
            }));
        }

        let shapes_path = directory.join(SHAPES_FILE);
        let shapes: HashMap<String, UzuTreeShape> = if shapes_path.is_file() {
            let shapes_text = std::fs::read_to_string(&shapes_path).map_err(|source| {
                DrafterError::Config(ConfigError::Io {
                    path: shapes_path.clone(),
                    source,
                })
            })?;
            serde_json::from_str(&shapes_text).map_err(|error| {
                DrafterError::Config(ConfigError::Parse {
                    path: shapes_path,
                    message: error.to_string(),
                })
            })?
        } else {
            let mut m = HashMap::new();
            m.insert(
                "default".to_string(),
                UzuTreeShape {
                    tree_budget: 8,
                    max_tree_depth: 8,
                    dflash_depth_override: Some(8),
                    construction_method: UzuTreeConstructionMethod::Argmax,
                },
            );
            m
        };

        let draft = parsed.draft_config;
        let weaver = parsed.weaver_config;
        if draft.layer_configs.is_empty() || draft.block_size < 2 {
            return Err(DrafterError::Config(ConfigError::Invalid {
                field: "draft_config.block_size",
                value: draft.block_size.to_string(),
                reason: "must have >= 1 layer and block_size >= 2",
            }));
        }
        let first_attn = &draft.layer_configs[0].mixer.body_config;
        let first_conv = &draft.layer_configs[0].mixer.conv_config;
        if first_attn.has_gate || first_attn.has_qkvg_biases || first_attn.has_out_biases {
            return Err(DrafterError::Config(ConfigError::Unsupported {
                field: "draft_config.mixer.body_config",
                found: "gated or biased draft attention".to_string(),
            }));
        }

        let attention = AttentionSplit {
            query_dim: first_attn.num_heads * first_attn.head_dim,
            kv_dim: first_attn.num_groups * first_attn.head_dim,
            query_heads: first_attn.num_heads,
            kv_heads: first_attn.num_groups,
            head_dim: first_attn.head_dim,
        };
        attention.check()?;

        let checkpoint = directory.join(CHECKPOINT_FILE);
        let header = UzuHeader::read(&checkpoint)?;
        verify_safetensors_file_size(&checkpoint, &header)?;

        let draft_capture_layers = draft.target_layer_ids.len();
        if draft_capture_layers == 0 {
            return Err(DrafterError::Config(ConfigError::Invalid {
                field: "draft_config.target_layer_ids",
                value: "[]".to_string(),
                reason: "empty target_layer_ids",
            }));
        }
        let mut target_layer_ids = draft.target_layer_ids.clone();
        let final_target_layer = draft.num_target_layers.saturating_sub(1);
        let extra_final_layer_slot = if weaver.is_some() {
            if let Some(pos) = target_layer_ids
                .iter()
                .position(|&id| id == final_target_layer)
            {
                Some(pos)
            } else {
                let slot = target_layer_ids.len();
                target_layer_ids.push(final_target_layer);
                Some(slot)
            }
        } else {
            None
        };

        let planned_weight_bytes = validate_and_sum_uzu_weights(&header, &draft, weaver.as_ref())?;
        let scratch_layout =
            UzuScratchLayout::from_configs(&draft, weaver.as_ref(), draft_capture_layers);

        let dflash_cfg = DflashConfig {
            block_size: draft.block_size,
            selector_rank: 32,
            selector_top_k: 16,
            target_layer_ids: target_layer_ids.clone(),
            conv_group_size: first_conv.conv_group_size,
            conv_kernel_size: first_conv.conv_kernel_size,
            hidden_size: draft.model_dim,
            intermediate_size: draft.hidden_dim,
            num_hidden_layers: draft.layer_configs.len(),
            num_target_layers: draft.num_target_layers,
            vocab_size: draft.vocab_size,
            is_causal: first_attn.is_causal,
            rope_theta: draft.rope_config.base,
            sliding_window: first_attn.sliding_window_size,
            mask_token_id: draft.mask_token_id,
            attention_heads: AttentionHeads {
                query: first_attn.num_heads,
                kv: first_attn.num_groups,
            },
            quant: Quantization {
                weight_block_size: [1, 32],
                retained_modules: Vec::new(),
            },
            final_logit_softcapping: None,
            selector_softcap_mode: SelectorSoftcapMode::BeforeCorrection,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        };

        let geometry = DrafterGeometry {
            block_size: draft.block_size,
            layers: draft.layer_configs.len(),
            hidden: draft.model_dim,
            intermediate: draft.hidden_dim,
            attention,
            conv_group_size: first_conv.conv_group_size,
            conv_kernel_size: first_conv.conv_kernel_size,
            capture_layers: target_layer_ids.len(),
            target_layer_ids,
            vocab_size: draft.vocab_size,
            rope_theta: draft.rope_config.base,
            sliding_window: first_attn.sliding_window_size,
            mask_token_id: draft.mask_token_id,
            is_causal: first_attn.is_causal,
            has_weaver_anchor: weaver.is_some(),
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        };
        geometry.check()?;
        let selector = SelectorGeometry::from_config(&dflash_cfg)?;

        Ok((
            Self {
                directory: directory.to_path_buf(),
                raw_draft: draft,
                raw_weaver: weaver,
                shapes,
                header,
                draft_capture_layers,
                extra_final_layer_slot,
                planned_weight_bytes,
                scratch_layout,
                weights: None,
                batched_commit_scratch: std::sync::Mutex::new(None),
            },
            dflash_cfg,
            geometry,
            selector,
        ))
    }

    pub fn scratch_layout(&self) -> UzuScratchLayout {
        self.scratch_layout
    }

    pub fn planned_weight_bytes(&self) -> usize {
        self.planned_weight_bytes
    }

    pub fn is_loaded(&self) -> bool {
        self.weights.is_some()
    }

    pub fn has_weaver(&self) -> bool {
        self.raw_weaver.is_some()
    }

    pub fn draft_capture_layers(&self) -> usize {
        self.draft_capture_layers
    }

    pub fn anchor_layer_slot(&self) -> Option<usize> {
        self.extra_final_layer_slot
    }

    pub fn select_shape(&self, device: &Device, max_nodes: usize) -> UzuTreeShape {
        self.select_shape_with_budget_cap(device, max_nodes, usize::MAX)
    }

    pub fn select_shape_with_budget_cap(
        &self,
        device: &Device,
        max_nodes: usize,
        max_budget_cap: usize,
    ) -> UzuTreeShape {
        let dev_name = device.name();
        let base = self
            .shapes
            .get(&dev_name)
            .or_else(|| {
                if device.supports_w4a8_mxu() {
                    self.shapes
                        .get("Apple M5 Max")
                        .or_else(|| self.shapes.get("Apple M5"))
                } else {
                    None
                }
            })
            .or_else(|| self.shapes.get("default"))
            .cloned()
            .unwrap_or(UzuTreeShape {
                tree_budget: if device.supports_w4a8_mxu() { 16 } else { 8 },
                max_tree_depth: if device.supports_w4a8_mxu() { 16 } else { 8 },
                dflash_depth_override: if device.supports_w4a8_mxu() {
                    None
                } else {
                    Some(8)
                },
                construction_method: UzuTreeConstructionMethod::Argmax,
            });

        let mut shape = base;
        let max_depth = (max_nodes + 1).max(2);
        let budget_cap = max_budget_cap.max(2);
        if self.raw_weaver.is_none() {
            shape.construction_method = UzuTreeConstructionMethod::Argmax;
        }
        shape.max_tree_depth = shape.max_tree_depth.min(max_depth);
        match &mut shape.construction_method {
            UzuTreeConstructionMethod::Argmax => {
                shape.tree_budget = shape.tree_budget.min(max_depth).min(budget_cap);
                let base_depth = shape
                    .dflash_depth_override
                    .unwrap_or(self.raw_draft.block_size);
                shape.dflash_depth_override = Some(
                    base_depth
                        .min(shape.tree_budget)
                        .clamp(2, self.raw_draft.block_size),
                );
            }
            UzuTreeConstructionMethod::Weaver { rounds, .. } => {
                shape.tree_budget = shape.tree_budget.min(budget_cap);
                let round_cap = if shape.max_tree_depth <= 2 {
                    1
                } else {
                    shape.max_tree_depth
                };
                *rounds = (*rounds).min(round_cap).max(1);
                let base_depth = shape
                    .dflash_depth_override
                    .unwrap_or(self.raw_draft.block_size);
                shape.dflash_depth_override = Some(
                    base_depth
                        .min(shape.max_tree_depth)
                        .clamp(2, self.raw_draft.block_size),
                );
            }
        }
        shape
    }

    pub fn upload(&mut self, device: &Device) -> Result<(), DrafterError> {
        if self.weights.is_some() {
            return Ok(());
        }
        let checkpoint = self.directory.join(CHECKPOINT_FILE);
        let mut file = File::open(&checkpoint).map_err(|source| {
            DrafterError::Ledger(LedgerError::Io {
                path: checkpoint.clone(),
                source,
            })
        })?;
        let payload_offset = 8 + self.header.header_bytes;
        let use_mxu_draft = device.supports_w4a8_mxu();

        let model_dim = self.raw_draft.model_dim;
        let inter = self.raw_draft.hidden_dim;
        let cap_in = self.draft_capture_layers * model_dim;
        let first_attn = &self.raw_draft.layer_configs[0].mixer.body_config;
        let first_conv = &self.raw_draft.layer_configs[0].mixer.conv_config;
        let q_dim = first_attn.num_heads * first_attn.head_dim;
        let kv_dim = first_attn.num_groups * first_attn.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let num_layers = self.raw_draft.layer_configs.len();
        let dyn_conv_dim =
            2 * first_conv.conv_kernel_size * (model_dim / first_conv.conv_group_size);

        let context_proj = load_q4g32_linear(
            device,
            &mut file,
            payload_offset,
            &self.header,
            "draft_model.context_projection",
            model_dim,
            cap_in,
            false,
            false,
            use_mxu_draft,
        )?;
        let context_norm = load_f32_vec_buffer(
            device,
            &mut file,
            payload_offset,
            &self.header,
            "draft_model.context_norm.scales",
            model_dim,
        )?;
        let state_kv_proj = load_q4g32_linear(
            device,
            &mut file,
            payload_offset,
            &self.header,
            "draft_model.state_kv_projection",
            num_layers * 2 * kv_dim,
            model_dim,
            false,
            false,
            use_mxu_draft,
        )?;

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let pfx = format!("draft_model.layers.{l}");
            let lcfg = &self.raw_draft.layer_configs[l];
            let attn_norm = load_f32_vec_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.pre_norm.scales"),
                model_dim,
            )?;
            let attn_kernel_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.conv.kernel_projection"),
                dyn_conv_dim,
                model_dim,
                false,
                false,
                use_mxu_draft,
            )?;
            let attn_conv_base = load_conv_base_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.conv"),
                model_dim,
                first_conv.conv_kernel_size,
            )?;
            let qkv_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.body.qkvg_projection"),
                qkv_dim,
                model_dim,
                false,
                false,
                use_mxu_draft,
            )?;
            let q_norm_bf16 = load_f32_as_bf16_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.body.query_norm.scales"),
                first_attn.head_dim,
            )?;
            let k_norm_bf16 = load_f32_as_bf16_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.body.key_norm.scales"),
                first_attn.head_dim,
            )?;
            let o_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mixer.body.out_projection"),
                model_dim,
                q_dim,
                false,
                false,
                use_mxu_draft,
            )?;
            let mlp_norm = load_f32_vec_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mlp.pre_norm.scales"),
                model_dim,
            )?;
            let mlp_kernel_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mlp.conv.kernel_projection"),
                dyn_conv_dim,
                model_dim,
                false,
                false,
                use_mxu_draft,
            )?;
            let mlp_conv_base = load_conv_base_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mlp.conv"),
                model_dim,
                first_conv.conv_kernel_size,
            )?;
            let up_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mlp.body.up_projection"),
                2 * inter,
                model_dim,
                false,
                true,
                use_mxu_draft,
            )?;
            let down_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                &format!("{pfx}.mlp.body.down_projection"),
                model_dim,
                inter,
                false,
                false,
                use_mxu_draft,
            )?;

            layers.push(UzuDraftLayer {
                attn_norm,
                attn_norm_eps: lcfg.mixer.pre_norm_config.epsilon,
                attn_kernel_proj,
                attn_conv_base,
                qkv_proj,
                q_norm_bf16,
                k_norm_bf16,
                o_proj,
                mlp_norm,
                mlp_norm_eps: lcfg.mlp.pre_norm_config.epsilon,
                mlp_kernel_proj,
                mlp_conv_base,
                up_proj,
                down_proj,
            });
        }

        let output_norm = load_f32_vec_buffer(
            device,
            &mut file,
            payload_offset,
            &self.header,
            "draft_model.output_norm.scales",
            model_dim,
        )?;

        let weaver = if let Some(wcfg) = &self.raw_weaver {
            let w_dim = wcfg.model_dim;
            let w_head_dim = w_dim / wcfg.num_heads;
            if w_head_dim != wcfg.rope_config.head_dim {
                return Err(DrafterError::Config(ConfigError::Invalid {
                    field: "weaver_config.rope_config.head_dim",
                    value: wcfg.rope_config.head_dim.to_string(),
                    reason: "disagrees with weaver model_dim / num_heads",
                }));
            }
            let has_b = wcfg.norm_config.has_biases;
            let embed_norm_s = load_f32_vec_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                "weaver.embedding_norm.scales",
                wcfg.target_embedding_dim,
            )?;
            let embed_norm_b = if has_b {
                Some(load_f32_vec_buffer(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    "weaver.embedding_norm.biases",
                    wcfg.target_embedding_dim,
                )?)
            } else {
                None
            };
            // On Apple10 (`use_mxu_draft`), Weaver's `25 MB` weights repack to MXU `Q4G32`
            // with native BF16 `linear_bias` (`m16` for B=4/16, `gemv` for B=1); non-MXU
            // devices fall back to fused `dflash_q4g32_fwht_matmul`.
            let embed_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                "weaver.embedding_projection",
                w_dim,
                wcfg.target_embedding_dim,
                true,
                false,
                use_mxu_draft,
            )?;
            let hidden_state_norm_s = load_f32_vec_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                "weaver.hidden_state_norm.scales",
                wcfg.target_model_dim,
            )?;
            let hidden_state_norm_b = if has_b {
                Some(load_f32_vec_buffer(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    "weaver.hidden_state_norm.biases",
                    wcfg.target_model_dim,
                )?)
            } else {
                None
            };
            let hidden_state_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                "weaver.hidden_state_projection",
                w_dim,
                wcfg.target_model_dim,
                true,
                false,
                use_mxu_draft,
            )?;

            let mut blocks = Vec::with_capacity(wcfg.num_layers);
            for b in 0..wcfg.num_layers {
                let bp = format!("weaver.blocks.{b}");
                let pre_attn_norm_s = load_f32_vec_buffer(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    &format!("{bp}.pre_attention_norm.scales"),
                    w_dim,
                )?;
                let pre_attn_norm_b = if has_b {
                    Some(load_f32_vec_buffer(
                        device,
                        &mut file,
                        payload_offset,
                        &self.header,
                        &format!("{bp}.pre_attention_norm.biases"),
                        w_dim,
                    )?)
                } else {
                    None
                };
                let qkv_proj = load_q4g32_linear(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    &format!("{bp}.qkv_projection"),
                    3 * w_dim,
                    w_dim,
                    false,
                    false,
                    use_mxu_draft,
                )?;
                let out_proj = load_q4g32_linear(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    &format!("{bp}.out_projection"),
                    w_dim,
                    w_dim,
                    false,
                    false,
                    use_mxu_draft,
                )?;
                let pre_mlp_norm_s = load_f32_vec_buffer(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    &format!("{bp}.pre_mlp_norm.scales"),
                    w_dim,
                )?;
                let pre_mlp_norm_b = if has_b {
                    Some(load_f32_vec_buffer(
                        device,
                        &mut file,
                        payload_offset,
                        &self.header,
                        &format!("{bp}.pre_mlp_norm.biases"),
                        w_dim,
                    )?)
                } else {
                    None
                };
                let mlp_up_proj = load_q4g32_linear(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    &format!("{bp}.mlp.up_projection"),
                    2 * wcfg.hidden_dim,
                    w_dim,
                    true,
                    true,
                    use_mxu_draft,
                )?;
                let mlp_down_proj = load_q4g32_linear(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    &format!("{bp}.mlp.down_projection"),
                    w_dim,
                    wcfg.hidden_dim,
                    true,
                    false,
                    use_mxu_draft,
                )?;
                blocks.push(UzuWeaverBlock {
                    pre_attn_norm_s,
                    pre_attn_norm_b,
                    qkv_proj,
                    out_proj,
                    pre_mlp_norm_s,
                    pre_mlp_norm_b,
                    mlp_up_proj,
                    mlp_down_proj,
                });
            }

            let output_norm_s = load_f32_vec_buffer(
                device,
                &mut file,
                payload_offset,
                &self.header,
                "weaver.output_norm.scales",
                w_dim,
            )?;
            let output_norm_b = if has_b {
                Some(load_f32_vec_buffer(
                    device,
                    &mut file,
                    payload_offset,
                    &self.header,
                    "weaver.output_norm.biases",
                    w_dim,
                )?)
            } else {
                None
            };
            let query_proj = load_q4g32_linear(
                device,
                &mut file,
                payload_offset,
                &self.header,
                "weaver.query_projection",
                wcfg.target_model_dim,
                w_dim,
                false,
                false,
                use_mxu_draft,
            )?;

            let pairs = w_head_dim / 2;
            let inv_f: Vec<u8> = (0..pairs)
                .map(|p| {
                    wcfg.rope_config
                        .base
                        .powf(-(2.0 * p as f32) / (w_head_dim as f32))
                })
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let inv_freq = device.buffer_from_bytes(&inv_f)?;

            Some(UzuWeaverWeights {
                embed_norm_s,
                embed_norm_b,
                embed_proj,
                hidden_state_norm_s,
                hidden_state_norm_b,
                hidden_state_proj,
                blocks,
                output_norm_s,
                output_norm_b,
                query_proj,
                inv_freq,
                norm_eps: wcfg.norm_config.epsilon,
                model_dim: w_dim,
                num_heads: wcfg.num_heads,
                head_dim: w_head_dim,
                hidden_dim: wcfg.hidden_dim,
                max_depth: wcfg.max_depth,
                candidate_pool_size: wcfg.candidate_pool_size,
            })
        } else {
            None
        };

        self.weights = Some(UzuUploadedWeights {
            context_proj,
            context_norm,
            context_norm_eps: self.raw_draft.context_norm_config.epsilon,
            state_kv_proj,
            layers,
            output_norm,
            output_norm_eps: self.raw_draft.output_norm_config.epsilon,
            weaver,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_capture_slots_at(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        context_anchor: Option<&Buffer>,
        geometry: &DrafterGeometry,
        layer_ids: &[usize],
        width: usize,
        slot_rows: usize,
        slots: &[Buffer],
        slot_row_offset: usize,
        rows: usize,
    ) -> Result<bool, DrafterError> {
        if rows == 0 {
            return Ok(false);
        }
        if layer_ids != geometry.target_layer_ids.as_slice() || slots.len() != layer_ids.len() {
            return Err(DrafterError::CaptureShape(format!(
                "target captured {:?} ({} slots) vs drafter {:?}",
                layer_ids,
                slots.len(),
                geometry.target_layer_ids
            )));
        }
        if width != geometry.hidden {
            return Err(DrafterError::CaptureShape(format!(
                "target capture width {width} != drafter hidden {}",
                geometry.hidden
            )));
        }
        let needed_rows = slot_row_offset.saturating_add(rows);
        if slot_rows < needed_rows {
            return Err(DrafterError::CaptureShape(format!(
                "target captured {slot_rows} rows, gather needs {needed_rows}"
            )));
        }
        for (idx, slot) in slots.iter().enumerate().take(self.draft_capture_layers) {
            encode_capture_gather_at(
                encoder,
                slot_row_offset,
                rows,
                geometry.hidden,
                idx * geometry.hidden,
                self.draft_capture_layers,
                slot,
                &scratch.capture,
            )?;
        }
        let mut wrote_anchor = false;
        if let (Some(anchor_slot), Some(anchor_dst)) = (self.extra_final_layer_slot, context_anchor)
        {
            encode_capture_gather_at(
                encoder,
                slot_row_offset + rows - 1,
                1,
                geometry.hidden,
                0,
                1,
                &slots[anchor_slot],
                anchor_dst,
            )?;
            wrote_anchor = true;
        }
        Ok(wrote_anchor)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_with_rope(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        context: &mut DrafterContext,
        geometry: &DrafterGeometry,
        shape: DraftAttentionShape,
        rope_cosine: &Buffer,
        rope_sine: &Buffer,
        ring_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        if rows == 0 {
            return Ok(());
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let uzu_s = scratch.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;

        encode_uzu_linear(
            encoder,
            &weights.context_proj,
            rows,
            &scratch.capture,
            &scratch.committed,
            &uzu_s.w4a8_codes,
            &uzu_s.w4a8_scales,
        )?;
        encode_uzu_norm_and_linear(
            encoder,
            rows,
            geometry.hidden,
            weights.context_norm_eps,
            NormShortcut::None,
            &scratch.committed,
            None,
            &weights.context_norm,
            None,
            &scratch.hidden[0],
            false,
            &weights.state_kv_proj,
            &uzu_s.state_kv,
            &uzu_s.w4a8_codes,
            &uzu_s.w4a8_scales,
        )?;

        let kv_dim = geometry.attention.kv_dim;
        let layer_kv_stride = 2 * kv_dim;
        let total_stride = geometry.layers * layer_kv_stride;
        for (l_idx, layer) in weights.layers.iter().enumerate() {
            let k_off = l_idx * layer_kv_stride;
            let v_off = k_off + kv_dim;
            encode_draft_context_kv_ring_bf16(
                encoder,
                shape,
                &layer.k_norm_bf16,
                rope_cosine,
                rope_sine,
                &uzu_s.state_kv,
                &context.keys[l_idx],
                &context.values[l_idx],
                k_off,
                v_off,
                total_stride,
                ring_position,
            )?;
        }
        context.committed = context.committed.saturating_add(rows as u64);
        Ok(())
    }

    /// Materialize any deferred BF16 prefill captures in `context.staged_uzu` into
    /// `context.keys` / `context.values` without changing `context.committed`.
    pub fn flush_staged(
        &self,
        device: &Device,
        context: &DrafterContext,
        geometry: &DrafterGeometry,
        rope_inv_freq: &[f32],
    ) -> Result<(), DrafterError> {
        let (ring_bf16, flush_rows, ring_start, rotary_start) = {
            let mut st_guard = context.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
            let Some(st) = st_guard.as_mut() else {
                return Ok(());
            };
            if st.rows == 0 {
                return Ok(());
            }
            let r = st.rows;
            let rs = st.ring_start;
            let rots = st.rotary_start;
            st.rows = 0;
            (st.ring_bf16.clone(), r, rs, rots)
        };

        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let window = geometry.sliding_window.max(1);
        let chunk_max = if device.supports_w4a8_mxu() { 1024 } else { 64 };
        let chunk_cap = chunk_max.min(flush_rows);
        let cap_width = self.draft_capture_layers * geometry.hidden;
        let kv_dim = geometry.attention.kv_dim;
        let layer_kv_stride = 2 * kv_dim;
        let total_kv_stride = geometry.layers * layer_kv_stride;

        let mut guard = self
            .batched_commit_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|s| s.chunk_cap < chunk_cap) {
            let alloc_cap = chunk_max;
            let storage_rows = w4a8_storage_rows(alloc_cap);
            *guard = Some(UzuBatchedCommitScratch {
                chunk_cap: alloc_cap,
                capture_buf: device.buffer(alloc_cap * cap_width * 4)?,
                committed_buf: device.buffer(alloc_cap * geometry.hidden * 4)?,
                hidden_buf: device.buffer(alloc_cap * geometry.hidden * 4)?,
                state_kv_buf: device.buffer(alloc_cap * total_kv_stride * 4)?,
                codes_buf: device.buffer(metal::nn::w4a8_codes_bytes(alloc_cap, cap_width))?,
                scales_buf: device.buffer((cap_width / 32) * storage_rows * 8)?,
            });
        }
        let s = guard.as_ref().expect("allocated above");
        let capture_buf = &s.capture_buf;
        let committed_buf = &s.committed_buf;
        let hidden_buf = &s.hidden_buf;
        let state_kv_buf = &s.state_kv_buf;
        let codes_buf = &s.codes_buf;
        let scales_buf = &s.scales_buf;

        let pairs = rope_inv_freq.len();
        let mut cos_all = Vec::with_capacity(flush_rows * pairs * 4);
        let mut sin_all = Vec::with_capacity(flush_rows * pairs * 4);
        for r in 0..flush_rows {
            let pos = rotary_start.saturating_add(r as u64) as f32;
            for &inv_f in rope_inv_freq {
                let (sn, cs) = (pos * inv_f).sin_cos();
                cos_all.extend_from_slice(&cs.to_le_bytes());
                sin_all.extend_from_slice(&sn.to_le_bytes());
            }
        }
        let cos_buf = device.buffer_from_bytes(&cos_all)?;
        let sin_buf = device.buffer_from_bytes(&sin_all)?;

        let encoder = device.encode()?;
        let res = (|| -> Result<(), DrafterError> {
            let mut done = 0usize;
            while done < flush_rows {
                let chunk = (flush_rows - done).min(chunk_cap);
                let cur_ring_pos = ring_start.saturating_add(done as u64);
                metal::dflash::encode_capture_unstage_bf16_ring(
                    &encoder,
                    chunk,
                    cap_width,
                    window,
                    cur_ring_pos,
                    &ring_bf16,
                    capture_buf,
                )?;
                encode_uzu_linear(
                    &encoder,
                    &weights.context_proj,
                    chunk,
                    capture_buf,
                    committed_buf,
                    codes_buf,
                    scales_buf,
                )?;
                encode_uzu_norm_and_linear(
                    &encoder,
                    chunk,
                    geometry.hidden,
                    weights.context_norm_eps,
                    NormShortcut::None,
                    committed_buf,
                    None,
                    &weights.context_norm,
                    None,
                    hidden_buf,
                    false,
                    &weights.state_kv_proj,
                    state_kv_buf,
                    codes_buf,
                    scales_buf,
                )?;
                let cos_view = cos_buf.f32_rows(done, chunk, pairs)?;
                let sin_view = sin_buf.f32_rows(done, chunk, pairs)?;
                let ctx_rows = (cur_ring_pos as usize).min(window);
                let shape = DraftAttentionShape::new(
                    chunk,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    ctx_rows,
                )?;
                for (l_idx, layer) in weights.layers.iter().enumerate() {
                    let k_off = l_idx * layer_kv_stride;
                    let v_off = k_off + kv_dim;
                    encode_draft_context_kv_ring_bf16(
                        &encoder,
                        shape,
                        &layer.k_norm_bf16,
                        &cos_view,
                        &sin_view,
                        state_kv_buf,
                        &context.keys[l_idx],
                        &context.values[l_idx],
                        k_off,
                        v_off,
                        total_kv_stride,
                        cur_ring_pos,
                    )?;
                }
                done += chunk;
            }
            Ok(())
        })();
        let closed = encoder.finish();
        res?;
        closed?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_captured_slots_batched(
        &self,
        device: &Device,
        context: &mut DrafterContext,
        geometry: &DrafterGeometry,
        rope_inv_freq: &[f32],
        layer_ids: &[usize],
        width: usize,
        slot_rows: usize,
        slots: &[Buffer],
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), DrafterError> {
        if rows == 0 {
            return Ok(());
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        if layer_ids != geometry.target_layer_ids.as_slice() || slots.len() != layer_ids.len() {
            return Err(DrafterError::CaptureShape(format!(
                "target captured {:?} vs drafter {:?}",
                layer_ids, geometry.target_layer_ids
            )));
        }
        if width != geometry.hidden || slot_rows < slot_row_offset.saturating_add(rows) {
            return Err(DrafterError::CaptureShape(format!(
                "invalid batched capture shape width={width}, slot_rows={slot_rows}"
            )));
        }

        // Fast lazy BF16 prefill capture staging for large multi-row prefill chunks (`rows > 128`):
        // stages `[keep_rows, draft_capture_layers * hidden]` into preallocated `context.staged_uzu`
        // via a lightweight `f32 -> bf16` copy (~0.15 ms GPU) so TTFT pays zero drafter GEMM/KV cost,
        // while short decode prompts (`rows <= 128`) commit synchronously in one pass.
        let has_staged = context
            .staged_uzu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.rows > 0);
        if rows > 128 || has_staged {
            let window = geometry.sliding_window.max(1);
            let cap_width = self.draft_capture_layers * geometry.hidden;
            let keep_rows = rows.min(window);
            let skip_rows = rows - keep_rows;
            let write_ring_base = context.committed.saturating_add(skip_rows as u64);
            let write_rotary_base = rotary_base.saturating_add(skip_rows as u64);

            let need_pre_flush = {
                let st_guard = context.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(st) = st_guard.as_ref().filter(|s| s.rows > 0) {
                    keep_rows < window
                        && (write_ring_base != st.ring_start.saturating_add(st.rows as u64)
                            || write_rotary_base != st.rotary_start.saturating_add(st.rows as u64))
                } else {
                    false
                }
            };
            if need_pre_flush {
                self.flush_staged(device, context, geometry, rope_inv_freq)?;
            }

            let ring_bf16 = {
                let mut st_guard = context.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
                let want_bytes = window * cap_width * 2;
                if st_guard
                    .as_ref()
                    .is_none_or(|s| s.ring_bf16.len() != want_bytes)
                {
                    *st_guard = Some(crate::model::StagedUzuCapture {
                        ring_bf16: device.buffer(want_bytes)?,
                        ring_start: write_ring_base,
                        rotary_start: write_rotary_base,
                        rows: 0,
                    });
                }
                let st = st_guard.as_mut().expect("allocated above");
                if keep_rows >= window || st.rows == 0 {
                    st.ring_start = write_ring_base;
                    st.rotary_start = write_rotary_base;
                    st.rows = keep_rows;
                } else {
                    let combined = st.rows + keep_rows;
                    if combined > window {
                        let overflow = combined - window;
                        st.ring_start = st.ring_start.saturating_add(overflow as u64);
                        st.rotary_start = st.rotary_start.saturating_add(overflow as u64);
                        st.rows = window;
                    } else {
                        st.rows = combined;
                    }
                }
                st.ring_bf16.clone()
            };

            let encoder = device.encode()?;
            let res = (|| -> Result<(), DrafterError> {
                for (idx, slot) in slots.iter().enumerate().take(self.draft_capture_layers) {
                    metal::dflash::encode_capture_stage_bf16_ring(
                        &encoder,
                        slot_row_offset + skip_rows,
                        keep_rows,
                        geometry.hidden,
                        idx * geometry.hidden,
                        self.draft_capture_layers,
                        window,
                        write_ring_base,
                        slot,
                        &ring_bf16,
                    )?;
                }
                if let (Some(anchor_slot), Some(anchor_dst)) = (
                    self.extra_final_layer_slot,
                    context.target_anchor_hidden.as_ref(),
                ) {
                    encode_capture_gather_at(
                        &encoder,
                        slot_row_offset + rows - 1,
                        1,
                        geometry.hidden,
                        0,
                        1,
                        &slots[anchor_slot],
                        anchor_dst,
                    )?;
                    context.has_target_anchor = true;
                }
                Ok(())
            })();
            let closed = encoder.finish();
            res?;
            closed?;
            context.committed = context.committed.saturating_add(rows as u64);
            return Ok(());
        }

        self.flush_staged(device, context, geometry, rope_inv_freq)?;

        let chunk_max = if device.supports_w4a8_mxu() { 1024 } else { 64 };
        let chunk_cap = chunk_max.min(rows);
        let cap_width = self.draft_capture_layers * geometry.hidden;
        let kv_dim = geometry.attention.kv_dim;
        let layer_kv_stride = 2 * kv_dim;
        let total_kv_stride = geometry.layers * layer_kv_stride;

        let mut guard = self
            .batched_commit_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|s| s.chunk_cap < chunk_cap) {
            let alloc_cap = chunk_max;
            let storage_rows = w4a8_storage_rows(alloc_cap);
            *guard = Some(UzuBatchedCommitScratch {
                chunk_cap: alloc_cap,
                capture_buf: device.buffer(alloc_cap * cap_width * 4)?,
                committed_buf: device.buffer(alloc_cap * geometry.hidden * 4)?,
                hidden_buf: device.buffer(alloc_cap * geometry.hidden * 4)?,
                state_kv_buf: device.buffer(alloc_cap * total_kv_stride * 4)?,
                codes_buf: device.buffer(metal::nn::w4a8_codes_bytes(alloc_cap, cap_width))?,
                scales_buf: device.buffer((cap_width / 32) * storage_rows * 8)?,
            });
        }
        let s = guard.as_ref().expect("allocated above");
        let capture_buf = &s.capture_buf;
        let committed_buf = &s.committed_buf;
        let hidden_buf = &s.hidden_buf;
        let state_kv_buf = &s.state_kv_buf;
        let codes_buf = &s.codes_buf;
        let scales_buf = &s.scales_buf;

        // If `rows > sliding_window`, only the trailing `sliding_window` rows survive in the
        // ring buffer; skip overwriting older positions that wrap around!
        let keep_rows = rows.min(geometry.sliding_window.max(1));
        let skip_rows = rows - keep_rows;
        if skip_rows > 0 {
            context.committed = context.committed.saturating_add(skip_rows as u64);
        }

        let pairs = rope_inv_freq.len();
        let mut cos_all = Vec::with_capacity(keep_rows * pairs * 4);
        let mut sin_all = Vec::with_capacity(keep_rows * pairs * 4);
        for r in 0..keep_rows {
            let pos = rotary_base.saturating_add((skip_rows + r) as u64) as f32;
            for &inv_f in rope_inv_freq {
                let (s, c) = (pos * inv_f).sin_cos();
                cos_all.extend_from_slice(&c.to_le_bytes());
                sin_all.extend_from_slice(&s.to_le_bytes());
            }
        }
        let cos_buf = device.buffer_from_bytes(&cos_all)?;
        let sin_buf = device.buffer_from_bytes(&sin_all)?;

        let encoder = device.encode()?;
        let res = (|| -> Result<(), DrafterError> {
            let mut done = 0usize;
            while done < keep_rows {
                let chunk = (keep_rows - done).min(chunk_cap);
                for (idx, slot) in slots.iter().enumerate().take(self.draft_capture_layers) {
                    encode_capture_gather_at(
                        &encoder,
                        slot_row_offset + skip_rows + done,
                        chunk,
                        geometry.hidden,
                        idx * geometry.hidden,
                        self.draft_capture_layers,
                        slot,
                        capture_buf,
                    )?;
                }
                encode_uzu_linear(
                    &encoder,
                    &weights.context_proj,
                    chunk,
                    capture_buf,
                    committed_buf,
                    codes_buf,
                    scales_buf,
                )?;
                encode_uzu_norm_and_linear(
                    &encoder,
                    chunk,
                    geometry.hidden,
                    weights.context_norm_eps,
                    NormShortcut::None,
                    committed_buf,
                    None,
                    &weights.context_norm,
                    None,
                    hidden_buf,
                    false,
                    &weights.state_kv_proj,
                    state_kv_buf,
                    codes_buf,
                    scales_buf,
                )?;

                let cos_view = cos_buf.f32_rows(done, chunk, pairs)?;
                let sin_view = sin_buf.f32_rows(done, chunk, pairs)?;
                let ctx_rows = context.context_rows(geometry);
                let shape = DraftAttentionShape::new(
                    chunk,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    ctx_rows,
                )?;
                let ring_pos = context.committed;
                for (l_idx, layer) in weights.layers.iter().enumerate() {
                    let k_off = l_idx * layer_kv_stride;
                    let v_off = k_off + kv_dim;
                    encode_draft_context_kv_ring_bf16(
                        &encoder,
                        shape,
                        &layer.k_norm_bf16,
                        &cos_view,
                        &sin_view,
                        state_kv_buf,
                        &context.keys[l_idx],
                        &context.values[l_idx],
                        k_off,
                        v_off,
                        total_kv_stride,
                        ring_pos,
                    )?;
                }
                context.committed = context.committed.saturating_add(chunk as u64);
                done += chunk;
            }
            if let (Some(anchor_slot), Some(anchor_dst)) = (
                self.extra_final_layer_slot,
                context.target_anchor_hidden.as_ref(),
            ) {
                encode_capture_gather_at(
                    &encoder,
                    slot_row_offset + rows - 1,
                    1,
                    geometry.hidden,
                    0,
                    1,
                    &slots[anchor_slot],
                    anchor_dst,
                )?;
                context.has_target_anchor = true;
            }
            Ok(())
        })();
        let closed = encoder.finish();
        res?;
        closed?;
        Ok(())
    }

    /// Encode `draft_model` forward (`dflash_depth` rows) and lookahead `lm_head` (`dflash_depth - 1` rows).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_forward(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        context: &DrafterContext,
        geometry: &DrafterGeometry,
        vocabulary: &TargetVocabulary<'_>,
        dflash_depth: usize,
    ) -> Result<(), DrafterError> {
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let uzu_s = scratch.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;
        if dflash_depth < 2 || dflash_depth > geometry.block_size {
            return Err(DrafterError::UnexpectedShape {
                name: "dflash_depth".to_string(),
                found: vec![dflash_depth],
                wanted: vec![geometry.block_size],
            });
        }

        if vocabulary.vocab_size() != geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary embed".to_string(),
                found: vec![vocabulary.vocab_size()],
                wanted: vec![geometry.vocab_size],
            });
        }
        vocabulary.encode_embed_device(
            encoder,
            &scratch.tokens,
            &scratch.hidden[0],
            dflash_depth,
        )?;

        let shape = DraftAttentionShape::new(
            dflash_depth,
            geometry.attention.query_heads,
            geometry.attention.kv_heads,
            geometry.attention.head_dim,
            geometry.sliding_window,
            context.context_rows(geometry),
        )?
        .with_causal(geometry.is_causal);
        let split = &geometry.attention;
        let key_offset = split.query_dim;
        let value_offset = split.query_dim + split.kv_dim;

        for (l_idx, layer) in weights.layers.iter().enumerate() {
            let cur = l_idx & 1;
            let next = cur ^ 1;

            // Attention mixer sublayer (`pre_norm` -> `pre_conv` -> `qkvg` -> `attn` -> `out` -> `post_conv + res`).
            encode_uzu_norm_and_linear(
                encoder,
                dflash_depth,
                geometry.hidden,
                layer.attn_norm_eps,
                NormShortcut::None,
                &scratch.hidden[cur],
                None,
                &layer.attn_norm,
                None,
                &scratch.normalized,
                true,
                &layer.attn_kernel_proj,
                &scratch.dynamic,
                &uzu_s.w4a8_codes,
                &uzu_s.w4a8_scales,
            )?;
            let cshape0 = ConvShape::new(
                dflash_depth,
                geometry.hidden,
                0,
                geometry.conv_kernel_size,
                2,
                geometry.conv_group_size,
            )?;
            encode_conv_stage(
                encoder,
                cshape0,
                ConvBuffers {
                    input: &scratch.normalized,
                    base: &layer.attn_conv_base,
                    dynamic: &scratch.dynamic,
                    residual: &scratch.hidden[cur],
                    output: &scratch.convolved,
                },
            )?;
            encode_uzu_linear(
                encoder,
                &layer.qkv_proj,
                dflash_depth,
                &scratch.convolved,
                &scratch.qkv,
                &uzu_s.w4a8_codes,
                &uzu_s.w4a8_scales,
            )?;
            encode_draft_split_qkv_rope(
                encoder,
                shape,
                &scratch.qkv,
                &layer.q_norm_bf16,
                &layer.k_norm_bf16,
                &scratch.rope_cosine,
                &scratch.rope_sine,
                &scratch.query,
                &scratch.block_keys,
                &scratch.block_values,
                key_offset,
                value_offset,
            )?;
            encode_draft_attention_bf16(
                encoder,
                shape,
                &scratch.query,
                &context.keys[l_idx],
                &context.values[l_idx],
                &scratch.block_keys,
                &scratch.block_values,
                &scratch.attention,
            )?;
            encode_uzu_linear(
                encoder,
                &layer.o_proj,
                dflash_depth,
                &scratch.attention,
                &scratch.projected,
                &uzu_s.w4a8_codes,
                &uzu_s.w4a8_scales,
            )?;
            let cshape1 = ConvShape::new(
                dflash_depth,
                geometry.hidden,
                1,
                geometry.conv_kernel_size,
                2,
                geometry.conv_group_size,
            )?;
            encode_conv_residual_stage(
                encoder,
                cshape1,
                ConvBuffers {
                    input: &scratch.projected,
                    base: &layer.attn_conv_base,
                    dynamic: &scratch.dynamic,
                    residual: &scratch.hidden[cur],
                    output: &scratch.residual,
                },
            )?;

            // MLP sublayer (`pre_norm` -> `pre_conv` -> `SwiGLU` -> `down` -> `post_conv + res`).
            encode_uzu_norm_and_linear(
                encoder,
                dflash_depth,
                geometry.hidden,
                layer.mlp_norm_eps,
                NormShortcut::None,
                &scratch.residual,
                None,
                &layer.mlp_norm,
                None,
                &scratch.normalized,
                true,
                &layer.mlp_kernel_proj,
                &scratch.dynamic,
                &uzu_s.w4a8_codes,
                &uzu_s.w4a8_scales,
            )?;
            encode_conv_stage(
                encoder,
                cshape0,
                ConvBuffers {
                    input: &scratch.normalized,
                    base: &layer.mlp_conv_base,
                    dynamic: &scratch.dynamic,
                    residual: &scratch.residual,
                    output: &scratch.convolved,
                },
            )?;
            encode_uzu_mlp(
                encoder,
                &layer.up_proj,
                &layer.down_proj,
                dflash_depth,
                geometry.intermediate,
                &scratch.convolved,
                &uzu_s.gate_up_bf16,
                &scratch.projected,
                &scratch.intermediate,
                &uzu_s.w4a8_codes,
                &uzu_s.w4a8_scales,
            )?;
            encode_conv_residual_stage(
                encoder,
                cshape1,
                ConvBuffers {
                    input: &scratch.projected,
                    base: &layer.mlp_conv_base,
                    dynamic: &scratch.dynamic,
                    residual: &scratch.residual,
                    output: &scratch.hidden[next],
                },
            )?;
        }

        let final_in = &scratch.hidden[weights.layers.len() & 1];
        encode_rmsnorm_affine_f32(
            encoder,
            dflash_depth,
            geometry.hidden,
            weights.output_norm_eps,
            NormShortcut::None,
            final_in,
            None,
            &weights.output_norm,
            None,
            &scratch.final_hidden,
        )?;

        let lookahead = dflash_depth - 1;
        let lookahead_view = scratch
            .final_hidden
            .f32_rows(1, lookahead, geometry.hidden)?;
        vocabulary.encode_head_rows(
            encoder,
            lookahead,
            &lookahead_view,
            &uzu_s.head_workspace,
            &scratch.logits,
        )?;
        Ok(())
    }

    /// Encode candidate pool top-K + full `Weaver` tree construction onto the same `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_weaver_or_argmax(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        context: &DrafterContext,
        geometry: &DrafterGeometry,
        vocabulary: &TargetVocabulary<'_>,
        shape: &UzuTreeShape,
        dflash_depth: usize,
    ) -> Result<(), DrafterError> {
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let uzu_s = scratch.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;
        let lookahead_rows = dflash_depth - 1;
        let vocab_size = vocabulary.head_vocab_size();

        match shape.construction_method {
            UzuTreeConstructionMethod::Argmax => {
                encode_top_k_pool_with_workspace(
                    encoder,
                    lookahead_rows,
                    vocab_size,
                    16,
                    &scratch.logits,
                    Some(&uzu_s.head_workspace),
                    &uzu_s.candidate_pool_ids,
                    &uzu_s.candidate_pool_logits,
                )?;
                Ok(())
            }
            UzuTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
            } => {
                let weaver = weights.weaver.as_ref().ok_or(DrafterError::NotUploaded)?;
                let qwen = vocabulary.qwen_vocab().ok_or(DrafterError::NoVocabulary)?;
                let head = qwen.head();
                let head_packed = head.packed().ok_or(DrafterError::NoVocabulary)?;
                let head_scales = head.scales().ok_or(DrafterError::NoVocabulary)?;
                let head_biases = head.biases().ok_or(DrafterError::NoVocabulary)?;

                let pool_size = weaver.candidate_pool_size;
                encode_top_k_pool_with_workspace(
                    encoder,
                    lookahead_rows,
                    vocab_size,
                    pool_size,
                    &scratch.logits,
                    Some(&uzu_s.head_workspace),
                    &uzu_s.candidate_pool_ids,
                    &uzu_s.candidate_pool_logits,
                )?;

                // Build `prefix_hidden [dflash_depth, hidden]`:
                // Row 0 = `RMSNorm(target_layer_63[anchor], target.final_norm, target.rms_norm_eps)`
                // Rows `1..dflash_depth` = `draft_model` `final_hidden[1..dflash_depth]`.
                if context.has_target_anchor {
                    if let Some(anchor_buf) = context.target_anchor_hidden.as_ref() {
                        encode_rmsnorm_affine_f32(
                            encoder,
                            1,
                            geometry.hidden,
                            qwen.rms_norm_eps(),
                            NormShortcut::None,
                            anchor_buf,
                            None,
                            qwen.final_norm(),
                            None,
                            &uzu_s.prefix_hidden,
                        )?;
                    }
                } else {
                    encode_capture_gather_at(
                        encoder,
                        0,
                        1,
                        geometry.hidden,
                        0,
                        1,
                        &scratch.final_hidden,
                        &uzu_s.prefix_hidden,
                    )?;
                }
                let prefix_tail =
                    uzu_s
                        .prefix_hidden
                        .f32_rows(1, lookahead_rows, geometry.hidden)?;
                encode_capture_gather_at(
                    encoder,
                    1,
                    lookahead_rows,
                    geometry.hidden,
                    0,
                    1,
                    &scratch.final_hidden,
                    &prefix_tail,
                )?;

                // Weaver prefix pass (`[dflash_depth, target_dim] -> prefix_k, prefix_v`).
                encode_uzu_norm_and_linear(
                    encoder,
                    dflash_depth,
                    geometry.hidden,
                    weaver.norm_eps,
                    NormShortcut::None,
                    &uzu_s.prefix_hidden,
                    None,
                    &weaver.hidden_state_norm_s,
                    weaver.hidden_state_norm_b.as_ref(),
                    &uzu_s.weaver_tmp_5120,
                    false,
                    &weaver.hidden_state_proj,
                    &uzu_s.weaver_residual,
                    &uzu_s.w4a8_codes,
                    &uzu_s.w4a8_scales,
                )?;

                let attn_scale = 1.0 / (weaver.head_dim as f32).sqrt();
                for (b_idx, block) in weaver.blocks.iter().enumerate() {
                    let shortcut = if b_idx == 0 {
                        NormShortcut::Copy
                    } else {
                        NormShortcut::Add
                    };
                    encode_uzu_norm_and_linear(
                        encoder,
                        dflash_depth,
                        weaver.model_dim,
                        weaver.norm_eps,
                        shortcut,
                        &uzu_s.weaver_residual,
                        Some(&uzu_s.weaver_state),
                        &block.pre_attn_norm_s,
                        block.pre_attn_norm_b.as_ref(),
                        &uzu_s.weaver_norm,
                        false,
                        &block.qkv_proj,
                        &uzu_s.weaver_qkv,
                        &uzu_s.w4a8_codes,
                        &uzu_s.w4a8_scales,
                    )?;
                    encode_weaver_prefix_kv(
                        encoder,
                        dflash_depth,
                        weaver.num_heads,
                        weaver.head_dim,
                        &uzu_s.weaver_qkv,
                        &weaver.inv_freq,
                        &uzu_s.prefix_k[b_idx],
                        &uzu_s.prefix_v[b_idx],
                    )?;
                }

                let tree_slot_count = 1 + rounds.saturating_sub(1) * expand_per_round;
                let frontier_capacity = tree_slot_count * expand_width;
                let ancestor_stride = weaver.max_depth;
                let lookahead_count = shape.max_tree_depth.saturating_sub(1);

                encode_weaver_init(
                    encoder,
                    tree_slot_count,
                    frontier_capacity,
                    ancestor_stride,
                    expand_per_round,
                    &scratch.tokens,
                    &uzu_s.packed_tree,
                    &uzu_s.frontier,
                    &uzu_s.slot_ancestors,
                    &uzu_s.node_token_ids,
                    &uzu_s.node_metadata,
                    &uzu_s.node_ancestor_indices,
                    &uzu_s.node_valid,
                )?;

                let embed = qwen.embed();
                let mut batch_start_slot = 0usize;
                for round in 0..rounds {
                    let batch_nodes = if round == 0 { 1 } else { expand_per_round };
                    if weaver.embed_proj.in_features == geometry.hidden
                        && geometry.hidden.is_multiple_of(64)
                    {
                        if let (UzuWeightStorage::Mxu(emb_proj_mxu), Some((ep, es, eb))) =
                            (&weaver.embed_proj.storage, embed.q4_buffers())
                        {
                            let storage_rows = w4a8_storage_rows(batch_nodes);
                            encode_embed_q4_fwht32_rmsnorm_to_i8_g32(
                                encoder,
                                batch_nodes,
                                embed.out_features(),
                                geometry.hidden,
                                storage_rows,
                                weaver.norm_eps,
                                ep,
                                es,
                                eb,
                                &uzu_s.node_token_ids,
                                embed.output_signs(),
                                &weaver.embed_norm_s,
                                weaver.embed_norm_b.as_ref(),
                                weaver.embed_proj.in_signs.as_ref(),
                                &uzu_s.weaver_tmp_5120,
                                &uzu_s.w4a8_codes,
                                &uzu_s.w4a8_scales,
                            )?;
                            let epilogue = match weaver.embed_proj.out_signs.as_ref() {
                                Some(out_signs) => MxuEpilogue::Fwht32F32 { out_signs },
                                None => MxuEpilogue::F32,
                            };
                            encode_q4_matmul_w4a8_mxu(
                                encoder,
                                batch_nodes,
                                weaver.embed_proj.in_features,
                                &uzu_s.w4a8_codes,
                                &uzu_s.w4a8_scales,
                                emb_proj_mxu,
                                &uzu_s.weaver_residual,
                                weaver.embed_proj.out_features,
                                weaver.embed_proj.linear_bias.as_ref(),
                                epilogue,
                                MxuSchedule::Auto,
                            )?;
                        } else {
                            vocabulary.encode_embed_device(
                                encoder,
                                &uzu_s.node_token_ids,
                                &uzu_s.weaver_tmp_5120,
                                batch_nodes,
                            )?;
                            encode_uzu_norm_and_linear(
                                encoder,
                                batch_nodes,
                                geometry.hidden,
                                weaver.norm_eps,
                                NormShortcut::None,
                                &uzu_s.weaver_tmp_5120,
                                None,
                                &weaver.embed_norm_s,
                                weaver.embed_norm_b.as_ref(),
                                &uzu_s.weaver_tmp_5120_b,
                                false,
                                &weaver.embed_proj,
                                &uzu_s.weaver_residual,
                                &uzu_s.w4a8_codes,
                                &uzu_s.w4a8_scales,
                            )?;
                        }
                    } else {
                        vocabulary.encode_embed_device(
                            encoder,
                            &uzu_s.node_token_ids,
                            &uzu_s.weaver_tmp_5120,
                            batch_nodes,
                        )?;
                        encode_uzu_norm_and_linear(
                            encoder,
                            batch_nodes,
                            geometry.hidden,
                            weaver.norm_eps,
                            NormShortcut::None,
                            &uzu_s.weaver_tmp_5120,
                            None,
                            &weaver.embed_norm_s,
                            weaver.embed_norm_b.as_ref(),
                            &uzu_s.weaver_tmp_5120_b,
                            false,
                            &weaver.embed_proj,
                            &uzu_s.weaver_residual,
                            &uzu_s.w4a8_codes,
                            &uzu_s.w4a8_scales,
                        )?;
                    }

                    for (b_idx, block) in weaver.blocks.iter().enumerate() {
                        let shortcut = if b_idx == 0 {
                            NormShortcut::Copy
                        } else {
                            NormShortcut::None
                        };
                        let attn_norm_in = if b_idx == 0 {
                            &uzu_s.weaver_residual
                        } else {
                            &uzu_s.weaver_state
                        };
                        encode_uzu_norm_and_linear(
                            encoder,
                            batch_nodes,
                            weaver.model_dim,
                            weaver.norm_eps,
                            shortcut,
                            attn_norm_in,
                            (b_idx == 0).then_some(&uzu_s.weaver_state),
                            &block.pre_attn_norm_s,
                            block.pre_attn_norm_b.as_ref(),
                            &uzu_s.weaver_norm,
                            false,
                            &block.qkv_proj,
                            &uzu_s.weaver_qkv,
                            &uzu_s.w4a8_codes,
                            &uzu_s.w4a8_scales,
                        )?;
                        let fused_weaver_attn_done = if weaver.head_dim == 128
                            && block.out_proj.in_features == weaver.num_heads * weaver.head_dim
                        {
                            if let UzuWeightStorage::Mxu(out_mxu) = &block.out_proj.storage {
                                let storage_rows = w4a8_storage_rows(batch_nodes);
                                encode_weaver_ancestor_attn_to_i8_g32(
                                    encoder,
                                    batch_nodes,
                                    dflash_depth,
                                    ancestor_stride,
                                    tree_slot_count,
                                    weaver.num_heads,
                                    weaver.head_dim,
                                    weaver.max_depth,
                                    storage_rows,
                                    attn_scale,
                                    &uzu_s.weaver_qkv,
                                    &uzu_s.prefix_k[b_idx],
                                    &uzu_s.prefix_v[b_idx],
                                    &uzu_s.node_k[b_idx],
                                    &uzu_s.node_v[b_idx],
                                    &weaver.inv_freq,
                                    &uzu_s.node_metadata,
                                    &uzu_s.node_ancestor_indices,
                                    &uzu_s.node_valid,
                                    block.out_proj.in_signs.as_ref(),
                                    &uzu_s.w4a8_codes,
                                    &uzu_s.w4a8_scales,
                                )?;
                                let epilogue = match block.out_proj.out_signs.as_ref() {
                                    Some(out_signs) => MxuEpilogue::Fwht32AddF32 { out_signs },
                                    None => MxuEpilogue::AddF32,
                                };
                                encode_q4_matmul_w4a8_mxu(
                                    encoder,
                                    batch_nodes,
                                    block.out_proj.in_features,
                                    &uzu_s.w4a8_codes,
                                    &uzu_s.w4a8_scales,
                                    out_mxu,
                                    &uzu_s.weaver_state,
                                    block.out_proj.out_features,
                                    block.out_proj.linear_bias.as_ref(),
                                    epilogue,
                                    MxuSchedule::Auto,
                                )?;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !fused_weaver_attn_done {
                            encode_weaver_ancestor_attn(
                                encoder,
                                batch_nodes,
                                dflash_depth,
                                ancestor_stride,
                                tree_slot_count,
                                weaver.num_heads,
                                weaver.head_dim,
                                weaver.max_depth,
                                attn_scale,
                                &uzu_s.weaver_qkv,
                                &uzu_s.prefix_k[b_idx],
                                &uzu_s.prefix_v[b_idx],
                                &uzu_s.node_k[b_idx],
                                &uzu_s.node_v[b_idx],
                                &weaver.inv_freq,
                                &uzu_s.node_metadata,
                                &uzu_s.node_ancestor_indices,
                                &uzu_s.node_valid,
                                &uzu_s.weaver_attn_out,
                            )?;
                            encode_uzu_linear_into(
                                encoder,
                                &block.out_proj,
                                batch_nodes,
                                &uzu_s.weaver_attn_out,
                                &uzu_s.weaver_state,
                                true,
                                &uzu_s.w4a8_codes,
                                &uzu_s.w4a8_scales,
                            )?;
                        }
                        encode_uzu_norm_and_mlp_into(
                            encoder,
                            batch_nodes,
                            weaver.model_dim,
                            weaver.hidden_dim,
                            weaver.norm_eps,
                            NormShortcut::None,
                            &uzu_s.weaver_state,
                            None,
                            &block.pre_mlp_norm_s,
                            block.pre_mlp_norm_b.as_ref(),
                            &uzu_s.weaver_norm,
                            &block.mlp_up_proj,
                            &block.mlp_down_proj,
                            &uzu_s.weaver_mlp_gate_up,
                            &uzu_s.weaver_state,
                            true,
                            &uzu_s.weaver_mlp_act,
                            &uzu_s.w4a8_codes,
                            &uzu_s.w4a8_scales,
                        )?;
                    }

                    encode_uzu_norm_and_linear(
                        encoder,
                        batch_nodes,
                        weaver.model_dim,
                        weaver.norm_eps,
                        NormShortcut::None,
                        &uzu_s.weaver_state,
                        None,
                        &weaver.output_norm_s,
                        weaver.output_norm_b.as_ref(),
                        &uzu_s.weaver_norm,
                        false,
                        &weaver.query_proj,
                        &uzu_s.weaver_tmp_5120,
                        &uzu_s.w4a8_codes,
                        &uzu_s.w4a8_scales,
                    )?;

                    let cand_ids_buf = if round == 0 {
                        &uzu_s.candidate_pool_ids
                    } else {
                        &uzu_s.node_candidate_ids
                    };
                    let id_stride = if round == 0 { 0 } else { pool_size };
                    encode_q4g64_indexed_readout(
                        encoder,
                        batch_nodes,
                        pool_size,
                        geometry.hidden,
                        vocab_size,
                        id_stride,
                        &uzu_s.weaver_tmp_5120,
                        cand_ids_buf,
                        head_packed,
                        head_scales,
                        head_biases,
                        head.input_signs(),
                        &uzu_s.residual_logits,
                    )?;

                    let next_batch_start = batch_start_slot + batch_nodes;
                    let next_node_count =
                        if round + 1 < rounds && next_batch_start < tree_slot_count {
                            expand_per_round
                        } else {
                            0
                        };
                    encode_weaver_select_fused(
                        encoder,
                        batch_nodes,
                        round == 0,
                        pool_size,
                        expand_width,
                        frontier_capacity,
                        tree_slot_count,
                        next_node_count,
                        next_batch_start,
                        ancestor_stride,
                        lookahead_count,
                        lookahead_rows,
                        &uzu_s.residual_logits,
                        &uzu_s.frontier,
                        &uzu_s.packed_tree,
                        &uzu_s.slot_ancestors,
                        &uzu_s.node_token_ids,
                        &uzu_s.node_metadata,
                        &uzu_s.node_ancestor_indices,
                        &uzu_s.node_valid,
                        &uzu_s.candidate_pool_ids,
                        &uzu_s.candidate_pool_logits,
                        &uzu_s.node_candidate_ids,
                        &uzu_s.node_candidate_logits,
                    )?;
                    batch_start_slot = next_batch_start;
                }
                Ok(())
            }
        }
    }

    pub fn readback_tree(
        &self,
        scratch: &DrafterScratch,
        anchor: u32,
        shape: &UzuTreeShape,
        dflash_depth: usize,
    ) -> Result<DraftTree, DrafterError> {
        let uzu_s = scratch.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;
        let lookahead_rows = dflash_depth - 1;
        match shape.construction_method {
            UzuTreeConstructionMethod::Argmax => {
                let chain_len = (shape.tree_budget.saturating_sub(1)).min(lookahead_rows);
                let raw = uzu_s
                    .candidate_pool_ids
                    .read_range(0, lookahead_rows * 16 * 4)?;
                let ids: Vec<u32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let mut tokens = Vec::with_capacity(1 + chain_len);
                let mut parent = Vec::with_capacity(1 + chain_len);
                tokens.push(anchor);
                parent.push(-1i32);
                for r in 0..chain_len {
                    tokens.push(ids[r * 16]);
                    parent.push(r as i32);
                }
                build_draft_tree(tokens, parent)
            }
            UzuTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
            } => {
                let tree_slots = 1 + rounds.saturating_sub(1) * expand_per_round;
                let frontier_slots = tree_slots * expand_width;
                let tree_raw = uzu_s.packed_tree.read_range(0, 6 * tree_slots * 4)?;
                let front_raw = uzu_s.frontier.read_range(0, 7 * frontier_slots * 4)?;
                let packed_words: Vec<u32> = tree_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let frontier_words: Vec<u32> = front_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let max_edge_depth = shape.max_tree_depth.saturating_sub(1);
                linearize_weaver_tree_bounded(
                    &packed_words,
                    &frontier_words,
                    tree_slots,
                    frontier_slots,
                    shape.tree_budget,
                    Some(max_edge_depth),
                )
            }
        }
    }

    pub fn readback_argmax_chain(
        &self,
        scratch: &DrafterScratch,
        lookahead_rows: usize,
    ) -> Result<Vec<u32>, DrafterError> {
        let uzu_s = scratch.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;
        let raw = uzu_s
            .candidate_pool_ids
            .read_range(0, lookahead_rows * 16 * 4)?;
        let ids: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        Ok((0..lookahead_rows).map(|r| ids[r * 16]).collect())
    }
}

/// Host translation of `uzu` `linearize_tree`: greedily selects up to `budget`
/// connected nodes from `packed_tree U frontier` maximizing path log-probability,
/// then emits them in preorder DFS (`parent[i] < i`) into [`DraftTree`].
pub fn linearize_weaver_tree(
    packed_tree: &[u32],
    frontier: &[u32],
    tree_slots: usize,
    frontier_slots: usize,
    budget: usize,
) -> Result<DraftTree, DrafterError> {
    linearize_weaver_tree_bounded(
        packed_tree,
        frontier,
        tree_slots,
        frontier_slots,
        budget,
        None,
    )
}

pub fn linearize_weaver_tree_bounded(
    packed_tree: &[u32],
    frontier: &[u32],
    tree_slots: usize,
    frontier_slots: usize,
    budget: usize,
    max_edge_depth: Option<usize>,
) -> Result<DraftTree, DrafterError> {
    const NO_WINNER: u32 = u32::MAX;
    const OPEN: u8 = 1;
    const KEPT: u8 = 2;

    let total_slots = tree_slots + frontier_slots;
    let budget = budget.max(1);

    let tree_field = |field: usize, slot: usize| -> u32 { packed_tree[field * tree_slots + slot] };
    let frontier_field =
        |field: usize, slot: usize| -> u32 { frontier[field * frontier_slots + slot] };

    let slot_depth = |slot: usize| -> usize {
        (if slot < tree_slots {
            tree_field(2, slot)
        } else {
            frontier_field(2, slot - tree_slots)
        }) as usize
    };
    let slot_valid = |slot: usize| -> bool {
        let valid = if slot < tree_slots {
            tree_field(5, slot) != 0
        } else {
            frontier_field(6, slot - tree_slots) != 0
        };
        valid && max_edge_depth.is_none_or(|md| slot_depth(slot) <= md)
    };
    let slot_parent = |slot: usize| -> u32 {
        if slot < tree_slots {
            tree_field(1, slot)
        } else {
            frontier_field(1, slot - tree_slots)
        }
    };
    let slot_token = |slot: usize| -> u32 {
        if slot < tree_slots {
            tree_field(0, slot)
        } else {
            frontier_field(0, slot - tree_slots)
        }
    };
    let slot_edge_logprob = |slot: usize| -> f32 {
        f32::from_bits(if slot < tree_slots {
            tree_field(4, slot)
        } else {
            frontier_field(4, slot - tree_slots)
        })
    };

    let mut state = vec![0u8; total_slots];
    let mut scores = vec![0.0f32; total_slots];
    state[0] = KEPT;
    scores[0] = slot_edge_logprob(0);
    let mut kept = 1usize;

    for child in 1..total_slots {
        if slot_valid(child) && slot_parent(child) == 0 {
            state[child] = OPEN;
            scores[child] = scores[0] + slot_edge_logprob(child);
        }
    }

    while kept < budget {
        let mut best: Option<usize> = None;
        let mut best_lp = f32::NEG_INFINITY;
        for slot in 1..total_slots {
            if state[slot] != OPEN {
                continue;
            }
            let lp = scores[slot];
            if best.is_none() || lp > best_lp {
                best = Some(slot);
                best_lp = lp;
            }
        }
        let Some(winner) = best else {
            break;
        };
        state[winner] = KEPT;
        kept += 1;
        if winner < tree_slots {
            for child in 1..total_slots {
                if slot_valid(child)
                    && slot_parent(child) == winner as u32
                    && slot_parent(child) != NO_WINNER
                {
                    state[child] = OPEN;
                    scores[child] = best_lp + slot_edge_logprob(child);
                }
            }
        }
    }

    let mut tokens = Vec::with_capacity(kept);
    let mut parent = Vec::with_capacity(kept);
    tokens.push(slot_token(0));
    parent.push(-1i32);

    let mut dfs_stack: Vec<(usize, usize, usize)> = vec![(0, 0, 1)];
    while let Some((p_slot, p_flat, cursor)) = dfs_stack.last_mut() {
        let parent_slot = *p_slot;
        let parent_flat = *p_flat;
        let mut child = *cursor;
        while child < total_slots {
            if state[child] == KEPT && slot_valid(child) && slot_parent(child) == parent_slot as u32
            {
                break;
            }
            child += 1;
        }
        if child < total_slots {
            *cursor = child + 1;
            let flat = tokens.len();
            tokens.push(slot_token(child));
            parent.push(parent_flat as i32);
            if child < tree_slots {
                dfs_stack.push((child, flat, 1));
            }
        } else {
            dfs_stack.pop();
        }
    }

    build_draft_tree(tokens, parent)
}

fn build_draft_tree(tokens: Vec<u32>, parent: Vec<i32>) -> Result<DraftTree, DrafterError> {
    let w = tokens.len();
    if w == 0 || parent.len() != w || parent[0] != -1 {
        return Err(DrafterError::UnexpectedShape {
            name: "weaver_draft_tree".to_string(),
            found: vec![w, parent.len()],
            wanted: vec![w.max(1), w.max(1)],
        });
    }
    let mut depths = vec![0u32; w];
    let mut children = vec![Vec::new(); w];
    for r in 1..w {
        let p = parent[r];
        if p < 0 || (p as usize) >= r {
            return Err(DrafterError::UnexpectedShape {
                name: "weaver_draft_tree.parent".to_string(),
                found: vec![r, p.max(0) as usize],
                wanted: vec![r, r - 1],
            });
        }
        let pu = p as usize;
        depths[r] = depths[pu] + 1;
        children[pu].push(r);
    }
    Ok(DraftTree {
        tokens,
        parent,
        depths,
        children,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_uzu_linear(
    encoder: &Encoder<'_>,
    linear: &UzuLinear,
    rows: usize,
    x: &Buffer,
    out: &Buffer,
    w4a8_codes: &Buffer,
    w4a8_scales: &Buffer,
) -> Result<(), DrafterError> {
    encode_uzu_linear_into(
        encoder,
        linear,
        rows,
        x,
        out,
        false,
        w4a8_codes,
        w4a8_scales,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_uzu_linear_into(
    encoder: &Encoder<'_>,
    linear: &UzuLinear,
    rows: usize,
    x: &Buffer,
    out: &Buffer,
    accumulate: bool,
    w4a8_codes: &Buffer,
    w4a8_scales: &Buffer,
) -> Result<(), DrafterError> {
    match &linear.storage {
        UzuWeightStorage::Mxu(mxu) => {
            let epilogue = match (linear.out_signs.as_ref(), accumulate) {
                (Some(out_signs), false) => MxuEpilogue::Fwht32F32 { out_signs },
                (Some(out_signs), true) => MxuEpilogue::Fwht32AddF32 { out_signs },
                (None, false) => MxuEpilogue::F32,
                (None, true) => MxuEpilogue::AddF32,
            };
            if rows <= 1 {
                encode_q4_gemv_mxu_ext(
                    encoder,
                    rows,
                    linear.in_features,
                    x,
                    linear.in_signs.as_ref(),
                    false,
                    mxu,
                    out,
                    linear.out_features,
                    linear.linear_bias.as_ref(),
                    epilogue,
                )?;
                return Ok(());
            }
            if let Some(in_signs) = linear.in_signs.as_ref() {
                encode_fwht32_in_to_i8_g32(
                    encoder,
                    rows,
                    linear.in_features,
                    x,
                    in_signs,
                    w4a8_codes,
                    w4a8_scales,
                )?;
            } else {
                encode_f32_to_i8_g32(
                    encoder,
                    rows,
                    linear.in_features,
                    x,
                    w4a8_codes,
                    w4a8_scales,
                )?;
            }
            encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                linear.in_features,
                w4a8_codes,
                w4a8_scales,
                mxu,
                out,
                linear.out_features,
                linear.linear_bias.as_ref(),
                epilogue,
                MxuSchedule::Auto,
            )?;
            Ok(())
        }
        UzuWeightStorage::Raw {
            packed,
            scales,
            biases,
        } => {
            encode_q4g32_fwht_matmul(
                encoder,
                rows,
                linear.out_features,
                linear.in_features,
                linear.out_features,
                x,
                packed,
                scales,
                biases,
                linear.in_signs.as_ref(),
                linear.out_signs.as_ref(),
                linear.linear_bias.as_ref(),
                accumulate,
                out,
                0,
            )?;
            Ok(())
        }
    }
}

#[inline]
fn to_mxu_norm_shortcut(shortcut: NormShortcut) -> MxuNormShortcut {
    match shortcut {
        NormShortcut::None => MxuNormShortcut::None,
        NormShortcut::Copy => MxuNormShortcut::Copy,
        NormShortcut::Add => MxuNormShortcut::Add,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_uzu_norm_and_linear(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    shortcut: NormShortcut,
    x: &Buffer,
    residual_inout: Option<&Buffer>,
    norm_scales: &Buffer,
    norm_biases: Option<&Buffer>,
    normed_scratch: &Buffer,
    keep_normed: bool,
    linear: &UzuLinear,
    out: &Buffer,
    w4a8_codes: &Buffer,
    w4a8_scales: &Buffer,
) -> Result<(), DrafterError> {
    if rows > 1 && linear.in_features == cols {
        if let UzuWeightStorage::Mxu(mxu) = &linear.storage {
            encode_rmsnorm_affine_to_i8_g32(
                encoder,
                rows,
                cols,
                eps,
                to_mxu_norm_shortcut(shortcut),
                x,
                residual_inout,
                norm_scales,
                norm_biases,
                linear.in_signs.as_ref(),
                w4a8_codes,
                w4a8_scales,
                keep_normed.then_some(normed_scratch),
            )?;
            let epilogue = match linear.out_signs.as_ref() {
                Some(out_signs) => MxuEpilogue::Fwht32F32 { out_signs },
                None => MxuEpilogue::F32,
            };
            encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                linear.in_features,
                w4a8_codes,
                w4a8_scales,
                mxu,
                out,
                linear.out_features,
                linear.linear_bias.as_ref(),
                epilogue,
                MxuSchedule::Auto,
            )?;
            return Ok(());
        }
    }
    encode_rmsnorm_affine_f32(
        encoder,
        rows,
        cols,
        eps,
        shortcut,
        x,
        residual_inout,
        norm_scales,
        norm_biases,
        normed_scratch,
    )?;
    encode_uzu_linear(
        encoder,
        linear,
        rows,
        normed_scratch,
        out,
        w4a8_codes,
        w4a8_scales,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_uzu_norm_and_mlp_into(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    inter: usize,
    eps: f32,
    shortcut: NormShortcut,
    x: &Buffer,
    residual_inout: Option<&Buffer>,
    norm_scales: &Buffer,
    norm_biases: Option<&Buffer>,
    normed_scratch: &Buffer,
    up_proj: &UzuLinear,
    down_proj: &UzuLinear,
    gate_up_bf16: &Buffer,
    out: &Buffer,
    accumulate: bool,
    gate_up_f32_scratch: &Buffer,
    w4a8_codes: &Buffer,
    w4a8_scales: &Buffer,
) -> Result<(), DrafterError> {
    if up_proj.in_features == cols {
        if let (
            UzuWeightStorage::Mxu(up_mxu),
            UzuWeightStorage::Mxu(down_mxu),
            Some(down_in_signs),
        ) = (
            &up_proj.storage,
            &down_proj.storage,
            down_proj.in_signs.as_ref(),
        ) {
            let up_epilogue = match up_proj.out_signs.as_ref() {
                Some(out_signs) => MxuEpilogue::Fwht32Bf16 { out_signs },
                None => MxuEpilogue::Bf16,
            };
            let down_epilogue = match (down_proj.out_signs.as_ref(), accumulate) {
                (Some(out_signs), false) => MxuEpilogue::Fwht32F32 { out_signs },
                (Some(out_signs), true) => MxuEpilogue::Fwht32AddF32 { out_signs },
                (None, false) => MxuEpilogue::F32,
                (None, true) => MxuEpilogue::AddF32,
            };
            if rows <= 1 {
                encode_rmsnorm_affine_f32(
                    encoder,
                    rows,
                    cols,
                    eps,
                    shortcut,
                    x,
                    residual_inout,
                    norm_scales,
                    norm_biases,
                    normed_scratch,
                )?;
                encode_q4_gemv_mxu_ext(
                    encoder,
                    rows,
                    up_proj.in_features,
                    normed_scratch,
                    up_proj.in_signs.as_ref(),
                    false,
                    up_mxu,
                    gate_up_bf16,
                    up_proj.out_features,
                    up_proj.linear_bias.as_ref(),
                    up_epilogue,
                )?;
                encode_q4_gemv_mxu_ext(
                    encoder,
                    rows,
                    down_proj.in_features,
                    gate_up_bf16,
                    Some(down_in_signs),
                    true,
                    down_mxu,
                    out,
                    down_proj.out_features,
                    down_proj.linear_bias.as_ref(),
                    down_epilogue,
                )?;
                return Ok(());
            }
            encode_rmsnorm_affine_to_i8_g32(
                encoder,
                rows,
                cols,
                eps,
                to_mxu_norm_shortcut(shortcut),
                x,
                residual_inout,
                norm_scales,
                norm_biases,
                up_proj.in_signs.as_ref(),
                w4a8_codes,
                w4a8_scales,
                None,
            )?;
            encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                up_proj.in_features,
                w4a8_codes,
                w4a8_scales,
                up_mxu,
                gate_up_bf16,
                up_proj.out_features,
                up_proj.linear_bias.as_ref(),
                up_epilogue,
                MxuSchedule::Auto,
            )?;
            encode_swiglu_concat_bf16_fwht32_in_to_i8_g32(
                encoder,
                rows,
                inter,
                gate_up_bf16,
                down_in_signs,
                w4a8_codes,
                w4a8_scales,
            )?;
            encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                down_proj.in_features,
                w4a8_codes,
                w4a8_scales,
                down_mxu,
                out,
                down_proj.out_features,
                down_proj.linear_bias.as_ref(),
                down_epilogue,
                MxuSchedule::Auto,
            )?;
            return Ok(());
        }
    }
    encode_rmsnorm_affine_f32(
        encoder,
        rows,
        cols,
        eps,
        shortcut,
        x,
        residual_inout,
        norm_scales,
        norm_biases,
        normed_scratch,
    )?;
    encode_uzu_mlp_into(
        encoder,
        up_proj,
        down_proj,
        rows,
        inter,
        normed_scratch,
        gate_up_bf16,
        out,
        accumulate,
        gate_up_f32_scratch,
        w4a8_codes,
        w4a8_scales,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_uzu_mlp(
    encoder: &Encoder<'_>,
    up_proj: &UzuLinear,
    down_proj: &UzuLinear,
    rows: usize,
    inter: usize,
    x: &Buffer,
    gate_up_bf16: &Buffer,
    out: &Buffer,
    gate_up_f32_scratch: &Buffer,
    w4a8_codes: &Buffer,
    w4a8_scales: &Buffer,
) -> Result<(), DrafterError> {
    encode_uzu_mlp_into(
        encoder,
        up_proj,
        down_proj,
        rows,
        inter,
        x,
        gate_up_bf16,
        out,
        false,
        gate_up_f32_scratch,
        w4a8_codes,
        w4a8_scales,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_uzu_mlp_into(
    encoder: &Encoder<'_>,
    up_proj: &UzuLinear,
    down_proj: &UzuLinear,
    rows: usize,
    inter: usize,
    x: &Buffer,
    gate_up_bf16: &Buffer,
    out: &Buffer,
    accumulate: bool,
    gate_up_f32_scratch: &Buffer,
    w4a8_codes: &Buffer,
    w4a8_scales: &Buffer,
) -> Result<(), DrafterError> {
    if let (UzuWeightStorage::Mxu(up_mxu), UzuWeightStorage::Mxu(down_mxu), Some(down_in_signs)) = (
        &up_proj.storage,
        &down_proj.storage,
        down_proj.in_signs.as_ref(),
    ) {
        if let Some(in_signs) = up_proj.in_signs.as_ref() {
            encode_fwht32_in_to_i8_g32(
                encoder,
                rows,
                up_proj.in_features,
                x,
                in_signs,
                w4a8_codes,
                w4a8_scales,
            )?;
        } else {
            encode_f32_to_i8_g32(
                encoder,
                rows,
                up_proj.in_features,
                x,
                w4a8_codes,
                w4a8_scales,
            )?;
        }
        let up_epilogue = match up_proj.out_signs.as_ref() {
            Some(out_signs) => MxuEpilogue::Fwht32Bf16 { out_signs },
            None => MxuEpilogue::Bf16,
        };
        encode_q4_matmul_w4a8_mxu(
            encoder,
            rows,
            up_proj.in_features,
            w4a8_codes,
            w4a8_scales,
            up_mxu,
            gate_up_bf16,
            up_proj.out_features,
            up_proj.linear_bias.as_ref(),
            up_epilogue,
            MxuSchedule::Auto,
        )?;
        encode_swiglu_concat_bf16_fwht32_in_to_i8_g32(
            encoder,
            rows,
            inter,
            gate_up_bf16,
            down_in_signs,
            w4a8_codes,
            w4a8_scales,
        )?;
        let down_epilogue = match (down_proj.out_signs.as_ref(), accumulate) {
            (Some(out_signs), false) => MxuEpilogue::Fwht32F32 { out_signs },
            (Some(out_signs), true) => MxuEpilogue::Fwht32AddF32 { out_signs },
            (None, false) => MxuEpilogue::F32,
            (None, true) => MxuEpilogue::AddF32,
        };
        encode_q4_matmul_w4a8_mxu(
            encoder,
            rows,
            down_proj.in_features,
            w4a8_codes,
            w4a8_scales,
            down_mxu,
            out,
            down_proj.out_features,
            down_proj.linear_bias.as_ref(),
            down_epilogue,
            MxuSchedule::Auto,
        )?;
        return Ok(());
    }

    if let UzuWeightStorage::Raw {
        packed,
        scales,
        biases,
    } = &up_proj.storage
    {
        let half = inter;
        let need_f32 = rows * 2 * half * 4;
        if gate_up_bf16.len() >= need_f32 {
            encode_q4g32_fwht_matmul(
                encoder,
                rows,
                2 * half,
                up_proj.in_features,
                2 * half,
                x,
                packed,
                scales,
                biases,
                up_proj.in_signs.as_ref(),
                up_proj.out_signs.as_ref(),
                up_proj.linear_bias.as_ref(),
                false,
                gate_up_bf16,
                0,
            )?;
            encode_swiglu_concat_f32(encoder, rows, half, gate_up_bf16, gate_up_f32_scratch)?;
            encode_uzu_linear_into(
                encoder,
                down_proj,
                rows,
                gate_up_f32_scratch,
                out,
                accumulate,
                w4a8_codes,
                w4a8_scales,
            )?;
            return Ok(());
        }
    }
    Err(DrafterError::UnexpectedShape {
        name: "uzu_mlp_scratch".to_string(),
        found: vec![gate_up_bf16.len()],
        wanted: vec![rows * 2 * inter * 4],
    })
}

fn verify_safetensors_file_size(path: &Path, header: &UzuHeader) -> Result<(), DrafterError> {
    let actual = std::fs::metadata(path)
        .map_err(|source| {
            DrafterError::Ledger(LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })
        })?
        .len();
    let max_end = header
        .tensors
        .values()
        .map(|t| t.offsets[1])
        .max()
        .unwrap_or(0);
    let expected = 8u64
        .saturating_add(header.header_bytes as u64)
        .saturating_add(max_end as u64);
    if actual != expected {
        return Err(DrafterError::Ledger(LedgerError::FileSizeMismatch {
            path: path.to_path_buf(),
            expected,
            found: actual,
        }));
    }
    Ok(())
}

fn require_header_tensor<'a>(
    header: &'a UzuHeader,
    name: &str,
    expected_dtype: UzuDtype,
    expected_shape: &[usize],
) -> Result<&'a UzuHeaderTensor, DrafterError> {
    let t = header
        .tensors
        .get(name)
        .ok_or_else(|| DrafterError::MissingTensor {
            name: name.to_string(),
        })?;
    if t.dtype != expected_dtype || t.shape.as_slice() != expected_shape {
        return Err(DrafterError::UnexpectedShape {
            name: name.to_string(),
            found: t.shape.clone(),
            wanted: expected_shape.to_vec(),
        });
    }
    Ok(t)
}

fn validate_q4g32_linear_bytes(
    header: &UzuHeader,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    has_bias: bool,
) -> Result<usize, DrafterError> {
    if !in_f.is_multiple_of(32) || !out_f.is_multiple_of(32) {
        return Err(DrafterError::UnexpectedShape {
            name: prefix.to_string(),
            found: vec![out_f, in_f],
            wanted: vec![out_f.div_ceil(32) * 32, in_f.div_ceil(32) * 32],
        });
    }
    let groups = in_f / 32;
    require_header_tensor(
        header,
        &format!("{prefix}.weights.quantized.weights"),
        UzuDtype::U8,
        &[out_f, in_f / 2],
    )?;
    require_header_tensor(
        header,
        &format!("{prefix}.weights.quantized.scales"),
        UzuDtype::Bf16,
        &[groups, out_f],
    )?;
    require_header_tensor(
        header,
        &format!("{prefix}.weights.quantized.zero_points"),
        UzuDtype::U8,
        &[groups, out_f.div_ceil(2)],
    )?;
    let mut bytes = out_f * (in_f / 2) + 2 * (out_f * groups * 2);
    let in_s = format!("{prefix}.weights.incoherence_signs.input_signs");
    if header.tensors.contains_key(&in_s) {
        require_header_tensor(header, &in_s, UzuDtype::I32, &[in_f])?;
        bytes += (in_f / 32) * 4;
    }
    let out_s = format!("{prefix}.weights.incoherence_signs.output_signs");
    if header.tensors.contains_key(&out_s) {
        require_header_tensor(header, &out_s, UzuDtype::I32, &[out_f])?;
        bytes += (out_f / 32) * 4;
    }
    if has_bias {
        require_header_tensor(
            header,
            &format!("{prefix}.biases"),
            UzuDtype::Bf16,
            &[out_f],
        )?;
        bytes += out_f * 2;
    }
    Ok(bytes)
}

fn validate_and_sum_uzu_weights(
    header: &UzuHeader,
    draft: &RawUzuDraftConfig,
    weaver: Option<&RawUzuWeaverConfig>,
) -> Result<usize, DrafterError> {
    let model_dim = draft.model_dim;
    let inter = draft.hidden_dim;
    let cap_in = draft.target_layer_ids.len() * model_dim;
    let first_attn = &draft.layer_configs[0].mixer.body_config;
    let first_conv = &draft.layer_configs[0].mixer.conv_config;
    let q_dim = first_attn.num_heads * first_attn.head_dim;
    let kv_dim = first_attn.num_groups * first_attn.head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let num_layers = draft.layer_configs.len();
    let dyn_conv_dim = 2 * first_conv.conv_kernel_size * (model_dim / first_conv.conv_group_size);

    let mut total = 0usize;
    total += validate_q4g32_linear_bytes(
        header,
        "draft_model.context_projection",
        model_dim,
        cap_in,
        false,
    )?;
    require_header_tensor(
        header,
        "draft_model.context_norm.scales",
        UzuDtype::F32,
        &[model_dim],
    )?;
    total += model_dim * 4;
    total += validate_q4g32_linear_bytes(
        header,
        "draft_model.state_kv_projection",
        num_layers * 2 * kv_dim,
        model_dim,
        false,
    )?;

    for l in 0..num_layers {
        let pfx = format!("draft_model.layers.{l}");
        require_header_tensor(
            header,
            &format!("{pfx}.mixer.pre_norm.scales"),
            UzuDtype::F32,
            &[model_dim],
        )?;
        total += model_dim * 4;
        total += validate_q4g32_linear_bytes(
            header,
            &format!("{pfx}.mixer.conv.kernel_projection"),
            dyn_conv_dim,
            model_dim,
            false,
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mixer.conv.pre_conv.weights"),
            UzuDtype::Bf16,
            &[model_dim, first_conv.conv_kernel_size],
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mixer.conv.post_conv.weights"),
            UzuDtype::Bf16,
            &[model_dim, first_conv.conv_kernel_size],
        )?;
        total += 2 * first_conv.conv_kernel_size * model_dim * 2;
        total += validate_q4g32_linear_bytes(
            header,
            &format!("{pfx}.mixer.body.qkvg_projection"),
            qkv_dim,
            model_dim,
            false,
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mixer.body.query_norm.scales"),
            UzuDtype::F32,
            &[first_attn.head_dim],
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mixer.body.key_norm.scales"),
            UzuDtype::F32,
            &[first_attn.head_dim],
        )?;
        total += 2 * first_attn.head_dim * 2;
        total += validate_q4g32_linear_bytes(
            header,
            &format!("{pfx}.mixer.body.out_projection"),
            model_dim,
            q_dim,
            false,
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mlp.pre_norm.scales"),
            UzuDtype::F32,
            &[model_dim],
        )?;
        total += model_dim * 4;
        total += validate_q4g32_linear_bytes(
            header,
            &format!("{pfx}.mlp.conv.kernel_projection"),
            dyn_conv_dim,
            model_dim,
            false,
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mlp.conv.pre_conv.weights"),
            UzuDtype::Bf16,
            &[model_dim, first_conv.conv_kernel_size],
        )?;
        require_header_tensor(
            header,
            &format!("{pfx}.mlp.conv.post_conv.weights"),
            UzuDtype::Bf16,
            &[model_dim, first_conv.conv_kernel_size],
        )?;
        total += 2 * first_conv.conv_kernel_size * model_dim * 2;
        total += validate_q4g32_linear_bytes(
            header,
            &format!("{pfx}.mlp.body.up_projection"),
            2 * inter,
            model_dim,
            false,
        )?;
        total += validate_q4g32_linear_bytes(
            header,
            &format!("{pfx}.mlp.body.down_projection"),
            model_dim,
            inter,
            false,
        )?;
    }
    require_header_tensor(
        header,
        "draft_model.output_norm.scales",
        UzuDtype::F32,
        &[model_dim],
    )?;
    total += model_dim * 4;

    if let Some(w) = weaver {
        let w_dim = w.model_dim;
        let has_b = w.norm_config.has_biases;
        let b_mult = if has_b { 2 } else { 1 };
        require_header_tensor(
            header,
            "weaver.embedding_norm.scales",
            UzuDtype::F32,
            &[w.target_embedding_dim],
        )?;
        if has_b {
            require_header_tensor(
                header,
                "weaver.embedding_norm.biases",
                UzuDtype::F32,
                &[w.target_embedding_dim],
            )?;
        }
        total += b_mult * w.target_embedding_dim * 4;
        total += validate_q4g32_linear_bytes(
            header,
            "weaver.embedding_projection",
            w_dim,
            w.target_embedding_dim,
            true,
        )?;
        require_header_tensor(
            header,
            "weaver.hidden_state_norm.scales",
            UzuDtype::F32,
            &[w.target_model_dim],
        )?;
        if has_b {
            require_header_tensor(
                header,
                "weaver.hidden_state_norm.biases",
                UzuDtype::F32,
                &[w.target_model_dim],
            )?;
        }
        total += b_mult * w.target_model_dim * 4;
        total += validate_q4g32_linear_bytes(
            header,
            "weaver.hidden_state_projection",
            w_dim,
            w.target_model_dim,
            true,
        )?;

        for b in 0..w.num_layers {
            let bp = format!("weaver.blocks.{b}");
            require_header_tensor(
                header,
                &format!("{bp}.pre_attention_norm.scales"),
                UzuDtype::F32,
                &[w_dim],
            )?;
            if has_b {
                require_header_tensor(
                    header,
                    &format!("{bp}.pre_attention_norm.biases"),
                    UzuDtype::F32,
                    &[w_dim],
                )?;
            }
            total += b_mult * w_dim * 4;
            total += validate_q4g32_linear_bytes(
                header,
                &format!("{bp}.qkv_projection"),
                3 * w_dim,
                w_dim,
                false,
            )?;
            total += validate_q4g32_linear_bytes(
                header,
                &format!("{bp}.out_projection"),
                w_dim,
                w_dim,
                false,
            )?;
            require_header_tensor(
                header,
                &format!("{bp}.pre_mlp_norm.scales"),
                UzuDtype::F32,
                &[w_dim],
            )?;
            if has_b {
                require_header_tensor(
                    header,
                    &format!("{bp}.pre_mlp_norm.biases"),
                    UzuDtype::F32,
                    &[w_dim],
                )?;
            }
            total += b_mult * w_dim * 4;
            total += validate_q4g32_linear_bytes(
                header,
                &format!("{bp}.mlp.up_projection"),
                2 * w.hidden_dim,
                w_dim,
                true,
            )?;
            total += validate_q4g32_linear_bytes(
                header,
                &format!("{bp}.mlp.down_projection"),
                w_dim,
                w.hidden_dim,
                true,
            )?;
        }
        require_header_tensor(header, "weaver.output_norm.scales", UzuDtype::F32, &[w_dim])?;
        if has_b {
            require_header_tensor(header, "weaver.output_norm.biases", UzuDtype::F32, &[w_dim])?;
        }
        total += b_mult * w_dim * 4;
        total += validate_q4g32_linear_bytes(
            header,
            "weaver.query_projection",
            w.target_model_dim,
            w_dim,
            false,
        )?;
        total += ((w_dim / w.num_heads) / 2) * 4;
    }

    Ok(total)
}

fn read_tensor_bytes(
    file: &mut File,
    payload_offset: usize,
    header: &UzuHeader,
    name: &str,
) -> Result<Vec<u8>, DrafterError> {
    let t = header
        .tensors
        .get(name)
        .ok_or_else(|| DrafterError::MissingTensor {
            name: name.to_string(),
        })?;
    let len = t.offsets[1].saturating_sub(t.offsets[0]);
    let start = (payload_offset + t.offsets[0]) as u64;
    file.seek(SeekFrom::Start(start)).map_err(|source| {
        DrafterError::Ledger(LedgerError::Io {
            path: PathBuf::from(name),
            source,
        })
    })?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf).map_err(|source| {
        DrafterError::Ledger(LedgerError::Io {
            path: PathBuf::from(name),
            source,
        })
    })?;
    Ok(buf)
}

fn load_f32_vec_buffer(
    device: &Device,
    file: &mut File,
    payload_offset: usize,
    header: &UzuHeader,
    name: &str,
    expected_len: usize,
) -> Result<Buffer, DrafterError> {
    require_header_tensor(header, name, UzuDtype::F32, &[expected_len])?;
    let bytes = read_tensor_bytes(file, payload_offset, header, name)?;
    Ok(device.buffer_from_bytes(&bytes)?)
}

fn load_f32_as_bf16_buffer(
    device: &Device,
    file: &mut File,
    payload_offset: usize,
    header: &UzuHeader,
    name: &str,
    expected_len: usize,
) -> Result<Buffer, DrafterError> {
    require_header_tensor(header, name, UzuDtype::F32, &[expected_len])?;
    let bytes = read_tensor_bytes(file, payload_offset, header, name)?;
    let mut bf16_bytes = Vec::with_capacity(expected_len * 2);
    for c in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*c);
        bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    Ok(device.buffer_from_bytes(&bf16_bytes)?)
}

fn load_conv_base_buffer(
    device: &Device,
    file: &mut File,
    payload_offset: usize,
    header: &UzuHeader,
    prefix: &str,
    hidden: usize,
    taps: usize,
) -> Result<Buffer, DrafterError> {
    let pre = read_tensor_bytes(
        file,
        payload_offset,
        header,
        &format!("{prefix}.pre_conv.weights"),
    )?;
    let post = read_tensor_bytes(
        file,
        payload_offset,
        header,
        &format!("{prefix}.post_conv.weights"),
    )?;
    let packed = pack_conv_base_from_uzu(&pre, &post, hidden, taps, prefix)?;
    Ok(device.buffer_from_bytes(&packed)?)
}

fn swap_halves_in_place(buf: &mut [u8]) {
    let half = buf.len() / 2;
    let (left, right) = buf.split_at_mut(half);
    left.swap_with_slice(right);
}

#[allow(clippy::too_many_arguments)]
fn load_q4g32_linear(
    device: &Device,
    file: &mut File,
    payload_offset: usize,
    header: &UzuHeader,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    has_bias: bool,
    swap_up_gate_halves: bool,
    repack_to_mxu: bool,
) -> Result<UzuLinear, DrafterError> {
    let groups = in_features / 32;
    let zp_row_bytes = out_features.div_ceil(2);

    let mut packed_bytes = read_tensor_bytes(
        file,
        payload_offset,
        header,
        &format!("{prefix}.weights.quantized.weights"),
    )?;
    let scales_raw = read_tensor_bytes(
        file,
        payload_offset,
        header,
        &format!("{prefix}.weights.quantized.scales"),
    )?;
    let zps_raw = read_tensor_bytes(
        file,
        payload_offset,
        header,
        &format!("{prefix}.weights.quantized.zero_points"),
    )?;

    let mut scales_rm = vec![0u8; out_features * groups * 2];
    let mut biases_rm = vec![0u8; out_features * groups * 2];
    let mut zps_rm = vec![0u8; out_features * groups];
    for g in 0..groups {
        let s_row = &scales_raw[g * out_features * 2..(g + 1) * out_features * 2];
        let z_row = &zps_raw[g * zp_row_bytes..(g + 1) * zp_row_bytes];
        for r in 0..out_features {
            let s_bits = u16::from_le_bytes([s_row[r * 2], s_row[r * 2 + 1]]);
            let s_f32 = bf16_to_f32(s_bits);
            let zp_byte = z_row[r / 2];
            let zp_u8 = (zp_byte >> (4 * (r & 1))) & 0x0f;
            let zp = zp_u8 as f32;
            let b_bits = f32_to_bf16_rne(-s_f32 * zp);
            let idx = r * groups + g;
            let dst = idx * 2;
            scales_rm[dst..dst + 2].copy_from_slice(&s_bits.to_le_bytes());
            biases_rm[dst..dst + 2].copy_from_slice(&b_bits.to_le_bytes());
            zps_rm[idx] = zp_u8;
        }
    }

    if swap_up_gate_halves {
        swap_halves_in_place(&mut packed_bytes);
        swap_halves_in_place(&mut scales_rm);
        swap_halves_in_place(&mut biases_rm);
        swap_halves_in_place(&mut zps_rm);
    }

    let in_signs_name = format!("{prefix}.weights.incoherence_signs.input_signs");
    let in_signs = if header.tensors.contains_key(&in_signs_name) {
        let raw = read_tensor_bytes(file, payload_offset, header, &in_signs_name)?;
        let words = pack_fwht32_signs_i32(&raw, in_features, &in_signs_name)?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Some(device.buffer_from_bytes(&bytes)?)
    } else {
        None
    };

    let out_signs_name = format!("{prefix}.weights.incoherence_signs.output_signs");
    let out_signs = if header.tensors.contains_key(&out_signs_name) {
        let raw = read_tensor_bytes(file, payload_offset, header, &out_signs_name)?;
        let mut words = pack_fwht32_signs_i32(&raw, out_features, &out_signs_name)?;
        if swap_up_gate_halves {
            let half_w = words.len() / 2;
            let (l, r) = words.split_at_mut(half_w);
            l.swap_with_slice(r);
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Some(device.buffer_from_bytes(&bytes)?)
    } else {
        None
    };

    let linear_bias = if has_bias {
        let mut raw = read_tensor_bytes(file, payload_offset, header, &format!("{prefix}.biases"))?;
        if swap_up_gate_halves {
            swap_halves_in_place(&mut raw);
        }
        Some(device.buffer_from_bytes(&raw)?)
    } else {
        None
    };

    let packed_buf = device.buffer_from_bytes(&packed_bytes)?;
    let scales_buf = device.buffer_from_bytes(&scales_rm)?;

    let storage = if repack_to_mxu {
        let zp_buf = device.buffer_from_bytes(&zps_rm)?;
        let mxu = repack_q4_zp_slices_to_mxu(
            device,
            in_features,
            MxuGroupSize::G32,
            &[(out_features, &packed_buf, &scales_buf, &zp_buf)],
        )?;
        UzuWeightStorage::Mxu(mxu)
    } else {
        let biases_buf = device.buffer_from_bytes(&biases_rm)?;
        UzuWeightStorage::Raw {
            packed: packed_buf,
            scales: scales_buf,
            biases: biases_buf,
        }
    };

    Ok(UzuLinear {
        storage,
        in_signs,
        out_signs,
        linear_bias,
        out_features,
        in_features,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_base_reverses_uzu_tap_order_per_channel() {
        // 2 channels, 2 taps: pre_conv[c=0] = [tap_old=10, tap_new=20], pre_conv[c=1] = [30, 40].
        let pre: Vec<u8> = [10u16, 20, 30, 40]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let post: Vec<u8> = [50u16, 60, 70, 80]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let packed = pack_conv_base_from_uzu(&pre, &post, 2, 2, "test_conv").unwrap();
        let words: Vec<u16> = packed
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        // Expect `[stage0_tap0 (newest): [20, 40], stage0_tap1 (oldest): [10, 30], stage1_tap0: [60, 80], stage1_tap1: [50, 70]]`.
        assert_eq!(words, vec![20, 40, 10, 30, 60, 80, 50, 70]);
    }

    #[test]
    fn linearize_weaver_tree_prunes_by_cumulative_logprob_and_emits_dfs_order() {
        let tree_slots = 4usize;
        let frontier_slots = 4usize;
        let mut packed_tree = vec![0u32; 6 * tree_slots];
        for s in 0..tree_slots {
            packed_tree[tree_slots + s] = u32::MAX;
        }
        // Slot 0: root token 100
        packed_tree[0] = 100;
        packed_tree[5 * tree_slots] = 1;
        // Slot 1: child of 0, token 101, edge_lp = -0.2
        packed_tree[1] = 101;
        packed_tree[tree_slots + 1] = 0;
        packed_tree[2 * tree_slots + 1] = 1;
        packed_tree[4 * tree_slots + 1] = (-0.2f32).to_bits();
        packed_tree[5 * tree_slots + 1] = 1;
        // Slot 2: child of 0, token 102, edge_lp = -0.5
        packed_tree[2] = 102;
        packed_tree[tree_slots + 2] = 0;
        packed_tree[2 * tree_slots + 2] = 1;
        packed_tree[4 * tree_slots + 2] = (-0.5f32).to_bits();
        packed_tree[5 * tree_slots + 2] = 1;

        let mut frontier = vec![0u32; 7 * frontier_slots];
        // Frontier 0: child of slot 1, token 201, edge_lp = -0.1 (cum = -0.3)
        frontier[0] = 201;
        frontier[frontier_slots] = 1;
        frontier[2 * frontier_slots] = 2;
        frontier[4 * frontier_slots] = (-0.1f32).to_bits();
        frontier[6 * frontier_slots] = 1;
        // Frontier 1: child of slot 2, token 202, edge_lp = -2.0 (cum = -2.5, pruned at budget=4!)
        frontier[1] = 202;
        frontier[frontier_slots + 1] = 2;
        frontier[2 * frontier_slots + 1] = 2;
        frontier[4 * frontier_slots + 1] = (-2.0f32).to_bits();
        frontier[6 * frontier_slots + 1] = 1;

        let tree =
            linearize_weaver_tree(&packed_tree, &frontier, tree_slots, frontier_slots, 4).unwrap();
        // Kept: root(100), slot1(101, -0.2), frontier0(201, -0.3), slot2(102, -0.5).
        // DFS preorder from root: 100 -> 101 -> 201 -> 102!
        assert_eq!(tree.tokens, vec![100, 101, 201, 102]);
        assert_eq!(tree.parent, vec![-1, 0, 1, 0]);
        assert_eq!(tree.depths, vec![0, 1, 2, 1]);
    }

    #[test]
    fn gpu_top_k_pool_and_q4g32_fwht_matmul_match_cpu_reference() {
        let Ok(device) = Device::open(crate::model::STANDALONE_DRAFTER_KERNELS) else {
            return;
        };
        // 1. Exact top-512 over 4096 logits with ties!
        let rows = 2usize;
        let vocab = 4096usize;
        let pool = 512usize;
        let mut logits = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            for i in 0..vocab {
                // Deliberate duplicates mod 1024 to exercise deterministic tie-breaking!
                logits[r * vocab + i] = (((i * 73 + r * 19) % 1024) as f32) * 0.05 - 10.0;
            }
        }
        let logits_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let logits_buf = device.buffer_from_bytes(&logits_bytes).unwrap();
        let ids_buf = device.buffer(rows * pool * 4).unwrap();
        let scores_buf = device.buffer(rows * pool * 4).unwrap();
        let enc = device.encode().unwrap();
        metal::dflash::encode_top_k_pool(
            &enc,
            rows,
            vocab,
            pool,
            &logits_buf,
            &ids_buf,
            &scores_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_ids = ids_buf.read_u32().unwrap();
        let got_scores = scores_buf.read_f32().unwrap();
        for r in 0..rows {
            let mut order: Vec<(f32, u32)> = (0..vocab)
                .map(|i| (logits[r * vocab + i], i as u32))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for k in 0..pool {
                assert_eq!(
                    got_ids[r * pool + k],
                    order[k].1,
                    "top_k_pool id mismatch at row={r}, k={k}"
                );
                assert!(
                    (got_scores[r * pool + k] - order[k].0).abs() <= 1e-6,
                    "top_k_pool score mismatch at row={r}, k={k}"
                );
            }
        }

        // 1b. 2-stage parallel `encode_top_k_pool_with_workspace` over `vocab = 32768, pool = 512` with ties!
        let rows2 = 3usize;
        let vocab2 = 32_768usize;
        let pool2 = 512usize;
        let mut logits2 = vec![0.0f32; rows2 * vocab2];
        for r in 0..rows2 {
            for i in 0..vocab2 {
                logits2[r * vocab2 + i] = (((i * 97 + r * 31) % 2048) as f32) * 0.025 - 20.0;
            }
        }
        let logits2_bytes: Vec<u8> = logits2.iter().flat_map(|v| v.to_le_bytes()).collect();
        let logits2_buf = device.buffer_from_bytes(&logits2_bytes).unwrap();
        let ws2_buf = device.buffer(rows2 * 4 * pool2 * 8).unwrap();
        let ids2_buf = device.buffer(rows2 * pool2 * 4).unwrap();
        let scores2_buf = device.buffer(rows2 * pool2 * 4).unwrap();
        let enc2 = device.encode().unwrap();
        encode_top_k_pool_with_workspace(
            &enc2,
            rows2,
            vocab2,
            pool2,
            &logits2_buf,
            Some(&ws2_buf),
            &ids2_buf,
            &scores2_buf,
        )
        .unwrap();
        enc2.finish().unwrap();
        let got_ids2 = ids2_buf.read_u32().unwrap();
        let got_scores2 = scores2_buf.read_f32().unwrap();
        for r in 0..rows2 {
            let mut order: Vec<(f32, u32)> = (0..vocab2)
                .map(|i| (logits2[r * vocab2 + i], i as u32))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for k in 0..pool2 {
                assert_eq!(
                    got_ids2[r * pool2 + k],
                    order[k].1,
                    "2-stage top_k_pool id mismatch at row={r}, k={k}"
                );
                assert!(
                    (got_scores2[r * pool2 + k] - order[k].0).abs() <= 1e-6,
                    "2-stage top_k_pool score mismatch at row={r}, k={k}"
                );
            }
        }

        // 2. `dflash_q4g32_fwht_matmul` vs CPU reference (`[5, 64] x [64, 64]` + `fwht32_in` + `fwht32_out` + `bias`).
        let m = 5usize;
        let n = 64usize;
        let k_dim = 64usize;
        let mut x = vec![0.0f32; m * k_dim];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin();
        }
        let in_signs = [0xA5A5_5A5Au32, 0x3C3C_C3C3u32];
        let out_signs = [0x0F0F_F0F0u32, 0x5555_AAAAu32];
        let mut packed = vec![0u32; n * (k_dim / 8)];
        let mut scales = vec![0u16; n * (k_dim / 32)];
        let mut biases = vec![0u16; n * (k_dim / 32)];
        let mut w_deq = vec![0.0f32; n * k_dim];
        for r in 0..n {
            for g in 0..(k_dim / 32) {
                let s_bits = f32_to_bf16_rne(0.05 + 0.001 * (r as f32));
                let b_bits = f32_to_bf16_rne(-0.35);
                scales[r * 2 + g] = s_bits;
                biases[r * 2 + g] = b_bits;
                let s = bf16_to_f32(s_bits);
                let b = bf16_to_f32(b_bits);
                for sub in 0..32 {
                    let col = g * 32 + sub;
                    let q = ((r * 7 + col * 3) % 16) as u32;
                    packed[r * 8 + col / 8] |= q << ((col % 8) * 4);
                    w_deq[r * k_dim + col] = (q as f32) * s + b;
                }
            }
        }
        let lin_bias_bf16: Vec<u16> = (0..n)
            .map(|c| f32_to_bf16_rne((c as f32) * 0.02 - 0.5))
            .collect();

        let fwht32 = |blk: &mut [f32]| {
            let mut len = 1usize;
            while len < 32 {
                for i in (0..32).step_by(len * 2) {
                    for j in 0..len {
                        let u = blk[i + j];
                        let v = blk[i + j + len];
                        blk[i + j] = u + v;
                        blk[i + j + len] = u - v;
                    }
                }
                len <<= 1;
            }
            let sc = 1.0f32 / 32.0f32.sqrt();
            for v in blk.iter_mut() {
                *v *= sc;
            }
        };

        let mut x_rot = x.clone();
        for r in 0..m {
            for b in 0..2 {
                let sl = &mut x_rot[r * k_dim + b * 32..r * k_dim + (b + 1) * 32];
                for (lane, v) in sl.iter_mut().enumerate() {
                    if ((in_signs[b] >> lane) & 1) != 0 {
                        *v = -*v;
                    }
                }
                fwht32(sl);
            }
        }
        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f32;
                for col in 0..k_dim {
                    sum += x_rot[r * k_dim + col] * w_deq[c * k_dim + col];
                }
                expected[r * n + c] = sum;
            }
            for b in 0..2 {
                let sl = &mut expected[r * n + b * 32..r * n + (b + 1) * 32];
                fwht32(sl);
                for (lane, v) in sl.iter_mut().enumerate() {
                    if ((out_signs[b] >> lane) & 1) != 0 {
                        *v = -*v;
                    }
                }
            }
            for c in 0..n {
                expected[r * n + c] += bf16_to_f32(lin_bias_bf16[c]);
            }
        }

        let to_u8_f32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let to_u8_u32 = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let to_u8_u16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let x_b = device.buffer_from_bytes(&to_u8_f32(&x)).unwrap();
        let p_b = device.buffer_from_bytes(&to_u8_u32(&packed)).unwrap();
        let s_b = device.buffer_from_bytes(&to_u8_u16(&scales)).unwrap();
        let bi_b = device.buffer_from_bytes(&to_u8_u16(&biases)).unwrap();
        let ins_b = device.buffer_from_bytes(&to_u8_u32(&in_signs)).unwrap();
        let outs_b = device.buffer_from_bytes(&to_u8_u32(&out_signs)).unwrap();
        let lb_b = device
            .buffer_from_bytes(&to_u8_u16(&lin_bias_bf16))
            .unwrap();
        let out_b = device.buffer(m * n * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_q4g32_fwht_matmul(
            &enc,
            m,
            n,
            k_dim,
            n,
            &x_b,
            &p_b,
            &s_b,
            &bi_b,
            Some(&ins_b),
            Some(&outs_b),
            Some(&lb_b),
            false,
            &out_b,
            0,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_b.read_f32().unwrap();
        for i in 0..(m * n) {
            let diff = (got[i] - expected[i]).abs();
            assert!(
                diff <= 1e-4,
                "q4g32_fwht_matmul mismatch at {i}: got {}, want {}, diff={diff}",
                got[i],
                expected[i]
            );
        }
    }

    #[test]
    fn opens_local_uzu_speculator_checkpoint_and_matches_planned_bytes_if_present() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let spec_dir =
            PathBuf::from(home).join(".cache/genie-bench/models/qwen3.8-27b/uzu/speculator");
        if !spec_dir.is_dir() {
            return;
        }
        assert!(is_uzu_speculator_dir(&spec_dir));
        let mut drafter = crate::Drafter::open(&spec_dir).expect("open uzu speculator");
        assert!(drafter.is_uzu_speculator());
        let geom = drafter.geometry();
        assert_eq!(geom.block_size, 16);
        assert_eq!(geom.layers, 5);
        assert_eq!(geom.hidden, 5120);
        assert_eq!(geom.target_layer_ids, vec![5, 19, 33, 47, 61, 63]);
        assert!(geom.has_weaver_anchor);

        let planned = drafter.planned_resident_bytes().unwrap();
        if let Ok(device) = Device::open(crate::model::STANDALONE_DRAFTER_KERNELS) {
            drafter
                .upload(&device)
                .expect("upload uzu speculator to GPU");
            assert!(drafter.is_loaded());
            let scratch = drafter.new_scratch(&device).unwrap();
            let context = drafter.new_context(&device).unwrap();
            let actual = drafter.resident_weight_bytes()
                + scratch.resident_bytes()
                + context.resident_bytes(&geom);
            assert_eq!(
                planned, actual,
                "planned_resident_bytes ({planned}) must equal allocated own_bytes ({actual})"
            );
        }
    }
}
