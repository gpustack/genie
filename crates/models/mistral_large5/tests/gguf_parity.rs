#![forbid(unsafe_code)]

//! Synthetic TDD parity and negative-control test suite for `nemochonk`
//! (`NemoChonk-Nano-95B`) GGUF v3 backbone and lazy `pixtral` `mmproj`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use blocks::gguf::GgmlType;
use metal::kv_pool::KvFormat;
use mistral_large5::{
    compare_logits, f32_slice_to_bytes, f32_to_bf16_rne, f32_to_f16_rne,
    is_mistral_large5_gguf_path, prepare_pixtral_image, vision_forward_cpu,
    vision_forward_cpu_with_rope_layout, ChatContent, ChatMessage, ChatRole, ChatToolCall,
    ContentPart, ExpertResidencyPolicy, FfnLayerType, LogitMode, MistralLarge5BlockReadoutPlan,
    MistralLarge5ChatTemplate, MistralLarge5Config, MistralLarge5CpuModel,
    MistralLarge5GgmlVocabWeight, MistralLarge5GgufTokenizer, MistralLarge5GgufWeights,
    MistralLarge5LayerType, MistralLarge5Model, MistralLarge5RuntimeOptions,
    MistralLarge5SessionSnapshot, MistralLarge5VisionEncoder, PixtralImageInput, PixtralRopeLayout,
    PixtralVisionBlockCpuWeights, PixtralVisionCpuWeights, RenderOptions, VisionInjection,
    NEMOCHONK_GGUF_ARCHITECTURE,
};
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Minimal GGUF v3 Binary Writer + Deterministic Quantizers
// ---------------------------------------------------------------------------

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
const GGUF_VERSION: u32 = 3;
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

enum GgufMetaVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    F32Array(Vec<f32>),
    StrArray(Vec<String>),
}

struct GgufTensorEntry {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

struct GgufWriter {
    kv: Vec<(String, GgufMetaVal)>,
    tensors: Vec<GgufTensorEntry>,
}

impl GgufWriter {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn add_u32(&mut self, k: impl Into<String>, v: u32) {
        self.kv.push((k.into(), GgufMetaVal::U32(v)));
    }

    fn add_f32(&mut self, k: impl Into<String>, v: f32) {
        self.kv.push((k.into(), GgufMetaVal::F32(v)));
    }

    fn add_bool(&mut self, k: impl Into<String>, v: bool) {
        self.kv.push((k.into(), GgufMetaVal::Bool(v)));
    }

    fn add_str(&mut self, k: impl Into<String>, v: impl Into<String>) {
        self.kv.push((k.into(), GgufMetaVal::Str(v.into())));
    }

    fn add_u32_array(&mut self, k: impl Into<String>, v: Vec<u32>) {
        self.kv.push((k.into(), GgufMetaVal::U32Array(v)));
    }

    fn add_i32_array(&mut self, k: impl Into<String>, v: Vec<i32>) {
        self.kv.push((k.into(), GgufMetaVal::I32Array(v)));
    }

    fn add_f32_array(&mut self, k: impl Into<String>, v: Vec<f32>) {
        self.kv.push((k.into(), GgufMetaVal::F32Array(v)));
    }

    fn add_str_array(&mut self, k: impl Into<String>, v: Vec<String>) {
        self.kv.push((k.into(), GgufMetaVal::StrArray(v)));
    }

    fn add_tensor(&mut self, name: impl Into<String>, dims: &[u64], ty: GgmlType, data: Vec<u8>) {
        self.tensors.push(GgufTensorEntry {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type: ty,
            data,
        });
    }

    fn write_to_file(&self, path: &Path) {
        let mut buf = Vec::new();
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (k, v) in &self.kv {
            write_str(&mut buf, k);
            match v {
                GgufMetaVal::U32(x) => {
                    buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                GgufMetaVal::F32(x) => {
                    buf.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                GgufMetaVal::Bool(x) => {
                    buf.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
                    buf.push(u8::from(*x));
                }
                GgufMetaVal::Str(s) => {
                    buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                    write_str(&mut buf, s);
                }
                GgufMetaVal::U32Array(arr) => {
                    buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufMetaVal::I32Array(arr) => {
                    buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufMetaVal::F32Array(arr) => {
                    buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufMetaVal::StrArray(arr) => {
                    buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                    buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        write_str(&mut buf, s);
                    }
                }
            }
        }

        let mut rel_offset = 0u64;
        for t in &self.tensors {
            write_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
            buf.extend_from_slice(&rel_offset.to_le_bytes());
            let padded = (t.data.len() as u64).div_ceil(GGUF_DEFAULT_ALIGNMENT as u64)
                * (GGUF_DEFAULT_ALIGNMENT as u64);
            rel_offset += padded;
        }

        while buf.len() % GGUF_DEFAULT_ALIGNMENT != 0 {
            buf.push(0);
        }
        for t in &self.tensors {
            buf.extend_from_slice(&t.data);
            while buf.len() % GGUF_DEFAULT_ALIGNMENT != 0 {
                buf.push(0);
            }
        }

        let mut f = File::create(path).expect("create GGUF file");
        f.write_all(&buf).expect("write GGUF bytes");
    }
}

/// Deterministic pseudo-random generator for reproducible synthetic weights.
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn encode_q8_0_bytes(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for block in vals.as_chunks::<32>().0 {
        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_rne(d).to_le_bytes());
        for &v in block {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Generate deterministic valid `IQ3_S` blocks (`110 B / 256 elems`).
fn gen_iq3_s_matrix(rng: &mut DetRng, elems: usize, scale: f32) -> Vec<u8> {
    assert_eq!(elems % 256, 0);
    let blocks = elems / 256;
    let mut out = Vec::with_capacity(blocks * 110);
    for _ in 0..blocks {
        let d = scale * (0.5 + ((rng.next_u64() & 0xFF) as f32) / 512.0);
        out.extend_from_slice(&f32_to_f16_rne(d).to_le_bytes());
        for _ in 0..64 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
        for _ in 0..8 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
        for _ in 0..32 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
        for _ in 0..4 {
            let lo = (rng.next_u64() & 0x03) as u8;
            let hi = (rng.next_u64() & 0x03) as u8;
            out.push(lo | (hi << 4));
        }
    }
    out
}

/// Generate deterministic valid `IQ3_XXS` blocks (`98 B / 256 elems`).
fn gen_iq3_xxs_matrix(rng: &mut DetRng, elems: usize, scale: f32) -> Vec<u8> {
    assert_eq!(elems % 256, 0);
    let blocks = elems / 256;
    let mut out = Vec::with_capacity(blocks * 98);
    for _ in 0..blocks {
        let d = scale * (0.5 + ((rng.next_u64() & 0xFF) as f32) / 512.0);
        out.extend_from_slice(&f32_to_f16_rne(d).to_le_bytes());
        for _ in 0..64 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
        for _ in 0..8 {
            let sc = (rng.next_u64() & 0x03) as u32;
            let s0 = (rng.next_u64() & 0x7F) as u32;
            let s1 = (rng.next_u64() & 0x7F) as u32;
            let s2 = (rng.next_u64() & 0x7F) as u32;
            let s3 = (rng.next_u64() & 0x7F) as u32;
            let word = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | (sc << 28);
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

/// Generate deterministic valid `IQ2_S` blocks (`82 B / 256 elems`).
fn gen_iq2_s_matrix(rng: &mut DetRng, elems: usize, scale: f32) -> Vec<u8> {
    assert_eq!(elems % 256, 0);
    let blocks = elems / 256;
    let mut out = Vec::with_capacity(blocks * 82);
    for _ in 0..blocks {
        let d = scale * (0.5 + ((rng.next_u64() & 0xFF) as f32) / 512.0);
        out.extend_from_slice(&f32_to_f16_rne(d).to_le_bytes());
        for _ in 0..64 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
        for _ in 0..8 {
            out.push((rng.next_u64() & 0xFF) as u8);
        }
        for _ in 0..8 {
            let lo = (rng.next_u64() & 0x03) as u8;
            let hi = (rng.next_u64() & 0x03) as u8;
            out.push(lo | (hi << 4));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Synthetic Miniature `nemochonk` Backbone Fixture (4 Layers, All 4 Signatures)
// ---------------------------------------------------------------------------

const MINI_HIDDEN: usize = 256;
const MINI_VOCAB: usize = 512;
const MINI_STREAMS: usize = 3;
const MINI_LAYERS: usize = 4; // L0: GDP+Dense, L1: GDP+None, L2: FullAttn+Moe, L3: GDP+Moe
const MINI_ATTN_HEADS: usize = 2;
const MINI_KV_HEADS: usize = 1;
const MINI_HEAD_DIM: usize = 256; // exercises real GPU `dsa_mqa_paged_hd256` & 5-wave concurrent!
const MINI_INDEX_HEADS: usize = 4;
const MINI_INDEX_HEAD_DIM: usize = 128;
const MINI_INDEX_TOPK: usize = 8;
const MINI_GDP_HEADS: usize = 2;
const MINI_GDP_DK: usize = 128;
const MINI_GDP_DV: usize = 64;
const MINI_GDP_STEPS: usize = 3;
const MINI_CONV_K: usize = 4;
const MINI_INTER: usize = 256;
const MINI_MOE_LATENT: usize = 256;
const MINI_MOE_INTER: usize = 256;
const MINI_EXPERTS: usize = 4;
const MINI_TOP_K: usize = 2;

const MINI_CHAT_TEMPLATE: &str = r#"{{- bos_token -}}
{%- for message in messages -%}
{%- if message.role == 'user' -%}
[INST]
{%- if message.content is string -%}{{ message.content }}
{%- else -%}
{%- for part in message.content -%}{% if part.type == 'image' %}[IMG]{% else %}{{ part.text }}{% endif %}{%- endfor -%}
{%- endif -%}
[/INST]
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content -%}[THINK]{{ message.reasoning_content }}[/THINK]{%- endif -%}
{%- if message.tool_calls -%}
{%- set ns = namespace(calls=message.tool_calls) -%}
{%- set ids = ns.calls | map(attribute='id') | list -%}
{%- for call in message.tool_calls -%}[TOOL_CALLS]{{ call.function.name }}[ARGS]{{ call.function.arguments }}[ID]{{ ids[loop.index0] }}{%- endfor -%}
{%- else -%}{{ message.content }}{%- endif -%}
{{- eos_token -}}
{%- elif message.role == 'tool' -%}
[TOOL_RESULTS]{{ message.content }}[/TOOL_RESULTS]
{%- endif -%}
{%- endfor -%}"#;

#[derive(Clone, Copy)]
struct SyntheticBackboneOpts {
    dense_type: GgmlType,
    rope_dim_override: u32,
    zero_center_norm: bool,
    non_diag_hc_mix: bool,
    positive_ssm_a: bool,
    flip_output_bit: bool,
    mtp_only: bool,
}

impl Default for SyntheticBackboneOpts {
    fn default() -> Self {
        Self {
            dense_type: GgmlType::Q8_0,
            rope_dim_override: 0,
            zero_center_norm: false,
            non_diag_hc_mix: false,
            positive_ssm_a: false,
            flip_output_bit: false,
            mtp_only: false,
        }
    }
}

fn encode_dense_2d(
    rng: &mut DetRng,
    out_f: usize,
    in_f: usize,
    scale: f32,
    ty: GgmlType,
) -> Vec<u8> {
    let vals = rng.vec_f32(out_f * in_f, scale);
    match ty {
        GgmlType::Q8_0 => encode_q8_0_bytes(&vals),
        GgmlType::Bf16 => encode_bf16_bytes(&vals),
        GgmlType::F32 => f32_slice_to_bytes(&vals),
        other => panic!("unexpected synthetic dense type {other:?}"),
    }
}

fn write_synthetic_nemochonk_gguf(path: &Path, opts: SyntheticBackboneOpts) {
    let mut w = GgufWriter::new();
    let mut rng = DetRng::new(0x5EED_C0DE_0007);

    w.add_str("general.architecture", NEMOCHONK_GGUF_ARCHITECTURE);
    w.add_str("general.name", "NemoChonk-Nano-Mini-Test");
    w.add_u32("nemochonk.context_length", 4096);
    w.add_u32("nemochonk.embedding_length", MINI_HIDDEN as u32);
    w.add_u32("nemochonk.block_count", MINI_LAYERS as u32);
    w.add_u32("nemochonk.num_residual_streams", MINI_STREAMS as u32);
    w.add_u32("nemochonk.attention.head_count", MINI_ATTN_HEADS as u32);
    w.add_u32_array(
        "nemochonk.attention.head_count_kv",
        vec![0, 0, MINI_KV_HEADS as u32, 0],
    );
    w.add_u32("nemochonk.attention.key_length", MINI_HEAD_DIM as u32);
    w.add_u32("nemochonk.attention.value_length", MINI_HEAD_DIM as u32);
    w.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    // Live unused metadata that MUST be ignored cleanly:
    w.add_f32("nemochonk.rope.freq_base", 1_000_000.0);
    w.add_u32("nemochonk.rope.dimension_count", opts.rope_dim_override);
    w.add_u32("nemochonk.attention.index_topk", MINI_INDEX_TOPK as u32);
    w.add_u32("nemochonk.attention.index_n_heads", MINI_INDEX_HEADS as u32);
    w.add_u32(
        "nemochonk.attention.index_head_dim",
        MINI_INDEX_HEAD_DIM as u32,
    );
    w.add_f32("nemochonk.attention.indexer_norm_eps", 1e-6);
    w.add_u32("nemochonk.ssm.conv_kernel", MINI_CONV_K as u32);
    w.add_u32("nemochonk.ssm.state_size", MINI_GDP_DK as u32);
    w.add_u32("nemochonk.ssm.group_count", MINI_GDP_HEADS as u32);
    w.add_u32("nemochonk.ssm.time_step_rank", MINI_GDP_HEADS as u32);
    w.add_u32(
        "nemochonk.ssm.inner_size",
        (MINI_GDP_HEADS * MINI_GDP_DV) as u32,
    );
    w.add_u32_array(
        "nemochonk.feed_forward_length",
        vec![MINI_INTER as u32, 0, 0, 0],
    );
    w.add_u32("nemochonk.expert_count", MINI_EXPERTS as u32);
    w.add_u32("nemochonk.expert_used_count", MINI_TOP_K as u32);
    w.add_u32("nemochonk.moe_latent_size", MINI_MOE_LATENT as u32);
    w.add_u32_array(
        "nemochonk.expert_feed_forward_length",
        vec![0, 0, MINI_MOE_INTER as u32, MINI_MOE_INTER as u32],
    );
    w.add_u32("nemochonk.expert_shared_count", 1);
    w.add_f32("nemochonk.expert_weights_scale", 3.16);
    w.add_bool("nemochonk.expert_weights_norm", true);
    w.add_f32("nemochonk.activation_tanh_clamp_scale", 16.0);
    w.add_u32("nemochonk.leading_dense_block_count", 1);

    // Tekken-num3 tokenizer metadata + NemoChonk Jinja chat template.
    let mut tokens = Vec::with_capacity(MINI_VOCAB);
    let mut token_types = Vec::with_capacity(MINI_VOCAB);
    let specials = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[THINK]",
        "[IMG]",
        "<pad>",
        "[IMG_BREAK]",
        "[IMG_END]",
        "[/THINK]",
    ];
    for (i, s) in specials.iter().enumerate() {
        tokens.push((*s).to_string());
        token_types.push(if i == 0 { 2i32 } else { 3i32 });
    }
    // Printable ASCII bytes so tekken-num3 encodes arbitrary ASCII text cleanly!
    for b in 0u8..=255u8 {
        if tokens.len() >= MINI_VOCAB {
            break;
        }
        let s = if b.is_ascii_graphic() || b == b' ' {
            (b as char).to_string()
        } else {
            format!("<0x{b:02X}>")
        };
        if !tokens.contains(&s) {
            tokens.push(s);
            token_types.push(1i32);
        }
    }
    let extra_words = ["hello", "world", "nemochonk", "pixtral", "get_weather"];
    for wd in extra_words {
        if tokens.len() < MINI_VOCAB {
            tokens.push(wd.to_string());
            token_types.push(1i32);
        }
    }
    while tokens.len() < MINI_VOCAB {
        let idx = tokens.len();
        tokens.push(format!("tok_{idx}"));
        token_types.push(1i32);
    }
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str("tokenizer.ggml.pre", "tekken-num3");
    w.add_str_array("tokenizer.ggml.tokens", tokens);
    w.add_i32_array("tokenizer.ggml.token_type", token_types);
    w.add_str_array("tokenizer.ggml.merges", Vec::new());
    w.add_u32("tokenizer.ggml.bos_token_id", 1);
    w.add_u32("tokenizer.ggml.eos_token_id", 2);
    w.add_u32("tokenizer.ggml.padding_token_id", 11);
    w.add_str("tokenizer.chat_template", MINI_CHAT_TEMPLATE);

    if opts.mtp_only {
        // Standalone MTP drafter GGUF (ONLY `mtp.*` tensors, no `blk.*`).
        let vals = rng.vec_f32(MINI_HIDDEN, 1.0);
        w.add_tensor(
            "mtp.norm_e.weight",
            &[MINI_HIDDEN as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&vals),
        );
        w.write_to_file(path);
        return;
    }

    let make_norm = |rng: &mut DetRng, len: usize, force_zero: bool| -> Vec<f32> {
        if force_zero {
            rng.vec_f32(len, 0.01)
        } else {
            (0..len).map(|_| 1.0 + rng.next_f32(0.15)).collect()
        }
    };

    // Top-level tensors (`4` tensors).
    w.add_tensor(
        "token_embd.weight",
        &[MINI_HIDDEN as u64, MINI_VOCAB as u64],
        opts.dense_type,
        encode_dense_2d(&mut rng, MINI_VOCAB, MINI_HIDDEN, 0.08, opts.dense_type),
    );
    w.add_tensor(
        "hc_head_read.weight",
        &[MINI_STREAMS as u64],
        GgmlType::F32,
        f32_slice_to_bytes(&[0.35, 0.45, 0.20]),
    );
    w.add_tensor(
        "output_norm.weight",
        &[MINI_HIDDEN as u64],
        GgmlType::F32,
        f32_slice_to_bytes(&make_norm(&mut rng, MINI_HIDDEN, opts.zero_center_norm)),
    );
    let mut output_bytes =
        encode_dense_2d(&mut rng, MINI_VOCAB, MINI_HIDDEN, 0.06, opts.dense_type);
    if opts.flip_output_bit {
        let last = output_bytes.len() - 1;
        output_bytes[last] ^= 0x01;
    }
    w.add_tensor(
        "output.weight",
        &[MINI_HIDDEN as u64, MINI_VOCAB as u64],
        opts.dense_type,
        output_bytes,
    );

    let q_dim_gdp = MINI_GDP_HEADS * MINI_GDP_DK;
    let k_dim_gdp = MINI_GDP_HEADS * MINI_GDP_STEPS * MINI_GDP_DK;
    let v_dim_gdp = MINI_GDP_HEADS * MINI_GDP_STEPS * MINI_GDP_DV;
    let gate_dim_gdp = MINI_GDP_HEADS * MINI_GDP_DV;
    let beta_dim_gdp = MINI_GDP_HEADS * MINI_GDP_STEPS;
    let conv_ch = q_dim_gdp + k_dim_gdp + v_dim_gdp;
    let full_q_dim = MINI_ATTN_HEADS * MINI_HEAD_DIM;
    let full_kv_dim = MINI_KV_HEADS * MINI_HEAD_DIM;

    for l in 0..MINI_LAYERS {
        let p = format!("blk.{l}.");
        w.add_tensor(
            format!("{p}attn_norm.weight"),
            &[MINI_HIDDEN as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&make_norm(
                &mut rng,
                MINI_HIDDEN,
                opts.zero_center_norm && l == 0,
            )),
        );
        w.add_tensor(
            format!("{p}hc_attn_read.weight"),
            &[MINI_STREAMS as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&[0.25, 0.55, 0.20]),
        );
        // Include exact boundary `0.0` & `1.0` on L0 to verify saturation inversion (`+-104.0`).
        let attn_write = if l == 0 {
            vec![0.0f32, 0.5, 1.0]
        } else {
            vec![0.3, 0.6, 0.4]
        };
        w.add_tensor(
            format!("{p}hc_attn_write.weight"),
            &[MINI_STREAMS as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&attn_write),
        );
        let mut attn_mix = if l == 0 {
            vec![0.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 1.0]
        } else {
            vec![0.92, 0.0, 0.0, 0.0, 0.88, 0.0, 0.0, 0.0, 0.95]
        };
        if opts.non_diag_hc_mix && l == 0 {
            attn_mix[1] = 0.05;
        }
        w.add_tensor(
            format!("{p}hc_attn_mix.weight"),
            &[MINI_STREAMS as u64, MINI_STREAMS as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&attn_mix),
        );

        let is_full = l == 2;
        if !is_full {
            w.add_tensor(
                format!("{p}attn_q.weight"),
                &[MINI_HIDDEN as u64, q_dim_gdp as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, q_dim_gdp, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_k.weight"),
                &[MINI_HIDDEN as u64, k_dim_gdp as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, k_dim_gdp, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_v.weight"),
                &[MINI_HIDDEN as u64, v_dim_gdp as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, v_dim_gdp, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_gate.weight"),
                &[MINI_HIDDEN as u64, gate_dim_gdp as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, gate_dim_gdp, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_output.weight"),
                &[gate_dim_gdp as u64, MINI_HIDDEN as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, MINI_HIDDEN, gate_dim_gdp, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}ssm_alpha.weight"),
                &[MINI_HIDDEN as u64, MINI_GDP_HEADS as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, MINI_GDP_HEADS, MINI_HIDDEN, 0.05, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}ssm_beta.weight"),
                &[MINI_HIDDEN as u64, beta_dim_gdp as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, beta_dim_gdp, MINI_HIDDEN, 0.05, opts.dense_type),
            );
            let conv_vals = rng.vec_f32(conv_ch * MINI_CONV_K, 0.2);
            w.add_tensor(
                format!("{p}ssm_conv1d.weight"),
                &[MINI_CONV_K as u64, conv_ch as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&conv_vals),
            );
            let ssm_a = if opts.positive_ssm_a && l == 0 {
                vec![0.5f32; MINI_GDP_HEADS]
            } else {
                vec![-0.45f32, -0.72f32]
            };
            w.add_tensor(
                format!("{p}ssm_a.weight"),
                &[MINI_GDP_HEADS as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&ssm_a),
            );
            w.add_tensor(
                format!("{p}ssm_dt.bias"),
                &[MINI_GDP_HEADS as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&[0.12f32, -0.08f32]),
            );
            w.add_tensor(
                format!("{p}ssm_norm.weight"),
                &[gate_dim_gdp as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&make_norm(&mut rng, gate_dim_gdp, false)),
            );
        } else {
            w.add_tensor(
                format!("{p}attn_q.weight"),
                &[MINI_HIDDEN as u64, full_q_dim as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, full_q_dim, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_k.weight"),
                &[MINI_HIDDEN as u64, full_kv_dim as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, full_kv_dim, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_v.weight"),
                &[MINI_HIDDEN as u64, full_kv_dim as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, full_kv_dim, MINI_HIDDEN, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}attn_output.weight"),
                &[full_q_dim as u64, MINI_HIDDEN as u64],
                opts.dense_type,
                encode_dense_2d(&mut rng, MINI_HIDDEN, full_q_dim, 0.06, opts.dense_type),
            );
            w.add_tensor(
                format!("{p}indexer.q_norm.weight"),
                &[MINI_HIDDEN as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&make_norm(&mut rng, MINI_HIDDEN, false)),
            );
            w.add_tensor(
                format!("{p}indexer.q_norm.bias"),
                &[MINI_HIDDEN as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&rng.vec_f32(MINI_HIDDEN, 0.02)),
            );
            w.add_tensor(
                format!("{p}indexer.k_norm.weight"),
                &[MINI_INDEX_HEAD_DIM as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&make_norm(&mut rng, MINI_INDEX_HEAD_DIM, false)),
            );
            w.add_tensor(
                format!("{p}indexer.k_norm.bias"),
                &[MINI_INDEX_HEAD_DIM as u64],
                GgmlType::F32,
                f32_slice_to_bytes(&rng.vec_f32(MINI_INDEX_HEAD_DIM, 0.02)),
            );
            w.add_tensor(
                format!("{p}indexer.attn_q_b.weight"),
                &[
                    MINI_HIDDEN as u64,
                    (MINI_INDEX_HEADS * MINI_INDEX_HEAD_DIM) as u64,
                ],
                opts.dense_type,
                encode_dense_2d(
                    &mut rng,
                    MINI_INDEX_HEADS * MINI_INDEX_HEAD_DIM,
                    MINI_HIDDEN,
                    0.06,
                    opts.dense_type,
                ),
            );
            w.add_tensor(
                format!("{p}indexer.attn_k.weight"),
                &[MINI_HIDDEN as u64, MINI_INDEX_HEAD_DIM as u64],
                opts.dense_type,
                encode_dense_2d(
                    &mut rng,
                    MINI_INDEX_HEAD_DIM,
                    MINI_HIDDEN,
                    0.06,
                    opts.dense_type,
                ),
            );
            w.add_tensor(
                format!("{p}indexer.proj.weight"),
                &[MINI_HIDDEN as u64, MINI_INDEX_HEADS as u64],
                opts.dense_type,
                encode_dense_2d(
                    &mut rng,
                    MINI_INDEX_HEADS,
                    MINI_HIDDEN,
                    0.08,
                    opts.dense_type,
                ),
            );
        }

        match l {
            0 => {
                // Dense FFN.
                w.add_tensor(
                    format!("{p}ffn_norm.weight"),
                    &[MINI_HIDDEN as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&make_norm(&mut rng, MINI_HIDDEN, false)),
                );
                w.add_tensor(
                    format!("{p}hc_ffn_read.weight"),
                    &[MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.3, 0.4, 0.3]),
                );
                w.add_tensor(
                    format!("{p}hc_ffn_write.weight"),
                    &[MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.4, 0.5, 0.35]),
                );
                w.add_tensor(
                    format!("{p}hc_ffn_mix.weight"),
                    &[MINI_STREAMS as u64, MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.9, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9]),
                );
                w.add_tensor(
                    format!("{p}ffn_up.weight"),
                    &[MINI_HIDDEN as u64, MINI_INTER as u64],
                    opts.dense_type,
                    encode_dense_2d(&mut rng, MINI_INTER, MINI_HIDDEN, 0.06, opts.dense_type),
                );
                w.add_tensor(
                    format!("{p}ffn_down.weight"),
                    &[MINI_INTER as u64, MINI_HIDDEN as u64],
                    opts.dense_type,
                    encode_dense_2d(&mut rng, MINI_HIDDEN, MINI_INTER, 0.06, opts.dense_type),
                );
            }
            1 => {
                // Attention-only layer (`FfnLayerType::None`) -> no FFN tensors!
            }
            2 | 3 => {
                // Shortcut LatentMoE: L2 uses heterogeneous `IQ3_S` up + `IQ3_XXS` down;
                // L3 uses `IQ2_S` up + `IQ2_S` down!
                w.add_tensor(
                    format!("{p}ffn_norm.weight"),
                    &[MINI_HIDDEN as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&make_norm(&mut rng, MINI_HIDDEN, false)),
                );
                w.add_tensor(
                    format!("{p}hc_ffn_read.weight"),
                    &[MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.3, 0.4, 0.3]),
                );
                w.add_tensor(
                    format!("{p}hc_ffn_write.weight"),
                    &[MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.45, 0.35, 0.55]),
                );
                w.add_tensor(
                    format!("{p}hc_ffn_mix.weight"),
                    &[MINI_STREAMS as u64, MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.91, 0.0, 0.0, 0.0, 0.89, 0.0, 0.0, 0.0, 0.93]),
                );
                w.add_tensor(
                    format!("{p}hc_moe_read.weight"),
                    &[MINI_STREAMS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.5, 0.3, 0.2]),
                );
                w.add_tensor(
                    format!("{p}ffn_pre_exp_norm.weight"),
                    &[MINI_HIDDEN as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&make_norm(&mut rng, MINI_HIDDEN, false)),
                );
                w.add_tensor(
                    format!("{p}ffn_gate_inp.weight"),
                    &[MINI_HIDDEN as u64, MINI_EXPERTS as u64],
                    opts.dense_type,
                    encode_dense_2d(&mut rng, MINI_EXPERTS, MINI_HIDDEN, 0.12, opts.dense_type),
                );
                w.add_tensor(
                    format!("{p}exp_probs_b.bias"),
                    &[MINI_EXPERTS as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&[0.02f32, -0.01, 0.03, -0.02]),
                );
                w.add_tensor(
                    format!("{p}ffn_latent_down.weight"),
                    &[MINI_HIDDEN as u64, MINI_MOE_LATENT as u64],
                    opts.dense_type,
                    encode_dense_2d(
                        &mut rng,
                        MINI_MOE_LATENT,
                        MINI_HIDDEN,
                        0.06,
                        opts.dense_type,
                    ),
                );
                w.add_tensor(
                    format!("{p}ffn_routed_norm.weight"),
                    &[MINI_MOE_LATENT as u64],
                    GgmlType::F32,
                    f32_slice_to_bytes(&make_norm(&mut rng, MINI_MOE_LATENT, false)),
                );
                w.add_tensor(
                    format!("{p}ffn_latent_up.weight"),
                    &[MINI_MOE_LATENT as u64, MINI_HIDDEN as u64],
                    opts.dense_type,
                    encode_dense_2d(
                        &mut rng,
                        MINI_HIDDEN,
                        MINI_MOE_LATENT,
                        0.06,
                        opts.dense_type,
                    ),
                );
                w.add_tensor(
                    format!("{p}ffn_up_shexp.weight"),
                    &[MINI_HIDDEN as u64, MINI_MOE_INTER as u64],
                    opts.dense_type,
                    encode_dense_2d(&mut rng, MINI_MOE_INTER, MINI_HIDDEN, 0.05, opts.dense_type),
                );
                w.add_tensor(
                    format!("{p}ffn_down_shexp.weight"),
                    &[MINI_MOE_INTER as u64, MINI_HIDDEN as u64],
                    opts.dense_type,
                    encode_dense_2d(&mut rng, MINI_HIDDEN, MINI_MOE_INTER, 0.05, opts.dense_type),
                );

                let up_elems = MINI_EXPERTS * MINI_MOE_INTER * MINI_MOE_LATENT;
                let dn_elems = MINI_EXPERTS * MINI_MOE_LATENT * MINI_MOE_INTER;
                let (up_ty, up_bytes, dn_ty, dn_bytes) = if l == 2 {
                    (
                        GgmlType::Iq3S,
                        gen_iq3_s_matrix(&mut rng, up_elems, 0.015),
                        GgmlType::Iq3Xxs,
                        gen_iq3_xxs_matrix(&mut rng, dn_elems, 0.015),
                    )
                } else {
                    (
                        GgmlType::Iq2S,
                        gen_iq2_s_matrix(&mut rng, up_elems, 0.015),
                        GgmlType::Iq2S,
                        gen_iq2_s_matrix(&mut rng, dn_elems, 0.015),
                    )
                };
                w.add_tensor(
                    format!("{p}ffn_up_exps.weight"),
                    &[
                        MINI_MOE_LATENT as u64,
                        MINI_MOE_INTER as u64,
                        MINI_EXPERTS as u64,
                    ],
                    up_ty,
                    up_bytes,
                );
                w.add_tensor(
                    format!("{p}ffn_down_exps.weight"),
                    &[
                        MINI_MOE_INTER as u64,
                        MINI_MOE_LATENT as u64,
                        MINI_EXPERTS as u64,
                    ],
                    dn_ty,
                    dn_bytes,
                );
            }
            _ => unreachable!(),
        }
    }

    w.write_to_file(path);
}

// ---------------------------------------------------------------------------
// Synthetic Miniature Lazy `pixtral` `mmproj` Fixture (BF16 & Q8_0 + F32 merger)
// ---------------------------------------------------------------------------

const VIT_HIDDEN: usize = 128;
const VIT_FFN: usize = 256;
const VIT_HEADS: usize = 2;
const VIT_HEAD_DIM: usize = 64;
const VIT_PATCH: usize = 16;
const VIT_MERGE: usize = 2;
const VIT_LAYERS: usize = 2;

/// Permute rows of a `[num_heads * head_dim, in_features]` Q/K weight matrix from HF
/// NeoX half-split layout (`[re_0..re_{d/2-1}, im_0..im_{d/2-1}]`) to GGUF `NORM`
/// adjacent-pair layout (`[re_0, im_0, re_1, im_1, ...]`).
fn permute_neox_rows_to_norm(
    neox: &[f32],
    num_heads: usize,
    head_dim: usize,
    in_features: usize,
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut norm = vec![0.0f32; neox.len()];
    for h in 0..num_heads {
        for p in 0..half {
            let src_re = (h * head_dim + p) * in_features;
            let src_im = (h * head_dim + half + p) * in_features;
            let dst_re = (h * head_dim + 2 * p) * in_features;
            let dst_im = (h * head_dim + 2 * p + 1) * in_features;
            norm[dst_re..dst_re + in_features].copy_from_slice(&neox[src_re..src_re + in_features]);
            norm[dst_im..dst_im + in_features].copy_from_slice(&neox[src_im..src_im + in_features]);
        }
    }
    norm
}

/// Write a synthetic `pixtral` `mmproj` GGUF and return the exact corresponding HF NeoX
/// [`PixtralVisionCpuWeights`] reference (with unpermuted NeoX Q/K weights!).
fn write_synthetic_pixtral_mmproj(
    path: &Path,
    linear_type: GgmlType,
    projection_dim: usize,
    zero_center_vit_norm: bool,
) -> PixtralVisionCpuWeights {
    let mut w = GgufWriter::new();
    let mut rng = DetRng::new(0x0011_5104_CAFE);

    w.add_str("general.type", "mmproj");
    w.add_str("general.architecture", "clip");
    w.add_bool("clip.has_vision_encoder", true);
    w.add_bool("clip.use_silu", true);
    w.add_str("clip.projector_type", "pixtral");
    w.add_u32("clip.vision.embedding_length", VIT_HIDDEN as u32);
    w.add_u32("clip.vision.feed_forward_length", VIT_FFN as u32);
    w.add_u32("clip.vision.block_count", VIT_LAYERS as u32);
    w.add_u32("clip.vision.attention.head_count", VIT_HEADS as u32);
    w.add_u32("clip.vision.patch_size", VIT_PATCH as u32);
    w.add_u32("clip.vision.image_size", 64);
    w.add_u32("clip.vision.projection_dim", projection_dim as u32);
    w.add_u32("clip.vision.spatial_merge_size", VIT_MERGE as u32);
    w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-5);
    w.add_f32_array(
        "clip.vision.image_mean",
        vec![0.48145466, 0.4578275, 0.40821073],
    );
    w.add_f32_array(
        "clip.vision.image_std",
        vec![0.268_629_55, 0.261_302_6, 0.275_777_1],
    );

    let encode_lin = |vals: &[f32]| -> Vec<u8> {
        match linear_type {
            GgmlType::Bf16 => encode_bf16_bytes(vals),
            GgmlType::Q8_0 => encode_q8_0_bytes(vals),
            GgmlType::F32 => f32_slice_to_bytes(vals),
            other => panic!("unexpected mmproj linear type {other:?}"),
        }
    };

    // `v.patch_embd.weight` in `F32` `[patch, patch, 3, vh]` (matching live mmproj).
    let patch_conv = rng.vec_f32(VIT_HIDDEN * 3 * VIT_PATCH * VIT_PATCH, 0.04);
    w.add_tensor(
        "v.patch_embd.weight",
        &[VIT_PATCH as u64, VIT_PATCH as u64, 3, VIT_HIDDEN as u64],
        GgmlType::F32,
        f32_slice_to_bytes(&patch_conv),
    );
    // Live Pixtral `v.pre_ln` has genuine small positive mean `~0.028`!
    let ln_pre: Vec<f32> = if zero_center_vit_norm {
        rng.vec_f32(VIT_HIDDEN, 0.002)
    } else {
        (0..VIT_HIDDEN)
            .map(|_| 0.028 + rng.next_f32(0.005).abs())
            .collect()
    };
    w.add_tensor(
        "v.pre_ln.weight",
        &[VIT_HIDDEN as u64],
        GgmlType::F32,
        f32_slice_to_bytes(&ln_pre),
    );

    let mut cpu_blocks = Vec::with_capacity(VIT_LAYERS);
    for l in 0..VIT_LAYERS {
        // Reproduce live `v.blk.1.ln1` small positive mean `+0.01684` while keeping the
        // tower aggregate mean comfortably inside `[0.25, 8.0]`.
        let attn_norm: Vec<f32> = if l == 1 {
            (0..VIT_HIDDEN)
                .map(|_| 0.01684 + rng.next_f32(0.003).abs())
                .collect()
        } else {
            (0..VIT_HIDDEN).map(|_| 1.05 + rng.next_f32(0.08)).collect()
        };
        let ffn_norm: Vec<f32> = (0..VIT_HIDDEN).map(|_| 0.95 + rng.next_f32(0.08)).collect();

        let q_neox = rng.vec_f32(VIT_HIDDEN * VIT_HIDDEN, 0.08);
        let k_neox = rng.vec_f32(VIT_HIDDEN * VIT_HIDDEN, 0.08);
        let q_norm = permute_neox_rows_to_norm(&q_neox, VIT_HEADS, VIT_HEAD_DIM, VIT_HIDDEN);
        let k_norm = permute_neox_rows_to_norm(&k_neox, VIT_HEADS, VIT_HEAD_DIM, VIT_HIDDEN);
        let v_proj = rng.vec_f32(VIT_HIDDEN * VIT_HIDDEN, 0.08);
        let o_proj = rng.vec_f32(VIT_HIDDEN * VIT_HIDDEN, 0.08);
        let gate_proj = rng.vec_f32(VIT_FFN * VIT_HIDDEN, 0.06);
        let up_proj = rng.vec_f32(VIT_FFN * VIT_HIDDEN, 0.06);
        let down_proj = rng.vec_f32(VIT_HIDDEN * VIT_FFN, 0.06);

        let p = format!("v.blk.{l}.");
        w.add_tensor(
            format!("{p}ln1.weight"),
            &[VIT_HIDDEN as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&attn_norm),
        );
        w.add_tensor(
            format!("{p}ln2.weight"),
            &[VIT_HIDDEN as u64],
            GgmlType::F32,
            f32_slice_to_bytes(&ffn_norm),
        );
        w.add_tensor(
            format!("{p}attn_q.weight"),
            &[VIT_HIDDEN as u64, VIT_HIDDEN as u64],
            linear_type,
            encode_lin(&q_norm),
        );
        w.add_tensor(
            format!("{p}attn_k.weight"),
            &[VIT_HIDDEN as u64, VIT_HIDDEN as u64],
            linear_type,
            encode_lin(&k_norm),
        );
        w.add_tensor(
            format!("{p}attn_v.weight"),
            &[VIT_HIDDEN as u64, VIT_HIDDEN as u64],
            linear_type,
            encode_lin(&v_proj),
        );
        w.add_tensor(
            format!("{p}attn_out.weight"),
            &[VIT_HIDDEN as u64, VIT_HIDDEN as u64],
            linear_type,
            encode_lin(&o_proj),
        );
        w.add_tensor(
            format!("{p}ffn_gate.weight"),
            &[VIT_HIDDEN as u64, VIT_FFN as u64],
            linear_type,
            encode_lin(&gate_proj),
        );
        w.add_tensor(
            format!("{p}ffn_up.weight"),
            &[VIT_HIDDEN as u64, VIT_FFN as u64],
            linear_type,
            encode_lin(&up_proj),
        );
        w.add_tensor(
            format!("{p}ffn_down.weight"),
            &[VIT_FFN as u64, VIT_HIDDEN as u64],
            linear_type,
            encode_lin(&down_proj),
        );

        cpu_blocks.push(PixtralVisionBlockCpuWeights {
            attention_norm: attn_norm,
            ffn_norm,
            q_proj: q_neox,
            k_proj: k_neox,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    let proj_norm: Vec<f32> = (0..VIT_HIDDEN).map(|_| 0.85 + rng.next_f32(0.08)).collect();
    let patch_merger = rng.vec_f32(VIT_HIDDEN * (VIT_HIDDEN * VIT_MERGE * VIT_MERGE), 0.06);
    let linear_1 = rng.vec_f32(projection_dim * VIT_HIDDEN, 0.06);
    let linear_2 = rng.vec_f32(projection_dim * projection_dim, 0.06);

    w.add_tensor(
        "mm.input_norm.weight",
        &[VIT_HIDDEN as u64],
        GgmlType::F32,
        f32_slice_to_bytes(&proj_norm),
    );
    // Live `mmproj` ALWAYS stores `mm.patch_merger.weight` in `F32`!
    w.add_tensor(
        "mm.patch_merger.weight",
        &[
            (VIT_HIDDEN * VIT_MERGE * VIT_MERGE) as u64,
            VIT_HIDDEN as u64,
        ],
        GgmlType::F32,
        f32_slice_to_bytes(&patch_merger),
    );
    w.add_tensor(
        "mm.1.weight",
        &[VIT_HIDDEN as u64, projection_dim as u64],
        linear_type,
        encode_lin(&linear_1),
    );
    w.add_tensor(
        "mm.2.weight",
        &[projection_dim as u64, projection_dim as u64],
        linear_type,
        encode_lin(&linear_2),
    );

    w.write_to_file(path);

    let cfg = mistral_large5::MistralLarge5VisionConfig {
        model_type: "pixtral".to_string(),
        hidden_size: VIT_HIDDEN,
        intermediate_size: VIT_FFN,
        num_hidden_layers: VIT_LAYERS,
        num_attention_heads: VIT_HEADS,
        head_dim: VIT_HEAD_DIM,
        patch_size: VIT_PATCH,
        max_image_size: 64,
        spatial_merge_size: VIT_MERGE,
        rope_theta: 10_000.0,
        hidden_act: "silu".to_string(),
        adapter_bias: false,
        rms_norm_eps: 1e-5,
    };

    PixtralVisionCpuWeights {
        vcfg: cfg,
        text_hidden_size: projection_dim,
        patch_conv,
        ln_pre,
        layers: cpu_blocks,
        pre_mm_projector_norm: proj_norm,
        patch_merger,
        linear_1,
        linear_2,
    }
}

fn synthetic_rgb_image(width: usize, height: usize) -> PixtralImageInput {
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            rgb.push(((x * 7 + y * 3) % 256) as u8);
            rgb.push(((x * 5 + y * 11 + 40) % 256) as u8);
            rgb.push(((x * 13 + y * 2 + 120) % 256) as u8);
        }
    }
    PixtralImageInput {
        width: width as u32,
        height: height as u32,
        rgb,
    }
}

fn test_runtime_opts(
    residency: ExpertResidencyPolicy,
    streamed_slots: Option<usize>,
) -> MistralLarge5RuntimeOptions {
    MistralLarge5RuntimeOptions {
        max_context: 64,
        max_batch_tokens: 16,
        kv_format: KvFormat::Bf16,
        page_size: 8,
        kv_pool_pages: Some(16),
        expert_residency: residency,
        streamed_slots_per_layer: streamed_slots,
        dsa_micro_batch_rows: 16,
        include_vision_kernels: true,
        ..MistralLarge5RuntimeOptions::default()
    }
}

// ---------------------------------------------------------------------------
// 1. Config Parsing & Zero-Copy Index Verification
// ---------------------------------------------------------------------------

#[test]
fn test_nemochonk_gguf_config_and_zero_copy_index() {
    let tmp = TempDir::new().expect("tempdir");
    let gguf_path = tmp.path().join("NemoChonk-Mini-IQ3_S.gguf");
    write_synthetic_nemochonk_gguf(&gguf_path, SyntheticBackboneOpts::default());

    assert!(is_mistral_large5_gguf_path(&gguf_path));
    assert!(is_mistral_large5_gguf_path(tmp.path()));

    let cfg = MistralLarge5Config::from_gguf_file(&gguf_path).expect("parse nemochonk config");
    let tc = &cfg.text_config;
    assert_eq!(tc.num_hidden_layers, MINI_LAYERS);
    assert_eq!(tc.hidden_size, MINI_HIDDEN);
    assert_eq!(tc.vocab_size, MINI_VOCAB);
    assert_eq!(tc.num_residual_streams, MINI_STREAMS);
    assert_eq!(tc.wide_residual_max_forget, 1.0);
    assert_eq!(tc.linear_num_householder, MINI_GDP_STEPS);
    assert_eq!(
        tc.layer_types,
        vec![
            MistralLarge5LayerType::LinearAttention,
            MistralLarge5LayerType::LinearAttention,
            MistralLarge5LayerType::FullAttention,
            MistralLarge5LayerType::LinearAttention,
        ]
    );
    assert_eq!(
        tc.ffn_layer_types,
        vec![
            FfnLayerType::Dense,
            FfnLayerType::None,
            FfnLayerType::Moe,
            FfnLayerType::Moe,
        ]
    );

    let weights = MistralLarge5GgufWeights::open(&gguf_path).expect("open gguf weights");
    assert_eq!(weights.expert_disk_index.moe_layers.len(), 2);
    assert!(weights.mmproj_path().is_none());
    assert_eq!(weights.weight_identity().len(), 64);
    assert_eq!(weights.vocabulary_descriptor().vocab_size, MINI_VOCAB);
    assert_eq!(weights.vocabulary_descriptor().hidden_size, MINI_HIDDEN);
    assert_eq!(
        weights.vocabulary_descriptor().token_embd.ggml_type,
        GgmlType::Q8_0
    );
    assert_eq!(
        weights.vocabulary_descriptor().output.ggml_type,
        GgmlType::Q8_0
    );
}

// ---------------------------------------------------------------------------
// 2. FullResident GPU vs CPU Oracle Parity (Text, > index_topk DSA, Taps, Prefix Replay)
// ---------------------------------------------------------------------------

#[test]
fn test_nemochonk_gguf_full_resident_parity_text_and_sparse_dsa() {
    let tmp = TempDir::new().expect("tempdir");
    let gguf_path = tmp.path().join("NemoChonk-Mini-IQ3_S.gguf");
    write_synthetic_nemochonk_gguf(&gguf_path, SyntheticBackboneOpts::default());

    let cpu = MistralLarge5CpuModel::load_gguf(&gguf_path).expect("load CPU oracle");
    let mut gpu = MistralLarge5Model::open_gguf(
        &gguf_path,
        test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
    )
    .expect("open GPU FullResident");

    assert!(gpu.is_gguf());
    assert!(gpu.all_moe_layers_promoted());
    assert_eq!(gpu.vision_gpu_bytes(), 0);
    assert!(!gpu.has_loaded_vision_encoder());

    // Verify GGML vocabulary descriptor export for T9/T10 DFlash2.
    let vocab_desc = gpu.ggml_vocabulary_descriptor();
    assert!(vocab_desc.header.is_some());
    assert_eq!(vocab_desc.vocab_size, MINI_VOCAB);
    assert_eq!(vocab_desc.hidden_size, MINI_HIDDEN);
    assert!(matches!(
        vocab_desc.token_embd,
        MistralLarge5GgmlVocabWeight::Ggml { .. }
    ));
    assert!(matches!(
        vocab_desc.output,
        MistralLarge5GgmlVocabWeight::Ggml { .. }
    ));

    // Exercise 12 tokens (> MINI_INDEX_TOPK = 8) so FullAttention layer 2 enters
    // the sparse NoPE DSA scoring + top-k selection regime!
    let prompt: Vec<u32> = vec![1, 42, 77, 13, 211, 88, 305, 19, 144, 250, 99, 7];
    let tap_plan = MistralLarge5BlockReadoutPlan {
        target_layer_ids: vec![0, 1, 2, 3],
    };

    let mut cpu_cache = cpu.new_cache();
    let cpu_out = cpu.forward_tokens(&mut cpu_cache, &prompt, Some(&tap_plan));

    // Chunked prefill (8 + 4) + decode step (1) on GPU.
    let mut gpu_session = gpu.new_session().expect("new session");
    let gpu_prefill_a = gpu
        .forward_tokens(
            &mut gpu_session,
            &prompt[..8],
            LogitMode::None,
            &[],
            Some(&tap_plan),
            false,
        )
        .expect("prefill chunk A");
    let snap = gpu
        .snapshot_session(&gpu_session)
        .expect("snapshot after 8 tokens");
    let gpu_prefill_b = gpu
        .forward_tokens(
            &mut gpu_session,
            &prompt[8..],
            LogitMode::LastRow,
            &[],
            Some(&tap_plan),
            false,
        )
        .expect("prefill chunk B (> index_topk sparse DSA)");

    let cmp = compare_logits(&cpu_out.logits, &gpu_prefill_b.logits);
    assert!(
        cmp.cosine_similarity >= 0.9999,
        "FullResident >index_topk parity failed: cos={} max_abs={}",
        cmp.cosine_similarity,
        cmp.max_abs_diff
    );
    assert_eq!(
        cmp.argmax_a, cmp.argmax_b,
        "top-1 mismatch: cpu={} gpu={}",
        cmp.argmax_a, cmp.argmax_b
    );

    // Verify `block_readout` tap capture parity across all 4 layers (combining chunk A + B).
    for (slot, &layer_id) in tap_plan.target_layer_ids.iter().enumerate() {
        let mut gpu_tap = gpu_prefill_a.block_readout_taps[slot].clone();
        gpu_tap.extend_from_slice(&gpu_prefill_b.block_readout_taps[slot]);
        let tcmp = compare_logits(&cpu_out.block_readout_taps[slot], &gpu_tap);
        assert!(
            tcmp.cosine_similarity >= 0.9999,
            "block_readout tap parity failed at layer {layer_id}: cos={} max_abs={}",
            tcmp.cosine_similarity,
            tcmp.max_abs_diff
        );
    }

    // Verify M = 1 autoregressive decode parity on top of sparse DSA context.
    let next_tok = cmp.argmax_b as u32;
    let cpu_step = cpu.forward_tokens(&mut cpu_cache, &[next_tok], None);
    let gpu_step = gpu
        .forward_tokens(
            &mut gpu_session,
            &[next_tok],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .expect("decode M=1");
    let step_cmp = compare_logits(&cpu_step.logits, &gpu_step.logits);
    assert!(
        step_cmp.cosine_similarity >= 0.9999,
        "M=1 decode parity failed: cos={} max_abs={}",
        step_cmp.cosine_similarity,
        step_cmp.max_abs_diff
    );
    assert_eq!(step_cmp.argmax_a, step_cmp.argmax_b);

    // Verify GPU-direct `forward_tokens_gpu_taps` + `verify_tree_tokens` parity.
    let tap_bufs: Vec<_> = (0..2)
        .map(|_| gpu.device().buffer(2 * MINI_HIDDEN * 4).expect("tap buf"))
        .collect();
    let tap_refs: Vec<&_> = tap_bufs.iter().collect();
    let mut restored_session = gpu.new_session().expect("restored session");
    let meta_bytes = snap.non_page_state_to_bytes();
    let snap_roundtrip = MistralLarge5SessionSnapshot::from_non_page_bytes(
        &meta_bytes,
        snap.kv_pages.clone(),
        Vec::new(),
    )
    .expect("snapshot codec roundtrip");
    gpu.restore_session(&mut restored_session, &snap_roundtrip)
        .expect("restore snapshot");

    // Replaying `prompt[8..]` + `[next_tok]` from the restored prefix checkpoint must match!
    let replay_b = gpu
        .forward_tokens(
            &mut restored_session,
            &prompt[8..],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .expect("replay chunk B");
    let replay_cmp = compare_logits(&gpu_prefill_b.logits, &replay_b.logits);
    assert!(
        replay_cmp.cosine_similarity >= 0.99999,
        "prefix-cache checkpoint replay diverged: cos={} max_abs={}",
        replay_cmp.cosine_similarity,
        replay_cmp.max_abs_diff
    );
    assert_eq!(replay_cmp.argmax_a, replay_cmp.argmax_b);

    let gpu_tap_target = mistral_large5::MistralLarge5GpuTapTarget {
        target_layer_ids: &[0, 3],
        dst_buffers: &tap_refs,
    };
    let tree_verify = gpu
        .verify_tree_tokens(
            &mut restored_session,
            &[next_tok, 17],
            &[-1, 0],
            Some(gpu_tap_target),
        )
        .expect("verify_tree_tokens");
    assert_eq!(tree_verify.greedy_tokens.len(), 2);
    assert_eq!(
        tree_verify.greedy_tokens[0] as usize, step_cmp.argmax_a,
        "verify_tree_tokens root greedy token must match CPU oracle"
    );
    // Also verify GPU-direct DFlash2 `block_readout` tap buffers were populated with finite values.
    for (idx, buf) in tap_bufs.iter().enumerate() {
        let raw = buf.read_range(0, 2 * MINI_HIDDEN * 4).expect("read tap");
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!(
            vals.iter().all(|v| v.is_finite()) && vals.iter().any(|&v| v.abs() > 1e-6),
            "GPU-direct block_readout tap buffer {idx} must contain non-zero finite activations"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. FullResident vs 2-Matrix `SingleRaw` Streamed MoE + In-Place Promotion Parity
// ---------------------------------------------------------------------------

#[test]
fn test_nemochonk_gguf_streamed_single_raw_and_promotion_parity() {
    let tmp = TempDir::new().expect("tempdir");
    let gguf_path = tmp.path().join("NemoChonk-Mini-Stream.gguf");
    write_synthetic_nemochonk_gguf(&gguf_path, SyntheticBackboneOpts::default());

    let mut full = MistralLarge5Model::open_gguf(
        &gguf_path,
        test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
    )
    .expect("open FullResident");
    // Force `slot_count = 2 < MINI_EXPERTS (4)` so 2-matrix `SingleRaw` multi-wave streaming runs!
    let mut streamed = MistralLarge5Model::open_gguf(
        &gguf_path,
        test_runtime_opts(ExpertResidencyPolicy::Auto, Some(2)),
    )
    .expect("open Streamed SingleRaw");

    assert!(full.all_moe_layers_promoted());
    assert!(!streamed.all_moe_layers_promoted());
    assert_eq!(streamed.total_moe_slot_count(), 2 * 2); // 2 MoE layers x 2 slots

    let prompt: Vec<u32> = vec![1, 55, 102, 23, 310, 44, 189, 12, 77, 205];
    let mut s_full = full.new_session().expect("full session");
    let mut s_stream = streamed.new_session().expect("stream session");

    let out_full = full
        .forward_tokens(&mut s_full, &prompt, LogitMode::LastRow, &[], None, false)
        .expect("full prefill");
    let out_stream = streamed
        .forward_tokens(&mut s_stream, &prompt, LogitMode::LastRow, &[], None, false)
        .expect("stream prefill");

    let cmp = compare_logits(&out_full.logits, &out_stream.logits);
    assert!(
        cmp.cosine_similarity >= 0.99999,
        "FullResident vs SingleRaw Streamed prefill mismatch: cos={} max_abs={}",
        cmp.cosine_similarity,
        cmp.max_abs_diff
    );
    assert_eq!(cmp.argmax_a, cmp.argmax_b);

    // Decode M = 1 before promotion.
    let tok1 = cmp.argmax_a as u32;
    let dec_full = full
        .forward_tokens(&mut s_full, &[tok1], LogitMode::LastRow, &[], None, false)
        .expect("full decode");
    let dec_stream = streamed
        .forward_tokens(&mut s_stream, &[tok1], LogitMode::LastRow, &[], None, false)
        .expect("stream decode");
    let dcmp = compare_logits(&dec_full.logits, &dec_stream.logits);
    assert!(
        dcmp.cosine_similarity >= 0.99999,
        "FullResident vs SingleRaw Streamed decode mismatch: cos={} max_abs={}",
        dcmp.cosine_similarity,
        dcmp.max_abs_diff
    );
    assert_eq!(dcmp.argmax_a, dcmp.argmax_b);

    // Promote streamed model in-place to FullResident and verify continued exact parity.
    streamed
        .promote_all_moe_to_full_resident()
        .expect("promote_all_moe_to_full_resident");
    assert!(streamed.all_moe_layers_promoted());

    let tok2 = dcmp.argmax_a as u32;
    let post_full = full
        .forward_tokens(&mut s_full, &[tok2], LogitMode::LastRow, &[], None, false)
        .expect("full decode 2");
    let post_prom = streamed
        .forward_tokens(&mut s_stream, &[tok2], LogitMode::LastRow, &[], None, false)
        .expect("promoted decode 2");
    let pcmp = compare_logits(&post_full.logits, &post_prom.logits);
    assert!(
        pcmp.cosine_similarity >= 0.99999,
        "post-promotion parity mismatch: cos={} max_abs={}",
        pcmp.cosine_similarity,
        pcmp.max_abs_diff
    );
    assert_eq!(pcmp.argmax_a, pcmp.argmax_b);
}

// ---------------------------------------------------------------------------
// 4. Lazy `pixtral` `mmproj` (`BF16` & `Q8_0` with `F32` `mm.patch_merger.weight`)
// ---------------------------------------------------------------------------

#[test]
fn test_nemochonk_gguf_lazy_pixtral_mmproj_bf16_and_q8_0_parity() {
    for (label, lin_ty, min_cos) in [
        ("BF16", GgmlType::Bf16, 0.9999f64),
        ("Q8_0", GgmlType::Q8_0, 0.999f64),
    ] {
        let tmp = TempDir::new().expect("tempdir");
        let gguf_path = tmp.path().join("NemoChonk-Mini-IQ3_S.gguf");
        let mmproj_path = tmp.path().join(format!("mmproj-{label}.gguf"));

        write_synthetic_nemochonk_gguf(&gguf_path, SyntheticBackboneOpts::default());
        let neox_cpu_ref = write_synthetic_pixtral_mmproj(&mmproj_path, lin_ty, MINI_HIDDEN, false);

        // Auto-discovers companion `mmproj-*.gguf` header-only (`0 B` payload mapped!).
        let mut model = MistralLarge5Model::open_gguf(
            &gguf_path,
            test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
        )
        .expect("open gguf with auto-discovered mmproj");

        assert!(model.mmproj_path().is_some());
        assert!(model.weights().has_vision_weights(model.config()));
        assert_eq!(
            model.vision_gpu_bytes(),
            0,
            "{label}: vision must occupy 0 B UMA before first image request"
        );
        assert!(!model.has_loaded_vision_encoder());

        // Text-only forward pass keeps vision encoder strictly unloaded (`0 B` UMA).
        let mut session = model.new_session().expect("new session");
        let _ = model
            .forward_tokens(
                &mut session,
                &[1, 20, 30],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .expect("text-only forward");
        assert_eq!(model.vision_gpu_bytes(), 0);
        assert!(!model.has_loaded_vision_encoder());

        // First multimodal request lazily loads `mmproj` and matches HF NeoX reference!
        let img = synthetic_rgb_image(32, 32);
        let (prepared, gpu_embs) = model.encode_image(&img).expect("lazy encode_image");
        let num_merged = prepared.merged_rows * prepared.merged_cols;
        assert!(model.has_loaded_vision_encoder());
        assert!(model.vision_gpu_bytes() > 0);
        assert_eq!(gpu_embs.len(), num_merged * MINI_HIDDEN);

        let prepared_ref = prepare_pixtral_image(&neox_cpu_ref.vcfg, &img).expect("prepare");
        let cpu_neox_embs = vision_forward_cpu(&neox_cpu_ref, &prepared_ref).expect("cpu neox");
        let mmproj_cpu =
            PixtralVisionCpuWeights::load_from_mmproj(&mmproj_path, MINI_HIDDEN).expect("cpu norm");
        let cpu_norm_embs = vision_forward_cpu_with_rope_layout(
            &mmproj_cpu,
            &prepared_ref,
            PixtralRopeLayout::GgufNormAdjacent,
        )
        .expect("cpu norm forward");

        // GPU `NORM` must match CPU `NORM` almost bit-for-bit AND match HF NeoX reference!
        let cmp_norm = compare_logits(&cpu_norm_embs, &gpu_embs);
        assert!(
            cmp_norm.cosine_similarity >= 0.9999,
            "{label}: GPU vs CPU NORM mmproj mismatch: cos={} max_abs={}",
            cmp_norm.cosine_similarity,
            cmp_norm.max_abs_diff
        );
        let cmp_neox = compare_logits(&cpu_neox_embs, &gpu_embs);
        assert!(
            cmp_neox.cosine_similarity >= min_cos,
            "{label}: GPU NORM mmproj vs HF NeoX reference mismatch: cos={} max_abs={}",
            cmp_neox.cosine_similarity,
            cmp_neox.max_abs_diff
        );

        // End-to-end multimodal prompt injection replacing `[IMG]` tokens (`10`).
        let mut mm_tokens = vec![1u32, 3u32];
        let img_offset = mm_tokens.len();
        mm_tokens.extend(std::iter::repeat_n(10u32, num_merged));
        mm_tokens.push(4u32);
        let mut mm_session = model.new_session().expect("mm session");
        let mm_out = model
            .forward_tokens(
                &mut mm_session,
                &mm_tokens,
                LogitMode::LastRow,
                &[VisionInjection {
                    token_offset: img_offset,
                    embeddings: &gpu_embs,
                }],
                None,
                false,
            )
            .expect("multimodal forward with VisionInjection");
        assert_eq!(mm_out.logits.len(), MINI_VOCAB);
        assert!(mm_out.logits.iter().all(|v| v.is_finite()));
    }
}

// ---------------------------------------------------------------------------
// 5. `tekken-num3` Tokenizer & Live-Compatible NemoChonk Jinja Chat Template
// ---------------------------------------------------------------------------

#[test]
fn test_nemochonk_gguf_tekken_tokenizer_and_jinja_chat_template() {
    let tmp = TempDir::new().expect("tempdir");
    let gguf_path = tmp.path().join("NemoChonk-Mini-Chat.gguf");
    write_synthetic_nemochonk_gguf(&gguf_path, SyntheticBackboneOpts::default());

    let weights = MistralLarge5GgufWeights::open(&gguf_path).expect("open gguf");
    let tok: MistralLarge5GgufTokenizer = weights.tokenizer().expect("load tekken-num3 tokenizer");
    assert_eq!(tok.vocab_size(), MINI_VOCAB);
    assert_eq!(tok.bos_token_id(), Some(1));
    assert_eq!(tok.eos_token_id(), Some(2));
    assert_eq!(tok.padding_token_id(), Some(11));

    let ids = tok.encode("hello", false).expect("encode ascii");
    assert!(!ids.is_empty());
    let decoded = tok.decode(&ids).expect("decode");
    assert_eq!(decoded, "hello");

    let tmpl = MistralLarge5ChatTemplate::from_gguf_shard_set(weights.shards())
        .expect("load GGUF chat template");
    let msgs = vec![
        ChatMessage {
            role: ChatRole::User,
            content: ChatContent::Parts(vec![
                ContentPart::Image,
                ContentPart::Text {
                    text: "Check Paris weather".to_string(),
                },
            ]),
            reasoning_content: None,
            tool_calls: None,
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: ChatContent::Text(String::new()),
            reasoning_content: Some("Need weather tool".to_string()),
            tool_calls: Some(vec![ChatToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city": "Paris"}),
            }]),
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: ChatContent::Text(r#"{"temp_c":18}"#.to_string()),
            reasoning_content: None,
            tool_calls: None,
        },
    ];
    let rendered = tmpl
        .render(&msgs, &RenderOptions::default())
        .expect("render nemo GGUF chat template");
    assert!(rendered.contains("[IMG]Check Paris weather"), "{rendered}");
    assert!(
        rendered.contains("[THINK]Need weather tool[/THINK]"),
        "{rendered}"
    );
    assert!(
        rendered.contains("[TOOL_CALLS]get_weather[ARGS]"),
        "{rendered}"
    );
    assert!(rendered.contains("Paris"), "{rendered}");
    assert!(rendered.contains("[ID]call"), "{rendered}");
    assert!(
        rendered.contains(r#"[TOOL_RESULTS]{"temp_c":18}[/TOOL_RESULTS]"#),
        "{rendered}"
    );
}

// ---------------------------------------------------------------------------
// 6. Comprehensive Negative Controls & Cold Tier Weight Identity Non-Collision
// ---------------------------------------------------------------------------

#[test]
fn test_nemochonk_gguf_negative_controls() {
    let tmp = TempDir::new().expect("tempdir");

    // (a) Standalone MTP-only GGUF must be rejected directly AND ignored as a directory sidecar.
    let mtp_path = tmp.path().join("mtp-NemoChonk-Nano-95B.gguf");
    write_synthetic_nemochonk_gguf(
        &mtp_path,
        SyntheticBackboneOpts {
            mtp_only: true,
            ..Default::default()
        },
    );
    assert!(
        !is_mistral_large5_gguf_path(&mtp_path),
        "standalone MTP GGUF must not be detected as backbone"
    );
    assert!(
        MistralLarge5GgufWeights::open(&mtp_path).is_err(),
        "opening standalone MTP GGUF as backbone must fail"
    );

    let dir_with_mtp = tmp.path().join("dir_with_mtp");
    fs::create_dir_all(&dir_with_mtp).expect("mkdir");
    let backbone_in_dir = dir_with_mtp.join("NemoChonk-Nano-IQ3_S.gguf");
    let mtp_in_dir = dir_with_mtp.join("mtp-NemoChonk-Nano.gguf");
    write_synthetic_nemochonk_gguf(&backbone_in_dir, SyntheticBackboneOpts::default());
    write_synthetic_nemochonk_gguf(
        &mtp_in_dir,
        SyntheticBackboneOpts {
            mtp_only: true,
            ..Default::default()
        },
    );
    let opened_dir =
        MistralLarge5GgufWeights::open(&dir_with_mtp).expect("directory open ignores MTP sidecar");
    assert_eq!(opened_dir.backbone_shard_paths.len(), 1);
    assert_eq!(opened_dir.backbone_shard_paths[0], backbone_in_dir);

    // (b) Non-zero `nemochonk.rope.dimension_count` fails closed (NoPE model).
    let bad_rope = tmp.path().join("bad-rope.gguf");
    write_synthetic_nemochonk_gguf(
        &bad_rope,
        SyntheticBackboneOpts {
            rope_dim_override: 64,
            ..Default::default()
        },
    );
    assert!(
        MistralLarge5Config::from_gguf_file(&bad_rope).is_err(),
        "non-zero rope.dimension_count must fail closed"
    );

    // (c) Zero-centered text norm mean rejected at load time.
    let bad_norm = tmp.path().join("bad-zero-norm.gguf");
    write_synthetic_nemochonk_gguf(
        &bad_norm,
        SyntheticBackboneOpts {
            zero_center_norm: true,
            ..Default::default()
        },
    );
    assert!(
        MistralLarge5Model::open_gguf(
            &bad_norm,
            test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
        )
        .is_err(),
        "zero-centered text norm must be rejected"
    );

    // (d) Non-diagonal `hc_attn_mix.weight` rejected at load time.
    let bad_hc = tmp.path().join("bad-hc-mix.gguf");
    write_synthetic_nemochonk_gguf(
        &bad_hc,
        SyntheticBackboneOpts {
            non_diag_hc_mix: true,
            ..Default::default()
        },
    );
    assert!(
        MistralLarge5Model::open_gguf(
            &bad_hc,
            test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
        )
        .is_err(),
        "non-diagonal hc_attn_mix must be rejected"
    );

    // (e) Positive `ssm_a.weight` rejected at load time.
    let bad_ssm_a = tmp.path().join("bad-ssm-a.gguf");
    write_synthetic_nemochonk_gguf(
        &bad_ssm_a,
        SyntheticBackboneOpts {
            positive_ssm_a: true,
            ..Default::default()
        },
    );
    assert!(
        MistralLarge5Model::open_gguf(
            &bad_ssm_a,
            test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
        )
        .is_err(),
        "positive ssm_a.weight must be rejected"
    );

    // (f) Mismatched `mmproj` `projection_dim` rejected when explicitly supplied.
    let bad_proj_mmproj = tmp.path().join("bad-proj-mmproj.gguf");
    let _ =
        write_synthetic_pixtral_mmproj(&bad_proj_mmproj, GgmlType::Bf16, MINI_HIDDEN * 2, false);
    assert!(
        MistralLarge5GgufWeights::open_with_mmproj(&backbone_in_dir, Some(&bad_proj_mmproj))
            .is_err(),
        "mismatched mmproj projection_dim must fail closed"
    );

    // (g) Zero-centered ViT norm (`v.pre_ln` mean ~ 0) rejected on lazy `mmproj` load.
    let bad_vit_mmproj = tmp.path().join("bad-vit-norm-mmproj.gguf");
    let _ = write_synthetic_pixtral_mmproj(&bad_vit_mmproj, GgmlType::Bf16, MINI_HIDDEN, true);
    let mut model_bad_vit = MistralLarge5Model::open_gguf_with_mmproj(
        &backbone_in_dir,
        Some(&bad_vit_mmproj),
        test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
    )
    .expect("header open succeeds lazily before vision load");
    assert!(
        model_bad_vit.ensure_vision_encoder().is_err(),
        "zero-centered ViT norm must be rejected when loading mmproj"
    );

    // (h) Wrong `pixtral` NeoX vs `NORM` 2D RoPE on `NORM`-permuted mmproj weights diverges!
    let good_mmproj = tmp.path().join("good-norm-mmproj.gguf");
    let neox_ref = write_synthetic_pixtral_mmproj(&good_mmproj, GgmlType::Bf16, MINI_HIDDEN, false);
    let mmproj_cpu =
        PixtralVisionCpuWeights::load_from_mmproj(&good_mmproj, MINI_HIDDEN).expect("load mmproj");
    let img = synthetic_rgb_image(32, 32);
    let prepared = prepare_pixtral_image(&neox_ref.vcfg, &img).expect("prepare");
    let right_out = vision_forward_cpu_with_rope_layout(
        &mmproj_cpu,
        &prepared,
        PixtralRopeLayout::GgufNormAdjacent,
    )
    .expect("right NORM RoPE");
    let wrong_out = vision_forward_cpu_with_rope_layout(
        &mmproj_cpu,
        &prepared,
        PixtralRopeLayout::HfNeoxHalfSplit,
    )
    .expect("wrong NeoX RoPE");
    let rope_cmp = compare_logits(&right_out, &wrong_out);
    assert!(
        rope_cmp.max_abs_diff > 1e-3,
        "wrong NeoX 2D RoPE on NORM weights must diverge measurably (got max_abs={})",
        rope_cmp.max_abs_diff
    );

    // (i) 1-bit quantized weight perturbation produces detectable logit divergence.
    let clean_path = tmp.path().join("clean.gguf");
    let flipped_path = tmp.path().join("flipped.gguf");
    write_synthetic_nemochonk_gguf(&clean_path, SyntheticBackboneOpts::default());
    write_synthetic_nemochonk_gguf(
        &flipped_path,
        SyntheticBackboneOpts {
            flip_output_bit: true,
            ..Default::default()
        },
    );
    let mut m_clean = MistralLarge5Model::open_gguf(
        &clean_path,
        test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
    )
    .expect("open clean");
    let mut m_flip = MistralLarge5Model::open_gguf(
        &flipped_path,
        test_runtime_opts(ExpertResidencyPolicy::ForceResident, None),
    )
    .expect("open flipped");
    let mut sc = m_clean.new_session().expect("s_clean");
    let mut sf = m_flip.new_session().expect("s_flip");
    let out_c = m_clean
        .forward_tokens(&mut sc, &[1, 42, 77], LogitMode::LastRow, &[], None, false)
        .expect("clean fwd");
    let out_f = m_flip
        .forward_tokens(&mut sf, &[1, 42, 77], LogitMode::LastRow, &[], None, false)
        .expect("flip fwd");
    let pert_cmp = compare_logits(&out_c.logits, &out_f.logits);
    assert!(
        pert_cmp.max_abs_diff > 1e-5,
        "1-bit quantized weight perturbation must be detected (got max_abs={})",
        pert_cmp.max_abs_diff
    );

    // (j) Cold Tier `weight_identity()` non-collision across payload flip, quant switch, and mmproj switch.
    let bf16_path = tmp.path().join("clean-bf16.gguf");
    write_synthetic_nemochonk_gguf(
        &bf16_path,
        SyntheticBackboneOpts {
            dense_type: GgmlType::Bf16,
            ..Default::default()
        },
    );
    let q8_mmproj = tmp.path().join("good-norm-mmproj-q8.gguf");
    let _ = write_synthetic_pixtral_mmproj(&q8_mmproj, GgmlType::Q8_0, MINI_HIDDEN, false);

    let id_q8_text = MistralLarge5GgufWeights::open(&clean_path)
        .expect("open clean")
        .weight_identity()
        .to_string();
    let id_q8_flipped = MistralLarge5GgufWeights::open(&flipped_path)
        .expect("open flipped")
        .weight_identity()
        .to_string();
    let id_bf16_text = MistralLarge5GgufWeights::open(&bf16_path)
        .expect("open bf16")
        .weight_identity()
        .to_string();
    let id_q8_mm_bf16 = MistralLarge5GgufWeights::open_with_mmproj(&clean_path, Some(&good_mmproj))
        .expect("open + bf16 mmproj")
        .weight_identity()
        .to_string();
    let id_q8_mm_q8 = MistralLarge5GgufWeights::open_with_mmproj(&clean_path, Some(&q8_mmproj))
        .expect("open + q8 mmproj")
        .weight_identity()
        .to_string();

    let all_ids = [
        &id_q8_text,
        &id_q8_flipped,
        &id_bf16_text,
        &id_q8_mm_bf16,
        &id_q8_mm_q8,
    ];
    for i in 0..all_ids.len() {
        for j in (i + 1)..all_ids.len() {
            assert_ne!(
                all_ids[i], all_ids[j],
                "Cold Tier weight_identity collided between variants {i} and {j}"
            );
        }
    }

    // Also verify `MistralLarge5VisionEncoder::load_from_mmproj` compiles & runs directly.
    let _direct_enc =
        MistralLarge5VisionEncoder::load_from_mmproj(m_clean.device(), &good_mmproj, MINI_HIDDEN)
            .expect("direct load_from_mmproj");
}

// ---------------------------------------------------------------------------
// 7. Live NemoChonk-Nano-95B GGUF Smoke Test (`#[ignore]`)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn test_live_nemochonk_gguf_smoke() {
    let raw = std::env::var("GENIE_NEMOCHONK_GGUF_PATH")
        .expect("set GENIE_NEMOCHONK_GGUF_PATH to run live NemoChonk GGUF smoke test");
    let path = PathBuf::from(raw);
    let weights = MistralLarge5GgufWeights::open(&path).expect("open live nemochonk GGUF");
    assert_eq!(weights.config().text_config.num_hidden_layers, 40);
    assert_eq!(weights.expert_disk_index.moe_layers.len(), 28);
    let tok = weights.tokenizer().expect("live tekken-num3 tokenizer");
    let prompt_ids = tok.encode("Hello, NemoChonk!", true).expect("encode");
    let mut model =
        MistralLarge5Model::from_gguf_weights(weights, MistralLarge5RuntimeOptions::default())
            .expect("load live nemochonk GGUF");
    assert_eq!(model.vision_gpu_bytes(), 0);
    let mut session = model.new_session().expect("new session");
    let out = model
        .forward_tokens(
            &mut session,
            &prompt_ids,
            LogitMode::GreedyLastRow,
            &[],
            None,
            false,
        )
        .expect("live greedy forward");
    assert_eq!(out.greedy_tokens.len(), 1);
}
