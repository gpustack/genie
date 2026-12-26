#![forbid(unsafe_code)]
#![cfg(feature = "device-tests")]

//! Synthetic Metal GPU vs independent FP64 CPU reference parity tests,
//! negative controls, and load-time validation tests for `deepseek41v`
//! (`BF16`, `Q8_0`, and mixed-precision `mmproj` GGUF).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks::engram::f16_to_f32;
use blocks::gguf::{GgmlType, MmprojPrecision, GGUF_MAGIC, GGUF_VERSION_3};
use deepseek_v4_flash::{
    preprocess_rgb, required_deepseek_v4_vision_kernels, round_f32_to_bf16_rne,
    DeepSeekV4VisionEncoder, DeepSeekV4VisionError, DeepSeekV4VisionPreprocessConfig,
    PreprocessedDeepSeekV4Image, VISION_PROJECTOR_TYPE,
};
use metal::nn::Device;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "genie_dsv41_vision_parity_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Quantization Helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale) + bias).collect()
    }
}

fn f32_to_bf16_bits(value: f32) -> u16 {
    let rounded = round_f32_to_bf16_rne(value);
    (rounded.to_bits() >> 16) as u16
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        return sign;
    }
    let exp16 = (((abs >> 23) as i32) - 112) as u32;
    let mant23 = abs & 0x007F_FFFF;
    let rem = mant23 & 0x1FFF;
    let mut out = (exp16 << 10) | (mant23 >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    sign | (out as u16)
}

fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_bf16_and_dequant(values: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut deq = Vec::with_capacity(values.len());
    for &v in values {
        let bits = f32_to_bf16_bits(v);
        bytes.extend_from_slice(&bits.to_le_bytes());
        deq.push(f64::from(bf16_bits_to_f32(bits)));
    }
    (bytes, deq)
}

/// Quantize a `[rows, cols]` FP32 matrix into GGML `Q8_0` blocks (32 elements ->
/// 2B `f16` scale + 32B `i8` quants) and return both raw bytes and exact
/// dequantized FP64 values.
fn encode_q8_0_and_dequant(values: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f64>) {
    assert_eq!(cols % 32, 0);
    assert_eq!(values.len(), rows * cols);
    let n_blocks = rows * (cols / 32);
    let mut bytes = Vec::with_capacity(n_blocks * 34);
    let mut deq = Vec::with_capacity(values.len());

    for block in values.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let d_raw = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let d_bits = f32_to_f16_bits(d_raw);
        let d = f16_to_f32(d_bits);
        bytes.extend_from_slice(&d_bits.to_le_bytes());
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        for &v in block {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            deq.push(f64::from(d) * f64::from(q));
        }
    }
    (bytes, deq)
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 Writer for Synthetic `mmproj` Fixtures
// ---------------------------------------------------------------------------

enum KvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrF32(Vec<f32>),
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_kv(buf: &mut Vec<u8>, key: &str, val: &KvVal) {
    write_gguf_str(buf, key);
    match val {
        KvVal::U32(v) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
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
            write_gguf_str(buf, s);
        }
        KvVal::ArrF32(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

struct TensorEntry {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

fn write_gguf_file(path: &Path, kvs: &[(&str, KvVal)], tensors: &[TensorEntry]) {
    let alignment: usize = 32;
    let mut header = Vec::new();
    header.extend_from_slice(&GGUF_MAGIC);
    header.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        write_kv(&mut header, k, v);
    }

    let mut rel_offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        let aligned = rel_offset.div_ceil(alignment) * alignment;
        offsets.push(aligned);
        rel_offset = aligned + t.data.len();
    }

    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        write_gguf_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
        header.extend_from_slice(&(off as u64).to_le_bytes());
    }

    let data_start = header.len().div_ceil(alignment) * alignment;
    header.resize(data_start, 0);

    let mut file = File::create(path).expect("create synthetic mmproj GGUF");
    file.write_all(&header).expect("write GGUF header");
    let mut cursor = 0usize;
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        if off > cursor {
            file.write_all(&vec![0u8; off - cursor]).unwrap();
            cursor = off;
        }
        file.write_all(&t.data).unwrap();
        cursor += t.data.len();
    }
}

// ---------------------------------------------------------------------------
// Synthetic `deepseek41v` Fixture & Independent FP64 CPU Reference
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FixtureSpec {
    embedding_length: usize,
    block_count: usize,
    num_heads: usize,
    feed_forward_length: usize,
    patch_size: usize,
    scale_factor: usize,
    projection_dim: usize,
    eps: f32,
    seed: u64,
}

impl FixtureSpec {
    fn standard() -> Self {
        Self {
            embedding_length: 128,
            block_count: 2,
            num_heads: 2, // head_dim = 64
            feed_forward_length: 256,
            patch_size: 14,
            scale_factor: 3,
            projection_dim: 192,
            eps: 1e-6,
            seed: 0xD541_0004,
        }
    }

    fn head_dim(&self) -> usize {
        self.embedding_length / self.num_heads
    }

    fn patch_in(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    fn aligner_in(&self) -> usize {
        self.embedding_length * self.scale_factor * self.scale_factor
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MatrixMode {
    AllBf16,
    AllQ8_0,
    MixedVitQ8AlignerBf16,
}

#[derive(Clone)]
struct RefBlock {
    ln1_w: Vec<f64>,
    qkv_w: Vec<f64>, // [3*d, d]
    qkv_b: Vec<f64>, // [3*d]
    out_w: Vec<f64>, // [d, d]
    out_b: Vec<f64>, // [d]
    ln2_w: Vec<f64>,
    gate_w: Vec<f64>, // [ff, d]
    up_w: Vec<f64>,   // [ff, d]
    down_w: Vec<f64>, // [d, ff]
}

#[derive(Clone)]
struct RefModel {
    spec: FixtureSpec,
    patch_w: Vec<f64>, // [d, 3*P*P]
    patch_b: Vec<f64>, // [d]
    blocks: Vec<RefBlock>,
    post_ln_w: Vec<f64>,
    mm1_w: Vec<f64>, // [proj, aligner_in]
    mm1_b: Vec<f64>, // [proj]
    mm2_w: Vec<f64>, // [proj, proj]
    mm2_b: Vec<f64>, // [proj]
    img_start: Vec<f64>,
    img_end: Vec<f64>,
    image_newline: Vec<f64>,
}

struct BuiltFixture {
    _dir: TempDirGuard,
    path: PathBuf,
    raw_ref: RefModel,
    dequant_ref: RefModel,
}

fn build_synthetic_mmproj(
    tag: &str,
    spec: FixtureSpec,
    mode: MatrixMode,
    mutate_newline: f32,
) -> BuiltFixture {
    let dir = unique_temp_dir(tag);
    let path = dir.join("mmproj-synthetic.gguf");
    let mut rng = Rng::new(spec.seed);

    let d = spec.embedding_length;
    let ff = spec.feed_forward_length;
    let p = spec.patch_size;
    let aligner_in = spec.aligner_in();
    let proj = spec.projection_dim;

    let mut tensors = Vec::new();
    let push_f32 =
        |tensors: &mut Vec<TensorEntry>, name: String, dims: Vec<u64>, vals: &[f32]| -> Vec<f64> {
            tensors.push(TensorEntry {
                name,
                dims,
                ggml_type: GgmlType::F32,
                data: encode_f32_le(vals),
            });
            vals.iter().map(|&v| f64::from(v)).collect()
        };

    let encode_mat = |tensors: &mut Vec<TensorEntry>,
                      name: String,
                      out_f: usize,
                      in_f: usize,
                      vals: &[f32],
                      use_q8: bool|
     -> (Vec<f64>, Vec<f64>) {
        let raw_f64: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
        let (ggml_type, data, deq_f64) = if use_q8 {
            let (b, dq) = encode_q8_0_and_dequant(vals, out_f, in_f);
            (GgmlType::Q8_0, b, dq)
        } else {
            let (b, dq) = encode_bf16_and_dequant(vals);
            (GgmlType::Bf16, b, dq)
        };
        tensors.push(TensorEntry {
            name,
            dims: vec![in_f as u64, out_f as u64],
            ggml_type,
            data,
        });
        (raw_f64, deq_f64)
    };

    let patch_w_f32 = rng.vec_f32(d * spec.patch_in(), 0.08, 0.0);
    let patch_b_f32 = rng.vec_f32(d, 0.05, 0.0);
    let patch_w = push_f32(
        &mut tensors,
        "v.patch_embd.weight".to_owned(),
        vec![p as u64, p as u64, 3, d as u64],
        &patch_w_f32,
    );
    let patch_b = push_f32(
        &mut tensors,
        "v.patch_embd.bias".to_owned(),
        vec![d as u64],
        &patch_b_f32,
    );

    let vit_q8 = matches!(
        mode,
        MatrixMode::AllQ8_0 | MatrixMode::MixedVitQ8AlignerBf16
    );
    let aligner_q8 = matches!(mode, MatrixMode::AllQ8_0);

    let mut raw_blocks = Vec::with_capacity(spec.block_count);
    let mut deq_blocks = Vec::with_capacity(spec.block_count);

    for i in 0..spec.block_count {
        let ln1_f32 = rng.vec_f32(d, 0.15, 1.0);
        let qkv_w_f32 = rng.vec_f32(3 * d * d, 0.12, 0.0);
        let qkv_b_f32 = rng.vec_f32(3 * d, 0.05, 0.0);
        let out_w_f32 = rng.vec_f32(d * d, 0.12, 0.0);
        let out_b_f32 = rng.vec_f32(d, 0.05, 0.0);
        let ln2_f32 = rng.vec_f32(d, 0.15, 1.0);
        let gate_w_f32 = rng.vec_f32(ff * d, 0.10, 0.0);
        let up_w_f32 = rng.vec_f32(ff * d, 0.10, 0.0);
        let down_w_f32 = rng.vec_f32(d * ff, 0.10, 0.0);

        let ln1_w = push_f32(
            &mut tensors,
            format!("v.blk.{i}.ln1.weight"),
            vec![d as u64],
            &ln1_f32,
        );
        let (qkv_w_raw, qkv_w_deq) = encode_mat(
            &mut tensors,
            format!("v.blk.{i}.attn_qkv.weight"),
            3 * d,
            d,
            &qkv_w_f32,
            vit_q8,
        );
        let qkv_b = push_f32(
            &mut tensors,
            format!("v.blk.{i}.attn_qkv.bias"),
            vec![(3 * d) as u64],
            &qkv_b_f32,
        );
        let (out_w_raw, out_w_deq) = encode_mat(
            &mut tensors,
            format!("v.blk.{i}.attn_out.weight"),
            d,
            d,
            &out_w_f32,
            vit_q8,
        );
        let out_b = push_f32(
            &mut tensors,
            format!("v.blk.{i}.attn_out.bias"),
            vec![d as u64],
            &out_b_f32,
        );
        let ln2_w = push_f32(
            &mut tensors,
            format!("v.blk.{i}.ln2.weight"),
            vec![d as u64],
            &ln2_f32,
        );
        let (gate_w_raw, gate_w_deq) = encode_mat(
            &mut tensors,
            format!("v.blk.{i}.ffn_gate.weight"),
            ff,
            d,
            &gate_w_f32,
            vit_q8,
        );
        let (up_w_raw, up_w_deq) = encode_mat(
            &mut tensors,
            format!("v.blk.{i}.ffn_up.weight"),
            ff,
            d,
            &up_w_f32,
            vit_q8,
        );
        let (down_w_raw, down_w_deq) = encode_mat(
            &mut tensors,
            format!("v.blk.{i}.ffn_down.weight"),
            d,
            ff,
            &down_w_f32,
            vit_q8,
        );

        raw_blocks.push(RefBlock {
            ln1_w: ln1_w.clone(),
            qkv_w: qkv_w_raw,
            qkv_b: qkv_b.clone(),
            out_w: out_w_raw,
            out_b: out_b.clone(),
            ln2_w: ln2_w.clone(),
            gate_w: gate_w_raw,
            up_w: up_w_raw,
            down_w: down_w_raw,
        });
        deq_blocks.push(RefBlock {
            ln1_w,
            qkv_w: qkv_w_deq,
            qkv_b,
            out_w: out_w_deq,
            out_b,
            ln2_w,
            gate_w: gate_w_deq,
            up_w: up_w_deq,
            down_w: down_w_deq,
        });
    }

    let post_ln_f32 = rng.vec_f32(d, 0.15, 1.0);
    let post_ln_w = push_f32(
        &mut tensors,
        "v.post_ln.weight".to_owned(),
        vec![d as u64],
        &post_ln_f32,
    );

    let mm1_w_f32 = rng.vec_f32(proj * aligner_in, 0.05, 0.0);
    let mm1_b_f32 = rng.vec_f32(proj, 0.05, 0.0);
    let mm2_w_f32 = rng.vec_f32(proj * proj, 0.08, 0.0);
    let mm2_b_f32 = rng.vec_f32(proj, 0.05, 0.0);

    let (mm1_w_raw, mm1_w_deq) = encode_mat(
        &mut tensors,
        "mm.1.weight".to_owned(),
        proj,
        aligner_in,
        &mm1_w_f32,
        aligner_q8,
    );
    let mm1_b = push_f32(
        &mut tensors,
        "mm.1.bias".to_owned(),
        vec![proj as u64],
        &mm1_b_f32,
    );
    let (mm2_w_raw, mm2_w_deq) = encode_mat(
        &mut tensors,
        "mm.2.weight".to_owned(),
        proj,
        proj,
        &mm2_w_f32,
        aligner_q8,
    );
    let mm2_b = push_f32(
        &mut tensors,
        "mm.2.bias".to_owned(),
        vec![proj as u64],
        &mm2_b_f32,
    );

    let img_start_f32 = rng.vec_f32(proj, 0.4, 0.1);
    let img_end_f32 = rng.vec_f32(proj, 0.4, -0.1);
    let mut img_newline_f32 = rng.vec_f32(proj, 0.4, 0.05);
    for v in &mut img_newline_f32 {
        *v += mutate_newline;
    }

    let img_start = push_f32(
        &mut tensors,
        "v.token_embd.img_start".to_owned(),
        vec![proj as u64],
        &img_start_f32,
    );
    let img_end = push_f32(
        &mut tensors,
        "v.token_embd.img_end".to_owned(),
        vec![proj as u64],
        &img_end_f32,
    );
    let image_newline = push_f32(
        &mut tensors,
        "v.image_newline".to_owned(),
        vec![proj as u64],
        &img_newline_f32,
    );

    let kvs = default_mmproj_kvs(spec, VISION_PROJECTOR_TYPE, spec.projection_dim);
    write_gguf_file(&path, &kvs, &tensors);

    let raw_ref = RefModel {
        spec,
        patch_w: patch_w.clone(),
        patch_b: patch_b.clone(),
        blocks: raw_blocks,
        post_ln_w: post_ln_w.clone(),
        mm1_w: mm1_w_raw,
        mm1_b: mm1_b.clone(),
        mm2_w: mm2_w_raw,
        mm2_b: mm2_b.clone(),
        img_start: img_start.clone(),
        img_end: img_end.clone(),
        image_newline: image_newline.clone(),
    };
    let dequant_ref = RefModel {
        spec,
        patch_w,
        patch_b,
        blocks: deq_blocks,
        post_ln_w,
        mm1_w: mm1_w_deq,
        mm1_b,
        mm2_w: mm2_w_deq,
        mm2_b,
        img_start,
        img_end,
        image_newline,
    };

    BuiltFixture {
        _dir: TempDirGuard(dir),
        path,
        raw_ref,
        dequant_ref,
    }
}

fn default_mmproj_kvs(
    spec: FixtureSpec,
    projector_type: &str,
    projection_dim: usize,
) -> Vec<(&'static str, KvVal)> {
    vec![
        ("general.architecture", KvVal::Str("clip".to_owned())),
        ("general.type", KvVal::Str("mmproj".to_owned())),
        ("clip.projector_type", KvVal::Str(projector_type.to_owned())),
        ("clip.has_vision_encoder", KvVal::Bool(true)),
        ("clip.use_silu", KvVal::Bool(true)),
        (
            "clip.vision.embedding_length",
            KvVal::U32(spec.embedding_length as u32),
        ),
        (
            "clip.vision.block_count",
            KvVal::U32(spec.block_count as u32),
        ),
        (
            "clip.vision.attention.head_count",
            KvVal::U32(spec.num_heads as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            KvVal::U32(spec.feed_forward_length as u32),
        ),
        ("clip.vision.patch_size", KvVal::U32(spec.patch_size as u32)),
        ("clip.vision.image_size", KvVal::U32(280)),
        ("clip.vision.image_min_pixels", KvVal::U32(0)),
        ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
        ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
        (
            "clip.vision.attention.layer_norm_epsilon",
            KvVal::F32(spec.eps),
        ),
        (
            "clip.vision.projector.scale_factor",
            KvVal::U32(spec.scale_factor as u32),
        ),
        (
            "clip.vision.projection_dim",
            KvVal::U32(projection_dim as u32),
        ),
    ]
}

// ---------------------------------------------------------------------------
// Independent FP64 CPU Reference Implementation
// ---------------------------------------------------------------------------

fn ref_erf_f64(value: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max abs error <= 1.5e-7, matching Metal vision_erf).
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-x * x).exp())
}

fn ref_gelu_exact_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + ref_erf_f64(x * std::f64::consts::FRAC_1_SQRT_2))
}

fn ref_rmsnorm(x: &[f64], w: &[f64], rows: usize, width: usize, eps: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * width];
    for (src_row, dst_row) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let mean_sq = src_row.iter().map(|&v| v * v).sum::<f64>() / (width as f64);
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for ((&vx, &vw), dst) in src_row.iter().zip(w.iter()).zip(dst_row.iter_mut()) {
            *dst = vx * scale * vw;
        }
    }
    out
}

fn ref_linear(
    x: &[f64],
    w: &[f64],
    bias: Option<&[f64]>,
    rows: usize,
    out_f: usize,
    in_f: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_f];
    for (x_row, out_row) in x.chunks_exact(in_f).zip(out.chunks_exact_mut(out_f)) {
        for (o, (w_row, dst)) in w.chunks_exact(in_f).zip(out_row.iter_mut()).enumerate() {
            let mut acc = bias.map_or(0.0, |b| b[o]);
            for (&vx, &vw) in x_row.iter().zip(w_row.iter()) {
                acc += vx * vw;
            }
            *dst = acc;
        }
    }
    out
}

fn ref_vision_rope_2d(
    x: &mut [f64],
    patch_rows: usize,
    patch_cols: usize,
    heads: usize,
    head_dim: usize,
    theta: f64,
) {
    let half = head_dim / 2;
    let per_axis = half / 2;
    let stride = heads * head_dim;

    for (patch_idx, token_row) in x.chunks_exact_mut(stride).enumerate() {
        let py = (patch_idx / patch_cols) as f64;
        let px = (patch_idx % patch_cols) as f64;
        assert!(patch_idx < patch_rows * patch_cols);

        for head_slice in token_row.chunks_exact_mut(head_dim) {
            let (low_half, high_half) = head_slice.split_at_mut(half);
            for (low, (lo_val, hi_val)) in low_half.iter_mut().zip(high_half.iter_mut()).enumerate()
            {
                let p = (low % per_axis) as f64;
                let coord = if low < per_axis { py } else { px };
                let freq = theta.powf(-2.0 * p / (half as f64));
                let angle = coord * freq;
                let (s, c) = angle.sin_cos();
                let xl = *lo_val;
                let xh = *hi_val;
                *lo_val = xl * c - xh * s;
                *hi_val = xh * c + xl * s;
            }
        }
    }
}

fn ref_bidirectional_attn(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f64> {
    let stride = heads * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f64; rows * stride];

    for (r, out_row) in out.chunks_exact_mut(stride).enumerate() {
        let q_row = &q[r * stride..(r + 1) * stride];
        for h in 0..heads {
            let h_off = h * head_dim;
            let qh = &q_row[h_off..h_off + head_dim];
            let mut scores = Vec::with_capacity(rows);
            let mut max_s = f64::NEG_INFINITY;
            for k_row in k.chunks_exact(stride) {
                let kh = &k_row[h_off..h_off + head_dim];
                let dot: f64 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let out_h = &mut out_row[h_off..h_off + head_dim];
            for (&w, v_row) in scores.iter().zip(v.chunks_exact(stride)) {
                let prob = w / denom;
                let vh = &v_row[h_off..h_off + head_dim];
                for (dst, &vv) in out_h.iter_mut().zip(vh.iter()) {
                    *dst += prob * vv;
                }
            }
        }
    }
    out
}

impl RefModel {
    fn forward(&self, image: &PreprocessedDeepSeekV4Image) -> Vec<f64> {
        let p = self.spec.patch_size;
        let d = self.spec.embedding_length;
        let ff = self.spec.feed_forward_length;
        let heads = self.spec.num_heads;
        let head_dim = self.spec.head_dim();
        let eps = f64::from(self.spec.eps);
        let s = self.spec.scale_factor;
        let proj = self.spec.projection_dim;
        let grid = image.grid;
        let n_patches = grid.patch_rows * grid.patch_cols;
        let width = grid.best_width as usize;

        // 1. Patch Conv2D: HWC -> [n_patches, 3*P*P] in [c, dy, dx] order -> linear + bias.
        let mut patches = vec![0.0f64; n_patches * self.spec.patch_in()];
        for (patch_idx, patch_dst) in patches.chunks_exact_mut(self.spec.patch_in()).enumerate() {
            let py = patch_idx / grid.patch_cols;
            let px = patch_idx % grid.patch_cols;
            for c in 0..3 {
                for dy in 0..p {
                    for dx in 0..p {
                        let y = py * p + dy;
                        let x = px * p + dx;
                        patch_dst[c * (p * p) + dy * p + dx] =
                            f64::from(image.pixels_rgb[(y * width + x) * 3 + c]);
                    }
                }
            }
        }
        let mut x = ref_linear(
            &patches,
            &self.patch_w,
            Some(&self.patch_b),
            n_patches,
            d,
            self.spec.patch_in(),
        );

        // 2. ViT blocks.
        for blk in &self.blocks {
            let h = ref_rmsnorm(&x, &blk.ln1_w, n_patches, d, eps);
            let qkv = ref_linear(&h, &blk.qkv_w, Some(&blk.qkv_b), n_patches, 3 * d, d);
            let mut q = vec![0.0f64; n_patches * d];
            let mut k = vec![0.0f64; n_patches * d];
            let mut v = vec![0.0f64; n_patches * d];
            for (src, ((qd, kd), vd)) in qkv.chunks_exact(3 * d).zip(
                q.chunks_exact_mut(d)
                    .zip(k.chunks_exact_mut(d))
                    .zip(v.chunks_exact_mut(d)),
            ) {
                qd.copy_from_slice(&src[0..d]);
                kd.copy_from_slice(&src[d..2 * d]);
                vd.copy_from_slice(&src[2 * d..3 * d]);
            }
            ref_vision_rope_2d(
                &mut q,
                grid.patch_rows,
                grid.patch_cols,
                heads,
                head_dim,
                10_000.0,
            );
            ref_vision_rope_2d(
                &mut k,
                grid.patch_rows,
                grid.patch_cols,
                heads,
                head_dim,
                10_000.0,
            );
            let attn = ref_bidirectional_attn(&q, &k, &v, n_patches, heads, head_dim);
            let attn_out = ref_linear(&attn, &blk.out_w, Some(&blk.out_b), n_patches, d, d);
            for (dst, &delta) in x.iter_mut().zip(attn_out.iter()) {
                *dst += delta;
            }

            let h2 = ref_rmsnorm(&x, &blk.ln2_w, n_patches, d, eps);
            let gate = ref_linear(&h2, &blk.gate_w, None, n_patches, ff, d);
            let up = ref_linear(&h2, &blk.up_w, None, n_patches, ff, d);
            let swiglu: Vec<f64> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let ffn_out = ref_linear(&swiglu, &blk.down_w, None, n_patches, d, ff);
            for (dst, &delta) in x.iter_mut().zip(ffn_out.iter()) {
                *dst += delta;
            }
        }

        // 3. Post-RMSNorm.
        let vit_out = ref_rmsnorm(&x, &self.post_ln_w, n_patches, d, eps);

        // 4. Right/bottom zero-padded s x s spatial unfold (`c * s * s + dy * s + dx`).
        let n_grid = grid.merged_rows * grid.merged_cols;
        let aligner_in = self.spec.aligner_in();
        let mut unfolded = vec![0.0f64; n_grid * aligner_in];
        for (cell_idx, dst) in unfolded.chunks_exact_mut(aligner_in).enumerate() {
            let my = cell_idx / grid.merged_cols;
            let mx = cell_idx % grid.merged_cols;
            for c in 0..d {
                for dy in 0..s {
                    let py = my * s + dy;
                    for dx in 0..s {
                        let px = mx * s + dx;
                        if py < grid.patch_rows && px < grid.patch_cols {
                            dst[c * (s * s) + dy * s + dx] =
                                vit_out[(py * grid.patch_cols + px) * d + c];
                        }
                    }
                }
            }
        }

        // 5. Aligner 2-layer exact-ERF GELU MLP.
        let mut mid = ref_linear(
            &unfolded,
            &self.mm1_w,
            Some(&self.mm1_b),
            n_grid,
            proj,
            aligner_in,
        );
        for v in &mut mid {
            *v = ref_gelu_exact_f64(*v);
        }
        let aligned = ref_linear(&mid, &self.mm2_w, Some(&self.mm2_b), n_grid, proj, proj);

        // 6. Reading-order sentinel assembly:
        //    `[START] ([IMAGE]*merged_cols [NEWLINE])*merged_rows [END]`.
        let mut out = Vec::with_capacity(grid.token_count * proj);
        out.extend_from_slice(&self.img_start);
        for row in aligned.chunks_exact(grid.merged_cols * proj) {
            out.extend_from_slice(row);
            out.extend_from_slice(&self.image_newline);
        }
        out.extend_from_slice(&self.img_end);
        assert_eq!(out.len(), grid.token_count * proj);
        out
    }
}

// ---------------------------------------------------------------------------
// Metrics & Helpers
// ---------------------------------------------------------------------------

fn cosine_similarity(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let fa = f64::from(va);
        dot += fa * vb;
        na += fa * fa;
        nb += vb * vb;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&va, &vb)| (f64::from(va) - vb).abs())
        .fold(0.0f64, f64::max)
}

fn make_synthetic_image(
    width: u32,
    height: u32,
    seed: u64,
    cfg: &DeepSeekV4VisionPreprocessConfig,
) -> PreprocessedDeepSeekV4Image {
    let mut rng = Rng::new(seed);
    let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
    for byte in &mut rgb {
        *byte = (rng.next_u64() >> 56) as u8;
    }
    preprocess_rgb(&rgb, width, height, b"synthetic-rgb", cfg).expect("preprocess_rgb")
}

fn open_vision_device() -> Device {
    let kernels = required_deepseek_v4_vision_kernels();
    Device::open(&kernels).expect("open Metal device with deepseek41v vision kernels")
}

/// Minimal valid uncompressed RGB PNG encoder (CRC32 + zlib stored block + Adler32)
/// so `encode_image_bytes` tests run 100% offline with zero external dependencies.
fn encode_uncompressed_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        const MOD: u32 = 65_521;
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in data {
            a = (a + u32::from(byte)) % MOD;
            b = (b + a) % MOD;
        }
        (b << 16) | a
    }
    fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        let crc = crc32(&out[crc_start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let mut scanlines = Vec::with_capacity((height as usize) * (1 + (width as usize) * 3));
    for row in rgb.chunks_exact((width as usize) * 3) {
        scanlines.push(0u8); // filter type 0 (None)
        scanlines.extend_from_slice(row);
    }

    let mut zlib = Vec::new();
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: no dict, check bits valid (0x7801 % 31 == 0)
    let mut offset = 0usize;
    while offset < scanlines.len() {
        let chunk_len = (scanlines.len() - offset).min(65_535);
        let is_final = offset + chunk_len == scanlines.len();
        zlib.push(u8::from(is_final));
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&scanlines[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    zlib.extend_from_slice(&adler32(&scanlines).to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: Truecolor RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

// ---------------------------------------------------------------------------
// Parity, Negative-Control, and Validation Tests
// ---------------------------------------------------------------------------

#[test]
fn bf16_non_multiple_of_three_grid_matches_fp64_reference() {
    let device = open_vision_device();
    let spec = FixtureSpec::standard();
    let fixture = build_synthetic_mmproj("bf16_5x4", spec, MatrixMode::AllBf16, 0.0);

    let encoder = DeepSeekV4VisionEncoder::open(&device, &fixture.path, spec.projection_dim)
        .expect("open BF16 vision encoder");
    assert_eq!(encoder.precision(), MmprojPrecision::Bf16);
    assert!(encoder.resident_weight_bytes() > 0);
    assert_eq!(encoder.config().head_dim, 64);

    // 70x56 pixels -> 5x4 patches (non-multiple of 3 on BOTH axes) ->
    // right/bottom zero-padded 3x3 unfold -> 2x2 merged -> 2 * (2 + 1) + 2 = 8 tokens.
    let img = make_synthetic_image(70, 56, 0xCAFE_1111, &encoder.preprocess_config());
    assert_eq!((img.grid.patch_cols, img.grid.patch_rows), (5, 4));
    assert_eq!((img.grid.merged_cols, img.grid.merged_rows), (2, 2));
    assert_eq!(img.grid.token_count, 8);

    let gpu = encoder
        .encode_preprocessed(&device, &img)
        .expect("BF16 GPU encode_preprocessed");
    let cpu_raw = fixture.raw_ref.forward(&img);
    let cpu_deq = fixture.dequant_ref.forward(&img);
    assert_eq!(gpu.len(), 8 * spec.projection_dim);

    let cos_raw = cosine_similarity(&gpu, &cpu_raw);
    let cos_deq = cosine_similarity(&gpu, &cpu_deq);
    let max_err_deq = max_abs_diff(&gpu, &cpu_deq);
    eprintln!(
        "[vision_parity BF16 5x4] cos_raw={cos_raw:.7} cos_deq={cos_deq:.7} max_abs_deq={max_err_deq:.6e}"
    );
    assert!(cos_raw >= 0.999, "BF16 cos_raw {cos_raw} < 0.999");
    assert!(cos_deq >= 0.9995, "BF16 cos_deq {cos_deq} < 0.9995");
    assert!(max_err_deq < 5e-3, "BF16 max_abs_deq {max_err_deq} >= 5e-3");

    // Verify per-row parity across every image token AND exact sentinel rows:
    // row 0 = START, row 1..=2 = merged row 0, row 3 = NEWLINE,
    // row 4..=5 = merged row 1, row 6 = NEWLINE, row 7 = END.
    let proj = spec.projection_dim;
    for (row_idx, (gpu_row, ref_row)) in gpu
        .chunks_exact(proj)
        .zip(cpu_deq.chunks_exact(proj))
        .enumerate()
    {
        let row_cos = cosine_similarity(gpu_row, ref_row);
        let row_err = max_abs_diff(gpu_row, ref_row);
        assert!(
            row_cos >= 0.999,
            "BF16 row {row_idx} cos_sim {row_cos} < 0.999"
        );
        if matches!(row_idx, 0 | 3 | 6 | 7) {
            assert!(
                row_err == 0.0,
                "sentinel row {row_idx} must match bit-for-bit, got max_err={row_err}"
            );
        }
    }
}

#[test]
fn q8_0_and_mixed_precision_match_fp64_reference() {
    let device = open_vision_device();
    let spec = FixtureSpec::standard();

    // 1. All-Q8_0 fixture on 5x4 non-multiple-of-3 grid.
    let q8_fixture = build_synthetic_mmproj("q8_0_5x4", spec, MatrixMode::AllQ8_0, 0.0);
    let q8_enc = DeepSeekV4VisionEncoder::open(&device, &q8_fixture.path, spec.projection_dim)
        .expect("open Q8_0 vision encoder");
    assert_eq!(q8_enc.precision(), MmprojPrecision::Q8_0);
    assert!(q8_enc.resident_weight_bytes() > 0);

    let img = make_synthetic_image(70, 56, 0xCAFE_2222, &q8_enc.preprocess_config());
    let gpu = q8_enc
        .encode_preprocessed(&device, &img)
        .expect("Q8_0 GPU encode_preprocessed");
    let cpu_raw = q8_fixture.raw_ref.forward(&img);
    let cpu_deq = q8_fixture.dequant_ref.forward(&img);

    let cos_raw = cosine_similarity(&gpu, &cpu_raw);
    let cos_deq = cosine_similarity(&gpu, &cpu_deq);
    let max_err_deq = max_abs_diff(&gpu, &cpu_deq);
    eprintln!(
        "[vision_parity Q8_0 5x4] cos_raw={cos_raw:.7} cos_deq={cos_deq:.7} max_abs_deq={max_err_deq:.6e}"
    );
    assert!(cos_raw >= 0.995, "Q8_0 cos_raw {cos_raw} < 0.995");
    assert!(cos_deq >= 0.999, "Q8_0 cos_deq {cos_deq} < 0.999");
    assert!(max_err_deq < 5e-3, "Q8_0 max_abs_deq {max_err_deq} >= 5e-3");

    // 2. Mixed Q8_0 ViT + BF16 Aligner fixture (verifies per-tensor dispatch).
    let mixed_fixture =
        build_synthetic_mmproj("mixed_5x4", spec, MatrixMode::MixedVitQ8AlignerBf16, 0.0);
    let mixed_enc =
        DeepSeekV4VisionEncoder::open(&device, &mixed_fixture.path, spec.projection_dim)
            .expect("open mixed Q8_0/BF16 vision encoder");
    assert_eq!(mixed_enc.precision(), MmprojPrecision::Q8_0);
    let gpu_mixed = mixed_enc
        .encode_preprocessed(&device, &img)
        .expect("mixed GPU encode_preprocessed");
    let cpu_mixed_deq = mixed_fixture.dequant_ref.forward(&img);
    let cos_mixed = cosine_similarity(&gpu_mixed, &cpu_mixed_deq);
    assert!(
        cos_mixed >= 0.999,
        "mixed Q8_0/BF16 cos_deq {cos_mixed} < 0.999"
    );
}

#[test]
fn larger_grid_exercises_flash_attention_mma_d64_for_bf16_and_q8_0() {
    let device = open_vision_device();
    let spec = FixtureSpec::standard();

    // 140x112 pixels -> 10x8 = 80 patches (>= 64 triggers `vision_seg_attention_mma_d64`
    // and `bf16_matmul_tile_f32` / `ggml_q8_0_f16_matmul_m64`; 4x3 = 12 merged cells
    // >= 5 triggers aligner `Q8_0` `x_half` path -> 3 * (4 + 1) + 2 = 17 tokens).
    for (tag, mode, min_cos_raw) in [
        ("bf16_10x8", MatrixMode::AllBf16, 0.999),
        ("q8_0_10x8", MatrixMode::AllQ8_0, 0.995),
    ] {
        let fixture = build_synthetic_mmproj(tag, spec, mode, 0.0);
        let enc = DeepSeekV4VisionEncoder::open(&device, &fixture.path, spec.projection_dim)
            .expect("open encoder");
        let img = make_synthetic_image(140, 112, 0xBEEF_3333, &enc.preprocess_config());
        assert_eq!((img.grid.patch_cols, img.grid.patch_rows), (10, 8));
        assert_eq!((img.grid.merged_cols, img.grid.merged_rows), (4, 3));
        assert_eq!(img.grid.token_count, 17);

        let gpu = enc.encode_preprocessed(&device, &img).expect("GPU encode");
        let cpu_raw = fixture.raw_ref.forward(&img);
        let cpu_deq = fixture.dequant_ref.forward(&img);

        let cos_raw = cosine_similarity(&gpu, &cpu_raw);
        let cos_deq = cosine_similarity(&gpu, &cpu_deq);
        let max_err_deq = max_abs_diff(&gpu, &cpu_deq);
        eprintln!(
            "[vision_parity {tag}] cos_raw={cos_raw:.7} cos_deq={cos_deq:.7} max_abs_deq={max_err_deq:.6e}"
        );
        assert!(
            cos_raw >= min_cos_raw,
            "{tag}: cos_raw {cos_raw} < {min_cos_raw}"
        );
        assert!(cos_deq >= 0.999, "{tag}: cos_deq {cos_deq} < 0.999");
        assert!(
            max_err_deq < 5e-3,
            "{tag}: max_abs_deq {max_err_deq} >= 5e-3"
        );
    }
}

#[test]
fn negative_control_pixel_and_sentinel_perturbation_diverges() {
    let device = open_vision_device();
    let spec = FixtureSpec::standard();
    let base_fixture = build_synthetic_mmproj("neg_ctrl_base", spec, MatrixMode::AllBf16, 0.0);
    let perturbed_sentinel_fixture =
        build_synthetic_mmproj("neg_ctrl_newline", spec, MatrixMode::AllBf16, 1.5);

    let enc = DeepSeekV4VisionEncoder::open(&device, &base_fixture.path, spec.projection_dim)
        .expect("open base encoder");
    let img = make_synthetic_image(70, 56, 0xDEAD_4444, &enc.preprocess_config());
    let base_out = enc.encode_preprocessed(&device, &img).expect("base encode");

    // Perturbation 1: flip a block of pixels inside patch (0, 0) and confirm measurable divergence.
    let mut flipped_img = img.clone();
    for px in flipped_img.pixels_rgb.iter_mut().take(14 * 3) {
        *px = -*px;
    }
    let flipped_out = enc
        .encode_preprocessed(&device, &flipped_img)
        .expect("flipped encode");
    let proj = spec.projection_dim;
    let first_img_row_diff: f32 = base_out[proj..2 * proj]
        .iter()
        .zip(flipped_out[proj..2 * proj].iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        first_img_row_diff > 1e-2,
        "flipping input patch pixels must measurably change image embeddings, got {first_img_row_diff}"
    );
    // Sentinel row 0 (START) must remain invariant under pixel flip.
    assert_eq!(&base_out[0..proj], &flipped_out[0..proj]);

    // Perturbation 2: shifting `v.image_newline` changes newline rows and breaks parity with base.
    let enc_nl = DeepSeekV4VisionEncoder::open(
        &device,
        &perturbed_sentinel_fixture.path,
        spec.projection_dim,
    )
    .expect("open perturbed sentinel encoder");
    let nl_out = enc_nl
        .encode_preprocessed(&device, &img)
        .expect("perturbed newline encode");
    let base_ref = base_fixture.dequant_ref.forward(&img);
    let nl_cos = cosine_similarity(&nl_out, &base_ref);
    assert!(
        nl_cos < 0.90,
        "perturbing image_newline sentinel must break parity, got cos_sim={nl_cos}"
    );
}

#[test]
fn encode_image_bytes_roundtrips_png_and_enforces_decoded_budget() {
    let device = open_vision_device();
    let spec = FixtureSpec::standard();
    let fixture = build_synthetic_mmproj("png_roundtrip", spec, MatrixMode::AllBf16, 0.0);
    let enc = DeepSeekV4VisionEncoder::open(&device, &fixture.path, spec.projection_dim)
        .expect("open encoder");

    let w = 42u32;
    let h = 28u32;
    let mut rng = Rng::new(0x5151_5555);
    let rgb: Vec<u8> = (0..(w as usize * h as usize * 3))
        .map(|_| (rng.next_u64() >> 56) as u8)
        .collect();
    let png = encode_uncompressed_rgb_png(w, h, &rgb);

    // Budget smaller than decoded RGB footprint must fail before GPU dispatch.
    let budget_err = enc
        .encode_image_bytes(&device, &png, 16)
        .expect_err("tiny decoded budget must fail");
    assert!(
        matches!(budget_err, DeepSeekV4VisionError::Preprocess(_)),
        "expected Preprocess error, got {budget_err:?}"
    );

    let (prepared, embeddings) = enc
        .encode_image_bytes(&device, &png, 1024 * 1024)
        .expect("encode_image_bytes PNG");
    assert_eq!((prepared.grid.patch_cols, prepared.grid.patch_rows), (3, 2));
    assert_eq!(
        (prepared.grid.merged_cols, prepared.grid.merged_rows),
        (1, 1)
    );
    assert_eq!(prepared.grid.token_count, 4);

    let cpu_deq = fixture.dequant_ref.forward(&prepared);
    let cos = cosine_similarity(&embeddings, &cpu_deq);
    assert!(cos >= 0.9995, "PNG roundtrip cos_sim {cos} < 0.9995");
}

#[test]
fn load_time_validation_rejects_malformed_mmproj_fixtures() {
    let device = open_vision_device();
    let spec = FixtureSpec::standard();

    // 1. Wrong projector_type.
    {
        let dir = TempDirGuard(unique_temp_dir("bad_proj_type"));
        let path = dir.0.join("bad.gguf");
        let kvs = default_mmproj_kvs(spec, "qwen2vl", spec.projection_dim);
        let dummy = vec![TensorEntry {
            name: "mm.1.weight".to_owned(),
            dims: vec![128, 128],
            ggml_type: GgmlType::Bf16,
            data: vec![0u8; 128 * 128 * 2],
        }];
        write_gguf_file(&path, &kvs, &dummy);
        let err = DeepSeekV4VisionEncoder::open(&device, &path, spec.projection_dim)
            .err()
            .expect("wrong projector_type must fail");
        assert!(
            matches!(err, DeepSeekV4VisionError::Config(_)),
            "expected Config error for wrong projector_type, got {err:?}"
        );
    }

    // 2. Mismatched projection_dim vs backbone hidden_size.
    {
        let fixture = build_synthetic_mmproj("bad_proj_dim", spec, MatrixMode::AllBf16, 0.0);
        let err = DeepSeekV4VisionEncoder::open(&device, &fixture.path, 5120)
            .err()
            .expect("mismatched projection_dim must fail");
        assert!(
            matches!(err, DeepSeekV4VisionError::Config(_)),
            "expected Config error for projection_dim mismatch, got {err:?}"
        );
    }

    // 3. Missing required tensor (`v.image_newline`).
    {
        let dir = TempDirGuard(unique_temp_dir("missing_tensor"));
        let path = dir.0.join("missing.gguf");
        let kvs = default_mmproj_kvs(spec, VISION_PROJECTOR_TYPE, spec.projection_dim);
        let tensors = vec![TensorEntry {
            name: "mm.1.weight".to_owned(),
            dims: vec![spec.aligner_in() as u64, spec.projection_dim as u64],
            ggml_type: GgmlType::Bf16,
            data: vec![0u8; spec.aligner_in() * spec.projection_dim * 2],
        }];
        write_gguf_file(&path, &kvs, &tensors);
        let err = DeepSeekV4VisionEncoder::open(&device, &path, spec.projection_dim)
            .err()
            .expect("missing required tensors must fail");
        assert!(
            matches!(err, DeepSeekV4VisionError::MissingTensor(ref name) if name == "v.patch_embd.weight"),
            "expected MissingTensor(v.patch_embd.weight), got {err:?}"
        );
    }

    // 4. Bad tensor shape (`v.patch_embd.bias` wrong length).
    {
        let dir = TempDirGuard(unique_temp_dir("bad_shape"));
        let path = dir.0.join("bad_shape.gguf");
        let kvs = default_mmproj_kvs(spec, VISION_PROJECTOR_TYPE, spec.projection_dim);
        let tensors = vec![
            TensorEntry {
                name: "v.patch_embd.weight".to_owned(),
                dims: vec![
                    spec.patch_size as u64,
                    spec.patch_size as u64,
                    3,
                    spec.embedding_length as u64,
                ],
                ggml_type: GgmlType::F32,
                data: vec![0u8; spec.patch_in() * spec.embedding_length * 4],
            },
            TensorEntry {
                name: "v.patch_embd.bias".to_owned(),
                dims: vec![(spec.embedding_length + 4) as u64],
                ggml_type: GgmlType::F32,
                data: vec![0u8; (spec.embedding_length + 4) * 4],
            },
            TensorEntry {
                name: "mm.1.weight".to_owned(),
                dims: vec![spec.aligner_in() as u64, spec.projection_dim as u64],
                ggml_type: GgmlType::Bf16,
                data: vec![0u8; spec.aligner_in() * spec.projection_dim * 2],
            },
        ];
        write_gguf_file(&path, &kvs, &tensors);
        let err = DeepSeekV4VisionEncoder::open(&device, &path, spec.projection_dim)
            .err()
            .expect("bad shape must fail");
        assert!(
            matches!(err, DeepSeekV4VisionError::ShapeMismatch { ref tensor, .. } if tensor == "v.patch_embd.bias"),
            "expected ShapeMismatch on v.patch_embd.bias, got {err:?}"
        );
    }

    // 5. Unsupported matrix dtype (`F16` on `mm.1.weight`).
    {
        let dir = TempDirGuard(unique_temp_dir("bad_dtype"));
        let path = dir.0.join("bad_dtype.gguf");
        let kvs = default_mmproj_kvs(spec, VISION_PROJECTOR_TYPE, spec.projection_dim);
        let tensors = vec![TensorEntry {
            name: "mm.1.weight".to_owned(),
            dims: vec![spec.aligner_in() as u64, spec.projection_dim as u64],
            ggml_type: GgmlType::F16,
            data: vec![0u8; spec.aligner_in() * spec.projection_dim * 2],
        }];
        write_gguf_file(&path, &kvs, &tensors);
        let err = DeepSeekV4VisionEncoder::open(&device, &path, spec.projection_dim)
            .err()
            .expect("F16 matrix dtype must fail");
        assert!(
            matches!(err, DeepSeekV4VisionError::Gguf(_)),
            "expected Gguf error for F16 matrix dtype, got {err:?}"
        );
    }

    // 6. Malformed PreprocessedDeepSeekV4Image pixel length is rejected without panicking.
    {
        let fixture = build_synthetic_mmproj("bad_input", spec, MatrixMode::AllBf16, 0.0);
        let enc = DeepSeekV4VisionEncoder::open(&device, &fixture.path, spec.projection_dim)
            .expect("open encoder");
        let mut bad_img = make_synthetic_image(70, 56, 0x1234, &enc.preprocess_config());
        bad_img.pixels_rgb.pop();
        let err = enc
            .encode_preprocessed(&device, &bad_img)
            .expect_err("truncated pixels_rgb must fail");
        assert!(
            matches!(err, DeepSeekV4VisionError::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }
}
