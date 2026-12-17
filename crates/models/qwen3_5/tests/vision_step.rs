//! The vision-tower step on the committed fixture directory.
//!
//! Six tests, named for the boundary they pin. The first and fifth are
//! pure CPU tests that build the config and the M-RoPE selector from a
//! fixture alone. The other four reach for the Metal device.
//!
//! ## Device gate (T17 R2 / R2B / R2C)
//!
//! Every device-side test is marked `#[ignore]` and funnels through the
//! prerequisite gate stack before any Metal call:
//!
//! 1. **fixture present** — short-circuits with a panic naming the missing
//!    `config.json` if the directory is gone or pointed elsewhere.
//! 2. **Metal device present** — `metal::nn::Device::open(&[])` is the
//!    real API; on a host with no GPU it returns `Err(GpuError::NoDevice)`
//!    and the helper panics with the test name in the message.
//! 3. **reference present** (F2 fix in R2B) — `vision_step_ref.bin` next to
//!    the fixture; if missing, the test names itself and the path and
//!    refuses to report a green pass. The file is owned by `generate.py`
//!    per the R2 design note; absent the worker that produces it, this
//!    gate keeps the comparison test from silently passing on an empty `Vec`.
//!
//! The order is fixed: fixture → device → reference. A missing fixture
//! never reaches the device probe; a missing reference never reaches the
//! encode dispatch.
//!
//! ## Why `encode_vision_tower`, not `forward_visual_block`
//!
//! The R2 implementation called `Model::forward_visual_block` with a no-op
//! tail closure and a single-row visual-features buffer, swallowing the
//! `Result`. R2B replaced it with `qwen3_5::vision::encode_vision_tower`
//! (vision.rs:2315, pub), binding a real `TowerWeightSet` over a
//! real plan. R2C closes the loop: the weight set is now bound to
//! **real fixture tensors** through `Weights::preserved` + `read_f32`
//! + a device-buffer upload — no 1-byte placeholders remain.
//!
//! `Result<(), VisionPlanError>` is `expect`-named. The `let _ = result`
//! pattern is the silent-acceptance smell the round of reviews was
//! pointing at.
//!
//! The compile-only nature of these tests (every device test is
//! `#[ignore]`d) keeps the 879 MiB BF16 → ~1.7 GB f32 device upload from
//! running in this stage. The wiring remains signature-correct so the
//! body is honest about its intent: when the device gate eventually
//! passes, the encode should run against fixture weights, not
//! against garbage.

use std::path::{Path, PathBuf};

use qwen3_5::config::{Config, VisualError};
use qwen3_5::safetensors::Dtype;
use qwen3_5::vision::{
    encode_vision_tower, merger_tensor_keys, merger_tensor_keys_for, plan_vision_tower,
    plan_vision_tower_for, validate_visual_schema, validate_visual_schema_for, visual_tensor_count,
    visual_tensor_keys, BlockWeights, TowerWeightSet, VisionGrid, VisionResolverError,
    VisionResolverReport, VISION_BLOCK_COUNT, VISION_FUSED_QKV_OUT, VISION_HIDDEN,
    VISION_MERGER_FC_WIDTH, VISION_MLP, VISION_OUT_HIDDEN, VISION_PATCH_INPUT_COLUMNS,
    VISION_TOWER_KERNELS,
};

/// The committed fixture directory, or an override via env.
///
/// `GENIE_FIXTURE_Q4_OVERRIDE` exists so a host without the committed
/// fixture (or a host that wants to verify the loud-fail path) can point
/// elsewhere. The override is honored verbatim — the helper that
/// consumes it panics on missing `config.json` exactly the same way.
fn fixture() -> PathBuf {
    match std::env::var("GENIE_FIXTURE_Q4_OVERRIDE") {
        Ok(override_path) if !override_path.is_empty() => PathBuf::from(override_path),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4"),
    }
}

/// Panic with a name-tagged message if the fixture directory does not
/// carry a `config.json`. Must run before the device probe so that a
/// missing fixture never reaches Metal.
fn require_fixture_q4(test_name: &str, fixture: &Path) {
    let config = fixture.join("config.json");
    if !config.is_file() {
        panic!(
            "{test_name}: missing prerequisite fixture at {fixture:?} \
             (no {config:?}); cannot report unexecuted acceptance as a pass"
        );
    }
}

/// Panic with a name-tagged message if no Metal device is available.
/// Uses the real API `metal::nn::Device::open(&[])`; on a host with
/// no GPU this returns `Err(GpuError::NoDevice)`.
fn require_metal_device(test_name: &str) {
    match metal::nn::Device::open(&[]) {
        Ok(_device) => {}
        Err(error) => panic!(
            "{test_name}: missing prerequisite Metal device ({error}); \
             cannot report unexecuted acceptance as a pass"
        ),
    }
}

/// Panic with a name-tagged message if the reference file is absent.
/// The reference is part of the test's own prerequisites; its absence
/// is the worker's signal that `generate.py` hasn't yet produced it,
/// not the test's signal to silently pass.
fn require_reference(test_name: &str, reference_path: &Path) {
    if !reference_path.is_file() {
        panic!(
            "{test_name}: missing prerequisite reference at {reference_path:?}; \
             cannot report unexecuted acceptance as a pass"
        );
    }
}

/// One uploaded visual-tensor buffer, indexed by the role its source
/// tensor plays in the schema. Every entry here corresponds to one row
/// of `qwen3_5::vision::visual_tensor_keys` (header), one block row of
/// `block_tensor_keys`/`block_mlp_keys` (private, mirrored here), or
/// one row of `merger_tensor_keys`. The fixture carries all 333 rows;
/// `pos_embed_weight` is on the schema but **not** a field on
/// `TowerWeightSet`, so it lands here for the count check but is not
/// surfaced to `encode_vision_tower`.
struct TowerBuckets<'a> {
    /// `model.visual.patch_embed.proj.weight` — bound into `TowerWeightSet`.
    patch_embed_weight: &'a metal::nn::Buffer,
    /// `model.visual.patch_embed.proj.bias` — bound into `TowerWeightSet`.
    patch_embed_bias: &'a metal::nn::Buffer,
    /// `model.visual.pos_embed.weight` — schema-declared, but `encode_vision_tower`
    /// does not consume it; we still load it so the count check reaches 333.
    #[allow(dead_code)]
    pos_embed_weight: &'a metal::nn::Buffer,
    /// 27 blocks × 12 tensors, in the order uploaded by `load_tower_buckets`.
    blocks: [BlockWeights<'a>; VISION_BLOCK_COUNT],
    /// 6 merger tensors, in `merger_tensor_keys()` order.
    merger_norm_weight: &'a metal::nn::Buffer,
    merger_norm_bias: &'a metal::nn::Buffer,
    merger_fc1_weight: &'a metal::nn::Buffer,
    merger_fc1_bias: &'a metal::nn::Buffer,
    merger_fc2_weight: &'a metal::nn::Buffer,
    merger_fc2_bias: &'a metal::nn::Buffer,
}

impl<'a> TowerBuckets<'a> {
    /// Project the bucket references into the `TowerWeightSet` shape
    /// `encode_vision_tower` expects. `pos_embed_weight` is dropped on
    /// the floor — it lives on the schema but not on the encode path.
    fn as_tower_weight_set(&'a self) -> TowerWeightSet<'a> {
        TowerWeightSet {
            patch_embed_weight: self.patch_embed_weight,
            patch_embed_bias: self.patch_embed_bias,
            blocks: &self.blocks,
            merger_norm_weight: self.merger_norm_weight,
            merger_norm_bias: self.merger_norm_bias,
            merger_fc1_weight: self.merger_fc1_weight,
            merger_fc1_bias: self.merger_fc1_bias,
            merger_fc2_weight: self.merger_fc2_weight,
            merger_fc2_bias: self.merger_fc2_bias,
        }
    }
}

/// What consumer kernel reads the device buffer for a visual tensor.
///
/// R12C classifies by **consumer kernel**, not by tensor-name suffix:
/// the dtype is chosen by what the kernel reads, and the kernel's
/// read width is fixed. A wrong name-suffix rule happens to agree for
/// most tensors but diverges for `*norm*.weight` (suffix says Bf16,
/// kernel reads float) and for `pos_embed.weight` (suffix says Bf16,
/// no kernel reads it at all). Counting is therefore per class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BufferClass {
    /// `bf16_tile_matmul_partial` reads `ushort` per element. Tensor
    /// is uploaded raw (`prod * 2` bytes, no host-side conversion).
    WeightBf16,
    /// `encode_vision_bias` / `encode_vision_layer_norm` read `float`
    /// per element. Tensor is BF16-upcast to f32 on the host
    /// (`prod * 4` bytes).
    AffineF32,
    /// No consumer kernel. Uploaded only so the visual tensor count
    /// reaches 333 (`pos_embed.weight` is on the schema and not bound
    /// to the encode path). The upload path mirrors `WeightBf16` —
    /// raw BF16, no conversion — since the buffer is never read.
    WitnessBf16,
}

fn classify_buffer_class(name: &str) -> BufferClass {
    // The single witness: not consumed by any kernel, only used for
    // the count check.
    if name == "model.visual.pos_embed.weight" {
        return BufferClass::WitnessBf16;
    }
    // Every `.bias` and every `*norm*.weight` is an affine read by
    // `encode_vision_bias` (bias) or `encode_vision_layer_norm`
    // (norm weight + bias). The norm-weight case is the one where
    // name-suffix classification would mis-classify as Bf16.
    if name.ends_with(".bias")
        || name.ends_with(".norm1.weight")
        || name.ends_with(".norm2.weight")
        || name == "model.visual.merger.norm.weight"
    {
        return BufferClass::AffineF32;
    }
    // Everything else with `.weight` is a matmul weight read by
    // `bf16_tile_matmul_partial`.
    BufferClass::WeightBf16
}

/// Resolve one tensor to a device buffer and push it into `buffers_out`,
/// returning the index of the new buffer. `class` is the
/// consumer-kernel classification (see [`BufferClass`]).
///
/// * `BufferClass::WeightBf16` and `BufferClass::WitnessBf16` —
///
///   **BF16 raw upload.** The tensor's raw 16-bit patterns are
///   written verbatim, so the device buffer holds `prod * 2` bytes.
///   The matmul seam reads `ushort` per element and runs the kernel's
///   own `bf16_tile_to_f32` on each ushort inside the kernel; the
///   host path must not pre-upcast or the kernel sees the lower 16
///   bits of each f32 (the uniform-buffer bug R11B fingerprint
///   exposed). The witness case never reads its buffer, so the same
///   upload path is correct for it by construction.
/// * `BufferClass::AffineF32` — **biases and norms.** The bias /
///
///   norm kernel reads `float` per element, so the host path upcasts
///   via `read_f32` and writes 4-byte f32 values, giving a device
///   buffer of `prod * 4` bytes. The converted bytes are uploaded;
///   the original BF16 file bytes are discarded after the upcast.
///
///
/// **R12B length pin:** the F32 class length pin compares the
/// **converted** bytes (`prod * 4`) — not the raw file bytes
/// (`prod * 2`). Both pins are loud at this seam.
fn upload_one(
    device: &metal::nn::Device,
    weights: &qwen3_5::weights::Weights,
    name: &str,
    shape: &[usize],
    class: BufferClass,
    buffers_out: &mut Vec<metal::nn::Buffer>,
) -> usize {
    let tensor = weights.preserved(name, shape).unwrap_or_else(|error| {
        panic!("upload_one({name}): schema pin (name, shape) failed: {error:?}")
    });
    let expected_count: usize = shape.iter().product();

    // File dtype pin: every visual fixture tensor is BF16 on disk.
    assert_eq!(
        tensor.dtype,
        Dtype::Bf16,
        "upload_one({name}): every visual fixture tensor is BF16 on disk; got {:?}",
        tensor.dtype
    );
    // File-bytes length pin: raw tensor bytes must equal prod × 2.
    assert_eq!(
        tensor.bytes.len(),
        expected_count * Dtype::Bf16.width(),
        "upload_one({name}): tensor.bytes (raw BF16) len {} != prod(shape) {} × Bf16.width() {}",
        tensor.bytes.len(),
        expected_count,
        Dtype::Bf16.width(),
    );

    match class {
        BufferClass::WeightBf16 | BufferClass::WitnessBf16 => {
            // Weights / witness class: device buffer carries the raw
            // BF16 file bytes verbatim. Size = prod × 2.
            let nbytes = tensor.bytes.len();
            let mut buf = device.buffer(nbytes).unwrap_or_else(|error| {
                panic!("upload_one({name}): device.buffer({nbytes}) failed: {error}")
            });
            buf.write_bytes(tensor.bytes).unwrap_or_else(|error| {
                panic!("upload_one({name}): buffer.write_bytes({nbytes}) failed: {error}")
            });
            buffers_out.push(buf);
            buffers_out.len() - 1
        }
        BufferClass::AffineF32 => {
            // Affine class: upcast BF16 → f32 on the host. `read_f32`
            // is exact for this conversion (BF16 is f32 with the lower
            // 16 mantissa bits cleared).
            let bytes_f32: Vec<f32> = weights.read_f32(tensor);
            assert_eq!(
                bytes_f32.len(),
                expected_count,
                "upload_one({name}): read_f32 length {} != prod(shape) {} (AffineF32 class)",
                bytes_f32.len(),
                expected_count,
            );
            let nbytes = bytes_f32.len() * std::mem::size_of::<f32>();
            let mut buf = device.buffer(nbytes).unwrap_or_else(|error| {
                panic!("upload_one({name}): device.buffer({nbytes}) failed: {error}")
            });
            buf.write_f32(&bytes_f32).unwrap_or_else(|error| {
                panic!("upload_one({name}): buffer.write_f32({nbytes}) failed: {error}")
            });
            buffers_out.push(buf);
            buffers_out.len() - 1
        }
    }
}

/// Load every fixture visual tensor to the device and bind the result
/// into `TowerBuckets`. The order of pushes into `buffers_out` is:
///
/// * 3 header tensors (`visual_tensor_keys` order)
/// * 27 × 12 block tensors (block / block_mlp order, mirrored from the
///
///   private schema builders; both produce `[norm1.w, norm1.b,
///   norm2.w, norm2.b, qkv.w, qkv.b, proj.w, proj.b, fc1.w, fc1.b,
///   fc2.w, fc2.b]` for each block index)
/// * 6 merger tensors (`merger_tensor_keys` order)
///
///
///
/// Total = `visual_tensor_count()` = 333.
///
/// **R12C consumer-kernel classification (closes the R11B
/// uniform-f32-vs-BF16-matmul bug + the R12 name-suffix
/// misclassification for `*norm*.weight`):**
///
/// * `BufferClass::WeightBf16` — matmul weights consumed by
///
///   `bf16_tile_matmul_partial`. Device buffer is raw BF16,
///   `prod * 2` bytes.
/// * `BufferClass::AffineF32` — biases and LayerNorm affines
///
///   consumed by `encode_vision_bias` / `encode_vision_layer_norm`.
///   Device buffer is BF16-upcast f32, `prod * 4` bytes.
/// * `BufferClass::WitnessBf16` — `pos_embed.weight` only. Not consumed
///
///
/// by any kernel; uploaded raw BF16 for the count check.
///
/// Per-class counts asserted:
/// * `WeightBf16`:  111   (27×4 block matmul weights + 2 merger
///   matmul weights + 1 header matmul weight =
///   patch_embed.proj.weight)
/// * `AffineF32`:   221   (27×8 block affines + 4 merger affines +
///   1 header affine = patch_embed.proj.bias)
/// * `WitnessBf16`:   1   (pos_embed.weight)
///
///
///
/// Sum = 333 = `visual_tensor_count()`.
///
/// `upload_one` enforces the file dtype is always `Bf16` (the visual
/// schema pin) and asserts the per-class byte-count pin before
/// writing, so a stray non-BF16 visual tensor, a count-skewed payload,
/// or a misclassified class is loud at this seam.
fn load_tower_buckets<'a>(
    device: &metal::nn::Device,
    weights: &qwen3_5::weights::Weights,
    buffers_out: &'a mut Vec<metal::nn::Buffer>,
) -> (TowerBuckets<'a>, usize) {
    // Three phases: (1) push every byte into `buffers_out`, (2) capture
    // counts, (3) bind references. Mixing (1) and (3) re-borrows the
    // `&mut Vec` while the shared refs in `TowerBuckets` are still
    // alive, which the borrow checker rightly rejects. Keeping the
    // phases sequential is the clean way out.

    // ----- Phase 1: push every block tensor into the vec.
    let mut count_weight_bf16: usize = 0;
    let mut count_affine_f32: usize = 0;
    let mut count_witness_bf16: usize = 0;
    let mut bump = |class: BufferClass| match class {
        BufferClass::WeightBf16 => count_weight_bf16 += 1,
        BufferClass::AffineF32 => count_affine_f32 += 1,
        BufferClass::WitnessBf16 => count_witness_bf16 += 1,
    };

    for index in 0..VISION_BLOCK_COUNT {
        let root = format!("model.visual.blocks.{index}");
        // LayerNorm affines (kernel reads float).
        let c1 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.norm1.weight"),
            &[VISION_HIDDEN],
            c1,
            buffers_out,
        );
        bump(c1);
        let c2 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.norm1.bias"),
            &[VISION_HIDDEN],
            c2,
            buffers_out,
        );
        bump(c2);
        let c3 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.norm2.weight"),
            &[VISION_HIDDEN],
            c3,
            buffers_out,
        );
        bump(c3);
        let c4 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.norm2.bias"),
            &[VISION_HIDDEN],
            c4,
            buffers_out,
        );
        bump(c4);
        // Matmul weights (kernel reads ushort; raw BF16 upload).
        let c5 = BufferClass::WeightBf16;
        upload_one(
            device,
            weights,
            &format!("{root}.attn.qkv.weight"),
            &[VISION_FUSED_QKV_OUT, VISION_HIDDEN],
            c5,
            buffers_out,
        );
        bump(c5);
        let c6 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.attn.qkv.bias"),
            &[VISION_FUSED_QKV_OUT],
            c6,
            buffers_out,
        );
        bump(c6);
        let c7 = BufferClass::WeightBf16;
        upload_one(
            device,
            weights,
            &format!("{root}.attn.proj.weight"),
            &[VISION_HIDDEN, VISION_HIDDEN],
            c7,
            buffers_out,
        );
        bump(c7);
        let c8 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.attn.proj.bias"),
            &[VISION_HIDDEN],
            c8,
            buffers_out,
        );
        bump(c8);
        let c9 = BufferClass::WeightBf16;
        upload_one(
            device,
            weights,
            &format!("{root}.mlp.linear_fc1.weight"),
            &[VISION_MLP, VISION_HIDDEN],
            c9,
            buffers_out,
        );
        bump(c9);
        let c10 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.mlp.linear_fc1.bias"),
            &[VISION_MLP],
            c10,
            buffers_out,
        );
        bump(c10);
        let c11 = BufferClass::WeightBf16;
        upload_one(
            device,
            weights,
            &format!("{root}.mlp.linear_fc2.weight"),
            &[VISION_HIDDEN, VISION_MLP],
            c11,
            buffers_out,
        );
        bump(c11);
        let c12 = BufferClass::AffineF32;
        upload_one(
            device,
            weights,
            &format!("{root}.mlp.linear_fc2.bias"),
            &[VISION_HIDDEN],
            c12,
            buffers_out,
        );
        bump(c12);
    }
    assert_eq!(
        buffers_out.len(),
        VISION_BLOCK_COUNT * 12,
        "block push phase uploaded exactly 27 × 12 tensors"
    );

    // ----- Phase 2: header (3 tensors) and merger (6 tensors). Sequence
    // matters: header first (TowerWeightSet binds its 2 header slots at
    // index 0 and 1, leaving pos_embed at 2 for the count check), then
    // merger at the tail of the vec.
    //
    // R12C classification is by consumer kernel — `classify_buffer_class`
    // is the single source of truth, used for both header and merger.
    for (name, shape, _file_dtype) in visual_tensor_keys().iter().copied() {
        let class = classify_buffer_class(name);
        upload_one(device, weights, name, shape, class, buffers_out);
        bump(class);
    }
    let header_count = buffers_out.len() - VISION_BLOCK_COUNT * 12;
    assert_eq!(header_count, 3, "3 header tensors pushed after the blocks");
    for (name, shape, _file_dtype) in merger_tensor_keys().iter().copied() {
        let class = classify_buffer_class(name);
        upload_one(device, weights, name, shape, class, buffers_out);
        bump(class);
    }
    let merger_count = buffers_out.len() - (VISION_BLOCK_COUNT * 12 + 3);
    assert_eq!(merger_count, 6, "6 merger tensors pushed after the header");

    // ----- Per-class count assertion (R12C): 111 / 221 / 1 / 333.
    assert_eq!(
        count_weight_bf16, 111,
        "WeightBf16 count: 27×4 block matmul weights + 2 merger matmul weights + 1 header patch_embed.proj.weight = 111"
    );
    assert_eq!(
        count_affine_f32, 221,
        "AffineF32 count: 27×8 block affines + 4 merger affines + 1 header patch_embed.proj.bias = 221"
    );
    assert_eq!(
        count_witness_bf16, 1,
        "WitnessBf16 count: pos_embed.weight only = 1"
    );
    assert_eq!(
        count_weight_bf16 + count_affine_f32 + count_witness_bf16,
        VISION_BLOCK_COUNT * 12 + 3 + 6,
        "per-class sum equals 27*12 + 3 header + 6 merger = 333"
    );

    // ----- Phase 3: capture the final count before taking any shared
    // borrows that survive past the function's return.
    let total = buffers_out.len();
    assert_eq!(
        total,
        visual_tensor_count(),
        "buffers_out reached 333 = visual_tensor_count()"
    );

    // ----- Phase 4: bind references into TowerBuckets. Index layout
    // after the three push phases:
    //   [0 .. 324)            : 27 × 12 block tensors in upload order
    //   [324 .. 327)          : header (patch_embed w, bias, pos_embed)
    //   [327 .. 333)          : merger (norm, fc1, fc2 × {w,b})
    const HEADER_OFFSET: usize = VISION_BLOCK_COUNT * 12;
    const MERGER_OFFSET: usize = HEADER_OFFSET + 3;

    let blocks: [BlockWeights<'_>; VISION_BLOCK_COUNT] = std::array::from_fn(|index| {
        let base = index * 12;
        BlockWeights {
            norm1_weight: &buffers_out[base],
            norm1_bias: &buffers_out[base + 1],
            norm2_weight: &buffers_out[base + 2],
            norm2_bias: &buffers_out[base + 3],
            qkv_weight: &buffers_out[base + 4],
            qkv_bias: &buffers_out[base + 5],
            attn_proj_weight: &buffers_out[base + 6],
            attn_proj_bias: &buffers_out[base + 7],
            fc1_weight: &buffers_out[base + 8],
            fc1_bias: &buffers_out[base + 9],
            fc2_weight: &buffers_out[base + 10],
            fc2_bias: &buffers_out[base + 11],
        }
    });
    let patch_embed_weight: &'a metal::nn::Buffer = &buffers_out[HEADER_OFFSET];
    let patch_embed_bias: &'a metal::nn::Buffer = &buffers_out[HEADER_OFFSET + 1];
    let pos_embed_weight: &'a metal::nn::Buffer = &buffers_out[HEADER_OFFSET + 2];
    let merger_norm_weight: &'a metal::nn::Buffer = &buffers_out[MERGER_OFFSET];
    let merger_norm_bias: &'a metal::nn::Buffer = &buffers_out[MERGER_OFFSET + 1];
    let merger_fc1_weight: &'a metal::nn::Buffer = &buffers_out[MERGER_OFFSET + 2];
    let merger_fc1_bias: &'a metal::nn::Buffer = &buffers_out[MERGER_OFFSET + 3];
    let merger_fc2_weight: &'a metal::nn::Buffer = &buffers_out[MERGER_OFFSET + 4];
    let merger_fc2_bias: &'a metal::nn::Buffer = &buffers_out[MERGER_OFFSET + 5];

    (
        TowerBuckets {
            patch_embed_weight,
            patch_embed_bias,
            pos_embed_weight,
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            merger_fc1_weight,
            merger_fc1_bias,
            merger_fc2_weight,
            merger_fc2_bias,
        },
        total,
    )
}

/// R12 Z3 — every visual fixture tensor is BF16 on disk and its
/// on-disk byte count equals `Dtype::Bf16.width() * prod(shape)`.
///
/// This is the file-side invariant `upload_one` enforces (the dtype
/// pin and the size pin) before any device write happens. Exercising it
/// here keeps the test path honest: a wrong file dtype or a
/// `header_declared_bytes ≠ actual_bytes` mismatch is loud at load
/// time, not at encode time.
///
/// The full dtype split (file vs. device buffer) is the R12 fix; this
/// CPU-only 钉测 covers the read-side invariants the device-side
/// `upload_one` relies on. Compile-only via the same test path as the
/// other vision_step tests; no device probe.
#[test]
fn every_visual_fixture_tensor_is_bf16_with_size_matching_dtype_width() {
    use qwen3_5::safetensors::Dtype;

    let weights = qwen3_5::weights::Weights::open(&fixture())
        .expect("the committed fixture-q4 directory opens");
    let mut total: usize = 0;

    // Block tensors: 27 × 12 per the per-block push loop in
    // `load_tower_buckets`.
    for index in 0..VISION_BLOCK_COUNT {
        let root = format!("model.visual.blocks.{index}");
        for (suffix, shape) in [
            ("norm1.weight", &[VISION_HIDDEN][..]),
            ("norm1.bias", &[VISION_HIDDEN][..]),
            ("norm2.weight", &[VISION_HIDDEN][..]),
            ("norm2.bias", &[VISION_HIDDEN][..]),
            (
                "attn.qkv.weight",
                &[VISION_FUSED_QKV_OUT, VISION_HIDDEN][..],
            ),
            ("attn.qkv.bias", &[VISION_FUSED_QKV_OUT][..]),
            ("attn.proj.weight", &[VISION_HIDDEN, VISION_HIDDEN][..]),
            ("attn.proj.bias", &[VISION_HIDDEN][..]),
            ("mlp.linear_fc1.weight", &[VISION_MLP, VISION_HIDDEN][..]),
            ("mlp.linear_fc1.bias", &[VISION_MLP][..]),
            ("mlp.linear_fc2.weight", &[VISION_HIDDEN, VISION_MLP][..]),
            ("mlp.linear_fc2.bias", &[VISION_HIDDEN][..]),
        ] {
            let name = format!("{root}.{suffix}");
            let tensor = weights
                .preserved(&name, shape)
                .unwrap_or_else(|e| panic!("preserved({name}) failed: {e:?}"));
            assert_eq!(
                tensor.dtype,
                Dtype::Bf16,
                "{name}: dtype pin expects Bf16 on disk, got {:?}",
                tensor.dtype
            );
            let expected = shape.iter().product::<usize>() * Dtype::Bf16.width();
            assert_eq!(
                tensor.bytes.len(),
                expected,
                "{name}: byte-count pin expects {} ({} dtype width × {} prod), got {}",
                expected,
                Dtype::Bf16.width(),
                shape.iter().product::<usize>(),
                tensor.bytes.len(),
            );
            total += 1;
        }
    }

    // Header (3) + merger (6).
    for (name, shape, _dtype) in visual_tensor_keys().iter().copied() {
        let tensor = weights
            .preserved(name, shape)
            .unwrap_or_else(|e| panic!("preserved({name}) failed: {e:?}"));
        assert_eq!(
            tensor.dtype,
            Dtype::Bf16,
            "header {name}: dtype pin expects Bf16, got {:?}",
            tensor.dtype
        );
        let expected = shape.iter().product::<usize>() * Dtype::Bf16.width();
        assert_eq!(
            tensor.bytes.len(),
            expected,
            "header {name}: byte-count pin expects {} got {}",
            expected,
            tensor.bytes.len(),
        );
        total += 1;
    }
    for (name, shape, _dtype) in merger_tensor_keys().iter().copied() {
        let tensor = weights
            .preserved(name, shape)
            .unwrap_or_else(|e| panic!("preserved({name}) failed: {e:?}"));
        assert_eq!(
            tensor.dtype,
            Dtype::Bf16,
            "merger {name}: dtype pin expects Bf16, got {:?}",
            tensor.dtype
        );
        let expected = shape.iter().product::<usize>() * Dtype::Bf16.width();
        assert_eq!(
            tensor.bytes.len(),
            expected,
            "merger {name}: byte-count pin expects {} got {}",
            expected,
            tensor.bytes.len(),
        );
        total += 1;
    }

    assert_eq!(
        total,
        visual_tensor_count(),
        "every-visual-fixture pin walked all 333 = visual_tensor_count() entries"
    );
}

/// R12C Zc3 — `classify_buffer_class(name)` returns the expected
/// `BufferClass` for every visual tensor, and the per-class counts
/// total `visual_tensor_count()`.
///
/// The table is the single source of truth for which consumer kernel
/// reads each tensor. A new schema role (e.g. a new projection
/// introduced in a future round) would fail this test until the
/// classifier learns about it — which is the loud-at-load-time
/// behavior the consumer-kernel classification is designed to provide.
///
/// Per-class expected counts (per the R12C task spec):
/// * `WeightBf16`:  111 — 27×4 block matmul weights (qkv.w, proj.w,
///   fc1.w, fc2.w) + 2 merger matmul weights (fc1.w,
///   fc2.w) + 1 header (patch_embed.proj.w)
/// * `AffineF32`:   221 — 27×8 block affines (norm1.w, norm1.b,
///   norm2.w, norm2.b, qkv.b, proj.b, fc1.b, fc2.b)
///   and 4 merger (merger.norm.w, merger.norm.b,
///   merger.fc1.b, merger.fc2.b) + 1 header
///   (patch_embed.proj.b)
/// * `WitnessBf16`:   1 — pos_embed.weight (count-only)
///
///
///
/// Sum = 333 = `visual_tensor_count()`.
#[test]
fn buffer_class_counts_match_consumer_kernel_table() {
    // Per-tensor expected class, computed inline (avoids the unstable
    // `String::leak().as_str()` lifetime trick and stays obvious).
    let expected_block_class = |suffix: &str| -> BufferClass {
        match suffix {
            "norm1.weight"
            | "norm1.bias"
            | "norm2.weight"
            | "norm2.bias"
            | "attn.qkv.bias"
            | "attn.proj.bias"
            | "mlp.linear_fc1.bias"
            | "mlp.linear_fc2.bias" => BufferClass::AffineF32,
            "attn.qkv.weight"
            | "attn.proj.weight"
            | "mlp.linear_fc1.weight"
            | "mlp.linear_fc2.weight" => BufferClass::WeightBf16,
            _ => panic!("unexpected block suffix {suffix}"),
        }
    };
    let expected_header_class = |name: &str| -> BufferClass {
        match name {
            "model.visual.patch_embed.proj.weight" => BufferClass::WeightBf16,
            "model.visual.patch_embed.proj.bias" => BufferClass::AffineF32,
            "model.visual.pos_embed.weight" => BufferClass::WitnessBf16,
            _ => panic!("unexpected header tensor {name}"),
        }
    };
    let expected_merger_class = |name: &str| -> BufferClass {
        match name {
            "model.visual.merger.linear_fc1.weight" | "model.visual.merger.linear_fc2.weight" => {
                BufferClass::WeightBf16
            }
            "model.visual.merger.norm.weight"
            | "model.visual.merger.norm.bias"
            | "model.visual.merger.linear_fc1.bias"
            | "model.visual.merger.linear_fc2.bias" => BufferClass::AffineF32,
            _ => panic!("unexpected merger tensor {name}"),
        }
    };

    let mut weight_bf16: usize = 0;
    let mut affine_f32: usize = 0;
    let mut witness_bf16: usize = 0;
    let mut bump = |class: BufferClass| match class {
        BufferClass::WeightBf16 => weight_bf16 += 1,
        BufferClass::AffineF32 => affine_f32 += 1,
        BufferClass::WitnessBf16 => witness_bf16 += 1,
    };

    // Header (3 tensors) from `visual_tensor_keys`.
    for (name, _shape, _fd) in visual_tensor_keys().iter().copied() {
        let actual = classify_buffer_class(name);
        let expected = expected_header_class(name);
        assert_eq!(
            actual, expected,
            "header {name}: classify_buffer_class returned {:?}, expected {:?}",
            actual, expected
        );
        bump(actual);
    }

    // Block tensors: walk the same sequence `load_tower_buckets` does.
    for index in 0..VISION_BLOCK_COUNT {
        let root = format!("model.visual.blocks.{index}");
        for suffix in [
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "attn.qkv.weight",
            "attn.qkv.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "mlp.linear_fc1.weight",
            "mlp.linear_fc1.bias",
            "mlp.linear_fc2.weight",
            "mlp.linear_fc2.bias",
        ] {
            let name = format!("{root}.{suffix}");
            let actual = classify_buffer_class(&name);
            let expected = expected_block_class(suffix);
            assert_eq!(
                actual, expected,
                "block {name}: classify_buffer_class returned {:?}, expected {:?}",
                actual, expected
            );
            bump(actual);
        }
    }

    // Merger (6 tensors) from `merger_tensor_keys`.
    for (name, _shape, _fd) in merger_tensor_keys().iter().copied() {
        let actual = classify_buffer_class(name);
        let expected = expected_merger_class(name);
        assert_eq!(
            actual, expected,
            "merger {name}: classify_buffer_class returned {:?}, expected {:?}",
            actual, expected
        );
        bump(actual);
    }

    // Per-class counts asserted (R12C task spec).
    assert_eq!(weight_bf16, 111, "WeightBf16 count = 111");
    assert_eq!(affine_f32, 221, "AffineF32 count = 221");
    assert_eq!(witness_bf16, 1, "WitnessBf16 count = 1");
    assert_eq!(
        weight_bf16 + affine_f32 + witness_bf16,
        visual_tensor_count(),
        "per-class sum = visual_tensor_count() = 333"
    );
}
/// pos_embed.weight), `read_f32(tensor).len() == prod(shape)`. This is
/// the **converted-bytes length pin** that `upload_one` enforces for
/// the F32 class (where the device buffer carries the BF16 → f32
/// upcast). Pinning the converted length on the read side prevents
/// the R12 round-1 length-pin bug from regressing: the previous
/// implementation compared `tensor.bytes.len()` (the raw file BF16
/// size, prod × 2) against the F32-class size (prod × 4), which would
/// have fired unconditionally on every F32 upload.
///
/// Sample 6 F32-class tensors: one bias per block-side role (norm1,
/// qkv, proj, fc1, fc2 biases) plus the pos_embed header tensor.
/// 27 blocks × 5 bias tensors = 135 — but the shape product is the
/// same within role, so 5 sample tensors are sufficient to pin the
/// length invariant; the rest follow by the per-role symmetry the
/// `every_visual_fixture_tensor_is_bf16_with_size_matching_dtype_width`
/// test already covers.
#[test]
fn f32_class_converted_bytes_length_matches_prod_shape() {
    use qwen3_5::safetensors::Dtype;

    let weights = qwen3_5::weights::Weights::open(&fixture())
        .expect("the committed fixture-q4 directory opens");

    // Sample one F32-class tensor per role; all 27 blocks per role
    // have the same shape, so a single block sample pins the role.
    let samples: &[(&str, &[usize])] = &[
        ("model.visual.blocks.0.norm1.bias", &[VISION_HIDDEN]),
        (
            "model.visual.blocks.0.attn.qkv.bias",
            &[VISION_FUSED_QKV_OUT],
        ),
        ("model.visual.blocks.0.attn.proj.bias", &[VISION_HIDDEN]),
        ("model.visual.blocks.0.mlp.linear_fc1.bias", &[VISION_MLP]),
        (
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            &[VISION_HIDDEN],
        ),
        (
            "model.visual.pos_embed.weight",
            &[/* shape not needed, read from header */ 0][..],
        ),
    ];
    // For pos_embed the schema shape is `[VISION_POS_EMBED_ROWS,
    // VISION_POS_EMBED_WIDTH]`; load it directly to avoid hardcoding.
    let pos_embed_shape: Vec<usize> = visual_tensor_keys()
        .iter()
        .find(|(name, _, _)| *name == "model.visual.pos_embed.weight")
        .map(|(_, shape, _)| shape.to_vec())
        .expect("pos_embed.shape in visual_tensor_keys()");

    for (idx, (name, shape)) in samples.iter().enumerate() {
        let effective_shape: &[usize] = if name.contains("pos_embed") {
            &pos_embed_shape
        } else {
            shape
        };
        let tensor = weights
            .preserved(name, effective_shape)
            .unwrap_or_else(|e| panic!("preserved({name}) failed: {e:?}"));
        let bytes_f32: Vec<f32> = weights.read_f32(tensor);
        let prod = effective_shape.iter().product::<usize>();
        assert_eq!(
            bytes_f32.len(),
            prod,
            "F32-class {name}: read_f32 length {} != prod(shape) {} (sample {})",
            bytes_f32.len(),
            prod,
            idx,
        );
        // Sanity: BF16 → f32 conversion is exact (BF16 is f32 with
        // the lower 16 mantissa bits cleared). The converted bytes
        // length must equal `prod × Dtype::F32.width() = prod × 4`.
        assert_eq!(
            bytes_f32.len() * Dtype::F32.width(),
            prod * Dtype::F32.width(),
            "F32-class {name}: prod × F32.width() math",
        );
        let _ = idx;
    }
}

/// `Config::from_json` parses the committed fixture, refuses the fixture's
/// synthetic `128 != 5120` width mismatch in `Config::visual()`, and exposes
/// all four vision token ids + `out_hidden_size` once text and vision widths
/// match (`5120` or `4096`). Static CPU; no gate.
#[test]
fn vision_config_parses_with_four_token_ids() {
    let document = std::fs::read_to_string(fixture().join("config.json"))
        .expect("the fixture config is readable");
    let mut config = Config::from_json(&document).expect("the config parses");

    // The synthetic fixture pairs a 128-wide text backbone with a 5120-wide
    // 27B vision tower, which `Config::visual()` must refuse by name.
    assert_eq!(
        config
            .visual()
            .expect_err("mismatched vision out_hidden_size must be refused"),
        VisualError::InvalidField {
            field: "out_hidden_size",
            reason: "vision_config.out_hidden_size must match text_config.hidden_size",
        }
    );

    // Matching 27B (`5120`) and 9B / Clef-Flash (`4096`) widths are admitted.
    for width in [VISION_OUT_HIDDEN, 4096usize] {
        config.text.hidden_size = width;
        config
            .vision
            .as_mut()
            .expect("vision present")
            .out_hidden_size = width;
        let visual = config.visual().expect("the visual surface is present");
        assert_eq!(visual.out_hidden_size, width);
        assert_eq!(visual.image_token_id, 260, "image_token_id is 260");
        assert_eq!(visual.video_token_id, 261, "video_token_id is 261");
        assert_eq!(
            visual.vision_start_token_id, 262,
            "vision_start_token_id is 262"
        );
        assert_eq!(
            visual.vision_end_token_id, 263,
            "vision_end_token_id is 263"
        );
        let vocab = config.text.vocab_size;
        for id in [
            visual.image_token_id,
            visual.video_token_id,
            visual.vision_start_token_id,
            visual.vision_end_token_id,
        ] {
            assert!(
                (id as usize) < vocab,
                "each token id is below vocab: {id} < {vocab}"
            );
        }
        assert_eq!(
            visual.mrope_section,
            [3, 3, 2],
            "the mrope section is pinned"
        );
    }
}

/// Parameterized `4096`-width merger schema, plan, and validator checks
/// alongside the committed `5120`-width fixture. Static CPU; no gate.
#[test]
fn parameterized_4096_width_merger_plan_and_schema_validation() {
    let keys_4096 = merger_tensor_keys_for(4096);
    assert_eq!(keys_4096.len(), 6);
    assert_eq!(
        keys_4096[4],
        (
            "model.visual.merger.linear_fc2.weight",
            vec![4096, VISION_MERGER_FC_WIDTH],
            Dtype::Bf16
        )
    );
    assert_eq!(
        keys_4096[5],
        (
            "model.visual.merger.linear_fc2.bias",
            vec![4096],
            Dtype::Bf16
        )
    );

    let grid = VisionGrid::new(1, 4, 4).expect("1x4x4 grid is mergeable");
    let cu = [0u32, 16];
    let plan_4096 = plan_vision_tower_for(4096, grid, &cu).expect("4096 tower plan builds");
    let plan_5120 = plan_vision_tower(grid, &cu).expect("5120 default tower plan builds");
    assert_eq!(plan_4096.output_width, 4096);
    assert_eq!(plan_4096.merged_rows, 4);
    assert_eq!(
        plan_4096.merger_output_bytes,
        4 * 4096 * std::mem::size_of::<f32>()
    );
    assert_eq!(plan_5120.output_width, VISION_OUT_HIDDEN);
    assert_eq!(
        plan_5120.merger_output_bytes,
        4 * VISION_OUT_HIDDEN * std::mem::size_of::<f32>()
    );

    // The committed fixture carries 5120-wide merger weights: 5120 validation
    // passes all 333 tensors, while 4096 validation refuses linear_fc2.weight
    // with a concrete ShapeMismatch.
    let weights = qwen3_5::weights::Weights::open(&fixture())
        .expect("the committed fixture-q4 directory opens");
    let mut ok_report = VisionResolverReport::default();
    validate_visual_schema(&weights, &mut ok_report).expect("5120 fixture passes default schema");
    assert_eq!(ok_report.visited, visual_tensor_count());

    let mut mismatch_report = VisionResolverReport::default();
    let err = validate_visual_schema_for(4096, &weights, &mut mismatch_report)
        .expect_err("5120 fixture must fail 4096 schema validation");
    assert!(
        matches!(
            err,
            VisionResolverError::ShapeMismatch {
                ref name,
                ref want,
                ref got
            } if name == "model.visual.merger.linear_fc2.weight"
                && want == &[4096, VISION_MERGER_FC_WIDTH]
                && got == &[VISION_OUT_HIDDEN, VISION_MERGER_FC_WIDTH]
        ),
        "unexpected error: {err:?}"
    );
}

/// Open the committed fixture on the device with the vision-tower
/// kernels attached. Compile-only; `#[ignore]`d so it does not run.
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn tower_loads_from_fixture() {
    let fixture = fixture();
    require_fixture_q4("vision_step::tower_loads_from_fixture", &fixture);
    require_metal_device("vision_step::tower_loads_from_fixture");
    let _model = qwen3_5::model::Model::open_with_kernels(&fixture, 16, VISION_TOWER_KERNELS)
        .expect("the tower loads from the committed fixture");
}

/// End-to-end vision encode on the device, bound to the real fixture
/// tower weights. The plan is a fixture-sized 1×2×2 grid (4 patches → 1
/// merged row); the body opens the committed fixture, opens a Metal
/// device, plans, allocates every scratch buffer the encode needs,
/// uploads all 333 visual tensors as f32 device buffers via
/// `load_tower_buckets`, and dispatches `encode_vision_tower`. The
/// `Result<(), VisionPlanError>` is `expect`-named. Compile-only;
/// `#[ignore]`d.
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn tower_encodes_a_real_plan_end_to_end_on_device() {
    let fixture = fixture();
    require_fixture_q4(
        "vision_step::tower_encodes_a_real_plan_end_to_end_on_device",
        &fixture,
    );
    require_metal_device("vision_step::tower_encodes_a_real_plan_end_to_end_on_device");

    // R7: tower encode tree calls `encode_add` three times
    // (`vision.rs:1930/2140/2193` → `metal::dflash::encode_add` →
    // `dflash.rs:1243` dispatching `ADD_KERNEL` at `dflash.rs:84`).
    // `VISION_TOWER_KERNELS` is the 8-kernel subset of the tower
    // tree (`vision.rs:1241-1250`); `ADD_KERNEL` is the ninth. Concat
    // keeps the call site on one logical line and avoids a second
    // `Device::open`-shaped constant.
    let kernels: Vec<&'static str> = [VISION_TOWER_KERNELS, &[metal::dflash::ADD_KERNEL]].concat();
    let device = metal::nn::Device::open(&kernels).expect("the metal device is open");
    let weights =
        qwen3_5::weights::Weights::open(&fixture).expect("the committed fixture-q4 opens");

    // Geometry: 1×2×2 grid = 4 patches → 1 merged row.
    let grid = VisionGrid::new(1, 2, 2).expect("the 1×2×2 grid is mergeable");
    let cu_seqlens: Vec<u32> = vec![0, 4];
    let plan = plan_vision_tower(grid, &cu_seqlens)
        .expect("the plan derives byte sizes for the 1×2×2 grid");
    let segments = cu_seqlens.len() - 1;

    let positions = device
        .buffer(plan.embed_output_bytes)
        .expect("positions buffer");
    // `patches` carries the raw patch face for the matmul, not the
    // post-embed width. `Bf16TileShape::new(plan.embed_rows,
    // VISION_PATCH_INPUT_COLUMNS, VISION_HIDDEN)` is what
    // `encode_vision_patch_embed` binds (`vision.rs:2342`); a buffer
    // sized by `embed_output_bytes` (= patch_rows × VISION_HIDDEN × 4)
    // underflows the kernel's `x` check by `3 × VISION_TEMPORAL_PATCH ×
    // VISION_PATCH_SIZE² × 4` per row.
    let patches = device
        .buffer(plan.patch_rows * VISION_PATCH_INPUT_COLUMNS * 4)
        .expect("patches buffer");
    let residual = device
        .buffer(plan.block_residual_bytes)
        .expect("residual buffer");
    let norm_buf = device
        .buffer(plan.block_residual_bytes)
        .expect("norm_buf buffer");
    let scratch = device
        .buffer(plan.block_scratch_bytes)
        .expect("scratch buffer");
    let q_buf = device.buffer(plan.qkv_slice_bytes).expect("q_buf buffer");
    let k_buf = device.buffer(plan.qkv_slice_bytes).expect("k_buf buffer");
    let v_buf = device.buffer(plan.qkv_slice_bytes).expect("v_buf buffer");
    let intermediate = device
        .buffer(plan.merger_intermediate_bytes)
        .expect("intermediate buffer");
    let out = device.buffer(plan.merger_output_bytes).expect("out buffer");
    let partial = device
        .buffer(plan.partial_scratch_bytes)
        .expect("partial buffer");

    let mut uploaded: Vec<metal::nn::Buffer> = Vec::with_capacity(visual_tensor_count());
    let (buckets, uploaded_count) = load_tower_buckets(&device, &weights, &mut uploaded);
    assert_eq!(
        uploaded_count,
        visual_tensor_count(),
        "all 333 fixture tensors reached the device"
    );
    let tower = buckets.as_tower_weight_set();

    let encoder = device.encode().expect("the encoder is open");
    encode_vision_tower(
        &encoder,
        &plan,
        &tower,
        &cu_seqlens,
        segments,
        &positions,
        &patches,
        &residual,
        &norm_buf,
        &scratch,
        &q_buf,
        &k_buf,
        &v_buf,
        &intermediate,
        &out,
        &partial,
    )
    .expect("the tower encodes a real 1×2×2 plan end-to-end against fixture weights");

    // F1 (R2 fix): `Encoder` carries no Drop; the production path
    // closes it with `finish(self) = end_encoding + commit + wait + status`
    // (`crates/metal/src/nn.rs:787-793`). Without this call the queued
    // work is never flushed and the post-encode assertions below would
    // observe pre-commit bytes.
    encoder
        .finish()
        .expect("the encoder commits and the device reports success");

    let expected_bytes = plan.merged_rows * VISION_OUT_HIDDEN * std::mem::size_of::<f32>();
    assert_eq!(
        plan.merger_output_bytes, expected_bytes,
        "plan.merger_output_bytes == merged_rows × VISION_OUT_HIDDEN × sizeof(f32)"
    );
    assert_eq!(
        out.len(),
        plan.merger_output_bytes,
        "the out buffer holds the merger-row × output-width footprint"
    );
}

/// Compare the tower's device output against the committed reference
/// at `vision_step_ref.bin` next to the fixture. The reference file
/// is produced by `generate.py` (per R2 design note); its presence is
/// the test's own prerequisite, and its absence must panic with the
/// test name + missing path before the encode is dispatched. On
/// presence, `load_tower_buckets` binds the real fixture weights, the
/// encoder runs against them, and the merger output bytes are
/// compared against the reference. The compare pass requires
/// `vision_step_ref.bin` to be **regenerated deterministically** by the
/// same `generate.py` that produced the fixture, otherwise the
/// comparison fails by construction; that property is the test's
/// invariant, not its relief.
/// Compile-only; `#[ignore]`d.
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn tower_output_matches_device_reference() {
    let fixture = fixture();
    let reference_path = fixture.join("vision_step_ref.bin");
    require_fixture_q4(
        "vision_step::tower_output_matches_device_reference",
        &fixture,
    );
    require_metal_device("vision_step::tower_output_matches_device_reference");
    require_reference(
        "vision_step::tower_output_matches_device_reference",
        &reference_path,
    );

    let reference_bytes: Vec<u8> =
        std::fs::read(&reference_path).expect("the reference bytes are readable");

    // R7: tower encode tree calls `encode_add` three times
    // (`vision.rs:1930/2140/2193` → `metal::dflash::encode_add` →
    // `dflash.rs:1243` dispatching `ADD_KERNEL` at `dflash.rs:84`).
    // `VISION_TOWER_KERNELS` is the 8-kernel subset of the tower
    // tree (`vision.rs:1241-1250`); `ADD_KERNEL` is the ninth. Concat
    // keeps the call site on one logical line and avoids a second
    // `Device::open`-shaped constant.
    let kernels: Vec<&'static str> = [VISION_TOWER_KERNELS, &[metal::dflash::ADD_KERNEL]].concat();
    let device = metal::nn::Device::open(&kernels).expect("the metal device is open");
    let weights =
        qwen3_5::weights::Weights::open(&fixture).expect("the committed fixture-q4 opens");

    let grid = VisionGrid::new(1, 2, 2).expect("the 1×2×2 grid is mergeable");
    let cu_seqlens: Vec<u32> = vec![0, 4];
    let plan = plan_vision_tower(grid, &cu_seqlens)
        .expect("the plan derives byte sizes for the 1×2×2 grid");
    let segments = cu_seqlens.len() - 1;

    let positions = device
        .buffer(plan.embed_output_bytes)
        .expect("positions buffer");
    // `patches` carries the raw patch face for the matmul, not the
    // post-embed width. `Bf16TileShape::new(plan.embed_rows,
    // VISION_PATCH_INPUT_COLUMNS, VISION_HIDDEN)` is what
    // `encode_vision_patch_embed` binds (`vision.rs:2342`); a buffer
    // sized by `embed_output_bytes` (= patch_rows × VISION_HIDDEN × 4)
    // underflows the kernel's `x` check by `3 × VISION_TEMPORAL_PATCH ×
    // VISION_PATCH_SIZE² × 4` per row.
    let patches = device
        .buffer(plan.patch_rows * VISION_PATCH_INPUT_COLUMNS * 4)
        .expect("patches buffer");
    let residual = device
        .buffer(plan.block_residual_bytes)
        .expect("residual buffer");
    let norm_buf = device
        .buffer(plan.block_residual_bytes)
        .expect("norm_buf buffer");
    let scratch = device
        .buffer(plan.block_scratch_bytes)
        .expect("scratch buffer");
    let q_buf = device.buffer(plan.qkv_slice_bytes).expect("q_buf buffer");
    let k_buf = device.buffer(plan.qkv_slice_bytes).expect("k_buf buffer");
    let v_buf = device.buffer(plan.qkv_slice_bytes).expect("v_buf buffer");
    let intermediate = device
        .buffer(plan.merger_intermediate_bytes)
        .expect("intermediate buffer");
    let out = device.buffer(plan.merger_output_bytes).expect("out buffer");
    let partial = device
        .buffer(plan.partial_scratch_bytes)
        .expect("partial buffer");

    let mut uploaded: Vec<metal::nn::Buffer> = Vec::with_capacity(visual_tensor_count());
    let (buckets, uploaded_count) = load_tower_buckets(&device, &weights, &mut uploaded);
    assert_eq!(
        uploaded_count,
        visual_tensor_count(),
        "all 333 fixture tensors reached the device for the reference compare"
    );
    let tower = buckets.as_tower_weight_set();

    let encoder = device.encode().expect("the encoder is open");
    encode_vision_tower(
        &encoder,
        &plan,
        &tower,
        &cu_seqlens,
        segments,
        &positions,
        &patches,
        &residual,
        &norm_buf,
        &scratch,
        &q_buf,
        &k_buf,
        &v_buf,
        &intermediate,
        &out,
        &partial,
    )
    .expect("the tower encodes the 1×2×2 plan against fixture weights for the reference compare");

    // F1 (R2 fix): must run BEFORE `out.read_bytes()`; `Encoder` has no
    // Drop and the queued work is uncommitted without `finish(self)`
    // (`crates/metal/src/nn.rs:787-793`). Reading the bytes first would
    // observe uncommitted scratch, not the merger's committed f32 output.
    encoder
        .finish()
        .expect("the encoder commits before the merger bytes are read for compare");

    let actual_bytes: Vec<u8> = out.read_bytes();
    assert_eq!(
        actual_bytes.len(),
        reference_bytes.len(),
        "the device output and the reference have the same byte length \
         ({} vs {})",
        actual_bytes.len(),
        reference_bytes.len()
    );

    // Tier-B dual form: when the fixture directory carries a
    // `ref_meta.json` (real-weight override; see
    // `spec-S09/raw/ACCEPT-tb/fixture-real/_manifest.json`), the
    // comparison switches to max-abs tolerance read from that file.
    // The committed `fixture-q4/` has no `ref_meta.json`, so the byte-
    // exact path stays in effect for Tier A.
    //
    // The fixture-side `tolerance_max_abs` is set by the external
    // reference (mlx-vlm or hand-rolled mlx; see
    // `spec-S09/HANDOFF-ACCEPT-R8-MCODE.md` §W3) and is expected to be
    // an f32 ULP budget that accommodates the bf16 weight matmul vs
    // bf16 weight matmul in fp32 accumulation.
    let ref_meta_path = fixture.join("ref_meta.json");
    if ref_meta_path.is_file() {
        let document = std::fs::read_to_string(&ref_meta_path)
            .expect("ref_meta.json is readable when present");
        let meta: serde_json::Value =
            serde_json::from_str(&document).expect("ref_meta.json parses");
        let tolerance = meta
            .get("tolerance_max_abs")
            .and_then(|v| v.as_f64())
            .expect("ref_meta.json carries a numeric `tolerance_max_abs`");
        assert!(
            tolerance > 0.0,
            "tolerance_max_abs must be a positive f32-equivalent f64; got {tolerance:?}"
        );
        let tolerance_f32 = tolerance as f32;
        let actual_f32: Vec<f32> = actual_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let reference_f32: Vec<f32> = reference_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut max_abs: f32 = 0.0;
        let mut sum_abs: f64 = 0.0;
        let mut worst_index: usize = 0;
        for (i, (a, r)) in actual_f32.iter().zip(reference_f32.iter()).enumerate() {
            let diff = (a - r).abs();
            if diff > max_abs {
                max_abs = diff;
                worst_index = i;
            }
            sum_abs += diff as f64;
        }
        let mean_abs = sum_abs / actual_f32.len() as f64;

        // R11 W1 fingerprint dump (mismatch path only): when the device
        // output diverges from the external reference beyond tolerance,
        // the analyzer (W2) needs the raw f32 vectors. We drop two files
        // next to `ref_meta.json` so the coordinator can hand them to
        // the python analyzer verbatim — no recomputation in W2. On the
        // match path we do nothing (no log noise, no spurious writes
        // that would change `git status` for the override directory).
        //
        // Together with the three statistics below (Pearson, 2-norm
        // ratio, sign-flip count), the dumps encode enough information
        // for W2 to attribute the divergence to one of the six
        // candidate fingerprint families (gelu / qkv binding / weight
        // transpose / merger reshape / RoPE order / baseline stats).
        if max_abs > tolerance_f32 {
            let actual_dump_path = fixture.join("_mismatch_actual.bin");
            let reference_dump_path = fixture.join("_mismatch_reference.bin");
            std::fs::write(&actual_dump_path, &actual_bytes)
                .expect("W1: mismatch actual dump is writable");
            std::fs::write(&reference_dump_path, &reference_bytes)
                .expect("W1: mismatch reference dump is writable");

            let n = actual_f32.len();
            let mut mean_a: f64 = 0.0;
            let mut mean_r: f64 = 0.0;
            for (&a, &r) in actual_f32.iter().zip(reference_f32.iter()) {
                mean_a += a as f64;
                mean_r += r as f64;
            }
            mean_a /= n as f64;
            mean_r /= n as f64;

            let mut cov: f64 = 0.0;
            let mut var_a: f64 = 0.0;
            let mut var_r: f64 = 0.0;
            let mut norm_a: f64 = 0.0;
            let mut norm_r: f64 = 0.0;
            let mut sign_flips: usize = 0;
            for (&a, &r) in actual_f32.iter().zip(reference_f32.iter()) {
                let da = a as f64 - mean_a;
                let dr = r as f64 - mean_r;
                cov += da * dr;
                var_a += da * da;
                var_r += dr * dr;
                norm_a += (a as f64) * (a as f64);
                norm_r += (r as f64) * (r as f64);
                if a != 0.0 && r != 0.0 && (a < 0.0) != (r < 0.0) {
                    sign_flips += 1;
                }
            }
            let denom = (var_a * var_r).sqrt();
            let pearson = if denom > 0.0 { cov / denom } else { f64::NAN };
            let norm_ratio = if norm_r > 0.0 {
                (norm_a / norm_r).sqrt()
            } else {
                f64::NAN
            };

            println!(
                "[tower_output_matches_device_reference] mismatch fingerprint: \
                 max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}, worst_index={worst_index}, \
                 pearson={pearson:.6e}, norm_ratio={norm_ratio:.6e}, sign_flips={sign_flips}/{n}, \
                 tolerance={tolerance_f32:.6e}, dump_actual={actual_dump_path:?}, \
                 dump_reference={reference_dump_path:?}"
            );

            assert!(
                max_abs <= tolerance_f32,
                "real-weight merge output diverges from the external reference by \
                 {max_abs:.6e} (max-abs over {} elements); tolerance is {tolerance_f32:.6e}. \
                 The first divergence is at index {worst_index}: actual={}, reference={}. \
                 Fingerprint dumps written to {} and {} (W2 analyzer input).",
                actual_f32.len(),
                actual_f32[worst_index],
                reference_f32[worst_index],
                actual_dump_path.display(),
                reference_dump_path.display()
            );
        } else {
            println!(
                "[tower_output_matches_device_reference] tolerance mode (match): \
                 max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}, worst_index={worst_index}, \
                 tolerance={tolerance_f32:.6e}"
            );
        }
    } else {
        assert_eq!(
            actual_bytes, reference_bytes,
            "the device output matches the committed reference byte-for-byte; \
             a real-tolerance check would substitute an absolute-distance loop here"
        );
    }
}

/// The fixture's `mrope_section = [3, 3, 2]` (sum == freq_dim == 8 at
/// head_dim 32, partial_rotary 0.5). Building the selector from these
/// constants succeeds and yields a non-empty selector. Static CPU;
/// no gate.
#[test]
fn mrope_selector_builds_from_config() {
    let document = std::fs::read_to_string(fixture().join("config.json"))
        .expect("the fixture config is readable");
    let _config = Config::from_json(&document).expect("the config parses");
    let freq_dim = 8usize;
    let selector =
        qwen3_5::model::interleaved_mrope_selector(&[3, 3, 2], freq_dim).expect("sum == 8");
    assert!(!selector.is_empty(), "the selector has content");
}

/// Real Metal dispatch of the M-RoPE Q/K encoders after the selector
/// is built. Compile-only; `#[ignore]`d.
///
/// W2 (R3 fix): the body actually opens a device, builds a selector,
/// uploads minimum byte-correct buffers, dispatches `encode_mrope_q`
/// and `encode_mrope_k` against `metal::nn::MropeShape`, finishes the
/// encoder (no Drop), and asserts the dispatch completed without
/// panic. The shape is intentionally minimal (`tokens = 1`,
/// `q_heads = k_heads = 1`, `head_dim = rotary_dim = 16`,
/// `positions_rows = capacity = 1`) so the device-side cost is a few
/// bytes per buffer; the dispatch still walks every gate on the
/// production API path (`nn.rs:3571, 3610`).
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn mrope_dispatch_on_device() {
    let fixture = fixture();
    require_fixture_q4("vision_step::mrope_dispatch_on_device", &fixture);
    require_metal_device("vision_step::mrope_dispatch_on_device");

    let freq_dim: usize = 8;
    let selector_bytes = qwen3_5::model::interleaved_mrope_selector(&[3, 3, 2], freq_dim)
        .expect("the selector builds for the [3,3,2] section at freq_dim == 8");
    assert_eq!(
        selector_bytes.len(),
        freq_dim,
        "selector length matches freq_dim per chat.rs:800"
    );

    // The shape is dimensioned so `rotary_dim / 2 == freq_dim` and the
    // kernel-side selector-buffer check (`nn.rs:3460-3463`) accepts the
    // selector produced above verbatim.
    let tokens = 1usize;
    let q_heads = 1usize;
    let k_heads = 1usize;
    let head_dim = 16usize;
    let rotary_dim = 16usize;
    let positions_rows = 1usize;
    let capacity = 1usize;
    let shape = metal::nn::MropeShape::new(
        tokens,
        q_heads,
        k_heads,
        head_dim,
        rotary_dim,
        0,
        positions_rows,
        capacity,
    )
    .expect("the M-RoPE shape accepts the minimal dispatch parameters");

    let q_bytes = shape.output_q_bytes().expect("q byte count fits");
    let k_bytes = shape.output_k_bytes().expect("k byte count fits");
    let positions_bytes = shape.positions_bytes().expect("positions byte count fits");
    let cache_bytes = shape.cache_bytes().expect("cache byte count fits");

    let device = metal::nn::Device::open(&[metal::nn::MROPE_Q_KERNEL, metal::nn::MROPE_K_KERNEL])
        .expect("the metal device is open");
    let x = device.buffer(q_bytes).expect("x buffer");
    let positions = device.buffer(positions_bytes).expect("positions buffer");
    let mut selector_buffer = device
        .buffer(selector_bytes.len())
        .expect("selector buffer");
    selector_buffer
        .write_bytes(&selector_bytes)
        .expect("selector bytes upload");
    let out = device.buffer(q_bytes).expect("out buffer");
    let k = device.buffer(k_bytes).expect("k buffer");
    let cache = device.buffer(cache_bytes).expect("cache buffer");

    let encoder = device.encode().expect("the encoder is open");
    metal::nn::encode_mrope_q(&encoder, shape, &x, &positions, &selector_buffer, &out)
        .expect("the Q encoder dispatches against the minimal buffer set");
    metal::nn::encode_mrope_k(&encoder, shape, &k, &positions, &selector_buffer, &cache)
        .expect("the K encoder dispatches against the minimal buffer set");

    // F1 (R2 fix): `Encoder` has no Drop; commit + wait + status check
    // happens through `finish` (`nn.rs:787-793`).
    encoder
        .finish()
        .expect("the M-RoPE encoder commits and the device reports success");

    // Minimum post-dispatch contract: the out and cache buffers survived
    // the dispatch (no byte-length surprise after `finish`). A future
    // byte-equality gate can replace these with a reference comparison.
    assert_eq!(
        out.len(),
        q_bytes,
        "out buffer keeps its post-encode length"
    );
    assert_eq!(
        cache.len(),
        cache_bytes,
        "cache buffer keeps its post-encode length"
    );
}
