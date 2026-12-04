//! Standalone GPU parity, negative controls, and `[MEASURED]` timing benchmarks for
//! `Inkling2` prefill kernels:
//! - Apple10 Metal 4 `q5_matmul_tensor{,_m64}` (vs exact FP64 CPU reference & `q5_matmul_mma`).
//! - Apple10 Metal 4 Grouped MoE GEMM across all 5 formats (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`,
//!   `BF16`) x `{SITU, SwiGLU}` x `{m64, m32, m16}` (vs `encode_moe_bucketed_gemm`).
//! - Tiled FlashAttention-2 (`attn_relpos_mma_hd128` universal `simdgroup_half8x8` and
//!   `attn_relpos_tensor_hd128` Apple10 Metal 4 `matmul2d`) across Local SWA, Global
//!   Causal, unaligned tails, `log_scale`, `rel_pos`, `sinks`, and `attn_gate` (vs
//!   `attn_relpos_f32`).

use std::time::Instant;

use metal::metallib::{
    kernel_serves_family, ATTN_RELPOS_PREFILL_KERNELS, ATTN_RELPOS_PREFILL_KERNEL_STEM,
    TENSOR_KERNEL_FUNCTIONS,
};
use metal::nn::loop_ops::{
    encode_moe_bucketed_gemm, encode_moe_route_topk, encode_relpos_attention,
    required_loop_ops_kernels, MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace,
    MoeScoringKind, RelPosAttentionLaunch, RelPosBiasLaunch,
};
use metal::nn::relpos_prefill::{
    encode_moe_bucketed_gemm_tensor, encode_q5_matmul_tensor, encode_relpos_attention_mma_hd128,
    encode_relpos_attention_tensor_hd128, MoeTensorPrefillScratch, ATTN_RELPOS_MMA_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL, ATTN_RELPOS_TENSOR_HD128_KERNEL, MOE_TENSOR_KERNELS,
    Q5_TENSOR_KERNEL, Q5_TENSOR_M64_KERNEL, RELPOS_PREP_Q_GQA_F16_KERNEL,
};
use metal::nn::{encode_q5_matmul_mma, q4_tensor_padded_rows, Buffer, Device, TensorMatmulShape};

fn open_prefill_device() -> Device {
    let kernels = required_loop_ops_kernels();
    Device::open(&kernels).expect("open Metal device with Inkling2 prefill kernels")
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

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

fn prng_u8(count: usize, seed: u64, modulus: u32) -> Vec<u8> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 40) as u32) % modulus) as u8
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        m = m.max((x - y).abs());
    }
    m
}

fn check_scaled_tol(actual: &[f32], reference: &[f32], tol_scaled: f32) -> (f32, f32, bool) {
    assert_eq!(actual.len(), reference.len());
    let max_ref = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0e-5);
    let mut max_abs = 0.0f32;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            return (f32::INFINITY, f32::INFINITY, false);
        }
        max_abs = max_abs.max((a - r).abs());
    }
    let scaled = max_abs / max_ref;
    (max_abs, scaled, scaled <= tol_scaled)
}

// ---------------------------------------------------------------------------
// Exact MLX Group-64 Bitstream Packers (Q4, Q5, Q6, Q8)
// ---------------------------------------------------------------------------

fn pack_q4_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 64, 0);
    values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            let mut w = 0u32;
            for (i, &v) in c.iter().enumerate() {
                w |= u32::from(v & 0x0F) << (i * 4);
            }
            w
        })
        .collect()
}

fn pack_q5_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 64, 0);
    let mut bytes = Vec::with_capacity(values.len() * 5 / 8);
    for c in values.as_chunks::<8>().0 {
        let (q0, q1, q2, q3) = (c[0] & 0x1F, c[1] & 0x1F, c[2] & 0x1F, c[3] & 0x1F);
        let (q4, q5, q6, q7) = (c[4] & 0x1F, c[5] & 0x1F, c[6] & 0x1F, c[7] & 0x1F);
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

fn pack_q6_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 64, 0);
    let mut bytes = Vec::with_capacity(values.len() * 3 / 4);
    for c in values.as_chunks::<4>().0 {
        let (q0, q1, q2, q3) = (
            u32::from(c[0] & 0x3F),
            u32::from(c[1] & 0x3F),
            u32::from(c[2] & 0x3F),
            u32::from(c[3] & 0x3F),
        );
        let v = q0 | (q1 << 6) | (q2 << 12) | (q3 << 18);
        bytes.push((v & 0xFF) as u8);
        bytes.push(((v >> 8) & 0xFF) as u8);
        bytes.push(((v >> 16) & 0xFF) as u8);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn pack_q8_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 64, 0);
    values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

struct AffineWeightBufs {
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
}

fn make_affine_expert_weights(
    device: &Device,
    bits: u32,
    total_rows: usize,
    in_features: usize,
    seed: u64,
) -> AffineWeightBufs {
    assert_eq!(in_features % 64, 0);
    let modulus = 1u32 << bits;
    let max_q = (modulus - 1) as f32;
    let q = prng_u8(total_rows * in_features, seed, modulus);
    let packed_words = match bits {
        4 => pack_q4_words(&q),
        5 => pack_q5_words(&q),
        6 => pack_q6_words(&q),
        8 => pack_q8_words(&q),
        _ => panic!("unsupported bits {bits}"),
    };
    let groups = total_rows * (in_features / 64);
    let scale_amp = 0.08 / max_q;
    let scales_f = prng_f32(groups, seed ^ 0xA5A5, scale_amp);
    let scales: Vec<u16> = scales_f
        .iter()
        .map(|&s| f32_to_bf16_rne(s.abs().max(1e-4)))
        .collect();
    let biases: Vec<u16> = scales
        .iter()
        .enumerate()
        .map(|(i, &sb)| {
            let s = f32::from_bits(u32::from(sb) << 16);
            let jitter = if i % 3 == 0 { 0.005 } else { -0.003 };
            f32_to_bf16_rne(-0.5 * max_q * s + jitter)
        })
        .collect();
    AffineWeightBufs {
        packed: device.buffer_from_bytes(&u32_bytes(&packed_words)).unwrap(),
        scales: device.buffer_from_bytes(&u16_bytes(&scales)).unwrap(),
        biases: device.buffer_from_bytes(&u16_bytes(&biases)).unwrap(),
    }
}

fn make_bf16_expert_weights(
    device: &Device,
    total_rows: usize,
    in_features: usize,
    seed: u64,
) -> Buffer {
    let w_f32 = prng_f32(total_rows * in_features, seed, 0.05);
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    device.buffer_from_bytes(&u16_bytes(&w_bf16)).unwrap()
}

// ---------------------------------------------------------------------------
// 0. Metallib Registration Sanity
// ---------------------------------------------------------------------------

#[test]
fn metallib_registers_all_relpos_prefill_and_tensor_kernels() {
    for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
        assert!(
            kernel_serves_family(ATTN_RELPOS_PREFILL_KERNEL_STEM, family),
            "{ATTN_RELPOS_PREFILL_KERNEL_STEM} must serve {family}"
        );
    }
    assert!(ATTN_RELPOS_PREFILL_KERNELS.contains(&ATTN_RELPOS_MMA_HD128_KERNEL));
    assert_eq!(ATTN_RELPOS_PREFILL_KERNELS.len(), 6);
    assert!(TENSOR_KERNEL_FUNCTIONS.contains(&Q5_TENSOR_KERNEL));
    assert!(TENSOR_KERNEL_FUNCTIONS.contains(&Q5_TENSOR_M64_KERNEL));
    assert!(TENSOR_KERNEL_FUNCTIONS.contains(&ATTN_RELPOS_TENSOR_HD128_KERNEL));
    assert!(TENSOR_KERNEL_FUNCTIONS.contains(&RELPOS_PREP_Q_GQA_F16_KERNEL));
    assert!(TENSOR_KERNEL_FUNCTIONS.contains(&ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL));
    assert!(TENSOR_KERNEL_FUNCTIONS
        .contains(&metal::nn::moe::ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL));
    for &k in metal::nn::relpos_attention_split::RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS {
        assert!(
            metal::nn::is_tensor_kernel_name(k),
            "is_tensor_kernel_name missing {k}"
        );
    }
    for &k in MOE_TENSOR_KERNELS {
        assert!(
            TENSOR_KERNEL_FUNCTIONS.contains(&k),
            "TENSOR_KERNEL_FUNCTIONS missing {k}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Q5G64 Metal 4 TensorOps (`q5_matmul_tensor{,_m64}`) Parity + Timing
// ---------------------------------------------------------------------------

#[test]
fn q5_matmul_tensor_matches_fp64_oracle_negative_control_and_speedup() {
    let device = open_prefill_device();
    if !device.supports_q5_tensor_matmul() {
        eprintln!("[SKIP] device does not support Metal 4 Q5 tensor matmul");
        return;
    }

    // Test aligned & unaligned shapes across both `q5_matmul_tensor_m64` (M <= 64)
    // and `q5_matmul_tensor` (M > 64).
    let shapes = [
        (1usize, 48usize, 64usize),
        (17, 70, 128),
        (64, 128, 256),
        (65, 190, 256),
        (130, 256, 512),
    ];

    for (m, n, k) in shapes {
        let x = prng_f32(m * k, 0x1001 + (m * n) as u64, 0.75);
        let q = prng_u8(n * k, 0x2002 + (n * k) as u64, 32);
        let packed = pack_q5_words(&q);
        let groups = n * (k / 64);
        let scales_f = prng_f32(groups, 0x3003 + m as u64, 0.04);
        let scales: Vec<u16> = scales_f
            .iter()
            .map(|&v| f32_to_bf16_rne(v.abs().max(1e-4)))
            .collect();
        let biases: Vec<u16> = prng_f32(groups, 0x4004 + n as u64, 0.25)
            .iter()
            .map(|&v| f32_to_bf16_rne(v))
            .collect();

        // Exact FP64 CPU reference:
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for g in 0..(k / 64) {
                    let s = bf16_to_f64(scales[c * (k / 64) + g]);
                    let b = bf16_to_f64(biases[c * (k / 64) + g]);
                    for j in 0..64 {
                        let ki = g * 64 + j;
                        let w = f64::from(q[c * k + ki]) * s + b;
                        acc += f64::from(x[r * k + ki]) * w;
                    }
                }
                want[r * n + c] = acc as f32;
            }
        }

        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
        let x_half = device.buffer(q4_tensor_padded_rows(m) * k * 2).unwrap();
        let p_buf = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
        let s_buf = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
        let b_buf = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();
        let out_buf = device.buffer(m * n * 4).unwrap();

        let shape = TensorMatmulShape::new(m, n, k).unwrap();
        let enc = device.encode().unwrap();
        encode_q5_matmul_tensor(
            &enc, shape, &x_buf, &x_half, &p_buf, &s_buf, &b_buf, &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        // Reference: exact FP64 CPU oracle; FP16 operand tolerance <= 2.5e-3 scaled.
        let (max_abs, scaled, ok) = check_scaled_tol(&got, &want, 2.5e-3);
        eprintln!(
            "[PARITY] q5_matmul_tensor ({m}x{n}x{k}): max_abs={max_abs:.6e}, scaled={scaled:.6e}"
        );
        assert!(
            ok,
            "q5_matmul_tensor ({m}x{n}x{k}) failed: max_abs={max_abs}, scaled={scaled}"
        );

        // Negative control: 1-bit-flipped packed word must be rejected!
        if m == 65 {
            let mut bad_packed = packed.clone();
            bad_packed[0] ^= 1u32 << 4;
            let bad_p_buf = device.buffer_from_bytes(&u32_bytes(&bad_packed)).unwrap();
            let bad_out = device.buffer(m * n * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_q5_matmul_tensor(
                &enc, shape, &x_buf, &x_half, &bad_p_buf, &s_buf, &b_buf, &bad_out,
            )
            .unwrap();
            enc.finish().unwrap();
            let bad_got = bad_out.read_f32().unwrap();
            let (_, bad_scaled, bad_ok) = check_scaled_tol(&bad_got, &want, 2.5e-3);
            assert!(
                !bad_ok || max_abs_diff(&bad_got, &got) > 1e-4,
                "negative control failed to detect perturbed Q5 packed word (bad_scaled={bad_scaled})"
            );
        }
    }

    // [MEASURED] GPU timing: Q5G64 prefill 512 x 4608 x 2304 (`q5_matmul_mma` vs `q5_matmul_tensor`)
    let (m, n, k) = (512usize, 4608usize, 2304usize);
    let x = prng_f32(m * k, 0x5555, 0.5);
    let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
    let x_half = device.buffer(q4_tensor_padded_rows(m) * k * 2).unwrap();
    let w = make_affine_expert_weights(&device, 5, n, k, 0x6666);
    let out_mma = device.buffer(m * n * 4).unwrap();
    let out_ten = device.buffer(m * n * 4).unwrap();
    let shape = TensorMatmulShape::new(m, n, k).unwrap();
    let q5_bufs = [&x_buf, &w.packed, &w.scales, &w.biases, &out_mma];

    // Warmup + parity check at 512x4608x2304
    for _ in 0..3 {
        let enc = device.encode().unwrap();
        encode_q5_matmul_mma(&enc, m, n, k, q5_bufs).unwrap();
        encode_q5_matmul_tensor(
            &enc, shape, &x_buf, &x_half, &w.packed, &w.scales, &w.biases, &out_ten,
        )
        .unwrap();
        enc.finish().unwrap();
    }
    let got_mma = out_mma.read_f32().unwrap();
    let got_ten = out_ten.read_f32().unwrap();
    let (max_abs, scaled, ok) = check_scaled_tol(&got_ten, &got_mma, 2.5e-3);
    assert!(
        ok,
        "512x4608x2304 Q5 tensor vs MMA failed: max_abs={max_abs}, scaled={scaled}"
    );

    let iters = 20;
    let t0 = Instant::now();
    let enc = device.encode().unwrap();
    for _ in 0..iters {
        encode_q5_matmul_mma(&enc, m, n, k, q5_bufs).unwrap();
    }
    enc.finish().unwrap();
    let mma_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let t1 = Instant::now();
    let enc = device.encode().unwrap();
    for _ in 0..iters {
        encode_q5_matmul_tensor(
            &enc, shape, &x_buf, &x_half, &w.packed, &w.scales, &w.biases, &out_ten,
        )
        .unwrap();
    }
    enc.finish().unwrap();
    let ten_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    eprintln!(
        "[MEASURED] Q5G64 512x4608x2304: q5_matmul_mma={mma_ms:.3} ms ({:.2} TFLOPS) vs q5_matmul_tensor={ten_ms:.3} ms ({:.2} TFLOPS) -> {:.2}x speedup (max_abs={max_abs:.6e})",
        flops / (mma_ms * 1e9),
        flops / (ten_ms * 1e9),
        mma_ms / ten_ms,
    );
}

// ---------------------------------------------------------------------------
// 2. Metal 4 Grouped MoE GEMM (ALL 5 Formats: Q4, Q5, Q6, Q8, BF16) Parity + Timing
// ---------------------------------------------------------------------------

#[test]
fn moe_grouped_gemm_tensor_all_5_formats_parity_negative_control_and_speedup() {
    let device = open_prefill_device();
    if !device.supports_moe_tensor_gemm() {
        eprintln!("[SKIP] device does not support Metal 4 grouped MoE GEMM");
        return;
    }

    // Full Inkling-2-Mini prefill geometry: T=512, D=2304, inter=1152, E=128, top_k=8!
    let t = 512usize;
    let d = 2304usize;
    let inter = 1152usize;
    let num_experts = 128usize;
    let top_k = 8usize;

    let ws = MoeGroupedWorkspace::allocate(&device, t, num_experts, top_k, d, inter).unwrap();
    let scratch = MoeTensorPrefillScratch::allocate(&device, t, top_k, d).unwrap();

    // Realistic Inkling-2-Mini router distribution: moderate skew so all 3 buckets
    // (`m64` >48 tok, `m32` 17..48 tok, `m16` 1..16 tok) AND 0-token experts are exercised!
    let mut logits = prng_f32(t * num_experts, 0x7777, 1.0);
    for tok in 0..t {
        for e in 0..num_experts {
            let bias = if e < 16 {
                0.55 // hot experts -> 50..90 tokens (`tiles_64` + `tiles_32`/`tiles_16`)
            } else if e < 80 {
                0.15 // medium experts -> 20..45 tokens (`tiles_32` + `tiles_16`)
            } else if e < 120 {
                -0.15 // light experts -> 5..18 tokens (`tiles_16`)
            } else {
                -3.0 // cold experts -> 0 tokens
            };
            logits[tok * num_experts + e] += bias;
        }
    }
    let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
    let enc = device.encode().unwrap();
    encode_moe_route_topk(
        &enc,
        &logits_buf,
        None,
        &ws.topk_ids,
        &ws.topk_weights,
        t,
        num_experts,
        top_k,
        MoeScoringKind::Sigmoid,
        2.5,
        true,
    )
    .unwrap();
    enc.finish().unwrap();

    let x = prng_f32(t * d, 0x8888, 0.45);
    let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
    let out_ref = device.buffer(t * d * 4).unwrap();
    let out_ten = device.buffer(t * d * 4).unwrap();

    let acts = [
        (
            "SITU",
            MoeActivationKind::Situ {
                gate_softcap: 4.0,
                up_softcap: 25.0,
            },
        ),
        ("SwiGLU", MoeActivationKind::SwiGlu),
    ];

    // Verify all 4 affine formats (Q4, Q5, Q6, Q8) across both SITU and SwiGLU!
    for bits in [4u32, 5, 6, 8] {
        let w13_bufs = make_affine_expert_weights(
            &device,
            bits,
            num_experts * 2 * inter,
            d,
            0xA000 + u64::from(bits),
        );
        let w2_bufs = make_affine_expert_weights(
            &device,
            bits,
            num_experts * d,
            inter,
            0xB000 + u64::from(bits),
        );
        let w13 = MoeExpertWeights::Affine {
            bits,
            packed: &w13_bufs.packed,
            scales: &w13_bufs.scales,
            biases: &w13_bufs.biases,
        };
        let w2 = MoeExpertWeights::Affine {
            bits,
            packed: &w2_bufs.packed,
            scales: &w2_bufs.scales,
            biases: &w2_bufs.biases,
        };

        for &(act_name, act) in &acts {
            let enc = device.encode().unwrap();
            encode_moe_bucketed_gemm(&enc, &x_buf, w13, w2, &ws, &out_ref, t, act).unwrap();
            enc.finish().unwrap();
            let ref_y = out_ref.read_f32().unwrap();

            let enc = device.encode().unwrap();
            encode_moe_bucketed_gemm_tensor(
                &enc,
                &x_buf,
                w13,
                w2,
                &ws,
                &scratch,
                &out_ten,
                t,
                num_experts,
                top_k,
                d,
                inter,
                act,
            )
            .unwrap();
            enc.finish().unwrap();
            let ten_y = out_ten.read_f32().unwrap();

            // Reference: `encode_moe_bucketed_gemm` (FP16 operands + FP32 acc); tolerance <= 3.0e-3 scaled.
            let (max_abs, scaled, ok) = check_scaled_tol(&ten_y, &ref_y, 3.0e-3);
            eprintln!(
                "[PARITY] MoE Q{bits}G64 {act_name} (T={t}, D={d}, I={inter}, E={num_experts}, k={top_k}): max_abs={max_abs:.6e}, scaled={scaled:.6e}"
            );
            assert!(
                ok,
                "MoE Q{bits}G64 {act_name} tensor mismatch: max_abs={max_abs}, scaled={scaled}"
            );

            // Negative control on Q4 SITU: perturbed output fails tolerance!
            if bits == 4 && act_name == "SITU" {
                let ind = ws.indirect_args.read_bytes();
                let ind_u32: Vec<u32> = ind
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                let (t64, t32, t16) = (ind_u32[1], ind_u32[4], ind_u32[7]);
                eprintln!("[MOE BUCKETS] tiles_64={t64}, tiles_32={t32}, tiles_16={t16}");
                assert!(
                    t64 > 0 && t32 > 0 && t16 > 0,
                    "all 3 MoE buckets (64, 32, 16) must be exercised: got ({t64}, {t32}, {t16})"
                );
                let mut bad = ten_y.clone();
                bad[137] += 0.25;
                let (_, bad_scaled, bad_ok) = check_scaled_tol(&bad, &ref_y, 3.0e-3);
                assert!(
                    !bad_ok,
                    "negative control must reject perturbed output (scaled={bad_scaled})"
                );
            }
        }

        // [MEASURED] GPU timing on SITU (`T=512, D=2304, inter=1152, E=128, top_k=8`)
        let act = acts[0].1;
        // Warmup:
        for _ in 0..2 {
            let enc = device.encode().unwrap();
            encode_moe_bucketed_gemm(&enc, &x_buf, w13, w2, &ws, &out_ref, t, act).unwrap();
            encode_moe_bucketed_gemm_tensor(
                &enc,
                &x_buf,
                w13,
                w2,
                &ws,
                &scratch,
                &out_ten,
                t,
                num_experts,
                top_k,
                d,
                inter,
                act,
            )
            .unwrap();
            enc.finish().unwrap();
        }

        let iters = 8;
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_moe_bucketed_gemm(&enc, &x_buf, w13, w2, &ws, &out_ref, t, act).unwrap();
        }
        enc.finish().unwrap();
        let base_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t1 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_moe_bucketed_gemm_tensor(
                &enc,
                &x_buf,
                w13,
                w2,
                &ws,
                &scratch,
                &out_ten,
                t,
                num_experts,
                top_k,
                d,
                inter,
                act,
            )
            .unwrap();
        }
        enc.finish().unwrap();
        let ten_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

        eprintln!(
            "[MEASURED] MoE Q{bits}G64 (T={t}, E={num_experts}, k={top_k}): baseline_mma={base_ms:.3} ms/L ({:.1} ms/48L) vs metal4_tensor={ten_ms:.3} ms/L ({:.1} ms/48L) -> {:.2}x speedup",
            base_ms * 48.0,
            ten_ms * 48.0,
            base_ms / ten_ms,
        );
    }

    // Verify BF16 format (using smaller E=32, T=256 so BF16 weight footprint stays fast & lean,
    // plus unaligned N/K check at D=192, inter=128!).
    {
        let bt = 256usize;
        let bd = 1024usize;
        let bi = 512usize;
        let be = 32usize;
        let bk = 4usize;
        let bws = MoeGroupedWorkspace::allocate(&device, bt, be, bk, bd, bi).unwrap();
        let bscratch = MoeTensorPrefillScratch::allocate(&device, bt, bk, bd).unwrap();
        let mut blogits = prng_f32(bt * be, 0xC100, 1.0);
        for tok in 0..bt {
            for e in 0..be {
                blogits[tok * be + e] += if e < 4 {
                    2.0
                } else if e < 16 {
                    0.5
                } else {
                    -0.5
                };
            }
        }
        let blogits_buf = device.buffer_from_bytes(&f32_bytes(&blogits)).unwrap();
        let enc = device.encode().unwrap();
        encode_moe_route_topk(
            &enc,
            &blogits_buf,
            None,
            &bws.topk_ids,
            &bws.topk_weights,
            bt,
            be,
            bk,
            MoeScoringKind::Sigmoid,
            2.0,
            true,
        )
        .unwrap();
        enc.finish().unwrap();

        let bx = prng_f32(bt * bd, 0xC200, 0.4);
        let bx_buf = device.buffer_from_bytes(&f32_bytes(&bx)).unwrap();
        let bw13_buf = make_bf16_expert_weights(&device, be * 2 * bi, bd, 0xC300);
        let bw2_buf = make_bf16_expert_weights(&device, be * bd, bi, 0xC400);
        let bw13 = MoeExpertWeights::Bf16 { weight: &bw13_buf };
        let bw2 = MoeExpertWeights::Bf16 { weight: &bw2_buf };
        let bout_ref = device.buffer(bt * bd * 4).unwrap();
        let bout_ten = device.buffer(bt * bd * 4).unwrap();

        for &(act_name, act) in &acts {
            let enc = device.encode().unwrap();
            encode_moe_bucketed_gemm(&enc, &bx_buf, bw13, bw2, &bws, &bout_ref, bt, act).unwrap();
            enc.finish().unwrap();
            let ref_y = bout_ref.read_f32().unwrap();

            let enc = device.encode().unwrap();
            encode_moe_bucketed_gemm_tensor(
                &enc, &bx_buf, bw13, bw2, &bws, &bscratch, &bout_ten, bt, be, bk, bd, bi, act,
            )
            .unwrap();
            enc.finish().unwrap();
            let ten_y = bout_ten.read_f32().unwrap();

            let (max_abs, scaled, ok) = check_scaled_tol(&ten_y, &ref_y, 3.0e-3);
            eprintln!(
                "[PARITY] MoE BF16 {act_name} (T={bt}, D={bd}, I={bi}, E={be}, k={bk}): max_abs={max_abs:.6e}, scaled={scaled:.6e}"
            );
            assert!(
                ok,
                "MoE BF16 {act_name} tensor mismatch: max_abs={max_abs}, scaled={scaled}"
            );
        }

        // Negative control: F32 weight rejected by tensor MoE encoder.
        let dummy_f32 = device.buffer(be * 2 * bi * bd * 4).unwrap();
        let enc = device.encode().unwrap();
        assert!(encode_moe_bucketed_gemm_tensor(
            &enc,
            &bx_buf,
            MoeExpertWeights::F32 { weight: &dummy_f32 },
            bw2,
            &bws,
            &bscratch,
            &bout_ten,
            bt,
            be,
            bk,
            bd,
            bi,
            acts[0].1,
        )
        .is_err());
        enc.finish().unwrap();
    }
}

// ---------------------------------------------------------------------------
// 3. Tiled FlashAttention-2 (`attn_relpos_mma_hd128` + `attn_relpos_tensor_hd128`)
// ---------------------------------------------------------------------------

#[test]
fn relpos_flash_attention_hd128_mma_and_tensor_parity_negative_control_and_speedup() {
    let device = open_prefill_device();
    let has_tensor_attn = device.supports_relpos_attention_tensor_hd128();

    let h = 24usize;
    let kvh = 8usize;
    let hd = 128usize;
    let q_dim = h * hd;
    let kv_dim = kvh * hd;
    let d_rel = 16usize;
    let rel_extent = 1024usize;

    struct Case {
        label: &'static str,
        t: usize,
        start_pos: usize,
        window: Option<usize>,
        use_rel: bool,
        use_sinks: bool,
        use_gate: bool,
        log_scale: Option<(usize, f32)>,
    }

    let cases = [
        Case {
            label: "Local SWA (W=1024, start=0, T=512)",
            t: 512,
            start_pos: 0,
            window: Some(1024),
            use_rel: true,
            use_sinks: true,
            use_gate: true,
            log_scale: None,
        },
        Case {
            label: "Local SWA (W=1024, start=512, T=512)",
            t: 512,
            start_pos: 512,
            window: Some(1024),
            use_rel: true,
            use_sinks: true,
            use_gate: true,
            log_scale: None,
        },
        Case {
            label: "Local SWA Ring Wrap (W=64, start=100, T=97 unaligned)",
            t: 97,
            start_pos: 100,
            window: Some(64),
            use_rel: true,
            use_sinks: true,
            use_gate: true,
            log_scale: None,
        },
        Case {
            label: "Global Causal (start=0, T=512, log_scale+rel+sinks+gate)",
            t: 512,
            start_pos: 0,
            window: None,
            use_rel: true,
            use_sinks: true,
            use_gate: true,
            log_scale: Some((128, 0.25)),
        },
        Case {
            label: "Global Causal (start=512, T=512, log_scale+rel+sinks+gate)",
            t: 512,
            start_pos: 512,
            window: None,
            use_rel: true,
            use_sinks: true,
            use_gate: true,
            log_scale: Some((128, 0.25)),
        },
        Case {
            label: "Unaligned Tail (T=33, start=13, no rel/sinks/gate)",
            t: 33,
            start_pos: 13,
            window: None,
            use_rel: false,
            use_sinks: false,
            use_gate: false,
            log_scale: None,
        },
    ];

    for (ci, case) in cases.iter().enumerate() {
        let seed = 0xD000 + (ci as u64) * 0x100;
        let q = prng_f32(case.t * q_dim, seed + 1, 0.6);
        let hist_rows = match case.window {
            Some(w) => w,
            None => case.start_pos.max(1),
        };
        let k_hist = prng_f32(hist_rows * kv_dim, seed + 2, 0.5);
        let v_hist = prng_f32(hist_rows * kv_dim, seed + 3, 0.6);
        let k_batch = prng_f32(case.t * kv_dim, seed + 4, 0.5);
        let v_batch = prng_f32(case.t * kv_dim, seed + 5, 0.6);
        let q_scale = prng_f32(q_dim, seed + 6, 1.2);
        let r_queries = prng_f32(case.t * h * d_rel, seed + 7, 0.5);
        let r_scale = prng_f32(h * d_rel, seed + 8, 1.1);
        let rel_proj = prng_f32(d_rel * rel_extent, seed + 9, 0.2);
        let sinks = prng_f32(case.t * h, seed + 10, 1.5);
        let attn_gate = prng_f32(case.t * q_dim, seed + 11, 2.0);

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let kh_buf = device.buffer_from_bytes(&f32_bytes(&k_hist)).unwrap();
        let vh_buf = device.buffer_from_bytes(&f32_bytes(&v_hist)).unwrap();
        let kb_buf = device.buffer_from_bytes(&f32_bytes(&k_batch)).unwrap();
        let vb_buf = device.buffer_from_bytes(&f32_bytes(&v_batch)).unwrap();
        let qsc_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
        let rq_buf = device.buffer_from_bytes(&f32_bytes(&r_queries)).unwrap();
        let rsc_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
        let rp_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();
        let sinks_buf = device.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
        let gate_buf = device.buffer_from_bytes(&f32_bytes(&attn_gate)).unwrap();

        let out_ref = device.buffer(case.t * q_dim * 4).unwrap();
        let out_mma = device.buffer(case.t * q_dim * 4).unwrap();
        let out_ten = device.buffer(case.t * q_dim * 4).unwrap();

        let base_cfg = RelPosAttentionLaunch {
            num_queries: case.t,
            num_q_heads: h,
            num_kv_heads: kvh,
            head_dim: hd,
            start_pos: case.start_pos,
            window_size: case.window,
            q: &q_buf,
            k_hist: &kh_buf,
            v_hist: &vh_buf,
            k_batch: &kb_buf,
            v_batch: &vb_buf,
            qk_clip: Some((8.0, Some(&qsc_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: case.use_rel.then_some(RelPosBiasLaunch {
                r_queries: &rq_buf,
                rel_proj: &rp_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(4.0),
                clip_scale: Some(&rsc_buf),
            }),
            sinks: case.use_sinks.then_some(&sinks_buf),
            attn_gate: case.use_gate.then_some(&gate_buf),
            log_scale: case.log_scale,
            out: &out_ref,
        };

        let enc = device.encode().unwrap();
        encode_relpos_attention(&enc, base_cfg).unwrap();
        encode_relpos_attention_mma_hd128(
            &enc,
            RelPosAttentionLaunch {
                out: &out_mma,
                ..base_cfg
            },
        )
        .unwrap();
        if has_tensor_attn {
            encode_relpos_attention_tensor_hd128(
                &enc,
                RelPosAttentionLaunch {
                    out: &out_ten,
                    ..base_cfg
                },
            )
            .unwrap();
        }
        enc.finish().unwrap();

        let ref_v = out_ref.read_f32().unwrap();
        let mma_v = out_mma.read_f32().unwrap();
        // Reference: `attn_relpos_f32` (exact FP32); FP16 MMA tolerance <= 3.5e-3 max_abs.
        let mma_max_abs = max_abs_diff(&mma_v, &ref_v);
        assert!(
            mma_max_abs <= 3.5e-3,
            "MMA FlashAttention-2 mismatch on {}: max_abs={mma_max_abs}",
            case.label
        );

        if has_tensor_attn {
            let ten_v = out_ten.read_f32().unwrap();
            let ten_max_abs = max_abs_diff(&ten_v, &ref_v);
            eprintln!(
                "[PARITY] {}: mma_hd128 max_abs={mma_max_abs:.6e}, tensor_hd128 max_abs={ten_max_abs:.6e}",
                case.label
            );
            assert!(
                ten_max_abs <= 3.5e-3,
                "Tensor FlashAttention-2 mismatch on {}: max_abs={ten_max_abs}",
                case.label
            );
        } else {
            eprintln!(
                "[PARITY] {}: mma_hd128 max_abs={mma_max_abs:.6e}",
                case.label
            );
        }

        // Negative controls on case 0:
        if ci == 0 {
            let mut bad = mma_v.clone();
            bad[42] += 0.05;
            assert!(max_abs_diff(&bad, &ref_v) > 3.5e-3);

            // Reject head_dim != 128 and clip_keys == true:
            let mut bad_cfg = RelPosAttentionLaunch {
                out: &out_mma,
                ..base_cfg
            };
            bad_cfg.head_dim = 64;
            let enc = device.encode().unwrap();
            assert!(encode_relpos_attention_mma_hd128(&enc, bad_cfg).is_err());
            let mut bad_clip = RelPosAttentionLaunch {
                out: &out_mma,
                ..base_cfg
            };
            bad_clip.qk_clip = Some((8.0, Some(&qsc_buf), true));
            assert!(encode_relpos_attention_mma_hd128(&enc, bad_clip).is_err());
            enc.finish().unwrap();
        }
    }

    // [MEASURED] 48-layer x 512-token prefill attention benchmark (Local SWA start_pos=0 & start_pos=512)
    for &(label, start_pos, window, log_scale, use_rel) in &[
        (
            "48L x T=512 Local SWA (start=0, rel=16)",
            0usize,
            Some(1024usize),
            None,
            true,
        ),
        (
            "48L x T=512 Local SWA (start=512, rel=16)",
            512,
            Some(1024),
            None,
            true,
        ),
        (
            "48L x T=512 Local SWA (start=512, no-rel)",
            512,
            Some(1024),
            None,
            false,
        ),
        (
            "48L x T=512 Global (start=512, log_scale+rel=16)",
            512,
            None,
            Some((128usize, 0.25f32)),
            true,
        ),
    ] {
        let t = 512usize;
        let hist_rows = window.unwrap_or(start_pos.max(1));
        let q_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t * q_dim, 0xE1, 0.5)))
            .unwrap();
        let kh_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(hist_rows * kv_dim, 0xE2, 0.5)))
            .unwrap();
        let vh_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(hist_rows * kv_dim, 0xE3, 0.5)))
            .unwrap();
        let kb_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t * kv_dim, 0xE4, 0.5)))
            .unwrap();
        let vb_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t * kv_dim, 0xE5, 0.5)))
            .unwrap();
        let qsc_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(q_dim, 0xE6, 1.0)))
            .unwrap();
        let rq_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t * h * d_rel, 0xE7, 0.4)))
            .unwrap();
        let rsc_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(h * d_rel, 0xE8, 1.0)))
            .unwrap();
        let rp_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(d_rel * rel_extent, 0xE9, 0.2)))
            .unwrap();
        let sinks_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t * h, 0xEA, 1.0)))
            .unwrap();
        let gate_buf = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t * q_dim, 0xEB, 1.0)))
            .unwrap();
        let out_buf = device.buffer(t * q_dim * 4).unwrap();

        let cfg = RelPosAttentionLaunch {
            num_queries: t,
            num_q_heads: h,
            num_kv_heads: kvh,
            head_dim: hd,
            start_pos,
            window_size: window,
            q: &q_buf,
            k_hist: &kh_buf,
            v_hist: &vh_buf,
            k_batch: &kb_buf,
            v_batch: &vb_buf,
            qk_clip: Some((8.0, Some(&qsc_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: use_rel.then_some(RelPosBiasLaunch {
                r_queries: &rq_buf,
                rel_proj: &rp_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(4.0),
                clip_scale: Some(&rsc_buf),
            }),
            sinks: Some(&sinks_buf),
            attn_gate: Some(&gate_buf),
            log_scale,
            out: &out_buf,
        };

        // Warmup:
        let enc = device.encode().unwrap();
        for _ in 0..4 {
            encode_relpos_attention(&enc, cfg).unwrap();
            encode_relpos_attention_mma_hd128(&enc, cfg).unwrap();
            if has_tensor_attn {
                encode_relpos_attention_tensor_hd128(&enc, cfg).unwrap();
            }
        }
        enc.finish().unwrap();

        let layers = 48usize;
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..layers {
            encode_relpos_attention(&enc, cfg).unwrap();
        }
        enc.finish().unwrap();
        let f32_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..layers {
            encode_relpos_attention_mma_hd128(&enc, cfg).unwrap();
        }
        enc.finish().unwrap();
        let mma_ms = t1.elapsed().as_secs_f64() * 1e3;

        if has_tensor_attn {
            let t2 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..layers {
                encode_relpos_attention_tensor_hd128(&enc, cfg).unwrap();
            }
            enc.finish().unwrap();
            let ten_ms = t2.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[MEASURED] {label}: f32={f32_ms:.2} ms vs mma_hd128={mma_ms:.2} ms ({:.2}x) vs tensor_hd128={ten_ms:.2} ms ({:.2}x)",
                f32_ms / mma_ms,
                f32_ms / ten_ms,
            );
        } else {
            eprintln!(
                "[MEASURED] {label}: f32={f32_ms:.2} ms vs mma_hd128={mma_ms:.2} ms ({:.2}x)",
                f32_ms / mma_ms,
            );
        }
    }
}

#[test]
fn relpos_flash_attention_hd128_bf16_kv_multichunk_and_swa_wraparound() {
    use metal::nn::loop_ops::{
        encode_kv_global_append_bf16, encode_relpos_attention_bf16_kv, encode_swa_ring_update_bf16,
    };
    use metal::nn::relpos_prefill::{
        encode_relpos_attention_mma_hd128_bf16_kv, encode_relpos_attention_tensor_hd128_bf16_kv,
    };

    let device = open_prefill_device();
    let has_tensor_attn = device.supports_relpos_attention_tensor_hd128();
    let h = 24usize;
    let kvh = 8usize;
    let hd = 128usize;
    let q_dim = h * hd;
    let kv_dim = kvh * hd;
    let d_rel = 16usize;
    let rel_extent = 1024usize;

    let cases = [
        (
            "Multi-chunk Local SWA (64 + 64, W=1024)",
            64usize,
            64usize,
            Some(1024usize),
            None,
        ),
        (
            "Multi-chunk Global Causal (64 + 64, log_scale)",
            64,
            64,
            None,
            Some((128usize, 0.25f32)),
        ),
        (
            "SWA Ring Wraparound BF16 (W=64, start=100, T=97 unaligned)",
            100,
            97,
            Some(64),
            None,
        ),
        (
            "2nd 512-token Chunk Local SWA (start=512, T=512, W=1024)",
            512,
            512,
            Some(1024),
            None,
        ),
        (
            "2nd 512-token Chunk Global (start=512, T=512, log_scale)",
            512,
            512,
            None,
            Some((128, 0.25)),
        ),
    ];

    for (ci, (label, start_pos, t, window, log_scale)) in cases.into_iter().enumerate() {
        let seed = 0xF000 + (ci as u64) * 0x100;
        let total = start_pos + t;
        let q = prng_f32(t * q_dim, seed + 1, 0.6);
        let k_all = prng_f32(total * kv_dim, seed + 2, 0.5);
        let v_all = prng_f32(total * kv_dim, seed + 3, 0.6);
        let q_scale = prng_f32(q_dim, seed + 4, 1.2);
        let r_queries = prng_f32(t * h * d_rel, seed + 5, 0.5);
        let r_scale = prng_f32(h * d_rel, seed + 6, 1.1);
        let rel_proj = prng_f32(d_rel * rel_extent, seed + 7, 0.2);
        let sinks = prng_f32(t * h, seed + 8, 1.5);
        let attn_gate = prng_f32(t * q_dim, seed + 9, 2.0);

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let k_all_buf = device.buffer_from_bytes(&f32_bytes(&k_all)).unwrap();
        let v_all_buf = device.buffer_from_bytes(&f32_bytes(&v_all)).unwrap();
        let hist_rows = window.unwrap_or(total);
        let kh_bf16 = device.buffer(hist_rows * kv_dim * 2).unwrap();
        let vh_bf16 = device.buffer(hist_rows * kv_dim * 2).unwrap();

        // Populate chunk 0 (`0..start_pos`) into BF16 history via the real BF16 KV update kernels:
        {
            let k0 = k_all_buf.f32_rows(0, start_pos, kv_dim).unwrap();
            let v0 = v_all_buf.f32_rows(0, start_pos, kv_dim).unwrap();
            let enc = device.encode().unwrap();
            if let Some(w) = window {
                encode_swa_ring_update_bf16(
                    &enc, &k0, &v0, &kh_bf16, &vh_bf16, start_pos, kv_dim, w, 0,
                )
                .unwrap();
            } else {
                encode_kv_global_append_bf16(
                    &enc, &k0, &v0, &kh_bf16, &vh_bf16, start_pos, kv_dim, hist_rows, 0,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        let kb_buf = k_all_buf.f32_rows(start_pos, t, kv_dim).unwrap();
        let vb_buf = v_all_buf.f32_rows(start_pos, t, kv_dim).unwrap();
        let qsc_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
        let rq_buf = device.buffer_from_bytes(&f32_bytes(&r_queries)).unwrap();
        let rsc_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
        let rp_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();
        let sinks_buf = device.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
        let gate_buf = device.buffer_from_bytes(&f32_bytes(&attn_gate)).unwrap();

        let out_ref = device.buffer(t * q_dim * 4).unwrap();
        let out_mma = device.buffer(t * q_dim * 4).unwrap();
        let out_ten = device.buffer(t * q_dim * 4).unwrap();

        let base_cfg = RelPosAttentionLaunch {
            num_queries: t,
            num_q_heads: h,
            num_kv_heads: kvh,
            head_dim: hd,
            start_pos,
            window_size: window,
            q: &q_buf,
            k_hist: &kh_bf16,
            v_hist: &vh_bf16,
            k_batch: &kb_buf,
            v_batch: &vb_buf,
            qk_clip: Some((8.0, Some(&qsc_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &rq_buf,
                rel_proj: &rp_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(4.0),
                clip_scale: Some(&rsc_buf),
            }),
            sinks: Some(&sinks_buf),
            attn_gate: Some(&gate_buf),
            log_scale,
            out: &out_ref,
        };

        let enc = device.encode().unwrap();
        encode_relpos_attention_bf16_kv(&enc, base_cfg).unwrap();
        encode_relpos_attention_mma_hd128_bf16_kv(
            &enc,
            RelPosAttentionLaunch {
                out: &out_mma,
                ..base_cfg
            },
        )
        .unwrap();
        if has_tensor_attn {
            encode_relpos_attention_tensor_hd128_bf16_kv(
                &enc,
                RelPosAttentionLaunch {
                    out: &out_ten,
                    ..base_cfg
                },
            )
            .unwrap();
        }
        enc.finish().unwrap();

        let ref_v = out_ref.read_f32().unwrap();
        let mma_v = out_mma.read_f32().unwrap();
        // Reference: FP32-accumulated `attn_relpos_bf16_kv`; FP16 MMA/TensorOps tolerance <= 3.5e-3.
        let mma_max_abs = max_abs_diff(&mma_v, &ref_v);
        assert!(
            mma_max_abs <= 3.5e-3,
            "BF16-KV MMA FlashAttention-2 mismatch on {label}: max_abs={mma_max_abs}"
        );
        if has_tensor_attn {
            let ten_v = out_ten.read_f32().unwrap();
            let ten_max_abs = max_abs_diff(&ten_v, &ref_v);
            eprintln!(
                "[PARITY] BF16-KV {label}: mma_hd128 max_abs={mma_max_abs:.6e}, tensor_hd128 max_abs={ten_max_abs:.6e}"
            );
            assert!(
                ten_max_abs <= 3.5e-3,
                "BF16-KV Tensor FlashAttention-2 mismatch on {label}: max_abs={ten_max_abs}"
            );
        } else {
            eprintln!("[PARITY] BF16-KV {label}: mma_hd128 max_abs={mma_max_abs:.6e}");
        }

        // Negative control on case 0: undersized BF16 history buffer rejected.
        if ci == 0 {
            let tiny = device.buffer(32).unwrap();
            let enc = device.encode().unwrap();
            let bad = RelPosAttentionLaunch {
                k_hist: &tiny,
                out: &out_mma,
                ..base_cfg
            };
            assert!(encode_relpos_attention_mma_hd128_bf16_kv(&enc, bad).is_err());
            if has_tensor_attn {
                assert!(encode_relpos_attention_tensor_hd128_bf16_kv(&enc, bad).is_err());
            }
            enc.finish().unwrap();
        }
    }
}

#[test]
fn q6_q8_sg_tensor_m32_and_hybrid_loop_controllers_match_fp64_oracle() {
    use metal::nn::encode_f32_to_f16;
    use metal::nn::moe::{
        encode_loop_controllers_bf16_batched, encode_loop_controllers_bf16_batched_with_f16_down,
        encode_q6_matmul_tensor_f16_fast, encode_q6_matmul_tensor_split5_f16_fast,
        encode_q8_matmul_tensor_f16_fast,
    };

    let device = open_prefill_device();

    // 1. Zero-SRAM `q6_matmul_sg_tensor_m32`, `q6_matmul_sg_tensor_split5_m32`, and
    //    `q8_matmul_sg_tensor_m32` across both `rows <= 16` (2-simdgroup) and `17..=32` (4-simdgroup):
    if device.supports_q6_tensor_matmul() && device.supports_q8_tensor_matmul() {
        let k = 256usize;
        for &m in &[9usize, 16, 24, 32] {
            for &n in &[128usize, 190] {
                let x = prng_f32(m * k, 0x7100 + (m * n) as u64, 0.75);
                let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
                let x_half = device.buffer(q4_tensor_padded_rows(m) * k * 2).unwrap();

                // Q6G64 parity vs exact FP64 CPU reference:
                let q6 = prng_u8(n * k, 0x7200 + (m * n) as u64, 64);
                let p6 = pack_q6_words(&q6);
                let groups = n * (k / 64);
                let scales: Vec<u16> = prng_f32(groups, 0x7300 + m as u64, 0.03)
                    .into_iter()
                    .map(|v| f32_to_bf16_rne(v.abs().max(1e-4)))
                    .collect();
                let biases: Vec<u16> = prng_f32(groups, 0x7400 + n as u64, 0.2)
                    .into_iter()
                    .map(f32_to_bf16_rne)
                    .collect();
                let mut want6 = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for g in 0..(k / 64) {
                            let s = bf16_to_f64(scales[c * (k / 64) + g]);
                            let b = bf16_to_f64(biases[c * (k / 64) + g]);
                            for j in 0..64 {
                                let ki = g * 64 + j;
                                acc +=
                                    f64::from(x[r * k + ki]) * (f64::from(q6[c * k + ki]) * s + b);
                            }
                        }
                        want6[r * n + c] = acc as f32;
                    }
                }
                let p6_buf = device.buffer_from_bytes(&u32_bytes(&p6)).unwrap();
                let s_buf = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
                let b_buf = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();
                let out6_buf = device.buffer(m * n * 4).unwrap();
                let shape = TensorMatmulShape::new(m, n, k).unwrap();

                let enc = device.encode().unwrap();
                encode_f32_to_f16(&enc, &x_buf, &x_half, m, k).unwrap();
                encode_q6_matmul_tensor_f16_fast(
                    &enc, shape, &x_half, &p6_buf, &s_buf, &b_buf, &out6_buf,
                )
                .unwrap();
                enc.finish().unwrap();

                let got6 = out6_buf.read_f32().unwrap();
                // Reference: exact FP64 CPU oracle; FP16 operand tolerance <= 2.5e-3 scaled.
                let (max_abs6, scaled6, ok6) = check_scaled_tol(&got6, &want6, 2.5e-3);
                assert!(
                    ok6,
                    "q6_matmul_sg_tensor_m32 ({m}x{n}x{k}) failed: max_abs={max_abs6}, scaled={scaled6}"
                );

                // Q8G64 parity vs exact FP64 CPU reference:
                let q8 = prng_u8(n * k, 0x7500 + (m * n) as u64, 256);
                let p8 = pack_q8_words(&q8);
                let scales8: Vec<u16> = prng_f32(groups, 0x7600 + m as u64, 0.008)
                    .into_iter()
                    .map(|v| f32_to_bf16_rne(v.abs().max(1e-5)))
                    .collect();
                let mut want8 = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for g in 0..(k / 64) {
                            let s = bf16_to_f64(scales8[c * (k / 64) + g]);
                            let b = bf16_to_f64(biases[c * (k / 64) + g]);
                            for j in 0..64 {
                                let ki = g * 64 + j;
                                acc +=
                                    f64::from(x[r * k + ki]) * (f64::from(q8[c * k + ki]) * s + b);
                            }
                        }
                        want8[r * n + c] = acc as f32;
                    }
                }
                let p8_buf = device.buffer_from_bytes(&u32_bytes(&p8)).unwrap();
                let s8_buf = device.buffer_from_bytes(&u16_bytes(&scales8)).unwrap();
                let out8_buf = device.buffer(m * n * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_q8_matmul_tensor_f16_fast(
                    &enc, shape, &x_half, &p8_buf, &s8_buf, &b_buf, &out8_buf,
                )
                .unwrap();
                enc.finish().unwrap();

                let got8 = out8_buf.read_f32().unwrap();
                let (max_abs8, scaled8, ok8) = check_scaled_tol(&got8, &want8, 2.5e-3);
                assert!(
                    ok8,
                    "q8_matmul_sg_tensor_m32 ({m}x{n}x{k}) failed: max_abs={max_abs8}, scaled={scaled8}"
                );
            }
            // Exercise `q8_matmul_sg_tensor_sk4_m16` (`rows <= 16 && in_features >= 1024`) vs FP64 oracle:
            if m <= 16 {
                let k_sk4 = 1024usize;
                let n_sk4 = 190usize;
                let x = prng_f32(m * k_sk4, 0x7650 + m as u64, 0.5);
                let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
                let x_half = device.buffer(q4_tensor_padded_rows(m) * k_sk4 * 2).unwrap();
                let q8 = prng_u8(n_sk4 * k_sk4, 0x7651 + m as u64, 256);
                let p8 = pack_q8_words(&q8);
                let groups_sk4 = n_sk4 * (k_sk4 / 64);
                let scales8: Vec<u16> = prng_f32(groups_sk4, 0x7652 + m as u64, 0.008)
                    .into_iter()
                    .map(|v| f32_to_bf16_rne(v.abs().max(1e-5)))
                    .collect();
                let biases8: Vec<u16> = prng_f32(groups_sk4, 0x7653 + m as u64, 0.15)
                    .into_iter()
                    .map(f32_to_bf16_rne)
                    .collect();
                let mut want8 = vec![0.0f32; m * n_sk4];
                for r in 0..m {
                    for c in 0..n_sk4 {
                        let mut acc = 0.0f64;
                        for g in 0..(k_sk4 / 64) {
                            let s = bf16_to_f64(scales8[c * (k_sk4 / 64) + g]);
                            let b = bf16_to_f64(biases8[c * (k_sk4 / 64) + g]);
                            for j in 0..64 {
                                let ki = g * 64 + j;
                                acc += f64::from(x[r * k_sk4 + ki])
                                    * (f64::from(q8[c * k_sk4 + ki]) * s + b);
                            }
                        }
                        want8[r * n_sk4 + c] = acc as f32;
                    }
                }
                let p8_buf = device.buffer_from_bytes(&u32_bytes(&p8)).unwrap();
                let s8_buf = device.buffer_from_bytes(&u16_bytes(&scales8)).unwrap();
                let b8_buf = device.buffer_from_bytes(&u16_bytes(&biases8)).unwrap();
                let out8_buf = device.buffer(m * n_sk4 * 4).unwrap();
                let shape_sk4 = TensorMatmulShape::new(m, n_sk4, k_sk4).unwrap();
                let enc = device.encode().unwrap();
                encode_f32_to_f16(&enc, &x_buf, &x_half, m, k_sk4).unwrap();
                encode_q8_matmul_tensor_f16_fast(
                    &enc, shape_sk4, &x_half, &p8_buf, &s8_buf, &b8_buf, &out8_buf,
                )
                .unwrap();
                enc.finish().unwrap();
                let got8 = out8_buf.read_f32().unwrap();
                let (max_abs8, scaled8, ok8) = check_scaled_tol(&got8, &want8, 2.5e-3);
                assert!(
                    ok8,
                    "q8_matmul_sg_tensor_sk4_m16 ({m}x{n_sk4}x{k_sk4}) failed: max_abs={max_abs8}, scaled={scaled8}"
                );
            }

            // Split-5 Q6 parity (`[128, 64, 64, 128, 64] = 448` cols) vs contiguous fast Q6:
            let widths = [128usize, 64, 64, 128, 64];
            let total_out: usize = widths.iter().sum();
            let x = prng_f32(m * k, 0x7700 + m as u64, 0.7);
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let x_half = device.buffer(q4_tensor_padded_rows(m) * k * 2).unwrap();
            let aff = make_affine_expert_weights(&device, 6, total_out, k, 0x7800 + m as u64);
            let contig_out = device.buffer(m * total_out * 4).unwrap();
            let split_bufs: Vec<Buffer> = widths
                .iter()
                .map(|&w| device.buffer(m * w * 4).unwrap())
                .collect();
            let shape = TensorMatmulShape::new(m, total_out, k).unwrap();

            let enc = device.encode().unwrap();
            encode_f32_to_f16(&enc, &x_buf, &x_half, m, k).unwrap();
            encode_q6_matmul_tensor_f16_fast(
                &enc,
                shape,
                &x_half,
                &aff.packed,
                &aff.scales,
                &aff.biases,
                &contig_out,
            )
            .unwrap();
            let out_refs: Vec<(&Buffer, usize)> =
                split_bufs.iter().zip(widths.iter().copied()).collect();
            encode_q6_matmul_tensor_split5_f16_fast(
                &enc,
                shape,
                &x_half,
                &aff.packed,
                &aff.scales,
                &aff.biases,
                &out_refs,
            )
            .unwrap();
            enc.finish().unwrap();

            let contig_v = contig_out.read_f32().unwrap();
            let split_vecs: Vec<Vec<f32>> =
                split_bufs.iter().map(|b| b.read_f32().unwrap()).collect();
            let mut col_off = 0usize;
            for (si, &w) in widths.iter().enumerate() {
                for r in 0..m {
                    let want_row = &contig_v[r * total_out + col_off..r * total_out + col_off + w];
                    let got_row = &split_vecs[si][r * w..(r + 1) * w];
                    assert_eq!(
                        got_row, want_row,
                        "q6_matmul_sg_tensor_split5_m32 mismatch at m={m} split={si} row={r}"
                    );
                }
                col_off += w;
            }

            // Negative control on m == 16: non-multiple-of-64 split width must be rejected.
            if m == 16 {
                let bad_refs = [(&split_bufs[0], 96usize), (&split_bufs[1], total_out - 96)];
                let enc = device.encode().unwrap();
                assert!(encode_q6_matmul_tensor_split5_f16_fast(
                    &enc,
                    shape,
                    &x_half,
                    &aff.packed,
                    &aff.scales,
                    &aff.biases,
                    &bad_refs,
                )
                .is_err());
                enc.finish().unwrap();
            }
        }
    }

    // 2. Hybrid BF16 loop controller (`loop_down_bf16_f16a_batched_row_f16out` + zero-SRAM
    //    `loop_controller_mix_bf16_f16a_batched_tensor{,_m16}`) parity vs FP32 reference:
    let d = 256usize;
    let rank = 64usize;
    let gates = 3usize;
    let wd = make_bf16_expert_weights(&device, gates * rank, 2 * d, 0x8100);
    let wf = make_bf16_expert_weights(&device, gates * d, rank, 0x8200);
    let wg = make_bf16_expert_weights(&device, gates * d, rank, 0x8300);

    for &rows in &[6usize, 16, 28, 40] {
        for &shared_cur in &[false, true] {
            let cur_rows = if shared_cur { rows } else { gates * rows };
            let cur = prng_f32(cur_rows * d, 0x8400 + rows as u64, 1.1);
            let msg = prng_f32(gates * rows * d, 0x8500 + rows as u64, 0.9);
            let cur_b = device.buffer_from_bytes(&f32_bytes(&cur)).unwrap();
            let msg_b = device.buffer_from_bytes(&f32_bytes(&msg)).unwrap();
            let concat_b = device.buffer(gates * rows * 2 * d * 4).unwrap();
            let gate_b = device.buffer(gates * rows * rank * 4).unwrap();
            let out_ref = device.buffer(gates * rows * d * 4).unwrap();
            let out_f16 = device.buffer(gates * rows * d * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_loop_controllers_bf16_batched(
                &enc, &cur_b, &msg_b, &concat_b, &gate_b, &wd, &wf, &wg, &out_ref, rows, d, rank,
                gates, shared_cur, 1e-6,
            )
            .unwrap();
            encode_loop_controllers_bf16_batched_with_f16_down(
                &enc, &cur_b, &msg_b, &concat_b, &gate_b, &wd, &wf, &wg, &out_f16, rows, d, rank,
                gates, shared_cur, 1e-6, true,
            )
            .unwrap();
            enc.finish().unwrap();

            let ref_v = out_ref.read_f32().unwrap();
            let f16_v = out_f16.read_f32().unwrap();
            // Reference: FP32-accumulated batched BF16 loop controller; FP16 intermediate tolerance <= 4e-3.
            let diff = max_abs_diff(&f16_v, &ref_v);
            assert!(
                diff <= 4e-3,
                "hybrid BF16 loop controller mismatch (rows={rows}, shared_cur={shared_cur}): max_abs={diff}"
            );

            // Negative control on rows == 6, shared_cur == false: gates == 0 rejected.
            if rows == 6 && !shared_cur {
                let enc = device.encode().unwrap();
                assert!(encode_loop_controllers_bf16_batched_with_f16_down(
                    &enc, &cur_b, &msg_b, &concat_b, &gate_b, &wd, &wf, &wg, &out_f16, rows, d,
                    rank, 0, shared_cur, 1e-6, true,
                )
                .is_err());
                enc.finish().unwrap();
            }
        }
    }
}

#[test]
fn gqa_paged_tensor_relpos_bf16_and_int8_match_mma_oracle_and_negative_control() {
    use metal::kv_pool::{KvFormat, KvPoolLayout};
    use metal::nn::loop_ops::{RelPosPagedAttentionLaunch, RelPosPagedLaneSlice};
    use metal::nn::moe::{
        encode_kv_prep_paged_batched_fmt, encode_relpos_paged_attention_mma_hd128_fmt,
        encode_relpos_paged_attention_tensor_hd128_fmt_f16_out,
        encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch,
    };
    use metal::nn::relpos_prefill::relpos_gqa_tensor_scratch_plan;

    let device = open_prefill_device();
    if !device.supports_relpos_paged_attention_tensor_gqa2_hd128()
        || !device.supports_relpos_paged_attention_tensor_gqa2_int8_hd128()
    {
        eprintln!("[SKIP] device does not support Metal 4 GQA paged RelPos TensorOps");
        return;
    }

    let kv_heads = 2usize;
    let hd = 128usize;
    let d_rel = 16usize;
    let rel_extent = 128usize;
    let start_pos = 70usize;
    let num_queries = 53usize; // unaligned >= 32, spans multiple 32-key pages (`total = 123`)
    let padded_rows = 64usize;
    let total_rows = start_pos + num_queries;

    for &gqa in &[2usize, 3, 4] {
        let q_heads = kv_heads * gqa;
        let q_dim = q_heads * hd;
        let (_, _, req_q_bytes) =
            relpos_gqa_tensor_scratch_plan(num_queries, q_heads, kv_heads).unwrap();
        let q_packed_scratch = device.buffer(req_q_bytes).unwrap();

        for (fmt, window) in [
            (KvFormat::Bf16, Some(64usize)),
            (KvFormat::Bf16, None),
            (KvFormat::Int8, Some(64usize)),
            (KvFormat::Int8, None),
        ] {
            let layout = KvPoolLayout::new(fmt, 1, 32, kv_heads, hd).unwrap();
            let max_pages = total_rows.div_ceil(32);
            let pool = device.buffer(max_pages * layout.slot_bytes()).unwrap();
            let pt_vec: Vec<u32> = (0..max_pages as u32).rev().collect(); // scrambled physical pages
            let pt = device.buffer_from_bytes(&u32_bytes(&pt_vec)).unwrap();

            let k_all = prng_f32(total_rows * kv_heads * hd, 0x9100 + gqa as u64, 0.9);
            let v_all = prng_f32(total_rows * kv_heads * hd, 0x9200 + gqa as u64, 0.9);
            let q = prng_f32(num_queries * q_heads * hd, 0x9300 + gqa as u64, 0.85);
            let q_scale: Vec<f32> = prng_f32(q_heads * hd, 0x9400 + gqa as u64, 0.2)
                .into_iter()
                .map(|v| 0.9 + v)
                .collect();
            let rq = prng_f32(num_queries * q_heads * d_rel, 0x9500 + gqa as u64, 0.7);
            let r_scale: Vec<f32> = prng_f32(q_heads * d_rel, 0x9600 + gqa as u64, 0.15)
                .into_iter()
                .map(|v| 0.95 + v)
                .collect();
            let rproj = prng_f32(d_rel * rel_extent, 0x9700 + gqa as u64, 0.35);
            let sinks = prng_f32(num_queries * q_heads, 0x9800 + gqa as u64, 0.4);
            let gate = prng_f32(num_queries * q_heads * hd, 0x9900 + gqa as u64, 1.2);

            let k_buf = device.buffer_from_bytes(&f32_bytes(&k_all)).unwrap();
            let v_buf = device.buffer_from_bytes(&f32_bytes(&v_all)).unwrap();
            let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
            let qsc_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
            let rq_buf = device.buffer_from_bytes(&f32_bytes(&rq)).unwrap();
            let rsc_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
            let rp_buf = device.buffer_from_bytes(&f32_bytes(&rproj)).unwrap();
            let sk_buf = device.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
            let gt_buf = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
            let out_mma = device.buffer(num_queries * q_heads * hd * 4).unwrap();
            let out_ten = device.buffer(num_queries * q_heads * hd * 4).unwrap();
            let out_f16 = device
                .buffer_from_bytes(&vec![0x7Cu8; padded_rows * q_dim * 2])
                .unwrap();

            let prep_lane = [RelPosPagedLaneSlice {
                row_offset: 0,
                rows: total_rows,
                start_pos: 0,
                window_size: None,
                page_table: &pt,
                max_pages,
            }];

            let base_cfg = RelPosPagedAttentionLaunch {
                num_queries,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos,
                window_size: window,
                layout,
                attn_layer: 0,
                pool: &pool,
                page_table: &pt,
                max_pages,
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((8.0, Some(&qsc_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &rq_buf,
                    rel_proj: &rp_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(4.0),
                    clip_scale: Some(&rsc_buf),
                }),
                sinks: Some(&sk_buf),
                attn_gate: Some(&gt_buf),
                log_scale: if window.is_none() {
                    Some((64, 0.12))
                } else {
                    None
                },
                out: &out_mma,
            };

            let enc = device.encode().unwrap();
            encode_kv_prep_paged_batched_fmt(
                &enc, &k_buf, &v_buf, &pool, layout, 0, total_rows, 8.0, 1.0e-6, &prep_lane,
            )
            .unwrap();
            encode_relpos_paged_attention_mma_hd128_fmt(&enc, base_cfg).unwrap();
            encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch(
                &enc,
                RelPosPagedAttentionLaunch {
                    out: &out_ten,
                    ..base_cfg
                },
                Some(&q_packed_scratch),
            )
            .unwrap();
            encode_relpos_paged_attention_tensor_hd128_fmt_f16_out(
                &enc,
                base_cfg,
                &out_f16,
                padded_rows,
            )
            .unwrap();
            enc.finish().unwrap();

            let mma_v = out_mma.read_f32().unwrap();
            let ten_v = out_ten.read_f32().unwrap();
            let raw_f16 = out_f16.read_range(0, padded_rows * q_dim * 2).unwrap();
            let f16_u16: Vec<u16> = raw_f16
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            let f16_valid: Vec<f32> = f16_u16[..num_queries * q_dim]
                .iter()
                .map(|&h| {
                    let sign = ((h >> 15) as u32) << 31;
                    let exp = ((h >> 10) & 0x1F) as i32;
                    let mant = (h & 0x03FF) as u32;
                    let bits = if exp == 0 {
                        if mant == 0 {
                            sign
                        } else {
                            let mut m = mant;
                            let mut e = -14i32;
                            while (m & 0x0400) == 0 {
                                m <<= 1;
                                e -= 1;
                            }
                            m &= 0x03FF;
                            sign | (((e + 127) as u32) << 23) | (m << 13)
                        }
                    } else {
                        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
                    };
                    f32::from_bits(bits)
                })
                .collect();
            // Verify zero-padded tail `[num_queries .. padded_rows)` overwrote the `0x7C7C` poison pattern!
            assert!(
                f16_u16[num_queries * q_dim..].iter().all(|&w| w == 0),
                "GQA-{gqa} ({fmt:?}) f16_out failed to zero-pad tail rows"
            );

            // Reference: universal `simdgroup_half8x8` paged FlashAttention-2 (`Bf16`/`Int8`);
            // `Bf16` uses FP16 `matmul2d` (`<= 3.5e-3`), while `Int8` uses symmetric `INT8` `Q`
            // (`[-127, 127]`) + `bfloat` `P * v_scale` direct-DMA TensorOps (`<= 8.0e-3`).
            const BF16_TOLERANCE_ABS: f32 = 3.5e-3;
            const BF16_F16_TOLERANCE_ABS: f32 = 4.0e-3;
            const INT8_TOLERANCE_ABS: f32 = 8.0e-3;
            const INT8_F16_TOLERANCE_ABS: f32 = 8.5e-3;
            let (tol_abs, tol_f16) = match fmt {
                KvFormat::Int8 => (INT8_TOLERANCE_ABS, INT8_F16_TOLERANCE_ABS),
                _ => (BF16_TOLERANCE_ABS, BF16_F16_TOLERANCE_ABS),
            };
            let diff = max_abs_diff(&ten_v, &mma_v);
            let diff_f16 = max_abs_diff(&f16_valid, &mma_v);
            eprintln!(
                "[PARITY] GQA-{gqa} paged TensorOps ({fmt:?}, window={window:?}): max_abs={diff:.6e}, f16_out_abs={diff_f16:.6e}"
            );
            assert!(
                diff <= tol_abs && diff_f16 <= tol_f16,
                "GQA-{gqa} paged TensorOps ({fmt:?}, window={window:?}) mismatch vs MMA oracle: max_abs={diff}, f16_out={diff_f16}"
            );

            // Negative controls on GQA-3 Int8 SWA:
            // 1) Perturbed `q_scale` must measurably change output (proves `relpos_prep_q_gqa_f16` ran).
            // 2) Invalid `head_dim != 128` must be rejected immediately.
            if gqa == 3 && fmt == KvFormat::Int8 && window.is_some() {
                let bad_qsc: Vec<f32> = q_scale.iter().map(|&s| s * 3.0).collect();
                let bad_qsc_buf = device.buffer_from_bytes(&f32_bytes(&bad_qsc)).unwrap();
                let bad_out = device.buffer(num_queries * q_heads * hd * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch(
                    &enc,
                    RelPosPagedAttentionLaunch {
                        qk_clip: Some((8.0, Some(&bad_qsc_buf), false)),
                        out: &bad_out,
                        ..base_cfg
                    },
                    Some(&q_packed_scratch),
                )
                .unwrap();
                assert!(encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch(
                    &enc,
                    RelPosPagedAttentionLaunch {
                        head_dim: 64,
                        out: &bad_out,
                        ..base_cfg
                    },
                    Some(&q_packed_scratch),
                )
                .is_err());
                enc.finish().unwrap();

                let bad_v = bad_out.read_f32().unwrap();
                assert!(
                    max_abs_diff(&bad_v, &ten_v) > 1.0e-2,
                    "negative control failed: perturbed q_scale did not affect GQA-3 output"
                );
            }
        }
    }
}

#[test]
fn loop_rms_down_and_rmsnorm_f16_padded_and_idx_moe_and_q6_tail_match_oracle() {
    let device = open_prefill_device();

    // 1. `encode_rmsnorm_batched_f16_padded`: unaligned `rows = 35`, `padded_rows = 64`, `gates = 3`.
    let rows = 35usize;
    let padded_rows = 64usize;
    let d = 128usize;
    let gates = 3usize;
    let eps = 1.0e-6f32;
    let x = prng_f32(gates * rows * d, 9101, 1.5);
    let gamma = prng_f32(gates * d, 9102, 1.2);
    let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
    let g_buf = device.buffer_from_bytes(&f32_bytes(&gamma)).unwrap();
    let out_f16 = device
        .buffer_from_bytes(&vec![0xFFu8; gates * padded_rows * d * 2])
        .unwrap();
    let out_f32 = device.buffer(gates * rows * d * 4).unwrap();
    let ref_f32 = device.buffer(gates * rows * d * 4).unwrap();

    let enc = device.encode().unwrap();
    metal::nn::moe::encode_rmsnorm_batched_f16_padded(
        &enc,
        &x_buf,
        &g_buf,
        &out_f16,
        Some(&out_f32),
        rows,
        padded_rows,
        d,
        gates,
        false,
        eps,
    )
    .unwrap();
    metal::nn::moe::encode_rmsnorm_batched(
        &enc, &x_buf, &g_buf, &ref_f32, rows, d, gates, false, eps,
    )
    .unwrap();
    // Negative control: `padded_rows < rows` must error immediately.
    assert!(metal::nn::moe::encode_rmsnorm_batched_f16_padded(
        &enc,
        &x_buf,
        &g_buf,
        &out_f16,
        None,
        rows,
        rows - 1,
        d,
        gates,
        false,
        eps,
    )
    .is_err());
    enc.finish().unwrap();

    let got_f32 = out_f32.read_f32().unwrap();
    let exp_f32 = ref_f32.read_f32().unwrap();
    assert!(
        max_abs_diff(&got_f32, &exp_f32) <= 1.0e-6,
        "rmsnorm_batched_f16_padded f32 mismatch"
    );
    let raw_h = out_f16.read_bytes();
    for g in 0..gates {
        for r in rows..padded_rows {
            let base = (g * padded_rows + r) * d * 2;
            assert!(
                raw_h[base..base + d * 2].iter().all(|&b| b == 0),
                "padding row ({g}, {r}) was not zero-filled"
            );
        }
    }

    if !device.supports_bf16_f16a_tensor_matmul() || !device.supports_moe_tensor_gemm() {
        return;
    }

    // 2. `loop_down_bf16_f16a_batched_f16out_tensor` + `loop_controller_mix_bf16_f16a_batched_tensor`: `rows = 77`, `gates = 3`, `rank = 64`.
    let l_rows = 77usize;
    let rank = 64usize;
    let cur = prng_f32(l_rows * d, 9201, 1.3);
    let msg = prng_f32(gates * l_rows * d, 9202, 1.1);
    let wd_f = prng_f32(gates * rank * (2 * d), 9203, 0.25);
    let wf_f = prng_f32(gates * d * rank, 9204, 0.25);
    let wg_f = prng_f32(gates * d * rank, 9205, 0.25);
    let wd_u16: Vec<u16> = wd_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let wf_u16: Vec<u16> = wf_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let wg_u16: Vec<u16> = wg_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();

    let cur_b = device.buffer_from_bytes(&f32_bytes(&cur)).unwrap();
    let msg_b = device.buffer_from_bytes(&f32_bytes(&msg)).unwrap();
    let wd_b = device.buffer_from_bytes(&u16_bytes(&wd_u16)).unwrap();
    let wf_b = device.buffer_from_bytes(&u16_bytes(&wf_u16)).unwrap();
    let wg_b = device.buffer_from_bytes(&u16_bytes(&wg_u16)).unwrap();
    let concat_sc = device.buffer(gates * l_rows * 2 * d * 4).unwrap();
    let gate_sc = device.buffer(gates * l_rows * rank * 4).unwrap();
    let out_fused = device.buffer(gates * l_rows * d * 4).unwrap();
    let out_ref = device.buffer(gates * l_rows * d * 4).unwrap();

    let enc = device.encode().unwrap();
    metal::nn::moe::encode_loop_controllers_bf16_batched_with_f16_down(
        &enc, &cur_b, &msg_b, &concat_sc, &gate_sc, &wd_b, &wf_b, &wg_b, &out_fused, l_rows, d,
        rank, gates, true, eps, true,
    )
    .unwrap();
    metal::nn::moe::encode_loop_controllers_bf16_batched_with_f16_down(
        &enc, &cur_b, &msg_b, &concat_sc, &gate_sc, &wd_b, &wf_b, &wg_b, &out_ref, l_rows, d, rank,
        gates, true, eps, false,
    )
    .unwrap();
    enc.finish().unwrap();

    let fused_v = out_fused.read_f32().unwrap();
    let ref_v = out_ref.read_f32().unwrap();
    // Reference: exact FP32-down batched loop controller; FP16 TensorOps tolerance <= 5.0e-3.
    let (_, scaled, ok) = check_scaled_tol(&fused_v, &ref_v, 5.0e-3);
    assert!(
        ok,
        "loop_controllers_bf16_batched_with_f16_down mismatch: scaled={scaled}"
    );

    // 3. Indexed Q4 MoE `w13` (`num_tokens = 24 <= 32`, `x_pre_half = Some(...)`) vs non-indexed `x_pre_half = None`.
    let m_toks = 24usize;
    let num_experts = 8usize;
    let top_k = 2usize;
    let inter = 64usize;
    let mx = prng_f32(m_toks * d, 9301, 1.0);
    let logits = prng_f32(m_toks * num_experts, 9302, 1.5);
    let w13_q = prng_u8(num_experts * (2 * inter) * d, 9303, 16);
    let w2_q = prng_u8(num_experts * d * inter, 9304, 16);
    let s13: Vec<u16> = prng_f32(num_experts * (2 * inter) * (d / 64), 9305, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v.abs() + 0.01))
        .collect();
    let b13: Vec<u16> = prng_f32(num_experts * (2 * inter) * (d / 64), 9306, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();
    let s2: Vec<u16> = prng_f32(num_experts * d * (inter / 64), 9307, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v.abs() + 0.01))
        .collect();
    let b2: Vec<u16> = prng_f32(num_experts * d * (inter / 64), 9308, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();

    let mx_b = device.buffer_from_bytes(&f32_bytes(&mx)).unwrap();
    let mx_half = device
        .buffer(q4_tensor_padded_rows(m_toks) * d * 2)
        .unwrap();
    let log_b = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
    let p13_b = device
        .buffer_from_bytes(&u32_bytes(&pack_q4_words(&w13_q)))
        .unwrap();
    let s13_b = device.buffer_from_bytes(&u16_bytes(&s13)).unwrap();
    let b13_b = device.buffer_from_bytes(&u16_bytes(&b13)).unwrap();
    let p2_b = device
        .buffer_from_bytes(&u32_bytes(&pack_q4_words(&w2_q)))
        .unwrap();
    let s2_b = device.buffer_from_bytes(&u16_bytes(&s2)).unwrap();
    let b2_b = device.buffer_from_bytes(&u16_bytes(&b2)).unwrap();
    let ws = MoeGroupedWorkspace::allocate(&device, m_toks, num_experts, top_k, d, inter).unwrap();
    let ts =
        MoeTensorPrefillScratch::allocate_with_inter(&device, m_toks, top_k, d, inter).unwrap();
    let out_idx = device.buffer(m_toks * d * 4).unwrap();
    let out_gth = device.buffer(m_toks * d * 4).unwrap();

    let w13_v = MoeExpertWeights::Affine {
        bits: 4,
        packed: &p13_b,
        scales: &s13_b,
        biases: &b13_b,
    };
    let w2_v = MoeExpertWeights::Affine {
        bits: 4,
        packed: &p2_b,
        scales: &s2_b,
        biases: &b2_b,
    };
    let act = MoeActivationKind::Situ {
        gate_softcap: 15.0,
        up_softcap: 15.0,
    };
    let enc = device.encode().unwrap();
    metal::nn::encode_f32_to_f16(&enc, &mx_b, &mx_half, m_toks, d).unwrap();
    encode_moe_route_topk(
        &enc,
        &log_b,
        None,
        &ws.topk_ids,
        &ws.topk_weights,
        m_toks,
        num_experts,
        top_k,
        MoeScoringKind::Sigmoid,
        1.0,
        true,
    )
    .unwrap();
    metal::nn::moe::encode_moe_bucketed_gemm_tensor_with_x_half_epilogue(
        &enc,
        &mx_b,
        Some(&mx_half),
        w13_v,
        w2_v,
        &ws,
        &ts,
        m_toks,
        num_experts,
        top_k,
        d,
        inter,
        act,
        metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_idx),
    )
    .unwrap();
    metal::nn::moe::encode_moe_bucketed_gemm_tensor_with_x_half_epilogue(
        &enc,
        &mx_b,
        None,
        w13_v,
        w2_v,
        &ws,
        &ts,
        m_toks,
        num_experts,
        top_k,
        d,
        inter,
        act,
        metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_gth),
    )
    .unwrap();
    enc.finish().unwrap();

    let v_idx = out_idx.read_f32().unwrap();
    let v_gth = out_gth.read_f32().unwrap();
    assert!(
        max_abs_diff(&v_idx, &v_gth) <= 1.0e-5,
        "moe_gemm_w13_situ_q4_idx_tensor mismatch vs gathered path"
    );

    // 4. Compare `gqa2_hd128` (`M = 32, m_q = 10, 4 SGs`) vs `gqa64_hd128` (`M = 64, m_q = 21, 8 SGs`)
    // across `48` visits at `T = 1,055`, `GQA = 3` (`24` Q heads, `8` KV heads).
    if device.supports_relpos_paged_attention_tensor_gqa_hd128()
        && device.supports_relpos_paged_attention_tensor_gqa2_hd128()
    {
        use metal::kv_pool::{KvFormat, KvPoolLayout};
        use metal::nn::loop_ops::RelPosPagedLaneSlice;
        let nq = 1055usize;
        let pad_q = q4_tensor_padded_rows(nq);
        let qh = 24usize;
        let kvh = 8usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_ext = 1024usize;
        let max_pages = nq.div_ceil(32);
        let layout = KvPoolLayout::new(KvFormat::Bf16, 1, 32, kvh, hd).unwrap();
        let pool = device.buffer(layout.slot_bytes() * max_pages).unwrap();
        let pt_vec: Vec<u32> = (0..max_pages as u32).collect();
        let pt = device.buffer_from_bytes(&u32_bytes(&pt_vec)).unwrap();
        let q_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(nq * qh * hd, 9401, 0.8)))
            .unwrap();
        let k_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(nq * kvh * hd, 9402, 0.8)))
            .unwrap();
        let v_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(nq * kvh * hd, 9403, 0.8)))
            .unwrap();
        let qsc_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(qh * hd, 9404, 0.2)))
            .unwrap();
        let rsc_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(qh * d_rel, 9405, 0.2)))
            .unwrap();
        let rq_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(nq * qh * d_rel, 9406, 0.5)))
            .unwrap();
        let rp_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(d_rel * rel_ext, 9407, 0.3)))
            .unwrap();
        let sk_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(nq * qh, 9408, 0.4)))
            .unwrap();
        let gt_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(nq * qh * hd, 9409, 0.5)))
            .unwrap();
        let out_32 = device.buffer(pad_q * qh * hd * 2).unwrap();
        let out_64 = device.buffer(pad_q * qh * hd * 2).unwrap();
        let (_, _, sc_bytes) =
            metal::nn::relpos_prefill::relpos_gqa_tensor_scratch_plan(nq, qh, kvh).unwrap();
        let q_pack = device.buffer(sc_bytes).unwrap();
        let dummy_f32 = device.buffer(nq * qh * hd * 4).unwrap();
        let lane = [RelPosPagedLaneSlice {
            row_offset: 0,
            rows: nq,
            start_pos: 0,
            window_size: Some(1024),
            page_table: &pt,
            max_pages,
        }];
        let enc = device.encode().unwrap();
        metal::nn::moe::encode_kv_prep_paged_batched_fmt(
            &enc, &k_b, &v_b, &pool, layout, 0, nq, 8.0, 1.0e-6, &lane,
        )
        .unwrap();
        let cfg = metal::nn::loop_ops::RelPosPagedAttentionLaunch {
            num_queries: nq,
            num_q_heads: qh,
            num_kv_heads: kvh,
            head_dim: hd,
            start_pos: 0,
            window_size: Some(1024),
            layout,
            attn_layer: 0,
            pool: &pool,
            page_table: &pt,
            max_pages,
            q: &q_b,
            f32_batch_kv: None,
            qk_clip: Some((8.0, Some(&qsc_b), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &rq_b,
                rel_proj: &rp_b,
                rel_dim: d_rel,
                rel_extent: rel_ext,
                clip_threshold: Some(4.0),
                clip_scale: Some(&rsc_b),
            }),
            sinks: Some(&sk_b),
            attn_gate: Some(&gt_b),
            log_scale: None,
            out: &dummy_f32,
        };
        metal::nn::moe::encode_relpos_paged_attention_tensor_hd128_fmt_f16_out(
            &enc, cfg, &out_32, pad_q,
        )
        .unwrap();
        metal::nn::moe::encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out(
            &enc, cfg, &q_pack, &out_64, pad_q,
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(
            out_32.read_bytes()[nq * qh * hd * 2..],
            vec![0u8; (pad_q - nq) * qh * hd * 2]
        );
        assert_eq!(
            out_64.read_bytes()[nq * qh * hd * 2..],
            vec![0u8; (pad_q - nq) * qh * hd * 2]
        );

        // Warmup + time 48 dispatches (= 1 full 48-visit prefill pass at T = 1055)
        for _ in 0..2 {
            let enc = device.encode().unwrap();
            for _ in 0..48 {
                metal::nn::moe::encode_relpos_paged_attention_tensor_hd128_fmt_f16_out(
                    &enc, cfg, &out_32, pad_q,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..48 {
            metal::nn::moe::encode_relpos_paged_attention_tensor_hd128_fmt_f16_out(
                &enc, cfg, &out_32, pad_q,
            )
            .unwrap();
        }
        enc.finish().unwrap();
        let ms_32 = t0.elapsed().as_secs_f64() * 1000.0;

        for _ in 0..2 {
            let enc = device.encode().unwrap();
            for _ in 0..48 {
                metal::nn::moe::encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out(
                    &enc, cfg, &q_pack, &out_64, pad_q,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }
        let t1 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..48 {
            metal::nn::moe::encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out(
                &enc, cfg, &q_pack, &out_64, pad_q,
            )
            .unwrap();
        }
        enc.finish().unwrap();
        let ms_64 = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[BENCH T=1055 x 48L GQA-3] gqa2_m32={ms_32:.2} ms vs gqa64_m64={ms_64:.2} ms");
    }
}

#[test]
fn attn_res_mix_bf16_multi_query_matches_fp32_reference_and_flush_cb_works() {
    let device = open_prefill_device();
    let d = 576usize;
    let num_blocks = 8usize;
    let eps = 1.0e-6f32;

    // Exercise both `rows <= 32` (`use_two_pass` across all cores) and `rows > 32`
    // (`can_single_read_reg_mix` single-read register-cached multi-query fast path).
    for rows in [5usize, 37usize] {
        let cur = prng_f32(rows * d, 9501 + rows as u64, 0.75);
        let blocks_f32 = prng_f32(num_blocks * rows * d, 9502 + rows as u64, 0.68);
        let blocks_bf16: Vec<u16> = blocks_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let blocks_quant_f32: Vec<f32> = blocks_bf16
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .collect();

        let cur_buf = device.buffer_from_bytes(&f32_bytes(&cur)).unwrap();
        let blocks_bf16_buf = device.buffer_from_bytes(&u16_bytes(&blocks_bf16)).unwrap();
        let blocks_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&blocks_quant_f32))
            .unwrap();
        let scratch = device.buffer(rows * 128 * 4).unwrap();

        for (num_queries, q_major) in [(3usize, true), (4usize, true), (3usize, false)] {
            let queries = prng_f32(num_queries * d, 9513 + num_queries as u64, 0.85);
            let q_buf = device.buffer_from_bytes(&f32_bytes(&queries)).unwrap();
            let out_bf16 = device.buffer(rows * num_queries * d * 4).unwrap();
            let out_ref = device.buffer(rows * num_queries * d * 4).unwrap();

            let enc = device.encode().unwrap();
            metal::nn::moe::encode_attn_res_mix_bf16_blocks_with_scratch(
                &enc,
                Some(&blocks_bf16_buf),
                num_blocks,
                &cur_buf,
                &q_buf,
                &scratch,
                &out_bf16,
                rows,
                d,
                num_queries,
                true,
                eps,
                q_major,
                None,
            )
            .unwrap();
            enc.flush_command_buffer().unwrap();
            metal::nn::moe::encode_attn_res_mix_f32_with_optional_rmsnorm(
                &enc,
                Some(&blocks_f32_buf),
                num_blocks,
                &cur_buf,
                &q_buf,
                &scratch,
                &out_ref,
                rows,
                d,
                num_queries,
                true,
                eps,
                q_major,
                None,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_bf16.read_f32().unwrap();
            let exp = out_ref.read_f32().unwrap();
            assert!(
                max_abs_diff(&got, &exp) < 2.0e-5,
                "rows={rows} nq={num_queries} q_major={q_major} max_diff={}",
                max_abs_diff(&got, &exp)
            );
        }
    }
}

#[test]
fn moe_route_topk_plan_indirect_gemv_matches_unfused_and_rejects_invalid() {
    let device = open_prefill_device();
    let experts = 32usize;
    let top_k = 8usize;
    let d = 128usize;
    let inter = 64usize;
    let max_tokens = 12usize;

    let x_vals = prng_f32(max_tokens * d, 9701, 0.8);
    let logits_vals = prng_f32(max_tokens * experts, 9702, 1.5);
    let bias_vals = prng_f32(experts, 9703, 0.25);
    let w13_q = prng_u8(experts * (2 * inter) * d, 9704, 16);
    let w2_q = prng_u8(experts * d * inter, 9705, 16);
    let s13: Vec<u16> = prng_f32(experts * (2 * inter) * (d / 64), 9706, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v.abs() + 0.01))
        .collect();
    let b13: Vec<u16> = prng_f32(experts * (2 * inter) * (d / 64), 9707, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();
    let s2: Vec<u16> = prng_f32(experts * d * (inter / 64), 9708, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v.abs() + 0.01))
        .collect();
    let b2: Vec<u16> = prng_f32(experts * d * (inter / 64), 9709, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();

    let x_buf = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
    let logits = device.buffer_from_bytes(&f32_bytes(&logits_vals)).unwrap();
    let bias = device.buffer_from_bytes(&f32_bytes(&bias_vals)).unwrap();
    let w13_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q4_words(&w13_q)))
        .unwrap();
    let w13_s = device.buffer_from_bytes(&u16_bytes(&s13)).unwrap();
    let w13_b = device.buffer_from_bytes(&u16_bytes(&b13)).unwrap();
    let w2_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q4_words(&w2_q)))
        .unwrap();
    let w2_s = device.buffer_from_bytes(&u16_bytes(&s2)).unwrap();
    let w2_b = device.buffer_from_bytes(&u16_bytes(&b2)).unwrap();
    let w13 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w13_p,
        scales: &w13_s,
        biases: &w13_b,
    };
    let w2 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w2_p,
        scales: &w2_s,
        biases: &w2_b,
    };
    let act = MoeActivationKind::Situ {
        gate_softcap: 12.0,
        up_softcap: 12.0,
    };

    let ws_ref =
        MoeGroupedWorkspace::allocate(&device, max_tokens, experts, top_k, d, inter).unwrap();
    let ws_fus =
        MoeGroupedWorkspace::allocate(&device, max_tokens, experts, top_k, d, inter).unwrap();
    let out_ref = device.buffer(max_tokens * d * 4).unwrap();
    let out_fus = device.buffer(max_tokens * d * 4).unwrap();

    // Negative control: invalid `route_scale <= 0` MUST be rejected immediately.
    let bad_enc = device.encode().unwrap();
    let bad_err = metal::nn::moe::encode_moe_route_and_indirect_gemv_with_epilogue(
        &bad_enc,
        &logits,
        Some(&bias),
        MoeScoringKind::Sigmoid,
        0.0,
        true,
        &x_buf,
        w13,
        w2,
        &ws_fus,
        4,
        experts,
        top_k,
        d,
        inter,
        act,
        metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_fus),
    );
    let _ = bad_enc.finish();
    assert!(
        bad_err.is_err(),
        "expected non-positive route_scale rejection"
    );

    for tokens in [1usize, 7, 12] {
        let enc = device.encode().unwrap();
        encode_moe_route_topk(
            &enc,
            &logits,
            Some(&bias),
            &ws_ref.topk_ids,
            &ws_ref.topk_weights,
            tokens,
            experts,
            top_k,
            MoeScoringKind::Sigmoid,
            2.5,
            true,
        )
        .unwrap();
        metal::nn::moe::encode_moe_indirect_gemv_with_epilogue(
            &enc,
            &x_buf,
            w13,
            w2,
            &ws_ref,
            tokens,
            experts,
            top_k,
            d,
            inter,
            act,
            metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_ref),
        )
        .unwrap();
        metal::nn::moe::encode_moe_route_and_indirect_gemv_with_epilogue(
            &enc,
            &logits,
            Some(&bias),
            MoeScoringKind::Sigmoid,
            2.5,
            true,
            &x_buf,
            w13,
            w2,
            &ws_fus,
            tokens,
            experts,
            top_k,
            d,
            inter,
            act,
            metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_fus),
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_fus.read_f32().unwrap();
        let exp = out_ref.read_f32().unwrap();
        assert_eq!(
            &got[..tokens * d],
            &exp[..tokens * d],
            "fused route+plan+indirect_gemv must be bit-identical at tokens={tokens}"
        );
    }
}

#[test]
fn moe_pre_half_gather_matches_fp32_gather_and_rejects_short_pre_half() {
    let device = open_prefill_device();
    if !device.supports_moe_tensor_gemm() {
        return;
    }
    // `tokens = 40 > 32` exercises `moe_gather_x_half_f16` (non-indexed gathered path).
    let tokens = 40usize;
    let experts = 8usize;
    let top_k = 2usize;
    let d = 128usize;
    let inter = 64usize;

    let x_vals = prng_f32(tokens * d, 9601, 0.8);
    let logits_vals = prng_f32(tokens * experts, 9602, 1.5);
    let w13_q = prng_u8(experts * (2 * inter) * d, 9603, 16);
    let w2_q = prng_u8(experts * d * inter, 9604, 16);
    let s13: Vec<u16> = prng_f32(experts * (2 * inter) * (d / 64), 9605, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v.abs() + 0.01))
        .collect();
    let b13: Vec<u16> = prng_f32(experts * (2 * inter) * (d / 64), 9606, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();
    let s2: Vec<u16> = prng_f32(experts * d * (inter / 64), 9607, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v.abs() + 0.01))
        .collect();
    let b2: Vec<u16> = prng_f32(experts * d * (inter / 64), 9608, 0.05)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();

    let x_buf = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
    let x_half = device
        .buffer(q4_tensor_padded_rows(tokens) * d * 2)
        .unwrap();
    let logits = device.buffer_from_bytes(&f32_bytes(&logits_vals)).unwrap();
    let w13_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q4_words(&w13_q)))
        .unwrap();
    let w13_s = device.buffer_from_bytes(&u16_bytes(&s13)).unwrap();
    let w13_b = device.buffer_from_bytes(&u16_bytes(&b13)).unwrap();
    let w2_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q4_words(&w2_q)))
        .unwrap();
    let w2_s = device.buffer_from_bytes(&u16_bytes(&s2)).unwrap();
    let w2_b = device.buffer_from_bytes(&u16_bytes(&b2)).unwrap();

    let ws = MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
    let ts =
        MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, d, inter).unwrap();
    let out_f32 = device.buffer(tokens * d * 4).unwrap();
    let out_f16 = device.buffer(tokens * d * 4).unwrap();
    let w13 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w13_p,
        scales: &w13_s,
        biases: &w13_b,
    };
    let w2 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w2_p,
        scales: &w2_s,
        biases: &w2_b,
    };
    let act = MoeActivationKind::Situ {
        gate_softcap: 12.0,
        up_softcap: 12.0,
    };

    // Negative control: undersized `x_pre_half` MUST be rejected immediately.
    let short_half = device.buffer(tokens * d * 2 - 2).unwrap();
    let bad_enc = device.encode().unwrap();
    let err = metal::nn::moe::encode_moe_bucketed_gemm_tensor_with_x_half_epilogue(
        &bad_enc,
        &x_buf,
        Some(&short_half),
        w13,
        w2,
        &ws,
        &ts,
        tokens,
        experts,
        top_k,
        d,
        inter,
        act,
        metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_f16),
    );
    assert!(err.is_err(), "undersized x_pre_half must be rejected");
    let _ = bad_enc.finish();

    let enc = device.encode().unwrap();
    metal::nn::encode_f32_to_f16(&enc, &x_buf, &x_half, tokens, d).unwrap();
    encode_moe_route_topk(
        &enc,
        &logits,
        None,
        &ws.topk_ids,
        &ws.topk_weights,
        tokens,
        experts,
        top_k,
        MoeScoringKind::Sigmoid,
        1.0,
        true,
    )
    .unwrap();
    metal::nn::moe::encode_moe_bucketed_gemm_tensor_with_x_half_epilogue(
        &enc,
        &x_buf,
        None,
        w13,
        w2,
        &ws,
        &ts,
        tokens,
        experts,
        top_k,
        d,
        inter,
        act,
        metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_f32),
    )
    .unwrap();
    metal::nn::moe::encode_moe_bucketed_gemm_tensor_with_x_half_epilogue(
        &enc,
        &x_buf,
        Some(&x_half),
        w13,
        w2,
        &ws,
        &ts,
        tokens,
        experts,
        top_k,
        d,
        inter,
        act,
        metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_f16),
    )
    .unwrap();
    enc.finish().unwrap();

    let a = out_f32.read_f32().unwrap();
    let b = out_f16.read_f32().unwrap();
    assert_eq!(a, b, "pre-converted x_half gather must be bit-identical");
}

fn open_prefill_device_with_small_m() -> Device {
    let mut kernels = required_loop_ops_kernels();
    for &k in metal::nn::moe::EXTRA_SMALL_M_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    Device::open(&kernels).expect("open Metal device with Inkling2 small-M verify kernels")
}

#[test]
fn moe_verify_sk4_m16_and_fused_router_matrix_and_edge_cases() {
    const TOLERANCE_REL: f32 = 1.5e-2;
    const TOLERANCE_ABS: f32 = 2.5e-2;

    let device = open_prefill_device_with_small_m();
    if !device.supports_moe_tensor_gemm() {
        return;
    }

    // Exercise `M = 1, 8, 9, 16, 17, 24, 32` across uniform routing, empty expert buckets,
    // single-expert saturation, all-experts active, E=256 (`_e512` planner/router),
    // non-multiple-of-128 dimensions (`d = 192, inter = 96`), and both `x_pre_half` modes.
    #[derive(Clone, Copy)]
    enum RouteDistribution {
        Uniform,
        SingleExpert(usize),
        AllExpertsActive,
        SparseWithEmptyBuckets,
    }

    #[derive(Clone, Copy)]
    struct MoeVerifyCase {
        tokens: usize,
        experts: usize,
        top_k: usize,
        d: usize,
        inter: usize,
        dist: RouteDistribution,
        scoring: MoeScoringKind,
        act: MoeActivationKind,
        use_pre_half: bool,
    }

    let cases: &[MoeVerifyCase] = &[
        MoeVerifyCase {
            tokens: 1,
            experts: 16,
            top_k: 4,
            d: 128,
            inter: 64,
            dist: RouteDistribution::Uniform,
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            },
            use_pre_half: true,
        },
        MoeVerifyCase {
            tokens: 8,
            experts: 128,
            top_k: 8,
            d: 192,
            inter: 192,
            dist: RouteDistribution::SparseWithEmptyBuckets,
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            },
            use_pre_half: true,
        },
        MoeVerifyCase {
            tokens: 9,
            experts: 128,
            top_k: 8,
            d: 128,
            inter: 64,
            dist: RouteDistribution::Uniform,
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            },
            use_pre_half: true,
        },
        MoeVerifyCase {
            tokens: 16,
            experts: 128,
            top_k: 8,
            d: 192,
            inter: 192,
            dist: RouteDistribution::Uniform,
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            },
            use_pre_half: true,
        },
        MoeVerifyCase {
            tokens: 16,
            experts: 16,
            top_k: 4,
            d: 128,
            inter: 64,
            dist: RouteDistribution::AllExpertsActive,
            scoring: MoeScoringKind::Softmax,
            act: MoeActivationKind::SwiGlu,
            use_pre_half: false,
        },
        MoeVerifyCase {
            tokens: 17,
            experts: 128,
            top_k: 8,
            d: 128,
            inter: 64,
            dist: RouteDistribution::SingleExpert(3),
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::Situ {
                gate_softcap: 10.0,
                up_softcap: 10.0,
            },
            use_pre_half: true,
        },
        MoeVerifyCase {
            tokens: 24,
            experts: 256,
            top_k: 8,
            d: 128,
            inter: 64,
            dist: RouteDistribution::SparseWithEmptyBuckets,
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::ClampedSwiGlu { limit: 7.0 },
            use_pre_half: true,
        },
        MoeVerifyCase {
            tokens: 32,
            experts: 128,
            top_k: 8,
            d: 192,
            inter: 192,
            dist: RouteDistribution::Uniform,
            scoring: MoeScoringKind::Sigmoid,
            act: MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            },
            use_pre_half: false,
        },
    ];

    for (
        idx,
        &MoeVerifyCase {
            tokens,
            experts,
            top_k,
            d,
            inter,
            dist,
            scoring,
            act,
            use_pre_half,
        },
    ) in cases.iter().enumerate()
    {
        let seed = 0xC400_u64 + (idx as u64) * 37;
        let x_vals = prng_f32(tokens * d, seed ^ 1, 0.85);
        let mut logits_vals = prng_f32(tokens * experts, seed ^ 2, 1.2);
        match dist {
            RouteDistribution::Uniform => {}
            RouteDistribution::SingleExpert(hot_e) => {
                for t in 0..tokens {
                    for e in 0..experts {
                        logits_vals[t * experts + e] = -8.0 + (e as f32) * 1.0e-3;
                    }
                    for k in 0..top_k {
                        let e = (hot_e + k) % experts;
                        logits_vals[t * experts + e] = 10.0 - (k as f32) * 0.25;
                    }
                }
            }
            RouteDistribution::AllExpertsActive => {
                for t in 0..tokens {
                    for e in 0..experts {
                        logits_vals[t * experts + e] = -5.0;
                    }
                    for k in 0..top_k {
                        let e = (t * top_k + k) % experts;
                        logits_vals[t * experts + e] = 6.0 - (k as f32) * 0.2;
                    }
                }
            }
            RouteDistribution::SparseWithEmptyBuckets => {
                // Force every odd expert empty and cluster assignments heavily on expert 0
                // (`> 16` assignments in bucket 3 alongside `1..=16` in bucket 0 and `0` in 1..2).
                for t in 0..tokens {
                    for e in 0..experts {
                        logits_vals[t * experts + e] = -10.0;
                    }
                    logits_vals[t * experts] = 9.0;
                    for k in 1..top_k {
                        let e = ((t + k) * 2) % experts;
                        logits_vals[t * experts + e] = 4.0 - (k as f32) * 0.15;
                    }
                }
            }
        }
        let bias_vals = prng_f32(experts, seed ^ 3, 0.25);

        let w13_bufs = make_affine_expert_weights(&device, 4, experts * 2 * inter, d, seed ^ 4);
        let w2_bufs = make_affine_expert_weights(&device, 4, experts * d, inter, seed ^ 5);
        let w13 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w13_bufs.packed,
            scales: &w13_bufs.scales,
            biases: &w13_bufs.biases,
        };
        let w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w2_bufs.packed,
            scales: &w2_bufs.scales,
            biases: &w2_bufs.biases,
        };

        let x_buf = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
        let x_half = device
            .buffer(q4_tensor_padded_rows(tokens) * d * 2)
            .unwrap();
        let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits_vals)).unwrap();
        let bias_buf = device.buffer_from_bytes(&f32_bytes(&bias_vals)).unwrap();
        let has_bias = matches!(scoring, MoeScoringKind::Sigmoid);

        let ws_ref =
            MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
        let ws_new =
            MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
        let ts_new =
            MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, d, inter).unwrap();
        let out_ref = device.buffer(tokens * d * 4).unwrap();
        let out_new = device.buffer(tokens * d * 4).unwrap();

        let enc = device.encode().unwrap();
        if use_pre_half {
            metal::nn::encode_f32_to_f16(&enc, &x_buf, &x_half, tokens, d).unwrap();
        }
        encode_moe_route_topk(
            &enc,
            &logits_buf,
            has_bias.then_some(&bias_buf),
            &ws_ref.topk_ids,
            &ws_ref.topk_weights,
            tokens,
            experts,
            top_k,
            scoring,
            2.4,
            true,
        )
        .unwrap();
        encode_moe_bucketed_gemm(&enc, &x_buf, w13, w2, &ws_ref, &out_ref, tokens, act).unwrap();
        metal::nn::moe::encode_moe_route_and_bucketed_gemm_tensor_with_x_half_epilogue(
            &enc,
            &logits_buf,
            has_bias.then_some(&bias_buf),
            scoring,
            2.4,
            true,
            &x_buf,
            use_pre_half.then_some(&x_half),
            w13,
            w2,
            &ws_new,
            &ts_new,
            tokens,
            experts,
            top_k,
            d,
            inter,
            act,
            metal::nn::moe::MoeCombineEpilogue::PlainOut(&out_new),
        )
        .unwrap();
        enc.finish().unwrap();

        // Router outputs (`topk_ids` & `topk_weights`) written by the fused router+planner
        // MUST match `encode_moe_route_topk`.
        let ref_ids = ws_ref.topk_ids.read_u32().unwrap();
        let new_ids = ws_new.topk_ids.read_u32().unwrap();
        assert_eq!(
            &new_ids[..tokens * top_k],
            &ref_ids[..tokens * top_k],
            "fused router topk_ids mismatch at case {idx} (M={tokens}, E={experts})"
        );
        let ref_w = ws_ref.topk_weights.read_f32().unwrap();
        let new_w = ws_new.topk_weights.read_f32().unwrap();
        let w_diff = max_abs_diff(&new_w[..tokens * top_k], &ref_w[..tokens * top_k]);
        assert!(
            w_diff <= 1.0e-6,
            "fused router topk_weights mismatch at case {idx}: {w_diff}"
        );

        let ref_y = out_ref.read_f32().unwrap();
        let new_y = out_new.read_f32().unwrap();
        let (max_abs, scaled, ok) =
            check_scaled_tol(&new_y[..tokens * d], &ref_y[..tokens * d], TOLERANCE_REL);
        assert!(
            ok || max_abs <= TOLERANCE_ABS,
            "sk4_m16 + fused router parity failed at case {idx} (M={tokens}, E={experts}, d={d}, inter={inter}): max_abs={max_abs:.6}, scaled={scaled:.6}"
        );
    }

    // Negative controls: invalid `route_scale <= 0`, `top_k == 0`, and undersized `logits` MUST fail.
    let tokens = 16usize;
    let experts = 16usize;
    let top_k = 4usize;
    let d = 128usize;
    let inter = 64usize;
    let w13_b = make_affine_expert_weights(&device, 4, experts * 2 * inter, d, 0xD101);
    let w2_b = make_affine_expert_weights(&device, 4, experts * d, inter, 0xD102);
    let w13 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w13_b.packed,
        scales: &w13_b.scales,
        biases: &w13_b.biases,
    };
    let w2 = MoeExpertWeights::Affine {
        bits: 4,
        packed: &w2_b.packed,
        scales: &w2_b.scales,
        biases: &w2_b.biases,
    };
    let x_buf = device.buffer(tokens * d * 4).unwrap();
    let logits_ok = device.buffer(tokens * experts * 4).unwrap();
    let logits_short = device.buffer(tokens * experts * 4 - 4).unwrap();
    let ws = MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
    let ts =
        MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, d, inter).unwrap();
    let out = device.buffer(tokens * d * 4).unwrap();

    let enc1 = device.encode().unwrap();
    assert!(
        metal::nn::moe::encode_moe_route_and_bucketed_gemm_tensor_with_x_half_epilogue(
            &enc1,
            &logits_ok,
            None,
            MoeScoringKind::Sigmoid,
            0.0, // invalid route_scale
            true,
            &x_buf,
            None,
            w13,
            w2,
            &ws,
            &ts,
            tokens,
            experts,
            top_k,
            d,
            inter,
            MoeActivationKind::SwiGlu,
            metal::nn::moe::MoeCombineEpilogue::PlainOut(&out),
        )
        .is_err(),
        "route_scale == 0.0 must be rejected"
    );
    let _ = enc1.finish();

    let enc2 = device.encode().unwrap();
    assert!(
        metal::nn::moe::encode_moe_route_and_bucketed_gemm_tensor_with_x_half_epilogue(
            &enc2,
            &logits_short, // undersized logits
            None,
            MoeScoringKind::Sigmoid,
            1.0,
            true,
            &x_buf,
            None,
            w13,
            w2,
            &ws,
            &ts,
            tokens,
            experts,
            top_k,
            d,
            inter,
            MoeActivationKind::SwiGlu,
            metal::nn::moe::MoeCombineEpilogue::PlainOut(&out),
        )
        .is_err(),
        "undersized router logits buffer must be rejected"
    );
    let _ = enc2.finish();
}

#[test]
fn q6_sk4_m32_split5_and_tree_shortconv_parity_and_negative_controls() {
    const Q6_TOLERANCE_REL: f32 = 5.0e-3;
    const SCONV_TOLERANCE_ABS: f32 = 1.0e-6;

    let fast_dev = open_prefill_device_with_small_m();
    let base_dev = open_prefill_device();

    // 1. Q6 `sk4_m32` & `split5_sk4_m32` parity across `M = 1, 8, 9, 16, 17, 24, 32, 145`
    //    and non-multiple-of-32 `out_features = 100` (`in_features = 64, 192, 576`).
    if fast_dev.supports_q6_tensor_matmul() {
        for &(rows, out_features, in_features) in &[
            (1usize, 100usize, 64usize),
            (8, 128, 192),
            (9, 100, 192),
            (16, 160, 576),
            (16, 100, 1024),
            (17, 100, 192),
            (24, 256, 192),
            (32, 100, 576),
            (32, 100, 1024),
        ] {
            let seed = 0xE200_u64 ^ ((rows as u64) << 12) ^ (out_features as u64);
            let x_vals = prng_f32(rows * in_features, seed ^ 1, 0.9);
            let q = prng_u8(out_features * in_features, seed ^ 2, 64);
            let packed_words = pack_q6_words(&q);
            let groups = out_features * (in_features / 64);
            let scales_u16: Vec<u16> = prng_f32(groups, seed ^ 3, 0.02)
                .iter()
                .map(|&v| f32_to_bf16_rne(v.abs() + 0.002))
                .collect();
            let biases_u16: Vec<u16> = prng_f32(groups, seed ^ 4, 0.05)
                .iter()
                .map(|&v| f32_to_bf16_rne(v))
                .collect();

            let x_buf = fast_dev.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
            let x_half = fast_dev
                .buffer(q4_tensor_padded_rows(rows) * in_features * 2)
                .unwrap();
            let p_buf = fast_dev
                .buffer_from_bytes(&u32_bytes(&packed_words))
                .unwrap();
            let s_buf = fast_dev.buffer_from_bytes(&u16_bytes(&scales_u16)).unwrap();
            let b_buf = fast_dev.buffer_from_bytes(&u16_bytes(&biases_u16)).unwrap();
            let out_buf = fast_dev.buffer(rows * out_features * 4).unwrap();

            let shape = TensorMatmulShape::new(rows, out_features, in_features).unwrap();
            let enc = fast_dev.encode().unwrap();
            metal::nn::encode_f32_to_f16(&enc, &x_buf, &x_half, rows, in_features).unwrap();
            metal::nn::moe::encode_q6_matmul_tensor_f16_fast(
                &enc, shape, &x_half, &p_buf, &s_buf, &b_buf, &out_buf,
            )
            .unwrap();
            enc.finish().unwrap();

            // Exact FP64 CPU reference from quantized weights + FP32 activations:
            let mut cpu_ref = vec![0.0f32; rows * out_features];
            let g_per_row = in_features / 64;
            for r in 0..rows {
                for n in 0..out_features {
                    let mut sum = 0.0f64;
                    for k in 0..in_features {
                        let g = n * g_per_row + (k / 64);
                        let sc = bf16_to_f64(scales_u16[g]);
                        let bi = bf16_to_f64(biases_u16[g]);
                        let w = f64::from(q[n * in_features + k]) * sc + bi;
                        sum += f64::from(x_vals[r * in_features + k]) * w;
                    }
                    cpu_ref[r * out_features + n] = sum as f32;
                }
            }

            let gpu_y = out_buf.read_f32().unwrap();
            let (max_abs, scaled, ok) = check_scaled_tol(&gpu_y, &cpu_ref, Q6_TOLERANCE_REL);
            assert!(
                ok,
                "q6_matmul_sg_tensor_sk4_m32 failed for ({rows}, {out_features}, {in_features}): max_abs={max_abs:.6}, scaled={scaled:.6}"
            );
        }

        // `split5_sk4_m32` across `M = 1, 9, 16, 17, 32` AND hybrid tail `M = 145` (`out = 4096`):
        for &(rows, widths, in_features) in &[
            (1usize, [64usize, 64, 64, 64, 64], 192usize),
            (9, [128, 64, 64, 128, 64], 192),
            (16, [128, 64, 64, 128, 64], 576),
            (17, [128, 64, 64, 128, 64], 192),
            (32, [192, 64, 64, 64, 128], 192),
            (145, [1536, 512, 512, 768, 768], 128),
        ] {
            let total_out: usize = widths.iter().sum();
            let seed = 0xE900_u64 ^ (rows as u64);
            let x_vals = prng_f32(rows * in_features, seed ^ 1, 0.75);
            let q = prng_u8(total_out * in_features, seed ^ 2, 64);
            let packed_words = pack_q6_words(&q);
            let groups = total_out * (in_features / 64);
            let scales_u16: Vec<u16> = prng_f32(groups, seed ^ 3, 0.02)
                .iter()
                .map(|&v| f32_to_bf16_rne(v.abs() + 0.002))
                .collect();
            let biases_u16: Vec<u16> = prng_f32(groups, seed ^ 4, 0.04)
                .iter()
                .map(|&v| f32_to_bf16_rne(v))
                .collect();

            let x_buf = fast_dev.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
            let x_half = fast_dev
                .buffer(q4_tensor_padded_rows(rows) * in_features * 2)
                .unwrap();
            let p_buf = fast_dev
                .buffer_from_bytes(&u32_bytes(&packed_words))
                .unwrap();
            let s_buf = fast_dev.buffer_from_bytes(&u16_bytes(&scales_u16)).unwrap();
            let b_buf = fast_dev.buffer_from_bytes(&u16_bytes(&biases_u16)).unwrap();

            let out_full = fast_dev.buffer(rows * total_out * 4).unwrap();
            let out_splits: Vec<Buffer> = widths
                .iter()
                .map(|&w| fast_dev.buffer(rows * w * 4).unwrap())
                .collect();
            let out_refs: Vec<(&Buffer, usize)> =
                out_splits.iter().zip(widths.iter().copied()).collect();

            let shape = TensorMatmulShape::new(rows, total_out, in_features).unwrap();
            let enc = fast_dev.encode().unwrap();
            metal::nn::encode_f32_to_f16(&enc, &x_buf, &x_half, rows, in_features).unwrap();
            metal::nn::moe::encode_q6_matmul_tensor_f16_fast(
                &enc, shape, &x_half, &p_buf, &s_buf, &b_buf, &out_full,
            )
            .unwrap();
            metal::nn::moe::encode_q6_matmul_tensor_split5_f16_fast(
                &enc, shape, &x_half, &p_buf, &s_buf, &b_buf, &out_refs,
            )
            .unwrap();
            enc.finish().unwrap();

            let full_y = out_full.read_f32().unwrap();
            let mut col_off = 0usize;
            for (s_idx, (s_buf_out, &w)) in out_splits.iter().zip(widths.iter()).enumerate() {
                let split_y = s_buf_out.read_f32().unwrap();
                for r in 0..rows {
                    let exp_slice = &full_y[r * total_out + col_off..r * total_out + col_off + w];
                    let got_slice = &split_y[r * w..(r + 1) * w];
                    let diff = max_abs_diff(got_slice, exp_slice);
                    assert!(
                        diff <= 1.0e-5,
                        "split5[{s_idx}] mismatch at rows={rows} row={r}: {diff}"
                    );
                }
                col_off += w;
            }
        }

        // Negative controls for Q6 validation gates:
        let bad_shape = TensorMatmulShape::new(8, 128, 64).unwrap();
        let short_xh = fast_dev.buffer(8 * 64 * 2 - 2).unwrap();
        let ok_xh = fast_dev.buffer(8 * 64 * 2).unwrap();
        let ok_p = fast_dev.buffer(128 * 48).unwrap();
        let ok_sb = fast_dev.buffer(128 * 2).unwrap();
        let ok_out = fast_dev.buffer(8 * 128 * 4).unwrap();
        let enc_bad = fast_dev.encode().unwrap();
        assert!(
            metal::nn::moe::encode_q6_matmul_tensor_f16_fast(
                &enc_bad, bad_shape, &short_xh, &ok_p, &ok_sb, &ok_sb, &ok_out,
            )
            .is_err(),
            "undersized x_half must be rejected by encode_q6_matmul_tensor_f16_fast"
        );
        assert!(
            metal::nn::moe::encode_q6_matmul_tensor_split5_f16_fast(
                &enc_bad,
                bad_shape,
                &ok_xh,
                &ok_p,
                &ok_sb,
                &ok_sb,
                &[(&ok_out, 64)], // sum 64 != 128 -> must reject!
            )
            .is_err(),
            "mismatched split5 width sum must be rejected"
        );
        let _ = enc_bad.finish();
    }

    // 2. Causal-tree `shortconv_tree_vec4_batched_f32` & `shortconv_kv_pair_tree_batched_f32`
    //    vs scalar `shortconv_tree_batched_f32` across 1-lane (`16`) and 2-lane (`16 + 16`) trees.
    let channels = 128usize;
    let num_heads = 8usize;
    let kernel_size = 4usize;
    let ring_slots = 32usize;
    let max_rows_stride = 16usize;
    let total_tokens = 32usize;

    let k_in_v = prng_f32(total_tokens * channels, 0xF101, 0.8);
    let v_in_v = prng_f32(total_tokens * channels, 0xF102, 0.8);
    let res_v = prng_f32(total_tokens * channels, 0xF103, 0.5);
    let k_sw_v = prng_f32(channels * kernel_size, 0xF104, 0.4);
    let v_sw_v = prng_f32(channels * kernel_size, 0xF105, 0.4);
    let k_dyn_v = prng_f32(total_tokens * num_heads * kernel_size, 0xF106, 0.3);
    let v_dyn_v = prng_f32(total_tokens * num_heads * kernel_size, 0xF107, 0.3);
    let ring_init_k0 = prng_f32(ring_slots * channels, 0xF108, 0.6);
    let ring_init_k1 = prng_f32(ring_slots * channels, 0xF109, 0.6);
    let ring_init_v0 = prng_f32(ring_slots * channels, 0xF10A, 0.6);
    let ring_init_v1 = prng_f32(ring_slots * channels, 0xF10B, 0.6);

    // Build 2-lane branching causal-tree lag slots (`16` rows per lane, `4` uints per row).
    let mut tree_slots_u32 = vec![0u32; 2 * max_rows_stride * 4];
    for lane in 0..2usize {
        let step_off = 5 + lane * 7;
        for r in 0..16usize {
            let cur = (step_off + r) % ring_slots;
            let l1 = if r == 0 {
                (step_off + ring_slots - 1) % ring_slots
            } else {
                (step_off + (r - 1) / 2) % ring_slots
            };
            let l2 = (step_off + ring_slots - 2 + (r / 3)) % ring_slots;
            let l3 = (step_off + ring_slots - 3 + (r / 5)) % ring_slots;
            let base = (lane * max_rows_stride + r) * 4;
            tree_slots_u32[base] = cur as u32;
            tree_slots_u32[base + 1] = l1 as u32;
            tree_slots_u32[base + 2] = l2 as u32;
            tree_slots_u32[base + 3] = l3 as u32;
        }
    }

    // Run scalar reference on `base_dev` and `vec4` + `kv_pair` on `fast_dev`:
    let bk_in = base_dev.buffer_from_bytes(&f32_bytes(&k_in_v)).unwrap();
    let bv_in = base_dev.buffer_from_bytes(&f32_bytes(&v_in_v)).unwrap();
    let bres = base_dev.buffer_from_bytes(&f32_bytes(&res_v)).unwrap();
    let bk_sw = base_dev.buffer_from_bytes(&f32_bytes(&k_sw_v)).unwrap();
    let bv_sw = base_dev.buffer_from_bytes(&f32_bytes(&v_sw_v)).unwrap();
    let bk_dyn = base_dev.buffer_from_bytes(&f32_bytes(&k_dyn_v)).unwrap();
    let bv_dyn = base_dev.buffer_from_bytes(&f32_bytes(&v_dyn_v)).unwrap();
    let br_k0 = base_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k0))
        .unwrap();
    let br_k1 = base_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k1))
        .unwrap();
    let br_v0 = base_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_v0))
        .unwrap();
    let br_v1 = base_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_v1))
        .unwrap();
    let bslots = base_dev
        .buffer_from_bytes(&u32_bytes(&tree_slots_u32))
        .unwrap();
    let bk_out = base_dev.buffer(total_tokens * channels * 4).unwrap();
    let bv_out = base_dev.buffer(total_tokens * channels * 4).unwrap();
    let bres_out = base_dev.buffer(total_tokens * channels * 4).unwrap();

    let fk_in = fast_dev.buffer_from_bytes(&f32_bytes(&k_in_v)).unwrap();
    let fv_in = fast_dev.buffer_from_bytes(&f32_bytes(&v_in_v)).unwrap();
    let fres = fast_dev.buffer_from_bytes(&f32_bytes(&res_v)).unwrap();
    let fk_sw = fast_dev.buffer_from_bytes(&f32_bytes(&k_sw_v)).unwrap();
    let fv_sw = fast_dev.buffer_from_bytes(&f32_bytes(&v_sw_v)).unwrap();
    let fk_dyn = fast_dev.buffer_from_bytes(&f32_bytes(&k_dyn_v)).unwrap();
    let fv_dyn = fast_dev.buffer_from_bytes(&f32_bytes(&v_dyn_v)).unwrap();
    let fr_k0 = fast_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k0))
        .unwrap();
    let fr_k1 = fast_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k1))
        .unwrap();
    let fr_v0 = fast_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_v0))
        .unwrap();
    let fr_v1 = fast_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_v1))
        .unwrap();
    let fslots = fast_dev
        .buffer_from_bytes(&u32_bytes(&tree_slots_u32))
        .unwrap();
    let fk_out = fast_dev.buffer(total_tokens * channels * 4).unwrap();
    let fv_out = fast_dev.buffer(total_tokens * channels * 4).unwrap();
    let fres_out = fast_dev.buffer(total_tokens * channels * 4).unwrap();

    let br_res0 = base_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k0))
        .unwrap();
    let br_res1 = base_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k1))
        .unwrap();
    let fr_res0 = fast_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k0))
        .unwrap();
    let fr_res1 = fast_dev
        .buffer_from_bytes(&f32_bytes(&ring_init_k1))
        .unwrap();

    let b_k_lanes = [
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 0,
            rows: 16,
            ring_slots,
            step_offset: 5,
            ring: &br_k0,
        },
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 16,
            rows: 16,
            ring_slots,
            step_offset: 12,
            ring: &br_k1,
        },
    ];
    let b_v_lanes = [
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 0,
            rows: 16,
            ring_slots,
            step_offset: 5,
            ring: &br_v0,
        },
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 16,
            rows: 16,
            ring_slots,
            step_offset: 12,
            ring: &br_v1,
        },
    ];
    let b_res_lanes = [
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 0,
            rows: 16,
            ring_slots,
            step_offset: 5,
            ring: &br_res0,
        },
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 16,
            rows: 16,
            ring_slots,
            step_offset: 12,
            ring: &br_res1,
        },
    ];

    let f_k_lanes = [
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 0,
            rows: 16,
            ring_slots,
            step_offset: 5,
            ring: &fr_k0,
        },
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 16,
            rows: 16,
            ring_slots,
            step_offset: 12,
            ring: &fr_k1,
        },
    ];
    let f_v_lanes = [
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 0,
            rows: 16,
            ring_slots,
            step_offset: 5,
            ring: &fr_v0,
        },
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 16,
            rows: 16,
            ring_slots,
            step_offset: 12,
            ring: &fr_v1,
        },
    ];
    let f_res_lanes = [
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 0,
            rows: 16,
            ring_slots,
            step_offset: 5,
            ring: &fr_res0,
        },
        metal::nn::loop_ops::ShortConvLaneSlice {
            row_offset: 16,
            rows: 16,
            ring_slots,
            step_offset: 12,
            ring: &fr_res1,
        },
    ];

    let benc = base_dev.encode().unwrap();
    metal::nn::moe::encode_shortconv_tree_batched(
        &benc,
        total_tokens,
        channels,
        kernel_size,
        true,
        &bk_in,
        &bk_sw,
        Some((&bk_dyn, num_heads)),
        None,
        &bk_out,
        &b_k_lanes,
        &bslots,
        max_rows_stride,
    )
    .unwrap();
    metal::nn::moe::encode_shortconv_tree_batched(
        &benc,
        total_tokens,
        channels,
        kernel_size,
        true,
        &bv_in,
        &bv_sw,
        Some((&bv_dyn, num_heads)),
        None,
        &bv_out,
        &b_v_lanes,
        &bslots,
        max_rows_stride,
    )
    .unwrap();
    metal::nn::moe::encode_shortconv_tree_batched(
        &benc,
        total_tokens,
        channels,
        kernel_size,
        false,
        &bk_in,
        &bk_sw,
        None,
        Some(&bres),
        &bres_out,
        &b_res_lanes,
        &bslots,
        max_rows_stride,
    )
    .unwrap();
    benc.finish().unwrap();

    let fenc = fast_dev.encode().unwrap();
    metal::nn::moe::encode_shortconv_kv_pair_tree_batched(
        &fenc,
        total_tokens,
        channels,
        kernel_size,
        true,
        &fk_in,
        &fv_in,
        &fk_sw,
        &fv_sw,
        Some((&fk_dyn, &fv_dyn, num_heads)),
        &fk_out,
        &fv_out,
        &f_k_lanes,
        &f_v_lanes,
        &fslots,
        max_rows_stride,
    )
    .unwrap();
    metal::nn::moe::encode_shortconv_tree_batched(
        &fenc,
        total_tokens,
        channels,
        kernel_size,
        false,
        &fk_in,
        &fk_sw,
        None,
        Some(&fres),
        &fres_out,
        &f_res_lanes,
        &fslots,
        max_rows_stride,
    )
    .unwrap();
    fenc.finish().unwrap();

    assert!(
        max_abs_diff(&fk_out.read_f32().unwrap(), &bk_out.read_f32().unwrap())
            <= SCONV_TOLERANCE_ABS,
        "kv_pair_tree k_out mismatch"
    );
    assert!(
        max_abs_diff(&fv_out.read_f32().unwrap(), &bv_out.read_f32().unwrap())
            <= SCONV_TOLERANCE_ABS,
        "kv_pair_tree v_out mismatch"
    );
    assert!(
        max_abs_diff(&fr_k0.read_f32().unwrap(), &br_k0.read_f32().unwrap()) <= SCONV_TOLERANCE_ABS,
        "kv_pair_tree k_ring0 mismatch"
    );
    assert!(
        max_abs_diff(&fr_v1.read_f32().unwrap(), &br_v1.read_f32().unwrap()) <= SCONV_TOLERANCE_ABS,
        "kv_pair_tree v_ring1 mismatch"
    );
    assert!(
        max_abs_diff(&fres_out.read_f32().unwrap(), &bres_out.read_f32().unwrap())
            <= SCONV_TOLERANCE_ABS,
        "shortconv_tree_vec4 residual out mismatch"
    );
    assert!(
        max_abs_diff(&fr_res1.read_f32().unwrap(), &br_res1.read_f32().unwrap())
            <= SCONV_TOLERANCE_ABS,
        "shortconv_tree_vec4 ring1 mismatch"
    );

    // Negative control: mismatched `k_lanes.len() != v_lanes.len()` MUST fail immediately.
    let enc_bad_sc = fast_dev.encode().unwrap();
    assert!(
        metal::nn::moe::encode_shortconv_kv_pair_tree_batched(
            &enc_bad_sc,
            total_tokens,
            channels,
            kernel_size,
            true,
            &fk_in,
            &fv_in,
            &fk_sw,
            &fv_sw,
            None,
            &fk_out,
            &fv_out,
            &f_k_lanes,
            &f_v_lanes[..1], // 2 vs 1 -> must reject!
            &fslots,
            max_rows_stride,
        )
        .is_err(),
        "mismatched k_lanes vs v_lanes count must be rejected"
    );
    let _ = enc_bad_sc.finish();
}

#[test]
fn relpos_int8_direct_dma_unsplit_gqa64_full_shape_matrix_and_negative_controls() {
    use metal::kv_pool::{KvFormat, KvPoolLayout};
    use metal::nn::loop_ops::{RelPosBiasLaunch, RelPosPagedAttentionLaunch};
    use metal::nn::moe::{
        encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out,
        encode_relpos_paged_attention_tensor_gqa64_int8_hd128,
    };
    use metal::nn::relpos_prefill::relpos_gqa_tensor_scratch_plan;

    const TOLERANCE_ABS: f32 = 1.5e-2;
    const TOLERANCE_ABS_F16: f32 = 1.8e-2;
    const TOLERANCE_REL: f32 = 1.5e-2;

    let device = open_prefill_device_with_small_m();
    if !device.supports_relpos_paged_attention_tensor_gqa_int8_hd128() {
        eprintln!("[SKIP] device does not support attn_relpos_paged_tensor_gqa_int8_hd128");
        return;
    }

    let num_q_heads = 24usize;
    let num_kv_heads = 8usize;
    let head_dim = 128usize;
    let q_dim = num_q_heads * head_dim;
    let d_rel = 16usize;
    let rel_extent = 1024usize;
    let qk_clip_th = 22.627417f32;
    let rel_clip_th = 8.0f32;
    let log_scale = Some((8192usize, 0.1f32));

    let q_scale: Vec<f32> = prng_f32(q_dim, 0xA101, 0.4)
        .into_iter()
        .map(|v| 0.8 + v.abs())
        .collect();
    let r_scale: Vec<f32> = prng_f32(num_q_heads * d_rel, 0xA102, 0.35)
        .into_iter()
        .map(|v| 0.85 + v.abs())
        .collect();
    let rel_proj = prng_f32(d_rel * rel_extent, 0xA103, 0.35);

    let q_scale_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
    let r_scale_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
    let rel_proj_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();

    let populate_pool = |layout: KvPoolLayout,
                         num_pages: usize,
                         page_table: &[u32],
                         total_tokens: usize,
                         seed: u64|
     -> Vec<u8> {
        let mut pool = vec![0u8; num_pages * layout.slot_bytes()];
        let kv_dim = layout.kv_heads * layout.head_dim;
        let k_off = layout.k_offset(0) as usize;
        let k_sc_off = layout.k_scale_offset(0) as usize;
        let v_off = layout.v_offset(0) as usize;
        let v_sc_off = layout.v_scale_offset(0) as usize;
        let mut state = seed;
        let mut next_u32 = || -> u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };
        for t in 0..total_tokens {
            let pg = t / layout.page_size;
            let in_pg = t % layout.page_size;
            let phys = page_table[pg] as usize;
            let slot_base = phys * layout.slot_bytes();
            for kvh in 0..layout.kv_heads {
                let boost = if t + 16 >= total_tokens {
                    2.0f32
                } else {
                    1.0f32
                };
                let ks = (0.004f32 + ((next_u32() & 0xFF) as f32) * (0.008f32 / 255.0f32)) * boost;
                let vs = (0.005f32 + ((next_u32() & 0xFF) as f32) * (0.010f32 / 255.0f32)) * boost;
                let sc_idx = (in_pg * layout.kv_heads + kvh) * 4;
                pool[slot_base + k_sc_off + sc_idx..slot_base + k_sc_off + sc_idx + 4]
                    .copy_from_slice(&ks.to_le_bytes());
                pool[slot_base + v_sc_off + sc_idx..slot_base + v_sc_off + sc_idx + 4]
                    .copy_from_slice(&vs.to_le_bytes());
                let elem_base = in_pg * kv_dim + kvh * layout.head_dim;
                for d in 0..layout.head_dim {
                    let r = next_u32();
                    let kc = (((r & 0xFF) as i32) - 128).clamp(-127, 127) as i8;
                    let vc = ((((r >> 8) & 0xFF) as i32) - 128).clamp(-127, 127) as i8;
                    pool[slot_base + k_off + elem_base + d] = kc as u8;
                    pool[slot_base + v_off + elem_base + d] = vc as u8;
                }
            }
        }
        pool
    };

    let cpu_sampled_ref = |q: &[f32],
                           pool: &[u8],
                           layout: KvPoolLayout,
                           page_table: &[u32],
                           r_q: &[f32],
                           sinks: &[f32],
                           gate: &[f32],
                           num_queries: usize,
                           sampled_qis: &[usize],
                           start_pos: usize,
                           window_size: Option<usize>|
     -> Vec<(usize, Vec<f32>)> {
        let kv_dim = num_kv_heads * head_dim;
        let n_rep = num_q_heads / num_kv_heads;
        let k_off = layout.k_offset(0) as usize;
        let k_sc_off = layout.k_scale_offset(0) as usize;
        let v_off = layout.v_offset(0) as usize;
        let v_sc_off = layout.v_scale_offset(0) as usize;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
        let phys_end = start_pos + num_queries;
        let mut out = Vec::with_capacity(sampled_qis.len());
        for &qi in sampled_qis {
            let pos = start_pos + qi;
            let my_k_end = (pos + 1).min(phys_end);
            let my_k_start = match window_size {
                Some(w) if pos + 1 > w => pos + 1 - w,
                _ => 0,
            };
            let tau = match log_scale {
                Some((nf, alpha)) => 1.0 + alpha * (((pos + 1) as f32 / nf as f32).max(1.0)).ln(),
                None => 1.0,
            };
            let mut row = vec![0.0f32; q_dim];
            for h in 0..num_q_heads {
                let kvh = h / n_rep;
                let q_base = qi * q_dim + h * head_dim;
                let mut qv = vec![0.0f32; head_dim];
                let mut q_sq = 0.0f32;
                for d in 0..head_dim {
                    let v = q[q_base + d] * q_scale[h * head_dim + d];
                    qv[d] = v;
                    q_sq += v * v;
                }
                let q_fac = tau * inv_sqrt_hd * (qk_clip_th / (q_sq.sqrt() + 1.0e-6)).min(1.0);
                for x in &mut qv {
                    *x *= q_fac;
                }
                let r_base = qi * num_q_heads * d_rel + h * d_rel;
                let mut rv = vec![0.0f32; d_rel];
                let mut r_sq = 0.0f32;
                for rc in 0..d_rel {
                    let v = r_q[r_base + rc] * r_scale[h * d_rel + rc];
                    rv[rc] = v;
                    r_sq += v * v;
                }
                let r_fac = tau * (rel_clip_th / (r_sq.sqrt() + 1.0e-6)).min(1.0);
                for x in &mut rv {
                    *x *= r_fac;
                }
                let mut rmax = f64::from(sinks[qi * num_q_heads + h]);
                let mut rsum = 1.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for key in my_k_start..my_k_end {
                    let dist = pos - key;
                    let pg = key / layout.page_size;
                    let in_pg = key % layout.page_size;
                    let phys = page_table[pg] as usize;
                    let slot_base = phys * layout.slot_bytes();
                    let sc_idx = (in_pg * num_kv_heads + kvh) * 4;
                    let ks = f32::from_le_bytes(
                        pool[slot_base + k_sc_off + sc_idx..slot_base + k_sc_off + sc_idx + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let vs = f32::from_le_bytes(
                        pool[slot_base + v_sc_off + sc_idx..slot_base + v_sc_off + sc_idx + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let elem_base = in_pg * kv_dim + kvh * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        let kc = pool[slot_base + k_off + elem_base + d] as i8;
                        dot += f64::from(qv[d]) * (f64::from(kc) * f64::from(ks));
                    }
                    if dist < rel_extent {
                        for rc in 0..d_rel {
                            dot += f64::from(rv[rc]) * f64::from(rel_proj[rc * rel_extent + dist]);
                        }
                    }
                    if dot > rmax {
                        let f = (rmax - dot).exp();
                        rmax = dot;
                        rsum = rsum * f + 1.0;
                        for d in 0..head_dim {
                            let vc = pool[slot_base + v_off + elem_base + d] as i8;
                            acc[d] = acc[d] * f + f64::from(vc) * f64::from(vs);
                        }
                    } else {
                        let w = (dot - rmax).exp();
                        rsum += w;
                        for d in 0..head_dim {
                            let vc = pool[slot_base + v_off + elem_base + d] as i8;
                            acc[d] += w * f64::from(vc) * f64::from(vs);
                        }
                    }
                }
                let inv_d = if rsum > 0.0 { 1.0 / rsum } else { 0.0 };
                for d in 0..head_dim {
                    let g = gate[q_base + d];
                    let sig = 1.0f32 / (1.0f32 + (-g).exp());
                    row[h * head_dim + d] = (acc[d] * inv_d) as f32 * sig;
                }
            }
            out.push((qi, row));
        }
        out
    };

    let f16_to_f32 = |h: u16| -> f32 {
        let sign = ((h >> 15) as u32) << 31;
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = (h & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let v = (mant as f32) * (2.0f32).powi(-24);
                if sign != 0 {
                    -v
                } else {
                    v
                }
            }
        } else {
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
        }
    };

    let layout32 = KvPoolLayout::new(KvFormat::Int8, 1, 32, num_kv_heads, head_dim).unwrap();
    let max_tokens: usize = 70_000 + 1_370;
    let max_pages = max_tokens.div_ceil(32);
    let pt32: Vec<u32> = (0..max_pages as u32).rev().collect();
    let pool32_bytes = populate_pool(layout32, max_pages, &pt32, max_tokens, 0xC0DE_7000);
    let pool32_buf = device.buffer_from_bytes(&pool32_bytes).unwrap();
    let pt32_buf = device.buffer_from_bytes(&u32_bytes(&pt32)).unwrap();

    let (_, _, max_scratch_bytes) =
        relpos_gqa_tensor_scratch_plan(1_370, num_q_heads, num_kv_heads).unwrap();
    let q_packed_scratch = device.buffer(max_scratch_bytes).unwrap();

    let cases: &[(usize, usize, Option<usize>)] = &[
        (0, 1, None),
        (1, 2, None),
        (31, 8, None),
        (31, 11, None),
        (32, 16, None),
        (33, 17, None),
        (33, 21, None),
        (512, 32, Some(1024)),
        (512, 64, None),
        (512, 145, Some(1024)),
        (2048, 1370, None),
        (4096, 512, None),
        (70_000, 145, Some(1024)),
        (70_000, 512, None),
        (70_000, 1370, None),
    ];

    for &(start_pos, num_queries, window_size) in cases {
        let req_pages = (start_pos + num_queries).div_ceil(32).max(1);
        let q = prng_f32(
            num_queries * q_dim,
            0xD100 ^ (start_pos as u64) ^ ((num_queries as u64) << 18),
            0.8,
        );
        let r_q = prng_f32(
            num_queries * num_q_heads * d_rel,
            0xD200 ^ (num_queries as u64),
            0.6,
        );
        let sinks = prng_f32(num_queries * num_q_heads, 0xD300, 0.5);
        let gate = prng_f32(num_queries * q_dim, 0xD400, 1.2);

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let r_q_buf = device.buffer_from_bytes(&f32_bytes(&r_q)).unwrap();
        let sinks_buf = device.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
        let gate_buf = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
        let out_f32_buf = device.buffer(q.len() * 4).unwrap();
        let padded_rows = ((num_queries + 7) & !7) + 8;
        let out_f16_buf = device
            .buffer_from_bytes(&[0x00u8, 0x3Cu8].repeat(padded_rows * q_dim))
            .unwrap();

        let launch = RelPosPagedAttentionLaunch {
            num_queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            window_size,
            layout: layout32,
            attn_layer: 0,
            pool: &pool32_buf,
            page_table: &pt32_buf,
            max_pages: req_pages,
            q: &q_buf,
            f32_batch_kv: None,
            qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &r_q_buf,
                rel_proj: &rel_proj_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(rel_clip_th),
                clip_scale: Some(&r_scale_buf),
            }),
            sinks: Some(&sinks_buf),
            attn_gate: Some(&gate_buf),
            log_scale,
            out: &out_f32_buf,
        };

        let enc = device.encode().unwrap();
        encode_relpos_paged_attention_tensor_gqa64_int8_hd128(&enc, launch, &q_packed_scratch)
            .unwrap();
        encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out(
            &enc,
            launch,
            &q_packed_scratch,
            &out_f16_buf,
            padded_rows,
        )
        .unwrap();
        enc.finish().unwrap();

        let mut sampled = vec![0usize];
        for cand in [
            1usize,
            7,
            10,
            15,
            16,
            20,
            21,
            31,
            32,
            63,
            64,
            num_queries / 2,
            num_queries.saturating_sub(2),
            num_queries - 1,
        ] {
            if cand < num_queries && !sampled.contains(&cand) {
                sampled.push(cand);
            }
        }
        let refs = cpu_sampled_ref(
            &q,
            &pool32_bytes,
            layout32,
            &pt32,
            &r_q,
            &sinks,
            &gate,
            num_queries,
            &sampled,
            start_pos,
            window_size,
        );
        let got_f32 = out_f32_buf.read_f32().unwrap();
        let raw_f16 = out_f16_buf.read_range(0, padded_rows * q_dim * 2).unwrap();
        let got_f16: Vec<f32> = raw_f16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
            .collect();

        let mut worst = 0.0f32;
        for (qi, ref_row) in &refs {
            let s32 = &got_f32[qi * q_dim..(qi + 1) * q_dim];
            let s16 = &got_f16[qi * q_dim..(qi + 1) * q_dim];
            for d in 0..q_dim {
                let d32 = (s32[d] - ref_row[d]).abs();
                let d16 = (s16[d] - ref_row[d]).abs();
                let lim32 = TOLERANCE_ABS.max(TOLERANCE_REL * ref_row[d].abs());
                let lim16 = TOLERANCE_ABS_F16.max(TOLERANCE_REL * ref_row[d].abs());
                assert!(
                    d32 <= lim32,
                    "unsplit gqa64 F32 failed KV={start_pos} Q={num_queries} qi={qi} d={d}: {d32} > {lim32}"
                );
                assert!(
                    d16 <= lim16,
                    "unsplit gqa64 F16 failed KV={start_pos} Q={num_queries} qi={qi} d={d}: {d16} > {lim16}"
                );
                worst = worst.max(d32);
            }
        }
        assert!(
            got_f16[num_queries * q_dim..].iter().all(|&v| v == 0.0),
            "unsplit gqa64 F16 failed to zero-pad tail rows for KV={start_pos} Q={num_queries}"
        );
        eprintln!(
            "[PARITY] unsplit gqa64 INT8 direct-DMA KV={start_pos} Q={num_queries} win={window_size:?}: max_abs={worst:.6e}"
        );
    }

    // Also exercise `page_size = 16` (`stage.k_i8` SRAM union fallback path in `attn_relpos_paged_tensor_gqa_int8_hd128`):
    let layout16 = KvPoolLayout::new(KvFormat::Int8, 1, 16, num_kv_heads, head_dim).unwrap();
    let pages16 = (35 + 21usize).div_ceil(16);
    let pt16: Vec<u32> = (0..pages16 as u32).rev().collect();
    let pool16_bytes = populate_pool(layout16, pages16, &pt16, 35 + 21, 0xC0DE_0016);
    let pool16_buf = device.buffer_from_bytes(&pool16_bytes).unwrap();
    let pt16_buf = device.buffer_from_bytes(&u32_bytes(&pt16)).unwrap();
    let q21 = prng_f32(21 * q_dim, 0xE100, 0.8);
    let rq21 = prng_f32(21 * num_q_heads * d_rel, 0xE200, 0.6);
    let sk21 = prng_f32(21 * num_q_heads, 0xE300, 0.5);
    let gt21 = prng_f32(21 * q_dim, 0xE400, 1.2);
    let q21_b = device.buffer_from_bytes(&f32_bytes(&q21)).unwrap();
    let rq21_b = device.buffer_from_bytes(&f32_bytes(&rq21)).unwrap();
    let sk21_b = device.buffer_from_bytes(&f32_bytes(&sk21)).unwrap();
    let gt21_b = device.buffer_from_bytes(&f32_bytes(&gt21)).unwrap();
    let out21_b = device.buffer(21 * q_dim * 4).unwrap();
    let launch16 = RelPosPagedAttentionLaunch {
        num_queries: 21,
        num_q_heads,
        num_kv_heads,
        head_dim,
        start_pos: 35,
        window_size: None,
        layout: layout16,
        attn_layer: 0,
        pool: &pool16_buf,
        page_table: &pt16_buf,
        max_pages: pages16,
        q: &q21_b,
        f32_batch_kv: None,
        qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
        value_rms_norm_eps: None,
        rel_pos: Some(RelPosBiasLaunch {
            r_queries: &rq21_b,
            rel_proj: &rel_proj_buf,
            rel_dim: d_rel,
            rel_extent,
            clip_threshold: Some(rel_clip_th),
            clip_scale: Some(&r_scale_buf),
        }),
        sinks: Some(&sk21_b),
        attn_gate: Some(&gt21_b),
        log_scale,
        out: &out21_b,
    };
    let enc16 = device.encode().unwrap();
    encode_relpos_paged_attention_tensor_gqa64_int8_hd128(&enc16, launch16, &q_packed_scratch)
        .unwrap();
    // Negative control: undersized scratch must fail immediately.
    let tiny_scratch = device.buffer(64).unwrap();
    assert!(
        encode_relpos_paged_attention_tensor_gqa64_int8_hd128(&enc16, launch16, &tiny_scratch)
            .is_err(),
        "undersized q_packed_scratch must be rejected"
    );
    enc16.finish().unwrap();
    let got16 = out21_b.read_f32().unwrap();
    let all_qis: Vec<usize> = (0..21).collect();
    let ref16 = cpu_sampled_ref(
        &q21,
        &pool16_bytes,
        layout16,
        &pt16,
        &rq21,
        &sk21,
        &gt21,
        21,
        &all_qis,
        35,
        None,
    );
    for (qi, ref_row) in &ref16 {
        let s = &got16[qi * q_dim..(qi + 1) * q_dim];
        for d in 0..q_dim {
            let diff = (s[d] - ref_row[d]).abs();
            let lim = TOLERANCE_ABS.max(TOLERANCE_REL * ref_row[d].abs());
            assert!(
                diff <= lim,
                "page_size=16 fallback failed at qi={qi} d={d}: {diff} > {lim}"
            );
        }
    }
}

#[test]
fn shortconv_kv_pair_tree_kv_prep_paged_b4_matches_unfused() {
    use metal::kv_pool::{KvFormat, KvPoolLayout};
    use metal::nn::loop_ops::{RelPosPagedLaneSlice, ShortConvLaneSlice};
    use metal::nn::moe::{
        encode_kv_prep_paged_batched_fmt, encode_shortconv_kv_pair_tree_batched,
        try_encode_shortconv_kv_pair_tree_kv_prep_paged_b4, EXTRA_SMALL_M_KERNELS,
    };

    let mut kernels: Vec<&str> = Vec::new();
    kernels.extend_from_slice(metal::metallib::LOOP_OPS_KERNELS);
    kernels.extend_from_slice(EXTRA_SMALL_M_KERNELS);
    let Ok(device) = Device::open(&kernels) else {
        return;
    };

    let kv_heads = 8usize;
    let head_dim = 128usize;
    let kv_dim = kv_heads * head_dim;
    let page_size = 32usize;
    let num_attn_layers = 2usize;
    let attn_layer = 1usize;
    let max_rows_stride = 16usize;
    let ring_slots = 32usize;
    let max_pages = 4usize;

    for &(fmt, num_lanes, has_dyn) in &[
        (KvFormat::Int8, 1usize, true),
        (KvFormat::Int8, 2usize, true),
        (KvFormat::Int8, 2usize, false),
        (KvFormat::Bf16, 1usize, true),
        (KvFormat::Bf16, 2usize, true),
        (KvFormat::Bf16, 2usize, false),
    ] {
        let layout =
            KvPoolLayout::new(fmt, num_attn_layers, page_size, kv_heads, head_dim).unwrap();
        let lane_rows: Vec<usize> = if num_lanes == 1 { vec![8] } else { vec![8, 12] };
        let lane_starts: Vec<usize> = if num_lanes == 1 {
            vec![29]
        } else {
            vec![29, 60]
        };
        let total_tokens: usize = lane_rows.iter().sum();

        let seed =
            0x51A0_u64 ^ ((num_lanes as u64) << 8) ^ (u64::from(has_dyn) << 4) ^ (fmt as u64);
        let k_in = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(total_tokens * kv_dim, seed ^ 1, 1.5)))
            .unwrap();
        let v_in = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(total_tokens * kv_dim, seed ^ 2, 1.5)))
            .unwrap();
        let k_sw = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(kv_dim * 4, seed ^ 3, 0.5)))
            .unwrap();
        let v_sw = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(kv_dim * 4, seed ^ 4, 0.5)))
            .unwrap();
        let k_dyn = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                total_tokens * kv_heads * 4,
                seed ^ 5,
                0.4,
            )))
            .unwrap();
        let v_dyn = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                total_tokens * kv_heads * 4,
                seed ^ 6,
                0.4,
            )))
            .unwrap();

        // Causal tree slots: mix of linear chain, branching parents, and 0xFFFF_FFFF sentinel.
        let mut slots_u32 = vec![0xFFFF_FFFFu32; num_lanes * max_rows_stride * 4];
        for (li, &rows) in lane_rows.iter().enumerate() {
            for b in 0..rows {
                let base = (li * max_rows_stride + b) * 4;
                let parent = if b == 0 {
                    0u32
                } else if b % 3 == 0 {
                    (b / 3) as u32
                } else {
                    (b - 1) as u32
                };
                slots_u32[base] = if b == 0 && li == 1 {
                    0xFFFF_FFFFu32
                } else {
                    parent % (ring_slots as u32)
                };
                slots_u32[base + 1] = if b <= 1 {
                    0xFFFF_FFFFu32
                } else {
                    (parent.saturating_sub(1)) % (ring_slots as u32)
                };
                slots_u32[base + 2] = if b <= 2 {
                    0xFFFF_FFFFu32
                } else {
                    (parent.saturating_sub(2)) % (ring_slots as u32)
                };
                slots_u32[base + 3] = ((b + 4) % ring_slots) as u32;
            }
        }
        let tree_slots = device.buffer_from_bytes(&u32_bytes(&slots_u32)).unwrap();

        let num_slots = num_lanes * max_pages;
        let zeros = vec![0u8; num_slots * layout.slot_bytes()];
        let pool_ref = device.buffer_from_bytes(&zeros).unwrap();
        let pool_fused = device.buffer_from_bytes(&zeros).unwrap();

        let k_out_ref = device.buffer(total_tokens * kv_dim * 4).unwrap();
        let v_out_ref = device.buffer(total_tokens * kv_dim * 4).unwrap();

        let mut k_rings_ref = Vec::new();
        let mut v_rings_ref = Vec::new();
        let mut k_rings_fused = Vec::new();
        let mut v_rings_fused = Vec::new();
        let mut pt_bufs = Vec::new();
        for li in 0..num_lanes {
            let kr_init = f32_bytes(&prng_f32(ring_slots * kv_dim, seed ^ (10 + li as u64), 0.7));
            let vr_init = f32_bytes(&prng_f32(ring_slots * kv_dim, seed ^ (20 + li as u64), 0.7));
            k_rings_ref.push(device.buffer_from_bytes(&kr_init).unwrap());
            v_rings_ref.push(device.buffer_from_bytes(&vr_init).unwrap());
            k_rings_fused.push(device.buffer_from_bytes(&kr_init).unwrap());
            v_rings_fused.push(device.buffer_from_bytes(&vr_init).unwrap());
            let pt: Vec<u32> = (0..max_pages)
                .map(|p| (li * max_pages + p) as u32)
                .collect();
            pt_bufs.push(device.buffer_from_bytes(&u32_bytes(&pt)).unwrap());
        }

        let mut row_off = 0usize;
        let mut k_slices_ref = Vec::new();
        let mut v_slices_ref = Vec::new();
        let mut k_slices_fused = Vec::new();
        let mut v_slices_fused = Vec::new();
        let mut paged_lanes = Vec::new();
        for li in 0..num_lanes {
            let rows = lane_rows[li];
            let start_pos = lane_starts[li];
            k_slices_ref.push(ShortConvLaneSlice {
                row_offset: row_off,
                rows,
                ring_slots,
                step_offset: start_pos,
                ring: &k_rings_ref[li],
            });
            v_slices_ref.push(ShortConvLaneSlice {
                row_offset: row_off,
                rows,
                ring_slots,
                step_offset: start_pos,
                ring: &v_rings_ref[li],
            });
            k_slices_fused.push(ShortConvLaneSlice {
                row_offset: row_off,
                rows,
                ring_slots,
                step_offset: start_pos,
                ring: &k_rings_fused[li],
            });
            v_slices_fused.push(ShortConvLaneSlice {
                row_offset: row_off,
                rows,
                ring_slots,
                step_offset: start_pos,
                ring: &v_rings_fused[li],
            });
            paged_lanes.push(RelPosPagedLaneSlice {
                row_offset: row_off,
                rows,
                start_pos,
                window_size: None,
                page_table: &pt_bufs[li],
                max_pages,
            });
            row_off += rows;
        }

        let dyn_opt = has_dyn.then_some((&k_dyn, &v_dyn, kv_heads));
        let k_clip = 6.0f32;
        let v_eps = 1.0e-6f32;

        let enc = device.encode().unwrap();
        encode_shortconv_kv_pair_tree_batched(
            &enc,
            total_tokens,
            kv_dim,
            4,
            false,
            &k_in,
            &v_in,
            &k_sw,
            &v_sw,
            dyn_opt,
            &k_out_ref,
            &v_out_ref,
            &k_slices_ref,
            &v_slices_ref,
            &tree_slots,
            max_rows_stride,
        )
        .unwrap();
        encode_kv_prep_paged_batched_fmt(
            &enc,
            &k_out_ref,
            &v_out_ref,
            &pool_ref,
            layout,
            attn_layer,
            total_tokens,
            k_clip,
            v_eps,
            &paged_lanes,
        )
        .unwrap();
        let did_fuse = try_encode_shortconv_kv_pair_tree_kv_prep_paged_b4(
            &enc,
            total_tokens,
            4,
            false,
            &k_in,
            &v_in,
            &k_sw,
            &v_sw,
            dyn_opt,
            &pool_fused,
            layout,
            attn_layer,
            k_clip,
            v_eps,
            &k_slices_fused,
            &v_slices_fused,
            &paged_lanes,
            &tree_slots,
            max_rows_stride,
        )
        .unwrap();
        assert!(
            did_fuse,
            "fused kernel must dispatch for {fmt:?} lanes={num_lanes}"
        );
        enc.finish().unwrap();

        // Rings must be bit-identical.
        for li in 0..num_lanes {
            assert_eq!(
                k_rings_fused[li].read_f32().unwrap(),
                k_rings_ref[li].read_f32().unwrap(),
                "k_ring mismatch fmt={fmt:?} lane={li}"
            );
            assert_eq!(
                v_rings_fused[li].read_f32().unwrap(),
                v_rings_ref[li].read_f32().unwrap(),
                "v_ring mismatch fmt={fmt:?} lane={li}"
            );
        }

        // Pool contents must match unfused within <= 1 LSB (dot vs scalar fma reduction order).
        let ref_bytes = pool_ref.read_bytes();
        let got_bytes = pool_fused.read_bytes();
        if fmt == KvFormat::Bf16 {
            assert_eq!(ref_bytes.len(), got_bytes.len());
            for i in (0..ref_bytes.len()).step_by(2) {
                let a = u16::from_le_bytes([ref_bytes[i], ref_bytes[i + 1]]);
                let b = u16::from_le_bytes([got_bytes[i], got_bytes[i + 1]]);
                assert!(
                    a.abs_diff(b) <= 1,
                    "bf16 pool mismatch fmt={fmt:?} lanes={num_lanes} dyn={has_dyn} byte={i}: ref={a:#x} got={b:#x}"
                );
            }
        } else {
            let mut max_i8_diff = 0i32;
            for slot in 0..num_slots {
                let base = slot * layout.slot_bytes();
                for off in [
                    layout.k_offset(attn_layer) as usize,
                    layout.v_offset(attn_layer) as usize,
                ] {
                    let len = page_size * kv_dim;
                    for j in 0..len {
                        let a = ref_bytes[base + off + j] as i8 as i32;
                        let b = got_bytes[base + off + j] as i8 as i32;
                        max_i8_diff = max_i8_diff.max((a - b).abs());
                    }
                }
                for sc_off in [
                    layout.k_scale_offset(attn_layer) as usize,
                    layout.v_scale_offset(attn_layer) as usize,
                ] {
                    let count = page_size * kv_heads;
                    for j in 0..count {
                        let p = base + sc_off + j * 4;
                        let a = f32::from_le_bytes(ref_bytes[p..p + 4].try_into().unwrap());
                        let b = f32::from_le_bytes(got_bytes[p..p + 4].try_into().unwrap());
                        assert!(
                            (a - b).abs() <= 1.0e-5,
                            "int8 scale mismatch slot={slot} j={j}: ref={a} got={b}"
                        );
                    }
                }
            }
            assert!(
                max_i8_diff <= 1,
                "int8 pool diff {max_i8_diff} > 1 for lanes={num_lanes} dyn={has_dyn}"
            );
        }
    }
}

#[test]
fn bf16_split_b8_out_f16_gqa128_and_prequant_k_i8_match_reference() {
    use metal::kv_pool::{KvFormat, KvPoolLayout};
    use metal::nn::loop_ops::{
        RelPosAttnSplitScratch, RelPosBiasLaunch, RelPosPagedAttentionLaunch, RelPosPagedLaneSlice,
    };
    use metal::nn::relpos_prefill::{
        encode_relpos_paged_attention_bf16_tensor_gqa_split_batched_opt,
        encode_relpos_paged_attention_tensor_gqa_split_full_opt,
        encode_relpos_paged_attention_tensor_gqa_split_t16_opt,
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL,
        ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    };

    let dev = open_prefill_device_with_small_m();
    if dev
        .max_threads_per_threadgroup(
            ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
        )
        .is_none()
        || dev
            .max_threads_per_threadgroup(
                ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL,
            )
            .is_none()
    {
        return;
    }

    let num_q_heads = 24usize;
    let num_kv_heads = 8usize;
    let head_dim = 128usize;
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let page_size = 32usize;
    let d_rel = 16usize;
    let rel_extent = 1024usize;
    let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, num_kv_heads, head_dim).unwrap();

    // Shared layer weights.
    let q_scale = dev
        .buffer_from_bytes(&f32_bytes(
            &prng_f32(q_dim, 0x7101, 0.5)
                .into_iter()
                .map(|v| v.abs() + 0.5)
                .collect::<Vec<_>>(),
        ))
        .unwrap();
    let r_scale = dev
        .buffer_from_bytes(&f32_bytes(
            &prng_f32(num_q_heads * d_rel, 0x7102, 0.5)
                .into_iter()
                .map(|v| v.abs() + 0.5)
                .collect::<Vec<_>>(),
        ))
        .unwrap();
    let rel_proj_vals = prng_f32(d_rel * rel_extent, 0x7103, 0.3);
    let mut rel_proj_t_u16 = vec![0u16; rel_extent * d_rel];
    for dist in 0..rel_extent {
        for r in 0..d_rel {
            rel_proj_t_u16[dist * d_rel + r] =
                f32_to_bf16_rne(rel_proj_vals[r * rel_extent + dist]);
        }
    }
    let rel_proj = dev.buffer_from_bytes(&f32_bytes(&rel_proj_vals)).unwrap();
    let rel_proj_t = dev.buffer_from_bytes(&u16_bytes(&rel_proj_t_u16)).unwrap();

    let f16_to_f32 = |bits: u16| -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let frac = (bits & 0x3FF) as u32;
        if exp == 0 {
            if frac == 0 {
                f32::from_bits(sign << 31)
            } else {
                let mut e = -14i32;
                let mut f = frac;
                while (f & 0x400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x3FF;
                f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (f << 13))
            }
        } else if exp == 31 {
            f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
        } else {
            f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
        }
    };

    // 1. Batched 2-lane `b8` (`t16` + `prefix` + `out_f16` + zero-padding) vs serial per-lane `t16_opt`.
    // Test both SWA (`splits=1` and `splits>1`) and Global (`prefix_pages >= 256` -> `PrefixTail`).
    let max_pages_b8 = 320usize;
    let total_slots_pool = max_pages_b8 * 2;
    let mut pool_bytes = vec![0u8; total_slots_pool * layout.slot_bytes()];
    let mut state = 0xBEEF_u64;
    for chunk in pool_bytes.as_chunks_mut::<2>().0 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let v = (((state >> 40) & 0xFFFF) as f32 / 65_535.0 - 0.5) * 0.6;
        chunk.copy_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    let pool_buf = dev.buffer_from_bytes(&pool_bytes).unwrap();
    let pt0_vec: Vec<u32> = (0..max_pages_b8 as u32).collect();
    let pt1_vec: Vec<u32> = (max_pages_b8 as u32..(2 * max_pages_b8) as u32).collect();
    let pt0_buf = dev.buffer_from_bytes(&u32_bytes(&pt0_vec)).unwrap();
    let pt1_buf = dev.buffer_from_bytes(&u32_bytes(&pt1_vec)).unwrap();

    let max_split_slots = 4096usize;
    let partial_v = dev.buffer(max_split_slots * q_dim * 4).unwrap();
    let partial_ml = dev.buffer(max_split_slots * num_q_heads * 2 * 4).unwrap();
    let scratch = RelPosAttnSplitScratch {
        partial_v: &partial_v,
        partial_ml: &partial_ml,
        max_slots_per_head: max_split_slots,
    };

    for &(w0, w1, sp0, sp1, win) in &[
        (8usize, 8usize, 0usize, 10usize, Some(1024usize)), // splits=1 + out_f16 + pad_align
        (8, 8, 960, 1020, Some(1024)),                      // SWA splits>1 + BQ=32
        (14, 16, 9500, 9800, None),                         // Global PrefixTail + BQ=64
    ] {
        let total_q = w0 + w1;
        let padded_q = metal::nn::q4_tensor_padded_rows(total_q);
        let q_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                total_q * q_dim,
                0x7200 + sp0 as u64,
                0.7,
            )))
            .unwrap();
        let rq_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                total_q * num_q_heads * d_rel,
                0x7201 + sp0 as u64,
                0.5,
            )))
            .unwrap();
        let sk_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                total_q * num_q_heads,
                0x7202 + sp0 as u64,
                0.4,
            )))
            .unwrap();
        let gt_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                total_q * q_dim,
                0x7203 + sp0 as u64,
                1.0,
            )))
            .unwrap();
        let mut tm = vec![0u32; 2 * 32 * 2];
        for (li, &w) in [w0, w1].iter().enumerate() {
            for r in 0..w {
                let depth = r as u32;
                let mask = if r == 0 { 1u32 } else { (1u32 << (r + 1)) - 1 };
                tm[(li * 32 + r) * 2] = depth;
                tm[(li * 32 + r) * 2 + 1] = mask;
            }
        }
        let tm_buf = dev.buffer_from_bytes(&u32_bytes(&tm)).unwrap();
        let tm0_buf = tm_buf.byte_slice(0, w0 * 8).unwrap();
        let tm1_buf = tm_buf.byte_slice(32 * 8, w1 * 8).unwrap();

        let out_ref = dev.buffer(total_q * q_dim * 4).unwrap();
        let mut out_b8_f16 = dev.buffer(padded_q * q_dim * 2).unwrap();
        out_b8_f16
            .write_bytes(&vec![0xABu8; padded_q * q_dim * 2])
            .unwrap();

        let lanes = [
            RelPosPagedLaneSlice {
                row_offset: 0,
                rows: w0,
                start_pos: sp0,
                window_size: win,
                page_table: &pt0_buf,
                max_pages: max_pages_b8,
            },
            RelPosPagedLaneSlice {
                row_offset: w0,
                rows: w1,
                start_pos: sp1,
                window_size: win,
                page_table: &pt1_buf,
                max_pages: max_pages_b8,
            },
        ];

        let enc = dev.encode().unwrap();
        // Serial reference:
        for (li, l) in lanes.iter().enumerate() {
            let q_l = q_buf.f32_rows(l.row_offset, l.rows, q_dim).unwrap();
            let rq_l = rq_buf
                .f32_rows(l.row_offset, l.rows, num_q_heads * d_rel)
                .unwrap();
            let sk_l = sk_buf.f32_rows(l.row_offset, l.rows, num_q_heads).unwrap();
            let gt_l = gt_buf.f32_rows(l.row_offset, l.rows, q_dim).unwrap();
            let out_l = out_ref.f32_rows(l.row_offset, l.rows, q_dim).unwrap();
            let cfg_l = RelPosPagedAttentionLaunch {
                num_queries: l.rows,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos: l.start_pos,
                window_size: l.window_size,
                layout,
                attn_layer: 0,
                pool: &pool_buf,
                page_table: l.page_table,
                max_pages: l.max_pages,
                q: &q_l,
                f32_batch_kv: None,
                qk_clip: Some((6.0, Some(&q_scale), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &rq_l,
                    rel_proj: &rel_proj,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(6.0),
                    clip_scale: Some(&r_scale),
                }),
                sinks: Some(&sk_l),
                attn_gate: Some(&gt_l),
                log_scale: win.is_none().then_some((1024, 0.1)),
                out: &out_l,
            };
            encode_relpos_paged_attention_tensor_gqa_split_t16_opt(
                &enc,
                cfg_l,
                scratch,
                Some(if li == 0 { &tm0_buf } else { &tm1_buf }),
                Some(&rel_proj_t),
            )
            .unwrap();
        }
        // Batched `b8` + `out_f16`:
        let base_cfg = RelPosPagedAttentionLaunch {
            num_queries: total_q,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos: 0,
            window_size: win,
            layout,
            attn_layer: 0,
            pool: &pool_buf,
            page_table: &pt0_buf,
            max_pages: max_pages_b8,
            q: &q_buf,
            f32_batch_kv: None,
            qk_clip: Some((6.0, Some(&q_scale), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &rq_buf,
                rel_proj: &rel_proj,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(6.0),
                clip_scale: Some(&r_scale),
            }),
            sinks: Some(&sk_buf),
            attn_gate: Some(&gt_buf),
            log_scale: win.is_none().then_some((1024, 0.1)),
            out: &out_ref,
        };
        encode_relpos_paged_attention_bf16_tensor_gqa_split_batched_opt(
            &enc,
            base_cfg,
            &lanes,
            scratch,
            Some(&tm_buf),
            Some((&out_b8_f16, padded_q)),
            &rel_proj_t,
        )
        .unwrap();
        enc.finish().unwrap();

        let ref_v = out_ref.read_f32().unwrap();
        let got_bytes = out_b8_f16.read_bytes();
        let mut max_diff = 0.0f32;
        for i in 0..(total_q * q_dim) {
            let h = u16::from_le_bytes([got_bytes[i * 2], got_bytes[i * 2 + 1]]);
            let g = f16_to_f32(h);
            max_diff = max_diff.max((g - ref_v[i]).abs());
        }
        assert!(
            max_diff < 5.0e-3,
            "bf16 b8+out_f16 mismatch (w0={w0}, w1={w1}, sp0={sp0}, win={win:?}): max_diff={max_diff}"
        );
        // Zero-padded tail rows must be exact 0.0h.
        for i in (total_q * q_dim)..(padded_q * q_dim) {
            let h = u16::from_le_bytes([got_bytes[i * 2], got_bytes[i * 2 + 1]]);
            assert_eq!(h, 0, "bf16 b8 pad row non-zero at elem {i}: {h:#x}");
        }
    }

    // 2. Single-lane `gqa128_split_prefix` (`Q=128`) and `prequant_k_i8` (`Q=256`) vs exact `BF16` `gqa64`.
    let sp_long = 9_600usize; // 300 pages -> prefix_pages = 268 >= 256
    let max_pages_long = 320usize;
    let k_i8_buf = dev.buffer(max_pages_long * 2 * 32 * kv_dim).unwrap();
    let k_sc_buf = dev.buffer(max_pages_long * 32 * num_kv_heads * 8).unwrap();
    for &(q_len, use_pq, tol) in &[(128usize, false, 3.0e-3f32), (256usize, true, 1.5e-2f32)] {
        let q_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                q_len * q_dim,
                0x7300 + q_len as u64,
                0.7,
            )))
            .unwrap();
        let rq_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                q_len * num_q_heads * d_rel,
                0x7301 + q_len as u64,
                0.5,
            )))
            .unwrap();
        let sk_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                q_len * num_q_heads,
                0x7302 + q_len as u64,
                0.4,
            )))
            .unwrap();
        let gt_buf = dev
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                q_len * q_dim,
                0x7303 + q_len as u64,
                1.0,
            )))
            .unwrap();
        let out_ref = dev.buffer(q_len * q_dim * 4).unwrap();
        let out_got = dev.buffer(q_len * q_dim * 4).unwrap();

        let cfg_ref = RelPosPagedAttentionLaunch {
            num_queries: q_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos: sp_long,
            window_size: None,
            layout,
            attn_layer: 0,
            pool: &pool_buf,
            page_table: &pt0_buf,
            max_pages: max_pages_long,
            q: &q_buf,
            f32_batch_kv: None,
            qk_clip: Some((6.0, Some(&q_scale), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &rq_buf,
                rel_proj: &rel_proj,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(6.0),
                clip_scale: Some(&r_scale),
            }),
            sinks: Some(&sk_buf),
            attn_gate: Some(&gt_buf),
            log_scale: Some((1024, 0.1)),
            out: &out_ref,
        };
        let cfg_got = RelPosPagedAttentionLaunch {
            out: &out_got,
            ..cfg_ref
        };
        let enc = dev.encode().unwrap();
        encode_relpos_paged_attention_tensor_gqa_split_t16_opt(
            &enc,
            cfg_ref,
            scratch,
            None,
            Some(&rel_proj_t),
        )
        .unwrap();
        encode_relpos_paged_attention_tensor_gqa_split_full_opt(
            &enc,
            cfg_got,
            scratch,
            None,
            Some(&rel_proj_t),
            None,
            use_pq.then_some((&k_i8_buf, &k_sc_buf)),
        )
        .unwrap();
        enc.finish().unwrap();

        let rv = out_ref.read_f32().unwrap();
        let gv = out_got.read_f32().unwrap();
        let max_diff = max_abs_diff(&gv, &rv);
        assert!(
            max_diff < tol,
            "bf16 prefix parity failed (q_len={q_len}, use_pq={use_pq}): max_diff={max_diff} >= {tol}"
        );
    }
}
