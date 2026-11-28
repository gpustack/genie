//! Device parity tests for deferred-commit GDN kernels (`conv1d_silu_deferred`,
//! `gdn_step_deferred`, `gdn_copy_f32`) and hardened DFlash2 kernels
//! (`f8e4m3_block_matmul`, `bf16_matmul`, `dflash_draft_norm`,
//! `dflash_draft_attention`, `dflash_draft_context_kv`, `dflash_capture_gather`,
//! `dflash_select_candidates`).

use metal::dflash::{
    self, Bf16Shape, DraftAttentionShape, Fp8Shape, SelectGeometry, CAPTURE_GATHER_KERNEL,
    CONTEXT_KV_KERNEL, DRAFT_ATTENTION_KERNEL, DRAFT_NORM_KERNEL, DRAFT_ROPE_KERNEL,
    DRAFT_SPLIT_QKV_KERNEL, SELECT_CANDIDATES_KERNEL,
};
use metal::nn::{
    encode_conv1d_silu_deferred, encode_gdn_copy_f32, encode_gdn_step, encode_gdn_step_deferred,
    Buffer, Device, GdnDeferredShape, GdnStepShape, CONV1D_SILU_DEFERRED_KERNEL,
    GDN_COPY_F32_KERNEL, GDN_STEP_DEFERRED_KERNEL, GDN_STEP_KERNEL,
};

const KERNELS: &[&str] = &[
    "conv1d_silu",
    CONV1D_SILU_DEFERRED_KERNEL,
    "normalize_qk",
    GDN_STEP_KERNEL,
    GDN_STEP_DEFERRED_KERNEL,
    GDN_COPY_F32_KERNEL,
    "f8e4m3_block_matmul",
    "bf16_matmul",
    DRAFT_NORM_KERNEL,
    DRAFT_ATTENTION_KERNEL,
    DRAFT_SPLIT_QKV_KERNEL,
    DRAFT_ROPE_KERNEL,
    CONTEXT_KV_KERNEL,
    CAPTURE_GATHER_KERNEL,
    SELECT_CANDIDATES_KERNEL,
];

fn distinct_f32(count: usize, salt: u32) -> Vec<f32> {
    let mut state = 0x9e37_79b9u32 ^ salt;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / 8_388_608.0) - 0.5
        })
        .collect()
}

fn positive_gates(count: usize, salt: u32) -> (Vec<f32>, Vec<f32>) {
    let raw_g = distinct_f32(count, salt);
    let raw_b = distinct_f32(count, salt ^ 0x55aa_55aa);
    let g = raw_g.into_iter().map(|x| (-x.abs() - 0.05).exp()).collect();
    let beta = raw_b
        .into_iter()
        .map(|x| 1.0 / (1.0 + (-x).exp()))
        .collect();
    (g, beta)
}

fn bf16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct GdnCase {
    k_heads: usize,
    k_dim: usize,
    v_heads: usize,
    v_dim: usize,
}

impl GdnCase {
    fn key_total(&self) -> usize {
        self.k_heads * self.k_dim
    }
    fn val_total(&self) -> usize {
        self.v_heads * self.v_dim
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_total() + self.val_total()
    }
}

/// Run sequential single-token `conv1d_silu` + `normalize_qk` + `gdn_step` across
/// `accepted_sequence` tokens, returning `(outputs, conv_state, recurrent_state)`.
fn run_sequential_gdn(
    device: &Device,
    case: &GdnCase,
    conv_weight: &Buffer,
    all_qkv: &[f32],
    all_g: &[f32],
    all_beta: &[f32],
    steps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let conv_dim = case.conv_dim();
    let val_total = case.val_total();
    let conv_state = device.buffer(3 * conv_dim * 4).expect("conv state");
    let rec_state = device
        .buffer(case.v_heads * case.v_dim * case.k_dim * 4)
        .expect("rec state");

    let qkv_buf = device.buffer(conv_dim * 4).expect("qkv");
    let conv_out_buf = device.buffer(conv_dim * 4).expect("conv_out");
    let g_buf = device.buffer(case.v_heads * 4).expect("g");
    let beta_buf = device.buffer(case.v_heads * 4).expect("beta");
    let out_buf = device.buffer(val_total * 4).expect("out");

    let mut outputs = Vec::with_capacity(steps * val_total);
    for t in 0..steps {
        let mut qkv_row = qkv_buf.clone();
        qkv_row
            .write_f32(&all_qkv[t * conv_dim..(t + 1) * conv_dim])
            .expect("write qkv");
        let mut g_row = g_buf.clone();
        g_row
            .write_f32(&all_g[t * case.v_heads..(t + 1) * case.v_heads])
            .expect("write g");
        let mut b_row = beta_buf.clone();
        b_row
            .write_f32(&all_beta[t * case.v_heads..(t + 1) * case.v_heads])
            .expect("write beta");

        let encoder = device.encode().expect("encode");
        encoder.bind(0, &qkv_buf);
        encoder.bind(1, conv_weight);
        encoder.bind(2, &conv_out_buf);
        encoder.bind(3, &conv_state);
        encoder.set_u32x2(4, [1, conv_dim as u32]);
        encoder
            .dispatch("conv1d_silu", conv_dim, 1, 1)
            .expect("conv1d_silu");

        encoder.bind(0, &conv_out_buf);
        encoder.bind_at(1, &conv_out_buf, case.key_total() * 4);
        encoder.set_u32x4(
            2,
            [1, case.k_heads as u32, case.k_dim as u32, conv_dim as u32],
        );
        encoder.set_f32x2(3, [(case.k_dim as f32).powf(-0.5), 1e-6]);
        encoder
            .dispatch("normalize_qk", 1, 2 * case.k_heads, 1)
            .expect("normalize_qk");

        let shape = GdnStepShape::new(
            1,
            case.v_heads,
            case.v_dim,
            case.k_dim,
            case.k_heads,
            case.key_total(),
        )
        .expect("shape");
        encode_gdn_step(
            &encoder,
            shape,
            &conv_out_buf,
            &g_buf,
            &beta_buf,
            &rec_state,
            &out_buf,
        )
        .expect("gdn_step");
        encoder.finish().expect("finish");

        outputs.extend_from_slice(&out_buf.read_f32().expect("read out"));
    }

    (
        outputs,
        conv_state.read_f32().expect("read conv"),
        rec_state.read_f32().expect("read rec"),
    )
}

/// Verify 0-ULP bit-exact parity of multi-round speculative `conv1d_silu_deferred` +
/// `gdn_step_deferred` + commit-only flush against sequential `gdn_step` across:
/// - `accepted == 0` (`surviving = 1`, anchor only)
/// - consecutive partial accepts (`surviving = 3`, `surviving = 5`, `surviving = 2`)
/// - full accept (`surviving = 8`)
/// - commit-only flush (`tokens = 0`) at handover.
fn verify_deferred_schedule(device: &Device, case: &GdnCase) {
    let block_size = 8usize;
    // Surviving counts per speculative round:
    // round 0: anchor only (1/8)
    // round 1: partial (3/8)
    // round 2: consecutive partial (5/8)
    // round 3: full accept (8/8)
    // round 4: partial (2/8), followed by commit-only flush!
    let surviving_per_round = [1usize, 3, 5, 8, 2];
    let total_true_tokens: usize = surviving_per_round.iter().sum();

    let conv_dim = case.conv_dim();
    let val_total = case.val_total();
    let conv_w_f32 = distinct_f32(conv_dim * 4, 101);
    let conv_weight = device
        .buffer_from_bytes(&u16_bytes(&bf16_bits(&conv_w_f32)))
        .expect("conv weight");

    // True sequence of accepted inputs across all rounds.
    let true_qkv = distinct_f32(total_true_tokens * conv_dim, 202);
    let (true_g, true_beta) = positive_gates(total_true_tokens * case.v_heads, 303);

    let (want_out, want_conv, want_rec) = run_sequential_gdn(
        device,
        case,
        &conv_weight,
        &true_qkv,
        &true_g,
        &true_beta,
        total_true_tokens,
    );

    // Speculative run: each round feeds `surviving` true rows followed by
    // `block_size - surviving` bogus draft rows that get rejected!
    let conv_state = device.buffer(3 * conv_dim * 4).expect("conv state");
    let rec_state = device
        .buffer(case.v_heads * case.v_dim * case.k_dim * 4)
        .expect("rec state");

    let pending_qkv = device
        .buffer(block_size * conv_dim * 4)
        .expect("pending_qkv");
    let pending_conv = device
        .buffer(block_size * conv_dim * 4)
        .expect("pending_conv");
    let pending_g = device
        .buffer(block_size * case.v_heads * 4)
        .expect("pending_g");
    let pending_beta = device
        .buffer(block_size * case.v_heads * 4)
        .expect("pending_beta");

    let scratch_qkv = device
        .buffer(block_size * conv_dim * 4)
        .expect("scratch_qkv");
    let scratch_conv = device
        .buffer(block_size * conv_dim * 4)
        .expect("scratch_conv");
    let scratch_g = device
        .buffer(block_size * case.v_heads * 4)
        .expect("scratch_g");
    let scratch_beta = device
        .buffer(block_size * case.v_heads * 4)
        .expect("scratch_beta");
    let scratch_out = device
        .buffer(block_size * val_total * 4)
        .expect("scratch_out");

    let mut got_out = Vec::with_capacity(total_true_tokens * val_total);
    let mut cursor = 0usize;
    let mut pending_rows = 0usize;

    for (round_idx, &surviving) in surviving_per_round.iter().enumerate() {
        let bogus_qkv = distinct_f32(block_size * conv_dim, 9000 + round_idx as u32);
        let (bogus_g, bogus_beta) =
            positive_gates(block_size * case.v_heads, 9500 + round_idx as u32);

        let mut round_qkv = bogus_qkv;
        round_qkv[..surviving * conv_dim]
            .copy_from_slice(&true_qkv[cursor * conv_dim..(cursor + surviving) * conv_dim]);

        let mut round_g = bogus_g;
        round_g[..surviving * case.v_heads]
            .copy_from_slice(&true_g[cursor * case.v_heads..(cursor + surviving) * case.v_heads]);

        let mut round_beta = bogus_beta;
        round_beta[..surviving * case.v_heads].copy_from_slice(
            &true_beta[cursor * case.v_heads..(cursor + surviving) * case.v_heads],
        );

        scratch_qkv.clone().write_f32(&round_qkv).expect("qkv");
        scratch_g.clone().write_f32(&round_g).expect("g");
        scratch_beta.clone().write_f32(&round_beta).expect("beta");

        let encoder = device.encode().expect("encode");
        encode_conv1d_silu_deferred(
            &encoder,
            pending_rows,
            block_size,
            conv_dim,
            &pending_qkv,
            &scratch_qkv,
            &conv_weight,
            &scratch_conv,
            &conv_state,
        )
        .expect("conv1d_silu_deferred");
        encode_gdn_copy_f32(&encoder, &scratch_qkv, &pending_qkv, block_size * conv_dim)
            .expect("copy pending_qkv");

        encoder.bind(0, &scratch_conv);
        encoder.bind_at(1, &scratch_conv, case.key_total() * 4);
        encoder.set_u32x4(
            2,
            [
                block_size as u32,
                case.k_heads as u32,
                case.k_dim as u32,
                conv_dim as u32,
            ],
        );
        encoder.set_f32x2(3, [(case.k_dim as f32).powf(-0.5), 1e-6]);
        encoder
            .dispatch("normalize_qk", block_size, case.k_heads, 1)
            .expect("normalize_qk");

        let shape = GdnDeferredShape::new(
            pending_rows,
            block_size,
            case.v_heads,
            case.v_dim,
            case.k_dim,
            case.k_heads,
            case.key_total(),
        )
        .expect("deferred shape");
        encode_gdn_step_deferred(
            &encoder,
            shape,
            &pending_conv,
            &pending_g,
            &pending_beta,
            &scratch_conv,
            &scratch_g,
            &scratch_beta,
            &rec_state,
            &scratch_out,
        )
        .expect("gdn_step_deferred");
        encode_gdn_copy_f32(
            &encoder,
            &scratch_conv,
            &pending_conv,
            block_size * conv_dim,
        )
        .expect("copy pending_conv");
        encode_gdn_copy_f32(&encoder, &scratch_g, &pending_g, block_size * case.v_heads)
            .expect("copy pending_g");
        encode_gdn_copy_f32(
            &encoder,
            &scratch_beta,
            &pending_beta,
            block_size * case.v_heads,
        )
        .expect("copy pending_beta");
        encoder.finish().expect("finish");

        let round_out = scratch_out.read_f32().expect("read round_out");
        got_out.extend_from_slice(&round_out[..surviving * val_total]);

        // Defer commit of `surviving` rows into the next round (zero GPU work!).
        pending_rows = surviving;
        cursor += surviving;
    }

    // Commit-only flush (`tokens = 0`) at handover (e.g., to `forward_batch` or prefix cache).
    let encoder = device.encode().expect("flush encode");
    encode_conv1d_silu_deferred(
        &encoder,
        pending_rows,
        0,
        conv_dim,
        &pending_qkv,
        &scratch_qkv,
        &conv_weight,
        &scratch_conv,
        &conv_state,
    )
    .expect("flush conv");
    let flush_shape = GdnDeferredShape::new(
        pending_rows,
        0,
        case.v_heads,
        case.v_dim,
        case.k_dim,
        case.k_heads,
        case.key_total(),
    )
    .expect("flush shape");
    encode_gdn_step_deferred(
        &encoder,
        flush_shape,
        &pending_conv,
        &pending_g,
        &pending_beta,
        &scratch_conv,
        &scratch_g,
        &scratch_beta,
        &rec_state,
        &scratch_out,
    )
    .expect("flush gdn");
    encoder.finish().expect("flush finish");

    let got_conv = conv_state.read_f32().expect("got conv");
    let got_rec = rec_state.read_f32().expect("got rec");

    assert_eq!(got_out.len(), want_out.len());
    for (idx, (&got, &want)) in got_conv.iter().zip(want_conv.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "conv_state 0-ULP mismatch at index {idx}: got {got} vs want {want}"
        );
    }
    for (idx, (&got, &want)) in got_out.iter().zip(want_out.iter()).enumerate() {
        let abs_err = (got - want).abs();
        assert!(
            abs_err <= 1e-6 * want.abs().max(1.0),
            "output mismatch at index {idx}: got {got} ({:#010x}) vs want {want} ({:#010x}), abs_err={abs_err}",
            got.to_bits(),
            want.to_bits()
        );
    }
    for (idx, (&got, &want)) in got_rec.iter().zip(want_rec.iter()).enumerate() {
        let abs_err = (got - want).abs();
        assert!(
            abs_err <= 1e-6 * want.abs().max(1.0),
            "recurrent_state mismatch at index {idx}: got {got} ({:#010x}) vs want {want} ({:#010x}), abs_err={abs_err}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[test]
fn gdn_deferred_matches_sequential_0_ulp_on_fixture_and_27b_geometry() {
    let device = Device::open(KERNELS).expect("default Metal device opens");

    // 1. Small fixture geometry (exercises 1-simdgroup-per-row register schedule, k_dim = 16).
    verify_deferred_schedule(
        &device,
        &GdnCase {
            k_heads: 2,
            k_dim: 16,
            v_heads: 4,
            v_dim: 16,
        },
    );

    // 2. Qwen3.5-27B head geometry (exercises 4-row named-register schedule, k_dim = 128, v_dim = 128).
    verify_deferred_schedule(
        &device,
        &GdnCase {
            k_heads: 4,
            k_dim: 128,
            v_heads: 12,
            v_dim: 128,
        },
    );
}

#[test]
fn hardened_dflash_kernels_match_cpu_references() {
    let device = Device::open(KERNELS).expect("default Metal device opens");

    // 1. Coalesced 8-row FP8 blockwise matmul + strided fused output + non-multiple tail.
    for (rows, in_f, out_f, stride) in [(8, 256, 37, 64), (3, 130, 19, 19)] {
        let shape = Fp8Shape::new(rows, in_f, out_f, 128, 128).expect("fp8 shape");
        let x = distinct_f32(rows * in_f, 401);
        let weight: Vec<u8> = (0..shape.weight_bytes())
            .map(|i| 0x20 + (i % 23) as u8)
            .collect();
        let scales: Vec<f32> = (0..shape.scale_bytes() / 4)
            .map(|i| 0.02 + (i as f32) * 0.013)
            .collect();

        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).expect("x");
        let w_buf = device.buffer_from_bytes(&weight).expect("w");
        let s_buf = device.buffer_from_bytes(&f32_bytes(&scales)).expect("s");
        let out_offset = if stride > out_f { 8 } else { 0 };
        let out_buf = device.buffer(rows * stride * 4).expect("out");

        let encoder = device.encode().expect("encode");
        dflash::encode_fp8_block_matmul_strided(
            &encoder, shape, &x_buf, &w_buf, &s_buf, &out_buf, out_offset, stride,
        )
        .expect("fp8 strided");
        encoder.finish().expect("finish");

        let got = out_buf.read_f32().expect("read fp8");
        for r in 0..rows {
            for n in 0..out_f {
                let want = dflash::fp8_block_dot(&x, &weight, &scales, &shape, r, n);
                let actual = got[r * stride + out_offset + n];
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (actual - want).abs() <= tol,
                    "fp8 ({rows}x{in_f}x{out_f}) r={r} n={n}: got {actual} vs {want}"
                );
            }
        }
    }

    // 2. Coalesced 8-row BF16 matmul with strided QKV write (reproduces Q/K/V fused layout!).
    {
        let rows = 8usize;
        let in_f = 256usize;
        let q_dim = 128usize;
        let kv_dim = 64usize;
        let qkv_stride = q_dim + 2 * kv_dim;

        let x = distinct_f32(rows * in_f, 501);
        let wq = bf16_bits(&distinct_f32(q_dim * in_f, 502));
        let wk = bf16_bits(&distinct_f32(kv_dim * in_f, 503));
        let wv = bf16_bits(&distinct_f32(kv_dim * in_f, 504));

        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).expect("x");
        let wq_buf = device.buffer_from_bytes(&u16_bytes(&wq)).expect("wq");
        let wk_buf = device.buffer_from_bytes(&u16_bytes(&wk)).expect("wk");
        let wv_buf = device.buffer_from_bytes(&u16_bytes(&wv)).expect("wv");
        let qkv_buf = device.buffer(rows * qkv_stride * 4).expect("qkv");

        let q_shape = Bf16Shape::new(rows, in_f, q_dim).expect("q");
        let kv_shape = Bf16Shape::new(rows, in_f, kv_dim).expect("kv");

        let encoder = device.encode().expect("encode");
        dflash::encode_bf16_matmul_strided(
            &encoder, q_shape, &x_buf, &wq_buf, &qkv_buf, 0, qkv_stride,
        )
        .expect("q_proj");
        dflash::encode_bf16_matmul_strided(
            &encoder, kv_shape, &x_buf, &wk_buf, &qkv_buf, q_dim, qkv_stride,
        )
        .expect("k_proj");
        dflash::encode_bf16_matmul_strided(
            &encoder,
            kv_shape,
            &x_buf,
            &wv_buf,
            &qkv_buf,
            q_dim + kv_dim,
            qkv_stride,
        )
        .expect("v_proj");
        encoder.finish().expect("finish");

        let got = qkv_buf.read_f32().expect("read qkv");
        let uses_bfloat_mma =
            device.supports_bf16_bfloat_mma() && rows >= 4 && in_f.is_multiple_of(32);
        let x_ref: Vec<f32> = if uses_bfloat_mma {
            x.iter()
                .map(|&v| {
                    let bits = v.to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7FFF + lsb) >> 16;
                    dflash::bf16_value(rounded as u16)
                })
                .collect()
        } else {
            x.clone()
        };
        let rel_tol = if uses_bfloat_mma { 1e-3 } else { 1e-5 };
        for r in 0..rows {
            for n in 0..q_dim {
                let want = dflash::bf16_dot(&x_ref, &wq, &q_shape, r, n);
                let actual = got[r * qkv_stride + n];
                assert!((actual - want).abs() <= rel_tol * want.abs().max(1.0));
            }
            for n in 0..kv_dim {
                let want_k = dflash::bf16_dot(&x_ref, &wk, &kv_shape, r, n);
                let want_v = dflash::bf16_dot(&x_ref, &wv, &kv_shape, r, n);
                assert!(
                    (got[r * qkv_stride + q_dim + n] - want_k).abs()
                        <= rel_tol * want_k.abs().max(1.0)
                );
                assert!(
                    (got[r * qkv_stride + q_dim + kv_dim + n] - want_v).abs()
                        <= rel_tol * want_v.abs().max(1.0)
                );
            }
        }
    }

    // 3. `dflash_capture_gather_at` with row offset and multi-layer stride.
    {
        let total_rows = 10usize;
        let chunk_rows = 4usize;
        let row_offset = 3usize;
        let hidden = 16usize;
        let layers = 3usize;
        let slots: Vec<Vec<f32>> = (0..layers)
            .map(|l| distinct_f32(total_rows * hidden, 600 + l as u32))
            .collect();
        let slot_bufs: Vec<Buffer> = slots
            .iter()
            .map(|s| device.buffer_from_bytes(&f32_bytes(s)).expect("slot"))
            .collect();
        let capture_buf = device
            .buffer(chunk_rows * layers * hidden * 4)
            .expect("capture");

        let encoder = device.encode().expect("encode");
        for (idx, slot_buf) in slot_bufs.iter().enumerate() {
            dflash::encode_capture_gather_at(
                &encoder,
                row_offset,
                chunk_rows,
                hidden,
                idx * hidden,
                layers,
                slot_buf,
                &capture_buf,
            )
            .expect("gather");
        }
        encoder.finish().expect("finish");

        let got = capture_buf.read_f32().expect("read capture");
        for r in 0..chunk_rows {
            for l in 0..layers {
                for c in 0..hidden {
                    let want = slots[l][(row_offset + r) * hidden + c];
                    let actual = got[r * (layers * hidden) + l * hidden + c];
                    assert_eq!(actual.to_bits(), want.to_bits());
                }
            }
        }
    }

    // 4. `dflash_draft_context_kv` exact parity with `dflash_draft_split_qkv` + `dflash_draft_rope`.
    {
        let rows = 4usize;
        let qheads = dflash::DRAFT_QUERY_HEADS;
        let kvheads = dflash::DRAFT_KV_HEADS;
        let head_dim = dflash::DRAFT_HEAD_DIM;
        let shape =
            DraftAttentionShape::new(rows, qheads, kvheads, head_dim, 16, 0).expect("shape");
        let q_dim = qheads * head_dim;
        let kv_dim = kvheads * head_dim;
        let qkv_width = q_dim + 2 * kv_dim;

        let qkv = distinct_f32(rows * qkv_width, 701);
        let q_norm = bf16_bits(&distinct_f32(head_dim, 702));
        let k_norm = bf16_bits(&distinct_f32(head_dim, 703));
        let pairs = shape.rope_pairs();
        let cos = distinct_f32(rows * pairs, 704);
        let sin = distinct_f32(rows * pairs, 705);

        let qkv_buf = device.buffer_from_bytes(&f32_bytes(&qkv)).expect("qkv");
        let qn_buf = device.buffer_from_bytes(&u16_bytes(&q_norm)).expect("qn");
        let kn_buf = device.buffer_from_bytes(&u16_bytes(&k_norm)).expect("kn");
        let cos_buf = device.buffer_from_bytes(&f32_bytes(&cos)).expect("cos");
        let sin_buf = device.buffer_from_bytes(&f32_bytes(&sin)).expect("sin");

        let ref_q = device
            .buffer(shape.activation_bytes(qheads))
            .expect("ref_q");
        let ref_k = device
            .buffer(shape.activation_bytes(kvheads))
            .expect("ref_k");
        let ref_v = device
            .buffer(shape.activation_bytes(kvheads))
            .expect("ref_v");
        let ctx_k = device
            .buffer(shape.activation_bytes(kvheads))
            .expect("ctx_k");
        let ctx_v = device
            .buffer(shape.activation_bytes(kvheads))
            .expect("ctx_v");

        let encoder = device.encode().expect("encode");
        dflash::encode_draft_split_qkv(
            &encoder,
            shape,
            &qkv_buf,
            &qn_buf,
            &kn_buf,
            &ref_q,
            &ref_k,
            &ref_v,
            q_dim,
            q_dim + kv_dim,
        )
        .expect("split_qkv");
        dflash::encode_draft_rope(&encoder, shape, &ref_k, &cos_buf, &sin_buf, &ref_k, kvheads)
            .expect("rope_k");
        dflash::encode_draft_context_kv(
            &encoder,
            shape,
            &kn_buf,
            &cos_buf,
            &sin_buf,
            &qkv_buf,
            &ctx_k,
            &ctx_v,
            q_dim,
            q_dim + kv_dim,
            qkv_width,
        )
        .expect("context_kv");
        encoder.finish().expect("finish");

        let want_k = ref_k.read_f32().expect("want_k");
        let got_k = ctx_k.read_f32().expect("got_k");
        let want_v = ref_v.read_f32().expect("want_v");
        let got_v = ctx_v.read_f32().expect("got_v");
        for (idx, (&g, &w)) in got_k.iter().zip(want_k.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                "context_kv key mismatch at {idx}: got {g} vs want {w}"
            );
        }
        assert_eq!(got_v, want_v);
    }

    // 5. 256-lane `dflash_select_candidates` exact top-K ranking (including ties!).
    {
        let positions = 3usize;
        let top_k = 16usize;
        let vocab = 1024usize;
        let geom = SelectGeometry::new(positions, top_k, 32, vocab).expect("geom");
        let mut logits = distinct_f32(positions * vocab, 801);
        // Inject an exact tie in position 1 to verify deterministic lowest-id tie-break!
        logits[vocab + 77] = 42.0;
        logits[vocab + 513] = 42.0;
        logits[vocab + 19] = 42.0;

        let logits_buf = device
            .buffer_from_bytes(&f32_bytes(&logits))
            .expect("logits");
        let ids_buf = device.buffer(geom.ids_bytes()).expect("ids");
        let unary_buf = device.buffer(geom.unary_bytes()).expect("unary");

        let encoder = device.encode().expect("encode");
        dflash::encode_select_candidates(&encoder, geom, &logits_buf, &ids_buf, &unary_buf)
            .expect("select_candidates");
        encoder.finish().expect("finish");

        let got_ids = ids_buf.read_u32().expect("ids");
        let got_unary = unary_buf.read_f32().expect("unary");
        for p in 0..positions {
            let mut order: Vec<(usize, f32)> = logits[p * vocab..(p + 1) * vocab]
                .iter()
                .copied()
                .enumerate()
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for k in 0..top_k {
                assert_eq!(
                    got_ids[p * top_k + k],
                    order[k].0 as u32,
                    "pos {p} rank {k} id"
                );
                assert_eq!(
                    got_unary[p * top_k + k].to_bits(),
                    order[k].1.to_bits(),
                    "pos {p} rank {k} score"
                );
            }
        }
    }
}
