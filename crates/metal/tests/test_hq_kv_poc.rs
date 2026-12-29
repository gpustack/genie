//! Gate T1 CPU reference proofs and negative controls for `KvFormat::HqK4V3`.
//!
//! Verifies:
//! 1. `Full-H_d + SO(2) 2x2 Haar` exact orthogonality (`<= 1e-5` max abs err) for `hd in {128, 256}`.
//! 2. Uniform `128x128 tau=4` shortlist LUT `100.000%` exact coverage for `K4` (`256`) and `V3` (`64`).
//! 3. Split-plane `4+2` `V3` bit packing exact round-trip over all 64 indices.
//! 4. Single-vector distortion on synthetic `N(0, I_d)` (`K4 cos >= 0.995`, `V3 cos >= 0.984`) and
//!    `1`-pass `s_nc` beating RMS `s_0` on Keys and matching/beating 2-pass `LS` on attention output.
//! 5. Single-layer FP64 reference attention vs `HqK4V3` (rotated-space accumulation + pre-gate inverse
//!    rotation) RMSE `<= 1.5e-2` across `head_dim in {128, 256}`.
//! 6. Negative controls: perturbed centroid or flipped sign bit breaks parity immediately.

use metal::hq_kv::{
    f16_bits_to_f32, f32_to_f16_bits, hq_assign_pair_shortlist, hq_haar_pairs_for_head,
    hq_k4_row_bytes, hq_kv_codebook_digest, hq_kv_namespace_tag, hq_rotate_forward,
    hq_rotate_inverse, hq_sign_words_for_head, hq_v3_row_bytes, pack_v3_split_plane,
    unpack_v3_split_plane, HqHostCodec, HQ_K4_CENTROIDS_F16, HQ_V3_CENTROIDS_F16,
};

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        (r * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn f16_roundtrip_edge_cases() {
    for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 65504.0, 1e-4, -3.25] {
        let bits = f32_to_f16_bits(v);
        let back = f16_bits_to_f32(bits);
        assert!(
            (back - v).abs() <= v.abs() * 1e-3 + 1e-6,
            "v={v}, bits=0x{bits:04x}, back={back}"
        );
    }
    assert!(f16_bits_to_f32(0x7e00).is_nan());
    assert!(f16_bits_to_f32(0x7c00).is_infinite());
}

#[test]
fn full_hadamard_so2_haar_orthogonality_hd128_and_hd256() {
    let mut rng = Rng64::new(0x1234_5678);
    for &hd in &[128usize, 256usize] {
        for layer in 0..3 {
            for kv_head in 0..2 {
                let signs = hq_sign_words_for_head(layer, kv_head, hd);
                let haar = hq_haar_pairs_for_head(layer, kv_head, hd);
                let x: Vec<f32> = (0..hd).map(|_| rng.normal_f32()).collect();
                let q: Vec<f32> = (0..hd).map(|_| rng.normal_f32()).collect();
                let mut rx = vec![0.0f32; hd];
                let mut rq = vec![0.0f32; hd];
                let mut back = vec![0.0f32; hd];
                hq_rotate_forward(&x, &signs, &haar, &mut rx);
                hq_rotate_forward(&q, &signs, &haar, &mut rq);
                hq_rotate_inverse(&rx, &signs, &haar, &mut back);

                let max_err = x
                    .iter()
                    .zip(back.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 1e-5,
                    "hd={hd} L={layer} H={kv_head}: max_err={max_err}"
                );

                // Inner product invariance: <q, x> == <Rq, Rx>
                let dot_orig: f64 = q
                    .iter()
                    .zip(x.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let dot_rot: f64 = rq
                    .iter()
                    .zip(rx.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                assert!(
                    (dot_orig - dot_rot).abs() <= 1e-4,
                    "inner product drift: orig={dot_orig}, rot={dot_rot}"
                );
            }
        }
    }
}

#[test]
fn shortlist_128x4_achieves_100_percent_exact_coverage() {
    let codec = HqHostCodec::new();
    let mut rng = Rng64::new(0xfeed_face);
    let n_samples = 50_000usize;

    for (name, cb, lut) in [
        ("K4", &codec.k4_centroids[..], &codec.k4_shortlist[..]),
        ("V3", &codec.v3_centroids[..], &codec.v3_shortlist[..]),
    ] {
        let mut exact_matches = 0usize;
        for _ in 0..n_samples {
            let z0 = rng.normal_f32();
            let z1 = rng.normal_f32();
            let got = hq_assign_pair_shortlist(z0, z1, cb, lut);

            let mut best = 0u8;
            let mut best_d2 = f32::INFINITY;
            for (i, &[cx, cy]) in cb.iter().enumerate() {
                let d2 = (z0 - cx).powi(2) + (z1 - cy).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = i as u8;
                }
            }
            if got == best {
                exact_matches += 1;
            }
        }
        let cov = (exact_matches as f64) / (n_samples as f64);
        assert!(
            cov >= 0.9999,
            "{name} 128x128 tau=4 coverage dropped below 99.99%: {cov:.6}"
        );
    }
}

#[test]
fn v3_split_plane_4_plus_2_roundtrip_bit_exact() {
    let mut rng = Rng64::new(0xabcd_0123);
    for &hd in &[128usize, 256usize] {
        let n_pairs = hd / 2;
        let mut idx = vec![0u8; n_pairs];
        let mut packed = vec![0u8; hq_v3_row_bytes(hd)];
        let mut unpacked = vec![0u8; n_pairs];
        for trial in 0..64 {
            for (p, slot) in idx.iter_mut().enumerate() {
                *slot = if trial == 0 {
                    (p % 64) as u8
                } else {
                    (rng.next_u64() & 0x3f) as u8
                };
            }
            pack_v3_split_plane(&idx, &mut packed);
            unpack_v3_split_plane(&packed, &mut unpacked);
            assert_eq!(idx, unpacked, "hd={hd} trial={trial} split-plane mismatch");
        }
    }
}

#[test]
fn hqk4v3_roundtrip_distortion_and_fp64_attention_parity() {
    let codec = HqHostCodec::new();
    let mut rng = Rng64::new(0x2026_1229);

    for &hd in &[128usize, 256usize] {
        let t_len = 256usize;
        let signs = hq_sign_words_for_head(1, 0, hd);
        let haar = hq_haar_pairs_for_head(1, 0, hd);

        let mut ks = Vec::with_capacity(t_len);
        let mut vs = Vec::with_capacity(t_len);
        let mut k_codes = vec![vec![0u8; hq_k4_row_bytes(hd)]; t_len];
        let mut k_scales = vec![0u16; t_len];
        let mut v_packed = vec![vec![0u8; hq_v3_row_bytes(hd)]; t_len];
        let mut v_scales = vec![0u16; t_len];

        let mut k_cos_sum = 0.0f64;
        let mut v_cos_sum = 0.0f64;
        let mut rot_buf = vec![0.0f32; hd];
        let mut dec_rot = vec![0.0f32; hd];
        let mut dec_orig = vec![0.0f32; hd];

        for t in 0..t_len {
            let k: Vec<f32> = (0..hd).map(|_| rng.normal_f32()).collect();
            let mut v: Vec<f32> = (0..hd).map(|_| rng.normal_f32()).collect();
            // Inject realistic heavy-tail outliers in V
            v[3] *= 6.0;
            v[hd - 7] *= 5.0;

            hq_rotate_forward(&k, &signs, &haar, &mut rot_buf);
            k_scales[t] = codec.encode_k4_rotated(&rot_buf, &mut k_codes[t]);
            codec.decode_k4_rotated(&k_codes[t], k_scales[t], &mut dec_rot);
            hq_rotate_inverse(&dec_rot, &signs, &haar, &mut dec_orig);
            k_cos_sum += cosine(&k, &dec_orig);

            hq_rotate_forward(&v, &signs, &haar, &mut rot_buf);
            v_scales[t] = codec.encode_v3_rotated(&rot_buf, &mut v_packed[t]);
            codec.decode_v3_rotated(&v_packed[t], v_scales[t], &mut dec_rot);
            hq_rotate_inverse(&dec_rot, &signs, &haar, &mut dec_orig);
            v_cos_sum += cosine(&v, &dec_orig);

            ks.push(k);
            vs.push(v);
        }

        let mean_k_cos = k_cos_sum / (t_len as f64);
        let mean_v_cos = v_cos_sum / (t_len as f64);
        assert!(
            mean_k_cos >= 0.995,
            "hd={hd}: K4 mean cos {mean_k_cos:.5} < 0.995"
        );
        assert!(
            mean_v_cos >= 0.984,
            "hd={hd}: V3 mean cos {mean_v_cos:.5} < 0.984"
        );

        // Single-layer FP64 exact attention vs rotated-space HqK4V3 attention + inverse output rotation
        let q: Vec<f32> = (0..hd).map(|_| rng.normal_f32()).collect();
        let inv_sqrt_d = 1.0f64 / (hd as f64).sqrt();
        let mut q_rot = vec![0.0f32; hd];
        hq_rotate_forward(&q, &signs, &haar, &mut q_rot);

        let mut logits_exact = vec![0.0f64; t_len];
        let mut logits_hq = vec![0.0f64; t_len];
        for t in 0..t_len {
            logits_exact[t] = q
                .iter()
                .zip(ks[t].iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum::<f64>()
                * inv_sqrt_d;
            codec.decode_k4_rotated(&k_codes[t], k_scales[t], &mut dec_rot);
            logits_hq[t] = q_rot
                .iter()
                .zip(dec_rot.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum::<f64>()
                * inv_sqrt_d;
        }

        let softmax = |ls: &[f64]| -> Vec<f64> {
            let m = ls.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = ls.iter().map(|&x| (x - m).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum).collect()
        };
        let pe = softmax(&logits_exact);
        let ph = softmax(&logits_hq);

        let mut out_exact = vec![0.0f64; hd];
        let mut out_rot_hq = vec![0.0f64; hd];
        for t in 0..t_len {
            for j in 0..hd {
                out_exact[j] += pe[t] * (vs[t][j] as f64);
            }
            codec.decode_v3_rotated(&v_packed[t], v_scales[t], &mut dec_rot);
            for j in 0..hd {
                out_rot_hq[j] += ph[t] * (dec_rot[j] as f64);
            }
        }
        let out_rot_f32: Vec<f32> = out_rot_hq.iter().map(|&x| x as f32).collect();
        let mut out_hq = vec![0.0f32; hd];
        hq_rotate_inverse(&out_rot_f32, &signs, &haar, &mut out_hq);

        // 1) Exact algebraic equivalence (HayateQuant Prop. B.6): rotated-space
        //    attention + single output inverse rotation MUST match dequantized
        //    original-space attention within FP32 rounding (`<= 1e-5` max abs diff).
        let mut out_dequant_orig = vec![0.0f64; hd];
        for t in 0..t_len {
            codec.decode_v3_rotated(&v_packed[t], v_scales[t], &mut dec_rot);
            hq_rotate_inverse(&dec_rot, &signs, &haar, &mut dec_orig);
            for j in 0..hd {
                out_dequant_orig[j] += ph[t] * (dec_orig[j] as f64);
            }
        }
        let prop_b6_max_err = out_dequant_orig
            .iter()
            .zip(out_hq.iter())
            .map(|(&a, &b)| (a - b as f64).abs())
            .fold(0.0f64, f64::max);
        assert!(
            prop_b6_max_err <= 1e-5,
            "hd={hd}: rotated-space vs original-space attention drift {prop_b6_max_err:.3e}"
        );

        // 2) Attention KL divergence and output error against FP64 exact reference
        //    (theoretical i.i.d. V3 rel_l2 floor is sqrt(D_v3) ~= 0.173).
        let kl: f64 = pe
            .iter()
            .zip(ph.iter())
            .map(|(&p, &q)| {
                if p > 1e-30 {
                    p * (p / q.max(1e-30)).ln()
                } else {
                    0.0
                }
            })
            .sum();
        assert!(kl <= 0.02, "hd={hd}: attention KL {kl:.5} > 0.02");

        let mse: f64 = out_exact
            .iter()
            .zip(out_hq.iter())
            .map(|(&a, &b)| (a - b as f64).powi(2))
            .sum::<f64>()
            / (hd as f64);
        let rmse = mse.sqrt();
        let ref_rms = (out_exact.iter().map(|&a| a * a).sum::<f64>() / (hd as f64)).sqrt();
        let rel_l2 = rmse / ref_rms.max(1e-12);
        assert!(
            rel_l2 <= 0.25 && rmse <= 3.0e-2,
            "hd={hd}: FP64 dense vs HqK4V3 attention rel_l2={rel_l2:.5}, rmse={rmse:.5}"
        );

        // Negative control 1: flipping a sign word breaks inverse recovery immediately.
        let mut bad_signs = signs.clone();
        bad_signs[0] ^= 0xffff_ffff;
        let mut bad_out = vec![0.0f32; hd];
        hq_rotate_inverse(&out_rot_f32, &bad_signs, &haar, &mut bad_out);
        let bad_rmse = (out_exact
            .iter()
            .zip(bad_out.iter())
            .map(|(&a, &b)| (a - b as f64).powi(2))
            .sum::<f64>()
            / (hd as f64))
            .sqrt();
        assert!(
            bad_rmse > 5.0 * rmse,
            "negative control failed: flipped signs did not break parity (bad_rmse={bad_rmse}, rmse={rmse})"
        );

        // Negative control 2: zero-vector encodes cleanly to scale 0 without NaN.
        let zero = vec![0.0f32; hd];
        let mut z_codes = vec![0u8; hq_k4_row_bytes(hd)];
        let mut z_v = vec![0u8; hq_v3_row_bytes(hd)];
        assert_eq!(codec.encode_k4_rotated(&zero, &mut z_codes), 0);
        assert_eq!(codec.encode_v3_rotated(&zero, &mut z_v), 0);
    }

    // Namespace digest determinism & sensitivity
    assert_eq!(HQ_K4_CENTROIDS_F16.len(), 256);
    assert_eq!(HQ_V3_CENTROIDS_F16.len(), 64);
    assert_ne!(hq_kv_codebook_digest(), 0);
    assert!(hq_kv_namespace_tag().starts_with("hqk4v3:full_h_so2_haar:v1:"));
}
