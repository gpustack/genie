use super::*;
use crate::model::Projection;
use std::path::Path;

fn floats(bytes: &[u8]) -> Vec<f32> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().map(|w| f32::from_le_bytes(*w)).collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn reference(root: &Path, i: usize, stage: &str) -> Vec<f64> {
    let raw = std::fs::read(root.join(format!("fp64-layer-{i:02}-{stage}.bin"))).unwrap();
    let (words, tail) = raw.as_chunks::<8>();
    assert!(tail.is_empty());
    words.iter().map(|w| f64::from_le_bytes(*w)).collect()
}

// All comparisons use the same size and finite-value checks, including faults.
fn errors<T: Copy + Into<f64>>(values: &[T], reference: &[f64], size: usize) -> Option<[f64; 3]> {
    if values.len() != size || reference.len() != size || size == 0 {
        return None;
    }
    let (mut scaled, mut dif, mut scale, mut sum, mut norm) =
        (0.0_f64, 0.0_f64, 1.0_f64, 0.0_f64, 0.0_f64);
    for (&v, &r) in values.iter().zip(reference) {
        let v = v.into();
        if !v.is_finite() || !r.is_finite() {
            return None;
        }
        let e = (v - r).abs();
        scaled = scaled.max(e / r.abs().max(1.0));
        dif = dif.max(e);
        scale = scale.max(r.abs());
        sum += e * e;
        norm += r * r;
    }
    Some([scaled, dif / scale, sum.sqrt() / norm.sqrt().max(1.0)])
}

fn compare<T: Copy + Into<f64>>(
    name: &str,
    values: &[T],
    expected: &[f64],
    size: usize,
    limit: f64,
) -> bool {
    let Some([scaled, peak, l2]) = errors(values, expected, size) else {
        return false;
    };
    println!("{name} scaled={scaled:e} peak={peak:e} l2={l2:e}");
    peak <= limit && l2 <= limit
}

fn overwrite(buffer: &Buffer, data: &[u8]) {
    assert_eq!(buffer.len(), data.len());
    buffer.clone().write_bytes(data).unwrap();
}

fn poison(buffer: &Buffer, bits: u32) {
    assert!(f32::from_bits(bits).is_nan() && buffer.len().is_multiple_of(4));
    overwrite(buffer, &bits.to_le_bytes().repeat(buffer.len() / 4));
}

fn companion(model: &Model, j: usize, nibble: u8) -> QuantizedBuffer {
    let mut row = vec![0_u8; HIDDEN / 2];
    row[j / 2] = nibble << ((j % 2) * 4);
    let packed = row.repeat(INTERMEDIATE);
    // Decode each physical row independently of the nibble writer.
    let mut distinct = Vec::new();
    for (word, bytes) in row.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*bytes);
        for nibble in 0..8 {
            let q = (value >> (4 * nibble)) & 15;
            if q != 0 {
                distinct.push((word * 8 + nibble, q));
            }
        }
    }
    assert_eq!(distinct, [(j, u32::from(nibble))]);
    assert!(packed.chunks_exact(row.len()).all(|r| r == row));
    let n = INTERMEDIATE * HIDDEN / 64;
    let scales = 0x3f80_u16.to_le_bytes().repeat(n);
    let biases = vec![0; n * 2];
    assert!(scales
        .as_chunks::<2>()
        .0
        .iter()
        .all(|v| f32::from_bits(u32::from(u16::from_le_bytes(*v)) << 16) == 1.0));
    assert!(biases.iter().all(|v| *v == 0));
    QuantizedBuffer {
        storage: crate::model::WeightStorage::Affine {
            bits: crate::weights::QuantBits::Q4,
            packed_rank: 2,
            packed: model.device.buffer_from_bytes(&packed).unwrap(),
            scales: model.device.buffer_from_bytes(&scales).unwrap(),
            biases: model.device.buffer_from_bytes(&biases).unwrap(),
        },
        out: INTERMEDIATE,
        input: HIDDEN,
        incoherence: None,
        mxu: None,
    }
}

pub(super) fn real_layers() {
    let root = directory("GENIE_MLP_REFERENCES");
    let dst = directory("GENIE_MLP_OUTPUT");
    std::fs::create_dir(&dst).unwrap();
    let snapshot = |i: usize, stage: &str| {
        std::fs::read(root.join(format!("num-A/captures/layer-{i:02}-{stage}.f32"))).unwrap()
    };
    let norms: Vec<_> = (0..64).map(|i| floats(&snapshot(i, "norm"))).collect();
    assert!(norms
        .iter()
        .all(|v| v.len() == HIDDEN && v.iter().all(|x| x.is_finite())));
    let minimum = |j: usize| {
        norms
            .iter()
            .map(|v| v[j].abs())
            .fold(f32::INFINITY, f32::min)
    };
    let j = (0..HIDDEN)
        .max_by(|&a, &b| minimum(a).total_cmp(&minimum(b)))
        .unwrap();
    assert!(minimum(j) >= 0.5 && norms.iter().all(|v| v[j].abs() <= 8.0));
    let mut model = Model::open(&directory("GENIE_ACCEPTANCE_TARGET"), 8).unwrap();
    assert!(model.enable_fused_mlp());
    assert_eq!(model.fused_mlp_layers, vec![true; 64]);
    let known = companion(&model, j, 1);
    let s = &model.scratch;
    for (i, layer) in model.layers.iter().enumerate() {
        let [gate, up, down] = layer.mlp_weights();
        let norm_weight = match layer {
            LayerWeights::Attention(w) => &w.post_attention_layernorm,
            LayerWeights::Delta(w) => &w.post_attention_layernorm,
        };
        let input = snapshot(i, "x");
        let norm = &norms[i];
        let c = f64::from(norm[j]);
        let write = |name: &str, data: &[u8]| std::fs::write(dst.join(name), data).unwrap();
        let save = |label: &str, stage: &str, vals: &[f32]| {
            write(&format!("{label}-{i:02}-{stage}.f32"), &bytes(vals))
        };
        write(&format!("input-{i:02}-x.f32"), &input);
        save("input", "norm", norm);
        write(
            &format!("conditioning-{i:02}.json"),
            serde_json::to_string(&serde_json::json!({"coordinate":j,"c":c}))
                .unwrap()
                .as_bytes(),
        );
        let fg = reference(&root, i, "gate");
        let fu = reference(&root, i, "up");
        let fa = reference(&root, i, "act");
        let ff = reference(&root, i, "final");
        let fd = reference(&root, i, "down");
        assert_eq!(input.len(), HIDDEN * 4);
        assert!(floats(&input).iter().all(|v| v.is_finite()));
        let sentinel = |arm: u32| 0x7fc0_0000 | ((i as u32 + 1) << 8) | arm;
        let run = |label: &str, path, code, g: &QuantizedBuffer, u: &QuantizedBuffer| {
            overwrite(&s.x, &input);
            let bits = sentinel(code);
            for b in [&s.normed, &s.act] {
                poison(b, bits);
            }
            if path == Projection::PerRow {
                for b in [&s.gate, &s.up, &s.projected] {
                    poison(b, bits);
                }
            }
            write(&format!("{label}-{i:02}-sentinel.u32"), &bits.to_le_bytes());
            let e = model.device.encode().unwrap();
            model
                .mlp(&e, s, 0, norm_weight, g, u, down, 1, path)
                .unwrap();
            e.finish().unwrap();
            let observed = s.normed.read_bytes();
            write(&format!("{label}-{i:02}-norm.f32"), &observed);
            assert_eq!(observed, bytes(norm));
            let act = s.act.read_f32().unwrap();
            let final_x = s.x.read_f32().unwrap();
            save(label, "act", &act);
            save(label, "final", &final_x);
            if path == Projection::PerRow {
                for (name, b, r, n) in [
                    ("gate", &s.gate, &fg, INTERMEDIATE),
                    ("up", &s.up, &fu, INTERMEDIATE),
                    ("down", &s.projected, &fd, HIDDEN),
                ] {
                    let v = b.read_f32().unwrap();
                    save(label, name, &v);
                    assert!(compare(
                        &format!("{label} {i} direct {name}"),
                        &v,
                        r,
                        n,
                        2e-5
                    ));
                }
            }
            [act, final_x]
        };
        let a = run("A", Projection::PerRow, 1, gate, up);
        let b = run("B", Projection::FusedMlp, 2, gate, up);
        for (label, values, path, code) in [
            ("A", &a, Projection::PerRow, 3),
            ("B", &b, Projection::FusedMlp, 4),
        ] {
            let again = run(&format!("{label}-repeat"), path, code, gate, up);
            for (k, n, r, limit) in [(0, INTERMEDIATE, &fa, 2e-5), (1, HIDDEN, &ff, 1e-4)] {
                assert_eq!(bytes(&values[k]), bytes(&again[k]));
                assert!(compare(
                    &format!("{label} {i} output {k}"),
                    &values[k],
                    r,
                    n,
                    limit
                ));
            }
        }
        for (k, limit) in [(0, 2e-6), (1, 1e-5)] {
            let r: Vec<_> = a[k].iter().copied().map(f64::from).collect();
            assert!(errors(&b[k], &r, r.len()).unwrap()[0] <= limit);
        }
        // A zero residual exposes the down projection from the actual product activation.
        overwrite(&s.act, &bytes(&b[0]));
        overwrite(&s.x, &vec![0; HIDDEN * 4]);
        let e = model.device.encode().unwrap();
        encode_down(&e, s, down).unwrap();
        e.finish().unwrap();
        let raw_down = s.x.read_f32().unwrap();
        save("B", "down", &raw_down);
        assert!(compare(
            &format!("B {i} direct down"),
            &raw_down,
            &fd,
            HIDDEN,
            2e-5
        ));

        let gate_up =
            |label: &str, g: &QuantizedBuffer, u: &QuantizedBuffer, neg: bool, groups, code| {
                let x: Vec<_> = norm.iter().map(|&v| if neg { -v } else { v }).collect();
                overwrite(&s.normed, &bytes(&x));
                poison(&s.act, sentinel(code));
                let e = model.device.encode().unwrap();
                encode_gate_up(&e, s, g, u, groups).unwrap();
                e.finish().unwrap();
                let v = s.act.read_f32().unwrap();
                save(label, "act", &v);
                v
            };
        for (role, g, u, r, code) in [("gate", gate, &known, &fg, 5), ("up", &known, up, &fu, 7)] {
            let pos = gate_up(&format!("{role}-plus"), g, u, false, INTERMEDIATE / 4, code);
            let neg = gate_up(
                &format!("{role}-minus"),
                g,
                u,
                true,
                INTERMEDIATE / 4,
                code + 1,
            );
            let estimate: Vec<_> = pos
                .iter()
                .zip(&neg)
                .map(|(&p, &m)| (f64::from(p) + f64::from(m)) / c)
                .collect();
            let le: Vec<_> = estimate.iter().flat_map(|v| v.to_le_bytes()).collect();
            write(&format!("estimated-{i:02}-{role}.f64"), &le);
            assert!(compare(
                &format!("B {i} estimated {role} c={c}"),
                &estimate,
                r,
                INTERMEDIATE,
                2e-5
            ));
        }
        if i == 0 {
            let wrong_unit = companion(&model, j, 2);
            for (label, g, u, expected, code) in [
                ("wrong-gate", up, &known, &fg, 13),
                ("wrong-up", &known, gate, &fu, 15),
                ("wrong-nibble", gate, &wrong_unit, &fg, 17),
            ] {
                let pos = gate_up(
                    &format!("{label}-plus"),
                    g,
                    u,
                    false,
                    INTERMEDIATE / 4,
                    code,
                );
                let neg = gate_up(
                    &format!("{label}-minus"),
                    g,
                    u,
                    true,
                    INTERMEDIATE / 4,
                    code + 1,
                );
                let estimate: Vec<_> = pos
                    .iter()
                    .zip(neg)
                    .map(|(&p, m)| (f64::from(p) + f64::from(m)) / c)
                    .collect();
                assert!(!compare(label, &estimate, expected, INTERMEDIATE, 2e-5));
            }

            // This pair changes both physical projections. The small gate lies
            // in the nearly linear part of SiLU, so doubling it and halving up
            // preserves activation within tolerance while each role fails.
            let (_, known_packed, _, known_biases) = known.q4_parts().unwrap();
            let scaled_unit = |factor: f32| QuantizedBuffer {
                storage: crate::model::WeightStorage::Affine {
                    bits: crate::weights::QuantBits::Q4,
                    packed_rank: 2,
                    packed: known_packed.clone(),
                    biases: known_biases.clone(),
                    scales: model
                        .device
                        .buffer_from_bytes(
                            &((factor.to_bits() >> 16) as u16)
                                .to_le_bytes()
                                .repeat(INTERMEDIATE * HIDDEN / 64),
                        )
                        .unwrap(),
                },
                input: HIDDEN,
                out: INTERMEDIATE,
                incoherence: None,
                mxu: None,
            };
            let g = scaled_unit(2_f32.powi(-14));
            let u = scaled_unit(2_f32.powi(-5));
            let g2 = scaled_unit(2_f32.powi(-13));
            let u2 = scaled_unit(2_f32.powi(-6));
            let gv = c * 2_f64.powi(-14);
            let uv = c * 2_f64.powi(-5);
            let ideal = vec![gv / (1.0 + (-gv).exp()) * uv; INTERMEDIATE];
            for (label, g, u, code) in [
                ("cancel-original", &g, &u, 19),
                ("cancel-changed", &g2, &u2, 20),
            ] {
                let v = gate_up(label, g, u, false, INTERMEDIATE / 4, code);
                assert!(compare(label, &v, &ideal, INTERMEDIATE, 2e-5));
            }
            for (label, g, u, expected, code) in [
                ("cancel-gate", &g2, &known, gv, 21),
                ("cancel-up", &known, &u2, uv, 23),
            ] {
                let pos = gate_up(
                    &format!("{label}-plus"),
                    g,
                    u,
                    false,
                    INTERMEDIATE / 4,
                    code,
                );
                let neg = gate_up(
                    &format!("{label}-minus"),
                    g,
                    u,
                    true,
                    INTERMEDIATE / 4,
                    code + 1,
                );
                let estimate: Vec<_> = pos
                    .iter()
                    .zip(neg)
                    .map(|(&p, m)| (f64::from(p) + f64::from(m)) / c)
                    .collect();
                assert!(!compare(
                    label,
                    &estimate,
                    &vec![expected; INTERMEDIATE],
                    INTERMEDIATE,
                    2e-5
                ));
            }
            let swapped = run("swapped", Projection::FusedMlp, 9, up, gate);
            assert!(!compare(
                "swapped actual bindings",
                &swapped[0],
                &fa,
                INTERMEDIATE,
                2e-5
            ));
            run("A-before-short", Projection::PerRow, 10, gate, up);
            let short = gate_up("short", gate, up, false, INTERMEDIATE / 4 - 1, 11);
            assert!(short[..INTERMEDIATE - 4].iter().all(|v| v.is_finite()));
            assert!(short[INTERMEDIATE - 4..]
                .iter()
                .all(|v| v.to_bits() == sentinel(11)));
            assert!(!compare("short", &short, &fa, INTERMEDIATE, 2e-5));
            overwrite(&s.x, &input);
            poison(&s.normed, sentinel(12));
            poison(&s.act, sentinel(12));
            let e = model.device.encode().unwrap();
            encode(&e, s, gate, up, down).unwrap();
            e.finish().unwrap();
            let bad = s.normed.read_f32().unwrap();
            save("skip", "norm", &bad);
            let bad_act = s.act.read_f32().unwrap();
            save("skip", "act", &bad_act);
            assert!(bad.iter().all(|v| v.to_bits() == sentinel(12)));
            assert!(!compare(
                "skipped norm activation",
                &bad_act,
                &fa,
                INTERMEDIATE,
                2e-5
            ));
        }
    }
}

#[test]
fn apple8_mlp_reference_comparison_rejects_corrupt_output() {
    assert!(!compare("changed", &[1., 2.], &[1., 1.], 2, 2e-5));
    assert!(!compare("missing", &[1.], &[1., 1.], 2, 2e-5));
    assert!(!compare("nonfinite", &[f32::NAN], &[1.], 1, 2e-5));
}
