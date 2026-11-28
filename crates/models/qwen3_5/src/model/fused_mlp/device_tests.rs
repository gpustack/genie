//! Real-weight replay. The references are independent FP64 projections from the
//! checkpoint and the archived residual and norm at the first decoded feedback.
use super::*;
use std::path::PathBuf;

mod numerical;

#[test]
#[ignore = "requires Apple8, the real checkpoint and FP64 references"]
fn apple8_mlp_real_layers() {
    numerical::real_layers();
}

fn directory(name: &str) -> PathBuf {
    std::env::var_os(name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .into()
}

#[test]
#[ignore = "requires Apple8, the real checkpoint, and a dispatch census destination"]
fn apple8_mlp_batch_and_prefill_fallbacks() {
    use metal::attribution::{instrument, ForwardKind};
    let counts =
        instrument().expect("set GENIE_TRACE_ATTRIBUTION to capture the completed forwards");
    let mut model = Model::open(&directory("GENIE_ACCEPTANCE_TARGET"), 8).unwrap();
    let initial_forwards = counts.forwards().len();
    for name in [GATE_UP_ACT_KERNEL, DOWN_ADD_KERNEL] {
        assert!(!model.prepare_fused_mlp_with(|_| Err(GpuError::MissingKernel(name.into()))));
        counts.label(ForwardKind::DecodeStep, 1);
        model.forward_text_decode(1, |_, _| Ok(())).unwrap();
    }
    assert!(model.enable_fused_mlp());
    let mut states = [
        model.new_request_state().unwrap(),
        model.new_request_state().unwrap(),
    ];
    counts.label(ForwardKind::DecodeStep, 2);
    model
        .forward_batch(&mut states, &[1, 2], |_, _| Ok(()))
        .unwrap();
    counts.label(ForwardKind::DecodeStep, 1);
    model
        .forward_batch(&mut states[..1], &[3], |_, _| Ok(()))
        .unwrap();
    counts.label(ForwardKind::PrefillBlock, 1);
    model.forward_block(&[2], |_, _| Ok(())).unwrap();
    counts.label(ForwardKind::DecodeStep, 1);
    model.forward_text_decode(3, |_, _| Ok(())).unwrap();
    let all = counts.forwards();
    let forwards = &all[initial_forwards..];
    assert_eq!(forwards.len(), 6);
    for (record, expected) in forwards.iter().zip([0, 0, 0, 0, 0, 64]) {
        let kernels = &record.kernel_dispatches;
        assert!(!kernels.is_empty());
        assert!(kernels.contains_key("swiglu_mul") || expected == 64);
        for name in [GATE_UP_ACT_KERNEL, DOWN_ADD_KERNEL] {
            assert_eq!(
                kernels.get(name).copied().unwrap_or(0),
                expected,
                "{record:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires Apple8, the small Q4 fixture and an attribution file"]
fn apple8_mlp_small_model_keeps_its_suffix() {
    let counts = metal::attribution::instrument().expect("set GENIE_TRACE_ATTRIBUTION");
    let mut model = Model::open(&directory("GENIE_MLP_SMALL_MODEL"), 8).unwrap();
    assert!(model.device.supports_fused_mlp());
    assert!(!model.enable_fused_mlp());
    model.forward_text_decode(1, |_, _| Ok(())).unwrap();
    let records = counts.forwards();
    let kernels = &records.last().unwrap().kernel_dispatches;
    assert!(kernels.contains_key("swiglu_mul"));
    assert!(!kernels.contains_key(GATE_UP_ACT_KERNEL) && !kernels.contains_key(DOWN_ADD_KERNEL));
}

#[test]
#[ignore = "requires Apple8, the actual checkpoint and an attribution destination"]
fn apple8_mlp_capture_alias_and_packed_rank() {
    use metal::attribution::{instrument, ForwardKind};
    let counts = instrument().expect("set GENIE_TRACE_ATTRIBUTION");
    let mut model = Model::open(&directory("GENIE_ACCEPTANCE_TARGET"), 8).unwrap();
    let first = counts.forwards().len();
    let same_norm = model.scratch.normed.clone();
    assert_eq!(model.scratch.normed.gpu_address(), same_norm.gpu_address());
    assert!(same_norm.len() >= HIDDEN * 4);
    let residual = std::mem::replace(&mut model.scratch.x, same_norm);
    assert!(!model.enable_fused_mlp());
    model.scratch.x = residual;
    println!("native_alias=rejected");
    let forward = |model: &mut Model| {
        counts.label(ForwardKind::DecodeStep, 1);
        model.forward_text_decode(1, |_, _| Ok(())).unwrap();
    };
    assert!(model.enable_fused_mlp());
    forward(&mut model);
    model.capture_hidden(&[0], 1).unwrap();
    forward(&mut model);
    model.clear_capture();
    forward(&mut model);
    let set_rank = |model: &mut Model, rank| {
        let gate_proj = match &mut model.layers[0] {
            LayerWeights::Attention(w) => &mut w.gate_proj,
            LayerWeights::Delta(w) => &mut w.gate_proj,
        };
        if let crate::model::WeightStorage::Affine { packed_rank, .. } = &mut gate_proj.storage {
            *packed_rank = rank;
        }
        model.fused_mlp_layers.clear();
        assert!(model.enable_fused_mlp());
    };
    set_rank(&mut model, 3);
    assert!(!model.fused_mlp_layers[0]);
    forward(&mut model);
    set_rank(&mut model, 2);
    forward(&mut model);
    let records = counts.forwards();
    assert_eq!(records.len() - first, 5);
    for (record, pairs) in records[first..].iter().zip([64, 0, 64, 63, 64]) {
        for (name, expected) in [
            (GATE_UP_ACT_KERNEL, pairs),
            (DOWN_ADD_KERNEL, pairs),
            ("swiglu_mul", 64 - pairs),
        ] {
            assert_eq!(
                record.kernel_dispatches.get(name).copied().unwrap_or(0),
                expected
            );
        }
    }
}
