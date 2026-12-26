//! Model-agnostic host dispatch wrappers, 1:1 `#[repr(C)]` parameter structs,
//! and exact FP64 CPU references for Rank-`H` Gated DeltaProduct (GDP) kernels
//! (`nn_gdp.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::loop_ops::{check_buf_align16, check_buf_bytes};
use super::{Buffer, Encoder, GpuError};

/// Library stem for Rank-`H` Gated DeltaProduct kernels (`genie.metallib`).
pub const GDP_KERNEL_STEM: &str = "nn_gdp";

/// Maximum speculative tree nodes supported by [`GDP_STEP_TREE_F32_KERNEL`].
pub const MAX_GDP_TREE_NODES: usize = 16;

pub const GDP_CONV1D_SILU_F32_KERNEL: &str = "gdp_conv1d_silu_f32";
pub const GDP_STEP_F32_KERNEL: &str = "gdp_step_f32";
pub const GDP_WY_PREFILL_F32_KERNEL: &str = "gdp_wy_prefill_f32";
pub const GDP_STEP_TREE_F32_KERNEL: &str = "gdp_step_tree_f32";
pub const GDP_COMMIT_STATE_F32_KERNEL: &str = "gdp_commit_state_f32";

/// Every MSL entry point compiled from `nn_gdp.metal`.
pub const GDP_KERNELS: &[&str] = &[
    GDP_CONV1D_SILU_F32_KERNEL,
    GDP_STEP_F32_KERNEL,
    GDP_WY_PREFILL_F32_KERNEL,
    GDP_STEP_TREE_F32_KERNEL,
    GDP_COMMIT_STATE_F32_KERNEL,
];

/// Collect all Rank-`H` GDP kernels for [`super::Device::open`].
pub fn required_gdp_kernels() -> Vec<&'static str> {
    GDP_KERNELS.to_vec()
}

metal_params! {
    /// Mirrors `struct GdpConv1dParams` in `crates/metal/kernels/nn_gdp.metal`.
    struct GdpConv1dParams {
        channels: u32,
        tokens: u32,
        kernel_size: u32,
        input_stride: u32,
        output_stride: u32,
        snap_stride: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct GdpStepParams` in `crates/metal/kernels/nn_gdp.metal`.
    struct GdpStepParams {
        num_heads: u32,
        dk: u32,
        dv: u32,
        num_householder: u32,
        tokens: u32,
        q_stride: u32,
        k_stride: u32,
        v_stride: u32,
        gate_stride: u32,
        decay_stride: u32,
        beta_stride: u32,
        out_stride: u32,
        eps: f32,
        snap_stride: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct GdpTreeParams` in `crates/metal/kernels/nn_gdp.metal`.
    struct GdpTreeParams {
        num_heads: u32,
        dk: u32,
        dv: u32,
        num_householder: u32,
        num_nodes: u32,
        q_stride: u32,
        k_stride: u32,
        v_stride: u32,
        gate_stride: u32,
        decay_stride: u32,
        beta_stride: u32,
        out_stride: u32,
        eps: f32,
        snap_stride: u32,
        pad0: u32,
        pad1: u32,
        parent: [i32; MAX_GDP_TREE_NODES],
    }
}

metal_params! {
    /// Mirrors `struct GdpCommitParams` in `crates/metal/kernels/nn_gdp.metal`.
    struct GdpCommitParams {
        elem_count: u32,
        snap_stride: u32,
        snap_index: u32,
        pad0: u32,
    }
}

/// Shape descriptor for [`encode_gdp_conv1d_silu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpConv1dShape {
    pub channels: usize,
    pub tokens: usize,
    pub kernel_size: usize,
    pub input_stride: usize,
    pub output_stride: usize,
    /// Floats per token snapshot (`0` disables snapshot writes).
    pub snap_stride: usize,
}

impl GdpConv1dShape {
    pub fn contiguous(
        channels: usize,
        tokens: usize,
        kernel_size: usize,
    ) -> Result<Self, GpuError> {
        if channels == 0 || tokens == 0 || kernel_size == 0 {
            return Err(GpuError::Encode(
                "GdpConv1dShape requires non-zero channels, tokens, and kernel_size".into(),
            ));
        }
        Ok(Self {
            channels,
            tokens,
            kernel_size,
            input_stride: channels,
            output_stride: channels,
            snap_stride: 0,
        })
    }
}

/// Encode causal depthwise `conv1d + SiLU` with optional transactional history snapshots.
pub fn encode_gdp_conv1d_silu(
    encoder: &Encoder<'_>,
    shape: GdpConv1dShape,
    input: &Buffer,
    weight: &Buffer,
    history: &Buffer,
    output: &Buffer,
    snap_history: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_gdp_conv1d_silu_predicated(
        encoder,
        shape,
        input,
        weight,
        history,
        output,
        snap_history,
        None,
    )
}

/// Encode abort-predicated causal depthwise `conv1d + SiLU` (`abort_flag != 0` skips all writes).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdp_conv1d_silu_predicated(
    encoder: &Encoder<'_>,
    shape: GdpConv1dShape,
    input: &Buffer,
    weight: &Buffer,
    history: &Buffer,
    output: &Buffer,
    snap_history: Option<&Buffer>,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if shape.channels == 0 || shape.tokens == 0 || shape.kernel_size == 0 {
        return Err(GpuError::Encode(
            "GdpConv1dShape requires non-zero channels, tokens, and kernel_size".into(),
        ));
    }
    let past = shape.kernel_size - 1;
    check_buf_bytes(
        input,
        ((shape.tokens - 1) * shape.input_stride + shape.channels) * size_of::<f32>(),
        "gdp_conv1d input",
    )?;
    check_buf_bytes(
        weight,
        shape.channels * shape.kernel_size * size_of::<f32>(),
        "gdp_conv1d weight",
    )?;
    if past > 0 {
        check_buf_bytes(
            history,
            shape.channels * past * size_of::<f32>(),
            "gdp_conv1d history",
        )?;
    }
    check_buf_bytes(
        output,
        ((shape.tokens - 1) * shape.output_stride + shape.channels) * size_of::<f32>(),
        "gdp_conv1d output",
    )?;
    if shape.snap_stride > 0 {
        if shape.snap_stride < shape.channels * past {
            return Err(GpuError::Encode(format!(
                "gdp_conv1d snap_stride ({}) must be >= channels * (kernel_size - 1) ({})",
                shape.snap_stride,
                shape.channels * past
            )));
        }
        let snap = snap_history.ok_or_else(|| {
            GpuError::Encode("gdp_conv1d snap_stride > 0 requires snap_history buffer".into())
        })?;
        check_buf_bytes(
            snap,
            (shape.tokens + 1) * shape.snap_stride * size_of::<f32>(),
            "gdp_conv1d snap_history",
        )?;
    }
    let abort_buf = if let Some(af) = abort_flag {
        check_buf_bytes(af, size_of::<u32>(), "gdp_conv1d abort_flag")?;
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = GdpConv1dParams {
        channels: shape.channels as u32,
        tokens: shape.tokens as u32,
        kernel_size: shape.kernel_size as u32,
        input_stride: shape.input_stride as u32,
        output_stride: shape.output_stride as u32,
        snap_stride: shape.snap_stride as u32,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, input);
    encoder.bind(1, weight);
    encoder.bind(2, history);
    encoder.bind(3, output);
    encoder.bind(4, snap_history.unwrap_or(history));
    encoder.set_bytes(5, params.as_bytes());
    encoder.bind(6, abort_buf);
    let groups = shape.channels.div_ceil(256);
    encoder.dispatch_threadgroups(GDP_CONV1D_SILU_F32_KERNEL, groups, 1, 256)
}

/// Shape descriptor for Rank-`H` Gated DeltaProduct step / WY prefill / tree verify.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdpShape {
    pub num_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub num_householder: usize,
    pub tokens: usize,
    pub q_stride: usize,
    pub k_stride: usize,
    pub v_stride: usize,
    pub gate_stride: usize,
    pub decay_stride: usize,
    pub beta_stride: usize,
    pub out_stride: usize,
    pub eps: f32,
    pub snap_stride: usize,
}

impl GdpShape {
    pub fn contiguous(
        num_heads: usize,
        dk: usize,
        dv: usize,
        num_householder: usize,
        tokens: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if num_heads == 0 || dk == 0 || dv == 0 || num_householder == 0 || tokens == 0 {
            return Err(GpuError::Encode(
                "GdpShape requires non-zero num_heads, dk, dv, num_householder, and tokens".into(),
            ));
        }
        if dk > 256 || dv > 256 {
            return Err(GpuError::Encode(format!(
                "GdpShape supports dk <= 256 and dv <= 256, got ({dk}, {dv})"
            )));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "GdpShape requires positive finite eps".into(),
            ));
        }
        Ok(Self {
            num_heads,
            dk,
            dv,
            num_householder,
            tokens,
            q_stride: num_heads * dk,
            k_stride: num_heads * num_householder * dk,
            v_stride: num_heads * num_householder * dv,
            gate_stride: num_heads * dv,
            decay_stride: num_heads,
            beta_stride: num_heads * num_householder,
            out_stride: num_heads * dv,
            eps,
            snap_stride: 0,
        })
    }

    pub const fn state_elems(self) -> usize {
        self.num_heads * self.dv * self.dk
    }
}

/// Borrowed input/parameter buffers for Rank-`H` Gated DeltaProduct execution.
#[derive(Clone, Copy)]
pub struct GdpBuffers<'a> {
    pub q: &'a Buffer,
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    pub gate: &'a Buffer,
    pub decay: &'a Buffer,
    pub beta: &'a Buffer,
    pub a_log: &'a Buffer,
    pub dt_bias: &'a Buffer,
    pub o_norm: &'a Buffer,
    pub state: &'a Buffer,
    pub output: &'a Buffer,
    pub snap_states: Option<&'a Buffer>,
}

fn validate_gdp_buffers(shape: GdpShape, bufs: GdpBuffers<'_>) -> Result<(), GpuError> {
    let f32b = size_of::<f32>();
    check_buf_bytes(
        bufs.q,
        ((shape.tokens - 1) * shape.q_stride + shape.num_heads * shape.dk) * f32b,
        "gdp q",
    )?;
    check_buf_bytes(
        bufs.k,
        ((shape.tokens - 1) * shape.k_stride + shape.num_heads * shape.num_householder * shape.dk)
            * f32b,
        "gdp k",
    )?;
    check_buf_bytes(
        bufs.v,
        ((shape.tokens - 1) * shape.v_stride + shape.num_heads * shape.num_householder * shape.dv)
            * f32b,
        "gdp v",
    )?;
    check_buf_bytes(
        bufs.gate,
        ((shape.tokens - 1) * shape.gate_stride + shape.num_heads * shape.dv) * f32b,
        "gdp gate",
    )?;
    check_buf_bytes(
        bufs.decay,
        ((shape.tokens - 1) * shape.decay_stride + shape.num_heads) * f32b,
        "gdp decay",
    )?;
    check_buf_bytes(
        bufs.beta,
        ((shape.tokens - 1) * shape.beta_stride + shape.num_heads * shape.num_householder) * f32b,
        "gdp beta",
    )?;
    check_buf_bytes(bufs.a_log, shape.num_heads * f32b, "gdp a_log")?;
    check_buf_bytes(bufs.dt_bias, shape.num_heads * f32b, "gdp dt_bias")?;
    check_buf_bytes(bufs.o_norm, shape.num_heads * shape.dv * f32b, "gdp o_norm")?;
    check_buf_bytes(bufs.state, shape.state_elems() * f32b, "gdp state")?;
    check_buf_bytes(
        bufs.output,
        ((shape.tokens - 1) * shape.out_stride + shape.num_heads * shape.dv) * f32b,
        "gdp output",
    )?;
    let uses_vec4_fast_path = shape.dk == 128 && shape.dv == 64;
    if uses_vec4_fast_path {
        check_buf_align16(bufs.q, "gdp q")?;
        check_buf_align16(bufs.k, "gdp k")?;
        check_buf_align16(bufs.state, "gdp state")?;
        if !shape.q_stride.is_multiple_of(4) || !shape.k_stride.is_multiple_of(4) {
            return Err(GpuError::Encode(format!(
                "gdp fast path (dk=128, dv=64) requires 4-float aligned q_stride ({}) and k_stride ({})",
                shape.q_stride, shape.k_stride
            )));
        }
    }
    if shape.snap_stride > 0 {
        if shape.snap_stride < shape.state_elems() {
            return Err(GpuError::Encode(format!(
                "gdp snap_stride ({}) must be >= state_elems ({})",
                shape.snap_stride,
                shape.state_elems()
            )));
        }
        let snap = bufs.snap_states.ok_or_else(|| {
            GpuError::Encode("gdp snap_stride > 0 requires snap_states buffer".into())
        })?;
        check_buf_bytes(
            snap,
            (shape.tokens + 1) * shape.snap_stride * f32b,
            "gdp snap_states",
        )?;
        if uses_vec4_fast_path {
            check_buf_align16(snap, "gdp snap_states")?;
            if !shape.snap_stride.is_multiple_of(4) {
                return Err(GpuError::Encode(format!(
                    "gdp fast path (dk=128, dv=64) requires 4-float aligned snap_stride ({})",
                    shape.snap_stride
                )));
            }
        }
    }
    Ok(())
}

/// Encode Rank-`H` Gated DeltaProduct sequential step (`M = 1` decode or `M >= 1` with optional snapshots).
pub fn encode_gdp_step(
    encoder: &Encoder<'_>,
    shape: GdpShape,
    bufs: GdpBuffers<'_>,
) -> Result<(), GpuError> {
    encode_gdp_step_predicated(encoder, shape, bufs, None)
}

/// Encode abort-predicated Rank-`H` Gated DeltaProduct sequential step (`abort_flag != 0` skips all writes).
pub fn encode_gdp_step_predicated(
    encoder: &Encoder<'_>,
    shape: GdpShape,
    bufs: GdpBuffers<'_>,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    validate_gdp_buffers(shape, bufs)?;
    let abort_buf = if let Some(af) = abort_flag {
        check_buf_bytes(af, size_of::<u32>(), "gdp_step abort_flag")?;
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = GdpStepParams {
        num_heads: shape.num_heads as u32,
        dk: shape.dk as u32,
        dv: shape.dv as u32,
        num_householder: shape.num_householder as u32,
        tokens: shape.tokens as u32,
        q_stride: shape.q_stride as u32,
        k_stride: shape.k_stride as u32,
        v_stride: shape.v_stride as u32,
        gate_stride: shape.gate_stride as u32,
        decay_stride: shape.decay_stride as u32,
        beta_stride: shape.beta_stride as u32,
        out_stride: shape.out_stride as u32,
        eps: shape.eps,
        snap_stride: shape.snap_stride as u32,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, bufs.q);
    encoder.bind(1, bufs.k);
    encoder.bind(2, bufs.v);
    encoder.bind(3, bufs.gate);
    encoder.bind(4, bufs.decay);
    encoder.bind(5, bufs.beta);
    encoder.bind(6, bufs.a_log);
    encoder.bind(7, bufs.dt_bias);
    encoder.bind(8, bufs.o_norm);
    encoder.bind(9, bufs.state);
    encoder.bind(10, bufs.output);
    encoder.bind(11, bufs.snap_states.unwrap_or(bufs.state));
    encoder.set_bytes(12, params.as_bytes());
    encoder.bind(13, abort_buf);
    encoder.dispatch_threadgroups(GDP_STEP_F32_KERNEL, shape.num_heads, 1, 256)
}

/// Encode Rank-`H` Gated DeltaProduct chunked WY-form prefill (`dk == 128, dv == 64, H <= 24`, `M >= 2`).
pub fn encode_gdp_wy_prefill(
    encoder: &Encoder<'_>,
    shape: GdpShape,
    bufs: GdpBuffers<'_>,
) -> Result<(), GpuError> {
    if shape.dk != 128 || shape.dv != 64 || shape.num_householder > 24 {
        return Err(GpuError::Encode(format!(
            "gdp_wy_prefill_f32 requires dk == 128, dv == 64, and num_householder <= 24 (got dk={}, dv={}, H={})",
            shape.dk, shape.dv, shape.num_householder
        )));
    }
    validate_gdp_buffers(shape, bufs)?;
    let params = GdpStepParams {
        num_heads: shape.num_heads as u32,
        dk: shape.dk as u32,
        dv: shape.dv as u32,
        num_householder: shape.num_householder as u32,
        tokens: shape.tokens as u32,
        q_stride: shape.q_stride as u32,
        k_stride: shape.k_stride as u32,
        v_stride: shape.v_stride as u32,
        gate_stride: shape.gate_stride as u32,
        decay_stride: shape.decay_stride as u32,
        beta_stride: shape.beta_stride as u32,
        out_stride: shape.out_stride as u32,
        eps: shape.eps,
        snap_stride: 0,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, bufs.q);
    encoder.bind(1, bufs.k);
    encoder.bind(2, bufs.v);
    encoder.bind(3, bufs.gate);
    encoder.bind(4, bufs.decay);
    encoder.bind(5, bufs.beta);
    encoder.bind(6, bufs.a_log);
    encoder.bind(7, bufs.dt_bias);
    encoder.bind(8, bufs.o_norm);
    encoder.bind(9, bufs.state);
    encoder.bind(10, bufs.output);
    encoder.set_bytes(11, params.as_bytes());
    encoder.dispatch_threadgroups(GDP_WY_PREFILL_F32_KERNEL, shape.num_heads, 1, 256)
}

/// Encode non-destructive speculative tree verification over `parents.len() <= 16` nodes.
pub fn encode_gdp_step_tree(
    encoder: &Encoder<'_>,
    shape: GdpShape,
    bufs: GdpBuffers<'_>,
    parents: &[i32],
) -> Result<(), GpuError> {
    encode_gdp_step_tree_predicated(encoder, shape, bufs, parents, None)
}

/// Encode abort-predicated non-destructive speculative tree verification over `parents.len() <= 16` nodes
/// (`abort_flag != 0` skips all writes).
pub fn encode_gdp_step_tree_predicated(
    encoder: &Encoder<'_>,
    shape: GdpShape,
    bufs: GdpBuffers<'_>,
    parents: &[i32],
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if parents.is_empty() || parents.len() > MAX_GDP_TREE_NODES || parents.len() != shape.tokens {
        return Err(GpuError::Encode(format!(
            "gdp_step_tree requires 1..={MAX_GDP_TREE_NODES} parents matching shape.tokens ({})",
            shape.tokens
        )));
    }
    let snap = bufs
        .snap_states
        .ok_or_else(|| GpuError::Encode("gdp_step_tree requires snap_states buffer".into()))?;
    let snap_stride = shape.state_elems();
    check_buf_bytes(
        snap,
        parents.len() * snap_stride * size_of::<f32>(),
        "gdp_tree snap_states",
    )?;
    let abort_buf = if let Some(af) = abort_flag {
        check_buf_bytes(af, size_of::<u32>(), "gdp_step_tree abort_flag")?;
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let mut parent_arr = [-1i32; MAX_GDP_TREE_NODES];
    for (i, &par) in parents.iter().enumerate() {
        if par >= i as i32 || par < -1 {
            return Err(GpuError::Encode(format!(
                "gdp_step_tree parent[{i}] = {par} must be -1 or in 0..{i}"
            )));
        }
        parent_arr[i] = par;
    }
    let check_shape = GdpShape {
        snap_stride: 0,
        ..shape
    };
    validate_gdp_buffers(check_shape, bufs)?;

    let params = GdpTreeParams {
        num_heads: shape.num_heads as u32,
        dk: shape.dk as u32,
        dv: shape.dv as u32,
        num_householder: shape.num_householder as u32,
        num_nodes: parents.len() as u32,
        q_stride: shape.q_stride as u32,
        k_stride: shape.k_stride as u32,
        v_stride: shape.v_stride as u32,
        gate_stride: shape.gate_stride as u32,
        decay_stride: shape.decay_stride as u32,
        beta_stride: shape.beta_stride as u32,
        out_stride: shape.out_stride as u32,
        eps: shape.eps,
        snap_stride: snap_stride as u32,
        pad0: 0,
        pad1: 0,
        parent: parent_arr,
    };
    encoder.bind(0, bufs.q);
    encoder.bind(1, bufs.k);
    encoder.bind(2, bufs.v);
    encoder.bind(3, bufs.gate);
    encoder.bind(4, bufs.decay);
    encoder.bind(5, bufs.beta);
    encoder.bind(6, bufs.a_log);
    encoder.bind(7, bufs.dt_bias);
    encoder.bind(8, bufs.o_norm);
    encoder.bind(9, bufs.state);
    encoder.bind(10, snap);
    encoder.bind(11, bufs.output);
    encoder.set_bytes(12, params.as_bytes());
    encoder.bind(13, abort_buf);
    encoder.dispatch_threadgroups(GDP_STEP_TREE_F32_KERNEL, shape.num_heads, 1, 256)
}

/// Commit a snapshot slot (`snap_index`) from `snap_buf` into live `dst_buf` on GPU.
pub fn encode_gdp_commit_state(
    encoder: &Encoder<'_>,
    snap_buf: &Buffer,
    dst_buf: &Buffer,
    elem_count: usize,
    snap_stride: usize,
    snap_index: usize,
) -> Result<(), GpuError> {
    if elem_count == 0 || snap_stride < elem_count {
        return Err(GpuError::Encode(
            "gdp_commit_state requires non-zero elem_count <= snap_stride".into(),
        ));
    }
    check_buf_bytes(
        snap_buf,
        (snap_index * snap_stride + elem_count) * size_of::<f32>(),
        "gdp_commit snap_buf",
    )?;
    check_buf_bytes(dst_buf, elem_count * size_of::<f32>(), "gdp_commit dst_buf")?;
    let params = GdpCommitParams {
        elem_count: elem_count as u32,
        snap_stride: snap_stride as u32,
        snap_index: snap_index as u32,
        pad0: 0,
    };
    encoder.bind(0, snap_buf);
    encoder.bind(1, dst_buf);
    encoder.set_bytes(2, params.as_bytes());
    let groups = elem_count.div_ceil(256);
    encoder.dispatch_threadgroups(GDP_COMMIT_STATE_F32_KERNEL, groups, 1, 256)
}

/// Exact FP64 CPU reference for causal depthwise `conv1d + SiLU`.
pub fn gdp_conv1d_silu_reference_f64(
    input: &[f64],
    weight: &[f64],
    history: &mut [f64],
    channels: usize,
    tokens: usize,
    kernel_size: usize,
) -> Vec<f64> {
    let past = kernel_size - 1;
    let mut out = vec![0.0_f64; tokens * channels];
    for t in 0..tokens {
        for c in 0..channels {
            let x = input[t * channels + c];
            let w = &weight[c * kernel_size..(c + 1) * kernel_size];
            let h = &mut history[c * past..(c + 1) * past];
            let mut y = x * w[past];
            for k in 0..past {
                y += h[k] * w[k];
            }
            if past > 0 {
                h.copy_within(1.., 0);
                h[past - 1] = x;
            }
            out[t * channels + c] = y / (1.0 + (-y).exp());
        }
    }
    out
}

/// Exact FP64 CPU reference for Rank-`H` Gated DeltaProduct (`state` mutated in place).
#[allow(clippy::too_many_arguments)]
pub fn gdp_step_reference_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    gate: &[f64],
    decay: &[f64],
    beta: &[f64],
    a_log: &[f64],
    dt_bias: &[f64],
    o_norm: &[f64],
    state: &mut [f64],
    num_heads: usize,
    dk: usize,
    dv: usize,
    num_householder: usize,
    tokens: usize,
    eps: f64,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; tokens * num_heads * dv];
    for t in 0..tokens {
        for head in 0..num_heads {
            let dt = decay[t * num_heads + head] + dt_bias[head];
            let softplus = dt.max(0.0) + (-dt.abs()).exp().ln_1p();
            let g_t = (-a_log[head].exp() * softplus).exp();
            let s_base = head * dv * dk;
            for s in &mut state[s_base..s_base + dv * dk] {
                *s *= g_t;
            }
            for h in 0..num_householder {
                let k_off = (t * num_heads * num_householder + head * num_householder + h) * dk;
                let v_off = (t * num_heads * num_householder + head * num_householder + h) * dv;
                let b_logit = beta[t * num_heads * num_householder + head * num_householder + h];
                let b = 1.0 / (1.0 + (-b_logit).exp());
                let kn2: f64 = k[k_off..k_off + dk].iter().map(|x| x * x).sum();
                let inv_k = (kn2 + 1e-6).sqrt().recip();
                for vi in 0..dv {
                    let row = &mut state[s_base + vi * dk..s_base + (vi + 1) * dk];
                    let pred: f64 = row
                        .iter()
                        .zip(&k[k_off..k_off + dk])
                        .map(|(&s, &kv)| s * kv * inv_k)
                        .sum();
                    let delta = b * (v[v_off + vi] - pred);
                    for (s, &kv) in row.iter_mut().zip(&k[k_off..k_off + dk]) {
                        *s += delta * (kv * inv_k);
                    }
                }
            }
            let q_off = (t * num_heads + head) * dk;
            let qn2: f64 = q[q_off..q_off + dk].iter().map(|x| x * x).sum();
            let q_scale = ((qn2 + 1e-6) * dk as f64).sqrt().recip();
            let g_off = (t * num_heads + head) * dv;
            let mut gated = vec![0.0_f64; dv];
            for vi in 0..dv {
                let row = &state[s_base + vi * dk..s_base + (vi + 1) * dk];
                let y: f64 = row
                    .iter()
                    .zip(&q[q_off..q_off + dk])
                    .map(|(&s, &qv)| s * qv)
                    .sum::<f64>()
                    * q_scale;
                let gv = gate[g_off + vi];
                gated[vi] = y * (gv / (1.0 + (-gv).exp()));
            }
            let mean_sq = gated.iter().map(|x| x * x).sum::<f64>() / dv as f64;
            let inv_y = (mean_sq + eps).sqrt().recip();
            for vi in 0..dv {
                out[(t * num_heads + head) * dv + vi] = gated[vi] * inv_y * o_norm[head * dv + vi];
            }
        }
    }
    out
}

#[cfg(test)]
mod h1_predicated_tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn gdp_predicated_kernels_skip_all_state_mutations_when_abort_nonzero() {
        let Ok(dev) = Device::open(GDP_KERNELS) else {
            return;
        };
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let abort_on = dev.buffer_from_bytes(&7u32.to_le_bytes()).unwrap();

        let channels = 32usize;
        let kernel_size = 4usize;
        let conv_in = dev
            .buffer_from_bytes(&to_bytes(&vec![1.5f32; channels]))
            .unwrap();
        let conv_w = dev
            .buffer_from_bytes(&to_bytes(&vec![0.5f32; channels * kernel_size]))
            .unwrap();
        let hist_init = vec![2.25f32; (kernel_size - 1) * channels];
        let conv_hist = dev.buffer_from_bytes(&to_bytes(&hist_init)).unwrap();
        let conv_out_init = vec![-9.5f32; channels];
        let conv_out = dev.buffer_from_bytes(&to_bytes(&conv_out_init)).unwrap();

        let num_heads = 2usize;
        let dk = 32usize;
        let dv = 32usize;
        let hh = 2usize;
        let shape = GdpShape::contiguous(num_heads, dk, dv, hh, 1, 1e-5).unwrap();
        let q = dev
            .buffer_from_bytes(&to_bytes(&vec![0.25f32; num_heads * dk]))
            .unwrap();
        let k = dev
            .buffer_from_bytes(&to_bytes(&vec![0.35f32; num_heads * hh * dk]))
            .unwrap();
        let v = dev
            .buffer_from_bytes(&to_bytes(&vec![0.45f32; num_heads * hh * dv]))
            .unwrap();
        let gate = dev
            .buffer_from_bytes(&to_bytes(&vec![0.1f32; num_heads * dv]))
            .unwrap();
        let decay = dev
            .buffer_from_bytes(&to_bytes(&vec![0.2f32; num_heads]))
            .unwrap();
        let beta = dev
            .buffer_from_bytes(&to_bytes(&vec![0.3f32; num_heads * hh]))
            .unwrap();
        let a_log = dev
            .buffer_from_bytes(&to_bytes(&vec![-1.0f32; num_heads]))
            .unwrap();
        let dt_bias = dev
            .buffer_from_bytes(&to_bytes(&vec![0.0f32; num_heads]))
            .unwrap();
        let o_norm = dev
            .buffer_from_bytes(&to_bytes(&vec![1.0f32; num_heads * dv]))
            .unwrap();

        let state_init = vec![3.125f32; num_heads * dv * dk];
        let state = dev.buffer_from_bytes(&to_bytes(&state_init)).unwrap();
        let out_init = vec![-4.5f32; num_heads * dv];
        let out = dev.buffer_from_bytes(&to_bytes(&out_init)).unwrap();
        let snap_init = vec![5.5f32; num_heads * dv * dk];
        let snap = dev.buffer_from_bytes(&to_bytes(&snap_init)).unwrap();

        let enc = dev.encode().unwrap();
        let conv_shape = GdpConv1dShape::contiguous(channels, 1, kernel_size).unwrap();
        encode_gdp_conv1d_silu_predicated(
            &enc,
            conv_shape,
            &conv_in,
            &conv_w,
            &conv_hist,
            &conv_out,
            None,
            Some(&abort_on),
        )
        .unwrap();
        encode_gdp_step_predicated(
            &enc,
            shape,
            GdpBuffers {
                q: &q,
                k: &k,
                v: &v,
                gate: &gate,
                decay: &decay,
                beta: &beta,
                a_log: &a_log,
                dt_bias: &dt_bias,
                o_norm: &o_norm,
                state: &state,
                output: &out,
                snap_states: None,
            },
            Some(&abort_on),
        )
        .unwrap();
        encode_gdp_step_tree_predicated(
            &enc,
            GdpShape::contiguous(num_heads, dk, dv, hh, 1, 1e-5).unwrap(),
            GdpBuffers {
                q: &q,
                k: &k,
                v: &v,
                gate: &gate,
                decay: &decay,
                beta: &beta,
                a_log: &a_log,
                dt_bias: &dt_bias,
                o_norm: &o_norm,
                state: &state,
                output: &out,
                snap_states: Some(&snap),
            },
            &[-1i32],
            Some(&abort_on),
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(conv_hist.read_f32().unwrap(), hist_init);
        assert_eq!(conv_out.read_f32().unwrap(), conv_out_init);
        assert_eq!(state.read_f32().unwrap(), state_init);
        assert_eq!(out.read_f32().unwrap(), out_init);
        assert_eq!(snap.read_f32().unwrap(), snap_init);
    }
}
