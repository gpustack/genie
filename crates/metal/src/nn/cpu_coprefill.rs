//! Hardware-self-calibrated Apple AMX (`Accelerate` `cblas_sgemm`) CPU
//! co-prefill for wide `Q4G64` feed-forward layers on non-TensorOps devices.
//!
//! On high-core-CPU, non-TensorOps Apple Silicon (such as Apple M2 Ultra with
//! 76 GPU cores and 24 CPU cores / 4 AMX clusters), wide prefill blocks
//! (`rows >= 768`) are compute-bound on the GPU's `simdgroup_matrix` units
//! while the CPU sits completely idle. Splitting `~10-12.5%` of each MLP's
//! rows onto the CPU via macOS `Accelerate` FP32 `cblas_sgemm` (NEVER `BNNS`,
//! which can SIGSEGV on BF16 slices) lets CPU AMX execute the head row slice
//! `[0..rows_cpu]` concurrently with the GPU executing `[rows_cpu..rows]`,
//! synchronized once per layer with a hardware `MTLSharedEvent`.
//!
//! Because layer weights are immutable, the CPU pre-dequantizes layer `L`'s
//! `gate`, `up`, and `down` Q4G64 weights into FP32 via parallel NEON + GCD
//! (`dispatch_apply_f`) *during* layer `L`'s GPU attention/GDN phase, hiding
//! weight dequantization completely off the critical path.

use std::cell::RefCell;
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mtl::prelude::{ProtocolObject, Retained};
use mtl::MTLSharedEvent;
use serde::{Deserialize, Serialize};

use crate::cache::resolve_cache_root;
use crate::identity::sha256_hex;
use crate::metallib::{KERNEL_METALLIB, TENSOR_METALLIB};
use crate::os::os_build;

use super::{
    encode_mma_f32_to_f16, encode_q4_matmul_mma_half_wide_tiled_f16, Buffer, Device, Encoder,
    GpuError, HalfMmaMatmulShape, Q4_GROUP, Q4_HALF_MMA_OUT_PER_GROUP, Q4_HALF_MMA_WIDE_TILE,
};

/// Environment override controlling Apple AMX CPU co-prefill:
/// - `0` / `off` / `false`: force disabled
/// - `1` / `on` / `auto` (or unset): hardware self-calibrated fraction
/// - `<frac>` in `(0.0, 0.5)`: explicit CPU row fraction (e.g., `0.125`)
pub const CPU_COPREFILL_ENV: &str = "GENIE_CPU_COPREFILL";

/// Minimum prefill block rows where CPU AMX co-prefill beats pure GPU.
/// Measured on Apple M2 Ultra: `M = 512` and `M = 932` (`prefill_512`) are
/// fastest on pure GPU (`323.4 tok/s`), while `M >= 1024` (`prefill_2048`)
/// gains cleanly from concurrent AMX row-splitting.
pub const CPU_COPREFILL_MIN_ROWS: usize = 1024;

/// Minimum remaining UMA headroom required after allocating the reusable FP32
/// CPU co-prefill weight workspace (`4 GiB`).
pub const CPU_COPREFILL_MIN_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Minimum logical CPU cores required before self-calibrating CPU co-prefill.
const CPU_COPREFILL_MIN_CORES: usize = 8;

/// Maximum explicit or calibrated CPU row fraction.
const CPU_COPREFILL_MAX_FRAC: f64 = 0.5;

/// Schema version tag for cached self-calibration profiles.
const CALIBRATION_CACHE_TAG: &str = "cpu-coprefill-v2";

/// Required wall-time improvement over pure GPU (`2%`) before auto-enabling.
const CALIBRATION_MIN_GAIN: f64 = 0.02;

/// Maximum wait time for a GPU->CPU shared event before reporting a fault.
const EVENT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;
const QOS_CLASS_USER_INTERACTIVE: isize = 0x21;

extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn vvexpf(out: *mut f32, input: *const f32, count: *const i32);
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void, usize),
    );
}

/// Parsed value of [`CPU_COPREFILL_ENV`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CpuCoprefillOverride {
    /// Explicitly disabled (`0`, `off`, `false`).
    Off,
    /// Self-calibrate automatically (unset, `1`, `on`, `auto`).
    Auto,
    /// Fixed CPU row fraction in `(0.0, 0.5)`.
    Fixed(f64),
}

/// Parse [`CPU_COPREFILL_ENV`] value into a [`CpuCoprefillOverride`].
pub fn parse_cpu_coprefill_override(raw: Option<&str>) -> CpuCoprefillOverride {
    let Some(raw) = raw else {
        return CpuCoprefillOverride::Auto;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return CpuCoprefillOverride::Auto;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" | "disable" | "disabled" => CpuCoprefillOverride::Off,
        "1" | "on" | "true" | "yes" | "auto" => CpuCoprefillOverride::Auto,
        _ => match trimmed.parse::<f64>() {
            Ok(frac) if frac.is_finite() && frac > 0.0 && frac < CPU_COPREFILL_MAX_FRAC => {
                CpuCoprefillOverride::Fixed(frac)
            }
            _ => CpuCoprefillOverride::Off,
        },
    }
}

/// Read [`CPU_COPREFILL_ENV`] from the current process environment.
pub fn env_cpu_coprefill_override() -> CpuCoprefillOverride {
    let raw = std::env::var(CPU_COPREFILL_ENV).ok();
    parse_cpu_coprefill_override(raw.as_deref())
}

/// Compute the head row slice handed to CPU AMX so the remaining GPU row count
/// lands on an exact multiple of `Q4_HALF_MMA_WIDE_TILE` (`64`), dropping full
/// GPU row tiles without leaving an expensive partial tail tile.
pub fn compute_cpu_rows(rows: usize, frac: f64) -> usize {
    if rows < CPU_COPREFILL_MIN_ROWS
        || !frac.is_finite()
        || frac <= 0.0
        || frac >= CPU_COPREFILL_MAX_FRAC
    {
        return 0;
    }
    let tile = Q4_HALF_MMA_WIDE_TILE;
    let target_gpu = ((rows as f64) * (1.0 - frac)).round() as usize;
    // Pick the nearest tile-aligned GPU row count >= target_gpu so CPU never
    // exceeds its calibrated budget while still eliminating any partial tail tile.
    let gpu_up = target_gpu.div_ceil(tile) * tile;
    let gpu_down = (target_gpu / tile) * tile;
    let max_cpu = (((rows as f64) * (frac + 0.035)).ceil() as usize).min(rows / 2);
    let gpu_rows = if gpu_down > 0 && rows.saturating_sub(gpu_down) <= max_cpu {
        gpu_down
    } else if gpu_up < rows && rows.saturating_sub(gpu_up) >= 32 {
        gpu_up
    } else {
        return 0;
    };
    let cpu_rows = rows.saturating_sub(gpu_rows);
    if cpu_rows < 32 || cpu_rows >= rows {
        0
    } else {
        cpu_rows
    }
}

/// Persisted self-calibration result for Apple AMX CPU co-prefill.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuCoprefillProfile {
    pub tag: String,
    pub fingerprint: String,
    pub cpu_cores: usize,
    pub pure_gpu_ms: f64,
    pub best_wall_ms: f64,
    pub recommended_frac: f64,
    #[serde(skip)]
    pub from_cache: bool,
}

fn cache_file_path(fingerprint: &str) -> Option<PathBuf> {
    let root = resolve_cache_root().ok()?;
    Some(
        root.join("cpu_coprefill")
            .join(format!("{fingerprint}.json")),
    )
}

fn load_cached_profile(path: &PathBuf, fingerprint: &str) -> Option<CpuCoprefillProfile> {
    let raw = fs::read_to_string(path).ok()?;
    let mut profile: CpuCoprefillProfile = serde_json::from_str(&raw).ok()?;
    if profile.tag != CALIBRATION_CACHE_TAG || profile.fingerprint != fingerprint {
        return None;
    }
    if !(profile.recommended_frac.is_finite()
        && profile.recommended_frac >= 0.0
        && profile.recommended_frac < CPU_COPREFILL_MAX_FRAC)
    {
        return None;
    }
    profile.from_cache = true;
    Some(profile)
}

fn save_cached_profile(path: &PathBuf, profile: &CpuCoprefillProfile) {
    let Some(parent) = path.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let Ok(payload) = serde_json::to_string_pretty(profile) else {
        return;
    };
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if fs::write(&tmp, payload).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

struct DequantCtx {
    packed: *const u8,
    scales: *const u16,
    biases: *const u16,
    dst: *mut f32,
    out_features: usize,
    in_features: usize,
    rows_per_chunk: usize,
}

extern "C" fn dequant_chunk_worker(raw_ctx: *mut c_void, chunk_idx: usize) {
    // SAFETY: `raw_ctx` points to a stack-pinned `DequantCtx` that outlives
    // `dispatch_apply_f`, and each chunk writes a disjoint `[r0..r1)` row slice
    // of `dst` validated before dispatch.
    unsafe {
        let ctx = &*(raw_ctx as *const DequantCtx);
        let r0 = chunk_idx * ctx.rows_per_chunk;
        if r0 >= ctx.out_features {
            return;
        }
        let r1 = (r0 + ctx.rows_per_chunk).min(ctx.out_features);
        let bytes_per_row = ctx.in_features / 2;
        let groups_per_row = ctx.in_features / Q4_GROUP;

        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{
                vandq_u8, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u8, vfmaq_f32, vget_high_u16,
                vget_high_u8, vget_low_u16, vget_low_u8, vld1q_u8, vmovl_u16, vmovl_u8, vshrq_n_u8,
                vst1q_f32, vzip1q_u8, vzip2q_u8,
            };
            let mask0f = vdupq_n_u8(0x0f);
            for r in r0..r1 {
                let wp = ctx.packed.add(r * bytes_per_row);
                let sp = ctx.scales.add(r * groups_per_row);
                let bp = ctx.biases.add(r * groups_per_row);
                let out = ctx.dst.add(r * ctx.in_features);
                for g in 0..groups_per_row {
                    let vs = vdupq_n_f32(bf16_to_f32(*sp.add(g)));
                    let vb = vdupq_n_f32(bf16_to_f32(*bp.add(g)));
                    let gw = wp.add(g * 32);
                    let go = out.add(g * 64);
                    for half in 0..2 {
                        let bytes = vld1q_u8(gw.add(half * 16));
                        let lo = vandq_u8(bytes, mask0f);
                        let hi = vshrq_n_u8::<4>(bytes);
                        let nibs0 = vzip1q_u8(lo, hi);
                        let nibs1 = vzip2q_u8(lo, hi);

                        let u16_0 = vmovl_u8(vget_low_u8(nibs0));
                        let u16_1 = vmovl_u8(vget_high_u8(nibs0));
                        let u16_2 = vmovl_u8(vget_low_u8(nibs1));
                        let u16_3 = vmovl_u8(vget_high_u8(nibs1));

                        let ho = go.add(half * 32);
                        vst1q_f32(
                            ho,
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0))), vs),
                        );
                        vst1q_f32(
                            ho.add(4),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_0))), vs),
                        );
                        vst1q_f32(
                            ho.add(8),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1))), vs),
                        );
                        vst1q_f32(
                            ho.add(12),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_1))), vs),
                        );
                        vst1q_f32(
                            ho.add(16),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_2))), vs),
                        );
                        vst1q_f32(
                            ho.add(20),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_2))), vs),
                        );
                        vst1q_f32(
                            ho.add(24),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_3))), vs),
                        );
                        vst1q_f32(
                            ho.add(28),
                            vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_3))), vs),
                        );
                    }
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for r in r0..r1 {
                let wp = ctx.packed.add(r * bytes_per_row);
                let sp = ctx.scales.add(r * groups_per_row);
                let bp = ctx.biases.add(r * groups_per_row);
                let out = ctx.dst.add(r * ctx.in_features);
                for g in 0..groups_per_row {
                    let s = bf16_to_f32(*sp.add(g));
                    let b = bf16_to_f32(*bp.add(g));
                    let gw = wp.add(g * 32);
                    let go = out.add(g * 64);
                    for byte_idx in 0..32 {
                        let byte = *gw.add(byte_idx);
                        *go.add(byte_idx * 2) = f32::from(byte & 0x0f).mul_add(s, b);
                        *go.add(byte_idx * 2 + 1) = f32::from(byte >> 4).mul_add(s, b);
                    }
                }
            }
        }
    }
}

/// Dequantize a `Q4G64` matrix `[out_features, in_features]` into row-major FP32
/// using parallel GCD + ARM64 NEON.
pub fn dequant_q4g64_to_f32_parallel(
    packed: &[u8],
    scales: &[u16],
    biases: &[u16],
    dst: &mut [f32],
    out_features: usize,
    in_features: usize,
) -> Result<(), GpuError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(
            "dequant_q4g64_to_f32_parallel requires non-zero Q4-group-aligned dimensions".into(),
        ));
    }
    let need_packed = out_features
        .checked_mul(in_features / 2)
        .ok_or_else(|| GpuError::Encode("dequant packed size overflow".into()))?;
    let need_groups = out_features
        .checked_mul(in_features / Q4_GROUP)
        .ok_or_else(|| GpuError::Encode("dequant group size overflow".into()))?;
    let need_dst = out_features
        .checked_mul(in_features)
        .ok_or_else(|| GpuError::Encode("dequant dst size overflow".into()))?;
    if packed.len() < need_packed
        || scales.len() < need_groups
        || biases.len() < need_groups
        || dst.len() < need_dst
    {
        return Err(GpuError::Encode(
            "dequant_q4g64_to_f32_parallel slice shorter than matrix dimensions".into(),
        ));
    }
    let chunks = 16usize.min(out_features);
    let rows_per_chunk = out_features.div_ceil(chunks);
    let mut ctx = DequantCtx {
        packed: packed.as_ptr(),
        scales: scales.as_ptr(),
        biases: biases.as_ptr(),
        dst: dst.as_mut_ptr(),
        out_features,
        in_features,
        rows_per_chunk,
    };
    // SAFETY: `ctx` lives on the stack until `dispatch_apply_f` returns;
    // slices were bounds-checked above.
    unsafe {
        let queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(
            chunks,
            queue,
            (&mut ctx as *mut DequantCtx).cast::<c_void>(),
            dequant_chunk_worker,
        );
    }
    Ok(())
}

struct SwiGluPairCtx {
    gate: *const f32,
    up: *const f32,
    act: *mut f32,
    rows: usize,
    intermediate: usize,
    rows_per_chunk: usize,
}

extern "C" fn swiglu_pair_chunk_worker(raw_ctx: *mut c_void, chunk_idx: usize) {
    // SAFETY: `raw_ctx` points to a stack-pinned `SwiGluPairCtx` alive across
    // `dispatch_apply_f`, and each chunk writes a disjoint `[r0..r1)` row slice.
    unsafe {
        let ctx = &*(raw_ctx as *const SwiGluPairCtx);
        let r0 = chunk_idx * ctx.rows_per_chunk;
        if r0 >= ctx.rows {
            return;
        }
        let r1 = (r0 + ctx.rows_per_chunk).min(ctx.rows);
        let inter = ctx.intermediate;
        let mut tmp = [0.0f32; 1024];
        for r in r0..r1 {
            let g_ptr = ctx.gate.add(r * inter);
            let u_ptr = ctx.up.add(r * inter);
            let a_ptr = ctx.act.add(r * inter);
            let mut off = 0usize;
            while off < inter {
                let n = (inter - off).min(tmp.len());
                for (j, slot) in tmp[..n].iter_mut().enumerate() {
                    *slot = -*g_ptr.add(off + j);
                }
                let count = n as i32;
                vvexpf(tmp.as_mut_ptr(), tmp.as_ptr(), &count);
                for (j, &exp_neg_g) in tmp[..n].iter().enumerate() {
                    let g = *g_ptr.add(off + j);
                    let u = *u_ptr.add(off + j);
                    *a_ptr.add(off + j) = (g / (1.0 + exp_neg_g)) * u;
                }
                off += n;
            }
        }
    }
}

/// Compute `act[i] = silu(gate[i]) * up[i]` in parallel using Accelerate `vvexpf` + GCD.
pub fn swiglu_f32_parallel(
    gate: &[f32],
    up: &[f32],
    act: &mut [f32],
    rows: usize,
    intermediate: usize,
) -> Result<(), GpuError> {
    let need = rows
        .checked_mul(intermediate)
        .ok_or_else(|| GpuError::Encode("swiglu_f32 size overflow".into()))?;
    if gate.len() < need || up.len() < need || act.len() < need {
        return Err(GpuError::Encode(
            "swiglu_f32_parallel buffer shorter than required".into(),
        ));
    }
    let chunks = 16usize.min(rows.max(1));
    let rows_per_chunk = rows.div_ceil(chunks);
    let mut ctx = SwiGluPairCtx {
        gate: gate.as_ptr(),
        up: up.as_ptr(),
        act: act.as_mut_ptr(),
        rows,
        intermediate,
        rows_per_chunk,
    };
    // SAFETY: `ctx` outlives `dispatch_apply_f` and slices were bounds-checked.
    unsafe {
        let queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(
            chunks,
            queue,
            (&mut ctx as *mut SwiGluPairCtx).cast::<c_void>(),
            swiglu_pair_chunk_worker,
        );
    }
    Ok(())
}

/// Safe checked wrapper around macOS Accelerate FP32 `cblas_sgemm`:
/// `C[m, n] = A[m, k] @ B[n, k]^T` (row-major).
#[allow(clippy::too_many_arguments)]
pub fn accelerate_sgemm_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) -> Result<(), GpuError> {
    let need_a = m
        .checked_mul(k)
        .ok_or_else(|| GpuError::Encode("sgemm A overflow".into()))?;
    let need_b = n
        .checked_mul(k)
        .ok_or_else(|| GpuError::Encode("sgemm B overflow".into()))?;
    let need_c = m
        .checked_mul(n)
        .ok_or_else(|| GpuError::Encode("sgemm C overflow".into()))?;
    if a.len() < need_a || b.len() < need_b || c.len() < need_c {
        return Err(GpuError::Encode(
            "accelerate_sgemm_nt slice shorter than matrix dimensions".into(),
        ));
    }
    let m_i32 = i32::try_from(m).map_err(|_| GpuError::Encode("sgemm M exceeds i32".into()))?;
    let n_i32 = i32::try_from(n).map_err(|_| GpuError::Encode("sgemm N exceeds i32".into()))?;
    let k_i32 = i32::try_from(k).map_err(|_| GpuError::Encode("sgemm K exceeds i32".into()))?;
    // SAFETY: all dimensions fit `i32` and all three slices were bounds-checked.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            m_i32,
            n_i32,
            k_i32,
            1.0,
            a.as_ptr(),
            k_i32,
            b.as_ptr(),
            k_i32,
            0.0,
            c.as_mut_ptr(),
            n_i32,
        );
    }
    Ok(())
}

/// Reusable host FP32 workspace for CPU AMX FFN co-prefill.
///
/// Reusing a single `hidden * intermediate` FP32 weight buffer (`~340 MiB` for
/// 27B) across `gate -> up -> down` cuts peak RSS overhead by 3x (`+0.35 GiB`
/// instead of `+1.05 GiB`) and reduces DRAM write contention during GPU
/// Attention/GDN.
#[derive(Default)]
struct CpuFfnWorkspace {
    w_buf: Vec<f32>,
    c_gate: Vec<f32>,
    c_up: Vec<f32>,
    act: Vec<f32>,
}

impl CpuFfnWorkspace {
    fn required_bytes(max_cpu_rows: usize, hidden: usize, intermediate: usize) -> Option<usize> {
        let w_buf = intermediate.checked_mul(hidden)?;
        let c_acts = max_cpu_rows.checked_mul(intermediate)?.checked_mul(3)?;
        w_buf
            .checked_add(c_acts)?
            .checked_mul(std::mem::size_of::<f32>())
    }

    fn ensure_capacity(
        &mut self,
        rows_cpu: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<(), GpuError> {
        let need_w = intermediate
            .checked_mul(hidden)
            .ok_or_else(|| GpuError::Encode("cpu_coprefill w_buf overflow".into()))?;
        let need_act = rows_cpu
            .checked_mul(intermediate)
            .ok_or_else(|| GpuError::Encode("cpu_coprefill act overflow".into()))?;
        if self.w_buf.len() < need_w {
            self.w_buf.resize(need_w, 0.0);
        }
        if self.c_gate.len() < need_act {
            self.c_gate.resize(need_act, 0.0);
        }
        if self.c_up.len() < need_act {
            self.c_up.resize(need_act, 0.0);
        }
        if self.act.len() < need_act {
            self.act.resize(need_act, 0.0);
        }
        Ok(())
    }
}

/// One layer's recorded CPU AMX FFN slice synchronized by a shared event.
struct CpuFfnJob {
    normed: Buffer,
    projected: Buffer,
    gate: [Buffer; 3],
    up: [Buffer; 3],
    down: [Buffer; 3],
    rows_cpu: usize,
    hidden: usize,
    intermediate: usize,
    wait_value: u64,
    signal_value: u64,
}

/// Active per-block shared-event state owned strictly on the stack of one
/// prefill forward. Dropping it before completion automatically releases the
/// event (`u64::MAX`) so the GPU can never deadlock on an encode error.
pub struct CpuFfnBlock {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    jobs: RefCell<Vec<CpuFfnJob>>,
    completed: RefCell<bool>,
}

impl CpuFfnBlock {
    /// Start a new CPU+GPU co-prefill block with a fresh shared event.
    pub fn new(device: &Device) -> Result<Self, GpuError> {
        let event = device.new_shared_event()?;
        Ok(Self {
            event,
            jobs: RefCell::new(Vec::with_capacity(64)),
            completed: RefCell::new(false),
        })
    }

    /// Record one MLP layer's head-row CPU job and encode the GPU->CPU shared
    /// event signal (committing the preceding Attention/GDN + RMSNorm work).
    #[allow(clippy::too_many_arguments)]
    pub fn record_and_signal(
        &self,
        encoder: &Encoder<'_>,
        normed: &Buffer,
        projected: &Buffer,
        gate: [&Buffer; 3],
        up: [&Buffer; 3],
        down: [&Buffer; 3],
        rows_cpu: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<(), GpuError> {
        validate_q4_weight_buffers(intermediate, hidden, gate)?;
        validate_q4_weight_buffers(intermediate, hidden, up)?;
        validate_q4_weight_buffers(hidden, intermediate, down)?;
        let need_io = rows_cpu
            .checked_mul(hidden)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| GpuError::Encode("cpu_coprefill io size overflow".into()))?;
        if normed.len() < need_io || projected.len() < need_io {
            return Err(GpuError::Encode(
                "cpu_coprefill normed/projected buffer shorter than CPU row slice".into(),
            ));
        }
        let mut jobs = self.jobs.borrow_mut();
        let idx = jobs.len() as u64;
        let wait_value = idx * 2 + 1;
        let signal_value = idx * 2 + 2;
        encoder.signal_event(&self.event, wait_value)?;
        jobs.push(CpuFfnJob {
            normed: normed.clone(),
            projected: projected.clone(),
            gate: [gate[0].clone(), gate[1].clone(), gate[2].clone()],
            up: [up[0].clone(), up[1].clone(), up[2].clone()],
            down: [down[0].clone(), down[1].clone(), down[2].clone()],
            rows_cpu,
            hidden,
            intermediate,
            wait_value,
            signal_value,
        });
        Ok(())
    }

    /// Encode the inline GPU wait for the most recently recorded CPU FFN job.
    pub fn encode_wait(&self, encoder: &Encoder<'_>) -> Result<(), GpuError> {
        let signal_value = self
            .jobs
            .borrow()
            .last()
            .map(|job| job.signal_value)
            .ok_or_else(|| GpuError::Encode("cpu_coprefill wait without recorded job".into()))?;
        encoder.wait_event(&self.event, signal_value)
    }

    fn release_on_abort(&self) {
        if !*self.completed.borrow() {
            self.event.set_signaled_value(u64::MAX);
        }
    }
}

impl Drop for CpuFfnBlock {
    fn drop(&mut self) {
        self.release_on_abort();
    }
}

fn validate_q4_weight_buffers(
    out_features: usize,
    in_features: usize,
    weight: [&Buffer; 3],
) -> Result<(), GpuError> {
    if out_features == 0
        || in_features == 0
        || !out_features.is_multiple_of(Q4_HALF_MMA_OUT_PER_GROUP)
        || !in_features.is_multiple_of(Q4_GROUP)
    {
        return Err(GpuError::Encode(format!(
            "cpu_coprefill requires 64-aligned (out, in), got ({out_features}, {in_features})"
        )));
    }
    let need_packed = out_features
        .checked_mul(in_features / 2)
        .ok_or_else(|| GpuError::Encode("cpu_coprefill packed size overflow".into()))?;
    let need_sb = out_features
        .checked_mul(in_features / Q4_GROUP)
        .and_then(|v| v.checked_mul(std::mem::size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("cpu_coprefill scale/bias size overflow".into()))?;
    if weight[0].len() < need_packed
        || weight[1].len() < need_sb
        || weight[2].len() < need_sb
        || !weight[1].span.start().is_multiple_of(2)
        || !weight[2].span.start().is_multiple_of(2)
    {
        return Err(GpuError::Encode(
            "cpu_coprefill Q4 weight buffer length or alignment invalid".into(),
        ));
    }
    Ok(())
}

/// Process-lifetime coordinator for Apple AMX CPU co-prefill on one model.
pub struct CpuFfnCoordinator {
    frac: f64,
    workspace: Mutex<CpuFfnWorkspace>,
}

impl CpuFfnCoordinator {
    /// Create a coordinator if this device is eligible (`!supports_tensor_matmul`,
    /// `supports_tiled_wide_gemm`) and either `GENIE_CPU_COPREFILL` or hardware
    /// self-calibration selects a positive CPU row fraction.
    pub fn new(device: &Device) -> Option<Self> {
        if device.supports_tensor_matmul() || !device.supports_tiled_wide_gemm() {
            return None;
        }
        let frac = match env_cpu_coprefill_override() {
            CpuCoprefillOverride::Off => return None,
            CpuCoprefillOverride::Fixed(f) => f,
            CpuCoprefillOverride::Auto => {
                let profile = device.probe_cpu_coprefill().ok()?;
                if profile.recommended_frac <= 0.0 {
                    return None;
                }
                profile.recommended_frac
            }
        };
        Some(Self {
            frac,
            workspace: Mutex::new(CpuFfnWorkspace::default()),
        })
    }

    /// Configured or calibrated CPU row fraction.
    pub fn fraction(&self) -> f64 {
        self.frac
    }

    /// Number of head rows to assign to CPU AMX for a block of `rows` rows,
    /// returning `0` when below the minimum row threshold or when UMA headroom
    /// is too tight for safe FP32 co-execution.
    pub fn split_rows(
        &self,
        device: &Device,
        rows: usize,
        hidden: usize,
        intermediate: usize,
    ) -> usize {
        let cpu_rows = compute_cpu_rows(rows, self.frac);
        if cpu_rows == 0 {
            return 0;
        }
        let Some(needed_workspace) =
            CpuFfnWorkspace::required_bytes(cpu_rows, hidden, intermediate)
        else {
            return 0;
        };
        let headroom = device.uma_headroom_bytes();
        let workspace_allocated = self
            .workspace
            .lock()
            .map(|ws| {
                (ws.w_buf.capacity()
                    + ws.c_gate.capacity()
                    + ws.c_up.capacity()
                    + ws.act.capacity())
                    * std::mem::size_of::<f32>()
            })
            .unwrap_or(0);
        let additional = needed_workspace.saturating_sub(workspace_allocated) as u64;
        if headroom < additional.saturating_add(CPU_COPREFILL_MIN_HEADROOM_BYTES) {
            return 0;
        }
        cpu_rows
    }

    /// Execute all recorded CPU AMX FFN jobs for `block` concurrently with the
    /// deferred GPU command buffers.
    pub fn run_block(&self, block: &CpuFfnBlock) -> Result<(), GpuError> {
        let jobs = block.jobs.borrow();
        if jobs.is_empty() {
            *block.completed.borrow_mut() = true;
            return Ok(());
        }
        let mut ws_guard = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ws = &mut *ws_guard;
        for job in jobs.iter() {
            ws.ensure_capacity(job.rows_cpu, job.hidden, job.intermediate)?;
            let w_elems = job.intermediate * job.hidden;
            // 1. Pre-dequantize `gate` while GPU runs Attention / GDN for this
            //    layer, hiding its dequantization off the critical path.
            dequant_q4_buffer(
                &job.gate,
                &mut ws.w_buf[..w_elems],
                job.intermediate,
                job.hidden,
            )?;

            // 2. Wait for GPU RMSNorm (`normed`) to land in UMA shared memory.
            wait_shared_event(&block.event, job.wait_value)?;

            // 3. Execute `[0..rows_cpu]` FFN in FP32 via Accelerate `cblas_sgemm`
            //    + parallel `vvexpf` SwiGLU directly into `projected[0..rows_cpu]`,
            //    reusing the single `w_buf` across `gate -> up -> down`.
            let io_elems = job.rows_cpu * job.hidden;
            let act_elems = job.rows_cpu * job.intermediate;
            // SAFETY: `normed` is immutable once `event >= wait_value`; GPU only
            // reads `[rows_cpu..]` and writes `projected[rows_cpu..]`, which is
            // strictly disjoint from `[0..rows_cpu]`. Lengths were checked in
            // `record_and_signal`.
            let (normed_slice, projected_slice) = unsafe {
                let normed_ptr = job.normed.contents_ptr().cast::<f32>();
                let projected_ptr = job.projected.contents_ptr().cast::<f32>();
                (
                    std::slice::from_raw_parts(normed_ptr, io_elems),
                    std::slice::from_raw_parts_mut(projected_ptr, io_elems),
                )
            };
            accelerate_sgemm_nt(
                job.rows_cpu,
                job.intermediate,
                job.hidden,
                normed_slice,
                &ws.w_buf[..w_elems],
                &mut ws.c_gate[..act_elems],
            )?;
            dequant_q4_buffer(
                &job.up,
                &mut ws.w_buf[..w_elems],
                job.intermediate,
                job.hidden,
            )?;
            accelerate_sgemm_nt(
                job.rows_cpu,
                job.intermediate,
                job.hidden,
                normed_slice,
                &ws.w_buf[..w_elems],
                &mut ws.c_up[..act_elems],
            )?;
            swiglu_f32_parallel(
                &ws.c_gate[..act_elems],
                &ws.c_up[..act_elems],
                &mut ws.act[..act_elems],
                job.rows_cpu,
                job.intermediate,
            )?;
            dequant_q4_buffer(
                &job.down,
                &mut ws.w_buf[..w_elems],
                job.hidden,
                job.intermediate,
            )?;
            accelerate_sgemm_nt(
                job.rows_cpu,
                job.hidden,
                job.intermediate,
                &ws.act[..act_elems],
                &ws.w_buf[..w_elems],
                projected_slice,
            )?;

            // 4. Signal GPU inline wait so residual `add` consumes all rows.
            block.event.set_signaled_value(job.signal_value);
        }
        *block.completed.borrow_mut() = true;
        Ok(())
    }
}

fn dequant_q4_buffer(
    weight: &[Buffer; 3],
    dst: &mut [f32],
    out_features: usize,
    in_features: usize,
) -> Result<(), GpuError> {
    let packed_bytes = out_features * (in_features / 2);
    let sb_elems = out_features * (in_features / Q4_GROUP);
    // SAFETY: weight buffers are immutable `StorageModeShared` model weights
    // validated in `validate_q4_weight_buffers`.
    let (packed, scales, biases) = unsafe {
        (
            std::slice::from_raw_parts(weight[0].contents_ptr(), packed_bytes),
            std::slice::from_raw_parts(weight[1].contents_ptr().cast::<u16>(), sb_elems),
            std::slice::from_raw_parts(weight[2].contents_ptr().cast::<u16>(), sb_elems),
        )
    };
    dequant_q4g64_to_f32_parallel(packed, scales, biases, dst, out_features, in_features)
}

fn wait_shared_event(
    event: &ProtocolObject<dyn MTLSharedEvent>,
    target: u64,
) -> Result<(), GpuError> {
    let deadline = Instant::now() + EVENT_WAIT_TIMEOUT;
    let mut spins = 0u32;
    while event.signaled_value() < target {
        if spins < 256 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            if Instant::now() >= deadline {
                return Err(GpuError::Encode(format!(
                    "cpu_coprefill timed out waiting for GPU shared event {target} (got {})",
                    event.signaled_value()
                )));
            }
            std::thread::yield_now();
            spins = 0;
        }
    }
    Ok(())
}

impl Device {
    /// Stable hardware + OS + kernel-library fingerprint for the CPU co-prefill
    /// calibration cache.
    fn cpu_coprefill_fingerprint(&self, cpu_cores: usize) -> String {
        let gpu_name = self.identity.as_ref().map_or("unknown", |id| id.name());
        let gpu_family = self
            .identity
            .as_ref()
            .map_or("unknown", |id| id.family().name());
        let os = os_build().unwrap_or_else(|_| "unknown".to_string());
        let k_digest = sha256_hex(KERNEL_METALLIB);
        let t_digest = sha256_hex(TENSOR_METALLIB);
        let key = format!(
            "{CALIBRATION_CACHE_TAG}|{gpu_name}|{gpu_family}|cores={cpu_cores}|{os}|tensor={}|k={k_digest}|t={t_digest}",
            self.supports_tensor_matmul()
        );
        sha256_hex(key.as_bytes())
    }

    /// Run (or load from hardware-fingerprinted disk cache) a brief concurrent
    /// GPU+AMX FFN calibration probe on `(M = 1024, H = 5120, I = 17408)` to
    /// pick the optimal CPU row fraction (`0.0`, `0.0625`, or `0.125`).
    pub fn probe_cpu_coprefill(&self) -> Result<CpuCoprefillProfile, GpuError> {
        let cpu_cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let fingerprint = self.cpu_coprefill_fingerprint(cpu_cores);
        if self.supports_tensor_matmul()
            || !self.supports_tiled_wide_gemm()
            || cpu_cores < CPU_COPREFILL_MIN_CORES
        {
            return Ok(CpuCoprefillProfile {
                tag: CALIBRATION_CACHE_TAG.to_string(),
                fingerprint,
                cpu_cores,
                pure_gpu_ms: 0.0,
                best_wall_ms: 0.0,
                recommended_frac: 0.0,
                from_cache: false,
            });
        }
        let cache_path = cache_file_path(&fingerprint);
        if let Some(ref path) = cache_path {
            if let Some(cached) = load_cached_profile(path, &fingerprint) {
                return Ok(cached);
            }
        }
        const PROBE_M: usize = 1024;
        const PROBE_H: usize = 5120;
        const PROBE_I: usize = 17408;

        let headroom = self.uma_headroom_bytes();
        let ws_bytes = CpuFfnWorkspace::required_bytes(128, PROBE_H, PROBE_I).unwrap_or(usize::MAX);
        if headroom < (ws_bytes as u64).saturating_add(CPU_COPREFILL_MIN_HEADROOM_BYTES) {
            return Ok(CpuCoprefillProfile {
                tag: CALIBRATION_CACHE_TAG.to_string(),
                fingerprint,
                cpu_cores,
                pure_gpu_ms: 0.0,
                best_wall_ms: 0.0,
                recommended_frac: 0.0,
                from_cache: false,
            });
        }

        let normed = self.buffer(PROBE_M * PROBE_H * 4)?;
        let x_half = self.buffer(PROBE_M * PROBE_I * 2)?;
        let w_tiled = self.buffer(PROBE_I * PROBE_H * 2)?;
        let gate_out = self.buffer(PROBE_M * PROBE_I * 4)?;
        let up_out = self.buffer(PROBE_M * PROBE_I * 4)?;
        let proj = self.buffer(PROBE_M * PROBE_H * 4)?;
        let packed_gu = self.buffer(PROBE_I * (PROBE_H / 8) * 4)?;
        let scales_gu = self.buffer(PROBE_I * (PROBE_H / 64) * 2)?;
        let biases_gu = self.buffer(PROBE_I * (PROBE_H / 64) * 2)?;
        let packed_dn = self.buffer(PROBE_H * (PROBE_I / 8) * 4)?;
        let scales_dn = self.buffer(PROBE_H * (PROBE_I / 64) * 2)?;
        let biases_dn = self.buffer(PROBE_H * (PROBE_I / 64) * 2)?;

        let mut ws = CpuFfnWorkspace::default();
        ws.ensure_capacity(128, PROBE_H, PROBE_I)?;

        let measure_frac = |frac: f64, ws: &mut CpuFfnWorkspace| -> Result<f64, GpuError> {
            let cpu_rows = compute_cpu_rows(PROBE_M, frac);
            let gpu_rows = PROBE_M - cpu_rows;
            let run_once = |ws: &mut CpuFfnWorkspace| -> Result<f64, GpuError> {
                let start = Instant::now();
                let event = self.new_shared_event()?;
                let encoder = self.encode_plain()?;
                if cpu_rows > 0 {
                    encoder.signal_event(&event, 1)?;
                }
                let normed_gpu = normed.f32_rows(cpu_rows, gpu_rows, PROBE_H)?;
                let proj_gpu = proj.f32_rows(cpu_rows, gpu_rows, PROBE_H)?;
                encode_mma_f32_to_f16(&encoder, gpu_rows, PROBE_H, &normed_gpu, &x_half)?;
                let gu_shape = HalfMmaMatmulShape::new(gpu_rows, PROBE_I, PROBE_H)?;
                let dn_shape = HalfMmaMatmulShape::new(gpu_rows, PROBE_H, PROBE_I)?;
                encode_q4_matmul_mma_half_wide_tiled_f16(
                    &encoder, gu_shape, &x_half, &w_tiled, &packed_gu, &scales_gu, &biases_gu,
                    &gate_out,
                )?;
                encode_q4_matmul_mma_half_wide_tiled_f16(
                    &encoder, gu_shape, &x_half, &w_tiled, &packed_gu, &scales_gu, &biases_gu,
                    &up_out,
                )?;
                encode_q4_matmul_mma_half_wide_tiled_f16(
                    &encoder, dn_shape, &x_half, &w_tiled, &packed_dn, &scales_dn, &biases_dn,
                    &proj_gpu,
                )?;
                if cpu_rows > 0 {
                    encoder.wait_event(&event, 2)?;
                }
                let commit = encoder.finish_deferred()?;
                if cpu_rows > 0 {
                    wait_shared_event(&event, 1)?;
                    let io_elems = cpu_rows * PROBE_H;
                    let w_elems = PROBE_I * PROBE_H;
                    let act_elems = cpu_rows * PROBE_I;
                    // SAFETY: probe buffers are shared and sized above.
                    let (a_slice, c_slice) = unsafe {
                        (
                            std::slice::from_raw_parts(
                                normed.contents_ptr().cast::<f32>(),
                                io_elems,
                            ),
                            std::slice::from_raw_parts_mut(
                                proj.contents_ptr().cast::<f32>(),
                                io_elems,
                            ),
                        )
                    };
                    let gu_weight = [packed_gu.clone(), scales_gu.clone(), biases_gu.clone()];
                    let dn_weight = [packed_dn.clone(), scales_dn.clone(), biases_dn.clone()];
                    accelerate_sgemm_nt(
                        cpu_rows,
                        PROBE_I,
                        PROBE_H,
                        a_slice,
                        &ws.w_buf[..w_elems],
                        &mut ws.c_gate[..act_elems],
                    )?;
                    dequant_q4_buffer(&gu_weight, &mut ws.w_buf[..w_elems], PROBE_I, PROBE_H)?;
                    accelerate_sgemm_nt(
                        cpu_rows,
                        PROBE_I,
                        PROBE_H,
                        a_slice,
                        &ws.w_buf[..w_elems],
                        &mut ws.c_up[..act_elems],
                    )?;
                    swiglu_f32_parallel(
                        &ws.c_gate[..act_elems],
                        &ws.c_up[..act_elems],
                        &mut ws.act[..act_elems],
                        cpu_rows,
                        PROBE_I,
                    )?;
                    dequant_q4_buffer(&dn_weight, &mut ws.w_buf[..w_elems], PROBE_H, PROBE_I)?;
                    accelerate_sgemm_nt(
                        cpu_rows,
                        PROBE_H,
                        PROBE_I,
                        &ws.act[..act_elems],
                        &ws.w_buf[..w_elems],
                        c_slice,
                    )?;
                    event.set_signaled_value(2);
                }
                commit.wait()?;
                Ok(start.elapsed().as_secs_f64() * 1000.0)
            };
            let _ = run_once(ws)?;
            let mut samples = [0.0f64; 3];
            for slot in &mut samples {
                *slot = run_once(ws)?;
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            Ok(samples[1])
        };

        let pure_gpu_ms = measure_frac(0.0, &mut ws)?;
        let mut best_wall_ms = pure_gpu_ms;
        let mut best_frac = 0.0f64;
        for candidate in [0.0625f64, 0.125f64] {
            let wall_ms = measure_frac(candidate, &mut ws)?;
            if wall_ms < best_wall_ms {
                best_wall_ms = wall_ms;
                best_frac = candidate;
            }
        }
        let recommended_frac = if best_wall_ms <= pure_gpu_ms * (1.0 - CALIBRATION_MIN_GAIN) {
            best_frac
        } else {
            0.0
        };
        let profile = CpuCoprefillProfile {
            tag: CALIBRATION_CACHE_TAG.to_string(),
            fingerprint,
            cpu_cores,
            pure_gpu_ms,
            best_wall_ms,
            recommended_frac,
            from_cache: false,
        };
        if let Some(ref path) = cache_path {
            save_cached_profile(path, &profile);
        }
        Ok(profile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_override_handles_off_auto_fixed_and_invalid() {
        assert_eq!(
            parse_cpu_coprefill_override(None),
            CpuCoprefillOverride::Auto
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("1")),
            CpuCoprefillOverride::Auto
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("auto")),
            CpuCoprefillOverride::Auto
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("0")),
            CpuCoprefillOverride::Off
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("off")),
            CpuCoprefillOverride::Off
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("0.125")),
            CpuCoprefillOverride::Fixed(0.125)
        );
        // Out-of-range or garbage disables cleanly.
        assert_eq!(
            parse_cpu_coprefill_override(Some("-0.1")),
            CpuCoprefillOverride::Off
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("0.9")),
            CpuCoprefillOverride::Off
        );
        assert_eq!(
            parse_cpu_coprefill_override(Some("abc")),
            CpuCoprefillOverride::Off
        );
    }

    #[test]
    fn compute_cpu_rows_aligns_gpu_remainder_to_64_row_tiles() {
        assert_eq!(compute_cpu_rows(1024, 0.125), 128);
        assert_eq!(compute_cpu_rows(1024, 0.0625), 64);
        // Below minimum row threshold (`1024`) returns 0 so `prefill_512` stays pure GPU.
        assert_eq!(compute_cpu_rows(932, 0.125), 0);
        assert_eq!(compute_cpu_rows(512, 0.125), 0);
        assert_eq!(compute_cpu_rows(516, 0.125), 0);
        assert_eq!(compute_cpu_rows(1024, 0.0), 0);
    }

    #[test]
    fn dequant_and_accelerate_sgemm_swiglu_match_fp32_reference() {
        let m = 32usize;
        let h = 128usize;
        let inter = 192usize;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        let mut make_q4 = |out: usize, inp: usize| -> (Vec<u8>, Vec<u16>, Vec<u16>, Vec<f32>) {
            let packed: Vec<u8> = (0..out * (inp / 2))
                .map(|_| (next_u32() & 0xff) as u8)
                .collect();
            let scales: Vec<u16> = (0..out * (inp / 64))
                .map(|i| {
                    let v = 0.04f32 + ((i % 7) as f32) * 0.01;
                    (v.to_bits() >> 16) as u16
                })
                .collect();
            let biases: Vec<u16> = (0..out * (inp / 64))
                .map(|i| {
                    let v = -0.3f32 + ((i % 9) as f32) * 0.05;
                    (v.to_bits() >> 16) as u16
                })
                .collect();
            let mut ref_w = vec![0.0f32; out * inp];
            for r in 0..out {
                for g in 0..(inp / 64) {
                    let s = bf16_to_f32(scales[r * (inp / 64) + g]);
                    let b = bf16_to_f32(biases[r * (inp / 64) + g]);
                    for byte_idx in 0..32 {
                        let byte = packed[r * (inp / 2) + g * 32 + byte_idx];
                        ref_w[r * inp + g * 64 + byte_idx * 2] =
                            f32::from(byte & 0x0f).mul_add(s, b);
                        ref_w[r * inp + g * 64 + byte_idx * 2 + 1] =
                            f32::from(byte >> 4).mul_add(s, b);
                    }
                }
            }
            (packed, scales, biases, ref_w)
        };

        let (gp, gs, gb, ref_g) = make_q4(inter, h);
        let (up, us, ub, ref_u) = make_q4(inter, h);
        let mut got_g = vec![0.0f32; inter * h];
        let mut got_u = vec![0.0f32; inter * h];
        dequant_q4g64_to_f32_parallel(&gp, &gs, &gb, &mut got_g, inter, h).unwrap();
        dequant_q4g64_to_f32_parallel(&up, &us, &ub, &mut got_u, inter, h).unwrap();
        assert_eq!(got_g, ref_g);
        assert_eq!(got_u, ref_u);

        let x: Vec<f32> = (0..m * h).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let mut c_gate = vec![0.0f32; m * inter];
        let mut c_up = vec![0.0f32; m * inter];
        accelerate_sgemm_nt(m, inter, h, &x, &got_g, &mut c_gate).unwrap();
        accelerate_sgemm_nt(m, inter, h, &x, &got_u, &mut c_up).unwrap();
        let mut act = vec![0.0f32; m * inter];
        swiglu_f32_parallel(&c_gate, &c_up, &mut act, m, inter).unwrap();

        let mut max_err = 0.0f32;
        for r in 0..m {
            for j in 0..inter {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for k in 0..h {
                    let xv = f64::from(x[r * h + k]);
                    g += xv * f64::from(ref_g[j * h + k]);
                    u += xv * f64::from(ref_u[j * h + k]);
                }
                let expected = ((g / (1.0 + (-g).exp())) * u) as f32;
                let diff = (expected - act[r * inter + j]).abs();
                max_err = max_err.max(diff);
            }
        }
        assert!(
            max_err < 1e-4,
            "Accelerate sgemm + vvexpf SwiGLU max_err={max_err} exceeded 1e-4"
        );
    }
}
