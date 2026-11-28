//! Causal depthwise short convolution with an `O(1)` speculative verify ring.

use std::fmt;

/// Default speculative window capacity retained in the [`ShortConvState`] ring
/// without overwriting pre-snapshot lags.
pub const DEFAULT_SPEC_CAPACITY: usize = 32;

/// Errors returned by [`ShortConvState`] construction, stepping, or rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortConvError {
    /// `channels`, `kernel_size`, or `num_heads` is zero.
    ZeroDimension(&'static str),
    /// `kernel_size` must be at least `1`.
    InvalidKernelSize(usize),
    /// `channels` must divide evenly across `num_heads` when dynamic taps are supplied.
    ChannelsNotDivisibleByHeads { channels: usize, num_heads: usize },
    /// Derived ring allocation overflowed `usize`.
    SizeOverflow,
    /// Input, weight, or output slice length disagreed with configuration.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Speculative rewind exceeded the ring's retained `spec_capacity` or current step count.
    InvalidRewind {
        snapshot_step: usize,
        keep_accepted: usize,
        current_step: usize,
        spec_capacity: usize,
    },
}

impl fmt::Display for ShortConvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(field) => write!(formatter, "ShortConv {field} must be non-zero"),
            Self::InvalidKernelSize(k) => {
                write!(formatter, "ShortConv kernel_size ({k}) must be >= 1")
            }
            Self::ChannelsNotDivisibleByHeads {
                channels,
                num_heads,
            } => write!(
                formatter,
                "ShortConv channels ({channels}) must be divisible by num_heads ({num_heads})"
            ),
            Self::SizeOverflow => formatter.write_str("ShortConv ring size overflows usize"),
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "ShortConv {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidRewind {
                snapshot_step,
                keep_accepted,
                current_step,
                spec_capacity,
            } => write!(
                formatter,
                "cannot rewind ShortConv from step {current_step} to {snapshot_step}+{keep_accepted} (spec_capacity={spec_capacity})"
            ),
        }
    }
}

impl std::error::Error for ShortConvError {}

/// Output scaling mode of a [`ShortConvState`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShortConvScale {
    /// Residual + variance-preserving scaling (`(cur + conv) / sqrt(K + 1)` for
    /// static-only, `(cur + static_conv + dynamic_conv) / sqrt(2*K + 1)` when
    /// dynamic taps are present — `1 / sqrt(5)` and `1 / 3` at `K = 4`).
    #[default]
    VariancePreservingResidual,
    /// Plain depthwise causal convolution (`static_conv [+ dynamic_conv]`) without
    /// skip connection or normalization factor.
    Plain,
}

/// `O(1)` snapshot handle for [`ShortConvState`] speculative verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShortConvSnapshot {
    step_count: usize,
}

impl ShortConvSnapshot {
    /// Step count at the moment the snapshot was taken.
    pub const fn step_count(self) -> usize {
        self.step_count
    }
}

/// Ring-indexed causal depthwise short-convolution state.
///
/// Retaining `(kernel_size - 1) + spec_capacity` ring slots lets every step
/// advance in `O(channels * kernel_size)` with zero `memmove`, and lets both
/// full and partial speculative rollbacks (`accept k < W`) complete in `O(1)`
/// by restoring `step_count`.
#[derive(Debug, Clone)]
pub struct ShortConvState {
    channels: usize,
    kernel_size: usize,
    spec_capacity: usize,
    ring_slots: usize,
    step_count: usize,
    ring: Vec<f32>,
}

impl ShortConvState {
    /// Create a causal short-convolution state with [`DEFAULT_SPEC_CAPACITY`].
    pub fn new(channels: usize, kernel_size: usize) -> Result<Self, ShortConvError> {
        Self::with_spec_capacity(channels, kernel_size, DEFAULT_SPEC_CAPACITY)
    }

    /// Create a causal short-convolution state retaining `spec_capacity` extra
    /// ring slots for `O(1)` speculative decode rollback.
    pub fn with_spec_capacity(
        channels: usize,
        kernel_size: usize,
        spec_capacity: usize,
    ) -> Result<Self, ShortConvError> {
        if channels == 0 {
            return Err(ShortConvError::ZeroDimension("channels"));
        }
        if kernel_size == 0 {
            return Err(ShortConvError::InvalidKernelSize(0));
        }
        let history_lags = kernel_size - 1;
        let ring_slots = history_lags
            .checked_add(spec_capacity)
            .and_then(|s| s.checked_add(1))
            .ok_or(ShortConvError::SizeOverflow)?;
        let total = ring_slots
            .checked_mul(channels)
            .ok_or(ShortConvError::SizeOverflow)?;

        Ok(Self {
            channels,
            kernel_size,
            spec_capacity,
            ring_slots,
            step_count: 0,
            ring: vec![0.0; total],
        })
    }

    /// Channel width `C`.
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Tap count `K`.
    pub const fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    /// Maximum speculative draft batch `W` supported by `O(1)` rollback.
    pub const fn spec_capacity(&self) -> usize {
        self.spec_capacity
    }

    /// Number of committed/stepped tokens in the current sequence.
    pub const fn step_count(&self) -> usize {
        self.step_count
    }

    /// Reset causal state to position `0` (all lags zero-padded).
    pub fn reset(&mut self) {
        self.step_count = 0;
    }

    /// Capture an `O(1)` snapshot before speculative verification.
    pub const fn snapshot(&self) -> ShortConvSnapshot {
        ShortConvSnapshot {
            step_count: self.step_count,
        }
    }

    /// Rewind completely back to `snapshot` in `O(1)`.
    pub fn rewind(&mut self, snapshot: ShortConvSnapshot) -> Result<(), ShortConvError> {
        self.rewind_keep(snapshot, 0)
    }

    /// Rewind speculative tail while keeping `keep_accepted` tokens stepped
    /// after `snapshot` (`target = snapshot.step_count() + keep_accepted`) in `O(1)`.
    pub fn rewind_keep(
        &mut self,
        snapshot: ShortConvSnapshot,
        keep_accepted: usize,
    ) -> Result<(), ShortConvError> {
        let target = snapshot
            .step_count
            .checked_add(keep_accepted)
            .ok_or(ShortConvError::SizeOverflow)?;
        if target > self.step_count {
            return Err(ShortConvError::InvalidRewind {
                snapshot_step: snapshot.step_count,
                keep_accepted,
                current_step: self.step_count,
                spec_capacity: self.spec_capacity,
            });
        }
        let stepped_since_snap = self.step_count - snapshot.step_count;
        if stepped_since_snap > self.spec_capacity {
            return Err(ShortConvError::InvalidRewind {
                snapshot_step: snapshot.step_count,
                keep_accepted,
                current_step: self.step_count,
                spec_capacity: self.spec_capacity,
            });
        }
        self.step_count = target;
        Ok(())
    }

    /// Advance one token with [`ShortConvScale::VariancePreservingResidual`].
    ///
    /// - `static_weights`: `[channels, kernel_size]` ordered oldest-to-newest
    ///   (`tap 0 = lag K-1` ... `tap K-1 = lag 0 / cur`).
    /// - `dynamic_taps`: optional `(taps, num_heads)` where `taps` has shape
    ///   `[num_heads, kernel_size]` ordered newest-to-oldest (`lag 0 = cur` ...
    ///   `lag K-1 = t - (K - 1)`).
    pub fn step(
        &mut self,
        cur: &[f32],
        static_weights: &[f32],
        dynamic_taps: Option<(&[f32], usize)>,
        out: &mut [f32],
    ) -> Result<(), ShortConvError> {
        self.step_with_scale(
            cur,
            static_weights,
            dynamic_taps,
            ShortConvScale::VariancePreservingResidual,
            out,
        )
    }

    /// Advance one token with an explicit [`ShortConvScale`].
    pub fn step_with_scale(
        &mut self,
        cur: &[f32],
        static_weights: &[f32],
        dynamic_taps: Option<(&[f32], usize)>,
        scale_mode: ShortConvScale,
        out: &mut [f32],
    ) -> Result<(), ShortConvError> {
        let c = self.channels;
        let k = self.kernel_size;
        if cur.len() != c {
            return Err(ShortConvError::ShapeMismatch {
                field: "cur",
                expected: c,
                actual: cur.len(),
            });
        }
        if out.len() != c {
            return Err(ShortConvError::ShapeMismatch {
                field: "out",
                expected: c,
                actual: out.len(),
            });
        }
        let expected_sw = c.checked_mul(k).ok_or(ShortConvError::SizeOverflow)?;
        if static_weights.len() != expected_sw {
            return Err(ShortConvError::ShapeMismatch {
                field: "static_weights",
                expected: expected_sw,
                actual: static_weights.len(),
            });
        }

        let head_dim = if let Some((dt, num_heads)) = dynamic_taps {
            if num_heads == 0 {
                return Err(ShortConvError::ZeroDimension("num_heads"));
            }
            if !c.is_multiple_of(num_heads) {
                return Err(ShortConvError::ChannelsNotDivisibleByHeads {
                    channels: c,
                    num_heads,
                });
            }
            let expected_dt = num_heads
                .checked_mul(k)
                .ok_or(ShortConvError::SizeOverflow)?;
            if dt.len() != expected_dt {
                return Err(ShortConvError::ShapeMismatch {
                    field: "dynamic_taps",
                    expected: expected_dt,
                    actual: dt.len(),
                });
            }
            c / num_heads
        } else {
            c
        };

        let t = self.step_count;
        let next_t = t.checked_add(1).ok_or(ShortConvError::SizeOverflow)?;

        let scale = match scale_mode {
            ShortConvScale::VariancePreservingResidual => {
                let terms = if dynamic_taps.is_some() {
                    2 * k + 1
                } else {
                    k + 1
                };
                1.0 / (terms as f64).sqrt()
            }
            ShortConvScale::Plain => 1.0,
        };

        for (ch, dst) in out.iter_mut().enumerate() {
            let sw = &static_weights[ch * k..(ch + 1) * k];
            let mut acc = 0.0f64;

            for lag in 0..k {
                let sample = if lag == 0 {
                    f64::from(cur[ch])
                } else if t >= lag {
                    let slot = (t - lag) % self.ring_slots;
                    f64::from(self.ring[slot * c + ch])
                } else {
                    0.0
                };
                // Static weights store oldest lag (K - 1) at index 0 .. lag 0 at index K - 1.
                let static_tap = f64::from(sw[k - 1 - lag]);
                acc += sample * static_tap;

                if let Some((dt, _)) = dynamic_taps {
                    let hd = ch / head_dim;
                    // Dynamic taps store lag 0 at index 0 .. oldest lag (K - 1) at index K - 1.
                    let dyn_tap = f64::from(dt[hd * k + lag]);
                    acc += sample * dyn_tap;
                }
            }

            let val = match scale_mode {
                ShortConvScale::VariancePreservingResidual => (f64::from(cur[ch]) + acc) * scale,
                ShortConvScale::Plain => acc,
            };
            *dst = val as f32;
        }

        let write_slot = t % self.ring_slots;
        self.ring[write_slot * c..(write_slot + 1) * c].copy_from_slice(cur);
        self.step_count = next_t;
        Ok(())
    }
}

/// Transpose lag-major `[kernel_size, channels]` static weights (`lag 0..K-1`)
/// into channel-major `[channels, kernel_size]` oldest-to-newest order (`lag (K-1)..0`).
pub fn transpose_global_static_weights(
    lag_major: &[f32],
    kernel_size: usize,
    channels: usize,
) -> Result<Vec<f32>, ShortConvError> {
    if channels == 0 {
        return Err(ShortConvError::ZeroDimension("channels"));
    }
    if kernel_size == 0 {
        return Err(ShortConvError::InvalidKernelSize(0));
    }
    let expected = kernel_size
        .checked_mul(channels)
        .ok_or(ShortConvError::SizeOverflow)?;
    if lag_major.len() != expected {
        return Err(ShortConvError::ShapeMismatch {
            field: "lag_major",
            expected,
            actual: lag_major.len(),
        });
    }
    let mut out = vec![0.0f32; expected];
    for ch in 0..channels {
        for lag in 0..kernel_size {
            out[ch * kernel_size + (kernel_size - 1 - lag)] = lag_major[lag * channels + ch];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortconv_static_and_dynamic_match_explicit_4tap_equation_and_rollback_o1() {
        let c = 4usize;
        let k = 4usize;
        let heads = 2usize;

        let static_w: Vec<f32> = (0..c * k).map(|i| (i as f32 - 6.0) * 0.125).collect();
        let mut state_serial = ShortConvState::with_spec_capacity(c, k, 8).unwrap();
        let mut state_spec = ShortConvState::with_spec_capacity(c, k, 8).unwrap();

        let token_vec = |t: usize| -> Vec<f32> {
            (0..c)
                .map(|ch| ((t * 3 + ch + 1) as f32 * 0.43).sin() * 2.0)
                .collect()
        };
        let dyn_vec = |t: usize| -> Vec<f32> {
            (0..heads * k)
                .map(|i| ((t * 5 + i) as f32 * 0.27).cos() * 0.5)
                .collect()
        };

        // Run 5 prefill steps on both states and check step 4 against hand-expanded 4-tap formula.
        let mut history = Vec::new();
        for t in 0..5 {
            let x = token_vec(t);
            let dt = dyn_vec(t);
            let mut y_ser = vec![0.0f32; c];
            let mut y_spc = vec![0.0f32; c];
            state_serial
                .step(&x, &static_w, Some((&dt, heads)), &mut y_ser)
                .unwrap();
            state_spec
                .step(&x, &static_w, Some((&dt, heads)), &mut y_spc)
                .unwrap();
            assert_eq!(y_ser, y_spc);
            history.push(x);

            if t == 4 {
                // Hand-expanded 4-tap oracle with scale = 1/3 (`1 / sqrt(9)`), tolerance 1e-6.
                for ch in 0..c {
                    let sw = &static_w[ch * 4..(ch + 1) * 4];
                    let hd = ch / (c / heads);
                    let dth = &dt[hd * 4..(hd + 1) * 4];
                    let h0 = f64::from(history[1][ch]); // t - 3
                    let h1 = f64::from(history[2][ch]); // t - 2
                    let h2 = f64::from(history[3][ch]); // t - 1
                    let cur = f64::from(history[4][ch]); // t
                    let acc = h0 * f64::from(sw[0])
                        + h1 * f64::from(sw[1])
                        + h2 * f64::from(sw[2])
                        + cur * f64::from(sw[3])
                        + cur * f64::from(dth[0])
                        + h2 * f64::from(dth[1])
                        + h1 * f64::from(dth[2])
                        + h0 * f64::from(dth[3]);
                    let want = ((cur + acc) / 3.0) as f32;
                    assert!(
                        (y_ser[ch] - want).abs() <= 1e-6,
                        "ch {ch}: got {}, want {want}",
                        y_ser[ch]
                    );
                }
            }
        }

        // Snapshot at t=5, step W=5 speculative tokens (2 accepted + 3 bogus rejected).
        let snap = state_spec.snapshot();
        for t in 5..7 {
            let x = token_vec(t);
            let dt = dyn_vec(t);
            let mut y_ser = vec![0.0f32; c];
            let mut y_spc = vec![0.0f32; c];
            state_serial
                .step(&x, &static_w, Some((&dt, heads)), &mut y_ser)
                .unwrap();
            state_spec
                .step(&x, &static_w, Some((&dt, heads)), &mut y_spc)
                .unwrap();
            assert_eq!(y_ser, y_spc);
        }
        for bogus in 0..3 {
            let bad_x = vec![100.0 + bogus as f32; c];
            let bad_dt = vec![-5.0; heads * k];
            let mut discard = vec![0.0f32; c];
            state_spec
                .step(&bad_x, &static_w, Some((&bad_dt, heads)), &mut discard)
                .unwrap();
        }

        // O(1) partial rewind keeping k=2 accepted tokens -> subsequent steps MUST match
        // `state_serial` bit-for-bit!
        state_spec.rewind_keep(snap, 2).unwrap();
        assert_eq!(state_spec.step_count(), 7);
        for t in 7..12 {
            let x = token_vec(t);
            let dt = dyn_vec(t);
            let mut y_ser = vec![0.0f32; c];
            let mut y_spc = vec![0.0f32; c];
            state_serial
                .step(&x, &static_w, Some((&dt, heads)), &mut y_ser)
                .unwrap();
            state_spec
                .step(&x, &static_w, Some((&dt, heads)), &mut y_spc)
                .unwrap();
            assert_eq!(
                y_ser, y_spc,
                "step {t} diverged after O(1) ShortConv rollback"
            );
        }

        // Exceeding `spec_capacity` is refused cleanly.
        let mut tiny = ShortConvState::with_spec_capacity(c, k, 2).unwrap();
        let snap0 = tiny.snapshot();
        let mut out = vec![0.0f32; c];
        for _ in 0..3 {
            tiny.step(&[1.0; 4], &static_w, None, &mut out).unwrap();
        }
        assert!(matches!(
            tiny.rewind(snap0),
            Err(ShortConvError::InvalidRewind {
                spec_capacity: 2,
                ..
            })
        ));
    }
}
