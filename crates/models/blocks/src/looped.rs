//! Looped transformer execution schedules and rank-`R` tanh message controllers.

use std::fmt;

use crate::{rms_norm_f32, rms_norm_f64, NormError};

/// Errors produced by [`LoopSchedule`] validation, index queries, or controller steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopError {
    /// `num_physical_layers` cannot be zero.
    ZeroPhysicalLayers,
    /// `num_passes` cannot be zero.
    ZeroPasses,
    /// `core_start` must be strictly less than `core_end`.
    EmptyOrInvertedCore { core_start: usize, core_end: usize },
    /// `core_end` cannot exceed `num_physical_layers`.
    CoreExceedsPhysicalLayers {
        core_end: usize,
        num_physical_layers: usize,
    },
    /// Virtual layer count overflowed `usize`.
    ScheduleOverflow,
    /// Virtual visit index is outside `0..total_virtual_layers()`.
    VisitOutOfBounds { visit: usize, total: usize },
    /// Physical layer index is outside `0..num_physical_layers`.
    PhysicalLayerOutOfBounds { layer: usize, total: usize },
    /// Controller hidden size or gate rank is zero.
    ZeroControllerDimension(&'static str),
    /// Controller buffer or weight matrix shape disagreed with `(hidden_size, rank)`.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Underlying normalization failure.
    Norm(NormError),
}

impl fmt::Display for LoopError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPhysicalLayers => {
                formatter.write_str("num_physical_layers must be greater than zero")
            }
            Self::ZeroPasses => formatter.write_str("num_passes must be greater than zero"),
            Self::EmptyOrInvertedCore {
                core_start,
                core_end,
            } => write!(
                formatter,
                "loop core range [{core_start}, {core_end}) must satisfy core_start < core_end"
            ),
            Self::CoreExceedsPhysicalLayers {
                core_end,
                num_physical_layers,
            } => write!(
                formatter,
                "loop core_end ({core_end}) exceeds num_physical_layers ({num_physical_layers})"
            ),
            Self::ScheduleOverflow => {
                formatter.write_str("virtual layer count overflows platform usize")
            }
            Self::VisitOutOfBounds { visit, total } => {
                write!(
                    formatter,
                    "virtual visit {visit} is out of bounds 0..{total}"
                )
            }
            Self::PhysicalLayerOutOfBounds { layer, total } => {
                write!(
                    formatter,
                    "physical layer {layer} is out of bounds 0..{total}"
                )
            }
            Self::ZeroControllerDimension(field) => {
                write!(formatter, "loop controller {field} must be non-zero")
            }
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "loop controller {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::Norm(err) => write!(formatter, "{err}"),
        }
    }
}

impl std::error::Error for LoopError {}

impl From<NormError> for LoopError {
    fn from(value: NormError) -> Self {
        Self::Norm(value)
    }
}

/// Schedule mapping `num_physical_layers` (with core `[core_start, core_end)`
/// executed `num_passes` times) onto virtual depth visits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopSchedule {
    /// Total physical layer blocks in the checkpoint.
    pub num_physical_layers: usize,
    /// First physical layer of the looped middle cycle (inclusive).
    pub core_start: usize,
    /// One-past-last physical layer of the looped middle cycle (exclusive).
    pub core_end: usize,
    /// Number of passes over `[core_start, core_end)`.
    pub num_passes: usize,
}

impl LoopSchedule {
    /// Construct and validate a [`LoopSchedule`].
    pub fn new(
        num_physical_layers: usize,
        core_start: usize,
        core_end: usize,
        num_passes: usize,
    ) -> Result<Self, LoopError> {
        let schedule = Self {
            num_physical_layers,
            core_start,
            core_end,
            num_passes,
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Validate schedule invariants and arithmetic bounds.
    pub fn validate(&self) -> Result<(), LoopError> {
        if self.num_physical_layers == 0 {
            return Err(LoopError::ZeroPhysicalLayers);
        }
        if self.num_passes == 0 {
            return Err(LoopError::ZeroPasses);
        }
        if self.core_start >= self.core_end {
            return Err(LoopError::EmptyOrInvertedCore {
                core_start: self.core_start,
                core_end: self.core_end,
            });
        }
        if self.core_end > self.num_physical_layers {
            return Err(LoopError::CoreExceedsPhysicalLayers {
                core_end: self.core_end,
                num_physical_layers: self.num_physical_layers,
            });
        }
        self.checked_total_virtual_layers()?;
        Ok(())
    }

    fn checked_total_virtual_layers(&self) -> Result<usize, LoopError> {
        let core_len = self.core_end - self.core_start;
        let coda_len = self.num_physical_layers - self.core_end;
        self.num_passes
            .checked_mul(core_len)
            .and_then(|loop_span| self.core_start.checked_add(loop_span))
            .and_then(|pre_and_core| pre_and_core.checked_add(coda_len))
            .ok_or(LoopError::ScheduleOverflow)
    }

    /// Number of physical layers inside the looped core (`core_end - core_start`).
    pub fn core_len(&self) -> Result<usize, LoopError> {
        self.validate()?;
        Ok(self.core_end - self.core_start)
    }

    /// Total virtual visits executed in one forward pass:
    /// `core_start + num_passes * (core_end - core_start) + (num_physical_layers - core_end)`.
    pub fn total_virtual_layers(&self) -> Result<usize, LoopError> {
        self.validate()?;
        self.checked_total_virtual_layers()
    }

    /// Map a virtual visit `0..total_virtual_layers()` to its physical layer `0..num_physical_layers`.
    pub fn physical_layer(&self, visit: usize) -> Result<usize, LoopError> {
        let total = self.total_virtual_layers()?;
        if visit >= total {
            return Err(LoopError::VisitOutOfBounds { visit, total });
        }
        let core_len = self.core_end - self.core_start;
        let core_span = self.num_passes * core_len;
        if visit < self.core_start {
            Ok(visit)
        } else if visit < self.core_start + core_span {
            Ok(self.core_start + (visit - self.core_start) % core_len)
        } else {
            Ok(self.core_end + (visit - self.core_start - core_span))
        }
    }

    /// Zero-based pass index for `visit`: `0` in the prelude, `0..num_passes` in
    /// the looped core, and `0` in the coda.
    pub fn pass_index(&self, visit: usize) -> Result<usize, LoopError> {
        let total = self.total_virtual_layers()?;
        if visit >= total {
            return Err(LoopError::VisitOutOfBounds { visit, total });
        }
        let core_len = self.core_end - self.core_start;
        let core_span = self.num_passes * core_len;
        if visit < self.core_start || visit >= self.core_start + core_span {
            Ok(0)
        } else {
            Ok((visit - self.core_start) / core_len)
        }
    }

    /// Whether `visit` lies inside the looped core region `[core_start, core_start + num_passes * core_len)`.
    pub fn is_looped_visit(&self, visit: usize) -> Result<bool, LoopError> {
        let total = self.total_virtual_layers()?;
        if visit >= total {
            return Err(LoopError::VisitOutOfBounds { visit, total });
        }
        let core_span = self.num_passes * (self.core_end - self.core_start);
        Ok(visit >= self.core_start && visit < self.core_start + core_span)
    }

    /// Whether `visit` receives cross-pass message controller gating (`pass_index > 0`).
    pub fn uses_controller(&self, visit: usize) -> Result<bool, LoopError> {
        Ok(self.pass_index(visit)? > 0)
    }

    /// Whether `physical_layer` belongs to the looped core `[core_start, core_end)`.
    pub fn is_core_layer(&self, physical_layer: usize) -> Result<bool, LoopError> {
        self.validate()?;
        if physical_layer >= self.num_physical_layers {
            return Err(LoopError::PhysicalLayerOutOfBounds {
                layer: physical_layer,
                total: self.num_physical_layers,
            });
        }
        Ok(physical_layer >= self.core_start && physical_layer < self.core_end)
    }

    /// How many times `physical_layer` is visited per forward pass (`num_passes`
    /// for core layers, `1` for prelude and coda layers). Used as the expert
    /// residency priority weight.
    pub fn layer_visit_count(&self, physical_layer: usize) -> Result<usize, LoopError> {
        if self.is_core_layer(physical_layer)? {
            Ok(self.num_passes)
        } else {
            Ok(1)
        }
    }

    /// All virtual visit indices that execute `physical_layer`, in ascending order.
    pub fn visits_for_layer(&self, physical_layer: usize) -> Result<Vec<usize>, LoopError> {
        let is_core = self.is_core_layer(physical_layer)?;
        let core_len = self.core_end - self.core_start;
        if physical_layer < self.core_start {
            Ok(vec![physical_layer])
        } else if is_core {
            let offset = physical_layer - self.core_start;
            Ok((0..self.num_passes)
                .map(|pass| self.core_start + pass * core_len + offset)
                .collect())
        } else {
            let post_offset = physical_layer - self.core_end;
            Ok(vec![
                self.core_start + self.num_passes * core_len + post_offset,
            ])
        }
    }

    /// Physical layers ordered by descending visit count (and ascending layer
    /// index on ties), prioritizing core layers for expert memory residency.
    pub fn expert_residency_order(&self) -> Result<Vec<usize>, LoopError> {
        self.validate()?;
        let mut order = Vec::with_capacity(self.num_physical_layers);
        if self.num_passes > 1 {
            order.extend(self.core_start..self.core_end);
            order.extend(0..self.core_start);
            order.extend(self.core_end..self.num_physical_layers);
        } else {
            order.extend(0..self.num_physical_layers);
        }
        Ok(order)
    }
}

/// Borrowed weights of one rank-`R` tanh gain/forget loop message controller.
#[derive(Debug, Clone, Copy)]
pub struct LoopControllerWeights<'a> {
    /// Down-projection `[rank, 2 * hidden_size]`.
    pub w_down: &'a [f32],
    /// Forget-gate projection `[hidden_size, rank]`.
    pub w_forget: &'a [f32],
    /// Message-gain projection `[hidden_size, rank]`.
    pub w_gain: &'a [f32],
    /// Hidden state width `D`.
    pub hidden_size: usize,
    /// Low-rank bottleneck width `R`.
    pub rank: usize,
}

impl<'a> LoopControllerWeights<'a> {
    /// Validate weight slice lengths against `(hidden_size, rank)`.
    pub fn validate(&self) -> Result<(), LoopError> {
        if self.hidden_size == 0 {
            return Err(LoopError::ZeroControllerDimension("hidden_size"));
        }
        if self.rank == 0 {
            return Err(LoopError::ZeroControllerDimension("rank"));
        }
        let expected_down = self
            .rank
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.hidden_size))
            .ok_or(LoopError::ScheduleOverflow)?;
        let expected_up = self
            .hidden_size
            .checked_mul(self.rank)
            .ok_or(LoopError::ScheduleOverflow)?;

        if self.w_down.len() != expected_down {
            return Err(LoopError::ShapeMismatch {
                field: "w_down",
                expected: expected_down,
                actual: self.w_down.len(),
            });
        }
        if self.w_forget.len() != expected_up {
            return Err(LoopError::ShapeMismatch {
                field: "w_forget",
                expected: expected_up,
                actual: self.w_forget.len(),
            });
        }
        if self.w_gain.len() != expected_up {
            return Err(LoopError::ShapeMismatch {
                field: "w_gain",
                expected: expected_up,
                actual: self.w_gain.len(),
            });
        }
        Ok(())
    }
}

/// Rank-`R` tanh gated message controller step (`f32` I/O with `f64` dot products):
///
/// - `gate = W_down @ [rms_norm(cur, eps); rms_norm(msg, eps)]`
/// - `out = (1 - tanh(W_forget @ gate)) * cur + tanh(W_gain @ gate) * msg`
pub fn loop_control_step(
    cur: &[f32],
    msg: &[f32],
    weights: &LoopControllerWeights<'_>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), LoopError> {
    weights.validate()?;
    let d = weights.hidden_size;
    let rank = weights.rank;

    if cur.len() != d {
        return Err(LoopError::ShapeMismatch {
            field: "cur",
            expected: d,
            actual: cur.len(),
        });
    }
    if msg.len() != d {
        return Err(LoopError::ShapeMismatch {
            field: "msg",
            expected: d,
            actual: msg.len(),
        });
    }
    if out.len() != d {
        return Err(LoopError::ShapeMismatch {
            field: "out",
            expected: d,
            actual: out.len(),
        });
    }

    let mut concat = vec![0.0f32; 2 * d];
    rms_norm_f32(cur, None, eps, &mut concat[..d])?;
    rms_norm_f32(msg, None, eps, &mut concat[d..])?;

    let mut gate = vec![0.0f64; rank];
    let two_d = 2 * d;
    for (r, gate_slot) in gate.iter_mut().enumerate() {
        let row = &weights.w_down[r * two_d..(r + 1) * two_d];
        *gate_slot = row
            .iter()
            .zip(concat.iter())
            .map(|(&w, &x)| f64::from(w) * f64::from(x))
            .sum();
    }

    for (idx, dst) in out.iter_mut().enumerate() {
        let forget_row = &weights.w_forget[idx * rank..(idx + 1) * rank];
        let gain_row = &weights.w_gain[idx * rank..(idx + 1) * rank];
        let forget_dot: f64 = forget_row
            .iter()
            .zip(gate.iter())
            .map(|(&w, &g)| f64::from(w) * g)
            .sum();
        let gain_dot: f64 = gain_row
            .iter()
            .zip(gate.iter())
            .map(|(&w, &g)| f64::from(w) * g)
            .sum();
        let forget = forget_dot.tanh();
        let gain = gain_dot.tanh();
        *dst = ((1.0 - forget) * f64::from(cur[idx]) + gain * f64::from(msg[idx])) as f32;
    }
    Ok(())
}

/// Exact `f64` oracle for [`loop_control_step`].
pub fn loop_control_step_f64(
    cur: &[f64],
    msg: &[f64],
    w_down: &[f64],
    w_forget: &[f64],
    w_gain: &[f64],
    rank: usize,
    eps: f64,
) -> Result<Vec<f64>, LoopError> {
    let d = cur.len();
    if d == 0 {
        return Err(LoopError::ZeroControllerDimension("hidden_size"));
    }
    if rank == 0 {
        return Err(LoopError::ZeroControllerDimension("rank"));
    }
    if msg.len() != d {
        return Err(LoopError::ShapeMismatch {
            field: "msg",
            expected: d,
            actual: msg.len(),
        });
    }
    let expected_down = rank.checked_mul(2 * d).ok_or(LoopError::ScheduleOverflow)?;
    let expected_up = d.checked_mul(rank).ok_or(LoopError::ScheduleOverflow)?;
    if w_down.len() != expected_down {
        return Err(LoopError::ShapeMismatch {
            field: "w_down",
            expected: expected_down,
            actual: w_down.len(),
        });
    }
    if w_forget.len() != expected_up {
        return Err(LoopError::ShapeMismatch {
            field: "w_forget",
            expected: expected_up,
            actual: w_forget.len(),
        });
    }
    if w_gain.len() != expected_up {
        return Err(LoopError::ShapeMismatch {
            field: "w_gain",
            expected: expected_up,
            actual: w_gain.len(),
        });
    }

    let mut concat = vec![0.0f64; 2 * d];
    rms_norm_f64(cur, None, eps, &mut concat[..d])?;
    rms_norm_f64(msg, None, eps, &mut concat[d..])?;

    let two_d = 2 * d;
    let mut gate = vec![0.0f64; rank];
    for (r, gate_slot) in gate.iter_mut().enumerate() {
        let row = &w_down[r * two_d..(r + 1) * two_d];
        *gate_slot = row.iter().zip(concat.iter()).map(|(&w, &x)| w * x).sum();
    }

    let mut out = vec![0.0f64; d];
    for (idx, dst) in out.iter_mut().enumerate() {
        let forget_dot: f64 = w_forget[idx * rank..(idx + 1) * rank]
            .iter()
            .zip(gate.iter())
            .map(|(&w, &g)| w * g)
            .sum();
        let gain_dot: f64 = w_gain[idx * rank..(idx + 1) * rank]
            .iter()
            .zip(gate.iter())
            .map(|(&w, &g)| w * g)
            .sum();
        *dst = (1.0 - forget_dot.tanh()) * cur[idx] + gain_dot.tanh() * msg[idx];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_24_to_48_loop_schedule_maps_visits_and_residency_weights() {
        let sched = LoopSchedule::new(24, 6, 18, 3).expect("valid 24->48 schedule");
        assert_eq!(sched.total_virtual_layers().unwrap(), 48);
        assert_eq!(sched.core_len().unwrap(), 12);

        // Prelude: visits 0..6 -> physical 0..6, pass 0, non-looped.
        for v in 0..6 {
            assert_eq!(sched.physical_layer(v).unwrap(), v);
            assert_eq!(sched.pass_index(v).unwrap(), 0);
            assert!(!sched.is_looped_visit(v).unwrap());
            assert!(!sched.uses_controller(v).unwrap());
            assert_eq!(sched.layer_visit_count(v).unwrap(), 1);
        }

        // Core: visits 6..42 -> physical 6..18 across 3 passes.
        assert_eq!(sched.physical_layer(6).unwrap(), 6);
        assert_eq!(sched.physical_layer(17).unwrap(), 17);
        assert_eq!(sched.physical_layer(18).unwrap(), 6);
        assert_eq!(sched.physical_layer(30).unwrap(), 6);
        assert_eq!(sched.physical_layer(41).unwrap(), 17);

        assert_eq!(sched.pass_index(17).unwrap(), 0);
        assert_eq!(sched.pass_index(18).unwrap(), 1);
        assert_eq!(sched.pass_index(30).unwrap(), 2);
        assert!(!sched.uses_controller(17).unwrap());
        assert!(sched.uses_controller(18).unwrap());
        assert!(sched.uses_controller(41).unwrap());

        for l in 6..18 {
            assert_eq!(sched.layer_visit_count(l).unwrap(), 3);
            assert_eq!(sched.visits_for_layer(l).unwrap(), vec![l, l + 12, l + 24]);
        }

        // Coda: visits 42..48 -> physical 18..24, pass 0, non-looped.
        for (offset, l) in (18..24).enumerate() {
            let v = 42 + offset;
            assert_eq!(sched.physical_layer(v).unwrap(), l);
            assert_eq!(sched.pass_index(v).unwrap(), 0);
            assert!(!sched.is_looped_visit(v).unwrap());
            assert!(!sched.uses_controller(v).unwrap());
            assert_eq!(sched.layer_visit_count(l).unwrap(), 1);
        }

        // Residency priority places core 6..18 ahead of prelude 0..6 and coda 18..24.
        let order = sched.expert_residency_order().unwrap();
        assert_eq!(order.len(), 24);
        assert_eq!(&order[..12], &(6..18).collect::<Vec<_>>());
        assert_eq!(&order[12..18], &(0..6).collect::<Vec<_>>());
        assert_eq!(&order[18..24], &(18..24).collect::<Vec<_>>());

        assert_eq!(
            sched.physical_layer(48),
            Err(LoopError::VisitOutOfBounds {
                visit: 48,
                total: 48
            })
        );
        assert_eq!(
            sched.layer_visit_count(24),
            Err(LoopError::PhysicalLayerOutOfBounds {
                layer: 24,
                total: 24
            })
        );
    }

    #[test]
    fn schedule_validation_rejects_invalid_ranges() {
        assert_eq!(
            LoopSchedule::new(0, 0, 1, 1),
            Err(LoopError::ZeroPhysicalLayers)
        );
        assert_eq!(LoopSchedule::new(12, 3, 6, 0), Err(LoopError::ZeroPasses));
        assert_eq!(
            LoopSchedule::new(12, 6, 6, 2),
            Err(LoopError::EmptyOrInvertedCore {
                core_start: 6,
                core_end: 6
            })
        );
        assert_eq!(
            LoopSchedule::new(12, 8, 6, 2),
            Err(LoopError::EmptyOrInvertedCore {
                core_start: 8,
                core_end: 6
            })
        );
        assert_eq!(
            LoopSchedule::new(12, 4, 13, 2),
            Err(LoopError::CoreExceedsPhysicalLayers {
                core_end: 13,
                num_physical_layers: 12
            })
        );
        assert_eq!(
            LoopSchedule::new(12, 2, 10, usize::MAX),
            Err(LoopError::ScheduleOverflow)
        );
    }

    #[test]
    fn controller_matches_f64_oracle_and_satisfies_zero_msg_identity_and_bounds() {
        let d = 8usize;
        let rank = 4usize;
        let cur: Vec<f32> = (0..d).map(|i| (i as f32 - 3.5) * 0.37).collect();
        let msg: Vec<f32> = (0..d).map(|i| ((i * 5 + 1) as f32).sin() * 1.4).collect();
        let w_down: Vec<f32> = (0..rank * 2 * d)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.25)
            .collect();
        let w_forget: Vec<f32> = (0..d * rank)
            .map(|i| ((i as f32 * 0.31).sin()) * 0.4)
            .collect();
        let w_gain: Vec<f32> = (0..d * rank)
            .map(|i| ((i as f32 * 0.23 - 0.5).cos()) * 0.35)
            .collect();

        let weights = LoopControllerWeights {
            w_down: &w_down,
            w_forget: &w_forget,
            w_gain: &w_gain,
            hidden_size: d,
            rank,
        };
        let mut out = vec![0.0f32; d];
        loop_control_step(&cur, &msg, &weights, 1e-6, &mut out).unwrap();

        // Reference: f64 oracle (`loop_control_step_f64`), tolerance 1e-6.
        let cur64: Vec<f64> = cur.iter().map(|&v| f64::from(v)).collect();
        let msg64: Vec<f64> = msg.iter().map(|&v| f64::from(v)).collect();
        let wd64: Vec<f64> = w_down.iter().map(|&v| f64::from(v)).collect();
        let wf64: Vec<f64> = w_forget.iter().map(|&v| f64::from(v)).collect();
        let wg64: Vec<f64> = w_gain.iter().map(|&v| f64::from(v)).collect();
        let oracle =
            loop_control_step_f64(&cur64, &msg64, &wd64, &wf64, &wg64, rank, 1e-6).unwrap();

        for (i, (&got, &want)) in out.iter().zip(oracle.iter()).enumerate() {
            let diff = (f64::from(got) - want).abs();
            assert!(
                diff <= 1e-6,
                "dim {i}: got {got}, oracle {want}, diff {diff}"
            );
            // Elementwise tanh gate bound: |1 - forget| <= 2 and |gain| <= 1.
            let upper = 2.0 * cur[i].abs() + msg[i].abs() + 1e-6;
            assert!(
                got.abs() <= upper,
                "dim {i}: |{got}| exceeded analytical bound {upper}"
            );
        }

        // Zero-message + zero forget projection yields exact identity `out == cur`.
        let zeros_msg = vec![0.0f32; d];
        let zeros_forget = vec![0.0f32; d * rank];
        let id_weights = LoopControllerWeights {
            w_down: &w_down,
            w_forget: &zeros_forget,
            w_gain: &w_gain,
            hidden_size: d,
            rank,
        };
        let mut id_out = vec![0.0f32; d];
        loop_control_step(&cur, &zeros_msg, &id_weights, 1e-6, &mut id_out).unwrap();
        assert_eq!(
            id_out, cur,
            "zero message + zero forget must preserve cur bit-for-bit"
        );

        // Negative control: wrong weight length must fail cleanly without panicking.
        let bad_weights = LoopControllerWeights {
            w_down: &w_down[..w_down.len() - 1],
            w_forget: &w_forget,
            w_gain: &w_gain,
            hidden_size: d,
            rank,
        };
        assert!(matches!(
            loop_control_step(&cur, &msg, &bad_weights, 1e-6, &mut out),
            Err(LoopError::ShapeMismatch {
                field: "w_down",
                ..
            })
        ));
    }
}
