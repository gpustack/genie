//! The routing plan: which kernel file each family runs on this device.
//!
//! # What the routing is
//!
//! The routing is resolved once, at startup, and locked for the life of the
//! process. It says which kernel file serves each family on this device, and
//! the answer is the same for every request the process serves.
//!
//! The routing is about the device and not about the model. A model decides
//! which family a projection belongs to, because the shape decides that: one
//! row is the decode's shape and a block is the prefill's shape. The device
//! decides which kernel file serves a family. A model that arrives later
//! follows the same rule, because the rule is not about models.
//!
//! # How it is resolved
//!
//! Two facts are read off the device: the chip's own generation and the Metal
//! version the device runs. They resolve the routing in two steps.
//!
//! The first step is the per-machine selection table. A section whose
//! architecture and Metal version are both the device's own names the kernel
//! files that machine runs. The table is policy, so it is committed by hand.
//!
//! The second step is the fallback, and it runs only when no section names
//! the device's chip. A device the table has not caught up with gets the
//! newest kernel set its own Metal version supports: on Metal 4 the row
//! kernel and the tensor kernel, on Metal 3 the row kernel alone. The
//! fallback is deliberately not a conservative one, because the conservative
//! choice would keep a device the table has not caught up with on the oldest
//! kernels it has.
//!
//! The kernel's own family sidecar is the gate on every choice. A kernel the
//! sidecar excludes does not run on the device, so the resolution takes a
//! candidate the sidecar admits: the next one in the family, and the shipped
//! kernel when there is none.
//!
//! # What is locked
//!
//! The plan is held for the life of the process, and the resolution count is
//! published so the lock can be checked rather than believed.

use std::cmp::Reverse;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::identity::{GpuFamily, GpuIdentity};
use crate::metallib::{
    device_serves_kernel, kernel_newest_metal_rank, kernel_serves_device, machine_section,
    FUSED_MLP_STEM, HALF_MMA_KERNEL_STEM, ROW_KERNEL_STEM, SHIPPED_KERNEL_STEM, TENSOR_KERNEL_STEM,
};

/// One family: one job the runtime dispatches, and the kernel files that serve
/// it.
///
/// A family is the unit the routing chooses in. The decode's projection and
/// the block's projection are two families, because they are two jobs with
/// two different costs.
pub struct RouteFamily {
    /// The family's name.
    pub name: &'static str,
    /// The kernel files that serve the family, newest first.
    ///
    /// The last one is the shipped kernel file. Its sidecar names the
    /// architectures and no Metal version, so it excludes no Metal version,
    /// and it is the family's own fallback.
    pub candidates: &'static [&'static str],
}

/// The decode projection family: one row of a projection.
///
/// The decode reads the whole weight for its one row, so the weight's traffic
/// is the decode's traffic.
pub const DECODE_FAMILY: &str = "decode_projection";

/// The block projection family: a block of rows of a projection.
///
/// The block folds the weight once for the whole block, so the weight's
/// traffic falls with the block rather than with the row.
pub const BLOCK_FAMILY: &str = "block_projection";

/// Every family the routing resolves.
///
/// The families are a property of the kernel tree rather than of a device, so
/// they are stated here and not read off a machine. The order is the order the
/// plan reports them in.
pub const ROUTE_FAMILIES: &[RouteFamily] = &[
    RouteFamily {
        name: DECODE_FAMILY,
        candidates: &[ROW_KERNEL_STEM, SHIPPED_KERNEL_STEM],
    },
    RouteFamily {
        name: BLOCK_FAMILY,
        // The half-operand kernel is the block's newest schedule, but it is
        // measured on the M2 Ultra only, so it enters the family behind the
        // tensor kernel: the fallback's tie-break takes the first candidate
        // the device's Metal version admits, and that stays the tensor kernel
        // on a chip no section names. The table is what names the half kernel,
        // and the only section that names it is the M2 Ultra's.
        candidates: &[
            TENSOR_KERNEL_STEM,
            HALF_MMA_KERNEL_STEM,
            SHIPPED_KERNEL_STEM,
        ],
    },
];

/// What the routing reads off a device.
///
/// Two facts: the chip's own generation and the Metal version the device
/// runs. Both are read from the device, and a caller that holds them from
/// somewhere else states them here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFacts {
    /// The chip's own generation, when the device reported one.
    pub architecture: Option<GpuFamily>,
    /// The Metal version the device runs, when it reported one.
    pub metal_version: Option<GpuFamily>,
}

impl DeviceFacts {
    /// The facts a device reports, read off the device.
    ///
    /// A device whose identity could not be read reports neither fact, and
    /// the routing resolves it to the shipped kernels.
    pub fn from_identity(identity: Option<&GpuIdentity>) -> Self {
        match identity {
            Some(identity) => Self {
                architecture: identity.architecture(),
                metal_version: identity.metal_version(),
            },
            None => Self {
                architecture: None,
                metal_version: None,
            },
        }
    }

    /// The facts a caller states, for a device this process does not have.
    ///
    /// The resolution is over facts and not over hardware, so a device that is
    /// not this machine's can be routed without one.
    pub fn stated(architecture: GpuFamily, metal_version: GpuFamily) -> Self {
        Self {
            architecture: Some(architecture),
            metal_version: Some(metal_version),
        }
    }
}

/// Where the plan came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingOrigin {
    /// A table section named the device's chip and Metal version.
    ///
    /// The table is the policy, so the table's choice is the plan's choice.
    Table,
    /// No section named the device, so the newest kernel set the device's own
    /// Metal version supports was taken.
    Fallback,
    /// The device reported no chip or no Metal version.
    ///
    /// The plan is the shipped kernels, because a device that says nothing
    /// about itself is a device nothing is known about.
    Unrouted,
}

impl fmt::Display for RoutingOrigin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Table => write!(formatter, "the table names this machine"),
            Self::Fallback => write!(
                formatter,
                "no section names this chip, so the newest set its Metal version supports was taken"
            ),
            Self::Unrouted => write!(
                formatter,
                "the device reported no chip and no Metal version, so the shipped kernels were taken"
            ),
        }
    }
}

/// One family's chosen kernel file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteChoice {
    /// The family's name.
    pub family: &'static str,
    /// The kernel file stem the family runs on.
    pub kernel: &'static str,
}

/// The routing resolved for one device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingPlan {
    architecture: Option<GpuFamily>,
    metal_version: Option<GpuFamily>,
    origin: RoutingOrigin,
    choices: Vec<RouteChoice>,
}

impl RoutingPlan {
    /// Resolve the routing for one device's facts.
    ///
    /// The resolution is pure: the same facts give the same plan, on every
    /// machine and in every process. The lock is a separate thing, and it is
    /// [`process_plan`].
    ///
    /// # Errors
    ///
    /// Returns [`RoutingError::KernelWithoutFamily`] when the table names a kernel
    /// that no family serves. A table row the routing cannot place is a
    /// policy that cannot be carried out, so it is refused here rather than
    /// silently dropped.
    pub fn resolve(facts: DeviceFacts) -> Result<Self, RoutingError> {
        let (Some(architecture), Some(metal_version)) = (facts.architecture, facts.metal_version)
        else {
            return Ok(Self::unrouted(facts));
        };

        let architecture_name = architecture.name();
        let metal_name = metal_version.name();
        let section = machine_section(architecture_name, metal_name);

        if let Some(kernels) = &section {
            for kernel in kernels {
                if kernel != FUSED_MLP_STEM && !serves_a_family(kernel) {
                    return Err(RoutingError::KernelWithoutFamily {
                        kernel: kernel.clone(),
                    });
                }
            }
        }

        let origin = match &section {
            Some(_) => RoutingOrigin::Table,
            None => RoutingOrigin::Fallback,
        };

        let mut choices = Vec::with_capacity(ROUTE_FAMILIES.len());
        for family in ROUTE_FAMILIES {
            let kernel = match &section {
                Some(kernels) => table_choice(family, kernels, architecture_name, metal_name),
                None => fallback_choice(family, architecture_name, metal_name),
            };
            choices.push(RouteChoice {
                family: family.name,
                kernel,
            });
        }

        Ok(Self {
            architecture: facts.architecture,
            metal_version: facts.metal_version,
            origin,
            choices,
        })
    }

    /// The plan for a device that says nothing about itself.
    fn unrouted(facts: DeviceFacts) -> Self {
        let choices = ROUTE_FAMILIES
            .iter()
            .map(|family| RouteChoice {
                family: family.name,
                kernel: family_base(family),
            })
            .collect();
        Self {
            architecture: facts.architecture,
            metal_version: facts.metal_version,
            origin: RoutingOrigin::Unrouted,
            choices,
        }
    }

    /// The chip's own generation, when the device reported one.
    pub fn architecture(&self) -> Option<GpuFamily> {
        self.architecture
    }

    /// The Metal version the device runs, when it reported one.
    pub fn metal_version(&self) -> Option<GpuFamily> {
        self.metal_version
    }

    /// Whether this machine's table supports the optional fused MLP suffix.
    pub fn supports_fused_mlp(&self) -> bool {
        let Some(arch @ (GpuFamily::Apple8 | GpuFamily::Apple10)) = self.architecture else {
            return false;
        };
        self.metal_version == Some(GpuFamily::Metal4)
            && device_serves_kernel(FUSED_MLP_STEM, arch.name(), "metal4")
            && self.runs(ROW_KERNEL_STEM)
    }

    /// Whether this machine's routing selects the paired single-token
    /// affine 4-bit decode projections.
    pub fn supports_q4_decode_pair(&self) -> bool {
        matches!(
            (self.architecture, self.metal_version),
            (
                Some(GpuFamily::Apple8 | GpuFamily::Apple10),
                Some(GpuFamily::Metal4)
            )
        ) && self.runs(ROW_KERNEL_STEM)
    }

    /// Whether this machine's routing selects the small-M (`M = 2..=16`)
    /// `simdgroup_matrix` affine 4-bit projections (`skinny_qmm`).
    ///
    /// Enabled on Apple8 and Apple10 row-routed machines (on Apple10/M5+,
    /// `skinny_qmm` serves small-M verify and concurrent decode batches while
    /// Metal 4 `q4_matmul_tensor` serves wide `M > 16` prefill blocks).
    pub fn supports_skinny_qmm(&self) -> bool {
        matches!(
            self.architecture,
            Some(GpuFamily::Apple8 | GpuFamily::Apple10)
        ) && self.runs(ROW_KERNEL_STEM)
    }

    /// Whether this machine's routing selects the small-M (`M = 2..=3`)
    /// register-tiled affine 4-bit decode projections (`decode_r2`).
    ///
    /// Enabled on Apple8 and Apple10 row-routed machines.
    pub fn supports_decode_r2(&self) -> bool {
        matches!(
            self.architecture,
            Some(GpuFamily::Apple8 | GpuFamily::Apple10)
        ) && self.runs(ROW_KERNEL_STEM)
    }

    /// Whether this machine's routing selects the Apple8 wide-M (`M >= 64`)
    /// pre-converted FP16-activation affine 4-bit prefill GEMM (`wide_gemm`).
    ///
    /// Hard-gated to Apple8 half-MMA machines that do not run the Metal 4
    /// tensor-operations kernel (i.e., off on Apple10/M5+ and non-Apple8 chips).
    pub fn supports_wide_gemm(&self) -> bool {
        self.architecture == Some(GpuFamily::Apple8)
            && self.runs(HALF_MMA_KERNEL_STEM)
            && !self.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device supports two-pass pre-tiled FP16 `simdgroup_matrix`
    /// matmul (`mma_f32_to_f16` + `f16_matmul_mma_tiled`), decoupled from
    /// Apple8-only [`Self::supports_wide_gemm`].
    ///
    /// Enabled across Apple7+ (`Apple7`, `Apple8`, `Apple9`, `Apple10+`) on
    /// Metal 3 and Metal 4 because `f16_matmul_mma_tiled` is compiled into
    /// baseline `genie.metallib` using portable `simdgroup_half8x8` MMA.
    /// Keeping this predicate separate preserves `supports_wide_gemm()`
    /// unchanged for SafeTensors/MLX models.
    pub fn supports_f16_matmul_mma_tiled(&self) -> bool {
        self.architecture
            .is_some_and(|arch| arch.is_architecture() && arch >= GpuFamily::Apple7)
            && matches!(
                self.metal_version,
                Some(GpuFamily::Metal3 | GpuFamily::Metal4)
            )
    }

    /// Whether this device's GPU architecture family is eligible for automatic
    /// startup-calibrated ANE prefill acceleration (`Apple9`, `Apple10`, and
    /// newer Apple Silicon generations).
    ///
    /// `Apple7` and `Apple8` remain pure GPU by default to avoid IOGPU
    /// interactivity watchdog stalls.
    pub fn supports_ane_prefill(&self) -> bool {
        self.architecture
            .is_some_and(|arch| arch.is_architecture() && arch >= GpuFamily::Apple9)
    }

    /// Resolve the startup-frozen prefill acceleration plan for this device.
    ///
    /// `Apple9+` (M3/M4/M5 and newer Apple Silicon) enables automatic startup
    /// calibration of the ANE prefill lane by default unless
    /// `disable_ane_accelerate` is true; older or unknown families (`Apple7`,
    /// `Apple8`, or unknown) stay on pure GPU unless the explicit experimental
    /// override `GENIE_ANE_FORCE=1` is set (and `disable_ane_accelerate` is
    /// false).
    pub fn prefill_acceleration(&self, disable_ane_accelerate: bool) -> PrefillAccelerationPlan {
        let force_ane = parse_ane_force_env(std::env::var(ANE_FORCE_ENV).ok().as_deref());
        self.prefill_acceleration_with_force(disable_ane_accelerate, force_ane)
    }

    pub(crate) fn prefill_acceleration_with_force(
        &self,
        disable_ane_accelerate: bool,
        force_ane: bool,
    ) -> PrefillAccelerationPlan {
        if !disable_ane_accelerate && (self.supports_ane_prefill() || force_ane) {
            PrefillAccelerationPlan::Ane
        } else {
            PrefillAccelerationPlan::None
        }
    }

    /// Where the plan came from.
    pub fn origin(&self) -> RoutingOrigin {
        self.origin
    }

    /// Every family's chosen kernel, in the order the families are declared.
    pub fn choices(&self) -> &[RouteChoice] {
        &self.choices
    }

    /// The kernel file the family runs on.
    ///
    /// Returns `None` for a family the plan does not carry.
    pub fn kernel_for(&self, family: &str) -> Option<&'static str> {
        self.choices
            .iter()
            .find(|choice| choice.family == family)
            .map(|choice| choice.kernel)
    }

    /// Whether the routing runs this kernel file.
    ///
    /// The answer is the plan's, and it is the same for every request. A
    /// kernel file no family chose does not run.
    pub fn runs(&self, kernel: &str) -> bool {
        self.choices.iter().any(|choice| choice.kernel == kernel)
    }
}

/// Startup-frozen prefill co-processor acceleration plan.
///
/// Resolved once from the device's GPU family and `--no-ane-accelerate`
/// at startup and held for the process's life:
/// - `Apple9+` (M3 / M4 / M5 and newer): eligible for the Neural Engine FFN
///   co-prefill lane by default; startup Roofline calibration enables the lane
///   on dense FFN models only when predicted net gain meets the threshold and
///   UMA memory headroom holds (`--no-ane-accelerate` forces pure GPU).
/// - `Apple7` / `Apple8` (M1 / M2): pure GPU (ANE hard-disabled to avoid
///   IOGPU interactivity watchdog stalls).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillAccelerationPlan {
    /// Pure GPU prefill without ANE co-execution.
    None,
    /// GPU + Apple Neural Engine FFN co-prefill lane.
    Ane,
}

impl PrefillAccelerationPlan {
    /// Short human-readable label for startup logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "gpu",
            Self::Ane => "ane",
        }
    }
}

impl fmt::Display for RoutingPlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let architecture = self.architecture.map_or("none", GpuFamily::name);
        let metal_version = self.metal_version.map_or("none", GpuFamily::name);
        write!(
            formatter,
            "routing: chip {architecture}, metal version {metal_version}, "
        )?;
        let mut first = true;
        for choice in &self.choices {
            if !first {
                write!(formatter, ", ")?;
            }
            first = false;
            write!(formatter, "{} -> {}", choice.family, choice.kernel)?;
        }
        write!(formatter, " ({})", self.origin)
    }
}

/// The kernel file the table names for one family.
///
/// The table names the kernels a machine runs, and a family takes the one the
/// table names for it. A family the table says nothing about keeps its own
/// shipped kernel, and a family whose named kernel the sidecar excludes keeps
/// it too.
fn table_choice(
    family: &RouteFamily,
    kernels: &[String],
    architecture: &str,
    metal_version: &str,
) -> &'static str {
    let base = family_base(family);
    for candidate in family.candidates {
        // The shipped kernel is the family's own fallback, so a table entry
        // that names it changes nothing.
        if *candidate == base {
            continue;
        }
        if kernels.iter().any(|named| named == candidate) {
            return if kernel_serves_device(candidate, architecture, metal_version) {
                candidate
            } else {
                base
            };
        }
    }
    base
}

/// The kernel file the fallback names for one family.
///
/// The fallback is the newest kernel set the device's own Metal version
/// supports. The newest candidate is the one whose sidecar names the highest
/// Metal version, and a candidate the sidecar excludes does not run on the
/// device, so the next candidate is taken.
fn fallback_choice(family: &RouteFamily, architecture: &str, metal_version: &str) -> &'static str {
    let mut ordered: Vec<&'static str> = family.candidates.to_vec();
    // The sort is stable, so two candidates that need the same Metal version
    // keep the order the family declares.
    ordered.sort_by_key(|candidate| Reverse(kernel_newest_metal_rank(candidate)));
    for candidate in ordered {
        if kernel_serves_device(candidate, architecture, metal_version) {
            return candidate;
        }
    }
    family_base(family)
}

/// The shipped kernel file of one family.
///
/// It is the last candidate, and it is the one that serves every device the
/// tree names.
fn family_base(family: &RouteFamily) -> &'static str {
    family
        .candidates
        .last()
        .copied()
        .unwrap_or(SHIPPED_KERNEL_STEM)
}

/// Whether a kernel file serves at least one family.
fn serves_a_family(kernel: &str) -> bool {
    ROUTE_FAMILIES
        .iter()
        .any(|family| family.candidates.contains(&kernel))
}

/// Why the routing could not be resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutingError {
    /// The table names a kernel file that no family serves.
    KernelWithoutFamily {
        /// The kernel file the table named.
        kernel: String,
    },
}

impl fmt::Display for RoutingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KernelWithoutFamily { kernel } => write!(
                formatter,
                "the machine table names the kernel {kernel}, and no family serves it"
            ),
        }
    }
}

impl std::error::Error for RoutingError {}

/// The plan this process runs with.
///
/// It is resolved once, from the facts the first device reports, and every
/// later device reads the same plan. A process that opens two devices pays
/// for one resolution.
///
/// The outcome is cached rather than the plan alone, so a table the routing
/// cannot carry out fails the same way for every caller.
static PROCESS_PLAN: OnceLock<Result<RoutingPlan, RoutingError>> = OnceLock::new();

/// How many times this process resolved its routing plan.
///
/// The plan is resolved once and held, so this is one for the life of the
/// process. It is the lock's own evidence, and it is published so the lock can
/// be checked rather than believed.
static RESOLUTIONS: AtomicUsize = AtomicUsize::new(0);

/// The plan for this process, resolved once and held.
///
/// The first caller resolves it from the facts the device reports, and the
/// resolution is logged when it happens, so the log carries one line for the
/// process. Every later caller reads the same plan.
///
/// A caller that wants a plan for a device this process does not have
/// resolves one with [`RoutingPlan::resolve`] instead. That resolution is not
/// cached and does not count here, because it is not this process's plan.
pub fn process_plan(facts: DeviceFacts) -> Result<&'static RoutingPlan, RoutingError> {
    let cached = PROCESS_PLAN.get_or_init(|| {
        let plan = RoutingPlan::resolve(facts)?;
        RESOLUTIONS.fetch_add(1, Ordering::Relaxed);
        crate::log_debug!(crate::log::LogDomain::Metal, "{plan}");
        Ok(plan)
    });
    match cached {
        Ok(plan) => Ok(plan),
        Err(error) => Err(error.clone()),
    }
}

/// How many times this process resolved its routing plan.
///
/// One for the life of the process: the plan is resolved once and held.
pub fn resolution_count() -> usize {
    RESOLUTIONS.load(Ordering::Relaxed)
}

/// The kernel families the routing resolves, with their candidates.
///
/// This is the tree the routing chooses in, and it is stated here so a caller
/// can read what the plan chose without reading the plan's own fields.
pub fn families() -> &'static [RouteFamily] {
    ROUTE_FAMILIES
}

/// Environment variable that explicitly opts into the experimental ANE prefill
/// lane on non-Apple9 hardware (ignored when `--no-ane-accelerate` is active).
pub const ANE_FORCE_ENV: &str = "GENIE_ANE_FORCE";

/// Parse `GENIE_ANE_FORCE` into an opt-in boolean (`1`/`true`/`yes`/`on`).
pub(crate) fn parse_ane_force_env(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|val| {
        matches!(
            val.to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Environment variable that disables optional kernel or execution paths.
///
/// Value is a comma-separated list of tokens: `fused_mlp`, `q4_decode_pair`,
/// `gdn_decode_opt`, `skinny_qmm`, `decode_r2`, `multirow_attn`,
/// `prefill_attn_mma`, `decode_batch`, `wide_gemm`.
pub const KERNEL_DISABLE_ENV: &str = "GENIE_KERNEL_DISABLE";

/// Chip-agnostic kernel capability overrides parsed from `GENIE_KERNEL_DISABLE`.
///
/// Each flag disables an optional optimized kernel or execution path so
/// internal benchmarks and diagnostics can compare against the baseline path
/// without chip-specific CLI flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelOverrides {
    /// Disable the two-dispatch fused decode MLP suffix.
    pub disable_fused_mlp: bool,
    /// Disable paired single-token affine 4-bit decode projections.
    pub disable_q4_decode_pair: bool,
    /// Disable single-token Gated DeltaNet decode optimizations.
    pub disable_gdn_decode_opt: bool,
    /// Disable Apple8 small-M (`M = 2..=16`) `simdgroup_matrix` Q4 projections.
    pub disable_skinny_qmm: bool,
    /// Disable Apple8 small-M (`M = 2..=3`) register-tiled Q4 decode projections.
    pub disable_decode_r2: bool,
    /// Disable paged multi-row (`q_len = 2..=16`) MMA decode attention.
    pub disable_multirow_attn: bool,
    /// Disable paged tiled MMA causal prefill attention (`q_len >= 16`).
    pub disable_prefill_attn_mma: bool,
    /// Disable multi-request batched decode forward in the resident engine.
    pub disable_decode_batch: bool,
    /// Disable Apple8 wide-M (`M >= 64`) pre-converted FP16 prefill Q4 GEMM.
    pub disable_wide_gemm: bool,
}

impl KernelOverrides {
    /// Parse comma-separated capability tokens (case-insensitive, trimmed).
    ///
    /// Recognized tokens: `fused_mlp`, `q4_decode_pair`, `gdn_decode_opt`,
    /// `skinny_qmm`, `decode_r2` (legacy alias `decode_m2`), `multirow_attn`,
    /// `prefill_attn_mma`, `decode_batch`, `wide_gemm`.
    /// Empty and unknown tokens are ignored.
    pub fn parse(raw: &str) -> Self {
        let mut overrides = Self::default();
        for token in raw.split(',') {
            match token.trim().to_ascii_lowercase().as_str() {
                "fused_mlp" => overrides.disable_fused_mlp = true,
                "q4_decode_pair" => overrides.disable_q4_decode_pair = true,
                "gdn_decode_opt" => overrides.disable_gdn_decode_opt = true,
                "skinny_qmm" => overrides.disable_skinny_qmm = true,
                "decode_r2" | "decode_m2" => overrides.disable_decode_r2 = true,
                "multirow_attn" => overrides.disable_multirow_attn = true,
                "prefill_attn_mma" => overrides.disable_prefill_attn_mma = true,
                "decode_batch" => overrides.disable_decode_batch = true,
                "wide_gemm" => overrides.disable_wide_gemm = true,
                _ => {}
            }
        }
        overrides
    }

    /// Read `GENIE_KERNEL_DISABLE` from the process environment.
    pub fn from_env() -> Self {
        match std::env::var(KERNEL_DISABLE_ENV) {
            Ok(raw) => Self::parse(&raw),
            Err(_) => Self::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DeviceFacts, KernelOverrides, RoutingPlan};
    use crate::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};

    #[test]
    fn kernel_overrides_parse_handles_empty_whitespace_case_and_unknown_tokens() {
        assert_eq!(KernelOverrides::parse(""), KernelOverrides::default());
        assert_eq!(KernelOverrides::parse(" ,  , "), KernelOverrides::default());
        assert_eq!(
            KernelOverrides::parse("unknown, other_kernel"),
            KernelOverrides::default()
        );

        assert_eq!(
            KernelOverrides::parse("fused_mlp"),
            KernelOverrides {
                disable_fused_mlp: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse("  Skinny_Qmm "),
            KernelOverrides {
                disable_skinny_qmm: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse("  Decode_R2 "),
            KernelOverrides {
                disable_decode_r2: true,
                ..KernelOverrides::default()
            }
        );
        // Legacy alias preserved for backward compatibility.
        assert_eq!(
            KernelOverrides::parse("  Decode_M2 "),
            KernelOverrides {
                disable_decode_r2: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse("  Multirow_Attn "),
            KernelOverrides {
                disable_multirow_attn: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse("  Prefill_Attn_Mma "),
            KernelOverrides {
                disable_prefill_attn_mma: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse("  Decode_Batch "),
            KernelOverrides {
                disable_decode_batch: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse("  Wide_Gemm "),
            KernelOverrides {
                disable_wide_gemm: true,
                ..KernelOverrides::default()
            }
        );

        assert_eq!(
            KernelOverrides::parse(
                "  FUSED_MLP , q4_decode_pair, unknown , Gdn_Decode_Opt , SKINNY_QMM , decode_r2 , multirow_attn , PREFILL_ATTN_MMA , DECODE_BATCH , Wide_Gemm "
            ),
            KernelOverrides {
                disable_fused_mlp: true,
                disable_q4_decode_pair: true,
                disable_gdn_decode_opt: true,
                disable_skinny_qmm: true,
                disable_decode_r2: true,
                disable_multirow_attn: true,
                disable_prefill_attn_mma: true,
                disable_decode_batch: true,
                disable_wide_gemm: true,
            }
        );
    }

    #[test]
    fn routing_plan_supports_wide_gemm_only_on_apple8_half_mma_devices() {
        for arch in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            for metal in [None, Some(Metal3), Some(Metal4)] {
                let plan = RoutingPlan::resolve(DeviceFacts {
                    architecture: arch,
                    metal_version: metal,
                })
                .expect("routing resolves");
                let expected = arch == Some(Apple8) && metal == Some(Metal4);
                assert_eq!(
                    plan.supports_wide_gemm(),
                    expected,
                    "arch={arch:?}, metal={metal:?}"
                );
            }
        }
    }

    #[test]
    fn routing_plan_supports_f16_matmul_mma_tiled_cross_family_without_changing_wide_gemm() {
        for arch in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            for metal in [None, Some(Metal3), Some(Metal4)] {
                let plan = RoutingPlan::resolve(DeviceFacts {
                    architecture: arch,
                    metal_version: metal,
                })
                .expect("routing resolves");
                let expected_tiled = matches!(arch, Some(Apple7 | Apple8 | Apple9 | Apple10))
                    && matches!(metal, Some(Metal3 | Metal4));
                assert_eq!(
                    plan.supports_f16_matmul_mma_tiled(),
                    expected_tiled,
                    "supports_f16_matmul_mma_tiled arch={arch:?}, metal={metal:?}"
                );
                let expected_wide = arch == Some(Apple8) && metal == Some(Metal4);
                assert_eq!(
                    plan.supports_wide_gemm(),
                    expected_wide,
                    "supports_wide_gemm must stay unchanged for arch={arch:?}, metal={metal:?}"
                );
            }
        }
    }

    #[test]
    fn routing_plan_supports_skinny_qmm_on_apple8_and_apple10_row_routed_devices() {
        for arch in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            for metal in [None, Some(Metal3), Some(Metal4)] {
                let plan = RoutingPlan::resolve(DeviceFacts {
                    architecture: arch,
                    metal_version: metal,
                })
                .expect("routing resolves");
                let expected = matches!(arch, Some(Apple8 | Apple10))
                    && matches!(metal, Some(Metal3 | Metal4));
                assert_eq!(
                    plan.supports_skinny_qmm(),
                    expected,
                    "arch={arch:?}, metal={metal:?}"
                );
                assert_eq!(
                    plan.supports_decode_r2(),
                    expected,
                    "decode_r2 arch={arch:?}, metal={metal:?}"
                );
            }
        }
    }

    #[test]
    fn routing_plan_enables_ane_prefill_on_apple9_and_newer_unless_disabled() {
        for arch in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            let plan = RoutingPlan::resolve(DeviceFacts {
                architecture: arch,
                metal_version: Some(Metal4),
            })
            .expect("routing resolves");
            let expected_eligible = matches!(arch, Some(Apple9 | Apple10));
            assert_eq!(
                plan.supports_ane_prefill(),
                expected_eligible,
                "supports_ane_prefill for arch={arch:?}"
            );
            let expected_default = if expected_eligible {
                super::PrefillAccelerationPlan::Ane
            } else {
                super::PrefillAccelerationPlan::None
            };
            assert_eq!(
                plan.prefill_acceleration_with_force(false, false),
                expected_default,
                "default prefill plan for arch={arch:?}"
            );
            assert_eq!(
                plan.prefill_acceleration_with_force(true, false),
                super::PrefillAccelerationPlan::None,
                "disabled prefill plan for arch={arch:?}"
            );
            assert_eq!(
                plan.prefill_acceleration_with_force(false, true),
                super::PrefillAccelerationPlan::Ane,
                "forced prefill plan for arch={arch:?}"
            );
            assert_eq!(
                plan.prefill_acceleration_with_force(true, true),
                super::PrefillAccelerationPlan::None,
                "disable_ane_accelerate beats force_ane for arch={arch:?}"
            );
        }
    }

    #[test]
    fn routing_plan_never_routes_apple9_metal4_to_tensor_kernel() {
        for arch in [Apple7, Apple8, Apple9] {
            for metal in [Metal3, Metal4] {
                let plan = RoutingPlan::resolve(DeviceFacts::stated(arch, metal))
                    .expect("routing resolves");
                assert!(
                    !plan.runs(super::TENSOR_KERNEL_STEM),
                    "non-Apple10 chip {arch:?} on {metal:?} must never route to nn_linear_tensor"
                );
            }
        }
        let apple9_m4 = RoutingPlan::resolve(DeviceFacts::stated(Apple9, Metal4))
            .expect("apple9 metal4 resolves");
        assert_eq!(apple9_m4.origin(), super::RoutingOrigin::Table);
        assert_eq!(
            apple9_m4.kernel_for(super::DECODE_FAMILY),
            Some(super::ROW_KERNEL_STEM)
        );
        assert_eq!(
            apple9_m4.kernel_for(super::BLOCK_FAMILY),
            Some(super::SHIPPED_KERNEL_STEM)
        );
        let apple10_m4 = RoutingPlan::resolve(DeviceFacts::stated(Apple10, Metal4))
            .expect("apple10 metal4 resolves");
        assert!(apple10_m4.runs(super::TENSOR_KERNEL_STEM));
    }

    #[test]
    fn parse_ane_force_env_requires_explicit_truthy_token() {
        assert!(!super::parse_ane_force_env(None));
        assert!(!super::parse_ane_force_env(Some("")));
        assert!(!super::parse_ane_force_env(Some("0")));
        assert!(!super::parse_ane_force_env(Some("false")));
        assert!(!super::parse_ane_force_env(Some("off")));
        assert!(!super::parse_ane_force_env(Some("random")));
        assert!(super::parse_ane_force_env(Some("1")));
        assert!(super::parse_ane_force_env(Some(" 1 ")));
        assert!(super::parse_ane_force_env(Some("true")));
        assert!(super::parse_ane_force_env(Some("YES")));
        assert!(super::parse_ane_force_env(Some("On")));
    }

    #[test]
    fn metal3_routing_resolves_cleanly_across_apple7_through_apple10_without_tensor_library() {
        for arch in [Apple7, Apple8, Apple9, Apple10] {
            let plan = RoutingPlan::resolve(DeviceFacts::stated(arch, Metal3))
                .expect("Metal 3 routing must resolve cleanly");
            assert_eq!(
                plan.origin(),
                super::RoutingOrigin::Fallback,
                "Metal 3 chip {arch:?} resolves via Metal 3 fallback"
            );
            assert_eq!(
                plan.kernel_for(super::DECODE_FAMILY),
                Some(super::ROW_KERNEL_STEM),
                "Metal 3 chip {arch:?} routes decode_projection to nn_linear_row"
            );
            assert_eq!(
                plan.kernel_for(super::BLOCK_FAMILY),
                Some(super::SHIPPED_KERNEL_STEM),
                "Metal 3 chip {arch:?} routes block_projection to universal nn_linear"
            );
            assert!(
                !plan.runs(super::TENSOR_KERNEL_STEM),
                "Metal 3 chip {arch:?} must never load or run nn_linear_tensor"
            );
            assert!(
                !plan.runs(super::HALF_MMA_KERNEL_STEM),
                "Metal 3 chip {arch:?} must not route to metal4-gated nn_linear_half"
            );
            assert!(!plan.supports_fused_mlp());
            assert!(!plan.supports_q4_decode_pair());
            assert!(!plan.supports_wide_gemm());
            let expected_skinny = matches!(arch, Apple8 | Apple10);
            assert_eq!(plan.supports_skinny_qmm(), expected_skinny);
            assert_eq!(plan.supports_decode_r2(), expected_skinny);
        }
    }
}
