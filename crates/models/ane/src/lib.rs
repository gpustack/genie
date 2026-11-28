//! The Neural Engine experiment lane.
//!
//! The Neural Engine is an **optional experiment lane**. It is default-off,
//! it never runs on the main path, and it earns no place in the engine until
//! a candidate beats the GPU on a measured device and passes the validation
//! gate that S11 owns.
//!
//! This crate is the lane's harness. It does three things:
//!
//! 1. It writes a Core ML package from Rust. A gated feed-forward block
//!    becomes an MLProgram, with no Python converter in the build and no
//!    pre-built artifact in the repository.
//! 2. It dispatches that program on a chosen compute unit and reads the
//!    result back as numbers.
//! 3. It states, in machine-readable form, **which hardware did the work**.
//!
//! The third point is the one that matters. Core ML treats the Neural
//! Engine as a preference rather than a demand: a program asked to run on
//! `CPU_AND_NE` may run on the GPU, on the CPU, or on both, and it may do
//! so without an error. A harness that reports "the arm ran" is reporting
//! nothing. **A silent fallback is a failed experiment, not a pass.**
//!
//! # The default-off contract
//!
//! The Core ML binding is behind the crate feature `ane`, which is off by
//! default. A default build of the workspace does not resolve the binding,
//! does not link the framework, and cannot dispatch. The device program is
//! not built at all without the feature, so a build states on its command
//! line whether it could have reached the Neural Engine.
//!
//! Everything else in this crate — the package writer, the reference
//! computation, the comparison, the vision bucket mapping — is plain host
//! code and is tested on any machine.
//!
//! # The boundary with the engine
//!
//! Nothing here is wired into the engine. `crates/engine` is owned by S04,
//! `crates/metal` by S01 and S11, and `crates/vision` by S09; this crate
//! changes none of them. The lane is a program the coordinator runs by hand.
//!
//! # What the numbers mean
//!
//! The reported latency is the wall time around Core ML's whole `predict`
//! call. It includes the framework's own work and its cooperation with the
//! CPU. It is an **end-to-end predict latency**, not a hardware dispatch
//! overhead, and it is not a kernel time.

pub mod calibration;
pub mod conv;
pub mod ffn;
pub mod hadamard;
pub mod inspect;
pub mod mil;
pub mod mil_text;
pub mod package;
pub mod proto;
pub mod report;
pub mod stage_ref;

#[cfg(feature = "ane")]
pub mod evidence;
#[cfg(feature = "ane")]
pub mod runtime;

// The prefill lane: the private AppleNeuralEngine interface, the IOSurface
// staging it reads, and the executor the model's FFN calls into. Like the
// Core ML lane it is additive — a default build compiles none of it.
#[cfg(feature = "ane-prefill")]
pub mod prefill;
#[cfg(feature = "ane-prefill")]
pub mod private;

pub mod tower;
pub mod vision;

pub use conv::{ConvGeometry, ConvWeights};
pub use ffn::{
    compare, reference, synthetic_input, synthetic_weights, Difference, Geometry, Rng, Weights,
    CHANNEL_SHARES, DEFAULT_HIDDEN_SIZE, DEFAULT_INTERMEDIATE_SIZE, ROW_BUCKETS,
};
pub use mil::{DataType, Operation, Program, TensorType, Value};
pub use package::{Package, PackageError};
pub use tower::{
    precision_verdict, reference as tower_reference, Activation, PrecisionVerdict, TowerGeometry,
    TowerStage, TowerWeights,
};
pub use vision::{Bucket, VisionMapping, VisionOp, VisionVerdict};
