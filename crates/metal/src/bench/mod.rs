//! The bandwidth probe and the measurement it produces.
//!
//! [`probe`] holds the probe itself: the device work, the checks on what the
//! device returned, and the payload it emits. A caller runs it through the
//! `bandwidth_probe` binary, which is the entry the S01 specification names.

pub mod probe;
