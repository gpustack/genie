//! The validation gate and the switch protocol.
//!
//! This module is the proof and the deployment, kept apart.
//!
//! **The proof** is the gate. A candidate is run in its own process, against
//! a frozen reference, by an evaluator the candidate cannot reach: it never
//! sees the expected outputs, it is never told the deadline, and it cannot
//! write the verdict. The comparison happens in the parent, and the parent
//! owns the clock.
//!
//! **The deployment** is the switch. A candidate that passed the gate
//! replaces the baseline at a request boundary. A request that is already
//! running keeps the handle it started with, and a swap that fails falls
//! back to the previous handle.
//!
//! The modules divide as follows.
//!
//! | Module | What it holds |
//! | --- | --- |
//! | [`types`] | the vocabulary: operators, shapes, dtypes, strides, thresholds |
//! | [`case`] | the cases and the deterministic source they come from |
//! | [`operators`] | the operator profiles and the frozen semantics |
//! | [`equivalence`] | the numeric comparison and its rules |
//! | [`reference`] | the frozen reference and the registry that holds it |
//! | [`canary`] | the held-out set |
//! | [`stateful`] | the state layout, the snapshot and the transaction ledger |

// The float encoding that lets a record hold a NaN and a negative zero.
pub(crate) mod bits;
pub mod canary;
pub mod case;
pub mod equivalence;
pub mod gate;
pub mod key;
pub mod operators;
pub mod q6_q8_affine;
pub mod reference;
pub mod replay;
pub mod shadow;
pub mod stateful;
pub mod switch;
pub mod types;
pub mod worker;
