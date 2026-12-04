//! The speculative decoding block loop and its policy.
//!
//! The feature is dark until a caller turns it on, and this crate is where that
//! decision is made rather than scattered through the engine. Nothing here
//! touches a device; the drafter's arithmetic lives in `dflash2` and the
//! kernels live in `metal`.
//!
//! # What crosses the device boundary
//!
//! One thing, and it is small. A block's result is its anchor token, at most
//! `block_size - 1` proposal ids, and the counts the loop needs. A full
//! vocabulary logits row and a full hidden row never move to the host per row,
//! because that cost is exactly what the drafter exists to avoid. The drafter
//! scores a vocabulary-sized table on the device and hands back ids.
//!
//! # A discarded block is not a short block
//!
//! A block whose walk produced fewer proposals than the configured floor is
//! dropped whole. Returning the partial proposals would make a failed round
//! look like a productive one, and the acceptance rate a policy reads would be
//! measuring the wrong thing.

pub mod block_loop;
pub mod draft;
pub mod gate;
pub mod lookup;
pub mod policy;
pub mod selector;
pub mod tree;
pub mod verify_budget;

pub use block_loop::{decide, round, Outcome, Rewind, Round};
pub use dflash2::model::DraftMode;
pub use dflash2::selector::{
    best_first_tree, best_first_tree_from_positions, DraftTree, LookupAcceptance, LookupAgreement,
    LookupFeedbackMeta, LookupObservation,
};
pub use draft::{BlockProposal, DraftBlock, DraftError};
pub use gate::{DeviceReport, GateBytes, GateDecision, MemoryGate, HEADROOM_BYTES, SPEC_FORCE_ENV};
pub use lookup::{
    degrade, find_longest_suffix_match, Degraded, Lookup, LookupError, LookupIndex, LookupWindow,
    SuffixMatch, DEFAULT_LOOKUP_WINDOW_TOKENS, DEFAULT_WINDOW, MAX_SUFFIX_MATCH_TOKENS,
    MIN_SUFFIX_MATCH_TOKENS,
};
#[cfg(feature = "acceptance")]
pub use policy::PolicyObservation;
pub use policy::{Decision, Enablement, Enabler, Policy, PolicyError, Sample};
pub use selector::{from_selection, propose, Proposal};
pub use tree::{verify_tree_greedy, verify_tree_greedy_with_stops, TreeVerifyOutcome};
pub use verify_budget::{
    kv_passes_for_rows, CostLine, KvPassCostTracker, LaneVerifyInput, VerifyBudget,
    VerifyBudgetConfig, VerifyBudgetPlan, VerifyCostRegime, KV_PASS_BLOCK_ROWS, KV_PASS_DECAY,
    MAX_VERIFY_LANES,
};
