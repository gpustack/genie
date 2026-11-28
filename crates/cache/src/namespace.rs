//! The identities that decide whether two requests may share a prefix.
//!
//! A namespace is the cache's partition key. Four identities make it up, and
//! **every** one of them has to agree before one request can see another's
//! pages:
//!
//! 1. the model identity,
//! 2. the weight-representation identity,
//! 3. the state-layout identity,
//! 4. the cache salt.
//!
//! The salt is not decoration. Two requests can share a model and still have to
//! stay apart, and the salt is how they say so.
//!
//! The four are kept as separate named fields rather than folded into one
//! digest, because a refusal has to be able to say *which* identity disagreed.
//! A digest answers "same or not" and nothing more.

use std::fmt;

/// One of the four identities a namespace is built from.
///
/// The order is fixed, so a pair that differs in more than one place reports the
/// same reason every time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NamespaceIdentity {
    /// The model.
    Model,
    /// How the weights are represented.
    Weights,
    /// How the per-layer state is laid out.
    Layout,
    /// The caller's own salt.
    Salt,
}

impl fmt::Display for NamespaceIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Model => "model",
            Self::Weights => "weight representation",
            Self::Layout => "state layout",
            Self::Salt => "cache salt",
        };
        formatter.write_str(name)
    }
}

/// The partition key of the cache tree.
///
/// Two requests share a tree only when all four identities are equal. Equality
/// is what the tree indexes on; [`Namespace::disagreement`] is what a refusal
/// reports, so the caller learns which identity to fix rather than that
/// something, somewhere, differed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Namespace {
    model: String,
    weights: String,
    layout: String,
    salt: String,
}

impl Namespace {
    /// A namespace with no salt yet.
    ///
    /// An empty salt is a real salt, not an absent one: it is the tree every
    /// request lands in until a caller chooses to partition further.
    pub fn new(
        model: impl Into<String>,
        weights: impl Into<String>,
        layout: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            weights: weights.into(),
            layout: layout.into(),
            salt: String::new(),
        }
    }

    /// The same three identities, partitioned by `salt`.
    pub fn with_salt(self, salt: impl Into<String>) -> Self {
        Self {
            salt: salt.into(),
            ..self
        }
    }

    /// The model identity.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The weight-representation identity.
    pub fn weights(&self) -> &str {
        &self.weights
    }

    /// The state-layout identity.
    pub fn layout(&self) -> &str {
        &self.layout
    }

    /// The caller's salt.
    pub fn salt(&self) -> &str {
        &self.salt
    }

    /// Which identity separates `self` from `other`, or `None` when the two
    /// name the same tree.
    ///
    /// The identities are examined in a fixed order, so a pair that differs in
    /// several places always reports the first of them. A caller fixing a
    /// mismatch only needs to be told one thing to look at.
    pub fn disagreement(&self, other: &Namespace) -> Option<NamespaceIdentity> {
        let candidates = [
            (NamespaceIdentity::Model, &self.model, &other.model),
            (NamespaceIdentity::Weights, &self.weights, &other.weights),
            (NamespaceIdentity::Layout, &self.layout, &other.layout),
            (NamespaceIdentity::Salt, &self.salt, &other.salt),
        ];
        candidates
            .into_iter()
            .find(|(_, mine, theirs)| mine != theirs)
            .map(|(identity, _, _)| identity)
    }
}

#[cfg(test)]
mod tests {
    use super::{Namespace, NamespaceIdentity};

    fn namespace() -> Namespace {
        Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-a")
    }

    #[test]
    fn four_identical_namespaces_name_one_tree() {
        assert_eq!(namespace(), namespace());
        assert_eq!(namespace().disagreement(&namespace()), None);
    }

    #[test]
    fn a_different_model_separates_two_trees() {
        let other =
            Namespace::new("qwen3.5-27b-draft", "affine4-g64", "gdn48-full16").with_salt("agent-a");
        assert_ne!(namespace(), other);
        assert_eq!(
            namespace().disagreement(&other),
            Some(NamespaceIdentity::Model)
        );
    }

    #[test]
    fn a_different_weight_representation_separates_two_trees() {
        let other =
            Namespace::new("qwen3.5-27b", "affine4-g32", "gdn48-full16").with_salt("agent-a");
        assert_ne!(namespace(), other);
        assert_eq!(
            namespace().disagreement(&other),
            Some(NamespaceIdentity::Weights)
        );
    }

    #[test]
    fn a_different_state_layout_separates_two_trees() {
        let other =
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn32-full32").with_salt("agent-a");
        assert_ne!(namespace(), other);
        assert_eq!(
            namespace().disagreement(&other),
            Some(NamespaceIdentity::Layout)
        );
    }

    #[test]
    fn a_different_salt_separates_two_trees() {
        let other =
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-b");
        assert_ne!(namespace(), other);
        assert_eq!(
            namespace().disagreement(&other),
            Some(NamespaceIdentity::Salt)
        );
    }

    #[test]
    fn the_disagreement_names_the_identity_that_differs() {
        // The name is what a refusal prints, so it has to be the word the
        // caller thinks in rather than an enum variant.
        assert_eq!(NamespaceIdentity::Model.to_string(), "model");
        assert_eq!(
            NamespaceIdentity::Weights.to_string(),
            "weight representation"
        );
        assert_eq!(NamespaceIdentity::Layout.to_string(), "state layout");
        assert_eq!(NamespaceIdentity::Salt.to_string(), "cache salt");
    }

    #[test]
    fn an_absent_salt_is_itself_a_salt() {
        // A namespace with no salt must not compare equal to one that carries
        // an empty string at some other position, and must not compare equal to
        // every salted namespace.
        let unsalted = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16");
        assert_eq!(unsalted.salt(), "");
        assert_ne!(unsalted, namespace());
        assert_eq!(
            unsalted.disagreement(&namespace()),
            Some(NamespaceIdentity::Salt)
        );
    }

    #[test]
    fn a_pair_that_differs_twice_reports_the_same_reason_every_time() {
        let other =
            Namespace::new("qwen3.5-27b-draft", "bf16", "gdn48-full16").with_salt("agent-a");
        let first = namespace().disagreement(&other);
        let second = other.disagreement(&namespace());
        assert_eq!(first, Some(NamespaceIdentity::Model));
        assert_eq!(second, Some(NamespaceIdentity::Model));
    }

    #[test]
    fn every_identity_is_readable_back() {
        let namespace = namespace();
        assert_eq!(namespace.model(), "qwen3.5-27b");
        assert_eq!(namespace.weights(), "affine4-g64");
        assert_eq!(namespace.layout(), "gdn48-full16");
        assert_eq!(namespace.salt(), "agent-a");
    }
}
