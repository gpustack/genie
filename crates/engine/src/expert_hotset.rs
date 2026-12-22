//! Shared cold-tier `expert-hotset.json` (v1/v2) startup loading, prewarming,
//! and periodic + shutdown persistence helpers for streamed MoE engines.

use std::path::{Path, PathBuf};

pub(crate) use inkling2::model::{
    ExpertHotsetProfile, ExpertHotsetTracker, EXPERT_HOTSET_FILENAME,
};
#[cfg(test)]
pub(crate) use inkling2::model::{LayerHotset, EXPERT_HOTSET_VERSION};
use inkling2::ExpertResidencyPolicy;

/// Load and validate a persisted v1/v2 [`ExpertHotsetProfile`] from cold-tier
/// storage *before* opening a MoE model so concave marginal-miss-bytes slot
/// allocation (`distribute_layer_slots_with_hotset`) runs at startup.
///
/// Returns `None` under [`ExpertResidencyPolicy::ForceResident`] or when
/// `cold_dir` is `None`/empty, or fail-open on any missing/corrupt/mismatched
/// profile. Checks each namespace-scoped root in `scoped_roots` first, then
/// falls back to `cold_dir/expert-hotset.json`.
pub(crate) fn load_startup_hotset_profile(
    policy: ExpertResidencyPolicy,
    cold_dir: Option<&Path>,
    scoped_roots: &[PathBuf],
    weights_digest: &str,
    num_layers: usize,
    num_experts: usize,
    top_k: usize,
) -> Option<ExpertHotsetProfile> {
    if matches!(policy, ExpertResidencyPolicy::ForceResident) {
        return None;
    }
    let base_root = cold_dir?;
    if base_root.as_os_str().is_empty() || num_layers == 0 || num_experts == 0 || top_k == 0 {
        return None;
    }
    for root in scoped_roots {
        let path = root.join(EXPERT_HOTSET_FILENAME);
        if let Some(profile) = ExpertHotsetProfile::load_validated_with_top_k(
            &path,
            weights_digest,
            num_layers,
            num_experts,
            top_k,
        ) {
            return Some(profile);
        }
    }
    let fallback = base_root.join(EXPERT_HOTSET_FILENAME);
    ExpertHotsetProfile::load_validated_with_top_k(
        &fallback,
        weights_digest,
        num_layers,
        num_experts,
        top_k,
    )
}

/// Build an [`ExpertHotsetTracker`] bound to `cold_root/expert-hotset.json`
/// when the model is running in streamed mode and a cold-tier root is active,
/// and prewarm free `Probation` slots from `startup_profile` (falling back to
/// reading `cold_root/expert-hotset.json` if `startup_profile` was `None`).
///
/// Always returns `None` under [`ExpertResidencyPolicy::ForceResident`], when
/// `!is_streamed`, or when `cold_root` is `None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn init_hotset_tracker_and_prewarm<F>(
    model_name: &'static str,
    is_streamed: bool,
    policy: ExpertResidencyPolicy,
    cold_root: Option<&Path>,
    weights_digest: &str,
    geometry: Option<(usize, usize, usize)>,
    startup_profile: Option<&ExpertHotsetProfile>,
    prewarm_fn: F,
) -> Option<ExpertHotsetTracker>
where
    F: FnOnce(&ExpertHotsetProfile) -> usize,
{
    if !is_streamed || matches!(policy, ExpertResidencyPolicy::ForceResident) {
        return None;
    }
    let root = cold_root?;
    let path = root.join(EXPERT_HOTSET_FILENAME);
    let fallback_loaded;
    let profile = match startup_profile {
        Some(profile) => Some(profile),
        None => {
            fallback_loaded = geometry.and_then(|(num_layers, num_experts, top_k)| {
                ExpertHotsetProfile::load_validated_with_top_k(
                    &path,
                    weights_digest,
                    num_layers,
                    num_experts,
                    top_k,
                )
            });
            fallback_loaded.as_ref()
        }
    };
    if let Some(profile) = profile {
        let count = prewarm_fn(profile);
        if count > 0 {
            metal::log_debug!(
                metal::log::LogDomain::Metal,
                model = model_name,
                "expert-hotset: prewarmed {count} experts from {}",
                path.display()
            );
        }
    }
    Some(ExpertHotsetTracker::new(path, weights_digest.to_string()))
}

/// Persist an updated v2 [`ExpertHotsetProfile`] when the tracker's token
/// threshold and save interval (or `force_shutdown`) permit, logging any I/O
/// failure without aborting inference.
pub(crate) fn maybe_save_hotset<F>(
    tracker: &mut Option<ExpertHotsetTracker>,
    model_name: &'static str,
    routed_tokens: u64,
    force_shutdown: bool,
    export_fn: F,
) where
    F: FnOnce(&str, u64) -> Option<ExpertHotsetProfile>,
{
    let Some(tracker) = tracker.as_mut() else {
        return;
    };
    if let Err(err) = tracker.maybe_save(routed_tokens, force_shutdown, export_fn) {
        metal::log_warn!(
            metal::log::LogDomain::Metal,
            model = model_name,
            "failed to save expert hotset '{}': {err}",
            tracker.path().display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "genie_engine_hotset_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_v2_profile(digest: &str) -> ExpertHotsetProfile {
        ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: digest.to_string(),
            num_layers: 2,
            num_experts: 4,
            layers: vec![
                LayerHotset {
                    layer: 0,
                    hot_experts: vec![2, 0],
                    sorted_mass: vec![0.9, 0.7, 0.2, 0.2],
                },
                LayerHotset {
                    layer: 1,
                    hot_experts: vec![3, 1],
                    sorted_mass: vec![0.5, 0.5, 0.5, 0.5],
                },
            ],
        }
    }

    #[test]
    fn startup_hotset_gating_respects_force_resident_cold_dir_and_validation() {
        let base = temp_dir("startup");
        let scoped = base.join("ns_a");
        std::fs::create_dir_all(&scoped).unwrap();
        let profile = sample_v2_profile("digest-ok");
        profile
            .save_atomic(&scoped.join(EXPERT_HOTSET_FILENAME))
            .unwrap();

        // ForceResident must skip loading even when a valid profile exists.
        assert!(load_startup_hotset_profile(
            ExpertResidencyPolicy::ForceResident,
            Some(&base),
            std::slice::from_ref(&scoped),
            "digest-ok",
            2,
            4,
            2,
        )
        .is_none());

        // cold_dir=None must skip loading.
        assert!(load_startup_hotset_profile(
            ExpertResidencyPolicy::Auto,
            None,
            std::slice::from_ref(&scoped),
            "digest-ok",
            2,
            4,
            2,
        )
        .is_none());

        // Mismatched digest fails open to None.
        assert!(load_startup_hotset_profile(
            ExpertResidencyPolicy::Auto,
            Some(&base),
            std::slice::from_ref(&scoped),
            "digest-wrong",
            2,
            4,
            2,
        )
        .is_none());

        // Matching digest loads v2 sorted_mass cleanly under Auto and CappedBytes.
        for policy in [
            ExpertResidencyPolicy::Auto,
            ExpertResidencyPolicy::CappedBytes(1 << 20),
        ] {
            let loaded = load_startup_hotset_profile(
                policy,
                Some(&base),
                std::slice::from_ref(&scoped),
                "digest-ok",
                2,
                4,
                2,
            )
            .expect("valid v2 profile");
            assert_eq!(loaded, profile);
        }

        // Unscoped fallback in base_root works when scoped_roots is empty.
        profile
            .save_atomic(&base.join(EXPERT_HOTSET_FILENAME))
            .unwrap();
        let fallback = load_startup_hotset_profile(
            ExpertResidencyPolicy::Auto,
            Some(&base),
            &[],
            "digest-ok",
            2,
            4,
            2,
        )
        .expect("fallback v2 profile");
        assert_eq!(fallback, profile);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tracker_init_and_shutdown_save_respect_gating_and_write_v2_atomically() {
        let base = temp_dir("tracker");
        let scoped = base.join("ns_b");
        std::fs::create_dir_all(&scoped).unwrap();

        // ForceResident or non-streamed or cold_root=None -> None, zero prewarm calls.
        let mut prewarm_calls = 0usize;
        assert!(init_hotset_tracker_and_prewarm(
            "test",
            true,
            ExpertResidencyPolicy::ForceResident,
            Some(&scoped),
            "d1",
            Some((2, 4, 2)),
            None,
            |_| {
                prewarm_calls += 1;
                1
            }
        )
        .is_none());
        assert!(init_hotset_tracker_and_prewarm(
            "test",
            false,
            ExpertResidencyPolicy::Auto,
            Some(&scoped),
            "d1",
            Some((2, 4, 2)),
            None,
            |_| {
                prewarm_calls += 1;
                1
            }
        )
        .is_none());
        assert!(init_hotset_tracker_and_prewarm(
            "test",
            true,
            ExpertResidencyPolicy::Auto,
            None,
            "d1",
            Some((2, 4, 2)),
            None,
            |_| {
                prewarm_calls += 1;
                1
            }
        )
        .is_none());
        assert_eq!(prewarm_calls, 0);

        // Streamed + cold_root=Some -> creates tracker and persists v2 on shutdown.
        let profile = sample_v2_profile("d1");
        let mut tracker = init_hotset_tracker_and_prewarm(
            "test",
            true,
            ExpertResidencyPolicy::Auto,
            Some(&scoped),
            "d1",
            Some((2, 4, 2)),
            Some(&profile),
            |p| {
                prewarm_calls += 1;
                p.layers.iter().map(|l| l.hot_experts.len()).sum()
            },
        );
        assert_eq!(prewarm_calls, 1);
        assert!(tracker.is_some());

        // Below MIN_EXPERT_HOTSET_TOKENS (4096), shutdown save is skipped.
        maybe_save_hotset(&mut tracker, "test", 4_095, true, |digest, _min| {
            Some(sample_v2_profile(digest))
        });
        let saved_path = scoped.join(EXPERT_HOTSET_FILENAME);
        assert!(
            !saved_path.exists(),
            "below MIN_EXPERT_HOTSET_TOKENS must skip save"
        );

        // At/above MIN_EXPERT_HOTSET_TOKENS (4096), shutdown persists v2 atomically.
        maybe_save_hotset(&mut tracker, "test", 4_096, true, |digest, _min| {
            Some(sample_v2_profile(digest))
        });
        let reloaded = ExpertHotsetProfile::load_validated_with_top_k(&saved_path, "d1", 2, 4, 2)
            .expect("saved v2 profile must reload cleanly");
        assert_eq!(reloaded, profile);

        let _ = std::fs::remove_dir_all(&base);
    }
}
