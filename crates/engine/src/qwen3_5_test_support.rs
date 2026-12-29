//! Fixtures the engine's own tests share.
//!
//! The prefix cache's tests and the cold session's test need the same model
//! configuration, the same namespace facts and the same temporary
//! directories. A second copy of any of them would be a second thing to keep
//! right, so they live here.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64 as Seq, Ordering as SeqOrder};

use crate::prefix_cache::{ColdCacheConfig, NamespaceFacts, PrefixCache, PrefixCacheConfig};
use cache::cold::{ColdConfig, ColdEvent, ColdTier, RestorePoint};
use cache::namespace::Namespace;
use cache::page::{Page, PageRef};
use cache::restore::{GatedDelta as CacheGatedDelta, Snapshot};
use qwen3_5::prefix::StateLayout;
use qwen3_5::TextConfig;

/// The fixture's own configuration: four layers where only the last is full
/// attention, so three gated-delta layers at 1536 and 4096 bytes each.
pub fn fixture() -> TextConfig {
    let document = r#"{
        "model_type": "qwen3_5_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "full_attention_interval": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "attention_bias": false,
        "attn_output_gate": true,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "vocab_size": 512,
        "max_position_embeddings": 2048,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5
        }
    }"#;
    serde_json::from_str(document).expect("the fixture configuration is valid")
}

/// The namespace facts the fixture's cache derives from.
pub fn facts() -> NamespaceFacts {
    NamespaceFacts {
        model: "qwen3_5/4".to_string(),
        weights: "sha256-of-the-shard-bytes".to_string(),
    }
}

/// The layout the fixture describes.
pub fn layout(page_size: usize) -> StateLayout {
    StateLayout::new(&fixture(), 512, page_size).expect("the layout is legal")
}

/// A cache over the fixture layout, with the given hot budget.
///
/// The salt is fixed and the namespace facts are fixed, so two of these
/// describe the same tree and one can never borrow the other's bytes.
pub fn cache_under_test(hot_bytes: u64) -> PrefixCache {
    let text = fixture();
    let page_bytes = StateLayout::new(&text, 512, 32)
        .expect("the layout is legal")
        .page_bytes() as u64;
    let config = PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes,
        ttl_ms: 60_000,
        admission_total_bytes: hot_bytes * 2,
        admission_session_bytes: hot_bytes * 2,
        salt: "genie".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let cache =
        PrefixCache::new(&config, &facts(), &text, 512).expect("the configuration is sound");
    assert!(
        page_bytes > 0,
        "a layout with no page bytes cannot exercise a byte budget"
    );
    cache
}

/// Keeps each test's root distinct, and removes it when the test ends.
static ROOTS: Seq = Seq::new(0);

/// A directory a test owns, removed when the test ends.
pub struct Root {
    path: PathBuf,
}

impl Root {
    /// A directory this test owns.
    pub fn new(name: &str) -> Self {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "engine-cold-{}-{name}-{}",
            std::process::id(),
            ROOTS.fetch_add(1, SeqOrder::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("a root this test owns");
        Self { path }
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// A cache over the fixture layout with a cold tier behind it.
pub fn cache_with_cold(root: &Root, hot_bytes: u64) -> PrefixCache {
    let config = PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes,
        ttl_ms: 60_000,
        admission_total_bytes: hot_bytes * 2,
        admission_session_bytes: hot_bytes * 2,
        salt: "genie".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let cold = ColdCacheConfig {
        root: root.path.clone(),
        disk_quota: 8 << 20,
    };
    PrefixCache::new_with_cold(&config, &facts(), &fixture(), 512, Some(&cold))
        .expect("the configuration is sound")
}

/// Write a two-page prefix to disk, the way a previous process left it.
///
/// The tier is configured here rather than through the engine, because the
/// product's minimum restore depth is two thousand tokens and this fixture
/// is two pages. What the engine reads back is the same bytes either way.
pub fn leave_a_prefix_on_disk(root: &Root, namespace: &Namespace, tokens: &[u32]) {
    let layout = layout(32);
    let page_bytes = layout.page_bytes();
    let pages: Vec<PageRef> = (0..2)
        .map(|index| Page::new(index as u64, vec![7u8; page_bytes]))
        .collect();
    let state = CacheGatedDelta {
        convolution: vec![1u8; 3 * 1536],
        recurrent: vec![2u8; 3 * 4096],
    };
    let snapshot = Snapshot::complete(tokens.len(), state);

    let mut tier = ColdTier::open(
        ColdConfig::builder()
            .persistent_restore()
            .root(root.path.clone())
            .disk_quota(8 << 20)
            .page_size(32)
            .grid(32)
            .min_tokens(32)
            .write_delay_ms(0)
            .file_prepare(metal::io::configure_cold_file_nocache)
            .build()
            .expect("a legal configuration"),
    )
    .expect("opens");
    let cold_ns = crate::prefix_cache::cold_record_namespace(
        namespace,
        tokens,
        cache::cold::MIN_RESTORE_TOKENS,
    );
    let point = RestorePoint::new(&cold_ns, tokens, &pages, Some(snapshot), 32, 32)
        .expect("a whole-page point");
    let reservation = tier.reserve(point.disk_demand()).expect("inside the quota");
    tier.submit(point, reservation, 0)
        .expect("the queue has room");

    let mut landed = false;
    for _ in 0..400 {
        for event in tier.tick(0) {
            if matches!(event, ColdEvent::Persisted { .. }) {
                landed = true;
            }
        }
        if landed {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(landed, "the prefix landed on disk");
    tier.shutdown();
}
