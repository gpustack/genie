//! Cold Tier SSD integration tests on the real Metal device.
//!
//! Proves that:
//! 1. Hot cache eviction spills persisted prefixes to `cold_dir` within
//!    `cold_disk_quota`.
//! 2. Cold-tier reload restores exact KV page bytes into live `PhysicalPage`
//!    slots in `KvPagePool`, producing identical greedy model output after hot
//!    eviction + cold restore.
//! 3. A corrupted cold record (flipped byte failing CRC32C) is cleanly rejected
//!    as a cache miss without panicking or corrupting output.
//! 4. Process restart recovery (shutdown + drop + reopen `PrefixCache` pointing
//!    at the same `cold_dir`) restores the persisted cold prefix with exact
//!    greedy model output parity.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use engine::{KvFormat, NamespaceFacts, PrefixCache, PrefixCacheConfig};
use qwen3_5::model::Model;
use sampling::{Params, Sampler};

fn fixture_q4() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-cold-tier-{tag}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn wait_for_persist(cache: &mut PrefixCache, start_ms: u64) -> bool {
    let mut clock = start_ms;
    for _ in 0..500 {
        cache.poll_cold(clock);
        if cache.cold_counters().persisted > 0 {
            return true;
        }
        clock = clock.saturating_add(1_000);
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

fn poll_cold_restore(
    cache: &mut PrefixCache,
    namespace: &cache::Namespace,
    tokens: &[u32],
    now_ms: u64,
) -> Option<cache::restore::Restore> {
    for _ in 0..500 {
        let found = cache.match_with_cold(namespace, tokens, now_ms);
        if found.matched_tokens() > 0 {
            return Some(found);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    None
}

fn greedy_next_token(model: &mut Model, tokens: &[u32]) -> u32 {
    let mut sampler = Sampler::new(model.device(), model.config().vocab_size).expect("sampler");
    let params = Params {
        temperature: 0.0,
        ..Params::default()
    };
    sampler
        .reset(params, &BTreeSet::new(), 0)
        .expect("sampler reset");
    let last_row = tokens.len() - 1;
    model
        .forward_block(tokens, |encoder, logits| {
            sampler.encode_row(encoder, logits, last_row, 0)
        })
        .expect("final token forward_block");
    sampler.chosen().expect("chosen token")
}

fn prefill_and_capture(
    model: &mut Model,
    cache: &PrefixCache,
    prompt: &[u32],
    page_size: usize,
) -> (Vec<cache::page::PageRef>, cache::restore::Snapshot, u32) {
    let prefix_len = 2048;
    assert_eq!(prefix_len % page_size, 0);
    let num_pages = prefix_len / page_size;

    // Prefill in 128-token blocks for speed, then evaluate the 2-token query
    // tail (rows >= 2 avoids the single-row split-attention kernel whose
    // 128-column chunk width exceeds the tiny fixture's head_dim=32).
    for chunk in prompt[..prefix_len].chunks(128) {
        model
            .forward_block(chunk, |_enc, _logits| Ok(()))
            .expect("prefill block");
    }
    let pages = (0..num_pages)
        .map(|i| cache.capture_page(model, i).expect("capture page"))
        .collect();
    let snapshot = cache
        .capture_snapshot(model, prefix_len)
        .expect("capture gdn snapshot");
    let baseline_next = greedy_next_token(model, &prompt[prefix_len..]);
    (pages, snapshot, baseline_next)
}

fn build_config(
    page_size: usize,
    hot_bytes: u64,
    ttl_ms: u64,
    cold_dir: PathBuf,
    cold_disk_quota: u64,
    salt: &str,
) -> PrefixCacheConfig {
    PrefixCacheConfig {
        page_size,
        gdn_chunk: 1,
        hot_bytes,
        ttl_ms,
        admission_total_bytes: hot_bytes * 4,
        admission_session_bytes: hot_bytes * 4,
        salt: salt.to_string(),
        cold_dir: Some(cold_dir),
        cold_disk_quota: Some(cold_disk_quota),
    }
}

fn model_facts(model: &Model) -> NamespaceFacts {
    NamespaceFacts {
        model: format!(
            "qwen3_5/{}/{}",
            model.config().num_hidden_layers,
            model.config().full_attention_interval
        ),
        weights: model
            .weight_identity()
            .expect("weight identity")
            .to_string(),
    }
}

#[test]
fn cold_tier_eviction_restore_and_restart_recovery() {
    let cold_root = TempDir::new("evict-restore");
    let dir = fixture_q4();
    let page_size = 64usize;
    let context = 2080usize;
    let quota = 32 * 1024 * 1024u64;

    let mut model = Model::open_with_kv(
        &dir,
        context,
        sampling::KERNELS,
        true,
        KvFormat::Bf16,
        page_size,
        Some(80),
    )
    .expect("open model");
    let facts = model_facts(&model);

    // Size hot_bytes to hold 1 full 2048-token prefix (32 pages + 1 snapshot),
    // but not 2 full prefixes, forcing eviction when a second prefix arrives
    // or when TTL expires.
    let layout = qwen3_5::prefix::StateLayout::new_with_format(
        model.config(),
        context,
        page_size,
        KvFormat::Bf16,
    )
    .expect("layout");
    let one_prefix_bytes =
        (layout.page_bytes() as u64) * (layout.pages() as u64) + (layout.snapshot_bytes() as u64);
    let hot_bytes = one_prefix_bytes + (one_prefix_bytes / 4);
    let ttl_ms = 5_000u64;
    let config = build_config(
        page_size,
        hot_bytes,
        ttl_ms,
        cold_root.path.clone(),
        quota,
        "cold-tier-test",
    );

    let mut cache = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        KvFormat::Bf16,
    )
    .expect("open cache with cold_dir");
    assert!(cache.has_cold(), "cold_dir must activate Cold Tier");
    let ns = cache.derive_namespace(&config.salt);

    // 2048-token prefix (MIN_RESTORE_TOKENS = 2048) + 2 query tokens.
    let prompt_a: Vec<u32> = (0..2050).map(|i| 10 + (i % 400) as u32).collect();
    let (pages_a, snap_a, baseline_a) =
        prefill_and_capture(&mut model, &cache, &prompt_a, page_size);
    cache
        .store(&ns, &prompt_a[..2048], &pages_a, Some(snap_a), 1_000)
        .expect("store prefix A");
    cache
        .persist_to_cold(&ns, &prompt_a[..2048], 1_000)
        .expect("persist prefix A to cold");
    assert!(
        wait_for_persist(&mut cache, 1_000),
        "prefix A must persist to cold_dir"
    );
    assert!(cache.cold_disk_bytes() > 0);
    assert!(cache.cold_disk_bytes() <= quota);

    // Evict prefix A from the hot tree by advancing past TTL and running collect.
    drop(pages_a);
    model.reset();
    let _gc = cache.collect(1_000 + ttl_ms + 1).expect("collect");
    assert_eq!(
        cache
            .match_prefix(&ns, &prompt_a, 1_000 + ttl_ms + 2)
            .matched_tokens(),
        0,
        "prefix A must be evicted from hot cache"
    );

    // Cold-tier reload must restore exact KV bytes into live PhysicalPage slots
    // and match the baseline greedy token.
    let found = poll_cold_restore(&mut cache, &ns, &prompt_a, 1_000 + ttl_ms + 2)
        .expect("prefix A must restore from cold tier");
    assert_eq!(found.matched_tokens(), 2048);
    let mut guard = cache.begin(&ns, &found);
    let telemetry = cache
        .restore(&mut model, &found)
        .expect("restore from cold");
    guard.settle(&mut cache).expect("settle");
    assert_eq!(telemetry.restored, 2048);
    let restored_next = greedy_next_token(&mut model, &prompt_a[2048..]);
    assert_eq!(
        restored_next, baseline_a,
        "cold-restored greedy token must match baseline"
    );

    // Process restart recovery: cleanly shut down cold tier, drop cache, reopen
    // a fresh PrefixCache pointing at the same cold_dir, and verify restore.
    drop(found);
    model.reset();
    cache.shutdown_cold();
    drop(cache);

    let mut reopened = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        KvFormat::Bf16,
    )
    .expect("reopen cache after restart");
    assert_eq!(
        reopened
            .match_prefix(&ns, &prompt_a, 20_000)
            .matched_tokens(),
        0,
        "hot tree must start empty after restart"
    );
    let recovered = poll_cold_restore(&mut reopened, &ns, &prompt_a, 20_000)
        .expect("cold tier must recover persisted prefix after restart");
    assert_eq!(recovered.matched_tokens(), 2048);
    let mut guard = reopened.begin(&ns, &recovered);
    reopened
        .restore(&mut model, &recovered)
        .expect("restore after restart");
    guard.settle(&mut reopened).expect("settle after restart");
    let recovered_next = greedy_next_token(&mut model, &prompt_a[2048..]);
    assert_eq!(
        recovered_next, baseline_a,
        "restart-recovered greedy token must match baseline"
    );

    drop(recovered);
    reopened.shutdown_cold();
    model.reset();
}

fn find_largest_file(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(meta) = entry.metadata() {
                let len = meta.len();
                if best.as_ref().is_none_or(|(b, _)| len > *b) {
                    best = Some((len, path));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

#[test]
fn corrupted_cold_record_is_rejected_as_clean_cache_miss() {
    let cold_root = TempDir::new("corrupt-crc");
    let dir = fixture_q4();
    let page_size = 64usize;
    let context = 2080usize;

    let mut model = Model::open_with_kv(
        &dir,
        context,
        sampling::KERNELS,
        true,
        KvFormat::Bf16,
        page_size,
        Some(80),
    )
    .expect("open model");
    let facts = model_facts(&model);
    let layout = qwen3_5::prefix::StateLayout::new_with_format(
        model.config(),
        context,
        page_size,
        KvFormat::Bf16,
    )
    .expect("layout");
    let hot_bytes = ((layout.page_bytes() as u64) * (layout.pages() as u64)
        + (layout.snapshot_bytes() as u64))
        * 2;
    let config = build_config(
        page_size,
        hot_bytes,
        60_000,
        cold_root.path.clone(),
        32 * 1024 * 1024,
        "cold-corrupt-test",
    );

    let mut cache = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        KvFormat::Bf16,
    )
    .expect("open cache");
    let ns = cache.derive_namespace(&config.salt);

    let prompt: Vec<u32> = (0..2050).map(|i| 20 + (i % 400) as u32).collect();
    let (pages, snap, _baseline) = prefill_and_capture(&mut model, &cache, &prompt, page_size);
    cache
        .store(&ns, &prompt[..2048], &pages, Some(snap), 1_000)
        .expect("store");
    cache
        .persist_to_cold(&ns, &prompt[..2048], 1_000)
        .expect("persist");
    assert!(wait_for_persist(&mut cache, 1_000));
    drop(pages);
    model.reset();
    cache.shutdown_cold();
    drop(cache);

    // Corrupt a byte in the largest persisted payload file so CRC32C fails.
    let payload_file = find_largest_file(&cold_root.path).expect("cold payload file exists");
    let mut bytes = fs::read(&payload_file).expect("read payload");
    assert!(bytes.len() > 64);
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    fs::write(&payload_file, &bytes).expect("write corrupted payload");

    // Reopen and query: must cleanly return a cache miss (0 matched tokens)
    // without panicking.
    let mut reopened = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        KvFormat::Bf16,
    )
    .expect("reopen cache");
    assert!(
        poll_cold_restore(&mut reopened, &ns, &prompt, 20_000).is_none(),
        "corrupted cold record must be rejected as a clean cache miss"
    );
    reopened.shutdown_cold();
}
