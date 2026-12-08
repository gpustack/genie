//! macOS memory-pressure guard (`kern.memorystatus_vm_pressure_level`).
//!
//! Reads macOS virtual-memory pressure via [`metal::os::vm_pressure_level`]
//! behind a mockable [`MemoryPressureSource`] trait and throttled polling so
//! hot decode steps incur zero syscall overhead.
//!
//! Policy:
//! - `Normal` (`level <= 1`): normal operation.
//! - `Warn` (`level == 2`): if the prefix cache is already within its configured
//!   `hot_bytes` budget and the OS still reports ample reclaimable UMA headroom
//!   (`>= DEFAULT_WARN_AVAILABLE_MEMORY_FLOOR_BYTES`), skip destructive hot KV
//!   eviction. Otherwise incrementally shed up to
//!   `min(WARN_MAX_SHED_BYTES, freeable_bytes / 4)` of unpinned prefix-cache
//!   bytes per cooldown window (disposable intermediate checkpoints first, then
//!   oldest ordinary states while preserving up to `max_protected_branches`
//!   concurrent conversation resume points and spilling evicted `Ordinary`
//!   leaves to `ColdTier`). `Warn` respects [`WARN_LIVE_FLOOR_FRACTION`]
//!   whenever `live_bytes <= hot_bytes` and re-arms after
//!   [`DEFAULT_WARN_REARM_INTERVAL`].
//! - `Critical` (`level >= 4`): shed 100% of evictable (unpinned) prefix-cache
//!   entries and reject new request admissions with `Overloaded` (HTTP 503).
//!   `Critical` re-arms after [`DEFAULT_REARM_INTERVAL`] and bypasses the
//!   `Warn` floor.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cache::evict::GcReport;

use crate::prefix_cache::PrefixCache;

/// Default minimum interval between OS `sysctlbyname` polls.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Default re-arm cooldown before shedding again at a sustained `Critical`.
pub const DEFAULT_REARM_INTERVAL: Duration = Duration::from_secs(5);

/// Default re-arm cooldown before shedding again at a sustained `Warn`.
///
/// macOS reports `Warn` while the desktop is under memory pressure, and that
/// level persists across user pauses. A short cooldown re-sheds the cache on
/// every poll, wiping a multi-gigabyte prefix cache to nothing in seconds and
/// turning the next request into a full miss. A minute between sustained
/// `Warn` trims sheds memory when the OS asks for it without draining reuse.
pub const DEFAULT_WARN_REARM_INTERVAL: Duration = Duration::from_secs(60);

/// The share of the hot budget a sustained `Warn` keeps alive.
///
/// Once the live bytes sit at or under this share of the cache's hot budget,
/// a sustained `Warn` sheds nothing. The rising edge and `Critical` ignore
/// the floor: the first shed after `Normal` must make room, and `Critical`
/// clears everything.
pub const WARN_LIVE_FLOOR_FRACTION: f64 = 0.25;

/// Maximum bytes evicted by a single `Warn` tick (`1 GiB`).
pub const WARN_MAX_SHED_BYTES: u64 = 1024 * 1024 * 1024;

/// Incremental fraction of `freeable_bytes` targeted by a single `Warn` tick.
pub const WARN_DEFICIT_SHED_FRACTION: f64 = 0.25;

/// Minimum reclaimable/available unified memory headroom (`4 GiB`) at or above
/// which a host-global `Warn` (`level == 2`) skips destructive hot prefix-cache
/// eviction when `cache.live_bytes() <= cache.hot_bytes()`.
pub const DEFAULT_WARN_AVAILABLE_MEMORY_FLOOR_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Sentinel stored in [`MacOsMemoryPressure::cached_available_bytes`] when no
/// OS available-memory reading has been observed.
const UNKNOWN_AVAILABLE_BYTES: u64 = u64::MAX;

/// Parse the 6-line stdout of
/// `/usr/sbin/sysctl -n hw.pagesize vm.page_free_count vm.page_speculative_count
/// vm.page_purgeable_count vm.page_purgeable_wired_count vm.page_pageable_external_count`
/// into an estimated reclaimable/available unified memory byte count.
fn parse_macos_available_memory_output(
    stdout: &str,
    total_memory_bytes: Option<u64>,
) -> Option<u64> {
    let mut lines = stdout.lines().map(str::trim).filter(|l| !l.is_empty());
    let page_size: u64 = lines.next()?.parse().ok()?;
    if page_size == 0 {
        return None;
    }
    let free_pages: u64 = lines.next()?.parse().ok()?;
    let speculative_pages: u64 = lines.next()?.parse().ok()?;
    let purgeable_pages: u64 = lines.next()?.parse().ok()?;
    let purgeable_wired_pages: u64 = lines.next()?.parse().ok()?;
    let external_pages: u64 = lines.next()?.parse().ok()?;
    let reclaimable_purgeable = purgeable_pages.saturating_sub(purgeable_wired_pages);
    let available = free_pages
        .saturating_add(speculative_pages)
        .saturating_add(reclaimable_purgeable)
        .saturating_add(external_pages)
        .saturating_mul(page_size);
    Some(match total_memory_bytes {
        Some(total) => available.min(total),
        None => available,
    })
}

/// Estimate immediately free and reclaimable unified memory on macOS via
/// `/usr/sbin/sysctl` (safe, zero-`unsafe`, matching [`metal::os::os_build`])
/// reading `hw.pagesize` and the kernel's VM page counters
/// (`free + speculative + non-wired purgeable + clean file-backed external`),
/// clamped to `hw.memsize`.
///
/// Invoked only when macOS reports `MemoryPressureLevel::Warn` (never on
/// `Normal` hot decode ticks). Darwin's `<os/proc.h>` marks
/// `os_proc_available_memory()` as `API_UNAVAILABLE(macos)` (returning `0` for
/// non-app CLI binaries), so macOS UMA headroom is read from VM page counters.
#[cfg(target_os = "macos")]
pub fn macos_available_memory_bytes() -> Option<u64> {
    let output = std::process::Command::new(metal::os::SYSCTL_PATH)
        .arg("-n")
        .args([
            "hw.pagesize",
            "vm.page_free_count",
            "vm.page_speculative_count",
            "vm.page_purgeable_count",
            "vm.page_purgeable_wired_count",
            "vm.page_pageable_external_count",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = std::str::from_utf8(&output.stdout).ok()?;
    parse_macos_available_memory_output(stdout, metal::os::total_memory_bytes())
}

/// Non-macOS fallback for [`macos_available_memory_bytes`].
#[cfg(not(target_os = "macos"))]
pub fn macos_available_memory_bytes() -> Option<u64> {
    None
}

/// macOS VM pressure level reported by `kern.memorystatus_vm_pressure_level`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPressureLevel {
    /// Normal memory availability (`level == 1`).
    Normal,
    /// Elevated memory pressure (`level == 2`); proactively trim evictable cache.
    Warn,
    /// Critical memory pressure (`level >= 4`); clear evictable cache and reject admissions.
    Critical,
}

impl MemoryPressureLevel {
    /// Convert a raw `kern.memorystatus_vm_pressure_level` integer to [`MemoryPressureLevel`].
    pub const fn from_macos_raw(raw: u32) -> Self {
        match raw {
            0..=1 => Self::Normal,
            2..=3 => Self::Warn,
            _ => Self::Critical,
        }
    }

    const fn as_u8(self) -> u8 {
        match self {
            Self::Normal => 0,
            Self::Warn => 1,
            Self::Critical => 2,
        }
    }

    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Warn,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }
}

/// Source of OS or injected memory-pressure readings.
pub trait MemoryPressureSource: Send + Sync {
    /// Current memory-pressure level.
    fn level(&self) -> MemoryPressureLevel;

    /// Estimated reclaimable/available unified memory headroom in bytes, when
    /// observable.
    ///
    /// Returns `None` when unavailable (e.g. pressure-only mocks or non-macOS
    /// targets), in which case `Warn` falls back to pressure-only trimming.
    fn available_memory_bytes(&self) -> Option<u64> {
        None
    }
}

/// Real macOS `kern.memorystatus_vm_pressure_level` source with throttled polling.
#[derive(Debug)]
pub struct MacOsMemoryPressure {
    epoch: OnceLock<Instant>,
    last_poll_ms: AtomicU64,
    cached_level: AtomicU8,
    cached_available_bytes: AtomicU64,
    poll_interval_ms: u64,
}

impl Default for MacOsMemoryPressure {
    fn default() -> Self {
        Self::new(DEFAULT_POLL_INTERVAL)
    }
}

impl MacOsMemoryPressure {
    /// Create a throttled macOS memory-pressure reader polling at most once per `poll_interval`.
    pub fn new(poll_interval: Duration) -> Self {
        Self {
            epoch: OnceLock::new(),
            last_poll_ms: AtomicU64::new(0),
            cached_level: AtomicU8::new(MemoryPressureLevel::Normal.as_u8()),
            cached_available_bytes: AtomicU64::new(UNKNOWN_AVAILABLE_BYTES),
            poll_interval_ms: u64::try_from(poll_interval.as_millis())
                .unwrap_or(u64::MAX)
                .max(1),
        }
    }

    fn elapsed_ms_plus_one(&self) -> u64 {
        let start = self.epoch.get_or_init(Instant::now);
        u64::try_from(start.elapsed().as_millis())
            .unwrap_or(u64::MAX - 1)
            .saturating_add(1)
    }
}

impl MemoryPressureSource for MacOsMemoryPressure {
    fn level(&self) -> MemoryPressureLevel {
        let now = self.elapsed_ms_plus_one();
        let prev = self.last_poll_ms.load(Ordering::Relaxed);
        if prev != 0 && now.saturating_sub(prev) < self.poll_interval_ms {
            return MemoryPressureLevel::from_u8(self.cached_level.load(Ordering::Relaxed));
        }
        if self
            .last_poll_ms
            .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let level = metal::os::vm_pressure_level().map_or(
                MemoryPressureLevel::Normal,
                MemoryPressureLevel::from_macos_raw,
            );
            // Only query available UMA page counts on `Warn` so `Normal` ticks
            // incur zero subprocess overhead.
            let avail = if level == MemoryPressureLevel::Warn {
                macos_available_memory_bytes().unwrap_or(UNKNOWN_AVAILABLE_BYTES)
            } else {
                UNKNOWN_AVAILABLE_BYTES
            };
            self.cached_available_bytes.store(avail, Ordering::Release);
            self.cached_level.store(level.as_u8(), Ordering::Release);
            return level;
        }
        MemoryPressureLevel::from_u8(self.cached_level.load(Ordering::Acquire))
    }

    fn available_memory_bytes(&self) -> Option<u64> {
        let cached = self.cached_available_bytes.load(Ordering::Acquire);
        if cached != UNKNOWN_AVAILABLE_BYTES {
            return Some(cached);
        }
        let fresh = macos_available_memory_bytes();
        if let Some(bytes) = fresh {
            self.cached_available_bytes.store(bytes, Ordering::Release);
        }
        fresh
    }
}

/// Outcome of enforcing memory-pressure policy on the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShedAction {
    /// Incremental eviction of unpinned hot cache entries under `Warn`, capped
    /// at `min(WARN_MAX_SHED_BYTES, freeable_bytes / 4)` while preserving the
    /// newest unpinned resume point.
    TrimWarn(GcReport),
    /// Aggressive 100% eviction of unpinned hot cache entries under `Critical`.
    ClearCritical(GcReport),
}

/// Stateful per-resident memory-pressure guard.
pub struct MemoryGuard {
    source: Arc<dyn MemoryPressureSource>,
    last_acted: MemoryPressureLevel,
    last_shed_at: Option<Instant>,
    /// Preserved across brief `Normal` dips so macOS `Normal <-> Warn` flickers
    /// cannot bypass [`Self::warn_rearm_interval`] and repeatedly wipe the hot
    /// prefix cache.
    last_warn_shed_at: Option<Instant>,
    rearm_interval: Duration,
    warn_rearm_interval: Duration,
    warn_available_memory_floor_bytes: u64,
}

impl std::fmt::Debug for MemoryGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryGuard")
            .field("last_acted", &self.last_acted)
            .field("rearm_interval", &self.rearm_interval)
            .field("warn_rearm_interval", &self.warn_rearm_interval)
            .field(
                "warn_available_memory_floor_bytes",
                &self.warn_available_memory_floor_bytes,
            )
            .finish()
    }
}

impl MemoryGuard {
    /// Build a guard reading from `source` with [`DEFAULT_REARM_INTERVAL`] for
    /// sustained `Critical` and [`DEFAULT_WARN_REARM_INTERVAL`] for sustained
    /// `Warn`.
    pub fn new(source: Arc<dyn MemoryPressureSource>) -> Self {
        Self {
            source,
            last_acted: MemoryPressureLevel::Normal,
            last_shed_at: None,
            last_warn_shed_at: None,
            rearm_interval: DEFAULT_REARM_INTERVAL,
            warn_rearm_interval: DEFAULT_WARN_REARM_INTERVAL,
            warn_available_memory_floor_bytes: DEFAULT_WARN_AVAILABLE_MEMORY_FLOOR_BYTES,
        }
    }

    /// Override the re-arm cooldown used at a sustained `Critical`.
    pub fn with_rearm_interval(mut self, interval: Duration) -> Self {
        self.rearm_interval = interval;
        self
    }

    /// Override the re-arm cooldown used at a sustained `Warn`.
    pub fn with_warn_rearm_interval(mut self, interval: Duration) -> Self {
        self.warn_rearm_interval = interval;
        self
    }

    /// Override the available unified-memory headroom threshold at or above
    /// which `Warn` skips hot cache eviction when `live_bytes <= hot_bytes`.
    pub fn with_warn_available_memory_floor_bytes(mut self, bytes: u64) -> Self {
        self.warn_available_memory_floor_bytes = bytes;
        self
    }

    /// Build a guard using the real throttled macOS memory-pressure source.
    pub fn system() -> Self {
        Self::new(Arc::new(MacOsMemoryPressure::default()))
    }

    /// Read the current pressure level from the underlying source.
    pub fn level(&self) -> MemoryPressureLevel {
        self.source.level()
    }

    /// Whether this guard has already executed at least one `Warn` trim.
    pub fn has_prior_warn_shed(&self) -> bool {
        self.last_warn_shed_at.is_some()
    }

    /// Check pressure and shed unpinned prefix-cache entries when rising into
    /// `Warn` / `Critical` or after the re-arm cooldown under sustained pressure.
    pub fn enforce(&mut self, mut prefix: Option<&mut PrefixCache>) -> Option<ShedAction> {
        let current = self.source.level();
        if current == MemoryPressureLevel::Normal {
            self.last_acted = MemoryPressureLevel::Normal;
            self.last_shed_at = None;
            return None;
        }

        // macOS `kern.memorystatus_vm_pressure_level` frequently flickers
        // `Normal <-> Warn` every few seconds on busy desktops. Preserve
        // `last_warn_shed_at` across `Normal` dips so `Warn` always respects
        // `warn_rearm_interval` instead of re-firing a 50% wipe on each flicker.
        if current == MemoryPressureLevel::Warn
            && self
                .last_warn_shed_at
                .is_some_and(|at| at.elapsed() < self.warn_rearm_interval)
        {
            self.last_acted = MemoryPressureLevel::Warn;
            return None;
        }

        let rising = current > self.last_acted;
        // Each level re-arms on its own cooldown: sustained `Warn` waits a
        // minute between trims, sustained `Critical` waits five seconds.
        let interval = match current {
            MemoryPressureLevel::Warn => self.warn_rearm_interval,
            MemoryPressureLevel::Critical => self.rearm_interval,
            MemoryPressureLevel::Normal => unreachable!(),
        };
        let rearmed = match current {
            MemoryPressureLevel::Warn => self
                .last_warn_shed_at
                .is_some_and(|at| at.elapsed() >= interval),
            MemoryPressureLevel::Critical => {
                self.last_shed_at.is_some_and(|at| at.elapsed() >= interval)
            }
            MemoryPressureLevel::Normal => unreachable!(),
        };
        if !rising && !rearmed {
            return None;
        }

        if let Some(cache) = prefix.as_deref_mut() {
            let _ = cache.evict_fraction(0.0);
        }

        // On host-global `Warn` (never `Critical`), skip destructive hot KV
        // eviction when the cache is already within its configured `hot_bytes`
        // budget AND the system still has ample reclaimable UMA headroom
        // (`>= warn_available_memory_floor_bytes`).
        let warn_uma_headroom_ok = current == MemoryPressureLevel::Warn
            && prefix
                .as_ref()
                .is_some_and(|cache| cache.live_bytes() <= cache.hot_bytes())
            && self
                .source
                .available_memory_bytes()
                .is_some_and(|avail| avail >= self.warn_available_memory_floor_bytes);
        if warn_uma_headroom_ok {
            let now = Instant::now();
            self.last_acted = current;
            self.last_shed_at = Some(now);
            self.last_warn_shed_at = Some(now);
            return None;
        }

        // Respect `WARN_LIVE_FLOOR_FRACTION` whenever `live_bytes <= hot_bytes`
        // (including on rising `Warn` edges, without bypassing the floor).
        // `Critical` remains unconditional and always bypasses the floor.
        let warn_floor_held = current == MemoryPressureLevel::Warn
            && prefix.as_ref().is_some_and(|cache| {
                let floor = (cache.hot_bytes() as f64 * WARN_LIVE_FLOOR_FRACTION) as u64;
                cache.live_bytes() <= cache.hot_bytes() && cache.live_bytes() <= floor
            });
        if warn_floor_held {
            let now = Instant::now();
            self.last_acted = current;
            self.last_shed_at = Some(now);
            self.last_warn_shed_at = Some(now);
            return None;
        }

        let report = if let Some(cache) = prefix {
            let shed_result = match current {
                MemoryPressureLevel::Normal => unreachable!(),
                MemoryPressureLevel::Warn => {
                    let freeable = cache.freeable_live_bytes();
                    let target_bytes = if freeable == 0 {
                        0
                    } else {
                        ((freeable as f64 * WARN_DEFICIT_SHED_FRACTION).floor() as u64)
                            .clamp(1, WARN_MAX_SHED_BYTES)
                    };
                    cache.evict_warn_bytes(target_bytes, WARN_MAX_SHED_BYTES)
                }
                MemoryPressureLevel::Critical => cache.evict_fraction(1.0),
            };
            match shed_result {
                Ok(report) => report,
                Err(error) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        "memory guard failed to shed prefix cache: {error}"
                    );
                    GcReport::default()
                }
            }
        } else {
            GcReport::default()
        };

        let now = Instant::now();
        self.last_acted = current;
        self.last_shed_at = Some(now);
        if current == MemoryPressureLevel::Warn {
            self.last_warn_shed_at = Some(now);
        }

        let action = match current {
            MemoryPressureLevel::Warn => ShedAction::TrimWarn(report),
            MemoryPressureLevel::Critical => ShedAction::ClearCritical(report),
            MemoryPressureLevel::Normal => unreachable!(),
        };
        if report.evicted > 0 {
            metal::log_warn!(
                metal::log::LogDomain::Metal,
                "memory guard ({current:?}) evicted {} unpinned segments ({} bytes freed, {} bytes live)",
                report.evicted,
                report.freed_bytes,
                report.live_bytes
            );
        }
        Some(action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestSource(AtomicU8);

    impl TestSource {
        fn new(level: MemoryPressureLevel) -> Self {
            Self(AtomicU8::new(level.as_u8()))
        }

        fn set(&self, level: MemoryPressureLevel) {
            self.0.store(level.as_u8(), Ordering::SeqCst);
        }
    }

    impl MemoryPressureSource for TestSource {
        fn level(&self) -> MemoryPressureLevel {
            MemoryPressureLevel::from_u8(self.0.load(Ordering::SeqCst))
        }
    }

    #[test]
    fn raw_macos_pressure_levels_map_consistently() {
        assert_eq!(
            MemoryPressureLevel::from_macos_raw(0),
            MemoryPressureLevel::Normal
        );
        assert_eq!(
            MemoryPressureLevel::from_macos_raw(1),
            MemoryPressureLevel::Normal
        );
        assert_eq!(
            MemoryPressureLevel::from_macos_raw(2),
            MemoryPressureLevel::Warn
        );
        assert_eq!(
            MemoryPressureLevel::from_macos_raw(3),
            MemoryPressureLevel::Warn
        );
        assert_eq!(
            MemoryPressureLevel::from_macos_raw(4),
            MemoryPressureLevel::Critical
        );
        assert_eq!(
            MemoryPressureLevel::from_macos_raw(8),
            MemoryPressureLevel::Critical
        );
    }

    #[test]
    fn guard_triggers_on_rising_edges_and_throttles_warn_flickers() {
        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(50));

        assert!(guard.enforce(None).is_none());

        src.set(MemoryPressureLevel::Warn);
        assert!(matches!(guard.enforce(None), Some(ShedAction::TrimWarn(_))));
        // Steady Warn within re-arm cooldown does not re-trigger immediately.
        assert!(guard.enforce(None).is_none());

        // Rising from Warn -> Critical triggers immediately.
        src.set(MemoryPressureLevel::Critical);
        assert!(matches!(
            guard.enforce(None),
            Some(ShedAction::ClearCritical(_))
        ));
        assert!(guard.enforce(None).is_none());

        // Brief Normal -> Warn flicker inside the Warn cooldown must NOT re-shed.
        src.set(MemoryPressureLevel::Normal);
        assert!(guard.enforce(None).is_none());
        src.set(MemoryPressureLevel::Warn);
        assert!(guard.enforce(None).is_none());

        // After the Warn re-arm interval elapses, Warn triggers again.
        std::thread::sleep(Duration::from_millis(60));
        assert!(matches!(guard.enforce(None), Some(ShedAction::TrimWarn(_))));

        // Critical always triggers immediately after returning to Normal.
        src.set(MemoryPressureLevel::Normal);
        assert!(guard.enforce(None).is_none());
        src.set(MemoryPressureLevel::Critical);
        assert!(matches!(
            guard.enforce(None),
            Some(ShedAction::ClearCritical(_))
        ));
    }

    /// Bytes one stored prefix of the fixture holds: one page plus its GDN
    /// snapshot. Read from the fixture layout so the tests size their budgets
    /// from the real numbers rather than a guess.
    fn unit_bytes() -> u64 {
        let layout = crate::qwen3_5_test_support::layout(32);
        layout.page_bytes() as u64
            + layout.convolution_bytes() as u64
            + layout.recurrent_bytes() as u64
    }

    /// Seed `count` equal 32-token prefixes, each holding one page plus its GDN
    /// snapshot. The caller sizes the hot budget from [`unit_bytes`].
    fn seed_prefixes(cache: &mut PrefixCache, count: u32) -> u64 {
        let ns = cache.derive_namespace("genie");
        let page_bytes = cache.layout().page_bytes();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();
        let unit = page_bytes as u64 + conv_bytes as u64 + rec_bytes as u64;
        for i in 0..count {
            let base = (i + 1) * 100;
            let tokens: Vec<u32> = (base..base + 32).collect();
            let page = cache::page::Page::new(u64::from(i), vec![i as u8; page_bytes]);
            let snap = cache::restore::Snapshot::complete(
                32,
                cache::restore::GatedDelta::new(vec![0u8; conv_bytes], vec![0u8; rec_bytes])
                    .expect("gdn snapshot"),
            );
            cache
                .store(&ns, &tokens, &[page], Some(snap), u64::from(i + 1))
                .expect("store");
        }
        unit
    }

    #[test]
    fn sustained_warn_trims_quarter_until_the_live_byte_floor() {
        use crate::qwen3_5_test_support as test_support;

        let unit = unit_bytes();
        let layout = test_support::layout(32);
        let budget = 11 * unit;
        assert!(
            crate::prefix_cache::store_bytes(&layout) <= budget,
            "the budget must hold one full prefix"
        );
        let mut cache = test_support::cache_under_test(budget);
        seed_prefixes(&mut cache, 8);
        assert_eq!(cache.live_bytes(), 8 * unit);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(50));
        assert!(guard.enforce(Some(&mut cache)).is_none());

        // The rising edge incrementally sheds `freeable_bytes / 4`: two of the eight prefixes.
        src.set(MemoryPressureLevel::Warn);
        let action = guard.enforce(Some(&mut cache)).expect("rising warn sheds");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 2));
        assert_eq!(cache.live_bytes(), 6 * unit);

        // A sustained `Warn` inside the re-arm cooldown sheds nothing.
        assert!(guard.enforce(Some(&mut cache)).is_none());

        // After the `Warn` re-arm interval it trims at most a quarter of remaining
        // freeable bytes (`6 * unit / 4`), shedding one prefix to stay <= 25%.
        std::thread::sleep(Duration::from_millis(60));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("sustained warn trims");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 1));
        assert_eq!(cache.live_bytes(), 5 * unit);

        // Further re-arms keep trimming a quarter each until the live-byte
        // floor holds, and the floor stops the drain above zero.
        let mut extra = 0;
        loop {
            std::thread::sleep(Duration::from_millis(60));
            match guard.enforce(Some(&mut cache)) {
                Some(ShedAction::TrimWarn(_)) => extra += 1,
                Some(_) => panic!("sustained warn must only trim, not clear"),
                None => break,
            }
            assert!(cache.live_bytes() > 0, "the floor keeps bytes alive");
        }
        assert!(
            extra >= 1,
            "the floor must be reached after at least one more trim"
        );
        assert!(
            cache.live_bytes() > 0,
            "a sustained Warn must not drain the cache to zero"
        );
    }

    #[test]
    fn sustained_warn_uses_the_warn_interval_not_the_critical_one() {
        use crate::qwen3_5_test_support as test_support;

        let unit = unit_bytes();
        let mut cache = test_support::cache_under_test(11 * unit);
        seed_prefixes(&mut cache, 8);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        // The `Warn` re-arm is set to 200 ms, well under the five-second
        // `Critical` re-arm. A sustained `Warn` that trims after ~230 ms is
        // using the `Warn` interval; the old code re-armed it on the
        // `Critical` one and would still be cooling down.
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(200));
        src.set(MemoryPressureLevel::Warn);
        let action = guard.enforce(Some(&mut cache)).expect("rising warn sheds");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 2));

        std::thread::sleep(Duration::from_millis(50));
        assert!(guard.enforce(Some(&mut cache)).is_none());
        assert_eq!(cache.live_bytes(), 6 * unit);

        std::thread::sleep(Duration::from_millis(180));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("sustained warn trims");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 1));
        assert_eq!(cache.live_bytes(), 5 * unit);
    }

    #[test]
    fn critical_clears_immediately_and_bypasses_the_warn_floor() {
        use crate::qwen3_5_test_support as test_support;

        // Two prefixes (2 * unit) already sit under the 2.5-unit floor of the
        // ten-unit budget, where a sustained `Warn` would stop shedding.
        let unit = unit_bytes();
        let mut cache = test_support::cache_under_test(11 * unit);
        let ns = cache.derive_namespace("genie");
        let page_bytes = cache.layout().page_bytes();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();
        for i in 0..2u32 {
            let base = (i + 1) * 100;
            let tokens: Vec<u32> = (base..base + 32).collect();
            let page = cache::page::Page::new(u64::from(i), vec![i as u8; page_bytes]);
            let snap = cache::restore::Snapshot::complete(
                32,
                cache::restore::GatedDelta::new(vec![0u8; conv_bytes], vec![0u8; rec_bytes])
                    .expect("gdn snapshot"),
            );
            cache
                .store(&ns, &tokens, &[page], Some(snap), u64::from(i + 1))
                .expect("store");
        }
        assert!(2 * unit <= (cache.hot_bytes() as f64 * WARN_LIVE_FLOOR_FRACTION) as u64);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard =
            MemoryGuard::new(src.clone()).with_rearm_interval(Duration::from_millis(50));

        // A rising `Critical` clears everything, floor or no floor.
        src.set(MemoryPressureLevel::Critical);
        let action = guard.enforce(Some(&mut cache)).expect("critical clears");
        assert!(matches!(action, ShedAction::ClearCritical(r) if r.evicted == 2));
        assert_eq!(cache.live_bytes(), 0);

        // A sustained `Critical` re-arms on the short interval, not the
        // minute-long `Warn` one.
        assert!(guard.enforce(Some(&mut cache)).is_none());
        std::thread::sleep(Duration::from_millis(60));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("sustained critical re-clears");
        assert!(matches!(action, ShedAction::ClearCritical(_)));
    }

    #[test]
    fn warn_preserves_externally_retained_prefixes_and_only_trims_freeable_bytes() {
        use crate::qwen3_5_test_support as test_support;

        let unit = unit_bytes();
        let mut cache = test_support::cache_under_test(11 * unit);
        seed_prefixes(&mut cache, 8);
        let ns = cache.derive_namespace("genie");

        // Hold external `Restore` handles on the oldest 6 prefixes (simulating
        // in-flight Cold Tier SSD writes), leaving only 2 prefixes freeable.
        let mut held = Vec::new();
        for i in 0..6u32 {
            let base = (i + 1) * 100;
            let tokens: Vec<u32> = (base..base + 32).collect();
            held.push(cache.match_prefix(&ns, &tokens, u64::from(i + 1)));
        }
        for i in 6..8u32 {
            let base = (i + 1) * 100;
            let tokens: Vec<u32> = (base..base + 32).collect();
            let _ = cache.match_prefix(&ns, &tokens, u64::from(i + 100));
        }
        assert_eq!(cache.live_bytes(), 8 * unit);
        assert_eq!(cache.freeable_live_bytes(), 2 * unit);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(50));
        src.set(MemoryPressureLevel::Warn);
        let action = guard.enforce(Some(&mut cache)).expect("rising warn acts");
        match action {
            ShedAction::TrimWarn(report) => {
                assert_eq!(
                    report.evicted, 1,
                    "Warn must scale eviction to freeable bytes instead of tearing down retained prefixes"
                );
            }
            other => panic!("expected TrimWarn, got {other:?}"),
        }

        // When 100% of live bytes are externally retained (`freeable == 0`)
        // above the `Warn` live floor, rising `Warn` must evict zero segments.
        let mut all_retained_cache = test_support::cache_under_test(11 * unit);
        seed_prefixes(&mut all_retained_cache, 4);
        let ns2 = all_retained_cache.derive_namespace("genie");
        let r0 = all_retained_cache.match_prefix(&ns2, &(100..132).collect::<Vec<u32>>(), 1);
        let r1 = all_retained_cache.match_prefix(&ns2, &(200..232).collect::<Vec<u32>>(), 2);
        let r2 = all_retained_cache.match_prefix(&ns2, &(300..332).collect::<Vec<u32>>(), 3);
        let r3 = all_retained_cache.match_prefix(&ns2, &(400..432).collect::<Vec<u32>>(), 4);
        assert_eq!(all_retained_cache.freeable_live_bytes(), 0);
        let src2 = Arc::new(TestSource::new(MemoryPressureLevel::Warn));
        let mut guard2 = MemoryGuard::new(src2);
        let action2 = guard2
            .enforce(Some(&mut all_retained_cache))
            .expect("rising warn observed");
        assert!(matches!(action2, ShedAction::TrimWarn(r) if r.evicted == 0));
        drop((held, r0, r1, r2, r3));
    }

    #[derive(Debug)]
    struct VirtualTestBacking {
        len_bytes: usize,
    }

    impl cache::page::PageBacking for VirtualTestBacking {
        fn len(&self) -> usize {
            self.len_bytes
        }

        fn as_bytes(&self) -> &[u8] {
            &[]
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn warn_sheds_at_most_one_gib_per_tick_and_protects_resume_point() {
        use crate::qwen3_5_test_support as test_support;

        let mib = 1024 * 1024usize;
        let entry_page_bytes = 600 * mib;
        let layout = test_support::layout(32);
        let conv_bytes = layout.convolution_bytes();
        let rec_bytes = layout.recurrent_bytes();
        let budget = 8 * 1024 * 1024 * 1024u64;
        let mut cache = test_support::cache_under_test(budget);
        let ns = cache.derive_namespace("genie");

        // Seed 10 unpinned conversation branches (~6.0 GiB total freeable bytes,
        // so `freeable_bytes / 4` = 1.5 GiB > `WARN_MAX_SHED_BYTES` = 1.0 GiB).
        for i in 0..10u32 {
            let base = (i + 1) * 1_000;
            let tokens: Vec<u32> = (base..base + 32).collect();
            let page = cache::page::Page::from_backing(
                u64::from(i + 1),
                Arc::new(VirtualTestBacking {
                    len_bytes: entry_page_bytes,
                }),
            );
            let snap = cache::restore::Snapshot::complete(
                32,
                cache::restore::GatedDelta::new(vec![1u8; conv_bytes], vec![1u8; rec_bytes])
                    .expect("snapshot"),
            );
            cache
                .store(&ns, &tokens, &[page], Some(snap), u64::from(i + 1))
                .expect("store virtual prefix");
        }
        assert!(cache.freeable_live_bytes() > 5 * WARN_MAX_SHED_BYTES);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Warn));
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(20));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("rising warn sheds incrementally");
        match action {
            ShedAction::TrimWarn(rep) => {
                assert_eq!(rep.evicted, 1);
                assert!(
                    rep.evicted_bytes <= WARN_MAX_SHED_BYTES,
                    "single Warn tick shed {} bytes (> 1 GiB cap)",
                    rep.evicted_bytes
                );
            }
            other => panic!("expected TrimWarn, got {other:?}"),
        }
        // Newest branch (`i = 9`) remains intact as `keepResumePoint`.
        let newest: Vec<u32> = (10_000..10_032).collect();
        assert_eq!(cache.match_depth_hint(&ns, &newest), 32);

        // When only a single unpinned conversation resume point exists (above the
        // `Warn` live floor), rising `Warn` protects it (`evicted == 0`), while
        // `Critical` clears 100%.
        let mut single_cache = test_support::cache_under_test(512 * (mib as u64));
        let ns_single = single_cache.derive_namespace("genie");
        let only_tokens: Vec<u32> = (500..532).collect();
        let only_page = cache::page::Page::from_backing(
            99,
            Arc::new(VirtualTestBacking {
                len_bytes: 256 * mib,
            }),
        );
        let only_snap = cache::restore::Snapshot::complete(
            32,
            cache::restore::GatedDelta::new(vec![2u8; conv_bytes], vec![2u8; rec_bytes])
                .expect("snapshot"),
        );
        single_cache
            .store(&ns_single, &only_tokens, &[only_page], Some(only_snap), 1)
            .expect("store single resume point");

        let src_single = Arc::new(TestSource::new(MemoryPressureLevel::Warn));
        let mut guard_single = MemoryGuard::new(src_single.clone());
        let warn_action = guard_single
            .enforce(Some(&mut single_cache))
            .expect("rising warn observed");
        assert!(matches!(warn_action, ShedAction::TrimWarn(r) if r.evicted == 0));
        assert_eq!(single_cache.match_depth_hint(&ns_single, &only_tokens), 32);

        src_single.set(MemoryPressureLevel::Critical);
        let crit_action = guard_single
            .enforce(Some(&mut single_cache))
            .expect("critical clears resume point");
        assert!(matches!(crit_action, ShedAction::ClearCritical(r) if r.evicted == 1));
        assert_eq!(single_cache.live_bytes(), 0);
    }

    struct UmaTestSource {
        level: AtomicU8,
        available_bytes: AtomicU64,
    }

    impl UmaTestSource {
        fn new(level: MemoryPressureLevel, available_bytes: Option<u64>) -> Self {
            Self {
                level: AtomicU8::new(level.as_u8()),
                available_bytes: AtomicU64::new(available_bytes.unwrap_or(UNKNOWN_AVAILABLE_BYTES)),
            }
        }

        fn set_level(&self, level: MemoryPressureLevel) {
            self.level.store(level.as_u8(), Ordering::SeqCst);
        }

        fn set_available(&self, bytes: Option<u64>) {
            self.available_bytes
                .store(bytes.unwrap_or(UNKNOWN_AVAILABLE_BYTES), Ordering::SeqCst);
        }
    }

    impl MemoryPressureSource for UmaTestSource {
        fn level(&self) -> MemoryPressureLevel {
            MemoryPressureLevel::from_u8(self.level.load(Ordering::SeqCst))
        }

        fn available_memory_bytes(&self) -> Option<u64> {
            let v = self.available_bytes.load(Ordering::SeqCst);
            (v != UNKNOWN_AVAILABLE_BYTES).then_some(v)
        }
    }

    #[test]
    fn warn_skips_eviction_when_within_hot_budget_and_uma_headroom_is_ample_while_critical_stays_unconditional(
    ) {
        use crate::qwen3_5_test_support as test_support;

        let gib = 1024 * 1024 * 1024u64;
        let unit = unit_bytes();
        let mut cache = test_support::cache_under_test(11 * unit);
        seed_prefixes(&mut cache, 8);
        assert_eq!(cache.live_bytes(), 8 * unit);
        assert!(cache.live_bytes() <= cache.hot_bytes());

        // Host-global `Warn` with 30 GiB available UMA headroom (>= 4 GiB floor)
        // and `live_bytes <= hot_bytes`: skip destructive hot eviction completely.
        let src = Arc::new(UmaTestSource::new(
            MemoryPressureLevel::Normal,
            Some(30 * gib),
        ));
        let mut guard = MemoryGuard::new(src.clone())
            .with_warn_rearm_interval(Duration::from_millis(20))
            .with_warn_available_memory_floor_bytes(4 * gib);
        assert!(guard.enforce(Some(&mut cache)).is_none());

        src.set_level(MemoryPressureLevel::Warn);
        assert!(
            guard.enforce(Some(&mut cache)).is_none(),
            "Warn with 30 GiB available UMA and live <= hot_bytes must skip eviction"
        );
        assert_eq!(cache.live_bytes(), 8 * unit);

        // Once available UMA drops below the 4 GiB floor (1 GiB) and cooldown
        // elapses, `Warn` trims incrementally.
        src.set_available(Some(gib));
        std::thread::sleep(Duration::from_millis(30));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("Warn below UMA floor trims");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 2));
        assert_eq!(cache.live_bytes(), 6 * unit);

        // Negative control: `Critical` remains unconditional even when 30 GiB
        // UMA headroom is reported.
        src.set_available(Some(30 * gib));
        src.set_level(MemoryPressureLevel::Critical);
        let crit = guard
            .enforce(Some(&mut cache))
            .expect("Critical must clear unconditionally");
        assert!(matches!(crit, ShedAction::ClearCritical(r) if r.evicted == 6));
        assert_eq!(cache.live_bytes(), 0);
    }

    #[test]
    fn rising_warn_respects_warn_live_floor_fraction_when_within_hot_budget() {
        use crate::qwen3_5_test_support as test_support;

        let unit = unit_bytes();
        let mut cache = test_support::cache_under_test(11 * unit);
        // 2 * unit <= 25% of 11 * unit (`2.75 * unit` floor).
        seed_prefixes(&mut cache, 2);
        assert!(cache.live_bytes() <= (cache.hot_bytes() as f64 * WARN_LIVE_FLOOR_FRACTION) as u64);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard = MemoryGuard::new(src.clone());
        assert!(guard.enforce(Some(&mut cache)).is_none());

        // Rising `Normal -> Warn` must respect `warn_live_floor_bytes` instead
        // of bypassing it on rising edges.
        src.set(MemoryPressureLevel::Warn);
        assert!(
            guard.enforce(Some(&mut cache)).is_none(),
            "rising Warn must not evict when live_bytes <= warn_live_floor_bytes"
        );
        assert_eq!(cache.live_bytes(), 2 * unit);

        // Critical still clears unconditionally.
        src.set(MemoryPressureLevel::Critical);
        let crit = guard
            .enforce(Some(&mut cache))
            .expect("Critical bypasses warn floor");
        assert!(matches!(crit, ShedAction::ClearCritical(r) if r.evicted == 2));
        assert_eq!(cache.live_bytes(), 0);
    }

    #[test]
    fn parse_macos_available_memory_output_parses_vm_page_counts_and_rejects_malformed() {
        let sample = "16384\n2000000\n50000\n30000\n10000\n400000\n";
        // (2_000_000 + 50_000 + (30_000 - 10_000) + 400_000) * 16_384 = 2_470_000 * 16_384
        let expected = 2_470_000u64 * 16_384;
        assert_eq!(
            parse_macos_available_memory_output(sample, Some(64 * 1024 * 1024 * 1024)),
            Some(expected)
        );
        // Clamped to total physical memory if counts exceed total.
        assert_eq!(
            parse_macos_available_memory_output(sample, Some(1024 * 1024)),
            Some(1024 * 1024)
        );
        // Negative controls: zero page size, truncated lines, non-numeric text.
        assert_eq!(
            parse_macos_available_memory_output("0\n1\n2\n3\n4\n5\n", None),
            None
        );
        assert_eq!(
            parse_macos_available_memory_output("16384\n100\n", None),
            None
        );
        assert_eq!(
            parse_macos_available_memory_output("16384\nnot-a-number\n0\n0\n0\n0\n", None),
            None
        );
        #[cfg(target_os = "macos")]
        {
            let avail = macos_available_memory_bytes()
                .expect("sysctl VM page counts must succeed on macOS");
            assert!(
                avail > 0,
                "expected positive available UMA bytes, got {avail}"
            );
        }
    }
}
