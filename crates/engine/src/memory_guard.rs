//! macOS memory-pressure guard (`kern.memorystatus_vm_pressure_level`).
//!
//! Reads macOS virtual-memory pressure via [`metal::os::vm_pressure_level`]
//! behind a mockable [`MemoryPressureSource`] trait and throttled polling so
//! hot decode steps incur zero syscall overhead.
//!
//! Policy:
//! - `Normal` (`level <= 1`): normal operation.
//! - `Warn` (`level == 2`): shed 50% of evictable (unpinned) prefix-cache
//!   entries on the rising edge. A sustained `Warn` re-arms after
//!   [`DEFAULT_WARN_REARM_INTERVAL`] and trims 25%, but never below
//!   [`WARN_LIVE_FLOOR_FRACTION`] of the cache's hot budget: once the live
//!   bytes sit at or under that floor, a sustained `Warn` sheds nothing
//!   instead of draining the cache to zero.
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
}

/// Real macOS `kern.memorystatus_vm_pressure_level` source with throttled polling.
#[derive(Debug)]
pub struct MacOsMemoryPressure {
    epoch: OnceLock<Instant>,
    last_poll_ms: AtomicU64,
    cached_level: AtomicU8,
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
            self.cached_level.store(level.as_u8(), Ordering::Release);
            return level;
        }
        MemoryPressureLevel::from_u8(self.cached_level.load(Ordering::Acquire))
    }
}

/// Outcome of enforcing memory-pressure policy on the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShedAction {
    /// Eviction of unpinned hot cache entries under `Warn`: 50% on the rising
    /// edge, 25% on a sustained re-arm that is still above the live-byte floor.
    TrimWarn(GcReport),
    /// Aggressive 100% eviction of unpinned hot cache entries under `Critical`.
    ClearCritical(GcReport),
}

/// Stateful per-resident memory-pressure guard.
pub struct MemoryGuard {
    source: Arc<dyn MemoryPressureSource>,
    last_acted: MemoryPressureLevel,
    last_shed_at: Option<Instant>,
    rearm_interval: Duration,
    warn_rearm_interval: Duration,
}

impl std::fmt::Debug for MemoryGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryGuard")
            .field("last_acted", &self.last_acted)
            .field("rearm_interval", &self.rearm_interval)
            .field("warn_rearm_interval", &self.warn_rearm_interval)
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
            rearm_interval: DEFAULT_REARM_INTERVAL,
            warn_rearm_interval: DEFAULT_WARN_REARM_INTERVAL,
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

    /// Build a guard using the real throttled macOS memory-pressure source.
    pub fn system() -> Self {
        Self::new(Arc::new(MacOsMemoryPressure::default()))
    }

    /// Read the current pressure level from the underlying source.
    pub fn level(&self) -> MemoryPressureLevel {
        self.source.level()
    }

    /// Check pressure and shed unpinned prefix-cache entries when rising into
    /// `Warn` / `Critical` or after the re-arm cooldown under sustained pressure.
    pub fn enforce(&mut self, prefix: Option<&mut PrefixCache>) -> Option<ShedAction> {
        let current = self.source.level();
        if current == MemoryPressureLevel::Normal {
            self.last_acted = MemoryPressureLevel::Normal;
            self.last_shed_at = None;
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
        let rearmed = self.last_shed_at.is_some_and(|at| at.elapsed() >= interval);
        if !rising && !rearmed {
            return None;
        }

        // A sustained `Warn` must not drain the cache below its floor: once
        // the live bytes sit at or under the floor share of the hot budget,
        // the OS has what it asked for and the cache keeps what it can. The
        // rising edge and `Critical` ignore the floor, because the first shed
        // after `Normal` must make room and `Critical` clears everything.
        let warn_floor_held = current == MemoryPressureLevel::Warn
            && !rising
            && prefix.as_ref().is_some_and(|cache| {
                let floor = (cache.hot_bytes() as f64 * WARN_LIVE_FLOOR_FRACTION) as u64;
                cache.live_bytes() <= floor
            });
        if warn_floor_held {
            self.last_acted = current;
            self.last_shed_at = Some(Instant::now());
            return None;
        }

        let fraction = match current {
            MemoryPressureLevel::Normal => unreachable!(),
            MemoryPressureLevel::Warn if rising => 0.5,
            MemoryPressureLevel::Warn => 0.25,
            MemoryPressureLevel::Critical => 1.0,
        };

        let report = if let Some(cache) = prefix {
            match cache.evict_fraction(fraction) {
                Ok(report) => report,
                Err(error) => {
                    eprintln!("genie: memory guard failed to shed prefix cache: {error}");
                    GcReport::default()
                }
            }
        } else {
            GcReport::default()
        };

        self.last_acted = current;
        self.last_shed_at = Some(Instant::now());

        let action = match current {
            MemoryPressureLevel::Warn => ShedAction::TrimWarn(report),
            MemoryPressureLevel::Critical => ShedAction::ClearCritical(report),
            MemoryPressureLevel::Normal => unreachable!(),
        };
        if report.evicted > 0 {
            eprintln!(
                "genie: memory guard ({current:?}) evicted {} unpinned segments ({} bytes freed, {} bytes live)",
                report.evicted, report.freed_bytes, report.live_bytes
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
    fn guard_triggers_on_rising_edges_and_resets_on_normal() {
        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard = MemoryGuard::new(src.clone());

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

        // Returning to Normal resets edge state.
        src.set(MemoryPressureLevel::Normal);
        assert!(guard.enforce(None).is_none());

        src.set(MemoryPressureLevel::Warn);
        assert!(matches!(guard.enforce(None), Some(ShedAction::TrimWarn(_))));
    }

    /// Bytes one stored prefix of the fixture holds: one page plus its GDN
    /// snapshot. Read from the fixture layout so the tests size their budgets
    /// from the real numbers rather than a guess.
    fn unit_bytes() -> u64 {
        let layout = crate::test_support::layout(32);
        layout.page_bytes() as u64
            + layout.convolution_bytes() as u64
            + layout.recurrent_bytes() as u64
    }

    /// Eight equal 32-token prefixes, each holding one page plus its GDN
    /// snapshot. The caller sizes the hot budget from [`unit_bytes`].
    fn cache_with_eight_prefixes(cache: &mut PrefixCache) -> u64 {
        let ns = cache.derive_namespace("genie");
        let page_bytes = cache.layout().page_bytes();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();
        let unit = page_bytes as u64 + conv_bytes as u64 + rec_bytes as u64;
        for i in 0..8u32 {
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
        use crate::test_support;

        let unit = unit_bytes();
        let layout = test_support::layout(32);
        let budget = 11 * unit;
        assert!(
            crate::prefix_cache::store_bytes(&layout) <= budget,
            "the budget must hold one full prefix"
        );
        let mut cache = test_support::cache_under_test(budget);
        cache_with_eight_prefixes(&mut cache);
        assert_eq!(cache.live_bytes(), 8 * unit);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(50));
        assert!(guard.enforce(Some(&mut cache)).is_none());

        // The rising edge sheds 50% of the eight prefixes.
        src.set(MemoryPressureLevel::Warn);
        let action = guard.enforce(Some(&mut cache)).expect("rising warn sheds");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 4));
        assert_eq!(cache.live_bytes(), 4 * unit);

        // A sustained `Warn` inside the re-arm cooldown sheds nothing.
        assert!(guard.enforce(Some(&mut cache)).is_none());

        // After the `Warn` re-arm interval it trims a quarter: one of four.
        std::thread::sleep(Duration::from_millis(60));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("sustained warn trims");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 1));
        assert_eq!(cache.live_bytes(), 3 * unit);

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
        use crate::test_support;

        let unit = unit_bytes();
        let mut cache = test_support::cache_under_test(11 * unit);
        cache_with_eight_prefixes(&mut cache);

        let src = Arc::new(TestSource::new(MemoryPressureLevel::Normal));
        // The `Warn` re-arm is set to 200 ms, well under the five-second
        // `Critical` re-arm. A sustained `Warn` that trims after ~230 ms is
        // using the `Warn` interval; the old code re-armed it on the
        // `Critical` one and would still be cooling down.
        let mut guard =
            MemoryGuard::new(src.clone()).with_warn_rearm_interval(Duration::from_millis(200));
        src.set(MemoryPressureLevel::Warn);
        let action = guard.enforce(Some(&mut cache)).expect("rising warn sheds");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 4));

        std::thread::sleep(Duration::from_millis(50));
        assert!(guard.enforce(Some(&mut cache)).is_none());
        assert_eq!(cache.live_bytes(), 4 * unit);

        std::thread::sleep(Duration::from_millis(180));
        let action = guard
            .enforce(Some(&mut cache))
            .expect("sustained warn trims");
        assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 1));
        assert_eq!(cache.live_bytes(), 3 * unit);
    }

    #[test]
    fn critical_clears_immediately_and_bypasses_the_warn_floor() {
        use crate::test_support;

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
}
