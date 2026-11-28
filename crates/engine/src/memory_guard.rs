//! macOS memory-pressure guard (`kern.memorystatus_vm_pressure_level`).
//!
//! Reads macOS virtual-memory pressure via [`metal::os::vm_pressure_level`]
//! behind a mockable [`MemoryPressureSource`] trait and throttled polling so
//! hot decode steps incur zero syscall overhead.
//!
//! Policy:
//! - `Normal` (`level <= 1`): normal operation.
//! - `Warn` (`level == 2`): shed 50% of evictable (unpinned) prefix-cache entries.
//! - `Critical` (`level >= 4`): shed 100% of evictable (unpinned) prefix-cache
//!   entries and reject new request admissions with `Overloaded` (HTTP 503).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cache::evict::GcReport;

use crate::prefix_cache::PrefixCache;

/// Default minimum interval between OS `sysctlbyname` polls.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Default re-arm cooldown before shedding again at the same elevated level.
pub const DEFAULT_REARM_INTERVAL: Duration = Duration::from_secs(5);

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
    /// Proactive 50% eviction of unpinned hot cache entries under `Warn`.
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
}

impl std::fmt::Debug for MemoryGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryGuard")
            .field("last_acted", &self.last_acted)
            .field("rearm_interval", &self.rearm_interval)
            .finish()
    }
}

impl MemoryGuard {
    /// Build a guard reading from `source` with [`DEFAULT_REARM_INTERVAL`].
    pub fn new(source: Arc<dyn MemoryPressureSource>) -> Self {
        Self {
            source,
            last_acted: MemoryPressureLevel::Normal,
            last_shed_at: None,
            rearm_interval: DEFAULT_REARM_INTERVAL,
        }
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
        let rearmed = self
            .last_shed_at
            .is_some_and(|at| at.elapsed() >= self.rearm_interval);
        if !rising && !rearmed {
            return None;
        }

        let fraction = match current {
            MemoryPressureLevel::Normal => unreachable!(),
            MemoryPressureLevel::Warn => 0.5,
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
}
