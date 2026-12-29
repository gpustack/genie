# Spec: ColdTier F_NOCACHE Verification and Unified phys_footprint Telemetry

Status: Built
Type: Feature

## Summary

Enable macOS `F_NOCACHE` (`fcntl(fd, 48, 1)`) by default inside [`cold-bench`](../crates/cache/src/bin/cold-bench/harness.rs) (`ColdTier` and `DirectReader`) while keeping [`crates/cache/src/lib.rs`](../crates/cache/src/lib.rs) `#![forbid(unsafe_code)]` and zero-dependency intact, audit missing `.file_prepare(metal::io::configure_cold_file_nocache)` wiring in `crates/engine` test helpers, add an automated `mmap + mincore` positive/negative-control UBC residency verification gate, and unify physical memory telemetry across [`crates/metal/src/os.rs`](../crates/metal/src/os.rs), `genie ps` ([`crates/genie/src/status.rs`](../crates/genie/src/status.rs)), [`cold-bench`](../crates/cache/src/bin/cold-bench/harness.rs), and [`tools/bench`](../tools/bench/bench/runner.py) around unprivileged XNU `proc_pid_rusage(pid, RUSAGE_INFO_V4)` (`ri_phys_footprint`, `ri_interval_max_phys_footprint`, and `ri_lifetime_max_phys_footprint`). In [`tools/bench/bench/report.py`](../tools/bench/bench/report.py), render dual-metric `Peak Footprint / RSS` across all summary tables so `mmap`-loaded weights (which are excluded from `phys_footprint`) and wired IOGPU UMA buffers (which are excluded from `ps` `RSS`) are both visible without biasing cross-engine comparisons.

## Motivation

### Goals

- Keep [`crates/cache/src/lib.rs`](../crates/cache/src/lib.rs) at `#![forbid(unsafe_code)]` with zero non-optional dependencies in [`crates/cache/Cargo.toml`](../crates/cache/Cargo.toml), acknowledging that all nine production `crates/engine` cold-tier callers already wire `.file_prepare(metal::io::configure_cold_file_nocache)`.
- Implement C-variadic macOS `F_NOCACHE` locally inside the [`cold-bench`](../crates/cache/src/bin/cold-bench/harness.rs) binary target (which already permits `unsafe`), apply it by default to `cold-bench`'s `ColdTier` and `DirectReader` with a `--allow-page-cache` CLI opt-out, add an automated `mmap + mincore` positive and negative control test verifying UBC bypass, fix `PurgeOutcome` / `Verdict` semantics for unprivileged `F_NOCACHE` runs (`NoCacheAssumedCold`), keep explicit warm restores genuinely warm, and isolate `MappedReader` from `DirectReader`.
- Audit and add `.file_prepare(metal::io::configure_cold_file_nocache)` to missing `crates/engine` test helpers ([`qwen3_5_test_support.rs`](../crates/engine/src/qwen3_5_test_support.rs) and the cold-corruption test in [`hy4_flash_resident.rs`](../crates/engine/src/hy4_flash_resident.rs)) without forcing artificial unification over residents whose `queue_bytes`, `quota`, `page_size`, and `grid` genuinely differ.
- Expose unprivileged per-PID physical memory queries (`ProcessMemoryFootprint`, `pid_memory_footprint`, and `reset_pid_footprint_interval`) in [`crates/metal/src/os.rs`](../crates/metal/src/os.rs) via Darwin `proc_pid_rusage(pid, RUSAGE_INFO_V4)` (`296`-byte `RusageInfoV4` with compile-time size and offset assertions) and explicit SPI handling for `proc_reset_footprint_interval`, plus a matching size-asserted `RusageInfoV4` in `cold-bench`.
- Upgrade `genie ps` ([`crates/genie/src/status.rs`](../crates/genie/src/status.rs)) to aggregate `pid_memory_footprint` across both supervisor and worker PIDs, display `FOOT` (falling back to `RSS`) in the process table, and update all three `MEM` meter width tiers (`cols >= 108`, `>= 80`, `< 80`) while clarifying that `ioreg` GPU memory is system-wide.
- Run Gate A0 calibration on a live `mmap`-loaded `genie serve` instance (and `mlx-lm` where available) to quantify `phys_footprint` vs `ri_resident_size` vs `ps` `RSS`, then upgrade [`tools/bench`](../tools/bench/bench/runner.py) (`runner.py`, `asr_eval.py`, `report.py`) to track process-tree `phys_footprint` via Darwin `ctypes` (`_RUsageInfoV4`, `sizeof == 296`), separate `load_peak_phys_footprint_gib` from steady-state sub-suite peaks, degrade gracefully when `proc_reset_footprint_interval` is unavailable, and render dual-metric `Peak Footprint / RSS` across all five summary tables.

### Non-Goals

- Weakening [`crates/cache/src/lib.rs`](../crates/cache/src/lib.rs) `#![forbid(unsafe_code)]`, adding dependencies to [`crates/cache/Cargo.toml`](../crates/cache/Cargo.toml), or adding third-party Python packages (`psutil`, `pytest`) to `tools/bench`.
- Replacing `peak_rss_gib` with `peak_phys_footprint_gib` as the sole cross-engine ranking metric (clean file-backed `mmap` weight pages are excluded from `phys_footprint`, so single-metric footprint rankings would systematically undercount `mmap`-based engines).
- Applying `F_NOCACHE` to small `.rec` metadata records or `TRIAL` crash-recovery markers, or disabling `F_RDAHEAD` / enabling `F_GLOBAL_NOCACHE` on sequential `.pay` payload streams.
- Requiring `sudo`, `root`, or `com.apple.system-task-ports` (`task_for_pid`) entitlements for `genie ps`, `cold-bench`, or cross-engine benchmarking.
- Removing `peak_rss_gib`, `asr_perf_peak_rss_gib`, `sample_rss_kib`, or `rss_*_bytes` fields from JSON schemas or breaking historical benchmark JSON rendering in [`report.py`](../tools/bench/bench/report.py).
- Changing `MemoryGuard` UMA eviction thresholds in [`crates/genie/src/main.rs`](../crates/genie/src/main.rs) (recorded as a separate follow-up after Gate A0 calibration).

## Proposal

1. **Zero-Change-to-Library `F_NOCACHE`, `mincore` Gate, and `RusageInfoV4` in `cold-bench` + Engine Test Audit**:
   - Keep [`crates/cache/src/lib.rs`](../crates/cache/src/lib.rs) untouched at `#![forbid(unsafe_code)]`.
   - Inside `crates/cache/src/bin/cold-bench/`, implement Darwin `cold_bench_nocache(file: &File)` using the exact C variadic ABI:
     `extern "C" { fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int; }`
     (on Apple arm64, declaring `fcntl` non-variadic passes the 3rd argument in register `x2` instead of on the stack and silently returns `0` without enabling `F_NOCACHE`).
   - Wire `.file_prepare(cold_bench_nocache)` into `cold-bench`'s `ColdTier` and apply `cold_bench_nocache` in `DirectReader` (`read_at` and `read_all`) by default, with a `--allow-page-cache` CLI opt-out to disable `F_NOCACHE` on both `ColdTier` and `DirectReader`. For the explicit `warm` tier restore case (`tier_restore.warm`), disable `F_NOCACHE` on the warm-only tier reader so warm restores genuinely exercise warm UBC cache hits.
   - Extend `PurgeOutcome` with an explicit `NoCacheAssumedCold` state (paired with `mincore` residency verification) so unprivileged `F_NOCACHE` runs on `DirectReader` report `Verdict::Measured` when `mincore` confirms cold residency instead of unconditionally failing with `Verdict::Incomplete` when `sudo -n /usr/sbin/purge` is unavailable. Keep `MappedReader` running after `DirectReader` on its own per-method tier directory (`root/<method>`) so `mmap` never warms UBC for `DirectReader`.
   - Add an automated `mmap + mincore` residency verification test inside `cold-bench`:
     - **Positive control (`F_NOCACHE` ON)**: write and read `>= 64 MiB` of `.pay` payloads through `ColdTier`, then inspect `.pay` page residency via `mmap + mincore`; residency must be `< 5%` (`~0%`) while `.rec` recovery and CRC32C payload integrity pass identically.
     - **Negative control (`--allow-page-cache` / `F_NOCACHE` OFF)**: run the same write/read flow without `F_NOCACHE` and assert `.pay` residency is `>= 80%`, proving the gate actively detects UBC caching.
   - Benchmark `F_NOCACHE` (`48`) vs `F_NOCACHE_EXT` (`112`) vs cached write/read throughput in `cold-bench` and document the measured comparison.
   - Add a matching compile-time size- and offset-asserted `RusageInfoV4` (`size_of == 296`) and `proc_reset_footprint_interval` wrapper inside `cold-bench` and emit `phys_footprint_before_bytes`, `phys_footprint_peak_bytes`, and `phys_footprint_released_bytes` alongside existing `rss_*_bytes` fields.
   - Add `.file_prepare(metal::io::configure_cold_file_nocache)` to the two missing `crates/engine` test helpers ([`qwen3_5_test_support.rs`](../crates/engine/src/qwen3_5_test_support.rs) and the cold-corruption unit test in [`hy4_flash_resident.rs`](../crates/engine/src/hy4_flash_resident.rs)).

2. **Unprivileged `RusageInfoV4` Telemetry in `crates/metal/src/os.rs` and `genie ps`**:
   - Add `#[repr(C)] struct RusageInfoV4` with compile-time `size_of::<RusageInfoV4>() == 296` and `std::mem::offset_of!` assertions (`ri_wired_size == 56`, `ri_resident_size == 64`, `ri_phys_footprint == 72`, `ri_lifetime_max_phys_footprint == 240`, `ri_interval_max_phys_footprint == 280`), plus `ProcessMemoryFootprint`, `pid_memory_footprint(pid: u32) -> Option<ProcessMemoryFootprint>`, and `reset_pid_footprint_interval(pid: u32) -> bool` in [`crates/metal/src/os.rs`](../crates/metal/src/os.rs).
   - Document `proc_reset_footprint_interval` explicitly as an undocumented Darwin SPI exported by `libsystem_kernel.tbd` (absent from public `<libproc.h>`) and handle non-zero return codes gracefully without panicking.
   - Keep `process_phys_footprint_bytes()` intact for existing callers in [`crates/genie/src/main.rs`](../crates/genie/src/main.rs).
   - Verify interval watermark tracking in `crates/metal/src/os.rs` unit tests using anonymous `mmap`/`munmap` (`darwin_vm::reserve_anonymous` / `unmap_anonymous`, since macOS `libmalloc` retains freed `Vec` allocations): touch `32 MiB`, assert `max_interval_phys_footprint_bytes - baseline >= 32 MiB`, unmap and verify `phys_footprint_bytes` drops, call `reset_pid_footprint_interval`, and assert `max_interval_phys_footprint_bytes` drops near live `phys_footprint_bytes` while `max_lifetime_phys_footprint_bytes` stays elevated. Also verify invalid/exited PID and root PID (`1`) return `None`.
   - Upgrade [`crates/genie/src/status.rs`](../crates/genie/src/status.rs) (`genie ps`) to aggregate `pid_memory_footprint` across BOTH supervisor and worker PIDs (matching how `rss_bytes` is already summed), store `phys_footprint_bytes` and `max_lifetime_phys_footprint_bytes` on `ServiceProcessRow` and `total_phys_footprint_bytes` / `total_max_lifetime_phys_footprint_bytes` on `GenieStatusSnapshot`, switch the process table column header cleanly to `FOOT` when footprint data is present (with `RSS` fallback when absent, such as mocked `ps` unit tests), and update all three `MEM` meter width tiers (`cols >= 108`, `>= 80`, `< 80`) to lead with Genie footprint while labeling `ioreg` GPU memory as system-wide (`sys GPU`).

3. **Gate A0 Calibration and Dual-Metric `tools/bench` `phys_footprint` Tracker**:
   - Execute Gate A0 calibration on a live `genie serve` process with `mmap`-loaded weights (and `mlx-lm` where installed) to measure `ri_phys_footprint`, `ri_resident_size`, and `ps` `RSS`, validating the magnitude of excluded clean `mmap` weight pages.
   - Implement a zero-dependency Darwin `ctypes` `_RUsageInfoV4` (`assert ctypes.sizeof(_RUsageInfoV4) == 296`) `MemoryTracker` in [`tools/bench/bench/runner.py`](../tools/bench/bench/runner.py) using `proc_pid_rusage` and dynamic SPI probing via `getattr(lib, "proc_reset_footprint_interval", None)` with polling fallback (`interval_reset_supported: bool`).
   - Capture `load_peak_phys_footprint_gib` from `ri_lifetime_max_phys_footprint` **before** resetting the footprint interval after server readiness, reset the interval before each sub-suite while accumulating the maximum across sub-suites into `peak_phys_footprint_gib` (`max(load, steady)` or separate `load_peak_phys_footprint_gib` plus steady-state sub-suite peak — emitting both explicitly), retain exited-descendant watermarks across polling, and document multi-worker interval summation as a conservative upper bound.
   - Emit `peak_phys_footprint_gib`, `load_peak_phys_footprint_gib`, `interval_reset_supported`, and `peak_rss_gib` in `runner.py`, and emit `asr_perf_peak_phys_footprint_gib` alongside `asr_perf_peak_rss_gib` in [`tools/bench/bench/asr_eval.py`](../tools/bench/bench/asr_eval.py).
   - Update all five summary tables in [`tools/bench/bench/report.py`](../tools/bench/bench/report.py) to render dual-metric `Peak Footprint / RSS` (formatting `<foot> / <rss> GiB` when both exist, `<rss> GiB` on legacy JSON fixtures lacking footprint keys, and never silently discarding `peak_rss_gib`).

### User Stories

#### Story 1
As a benchmark engineer running `cold-bench` without `sudo purge`, I want `ColdTier` and `DirectReader` to apply `F_NOCACHE` by default (with `--allow-page-cache` for A/B checks), verify UBC bypass via `mmap + mincore`, report `NoCacheAssumedCold` cleanly instead of `Incomplete`, and emit kernel-tracked `phys_footprint_peak_bytes`, so unprivileged runs measure real NVMe cold-restore behavior rather than warm UBC copies.

#### Story 2
As a developer auditing cold-tier callers across `crates/engine`, I want `crates/cache` to preserve its strict `#![forbid(unsafe_code)]` zero-dependency boundary while every production resident and test helper configures `F_NOCACHE` consistently.

#### Story 3
As a user running `genie ps`, I want the process table and UMA meter bar across all terminal widths to display accurate per-service `phys_footprint` (aggregated across supervisor and worker PIDs) alongside system-wide GPU memory and `RSS` without elevated privileges, so reported usage aligns with Activity Monitor and Jetsam budgets.

#### Story 4
As an engineer comparing Genie against `mlx-lm`, `omlx`, `llama.cpp`, `kapitsa`, `splash`, and `uzu` in `tools/bench`, I want every server measured by both XNU `phys_footprint` (including wired Metal/IOGPU UMA buffers and load-time vs steady-state peaks) and `ps` `RSS` (capturing clean `mmap` weight residency), rendered side by side as `Peak Footprint / RSS` so neither `mmap` engines nor anonymous-buffer engines are misrepresented.

### Core Features & Acceptance Criteria

1. **Cold-Bench `F_NOCACHE`, `mincore` Positive/Negative Control, and Engine Test Audit (`crates/cache`, `crates/engine`)**:
   - [`crates/cache/src/lib.rs`](../crates/cache/src/lib.rs) remains `#![forbid(unsafe_code)]` and [`crates/cache/Cargo.toml`](../crates/cache/Cargo.toml) adds zero new dependencies.
   - `cold-bench` applies C-variadic `fcntl(fd, F_NOCACHE, 1)` to its `ColdTier` and `DirectReader` by default, accepts `--allow-page-cache` to opt out, disables `F_NOCACHE` for the explicit `tier_restore.warm` case, and isolates `MappedReader` on its own tier directory after `DirectReader`.
   - `PurgeOutcome` distinguishes `NoCacheAssumedCold` (verified with `mincore` cold residency) from failed purges so unprivileged `F_NOCACHE` `DirectReader` runs yield `Verdict::Measured` when cold residency holds.
   - Automated `mmap + mincore` verification test passes both controls on macOS:
     - Positive control (`F_NOCACHE` ON): `.pay` residency `< 5%` after writing and reading `>= 64 MiB`, with intact `.rec` recovery and CRC32C payload verification.
     - Negative control (`F_NOCACHE` OFF): `.pay` residency `>= 80%`, proving the gate catches UBC caching.
   - `cold-bench` emits `phys_footprint_before_bytes`, `phys_footprint_peak_bytes`, and `phys_footprint_released_bytes` alongside existing `rss_*_bytes` keys via a compile-time size- and offset-asserted `RusageInfoV4` (`size_of == 296`).
   - [`qwen3_5_test_support.rs`](../crates/engine/src/qwen3_5_test_support.rs) and the cold-corruption test in [`hy4_flash_resident.rs`](../crates/engine/src/hy4_flash_resident.rs) configure `.file_prepare(metal::io::configure_cold_file_nocache)`.

2. **Rust `RusageInfoV4` Telemetry (`crates/metal`, `crates/genie`)**:
   - `RusageInfoV4` in [`crates/metal/src/os.rs`](../crates/metal/src/os.rs) enforces compile-time `size_of::<RusageInfoV4>() == 296` and field offsets (`ri_wired_size == 56`, `ri_resident_size == 64`, `ri_phys_footprint == 72`, `ri_lifetime_max_phys_footprint == 240`, `ri_interval_max_phys_footprint == 280`).
   - On macOS, `metal::os::pid_memory_footprint(std::process::id())` succeeds unprivileged and agrees with `metal::os::process_phys_footprint_bytes()` within `<= 4 MiB`; anonymous `mmap` touch of `32 MiB` confirms `max_interval_phys_footprint_bytes - baseline >= 32 MiB`, `munmap` reduces live `phys_footprint_bytes`, and `reset_pid_footprint_interval` lowers `max_interval_phys_footprint_bytes` near live `phys_footprint_bytes` while `max_lifetime_phys_footprint_bytes` remains elevated. Invalid/exited PID and root PID (`1`) return `None`.
   - `genie ps` ([`crates/genie/src/status.rs`](../crates/genie/src/status.rs)) aggregates `pid_memory_footprint` across both supervisor and worker PIDs, renders `FOOT` (with `RSS` fallback) in the process table, updates all three `MEM` meter width tiers (`cols >= 108`, `>= 80`, `< 80`) with explicit system-wide GPU labeling (`sys GPU`), and preserves clean `rss_bytes` fallback for mocked `ps` unit tests.

3. **Gate A0 Calibration and Dual-Metric `tools/bench` (`runner.py`, `asr_eval.py`, `report.py`)**:
   - Gate A0 calibration measures a live `genie serve` (`mmap` weights) process (and `mlx-lm` if installed) and records `ri_phys_footprint`, `ri_resident_size`, and `ps` `RSS`.
   - [`tools/bench/bench/runner.py`](../tools/bench/bench/runner.py) asserts `ctypes.sizeof(_RUsageInfoV4) == 296` on Darwin, probes `proc_reset_footprint_interval` dynamically via `getattr(lib, ..., None)` with polling fallback (`interval_reset_supported`), records `load_peak_phys_footprint_gib` prior to post-readiness interval reset, resets per sub-suite, preserves exited-descendant watermarks, and emits `peak_phys_footprint_gib`, `load_peak_phys_footprint_gib`, and `peak_rss_gib`.
   - [`tools/bench/bench/asr_eval.py`](../tools/bench/bench/asr_eval.py) emits `asr_perf_peak_phys_footprint_gib` alongside `asr_perf_peak_rss_gib`.
   - [`tools/bench/bench/report.py`](../tools/bench/bench/report.py) renders dual-metric `Peak Footprint / RSS` across all five summary tables (`_render_model_table`, `_render_vision_table`, `_render_multiturn_table`, `_render_asr_perf_table`, `_render_systemone_perf_table`) with graceful single-value fallback on legacy JSON fixtures.
   - All existing `make test harness` tests pass alongside new tests covering `_RUsageInfoV4` layout, SPI fallback, multi-child and exited-child tracking, `load_peak_phys_footprint_gib` separation, and dual-metric report rendering.

### Notes / Constraints / Caveats

- **Apple arm64 `fcntl` Variadic ABI**: On Apple arm64, `fcntl(int fd, int cmd, ...)` takes its third argument on the stack. Declaring `fn fcntl(fd: c_int, cmd: c_int, arg: c_int) -> c_int` passes `arg` in register `x2`, causing `fcntl(fd, F_NOCACHE, 1)` to silently return `0` without enabling `F_NOCACHE`. All Rust FFI declarations must use `fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int`.
- **UBC Accounting in XNU**: Clean file-backed UBC pages are not charged to `ri_phys_footprint`. Consequently, `phys_footprint` delta cannot distinguish `F_NOCACHE` ON vs OFF; `mmap + mincore` page residency is the required positive/negative verification gate.
- **`proc_reset_footprint_interval` SPI**: `proc_reset_footprint_interval` is exported by `libsystem_kernel.tbd` rather than public `<libproc.h>`. Both Rust and Python wrappers must document its SPI status and fall back cleanly to polled peaks (`interval_reset_supported: false`) when unavailable or returning non-zero.
- **Multi-Process Watermark Semantics**: XNU tracks `ri_interval_max_phys_footprint` per PID rather than per process group. Summing per-worker interval maxima across a multi-worker tree is a **conservative upper bound** on simultaneous peak footprint; callers and reports must document this bound explicitly.
- **Rust Identifier Naming (`AGENTS.md`)**: Use single-capital acronyms (`RusageInfoV4`, `ProcessMemoryFootprint`), prefix bounds with `max_*` (`max_lifetime_phys_footprint_bytes`, `max_interval_phys_footprint_bytes`), and suffix byte quantities with `*_bytes`.
- **Separate `RusageInfoV4` Definitions**: Because `crates/cache` remains zero-dependency and cannot depend on `crates/metal`, `RusageInfoV4` is defined in three places (`crates/metal/src/os.rs`, `crates/cache/src/bin/cold-bench/`, and `tools/bench/bench/runner.py`), each carrying an explicit `size == 296` and field-offset assertion.

### Boundaries

- **Always:** Keep `crates/cache/src/lib.rs` `#![forbid(unsafe_code)]`; declare `fcntl` as C variadic; fail open if `fcntl(fd, F_NOCACHE, 1)` returns `-1`; assert `size_of::<RusageInfoV4>() == 296` and key field offsets at compile/load time; provide clean non-macOS fallbacks; preserve `peak_rss_gib`, `asr_perf_peak_rss_gib`, and `rss_*_bytes` JSON keys.
- **Ask first:** Adding any dependency to `crates/cache/Cargo.toml`, weakening `#![forbid(unsafe_code)]` in `crates/cache/src/lib.rs`, altering `.pay`/`.rec` on-disk formats, changing `MemoryGuard` shedding thresholds in `crates/engine`/`crates/genie`, or removing legacy RSS fields.
- **Never:** Invoke `sudo` or privileged `purge` automatically in tests; disable `F_RDAHEAD` or enable `F_GLOBAL_NOCACHE` on sequential `.pay` streams; apply `F_NOCACHE` to `.rec` metadata files; replace `peak_rss_gib` with `peak_phys_footprint_gib` alone for cross-engine comparisons; or index raw byte offsets (`buf[72:80]`) without a size-asserted struct.

### Risks and Mitigations

- **Clean `mmap` weight pages excluded from `phys_footprint` bias cross-engine rankings** -> Mitigated by Gate A0 live calibration and rendering dual-metric `Peak Footprint / RSS` in every `tools/bench` summary table.
- **`proc_reset_footprint_interval` SPI changes or fails on future macOS releases** -> Mitigated by dynamic `getattr` probing in Python, explicit non-zero status handling in Rust, and automatic fallback to polled peak tracking (`interval_reset_supported: false`).
- **macOS `libmalloc` retains freed `Vec` heap pages, causing unit tests to miss footprint release** -> Mitigated by allocating and unmapping `32 MiB` via anonymous `mmap`/`munmap` (`darwin_vm::reserve_anonymous` / `unmap_anonymous`) in the `crates/metal` interval-reset unit test.
- **Filesystems that reject `F_NOCACHE` (e.g., virtual/RAM mounts)** -> Mitigated by treating `fcntl` as a fail-open hint and verifying residency via `mincore` when classifying cold runs.
- **Short-lived worker exits before benchmark teardown** -> Mitigated in `MemoryTracker` by caching last-seen per-PID `ri_interval_max_phys_footprint` and `ri_lifetime_max_phys_footprint` on every poll.

## Design Details

### Commands

```sh
# Workspace formatting, clippy (-D warnings), metallib freshness, and spec checks
make lint
python3 hack/lib/verify-specs.py

# Cache library & cold-bench tests (including mincore positive & negative controls)
cargo test -p cache
cargo test -p cache --features cold-bench

# Metal OS telemetry, engine prefix_cache, and genie ps status tests
cargo test -p metal --lib os::
cargo test -p engine --lib prefix_cache
cargo test -p genie --lib status::

# Python cross-engine benchmark harness & report unittest suite
make test harness
```

### Project Structure

- [`crates/metal/src/os.rs`](../crates/metal/src/os.rs) — `RusageInfoV4` (compile-time `296`-byte size & offset assertions), `ProcessMemoryFootprint`, `pid_memory_footprint`, `reset_pid_footprint_interval` (SPI-documented), and anonymous `mmap` interval-reset unit tests.
- [`crates/cache/src/bin/cold-bench/main.rs`](../crates/cache/src/bin/cold-bench/main.rs) & [`crates/cache/src/bin/cold-bench/harness.rs`](../crates/cache/src/bin/cold-bench/harness.rs) — C-variadic `F_NOCACHE` hook, `--allow-page-cache` CLI flag, `mincore` residency probe and positive/negative-control tests, `PurgeOutcome::NoCacheAssumedCold`, isolated warm restore, `RusageInfoV4` telemetry (`phys_footprint_{before,peak,released}_bytes`), and `F_NOCACHE` vs `F_NOCACHE_EXT` vs cached benchmark comparison.
- [`crates/engine/src/qwen3_5_test_support.rs`](../crates/engine/src/qwen3_5_test_support.rs) & [`crates/engine/src/hy4_flash_resident.rs`](../crates/engine/src/hy4_flash_resident.rs) — Add `.file_prepare(metal::io::configure_cold_file_nocache)` to the two missing test helpers.
- [`crates/genie/src/status.rs`](../crates/genie/src/status.rs) — Aggregate `pid_memory_footprint` across supervisor + worker PIDs, `FOOT`/`RSS` column header, and three-tier `MEM` meter layout (`>= 108`, `>= 80`, `< 80`) with explicit `sys GPU` clarification.
- [`tools/bench/bench/runner.py`](../tools/bench/bench/runner.py), [`tools/bench/bench/asr_eval.py`](../tools/bench/bench/asr_eval.py), [`tools/bench/bench/report.py`](../tools/bench/bench/report.py), & `tools/bench/tests/test_*.py` — Darwin `ctypes` `_RUsageInfoV4` `MemoryTracker` with SPI probing, `load_peak_phys_footprint_gib` capture, per-suite interval reset, exited-descendant watermark caching, and dual-metric `Peak Footprint / RSS` rendering across all five summary tables.

### Code Style

Follow `AGENTS.md` naming conventions (`UpperCamelCase` single-capital acronyms, `max_*` prefix on bounds, `*_bytes` unit suffixes, C-variadic `fcntl`, and compile-time layout assertions):

```rust
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemoryFootprint {
    pub phys_footprint_bytes: u64,
    pub max_lifetime_phys_footprint_bytes: u64,
    pub max_interval_phys_footprint_bytes: u64,
    pub resident_bytes: u64,
    pub wired_bytes: u64,
}

#[cfg(target_os = "macos")]
const _: () = {
    assert!(std::mem::size_of::<RusageInfoV4>() == 296);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_wired_size) == 56);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_resident_size) == 64);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_phys_footprint) == 72);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_lifetime_max_phys_footprint) == 240);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_interval_max_phys_footprint) == 280);
};
```

### Implementation Plan

- [x] **T1 · Unprivileged `RusageInfoV4` telemetry in `crates/metal/src/os.rs`**
      Blocked by: None
      Owns: `crates/metal/src/os.rs`
      Acceptance: Implement `RusageInfoV4` (`size_of == 296` and field-offset assertions), `ProcessMemoryFootprint`, `pid_memory_footprint`, and SPI-documented `reset_pid_footprint_interval` on macOS (non-macOS stubs returning `None`/`false`), preserving `process_phys_footprint_bytes()`. Add unit tests verifying self-PID parity (`<= 4 MiB`), anonymous `mmap`/`munmap` `32 MiB` touch + interval peak + reset + preserved lifetime max, nonexistent PID -> `None`, and PID `1` -> `None`.
      Verify: `cargo test -p metal --lib os::`

- [x] **T2 · `cold-bench` `F_NOCACHE`, `mincore` positive/negative controls, `RusageInfoV4` telemetry, and engine test audit**
      Blocked by: None
      Owns: `crates/cache/src/bin/cold-bench/**`, `crates/engine/src/qwen3_5_test_support.rs`, `crates/engine/src/hy4_flash_resident.rs`
      Acceptance: Preserve `crates/cache/src/lib.rs` `#![forbid(unsafe_code)]` and zero library dependencies. Implement C-variadic `fcntl(F_NOCACHE)` in `cold-bench`, wire it into `ColdTier` and `DirectReader` by default with `--allow-page-cache`, keep `tier_restore.warm` genuinely warm, add `PurgeOutcome::NoCacheAssumedCold` paired with `mincore` verification, isolate `MappedReader` after `DirectReader`, emit `phys_footprint_{before,peak,released}_bytes` via size-asserted `RusageInfoV4`, add `mmap + mincore` positive (`< 5%`) and negative (`>= 80%`) control tests, benchmark `F_NOCACHE` vs `F_NOCACHE_EXT` vs cached, and wire `metal::io::configure_cold_file_nocache` in the two missing `crates/engine` test helpers.
      Verify: `cargo test -p cache && cargo test -p cache --features cold-bench && cargo test -p engine --lib prefix_cache`

- [x] **T3 · Upgrade `genie ps` (`crates/genie/src/status.rs`) with supervisor+worker `phys_footprint`**
      Blocked by: T1
      Owns: `crates/genie/src/status.rs`
      Acceptance: Aggregate `pid_memory_footprint` across both supervisor and worker PIDs, render `FOOT` (fallback `RSS`) in the process table, update all three `MEM` meter tiers (`cols >= 108`, `>= 80`, `< 80`) with explicit `sys GPU` clarification, preserve mocked-`ps` RSS fallback, and add unit tests covering all three widths and fallback behavior.
      Verify: `cargo test -p genie --lib status::`

- [x] **T4 · Gate A0 calibration and dual-metric `tools/bench` `MemoryTracker` + report tables**
      Blocked by: None
      Owns: `tools/bench/bench/**`, `tools/bench/tests/**`
      Acceptance: Run Gate A0 calibration against live `genie serve` (`mmap` weights) and `mlx-lm` (where available). Implement Darwin `ctypes` `_RUsageInfoV4` (`sizeof == 296`) `MemoryTracker` with dynamic `proc_reset_footprint_interval` probing and polling fallback (`interval_reset_supported`), capture `load_peak_phys_footprint_gib` prior to post-readiness reset, reset per sub-suite, retain exited-descendant watermarks, document multi-worker interval sum as a conservative upper bound, emit `peak_phys_footprint_gib`, `load_peak_phys_footprint_gib`, `peak_rss_gib`, and `asr_perf_peak_phys_footprint_gib`, render dual-metric `Peak Footprint / RSS` across all five summary tables in `report.py` with legacy JSON fallback, and add comprehensive unit tests.
      Verify: `make test harness`

- [x] **T5 · Full workspace verification and handback**
      Blocked by: T1, T2, T3, T4
      Owns: `specs/2026-12-29-cold-tier-nocache-and-phys-footprint-telemetry.md`
      Acceptance: Update spec status to `Built`, run `make lint`, `python3 hack/lib/verify-specs.py`, and all crate/harness test gates cleanly.
      Verify: `make lint && python3 hack/lib/verify-specs.py && make test harness`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Keep existing `ColdConfig::disabled()` tests in `crates/cache/src/cold.rs` unchanged since `crates/cache` library defaults remain safe and zero-dependency.
- Update `cold-bench` unit tests in `crates/cache/src/bin/cold-bench/harness.rs` to cover `allow_page_cache`, `NoCacheAssumedCold`, and `phys_footprint_*_bytes` JSON keys while preserving failed-purge `Verdict::Incomplete` assertions when `--allow-page-cache` is active.

#### Unit tests
- `crates/metal`: `os::pid_memory_footprint` and `os::reset_pid_footprint_interval` (`sizeof == 296`, offset assertions, self-PID parity `<= 4 MiB`, anonymous `mmap` `32 MiB` spike + drop + interval reset + lifetime preservation, nonexistent PID -> `None`, PID `1` -> `None`).
- `crates/cache` (`cold-bench`): CLI parsing for `--allow-page-cache`, `RusageInfoV4` layout and sampling, `NoCacheAssumedCold` verdict semantics, `phys_footprint_*_bytes` JSON serialization, and `mincore` residency helper.
- `crates/genie`: `status.rs` wide (`>= 108`), medium (`>= 80`), and narrow (`< 80`) `MEM` meter rendering with `sys GPU` label, `FOOT` vs `RSS` process column header, supervisor+worker footprint aggregation, and mocked `ps` RSS fallback.
- `tools/bench`: `_RUsageInfoV4` `ctypes` layout (`296` bytes), dynamic SPI probing and polling fallback (`interval_reset_supported: false`), `load_peak_phys_footprint_gib` vs steady-state peak separation, multi-child and exited-child watermark retention, non-Darwin fallback, and dual-metric `Peak Footprint / RSS` rendering across all five `report.py` summary tables (new and legacy JSON schemas).

#### Integration tests
- `crates/cache` (`cold-bench` with `--features cold-bench`): `mincore` UBC residency positive (`F_NOCACHE` ON -> `< 5%` resident) and negative (`F_NOCACHE` OFF -> `>= 80%` resident) controls over `>= 64 MiB` `.pay` payloads with `.rec` recovery and CRC32C verification.
- `crates/engine`: `cargo test -p engine --lib prefix_cache` verifying prefix-cache and test-helper cold persistence.

#### e2e tests
- Gate A0 live calibration comparing `ri_phys_footprint`, `ri_resident_size`, and `ps` `RSS` on `genie serve` (`mmap` checkpoint) and `mlx-lm` (when available).
- Unprivileged `cold-bench` comparison of `F_NOCACHE` (`48`) vs `F_NOCACHE_EXT` (`112`) vs cached (`--allow-page-cache`) write/read throughput and UBC residency.

## Alternatives

- **Narrow `crates/cache/src/lib.rs` from `#![forbid(unsafe_code)]` to `#![deny(unsafe_code)]` and add `crates/cache/src/sys.rs`**: Rejected because all nine production `crates/engine` residents already configure `.file_prepare(metal::io::configure_cold_file_nocache)`, so weakening the crate-root `#![forbid(unsafe_code)]` guarantee would trade a hard compile-time safety invariant across future modules for minimal incremental coverage; keeping `F_NOCACHE` inside `cold-bench` (which already permits `unsafe`) and fixing the two missing engine test helpers achieves full coverage without weakening `crates/cache`.
- **Replace `peak_rss_gib` with `peak_phys_footprint_gib` as the sole `tools/bench` summary column**: Rejected because XNU excludes clean file-backed `mmap` pages from `phys_footprint`; engines loading multi-GiB weights via `mmap` (`genie`, `llama.cpp`) would appear artificially smaller than anonymous-buffer engines (`mlx-lm`). Dual-metric `Peak Footprint / RSS` shows both physical Jetsam footprint and mapped residency transparently.
- **Use `phys_footprint <= 16 MiB` delta to verify `F_NOCACHE`**: Rejected because XNU does not charge clean UBC file pages to `ri_phys_footprint`, so both `F_NOCACHE` ON and OFF pass that check; `mmap + mincore` residency with an explicit negative control (`>= 80%` when `F_NOCACHE` is OFF) proves the gate actually detects UBC caching.
- **Unify all nine `crates/engine` resident `ColdConfig::builder()` call sites behind one wrapper**: Rejected because residents legitimately differ in `queue_bytes` clamping, quota splitting, `page_size`, `grid`, and `min_tokens`; a wrapper taking every parameter adds indirection without simplifying invariants.

## Open Questions

- None. All scope, verification-gate, SPI-fallback, and dual-metric reporting decisions are finalized above.
