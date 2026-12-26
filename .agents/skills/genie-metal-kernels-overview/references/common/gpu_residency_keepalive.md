# macOS GPU Residency Keep-Alive (`use_resource` Heartbeat)

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Eliminate the `+300–1,100 ms` macOS AGX GPU re-wiring stall after `>= 1 s` idle gaps in long-lived serving processes (`genie serve`) by issuing a 1-thread Metal heartbeat every `250 ms` that explicitly marks every live large allocation (`>= 1 MiB`) resident via `use_resource(..., Read)`.

## Hardware Fact & Roofline
- **macOS AGX idle unwiring behavior**: After `~1.0 s` with no committed Metal command buffer referencing a process's GPU buffers, the macOS AGX driver unwires those allocations even when they remain allocated in `MTLStorageModeShared` or attached to an `MTLResidencySet`. The next real inference command buffer pays a `300–1,100 ms` kernel-side page re-wiring stall before `GPUStartTime`. `[MEASURED]`
- **Apple M5 Max (`40c`, `64 GiB` UMA, macOS `26.6.2`) A/B idle-stall probe** (`15.0 GiB` / `18.5 GiB` resident `Q4G64` weights, `genie serve --no-prefix-cache`, 64-token prompt, 4-token follow-up, `temperature = 0`): `[MEASURED]`
  - **Target-only (`15.0 GiB` resident weights, `--no-speculative`)**:
    - `--no-gpu-keepalive` (OFF): `hot_0.2s = 271.9 / 270.6 ms`, `idle_1.5s = 652.3 ms` (`+381 ms`), `idle_3.0s = 618.3 ms` (`+347 ms`), `idle_5.0s = 649.9 ms` (`+379 ms`), `hot_again_0.2s = 271.2 ms`.
    - Default `gpu_keepalive` (ON): `hot_0.2s = 269.7 / 272.4 ms`, `idle_1.5s = 285.5 ms` (**`-366.8 ms`**), `idle_3.0s = 299.3 ms` (**`-319.0 ms`**), `idle_5.0s = 274.2 ms` (**`-375.7 ms`**), `hot_again_0.2s = 259.5 ms`.
    - Active 64-token decode throughput: `33.00 tok/s` (OFF) vs `32.69 tok/s` (ON, within `< 1%` run-to-run variance).
  - **Target + drafter (`18.5 GiB` resident weights, `--speculative`)**:
    - `--no-gpu-keepalive` (OFF): `hot_0.2s = 265.5 / 263.5 ms`, `idle_1.5s = 638.9 ms` (`+374 ms`), `idle_3.0s = 606.5 ms` (`+342 ms`), `idle_5.0s = 662.7 ms` (`+398 ms`), `hot_again_0.2s = 268.6 ms`.
    - Default `gpu_keepalive` (ON): `hot_0.2s = 269.4 / 263.4 ms`, `idle_1.5s = 285.8 ms` (**`-353.1 ms`**), `idle_3.0s = 282.3 ms` (**`-324.2 ms`**), `idle_5.0s = 275.5 ms` (**`-387.2 ms`**), `hot_again_0.2s = 262.5 ms`.
    - Active 64-token speculative decode throughput: `113.35 tok/s` (OFF) vs `112.53 tok/s` (ON, within `< 1%` run-to-run variance).
- **Apple M2 Ultra (`76c`, `192 GiB` UMA, `apple8`/`metal4`, macOS `27.0.1`) A/B idle-stall probe** (`15.0 GiB` resident `Q4G64` weights, `genie serve --no-prefix-cache`, 4-token follow-up, `temperature = 0`): `[MEASURED]`
  - `--no-gpu-keepalive` (OFF): `hot_0.2s = 601.0 ms`, `idle_1.5s = 1,056.9 ms` (**`+455.9 ms`**), `idle_3.0s = 1,061.0 ms` (**`+460.0 ms`**), `idle_5.0s = 1,055.7 ms` (**`+454.7 ms`**), `hot_again_0.2s = 590.7 ms`.
  - Default `gpu_keepalive` (ON): `hot_0.2s = 606.1 ms`, `idle_1.5s = 607.3 ms` (**`-449.6 ms`**), `idle_3.0s = 610.4 ms` (**`-450.6 ms`**), `idle_5.0s = 605.5 ms` (**`-450.2 ms`**), `hot_again_0.2s = 588.3 ms` — completely flat across all idle gaps!
- **Residual `~10–25 ms` delta at `1.5s–5.0s` with keep-alive ON**: Attributable to GPU DVFS clock ramp from idle frequency rather than page re-wiring (`[INFERRED]`).

## When Needed (Trigger)
- Long-lived interactive serving processes (`genie serve`) where inter-request gaps routinely exceed `1.0 s` (chat turns, agent tool calls, multi-turn sessions). Enabled by default (`gpu_keepalive = true`; opt-out via `--no-gpu-keepalive` or `GENIE_NO_GPU_KEEPALIVE=1`).
- **Do NOT enable** in one-shot CLI runs (`genie generate`) or unit tests (`EngineConfig::gpu_keepalive = false`), which exit immediately after a single request and should not spawn a background thread.
- **Strict skip / backoff conditions** (zero interference during active work and immediate release under system memory pressure):
  1. `in_flight > 0` (`ActiveWorkGuard` held during active prefill/decode),
  2. `< 250 ms` elapsed since the last real (non-keepalive) Metal command buffer commit,
  3. macOS VM memory pressure above Normal (`sysctlbyname("kern.memorystatus_vm_pressure_level") > 1`, i.e. Warn `2` or Critical `4`), or
  4. Tracked live large-buffer registry (`>= 1 MiB`) is empty.

## Data Orchestration & Minimal MSL Pattern
1. **Minimal 1-thread kernel** (`crates/metal/kernels/nn_core.metal`):
   ```metal
   kernel void gpu_keepalive_touch(device uint* counter [[buffer(0)]]) {
       counter[0] += 1u;
   }
   ```
2. **Leak-free weak registry & heartbeat dispatch** (`crates/metal/src/nn/keepalive.rs`):
   - Every `Device::buffer` / `Device::buffer_zero_copy` allocation with `bytes >= 1 MiB` attaches an `Option<Arc<TrackedBuffer>>` to `Buffer` (cloned into all `Buffer` views) and stores only `Weak<TrackedBuffer>` in the device registry. Dropping the last `Buffer` immediately frees the `MTLBuffer`; dead weak refs are pruned on snapshot/registration.
   - Real commits update a lock-free `AtomicU64` timestamp (`touch_real_commit()`); the heartbeat never calls `touch_real_commit()`.
   - When `should_tick(...)` passes, the `250 ms` `Condvar::wait_timeout` thread snapshots live `Arc<TrackedBuffer>` handles, releases the registry mutex immediately, re-checks `in_flight == 0`, encodes `gpu_keepalive_touch` (`1×1×1` grid, `1×1×1` threads) with `encoder.use_resource(resource, MTLResourceUsage::Read)` for every live tracked buffer, commits, and calls `wait_until_completed()`.
   - On `Device::drop`, setting `stop = true` + `Condvar::notify_all()` wakes and joins the thread cleanly (`24–33 ms` observed on `SIGTERM`).

## Gotchas & Refutations
- **Refuted alternative — empty/dummy kernel without `use_resource`**: Dispatching a 1-thread compute kernel that only touches a tiny counter buffer without declaring `use_resource(..., Read)` on the model weight and KV pool `MTLBuffer`s does **not** prevent macOS AGX from unwiring the large resident allocations; every live large allocation must be referenced via `use_resource` on the heartbeat encoder.
- **Refuted alternative — `MTLResidencySet` alone**: Attaching allocations to an `MTLResidencySet` does not prevent AGX idle unwiring after `~1 s` without active command-buffer submissions.
- **Pinning leak trap**: Storing strong `Retained<ProtocolObject<dyn MTLBuffer>>` handles in a global/device keep-alive list would leak transient large scratch or rebuilt buffers forever. Always hold `Weak<TrackedBuffer>` in the registry and strong `Arc<TrackedBuffer>` inside `Buffer`, dropping temporary strong clones immediately after `wait_until_completed()`.
- **VM pressure cooperation**: Never keep multi-GiB weights artificially wired when macOS enters `Warn` (`2`) or `Critical` (`4`) VM pressure; polling `kern.memorystatus_vm_pressure_level` before each heartbeat lets the OS reclaim wired pages immediately.
- **High-occupancy `StorageModeShared` streaming vs `MTLIOCommandQueue` (`iogpu.dynamic_lwm` eviction stall)**: `[MEASURED]` On Apple M5 Max (`64 GiB` UMA, `vm.pages = 62.53 GiB`, macOS `26.6.2`, `iogpu.dynamic_lwm = 1`, `iogpu.disable_wired_collector = 0`), streaming `44.6 GiB` of `E=128` sparse-MoE experts through `MTLIOCommandQueue` (`MetalIoTransport`) into `29–31 GiB` of `StorageModeShared` slot pools (`36–37 GiB` process UMA, `41 GiB` total system wired) triggers `IOGPU`'s wired collector even with `F_GLOBAL_NOCACHE=1`, collapsing wired pages (`34.2 → 17.5 GiB`), growing VM compressor (`1.0 → 4.1–7.3 GiB`), slowing 3K-token prefill `2.4×` (`5.31 → 12.80 s`), and stalling subsequent decode `7×–111×` (`2.15 → 14.8–239.8 s`, `98.7%` of `com.Metal.CommandQueueDispatch` samples blocked in `IOGPUCommandQueueSubmitCommandBuffers -> iokit_user_client_trap`). Routing `StorageModeShared` streamed pools through `F_NOCACHE + F_RDAHEAD=0` async `PreadTransport` (`AnyIoTransport::open_for_shared_stream`, with RAII `Drop`-joined `IoSubmission` and pinned `Buffer` handles) bypasses both XNU UBC and `IOGPU`'s wired collector, delivering `5.31 s` 3K prefill (`898 tok/s`), `181 ms` cached TTFT (`8.5×` faster), `0` compressor churn (`1.03 GiB`), and zero decode stalls at the full `41.4 GiB` wired footprint. Keep `MetalIoTransport` (`AnyIoTransport::open_auto`) for `StorageModePrivate` destinations or explicit `GENIE_IO_TRANSPORT=metal` overrides.

## Verification & Provenance
- `xcrun metal -Wall -c crates/metal/kernels/nn_core.metal`: `PASS` (0 warnings).
- `cargo test -p metal --lib keepalive`: `3/3 PASS` (`should_tick` gating, weak registration & drop pruning, live Metal thread start/tick/active-guard/clean-drop).
- `cargo test -p genie` + `cargo test -p engine --lib`: `PASS` (384 engine lib tests + CLI `--no-gpu-keepalive` / `GENIE_NO_GPU_KEEPALIVE` tests).
- Live A/B idle-stall probe on `Apple M5 Max (40c, 64 GiB, macOS 26.6.2)`: eliminated `+342–398 ms` idle unwiring stalls across `1.5s / 3.0s / 5.0s` gaps on both `15.0 GiB` target-only (`618–652 ms → 274–299 ms`) and `18.5 GiB` target + drafter (`606–663 ms → 275–286 ms`) with `< 1%` variance on active 64-token decode throughput.
