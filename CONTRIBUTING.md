# Contributing Guidelines

Thank you for contributing to `genie`. This guide outlines how to write specifications, format commits, invoke developer gates, and submit pull requests.

## Architecture and Scope

Before starting work, review the repository design and specifications:

- **Specifications**: Consult `specs/2026-11-23-m2-ultra-baseline.md` for the M2 Ultra baseline specification. All new specs in `specs/yyyy-MM-dd-slug.md` must follow the KEP template enforced by `make lint specs`.
- **Target environment**: `genie` targets Apple Silicon on macOS only (anchored on M2 Ultra / Apple8, compatible with newer Apple Silicon chips). It produces a single binary `genie`. There are no Python bindings.
- **Repository layout**: All scripts reside in `hack/`. All development tools reside in `tools/`, with benchmarks in `tools/bench/`. Workspace crate skeletons reside in `crates/` and `crates/models/`.

## Commit Message Style

All commits must follow Conventional Commits title syntax, include DCO sign-off, and adhere to body formatting constraints.

### Title Format

The commit title must use either `<type>(<scope>): <subject>` or `<type>: <subject>`.

- **Allowed types**: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `build`, `ci`, `revert`, `style`.
- **Scope**: Optional lowercase component name (for example, `feat(metal): add buffer pool`).
- **Breaking changes**: Append `!` before the colon (for example, `feat!: change config syntax` or `feat(engine)!: change config syntax`).
- **Subject**: Write in English, use the imperative mood ("add", not "added" or "adds"), start with a lowercase letter, and do not end with a period.

### Body Format

- **Language and length**: Write in English prose. Every line in the commit body must be at most 72 characters. The 72 characters body line limit is a strict rule with no exception policy.
- **DCO Sign-off**: Every commit must carry a `Signed-off-by:` trailer added using `git commit -s`.
- **Issue links**: Reference relevant issues using `Fixes #n`, `Addresses #n`, or `Relates #n`.

### Worked Commit Examples

#### Example 1: Standard feature commit

```text
feat(metal): add command buffer cache

Add a lightweight cache for reusable Metal command buffers.
All cache access paths remain thread-safe under parallel execution.

Fixes #42

Signed-off-by: Jane Contributor <jane@example.com>
```

#### Example 2: Scoped chore commit

```text
chore: update developer gate instructions

Clarify required arguments for the developer gate wrapper script.
All body lines stay within the 72-character limit.

Signed-off-by: Jane Contributor <jane@example.com>
```

### Review Verification Split

- **Automated by `commitsar` (`v1.0.3`)**: Validates Conventional Commits title format, allowed types, optional scope, and breaking change marker.
- **Automated by `make lint commits`**: Validates presence of the `Signed-off-by:` trailer and verifies that every body line does not exceed 72 characters.
- **Enforced by human review**: Verifies imperative mood, lowercase subject, absence of trailing periods, and accurate issue references.

## Building from Source

Building requires macOS on Apple Silicon (`arm64`) with Rust and the Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`):

```sh
make build
# Release binary: target/release/genie
```

To build the standalone release tarball and local `@gpustack/genie` npm package:

```sh
make package
# Or install the local npm package globally:
make package install
```

### Cross-Version macOS and Metal Compatibility

`genie` ships a single `arm64` macOS binary that adapts to the host OS and GPU generation at runtime:

| Support Tier | macOS / Metal | Runtime Capabilities |
| --- | --- | --- |
| **Recommended** | **macOS 26.0+ (Tahoe / Metal 4.0)** | Full Metal 4 tensor-operations acceleration (`genie-tensor.metallib`) on Apple10+ (M5 / M5 Max), `MTLResidencySet` residency sets, and peak prefill/decode throughput. |
| **Compatible (Enhanced)** | **macOS 15.0+ (Sequoia / Metal 3.2)** | Baseline Metal 3.1 kernel library (`genie.metallib`) plus hardware `MTLResidencySet` support. |
| **Compatible (Minimum)** | **macOS 14.0+ (Sonoma / Metal 3.1)** | Baseline Metal 3.1 kernel library (`genie.metallib`) with graceful no-op fallback when `MTLResidencySet` is absent (resources stay bound per-encoder and via `use_resource`). |

> **Upgrade note:** macOS 26.0+ (Metal 4.0) is strongly recommended for the best performance and driver stability. If you experience degraded throughput or Metal driver/runtime errors on an older macOS release (macOS 14.x or 15.x), upgrade macOS to the latest supported release.

#### Per-Library Metal Compilation Targets

[`hack/lib/build-metallib.sh`](hack/lib/build-metallib.sh) compiles embedded kernel libraries with explicit per-library language and OS targets so a binary built on macOS 26+ remains loadable on macOS 14.0+:

- **`genie.metallib` and `genie-mlp-fused.metallib`**: compiled with `-std=metal3.1 -mmacosx-version-min=14.0 -Wno-c++17-extensions` (AIR 2.6 / macOS 14.0). Loaded on all supported macOS versions.
- **`genie-tensor.metallib`**: compiled with `-std=metal4.0 -mmacosx-version-min=26.0` (AIR 2.8 / macOS 26.0). Loaded only at runtime when the device reports Apple10+ and `MTLGPUFamilyMetal4`.

#### Deployment Target and Verification

Both [`hack/build.sh`](hack/build.sh) (`make build`) and [`hack/package.sh`](hack/package.sh) (`make package`) default to `MACOSX_DEPLOYMENT_TARGET=14.0` (overridable via the environment) so the Mach-O binary carries `minos 14.0`. `make package` automatically verifies both the Mach-O minimum OS version and the embedded metallib targets. You can run the same checks manually:

```sh
# 1. Verify the Mach-O binary targets macOS 14.0 (minos <= 14.0)
otool -l target/release/genie | grep -A 4 LC_BUILD_VERSION

# 2. Rebuild and verify metallib Metal 3.1 (macOS 14.0) vs Metal 4.0 (macOS 26.0) targets
bash hack/lib/build-metallib.sh /tmp/genie-metallib-check
python3 hack/lib/verify-metallib.py --check-targets /tmp/genie-metallib-check
xcrun metal-vtool -show /tmp/genie-metallib-check/genie.metallib | head -n 12
```

## Running the Developer Gate

Before submitting changes, run the repository checks:

```sh
make lint
make test
make lint commits <baseline>
```

The checks verify:

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. Metallib freshness (`hack/lib/verify-metallib.py`)
4. `cargo test --workspace` (or `make test cpu` and `make test convert`)
5. Commit style verification (`commitsar`, DCO trailer check, and 72-character body line check)

### Environment Requirements

- **Commitsar**: Set `COMMITSAR_BIN` (or install `commitsar` on `PATH`) to enforce Conventional Commit checks alongside the DCO and 72-character body line checks.
- **Explicit baseline**: Provide an explicit local commit SHA or branch ref (such as `main`) to `make lint commits <baseline>`.

## Pull Request Guidelines

- **PR title**: Must match Conventional Commits format (`<type>(<scope>): <subject>`). Squash merges use the PR title with `(#<n>)` appended as the final merge commit title.
- **PR template**: Use the following structure when submitting a pull request:

```markdown
## Summary
Describe the changes introduced by this pull request.

## Design Alignment
Confirm that changes align with applicable specs.

## Gate Verification
Confirm that `make lint`, `make test`, and `make lint commits <baseline>` passed.

## Related Issues
Fixes #<issue-number>

## Sign-off
Confirm that all commits carry `Signed-off-by:` trailers (`git commit -s`).
```

## Self-Containment and References

- Keep all documentation and specifications self-contained.
- Use relative links that resolve within the committed repository tree.
- Never cite uncommitted local files, off-repo reports, scratch paths, or program ledgers.
- Never include host-specific details, IP addresses, hostnames, timestamps, or `user@host` strings.
