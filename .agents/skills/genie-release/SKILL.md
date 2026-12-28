---
name: genie-release
description: >-
  Run the explicitly authorized Genie SemVer2 release workflow: verify
  preconditions, audit crate version and embedded metallib consistency, execute
  full lint/test/verify/package gates on Apple Silicon, synthesize honest
  release notes with hardware/verification boundaries, and gate every commit,
  tag, push, or GitHub release on explicit operator confirmation.
disable-model-invocation: true
allowed-tools: Bash, Read, Grep, Glob, Edit, Write, AskUserQuestion
---

# Genie Release Runbook

Drive a deterministic Genie release from preflight verification, metallib digest validation, and standalone packaging through release-note synthesis and explicitly authorized git tagging and GitHub Release publication.

## Hard Rules

1. **Explicit-only invocation (`disable-model-invocation: true`, `allow_implicit_invocation: false`)**:
   - Never invoke this workflow implicitly or opportunistically during feature development or bug fixing.
2. **Strict SemVer2 tag format (`^v[0-9]+\.[0-9]+\.[0-9]+(-rc(\.[0-9]+|[0-9]+))?$`)**:
   - Every release tag must match `^v[0-9]+\.[0-9]+\.[0-9]+(-rc(\.[0-9]+|[0-9]+))?$` (for example, `v0.2.0` or `v0.2.0-rc.1`). Hyphen-less pre-release suffixes (`v0.2.0rc1`) or unprefixed versions (`0.2.0`) are rejected.
3. **Separate explicit operator confirmation for every mutating step**:
   - Read-only preflight, version checks, `make lint`, `make test`, `make verify`, and `make package` run automatically.
   - You MUST obtain explicit operator confirmation in the active turn before:
     1. Creating a version-bump commit (`git commit -s`),
     2. Creating a local annotated tag (`git tag -a vX.Y.Z`),
     3. Pushing any branch or tag to a remote (`git push`),
     4. Creating, editing, deleting, or promoting a GitHub Release (`gh release create` / `gh release edit` / `gh release delete`).
4. **Honest hardware and verification boundaries**:
   - Every release note must include a `## Verification & Known Boundaries` section naming the exact Apple Silicon hardware and macOS version verified, distinguishing CI device-free checks (`make test cpu`), local Metal kernel verification (`make verify` + `make verify negative-control`), any unverified chip families, and the actual status of every release stage. `publish-npm` is active: it publishes `@gpustack/genie` to npmjs.com on every `v*` tag push to `gpustack/genie` via npm Trusted Publishers — verify the current job gate in `.github/workflows/ci.yml` before claiming any stage is enabled or disabled.
5. **Protected `.github/workflows/` invariant**:
   - `.github/workflows/` must maintain least-privilege `permissions` and consist only of regular non-symlink `.yml`/`.yaml` files.

## Execution Modes

- **`Interactive` (default)**: Run Phases 0–3, present verification results, package digests, and drafted release notes, and ask for explicit operator confirmation (`AskUserQuestion`) at each mutating gate in Phases 4–7.
- **`Auto` (preflight & dry-run audit)**: Run Phases 0–3 unattended (read-only preflight, version/toolchain audit, full local verification and standalone packaging, and release-note draft), then **stop before Phase 4** without creating commits, tags, pushes, or GitHub releases.
- **`Unpublished-Tag Recovery` (interactive-only)**: Used only when an operator needs to replace an unpublished tag (`vX.Y.Z`). Exports existing release notes before deletion and requires explicit operator confirmation before deleting or recreating the tag.

## Deterministic Release Phases (Phases 0–7)

### Phase 0: Preconditions & Tag Validation (Read-Only)

Validate the requested version `VER`, clean working tree, Apple Silicon host, and existing tags:

```bash
# 1. Validate SemVer2 tag format
printf '%s\n' "$VER" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+(-rc(\.[0-9]+|[0-9]+))?$'

# 2. Confirm clean git working tree and valid .github/workflows/ directory
make lint dirty
test -d .github/workflows && test ! -L .github/workflows

# 3. Inspect target commit, toolchain, and existing tags
git rev-parse HEAD
rustc --version
git tag -l 'v*' --sort=-v:refname | head -n 10
```

### Phase 1: Manifest & Toolchain Consistency Audit (Read-Only)

Verify `crates/genie/Cargo.toml` version, `rust-toolchain.toml`, `.github/workflows/ci.yml` `RUST_TOOLCHAIN`, and `Cargo.lock` synchronization:

```bash
cargo pkgid -p genie
grep '^channel' rust-toolchain.toml
grep 'RUST_TOOLCHAIN:' .github/workflows/ci.yml
```

Note: Only `crates/genie` carries the public release SemVer; internal workspace library crates keep `version = "0.0.0"` and `publish = false`.

### Phase 2: Full Deterministic Local Verification & Packaging Gate (Read-Only)

Run the complete Genie lint, CPU/converter/harness tests, shipped Metal kernel verification, negative-control check, and standalone release packaging on Apple Silicon:

```bash
make lint \
  && make test cpu \
  && make test convert \
  && make test harness \
  && make verify \
  && make verify negative-control \
  && PACKAGE_VERSION="${VER#v}" make package
```

Verify that `make package` confirms the SHA-256 digests of every embedded Metal kernel library, confirms zero embedded repository paths in the release binary, and emits `dist/genie-${VER#v}-aarch64-apple-darwin.tar.gz`, its `.sha256`, and `dist/gpustack-genie-${VER#v}.tgz`.

If any command exits non-zero, **stop immediately** and report the failing gate. Never tag or release a failing tree.

### Phase 3: Release Notes Synthesis (Read-Only Draft)

Identify the previous release tag (`LAST`) reachable from `HEAD` and inspect the commit range:

```bash
LAST=$(git tag -l 'v*' --merged HEAD --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | grep -Fvx "$VER" | head -n 1)
git log --no-merges --pretty='%h %s (%an)' ${LAST:+"$LAST.."}HEAD
```

Draft release notes categorized in this exact order (omitting empty change categories, while **always** keeping `Verification & Known Boundaries`):

1. `## Breaking Changes`
2. `## Features`
3. `## Performance`
4. `## Bug Fixes`
5. `## Documentation`
6. `## Verification & Known Boundaries` (hardware verified, `make verify` / `make package` digest summary, and any known limitations or unverified hardware families)

In **`Auto` (preflight)** mode, stop here and present the verification summary and drafted release notes.

### Phase 4: Version Bump Review & Commit Gate (Explicit Confirmation Required)

If `crates/genie/Cargo.toml` (and `Cargo.lock`) needs a version bump to `${VER#v}`:

1. Present the exact `git diff` of `crates/genie/Cargo.toml` and `Cargo.lock` plus the drafted release notes.
2. Request explicit confirmation via `AskUserQuestion` before creating the signed-off release commit:
   ```bash
   git commit -s -m "chore(release): prepare $VER"
   make lint commits HEAD~1
   ```

### Phase 5: Annotated Git Tag Gate (Explicit Confirmation Required)

Confirm the exact target commit SHA (`git rev-parse HEAD`) with the operator before creating the local annotated tag:

```bash
git tag -a "$VER" -m "Release $VER"
git show "$VER" --quiet
```

#### Unpublished-Tag Recovery (When Replacing an Unpublished Tag)

If `$VER` already exists locally or as an unpublished remote tag and the operator explicitly selects **`Unpublished-Tag Recovery`**:

1. Confirm no immutable external release consumers depend on the tag.
2. If a draft/pre-release object exists on GitHub, export its notes first (`gh release view "$VER" --json body --jq '.body'`).
3. Obtain explicit operator confirmation before deleting the old tag (`git tag -d "$VER"` / `gh release delete "$VER" --yes --cleanup-tag`) and recreating `git tag -a "$VER"`.

### Phase 6: Remote Tag Push & CI Release Verification Gate (Explicit Confirmation Required)

Only after separate explicit operator confirmation in the active turn:

```bash
git push origin "$VER"
```

Pushing `v*` triggers `.github/workflows/ci.yml` (`lint` + `test` + `test-python` → `package` → `release` → `publish-npm`). `publish-npm` publishes `@gpustack/genie` to npmjs.com via npm Trusted Publishers (OIDC): the `latest` dist-tag for GA tags, `next` for pre-release tags, and it skips publication when the exact version already exists. Wait for the tag CI run to finish and inspect the created GitHub Release and uploaded `dist/*` assets:

```bash
gh run watch <run-id> --exit-status
gh release view "$VER" --json tagName,isDraft,isPrerelease,assets
```

For `-rc.N` candidate tags, confirm with the operator before updating release notes and marking `--prerelease=true`.

### Phase 7: Official Release Publication & Summary (Explicit Confirmation Required)

For a final GA tag (`^v[0-9]+\.[0-9]+\.[0-9]+$`), request separate operator confirmation after verifying CI artifacts in Phase 6, then update the GitHub Release with the curated release notes (including `## Verification & Known Boundaries`):

```bash
gh release edit "$VER" \
  --title "$VER" \
  --notes-file <release-notes-file> \
  --draft=false \
  --prerelease=false \
  --latest
gh release view "$VER" --json tagName,isPrerelease,isDraft,url,assets
```

Record the immutable commit SHA, tag name, embedded metallib SHA-256 digests, verification gate summary, and known boundaries in the final operator report.
