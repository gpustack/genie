# Spec: Coding Agent Config Sync on Attach/Detach and README Model Table Alignment

Status: Building
Type: Feature

## Summary

This spec adds a client-side `--agent` option to `genie attach` and `genie detach` so users can add, update, and remove Genie model entries across `pi`, `codex`, `claude-code`, `kimi-code`, and `qwen` configuration files without losing existing providers, comments, or secrets. It supports generation models across all five agents and SystemOne decision models (`type: "classifier"` / `api: "typesafe-system-one"`) in `pi`. It also sorts the Supported Models table in [README.md](../README.md) by `Min / Rec UMA` descending and adds a clickable MLX checkpoint link for `Qwen3.8-27B`.

## Motivation

### Goals

- Let Apple Silicon developers register and remove attached Genie models across `pi`, `codex`, `claude-code`, `kimi-code`, and `qwen` in one CLI command (`genie attach` / `genie detach`).
- Support both `Generation` models (all five agents) and `Decision` models (`pi` only, via `type: "classifier"` and `api: "typesafe-system-one"`).
- Preserve all unrelated configuration keys, API keys, secrets, comments, symlinks, file permissions, and formatting inside user JSON and TOML dotfiles.
- Derive context size, output token cap, multimodal capabilities, sampling parameters, and normalized server base URL automatically from the attached Genie model and running server.
- Sort the Language & Multimodal table in [README.md](../README.md) by `Min UMA` descending (breaking ties by `Rec UMA` descending) and provide a direct MLX checkpoint link for `Qwen3.8-27B`.

### Non-Goals

- Persisting synced agent lists inside `attached-models.json` or coupling the background server daemon to user dotfiles.
- Syncing agent configurations from `genie serve`, `genie start`, or `genie stop`.
- Managing Codex named profile files or backing up and restoring previous non-Genie default providers.
- Supporting coding agents beyond the five prioritized targets (`pi`, `codex`, `claude-code`, `kimi-code`, `qwen`) in this spec.
- Syncing `Transcription` (ASR) models to coding agents, or syncing `Decision` models to agents other than `pi`.

## Proposal

Extend `genie attach` and `genie detach` with a repeatable, comma-separated `--agent <target[,...]>` flag handled strictly on the CLI side after the local UDS control-plane operation succeeds. Add a lossless configuration sync module in `crates/genie` that reads each target agent's JSON (`serde_json`) or TOML (`toml_edit`) file, applies surgical add/update/remove operations scoped strictly to Genie-owned entries, and writes updates atomically while preserving symlinks and POSIX file permissions. Reorder the Supported Models Language & Multimodal table in [README.md](../README.md) by `Min / Rec UMA` descending and link `Qwen3.8-27B` to its MLX 4-bit Hugging Face repository.

### User Stories

#### Story 1
As a local developer, I want to pass `--agent` to `genie attach` for `pi`, `codex`, `claude-code`, `kimi-code`, or `qwen`, so that Genie automatically adds or updates the model and Genie provider configuration without manual JSON/TOML edits.

#### Story 2
As a developer who uses both cloud and local models, I want Genie to touch only Genie-owned fields and entries when editing agent configs, so that my existing providers, API keys, secrets, comments, and unrelated settings remain intact.

#### Story 3
As a local developer, I want to pass `--agent` to `genie detach` (for one model or `--all`), so that removed Genie models are cleaned out of my coding agent configurations.

#### Story 4
As an Apple Silicon user browsing [README.md](../README.md), I want the Supported Models table ordered by `Min / Rec UMA` from highest to lowest and `Qwen3.8-27B` linked to its MLX checkpoint URL, so that I can quickly pick and download a model that fits my Mac.

### Core Features & Acceptance Criteria

#### 1. CLI Flag Surface (`genie attach` & `genie detach`)

- Both `genie attach` and `genie detach` accept `--agent <target[,...]>` and `--agent=<target[,...]>` (repeatable and comma-separated, e.g., `--agent pi,qwen` or `--agent kimi-code --agent codex`).
- Accepted values are `pi`, `codex`, `claude-code`, `kimi-code`, `qwen`, and `all` (matched case-insensitively and deduplicated in deterministic order).
- Unknown, empty, or trailing/leading empty CSV items (e.g., `--agent ""`, `--agent pi,`, `--agent cursor`) fail fast during CLI parsing before contacting the UDS control socket.
- Strip `--agent` before building `AttachRequest.arguments` so it never persists into `attached-models.json` or appears in `genie ps --args`.
- Passing `--agent` on `genie detach` without specifying a model or `--all` fails with the existing detach validation error.
- Omitting `--agent` on `genie attach` or `genie detach` preserves existing behavior and touches no agent config files.
- When `--agent all` is passed, Genie targets only agents whose config file or parent config directory already exists on disk (see the exact path table in `Design Details`). It never creates config directories for uninstalled agents.
- When an explicit agent name is passed:
  - On `attach`, Genie creates missing parent directories and initializes a new config file if absent.
  - On `detach`, a missing config file is treated as a clean no-op.
- When `genie detach --all --agent ...` runs against a daemon with zero attached models, Genie still queries `status.endpoint` and cleans any remaining Genie entries from the selected agents. Under partial `detach --all` errors, Genie cleans agent configs only for models that actually detached.
- Post-attach and post-detach `status()` queries use a bounded `DEFAULT_CONTROL_TIMEOUT` (never inheriting `timeout = None`).
- Shell completions in [completion.rs](../crates/genie/src/completion.rs) (`zsh` and `bash`) and CLI `--help` text in [main.rs](../crates/genie/src/main.rs) include `--agent` and its allowed values for `attach` and `detach` only (strictly excluded from `serve` and `start`).

#### 2. Dynamic Endpoint, Display Name, Capabilities, and Sampling Derivation

- **Base URL**: Query the running Genie server's `ControlStatusResponse.endpoint` over the local UDS control socket. Parse scheme + `rsplit_once(':')` (supporting unbracketed IPv6 endpoints such as `http://:::8000` and `http://::1:9000`). Normalize wildcard bind hosts (`0.0.0.0`, `::`, `[::]`) to `127.0.0.1`, bracket any remaining bare IPv6 host containing `:` (e.g., `::1` -> `[::1]`), and omit `:80` on `http` (or `:443` on `https`) while preserving all other ports.
  - OpenAI-compatible and SystemOne agents (`pi`, `codex`, `kimi-code`, `qwen`) use `<base>/v1` (e.g., `http://127.0.0.1:8000/v1`).
  - Anthropic-compatible agent (`claude-code`) uses `<base>` without `/v1` (e.g., `http://127.0.0.1:8000`).
- **Identifiers**:
  - Model ID is `--served-model-name`.
  - Display Name is `[Genie] <served-model-name>`.
- **Context & output limits**:
  - Context window uses the resolved `AttachResponse.model.context` (falling back to `262144` for generation models or `65536` for decision models when unavailable).
  - Max output size (`max_output_size` / `maxTokens`) for generation models is `min(context, 128_000)`.
- **Capabilities & metadata propagation**:
  - Add explicit `supports_vision: bool` and `supports_video: bool` on `ModelProfile` in [planner.rs](../crates/genie/src/planner.rs), covering SafeTensors/MLX (`vision_config` and `!disable_vision`), GGUF (`mmproj` present or discovered and `!disable_vision`), text-only architectures (`false`), Decision VLMs (`Clef-2`, `Clef-Flash`), and `MuseGlimmer` (`supports_video = supports_vision`).
  - Surface `ModelAgentMetadata` (`supports_vision`, `supports_video`, `kind_verified`, `default_temperature: Option<serde_json::Number>`, `default_top_p: Option<serde_json::Number>`) additively on `ManagedModelInfo` with `#[serde(default, skip_serializing_if = "ModelAgentMetadata::is_default")]`, keeping `Eq` and legacy JSON deserialization compatibility intact.
  - Propagate `ModelAgentMetadata` through both `ValidatedModelSpec` and `PreparedModel` / `LoadedModelHandle` so `--preload` always returns exact post-download capabilities and sampling defaults.
  - All `Generation` models enable tool use and reasoning/thinking.
- **Sampling parameters (`qwen`)**:
  - Resolve `temperature` and `top_p` as exact `serde_json::Number` values (avoiding `f32 -> f64` precision drift such as `0.8999999761581421`) with precedence: explicit `attach` CLI / `GENIE_*` override (`--temperature`, `--top-p`) > model `generation_config.json` (skipped when `--no-generation-config` is passed) > fallback `temperature: 1`, `top_p: 0.9`.
- **Model-kind routing guard (`Generation` vs `Decision` vs `Transcription`)**:
  - When local or cached inspection already knows `kind` before sending `AttachRequest`, reject incompatible explicit `--agent` targets (or any `--agent` on `Transcription`) before mutating the daemon or starting a `--preload` download.
  - `ModelKind::Generation`: Supported by all five agents (`pi`, `codex`, `claude-code`, `kimi-code`, `qwen`). When `kind_verified == false` (uncached sleeping `--model-hf` without `--preload`), print a warning noting capabilities are unverified fallbacks until `--preload` or `attach --replace` after caching.
  - `ModelKind::Decision` (`/v1/systemone`): Supported natively by `pi` only.
    - When `--agent pi` is passed on `attach`, Genie writes a `type: "classifier"` entry (`api: "typesafe-system-one"`) under `providers.genie.models`; `detach --agent pi` removes it by `id`.
    - When `--agent all` is passed on `attach`, Genie syncs `pi` (if `pi`'s config directory/file exists) and skips unsupported agents (`codex`, `claude-code`, `kimi-code`, `qwen`) with an informational notice.
    - When an unsupported agent is named explicitly (e.g., `--agent codex` or `--agent qwen`), Genie leaves that agent's config file untouched and returns an error stating that only `pi` supports decision models.
  - `ModelKind::Transcription` (`/v1/audio/*`): Supported by none of the five coding agents. Passing `--agent` leaves all agent config files untouched and returns a clear error stating that none of the supported coding agents accept transcription models.

#### 3. Per-Agent Configuration Contracts

Every JSON agent loads the full document as `serde_json::Value` and mutates only Genie-owned paths. Every TOML agent parses the file with `toml_edit::DocumentMut` and mutates only Genie-owned keys and tables, preserving comments, key order, and unrelated tables.

- **`pi` (user `models.json`, JSON, validated against `https://pi.dev/schemas/models.schema.json`)**:
  - `attach`: Ensure top-level `providers.genie` has `api: "openai-completions"`, `baseUrl: "<base>/v1"`, `apiKey: "local"`, and `models: [...]`. Upsert by `id == "<served-model-name>"`, replacing the full model object so `--replace` kind flips (`Generation <-> Decision`) never leave stale fields:
    - For `ModelKind::Generation`: `id`, `name: "[Genie] <served-model-name>"`, `reasoning: true`, `input` (`["text", "image"]` if vision-enabled, else `["text"]`), `contextWindow`, and `maxTokens`.
    - For `ModelKind::Decision`: `type: "classifier"`, `id`, `name: "[Genie] <served-model-name>"`, `api: "typesafe-system-one"`, `input` (`["text", "image"]` if vision-enabled, else `["text"]`), `contextWindow`, and when vision-enabled `compat: { "imageInput": "images", "sendImageOptInHeader": false }`.
  - `detach`: Remove matching `id` from `providers.genie.models` (or all entries on `--all`). If `providers.genie.models` becomes empty, remove `providers.genie`. Preserve all other providers and top-level keys (such as `$schema`).
- **`codex` (user `config.toml`, TOML)**:
  - `attach` (`Generation` only): Upsert `[model_providers.genie]` (`name = "Genie"`, `base_url = "<base>/v1"`, `wire_api = "responses"`, `requires_openai_auth = true`). Set root keys `model = "<served-model-name>"` and `model_provider = "genie"`. Handle existing inline tables cleanly or fail closed without panicking.
  - `detach`: Remove root `model` and `model_provider` only when root `model_provider == "genie"` and (`--all` or root `model == "<served-model-name>"`). Remove `[model_providers.genie]` when `--all`, or when no generation models remain attached in Genie AND root `model_provider` does not remain `"genie"` pointing to another model name (preventing a dangling provider reference). Never alter root `model` or `model_provider` when `model_provider != "genie"`.
- **`claude-code` (Claude Code user `settings.json`, JSON)**:
  - `attach` (`Generation` only): Ensure top-level `env` is an object and set `ANTHROPIC_BASE_URL: "<base>"`, `ANTHROPIC_AUTH_TOKEN: "local"`, and `ANTHROPIC_MODEL: "<served-model-name>"`. Preserve all other `env` keys and top-level keys.
  - `detach`: Remove `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, and `ANTHROPIC_MODEL` from `env` only when `env.ANTHROPIC_BASE_URL` matches the Genie base URL (normalizing scheme/host case, trailing `/`, default `:80`, and `localhost` vs `127.0.0.1`) and (`--all` or `env.ANTHROPIC_MODEL == "<served-model-name>"`). If `env` becomes empty after removal, remove the empty `env` key. Never remove these keys if they point to another endpoint.
- **`kimi-code` (Kimi Code `config.toml`, honoring non-empty `$KIMI_CODE_HOME`, TOML)**:
  - Treat empty or whitespace-only `$KIMI_CODE_HOME` as unset.
  - `attach` (`Generation` only): Upsert `[providers.genie]` (`api_key = "local"`, `base_url = "<base>/v1"`, `type = "openai"`). Insert `"genie/<served-model-name>"` as a single literal key inside `[models]` (never dotted path traversal) with:
    - `default_effort = "max"`
    - `capabilities = [...]` (`"thinking"`, `"always_thinking"`, optional `"image_in"`, optional `"video_in"`, `"tool_use"`, `"dynamically_loaded_tools"`)
    - `max_context_size = <context>`
    - `max_output_size = <max_output>`
    - `display_name = "[Genie] <served-model-name>"`
    - `model = "<served-model-name>"`
    - `provider = "genie"`
    - `support_efforts = []`
  - `detach`: Remove `[models."genie/<served-model-name>"]` (or all `[models.*]` entries with `provider == "genie"` on `--all`). If root `default_model` matches a removed model key, remove `default_model`. If no `[models.*]` with `provider == "genie"` remain, remove `[providers.genie]`.
- **`qwen` (Qwen user `settings.json`, JSON)**:
  - `attach` (`Generation` only): Load existing JSON object preserving all unrelated top-level keys and secrets. Access only `.modelProviders.openai` (array; fail closed if `.modelProviders` is non-object or `.modelProviders.openai` is non-array; skip non-object elements safely) and `.env` (object). Set `.env.GENIE_API_KEY = "local"`. Upsert into `.modelProviders.openai` matching an existing Genie-owned entry (`id == "<served-model-name>"` and `envKey == "GENIE_API_KEY"`), without touching non-Genie entries:
    - `id: "<served-model-name>"`
    - `name: "[Genie] <served-model-name>"`
    - `baseUrl: "<base>/v1"`
    - `envKey: "GENIE_API_KEY"`
    - `generationConfig`: `modalities` (including `"image": true` when vision-enabled; omitted when text-only), `extra_body: { "enable_thinking": true, "reasoning_effort": "max" }`, `samplingParams: { "temperature": <num>, "top_p": <num> }`, and `contextWindowSize: <context>`.
  - `detach`: Remove only Genie-owned entries (`envKey == "GENIE_API_KEY"` and (`--all` or `id == "<served-model-name>"`)) from `.modelProviders.openai`. If no Genie-owned entries remain in `.modelProviders.openai`, remove `.env.GENIE_API_KEY`. Preserve all other `.env` keys, providers, and top-level keys.

#### 4. Safe File Handling, Secret Redaction, and Partial Failure Reporting

- **Fail closed on malformed configs**: If an existing JSON (including 0-byte / whitespace-only JSON) or TOML file fails to parse or has a conflicting type at a required path (e.g., `.env` is not an object), refuse to overwrite the file and return an error naming the file path and parse failure.
- **Secret-safe error formatting**: Format `toml_edit` parse errors using only `err.message()` and line/column location — never raw file context lines that could expose adjacent API keys.
- **Symlink-preserving atomic writes**: When the target path is a symlink, resolve it with `fs::canonicalize` (failing closed on dangling symlinks or non-regular targets such as directories) and write the temporary file in the resolved target's parent directory so symlinked dotfiles stay symlinks. Create temporary files with `OpenOptions::new().write(true).create_new(true).mode(target_mode)` (`0600` for newly created files, or the existing POSIX mode on update) and a unique suffix (`pid + atomic counter + nanos`), then atomically rename over the resolved target.
- **Multi-agent error isolation**: When syncing multiple agents, process each agent independently, print a concise status line per updated or skipped agent, and return a non-zero exit error summarizing any failed agent after attempting the rest.

#### 5. `README.md` Supported Models Ordering & `Qwen3.8-27B` Link

- Sort the `### Language & Multimodal (LLM / VLM)` table in [README.md](../README.md) by `Min UMA` descending, then `Rec UMA` descending:
  1. `DeepSeek-V4.1-Flash-1214` (`64 / 192 GiB+`)
  2. `Hy4.1-Flash` / `Hy4-Flash` (`64 (GGUF) / 128–192 GiB`)
  3. `Qwen3.8-Flash-Next` (`48 (Coder IQ1_M / IQ2_XS) / 96–192 GiB+`)
  4. `NemoChonk-Nano-95B-A7B` (`48 / 64–128 GiB`)
  5. `Qwen3.8-27B` (`32 / 48–64 GiB+`)
  6. `Qwen3.8-27B-Coder390` (`32 / 48–64 GiB+`)
  7. `DaisyRose-27B` (`32 / 48–64 GiB+`)
  8. `Qwen4-35B-A3B` (`24 / 48–64 GiB+`)
  9. `Swift-Qwen4-35B-A3B` (`24 / 48–64 GiB+`)
  10. `Cyber-Frost-35B` (`24 / 48–64 GiB+`)
  11. `Muse-Glimmer-1.5-30B` (`24 (GGUF) / 32–64 GiB+`)
  12. `Clover-35B-A3B-Preview` (`24 / 32–48 GiB+`)
  13. `Inkling-2-Mini` (`16 / 24–32 GiB+`)
  14. `MiniCPM5-15B-A2.5B` (`16 / 24–32 GiB+`)
- Update the `Qwen3.8-27B` `Checkpoints` column from plain text `MLX` to `[4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit)`.
- Document `--agent` usage and `kimi-code` / `qwen` / `pi` classifier examples in [README.md](../README.md) and [docs/serve.md](../docs/serve.md), preserving all existing heading anchors validated by `docs_validation`.

### Notes / Constraints / Caveats

- **New dependency**: Add `toml_edit` (with minimal `parse` and `display` features, `#![deny(unsafe_code)]` compliant) to [crates/genie/Cargo.toml](../crates/genie/Cargo.toml) for lossless, comment-preserving TOML editing.
- **Wire compatibility**: New `agent_metadata: ModelAgentMetadata` on `ManagedModelInfo` in [control.rs](../crates/server/src/control.rs) uses `#[serde(default, skip_serializing_if = "ModelAgentMetadata::is_default")]` and `Option<serde_json::Number>` so `Eq` and legacy UDS payloads remain intact.
- **Uncached sleeping `--model-hf` attaches**: When a remote model is attached without `--preload` and is not cached locally, `kind_verified == false` and conservative fallbacks (`context = 262144`, `vision = false`, `video = false`, `temperature = 1`, `top_p = 0.9`) apply with a CLI warning; running `genie attach --preload --agent ...` or `genie attach --replace --agent ...` after caching writes exact capabilities.
- **Single-active-model agents (`codex`, `claude-code`)**: Attaching a new generation model overwrites the active Genie model reference in Codex or Claude Code user settings; detaching removes those keys only when they still match Genie and the detached model.

### Boundaries

- **Always:** Load existing JSON/TOML files cleanly before mutating; preserve unrelated keys, comments, symlinks, file permissions, and secrets; write files atomically with `0600` (or preserved mode) at creation time; redact TOML source snippets from parse errors; isolate all unit and integration tests inside temporary home directories.
- **Ask first:** Adding dependencies beyond `toml_edit`, changing workspace lint rules, persisting agent sync state in `attached-models.json`, or adding agent targets outside the five prioritized agents.
- **Never:** Overwrite user dotfiles from static templates; log or print user API keys or unrelated secrets read from agent configs; read or modify the developer's real coding agent config files during tests; commit local paths or credentials.

### Risks and Mitigations

- **Corrupting or stripping secrets from user JSON configs (`qwen`, `claude-code`, `pi`)** → Parse the full JSON tree with `serde_json::Value`, mutate only scoped Genie keys/elements, fail closed on malformed or 0-byte JSON, and write via symlink-preserving atomic rename with `OpenOptionsExt::mode` at creation time.
- **Destroying user comments, formatting, or leaking secrets in TOML error output (`codex`, `kimi-code`)** → Edit TOML exclusively through `toml_edit::DocumentMut`, format errors with `err.message()` and line/column only (never raw file snippets), and assert comments, key order, and sibling providers survive round-trips verbatim.
- **Breaking symlinked dotfiles or exposing secrets in `0644` temporary files** → Canonicalize symlink targets before creating a `create_new(true)` temporary file with `target_mode` (`0600` for new files, preserved mode for existing files) in the resolved parent directory, then atomically rename.
- **Accidentally deleting a user's non-Genie cloud configuration or leaving a dangling Codex provider during `genie detach`** → Gate removals on strict ownership checks (`model_provider == "genie"` in Codex, preserving `[model_providers.genie]` if root `model_provider == "genie"` still names another model; normalized Genie `ANTHROPIC_BASE_URL` in Claude Code; `provider == "genie"` in Kimi Code; `envKey == "GENIE_API_KEY"` in Qwen; `providers.genie` in Pi).
- **Writing an incompatible model kind (`Decision` into non-Pi agents or `Transcription` into any agent) or wasting a `--preload` download** → Enforce the model-kind compatibility matrix before mutating dotfiles and fail fast before the UDS RPC whenever local/cached `kind` is already known; propagate `ModelAgentMetadata` through `PreparedModel` / `LoadedModelHandle` so `--preload` returns exact capabilities.
- **Malformed URLs from unbracketed IPv6 endpoints (`http://:::8000`, `http://::1:8000`) or `f32 -> f64` JSON drift (`0.8999999761581421`)** → Parse endpoints with scheme strip + `rsplit_once(':')`, rewrite wildcard hosts to `127.0.0.1`, bracket bare IPv6 hosts, and store sampling params as exact `serde_json::Number`.

## Design Details

### Commands

Build, lint, and test environment: **Local macOS Apple Silicon** (`cargo` / `rustc`, zero external Python runtime required for Genie).

```sh
# Fast targeted checks during development
cargo test -p server -- control
cargo test -p genie --no-default-features --bin genie -- agent_config::tests
cargo test -p genie --no-default-features --bin genie -- completion::tests
cargo test -p genie --no-default-features --test docs_validation
cargo test -p genie --no-default-features --test agent_attach_sync

# Full repository lint and test gates
make lint
make lint specs
make test cpu
make test
```

### Project Structure

- [crates/genie/Cargo.toml](../crates/genie/Cargo.toml) — add `toml_edit` dependency (`default-features = false, features = ["parse", "display"]`) for lossless TOML editing.
- `crates/genie/src/agent_config.rs` *(proposed)* — client-side agent target parsing, dotfile path resolution, wildcard/IPv6 endpoint normalization, symlink-preserving atomic file writer, secret-safe error formatting, surgical JSON/TOML upsert/remove implementations for all five agents, and unit tests.
- [crates/genie/src/main.rs](../crates/genie/src/main.rs) — wire `--agent` into `parse_attach_cli`, `attach_command`, `parse_detach_cli`, `detach_command`, `ATTACH_USAGE`, and `DETACH_USAGE`; propagate `ModelAgentMetadata` in `RealModelLoader`.
- [crates/genie/src/planner.rs](../crates/genie/src/planner.rs) — add explicit `supports_vision` and `supports_video` fields to `ModelProfile`.
- [crates/genie/src/registry.rs](../crates/genie/src/registry.rs), [crates/genie/src/status.rs](../crates/genie/src/status.rs), & [crates/server/src/control.rs](../crates/server/src/control.rs) — expose additive `ModelAgentMetadata` on `ValidatedModelSpec`, `PreparedModel`, `LoadedModelHandle`, `ManagedModelSlot`, and `ManagedModelInfo`.
- [crates/genie/src/completion.rs](../crates/genie/src/completion.rs) — add `--agent` completion for `attach` and `detach` in `zsh` and `bash`.
- `crates/genie/tests/agent_attach_sync.rs` *(proposed)* — end-to-end binary-to-UDS integration tests against isolated temporary home directories.
- [README.md](../README.md) & [docs/serve.md](../docs/serve.md) — sort Supported Models by `Min / Rec UMA` descending, add `Qwen3.8-27B` MLX 4-bit link, and document `--agent` across all five coding agents.

Target coding agent configuration paths resolved relative to `$HOME` (or `$KIMI_CODE_HOME` when non-empty):

```text
Agent        Format  Default Path                       Parent Dir for `--agent all`
-----------  ------  ---------------------------------  ----------------------------
pi           JSON    ~/.pi/agent/models.json            ~/.pi/agent
codex        TOML    ~/.codex/config.toml               ~/.codex
claude-code  JSON    ~/.claude/settings.json            ~/.claude
kimi-code    TOML    $KIMI_CODE_HOME/config.toml        $KIMI_CODE_HOME
                     (default: ~/.kimi-code/config.toml) (default: ~/.kimi-code)
qwen         JSON    ~/.qwen/settings.json              ~/.qwen
```

### Code Style

Follow Genie's workspace Rust conventions (American English, `UpperCamelCase` acronyms like `Json` / `Toml` / `Cli`, `<Subject>Error` for fallible errors, no panics on untrusted input, `#![deny(unsafe_code)]` in `crates/genie`). Existing CLI parser style from [crates/genie/src/main.rs](../crates/genie/src/main.rs):

```rust
fn parse_detach_cli(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<ParsedDetachCli, String> {
    let mut name: Option<String> = None;
    let mut all = false;
    let mut control_socket: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--all" => {
                all = true;
                i += 1;
            }
            "--served-model-name" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--served-model-name needs a value".to_string())?;
                name = Some(raw.clone());
                i += 2;
            }
            "--control-socket" => {
                control_socket = Some(parse_control_socket_arg(arguments, i)?);
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            positional => {
                if name.is_some() {
                    return Err(format!("unexpected extra argument '{positional}'"));
                }
                name = Some(positional.to_string());
                i += 1;
            }
        }
    }
    let served_model_name = name.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    if all && served_model_name.is_some() {
        return Err("--all cannot be combined with a specific model name".to_string());
    }
    if !all && served_model_name.is_none() {
        return Err("either --served-model-name <name> or --all is required".to_string());
    }
    let socket = resolve_control_socket_with(control_socket, &env);
    Ok(ParsedDetachCli {
        served_model_name,
        all,
        control_socket: socket,
    })
}
```

### Implementation Plan

- [x] **T1 · Additive model capability & sampling metadata across `server::control`, `planner`, `registry`, and `status`**
      Blocked by: None
      Owns: `crates/server/src/control.rs`, `crates/genie/src/planner.rs`, `crates/genie/src/registry.rs`, `crates/genie/src/status.rs`, `crates/genie/src/main.rs` *(loader struct-literal plumbing only)*
      Gate: review
      Acceptance: Add `supports_vision: bool` and `supports_video: bool` to `ModelProfile` in `crates/genie/src/planner.rs` across SafeTensors/MLX (`vision_config` + `!disable_vision`), GGUF (`mmproj` present/discovered + `!disable_vision`), text-only architectures (`false`), Decision VLMs (`Clef-2`, `Clef-Flash`), and `MuseGlimmer` (`supports_video = supports_vision`). Add `ModelAgentMetadata` (`supports_vision`, `supports_video`, `kind_verified`, `default_temperature: Option<serde_json::Number>`, `default_top_p: Option<serde_json::Number>`) with `#[serde(default, skip_serializing_if = "ModelAgentMetadata::is_default")]` on `ManagedModelInfo` in `crates/server/src/control.rs` while keeping `Eq` and legacy JSON deserialization intact. Propagate `ModelAgentMetadata` through `ValidatedModelSpec`, `PreparedModel`, `LoadedModelHandle`, and `ManagedModelSlot` in `crates/genie/src/registry.rs` and `RealModelLoader` in `crates/genie/src/main.rs` (honoring explicit CLI overrides, `generation_config.json`, and `--no-generation-config`), and update `ManagedModelInfo` literals in `crates/genie/src/status.rs`.
      Verify: `cargo test -p server -- control && cargo test -p genie --no-default-features --bin genie -- registry::tests planner::tests status::tests`

- [x] **T2 · `README.md` Supported Models UMA sorting, `Qwen3.8-27B` MLX link, and coding-agent docs**
      Blocked by: None
      Owns: `README.md`, `docs/serve.md`
      Acceptance: Reorder all 14 Language & Multimodal rows in `README.md` strictly by `Min UMA` descending then `Rec UMA` descending (`64 -> 48 -> 32 -> 24 -> 16`) with zero rows added or lost; link `Qwen3.8-27B` `Checkpoints` to `[4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit)`; document `genie attach/detach --agent` and `kimi-code`/`qwen`/`pi` classifier examples in `README.md` and `docs/serve.md` with all internal Markdown anchors passing `docs_validation`.
      Verify: `cargo test -p genie --no-default-features --test docs_validation`

- [x] **T3 · Bash and Zsh shell completions for `attach`/`detach --agent`**
      Blocked by: None
      Owns: `crates/genie/src/completion.rs`
      Acceptance: Add `--agent` and value completion (`pi codex claude-code kimi-code qwen all`) to `attach` and `detach` in both Bash and Zsh scripts (repeatable `*--agent[...]` in Zsh), strictly excluding `serve` and `start`, and extend completion unit tests to assert `--agent` and all six target tokens in both shells.
      Verify: `cargo test -p genie --no-default-features --bin genie -- completion::tests`

- [x] **T4 · Lossless coding-agent config sync module (`agent_config.rs`), `toml_edit`, and `attach`/`detach` CLI wiring**
      Blocked by: T1
      Owns: `crates/genie/Cargo.toml`, `Cargo.lock`, `crates/genie/src/agent_config.rs`, `crates/genie/src/main.rs`
      Gate: review
      Acceptance: Add `toml_edit` (minimal `parse` + `display` features, `#![deny(unsafe_code)]` compliant) to `crates/genie/Cargo.toml`. Implement `crates/genie/src/agent_config.rs` with `--agent <val>` / `--agent=<val>` repeatable CSV parsing and validation, wildcard/IPv6 endpoint normalization, symlink-preserving atomic `0600` (or preserved-mode) temp-file writes, secret-redacted `toml_edit` error formatting, fail-closed malformed/type-conflict guards, and surgical JSON/TOML attach/replace/detach logic for all five agents (`pi` Generation + Decision `type: "classifier"` / `api: "typesafe-system-one"`, `codex` with dangling-provider protection, `claude-code` with normalized URL ownership guard, `kimi-code` with `$KIMI_CODE_HOME` + literal key insertion, and `qwen` with exact `serde_json::Number` sampling params and `envKey == "GENIE_API_KEY"` ownership). Wire `--agent` into `parse_attach_cli`, `attach_command`, `parse_detach_cli`, `detach_command`, `ATTACH_USAGE`, and `DETACH_USAGE` in `crates/genie/src/main.rs` (stripping `--agent` from `AttachRequest.arguments`, pre-RPC fast-fail on known incompatible local/cached model kinds, unverified-kind warning for uncached sleeping HF models, empty-daemon `detach --all --agent` cleanup, bounded `DEFAULT_CONTROL_TIMEOUT` status fetch, and multi-agent error isolation). Add comprehensive unit tests covering every agent, edge case, and negative control inside isolated temp directories.
      Verify: `cargo test -p genie --no-default-features --bin genie -- agent_config::tests && cargo test -p genie --no-default-features --bin genie -- attach detach`

- [ ] **T5 · End-to-end UDS binary integration tests and full workspace lint/test gate**
      Blocked by: T1, T2, T3, T4
      Owns: `crates/genie/tests/agent_attach_sync.rs`
      Acceptance: Add `crates/genie/tests/agent_attach_sync.rs` running the compiled `genie` binary against an in-process mock `ControlHandler` UDS server and isolated temporary `$HOME` / `$KIMI_CODE_HOME` directories, verifying full attach, `--replace` (including `Generation <-> Decision` kind flip), `Decision` classifier sync on `pi` and refusal on non-`pi`, `Transcription` refusal, single `detach`, `detach --all`, empty-daemon `detach --all --agent all`, symlinked dotfile preservation, POSIX mode preservation, multi-agent partial-failure isolation, malformed-config secret-redaction negative controls, and legacy `ManagedModelInfo` deserialization. Confirm `make lint`, `make lint specs`, and `make test cpu` pass with zero warnings.
      Verify: `cargo test -p genie --no-default-features --test agent_attach_sync && make lint && make test cpu`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Update existing `ManagedModelInfo` struct literals in `crates/server/src/control.rs`, `crates/genie/src/registry.rs`, and `crates/genie/src/status.rs` unit tests to include the new default `agent_metadata` field, and add a legacy JSON deserialization test proving payloads without `agent_metadata` still parse cleanly.
- Update the six mock `ModelLoader` implementations in `crates/genie/src/registry.rs` tests for `ValidatedModelSpec` / `PreparedModel` / `LoadedModelHandle` metadata fields.
- Extend `completion_scripts_cover_core_subcommands_and_flags` in `crates/genie/src/completion.rs` to assert `--agent` and agent values in Bash and Zsh while verifying `serve` and `start` exclude `--agent`.

#### Unit tests
- `crates/server` (`control::tests`): `ManagedModelInfo` additive `ModelAgentMetadata` round-trip and legacy-payload backward compatibility (`#[serde(default)]`).
- `crates/genie` (`planner::tests`): `supports_vision` and `supports_video` detection across SafeTensors/MLX VLMs, GGUF with vs without `mmproj`, `--no-vision`, text-only architectures (`clover_moe`, `minicpm5_moe`), `Decision` VLMs (`Clef-2`, `Clef-Flash`), and `MuseGlimmer` (`video = vision`).
- `crates/genie` (`registry::tests`): metadata propagation across sleeping `attach`, `--preload` wake refresh, and `--replace`.
- `crates/genie` (`agent_config::tests`):
  - CLI `--agent` parsing: repeatable, comma-separated, `--agent=<val>`, case-insensitive, deterministic dedup, fast-fail on unknown/empty/trailing-comma values, and stripping `--agent` before `AttachRequest.arguments`.
  - Endpoint normalization & matching: `0.0.0.0:8000`, `:::8000`, `[::]:8000` -> `127.0.0.1:8000`; `127.0.0.1:80` -> `127.0.0.1`; `::1:9000` -> `[::1]:9000`; `127.0.0.1:443` keeps `:443`; Claude Code `localhost` vs `127.0.0.1` and trailing-slash equivalence.
  - Per-agent surgical JSON/TOML round-trips in temp `$HOME`:
    - `pi`: preserves `$schema` and sibling providers/keys; `Generation` text vs vision; `Decision` `type: "classifier"` + `api: "typesafe-system-one"` + vision `compat` (omitted when text-only); `--replace` kind flip removes stale fields; `detach` removes empty `providers.genie`.
    - `codex`: preserves comments, key order, and sibling `[model_providers.*]`; `attach` sets root `model`/`model_provider` + `[model_providers.genie]`; `detach` skips non-`genie` root config and preserves `[model_providers.genie]` when root `model_provider == "genie"` still points to another model; handles inline tables without panicking.
    - `claude-code`: preserves unrelated top-level keys and `.env` secrets; `detach` removes the 3 `ANTHROPIC_*` keys only when URL and model match, and removes `env` only when emptied.
    - `kimi-code`: honors `$KIMI_CODE_HOME` and falls back on empty/whitespace; preserves comments and sibling models/providers; handles special characters in `--served-model-name` as a single literal key `[models."genie/<id>"]`; sets `image_in`/`video_in` accurately; removes matching `default_model` and empty `[providers.genie]` on `detach`.
    - `qwen`: preserves unrelated top-level keys, `.env` secrets, and non-Genie `.modelProviders.openai` entries (including same `id` with different `envKey`); serializes exact decimal `samplingParams` (`0.9` not `0.8999999761581421`); honors CLI override > `generation_config.json` > fallback `1`/`0.9` and `--no-generation-config`; omits `modalities` when text-only; removes `.env.GENIE_API_KEY` only when zero Genie entries remain.
  - `--agent all` discovery (touches only existing agent dirs/files, never creates missing dirs) vs explicit agent creation on `attach` and no-op on `detach`.
  - Model-kind matrix (`Generation` all 5; `Decision` `pi` only, `--agent all` skips others with notice, explicit non-`pi` fails without file writes; `Transcription` fails on all targets without file writes).
  - Security & negative controls: malformed JSON/TOML (including secret sentinel adjacent to TOML syntax error asserting zero secret leakage in error string), conflicting JSON/TOML types, 0-byte JSON fail-closed, `0600` creation mode, existing `0640` mode preservation, symlink preservation + dangling-symlink/directory rejection, and multi-agent partial-failure isolation.
- `crates/genie` (`completion::tests`): Bash and Zsh completion coverage for `attach`/`detach --agent`.
- `crates/genie` (`docs_validation`): internal Markdown file and heading anchor validation across `README.md` and `docs/serve.md`.

#### Integration tests
- `crates/genie/tests/agent_attach_sync.rs`: spawns the compiled `genie` binary against an in-process mock `ControlHandler` UDS server with isolated temporary `$HOME` and `$KIMI_CODE_HOME`, exercising:
  - `genie attach --agent pi,codex,claude-code,kimi-code,qwen` and `--agent all` (generation VLM, text-only, and video-capable `muse_glimmer`).
  - `genie attach --replace --agent ...` updating context/capabilities and flipping `Generation <-> Decision` on `pi`.
  - `genie attach --agent pi` and `--agent all` on `Decision` (`clef-2`), plus explicit non-`pi` refusal and `Transcription` refusal.
  - `genie detach <name> --agent ...`, `genie detach --all --agent all`, empty-daemon `genie detach --all --agent all`, and partial multi-agent failure exit status.
  - Symlinked dotfile preservation, POSIX permission preservation, and malformed-config secret-redaction negative controls end to end.

#### e2e tests
- Local live-daemon smoke run is covered by the binary-to-UDS integration suite (`crates/genie/tests/agent_attach_sync.rs`) without requiring multi-gigabyte model downloads or touching real developer dotfiles; full workspace regression verification runs via `make lint`, `make lint specs`, and `make test cpu` (plus `make test` on Apple Silicon).

## Alternatives

- **Persist synced agents in `attached-models.json` for implicit `detach` cleanup**: Rejected because it couples the server UDS protocol and registry schema to client-side user dotfiles and drifts whenever users edit or remove agent configs manually.
- **Write Codex per-model profile files instead of root `model`/`model_provider`**: Rejected because Codex profile syntax varies across CLI releases, requires `-p` on every launch, and diverges from Genie's existing [README.md](../README.md) / [docs/serve.md](../docs/serve.md) setup and Claude Code behavior.
- **Static capability/context templates for every model**: Rejected because writing fixed vision/video flags and 262K context for text-only or lower-context models causes runtime HTTP 400 errors in coding agents.
- **Reject `Decision` models across all agents including `pi`**: Rejected because Pi natively supports SystemOne decision models (`type: "classifier"`, `api: "typesafe-system-one"`) on Genie's `/v1/systemone` endpoint.
- **Hand-rolled TOML string patching instead of `toml_edit`**: Rejected because regex/line patching is fragile around quoted table keys like `[models."genie/qwen-4"]` and risks corrupting user configs.

## Open Questions

None.
