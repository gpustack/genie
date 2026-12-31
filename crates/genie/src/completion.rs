//! Shell completion script generator and RC installer
//! (`genie completion <bash|zsh|install|uninstall>`).
//!
//! Emits self-contained completion scripts for Bash and Zsh covering every
//! `genie` subcommand, flag, enum value, file/directory path argument, and
//! dynamically discovered attached model names from `attached-models.json`,
//! and provides idempotent RC file installation/uninstallation.

use std::fs;
use std::path::{Path, PathBuf};

/// Environment variable that disables automatic shell completion installation
/// during `genie start` and `make package install`.
pub const NO_SHELL_COMPLETION_ENV: &str = "GENIE_NO_SHELL_COMPLETION";

const BLOCK_START_MARKER: &str = "# >>> genie completion >>>";
const BLOCK_END_MARKER: &str = "# <<< genie completion <<<";

/// Supported target shells for `genie completion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionShell {
    Bash,
    Zsh,
}

impl CompletionShell {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bash" => Ok(Self::Bash),
            "zsh" => Ok(Self::Zsh),
            other => Err(format!(
                "unsupported shell '{other}'; expected 'bash' or 'zsh'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Zsh => "zsh",
        }
    }
}

/// Parsed sub-action for `genie completion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionAction {
    Print(CompletionShell),
    Install(Option<CompletionShell>),
    Uninstall(Option<CompletionShell>),
}

/// Outcome of `genie completion install`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionInstallOutcome {
    Installed {
        shell: CompletionShell,
        rc_path: PathBuf,
    },
    AlreadyConfigured {
        shell: CompletionShell,
        rc_path: PathBuf,
    },
}

/// Outcome of `genie completion uninstall`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionUninstallOutcome {
    Removed {
        shell: CompletionShell,
        rc_path: PathBuf,
    },
    ManualConfigFound {
        shell: CompletionShell,
        rc_path: PathBuf,
    },
    NotConfigured {
        shell: CompletionShell,
        rc_path: PathBuf,
    },
}

/// Parse `genie completion (<bash|zsh> | install [bash|zsh] | uninstall [bash|zsh])`.
pub fn parse_completion_args(arguments: &[String]) -> Result<CompletionAction, String> {
    let Some(first) = arguments.first() else {
        return Err(
            "expected 'bash', 'zsh', 'install [bash|zsh]', or 'uninstall [bash|zsh]'".to_string(),
        );
    };
    match first.trim().to_ascii_lowercase().as_str() {
        "install" => {
            if arguments.len() > 2 {
                return Err(format!("unexpected extra argument '{}'", arguments[2]));
            }
            let shell = arguments
                .get(1)
                .map(|raw| CompletionShell::parse(raw))
                .transpose()?;
            Ok(CompletionAction::Install(shell))
        }
        "uninstall" => {
            if arguments.len() > 2 {
                return Err(format!("unexpected extra argument '{}'", arguments[2]));
            }
            let shell = arguments
                .get(1)
                .map(|raw| CompletionShell::parse(raw))
                .transpose()?;
            Ok(CompletionAction::Uninstall(shell))
        }
        _ => {
            if arguments.len() > 1 {
                return Err(format!("unexpected extra argument '{}'", arguments[1]));
            }
            Ok(CompletionAction::Print(CompletionShell::parse(first)?))
        }
    }
}

/// Render the shell completion script for `shell`.
pub fn generate_completion_script(shell: CompletionShell) -> &'static str {
    match shell {
        CompletionShell::Bash => BASH_COMPLETION_SCRIPT,
        CompletionShell::Zsh => ZSH_COMPLETION_SCRIPT,
    }
}

/// Detect the user's shell from a `$SHELL` value (e.g. `/bin/zsh`, `/opt/homebrew/bin/bash`).
pub fn detect_shell_from_env(shell_env: Option<&str>) -> Result<CompletionShell, String> {
    let raw = shell_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            "unable to detect shell from $SHELL; pass 'bash' or 'zsh' explicitly".to_string()
        })?;
    let name = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(raw);
    CompletionShell::parse(name).map_err(|_| {
        format!("unsupported shell '{raw}' from $SHELL; pass 'bash' or 'zsh' explicitly")
    })
}

fn bash_profile_sources_bashrc(contents: &str) -> bool {
    for line in contents.lines() {
        let code = line.split('#').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = code.split_whitespace().collect();
        for pair in tokens.windows(2) {
            if !matches!(pair[0], "source" | ".") {
                continue;
            }
            let target = pair[1]
                .trim_matches(|c| matches!(c, '"' | '\'' | ';' | ')'))
                .trim_end_matches(';');
            if target == ".bashrc" || target.ends_with("/.bashrc") {
                return true;
            }
        }
    }
    false
}

/// Resolve the shell RC file path for `shell`.
///
/// - For Zsh: `${ZDOTDIR:-$HOME}/.zshrc`.
/// - For Bash on macOS: prefers `~/.bashrc` if `~/.bash_profile` already sources
///   `.bashrc` (or if only `~/.bashrc` exists), otherwise `~/.bash_profile` so
///   macOS login terminals load completions automatically.
pub fn resolve_rc_path(shell: CompletionShell, home: &Path, zdotdir: Option<&Path>) -> PathBuf {
    match shell {
        CompletionShell::Zsh => zdotdir.unwrap_or(home).join(".zshrc"),
        CompletionShell::Bash => {
            let bash_profile = home.join(".bash_profile");
            let bashrc = home.join(".bashrc");
            if let Ok(profile_contents) = fs::read_to_string(&bash_profile) {
                if bash_profile_sources_bashrc(&profile_contents) {
                    return bashrc;
                }
                return bash_profile;
            }
            if bashrc.is_file() {
                bashrc
            } else {
                bash_profile
            }
        }
    }
}

fn completion_rc_block(shell: CompletionShell) -> String {
    let name = shell.as_str();
    format!(
        "{BLOCK_START_MARKER}\nif command -v genie >/dev/null 2>&1; then eval \"$(genie completion {name})\"; fi\n{BLOCK_END_MARKER}\n"
    )
}

fn has_existing_completion_config(contents: &str, shell: CompletionShell) -> bool {
    if contents.contains(BLOCK_START_MARKER) {
        return true;
    }
    let needle = format!("genie completion {}", shell.as_str());
    contents.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.starts_with('#') && trimmed.contains(&needle)
    })
}

/// Idempotently install Genie's shell completion snippet into `rc_path`.
///
/// Writes in place so symlinked dotfiles keep their symlink target and mode.
pub fn install_completion_in_file(
    shell: CompletionShell,
    rc_path: &Path,
) -> Result<CompletionInstallOutcome, String> {
    let existing = if rc_path.exists() {
        fs::read_to_string(rc_path)
            .map_err(|err| format!("failed to read '{}': {err}", rc_path.display()))?
    } else {
        String::new()
    };

    if has_existing_completion_config(&existing, shell) {
        return Ok(CompletionInstallOutcome::AlreadyConfigured {
            shell,
            rc_path: rc_path.to_path_buf(),
        });
    }

    if let Some(parent) = rc_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                format!(
                    "failed to create parent directory '{}': {err}",
                    parent.display()
                )
            })?;
        }
    }

    let mut updated = existing;
    if !updated.is_empty() {
        if !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push('\n');
    }
    updated.push_str(&completion_rc_block(shell));

    fs::write(rc_path, updated)
        .map_err(|err| format!("failed to write '{}': {err}", rc_path.display()))?;

    Ok(CompletionInstallOutcome::Installed {
        shell,
        rc_path: rc_path.to_path_buf(),
    })
}

/// Remove Genie's marked completion block from `rc_path`.
pub fn uninstall_completion_in_file(
    shell: CompletionShell,
    rc_path: &Path,
) -> Result<CompletionUninstallOutcome, String> {
    if !rc_path.exists() {
        return Ok(CompletionUninstallOutcome::NotConfigured {
            shell,
            rc_path: rc_path.to_path_buf(),
        });
    }
    let existing = fs::read_to_string(rc_path)
        .map_err(|err| format!("failed to read '{}': {err}", rc_path.display()))?;
    let Some(updated) = strip_completion_block(&existing, rc_path)? else {
        if has_existing_completion_config(&existing, shell) {
            return Ok(CompletionUninstallOutcome::ManualConfigFound {
                shell,
                rc_path: rc_path.to_path_buf(),
            });
        }
        return Ok(CompletionUninstallOutcome::NotConfigured {
            shell,
            rc_path: rc_path.to_path_buf(),
        });
    };
    fs::write(rc_path, updated)
        .map_err(|err| format!("failed to write '{}': {err}", rc_path.display()))?;
    Ok(CompletionUninstallOutcome::Removed {
        shell,
        rc_path: rc_path.to_path_buf(),
    })
}

fn strip_completion_block(contents: &str, rc_path: &Path) -> Result<Option<String>, String> {
    let mut out_lines: Vec<&str> = Vec::new();
    let mut in_block = false;
    let mut removed = false;

    for line in contents.lines() {
        if !in_block && line.trim() == BLOCK_START_MARKER {
            in_block = true;
            removed = true;
            // Drop one preceding blank separator line that we inserted on install.
            if out_lines.last().is_some_and(|prev| prev.is_empty()) {
                out_lines.pop();
            }
            continue;
        }
        if in_block {
            if line.trim() == BLOCK_END_MARKER {
                in_block = false;
            }
            continue;
        }
        out_lines.push(line);
    }

    if in_block {
        return Err(format!(
            "found '{BLOCK_START_MARKER}' without matching '{BLOCK_END_MARKER}' in '{}'; refusing to modify file",
            rc_path.display()
        ));
    }

    if !removed {
        return Ok(None);
    }

    let mut rendered = out_lines.join("\n");
    if !rendered.is_empty() && contents.ends_with('\n') {
        rendered.push('\n');
    }
    Ok(Some(rendered))
}

fn current_user_home() -> Result<PathBuf, String> {
    std::env::var("HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| "HOME environment variable is not set".to_string())
}

fn current_zdotdir() -> Option<PathBuf> {
    std::env::var("ZDOTDIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Install shell completion for `explicit_shell` or auto-detected `$SHELL`.
pub fn install_completion(
    explicit_shell: Option<CompletionShell>,
) -> Result<CompletionInstallOutcome, String> {
    let shell = match explicit_shell {
        Some(shell) => shell,
        None => detect_shell_from_env(std::env::var("SHELL").ok().as_deref())?,
    };
    let home = current_user_home()?;
    let zdotdir = current_zdotdir();
    let rc_path = resolve_rc_path(shell, &home, zdotdir.as_deref());
    install_completion_in_file(shell, &rc_path)
}

/// Uninstall shell completion for `explicit_shell` or auto-detected `$SHELL`.
pub fn uninstall_completion(
    explicit_shell: Option<CompletionShell>,
) -> Result<CompletionUninstallOutcome, String> {
    let shell = match explicit_shell {
        Some(shell) => shell,
        None => detect_shell_from_env(std::env::var("SHELL").ok().as_deref())?,
    };
    let home = current_user_home()?;
    let zdotdir = current_zdotdir();
    let rc_path = resolve_rc_path(shell, &home, zdotdir.as_deref());
    uninstall_completion_in_file(shell, &rc_path)
}

fn is_env_truthy(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Best-effort automatic shell completion setup invoked by `genie start`.
///
/// Skips silently under `CI` or `GENIE_NO_SHELL_COMPLETION=1`, when `$SHELL` is
/// unsupported, when already configured, or when the RC file cannot be written.
/// Returns `Some(outcome)` only when a new completion snippet was installed.
pub fn maybe_auto_install_completion() -> Option<CompletionInstallOutcome> {
    if is_env_truthy("CI") || is_env_truthy(NO_SHELL_COMPLETION_ENV) {
        return None;
    }
    match install_completion(None) {
        Ok(outcome @ CompletionInstallOutcome::Installed { .. }) => Some(outcome),
        Ok(CompletionInstallOutcome::AlreadyConfigured { .. }) | Err(_) => None,
    }
}

const BASH_COMPLETION_SCRIPT: &str = r#"# bash completion for genie
# Install with:
#   genie completion install bash
# or manually:
#   eval "$(genie completion bash)"

_genie_attached_models() {
    local reg="${GENIE_REGISTRY:-${GENIE_CACHE_DIR:-$HOME/.cache/genie}/attached-models.json}"
    if [[ -r "$reg" ]]; then
        sed -n 's/.*"served_model_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$reg" 2>/dev/null
    fi
}

_genie_completions() {
    local cur prev cword
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    cword=$COMP_CWORD

    local top_commands="plan generate eval-ppl transcribe serve start attach detach stop ps logs model cache completion help"

    local serve_flags="
        --model --model-hf --gguf-shard --ple --mmproj --no-vision --served-model-name --host --port
        --control-socket --registry --idle-timeout --max-loaded-models
        --context --kv-format --activation-format --cached-state-format
        --kv-pool-bytes --concurrency --max-images --max-audio-bytes
        --log-level --no-ane-accelerate --no-expert-streaming
        --no-gpu-keepalive --no-private-image-urls --no-async-schedule
        --mask-eos-on-ignore-eos --no-generation-config
        --speculative --draft-model --speculative-hf --no-speculative
        --speculative-auto --speculative-min-proposals --speculative-max-proposals
        --speculative-lookup-window --no-speculative-lookup --speculative-confidence
        --temperature --top-k --top-p --min-p
        --repetition-penalty --presence-penalty --frequency-penalty
        --suffix-repetition-length --banned-tokens
        --no-prefix-cache --no-prefix-cache-cold --prefix-cache-page-size
        --prefix-cache-hot-bytes --prefix-cache-ttl --prefix-cache-peak-headroom
        --prefix-cache-session-cap --prefix-cache-salt
        --prefix-cache-cold-dir --prefix-cache-disk-quota
        -h --help
    "

    local attach_flags="
        --served-model-name --model --model-hf --gguf-shard --ple --mmproj --no-vision --preload --replace
        --agent --idle-timeout --control-socket
        --context --kv-format --activation-format --cached-state-format
        --kv-pool-bytes --concurrency --max-images
        --no-ane-accelerate --no-expert-streaming --no-gpu-keepalive
        --no-private-image-urls --no-async-schedule --mask-eos-on-ignore-eos
        --no-generation-config
        --speculative --draft-model --speculative-hf --no-speculative
        --speculative-auto --speculative-min-proposals --speculative-max-proposals
        --speculative-lookup-window --no-speculative-lookup --speculative-confidence
        --temperature --top-k --top-p --min-p
        --repetition-penalty --presence-penalty --frequency-penalty
        --suffix-repetition-length --banned-tokens
        --no-prefix-cache --no-prefix-cache-cold --prefix-cache-page-size
        --prefix-cache-hot-bytes --prefix-cache-ttl --prefix-cache-peak-headroom
        --prefix-cache-session-cap --prefix-cache-salt
        --prefix-cache-cold-dir --prefix-cache-disk-quota
        -h --help
    "

    if [[ $cword -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "$top_commands -V --version -h --help" -- "$cur") )
        return 0
    fi

    local cmd="${COMP_WORDS[1]}"

    # Shared flag value completions across subcommands
    case "$prev" in
        --kv-format)
            COMPREPLY=( $(compgen -W "bf16 int8 fp32" -- "$cur") )
            return 0
            ;;
        --activation-format)
            COMPREPLY=( $(compgen -W "bf16 int8 auto fp32" -- "$cur") )
            return 0
            ;;
        --cached-state-format)
            COMPREPLY=( $(compgen -W "exact int8" -- "$cur") )
            return 0
            ;;
        --log-level|--level)
            COMPREPLY=( $(compgen -W "error warn info debug" -- "$cur") )
            return 0
            ;;
        --domain|-d)
            COMPREPLY=( $(compgen -W "server scheduler hub engine cache speculative metal" -- "$cur") )
            return 0
            ;;
        --transcript-mode)
            COMPREPLY=( $(compgen -W "verbatim clean" -- "$cur") )
            return 0
            ;;
        --response-format)
            COMPREPLY=( $(compgen -W "json text verbose_json srt vtt" -- "$cur") )
            return 0
            ;;
        --timestamps)
            COMPREPLY=( $(compgen -W "none word segment" -- "$cur") )
            return 0
            ;;
        --timestamp-resolution)
            COMPREPLY=( $(compgen -W "10ms 80ms" -- "$cur") )
            return 0
            ;;
        --max-loaded-models)
            COMPREPLY=( $(compgen -W "1 2 auto" -- "$cur") )
            return 0
            ;;
        --idle-timeout)
            COMPREPLY=( $(compgen -W "5m 10m 30m 1h off" -- "$cur") )
            return 0
            ;;
        --context)
            COMPREPLY=( $(compgen -W "auto 16k 32k 64k 128k 256k" -- "$cur") )
            return 0
            ;;
        --model)
            if [[ "$cmd" == "logs" ]]; then
                COMPREPLY=( $(compgen -W "$(_genie_attached_models)" -- "$cur") )
            else
                COMPREPLY=( $(compgen -f -- "$cur") )
            fi
            return 0
            ;;
        --speculative|--draft-model|--prefix-cache-cold-dir|--frames)
            COMPREPLY=( $(compgen -d -- "$cur") )
            return 0
            ;;
        --gguf-shard|--ple|--mmproj)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        --reasoning-effort)
            COMPREPLY=( $(compgen -W "0 off none low medium high xhigh max 25 50 75 90 100" -- "$cur") )
            return 0
            ;;
        -m)
            if [[ "$cmd" == "logs" ]]; then
                COMPREPLY=( $(compgen -W "$(_genie_attached_models)" -- "$cur") )
                return 0
            fi
            ;;
        --control-socket|--registry|--corpus|--image)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        --served-model-name)
            COMPREPLY=( $(compgen -W "$(_genie_attached_models)" -- "$cur") )
            return 0
            ;;
        --agent)
            COMPREPLY=( $(compgen -W "pi codex claude-code kimi-code qwen all" -- "$cur") )
            return 0
            ;;
    esac

    case "$cmd" in
        serve)
            COMPREPLY=( $(compgen -W "$serve_flags" -- "$cur") )
            ;;
        start)
            COMPREPLY=( $(compgen -W "$serve_flags --no-completion" -- "$cur") )
            ;;
        attach)
            COMPREPLY=( $(compgen -W "$attach_flags" -- "$cur") )
            ;;
        detach)
            if [[ "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--served-model-name --agent --all --control-socket -h --help" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "$(_genie_attached_models)" -- "$cur") )
            fi
            ;;
        ps)
            if [[ "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "-w --watch -n --interval --args --control-socket -h --help" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "$(_genie_attached_models)" -- "$cur") )
            fi
            ;;
        logs)
            COMPREPLY=( $(compgen -W "-f --follow --last --level -d --domain -m --model -h --help" -- "$cur") )
            ;;
        stop)
            COMPREPLY=( $(compgen -W "-h --help" -- "$cur") )
            ;;
        plan)
            COMPREPLY=( $(compgen -W "--model --model-hf --gguf-shard --ple --mmproj --no-vision --context --kv-format --activation-format --cached-state-format --concurrency --speculative --speculative-hf --no-speculative --no-prefix-cache --no-expert-streaming --speculative-lookup-window --no-speculative-lookup --json -h --help" -- "$cur") )
            ;;
        generate)
            COMPREPLY=( $(compgen -W "--model --model-hf --gguf-shard --ple --mmproj --no-vision --prompt --max-tokens --context --reasoning-effort --kv-format --activation-format --kv-pool-bytes --speculative --draft-model --speculative-hf --no-speculative --no-ane-accelerate --no-expert-streaming --no-async-schedule --mask-eos-on-ignore-eos --image --frames -h --help" -- "$cur") )
            ;;
        eval-ppl)
            COMPREPLY=( $(compgen -W "--model --model-hf --gguf-shard --ple --corpus --max-tokens --kv-format --activation-format -h --help" -- "$cur") )
            ;;
        transcribe)
            if [[ "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--model --model-hf --language --transcript-mode --response-format --timestamps --timestamp-resolution --align -h --help" -- "$cur") )
            else
                COMPREPLY=( $(compgen -f -- "$cur") )
            fi
            ;;
        model)
            if [[ $cword -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "ls list pull rm remove -h --help" -- "$cur") )
            else
                case "${COMP_WORDS[2]}" in
                    pull)
                        COMPREPLY=( $(compgen -W "--model-hf --speculative-hf -h --help" -- "$cur") )
                        ;;
                    rm|remove)
                        COMPREPLY=( $(compgen -W "--all -y --yes --control-socket -h --help" -- "$cur") )
                        ;;
                    ls|list)
                        COMPREPLY=( $(compgen -W "-h --help" -- "$cur") )
                        ;;
                esac
            fi
            ;;
        cache)
            if [[ $cword -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "ls list rm remove -h --help" -- "$cur") )
            else
                case "${COMP_WORDS[2]}" in
                    ls|list)
                        COMPREPLY=( $(compgen -W "-w --watch -n --interval --prefix-cache-cold-dir -h --help" -- "$cur") )
                        ;;
                    rm|remove)
                        COMPREPLY=( $(compgen -W "--all -y --yes --prefix-cache-cold-dir --control-socket -h --help" -- "$cur") )
                        ;;
                esac
            fi
            ;;
        completion)
            if [[ $cword -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "bash zsh install uninstall -h --help" -- "$cur") )
            elif [[ $cword -eq 3 && ( "${COMP_WORDS[2]}" == "install" || "${COMP_WORDS[2]}" == "uninstall" ) ]]; then
                COMPREPLY=( $(compgen -W "bash zsh" -- "$cur") )
            fi
            ;;
        help)
            if [[ $cword -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "$top_commands" -- "$cur") )
            fi
            ;;
    esac
    return 0
}

complete -F _genie_completions genie
"#;

const ZSH_COMPLETION_SCRIPT: &str = r#"#compdef genie
# zsh completion for genie
# Install with:
#   genie completion install zsh
# or manually:
#   eval "$(genie completion zsh)"

_genie_attached_models() {
    local reg="${GENIE_REGISTRY:-${GENIE_CACHE_DIR:-$HOME/.cache/genie}/attached-models.json}"
    local -a models
    if [[ -r "$reg" ]]; then
        models=(${(f)"$(sed -n 's/.*"served_model_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$reg" 2>/dev/null)"})
    fi
    if (( ${#models[@]} > 0 )); then
        _describe -t models 'attached model' models
    fi
}

_genie_serve_common_args() {
    reply=(
        '--model[Local model directory or .gguf backbone shard]:path:_files'
        '--model-hf[Hugging Face Hub repository spec]:repo:'
        '*--gguf-shard[Additional GGUF shard file (repeatable)]:file:_files'
        '*--ple[Alias for --gguf-shard (PLE/Engram GGUF shard)]:file:_files'
        '--mmproj[Multimodal vision projector GGUF file]:file:_files'
        '--no-vision[Disable multimodal vision projector loading and auto-discovery]'
        '--served-model-name[Model identifier exposed on API endpoints]:name:_genie_attached_models'
        '--idle-timeout[Sleep idle loaded model after duration]:duration:(5m 10m 30m 1h off)'
        '--context[Token cache capacity or auto]:tokens:(auto 16k 32k 64k 128k 256k)'
        '--kv-format[Full-attention KV cache precision]:format:(bf16 int8 fp32)'
        '--activation-format[Prefill intermediate activation precision]:format:(bf16 int8 auto fp32)'
        '--cached-state-format[Prefix-cache GDN snapshot format]:format:(exact int8)'
        '--kv-pool-bytes[Explicit KV page pool ceiling]:bytes:'
        '--concurrency[Maximum concurrent active/prefilling requests]:count:'
        '--max-images[Maximum images admitted per request]:count:'
        '--no-ane-accelerate[Disable Neural Engine prefill lane]'
        '--no-expert-streaming[Keep all MoE routed experts resident in UMA]'
        '--no-gpu-keepalive[Disable 250ms idle GPU residency heartbeat]'
        '--no-private-image-urls[Reject private/loopback/metadata remote image URLs]'
        '--no-async-schedule[Disable asynchronous CPU/GPU/ANE pipeline scheduling]'
        '--mask-eos-on-ignore-eos[Mask EOS logits when ignore_eos=true]'
        '--no-generation-config[Ignore checkpoint generation_config.json]'
        '--speculative[Explicit local drafter directory]:directory:_files -/'
        '--draft-model[Alias for --speculative]:directory:_files -/'
        '--speculative-hf[Hugging Face Hub drafter repository spec]:repo:'
        '--no-speculative[Disable speculative decoding]'
        '--speculative-auto[Use adaptive Baseline/Probe/Decide policy]'
        '--speculative-min-proposals[Minimum draft proposals per round]:count:'
        '--speculative-max-proposals[Maximum draft proposals per round]:count:'
        '--speculative-lookup-window[Trailing suffix lookup window in tokens]:tokens:(0 32k 64k 128k)'
        '--no-speculative-lookup[Disable suffix automaton lookup]'
        '--speculative-confidence[Early-stop draft walk below confidence]:float:'
        '--temperature[Default sampling temperature]:float:'
        '--top-k[Default top-k sampling limit]:count:'
        '--top-p[Default nucleus top-p probability]:float:'
        '--min-p[Default min-p threshold]:float:'
        '--repetition-penalty[Default multiplicative repetition penalty]:float:'
        '--presence-penalty[Default additive presence penalty]:float:'
        '--frequency-penalty[Default additive frequency penalty]:float:'
        '--suffix-repetition-length[Trailing token window for repetition penalties]:tokens:(128 256 512 1024)'
        '--banned-tokens[Comma-separated banned token IDs]:ids:'
        '--no-prefix-cache[Disable hot and cold radix prefix caching]'
        '--no-prefix-cache-cold[Disable SSD cold tier prefix cache]'
        '--prefix-cache-page-size[Tokens per physical KV page]:tokens:'
        '--prefix-cache-hot-bytes[Hot prefix cache byte ceiling]:size:'
        '--prefix-cache-ttl[Hot prefix cache page TTL]:duration:(10m 30m 1h 2h)'
        '--prefix-cache-peak-headroom[Transient prefix cache admission headroom]:size:'
        '--prefix-cache-session-cap[Per-session prefix cache cap]:size:'
        '--prefix-cache-salt[Prefix cache namespace salt]:text:'
        '--prefix-cache-cold-dir[Cold-tier SSD prefix cache directory]:directory:_files -/'
        '--prefix-cache-disk-quota[Cold-tier SSD per-model quota]:size:(4g 8g 16g 32g)'
        '(-h --help)'{-h,--help}'[Show help message]'
    )
}

_genie() {
    local -a commands reply
    commands=(
        'plan:Inspect host UMA and recommend optimal model runtime config'
        'generate:Run a single text or multimodal completion'
        'eval-ppl:Evaluate teacher-forced perplexity over a text corpus'
        'transcribe:Run offline speech transcription or forced alignment'
        'serve:Serve OpenAI and Anthropic HTTP APIs (supports empty boot)'
        'start:Install and start Genie as a background macOS LaunchAgent'
        'attach:Attach a model to a running Genie service for on-demand wake'
        'detach:Detach and unload a model from a running Genie service'
        'stop:Stop and unload the background Genie LaunchAgent'
        'ps:Show live Genie services, attached models, and hardware meters'
        'logs:Show or stream service logs'
        'model:Manage locally cached models (ls, pull, rm)'
        'cache:Manage SSD prefix caches (ls, rm)'
        'completion:Generate or install shell completion scripts (bash, zsh)'
        'help:Show help for a subcommand'
    )

    local curcontext="$curcontext" state line
    typeset -A opt_args

    _arguments -C \
        '(-V --version)'{-V,--version}'[Show binary version and embedded metallib digests]' \
        '(-h --help)'{-h,--help}'[Show help message]' \
        '1:command:->command' \
        '*::arg:->args'

    case "$state" in
        command)
            _describe -t commands 'genie command' commands
            ;;
        args)
            case "$line[1]" in
                serve)
                    _genie_serve_common_args
                    _arguments -s \
                        '--host[Bind address]:addr:' \
                        '--port[Bind port]:port:' \
                        '--control-socket[Control Unix domain socket path]:file:_files' \
                        '--registry[Persistent attached-model registry JSON path]:file:_files' \
                        '--max-loaded-models[Maximum models resident in Metal memory]:count:(1 2 auto)' \
                        '--max-audio-bytes[Maximum multipart upload size for /v1/audio/*]:size:(50m 100m 256m)' \
                        '--log-level[Server log verbosity]:level:(error warn info debug)' \
                        "${reply[@]}"
                    ;;
                start)
                    _genie_serve_common_args
                    _arguments -s \
                        '--host[Bind address]:addr:' \
                        '--port[Bind port]:port:' \
                        '--control-socket[Control Unix domain socket path]:file:_files' \
                        '--registry[Persistent attached-model registry JSON path]:file:_files' \
                        '--max-loaded-models[Maximum models resident in Metal memory]:count:(1 2 auto)' \
                        '--max-audio-bytes[Maximum multipart upload size for /v1/audio/*]:size:(50m 100m 256m)' \
                        '--log-level[Server log verbosity]:level:(error warn info debug)' \
                        '--no-completion[Skip automatic shell completion RC setup]' \
                        "${reply[@]}"
                    ;;
                attach)
                    _genie_serve_common_args
                    _arguments -s \
                        '--preload[Download and load into Metal memory immediately]' \
                        '--replace[Overwrite an existing attached model with the same name]' \
                        '*--agent[Sync model configuration to coding agent(s)]:agent:(pi codex claude-code kimi-code qwen all)' \
                        '--control-socket[Control Unix domain socket path]:file:_files' \
                        "${reply[@]}"
                    ;;
                detach)
                    _arguments -s \
                        '--served-model-name[Attached model name to detach]:model:_genie_attached_models' \
                        '*--agent[Sync model configuration to coding agent(s)]:agent:(pi codex claude-code kimi-code qwen all)' \
                        '--all[Detach and unload every attached model]' \
                        '--control-socket[Control Unix domain socket path]:file:_files' \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:model:_genie_attached_models'
                    ;;
                ps)
                    _arguments -s \
                        '(-w --watch)'{-w,--watch}'[Continuously refresh status until Ctrl-C]' \
                        '(-n --interval)'{-n,--interval}'[Refresh interval for --watch]:duration:(500ms 1s 2s 5s)' \
                        '--args[Print copy-pasteable genie attach --replace commands]' \
                        '--control-socket[Control Unix domain socket path]:file:_files' \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:model:_genie_attached_models'
                    ;;
                logs)
                    _arguments -s \
                        '(-f --follow)'{-f,--follow}'[Stream live log entries continuously]' \
                        '--last[Lookback window for historical logs]:duration:(5m 15m 1h 6h 24h)' \
                        '--level[Minimum log level]:level:(error warn info debug)' \
                        '*'{-d,--domain}'[Filter by log domain]:domain:(server scheduler hub engine cache speculative metal)' \
                        '*'{-m,--model}'[Filter by model label]:model:_genie_attached_models' \
                        '(-h --help)'{-h,--help}'[Show help message]'
                    ;;
                stop)
                    _arguments -s '(-h --help)'{-h,--help}'[Show help message]'
                    ;;
                plan)
                    _arguments -s \
                        '--model[Local model directory or .gguf backbone shard]:path:_files' \
                        '--model-hf[Hugging Face Hub repository spec]:repo:' \
                        '*--gguf-shard[Additional GGUF shard file (repeatable)]:file:_files' \
                        '*--ple[Alias for --gguf-shard (PLE/Engram GGUF shard)]:file:_files' \
                        '--mmproj[Multimodal vision projector GGUF file]:file:_files' \
                        '--no-vision[Disable multimodal vision projector loading and auto-discovery]' \
                        '--context[Pin target context window]:tokens:(auto 16k 32k 64k 128k 256k)' \
                        '--kv-format[Pin KV cache precision]:format:(bf16 int8 fp32)' \
                        '--activation-format[Pin prefill activation precision]:format:(bf16 int8 auto fp32)' \
                        '--cached-state-format[Pin GDN prefix-cache snapshot format]:format:(exact int8)' \
                        '--concurrency[Pin concurrent active lanes]:count:' \
                        '--speculative[Include local drafter in UMA budget]:directory:_files -/' \
                        '--speculative-hf[Include remote HF drafter in UMA budget]:repo:' \
                        '--no-speculative[Exclude bundled speculator from budget]' \
                        '--no-prefix-cache[Plan without hot prefix-cache residency]' \
                        '--no-expert-streaming[Plan with all MoE routed experts resident]' \
                        '--speculative-lookup-window[Trailing suffix lookup window]:tokens:(0 32k 64k 128k)' \
                        '--no-speculative-lookup[Plan with suffix lookup disabled]' \
                        '--json[Emit machine-readable JSON output]' \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:model:_files'
                    ;;
                generate)
                    _arguments -s \
                        '--model[Local model directory or .gguf backbone shard]:path:_files' \
                        '--model-hf[Hugging Face Hub repository spec]:repo:' \
                        '*--gguf-shard[Additional GGUF shard file (repeatable)]:file:_files' \
                        '*--ple[Alias for --gguf-shard (PLE/Engram GGUF shard)]:file:_files' \
                        '--mmproj[Multimodal vision projector GGUF file]:file:_files' \
                        '--no-vision[Disable multimodal vision projector loading and auto-discovery]' \
                        '--prompt[Text prompt to continue]:text:' \
                        '--max-tokens[Maximum tokens to generate]:count:' \
                        '--context[Token cache capacity or auto]:tokens:(auto 16k 32k 64k 128k 256k)' \
                        '--reasoning-effort[Thinking/reasoning effort level]:effort:(0 off none low medium high xhigh max 25 50 75 90 100)' \
                        '--kv-format[Full-attention KV cache precision]:format:(bf16 int8 fp32)' \
                        '--activation-format[Prefill intermediate activation precision]:format:(bf16 int8 auto fp32)' \
                        '--kv-pool-bytes[Explicit KV page pool ceiling]:bytes:' \
                        '--speculative[Explicit local drafter directory]:directory:_files -/' \
                        '--draft-model[Alias for --speculative]:directory:_files -/' \
                        '--speculative-hf[Hugging Face Hub drafter repository spec]:repo:' \
                        '--no-speculative[Disable speculative decoding]' \
                        '--no-ane-accelerate[Disable Neural Engine prefill lane]' \
                        '--no-expert-streaming[Keep all MoE routed experts resident]' \
                        '--no-async-schedule[Disable asynchronous pipeline scheduling]' \
                        '--mask-eos-on-ignore-eos[Mask EOS logits when ignore_eos=true]' \
                        '*--image[Image file to attach]:file:_files' \
                        '*--frames[Directory of video frame images]:directory:_files -/' \
                        '(-h --help)'{-h,--help}'[Show help message]'
                    ;;
                eval-ppl)
                    _arguments -s \
                        '--model[Local model directory or .gguf backbone shard]:path:_files' \
                        '--model-hf[Hugging Face Hub repository spec]:repo:' \
                        '*--gguf-shard[Additional GGUF shard file (repeatable)]:file:_files' \
                        '*--ple[Alias for --gguf-shard (PLE/Engram GGUF shard)]:file:_files' \
                        '--corpus[UTF-8 text corpus path]:file:_files' \
                        '--max-tokens[Maximum tokenized corpus length]:count:' \
                        '--kv-format[Global KV cache precision]:format:(bf16 int8 fp32)' \
                        '--activation-format[Activation precision]:format:(auto bf16 int8 fp32)' \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:model:_files'
                    ;;
                transcribe)
                    _arguments -s \
                        '--model[Local ASR model directory]:directory:_files -/' \
                        '--model-hf[Hugging Face Hub ASR repository spec]:repo:' \
                        '--language[ISO-639-1 language code or auto]:lang:(auto ar de el en es fr it ja ko nl pl pt vi zh)' \
                        '--transcript-mode[Transcript formatting mode]:mode:(verbatim clean)' \
                        '--response-format[Output format]:format:(json text verbose_json srt vtt)' \
                        '--timestamps[Timestamp granularity]:mode:(none word segment)' \
                        '--timestamp-resolution[Alignment timestamp resolution]:res:(10ms 80ms)' \
                        '--align[Run standalone forced alignment for text]:text:' \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:audio file:_files'
                    ;;
                model)
                    local -a model_cmds
                    model_cmds=(
                        'ls:List locally downloaded models'
                        'pull:Pre-download a Hugging Face Hub model into the local cache'
                        'rm:Remove locally cached models'
                    )
                    _arguments -C \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:subcommand:->sub' \
                        '*::arg:->subargs'
                    case "$state" in
                        sub) _describe -t subcommands 'model subcommand' model_cmds ;;
                        subargs)
                            case "$line[1]" in
                                pull)
                                    _arguments -s \
                                        '--model-hf[Hugging Face Hub repository spec]:repo:' \
                                        '--speculative-hf[Hugging Face Hub drafter repository spec]:repo:' \
                                        '(-h --help)'{-h,--help}'[Show help message]'
                                    ;;
                                rm|remove)
                                    _arguments -s \
                                        '--all[Remove every locally cached model]' \
                                        '(-y --yes)'{-y,--yes}'[Skip confirmation prompt]' \
                                        '--control-socket[Control Unix domain socket path]:file:_files' \
                                        '(-h --help)'{-h,--help}'[Show help message]'
                                    ;;
                                ls|list)
                                    _arguments -s '(-h --help)'{-h,--help}'[Show help message]'
                                    ;;
                            esac
                            ;;
                    esac
                    ;;
                cache)
                    local -a cache_cmds
                    cache_cmds=(
                        'ls:List SSD cold-tier prefix caches'
                        'rm:Remove SSD prefix caches'
                    )
                    _arguments -C \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:subcommand:->sub' \
                        '*::arg:->subargs'
                    case "$state" in
                        sub) _describe -t subcommands 'cache subcommand' cache_cmds ;;
                        subargs)
                            case "$line[1]" in
                                ls|list)
                                    _arguments -s \
                                        '(-w --watch)'{-w,--watch}'[Continuously refresh until Ctrl-C]' \
                                        '(-n --interval)'{-n,--interval}'[Refresh interval for --watch]:duration:(500ms 1s 2s 5s)' \
                                        '--prefix-cache-cold-dir[Cold-tier SSD prefix cache directory]:directory:_files -/' \
                                        '(-h --help)'{-h,--help}'[Show help message]'
                                    ;;
                                rm|remove)
                                    _arguments -s \
                                        '--all[Remove every prefix cache]' \
                                        '(-y --yes)'{-y,--yes}'[Skip confirmation prompt]' \
                                        '--prefix-cache-cold-dir[Cold-tier SSD prefix cache directory]:directory:_files -/' \
                                        '--control-socket[Control Unix domain socket path]:file:_files' \
                                        '(-h --help)'{-h,--help}'[Show help message]'
                                    ;;
                            esac
                            ;;
                    esac
                    ;;
                completion)
                    _arguments -s \
                        '(-h --help)'{-h,--help}'[Show help message]' \
                        '1:action:((bash\:"Print Bash completion script" zsh\:"Print Zsh completion script" install\:"Install completion into shell RC file" uninstall\:"Remove completion from shell RC file"))' \
                        '2:shell:((bash\:"Target Bash RC file" zsh\:"Target Zsh RC file"))'
                    ;;
                help)
                    _describe -t commands 'genie command' commands
                    ;;
            esac
            ;;
    esac
}

if [[ "$funcstack[1]" == "_genie" ]]; then
    _genie "$@"
else
    compdef _genie genie
fi
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "genie-completion-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_completion_args_handles_print_install_and_uninstall() {
        assert_eq!(
            parse_completion_args(&["bash".to_string()]).unwrap(),
            CompletionAction::Print(CompletionShell::Bash)
        );
        assert_eq!(
            parse_completion_args(&["ZSH".to_string()]).unwrap(),
            CompletionAction::Print(CompletionShell::Zsh)
        );
        assert_eq!(
            parse_completion_args(&["install".to_string()]).unwrap(),
            CompletionAction::Install(None)
        );
        assert_eq!(
            parse_completion_args(&["install".to_string(), "zsh".to_string()]).unwrap(),
            CompletionAction::Install(Some(CompletionShell::Zsh))
        );
        assert_eq!(
            parse_completion_args(&["uninstall".to_string()]).unwrap(),
            CompletionAction::Uninstall(None)
        );
        assert_eq!(
            parse_completion_args(&["uninstall".to_string(), "bash".to_string()]).unwrap(),
            CompletionAction::Uninstall(Some(CompletionShell::Bash))
        );
        assert!(parse_completion_args(&[]).is_err());
        assert!(parse_completion_args(&["fish".to_string()]).is_err());
        assert!(parse_completion_args(&["install".to_string(), "fish".to_string()]).is_err());
        assert!(parse_completion_args(&["bash".to_string(), "extra".to_string()]).is_err());
        assert!(parse_completion_args(&[
            "install".to_string(),
            "zsh".to_string(),
            "extra".to_string()
        ])
        .is_err());
    }

    #[test]
    fn detect_shell_from_env_parses_full_paths_and_rejects_unknown() {
        assert_eq!(
            detect_shell_from_env(Some("/bin/zsh")).unwrap(),
            CompletionShell::Zsh
        );
        assert_eq!(
            detect_shell_from_env(Some("/opt/homebrew/bin/bash")).unwrap(),
            CompletionShell::Bash
        );
        assert!(detect_shell_from_env(None).is_err());
        assert!(detect_shell_from_env(Some("")).is_err());
        assert!(detect_shell_from_env(Some("/usr/local/bin/fish")).is_err());
    }

    #[test]
    fn resolve_rc_path_respects_zdotdir_and_macos_bash_conventions() {
        let dir = unique_temp_dir("rc-resolve");
        let zdot = dir.join("zdot");

        assert_eq!(
            resolve_rc_path(CompletionShell::Zsh, &dir, None),
            dir.join(".zshrc")
        );
        assert_eq!(
            resolve_rc_path(CompletionShell::Zsh, &dir, Some(&zdot)),
            zdot.join(".zshrc")
        );

        // Fresh home without bash files defaults to ~/.bash_profile on macOS.
        assert_eq!(
            resolve_rc_path(CompletionShell::Bash, &dir, None),
            dir.join(".bash_profile")
        );

        // If ~/.bash_profile sources ~/.bashrc, target ~/.bashrc.
        fs::write(dir.join(".bash_profile"), "source ~/.bashrc\n").unwrap();
        assert_eq!(
            resolve_rc_path(CompletionShell::Bash, &dir, None),
            dir.join(".bashrc")
        );

        // If ~/.bash_profile does not reference ~/.bashrc, target ~/.bash_profile.
        fs::write(
            dir.join(".bash_profile"),
            "export PATH=$PATH:/usr/local/bin\n",
        )
        .unwrap();
        assert_eq!(
            resolve_rc_path(CompletionShell::Bash, &dir, None),
            dir.join(".bash_profile")
        );

        // Comments or unrelated `.bashrc.d` paths must not trigger `.bashrc` selection.
        fs::write(
            dir.join(".bash_profile"),
            "# TODO: source ~/.bashrc\nexport BASHRC_D=~/.bashrc.d/foo\n",
        )
        .unwrap();
        assert_eq!(
            resolve_rc_path(CompletionShell::Bash, &dir, None),
            dir.join(".bash_profile")
        );

        // Dot-sourcing quoted ~/.bashrc selects ~/.bashrc.
        fs::write(
            dir.join(".bash_profile"),
            "[ -f \"$HOME/.bashrc\" ] && . \"$HOME/.bashrc\"\n",
        )
        .unwrap();
        assert_eq!(
            resolve_rc_path(CompletionShell::Bash, &dir, None),
            dir.join(".bashrc")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_and_uninstall_are_idempotent_and_preserve_user_content() {
        let dir = unique_temp_dir("install-roundtrip");
        let zshrc = dir.join(".zshrc");
        fs::write(&zshrc, "export EDITOR=vim\n").unwrap();

        let first = install_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap();
        assert_eq!(
            first,
            CompletionInstallOutcome::Installed {
                shell: CompletionShell::Zsh,
                rc_path: zshrc.clone(),
            }
        );
        let content = fs::read_to_string(&zshrc).unwrap();
        assert!(content.starts_with("export EDITOR=vim\n\n"));
        assert!(content.contains(BLOCK_START_MARKER));
        assert!(content.contains("eval \"$(genie completion zsh)\""));
        assert!(content.contains(BLOCK_END_MARKER));

        // Second install is a no-op.
        let second = install_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap();
        assert_eq!(
            second,
            CompletionInstallOutcome::AlreadyConfigured {
                shell: CompletionShell::Zsh,
                rc_path: zshrc.clone(),
            }
        );
        assert_eq!(fs::read_to_string(&zshrc).unwrap(), content);

        // Uninstall restores the original user content cleanly.
        let removed = uninstall_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap();
        assert_eq!(
            removed,
            CompletionUninstallOutcome::Removed {
                shell: CompletionShell::Zsh,
                rc_path: zshrc.clone(),
            }
        );
        assert_eq!(fs::read_to_string(&zshrc).unwrap(), "export EDITOR=vim\n");

        // Second uninstall reports NotConfigured.
        let again = uninstall_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap();
        assert_eq!(
            again,
            CompletionUninstallOutcome::NotConfigured {
                shell: CompletionShell::Zsh,
                rc_path: zshrc.clone(),
            }
        );

        // Manual user line without markers is detected by both install and uninstall.
        fs::write(&zshrc, "eval \"$(genie completion zsh)\"\n").unwrap();
        let manual = install_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap();
        assert_eq!(
            manual,
            CompletionInstallOutcome::AlreadyConfigured {
                shell: CompletionShell::Zsh,
                rc_path: zshrc.clone(),
            }
        );
        let manual_uninstall = uninstall_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap();
        assert_eq!(
            manual_uninstall,
            CompletionUninstallOutcome::ManualConfigFound {
                shell: CompletionShell::Zsh,
                rc_path: zshrc.clone(),
            }
        );
        assert_eq!(
            fs::read_to_string(&zshrc).unwrap(),
            "eval \"$(genie completion zsh)\"\n"
        );

        // Unterminated start marker refuses to modify the file so trailing user lines are never lost.
        let malformed = format!("export A=1\n{BLOCK_START_MARKER}\nexport KEEP_ME=1\n");
        fs::write(&zshrc, &malformed).unwrap();
        let err = uninstall_completion_in_file(CompletionShell::Zsh, &zshrc).unwrap_err();
        assert!(err.contains("without matching"));
        assert_eq!(fs::read_to_string(&zshrc).unwrap(), malformed);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn completion_scripts_cover_core_subcommands_and_flags() {
        let bash = generate_completion_script(CompletionShell::Bash);
        assert!(bash.contains("complete -F _genie_completions genie"));
        assert!(bash.contains("--presence-penalty"));
        assert!(bash.contains("--suffix-repetition-length"));
        assert!(bash.contains("--args"));
        assert!(bash.contains("install uninstall"));
        assert!(bash.contains("--no-completion"));
        assert!(bash.contains("ls list pull rm remove"));
        assert!(bash.contains("--gguf-shard"));
        assert!(bash.contains("--ple"));
        assert!(bash.contains("--mmproj"));
        assert!(bash.contains("--no-vision"));
        assert!(bash.contains("--reasoning-effort"));

        let zsh = generate_completion_script(CompletionShell::Zsh);
        assert!(zsh.starts_with("#compdef genie\n"));
        assert!(zsh.contains("compdef _genie genie"));
        assert!(zsh.contains("--presence-penalty"));
        assert!(zsh.contains("--suffix-repetition-length"));
        assert!(zsh.contains("--args"));
        assert!(zsh.contains("_genie_attached_models"));
        assert!(zsh.contains("--no-completion"));
        assert!(zsh.contains("'pull:Pre-download a Hugging Face Hub model into the local cache'"));
        assert!(zsh.contains("--gguf-shard"));
        assert!(zsh.contains("--ple"));
        assert!(zsh.contains("--mmproj"));
        assert!(zsh.contains("--no-vision"));
        assert!(zsh.contains("--reasoning-effort"));
    }

    fn slice_between<'a>(haystack: &'a str, start: &str, end: &str) -> &'a str {
        let from = haystack
            .find(start)
            .unwrap_or_else(|| panic!("missing start marker '{start}'"));
        let rest = &haystack[from..];
        let to = rest
            .find(end)
            .unwrap_or_else(|| panic!("missing end marker '{end}' after '{start}'"));
        &rest[..to]
    }

    #[test]
    fn completion_scripts_scope_agent_flag_to_attach_and_detach() {
        let expected_agents = ["pi", "codex", "claude-code", "kimi-code", "qwen", "all"];

        let bash = generate_completion_script(CompletionShell::Bash);
        let bash_serve_flags =
            slice_between(bash, "local serve_flags=\"", "\"\n\n    local attach_flags");
        let bash_attach_flags =
            slice_between(bash, "local attach_flags=\"", "\"\n\n    if [[ $cword");
        let bash_start_case = slice_between(bash, "        start)\n", "        attach)\n");
        let bash_detach_case = slice_between(bash, "        detach)\n", "        ps)\n");
        let bash_agent_prev = slice_between(bash, "        --agent)\n", "    esac\n");

        assert!(!bash_serve_flags.contains("--agent"));
        assert!(!bash_start_case.contains("--agent"));
        assert!(bash_attach_flags.contains("--agent"));
        assert!(bash_detach_case.contains("--agent"));
        for agent in expected_agents {
            assert!(
                bash_agent_prev.contains(agent),
                "bash --agent value completion missing '{agent}'"
            );
        }

        let zsh = generate_completion_script(CompletionShell::Zsh);
        let zsh_common_args = slice_between(zsh, "_genie_serve_common_args() {", "\n}\n\n_genie()");
        let zsh_serve_case =
            slice_between(zsh, "                serve)\n", "                start)\n");
        let zsh_start_case =
            slice_between(zsh, "                start)\n", "                attach)\n");
        let zsh_attach_case = slice_between(
            zsh,
            "                attach)\n",
            "                detach)\n",
        );
        let zsh_detach_case =
            slice_between(zsh, "                detach)\n", "                ps)\n");
        let expected_zsh_spec =
            "'*--agent[Sync model configuration to coding agent(s)]:agent:(pi codex claude-code kimi-code qwen all)'";

        assert!(!zsh_common_args.contains("--agent"));
        assert!(!zsh_serve_case.contains("--agent"));
        assert!(!zsh_start_case.contains("--agent"));
        assert!(zsh_attach_case.contains(expected_zsh_spec));
        assert!(zsh_detach_case.contains(expected_zsh_spec));
        for agent in expected_agents {
            assert!(
                zsh_attach_case.contains(agent),
                "zsh attach --agent completion missing '{agent}'"
            );
            assert!(
                zsh_detach_case.contains(agent),
                "zsh detach --agent completion missing '{agent}'"
            );
        }
    }
}
