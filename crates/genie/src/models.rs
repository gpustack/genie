//! Local model management (`genie model ls`, `genie model rm`) and cache cleanup (`genie purge --models`).
//!
//! Scans both the standard Hugging Face Hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`,
//! or `~/.cache/huggingface/hub`) and Genie's local model cache (`~/.cache/genie/models`),
//! extracting architecture, quantization, bundled speculator, and real on-disk byte size
//! without touching any GPU device.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, IsTerminal, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use crate::hub::{self, format_bytes};
use crate::status::{
    adaptive_meter_width, current_hms_local, display_path_tilde, format_bytes_compact, htop_meter,
    should_use_color, styled_label, terminal_width_opt, truncate_ellipsis, DEFAULT_TERMINAL_COLS,
};

/// Cache root override shared across Genie CLI subcommands.
const GENIE_CACHE_DIR_ENV: &str = "GENIE_CACHE_DIR";

/// Origin of a discovered local model checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCacheSource {
    HfCache,
    GenieCache,
}

impl ModelCacheSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HfCache => "hf-cache",
            Self::GenieCache => "genie-cache",
        }
    }
}

/// Summary metadata for one locally downloaded model checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalModelEntry {
    pub name: String,
    pub architecture: String,
    pub quantization: String,
    pub speculator: String,
    pub size_bytes: u64,
    pub complete: bool,
    pub source: ModelCacheSource,
    pub path: PathBuf,
}

/// Outcome returned by [`purge_cached_models`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelPurgeReport {
    pub removed_models: usize,
    pub removed_orphan_blobs: usize,
    pub reclaimed_bytes: u64,
}

/// Resolve Genie's root cache directory (`$GENIE_CACHE_DIR` or `$HOME/.cache/genie`).
pub fn resolve_genie_cache_root_with(env: &impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(raw) = env(GENIE_CACHE_DIR_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    env("HOME")
        .filter(|home| !home.trim().is_empty())
        .map(|home| PathBuf::from(home).join(".cache").join("genie"))
}

/// Resolve Genie's root cache directory from process environment.
pub fn resolve_genie_cache_root() -> Option<PathBuf> {
    resolve_genie_cache_root_with(&|key| std::env::var(key).ok())
}

/// Compute real disk bytes under `root`, deduplicating hardlinks/symlinks by `(dev, ino)`
/// and tracking visited directory inodes so symlink cycles never loop infinitely.
pub(crate) fn dir_real_size_bytes(root: &Path, follow_symlinks: bool) -> u64 {
    let mut seen_files = HashSet::new();
    let mut visited_dirs = HashSet::new();
    if let Ok(meta) = fs::metadata(root) {
        visited_dirs.insert((meta.dev(), meta.ino()));
    }
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(lmeta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if lmeta.file_type().is_symlink() {
                if !follow_symlinks {
                    continue;
                }
                if let Ok(meta) = fs::metadata(&path) {
                    if meta.is_file() && seen_files.insert((meta.dev(), meta.ino())) {
                        total = total.saturating_add(meta.len());
                    } else if meta.is_dir() && visited_dirs.insert((meta.dev(), meta.ino())) {
                        stack.push(path);
                    }
                }
            } else if lmeta.is_dir() {
                if visited_dirs.insert((lmeta.dev(), lmeta.ino())) {
                    stack.push(path);
                }
            } else if lmeta.is_file() && seen_files.insert((lmeta.dev(), lmeta.ino())) {
                total = total.saturating_add(lmeta.len());
            }
        }
    }
    total
}

fn dir_contains_weight_files(root: &Path) -> bool {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
                {
                    stack.push(path);
                }
                continue;
            }
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if matches!(ext, "safetensors" | "gguf") {
                    return true;
                }
            }
        }
    }
    false
}

fn dir_has_incomplete_blobs(blobs_dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(blobs_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.ends_with(".incomplete"))
    })
}

fn parse_hf_model_dir_name(dir_name: &str) -> Option<String> {
    let rest = dir_name.strip_prefix("models--")?;
    let mut parts = rest.split("--");
    let owner = parts.next()?;
    let repo: Vec<&str> = parts.collect();
    if owner.is_empty() || repo.is_empty() {
        return None;
    }
    Some(format!("{owner}/{}", repo.join("--")))
}

fn resolve_hf_snapshot_dir(repo_cache_dir: &Path) -> Option<PathBuf> {
    let snapshots_dir = repo_cache_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }
    let main_ref = repo_cache_dir.join("refs").join("main");
    if let Ok(rev) = fs::read_to_string(&main_ref) {
        let candidate = snapshots_dir.join(rev.trim());
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    let mut dirs: Vec<(std::time::SystemTime, PathBuf)> = fs::read_dir(&snapshots_dir)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.is_dir() {
                let mtime = e
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                Some((mtime, p))
            } else {
                None
            }
        })
        .collect();
    dirs.sort_by_key(|(mtime, _)| *mtime);
    dirs.pop().map(|(_, p)| p)
}

fn parse_model_metadata(model_dir: &Path) -> (String, String, String) {
    let config_path = model_dir.join("config.json");
    let config_val: Option<Value> = fs::read_to_string(&config_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());

    let architecture = config_val
        .as_ref()
        .map(|val| {
            let base = val
                .get("model_type")
                .and_then(Value::as_str)
                .or_else(|| {
                    val.get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .and_then(Value::as_str)
                })
                .or_else(|| {
                    val.get("architectures")
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.first())
                        .and_then(Value::as_str)
                })
                .unwrap_or("-");
            if val.get("vision_config").is_some() && !base.contains("vision") && base != "-" {
                format!("{base}+vision")
            } else {
                base.to_string()
            }
        })
        .unwrap_or_else(|| "-".to_string());

    let quantization = config_val
        .as_ref()
        .and_then(|val| {
            let quant = val
                .get("quantization")
                .or_else(|| val.get("quantization_config"))
                .or_else(|| {
                    val.get("text_config").and_then(|tc| {
                        tc.get("quantization")
                            .or_else(|| tc.get("quantization_config"))
                    })
                })?;
            let bits = quant.get("bits").and_then(Value::as_u64)?;
            let group_size = quant.get("group_size").and_then(Value::as_u64);
            let mode = quant.get("mode").and_then(Value::as_str);
            let mut label = match group_size {
                Some(gs) => format!("Q{bits}G{gs}"),
                None => format!("Q{bits}"),
            };
            if matches!(mode, Some("mxfp4" | "fp8")) {
                label = format!("{label}({})", mode.unwrap_or_default());
            }
            Some(label)
        })
        .or_else(|| {
            let dtype = config_val
                .as_ref()?
                .get("torch_dtype")
                .or_else(|| config_val.as_ref()?.get("dtype"))
                .and_then(Value::as_str)?;
            Some(dtype.to_ascii_uppercase())
        })
        .unwrap_or_else(|| "-".to_string());

    let is_drafter = architecture.to_ascii_lowercase().contains("dflash")
        || architecture.to_ascii_lowercase().contains("dfly")
        || config_val
            .as_ref()
            .and_then(|v| v.get("target_layer_ids"))
            .is_some();

    let speculator = if model_dir.join("speculator").join("config.json").is_file() {
        "bundled".to_string()
    } else if is_drafter {
        "drafter".to_string()
    } else {
        "-".to_string()
    };

    (architecture, quantization, speculator)
}

/// Discover locally cached models across `hf_hub_cache` and `genie_models_dir`.
pub fn list_local_models_in(
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
) -> Vec<LocalModelEntry> {
    let mut entries = Vec::new();

    if let Some(hub_dir) = hf_hub_cache.filter(|p| p.is_dir()) {
        if let Ok(dir_entries) = fs::read_dir(hub_dir) {
            for entry in dir_entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let Some(repo_name) = parse_hf_model_dir_name(dir_name) else {
                    continue;
                };
                let blobs_dir = path.join("blobs");
                let has_incomplete = dir_has_incomplete_blobs(&blobs_dir);
                let snapshot_dir = resolve_hf_snapshot_dir(&path);

                let (arch, quant, spec, has_weights, resolved_path) = match snapshot_dir {
                    Some(snap) => {
                        let (a, q, s) = parse_model_metadata(&snap);
                        let w = dir_contains_weight_files(&snap);
                        (a, q, s, w, snap)
                    }
                    None => (
                        "-".to_string(),
                        "-".to_string(),
                        "-".to_string(),
                        false,
                        path.clone(),
                    ),
                };

                let snap_size = if resolved_path != path {
                    dir_real_size_bytes(&resolved_path, true)
                } else {
                    0
                };
                let blob_size = if blobs_dir.is_dir() {
                    dir_real_size_bytes(&blobs_dir, false)
                } else {
                    0
                };
                let size_bytes = snap_size.max(blob_size);
                // Skip tokenizer/config-only metadata caches (no weight shards and no active download).
                if !has_weights && !has_incomplete {
                    continue;
                }

                entries.push(LocalModelEntry {
                    name: repo_name,
                    architecture: arch,
                    quantization: quant,
                    speculator: spec,
                    size_bytes,
                    complete: has_weights && !has_incomplete,
                    source: ModelCacheSource::HfCache,
                    path: resolved_path,
                });
            }
        }
    }

    if let Some(models_dir) = genie_models_dir.filter(|p| p.is_dir()) {
        if let Ok(owners) = fs::read_dir(models_dir) {
            for owner_entry in owners.flatten() {
                let owner_path = owner_entry.path();
                if !owner_path.is_dir() {
                    continue;
                }
                let Some(owner_name) = owner_path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if owner_name.starts_with('.') {
                    continue;
                }
                if owner_path.join("config.json").is_file() {
                    let (arch, quant, spec) = parse_model_metadata(&owner_path);
                    let size_bytes = dir_real_size_bytes(&owner_path, false);
                    let has_weights = dir_contains_weight_files(&owner_path);
                    entries.push(LocalModelEntry {
                        name: owner_name.to_string(),
                        architecture: arch,
                        quantization: quant,
                        speculator: spec,
                        size_bytes,
                        complete: has_weights,
                        source: ModelCacheSource::GenieCache,
                        path: owner_path,
                    });
                    continue;
                }
                if let Ok(repos) = fs::read_dir(&owner_path) {
                    for repo_entry in repos.flatten() {
                        let repo_path = repo_entry.path();
                        if !repo_path.is_dir() {
                            continue;
                        }
                        let Some(repo_name) = repo_path.file_name().and_then(|n| n.to_str()) else {
                            continue;
                        };
                        if repo_name.starts_with('.') {
                            continue;
                        }
                        let (arch, quant, spec) = parse_model_metadata(&repo_path);
                        let size_bytes = dir_real_size_bytes(&repo_path, false);
                        let has_weights = dir_contains_weight_files(&repo_path);
                        if size_bytes == 0 && !has_weights {
                            continue;
                        }
                        entries.push(LocalModelEntry {
                            name: format!("{owner_name}/{repo_name}"),
                            architecture: arch,
                            quantization: quant,
                            speculator: spec,
                            size_bytes,
                            complete: has_weights,
                            source: ModelCacheSource::GenieCache,
                            path: repo_path,
                        });
                    }
                }
            }
        }
    }

    entries.sort_by(|a, b| {
        b.size_bytes
            .cmp(&a.size_bytes)
            .then_with(|| a.name.cmp(&b.name))
    });
    entries
}

/// Disk capacity summary `(used_bytes, avail_bytes, total_bytes)` for a path.
pub(crate) fn query_disk_space(path: &Path) -> Option<(u64, u64, u64)> {
    let mut cur = Some(path);
    let mut target = Path::new("/");
    while let Some(candidate) = cur {
        if candidate.exists() {
            target = candidate;
            break;
        }
        cur = candidate.parent();
    }
    let output = Command::new("/bin/df")
        .args(["-k"])
        .arg(target)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let data_line = text.lines().nth(1)?;
    let cols: Vec<&str> = data_line.split_whitespace().collect();
    if cols.len() < 4 {
        return None;
    }
    let total_kib = cols[1].parse::<u64>().ok()?;
    let used_kib = cols[2].parse::<u64>().ok()?;
    let avail_kib = cols[3].parse::<u64>().ok()?;
    Some((
        used_kib.saturating_mul(1024),
        avail_kib.saturating_mul(1024),
        total_kib.saturating_mul(1024),
    ))
}

struct ModelsTableLayout {
    model_w: usize,
    arch_w: usize,
    quant_w: usize,
    spec_w: usize,
    state_w: usize,
    size_w: usize,
    source_w: usize,
    show_arch: bool,
    show_quant: bool,
    show_spec: bool,
    show_source: bool,
}

fn models_column_natural_widths(
    entries: &[LocalModelEntry],
) -> (usize, usize, usize, usize, usize, usize, usize) {
    let model_w = entries
        .iter()
        .map(|e| e.name.chars().count())
        .max()
        .unwrap_or(16)
        .max("MODEL".len());
    let arch_w = entries
        .iter()
        .map(|e| e.architecture.chars().count())
        .max()
        .unwrap_or(8)
        .max("ARCH".len());
    let quant_w = entries
        .iter()
        .map(|e| e.quantization.chars().count())
        .max()
        .unwrap_or(5)
        .max("QUANT".len());
    let spec_w = entries
        .iter()
        .map(|e| e.speculator.chars().count())
        .max()
        .unwrap_or(4)
        .max("SPEC".len());
    let state_w = entries
        .iter()
        .map(|e| if e.complete { 5 } else { 10 })
        .max()
        .unwrap_or(5)
        .max("STATE".len());
    let size_w = entries
        .iter()
        .map(|e| format_bytes_compact(e.size_bytes).len())
        .max()
        .unwrap_or(4)
        .max("SIZE".len());
    let source_w = entries
        .iter()
        .map(|e| e.source.as_str().len())
        .max()
        .unwrap_or(8)
        .max("SOURCE".len());
    (model_w, arch_w, quant_w, spec_w, state_w, size_w, source_w)
}

/// Full natural table width when stdout is piped (all columns + full model name).
fn natural_models_table_width(entries: &[LocalModelEntry]) -> usize {
    let (model_w, arch_w, quant_w, spec_w, state_w, size_w, source_w) =
        models_column_natural_widths(entries);
    2 + model_w + 2 + arch_w + 2 + quant_w + 2 + spec_w + 2 + state_w + 2 + size_w + 2 + source_w
}

/// Plan `genie model ls` columns for `cols`, strictly prioritizing full untruncated `MODEL`
/// names first and compressing/omitting lower-priority columns (`SOURCE`, `SPEC`, `ARCH`,
/// `QUANT`) only when the terminal window is narrow.
fn plan_models_table_layout(entries: &[LocalModelEntry], cols: usize) -> ModelsTableLayout {
    let (nat_model, nat_arch, nat_quant, nat_spec, state_w, size_w, nat_source) =
        models_column_natural_widths(entries);
    const GAP: usize = 2;

    let core_non_model = 2 + GAP + state_w + GAP + size_w;
    let mut model_w = nat_model;
    let mut show_quant = false;
    let mut show_arch = false;
    let mut show_spec = false;
    let mut show_source = false;
    let mut quant_w = nat_quant;
    let mut arch_w = nat_arch;
    let mut spec_w = nat_spec;
    let mut source_w = nat_source;

    if core_non_model + model_w > cols {
        model_w = cols.saturating_sub(core_non_model).max(12);
    } else {
        let mut rem = cols - (core_non_model + model_w);

        if rem >= GAP + nat_quant {
            show_quant = true;
            quant_w = nat_quant;
            rem -= GAP + quant_w;
        }
        if rem >= GAP + nat_arch {
            show_arch = true;
            arch_w = nat_arch;
            rem -= GAP + arch_w;
        } else if rem >= GAP + 8 {
            show_arch = true;
            arch_w = (rem - GAP).min(nat_arch);
            rem = 0;
        }
        if rem >= GAP + nat_spec {
            show_spec = true;
            spec_w = nat_spec;
            rem -= GAP + spec_w;
        }
        if rem >= GAP + nat_source {
            show_source = true;
            source_w = nat_source;
            rem -= GAP + source_w;
        }
        // Keep columns tightly readable on ultra-wide terminals (at most 2 extra chars
        // of breathing room after MODEL) instead of stretching a huge empty gap.
        model_w += rem.min(2);
    }

    ModelsTableLayout {
        model_w,
        arch_w,
        quant_w,
        spec_w,
        state_w,
        size_w,
        source_w,
        show_arch,
        show_quant,
        show_spec,
        show_source,
    }
}

fn render_models_header(layout: &ModelsTableLayout) -> String {
    let mut parts = Vec::with_capacity(7);
    parts.push(format!("{:<w$}", "MODEL", w = layout.model_w));
    if layout.show_arch {
        parts.push(format!("{:<w$}", "ARCH", w = layout.arch_w));
    }
    if layout.show_quant {
        parts.push(format!("{:<w$}", "QUANT", w = layout.quant_w));
    }
    if layout.show_spec {
        parts.push(format!("{:<w$}", "SPEC", w = layout.spec_w));
    }
    parts.push(format!("{:<w$}", "STATE", w = layout.state_w));
    parts.push(format!("{:>w$}", "SIZE", w = layout.size_w));
    if layout.show_source {
        parts.push(format!("{:<w$}", "SOURCE", w = layout.source_w));
    }
    format!("  {}", parts.join("  "))
}

fn render_models_row(
    entry: &LocalModelEntry,
    layout: &ModelsTableLayout,
    use_color: bool,
) -> String {
    let state_raw = if entry.complete {
        "ready"
    } else {
        "incomplete"
    };
    let state_plain = format!(
        "{:<w$}",
        truncate_ellipsis(state_raw, layout.state_w),
        w = layout.state_w
    );
    let state_col = if use_color {
        if entry.complete {
            format!("\x1b[32m{state_plain}\x1b[0m")
        } else {
            format!("\x1b[33m{state_plain}\x1b[0m")
        }
    } else {
        state_plain
    };

    let mut parts = Vec::with_capacity(7);
    parts.push(format!(
        "{:<w$}",
        truncate_ellipsis(&entry.name, layout.model_w),
        w = layout.model_w
    ));
    if layout.show_arch {
        parts.push(format!(
            "{:<w$}",
            truncate_ellipsis(&entry.architecture, layout.arch_w),
            w = layout.arch_w
        ));
    }
    if layout.show_quant {
        parts.push(format!(
            "{:<w$}",
            truncate_ellipsis(&entry.quantization, layout.quant_w),
            w = layout.quant_w
        ));
    }
    if layout.show_spec {
        parts.push(format!(
            "{:<w$}",
            truncate_ellipsis(&entry.speculator, layout.spec_w),
            w = layout.spec_w
        ));
    }
    parts.push(state_col);
    parts.push(format!(
        "{:>w$}",
        format_bytes_compact(entry.size_bytes),
        w = layout.size_w
    ));
    if layout.show_source {
        parts.push(format!(
            "{:<w$}",
            truncate_ellipsis(entry.source.as_str(), layout.source_w),
            w = layout.source_w
        ));
    }
    format!("  {}", parts.join("  "))
}

/// Render [`LocalModelEntry`] rows using the unified terminal-width-adaptive `htop`-style layout.
pub fn format_models_report(
    entries: &[LocalModelEntry],
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
    disk_space: Option<(u64, u64, u64)>,
    cols: usize,
    use_color: bool,
) -> String {
    let cols = cols.max(60);
    let meter_w = adaptive_meter_width(cols);
    let detail_max = cols.saturating_sub(meter_w + 12);
    let total_bytes: u64 = entries.iter().map(|e| e.size_bytes).sum();
    let count_label = format!(
        "{} model{}, {}",
        entries.len(),
        if entries.len() == 1 { "" } else { "s" },
        format_bytes(total_bytes),
    );
    let clock = current_hms_local();
    let banner = truncate_ellipsis(&format!("Genie Models  •  {count_label}  [{clock}]"), cols);

    let mut lines = Vec::new();
    if use_color {
        lines.push(format!("\x1b[1m{banner}\x1b[0m"));
    } else {
        lines.push(banner);
    }

    let rule = "─".repeat(cols);
    if use_color {
        lines.push(format!("\x1b[2m{rule}\x1b[0m"));
    } else {
        lines.push(rule.clone());
    }

    // Disk & cache occupancy meter (consistent with `genie ps` htop meters).
    if let Some((_disk_used, avail, total)) = disk_space.filter(|(_, _, t)| *t > 0) {
        let model_pct = total_bytes as f64 / total as f64 * 100.0;
        let pct_label = format!("{model_pct:5.1}%");
        let detail = format!(
            "{} cached  •  {} free / {}",
            format_bytes_compact(total_bytes),
            format_bytes_compact(avail),
            format_bytes_compact(total),
        );
        lines.push(format!(
            "  {}  {}  {}",
            styled_label("DISK", use_color),
            htop_meter(model_pct, meter_w, &pct_label, use_color),
            truncate_ellipsis(&detail, detail_max),
        ));
    } else {
        lines.push(format!(
            "  {}  {}  {}",
            styled_label("DISK", use_color),
            htop_meter(0.0, meter_w, "  n/a", use_color),
            truncate_ellipsis(
                &format!("{} cached", format_bytes_compact(total_bytes)),
                detail_max
            ),
        ));
    }

    lines.push(String::new());

    // Content-aware & window-adaptive columns: keep MODEL full first, compress/drop
    // secondary columns on narrow windows so rows never wrap.
    let layout = plan_models_table_layout(entries, cols);
    let header_line = truncate_ellipsis(&render_models_header(&layout), cols);
    if use_color {
        lines.push(format!("\x1b[7;1m{header_line:<cols$}\x1b[0m"));
    } else {
        lines.push(header_line);
    }

    if entries.is_empty() {
        let empty = truncate_ellipsis(
            "  (no local models found — pull one with `genie serve --model-hf <owner/repo>`)",
            cols,
        );
        if use_color {
            lines.push(format!("\x1b[2m{empty}\x1b[0m"));
        } else {
            lines.push(empty);
        }
    } else {
        for entry in entries {
            lines.push(render_models_row(entry, &layout, use_color));
        }
    }

    lines.push(String::new());
    let mut cache_labels = Vec::new();
    if let Some(hf) = hf_hub_cache {
        cache_labels.push(display_path_tilde(hf));
    }
    if let Some(gm) = genie_models_dir {
        cache_labels.push(display_path_tilde(gm));
    }
    let footer = truncate_ellipsis(
        &format!(
            "  Caches: {}  •  Tip: `genie model rm <name>` to remove",
            if cache_labels.is_empty() {
                "-".to_string()
            } else {
                cache_labels.join("  •  ")
            }
        ),
        cols,
    );
    if use_color {
        lines.push(format!("\x1b[2m{rule}\x1b[0m"));
        lines.push(format!("\x1b[2m{footer}\x1b[0m"));
    } else {
        lines.push(rule);
        lines.push(footer);
    }

    lines.join("\n")
}

/// Run `genie model ls`, printing the unified terminal-width-adaptive `htop`-style inventory.
pub fn run_list() -> String {
    let hf_hub = hub::resolve_hf_hub_cache_dir();
    let genie_models = resolve_genie_cache_root().map(|root| root.join("models"));
    let entries = list_local_models_in(hf_hub.as_deref(), genie_models.as_deref());
    let disk_space = hf_hub
        .as_deref()
        .or(genie_models.as_deref())
        .and_then(query_disk_space);
    let cols = terminal_width_opt()
        .unwrap_or_else(|| natural_models_table_width(&entries).max(DEFAULT_TERMINAL_COLS));
    let use_color = should_use_color(std::io::stdout().is_terminal());
    format_models_report(
        &entries,
        hf_hub.as_deref(),
        genie_models.as_deref(),
        disk_space,
        cols,
        use_color,
    )
}

fn collect_referenced_inodes(
    root: &Path,
    out: &mut HashSet<(u64, u64)>,
    visited_dirs: &mut HashSet<(u64, u64)>,
) -> Result<(), String> {
    if let Ok(meta) = fs::metadata(root) {
        if !visited_dirs.insert((meta.dev(), meta.ino())) {
            return Ok(());
        }
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir).map_err(|err| {
            format!(
                "failed to scan '{}' while checking referenced HF blobs: {err}",
                dir.display()
            )
        })?;
        for entry_res in entries {
            let entry = entry_res.map_err(|err| {
                format!(
                    "failed to read entry under '{}' while checking referenced HF blobs: {err}",
                    dir.display()
                )
            })?;
            let path = entry.path();
            if let Ok(meta) = fs::metadata(&path) {
                if meta.is_file() {
                    out.insert((meta.dev(), meta.ino()));
                } else if meta.is_dir() && visited_dirs.insert((meta.dev(), meta.ino())) {
                    stack.push(path);
                }
            }
        }
    }
    Ok(())
}

fn prune_unreferenced_shared_blobs(hub_dir: &Path) -> Result<(usize, u64), String> {
    let shared_blobs = hub_dir.join("blobs");
    if !shared_blobs.is_dir() {
        return Ok((0, 0));
    }
    let mut keep_inodes = HashSet::new();
    let mut visited_dirs = HashSet::new();
    // Fail closed if scanning the hub directory or any sibling repo/dataset fails,
    // so shared blobs belonging to an unreadable repo are never deleted.
    let hub_entries = fs::read_dir(hub_dir).map_err(|err| {
        format!(
            "failed to scan Hugging Face cache '{}' before pruning blobs: {err}",
            hub_dir.display()
        )
    })?;
    for entry_res in hub_entries {
        let entry = entry_res.map_err(|err| {
            format!(
                "failed to read entry in '{}' before pruning blobs: {err}",
                hub_dir.display()
            )
        })?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "blobs" || name == ".locks" || !path.is_dir() {
            continue;
        }
        collect_referenced_inodes(&path, &mut keep_inodes, &mut visited_dirs)?;
    }

    let mut removed_blobs = 0usize;
    let mut reclaimed = 0u64;
    let mut dirs_to_visit = vec![shared_blobs];
    let mut subdirs_postorder = Vec::new();
    while let Some(dir) = dirs_to_visit.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(lmeta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if lmeta.is_dir() {
                dirs_to_visit.push(path.clone());
                subdirs_postorder.push(path);
            } else if lmeta.is_file() {
                let is_protected_temp =
                    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.starts_with('.') || n.ends_with(".incomplete") || n.ends_with(".lock")
                    });
                if is_protected_temp || keep_inodes.contains(&(lmeta.dev(), lmeta.ino())) {
                    continue;
                }
                let sz = lmeta.len();
                fs::remove_file(&path).map_err(|err| {
                    format!("failed to remove orphan blob '{}': {err}", path.display())
                })?;
                removed_blobs += 1;
                reclaimed = reclaimed.saturating_add(sz);
            }
        }
    }
    for dir in subdirs_postorder.into_iter().rev() {
        let _ = fs::remove_dir(dir);
    }
    Ok((removed_blobs, reclaimed))
}

fn remove_one_model_without_prune(
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
    entry: &LocalModelEntry,
) -> Result<(u64, bool), String> {
    match entry.source {
        ModelCacheSource::HfCache => {
            let hub_dir = hf_hub_cache
                .ok_or_else(|| "cannot resolve Hugging Face Hub cache directory".to_string())?;
            let dir_name = format!("models--{}", entry.name.replace('/', "--"));
            let repo_dir = hub_dir.join(&dir_name);
            let lmeta = fs::symlink_metadata(&repo_dir).map_err(|_| {
                format!(
                    "HF model cache directory '{}' does not exist",
                    repo_dir.display()
                )
            })?;
            let bytes = if lmeta.file_type().is_symlink() {
                fs::remove_file(&repo_dir).map_err(|err| {
                    format!(
                        "failed to remove HF model cache symlink '{}': {err}",
                        repo_dir.display()
                    )
                })?;
                lmeta.len()
            } else if lmeta.is_dir() {
                let sz = dir_real_size_bytes(&repo_dir, false);
                fs::remove_dir_all(&repo_dir).map_err(|err| {
                    format!(
                        "failed to remove HF model cache '{}': {err}",
                        repo_dir.display()
                    )
                })?;
                sz
            } else {
                return Err(format!(
                    "HF model cache path '{}' is not a directory",
                    repo_dir.display()
                ));
            };
            let lock_dir = hub_dir.join(".locks").join(&dir_name);
            if lock_dir.is_dir() {
                let _ = fs::remove_dir_all(&lock_dir);
            }
            Ok((bytes, true))
        }
        ModelCacheSource::GenieCache => {
            let models_root = genie_models_dir
                .ok_or_else(|| "cannot resolve Genie model cache directory".to_string())?;
            if entry.path == models_root || !entry.path.starts_with(models_root) {
                return Err(format!(
                    "refusing to remove path '{}' outside Genie model cache '{}'",
                    entry.path.display(),
                    models_root.display()
                ));
            }
            let lmeta = fs::symlink_metadata(&entry.path).map_err(|_| {
                format!(
                    "Genie model cache path '{}' does not exist",
                    entry.path.display()
                )
            })?;
            let bytes = if lmeta.file_type().is_symlink() {
                fs::remove_file(&entry.path).map_err(|err| {
                    format!(
                        "failed to remove Genie model cache symlink '{}': {err}",
                        entry.path.display()
                    )
                })?;
                lmeta.len()
            } else if lmeta.is_dir() {
                let sz = dir_real_size_bytes(&entry.path, false);
                fs::remove_dir_all(&entry.path).map_err(|err| {
                    format!(
                        "failed to remove Genie model cache '{}': {err}",
                        entry.path.display()
                    )
                })?;
                sz
            } else {
                fs::remove_file(&entry.path).map_err(|err| {
                    format!(
                        "failed to remove Genie model cache '{}': {err}",
                        entry.path.display()
                    )
                })?;
                lmeta.len()
            };
            // Clean empty parent owner dir under `~/.cache/genie/models` if now empty.
            if let Some(parent) = entry.path.parent() {
                if parent != models_root && parent.starts_with(models_root) {
                    let _ = fs::remove_dir(parent);
                }
            }
            Ok((bytes, false))
        }
    }
}

/// Remove one locally cached model matching `entry` from `hf_hub_cache` or `genie_models_dir`,
/// cleaning up any now-unreferenced shared HF blobs while preserving other models and `datasets--*`.
#[cfg(test)]
pub fn remove_local_model_in(
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
    entry: &LocalModelEntry,
) -> Result<ModelPurgeReport, String> {
    remove_local_models_in(hf_hub_cache, genie_models_dir, &[entry])
}

/// Remove one or more locally cached models in a batch, pruning unreferenced shared
/// HF blobs once after all selected directories are removed.
pub fn remove_local_models_in(
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
    entries: &[&LocalModelEntry],
) -> Result<ModelPurgeReport, String> {
    let mut report = ModelPurgeReport::default();
    let mut removed_any_hf = false;
    for entry in entries {
        let (bytes, is_hf) = remove_one_model_without_prune(hf_hub_cache, genie_models_dir, entry)?;
        report.removed_models += 1;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
        removed_any_hf |= is_hf;
    }
    if removed_any_hf {
        if let Some(hub_dir) = hf_hub_cache {
            let (orphans, orphan_bytes) = prune_unreferenced_shared_blobs(hub_dir)?;
            report.removed_orphan_blobs = orphans;
            report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(orphan_bytes);
        }
    }
    Ok(report)
}

/// Interactive confirmation prompt for `genie model rm`.
///
/// Defaults to **No** unless the user explicitly types `y` or `yes`.
pub fn confirm_model_removal<R: BufRead, W: Write>(
    entries: &[&LocalModelEntry],
    reader: &mut R,
    writer: &mut W,
) -> Result<bool, String> {
    let total_bytes: u64 = entries.iter().map(|e| e.size_bytes).sum();
    if entries.len() == 1 {
        let e = entries[0];
        writeln!(
            writer,
            "Remove model '{}' ({}, {})?",
            e.name,
            format_bytes(e.size_bytes),
            e.source.as_str()
        )
        .map_err(|err| format!("failed to write confirmation prompt: {err}"))?;
    } else {
        writeln!(
            writer,
            "Remove {} models (total {}):",
            entries.len(),
            format_bytes(total_bytes)
        )
        .map_err(|err| format!("failed to write confirmation prompt: {err}"))?;
        for e in entries {
            writeln!(
                writer,
                "  - {} ({}, {})",
                e.name,
                format_bytes(e.size_bytes),
                e.source.as_str()
            )
            .map_err(|err| format!("failed to write confirmation prompt: {err}"))?;
        }
    }
    write!(writer, "Confirm removal? [y/N] ")
        .and_then(|_| writer.flush())
        .map_err(|err| format!("failed to flush confirmation prompt: {err}"))?;

    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .map_err(|err| format!("failed to read confirmation response: {err}"))?;
    if n == 0 {
        return Ok(false);
    }
    let answer = line.trim().to_ascii_lowercase();
    Ok(matches!(answer.as_str(), "y" | "yes"))
}

/// Remove cached models from `hf_hub_cache` (`models--*` + unreferenced shared
/// blobs while strictly preserving `datasets--*`) and from `genie_models_dir`.
pub fn purge_cached_models_in(
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
) -> Result<ModelPurgeReport, String> {
    let mut report = ModelPurgeReport::default();

    if let Some(hub_dir) = hf_hub_cache.filter(|p| p.is_dir()) {
        if let Ok(entries) = fs::read_dir(hub_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !name.starts_with("models--") || !path.is_dir() {
                    continue;
                }
                let bytes = dir_real_size_bytes(&path, false);
                fs::remove_dir_all(&path).map_err(|err| {
                    format!(
                        "failed to remove HF model cache '{}': {err}",
                        path.display()
                    )
                })?;
                report.removed_models += 1;
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
            }
        }

        let locks_dir = hub_dir.join(".locks");
        if locks_dir.is_dir() {
            if let Ok(entries) = fs::read_dir(&locks_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("models--"))
                    {
                        let _ = fs::remove_dir_all(&path);
                    }
                }
            }
        }

        // Remove unreferenced shared blobs under `hub/blobs` while keeping every
        // blob referenced by `datasets--*` (or any remaining repo directory).
        let (orphans, orphan_bytes) = prune_unreferenced_shared_blobs(hub_dir)?;
        report.removed_orphan_blobs += orphans;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(orphan_bytes);
    }

    if let Some(models_dir) = genie_models_dir.filter(|p| p.is_dir()) {
        if let Ok(entries) = fs::read_dir(models_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
                {
                    continue;
                }
                let bytes = if path.is_dir() {
                    dir_real_size_bytes(&path, false)
                } else {
                    fs::symlink_metadata(&path).map(|m| m.len()).unwrap_or(0)
                };
                let res = if path.is_dir() {
                    fs::remove_dir_all(&path)
                } else {
                    fs::remove_file(&path)
                };
                res.map_err(|err| {
                    format!(
                        "failed to remove Genie model cache '{}': {err}",
                        path.display()
                    )
                })?;
                report.removed_models += 1;
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
            }
        }
    }

    Ok(report)
}

/// Remove cached models using process environment cache directories.
pub fn purge_cached_models() -> Result<ModelPurgeReport, String> {
    let hf_hub = hub::resolve_hf_hub_cache_dir();
    let genie_models = resolve_genie_cache_root().map(|root| root.join("models"));
    purge_cached_models_in(hf_hub.as_deref(), genie_models.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "genie-models-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn list_local_models_reads_hf_and_genie_caches_with_metadata() {
        let root = temp_dir("list");
        let hf_hub = root.join("hf-hub");
        let genie_models = root.join("genie-models");

        // 1. HF Hub model with bundled speculator and symlinked weight blob.
        let hf_repo = hf_hub.join("models--gpustack--Qwen4-35B-A3B-MLX-4bit-dynamic");
        let snap = hf_repo.join("snapshots").join("abc123");
        let blobs = hf_repo.join("blobs");
        fs::create_dir_all(snap.join("speculator")).unwrap();
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(hf_repo.join("refs")).unwrap();
        fs::write(hf_repo.join("refs").join("main"), "abc123\n").unwrap();
        fs::write(
            snap.join("config.json"),
            r#"{"model_type":"qwen4_moe","vision_config":{},"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        fs::write(
            snap.join("speculator").join("config.json"),
            r#"{"model_type":"dflash2"}"#,
        )
        .unwrap();
        let blob_file = blobs.join("deadbeef");
        fs::write(&blob_file, vec![0u8; 2 * 1024 * 1024]).unwrap();
        symlink(&blob_file, snap.join("model.safetensors")).unwrap();

        // 2. Genie local cache model (MiniCPM5).
        let local_repo = genie_models.join("openbmb").join("MiniCPM5-15B-A2.5B-MLX");
        fs::create_dir_all(&local_repo).unwrap();
        fs::write(
            local_repo.join("config.json"),
            r#"{"model_type":"minicpm5_moe","quantization":{"bits":4,"group_size":128}}"#,
        )
        .unwrap();
        fs::write(local_repo.join("model.safetensors"), vec![0u8; 1024 * 1024]).unwrap();

        let entries = list_local_models_in(Some(&hf_hub), Some(&genie_models));
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic");
        assert_eq!(entries[0].architecture, "qwen4_moe+vision");
        assert_eq!(entries[0].quantization, "Q4G64");
        assert_eq!(entries[0].speculator, "bundled");
        assert!(entries[0].complete);
        assert_eq!(entries[0].source, ModelCacheSource::HfCache);

        assert_eq!(entries[1].name, "openbmb/MiniCPM5-15B-A2.5B-MLX");
        assert_eq!(entries[1].architecture, "minicpm5_moe");
        assert_eq!(entries[1].quantization, "Q4G128");
        assert_eq!(entries[1].speculator, "-");
        assert_eq!(entries[1].source, ModelCacheSource::GenieCache);

        let table_wide = format_models_report(
            &entries,
            Some(&hf_hub),
            Some(&genie_models),
            Some((100 * 1024 * 1024, 500 * 1024 * 1024, 600 * 1024 * 1024)),
            110,
            false,
        );
        assert!(table_wide.contains("Genie Models"));
        assert!(table_wide.contains("DISK  ["));
        assert!(table_wide.contains("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic"));
        assert!(table_wide.contains("qwen4_moe+vision"));
        assert!(table_wide.contains("bundled"));
        assert!(table_wide.contains("ready"));
        assert!(table_wide.contains("2 models"));
        for line in table_wide.lines() {
            assert!(
                line.chars().count() <= 110,
                "wide models line exceeded 110 cols ({}): {line:?}",
                line.chars().count()
            );
        }

        let table_narrow = format_models_report(
            &entries,
            Some(&hf_hub),
            Some(&genie_models),
            Some((100 * 1024 * 1024, 500 * 1024 * 1024, 600 * 1024 * 1024)),
            80,
            false,
        );
        assert!(
            table_narrow.contains("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic"),
            "narrow list should compress secondary columns before truncating MODEL:\n{table_narrow}"
        );
        assert!(table_narrow.contains("openbmb/MiniCPM5-15B-A2.5B-MLX"));
        for line in table_narrow.lines() {
            assert!(
                line.chars().count() <= 80,
                "narrow models line exceeded 80 cols ({}): {line:?}",
                line.chars().count()
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn purge_cached_models_removes_models_and_orphan_blobs_but_preserves_datasets() {
        let root = temp_dir("purge");
        let hf_hub = root.join("hf-hub");
        let genie_models = root.join("genie-models");

        // Shared blobs: one referenced by dataset, one orphan.
        let shared_blobs = hf_hub.join("blobs").join("aa");
        fs::create_dir_all(&shared_blobs).unwrap();
        let ds_blob = shared_blobs.join("dataset_blob");
        let orphan_blob = shared_blobs.join("orphan_blob");
        fs::write(&ds_blob, vec![1u8; 4096]).unwrap();
        fs::write(&orphan_blob, vec![2u8; 8192]).unwrap();

        let ds_snap = hf_hub
            .join("datasets--semianalysisai--cc-traces-weka-062126")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&ds_snap).unwrap();
        symlink(&ds_blob, ds_snap.join("traces.jsonl")).unwrap();

        let model_dir = hf_hub.join("models--owner--demo");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("weights.bin"), vec![3u8; 2048]).unwrap();

        let genie_model = genie_models.join("owner").join("demo2");
        fs::create_dir_all(&genie_model).unwrap();
        fs::write(genie_model.join("weights.bin"), vec![4u8; 1024]).unwrap();

        let report = purge_cached_models_in(Some(&hf_hub), Some(&genie_models)).unwrap();
        assert_eq!(report.removed_models, 2);
        assert_eq!(report.removed_orphan_blobs, 1);
        assert_eq!(report.reclaimed_bytes, 8192 + 2048 + 1024);
        assert!(!model_dir.exists());
        assert!(!orphan_blob.exists());
        assert!(ds_blob.exists(), "dataset blob must be preserved");
        assert!(ds_snap.join("traces.jsonl").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn remove_local_model_deletes_only_target_and_prunes_unreferenced_blobs() {
        let root = temp_dir("rm-one");
        let hf_hub = root.join("hf-hub");
        let genie_models = root.join("genie-models");

        let shared_blobs = hf_hub.join("blobs").join("bb");
        fs::create_dir_all(&shared_blobs).unwrap();
        let blob_a = shared_blobs.join("blob_a");
        let blob_b = shared_blobs.join("blob_b");
        let blob_ds = shared_blobs.join("blob_ds");
        fs::write(&blob_a, vec![1u8; 4096]).unwrap();
        fs::write(&blob_b, vec![2u8; 4096]).unwrap();
        fs::write(&blob_ds, vec![3u8; 4096]).unwrap();

        let snap_a = hf_hub
            .join("models--owner--model-a")
            .join("snapshots")
            .join("r1");
        let snap_b = hf_hub
            .join("models--owner--model-b")
            .join("snapshots")
            .join("r1");
        let snap_ds = hf_hub
            .join("datasets--owner--ds")
            .join("snapshots")
            .join("r1");
        fs::create_dir_all(&snap_a).unwrap();
        fs::create_dir_all(&snap_b).unwrap();
        fs::create_dir_all(&snap_ds).unwrap();
        symlink(&blob_a, snap_a.join("model.safetensors")).unwrap();
        symlink(&blob_b, snap_b.join("model.safetensors")).unwrap();
        symlink(&blob_ds, snap_ds.join("traces.jsonl")).unwrap();

        let entries = list_local_models_in(Some(&hf_hub), Some(&genie_models));
        let target = entries
            .iter()
            .find(|e| e.name == "owner/model-a")
            .expect("model-a discovered");

        let report = remove_local_model_in(Some(&hf_hub), Some(&genie_models), target).unwrap();
        assert_eq!(report.removed_models, 1);
        assert_eq!(report.removed_orphan_blobs, 1);
        assert!(!hf_hub.join("models--owner--model-a").exists());
        assert!(!blob_a.exists());
        assert!(hf_hub.join("models--owner--model-b").exists());
        assert!(blob_b.exists());
        assert!(blob_ds.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn confirm_model_removal_requires_explicit_yes() {
        let entry = LocalModelEntry {
            name: "owner/demo".to_string(),
            architecture: "qwen4_moe".to_string(),
            quantization: "Q4G64".to_string(),
            speculator: "-".to_string(),
            size_bytes: 1024 * 1024,
            complete: true,
            source: ModelCacheSource::HfCache,
            path: PathBuf::from("/tmp/demo"),
        };
        let mut out = Vec::new();
        assert!(
            !confirm_model_removal(&[&entry], &mut std::io::Cursor::new(b"\n"), &mut out).unwrap()
        );
        assert!(
            !confirm_model_removal(&[&entry], &mut std::io::Cursor::new(b"no\n"), &mut out)
                .unwrap()
        );
        assert!(
            confirm_model_removal(&[&entry], &mut std::io::Cursor::new(b"y\n"), &mut out).unwrap()
        );
        assert!(
            confirm_model_removal(&[&entry], &mut std::io::Cursor::new(b"YES\n"), &mut out)
                .unwrap()
        );
    }
}
