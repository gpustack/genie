//! Local model (`genie model ls/rm`) and prefix cache (`genie cache ls/rm`) management.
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
use std::time::{Duration, SystemTime};

use serde_json::Value;

use crate::hub::{self, format_bytes};
use crate::status::{
    current_hms_local, display_path_tilde, format_bytes_compact, format_ssd_meter_line,
    run_watch_loop, should_use_color, terminal_width_opt, truncate_ellipsis, DEFAULT_TERMINAL_COLS,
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

/// Outcome returned by [`remove_local_models_in`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelRemoveReport {
    pub removed_models: usize,
    pub removed_orphan_blobs: usize,
    pub reclaimed_bytes: u64,
}

/// Summary metadata for one scoped SSD cold-tier prefix cache directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalCacheEntry {
    /// Directory name under the cold prefix-cache root (typically a 32-hex digest).
    pub id: String,
    /// Short display identifier (first 12 characters of `id`).
    pub short_id: String,
    /// Model identifier read from `scope.json`, or `"-"` for legacy directories.
    pub model: String,
    /// Count of `.rec` manifest files under `v1/`.
    pub entries: usize,
    /// Count of chunk files under `chunks/`.
    pub chunks: usize,
    /// Real on-disk bytes under `path`.
    pub size_bytes: u64,
    /// Most recent modification timestamp observed inside `path`.
    pub modified_at: Option<SystemTime>,
    /// Full path to this scoped cache directory.
    pub path: PathBuf,
}

/// Outcome returned by [`remove_prefix_caches_in`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CacheRemoveReport {
    pub removed_caches: usize,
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

/// Placeholder displayed when a checkpoint metadata field is unavailable.
const UNKNOWN_METADATA_FIELD: &str = "-";

fn dir_has_direct_gguf_files(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file()
            && p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    })
}

fn detect_gguf_bundled_dspark(
    model_dir: &Path,
    probe: &Path,
    hidden_size: usize,
    num_layers: usize,
) -> bool {
    blocks::gguf::discover_compatible_dspark(probe, hidden_size, num_layers)
        .ok()
        .is_some_and(|discovery| {
            matches!(
                discovery,
                blocks::gguf::DsparkDiscovery::Selected { path, .. }
                    if path.starts_with(model_dir)
            )
        })
}

fn detect_gguf_bundled_dfly(
    scope_dir: Option<&Path>,
    probe: &Path,
    cfg: &hy4_flash::Hy4Config,
) -> Option<PathBuf> {
    let (path, _) = crate::planner::discover_local_hy4_dfly_gguf(probe, &[], cfg)?;
    if scope_dir.is_none_or(|dir| path.starts_with(dir)) {
        Some(path)
    } else {
        None
    }
}

fn classify_bundled_speculator_dir(dir: &Path) -> &'static str {
    let dir_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if dir_name.contains("dfly") {
        return "bundled+dfly";
    }
    if dir_name.contains("dflash") {
        return "bundled+dflash2";
    }
    if let Ok(raw) = fs::read_to_string(dir.join("config.json")) {
        let lower = raw.to_ascii_lowercase();
        if lower.contains("dfly") {
            return "bundled+dfly";
        }
        if lower.contains("dflash") || lower.contains("target_layer_ids") {
            return "bundled+dflash2";
        }
    }
    "bundled"
}

fn detect_gguf_file_quant_label(file: &blocks::gguf::GgufFile) -> String {
    for tensor in &file.tensors {
        if tensor.ggml_type.is_quantized() {
            return tensor.ggml_type.name().to_ascii_uppercase();
        }
    }
    for tensor in &file.tensors {
        if matches!(
            tensor.ggml_type,
            blocks::gguf::GgmlType::Bf16 | blocks::gguf::GgmlType::F16
        ) {
            return tensor.ggml_type.name().to_ascii_uppercase();
        }
    }
    "GGUF".to_string()
}

fn detect_standalone_dspark_metadata(model_dir: &Path) -> Option<(String, String, String)> {
    let entries = fs::read_dir(model_dir).ok()?;
    let mut gguf_paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    gguf_paths.sort();

    let mut seen_blobs = HashSet::new();
    let mut drafter_meta: Option<(PathBuf, String)> = None;
    for path in gguf_paths {
        let dedup_key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen_blobs.insert(dedup_key) {
            continue;
        }
        if let Ok(meta) = blocks::gguf::inspect_dspark_gguf(&path) {
            if drafter_meta.is_some() {
                // Ambiguous standalone drafter directory: fail open like bundled discovery.
                return None;
            }
            drafter_meta = Some((path, meta.general_architecture));
        } else if let Ok(meta) = blocks::gguf::inspect_dfly_gguf(&path) {
            if drafter_meta.is_some() {
                return None;
            }
            drafter_meta = Some((path, meta.general_architecture));
        } else {
            // Directory also contains a non-drafter GGUF; let standard discovery handle it.
            return None;
        }
    }
    let (path, arch) = drafter_meta?;
    let quant = blocks::gguf::GgufFile::open(&path)
        .ok()
        .map(|file| detect_gguf_file_quant_label(&file))
        .unwrap_or_else(|| "GGUF".to_string());
    Some((arch, quant, "drafter".to_string()))
}

fn gguf_vision_contract(
    base_arch: &str,
    primary: &blocks::gguf::GgufFile,
) -> Option<(&'static str, usize)> {
    let read_dim = |key: &str| {
        primary
            .metadata(key)
            .and_then(blocks::gguf::GgufMetadataValue::as_u64_lossless)
            .and_then(|v| usize::try_from(v).ok())
    };
    match base_arch {
        deepseek_v4_flash::ARCHITECTURE => read_dim("deepseek41.embedding_length")
            .map(|h| (deepseek_v4_flash::VISION_PROJECTOR_TYPE, h)),
        qwen4::GGUF_ARCHITECTURE => {
            read_dim("qwen4exp.embedding_length").map(|h| (qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE, h))
        }
        hy4_flash::HY4_GGUF_ARCHITECTURE => read_dim("hy_v4_flash.embedding_length")
            .map(|h| (hy4_flash::HY4_MMPROJ_PROJECTOR_TYPE, h)),
        mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE => read_dim("nemochonk.embedding_length")
            .map(|h| (mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE, h)),
        muse_glimmer::GGUF_ARCHITECTURE => read_dim("muse-glimmer.embedding_length")
            .map(|h| (muse_glimmer::GGUF_VISION_PROJECTOR_TYPE, h)),
        _ => None,
    }
}

fn detect_gguf_vision_path(
    scope_dir: Option<&Path>,
    backbone_probe: &Path,
    base_arch: &str,
    primary: &blocks::gguf::GgufFile,
    explicit_mmproj: Option<&Path>,
) -> Option<PathBuf> {
    let (projector_type, hidden_size) = gguf_vision_contract(base_arch, primary)?;
    if let Some(explicit) = explicit_mmproj {
        if let Ok(meta) = blocks::gguf::inspect_mmproj_gguf(explicit) {
            if meta.projector_type == projector_type && meta.projection_dim == hidden_size {
                return Some(explicit.to_path_buf());
            }
        }
    }
    match blocks::gguf::discover_compatible_mmproj(backbone_probe, projector_type, hidden_size)
        .ok()?
    {
        blocks::gguf::MmprojDiscovery::Selected { path, .. } => {
            if scope_dir.is_none_or(|dir| path.starts_with(dir)) {
                Some(path)
            } else {
                None
            }
        }
        blocks::gguf::MmprojDiscovery::Disabled => None,
    }
}

fn parse_gguf_discovered_metadata(
    scope_dir: &Path,
    discovered: &blocks::gguf::DiscoveredGgufShards,
) -> Option<(String, String, String)> {
    let shards =
        blocks::gguf::GgufShardSet::open_explicit(&discovered.backbone_shards, &[]).ok()?;
    let primary = shards.primary();
    let base_arch = primary
        .metadata_str("general.architecture")
        .unwrap_or("gguf");
    let dsv4_cfg = if base_arch == deepseek_v4_flash::ARCHITECTURE {
        deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards).ok()
    } else {
        None
    };
    let hy4_cfg = if base_arch == hy4_flash::HY4_GGUF_ARCHITECTURE {
        hy4_flash::Hy4Config::from_gguf(&shards).ok()
    } else {
        None
    };
    let backbone_probe = discovered
        .backbone_shards
        .first()
        .map(PathBuf::as_path)
        .unwrap_or(scope_dir);
    let has_vision =
        detect_gguf_vision_path(Some(scope_dir), backbone_probe, base_arch, primary, None)
            .is_some();
    let arch = if has_vision {
        format!("{base_arch}+vision")
    } else {
        base_arch.to_string()
    };
    let quant = crate::planner::detect_gguf_quant_label(&shards);
    let speculator = if dsv4_cfg.as_ref().is_some_and(|cfg| {
        detect_gguf_bundled_dspark(scope_dir, backbone_probe, cfg.hidden_size, cfg.num_layers)
    }) {
        "bundled+dspark".to_string()
    } else if hy4_cfg
        .as_ref()
        .is_some_and(|cfg| detect_gguf_bundled_dfly(Some(scope_dir), backbone_probe, cfg).is_some())
    {
        "bundled+dfly".to_string()
    } else if let Some(found) = crate::planner::discover_local_bundled_speculator(scope_dir) {
        classify_bundled_speculator_dir(&found.dir).to_string()
    } else {
        UNKNOWN_METADATA_FIELD.to_string()
    };
    Some((arch, quant, speculator))
}

fn parse_gguf_multi_variant_metadata(
    scope_dir: &Path,
    probe_path: &Path,
) -> (String, String, String) {
    let first_file = blocks::gguf::GgufFile::open(probe_path).ok();
    let base_arch = first_file
        .as_ref()
        .and_then(|file| {
            file.metadata_str("general.architecture")
                .map(str::to_string)
        })
        .unwrap_or_else(|| "gguf".to_string());
    let has_vision = first_file.as_ref().is_some_and(|file| {
        detect_gguf_vision_path(Some(scope_dir), probe_path, &base_arch, file, None).is_some()
    });
    let arch = if has_vision {
        format!("{base_arch}+vision")
    } else {
        base_arch.clone()
    };
    let has_bundled_dspark = base_arch == deepseek_v4_flash::ARCHITECTURE
        && first_file.as_ref().is_some_and(|file| {
            let hidden_size = file
                .metadata_u32("deepseek41.embedding_length")
                .map(|v| v as usize);
            let num_layers = file
                .metadata_u32("deepseek41.block_count")
                .map(|v| v as usize);
            match (hidden_size, num_layers) {
                (Some(h), Some(l)) => detect_gguf_bundled_dspark(scope_dir, probe_path, h, l),
                _ => false,
            }
        });
    let has_bundled_dfly = base_arch == hy4_flash::HY4_GGUF_ARCHITECTURE
        && first_file.as_ref().is_some_and(|file| {
            hy4_flash::Hy4Config::from_gguf_file(file)
                .ok()
                .is_some_and(|cfg| {
                    detect_gguf_bundled_dfly(Some(scope_dir), probe_path, &cfg).is_some()
                })
        });
    let speculator = if has_bundled_dspark {
        "bundled+dspark".to_string()
    } else if has_bundled_dfly {
        "bundled+dfly".to_string()
    } else if let Some(found) = crate::planner::discover_local_bundled_speculator(scope_dir) {
        classify_bundled_speculator_dir(&found.dir).to_string()
    } else {
        UNKNOWN_METADATA_FIELD.to_string()
    };
    (arch, "multi-GGUF".to_string(), speculator)
}

fn parse_gguf_subdir_variants_metadata(model_dir: &Path) -> Option<(String, String, String)> {
    let entries = fs::read_dir(model_dir).ok()?;
    let mut subdirs: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
        })
        .collect();
    subdirs.sort();

    let mut single_variants: Vec<blocks::gguf::DiscoveredGgufShards> = Vec::new();
    let mut ambiguous_probe: Option<PathBuf> = None;
    for subdir in subdirs {
        match blocks::gguf::discover_gguf_shards(&subdir) {
            Ok(discovered) => single_variants.push(discovered),
            Err(blocks::gguf::GgufError::AmbiguousBackbone { candidates, .. }) => {
                if ambiguous_probe.is_none() {
                    ambiguous_probe = candidates.into_iter().next();
                }
            }
            Err(_) => {}
        }
    }

    if single_variants.len() == 1 && ambiguous_probe.is_none() {
        return parse_gguf_discovered_metadata(model_dir, &single_variants[0]);
    }
    let probe = single_variants
        .first()
        .and_then(|d| d.backbone_shards.first().cloned())
        .or(ambiguous_probe)?;
    Some(parse_gguf_multi_variant_metadata(model_dir, &probe))
}

fn parse_gguf_dir_metadata(model_dir: &Path) -> Option<(String, String, String)> {
    match blocks::gguf::discover_gguf_shards(model_dir) {
        Ok(discovered) => parse_gguf_discovered_metadata(model_dir, &discovered),
        Err(blocks::gguf::GgufError::AmbiguousBackbone { candidates, .. }) => {
            let probe = candidates
                .first()
                .map(PathBuf::as_path)
                .unwrap_or(model_dir);
            Some(parse_gguf_multi_variant_metadata(model_dir, probe))
        }
        Err(blocks::gguf::GgufError::NoBackboneFound { .. }) => {
            parse_gguf_subdir_variants_metadata(model_dir)
                .or_else(|| detect_standalone_dspark_metadata(model_dir))
        }
        Err(_) => detect_standalone_dspark_metadata(model_dir),
    }
}

fn parse_model_metadata(model_dir: &Path) -> (String, String, String) {
    let config_path = model_dir.join("config.json");
    let config_val: Option<Value> = fs::read_to_string(&config_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());

    if config_val.is_none() {
        if let Some(gguf_meta) = parse_gguf_dir_metadata(model_dir) {
            return gguf_meta;
        }
    }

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
                .unwrap_or(UNKNOWN_METADATA_FIELD);
            if val.get("vision_config").is_some()
                && !base.contains("vision")
                && base != UNKNOWN_METADATA_FIELD
            {
                format!("{base}+vision")
            } else {
                base.to_string()
            }
        })
        .unwrap_or_else(|| UNKNOWN_METADATA_FIELD.to_string());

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
        .unwrap_or_else(|| UNKNOWN_METADATA_FIELD.to_string());

    let is_drafter = architecture.to_ascii_lowercase().contains("dflash")
        || architecture.to_ascii_lowercase().contains("dfly")
        || config_val
            .as_ref()
            .and_then(|v| v.get("target_layer_ids"))
            .is_some();

    let speculator =
        if let Some(found) = crate::planner::discover_local_bundled_speculator(model_dir) {
            classify_bundled_speculator_dir(&found.dir).to_string()
        } else if engine::is_hy4_flash_directory(model_dir)
            && matches!(
                hy4_flash::discover_dfly2_dir(model_dir),
                hy4_flash::Dfly2Discovery::Found { .. }
            )
        {
            "bundled+dfly".to_string()
        } else if engine::is_clover_directory(model_dir) {
            "self-spec".to_string()
        } else if is_drafter {
            "drafter".to_string()
        } else {
            UNKNOWN_METADATA_FIELD.to_string()
        };

    (architecture, quantization, speculator)
}

/// Metadata summary for one downloaded local model directory (used by `genie model pull`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PulledModelSummary {
    pub architecture: String,
    pub quantization: String,
    pub speculator: String,
    pub size_bytes: u64,
    pub has_weights: bool,
}

fn add_unique_file_bytes(seen_files: &mut HashSet<(u64, u64)>, total: &mut u64, path: &Path) {
    if let Ok(meta) = fs::metadata(path) {
        if meta.is_file() && seen_files.insert((meta.dev(), meta.ino())) {
            *total = total.saturating_add(meta.len());
        }
    }
}

fn inspect_pulled_gguf_file(
    primary_path: &Path,
    extra_ple: Option<&Path>,
    extra_mmproj: Option<&Path>,
    extra_drafter: Option<&Path>,
) -> PulledModelSummary {
    let mut seen_files = HashSet::new();
    let mut size_bytes = 0u64;
    add_unique_file_bytes(&mut seen_files, &mut size_bytes, primary_path);
    if let Some(ple) = extra_ple {
        add_unique_file_bytes(&mut seen_files, &mut size_bytes, ple);
    }
    if let Some(mmproj) = extra_mmproj {
        add_unique_file_bytes(&mut seen_files, &mut size_bytes, mmproj);
    }
    if let Some(drafter) = extra_drafter {
        add_unique_file_bytes(&mut seen_files, &mut size_bytes, drafter);
    }

    if let Ok(meta) = blocks::gguf::inspect_dspark_gguf(primary_path) {
        let quant = blocks::gguf::GgufFile::open(primary_path)
            .ok()
            .map(|file| detect_gguf_file_quant_label(&file))
            .unwrap_or_else(|| "GGUF".to_string());
        return PulledModelSummary {
            architecture: meta.general_architecture,
            quantization: quant,
            speculator: "drafter".to_string(),
            size_bytes,
            has_weights: size_bytes > 0,
        };
    }
    if let Ok(meta) = blocks::gguf::inspect_dfly_gguf(primary_path) {
        let quant = blocks::gguf::GgufFile::open(primary_path)
            .ok()
            .map(|file| detect_gguf_file_quant_label(&file))
            .unwrap_or_else(|| "GGUF".to_string());
        return PulledModelSummary {
            architecture: meta.general_architecture,
            quantization: quant,
            speculator: "drafter".to_string(),
            size_bytes,
            has_weights: size_bytes > 0,
        };
    }

    let aux_slice: Vec<PathBuf> = extra_ple.map(Path::to_path_buf).into_iter().collect();
    if let Ok(discovered) =
        blocks::gguf::discover_gguf_shards_with_auxiliary(primary_path, &aux_slice)
    {
        for shard in &discovered.backbone_shards {
            add_unique_file_bytes(&mut seen_files, &mut size_bytes, shard);
        }
        let mut open_aux = aux_slice.clone();
        if let Some(ref ple) = discovered.ple_shard {
            add_unique_file_bytes(&mut seen_files, &mut size_bytes, ple);
            if !open_aux.contains(ple) {
                open_aux.push(ple.clone());
            }
        }
        if let Ok(shards) =
            blocks::gguf::GgufShardSet::open_explicit(&discovered.backbone_shards, &open_aux)
        {
            let primary = shards.primary();
            let base_arch = primary
                .metadata_str("general.architecture")
                .unwrap_or("gguf");
            // Bound mmproj parent fallback to the Hugging Face `snapshots/<rev>`
            // directory when `primary_path` lives in an HF cache so flat-repo pulls
            // cannot escape into sibling revisions while subdir-repo pulls still
            // find root-level `mmproj*.gguf` files under `snapshots/<rev>/`.
            let scope_dir = primary_path.ancestors().find(|ancestor| {
                ancestor
                    .parent()
                    .and_then(Path::file_name)
                    .and_then(|n| n.to_str())
                    == Some("snapshots")
            });
            let mmproj_path =
                detect_gguf_vision_path(scope_dir, primary_path, base_arch, primary, extra_mmproj);
            if let Some(ref mmproj) = mmproj_path {
                add_unique_file_bytes(&mut seen_files, &mut size_bytes, mmproj);
            }
            let arch = if mmproj_path.is_some() {
                format!("{base_arch}+vision")
            } else {
                base_arch.to_string()
            };
            let quant = crate::planner::detect_gguf_quant_label(&shards);
            let mut speculator = UNKNOWN_METADATA_FIELD.to_string();
            if base_arch == deepseek_v4_flash::ARCHITECTURE {
                if let Ok(cfg) = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards) {
                    if let Ok(blocks::gguf::DsparkDiscovery::Selected { path, .. }) =
                        blocks::gguf::discover_compatible_dspark(
                            primary_path,
                            cfg.hidden_size,
                            cfg.num_layers,
                        )
                    {
                        add_unique_file_bytes(&mut seen_files, &mut size_bytes, &path);
                        speculator = "bundled+dspark".to_string();
                    }
                }
            } else if base_arch == hy4_flash::HY4_GGUF_ARCHITECTURE {
                if let Ok(cfg) = hy4_flash::Hy4Config::from_gguf(&shards) {
                    if let Some(drafter) = extra_drafter {
                        if blocks::gguf::inspect_dfly_gguf(drafter).is_ok() {
                            speculator = "bundled+dfly".to_string();
                        }
                    } else if let Some(path) =
                        detect_gguf_bundled_dfly(scope_dir, primary_path, &cfg)
                    {
                        add_unique_file_bytes(&mut seen_files, &mut size_bytes, &path);
                        speculator = "bundled+dfly".to_string();
                    }
                }
            }
            return PulledModelSummary {
                architecture: arch,
                quantization: quant,
                speculator,
                size_bytes,
                has_weights: size_bytes > 0,
            };
        }
    }

    let (architecture, quantization) = blocks::gguf::GgufFile::open(primary_path)
        .ok()
        .map(|file| {
            let arch = file
                .metadata_str("general.architecture")
                .unwrap_or("gguf")
                .to_string();
            let quant = detect_gguf_file_quant_label(&file);
            (arch, quant)
        })
        .unwrap_or_else(|| {
            (
                UNKNOWN_METADATA_FIELD.to_string(),
                UNKNOWN_METADATA_FIELD.to_string(),
            )
        });
    PulledModelSummary {
        architecture,
        quantization,
        speculator: UNKNOWN_METADATA_FIELD.to_string(),
        size_bytes,
        has_weights: size_bytes > 0,
    }
}

/// Inspect a resolved local checkpoint path (directory or primary `.gguf` shard)
/// without opening any Metal device.
pub fn inspect_pulled_model_dir(model_path: &Path) -> PulledModelSummary {
    if model_path.is_file() {
        return inspect_pulled_gguf_file(model_path, None, None, None);
    }
    let (architecture, quantization, speculator) = parse_model_metadata(model_path);
    let size_bytes = dir_real_size_bytes(model_path, true);
    let has_weights = dir_contains_weight_files(model_path);
    PulledModelSummary {
        architecture,
        quantization,
        speculator,
        size_bytes,
        has_weights,
    }
}

/// Inspect a [`hub::ResolvedHfModel`] (SafeTensors directory or GGUF primary shard
/// plus optional PLE, `mmproj`, and drafter paths) without opening any Metal device.
pub fn inspect_pulled_resolved_model(resolved: &hub::ResolvedHfModel) -> PulledModelSummary {
    if resolved.primary_path.is_file() {
        return inspect_pulled_gguf_file(
            &resolved.primary_path,
            resolved.ple_path.as_deref(),
            resolved.mmproj_path.as_deref(),
            resolved.drafter_path.as_deref(),
        );
    }
    inspect_pulled_model_dir(&resolved.primary_path)
}

fn format_pulled_summary_parts(
    spec_label: &str,
    display_path: &Path,
    summary: PulledModelSummary,
) -> String {
    let mut details = vec![format_bytes(summary.size_bytes)];
    if summary.architecture != UNKNOWN_METADATA_FIELD {
        details.push(summary.architecture);
    }
    if summary.quantization != UNKNOWN_METADATA_FIELD {
        details.push(summary.quantization);
    }
    if summary.speculator != UNKNOWN_METADATA_FIELD {
        details.push(format!("spec={}", summary.speculator));
    }
    details.push(if summary.has_weights {
        "ready".to_string()
    } else {
        "no-weights".to_string()
    });
    format!(
        "genie: pulled {spec_label} ({})\n  path: {}",
        details.join(", "),
        display_path_tilde(display_path),
    )
}

/// Format a compact metadata line describing a pulled model or drafter snapshot
/// (supports both checkpoint directories and primary `.gguf` shard file paths).
#[allow(dead_code)]
pub fn format_pulled_model_summary(spec_label: &str, resolved_path: &Path) -> String {
    let summary = inspect_pulled_model_dir(resolved_path);
    format_pulled_summary_parts(spec_label, resolved_path, summary)
}

/// Format a compact metadata line describing a [`hub::ResolvedHfModel`] returned
/// by `genie model pull`, accounting for GGUF split shards, PLE, and `mmproj`.
pub fn format_pulled_resolved_model_summary(
    spec_label: &str,
    resolved: &hub::ResolvedHfModel,
) -> String {
    let summary = inspect_pulled_resolved_model(resolved);
    format_pulled_summary_parts(spec_label, &resolved.primary_path, summary)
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
                if owner_path.join("config.json").is_file()
                    || dir_has_direct_gguf_files(&owner_path)
                {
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

/// Host filesystem capacity snapshot derived from `df -kP`.
///
/// On APFS shared containers, `used_bytes` is derived as `total_bytes - avail_bytes`
/// so occupancy matches container-wide `Capacity%` (accounting for sibling System,
/// Preboot, Recovery, and VM volumes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSpace {
    pub used_bytes: u64,
    pub avail_bytes: u64,
    pub total_bytes: u64,
}

impl DiskSpace {
    /// Construct a capacity snapshot from available and total bytes, returning
    /// `None` when `total_bytes == 0`.
    pub const fn from_avail_total(avail_bytes: u64, total_bytes: u64) -> Option<Self> {
        if total_bytes == 0 {
            return None;
        }
        let clamped_avail = if avail_bytes > total_bytes {
            total_bytes
        } else {
            avail_bytes
        };
        Some(Self {
            used_bytes: total_bytes - clamped_avail,
            avail_bytes: clamped_avail,
            total_bytes,
        })
    }

    /// Whole-volume occupancy percentage in `[0.0, 100.0]`.
    pub fn used_percent(self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.used_bytes as f64 / self.total_bytes as f64 * 100.0).clamp(0.0, 100.0)
        }
    }
}

/// Parse `/bin/df -kP` stdout into a [`DiskSpace`] snapshot.
pub(crate) fn parse_df_k_output(stdout: &str) -> Option<DiskSpace> {
    let data_line = stdout.lines().nth(1)?;
    let cols: Vec<&str> = data_line.split_whitespace().collect();
    // POSIX `df -kP` emits: `<fs> <1024-blocks> <used> <avail> <capacity%> <mount>`.
    // Anchoring on the `<capacity%>` token tolerates spaces in both `<fs>` and `<mount>`.
    for cap_idx in 4..cols.len() {
        if !cols[cap_idx].ends_with('%') {
            continue;
        }
        let Ok(total_kib) = cols[cap_idx - 3].parse::<u64>() else {
            continue;
        };
        if cols[cap_idx - 2].parse::<u64>().is_err() {
            continue;
        }
        let Ok(avail_kib) = cols[cap_idx - 1].parse::<u64>() else {
            continue;
        };
        return DiskSpace::from_avail_total(
            avail_kib.saturating_mul(1024),
            total_kib.saturating_mul(1024),
        );
    }
    None
}

/// Query filesystem capacity for the volume hosting `path`.
pub(crate) fn query_disk_space(path: &Path) -> Option<DiskSpace> {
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
        .args(["-kP"])
        .arg(target)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_df_k_output(&String::from_utf8_lossy(&output.stdout))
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
    disk_space: Option<DiskSpace>,
    cols: usize,
    use_color: bool,
) -> String {
    let cols = cols.max(60);
    let total_bytes: u64 = entries.iter().map(|e| e.size_bytes).sum();
    let count_label = format!(
        "{} model{}, {}",
        entries.len(),
        if entries.len() == 1 { "" } else { "s" },
        format_bytes_compact(total_bytes),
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

    // Shared SSD whole-disk meter + local model footprint breakdown.
    let models_summary = if entries.is_empty() {
        "models empty".to_string()
    } else {
        format!("models {}", format_bytes_compact(total_bytes))
    };
    lines.push(format_ssd_meter_line(
        disk_space,
        &models_summary,
        None,
        cols,
        use_color,
    ));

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
            "  (no local models found — pull one with `genie model pull --model-hf <owner/repo>`)",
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
            "  Model cache: {}  •  Tip: `genie model rm <name>` to remove",
            if cache_labels.is_empty() {
                "-".to_string()
            } else {
                cache_labels.join(", ")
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

/// Error returned when looking up a local model entry by name or suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelLookupError {
    NotFound,
    Ambiguous(Vec<String>),
}

/// Resolve a user-provided model selector (exact `owner/repo`, case-insensitive match,
/// or unique repo-name suffix) against discovered local models.
pub fn resolve_model_entries<'a>(
    entries: &'a [LocalModelEntry],
    query: &str,
) -> Result<Vec<&'a LocalModelEntry>, ModelLookupError> {
    let q = query.trim();
    if q.is_empty() {
        return Err(ModelLookupError::NotFound);
    }

    let exact: Vec<&LocalModelEntry> = entries.iter().filter(|e| e.name == q).collect();
    if !exact.is_empty() {
        return Ok(exact);
    }

    let ci_exact: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| e.name.eq_ignore_ascii_case(q))
        .collect();
    if !ci_exact.is_empty() {
        let mut distinct: Vec<String> = ci_exact.iter().map(|e| e.name.clone()).collect();
        distinct.sort();
        distinct.dedup();
        if distinct.len() == 1 {
            return Ok(ci_exact);
        }
        return Err(ModelLookupError::Ambiguous(distinct));
    }

    let suffix: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| {
            e.name
                .rsplit('/')
                .next()
                .is_some_and(|repo| repo.eq_ignore_ascii_case(q))
        })
        .collect();
    if suffix.is_empty() {
        return Err(ModelLookupError::NotFound);
    }
    let mut distinct: Vec<String> = suffix.iter().map(|e| e.name.clone()).collect();
    distinct.sort();
    distinct.dedup();
    if distinct.len() == 1 {
        return Ok(suffix);
    }
    Err(ModelLookupError::Ambiguous(distinct))
}

#[derive(Debug, Clone)]
struct ModelTreeNode {
    name: String,
    is_dir: bool,
    size_bytes: u64,
    broken_symlink: bool,
    symlink_cycle: bool,
    children: Vec<ModelTreeNode>,
}

impl ModelTreeNode {
    fn counts(&self) -> (usize, usize) {
        let mut files = 0usize;
        let mut dirs = 0usize;
        for child in &self.children {
            if child.is_dir {
                dirs += 1;
                let (f, d) = child.counts();
                files += f;
                dirs += d;
            } else {
                files += 1;
            }
        }
        (files, dirs)
    }

    fn max_size_label_width(&self) -> usize {
        let mut w = self.size_label().chars().count();
        for child in &self.children {
            w = w.max(child.max_size_label_width());
        }
        w
    }

    fn size_label(&self) -> String {
        if self.broken_symlink {
            "broken".to_string()
        } else if self.symlink_cycle {
            "cycle".to_string()
        } else {
            format_bytes_compact(self.size_bytes)
        }
    }
}

fn build_model_tree_children(
    dir: &Path,
    ancestors: &mut HashSet<(u64, u64)>,
) -> Vec<ModelTreeNode> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut raw_entries: Vec<(String, PathBuf)> = read_dir
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            Some((name, e.path()))
        })
        .collect();
    raw_entries.sort_by(|(a, _), (b, _)| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });

    let mut children = Vec::with_capacity(raw_entries.len());
    for (name, path) in raw_entries {
        let Ok(lmeta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if lmeta.file_type().is_symlink() {
            match fs::metadata(&path) {
                Ok(meta) if meta.is_dir() => {
                    let key = (meta.dev(), meta.ino());
                    if ancestors.insert(key) {
                        let sub = build_model_tree_children(&path, ancestors);
                        ancestors.remove(&key);
                        let size_bytes = sub
                            .iter()
                            .fold(0u64, |acc, c| acc.saturating_add(c.size_bytes));
                        children.push(ModelTreeNode {
                            name,
                            is_dir: true,
                            size_bytes,
                            broken_symlink: false,
                            symlink_cycle: false,
                            children: sub,
                        });
                    } else {
                        children.push(ModelTreeNode {
                            name,
                            is_dir: true,
                            size_bytes: 0,
                            broken_symlink: false,
                            symlink_cycle: true,
                            children: Vec::new(),
                        });
                    }
                }
                Ok(meta) => {
                    children.push(ModelTreeNode {
                        name,
                        is_dir: false,
                        size_bytes: meta.len(),
                        broken_symlink: false,
                        symlink_cycle: false,
                        children: Vec::new(),
                    });
                }
                Err(_) => {
                    children.push(ModelTreeNode {
                        name,
                        is_dir: false,
                        size_bytes: 0,
                        broken_symlink: true,
                        symlink_cycle: false,
                        children: Vec::new(),
                    });
                }
            }
        } else if lmeta.is_dir() {
            let key = (lmeta.dev(), lmeta.ino());
            if ancestors.insert(key) {
                let sub = build_model_tree_children(&path, ancestors);
                ancestors.remove(&key);
                let size_bytes = sub
                    .iter()
                    .fold(0u64, |acc, c| acc.saturating_add(c.size_bytes));
                children.push(ModelTreeNode {
                    name,
                    is_dir: true,
                    size_bytes,
                    broken_symlink: false,
                    symlink_cycle: false,
                    children: sub,
                });
            }
        } else {
            children.push(ModelTreeNode {
                name,
                is_dir: false,
                size_bytes: lmeta.len(),
                broken_symlink: false,
                symlink_cycle: false,
                children: Vec::new(),
            });
        }
    }
    children
}

fn build_model_tree(root: &Path) -> ModelTreeNode {
    let mut ancestors = HashSet::new();
    if let Ok(meta) = fs::metadata(root) {
        ancestors.insert((meta.dev(), meta.ino()));
    }
    let children = build_model_tree_children(root, &mut ancestors);
    let size_bytes = children
        .iter()
        .fold(0u64, |acc, c| acc.saturating_add(c.size_bytes));
    ModelTreeNode {
        name: ".".to_string(),
        is_dir: true,
        size_bytes,
        broken_symlink: false,
        symlink_cycle: false,
        children,
    }
}

fn format_tree_size_bracket(node: &ModelTreeNode, size_w: usize, use_color: bool) -> String {
    let label = node.size_label();
    let padded = format!("[{:>size_w$}]", label);
    if !use_color {
        return padded;
    }
    if node.broken_symlink || node.symlink_cycle {
        format!("\x1b[33m{padded}\x1b[0m")
    } else {
        format!("\x1b[2m{padded}\x1b[0m")
    }
}

fn format_tree_node_name(node: &ModelTreeNode, use_color: bool) -> String {
    let display = if node.is_dir && node.name != "." {
        format!("{}/", node.name)
    } else {
        node.name.clone()
    };
    if !use_color {
        return display;
    }
    if node.broken_symlink || node.symlink_cycle {
        format!("\x1b[33m{display}\x1b[0m")
    } else if node.is_dir {
        format!("\x1b[1;36m{display}\x1b[0m")
    } else {
        display
    }
}

fn render_model_tree_children(
    children: &[ModelTreeNode],
    prefix: &str,
    size_w: usize,
    use_color: bool,
    lines: &mut Vec<String>,
) {
    let count = children.len();
    for (idx, child) in children.iter().enumerate() {
        let is_last = idx + 1 == count;
        let connector = if is_last { "└── " } else { "├── " };
        let branch = if use_color {
            format!("\x1b[2m{prefix}{connector}\x1b[0m")
        } else {
            format!("{prefix}{connector}")
        };
        let size_col = format_tree_size_bracket(child, size_w, use_color);
        let name_col = format_tree_node_name(child, use_color);
        lines.push(format!("  {branch}{size_col}  {name_col}"));
        if child.is_dir && !child.children.is_empty() {
            let next_prefix = if is_last {
                format!("{prefix}    ")
            } else {
                format!("{prefix}│   ")
            };
            render_model_tree_children(&child.children, &next_prefix, size_w, use_color, lines);
        }
    }
}

/// Render a `tree -h`-style file hierarchy for one cached model entry, following
/// Hugging Face Hub blob symlinks to report real on-disk file and directory sizes.
pub fn format_model_tree(entry: &LocalModelEntry, use_color: bool) -> String {
    let tree = build_model_tree(&entry.path);
    let size_w = tree.max_size_label_width().max(6);
    let (file_count, dir_count) = tree.counts();

    let mut header_parts = vec![entry.name.clone()];
    if entry.architecture != UNKNOWN_METADATA_FIELD {
        header_parts.push(entry.architecture.clone());
    }
    if entry.quantization != UNKNOWN_METADATA_FIELD {
        header_parts.push(entry.quantization.clone());
    }
    if entry.speculator != UNKNOWN_METADATA_FIELD {
        header_parts.push(format!("spec={}", entry.speculator));
    }
    header_parts.push(format_bytes_compact(entry.size_bytes));
    let header = header_parts.join("  •  ");

    let state = if entry.complete { "ready" } else { "partial" };
    let path_line = format!(
        "  Path: {}  ({}, {})",
        display_path_tilde(&entry.path),
        entry.source.as_str(),
        state
    );

    let mut lines = Vec::new();
    if use_color {
        lines.push(format!("\x1b[1m{header}\x1b[0m"));
        lines.push(format!("\x1b[2m{path_line}\x1b[0m"));
    } else {
        lines.push(header);
        lines.push(path_line);
    }
    lines.push(String::new());

    let root_size = format_tree_size_bracket(&tree, size_w, use_color);
    let root_name = format_tree_node_name(&tree, use_color);
    lines.push(format!("  {root_size}  {root_name}"));
    render_model_tree_children(&tree.children, "", size_w, use_color, &mut lines);

    lines.push(String::new());
    let summary = format!(
        "  {} file{}, {} director{}, {} total",
        file_count,
        if file_count == 1 { "" } else { "s" },
        dir_count,
        if dir_count == 1 { "y" } else { "ies" },
        format_bytes_compact(tree.size_bytes),
    );
    if use_color {
        lines.push(format!("\x1b[2m{summary}\x1b[0m"));
    } else {
        lines.push(summary);
    }

    lines.join("\n")
}

/// Inspect one local cached model by name (or unique repo suffix) and render a
/// `tree -h`-style file hierarchy.
pub fn run_show_tree(query: &str) -> Result<String, ModelLookupError> {
    let hf_hub = hub::resolve_hf_hub_cache_dir();
    let genie_models = resolve_genie_cache_root().map(|root| root.join("models"));
    let entries = list_local_models_in(hf_hub.as_deref(), genie_models.as_deref());
    let matched = resolve_model_entries(&entries, query)?;
    let use_color = should_use_color(std::io::stdout().is_terminal());
    let sections: Vec<String> = matched
        .into_iter()
        .map(|entry| format_model_tree(entry, use_color))
        .collect();
    Ok(sections.join("\n\n"))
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
) -> Result<ModelRemoveReport, String> {
    remove_local_models_in(hf_hub_cache, genie_models_dir, &[entry])
}

/// Remove one or more locally cached models in a batch, pruning unreferenced shared
/// HF blobs once after all selected directories are removed.
pub fn remove_local_models_in(
    hf_hub_cache: Option<&Path>,
    genie_models_dir: Option<&Path>,
    entries: &[&LocalModelEntry],
) -> Result<ModelRemoveReport, String> {
    let mut report = ModelRemoveReport::default();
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

fn read_cache_scope_model(dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(dir.join(engine::COLD_SCOPE_METADATA_FILENAME)).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn inspect_scoped_cache_dir(id: String, path: PathBuf) -> LocalCacheEntry {
    let short_id = if id.len() > 12 {
        id[..12].to_string()
    } else {
        id.clone()
    };
    let model = read_cache_scope_model(&path).unwrap_or_else(|| "-".to_string());
    let mut entries = 0usize;
    let mut chunks = 0usize;
    let mut modified_at = fs::metadata(&path).ok().and_then(|m| m.modified().ok());
    let mut stack = vec![path.clone()];
    let mut visited_dirs = HashSet::new();
    if let Ok(meta) = fs::metadata(&path) {
        visited_dirs.insert((meta.dev(), meta.ino()));
    }
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for item in rd.flatten() {
            let p = item.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if let Ok(mtime) = meta.modified() {
                modified_at = Some(match modified_at {
                    Some(prev) => prev.max(mtime),
                    None => mtime,
                });
            }
            if meta.is_dir() {
                if visited_dirs.insert((meta.dev(), meta.ino())) {
                    stack.push(p);
                }
            } else if meta.is_file() {
                let in_chunks = p
                    .parent()
                    .and_then(|parent| parent.file_name())
                    .and_then(|n| n.to_str())
                    == Some("chunks");
                if in_chunks {
                    chunks += 1;
                } else if p.extension().and_then(|e| e.to_str()) == Some("rec") {
                    entries += 1;
                }
            }
        }
    }
    let size_bytes = dir_real_size_bytes(&path, false);
    LocalCacheEntry {
        id,
        short_id,
        model,
        entries,
        chunks,
        size_bytes,
        modified_at,
        path,
    }
}

/// Discover scoped prefix cache directories under `cold_root`, sorted by size descending.
pub fn list_prefix_caches_in(cold_root: &Path) -> Vec<LocalCacheEntry> {
    if !cold_root.is_dir() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    let Ok(rd) = fs::read_dir(cold_root) else {
        return entries;
    };
    let mut has_direct_layout = false;
    for item in rd.flatten() {
        let path = item.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if !path.is_dir() {
            continue;
        }
        if matches!(name, "v1" | "chunks") {
            has_direct_layout = true;
            continue;
        }
        entries.push(inspect_scoped_cache_dir(name.to_string(), path));
    }
    if entries.is_empty() && has_direct_layout {
        entries.push(inspect_scoped_cache_dir(
            "default".to_string(),
            cold_root.to_path_buf(),
        ));
    }
    entries.sort_by(|a, b| {
        b.size_bytes
            .cmp(&a.size_bytes)
            .then_with(|| a.id.cmp(&b.id))
    });
    entries
}

/// Resolve one or more user queries (`<id>`, unique `<id>` prefix, or unique `<model>` label)
/// against discovered prefix caches.
pub fn resolve_cache_targets<'a>(
    entries: &'a [LocalCacheEntry],
    queries: &[String],
) -> Result<Vec<&'a LocalCacheEntry>, String> {
    let mut selected: Vec<&'a LocalCacheEntry> = Vec::with_capacity(queries.len());
    let mut seen_ids: HashSet<&str> = HashSet::new();

    for raw in queries {
        let q = raw.trim();
        let q_lower = q.to_ascii_lowercase();
        let exact: Vec<&LocalCacheEntry> = entries
            .iter()
            .filter(|e| e.id.eq_ignore_ascii_case(q) || e.short_id.eq_ignore_ascii_case(q))
            .collect();
        let matched = if exact.len() == 1 {
            exact[0]
        } else {
            let prefix_matches: Vec<&LocalCacheEntry> = entries
                .iter()
                .filter(|e| e.id.to_ascii_lowercase().starts_with(&q_lower))
                .collect();
            if prefix_matches.len() == 1 {
                prefix_matches[0]
            } else if prefix_matches.len() > 1 {
                let ids = prefix_matches
                    .iter()
                    .map(|e| e.short_id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "prefix cache selector '{q}' is ambiguous (matches: {ids}); specify a longer ID prefix"
                ));
            } else {
                let model_matches: Vec<&LocalCacheEntry> = entries
                    .iter()
                    .filter(|e| e.model != "-" && e.model.eq_ignore_ascii_case(q))
                    .collect();
                if model_matches.len() == 1 {
                    model_matches[0]
                } else if model_matches.len() > 1 {
                    let ids = model_matches
                        .iter()
                        .map(|e| e.short_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(format!(
                        "model '{q}' has multiple prefix caches ({ids}); specify an ID from `genie cache ls`"
                    ));
                } else {
                    return Err(format!(
                        "prefix cache '{q}' not found (run `genie cache ls` to view caches)"
                    ));
                }
            }
        };
        if seen_ids.insert(matched.id.as_str()) {
            selected.push(matched);
        }
    }
    Ok(selected)
}

/// Remove selected prefix cache directories (or all caches under `cold_root`).
pub fn remove_prefix_caches_in(
    cold_root: &Path,
    targets: &[&LocalCacheEntry],
    remove_all: bool,
) -> Result<CacheRemoveReport, String> {
    let mut report = CacheRemoveReport::default();
    let canonical_root = fs::canonicalize(cold_root).ok();

    for entry in targets {
        if !entry.path.exists() {
            continue;
        }
        let is_root = entry.path == cold_root
            || canonical_root
                .as_ref()
                .zip(fs::canonicalize(&entry.path).ok())
                .is_some_and(|(r, p)| r == &p);
        if !is_root {
            if let (Some(ref r), Ok(p)) = (&canonical_root, fs::canonicalize(&entry.path)) {
                if !p.starts_with(r) {
                    return Err(format!(
                        "refusing to remove cache '{}' outside root '{}'",
                        entry.path.display(),
                        cold_root.display()
                    ));
                }
            }
        }
        let bytes = dir_real_size_bytes(&entry.path, false);
        fs::remove_dir_all(&entry.path).map_err(|err| {
            format!(
                "failed to remove prefix cache '{}' ({}): {err}",
                entry.short_id,
                entry.path.display()
            )
        })?;
        report.removed_caches += 1;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
    }

    if remove_all && cold_root.is_dir() {
        for stray in ["v1", "chunks"] {
            let p = cold_root.join(stray);
            if p.is_dir() {
                let bytes = dir_real_size_bytes(&p, false);
                fs::remove_dir_all(&p).map_err(|err| {
                    format!(
                        "failed to remove prefix cache directory '{}': {err}",
                        p.display()
                    )
                })?;
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(bytes);
            }
        }
    }

    Ok(report)
}

fn format_relative_age(modified_at: Option<SystemTime>, now: SystemTime) -> String {
    let Some(ts) = modified_at else {
        return "-".to_string();
    };
    let secs = now.duration_since(ts).map(|d| d.as_secs()).unwrap_or(0);
    if secs < 60 {
        format!("{secs}s ago")
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

const CACHE_TABLE_GAP: usize = 2;
const MIN_CACHE_ID_WIDTH: usize = 12;
const MIN_CACHE_MODEL_WIDTH: usize = 8;
const CACHE_ENTRIES_COL_WIDTH: usize = 7;
const CACHE_CHUNKS_COL_WIDTH: usize = 6;
const CACHE_SIZE_COL_WIDTH: usize = 7;
const CACHE_UPDATED_COL_WIDTH: usize = 8;

fn natural_caches_table_width(entries: &[LocalCacheEntry]) -> usize {
    let id_w = entries
        .iter()
        .map(|e| e.short_id.len())
        .max()
        .unwrap_or(MIN_CACHE_ID_WIDTH)
        .max(MIN_CACHE_ID_WIDTH);
    let model_w = entries
        .iter()
        .map(|e| e.model.chars().count())
        .max()
        .unwrap_or(MIN_CACHE_MODEL_WIDTH)
        .max("MODEL".len());
    CACHE_TABLE_GAP
        + id_w
        + CACHE_TABLE_GAP
        + model_w
        + CACHE_TABLE_GAP
        + CACHE_ENTRIES_COL_WIDTH
        + CACHE_TABLE_GAP
        + CACHE_CHUNKS_COL_WIDTH
        + CACHE_TABLE_GAP
        + CACHE_SIZE_COL_WIDTH
        + CACHE_TABLE_GAP
        + CACHE_UPDATED_COL_WIDTH
}

/// Format the terminal-width-adaptive `genie cache ls` inventory report.
pub fn format_caches_report(
    entries: &[LocalCacheEntry],
    cold_root: &Path,
    disk_space: Option<DiskSpace>,
    cols: usize,
    use_color: bool,
    watch_footer: Option<&str>,
) -> String {
    let cols = cols.max(60);
    let total_bytes: u64 = entries.iter().map(|e| e.size_bytes).sum();
    let count_label = format!(
        "{} cache{}, {}",
        entries.len(),
        if entries.len() == 1 { "" } else { "s" },
        format_bytes_compact(total_bytes),
    );
    let clock = current_hms_local();
    let banner = truncate_ellipsis(
        &format!("Genie Prefix Cache  •  {count_label}  [{clock}]"),
        cols,
    );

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

    // Shared SSD whole-disk meter + prefix-cache breakdown (matches `genie ps`).
    let total_entries: usize = entries.iter().map(|e| e.entries).sum();
    let total_chunks: usize = entries.iter().map(|e| e.chunks).sum();
    let cache_summary = if entries.is_empty() {
        "cache empty".to_string()
    } else if total_chunks > 0 || total_entries > 0 {
        format!(
            "cache {}, {} entries, {} chunks",
            format_bytes_compact(total_bytes),
            total_entries,
            total_chunks,
        )
    } else {
        format!("cache {}", format_bytes_compact(total_bytes))
    };
    lines.push(format_ssd_meter_line(
        disk_space,
        &cache_summary,
        None,
        cols,
        use_color,
    ));

    lines.push(String::new());

    let id_w = entries
        .iter()
        .map(|e| e.short_id.len())
        .max()
        .unwrap_or(MIN_CACHE_ID_WIDTH)
        .max(MIN_CACHE_ID_WIDTH);
    let show_updated = cols >= 72;
    let fixed = CACHE_TABLE_GAP
        + id_w
        + CACHE_TABLE_GAP
        + CACHE_TABLE_GAP
        + CACHE_ENTRIES_COL_WIDTH
        + CACHE_TABLE_GAP
        + CACHE_CHUNKS_COL_WIDTH
        + CACHE_TABLE_GAP
        + CACHE_SIZE_COL_WIDTH
        + if show_updated {
            CACHE_TABLE_GAP + CACHE_UPDATED_COL_WIDTH
        } else {
            0
        };
    let model_w = cols.saturating_sub(fixed).max(MIN_CACHE_MODEL_WIDTH);

    let mut header = format!(
        "  {:<id_w$}  {:<model_w$}  {:>CACHE_ENTRIES_COL_WIDTH$}  {:>CACHE_CHUNKS_COL_WIDTH$}  {:>CACHE_SIZE_COL_WIDTH$}",
        "ID", "MODEL", "ENTRIES", "CHUNKS", "SIZE"
    );
    if show_updated {
        header.push_str(&format!("  {:>CACHE_UPDATED_COL_WIDTH$}", "UPDATED"));
    }
    let header = truncate_ellipsis(&header, cols);
    if use_color {
        lines.push(format!("\x1b[7;1m{header:<cols$}\x1b[0m"));
    } else {
        lines.push(header);
    }

    let now = SystemTime::now();
    if entries.is_empty() {
        let empty = truncate_ellipsis(
            "  (no prefix caches found — created automatically when `genie serve` runs)",
            cols,
        );
        if use_color {
            lines.push(format!("\x1b[2m{empty}\x1b[0m"));
        } else {
            lines.push(empty);
        }
    } else {
        for entry in entries {
            let model_cell = truncate_ellipsis(&entry.model, model_w);
            let mut row = format!(
                "  {:<id_w$}  {:<model_w$}  {:>CACHE_ENTRIES_COL_WIDTH$}  {:>CACHE_CHUNKS_COL_WIDTH$}  {:>CACHE_SIZE_COL_WIDTH$}",
                entry.short_id,
                model_cell,
                entry.entries,
                entry.chunks,
                format_bytes_compact(entry.size_bytes),
            );
            if show_updated {
                row.push_str(&format!(
                    "  {:>CACHE_UPDATED_COL_WIDTH$}",
                    format_relative_age(entry.modified_at, now)
                ));
            }
            lines.push(truncate_ellipsis(&row, cols));
        }
    }

    lines.push(String::new());
    let footer_hint = watch_footer.unwrap_or("Tip: `genie cache ls -w` for live refresh");
    let footer = truncate_ellipsis(
        &format!(
            "  Prefix cache: {}  •  {footer_hint}",
            display_path_tilde(cold_root)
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

/// Run `genie cache ls` once or continuously when `watch` is set.
pub fn run_cache_list(cold_root: &Path, watch: bool, interval: Duration) -> Result<(), String> {
    if !watch {
        let entries = list_prefix_caches_in(cold_root);
        let disk_space = query_disk_space(cold_root);
        let cols = terminal_width_opt()
            .unwrap_or_else(|| natural_caches_table_width(&entries).max(DEFAULT_TERMINAL_COLS));
        let use_color = should_use_color(std::io::stdout().is_terminal());
        println!(
            "{}",
            format_caches_report(&entries, cold_root, disk_space, cols, use_color, None)
        );
        return Ok(());
    }

    run_watch_loop(interval, |use_color, footer| {
        let entries = list_prefix_caches_in(cold_root);
        let disk_space = query_disk_space(cold_root);
        let cols = terminal_width_opt()
            .unwrap_or_else(|| natural_caches_table_width(&entries).max(DEFAULT_TERMINAL_COLS));
        Ok(format_caches_report(
            &entries,
            cold_root,
            disk_space,
            cols,
            use_color,
            Some(footer),
        ))
    })
}

/// Interactive confirmation prompt for `genie cache rm`.
///
/// Defaults to **No** unless the user explicitly types `y` or `yes`.
pub fn confirm_cache_removal<R: BufRead, W: Write>(
    entries: &[&LocalCacheEntry],
    reader: &mut R,
    writer: &mut W,
) -> Result<bool, String> {
    let total_bytes: u64 = entries.iter().map(|e| e.size_bytes).sum();
    if entries.len() == 1 {
        let e = entries[0];
        writeln!(
            writer,
            "Remove prefix cache '{}' (model={}, {})?",
            e.short_id,
            e.model,
            format_bytes(e.size_bytes)
        )
        .map_err(|err| format!("failed to write confirmation prompt: {err}"))?;
    } else {
        writeln!(
            writer,
            "Remove {} prefix caches (total {}):",
            entries.len(),
            format_bytes(total_bytes)
        )
        .map_err(|err| format!("failed to write confirmation prompt: {err}"))?;
        for e in entries {
            writeln!(
                writer,
                "  - {} (model={}, {})",
                e.short_id,
                e.model,
                format_bytes(e.size_bytes)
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
        let spec_blob = blobs.join("specbeef");
        fs::write(&spec_blob, vec![1u8; 4096]).unwrap();
        symlink(
            &spec_blob,
            snap.join("speculator").join("model.safetensors"),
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
        assert_eq!(entries[0].speculator, "bundled+dflash2");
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
            DiskSpace::from_avail_total(500 * 1024 * 1024, 600 * 1024 * 1024),
            110,
            false,
        );
        assert!(table_wide.contains("Genie Models"));
        assert!(table_wide.contains("SSD  ["));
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
            DiskSpace::from_avail_total(500 * 1024 * 1024, 600 * 1024 * 1024),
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
    fn list_resolve_and_remove_prefix_caches_handles_single_and_all() {
        let root = temp_dir("prefix-cache-mgr");
        let dir_a = root.join("55f5d8360430d7f39d0a9f34d5245553");
        let dir_b = root.join("d9ffe00649f10d90716eb6d44d96c5e5");
        fs::create_dir_all(dir_a.join("v1").join("bucket1")).unwrap();
        fs::create_dir_all(dir_b.join("v1").join("bucket1")).unwrap();
        fs::create_dir_all(dir_b.join("chunks")).unwrap();
        fs::write(
            dir_a.join(engine::COLD_SCOPE_METADATA_FILENAME),
            r#"{"model":"inkling2_loop"}"#,
        )
        .unwrap();
        fs::write(
            dir_b.join(engine::COLD_SCOPE_METADATA_FILENAME),
            r#"{"model":"qwen4_moe"}"#,
        )
        .unwrap();
        fs::write(dir_a.join("v1/bucket1/2048.rec"), vec![1u8; 256]).unwrap();
        fs::write(dir_a.join("v1/bucket1/2048.pay"), vec![2u8; 4096]).unwrap();
        fs::write(dir_b.join("v1/bucket1/4096.rec"), vec![3u8; 256]).unwrap();
        fs::write(dir_b.join("chunks/chunk0"), vec![4u8; 8192]).unwrap();

        let caches = list_prefix_caches_in(&root);
        assert_eq!(caches.len(), 2);
        // Sorted largest first -> dir_b (8192+256) then dir_a (4096+256).
        assert_eq!(caches[0].short_id, "d9ffe00649f1");
        assert_eq!(caches[0].model, "qwen4_moe");
        assert_eq!(caches[0].entries, 1);
        assert_eq!(caches[0].chunks, 1);
        assert_eq!(caches[1].short_id, "55f5d8360430");
        assert_eq!(caches[1].model, "inkling2_loop");
        assert_eq!(caches[1].entries, 1);
        assert_eq!(caches[1].chunks, 0);

        let rendered = format_caches_report(
            &caches,
            &root,
            DiskSpace::from_avail_total(900, 1000),
            100,
            false,
            None,
        );
        assert!(rendered.contains("d9ffe00649f1"));
        assert!(rendered.contains("qwen4_moe"));
        assert!(rendered.contains("55f5d8360430"));
        assert!(rendered.contains("inkling2_loop"));
        let watched = format_caches_report(
            &caches,
            Path::new("/tmp/prefix-cache"),
            DiskSpace::from_avail_total(900, 1000),
            100,
            false,
            Some("Refreshing every 1s (Ctrl-C to quit)"),
        );
        assert!(watched.contains("Refreshing every 1s (Ctrl-C to quit)"));

        // Resolve by unique short ID prefix and remove only dir_a.
        let targets = resolve_cache_targets(&caches, &["55f5".to_string()]).unwrap();
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].id, "55f5d8360430d7f39d0a9f34d5245553");
        let rm_one = remove_prefix_caches_in(&root, &targets, false).unwrap();
        assert_eq!(rm_one.removed_caches, 1);
        assert!(!dir_a.exists());
        assert!(dir_b.exists());

        // Resolve by model name and remove remaining cache via --all path.
        let remaining = list_prefix_caches_in(&root);
        assert_eq!(remaining.len(), 1);
        let by_model = resolve_cache_targets(&remaining, &["qwen4_moe".to_string()]).unwrap();
        assert_eq!(by_model[0].short_id, "d9ffe00649f1");
        let rm_all = remove_prefix_caches_in(&root, &by_model, true).unwrap();
        assert_eq!(rm_all.removed_caches, 1);
        assert!(!dir_b.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn confirm_cache_removal_requires_explicit_yes() {
        let entry = LocalCacheEntry {
            id: "55f5d8360430d7f39d0a9f34d5245553".to_string(),
            short_id: "55f5d8360430".to_string(),
            model: "inkling2_loop".to_string(),
            entries: 2,
            chunks: 0,
            size_bytes: 2 * 1024 * 1024,
            modified_at: None,
            path: PathBuf::from("/tmp/55f5d8360430d7f39d0a9f34d5245553"),
        };
        let mut out = Vec::new();
        assert!(
            !confirm_cache_removal(&[&entry], &mut std::io::Cursor::new(b"\n"), &mut out).unwrap()
        );
        assert!(
            confirm_cache_removal(&[&entry], &mut std::io::Cursor::new(b"yes\n"), &mut out)
                .unwrap()
        );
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

    #[test]
    fn list_local_models_detects_dflash2_and_skips_weightless_speculator() {
        let root = temp_dir("dflash2-meta");
        let genie_models = root.join("genie-models");

        // 1. Model with weightless `speculator/` (0-byte safetensors) and no `dflash2/` -> `-`.
        let weightless = genie_models.join("Blackfrost-AI").join("Weightless-Spec");
        fs::create_dir_all(weightless.join("speculator")).unwrap();
        fs::write(
            weightless.join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        fs::write(weightless.join("model.safetensors"), vec![1u8; 1024]).unwrap();
        fs::write(
            weightless.join("speculator").join("config.json"),
            r#"{"model_type":"qwen3"}"#,
        )
        .unwrap();
        fs::write(weightless.join("speculator").join("model.safetensors"), b"").unwrap();

        // 2. Model with `dflash2/` containing config.json + non-empty weights -> `bundled`.
        let with_dflash2 = genie_models.join("Blackfrost-AI").join("Cyber-Frost-35B");
        fs::create_dir_all(with_dflash2.join("dflash2")).unwrap();
        fs::write(
            with_dflash2.join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        fs::write(with_dflash2.join("model.safetensors"), vec![1u8; 2048]).unwrap();
        fs::write(
            with_dflash2.join("dflash2").join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"]}"#,
        )
        .unwrap();
        fs::write(
            with_dflash2.join("dflash2").join("model.safetensors"),
            vec![2u8; 4096],
        )
        .unwrap();

        let entries = list_local_models_in(None, Some(&genie_models));
        let wl = entries
            .iter()
            .find(|e| e.name == "Blackfrost-AI/Weightless-Spec")
            .expect("weightless entry");
        assert_eq!(wl.speculator, "-");

        let cf = entries
            .iter()
            .find(|e| e.name == "Blackfrost-AI/Cyber-Frost-35B")
            .expect("cyber-frost entry");
        assert_eq!(cf.speculator, "bundled+dflash2");

        let summary = format_pulled_model_summary("Blackfrost-AI/Cyber-Frost-35B", &with_dflash2);
        assert!(summary.contains("genie: pulled Blackfrost-AI/Cyber-Frost-35B"));
        assert!(summary.contains("qwen4_moe"));
        assert!(summary.contains("spec=bundled+dflash2"));
        assert!(summary.contains("ready"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn list_local_models_detects_gguf_metadata_without_config_json() {
        let root = temp_dir("gguf-meta");
        let genie_models = root.join("genie-models");
        let dsv4_dir = genie_models.join("DeepSeek-V4.1-IQ1_M");
        fs::create_dir_all(&dsv4_dir).unwrap();
        crate::planner::tests::gguf_test_fixtures::write_single_backbone(
            &dsv4_dir.join("DeepSeek-V4.1-IQ1_M.gguf"),
            crate::planner::tests::gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );

        let entries = list_local_models_in(None, Some(&genie_models));
        let entry = entries
            .iter()
            .find(|e| e.name == "DeepSeek-V4.1-IQ1_M")
            .expect("GGUF entry must be listed without config.json");
        assert_eq!(entry.architecture, "deepseek41");
        assert_eq!(entry.quantization, "IQ1_M");
        assert_eq!(entry.speculator, "-");
        assert!(entry.complete);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn list_local_models_detects_gguf_bundled_dspark_and_rejects_invalid_or_external() {
        use crate::planner::tests::gguf_test_fixtures;

        let root = temp_dir("gguf-dspark-meta");
        let genie_models = root.join("genie-models");
        let org_dir = genie_models.join("ISTA-DASLab");
        fs::create_dir_all(&org_dir).unwrap();

        // 1. Compatible bundled DSpark sidecar inside the model directory -> `bundled`.
        let bundled_dir = org_dir.join("DeepSeek-With-DSpark");
        fs::create_dir_all(&bundled_dir).unwrap();
        gguf_test_fixtures::write_single_backbone(
            &bundled_dir.join("DeepSeek-V4.1-IQ1_M.gguf"),
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        gguf_test_fixtures::write_dspark(
            &bundled_dir.join("dspark-DeepSeek-V4.1-MXFP4.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );

        // 2. Incompatible DSpark sidecar (wrong embedding_length) -> `-`.
        let mismatch_dir = org_dir.join("DeepSeek-Wrong-DSpark");
        fs::create_dir_all(&mismatch_dir).unwrap();
        gguf_test_fixtures::write_single_backbone(
            &mismatch_dir.join("DeepSeek-V4.1-IQ1_M.gguf"),
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        gguf_test_fixtures::write_dspark(
            &mismatch_dir.join("dspark-wrong-dim.gguf"),
            512,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );

        // 3. Ambiguous pair of compatible DSpark sidecars inside one dir -> `-` (fail-open).
        let ambiguous_dir = org_dir.join("DeepSeek-Two-DSparks");
        fs::create_dir_all(&ambiguous_dir).unwrap();
        gguf_test_fixtures::write_single_backbone(
            &ambiguous_dir.join("DeepSeek-V4.1-IQ1_M.gguf"),
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        gguf_test_fixtures::write_dspark(
            &ambiguous_dir.join("dspark-a.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );
        gguf_test_fixtures::write_dspark(
            &ambiguous_dir.join("dspark-b.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_BF16,
        );

        // 4. Standalone DSpark GGUF directory (no backbone) -> arch `dflash`, quant `MXFP4`, spec `drafter`.
        let standalone_dir = org_dir.join("DSpark-Only");
        fs::create_dir_all(&standalone_dir).unwrap();
        gguf_test_fixtures::write_dspark(
            &standalone_dir.join("dspark-DeepSeek-V4.1-MXFP4.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );

        // 4b. Ambiguous standalone directory with two distinct DSpark GGUFs -> fails open to `-`.
        let standalone_ambiguous_dir = org_dir.join("DSpark-Only-Ambiguous");
        fs::create_dir_all(&standalone_ambiguous_dir).unwrap();
        gguf_test_fixtures::write_dspark(
            &standalone_ambiguous_dir.join("dspark-a-MXFP4.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );
        gguf_test_fixtures::write_dspark(
            &standalone_ambiguous_dir.join("dspark-b-BF16.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_BF16,
        );

        // 5. Model without local DSpark must NOT inherit a loose DSpark placed in its parent directory.
        let external_parent_root = temp_dir("gguf-dspark-parent-boundary");
        let parent_models = external_parent_root.join("genie-models");
        let isolated_dir = parent_models.join("DeepSeek-No-Local-DSpark");
        fs::create_dir_all(&isolated_dir).unwrap();
        gguf_test_fixtures::write_single_backbone(
            &isolated_dir.join("DeepSeek-V4.1-IQ1_M.gguf"),
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        gguf_test_fixtures::write_dspark(
            &parent_models.join("dspark-loose-in-parent.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );

        // 6. Multi-GGUF directory (two competing backbones) with a compatible DSpark -> `multi-GGUF` + `bundled`.
        let multi_dir = org_dir.join("DeepSeek-Multi-GGUF-With-DSpark");
        fs::create_dir_all(&multi_dir).unwrap();
        gguf_test_fixtures::write_single_backbone(
            &multi_dir.join("DeepSeek-V4.1-IQ1_M.gguf"),
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        gguf_test_fixtures::write_single_backbone(
            &multi_dir.join("DeepSeek-V4.1-IQ2_XXS.gguf"),
            gguf_test_fixtures::GGML_TYPE_IQ2_XXS,
        );
        gguf_test_fixtures::write_dspark(
            &multi_dir.join("dspark-DeepSeek-V4.1-MXFP4.gguf"),
            256,
            &[3, 4, 5],
            gguf_test_fixtures::GGML_TYPE_MXFP4,
        );

        let entries = list_local_models_in(None, Some(&genie_models));

        let bundled = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/DeepSeek-With-DSpark")
            .expect("bundled DSpark entry");
        assert_eq!(bundled.architecture, "deepseek41");
        assert_eq!(bundled.quantization, "IQ1_M");
        assert_eq!(bundled.speculator, "bundled+dspark");
        let summary = format_pulled_model_summary("ISTA-DASLab/DeepSeek-With-DSpark", &bundled_dir);
        assert!(
            summary.contains("spec=bundled+dspark"),
            "summary: {summary}"
        );

        let mismatch = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/DeepSeek-Wrong-DSpark")
            .expect("mismatch DSpark entry");
        assert_eq!(mismatch.speculator, "-");

        let ambiguous = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/DeepSeek-Two-DSparks")
            .expect("ambiguous DSpark entry");
        assert_eq!(ambiguous.speculator, "-");

        let standalone = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/DSpark-Only")
            .expect("standalone DSpark entry");
        assert_eq!(standalone.architecture, "dflash");
        assert_eq!(standalone.quantization, "MXFP4");
        assert_eq!(standalone.speculator, "drafter");

        let standalone_ambiguous = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/DSpark-Only-Ambiguous")
            .expect("ambiguous standalone DSpark entry");
        assert_eq!(standalone_ambiguous.architecture, "-");
        assert_eq!(standalone_ambiguous.quantization, "-");
        assert_eq!(standalone_ambiguous.speculator, "-");

        let multi = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/DeepSeek-Multi-GGUF-With-DSpark")
            .expect("multi-GGUF with DSpark entry");
        assert_eq!(multi.architecture, "deepseek41");
        assert_eq!(multi.quantization, "multi-GGUF");
        assert_eq!(multi.speculator, "bundled+dspark");

        let isolated_entries = list_local_models_in(None, Some(&parent_models));
        let isolated = isolated_entries
            .iter()
            .find(|e| e.name == "DeepSeek-No-Local-DSpark")
            .expect("isolated entry");
        assert_eq!(
            isolated.speculator, "-",
            "loose DSpark in parent directory must not leak into model_dir SPEC"
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&external_parent_root);
    }

    #[test]
    fn resolve_model_entries_and_format_model_tree_handles_subdirs_symlinks_and_cycles() {
        use std::os::unix::fs::symlink;

        let root = temp_dir("model-tree");
        let hf_hub = root.join("hf-hub");
        let genie_models = root.join("genie-models");

        // 1. HF Hub model with symlinked blobs and nested `speculator/` subdirectory.
        let repo_dir = hf_hub.join("models--gpustack--Swift-Qwen4");
        let blobs_dir = repo_dir.join("blobs");
        let snap_dir = repo_dir.join("snapshots").join("rev1");
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::create_dir_all(snap_dir.join("speculator")).unwrap();
        fs::create_dir_all(repo_dir.join("refs")).unwrap();
        fs::write(repo_dir.join("refs").join("main"), "rev1\n").unwrap();

        let weight_blob = blobs_dir.join("blob_main");
        let draft_blob = blobs_dir.join("blob_draft");
        fs::write(&weight_blob, vec![1u8; 4096]).unwrap();
        fs::write(&draft_blob, vec![2u8; 2048]).unwrap();
        fs::write(
            snap_dir.join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        symlink(&weight_blob, snap_dir.join("model.safetensors")).unwrap();
        fs::write(
            snap_dir.join("speculator").join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"]}"#,
        )
        .unwrap();
        symlink(
            &draft_blob,
            snap_dir.join("speculator").join("model.safetensors"),
        )
        .unwrap();
        // Broken symlink and cyclic dir symlink must render safely without failing or looping.
        symlink(root.join("does-not-exist"), snap_dir.join("dangling.bin")).unwrap();
        symlink(&snap_dir, snap_dir.join("speculator").join("loop_root")).unwrap();

        // 2. Two models sharing the same repo suffix under different orgs -> ambiguous suffix.
        for org in ["orgA", "orgB"] {
            let dir = genie_models.join(org).join("Shared-Model");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
            fs::write(dir.join("model.safetensors"), vec![3u8; 512]).unwrap();
        }

        let entries = list_local_models_in(Some(&hf_hub), Some(&genie_models));

        // Exact, case-insensitive, and unique repo-suffix lookups succeed.
        let exact = resolve_model_entries(&entries, "gpustack/Swift-Qwen4").unwrap();
        assert_eq!(exact.len(), 1);
        let ci = resolve_model_entries(&entries, "GPUSTACK/swift-qwen4").unwrap();
        assert_eq!(ci[0].name, "gpustack/Swift-Qwen4");
        let suffix = resolve_model_entries(&entries, "swift-qwen4").unwrap();
        assert_eq!(suffix[0].name, "gpustack/Swift-Qwen4");

        // Ambiguous suffix and missing names fail cleanly.
        assert!(matches!(
            resolve_model_entries(&entries, "Shared-Model"),
            Err(ModelLookupError::Ambiguous(names))
                if names == vec!["orgA/Shared-Model".to_string(), "orgB/Shared-Model".to_string()]
        ));
        assert_eq!(
            resolve_model_entries(&entries, "no-such-model"),
            Err(ModelLookupError::NotFound)
        );

        let tree_out = format_model_tree(exact[0], false);
        assert!(
            tree_out.contains("gpustack/Swift-Qwen4  •  qwen4_moe  •  spec=bundled"),
            "missing header:\n{tree_out}"
        );
        assert!(
            tree_out.contains("├── [    4K]  model.safetensors"),
            "symlinked HF blob must show real 4K size:\n{tree_out}"
        );
        assert!(
            tree_out.contains("└── [    2K]  speculator/"),
            "nested subdirectory must show trailing slash and recursive size:\n{tree_out}"
        );
        assert!(
            tree_out.contains("    └── [    2K]  model.safetensors"),
            "nested child must appear under speculator/:\n{tree_out}"
        );
        assert!(
            tree_out.contains("[broken]  dangling.bin"),
            "broken symlink should be marked [broken]:\n{tree_out}"
        );
        assert!(
            tree_out.contains("[ cycle]  loop_root/"),
            "cyclic directory symlink should be marked [ cycle]:\n{tree_out}"
        );
        assert!(
            tree_out.contains("5 files, 2 directories"),
            "summary counts mismatch:\n{tree_out}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_df_k_output_derives_apfs_container_usage_and_rejects_invalid_input() {
        let apfs = "\
Filesystem   1024-blocks       Used Available Capacity  Mounted on
/dev/disk3s5  1948404040 1590996780 324809236    84%    /System/Volumes/Data
";
        let disk = parse_df_k_output(apfs).expect("valid macOS APFS df -kP output");
        assert_eq!(disk.total_bytes, 1_948_404_040u64 * 1024);
        assert_eq!(disk.avail_bytes, 324_809_236u64 * 1024);
        // APFS container occupancy uses `total - avail`, not Data-only `Used`.
        assert_eq!(disk.used_bytes, (1_948_404_040u64 - 324_809_236u64) * 1024);
        assert!((disk.used_percent() - 83.33).abs() < 0.05);

        let spaced_mount = "\
Filesystem   1024-blocks Used Available Capacity Mounted on
/dev/disk4s1        1000  200       700      30% /Volumes/My External SSD
";
        let ext = parse_df_k_output(spaced_mount).expect("mount path with spaces");
        assert_eq!(ext.used_bytes, 300 * 1024);
        assert_eq!(ext.avail_bytes, 700 * 1024);
        assert_eq!(ext.total_bytes, 1000 * 1024);

        // Reject header-only, malformed, and zero-capacity outputs.
        assert_eq!(parse_df_k_output(""), None);
        assert_eq!(
            parse_df_k_output("Filesystem 1024-blocks Used Available Capacity Mounted on\n"),
            None
        );
        assert_eq!(
            parse_df_k_output("Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk0 0 0 0 100% /\n"),
            None
        );
        assert_eq!(
            parse_df_k_output(
                "Filesystem 1024-blocks Used Available Capacity Mounted on\ngarbage line\n"
            ),
            None
        );
    }

    #[test]
    fn ssd_meter_shows_whole_disk_occupancy_for_models_and_caches() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let disk = DiskSpace::from_avail_total(200 * GIB, 1000 * GIB);
        let model_entries = vec![LocalModelEntry {
            name: "gpustack/Test-Model".to_string(),
            architecture: "qwen4_moe".to_string(),
            quantization: "Q4G64".to_string(),
            speculator: "-".to_string(),
            size_bytes: 50 * GIB,
            source: ModelCacheSource::HfCache,
            path: PathBuf::from("/tmp/models/test"),
            complete: true,
        }];

        let models_out = format_models_report(
            &model_entries,
            Some(Path::new("/tmp/hf")),
            Some(Path::new("/tmp/genie-models")),
            disk,
            120,
            false,
        );
        let models_meter = models_out
            .lines()
            .find(|l| l.contains("SSD  ["))
            .unwrap_or_else(|| panic!("expected SSD meter in models report:\n{models_out}"));
        assert!(models_meter.contains("80.0%"), "meter: {models_meter}");
        assert!(
            models_meter.contains("800.00G/1000.00G"),
            "meter: {models_meter}"
        );
        assert!(
            models_meter.contains("models 50.00G, 200.00G free"),
            "meter: {models_meter}"
        );
        assert!(
            models_out.contains("Genie Models  •  1 model, 50.00G"),
            "models banner should use compact bytes:\n{models_out}"
        );
        assert!(
            models_out.contains("Model cache: /tmp/hf, /tmp/genie-models  •  Tip:"),
            "models footer should align label and path separator:\n{models_out}"
        );

        let empty_caches_out =
            format_caches_report(&[], Path::new("/tmp/prefix-cache"), disk, 120, false, None);
        let caches_meter = empty_caches_out
            .lines()
            .find(|l| l.contains("SSD  ["))
            .unwrap_or_else(|| panic!("expected SSD meter in caches report:\n{empty_caches_out}"));
        assert!(caches_meter.contains("80.0%"), "meter: {caches_meter}");
        assert!(
            caches_meter.contains("800.00G/1000.00G"),
            "meter: {caches_meter}"
        );
        assert!(
            caches_meter.contains("cache empty, 200.00G free"),
            "meter: {caches_meter}"
        );
        assert!(
            empty_caches_out.contains("Genie Prefix Cache  •  0 caches, 0B"),
            "caches banner should use compact bytes:\n{empty_caches_out}"
        );
        assert!(
            empty_caches_out.contains("Prefix cache: /tmp/prefix-cache  •  Tip:"),
            "caches footer should use Prefix cache label:\n{empty_caches_out}"
        );
        for line in empty_caches_out.lines() {
            assert!(
                line.chars().count() <= 120,
                "caches line exceeded 120 cols ({}): {line:?}",
                line.chars().count()
            );
        }
        let narrow_caches_out =
            format_caches_report(&[], Path::new("/tmp/prefix-cache"), disk, 80, false, None);
        for line in narrow_caches_out.lines() {
            assert!(
                line.chars().count() <= 80,
                "narrow caches line exceeded 80 cols ({}): {line:?}",
                line.chars().count()
            );
        }

        // Unavailable disk space degrades to `n/a` while preserving the local breakdown.
        let no_disk_out = format_models_report(&[], None, None, None, 100, false);
        let no_disk_meter = no_disk_out
            .lines()
            .find(|l| l.contains("SSD  ["))
            .unwrap_or_else(|| panic!("expected SSD meter without disk info:\n{no_disk_out}"));
        assert!(no_disk_meter.contains("n/a"), "meter: {no_disk_meter}");
        assert!(
            no_disk_meter.contains("models empty"),
            "meter: {no_disk_meter}"
        );
    }

    #[test]
    fn list_local_models_and_pull_summary_support_qwen4exp_gguf_vision_badges_and_file_paths() {
        use crate::planner::tests::gguf_test_fixtures;

        let root = temp_dir("qwen4exp-models-vision");
        let hf_hub = root.join("hf-hub");
        let genie_models = root.join("genie-models");
        fs::create_dir_all(&hf_hub).unwrap();
        fs::create_dir_all(&genie_models).unwrap();

        // 1. Single-variant subdir HF snapshot (`IQ1_M/` + root `mmproj`) -> `qwen4exp+vision`, `IQ1_M`.
        let single_repo = hf_hub.join("models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF");
        let single_snap = single_repo.join("snapshots").join("1111111111111111");
        fs::create_dir_all(single_repo.join("refs")).unwrap();
        fs::write(single_repo.join("refs").join("main"), "1111111111111111\n").unwrap();
        let (s1, s2, _, _) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &single_snap.join("IQ1_M"),
            "Qwen3.8-Flash-Next-Coder-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        let single_mmproj = single_snap.join("mmproj-Qwen3.8-Flash-Next-BF16.gguf");
        gguf_test_fixtures::write_qwen4exp_mmproj(
            &single_mmproj,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            128,
        );

        // 2. Multi-variant subdir HF snapshot (`IQ3_XXS/` + `IQ2_XS/` + root `mmproj`) -> `qwen4exp+vision`, `multi-GGUF`.
        let multi_repo = hf_hub.join("models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-GGUF");
        let multi_snap = multi_repo.join("snapshots").join("2222222222222222");
        fs::create_dir_all(multi_repo.join("refs")).unwrap();
        fs::write(multi_repo.join("refs").join("main"), "2222222222222222\n").unwrap();
        gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &multi_snap.join("IQ3_XXS"),
            "Qwen3.8-Flash-Next-IQ3_XXS",
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q2_0,
        );
        gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &multi_snap.join("IQ2_XS"),
            "Qwen3.8-Flash-Next-IQ2_XS",
            gguf_test_fixtures::GGML_TYPE_IQ2_XS,
            gguf_test_fixtures::GGML_TYPE_Q2_0,
        );
        gguf_test_fixtures::write_qwen4exp_mmproj(
            &multi_snap.join("mmproj-Qwen3.8-Flash-Next-BF16.gguf"),
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            128,
        );

        // 3. Local Genie cache `qwen4exp` dir WITHOUT mmproj -> `qwen4exp` (no `+vision` badge).
        let local_text_only = genie_models.join("ISTA-DASLab").join("Qwen3.8-TextOnly");
        gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &local_text_only,
            "Qwen3.8-IQ3_S",
            gguf_test_fixtures::GGML_TYPE_IQ3_S,
            gguf_test_fixtures::GGML_TYPE_IQ4_NL,
        );

        let entries = list_local_models_in(Some(&hf_hub), Some(&genie_models));
        let single_entry = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF")
            .expect("single-variant subdir qwen4exp HF entry");
        assert_eq!(single_entry.architecture, "qwen4exp+vision");
        assert_eq!(single_entry.quantization, "IQ1_M");
        assert!(single_entry.complete);
        let expected_single_bytes = fs::metadata(&s1).unwrap().len()
            + fs::metadata(&s2).unwrap().len()
            + fs::metadata(&single_mmproj).unwrap().len();
        assert_eq!(single_entry.size_bytes, expected_single_bytes);

        let multi_entry = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF")
            .expect("multi-variant subdir qwen4exp HF entry");
        assert_eq!(multi_entry.architecture, "qwen4exp+vision");
        assert_eq!(multi_entry.quantization, "multi-GGUF");
        assert!(multi_entry.complete);

        let local_entry = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/Qwen3.8-TextOnly")
            .expect("local text-only qwen4exp entry");
        assert_eq!(local_entry.architecture, "qwen4exp");
        assert_eq!(local_entry.quantization, "IQ3_S");
        assert!(local_entry.complete);

        // 4. `format_pulled_model_summary` and `format_pulled_resolved_model_summary` on a `.gguf`
        //    file path report accurate total Shard 1 + Shard 2 PLE + mmproj bytes (never `0 B, no-weights`).
        let file_summary =
            format_pulled_model_summary("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", &s1);
        assert!(
            !file_summary.contains("0 B") && !file_summary.contains("no-weights"),
            "GGUF file pull summary must not print 0 B / no-weights: {file_summary}"
        );
        assert!(
            file_summary.contains("qwen4exp+vision")
                && file_summary.contains("IQ1_M")
                && file_summary.contains("ready"),
            "summary: {file_summary}"
        );
        let inspected = inspect_pulled_model_dir(&s1);
        assert_eq!(inspected.size_bytes, expected_single_bytes);
        assert!(inspected.has_weights);

        let resolved = hub::ResolvedHfModel {
            primary_path: s1.clone(),
            ple_path: None,
            mmproj_path: Some(single_mmproj.clone()),
            drafter_path: None,
        };
        let resolved_summary = format_pulled_resolved_model_summary(
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF:IQ1_M",
            &resolved,
        );
        assert!(
            resolved_summary.contains("qwen4exp+vision")
                && resolved_summary.contains("IQ1_M")
                && resolved_summary.contains("ready"),
            "resolved summary: {resolved_summary}"
        );
        assert_eq!(
            inspect_pulled_resolved_model(&resolved).size_bytes,
            expected_single_bytes
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn list_local_models_renders_all_four_mmproj_vision_badges_dual_key_and_dfly_badge() {
        use crate::planner::tests::gguf_test_fixtures;
        use std::os::unix::fs::symlink;

        let root = temp_dir("gguf-4arch-vision-dfly-badges");
        let hf_hub = root.join("hf-hub");
        let genie_models = root.join("genie-models");
        fs::create_dir_all(&hf_hub).unwrap();
        fs::create_dir_all(&genie_models).unwrap();

        // 1. `qwen4exp` + `qwen3vl_merger` mmproj (`clip.projector_type`) via HF snapshot symlinks.
        let q4_repo = hf_hub.join("models--ukisai--Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF");
        let q4_blobs = q4_repo.join("blobs");
        let q4_snap = q4_repo.join("snapshots").join("aaaa1111").join("IQ3_XXS");
        fs::create_dir_all(&q4_blobs).unwrap();
        fs::create_dir_all(&q4_snap).unwrap();
        let (q4_s1, q4_s2, _, _) = gguf_test_fixtures::build_qwen4exp_split_ple_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q2_0,
            1_024,
        );
        let (q4_mm, _) = gguf_test_fixtures::build_qwen4exp_mmproj_bytes(
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            32,
        );
        fs::write(q4_blobs.join("blob_q4_s1"), &q4_s1).unwrap();
        fs::write(q4_blobs.join("blob_q4_s2"), &q4_s2).unwrap();
        fs::write(q4_blobs.join("blob_q4_mm"), &q4_mm).unwrap();
        symlink(
            "../../../blobs/blob_q4_s1",
            q4_snap.join("Swift-Qwen4-IQ3_XXS-00001-of-00002.gguf"),
        )
        .unwrap();
        symlink(
            "../../../blobs/blob_q4_s2",
            q4_snap.join("Swift-Qwen4-IQ3_XXS-00002-of-00002.gguf"),
        )
        .unwrap();
        symlink(
            "../../blobs/blob_q4_mm",
            q4_repo
                .join("snapshots")
                .join("aaaa1111")
                .join("mmproj-Qwen4-BF16.gguf"),
        )
        .unwrap();

        // 2. `hy_v4_flash` + `hy_v4_flash` mmproj (`clip.projector_type`) + `dfly-Hy4.1-flash-BF16.gguf`.
        let hy4_dir = genie_models
            .join("ISTA-DASLab")
            .join("Hy4.1-flash-GSQ-RCO-GGUF");
        fs::create_dir_all(&hy4_dir).unwrap();
        let (hy4_bb, _, _) = gguf_test_fixtures::build_hy4_flash_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_Q1_0,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let (hy4_mm, _) = gguf_test_fixtures::build_mmproj_with_key_bytes(
            "clip.projector_type",
            hy4_flash::HY4_MMPROJ_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
        );
        let hy4_dfly =
            gguf_test_fixtures::build_hy4_dfly_bytes(256, gguf_test_fixtures::GGML_TYPE_BF16);
        let hy4_bb_path = hy4_dir.join("Hy4.1-flash-IQ2_S.gguf");
        let hy4_mm_path = hy4_dir.join("mmproj-Hy4.1-flash-BF16.gguf");
        let hy4_dfly_path = hy4_dir.join("dfly-Hy4.1-flash-BF16.gguf");
        fs::write(&hy4_bb_path, &hy4_bb).unwrap();
        fs::write(&hy4_mm_path, &hy4_mm).unwrap();
        fs::write(&hy4_dfly_path, &hy4_dfly).unwrap();

        // 3. `nemochonk` + `pixtral` mmproj (`clip.projector_type`).
        let nemo_dir = genie_models
            .join("ISTA-DASLab")
            .join("NemoChonk-Nano-95B-GSQ-RCO-GGUF");
        fs::create_dir_all(&nemo_dir).unwrap();
        let (nemo_bb, _, _) = gguf_test_fixtures::build_nemochonk_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let (nemo_mm, _) = gguf_test_fixtures::build_mmproj_with_key_bytes(
            "clip.projector_type",
            mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
        );
        fs::write(nemo_dir.join("NemoChonk-IQ3_XXS.gguf"), &nemo_bb).unwrap();
        fs::write(nemo_dir.join("mmproj-NemoChonk-BF16.gguf"), &nemo_mm).unwrap();

        // 4. `muse-glimmer` + `muse-glimmer-1.5` mmproj via fallback **`clip.vision.projector_type`**!
        let muse_dir = genie_models
            .join("ISTA-DASLab")
            .join("Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF");
        fs::create_dir_all(&muse_dir).unwrap();
        let (muse_bb, _) = gguf_test_fixtures::build_muse_glimmer_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
        );
        let (muse_mm, _) = gguf_test_fixtures::build_mmproj_with_key_bytes(
            "clip.vision.projector_type",
            muse_glimmer::GGUF_VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
        );
        fs::write(muse_dir.join("Muse-Glimmer-IQ3_XXS.gguf"), &muse_bb).unwrap();
        fs::write(muse_dir.join("mmproj-Muse-Glimmer-BF16.gguf"), &muse_mm).unwrap();

        // 5. Standalone DFly2.1 directory.
        let standalone_dfly_dir = genie_models.join("ISTA-DASLab").join("Hy4-DFly-Only");
        fs::create_dir_all(&standalone_dfly_dir).unwrap();
        fs::write(
            standalone_dfly_dir.join("dfly-Hy4.1-flash-BF16.gguf"),
            &hy4_dfly,
        )
        .unwrap();

        let entries = list_local_models_in(Some(&hf_hub), Some(&genie_models));

        let q4_entry = entries
            .iter()
            .find(|e| e.name == "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF")
            .expect("qwen4exp entry");
        assert_eq!(q4_entry.architecture, "qwen4exp+vision");
        assert_eq!(q4_entry.quantization, "IQ3_XXS");

        let hy4_entry = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF")
            .expect("hy_v4_flash entry");
        assert_eq!(hy4_entry.architecture, "hy_v4_flash+vision");
        assert_eq!(hy4_entry.quantization, "Q1_0");
        assert_eq!(hy4_entry.speculator, "bundled+dfly");

        let nemo_entry = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/NemoChonk-Nano-95B-GSQ-RCO-GGUF")
            .expect("nemochonk entry");
        assert_eq!(nemo_entry.architecture, "nemochonk+vision");
        assert_eq!(nemo_entry.quantization, "IQ3_XXS");
        assert_eq!(nemo_entry.speculator, "-");

        let muse_entry = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF")
            .expect("muse-glimmer entry");
        assert_eq!(muse_entry.architecture, "muse-glimmer+vision");
        assert_eq!(muse_entry.quantization, "IQ3_XXS");
        assert_eq!(muse_entry.speculator, "-");

        let dfly_only = entries
            .iter()
            .find(|e| e.name == "ISTA-DASLab/Hy4-DFly-Only")
            .expect("standalone dfly entry");
        assert_eq!(dfly_only.architecture, "hy_v4_next_dfly");
        assert_eq!(dfly_only.quantization, "BF16");
        assert_eq!(dfly_only.speculator, "drafter");

        let rendered = format_models_report(
            &entries,
            Some(&hf_hub),
            Some(&genie_models),
            None,
            180,
            false,
        );
        assert!(rendered.contains("qwen4exp+vision"), "{rendered}");
        assert!(rendered.contains("hy_v4_flash+vision"), "{rendered}");
        assert!(rendered.contains("nemochonk+vision"), "{rendered}");
        assert!(rendered.contains("muse-glimmer+vision"), "{rendered}");
        assert!(rendered.contains("bundled+dfly"), "{rendered}");

        // Pulled ResolvedHfModel summary accounts drafter_path bytes and renders `spec=bundled+dfly`.
        let resolved_hy4 = hub::ResolvedHfModel {
            primary_path: hy4_bb_path.clone(),
            ple_path: None,
            mmproj_path: Some(hy4_mm_path.clone()),
            drafter_path: Some(hy4_dfly_path.clone()),
        };
        let pulled_summary = format_pulled_resolved_model_summary(
            "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S",
            &resolved_hy4,
        );
        assert!(
            pulled_summary.contains("hy_v4_flash+vision")
                && pulled_summary.contains("spec=bundled+dfly"),
            "pulled summary: {pulled_summary}"
        );
        let inspected = inspect_pulled_resolved_model(&resolved_hy4);
        assert_eq!(
            inspected.size_bytes,
            (hy4_bb.len() + hy4_mm.len() + hy4_dfly.len()) as u64
        );

        let _ = fs::remove_dir_all(&root);
    }
}
