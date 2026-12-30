//! Unified structured startup entry logs for `genie serve` and `genie generate`.
//!
//! Renders one concise, aligned startup block covering hardware device & tier,
//! model topology & capacity, precision formats, startup-frozen prefill
//! acceleration (ANE auto-calibration outcome or explicit pure-GPU reason),
//! speculative decoding status, and prefix cache configuration.

use std::fmt;
use std::path::Path;

use ane::prefill::AneInstallOutcome;
use metal::identity::GpuFamily;
use metal::nn::{Device, HardwareTier};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Device hardware and Metal routing summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSummary {
    /// Device name reported by Metal (e.g. `"Apple M5 Max"`).
    pub chip_name: String,
    /// Highest reported Apple GPU architecture family (e.g. `"apple10"` or `"unknown"`).
    pub gpu_family: String,
    /// Highest reported Metal version family (e.g. `"metal4"` or `"unknown"`).
    pub metal_version: String,
    /// Resolved execution hardware tier (`"baseline_mma"`, `"half_mma"`, `"tensor_ops"`).
    pub hardware_tier: String,
}

impl DeviceSummary {
    /// Read device identity and resolved execution tier from an open Metal [`Device`].
    pub fn from_device(device: &Device) -> Self {
        let gpu_family = device
            .architecture()
            .map_or("unknown", GpuFamily::name)
            .to_string();
        let metal_version = device
            .metal_version()
            .map_or("unknown", GpuFamily::name)
            .to_string();
        let hardware_tier = HardwareTier::from_device(device).as_str().to_string();
        Self {
            chip_name: device.name(),
            gpu_family,
            metal_version,
            hardware_tier,
        }
    }
}

/// Model FFN / encoder-decoder topology for startup reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTopology {
    /// Dense feed-forward backbone (e.g. `qwen3_5`).
    Dense,
    /// Sparse Mixture-of-Experts backbone (e.g. `inkling2_loop`).
    SparseMoe,
    /// Encoder-decoder speech/sequence architecture (e.g. `cohere_asr_v2`).
    EncoderDecoder,
}

impl ModelTopology {
    /// Canonical lowercase label for startup logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::SparseMoe => "sparse-moe",
            Self::EncoderDecoder => "encoder-decoder",
        }
    }
}

impl fmt::Display for ModelTopology {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Model architecture and capacity summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSummary {
    /// Model type identifier (e.g. `"qwen3_5"`, `"inkling2_loop"`).
    pub model_type: String,
    /// Dense vs sparse-MoE FFN topology.
    pub topology: ModelTopology,
    /// Resolved token context capacity.
    pub context: usize,
    /// Maximum concurrent active requests (`1` for `generate`, `--concurrency` for `serve`).
    pub concurrency: usize,
}

/// Weight, KV cache, and prefill activation precision summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecisionSummary {
    /// Weight storage format (e.g. `"q4g64"`, `"q4g64-dynamic"`, `"uzu-q4g64"`).
    pub weight_format: String,
    /// Full-attention KV cache precision (`"bf16"`, `"int8"`, `"fp32"`).
    pub kv_format: String,
    /// Prefill intermediate activation precision (`"bf16"`, `"int8"`, `"auto"`, `"fp32"`).
    pub activation_format: String,
}

/// Startup-frozen prefill acceleration status (always explicit, never silent).
#[derive(Debug, Clone, PartialEq)]
pub enum PrefillAccelerationSummary {
    /// GPU + Apple Neural Engine FFN co-prefill lane enabled.
    Ane {
        /// Intermediate channel units assigned to the ANE (blocks of 512).
        share_units: usize,
        /// Total intermediate channel units in the model.
        total_units: usize,
        /// Minimum chunk row count routed to the ANE split.
        min_rows: usize,
        /// Net latency reduction fraction over pure GPU (`0.142` -> `+14.2%`),
        /// or `None` when selected by manual override.
        gain: Option<f64>,
        /// Whether calibration was loaded from the on-disk cache.
        cached: bool,
    },
    /// Pure GPU prefill with an explicit structured reason.
    Gpu {
        /// Structured reason explaining why ANE acceleration is inactive.
        reason: String,
    },
}

impl PrefillAccelerationSummary {
    /// Build a startup summary directly from [`AneInstallOutcome`].
    pub fn from_ane_outcome(outcome: &AneInstallOutcome) -> Self {
        match outcome {
            AneInstallOutcome::Enabled {
                share_units,
                total_units,
                min_rows,
                predicted_gain,
                from_cache,
                ..
            } => Self::Ane {
                share_units: *share_units,
                total_units: *total_units,
                min_rows: *min_rows,
                gain: *predicted_gain,
                cached: *from_cache,
            },
            AneInstallOutcome::PureGpu { reason, .. } => Self::Gpu {
                reason: reason.clone(),
            },
        }
    }

    /// Explicit pure-GPU reason when `--no-ane-accelerate` was passed.
    pub fn gpu_disabled_flag() -> Self {
        Self::Gpu {
            reason: "disabled (--no-ane-accelerate)".to_string(),
        }
    }

    /// Explicit pure-GPU reason for sparse-MoE / non-dense FFN architectures.
    pub fn gpu_non_dense() -> Self {
        Self::Gpu {
            reason: "non-dense FFN".to_string(),
        }
    }

    /// Explicit pure-GPU reason when the host GPU family is outside `Apple9+`.
    pub fn gpu_unsupported_family(family: Option<GpuFamily>) -> Self {
        let label = family.map_or("unknown", GpuFamily::name);
        Self::Gpu {
            reason: format!("unsupported family ({label})"),
        }
    }

    /// Explicit pure-GPU status carrying a custom reason string.
    pub fn gpu_reason(reason: impl Into<String>) -> Self {
        Self::Gpu {
            reason: reason.into(),
        }
    }
}

/// Speculative decoding status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeculativeSummary {
    /// DFlash2 speculative decoding active.
    Dflash2 {
        /// Short drafter checkpoint label.
        drafter: String,
        /// Resolved maximum concurrent speculative lanes.
        spec_max_lanes: usize,
    },
    /// Bundled `DFly2` speculative decoding active (`hy_v4_flash_dfly`).
    Dfly2 {
        /// Short drafter checkpoint label.
        drafter: String,
        /// Resolved maximum concurrent speculative lanes.
        spec_max_lanes: usize,
    },
    /// DeepSeek-V4.1-Flash GGUF DSpark speculative decoding active.
    Dspark {
        /// Short drafter checkpoint label.
        drafter: String,
        /// Maximum draft tokens proposed per round (`<= block_size`).
        block_size: usize,
        /// Resident zero-copy drafter bytes in UMA.
        resident_bytes: u64,
    },
    /// Embedded native Multi-Token Prediction (`mtp.*`) self-speculation active.
    Mtp {
        /// Number of chained draft tokens proposed per verification round.
        draft_tokens: usize,
    },
    /// Self-speculative block-diffusion decoding (`clover_moe`).
    SelfSpec {
        /// Acceptance policy label (`"entropy"` or `"exact"`).
        accept_mode: String,
        /// Block width (`2..=16`, default `16`).
        width: usize,
        /// Verifier routed experts per token (e.g. `8` or `6`).
        verify_top_k: usize,
        /// Block coreset `top_p` label (e.g. `Some("0.90")`) or `None` when disabled.
        coreset_top_p: Option<String>,
        /// Clover response-only penalty status (`"on"` or `"off"`).
        penalties: String,
    },
    /// Speculative decoding inactive with an explicit reason.
    Off {
        /// Why speculative decoding is off.
        reason: String,
    },
}

/// Prefix cache configuration summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixCacheSummary {
    /// Radix prefix cache active.
    On {
        /// Tokens per physical KV page.
        page_size: usize,
        /// Retained hot byte ceiling.
        hot_budget_bytes: u64,
        /// Cold tier SSD directory path, or `None` when disabled.
        cold_tier: Option<String>,
    },
    /// Prefix cache disabled.
    Off,
}

/// Routed MoE expert UMA residency status for startup reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertResidencySummary {
    /// All routed MoE experts stay resident in GPU UMA.
    Resident,
    /// Routed MoE experts stream from NVMe through bounded GPU slot pools.
    Streamed {
        /// Combined GPU bytes for resident expert slot pools + shared staging.
        resident_bytes: u64,
        /// Total bytes across all routed experts in the checkpoint.
        total_expert_bytes: u64,
        /// Total resident expert slots allocated across all MoE layers.
        resident_slots: usize,
        /// Total routed experts across all MoE layers (`num_layers * num_experts`).
        total_experts: usize,
    },
}

impl ExpertResidencySummary {
    /// Build a startup residency summary from a resolved [`inkling2::UmaResidencyPlan`].
    pub fn from_residency_plan(plan: &inkling2::UmaResidencyPlan) -> Self {
        match plan.mode {
            inkling2::ExpertResidencyMode::FullResident => Self::Resident,
            inkling2::ExpertResidencyMode::Streamed {
                total_expert_bytes,
                slot_count,
                ..
            } => Self::Streamed {
                resident_bytes: plan.total_streamed_bytes() as u64,
                total_expert_bytes: total_expert_bytes as u64,
                resident_slots: slot_count,
                total_experts: plan.total_experts,
            },
        }
    }
}

/// Optional visual encoder (`mmproj`) residency summary for startup reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionSummary {
    /// Vision encoder loaded and resident in GPU UMA.
    Active {
        /// Weight precision label (e.g. `"bf16"` or `"q8_0"`).
        precision: String,
        /// Exact resident `mmproj` weight bytes in GPU UMA.
        resident_bytes: u64,
    },
    /// Vision explicitly disabled or no compatible `mmproj` found.
    Off {
        /// Explicit reason why vision is inactive (e.g. `"disabled (--no-vision)"`
        /// or `"no compatible mmproj"`).
        reason: String,
    },
}

/// Complete structured startup entry block emitted once on `serve` / `generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupEntryLog {
    /// Hardware device and Metal routing summary.
    pub device: DeviceSummary,
    /// Model architecture and capacity summary.
    pub model: ModelSummary,
    /// Weight, KV, and activation precision summary.
    pub precision: PrecisionSummary,
    /// Prefill acceleration status (ANE details or pure-GPU reason).
    pub prefill_acceleration: PrefillAccelerationSummary,
    /// Routed MoE expert residency status, or `None` for dense models.
    pub experts: Option<ExpertResidencySummary>,
    /// Per-layer n-gram embedding residency status (e.g. `"mmap"`), or `None`
    /// for architectures without offloaded PLE tables.
    pub ple: Option<String>,
    /// Speculative decoding status.
    pub speculative: SpeculativeSummary,
    /// Prefix cache status.
    pub prefix_cache: PrefixCacheSummary,
}

impl StartupEntryLog {
    /// Render the single-line startup entry summary.
    pub fn format(&self) -> String {
        self.format_with_vision(None)
    }

    /// Render the single-line startup entry summary with optional visual
    /// encoder (`mmproj`) residency details.
    pub fn format_with_vision(&self, vision: Option<&VisionSummary>) -> String {
        let prefill_line = match &self.prefill_acceleration {
            PrefillAccelerationSummary::Ane {
                share_units,
                total_units,
                min_rows,
                gain,
                cached,
            } => {
                let pct = 100.0 * (*share_units as f64) / (*total_units).max(1) as f64;
                let gain_text = match gain {
                    Some(g) => format!("{:+.1}%", g * 100.0),
                    None => "override".to_string(),
                };
                let source = if *cached { "cached" } else { "measured" };
                format!(
                    "ane (share={share_units}/{total_units} ({pct:.0}%), min_rows={min_rows}, gain={gain_text}, {source})"
                )
            }
            PrefillAccelerationSummary::Gpu { reason } => format!("gpu (reason={reason})"),
        };

        let experts_part = match &self.experts {
            None => String::new(),
            Some(ExpertResidencySummary::Resident) => " | experts=resident".to_string(),
            Some(ExpertResidencySummary::Streamed {
                resident_bytes,
                total_expert_bytes,
                resident_slots,
                total_experts,
            }) => {
                let res_gib = *resident_bytes as f64 / GIB as f64;
                let tot_gib = *total_expert_bytes as f64 / GIB as f64;
                let pct = 100.0 * (*resident_slots as f64) / (*total_experts).max(1) as f64;
                format!(" | experts=streamed ({res_gib:.1}/{tot_gib:.1} GiB, {pct:.0}% slots)")
            }
        };

        let ple_part = match &self.ple {
            None => String::new(),
            Some(ple) => format!(" | ple={ple}"),
        };

        let vision_part = match vision {
            None => String::new(),
            Some(VisionSummary::Active {
                precision,
                resident_bytes,
            }) => format!(
                " | vision=mmproj-{precision} ({})",
                format_bytes(*resident_bytes)
            ),
            Some(VisionSummary::Off { reason }) => {
                format!(" | vision=off (reason={reason})")
            }
        };

        let speculative_line = match &self.speculative {
            SpeculativeSummary::Dflash2 {
                drafter,
                spec_max_lanes,
            } => format!("dflash2 (drafter={drafter}, spec_max_lanes={spec_max_lanes})"),
            SpeculativeSummary::Dfly2 {
                drafter,
                spec_max_lanes,
            } => format!("dfly2 (drafter={drafter}, spec_max_lanes={spec_max_lanes})"),
            SpeculativeSummary::Dspark {
                drafter,
                block_size,
                resident_bytes,
            } => format!(
                "dspark (drafter={drafter}, block_size={block_size}, resident={})",
                format_bytes(*resident_bytes)
            ),
            SpeculativeSummary::Mtp { draft_tokens } => {
                format!("mtp (embedded, draft_tokens={draft_tokens})")
            }
            SpeculativeSummary::SelfSpec {
                accept_mode,
                width,
                verify_top_k,
                coreset_top_p,
                penalties,
            } => {
                let coreset_str = coreset_top_p.as_deref().unwrap_or("off");
                format!(
                    "self-spec (accept={accept_mode}, width={width}, e={verify_top_k}, coreset={coreset_str}, penalties={penalties})"
                )
            }
            SpeculativeSummary::Off { reason } => format!("off (reason={reason})"),
        };

        let prefix_cache_line = match &self.prefix_cache {
            PrefixCacheSummary::On {
                page_size,
                hot_budget_bytes,
                cold_tier,
            } => {
                let hot = format_bytes(*hot_budget_bytes);
                let cold = match cold_tier {
                    Some(dir) => format!("on ({dir})"),
                    None => "off".to_string(),
                };
                format!("on (page_size={page_size}, hot_budget={hot}, cold_tier={cold})")
            }
            PrefixCacheSummary::Off => "off".to_string(),
        };

        format!(
            "genie: startup | \
             device={} ({}, {}, tier={}) | \
             model={} ({}, context={}, concurrency={}) | \
             precision=weights={}, kv={}, activation={} | \
             prefill={prefill_line}{experts_part}{ple_part}{vision_part} | \
             speculative={speculative_line} | \
             prefix_cache={prefix_cache_line}",
            self.device.chip_name,
            self.device.gpu_family,
            self.device.metal_version,
            self.device.hardware_tier,
            self.model.model_type,
            self.model.topology,
            self.model.context,
            self.model.concurrency,
            self.precision.weight_format,
            self.precision.kv_format,
            self.precision.activation_format,
        )
    }

    /// Emit the formatted startup entry summary to structured stderr logging.
    pub fn emit(&self) {
        self.emit_with_vision(None);
    }

    /// Emit the formatted startup entry summary with optional visual encoder
    /// (`mmproj`) residency details to structured stderr logging.
    pub fn emit_with_vision(&self, vision: Option<&VisionSummary>) {
        let formatted = self.format_with_vision(vision);
        let body = formatted.strip_prefix("genie: ").unwrap_or(&formatted);
        metal::log_info!(
            metal::log::LogDomain::Engine,
            model = self.model.model_type,
            "{body}"
        );
    }
}

/// Format a single-line PLE / Engram summary distinctly separating backbone
/// GPU UMA bytes from external NVMe Engram bytes and host Clock-LRU cache size.
pub fn format_gguf_engram_summary(
    backbone_uma_bytes: u64,
    engram_nvme_bytes: u64,
    engram_cache_bytes: usize,
) -> String {
    if engram_nvme_bytes > 0 {
        format!(
            "nvme-iq4_nl (backbone_uma={}, engram_nvme={}, lru_cache={})",
            format_bytes(backbone_uma_bytes),
            format_bytes(engram_nvme_bytes),
            format_bytes(engram_cache_bytes as u64),
        )
    } else {
        format!("off (backbone_uma={})", format_bytes(backbone_uma_bytes))
    }
}

/// Format a single-line GGUF PLE summary distinctly separating backbone
/// Shard 1 GPU UMA bytes from external NVMe PLE Shard 2 bytes and host
/// Clock-LRU cache budget, preserving the actual PLE tensor dtype label
/// (`"iq4_nl"`, `"q8_0"`, or `"bf16"`).
pub fn format_gguf_ple_summary_with_format(
    backbone_uma_bytes: u64,
    ple_nvme_bytes: u64,
    ple_cache_bytes: usize,
    format_label: &str,
) -> String {
    if ple_nvme_bytes > 0 {
        format!(
            "nvme-{format_label} (backbone_uma={}, ple_nvme={}, lru_cache={})",
            format_bytes(backbone_uma_bytes),
            format_bytes(ple_nvme_bytes),
            format_bytes(ple_cache_bytes as u64),
        )
    } else {
        format!("off (backbone_uma={})", format_bytes(backbone_uma_bytes))
    }
}

/// Format a single-line GGUF `IQ4_NL` PLE summary.
pub fn format_gguf_ple_summary(
    backbone_uma_bytes: u64,
    ple_nvme_bytes: u64,
    ple_cache_bytes: usize,
) -> String {
    format_gguf_ple_summary_with_format(
        backbone_uma_bytes,
        ple_nvme_bytes,
        ple_cache_bytes,
        "iq4_nl",
    )
}

/// Inspect a checkpoint directory or GGUF path to derive a concise weight
/// format label (`"q4g64"`, `"q4g64-dynamic"`, `"uzu-q4g64"`, `"gguf"`,
/// `"bf16"`, etc.).
pub fn detect_weight_format(directory: &Path) -> String {
    if directory
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return "gguf".to_string();
    }
    if qwen3_5::Weights::is_uzu_directory(directory) {
        return "uzu-q4g64".to_string();
    }
    if let Ok(doc) = std::fs::read_to_string(directory.join("config.json")) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&doc) {
            if let Some(q) = val
                .get("quantization")
                .or_else(|| val.get("quantization_config"))
                .or_else(|| {
                    val.get("text_config").and_then(|t| {
                        t.get("quantization")
                            .or_else(|| t.get("quantization_config"))
                    })
                })
                .and_then(serde_json::Value::as_object)
            {
                let mode = q.get("mode").and_then(serde_json::Value::as_str);
                let bits = q.get("bits").and_then(serde_json::Value::as_u64);
                let group = q.get("group_size").and_then(serde_json::Value::as_u64);
                let has_dynamic = q
                    .keys()
                    .any(|k| !matches!(k.as_str(), "bits" | "group_size" | "mode"));
                if mode == Some("mxfp4") {
                    return if has_dynamic {
                        "mxfp4-dynamic".to_string()
                    } else {
                        "mxfp4".to_string()
                    };
                }
                if let (Some(b), Some(g)) = (bits, group) {
                    return if has_dynamic {
                        format!("q{b}g{g}-dynamic")
                    } else {
                        format!("q{b}g{g}")
                    };
                }
            }
        }
    }
    if let Ok(doc) = std::fs::read_to_string(directory.join("index.json")) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&doc) {
            if let Some(meta) = val.get("metadata") {
                if let Some(q) = meta
                    .get("quantization")
                    .and_then(serde_json::Value::as_object)
                {
                    let bits = q.get("bits").and_then(serde_json::Value::as_u64);
                    let group = q.get("group_size").and_then(serde_json::Value::as_u64);
                    let has_dynamic = meta
                        .get("mixed_precision")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false)
                        || meta
                            .get("quantization_overrides")
                            .and_then(serde_json::Value::as_object)
                            .is_some_and(|m| !m.is_empty());
                    if let (Some(b), Some(g)) = (bits, group) {
                        return if has_dynamic {
                            format!("q{b}g{g}-dynamic")
                        } else {
                            format!("q{b}g{g}")
                        };
                    }
                }
            }
        }
    }
    if directory.is_dir()
        && std::fs::read_dir(directory).is_ok_and(|mut entries| {
            entries.any(|entry| {
                entry.ok().is_some_and(|e| {
                    let path = e.path();
                    // `Path::is_file()` follows symlinks (e.g. HF Hub cache links) while
                    // rejecting directories and dangling symlinks.
                    path.is_file()
                        && path
                            .extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                })
            })
        })
    {
        return "gguf".to_string();
    }
    "bf16".to_string()
}

/// Concise human-readable drafter label derived from its directory path.
pub fn drafter_label(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.display().to_string())
}

/// Format a byte count into a compact IEC unit string (`GiB`, `MiB`, `KiB`, `B`).
pub fn format_bytes(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ane::prefill::AneInstallOutcome;

    fn sample_device() -> DeviceSummary {
        DeviceSummary {
            chip_name: "Apple M5 Max".to_string(),
            gpu_family: "apple10".to_string(),
            metal_version: "metal4".to_string(),
            hardware_tier: "tensor_ops".to_string(),
        }
    }

    #[test]
    fn formats_ane_enabled_serve_entry_log() {
        let log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: "qwen3_5".to_string(),
                topology: ModelTopology::Dense,
                context: 16384,
                concurrency: 8,
            },
            precision: PrecisionSummary {
                weight_format: "q4g64".to_string(),
                kv_format: "bf16".to_string(),
                activation_format: "bf16".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::from_ane_outcome(
                &AneInstallOutcome::Enabled {
                    share_units: 7,
                    total_units: 34,
                    min_rows: 512,
                    predicted_gain: Some(0.142),
                    from_cache: true,
                    planned_bytes: 120 * MIB,
                    verify_rms: 0.016,
                    calibration_ms: 140.0,
                },
            ),
            experts: None,
            ple: None,
            speculative: SpeculativeSummary::Dflash2 {
                drafter: "dflash2-bf16".to_string(),
                spec_max_lanes: 8,
            },
            prefix_cache: PrefixCacheSummary::On {
                page_size: 32,
                hot_budget_bytes: 10 * GIB + 512 * MIB,
                cold_tier: Some("/tmp/cold".to_string()),
            },
        };
        let rendered = log.format();
        assert!(rendered.starts_with("genie: startup | "), "{rendered}");
        assert!(
            !rendered.contains('\n'),
            "startup log must be single-line: {rendered}"
        );
        assert!(
            rendered.contains("device=Apple M5 Max (apple10, metal4, tier=tensor_ops)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("model=qwen3_5 (dense, context=16384, concurrency=8)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("precision=weights=q4g64, kv=bf16, activation=bf16"),
            "{rendered}"
        );
        assert!(
            rendered.contains("prefill=ane (share=7/34 (21%), min_rows=512, gain=+14.2%, cached)"),
            "{rendered}"
        );
        assert!(
            !rendered.contains("experts="),
            "dense model must omit experts field:\n{rendered}"
        );
        assert!(
            rendered.contains("speculative=dflash2 (drafter=dflash2-bf16, spec_max_lanes=8)"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "prefix_cache=on (page_size=32, hot_budget=10.5 GiB, cold_tier=on (/tmp/cold))"
            ),
            "{rendered}"
        );
    }

    #[test]
    fn formats_disabled_non_dense_and_no_gain_gpu_reasons() {
        let cases = [
            (
                ModelSummary {
                    model_type: "qwen3_5".to_string(),
                    topology: ModelTopology::Dense,
                    context: 8192,
                    concurrency: 1,
                },
                PrefillAccelerationSummary::gpu_disabled_flag(),
                "prefill=gpu (reason=disabled (--no-ane-accelerate))",
            ),
            (
                ModelSummary {
                    model_type: "inkling2_loop".to_string(),
                    topology: ModelTopology::SparseMoe,
                    context: 16384,
                    concurrency: 8,
                },
                PrefillAccelerationSummary::gpu_non_dense(),
                "prefill=gpu (reason=non-dense FFN)",
            ),
            (
                ModelSummary {
                    model_type: "qwen3_5".to_string(),
                    topology: ModelTopology::Dense,
                    context: 8192,
                    concurrency: 4,
                },
                PrefillAccelerationSummary::from_ane_outcome(&AneInstallOutcome::PureGpu {
                    reason: "net gain +1.8% < 5.0% threshold".to_string(),
                    from_cache: false,
                    calibration_ms: 850.0,
                }),
                "prefill=gpu (reason=net gain +1.8% < 5.0% threshold)",
            ),
            (
                ModelSummary {
                    model_type: "qwen3_5".to_string(),
                    topology: ModelTopology::Dense,
                    context: 8192,
                    concurrency: 4,
                },
                PrefillAccelerationSummary::gpu_unsupported_family(Some(GpuFamily::Apple8)),
                "prefill=gpu (reason=unsupported family (apple8))",
            ),
        ];

        for (model, prefill_acceleration, expected_line) in cases {
            let log = StartupEntryLog {
                device: sample_device(),
                model,
                precision: PrecisionSummary {
                    weight_format: "q4g64".to_string(),
                    kv_format: "bf16".to_string(),
                    activation_format: "int8".to_string(),
                },
                prefill_acceleration,
                experts: None,
                ple: None,
                speculative: SpeculativeSummary::Off {
                    reason: "no drafter".to_string(),
                },
                prefix_cache: PrefixCacheSummary::Off,
            };
            let rendered = log.format();
            assert!(!rendered.contains('\n'), "{rendered}");
            assert!(
                rendered.contains(expected_line),
                "missing {expected_line:?} in:\n{rendered}"
            );
            assert!(
                rendered.contains("speculative=off (reason=no drafter)"),
                "{rendered}"
            );
            assert!(rendered.contains("prefix_cache=off"), "{rendered}");
        }
    }

    #[test]
    fn formats_embedded_mtp_speculative_summary() {
        let log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: "qwen3_5".to_string(),
                topology: ModelTopology::Dense,
                context: 8192,
                concurrency: 4,
            },
            precision: PrecisionSummary {
                weight_format: "q4g64-dynamic".to_string(),
                kv_format: "bf16".to_string(),
                activation_format: "bf16".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_disabled_flag(),
            experts: None,
            ple: None,
            speculative: SpeculativeSummary::Mtp { draft_tokens: 3 },
            prefix_cache: PrefixCacheSummary::Off,
        };
        let rendered = log.format();
        assert!(!rendered.contains('\n'), "{rendered}");
        assert!(
            rendered.contains("speculative=mtp (embedded, draft_tokens=3)"),
            "{rendered}"
        );
    }

    #[test]
    fn formats_expert_residency_for_dense_resident_and_streamed_moe() {
        let make_log = |experts| StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: "inkling2_loop".to_string(),
                topology: ModelTopology::SparseMoe,
                context: 16384,
                concurrency: 4,
            },
            precision: PrecisionSummary {
                weight_format: "q4g64-dynamic".to_string(),
                kv_format: "bf16".to_string(),
                activation_format: "bf16".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
            experts,
            ple: None,
            speculative: SpeculativeSummary::Off {
                reason: "no drafter".to_string(),
            },
            prefix_cache: PrefixCacheSummary::Off,
        };

        let dense_rendered = make_log(None).format();
        assert!(
            !dense_rendered.contains("experts="),
            "None must omit experts field:\n{dense_rendered}"
        );

        let resident_rendered = make_log(Some(ExpertResidencySummary::Resident)).format();
        assert!(
            resident_rendered.contains(" | experts=resident | "),
            "missing resident experts field:\n{resident_rendered}"
        );

        let resident_bytes = (3.2 * GIB as f64).round() as u64;
        let total_expert_bytes = (12.8 * GIB as f64).round() as u64;
        let streamed_rendered = make_log(Some(ExpertResidencySummary::Streamed {
            resident_bytes,
            total_expert_bytes,
            resident_slots: 768,
            total_experts: 3072,
        }))
        .format();
        assert!(
            streamed_rendered.contains(" | experts=streamed (3.2/12.8 GiB, 25% slots) | "),
            "missing streamed experts field:\n{streamed_rendered}"
        );

        // Zero total_experts must not divide by zero or panic.
        let zero_rendered = make_log(Some(ExpertResidencySummary::Streamed {
            resident_bytes: 0,
            total_expert_bytes: 0,
            resident_slots: 0,
            total_experts: 0,
        }))
        .format();
        assert!(
            zero_rendered.contains(" | experts=streamed (0.0/0.0 GiB, 0% slots) | "),
            "zero total_experts formatting failed:\n{zero_rendered}"
        );

        // Verify from_residency_plan maps both FullResident and Streamed accurately.
        let full_plan = inkling2::UmaResidencyPlan {
            mode: inkling2::ExpertResidencyMode::FullResident,
            layer_slots: vec![128; 24],
            total_experts: 24 * 128,
            expert_budget_bytes: 16 * GIB as usize,
            shared_staging_bytes: 0,
            total_pool_bytes: 12 * GIB as usize,
        };
        assert_eq!(
            ExpertResidencySummary::from_residency_plan(&full_plan),
            ExpertResidencySummary::Resident
        );

        let pool_bytes = 3 * GIB as usize;
        let staging_bytes = 256 * MIB as usize;
        let streamed_plan = inkling2::UmaResidencyPlan {
            mode: inkling2::ExpertResidencyMode::Streamed {
                resident_bytes: pool_bytes,
                total_expert_bytes: 13 * GIB as usize,
                slot_count: 768,
            },
            layer_slots: vec![32; 24],
            total_experts: 24 * 128,
            expert_budget_bytes: pool_bytes,
            shared_staging_bytes: staging_bytes,
            total_pool_bytes: pool_bytes,
        };
        assert_eq!(
            ExpertResidencySummary::from_residency_plan(&streamed_plan),
            ExpertResidencySummary::Streamed {
                resident_bytes: (pool_bytes + staging_bytes) as u64,
                total_expert_bytes: 13 * GIB,
                resident_slots: 768,
                total_experts: 24 * 128,
            }
        );
    }

    #[test]
    fn formats_byte_units_cleanly() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(4 * KIB), "4.0 KiB");
        assert_eq!(format_bytes(256 * MIB), "256.0 MiB");
        assert_eq!(format_bytes(2 * GIB), "2.0 GiB");
    }

    #[test]
    fn formats_qwen4_ple_mmap_startup_banner() {
        let log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: "qwen4_moe".to_string(),
                topology: ModelTopology::SparseMoe,
                context: 32768,
                concurrency: 4,
            },
            precision: PrecisionSummary {
                weight_format: "q4g64-dynamic".to_string(),
                kv_format: "bf16".to_string(),
                activation_format: "bf16".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
            experts: Some(ExpertResidencySummary::Resident),
            ple: Some("mmap".to_string()),
            speculative: SpeculativeSummary::Dflash2 {
                drafter: "dflash2-bf16".to_string(),
                spec_max_lanes: 8,
            },
            prefix_cache: PrefixCacheSummary::Off,
        };
        let rendered = log.format();
        assert!(!rendered.contains('\n'), "{rendered}");
        assert!(
            rendered.contains("model=qwen4_moe (sparse-moe, context=32768, concurrency=4)"),
            "{rendered}"
        );
        assert!(rendered.contains(" | ple=mmap | "), "{rendered}");
        assert!(
            rendered.contains("speculative=dflash2 (drafter=dflash2-bf16, spec_max_lanes=8)"),
            "{rendered}"
        );
    }

    #[test]
    fn formats_clover_self_spec_and_expert_residency_banners() {
        let resident_log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: "clover_moe".to_string(),
                topology: ModelTopology::SparseMoe,
                context: 65536,
                concurrency: 8,
            },
            precision: PrecisionSummary {
                weight_format: "q4g64-dynamic".to_string(),
                kv_format: "bf16".to_string(),
                activation_format: "bf16".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
            experts: Some(ExpertResidencySummary::Resident),
            ple: None,
            speculative: SpeculativeSummary::SelfSpec {
                accept_mode: "entropy".to_string(),
                width: 16,
                verify_top_k: 8,
                coreset_top_p: Some("0.90".to_string()),
                penalties: "on".to_string(),
            },
            prefix_cache: PrefixCacheSummary::On {
                page_size: 32,
                hot_budget_bytes: 4 * GIB,
                cold_tier: Some("/tmp/cold".to_string()),
            },
        };
        let rendered = resident_log.format();
        assert!(!rendered.contains('\n'), "{rendered}");
        assert!(
            rendered.contains("model=clover_moe (sparse-moe, context=65536, concurrency=8)"),
            "{rendered}"
        );
        assert!(rendered.contains(" | experts=resident | "), "{rendered}");
        assert!(
            rendered.contains(
                "speculative=self-spec (accept=entropy, width=16, e=8, coreset=0.90, penalties=on)"
            ),
            "{rendered}"
        );

        let streamed_log = StartupEntryLog {
            experts: Some(ExpertResidencySummary::Streamed {
                resident_bytes: 6 * GIB,
                total_expert_bytes: 18 * GIB,
                resident_slots: 2048,
                total_experts: 10240,
            }),
            speculative: SpeculativeSummary::SelfSpec {
                accept_mode: "exact".to_string(),
                width: 8,
                verify_top_k: 6,
                coreset_top_p: None,
                penalties: "off".to_string(),
            },
            ..resident_log
        };
        let streamed_rendered = streamed_log.format();
        assert!(
            streamed_rendered.contains(" | experts=streamed (6.0/18.0 GiB, 20% slots) | "),
            "{streamed_rendered}"
        );
        assert!(
            streamed_rendered.contains(
                "speculative=self-spec (accept=exact, width=8, e=6, coreset=off, penalties=off)"
            ),
            "{streamed_rendered}"
        );
    }

    #[test]
    fn formats_encoder_decoder_asr_startup_banner() {
        let log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: "cohere_asr_v2".to_string(),
                topology: ModelTopology::EncoderDecoder,
                context: 512,
                concurrency: 4,
            },
            precision: PrecisionSummary {
                weight_format: "q4g64-dynamic".to_string(),
                kv_format: "fp32".to_string(),
                activation_format: "fp32".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_reason("encoder-decoder ASR"),
            experts: None,
            ple: None,
            speculative: SpeculativeSummary::Off {
                reason: "encoder-decoder ASR".to_string(),
            },
            prefix_cache: PrefixCacheSummary::Off,
        };
        let rendered = log.format();
        assert!(!rendered.contains('\n'), "{rendered}");
        assert!(
            rendered.contains("model=cohere_asr_v2 (encoder-decoder, context=512, concurrency=4)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("prefill=gpu (reason=encoder-decoder ASR)"),
            "{rendered}"
        );
        assert!(rendered.contains("prefix_cache=off"), "{rendered}");
    }

    #[test]
    fn formats_deepseek_v4_flash_gguf_engram_startup_banner() {
        let ple = format_gguf_engram_summary(42 * GIB, 18 * GIB, 256 * MIB as usize);
        let log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: deepseek_v4_flash::ARCHITECTURE.to_string(),
                topology: ModelTopology::SparseMoe,
                context: 65536,
                concurrency: 8,
            },
            precision: PrecisionSummary {
                weight_format: "gguf".to_string(),
                kv_format: "fp16-dsa".to_string(),
                activation_format: "f32".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
            experts: Some(ExpertResidencySummary::Resident),
            ple: Some(ple),
            speculative: SpeculativeSummary::Off {
                reason: "no drafter".to_string(),
            },
            prefix_cache: PrefixCacheSummary::Off,
        };
        let rendered = log.format();
        assert!(!rendered.contains('\n'), "{rendered}");
        assert!(
            rendered.contains("model=deepseek41 (sparse-moe, context=65536, concurrency=8)"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "ple=nvme-iq4_nl (backbone_uma=42.0 GiB, engram_nvme=18.0 GiB, lru_cache=256.0 MiB)"
            ),
            "{rendered}"
        );
        assert!(
            !rendered.contains("vision="),
            "None vision summary must omit vision field: {rendered}"
        );

        let bf16_rendered = log.format_with_vision(Some(&VisionSummary::Active {
            precision: "bf16".to_string(),
            resident_bytes: 927 * MIB,
        }));
        assert!(!bf16_rendered.contains('\n'), "{bf16_rendered}");
        assert!(
            bf16_rendered.contains(" | vision=mmproj-bf16 (927.0 MiB) | "),
            "missing active BF16 vision summary: {bf16_rendered}"
        );

        let q8_rendered = log.format_with_vision(Some(&VisionSummary::Active {
            precision: "q8_0".to_string(),
            resident_bytes: 494 * MIB,
        }));
        assert!(
            q8_rendered.contains(" | vision=mmproj-q8_0 (494.0 MiB) | "),
            "missing active Q8_0 vision summary: {q8_rendered}"
        );

        let off_rendered = log.format_with_vision(Some(&VisionSummary::Off {
            reason: "disabled (--no-vision)".to_string(),
        }));
        assert!(
            off_rendered.contains(" | vision=off (reason=disabled (--no-vision)) | "),
            "missing disabled vision summary: {off_rendered}"
        );
    }

    #[test]
    fn formats_qwen4exp_gguf_ple_and_mmproj_startup_banner() {
        let ple = format_gguf_ple_summary(30 * GIB, 28 * GIB, 256 * MIB as usize);
        let log = StartupEntryLog {
            device: sample_device(),
            model: ModelSummary {
                model_type: qwen4::GGUF_ARCHITECTURE.to_string(),
                topology: ModelTopology::SparseMoe,
                context: 65536,
                concurrency: 4,
            },
            precision: PrecisionSummary {
                weight_format: "gguf".to_string(),
                kv_format: "bf16".to_string(),
                activation_format: "bf16".to_string(),
            },
            prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
            experts: Some(ExpertResidencySummary::Resident),
            ple: Some(ple),
            speculative: SpeculativeSummary::Off {
                reason: "no drafter".to_string(),
            },
            prefix_cache: PrefixCacheSummary::Off,
        };
        let rendered = log.format_with_vision(Some(&VisionSummary::Active {
            precision: "bf16".to_string(),
            resident_bytes: 907 * MIB,
        }));
        assert!(!rendered.contains('\n'), "{rendered}");
        assert!(
            rendered.contains("model=qwen4exp (sparse-moe, context=65536, concurrency=4)"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "ple=nvme-iq4_nl (backbone_uma=30.0 GiB, ple_nvme=28.0 GiB, lru_cache=256.0 MiB)"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains(" | vision=mmproj-bf16 (907.0 MiB) | "),
            "{rendered}"
        );

        let ple_off = format_gguf_ple_summary(30 * GIB, 0, 0);
        assert_eq!(ple_off, "off (backbone_uma=30.0 GiB)");
        let ple_bf16 =
            format_gguf_ple_summary_with_format(14 * GIB, 38 * GIB, 256 * MIB as usize, "bf16");
        assert_eq!(
            ple_bf16,
            "nvme-bf16 (backbone_uma=14.0 GiB, ple_nvme=38.0 GiB, lru_cache=256.0 MiB)"
        );
    }
}
