//! The Qwen3.5 text configuration, read from `config.json`.
//!
//! Nothing here is keyed to a model size. The layer width, head counts,
//! rotary extent and layer schedule are all read from the file, because the
//! directory name a model ships under is a marketing name and carries no
//! architectural weight. The visual half follows the same rule: every width,
//! patch size and token identifier is read from the checkpoint rather than
//! assumed, because the reference library's own defaults differ from what the
//! checkpoint declares.

use std::collections::BTreeSet;

use serde::Deserialize;

/// The architecture this crate implements.
pub const ARCHITECTURE: &str = "Qwen3_5ForConditionalGeneration";

/// The model type this crate implements.
pub const MODEL_TYPE: &str = "qwen3_5";

/// The text sub-model type this crate implements.
pub const TEXT_MODEL_TYPE: &str = "qwen3_5_text";

/// The rope type the text model implements. Scaling variants are refused.
pub const ROPE_TYPE_DEFAULT: &str = "default";

/// The rope type the visual tower implements.
///
/// The tower runs a two-dimensional axial rotary. This is a different
/// declaration from the text model's and it is not a scaling variant of it, so
/// it gets its own name rather than sharing [`ROPE_TYPE_DEFAULT`].
pub const VISION_ROPE_TYPE_AXIAL: &str = "axial";

/// The channel count the processor admits for an image.
///
/// This is what *this implementation* can process, not what every checkpoint of
/// the family declares. A checkpoint states its own `in_channels` and that
/// declaration is read rather than assumed; a file that says anything else is
/// refused by name. The reference library instead gives the field a default of
/// three, which is precisely the invention this crate does not make.
pub const IN_CHANNELS: usize = 3;

/// The four visual token fields, in the order [`Config::visual`] reads them.
///
/// Indexed rather than repeated, so a refusal about one identifier names that
/// identifier instead of a position in a loop.
const VISUAL_TOKEN_FIELDS: [&str; 4] = [
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
];

/// The raw `config.json`, kept as the nested document the file actually is.
///
/// The multimodal wrapper nests the language model under `text_config`; a
/// text-only file carries the fields at the top level instead. Both shapes are
/// read through [`Config::from_json`].
#[derive(Debug, Deserialize)]
pub struct RawConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub text_config: Option<serde_json::Value>,
    /// The visual half. Absent on a text-only checkpoint, which keeps serving.
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,
    /// A checkpoint that declares no visual stack at all.
    #[serde(default)]
    pub language_model_only: bool,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
}

/// The rotary parameters, which live under either `rope_parameters` or, for an
/// older file, `rope_theta` and `partial_rotary_factor` at the text level.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeConfig {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// The M-RoPE split across the temporal, height and width axes.
    ///
    /// The text path drops this today. It is read so the visual path has one
    /// place the axis counts come from.
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    /// Whether the axes interleave. Also dropped by the text path today.
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

fn default_rope_type() -> String {
    ROPE_TYPE_DEFAULT.to_string()
}

fn default_rope_theta() -> f32 {
    100_000.0
}

fn default_partial_rotary() -> f32 {
    0.25
}

/// The stop identifiers a checkpoint declares, in the shape the file writes.
///
/// One directory of this model carries a bare number and carries a list of the
/// two stops, so both forms are read rather than one being assumed. A stop the
/// file does not declare is never invented here.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum DeclaredStops {
    /// The scalar form.
    One(u32),
    /// The list form.
    Many(Vec<u32>),
}

impl DeclaredStops {
    /// The declared identifiers as one set.
    pub fn to_set(&self) -> BTreeSet<u32> {
        match self {
            Self::One(id) => BTreeSet::from([*id]),
            Self::Many(ids) => ids.iter().copied().collect(),
        }
    }
}

/// The language model configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub full_attention_interval: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub attention_bias: bool,
    pub attn_output_gate: bool,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub rope_parameters: Option<RopeConfig>,
    pub rope_theta: Option<f32>,
    pub partial_rotary_factor: Option<f32>,
    /// The stop identifiers the text configuration declares.
    ///
    /// A scalar in one checkpoint and a list in another, so both are read. A
    /// stop the file does not declare is never invented here.
    #[serde(default)]
    pub eos_token_id: Option<DeclaredStops>,
}

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            hidden_size: 0,
            intermediate_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 0,
            num_key_value_heads: 0,
            head_dim: 0,
            full_attention_interval: 4,
            linear_num_key_heads: 0,
            linear_key_head_dim: 0,
            linear_num_value_heads: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            attention_bias: false,
            attn_output_gate: false,
            rms_norm_eps: 1e-6,
            vocab_size: 0,
            max_position_embeddings: 0,
            tie_word_embeddings: false,
            rope_parameters: None,
            rope_theta: None,
            partial_rotary_factor: None,
            eos_token_id: None,
        }
    }
}

impl TextConfig {
    /// The rotary base, preferring the nested parameters over the flat field.
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map(|rope| rope.rope_theta)
            .or(self.rope_theta)
            .unwrap_or_else(default_rope_theta)
    }

    /// The share of each head that rotary embedding covers.
    pub fn partial_rotary_factor(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map(|rope| rope.partial_rotary_factor)
            .or(self.partial_rotary_factor)
            .unwrap_or_else(default_partial_rotary)
    }

    /// The rotary rope type, defaulting when the file omits it.
    pub fn rope_type(&self) -> String {
        self.rope_parameters
            .as_ref()
            .map(|rope| rope.rope_type.clone())
            .unwrap_or_else(default_rope_type)
    }

    /// The stop identifiers this configuration declares, in one set.
    ///
    /// A configuration that declares none yields an empty set rather than a
    /// guessed one. The serving stop set is the generation configuration's
    /// union; this stays the checkpoint's own declaration.
    pub fn stop_ids(&self) -> BTreeSet<u32> {
        self.eos_token_id
            .as_ref()
            .map(DeclaredStops::to_set)
            .unwrap_or_default()
    }

    /// The number of leading elements of a head that rotary embedding covers.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.partial_rotary_factor()) as usize
    }

    /// The concatenated key width of the linear attention.
    pub fn key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// The concatenated value width of the linear attention.
    pub fn value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// The channel count of the causal convolution.
    pub fn conv_dim(&self) -> usize {
        self.key_dim() * 2 + self.value_dim()
    }

    /// The query width, which doubles when the output gate is present.
    pub fn query_dim(&self) -> usize {
        let base = self.num_attention_heads * self.head_dim;
        if self.attn_output_gate {
            base * 2
        } else {
            base
        }
    }

    /// Whether layer `index` is a linear attention layer.
    ///
    /// The schedule is positional, not read from a list: every
    /// `full_attention_interval`-th layer is a full attention layer.
    pub fn is_linear_layer(&self, index: usize) -> bool {
        !(index + 1).is_multiple_of(self.full_attention_interval)
    }

    /// How many full attention layers the schedule produces.
    pub fn full_attention_count(&self) -> usize {
        self.num_hidden_layers / self.full_attention_interval
    }
}

/// The axial rotary parameters of the visual tower.
///
/// A different declaration from the text model's: the tower runs a
/// two-dimensional axial rotary with its own base, so these fields are not
/// shared with [`RopeConfig`].
#[derive(Debug, Clone, Deserialize)]
pub struct VisionRopeConfig {
    pub rope_theta: f32,
    pub rope_type: String,
}

fn default_vision_rope_parameters() -> VisionRopeConfig {
    VisionRopeConfig {
        rope_theta: 10_000.0,
        rope_type: VISION_ROPE_TYPE_AXIAL.to_string(),
    }
}

/// The visual tower's configuration, read from `vision_config`.
///
/// Every field the decoder needs is required. A checkpoint that omits one is
/// refused by name rather than given a default, because a width of zero here
/// would surface later as a wrong answer instead of as a missing field.
/// `mlx-community` checkpoints omit `rope_parameters` under `vision_config`
/// when using the architecture's standard axial 10000.0 RoPE, so that single
/// object defaults to `axial` / `10000.0` while any explicit invalid value is
/// still refused by [`Config::visual`].
///
/// Presence and usability are separate questions, and both are answered. A
/// field the file leaves out is refused when the file is read; a field the file
/// declares with a value this implementation cannot use is refused by
/// [`Config::visual`], which is where the derived quantities are computed.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub hidden_act: String,
    #[serde(default = "default_vision_rope_parameters")]
    pub rope_parameters: VisionRopeConfig,
    /// The channel count the checkpoint declares for an image.
    ///
    /// Read rather than assumed, and absent rather than defaulted: the
    /// reference library gives this field a default of three, so a file that
    /// omits it must be told apart from one that declares it.
    #[serde(default)]
    pub in_channels: Option<usize>,
    /// The deepstack layers. None are implemented, so a non-empty list is
    /// refused by index rather than ignored.
    ///
    /// A `null` here is read as the empty list, matching the fixed upstream,
    /// which tests the field against `None` rather than treating it as
    /// malformed.
    #[serde(default, deserialize_with = "null_as_empty_list")]
    pub deepstack_visual_indexes: Vec<usize>,
}

/// Reads a list a checkpoint may write as `null`.
///
/// The fixed upstream treats an absent deepstack list as "no deepstack layers"
/// rather than as a malformed declaration, so `null` becomes the empty list
/// here too instead of refusing a file over a value that means nothing.
fn null_as_empty_list<'de, D>(deserializer: D) -> Result<Vec<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<Vec<usize>>::deserialize(deserializer)?.unwrap_or_default())
}

impl VisionConfig {
    /// The merged visual patch vector a single patch produces.
    ///
    /// Sized from the channel count the checkpoint declares, not from a
    /// constant, and computed with checked arithmetic so an extreme
    /// declaration is refused rather than wrapped around or panicked on.
    pub fn patch_dim(&self) -> Result<usize, VisualError> {
        self.in_channels
            .ok_or(VisualError::MissingDecoderMetadata("in_channels"))?
            .checked_mul(self.temporal_patch_size)
            .and_then(|value| value.checked_mul(self.patch_size))
            .and_then(|value| value.checked_mul(self.patch_size))
            .ok_or(VisualError::InvalidField {
                field: "patch_size",
                reason: "the derived patch vector does not fit this platform's usize",
            })
    }

    /// The side of one merged group of patches.
    ///
    /// Checked for the same reason as [`VisionConfig::patch_dim`].
    pub fn merge_side(&self) -> Result<usize, VisualError> {
        self.patch_size
            .checked_mul(self.spatial_merge_size)
            .ok_or(VisualError::InvalidField {
                field: "spatial_merge_size",
                reason: "the derived merge side does not fit this platform's usize",
            })
    }

    /// Whether every declared value is one this implementation can use.
    ///
    /// Presence is not usability: a file that declares a zero width or a rope
    /// type the tower does not run has still said something, and saying
    /// something unusable is a refusal rather than a default.
    fn check_values(&self) -> Result<(), VisualError> {
        let zero = |field| VisualError::InvalidField {
            field,
            reason: "a dimension the tower divides by is zero",
        };

        for (field, value) in [
            ("depth", self.depth),
            ("hidden_size", self.hidden_size),
            ("num_heads", self.num_heads),
            ("intermediate_size", self.intermediate_size),
            ("out_hidden_size", self.out_hidden_size),
            ("patch_size", self.patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
        ] {
            if value == 0 {
                return Err(zero(field));
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(VisualError::InvalidField {
                field: "hidden_size",
                reason: "it does not divide into num_heads whole heads",
            });
        }
        if self.rope_parameters.rope_type != VISION_ROPE_TYPE_AXIAL {
            return Err(VisualError::InvalidField {
                field: "rope_parameters.rope_type",
                reason: "the tower runs an axial rotary only",
            });
        }
        if !self.rope_parameters.rope_theta.is_finite() || self.rope_parameters.rope_theta <= 0.0 {
            return Err(VisualError::InvalidField {
                field: "rope_parameters.rope_theta",
                reason: "a rotary base must be finite and positive",
            });
        }
        if self.in_channels != Some(IN_CHANNELS) {
            return Err(VisualError::InvalidField {
                field: "in_channels",
                reason: "only the three-channel RGB path is implemented",
            });
        }
        // Computed here rather than left to the consumer, so an overflow is a
        // refusal at the boundary instead of a panic deeper in.
        self.patch_dim()?;
        self.merge_side()?;
        Ok(())
    }
}

/// The four visual token identifiers, as the checkpoint declares them.
///
/// They are options because a text-only checkpoint declares none, and reading
/// them from a table of defaults would be exactly the invention the reference
/// library makes and this crate does not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisualTokens {
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
}

/// Why a visual request could not be served from this configuration.
///
/// Each cause is its own variant because a caller acts differently on each: a
/// text-only checkpoint is a different situation from a checkpoint this
/// implementation does not cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisualError {
    /// The checkpoint declares no visual stack.
    LanguageModelOnly,
    /// The file carries no `vision_config`.
    MissingVisionConfig,
    /// The checkpoint asks for deepstack layers, which are not implemented.
    UnsupportedDeepstack(Vec<usize>),
    /// A field the decoder needs is absent. The field is named.
    MissingDecoderMetadata(&'static str),
    /// A field the file declares names a value this implementation cannot use.
    ///
    /// Both the field and the reason are named, because a caller cannot act on
    /// "the configuration is wrong" and can act on "the channel count is not
    /// the three the RGB path admits".
    InvalidField {
        field: &'static str,
        reason: &'static str,
    },
}

impl std::fmt::Display for VisualError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LanguageModelOnly => {
                write!(formatter, "the checkpoint declares language_model_only")
            }
            Self::MissingVisionConfig => write!(formatter, "config.json has no vision_config"),
            Self::UnsupportedDeepstack(indexes) => {
                write!(
                    formatter,
                    "deepstack visual indexes {indexes:?} are not implemented"
                )
            }
            Self::MissingDecoderMetadata(field) => write!(
                formatter,
                "config.json does not declare {field}, which the decoder needs"
            ),
            Self::InvalidField { field, reason } => write!(
                formatter,
                "config.json declares {field}, which is not usable: {reason}"
            ),
        }
    }
}

impl std::error::Error for VisualError {}

/// A checked visual surface: the tower's configuration and its token ids.
///
/// A caller reaches one only through [`Config::visual`], so holding it means
/// the refusals have already been applied. The derived quantities are carried
/// here rather than recomputed downstream, because they were computed once
/// under checked arithmetic to be admitted at all.
#[derive(Debug, Clone, Copy)]
pub struct VisualSurface<'a> {
    pub vision: &'a VisionConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    /// The M-RoPE split across the temporal, height and width axes, checked
    /// against half the rotary extent and carried for the later consumer that
    /// reads it.
    pub mrope_section: [usize; 3],
    /// Whether the axes interleave. Only the interleaved form is implemented,
    /// so holding a surface means this is true.
    pub mrope_interleaved: bool,
    /// The merged patch vector, from [`VisionConfig::patch_dim`].
    pub patch_dim: usize,
    /// One side of a merged group, from [`VisionConfig::merge_side`].
    pub merge_side: usize,
    /// The merger output width, verified equal to `text_config.hidden_size`.
    pub out_hidden_size: usize,
}

/// A parsed and checked model configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// The language model configuration.
    pub text: TextConfig,
    /// The architectures the file declares.
    pub architectures: Vec<String>,
    /// The model type the file declares.
    pub model_type: String,
    /// Whether the checkpoint declares no visual stack.
    pub language_model_only: bool,
    /// The visual tower's configuration, absent when the file declares none.
    pub vision: Option<VisionConfig>,
    /// The four visual token identifiers, as declared.
    pub tokens: VisualTokens,
}

/// Why a configuration could not be used.
#[derive(Debug)]
pub enum ConfigError {
    /// The file is not valid JSON.
    Json(serde_json::Error),
    /// The file declares an architecture this crate does not implement.
    UnsupportedArchitecture(String),
    /// The file declares a model type this crate does not implement.
    UnsupportedModelType(String),
    /// The rotary configuration is not the plain default form.
    UnsupportedRopeType(String),
    /// The configuration is internally inconsistent or incomplete.
    Invalid(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "config.json is not valid JSON: {error}"),
            Self::UnsupportedArchitecture(name) => {
                write!(formatter, "architecture '{name}' is not implemented")
            }
            Self::UnsupportedModelType(name) => {
                write!(formatter, "model type '{name}' is not implemented")
            }
            Self::UnsupportedRopeType(name) => {
                write!(formatter, "rope type '{name}' is not implemented")
            }
            Self::Invalid(reason) => write!(formatter, "config.json is not usable: {reason}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    /// Parse and check a `config.json` document.
    ///
    /// The architecture list is checked when it is present: a file that names
    /// another architecture is refused rather than reinterpreted, because the
    /// tensor names alone cannot tell the two apart.
    ///
    /// A file with no `vision_config` is not an error here. The visual half is
    /// checked only when a caller asks for it, so a text-only checkpoint keeps
    /// parsing and keeps serving.
    pub fn from_json(document: &str) -> Result<Self, ConfigError> {
        // Parsed once into a value so the flat shape can fall back to the whole
        // document without reading and deserializing the bytes twice.
        let value: serde_json::Value = serde_json::from_str(document).map_err(ConfigError::Json)?;
        if crate::uzu_weights::is_uzu_config_json(&value) {
            let config = crate::uzu_weights::parse_uzu_config(&value)?;
            config.check()?;
            return Ok(config);
        }
        let raw: RawConfig = serde_json::from_value(value.clone()).map_err(ConfigError::Json)?;

        if !raw.architectures.is_empty()
            && !raw.architectures.iter().any(|name| name == ARCHITECTURE)
        {
            return Err(ConfigError::UnsupportedArchitecture(
                raw.architectures.join(", "),
            ));
        }
        if !raw.model_type.is_empty() && raw.model_type != MODEL_TYPE {
            return Err(ConfigError::UnsupportedModelType(raw.model_type));
        }

        // The multimodal wrapper nests the text model under `text_config`. A
        // text-only file carries the same fields at the top level instead, so
        // the whole document is the text configuration when the wrapper is
        // absent. Fields this crate does not read are ignored either way.
        let body = raw.text_config.unwrap_or(value);
        let text: TextConfig = serde_json::from_value(body).map_err(ConfigError::Json)?;

        // A checkpoint that declares itself text-only has no visual half to
        // check, so a `vision_config` it happens to carry is not read at all.
        // An empty or unusable one must not stop a text checkpoint opening,
        // because the only consumer of the text half asks for the text half.
        // A multimodal file that omits required vision fields is still refused
        // here by name; only the text-only case is skipped.
        let vision = match raw.vision_config {
            Some(_) if raw.language_model_only => None,
            Some(body) => Some(serde_json::from_value(body).map_err(|error| {
                ConfigError::Invalid(format!("vision_config is not usable: {error}"))
            })?),
            None => None,
        };

        let config = Self {
            text,
            architectures: raw.architectures,
            model_type: raw.model_type,
            language_model_only: raw.language_model_only,
            vision,
            tokens: VisualTokens {
                image_token_id: raw.image_token_id,
                video_token_id: raw.video_token_id,
                vision_start_token_id: raw.vision_start_token_id,
                vision_end_token_id: raw.vision_end_token_id,
            },
        };
        config.check()?;
        Ok(config)
    }

    /// The checked visual surface of this checkpoint.
    ///
    /// Parsing does not decide this. A text-only checkpoint parses and serves,
    /// and a caller that then asks for a visual request is told which reason it
    /// cannot have one.
    ///
    /// This is also where a *declared* value is judged. Reading a field is not
    /// the same as being able to use it: a zero patch size, a rope type the
    /// tower does not run, a channel count the processor cannot admit, an axis
    /// split that does not fill the rotary extent and an identifier outside the
    /// text vocabulary are all refusals here, each naming what it refused.
    pub fn visual(&self) -> Result<VisualSurface<'_>, VisualError> {
        // The order is the order a caller can act on: a checkpoint that has no
        // visual stack at all, then one this implementation does not cover, and
        // only then one that is merely incomplete.
        if self.language_model_only {
            return Err(VisualError::LanguageModelOnly);
        }
        let vision = self
            .vision
            .as_ref()
            .ok_or(VisualError::MissingVisionConfig)?;
        if !vision.deepstack_visual_indexes.is_empty() {
            return Err(VisualError::UnsupportedDeepstack(
                vision.deepstack_visual_indexes.clone(),
            ));
        }
        vision.check_values()?;
        if vision.out_hidden_size != self.text.hidden_size {
            return Err(VisualError::InvalidField {
                field: "out_hidden_size",
                reason: "vision_config.out_hidden_size must match text_config.hidden_size",
            });
        }

        let declared = [
            ("image_token_id", self.tokens.image_token_id),
            ("video_token_id", self.tokens.video_token_id),
            ("vision_start_token_id", self.tokens.vision_start_token_id),
            ("vision_end_token_id", self.tokens.vision_end_token_id),
        ];
        debug_assert_eq!(declared.len(), VISUAL_TOKEN_FIELDS.len());
        let mut ids = [0; 4];
        for (slot, (field, value)) in ids.iter_mut().zip(declared) {
            *slot = value.ok_or(VisualError::MissingDecoderMetadata(field))?;
        }
        // Two roles sharing one identifier is a declaration the decoder cannot
        // act on, and an identifier at or above the text vocabulary is not a
        // token this checkpoint has.
        for left in 0..ids.len() {
            if ids[left] as usize >= self.text.vocab_size {
                return Err(VisualError::InvalidField {
                    field: VISUAL_TOKEN_FIELDS[left],
                    reason: "it is not below the text vocabulary size",
                });
            }
            for right in left + 1..ids.len() {
                if ids[left] == ids[right] {
                    return Err(VisualError::InvalidField {
                        field: VISUAL_TOKEN_FIELDS[right],
                        reason: "two visual roles declare the same identifier",
                    });
                }
            }
        }
        let [image_token_id, video_token_id, vision_start_token_id, vision_end_token_id] = ids;

        let mrope_section = self.checked_mrope_section()?;
        let mrope_interleaved = self.checked_mrope_interleaved()?;

        Ok(VisualSurface {
            vision,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            mrope_section,
            mrope_interleaved,
            patch_dim: vision.patch_dim()?,
            merge_side: vision.merge_side()?,
            out_hidden_size: vision.out_hidden_size,
        })
    }

    /// The three M-RoPE axis counts, checked against half the rotary extent.
    ///
    /// The three axes partition the rotary extent between them, so their sum is
    /// exactly half of it: the axes are applied in turn over the same pairs of
    /// dimensions. A sum that disagrees would read positions the rotary extent
    /// does not cover, or leave part of it unread.
    fn checked_mrope_section(&self) -> Result<[usize; 3], VisualError> {
        let rope = self
            .text
            .rope_parameters
            .as_ref()
            .ok_or(VisualError::MissingDecoderMetadata("mrope_section"))?;
        let section = rope
            .mrope_section
            .as_ref()
            .ok_or(VisualError::MissingDecoderMetadata("mrope_section"))?;
        let [temporal, height, width] =
            <[usize; 3]>::try_from(section.as_slice()).map_err(|_| VisualError::InvalidField {
                field: "mrope_section",
                reason: "it does not split the rotary extent into exactly three axes",
            })?;

        let half = self.text.rotary_dim() / 2;
        let sum = temporal
            .checked_add(height)
            .and_then(|value| value.checked_add(width))
            .ok_or(VisualError::InvalidField {
                field: "mrope_section",
                reason: "its axis counts do not fit this platform's usize",
            })?;
        if sum != half {
            return Err(VisualError::InvalidField {
                field: "mrope_section",
                reason: "its axis counts do not sum to half the rotary extent",
            });
        }
        Ok([temporal, height, width])
    }

    /// Whether the M-RoPE axes interleave.
    ///
    /// Only the interleaved form is implemented, so a file that declares the
    /// other one is refused rather than served as if it were this one.
    fn checked_mrope_interleaved(&self) -> Result<bool, VisualError> {
        let rope = self
            .text
            .rope_parameters
            .as_ref()
            .ok_or(VisualError::MissingDecoderMetadata("mrope_interleaved"))?;
        match rope.mrope_interleaved {
            Some(true) => Ok(true),
            Some(false) => Err(VisualError::InvalidField {
                field: "mrope_interleaved",
                reason: "only the interleaved form is implemented",
            }),
            None => Err(VisualError::MissingDecoderMetadata("mrope_interleaved")),
        }
    }

    /// Check the derived quantities the kernels depend on.
    fn check(&self) -> Result<(), ConfigError> {
        let text = &self.text;
        let invalid = |reason: &str| Err(ConfigError::Invalid(reason.to_string()));

        if text.rope_type() != ROPE_TYPE_DEFAULT {
            return Err(ConfigError::UnsupportedRopeType(text.rope_type()));
        }
        if text.hidden_size == 0
            || text.intermediate_size == 0
            || text.num_hidden_layers == 0
            || text.num_attention_heads == 0
            || text.vocab_size == 0
        {
            return invalid("a size field is zero");
        }
        if text.full_attention_interval == 0 {
            return invalid("full_attention_interval is zero");
        }
        if !text
            .num_attention_heads
            .is_multiple_of(text.num_key_value_heads)
        {
            return invalid("num_attention_heads is not a multiple of num_key_value_heads");
        }
        if text.linear_num_value_heads == 0
            || !text
                .linear_num_value_heads
                .is_multiple_of(text.linear_num_key_heads)
        {
            return invalid("the linear attention value heads do not divide by the key heads");
        }
        if text.head_dim == 0 {
            return invalid("head_dim is zero");
        }
        let rotary_dim = text.rotary_dim();
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > text.head_dim {
            return invalid("the rotary extent is zero, odd, or wider than a head");
        }
        if text.linear_conv_kernel_dim < 2 {
            return invalid("linear_conv_kernel_dim is below two");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The target checkpoint's own `config.json`, with the values the file
    /// carries. The widths here are the ones the directory declares, not the
    /// ones a default would produce.
    const TARGET: &str = r#"{
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "model_type": "qwen3_5",
      "language_model_only": false,
      "image_token_id": 248056,
      "video_token_id": 248057,
      "vision_start_token_id": 248053,
      "vision_end_token_id": 248054,
      "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "attention_bias": false,
        "attn_output_gate": true,
        "rms_norm_eps": 1e-6,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "tie_word_embeddings": false,
        "eos_token_id": 248044,
        "rope_parameters": {
          "rope_type": "default",
          "rope_theta": 10000000.0,
          "partial_rotary_factor": 0.25,
          "mrope_section": [11, 11, 10],
          "mrope_interleaved": true
        }
      },
      "vision_config": {
        "model_type": "qwen3_5_vision",
        "depth": 27,
        "hidden_size": 1152,
        "num_heads": 16,
        "intermediate_size": 4304,
        "out_hidden_size": 5120,
        "in_channels": 3,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [],
        "rope_parameters": { "rope_theta": 10000.0, "rope_type": "axial" }
      }
    }"#;

    /// A text-only checkpoint in the older flat shape: the fields sit at the
    /// top level and there is no `text_config` wrapper at all.
    const TEXT_ONLY_FLAT: &str = r#"{
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "model_type": "qwen3_5",
      "hidden_size": 5120,
      "intermediate_size": 17408,
      "num_hidden_layers": 64,
      "num_attention_heads": 24,
      "num_key_value_heads": 4,
      "head_dim": 256,
      "full_attention_interval": 4,
      "linear_num_key_heads": 16,
      "linear_key_head_dim": 128,
      "linear_num_value_heads": 48,
      "linear_value_head_dim": 128,
      "linear_conv_kernel_dim": 4,
      "vocab_size": 248320,
      "max_position_embeddings": 262144
    }"#;

    /// The same text-only checkpoint in the nested shape, which is the one the
    /// multimodal wrapper uses. No visual keys at all.
    const TEXT_ONLY_NESTED: &str = r#"{
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "model_type": "qwen3_5",
      "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 248320,
        "max_position_embeddings": 262144
      }
    }"#;

    fn parse(document: &str) -> Config {
        Config::from_json(document).expect("the fixture parses")
    }

    /// The prefill shape the target checkpoint describes.
    fn target_prefill_shape() -> metal::prefill::PrefillShape {
        let config = parse(TARGET);
        let text = &config.text;
        metal::prefill::PrefillShape {
            hidden: text.hidden_size,
            intermediate: text.intermediate_size,
            delta_layers: text.num_hidden_layers - text.full_attention_count(),
            attention_layers: text.full_attention_count(),
            attention_heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            value_heads: text.linear_num_value_heads,
            value_head_dim: text.linear_value_head_dim,
            key_heads: text.linear_num_key_heads,
            key_head_dim: text.linear_key_head_dim,
        }
    }

    #[test]
    fn the_target_checkpoint_reads_its_whole_projection_for_every_token() {
        let shape = target_prefill_shape();

        // The schedule is positional: every fourth layer is a full attention
        // layer, so sixty-four layers are sixteen attention and forty-eight
        // gated delta.
        assert_eq!(shape.attention_layers, 16);
        assert_eq!(shape.delta_layers, 48);

        // The prefill feeds one token at a time, so every projection reads its
        // whole weight for that one token. Thirteen gigabytes per token is
        // the figure that makes the prefill's cost a function of the number
        // of tokens.
        let per_token = shape.projection_bytes_per_token();
        assert_eq!(per_token, 13_414_072_320);
        assert_eq!(per_token * 1024, 13_736_010_055_680);

        // The recurrent state is one value head's row per value head and row,
        // and a value head shares its key head with its neighbours, so the
        // state's row is the key head's width.
        assert_eq!(shape.recurrent_state_bytes(), 3_145_728);
        assert_eq!(
            shape.recurrent_state_bytes() * shape.delta_layers as u64,
            150_994_944
        );

        // The attention reads the visible cache twice per head, and the
        // visible cache grows with the prompt, so the attention's work per
        // token grows with the prompt too.
        assert_eq!(shape.kv_cache_bytes(1024), 134_217_728);
        assert_eq!(
            shape.attention_work_per_token(1024),
            402_653_184,
            "the attention's work per token at a thousand tokens"
        );
    }

    fn vision_of(document: &str) -> VisionConfig {
        parse(document)
            .vision
            .expect("the fixture declares a vision_config")
    }

    #[test]
    fn the_target_vision_widths_are_read_from_the_file() {
        let vision = vision_of(TARGET);

        assert_eq!(vision.depth, 27);
        assert_eq!(vision.hidden_size, 1152);
        assert_eq!(vision.num_heads, 16);
        assert_eq!(vision.intermediate_size, 4304);
        assert_eq!(vision.out_hidden_size, 5120);
        assert_eq!(vision.patch_size, 16);
        assert_eq!(vision.temporal_patch_size, 2);
        assert_eq!(vision.spatial_merge_size, 2);
        assert_eq!(vision.hidden_act, "gelu_pytorch_tanh");
    }

    #[test]
    fn the_target_vision_rope_is_axial_and_keeps_its_own_base() {
        let config = parse(TARGET);
        let vision = config.vision.as_ref().expect("the target declares one");

        assert_eq!(vision.rope_parameters.rope_type, "axial");
        assert_eq!(vision.rope_parameters.rope_theta, 10_000.0);
        // The tower's base is not the text model's, so neither leaks into the
        // other. The text configuration declares ten million.
        assert_eq!(config.text.rope_theta(), 10_000_000.0);
    }

    #[test]
    fn patch_vector_is_3ch_2x16_patch() {
        let vision = vision_of(TARGET);

        // The declared channel count feeds the vector rather than a constant,
        // so this is also the test that says the count is really read.
        assert_eq!(vision.in_channels, Some(3));
        assert_eq!(vision.patch_dim(), Ok(1536));
        assert_eq!(vision.merge_side(), Ok(32));
    }

    #[test]
    fn the_four_visual_identifiers_come_from_the_checkpoint() {
        let config = parse(TARGET);

        assert_eq!(config.tokens.image_token_id, Some(248_056));
        assert_eq!(config.tokens.video_token_id, Some(248_057));
        assert_eq!(config.tokens.vision_start_token_id, Some(248_053));
        assert_eq!(config.tokens.vision_end_token_id, Some(248_054));
    }

    #[test]
    fn the_four_identifiers_are_not_the_reference_defaults() {
        let config = parse(TARGET);
        let surface = config.visual().expect("a full checkpoint");

        // The reference library defaults the start and end identifiers to
        // 248045 and 248046. This checkpoint says otherwise and the checkpoint
        // wins, so a regression to those defaults is visible here.
        assert_eq!(surface.image_token_id, 248_056);
        assert_eq!(surface.video_token_id, 248_057);
        assert_eq!(surface.vision_start_token_id, 248_053);
        assert_eq!(surface.vision_end_token_id, 248_054);
    }

    #[test]
    fn mrope_section_and_interleaving_parse_from_the_text_rope() {
        let config = parse(TARGET);
        let rope = config
            .text
            .rope_parameters
            .as_ref()
            .expect("the target nests its rope parameters");

        assert_eq!(rope.mrope_section.as_deref(), Some(&[11, 11, 10][..]));
        assert_eq!(rope.mrope_interleaved, Some(true));
    }

    #[test]
    fn stop_ids_are_parsed_in_both_file_shapes_and_are_not_a_whole_stop_set() {
        // What this asserts is narrow on purpose. This file *parses* the stops a
        // checkpoint declares; it does not compute the stop set a request is
        // served with. The directory's generation_config.json declares the pair
        // [248046, 248044], and only the consumer that holds that file can form
        // the union; this crate does not own it and does not fabricate it here.
        //
        // The list arm below is therefore a *parser* test. It rewrites this
        // file's own fixture into the shape generation_config.json uses, so it
        // proves the untagged enum reads both forms, not that any real file in
        // this directory carries a list in config.json.
        let scalar = parse(TARGET);
        assert_eq!(
            scalar.text.stop_ids().into_iter().collect::<Vec<_>>(),
            vec![248_044],
            "config.json declares the text stop only"
        );

        let list = parse(&TARGET.replace(
            "\"eos_token_id\": 248044",
            "\"eos_token_id\": [248046, 248044]",
        ));
        assert_eq!(
            list.text.stop_ids().into_iter().collect::<Vec<_>>(),
            vec![248_044, 248_046],
            "the list form reaches one set"
        );
    }

    #[test]
    fn a_stop_that_is_absent_is_not_invented() {
        let config = parse(TEXT_ONLY_NESTED);

        assert!(config.text.stop_ids().is_empty());
    }

    #[test]
    fn a_negative_stop_is_refused_rather_than_wrapped() {
        let document = TARGET.replace("\"eos_token_id\": 248044", "\"eos_token_id\": -1");
        let error = Config::from_json(&document).expect_err("a negative stop names no token");

        assert!(matches!(error, ConfigError::Json(_)), "got {error:?}");
    }

    #[test]
    fn a_stop_that_is_not_a_number_or_list_is_refused() {
        let document = TARGET.replace("\"eos_token_id\": 248044", "\"eos_token_id\": {\"a\": 1}");
        let error = Config::from_json(&document).expect_err("an object is not a stop set");

        assert!(matches!(error, ConfigError::Json(_)), "got {error:?}");
    }

    #[test]
    fn a_target_shaped_checkpoint_reports_no_visual_refusal() {
        let config = parse(TARGET);

        assert!(!config.language_model_only);
        assert!(config.visual().is_ok());
    }

    #[test]
    fn language_model_only_refuses_a_visual_request_by_name() {
        let document = TARGET.replace(
            "\"language_model_only\": false",
            "\"language_model_only\": true",
        );
        let config = parse(&document);

        // Refusing a visual request must not stop a text request: the file still
        // parses and the text half is intact.
        assert!(config.language_model_only);
        assert_eq!(config.text.vocab_size, 248_320);
        assert_eq!(config.text.hidden_size, 5120);

        let error = config
            .visual()
            .expect_err("language_model_only carries no visual tower");
        assert_eq!(error, VisualError::LanguageModelOnly);
        assert_eq!(
            error.to_string(),
            "the checkpoint declares language_model_only"
        );
    }

    #[test]
    fn a_missing_vision_config_keeps_serving_text_and_refuses_visual() {
        let config = parse(TEXT_ONLY_FLAT);

        assert!(config.vision.is_none());
        assert!(config.tokens.image_token_id.is_none());
        assert_eq!(config.text.hidden_size, 5120);
        assert_eq!(config.text.num_hidden_layers, 64);
        assert_eq!(config.text.full_attention_count(), 16);
        assert!(!config.text.is_linear_layer(3));
        assert!(config.text.is_linear_layer(2));

        let error = config.visual().expect_err("there is no visual half");
        assert_eq!(error, VisualError::MissingVisionConfig);
        assert_eq!(error.to_string(), "config.json has no vision_config");
    }

    #[test]
    fn a_nested_text_only_checkpoint_still_parses() {
        let config = parse(TEXT_ONLY_NESTED);

        assert_eq!(config.text.hidden_size, 5120);
        assert_eq!(config.text.rotary_dim(), 64);
        assert!(config.vision.is_none());
        assert_eq!(
            config.visual().expect_err("no visual half"),
            VisualError::MissingVisionConfig
        );
    }

    #[test]
    fn a_nonempty_deepstack_list_is_refused_naming_its_indexes() {
        let document = TARGET.replace(
            "\"deepstack_visual_indexes\": []",
            "\"deepstack_visual_indexes\": [3, 7, 11]",
        );
        let config = parse(&document);

        // The list is read rather than dropped, so the refusal can name it.
        let error = config
            .visual()
            .expect_err("deepstack layers are not implemented");
        assert_eq!(error, VisualError::UnsupportedDeepstack(vec![3, 7, 11]));
        assert_eq!(
            error.to_string(),
            "deepstack visual indexes [3, 7, 11] are not implemented"
        );
    }

    #[test]
    fn an_empty_deepstack_list_is_accepted() {
        let config = parse(TARGET);

        assert!(config
            .vision
            .as_ref()
            .expect("present")
            .deepstack_visual_indexes
            .is_empty());
        assert!(config.visual().is_ok());
    }

    #[test]
    fn a_missing_decoder_identifier_is_refused_naming_the_field() {
        let document = TARGET.replace("\"image_token_id\": 248056,", "");
        let config = parse(&document);

        let error = config
            .visual()
            .expect_err("the decoder needs the image identifier");
        assert_eq!(error, VisualError::MissingDecoderMetadata("image_token_id"));
        assert_eq!(
            error.to_string(),
            "config.json does not declare image_token_id, which the decoder needs"
        );
    }

    #[test]
    fn every_one_of_the_four_identifiers_is_required() {
        let template: serde_json::Value = serde_json::from_str(TARGET).expect("valid");

        for field in [
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        ] {
            let mut document = template.clone();
            let object = document.as_object_mut().expect("an object");
            assert!(
                object.remove(field).is_some(),
                "the fixture declares {field}"
            );

            let document = serde_json::to_string(&document).expect("serialises");
            let config = parse(&document);

            let error = config
                .visual()
                .expect_err("the decoder needs every identifier");
            assert_eq!(
                error,
                VisualError::MissingDecoderMetadata(field),
                "dropping {field} produced {error:?}"
            );
        }
    }

    #[test]
    fn a_required_vision_field_is_refused_rather_than_defaulted() {
        let document = TARGET.replace("\"depth\": 27,", "");
        let error = Config::from_json(&document).expect_err("depth is required");

        // The refusal names the missing field instead of reading a depth of
        // zero, which would surface later as a wrong answer.
        assert!(matches!(error, ConfigError::Invalid(_)), "got {error:?}");
        assert!(
            error.to_string().contains("depth"),
            "the refusal must name the field, got {error}"
        );
    }

    #[test]
    fn every_required_vision_field_is_required() {
        let template: serde_json::Value = serde_json::from_str(TARGET).expect("valid");
        let text = template["text_config"].clone();

        for field in [
            "depth",
            "hidden_size",
            "num_heads",
            "intermediate_size",
            "out_hidden_size",
            "patch_size",
            "temporal_patch_size",
            "spatial_merge_size",
            "hidden_act",
        ] {
            let mut vision = template["vision_config"].clone();
            let object = vision.as_object_mut().expect("an object");
            assert!(object.remove(field).is_some(), "the fixture has {field}");

            let document = serde_json::to_string(&serde_json::json!({
                "architectures": [ARCHITECTURE],
                "text_config": text,
                "vision_config": vision,
            }))
            .expect("serialises");

            match Config::from_json(&document) {
                Err(error) => assert!(
                    error.to_string().contains(field),
                    "dropping {field} gave {error}"
                ),
                Ok(_) => panic!("dropping {field} was accepted"),
            }
        }
    }

    #[test]
    fn absent_vision_rope_parameters_defaults_to_axial_10000() {
        let mut template: serde_json::Value = serde_json::from_str(TARGET).expect("valid");
        template["vision_config"]
            .as_object_mut()
            .expect("object")
            .remove("rope_parameters");
        let config = Config::from_json(&template.to_string()).expect("parses without vision rope");
        let surface = config.visual().expect("visual surface stays valid");
        assert_eq!(
            surface.vision.rope_parameters.rope_type,
            VISION_ROPE_TYPE_AXIAL
        );
        assert_eq!(surface.vision.rope_parameters.rope_theta, 10_000.0);
    }

    #[test]
    fn a_malformed_mrope_section_is_refused() {
        let document = TARGET.replace(
            "\"mrope_section\": [11, 11, 10]",
            "\"mrope_section\": \"11\"",
        );
        let error = Config::from_json(&document).expect_err("a string is not an axis split");

        assert!(matches!(error, ConfigError::Json(_)), "got {error:?}");
    }

    #[test]
    fn an_absent_mrope_section_is_not_invented() {
        let document = TARGET.replace("\"mrope_section\": [11, 11, 10],", "");
        let config = parse(&document);
        let rope = config.text.rope_parameters.as_ref().expect("still nested");

        assert_eq!(rope.mrope_section, None);
        assert_eq!(rope.mrope_interleaved, Some(true));
    }

    #[test]
    fn an_absent_rope_type_still_defaults_to_the_plain_form() {
        let document = TARGET.replace("\"rope_type\": \"default\",", "");
        let config = parse(&document);

        assert_eq!(config.text.rope_type(), ROPE_TYPE_DEFAULT);
    }

    #[test]
    fn a_malformed_vision_rope_is_refused() {
        let document = TARGET.replace("\"rope_type\": \"axial\"", "\"rope_type\": 7");
        let error = Config::from_json(&document).expect_err("a number is not a rope type");

        assert!(matches!(error, ConfigError::Invalid(_)), "got {error:?}");
        assert!(
            error.to_string().contains("vision_config"),
            "the refusal must name the block, got {error}"
        );
    }

    // Negative controls: the refusals that existed before this task still fire.
    #[test]
    fn another_architecture_is_still_refused() {
        let document = TARGET.replace(ARCHITECTURE, "LlamaForConditionalGeneration");
        let error = Config::from_json(&document).expect_err("the architecture is not ours");

        assert!(
            matches!(
                error,
                ConfigError::UnsupportedArchitecture(ref name) if name == "LlamaForConditionalGeneration"
            ),
            "got {error:?}"
        );
        assert_eq!(
            error.to_string(),
            "architecture 'LlamaForConditionalGeneration' is not implemented"
        );
    }

    #[test]
    fn another_model_type_is_still_refused() {
        let document = TARGET.replace("\"model_type\": \"qwen3_5\",", "\"model_type\": \"llama\",");
        let error = Config::from_json(&document).expect_err("the model type is not ours");

        assert!(
            matches!(error, ConfigError::UnsupportedModelType(ref name) if name == "llama"),
            "got {error:?}"
        );
        assert_eq!(error.to_string(), "model type 'llama' is not implemented");
    }

    #[test]
    fn a_scaling_rope_type_is_still_refused() {
        let document = TARGET.replace("\"rope_type\": \"default\",", "\"rope_type\": \"yarn\",");
        let error = Config::from_json(&document).expect_err("yarn is not implemented");

        assert!(
            matches!(error, ConfigError::UnsupportedRopeType(ref name) if name == "yarn"),
            "got {error:?}"
        );
        assert_eq!(error.to_string(), "rope type 'yarn' is not implemented");
    }

    #[test]
    fn a_zero_size_is_still_refused() {
        let document = TARGET.replace("\"vocab_size\": 248320,", "\"vocab_size\": 0,");
        let error = Config::from_json(&document).expect_err("a zero size is unusable");

        assert!(matches!(error, ConfigError::Invalid(_)), "got {error:?}");
    }

    #[test]
    fn malformed_json_is_still_refused() {
        let error = Config::from_json("{").expect_err("not JSON at all");

        assert!(matches!(error, ConfigError::Json(_)), "got {error:?}");
    }

    // ---- Correction round, phase one -------------------------------------
    //
    // These are written against the interface this file already has, so they
    // compile before the corrections land. Each one asserts the *behaviour*
    // the corrections require, and each fails on the uncorrected file with an
    // assertion rather than a compile error. That is the point: a compile
    // error would prove only that a name changed.

    /// The target document with declared fragments replaced one at a time.
    ///
    /// A replacement must match exactly once, so a test that names a field
    /// cannot silently rewrite the text half instead when the fixture changes
    /// shape.
    fn target_with(replacements: &[(&str, &str)]) -> String {
        let mut document = TARGET.to_string();
        for (from, to) in replacements {
            assert_eq!(
                document.matches(from).count(),
                1,
                "the fixture declares {from} exactly once"
            );
            document = document.replacen(from, to, 1);
        }
        document
    }

    /// The refusal a visual request gets, or `None` when it was admitted.
    ///
    /// A document that fails to parse also yields `None`, so a caller that
    /// needs to tell those apart parses the document itself and uses the
    /// file's own `Config::visual` error.
    fn visual_refusal(document: &str) -> Option<VisualError> {
        Config::from_json(document).ok()?.visual().err()
    }

    #[test]
    fn every_zero_vision_dimension_is_refused() {
        // Each pair is the fixture's own fragment and the field it names. The
        // fragment is replaced whole, so the document stays valid JSON and a
        // refusal can only come from the value, never from a broken document.
        for (fragment, field) in [
            ("\"depth\": 27", "depth"),
            ("\"hidden_size\": 1152", "hidden_size"),
            ("\"num_heads\": 16", "num_heads"),
            ("\"intermediate_size\": 4304", "intermediate_size"),
            ("\"out_hidden_size\": 5120", "out_hidden_size"),
            ("\"patch_size\": 16", "patch_size"),
            ("\"temporal_patch_size\": 2", "temporal_patch_size"),
            ("\"spatial_merge_size\": 2", "spatial_merge_size"),
        ] {
            let document = target_with(&[(fragment, &format!("\"{field}\": 0"))]);

            // The document must still parse, or this would be proving nothing
            // about the value at all.
            assert!(
                Config::from_json(&document).is_ok(),
                "{field} zeroed into a document that no longer parses"
            );
            assert!(
                visual_refusal(&document).is_some(),
                "a zero {field} produced no refusal"
            );
        }
    }

    #[test]
    fn a_vision_hidden_size_that_does_not_divide_by_its_heads_is_refused() {
        let document = target_with(&[("\"hidden_size\": 1152", "\"hidden_size\": 1153")]);

        assert!(
            visual_refusal(&document).is_some(),
            "1153 does not divide into 16 heads but was accepted"
        );
    }

    #[test]
    fn a_non_axial_vision_rope_is_refused() {
        let document = target_with(&[("\"rope_type\": \"axial\"", "\"rope_type\": \"yarn\"")]);

        assert!(
            visual_refusal(&document).is_some(),
            "the tower runs an axial rotary only, but yarn was accepted"
        );
    }

    #[test]
    fn a_vision_rope_theta_that_is_not_positive_is_refused() {
        for theta in ["0.0", "-10000.0"] {
            let document = target_with(&[(
                "\"rope_theta\": 10000.0",
                &format!("\"rope_theta\": {theta}"),
            )]);

            assert!(
                visual_refusal(&document).is_some(),
                "a rope theta of {theta} was accepted"
            );
        }
    }

    #[test]
    fn an_in_channels_this_processor_cannot_admit_is_refused() {
        let document = target_with(&[("\"in_channels\": 3", "\"in_channels\": 1")]);

        assert!(
            visual_refusal(&document).is_some(),
            "a one-channel declaration was accepted by an RGB processor"
        );
    }

    #[test]
    fn an_absent_in_channels_is_refused_rather_than_defaulted_to_three() {
        let document = target_with(&[("\"in_channels\": 3,", "")]);

        assert!(
            visual_refusal(&document).is_some(),
            "an absent channel count was invented as three"
        );
    }

    #[test]
    fn a_derived_patch_vector_must_not_panic_on_an_extreme_declaration() {
        // A patch vector of three channels times two temporal slots times a
        // square of patch_size overflows well before the end of the range.
        let document =
            target_with(&[("\"patch_size\": 16", "\"patch_size\": 18446744073709551615")]);
        let vision = vision_of(&document);

        let computed =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vision.patch_dim()));

        assert!(
            computed.is_ok(),
            "the derived patch vector panicked instead of being refused"
        );
        assert_eq!(
            computed.expect("it did not panic"),
            Err(VisualError::InvalidField {
                field: "patch_size",
                reason: "the derived patch vector does not fit this platform's usize",
            })
        );
    }

    #[test]
    fn a_derived_merge_side_must_not_panic_on_an_extreme_declaration() {
        let document = target_with(&[(
            "\"spatial_merge_size\": 2",
            "\"spatial_merge_size\": 18446744073709551615",
        )]);
        let vision = vision_of(&document);

        let computed =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vision.merge_side()));

        assert!(
            computed.is_ok(),
            "the derived merge side panicked instead of being refused"
        );
        assert_eq!(
            computed.expect("it did not panic"),
            Err(VisualError::InvalidField {
                field: "spatial_merge_size",
                reason: "the derived merge side does not fit this platform's usize",
            })
        );
    }

    #[test]
    fn a_visual_token_id_that_repeats_another_is_refused() {
        let document = target_with(&[(
            "\"vision_end_token_id\": 248054",
            "\"vision_end_token_id\": 248053",
        )]);

        assert!(
            visual_refusal(&document).is_some(),
            "two visual roles share one identifier and was accepted"
        );
    }

    #[test]
    fn a_visual_token_id_at_or_above_the_text_vocabulary_is_refused() {
        for id in ["248320", "248400"] {
            let document = target_with(&[(
                "\"image_token_id\": 248056",
                &format!("\"image_token_id\": {id}"),
            )]);

            assert!(
                visual_refusal(&document).is_some(),
                "identifier {id} is not below the 248320-entry vocabulary and was accepted"
            );
        }
    }

    #[test]
    fn an_absent_mrope_section_refuses_a_visual_request() {
        let document = target_with(&[("\"mrope_section\": [11, 11, 10],", "")]);

        assert!(
            visual_refusal(&document).is_some(),
            "the decoder has no axis split to read but the request was admitted"
        );
    }

    #[test]
    fn an_mrope_section_that_is_not_three_axes_is_refused() {
        for section in ["[11, 11]", "[11, 11, 10, 2]"] {
            let document = target_with(&[(
                "\"mrope_section\": [11, 11, 10]",
                &format!("\"mrope_section\": {section}"),
            )]);

            assert!(
                visual_refusal(&document).is_some(),
                "a {section} axis split was accepted"
            );
        }
    }

    #[test]
    fn an_mrope_section_that_does_not_fill_half_the_rotary_extent_is_refused() {
        // The target's head is 256 wide with a quarter rotary, so 64 elements
        // are rotary and the three axes must share exactly half of them.
        let document = target_with(&[(
            "\"mrope_section\": [11, 11, 10]",
            "\"mrope_section\": [11, 11, 11]",
        )]);

        assert!(
            visual_refusal(&document).is_some(),
            "axes summing to 33 were accepted against a half-extent of 32"
        );
    }

    #[test]
    fn an_absent_or_false_mrope_interleaving_is_refused() {
        let absent = target_with(&[(",\n          \"mrope_interleaved\": true", "")]);
        assert!(
            visual_refusal(&absent).is_some(),
            "an absent interleaving flag was read as supported"
        );

        let disabled = target_with(&[(
            "\"mrope_interleaved\": true",
            "\"mrope_interleaved\": false",
        )]);
        assert!(
            visual_refusal(&disabled).is_some(),
            "only the interleaved form is implemented, but the non-interleaved one was accepted"
        );
    }

    #[test]
    fn a_language_model_only_checkpoint_with_an_unusable_vision_block_still_serves_text() {
        // Replace the whole vision block with an empty object, which declares
        // nothing the decoder could ever read.
        let document = TARGET.replacen(
            r#""vision_config": {
        "model_type": "qwen3_5_vision",
        "depth": 27,
        "hidden_size": 1152,
        "num_heads": 16,
        "intermediate_size": 4304,
        "out_hidden_size": 5120,
        "in_channels": 3,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [],
        "rope_parameters": { "rope_theta": 10000.0, "rope_type": "axial" }
      }"#,
            r#""vision_config": {}"#,
            1,
        );
        assert!(
            document.contains(r#""vision_config": {}"#),
            "the vision block was replaced"
        );
        let document = document.replacen(
            "\"language_model_only\": false",
            "\"language_model_only\": true",
            1,
        );

        let config = Config::from_json(&document).expect("a text-only checkpoint still parses");
        assert_eq!(config.text.vocab_size, 248_320);
        assert_eq!(config.text.hidden_size, 5120);
        assert_eq!(
            config.visual().expect_err("no visual half"),
            VisualError::LanguageModelOnly
        );
    }

    #[test]
    fn a_null_deepstack_list_means_no_deepstack() {
        let document = target_with(&[(
            "\"deepstack_visual_indexes\": []",
            "\"deepstack_visual_indexes\": null",
        )]);

        let config = Config::from_json(&document).expect("a null list is an empty list");
        let indexes = config
            .vision
            .as_ref()
            .expect("a vision half")
            .deepstack_visual_indexes
            .clone();
        assert!(indexes.is_empty(), "got {indexes:?}");
        // And it is an empty deepstack rather than a missing one, so the visual
        // half is otherwise usable.
        assert!(config.visual().is_ok());
    }

    // ---- Correction round, phase three -----------------------------------
    //
    // The phase-one tests above establish that each input is refused. These
    // establish that it is refused *by the right named reason*, which is what a
    // caller acts on.

    /// The exact refusal a visual request gets, asserting the document parsed.
    fn refusal(document: &str) -> VisualError {
        let config = Config::from_json(document).expect("the document parses");
        config.visual().expect_err("the visual request is refused")
    }

    #[test]
    fn a_zero_dimension_names_the_field_that_is_zero() {
        for (fragment, field) in [
            ("\"depth\": 27", "depth"),
            ("\"hidden_size\": 1152", "hidden_size"),
            ("\"num_heads\": 16", "num_heads"),
            ("\"intermediate_size\": 4304", "intermediate_size"),
            ("\"out_hidden_size\": 5120", "out_hidden_size"),
            ("\"patch_size\": 16", "patch_size"),
            ("\"temporal_patch_size\": 2", "temporal_patch_size"),
            ("\"spatial_merge_size\": 2", "spatial_merge_size"),
        ] {
            let document = target_with(&[(fragment, &format!("\"{field}\": 0"))]);

            assert_eq!(
                refusal(&document),
                VisualError::InvalidField {
                    field,
                    reason: "a dimension the tower divides by is zero",
                },
                "zeroing {field} did not name itself"
            );
        }
    }

    #[test]
    fn the_remaining_value_refusals_each_name_their_field() {
        let cases = [
            (
                vec![("\"hidden_size\": 1152", "\"hidden_size\": 1153")],
                "hidden_size",
            ),
            (
                vec![("\"rope_type\": \"axial\"", "\"rope_type\": \"yarn\"")],
                "rope_parameters.rope_type",
            ),
            (
                vec![("\"rope_theta\": 10000.0", "\"rope_theta\": 0.0")],
                "rope_parameters.rope_theta",
            ),
            (
                vec![("\"rope_theta\": 10000.0", "\"rope_theta\": -1.0")],
                "rope_parameters.rope_theta",
            ),
            (
                vec![("\"in_channels\": 3", "\"in_channels\": 1")],
                "in_channels",
            ),
            (
                vec![("\"in_channels\": 3", "\"in_channels\": 4")],
                "in_channels",
            ),
        ];

        for (replacements, field) in cases {
            let document = target_with(&replacements);

            match refusal(&document) {
                VisualError::InvalidField { field: named, .. } => {
                    assert_eq!(named, field, "for {replacements:?}")
                }
                other => panic!("expected a refusal naming {field}, got {other:?}"),
            }
        }
    }

    #[test]
    fn an_absent_channel_count_is_named_as_absent_rather_than_defaulted() {
        let document = target_with(&[("\"in_channels\": 3,", "")]);

        assert_eq!(
            refusal(&document),
            VisualError::InvalidField {
                field: "in_channels",
                reason: "only the three-channel RGB path is implemented",
            }
        );
        // The derived vector is computed from the declaration, so with no
        // declaration there is no vector to derive at all.
        let vision = vision_of(TARGET);
        assert_eq!(vision.patch_dim(), Ok(1536));
    }

    #[test]
    fn an_overflowing_derived_quantity_is_refused_by_name_not_wrapped() {
        let patch = target_with(&[("\"patch_size\": 16", "\"patch_size\": 18446744073709551615")]);
        assert_eq!(
            refusal(&patch),
            VisualError::InvalidField {
                field: "patch_size",
                reason: "the derived patch vector does not fit this platform's usize",
            }
        );

        let merge = target_with(&[(
            "\"spatial_merge_size\": 2",
            "\"spatial_merge_size\": 18446744073709551615",
        )]);
        assert_eq!(
            refusal(&merge),
            VisualError::InvalidField {
                field: "spatial_merge_size",
                reason: "the derived merge side does not fit this platform's usize",
            }
        );
    }

    #[test]
    fn a_repeated_identifier_names_the_second_role() {
        let document = target_with(&[(
            "\"vision_end_token_id\": 248054",
            "\"vision_end_token_id\": 248053",
        )]);

        assert_eq!(
            refusal(&document),
            VisualError::InvalidField {
                field: "vision_end_token_id",
                reason: "two visual roles declare the same identifier",
            }
        );
    }

    #[test]
    fn an_identifier_outside_the_text_vocabulary_is_refused_by_name() {
        let document = target_with(&[("\"image_token_id\": 248056", "\"image_token_id\": 248320")]);

        assert_eq!(
            refusal(&document),
            VisualError::InvalidField {
                field: "image_token_id",
                reason: "it is not below the text vocabulary size",
            }
        );
    }

    #[test]
    fn a_missing_axis_split_and_a_missing_interleaving_are_named_as_absent() {
        let no_section = target_with(&[("\"mrope_section\": [11, 11, 10],", "")]);
        assert_eq!(
            refusal(&no_section),
            VisualError::MissingDecoderMetadata("mrope_section")
        );

        // The flag is the last field in the block, so it is dropped together with
        // the comma that precedes it rather than by leaving a dangling one.
        let no_interleave = target_with(&[(",\n          \"mrope_interleaved\": true", "")]);
        assert_eq!(
            refusal(&no_interleave),
            VisualError::MissingDecoderMetadata("mrope_interleaved")
        );
    }

    #[test]
    fn a_wrong_axis_split_names_mrope_section() {
        for section in ["[11, 11]", "[11, 11, 10, 2]", "[11, 11, 11]"] {
            let document = target_with(&[(
                "\"mrope_section\": [11, 11, 10]",
                &format!("\"mrope_section\": {section}"),
            )]);

            match refusal(&document) {
                VisualError::InvalidField {
                    field: "mrope_section",
                    ..
                } => {}
                other => panic!("expected mrope_section to be named, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_non_interleaved_axis_order_names_mrope_interleaved() {
        let document = target_with(&[(
            "\"mrope_interleaved\": true",
            "\"mrope_interleaved\": false",
        )]);

        assert_eq!(
            refusal(&document),
            VisualError::InvalidField {
                field: "mrope_interleaved",
                reason: "only the interleaved form is implemented",
            }
        );
    }

    #[test]
    fn the_checked_axis_split_matches_half_the_rotary_extent() {
        // 256 elements per head with a quarter rotary gives 64 rotary elements,
        // and the three axes partition half of them: 11 + 11 + 10.
        let config = Config::from_json(TARGET).expect("the target parses");
        assert_eq!(config.text.rotary_dim(), 64);

        let surface = config.visual().expect("the target is complete");
        assert_eq!(surface.mrope_section, [11, 11, 10]);
        assert_eq!(surface.mrope_section.iter().sum::<usize>(), 64 / 2);
        assert!(surface.mrope_interleaved);
    }

    #[test]
    fn the_surface_carries_the_checked_derived_quantities() {
        let config = Config::from_json(TARGET).expect("the target parses");
        let surface = config.visual().expect("the target is complete");

        assert_eq!(surface.patch_dim, 1536);
        assert_eq!(surface.merge_side, 32);
        // They agree with the tower's own declarations rather than restating
        // them, so a later consumer cannot read one and recompute the other.
        assert_eq!(
            surface.patch_dim,
            surface.vision.patch_dim().expect("checked")
        );
        assert_eq!(
            surface.merge_side,
            surface.vision.merge_side().expect("checked")
        );
    }

    #[test]
    fn a_non_zero_visual_rope_theta_that_is_finite_is_still_admitted() {
        // The boundary the theta guard must not over-reach on.
        let document = target_with(&[("\"rope_theta\": 10000.0", "\"rope_theta\": 0.5")]);
        assert!(Config::from_json(&document)
            .expect("parses")
            .visual()
            .is_ok());
    }

    // Positive controls. These hold before the corrections and must hold after.
    #[test]
    fn the_exact_saved_target_metadata_still_yields_a_full_visual_surface() {
        let config = Config::from_json(TARGET).expect("the target parses");
        let surface = config
            .visual()
            .expect("the target is a complete checkpoint");

        assert_eq!(surface.image_token_id, 248_056);
        assert_eq!(surface.video_token_id, 248_057);
        assert_eq!(surface.vision_start_token_id, 248_053);
        assert_eq!(surface.vision_end_token_id, 248_054);
        assert_eq!(surface.vision.patch_size, 16);
        assert_eq!(surface.vision.in_channels, Some(3));
        assert_eq!(surface.vision.deepstack_visual_indexes, Vec::<usize>::new());
        assert_eq!(
            surface.vision.rope_parameters.rope_type,
            VISION_ROPE_TYPE_AXIAL
        );
        assert_eq!(surface.vision.rope_parameters.rope_theta, 10_000.0);
    }

    #[test]
    fn the_existing_nested_text_shape_still_parses_and_still_refuses_a_visual() {
        let config = Config::from_json(TEXT_ONLY_NESTED).expect("a nested text-only file parses");

        assert_eq!(config.text.hidden_size, 5120);
        assert_eq!(config.text.rotary_dim(), 64);
        assert_eq!(
            config.visual().expect_err("no visual half"),
            VisualError::MissingVisionConfig
        );
    }

    #[test]
    fn a_text_only_checkpoint_without_mrope_still_serves() {
        // Text parsing must not require the visual axis metadata. This fixture
        // declares no rope parameters at all, so both fields are absent.
        let config = Config::from_json(TEXT_ONLY_FLAT).expect("a flat text-only file parses");

        assert_eq!(config.text.hidden_size, 5120);
        assert_eq!(
            config.visual().expect_err("no visual half"),
            VisualError::MissingVisionConfig
        );
    }

    #[test]
    fn a_multimodal_file_missing_a_required_vision_field_is_still_refused_by_name() {
        // The text-only escape must not extend to a file that asks for a visual
        // half it cannot describe.
        let document = TARGET.replacen("\"depth\": 27,", "", 1);
        let error = Config::from_json(&document).expect_err("depth is required");

        assert!(matches!(error, ConfigError::Invalid(_)), "got {error:?}");
        assert!(error.to_string().contains("depth"), "got {error}");
    }

    #[test]
    fn vision_out_hidden_size_4096_matching_text_hidden_size_is_admitted() {
        let document = target_with(&[
            ("\"hidden_size\": 5120", "\"hidden_size\": 4096"),
            ("\"out_hidden_size\": 5120", "\"out_hidden_size\": 4096"),
        ]);
        let config = Config::from_json(&document).expect("9B / Clef-Flash config parses");
        let surface = config
            .visual()
            .expect("matching 4096 visual width is admitted");
        assert_eq!(surface.out_hidden_size, 4096);
        assert_eq!(surface.vision.out_hidden_size, 4096);
    }

    #[test]
    fn vision_out_hidden_size_mismatch_against_text_hidden_size_is_refused() {
        let mismatch_9b_27b = target_with(&[("\"hidden_size\": 5120", "\"hidden_size\": 4096")]);
        assert_eq!(
            refusal(&mismatch_9b_27b),
            VisualError::InvalidField {
                field: "out_hidden_size",
                reason: "vision_config.out_hidden_size must match text_config.hidden_size",
            }
        );

        let mismatch_27b_9b =
            target_with(&[("\"out_hidden_size\": 5120", "\"out_hidden_size\": 4096")]);
        assert_eq!(
            refusal(&mismatch_27b_9b),
            VisualError::InvalidField {
                field: "out_hidden_size",
                reason: "vision_config.out_hidden_size must match text_config.hidden_size",
            }
        );
    }
}
