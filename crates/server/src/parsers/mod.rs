//! Parsing the model's native tool-call output into OpenAI tool calls.
//!
//! The engine emits raw text deltas; the server owns the model-specific
//! output formats, because tool markers must never be hard-coded into the
//! engine. This module holds the shared seam: one parser trait, the
//! assembler that renders parsed calls into OpenAI shapes, and the
//! selection point for the model family the server was started with.
//!
//! Each output format lives in its own sibling module named after the format it parses.
//! Supporting a future template family means one new sibling module here
//! and one arm in [`parser_for_current_model`] — the assembler, the
//! protocol layer, and the engine trait do not change.
//!
//! Failure policy (coordinator-ruled): a block the stream ends on before
//! it closes is truncated, never a call, and truncation wins over
//! `tool_choice` enforcement; structurally malformed blocks fail the request
//! with a named error, while syntactically valid calls for unoffered tool
//! names pass through with best-effort JSON parameter parsing so agent
//! harnesses can return a tool error and let the model self-correct.

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::engine::{FinishReason, ToolSpec};
use crate::protocol::{tool_call_json, CompletionStop, ResolvedToolChoice};

pub mod deepseek_v4;
pub mod hy4_opensource;
pub mod minicpm5_xml;
pub mod mistral_tools;
pub mod muse_glimmer_atem;
pub mod qwen_xml;

const NUMERIC_EFFORT_STRS: [&str; 101] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32",
    "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48",
    "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64",
    "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80",
    "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95", "96",
    "97", "98", "99", "100",
];

/// Native assistant output format emitted by the served model's chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Qwen `<think>...</think>` reasoning and `<tool_call><function=...>...</tool_call>` XML.
    #[default]
    QwenXml,
    /// Qwen4 `<think>...</think>` reasoning and `<tool_call><function=...>...</tool_call>` XML
    /// with native `off` / `low` / `medium` / `high` / `xhigh` reasoning effort levels.
    Qwen4,
    /// Hy4 `<think:opensource>...</think:opensource>` reasoning and
    /// `<tool_calls:opensource><tool_call:opensource>...` tool calls.
    Hy4Opensource,
    /// MiniCPM5 `<think>...</think>` reasoning and
    /// `<function name="..."><param name="...">...</param></function>` XML tool calls.
    MiniCpm5Xml,
    /// Muse Glimmer 1.5 recipient-channel (`to=self` / `to=commentary` /
    /// `to=<tool>` / `to=user`) reasoning and `<atem:function_calls>` XML tool calls.
    MuseGlimmer,
    /// DeepSeek-V4.1 `<think>...</think>` reasoning and DSML
    /// `<｜DSML｜ calls>...</｜DSML｜ calls>` parallel tool calls.
    DeepSeekV4,
    /// Mistral 5 `[THINK]...[/THINK]` reasoning and JSON-native
    /// `[TOOL_CALLS]<name>[ARGS]<json>` tool calls.
    MistralLarge5,
}

/// Error returned when parsing a string into [`OutputFormat`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseOutputFormatError(String);

impl fmt::Display for ParseOutputFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown output format '{}'", self.0)
    }
}

impl std::error::Error for ParseOutputFormatError {}

/// Validation strictness when parsing `reasoning_effort` / `effort` JSON values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortValidationPolicy {
    /// Reject any unrecognized value with HTTP 400.
    Strict,
    /// Reject non-strings and numeric values, while tolerating unknown
    /// non-numeric strings on legacy non-`DeepSeekV4`/non-`MuseGlimmer` formats.
    TolerateUnknownNonNumericOnLegacy,
}

impl OutputFormat {
    /// Stable canonical identifier for this output format.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QwenXml => "qwen_xml",
            Self::Qwen4 => "qwen4",
            Self::Hy4Opensource => "hy4_opensource",
            Self::MiniCpm5Xml => "minicpm5_xml",
            Self::MuseGlimmer => "muse_glimmer",
            Self::DeepSeekV4 => "deepseek_v4",
            Self::MistralLarge5 => "mistral_large5",
        }
    }

    /// Whether this format accepts integer `0..=100` reasoning effort values.
    pub const fn supports_numeric_reasoning_effort(self) -> bool {
        matches!(self, Self::DeepSeekV4)
    }

    /// Accepted `reasoning_effort` string aliases for this format.
    ///
    /// Note: [`Self::DeepSeekV4`] additionally accepts integer levels `1..=100`
    /// as JSON integers or strings.
    pub fn reasoning_efforts(self) -> &'static [&'static str] {
        match self {
            Self::QwenXml | Self::MiniCpm5Xml => {
                &["none", "minimal", "low", "medium", "high", "xhigh", "max"]
            }
            Self::Qwen4 => &[
                "off", "none", "no_think", "minimal", "low", "medium", "high", "xhigh", "max",
            ],
            Self::Hy4Opensource => &[
                "no_think", "none", "minimal", "low", "medium", "high", "xhigh", "max",
            ],
            Self::MuseGlimmer => &["low", "medium", "high", "xhigh"],
            Self::DeepSeekV4 => &[
                "none", "off", "no_think", "0", "minimal", "low", "medium", "high", "xhigh", "max",
            ],
            Self::MistralLarge5 => &["none", "minimal", "low", "high", "max"],
        }
    }

    /// Normalize a wire `reasoning_effort` / `reasoning.effort` string into
    /// `(enable_thinking_override, canonical_effort)` for this output format.
    ///
    /// Returns `None` if `raw` is not a recognized effort level for this format.
    pub fn normalize_reasoning_effort(
        self,
        raw: &str,
    ) -> Option<(Option<bool>, Option<&'static str>)> {
        match self {
            Self::QwenXml | Self::MiniCpm5Xml => match raw {
                "none" | "no_think" => Some((Some(false), None)),
                "minimal" | "low" => Some((None, Some("low"))),
                "medium" => Some((None, Some("medium"))),
                "high" | "xhigh" | "max" => Some((None, Some("xhigh"))),
                _ => None,
            },
            Self::Qwen4 => match raw.trim().to_ascii_lowercase().as_str() {
                "off" | "none" | "no_think" => Some((Some(false), Some("off"))),
                "minimal" | "low" => Some((None, Some("low"))),
                "medium" => Some((None, Some("medium"))),
                "high" => Some((None, Some("high"))),
                "xhigh" | "max" => Some((None, Some("xhigh"))),
                _ => None,
            },
            Self::Hy4Opensource => match raw {
                "none" | "no_think" => Some((Some(false), Some("no_think"))),
                "minimal" | "low" => Some((None, Some("low"))),
                "medium" => Some((None, Some("medium"))),
                "high" => Some((None, Some("high"))),
                "xhigh" | "max" => Some((None, Some("max"))),
                _ => None,
            },
            Self::MuseGlimmer => match raw {
                "low" => Some((None, Some("low"))),
                "medium" => Some((None, Some("medium"))),
                "high" => Some((None, Some("high"))),
                "xhigh" => Some((None, Some("xhigh"))),
                _ => None,
            },
            Self::DeepSeekV4 => normalize_deepseek_v4_effort_str(raw),
            Self::MistralLarge5 => match raw {
                "none" | "minimal" | "low" => Some((None, Some("low"))),
                "high" => Some((None, Some("high"))),
                "max" => Some((None, Some("max"))),
                _ => None,
            },
        }
    }

    /// Normalize an Anthropic `output_config.effort` value for this output format.
    ///
    /// For [`OutputFormat::MuseGlimmer`], maps Anthropic's `"max"` wire level
    /// onto `"xhigh"` alongside `"low"` / `"medium"` / `"high"` / `"xhigh"`,
    /// returning `None` for any unsupported level so the caller can reject it
    /// with HTTP 400. Other formats delegate to [`Self::normalize_reasoning_effort`].
    pub fn normalize_anthropic_effort(
        self,
        raw: &str,
    ) -> Option<(Option<bool>, Option<&'static str>)> {
        match self {
            Self::MuseGlimmer => match raw {
                "low" => Some((None, Some("low"))),
                "medium" => Some((None, Some("medium"))),
                "high" => Some((None, Some("high"))),
                "xhigh" | "max" => Some((None, Some("xhigh"))),
                _ => None,
            },
            other => other.normalize_reasoning_effort(raw),
        }
    }

    /// Parse and normalize a JSON `reasoning_effort` / `effort` value across
    /// Chat Completions, Responses, and Anthropic Messages.
    ///
    /// For [`Self::DeepSeekV4`], accepts JSON integers `0..=100` (strictly
    /// rejecting floats such as `50.0` or `50.5`, negatives, and `> 100`) and
    /// valid numeric/alias strings. For all other formats, rejects non-strings
    /// and numeric strings with a descriptive error string.
    pub fn normalize_reasoning_effort_value(
        self,
        value: &Value,
        param: &str,
        anthropic_mode: bool,
        policy: EffortValidationPolicy,
    ) -> Result<(Option<bool>, Option<&'static str>), String> {
        if self == Self::DeepSeekV4 {
            return match value {
                Value::Number(num) => {
                    if num.is_f64() {
                        return Err(format!(
                            "'{param}' must be an integer 0..=100, numeric string '0'..'100', or alias none/off/no_think/minimal/low/medium/high/xhigh/max; floats are not allowed"
                        ));
                    }
                    if let Some(u) = num.as_u64() {
                        if u == 0 {
                            return Ok((Some(false), None));
                        }
                        if u <= 100 {
                            return Ok((None, Some(NUMERIC_EFFORT_STRS[u as usize])));
                        }
                    }
                    Err(format!(
                        "'{param}' integer value must be within 0..=100 for DeepSeek-V4"
                    ))
                }
                Value::String(s) => self.normalize_reasoning_effort(s).ok_or_else(|| {
                    format!(
                        "'{param}' value '{s}' is invalid for DeepSeek-V4; expected integer 0..=100, numeric string '0'..'100', or alias none/off/no_think/minimal/low/medium/high/xhigh/max"
                    )
                }),
                _ => Err(format!(
                    "'{param}' must be an integer 0..=100 or a valid effort string"
                )),
            };
        }

        let Some(text) = value.as_str() else {
            return Err(format!("'{param}' must be a string"));
        };
        let normalized = if anthropic_mode {
            self.normalize_anthropic_effort(text)
        } else {
            self.normalize_reasoning_effort(text)
        };
        if let Some(res) = normalized {
            return Ok(res);
        }
        if matches!(self, Self::MuseGlimmer | Self::MistralLarge5) {
            let allowed = if self == Self::MuseGlimmer {
                if anthropic_mode {
                    "low, medium, high, xhigh, max"
                } else {
                    "low, medium, high, xhigh"
                }
            } else {
                "none, minimal, low, high, max"
            };
            return Err(format!(
                "'{param}' must be one of {allowed}; the current model supports no other values"
            ));
        }
        if policy == EffortValidationPolicy::Strict || looks_numeric_effort(text) {
            return Err(format!(
                "'{param}' must be one of {}; the current model supports no other values",
                self.reasoning_efforts().join(", ")
            ));
        }
        Ok((None, None))
    }

    /// Whether an assistant generation starts inside an open `<think>` (or
    /// `<think:opensource>`) region at token 0.
    pub fn request_starts_in_thinking(
        self,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> bool {
        if enable_thinking == Some(false) {
            return false;
        }
        match self {
            Self::DeepSeekV4 => !reasoning_effort.is_some_and(|raw| {
                matches!(self.normalize_reasoning_effort(raw), Some((Some(false), _)))
            }),
            Self::Qwen4 => !reasoning_effort.is_some_and(|raw| {
                matches!(self.normalize_reasoning_effort(raw), Some((Some(false), _)))
            }),
            Self::MistralLarge5 => !matches!(reasoning_effort, Some("no_think" | "none" | "low")),
            _ => !matches!(reasoning_effort, Some("no_think" | "none")),
        }
    }
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OutputFormat {
    type Err = ParseOutputFormatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen_xml" | "qwenxml" | "qwen3_5" | "qwen3.5" => Ok(Self::QwenXml),
            "qwen4" | "qwen4_moe" | "qwen4exp" => Ok(Self::Qwen4),
            "hy4_opensource" | "hy4opensource" | "hy4" => Ok(Self::Hy4Opensource),
            "minicpm5_xml" | "minicpm5xml" | "minicpm5" => Ok(Self::MiniCpm5Xml),
            "muse_glimmer" | "museglimmer" => Ok(Self::MuseGlimmer),
            "deepseek_v4" | "deepseekv4" | "deepseek41" | "deepseek-v4" | "deepseek_v4_flash" => {
                Ok(Self::DeepSeekV4)
            }
            "mistral_large5" | "mistrallarge5" | "mistral5" => Ok(Self::MistralLarge5),
            _ => Err(ParseOutputFormatError(s.to_owned())),
        }
    }
}

fn looks_numeric_effort(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let unsigned = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    unsigned.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && (trimmed.parse::<i64>().is_ok() || trimmed.parse::<f64>().is_ok())
}

fn normalize_deepseek_v4_effort_str(raw: &str) -> Option<(Option<bool>, Option<&'static str>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "none" | "off" | "no_think" | "0" => return Some((Some(false), None)),
        "minimal" | "low" => return Some((None, Some("25"))),
        "medium" => return Some((None, Some("50"))),
        "high" => return Some((None, Some("75"))),
        "xhigh" => return Some((None, Some("90"))),
        "max" => return Some((None, Some("100"))),
        _ => {}
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let parsed = trimmed.parse::<u16>().ok()?;
        if parsed == 0 {
            return Some((Some(false), None));
        }
        if parsed <= 100 {
            return Some((None, Some(NUMERIC_EFFORT_STRS[parsed as usize])));
        }
    }
    None
}

/// Arguments recovered for one native tool call.
///
/// XML-style tool formats extract raw string parameter values that
/// [`Assembler`] resolves against the declared JSON Schema via [`typed_value`],
/// whereas JSON-native formats preserve exact JSON types verbatim without
/// heuristic string re-parsing.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedArguments {
    /// Raw `(parameter_name, raw_text_value)` pairs from XML-style tool blocks.
    XmlStrings(Vec<(String, String)>),
    /// Pre-typed JSON object from JSON-native tool blocks.
    JsonObject(serde_json::Map<String, Value>),
}

/// One parsed native call.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: ParsedArguments,
}

impl ParsedCall {
    /// Construct an XML-style call whose parameter values remain raw strings
    /// for schema-driven decoding in [`Assembler`].
    pub fn xml(name: impl Into<String>, parameters: Vec<(String, String)>) -> Self {
        Self {
            name: name.into(),
            arguments: ParsedArguments::XmlStrings(parameters),
        }
    }

    /// Construct a JSON-native call whose object arguments are preserved
    /// verbatim without [`typed_value`] re-parsing.
    pub fn json(name: impl Into<String>, object: serde_json::Map<String, Value>) -> Self {
        Self {
            name: name.into(),
            arguments: ParsedArguments::JsonObject(object),
        }
    }
}

/// One parsed parameter carrying an optional explicit wire string-vs-JSON flag
/// (such as DSML `string="true|false"`).
#[derive(Debug, Clone, PartialEq)]
pub struct TypedParameter {
    pub name: String,
    pub value: String,
    pub is_string: Option<bool>,
}

/// One parsed native call preserving per-parameter typing hints.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedParsedCall {
    pub name: String,
    pub parameters: Vec<TypedParameter>,
}

/// A structural problem in a native call block.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolParseError {
    Malformed(String),
}

/// One piece of output a parser recovered from the raw stream.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Reasoning(String),
    Content(String),
    Call(ParsedCall),
}

/// Typed variant of [`Outcome`] preserving explicit wire typing hints when
/// provided by the parser (e.g. DSML `string="true|false"`).
#[derive(Debug, Clone, PartialEq)]
pub enum TypedOutcome {
    Reasoning(String),
    Content(String),
    Call(TypedParsedCall),
    JsonCall {
        name: String,
        arguments: serde_json::Map<String, Value>,
    },
}

impl From<Outcome> for TypedOutcome {
    fn from(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Reasoning(r) => Self::Reasoning(r),
            Outcome::Content(c) => Self::Content(c),
            Outcome::Call(call) => match call.arguments {
                ParsedArguments::XmlStrings(parameters) => Self::Call(TypedParsedCall {
                    name: call.name,
                    parameters: parameters
                        .into_iter()
                        .map(|(name, value)| TypedParameter {
                            name,
                            value,
                            is_string: None,
                        })
                        .collect(),
                }),
                ParsedArguments::JsonObject(arguments) => Self::JsonCall {
                    name: call.name,
                    arguments,
                },
            },
        }
    }
}

/// A parsed call rendered for the OpenAI wire.
#[derive(Debug, Clone)]
pub enum OutEvent {
    Content(String),
    Reasoning(String),
    /// A rendered `delta.tool_calls` entry.
    ToolCall(Value),
}

/// Why a tool output failed; the caller maps each to a named error.
#[derive(Debug, Clone)]
pub enum ToolError {
    Malformed(String),
    Unsatisfied { choice: String },
}

/// A stable identifier for one parsed call.
pub fn new_call_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed) & 0xff_ffff;
    format!("call_{nanos:016x}{serial:06x}")
}

/// A streaming parser for one model family's native output.
///
/// `feed` returns everything the accumulated stream provably contains;
/// parsers hold back a suffix that could still hide a split marker, and
/// `finish` flushes that tail. The boolean in `finish` reports a truncated,
/// unclosed block (an incomplete tool-call block or a partial closing marker
/// dropped at EOF).
pub trait NativeToolParser: Send {
    fn feed(&mut self, delta: &str) -> Result<Vec<Outcome>, ToolParseError>;
    fn finish(self: Box<Self>) -> (Vec<Outcome>, bool);

    /// Streaming feed preserving optional per-parameter typing hints.
    fn feed_typed(&mut self, delta: &str) -> Result<Vec<TypedOutcome>, ToolParseError> {
        Ok(self
            .feed(delta)?
            .into_iter()
            .map(TypedOutcome::from)
            .collect())
    }

    /// Finish stream preserving optional per-parameter typing hints.
    fn finish_typed(self: Box<Self>) -> (Vec<TypedOutcome>, bool) {
        let (outcomes, truncated) = self.finish();
        (
            outcomes.into_iter().map(TypedOutcome::from).collect(),
            truncated,
        )
    }
}

/// The native output parser for the default Qwen XML template format.
pub fn parser_for_current_model(starts_in_thinking: bool) -> Box<dyn NativeToolParser> {
    parser_for_format(OutputFormat::QwenXml, starts_in_thinking)
}

/// Select the streaming native output parser for `format`.
pub fn parser_for_format(
    format: OutputFormat,
    starts_in_thinking: bool,
) -> Box<dyn NativeToolParser> {
    parser_for_request(format, starts_in_thinking, true)
}

/// Select the streaming native output parser for one request.
///
/// For `QwenXml`, `Qwen4`, `DeepSeekV4`, and `MistralLarge5`, native tool-block
/// parsing is enabled only when `parse_tools` is true so literal tool tags in
/// prose never fail requests without offered tools. Other model formats keep
/// their native delimiter parsers unchanged.
pub fn parser_for_request(
    format: OutputFormat,
    starts_in_thinking: bool,
    parse_tools: bool,
) -> Box<dyn NativeToolParser> {
    match format {
        OutputFormat::QwenXml | OutputFormat::Qwen4 => Box::new(
            qwen_xml::QwenXmlToolParser::new(starts_in_thinking).with_tool_parsing(parse_tools),
        ),
        OutputFormat::Hy4Opensource => Box::new(hy4_opensource::Hy4OpensourceToolParser::new(
            starts_in_thinking,
        )),
        OutputFormat::MiniCpm5Xml => {
            Box::new(minicpm5_xml::MiniCpm5XmlToolParser::new(starts_in_thinking))
        }
        OutputFormat::MuseGlimmer => Box::new(muse_glimmer_atem::MuseGlimmerAtemParser::new(
            starts_in_thinking,
        )),
        OutputFormat::DeepSeekV4 => Box::new(
            deepseek_v4::DeepSeekV4ToolParser::new(starts_in_thinking)
                .with_tool_parsing(parse_tools),
        ),
        OutputFormat::MistralLarge5 => Box::new(
            mistral_tools::MistralToolsParser::new(starts_in_thinking)
                .with_tool_parsing(parse_tools),
        ),
    }
}

/// Converts parsed output into OpenAI tool calls with the response shapes.
///
/// The tool set offered to the model decides parameter schema decoding:
/// calls matching an offered tool decode parameters against its JSON Schema,
/// while calls naming a function outside `offered` pass through with `schema
/// = None` (best-effort JSON parsing) so clients can handle unknown tools.
pub struct Assembler {
    parser: Option<Box<dyn NativeToolParser>>,
    offered: Vec<ToolSpec>,
    choice: ResolvedToolChoice,
    call_count: usize,
}

impl Assembler {
    pub fn new(
        offered: Vec<ToolSpec>,
        choice: ResolvedToolChoice,
        parser: Box<dyn NativeToolParser>,
    ) -> Self {
        Self {
            parser: Some(parser),
            offered,
            choice,
            call_count: 0,
        }
    }

    /// Turn one raw engine delta into response events.
    pub fn on_text(&mut self, delta: &str) -> Result<Vec<OutEvent>, ToolError> {
        let mut events = Vec::new();
        let outcomes = self
            .parser
            .as_mut()
            .expect("the parser is consumed only by finish")
            .feed_typed(delta)
            .map_err(|error| match error {
                ToolParseError::Malformed(detail) => ToolError::Malformed(detail),
            })?;
        for outcome in outcomes {
            match outcome {
                TypedOutcome::Reasoning(text) if !text.is_empty() => {
                    events.push(OutEvent::Reasoning(text));
                }
                TypedOutcome::Content(text) if !text.is_empty() => {
                    events.push(OutEvent::Content(text));
                }
                TypedOutcome::Call(call) => events.push(OutEvent::ToolCall(self.render(call))),
                TypedOutcome::JsonCall { name, arguments } => {
                    events.push(OutEvent::ToolCall(self.render_json(&name, arguments)));
                }
                _ => {}
            }
        }
        Ok(events)
    }

    /// Flush the tail and decide the finish reason.
    ///
    /// A block truncated by the generation budget (`FinishReason::Length`) —
    /// whether an unclosed tool call or a dropped partial closing marker — wins
    /// over everything: it must never masquerade as a complete call, so the
    /// response reports `length`. When the engine stopped naturally at EOS
    /// (`FinishReason::Stop`) with an unclosed tool-call marker, never fabricate
    /// `length`: return `tool_calls` if earlier calls completed, enforce
    /// `required`/named choices honestly, or report `stop` otherwise.
    pub fn finish(
        &mut self,
        engine_reason: FinishReason,
    ) -> Result<(Vec<OutEvent>, CompletionStop), ToolError> {
        let parser = self.parser.take().expect("finish is called at most once");
        let (trailing, truncated) = parser.finish_typed();
        let mut events = Vec::new();
        for outcome in trailing {
            match outcome {
                TypedOutcome::Reasoning(text) if !text.is_empty() => {
                    events.push(OutEvent::Reasoning(text));
                }
                TypedOutcome::Content(text) if !text.is_empty() => {
                    events.push(OutEvent::Content(text));
                }
                _ => {}
            }
        }
        let stop = if truncated && engine_reason == FinishReason::Length {
            CompletionStop::Length
        } else if self.call_count > 0 {
            CompletionStop::ToolCalls
        } else {
            match &self.choice {
                ResolvedToolChoice::Required => {
                    return Err(ToolError::Unsatisfied {
                        choice: "required".to_string(),
                    });
                }
                ResolvedToolChoice::Named(name) => {
                    return Err(ToolError::Unsatisfied {
                        choice: format!("function '{name}'"),
                    });
                }
                _ => match engine_reason {
                    FinishReason::Stop => CompletionStop::Stop,
                    FinishReason::Length => CompletionStop::Length,
                },
            }
        };
        Ok((events, stop))
    }

    fn render(&mut self, call: TypedParsedCall) -> Value {
        let schema = self
            .offered
            .iter()
            .find(|tool| tool.name == call.name)
            .and_then(|tool| tool.parameters.as_ref());
        let mut arguments = serde_json::Map::new();
        for param in call.parameters {
            let decoded = match param.is_string {
                Some(true) => Value::String(param.value),
                Some(false) => {
                    serde_json::from_str(&param.value).unwrap_or(Value::String(param.value))
                }
                None => typed_value(&param.name, param.value, schema),
            };
            arguments.insert(param.name, decoded);
        }
        self.render_json(&call.name, arguments)
    }

    fn render_json(&mut self, name: &str, arguments: serde_json::Map<String, Value>) -> Value {
        let index = self.call_count;
        self.call_count += 1;
        tool_call_json(
            index,
            &new_call_id(),
            name,
            &Value::Object(arguments).to_string(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StringSchemaMode {
    /// Only `"string"` is permitted (`"type": "string"` or `"type": ["string"]`).
    StringOnly,
    /// Only `"string"` and `"null"` are permitted (array `type` or `anyOf`/`oneOf`).
    NullableString,
    /// Non-string, mixed union, or undeclared schema.
    Other,
}

fn classify_string_schema(property: &Value) -> StringSchemaMode {
    if let Some(kind) = property.get("type") {
        if let Some(s) = kind.as_str() {
            return if s == "string" {
                if property.get("nullable").and_then(Value::as_bool) == Some(true) {
                    StringSchemaMode::NullableString
                } else {
                    StringSchemaMode::StringOnly
                }
            } else {
                StringSchemaMode::Other
            };
        }
        if let Some(types) = kind.as_array() {
            return classify_type_names(types.iter().filter_map(Value::as_str), types.len());
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(variants) = property.get(union_key).and_then(Value::as_array) {
            let names = variants
                .iter()
                .filter_map(|variant| variant.get("type").and_then(Value::as_str));
            let mode = classify_type_names(names, variants.len());
            if mode != StringSchemaMode::Other {
                return mode;
            }
        }
    }
    StringSchemaMode::Other
}

fn classify_type_names<'a>(names: impl Iterator<Item = &'a str>, total: usize) -> StringSchemaMode {
    let mut saw_string = false;
    let mut saw_null = false;
    let mut count = 0usize;
    for name in names {
        count += 1;
        match name {
            "string" => saw_string = true,
            "null" => saw_null = true,
            _ => return StringSchemaMode::Other,
        }
    }
    if count != total || !saw_string {
        return StringSchemaMode::Other;
    }
    if saw_null {
        StringSchemaMode::NullableString
    } else {
        StringSchemaMode::StringOnly
    }
}

/// Decode a raw parameter value by its JSON Schema type.
///
/// A parameter declared `string` (including `["string"]`) stays a string, so
/// the model writing `123` for a string parameter keeps the text `123`. A
/// nullable string (`["string", "null"]`, or `anyOf`/`oneOf` over `string`
/// and `null`) decodes `"null"` as JSON `null` and keeps every other value as
/// a string. Every other declared type is parsed as JSON; when that fails the
/// raw text is kept rather than dropping the parameter, and an undeclared type
/// gets the same best-effort parse.
fn typed_value(parameter: &str, raw: String, schema: Option<&Value>) -> Value {
    let mode = schema
        .and_then(|schema| schema.get("properties"))
        .and_then(|properties| properties.get(parameter))
        .map(classify_string_schema)
        .unwrap_or(StringSchemaMode::Other);
    match mode {
        StringSchemaMode::StringOnly => Value::String(raw),
        StringSchemaMode::NullableString => {
            if raw == "null" {
                Value::Null
            } else {
                Value::String(raw)
            }
        }
        StringSchemaMode::Other => serde_json::from_str(&raw).unwrap_or(Value::String(raw)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let mut text = format!("<tool_call>\n<function={name}>\n");
        for (parameter, value) in parameters {
            text.push_str(&format!("<parameter={parameter}>\n{value}\n</parameter>\n"));
        }
        text.push_str("</function>\n</tool_call>\n");
        text
    }

    #[test]
    fn the_assembler_renders_calls_with_ids_and_schema_types() {
        let offered = vec![ToolSpec {
            name: "weather".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "number"},
                },
            })),
        }];
        let mut assembler = Assembler::new(
            offered,
            ResolvedToolChoice::Auto,
            parser_for_current_model(false),
        );
        let text = block("weather", &[("city", "123"), ("days", "3")]);
        let events = assembler.on_text(&text).unwrap();
        match &events[0] {
            OutEvent::ToolCall(call) => {
                assert!(call["id"].as_str().unwrap().starts_with("call_"));
                assert_eq!(call["index"], 0);
                assert_eq!(call["type"], "function");
                let arguments: Value =
                    serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
                assert_eq!(arguments["city"], "123", "declared string stays text");
                assert_eq!(arguments["days"], 3, "declared number is parsed");
            }
            other => panic!("expected a tool call, got {other:?}"),
        }
        let (_, stop) = assembler.finish(FinishReason::Stop).unwrap();
        assert_eq!(stop, CompletionStop::ToolCalls);
    }

    #[test]
    fn an_unknown_function_passes_through_with_best_effort_args() {
        let offered = vec![ToolSpec {
            name: "weather".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                },
            })),
        }];
        let call_text = block(
            "nope",
            &[("count", "3"), ("flag", "true"), ("city", "lisbon")],
        );
        for choice in [
            ResolvedToolChoice::Auto,
            ResolvedToolChoice::Required,
            ResolvedToolChoice::Named("weather".into()),
        ] {
            let mut assembler =
                Assembler::new(offered.clone(), choice, parser_for_current_model(false));
            let events = assembler.on_text(&call_text).unwrap();
            assert_eq!(events.len(), 1);
            match &events[0] {
                OutEvent::ToolCall(call) => {
                    assert_eq!(call["function"]["name"], "nope");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(args["count"], 3);
                    assert_eq!(args["flag"], true);
                    assert_eq!(args["city"], "lisbon");
                }
                other => panic!("expected a tool call, got {other:?}"),
            }
            let (_, stop) = assembler.finish(FinishReason::Stop).unwrap();
            assert_eq!(stop, CompletionStop::ToolCalls);
        }
    }

    #[test]
    fn duplicate_parameters_keep_last_value_across_schema_and_unknown_tools() {
        let offered = vec![ToolSpec {
            name: "weather".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
            })),
        }];
        let mut assembler = Assembler::new(
            offered,
            ResolvedToolChoice::Auto,
            parser_for_current_model(false),
        );
        let events = assembler
            .on_text(&block(
                "weather",
                &[
                    ("city", "porto"),
                    ("days", "1"),
                    ("city", "lisbon"),
                    ("days", "5"),
                ],
            ))
            .unwrap();
        match &events[0] {
            OutEvent::ToolCall(call) => {
                let args: Value =
                    serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
                assert_eq!(args["city"], "lisbon");
                assert_eq!(args["days"], 5);
            }
            other => panic!("expected a tool call, got {other:?}"),
        }
        let (_, stop) = assembler.finish(FinishReason::Stop).unwrap();
        assert_eq!(stop, CompletionStop::ToolCalls);
    }

    #[test]
    fn truncation_wins_over_required_and_unsatisfied_fails_named() {
        let offered = vec![ToolSpec {
            name: "weather".to_string(),
            description: None,
            parameters: None,
        }];
        let whole = block("weather", &[]);
        let mut assembler = Assembler::new(
            offered.clone(),
            ResolvedToolChoice::Required,
            parser_for_current_model(false),
        );
        assembler.on_text(&whole[..whole.len() - 6]).unwrap();
        let (_, stop) = assembler.finish(FinishReason::Length).unwrap();
        assert_eq!(stop, CompletionStop::Length, "truncation takes precedence");

        let mut assembler = Assembler::new(
            offered,
            ResolvedToolChoice::Named("weather".into()),
            parser_for_current_model(false),
        );
        let error = assembler.finish(FinishReason::Stop).unwrap_err();
        assert!(matches!(error, ToolError::Unsatisfied { .. }));

        let mut assembler = Assembler::new(
            Vec::new(),
            ResolvedToolChoice::Auto,
            parser_for_current_model(false),
        );
        let (_, stop) = assembler.finish(FinishReason::Stop).unwrap();
        assert_eq!(stop, CompletionStop::Stop);
    }

    #[test]
    fn unclosed_tool_call_at_eos_never_fabricates_length() {
        let offered = vec![ToolSpec {
            name: "weather".to_string(),
            description: None,
            parameters: None,
        }];
        let whole = block("weather", &[]);
        let unclosed = &whole[..whole.len() - 6];

        // 1. Auto choice + unclosed block + EOS -> Stop (never Length).
        let mut auto_asm = Assembler::new(
            offered.clone(),
            ResolvedToolChoice::Auto,
            parser_for_current_model(false),
        );
        auto_asm.on_text(unclosed).unwrap();
        let (_, stop) = auto_asm.finish(FinishReason::Stop).unwrap();
        assert_eq!(stop, CompletionStop::Stop);

        // 2. Prior complete call + trailing unclosed block + EOS -> ToolCalls.
        let mut partial_asm = Assembler::new(
            offered.clone(),
            ResolvedToolChoice::Auto,
            parser_for_current_model(false),
        );
        let events = partial_asm.on_text(&format!("{whole}{unclosed}")).unwrap();
        assert_eq!(events.len(), 1);
        let (_, stop) = partial_asm.finish(FinishReason::Stop).unwrap();
        assert_eq!(stop, CompletionStop::ToolCalls);

        // 3. Required choice + unclosed block + EOS -> Unsatisfied (no valid call).
        let mut req_asm = Assembler::new(
            offered,
            ResolvedToolChoice::Required,
            parser_for_current_model(false),
        );
        req_asm.on_text(unclosed).unwrap();
        let err = req_asm.finish(FinishReason::Stop).unwrap_err();
        assert!(matches!(err, ToolError::Unsatisfied { .. }));
    }

    #[test]
    fn call_ids_are_unique() {
        assert_ne!(new_call_id(), new_call_id());
    }

    #[test]
    fn undeclared_values_get_a_best_effort_parse() {
        assert_eq!(
            typed_value("x", "123".to_string(), None),
            serde_json::from_str::<Value>("123").unwrap()
        );
        assert_eq!(
            typed_value("x", "plain text".to_string(), None),
            Value::String("plain text".into())
        );
    }

    #[test]
    fn qwen4_reasoning_effort_normalization_covers_native_and_wire_aliases() {
        let format = OutputFormat::Qwen4;
        for effort in format.reasoning_efforts() {
            assert!(
                format.normalize_reasoning_effort(effort).is_some(),
                "allow-listed effort '{effort}' must normalize"
            );
        }
        assert_eq!(
            format.normalize_reasoning_effort("off"),
            Some((Some(false), Some("off")))
        );
        assert_eq!(
            format.normalize_reasoning_effort("none"),
            Some((Some(false), Some("off")))
        );
        assert_eq!(
            format.normalize_reasoning_effort("low"),
            Some((None, Some("low")))
        );
        assert_eq!(
            format.normalize_reasoning_effort("medium"),
            Some((None, Some("medium")))
        );
        assert_eq!(
            format.normalize_anthropic_effort("medium"),
            Some((None, Some("medium")))
        );
        assert_eq!(
            format.normalize_reasoning_effort("high"),
            Some((None, Some("high")))
        );
        assert_eq!(
            format.normalize_reasoning_effort("xhigh"),
            Some((None, Some("xhigh")))
        );
        assert_eq!(
            format.normalize_reasoning_effort("max"),
            Some((None, Some("xhigh")))
        );
        assert_eq!(format.normalize_reasoning_effort("bogus"), None);
        assert!(format.request_starts_in_thinking(None, Some("medium")));
        assert!(!format.request_starts_in_thinking(None, Some("off")));
        assert_eq!(
            "qwen4exp".parse::<OutputFormat>().unwrap(),
            OutputFormat::Qwen4
        );
        assert_eq!(
            "qwen4_moe".parse::<OutputFormat>().unwrap(),
            OutputFormat::Qwen4
        );
    }

    #[test]
    fn muse_glimmer_reasoning_effort_and_anthropic_effort_mapping() {
        let format = OutputFormat::MuseGlimmer;
        assert_eq!(
            format.reasoning_efforts(),
            &["low", "medium", "high", "xhigh"]
        );
        for level in ["low", "medium", "high", "xhigh"] {
            assert_eq!(
                format.normalize_reasoning_effort(level),
                Some((None, Some(level))),
                "native level '{level}' must normalize identically"
            );
            assert_eq!(
                format.normalize_anthropic_effort(level),
                Some((None, Some(level))),
                "Anthropic level '{level}' must normalize identically"
            );
        }
        // OpenAI `reasoning_effort` rejects non-native levels cleanly.
        for rejected in ["none", "off", "no_think", "minimal", "max", "extreme"] {
            assert_eq!(
                format.normalize_reasoning_effort(rejected),
                None,
                "OpenAI MuseGlimmer must reject '{rejected}'"
            );
        }
        // Anthropic `output_config.effort` maps `"max"` -> `"xhigh"` and rejects others.
        assert_eq!(
            format.normalize_anthropic_effort("max"),
            Some((None, Some("xhigh")))
        );
        for rejected in ["none", "off", "no_think", "minimal", "bogus"] {
            assert_eq!(
                format.normalize_anthropic_effort(rejected),
                None,
                "Anthropic MuseGlimmer must reject '{rejected}'"
            );
        }
    }

    #[test]
    fn qwen4_streaming_parser_handles_char_boundaries_reasoning_and_tool_calls() {
        let offered = vec![ToolSpec {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
            })),
        }];

        // reasoning_effort = low/high/xhigh -> starts_in_thinking = true
        let mut thinking_assembler = Assembler::new(
            offered.clone(),
            ResolvedToolChoice::Auto,
            parser_for_format(OutputFormat::Qwen4, true),
        );
        let stream_text = format!(
            "plan step 1\nstep 2</think>\nChecking weather.\n{}",
            block("get_weather", &[("city", "Tokyo"), ("days", "5")])
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        // Feed 1 UTF-8 char at a time to stress tag boundary holdbacks.
        for ch in stream_text.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            for event in thinking_assembler.on_text(s).unwrap() {
                match event {
                    OutEvent::Reasoning(r) => reasoning.push_str(&r),
                    OutEvent::Content(c) => content.push_str(&c),
                    OutEvent::ToolCall(tc) => tool_calls.push(tc),
                }
            }
        }
        let (tail, stop) = thinking_assembler.finish(FinishReason::Stop).unwrap();
        for event in tail {
            match event {
                OutEvent::Reasoning(r) => reasoning.push_str(&r),
                OutEvent::Content(c) => content.push_str(&c),
                OutEvent::ToolCall(tc) => tool_calls.push(tc),
            }
        }
        assert_eq!(reasoning, "plan step 1\nstep 2");
        assert_eq!(content, "Checking weather.\n");
        assert_eq!(stop, CompletionStop::ToolCalls);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0]["function"]["name"], "get_weather");
        let args: Value =
            serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 5);

        // reasoning_effort = off -> starts_in_thinking = false
        let mut off_assembler = Assembler::new(
            offered,
            ResolvedToolChoice::Auto,
            parser_for_format(OutputFormat::Qwen4, false),
        );
        let off_text = format!(
            "Direct answer.\n{}",
            block("get_weather", &[("city", "Paris"), ("days", "2")])
        );
        let mut off_reasoning = String::new();
        let mut off_content = String::new();
        let mut off_calls = Vec::new();
        for chunk in off_text.as_bytes().chunks(3) {
            let s = std::str::from_utf8(chunk).unwrap();
            for event in off_assembler.on_text(s).unwrap() {
                match event {
                    OutEvent::Reasoning(r) => off_reasoning.push_str(&r),
                    OutEvent::Content(c) => off_content.push_str(&c),
                    OutEvent::ToolCall(tc) => off_calls.push(tc),
                }
            }
        }
        let (off_tail, off_stop) = off_assembler.finish(FinishReason::Stop).unwrap();
        for event in off_tail {
            match event {
                OutEvent::Reasoning(r) => off_reasoning.push_str(&r),
                OutEvent::Content(c) => off_content.push_str(&c),
                OutEvent::ToolCall(tc) => off_calls.push(tc),
            }
        }
        assert!(off_reasoning.is_empty());
        assert_eq!(off_content, "Direct answer.\n");
        assert_eq!(off_stop, CompletionStop::ToolCalls);
        assert_eq!(off_calls.len(), 1);
        assert_eq!(off_calls[0]["function"]["name"], "get_weather");
    }

    #[test]
    fn nullable_and_union_string_schemas_preserve_string_values() {
        let schema = json!({
            "type": "object",
            "properties": {
                "nullable_arr": {"type": ["string", "null"]},
                "only_str_arr": {"type": ["string"]},
                "any_of_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "one_of_str": {"oneOf": [{"type": "null"}, {"type": "string"}]},
                "nullable_int": {"type": ["integer", "null"]},
                "mixed_union": {"type": ["string", "integer"]},
                "openapi3_nullable": {"type": "string", "nullable": true},
            }
        });
        assert_eq!(
            typed_value("openapi3_nullable", "123".to_string(), Some(&schema)),
            json!("123")
        );
        assert_eq!(
            typed_value("openapi3_nullable", "null".to_string(), Some(&schema)),
            Value::Null
        );
        assert_eq!(
            typed_value("nullable_arr", "123".to_string(), Some(&schema)),
            json!("123")
        );
        assert_eq!(
            typed_value("nullable_arr", "true".to_string(), Some(&schema)),
            json!("true")
        );
        assert_eq!(
            typed_value("nullable_arr", "null".to_string(), Some(&schema)),
            Value::Null
        );
        assert_eq!(
            typed_value("only_str_arr", "null".to_string(), Some(&schema)),
            json!("null")
        );
        assert_eq!(
            typed_value("any_of_str", "42".to_string(), Some(&schema)),
            json!("42")
        );
        assert_eq!(
            typed_value("any_of_str", "null".to_string(), Some(&schema)),
            Value::Null
        );
        assert_eq!(
            typed_value("one_of_str", "false".to_string(), Some(&schema)),
            json!("false")
        );
        assert_eq!(
            typed_value("one_of_str", "null".to_string(), Some(&schema)),
            Value::Null
        );
        assert_eq!(
            typed_value("nullable_int", "42".to_string(), Some(&schema)),
            json!(42)
        );
        assert_eq!(
            typed_value("nullable_int", "null".to_string(), Some(&schema)),
            Value::Null
        );
        assert_eq!(
            typed_value("mixed_union", "42".to_string(), Some(&schema)),
            json!(42)
        );
    }

    #[test]
    fn deepseek_v4_format_display_from_str_effort_and_thinking_start() {
        let fmt = OutputFormat::DeepSeekV4;
        assert_eq!(fmt.to_string(), "deepseek_v4");
        assert_eq!(
            "deepseek_v4".parse::<OutputFormat>().unwrap(),
            OutputFormat::DeepSeekV4
        );
        assert_eq!(
            "deepseek41".parse::<OutputFormat>().unwrap(),
            OutputFormat::DeepSeekV4
        );
        assert_eq!(
            "DeepSeekV4".parse::<OutputFormat>().unwrap(),
            OutputFormat::DeepSeekV4
        );
        assert!(fmt.supports_numeric_reasoning_effort());
        assert!(!OutputFormat::QwenXml.supports_numeric_reasoning_effort());

        for effort in fmt.reasoning_efforts() {
            assert!(
                fmt.normalize_reasoning_effort(effort).is_some(),
                "allow-listed effort '{effort}' must normalize"
            );
        }
        assert_eq!(
            fmt.normalize_reasoning_effort("0"),
            Some((Some(false), None))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("none"),
            Some((Some(false), None))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("OFF"),
            Some((Some(false), None))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("low"),
            Some((None, Some("25")))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("medium"),
            Some((None, Some("50")))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("high"),
            Some((None, Some("75")))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("xhigh"),
            Some((None, Some("90")))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("max"),
            Some((None, Some("100")))
        );
        assert_eq!(
            fmt.normalize_reasoning_effort("42"),
            Some((None, Some("42")))
        );
        assert_eq!(fmt.normalize_reasoning_effort("101"), None);
        assert_eq!(fmt.normalize_reasoning_effort("-1"), None);
        assert_eq!(fmt.normalize_reasoning_effort("50.5"), None);

        assert!(fmt.request_starts_in_thinking(None, None));
        assert!(fmt.request_starts_in_thinking(None, Some("50")));
        assert!(!fmt.request_starts_in_thinking(Some(false), None));
        assert!(!fmt.request_starts_in_thinking(None, Some("0")));
        assert!(!fmt.request_starts_in_thinking(None, Some("off")));
        assert!(!fmt.request_starts_in_thinking(None, Some("none")));
    }

    #[test]
    fn mistral_large5_reasoning_effort_and_anthropic_effort_mapping() {
        let format = OutputFormat::MistralLarge5;
        assert_eq!(
            format.reasoning_efforts(),
            &["none", "minimal", "low", "high", "max"]
        );
        for (raw, expected) in [
            ("none", "low"),
            ("minimal", "low"),
            ("low", "low"),
            ("high", "high"),
            ("max", "max"),
        ] {
            assert_eq!(
                format.normalize_reasoning_effort(raw),
                Some((None, Some(expected))),
                "OpenAI MistralLarge5 must map '{raw}' -> '{expected}'"
            );
            assert_eq!(
                format.normalize_anthropic_effort(raw),
                Some((None, Some(expected))),
                "Anthropic MistralLarge5 must map '{raw}' -> '{expected}'"
            );
        }
        for rejected in ["off", "no_think", "medium", "xhigh", "bogus"] {
            assert_eq!(
                format.normalize_reasoning_effort(rejected),
                None,
                "OpenAI MistralLarge5 must reject '{rejected}'"
            );
            assert_eq!(
                format.normalize_anthropic_effort(rejected),
                None,
                "Anthropic MistralLarge5 must reject '{rejected}'"
            );
        }
    }

    #[test]
    fn qwen4_reasoning_effort_is_case_insensitive_and_trimmed() {
        let fmt = OutputFormat::Qwen4;
        for (raw, expected) in [
            ("Medium", (None, Some("medium"))),
            (" MEDIUM ", (None, Some("medium"))),
            ("OFF", (Some(false), Some("off"))),
            (" off ", (Some(false), Some("off"))),
            ("No_Think", (Some(false), Some("off"))),
            ("NONE", (Some(false), Some("off"))),
            (" Low ", (None, Some("low"))),
            ("MINIMAL", (None, Some("low"))),
            ("High", (None, Some("high"))),
            ("XHIGH", (None, Some("xhigh"))),
            (" Max ", (None, Some("xhigh"))),
        ] {
            assert_eq!(
                fmt.normalize_reasoning_effort(raw),
                Some(expected),
                "Qwen4 normalize_reasoning_effort must accept '{raw}'"
            );
            assert_eq!(
                fmt.normalize_anthropic_effort(raw),
                Some(expected),
                "Qwen4 normalize_anthropic_effort must accept '{raw}'"
            );
        }

        assert!(fmt.request_starts_in_thinking(None, None));
        assert!(fmt.request_starts_in_thinking(None, Some("Medium")));
        assert!(fmt.request_starts_in_thinking(None, Some(" Low ")));
        assert!(fmt.request_starts_in_thinking(None, Some("XHIGH")));
        assert!(!fmt.request_starts_in_thinking(Some(false), Some("Medium")));
        assert!(!fmt.request_starts_in_thinking(None, Some("OFF")));
        assert!(!fmt.request_starts_in_thinking(None, Some(" off ")));
        assert!(!fmt.request_starts_in_thinking(None, Some("No_Think")));
        assert!(!fmt.request_starts_in_thinking(None, Some("NONE")));
    }
}
