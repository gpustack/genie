//! Parsing the model's native tool-call output into OpenAI tool calls.
//!
//! The engine emits raw text deltas; the server owns the model-specific
//! output formats, because tool markers must never be hard-coded into the
//! engine. This module holds the shared seam: one parser trait, the
//! assembler that renders parsed calls into OpenAI shapes, and the
//! selection point for the model family the server was started with.
//!
//! The layout mirrors how per-model handling is organized upstream
//! (transformers per-model implementations, vLLM's `tool_parsers/`): one
//! sibling module per output format, named after the format it parses.
//! Supporting a future template family means one new sibling module here
//! and one arm in [`parser_for_current_model`] — the assembler, the
//! protocol layer, and the engine trait do not change.
//!
//! Failure policy (coordinator-ruled): a block the stream ends on before
//! it closes is truncated, never a call, and truncation wins over
//! `tool_choice` enforcement; anything malformed or naming an unknown
//! function fails the request with a named error instead of fabricating a
//! success.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::engine::{FinishReason, ToolSpec};
use crate::protocol::{tool_call_json, CompletionStop, ResolvedToolChoice};

pub mod hy4_opensource;
pub mod qwen_xml;

/// Native assistant output format emitted by the served model's chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Qwen `<think>...</think>` reasoning and `<tool_call><function=...>...</tool_call>` XML.
    #[default]
    QwenXml,
    /// Hy4 `<think:opensource>...</think:opensource>` reasoning and
    /// `<tool_calls:opensource><tool_call:opensource>...` tool calls.
    Hy4Opensource,
}

impl OutputFormat {
    /// Accepted `reasoning_effort` strings for `/v1/chat/completions` on this format.
    pub fn reasoning_efforts(self) -> &'static [&'static str] {
        match self {
            Self::QwenXml => &["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            Self::Hy4Opensource => &[
                "no_think", "none", "minimal", "low", "medium", "high", "xhigh", "max",
            ],
        }
    }

    /// Normalize a wire `reasoning_effort` / `output_config.effort` / `reasoning.effort`
    /// string into `(enable_thinking_override, canonical_effort)` for this output format.
    ///
    /// Returns `None` if `raw` is not a recognized effort level for this format.
    pub fn normalize_reasoning_effort(
        self,
        raw: &str,
    ) -> Option<(Option<bool>, Option<&'static str>)> {
        match self {
            Self::QwenXml => match raw {
                "none" | "no_think" => Some((Some(false), None)),
                "minimal" | "low" => Some((None, Some("low"))),
                "medium" => Some((None, Some("medium"))),
                "high" | "xhigh" | "max" => Some((None, Some("xhigh"))),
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
        }
    }
}

/// One parsed native call, values still raw.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub parameters: Vec<(String, String)>,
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
    UnknownTool(String),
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
/// unclosed call block.
pub trait NativeToolParser: Send {
    fn feed(&mut self, delta: &str) -> Result<Vec<Outcome>, ToolParseError>;
    fn finish(self: Box<Self>) -> (Vec<Outcome>, bool);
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
    match format {
        OutputFormat::QwenXml => Box::new(qwen_xml::QwenXmlToolParser::new(starts_in_thinking)),
        OutputFormat::Hy4Opensource => Box::new(hy4_opensource::Hy4OpensourceToolParser::new(
            starts_in_thinking,
        )),
    }
}

/// Converts parsed output into OpenAI tool calls with the response shapes.
///
/// The tool set offered to the model decides two things: a call naming a
/// function outside it fails as unknown (a success must never be
/// fabricated), and parameter values decode by the offered JSON Schema.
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
            .feed(delta)
            .map_err(|error| match error {
                ToolParseError::Malformed(detail) => ToolError::Malformed(detail),
            })?;
        for outcome in outcomes {
            match outcome {
                Outcome::Reasoning(text) if !text.is_empty() => {
                    events.push(OutEvent::Reasoning(text));
                }
                Outcome::Content(text) if !text.is_empty() => {
                    events.push(OutEvent::Content(text));
                }
                Outcome::Call(call) => events.push(OutEvent::ToolCall(self.render(call)?)),
                _ => {}
            }
        }
        Ok(events)
    }

    /// Flush the tail and decide the finish reason.
    ///
    /// A truncated call wins over everything: it must never masquerade as a
    /// complete call, so the response reports `length`. A `required` or
    /// named choice without a matching call fails the request instead of
    /// returning plain content and claiming compliance.
    pub fn finish(
        &mut self,
        engine_reason: FinishReason,
    ) -> Result<(Vec<OutEvent>, CompletionStop), ToolError> {
        let parser = self.parser.take().expect("finish is called at most once");
        let (trailing, truncated) = parser.finish();
        let mut events = Vec::new();
        for outcome in trailing {
            match outcome {
                Outcome::Reasoning(text) if !text.is_empty() => {
                    events.push(OutEvent::Reasoning(text));
                }
                Outcome::Content(text) if !text.is_empty() => {
                    events.push(OutEvent::Content(text));
                }
                _ => {}
            }
        }
        let stop = if truncated {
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

    fn render(&mut self, call: ParsedCall) -> Result<Value, ToolError> {
        let schema = self
            .offered
            .iter()
            .find(|tool| tool.name == call.name)
            .ok_or_else(|| ToolError::UnknownTool(call.name.clone()))?
            .parameters
            .clone();
        let mut arguments = serde_json::Map::new();
        for (name, raw_value) in call.parameters {
            arguments.insert(name.clone(), typed_value(&name, raw_value, schema.as_ref()));
        }
        let index = self.call_count;
        self.call_count += 1;
        Ok(tool_call_json(
            index,
            &new_call_id(),
            &call.name,
            &Value::Object(arguments).to_string(),
        ))
    }
}

/// Decode a raw parameter value by its JSON Schema type.
///
/// A parameter declared `string` stays a string, so the model writing
/// `123` for a string parameter keeps the text `123`. Every other declared
/// type is parsed as JSON; when that fails the raw text is kept rather
/// than dropping the parameter, and an undeclared type gets the same
/// best-effort parse.
fn typed_value(parameter: &str, raw: String, schema: Option<&Value>) -> Value {
    let declared = schema
        .and_then(|schema| schema.get("properties"))
        .and_then(|properties| properties.get(parameter))
        .and_then(|property| property.get("type"))
        .and_then(|kind| kind.as_str());
    match declared {
        Some("string") => Value::String(raw),
        _ => serde_json::from_str(&raw).unwrap_or(Value::String(raw)),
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
    fn an_unknown_function_fails_instead_of_fabricating() {
        let offered = vec![ToolSpec {
            name: "weather".to_string(),
            description: None,
            parameters: None,
        }];
        let mut assembler = Assembler::new(
            offered,
            ResolvedToolChoice::Auto,
            parser_for_current_model(false),
        );
        let error = assembler.on_text(&block("nope", &[])).unwrap_err();
        assert!(matches!(error, ToolError::UnknownTool(name) if name == "nope"));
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
}
