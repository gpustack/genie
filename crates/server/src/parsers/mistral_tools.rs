//! Mistral 5 `[THINK]...[/THINK]` reasoning and JSON-native
//! `[TOOL_CALLS]<name>[ARGS]<json_object>` output parser.
//!
//! Mistral 5 (`mistral_large5`) emits reasoning inside `[THINK]...[/THINK]`
//! (when thinking is active at the prompt boundary, `starts_in_thinking` is
//! `true`; for `reasoning_effort = "low"`, the prompt does not open `[THINK]`)
//! and emits tool calls without a closing tag:
//!
//! ```text
//! [TOOL_CALLS]fn1[ARGS]{"id":"123","nested":{"a":"}"}}[TOOL_CALLS]fn2[ARGS]{"n":42}
//! ```
//!
//! The streaming state machine holds back only strict ASCII marker prefixes,
//! scans balanced `{ ... }` JSON objects incrementally (ignoring braces
//! inside JSON strings and respecting `\"` / `\\` escapes), emits each call
//! immediately upon the closing `}` of its top-level JSON object, and treats
//! any incomplete `[TOOL_CALLS]` / `[ARGS]` / unclosed `{...}` at EOF as
//! truncated (`0` fabricated calls).

use serde_json::Value;

use super::{NativeToolParser, Outcome, ParsedCall, ToolParseError};

const THINK_OPEN: &str = "[THINK]";
const THINK_CLOSE: &str = "[/THINK]";
const TOOL_CALLS_OPEN: &str = "[TOOL_CALLS]";
const ARGS_OPEN: &str = "[ARGS]";

/// Length in bytes of the longest trailing suffix of `text` that is a non-empty
/// strict prefix of any ASCII marker in `markers`.
///
/// Every marker is pure ASCII, so any matching suffix consists solely of ASCII
/// bytes and `text.len() - hold` is guaranteed to lie on a UTF-8 char boundary.
fn trailing_prefix_hold(text: &str, markers: &[&str]) -> usize {
    let bytes = text.as_bytes();
    let max_hold = markers
        .iter()
        .map(|marker| marker.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(bytes.len());
    for len in (1..=max_hold).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if markers
            .iter()
            .any(|marker| len < marker.len() && marker.as_bytes().starts_with(suffix))
        {
            return len;
        }
    }
    0
}

#[derive(Debug, Clone)]
enum State {
    Thinking,
    Content,
    ToolName,
    ToolArgsWaitBrace {
        name: String,
    },
    ToolArgsJson {
        name: String,
        scan_pos: usize,
        depth: usize,
        in_string: bool,
        escape: bool,
    },
}

/// Streaming parser for Mistral 5 `[THINK]` and `[TOOL_CALLS]<name>[ARGS]<json>` output.
pub struct MistralToolsParser {
    raw: String,
    state: State,
    after_think: bool,
    after_call: bool,
    parse_tools: bool,
}

impl MistralToolsParser {
    /// Create a streaming parser; when `starts_in_thinking` is `true`, the
    /// generation prompt already opened `[THINK]` (`high`/`max`/default).
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            raw: String::new(),
            state: if starts_in_thinking {
                State::Thinking
            } else {
                State::Content
            },
            after_think: false,
            after_call: false,
            parse_tools: true,
        }
    }

    /// Enable or disable `[TOOL_CALLS]` extraction. When `false`, literal
    /// `[TOOL_CALLS]` markers pass through as plain content while
    /// `[THINK]...[/THINK]` reasoning still parses.
    pub fn with_tool_parsing(mut self, enabled: bool) -> Self {
        self.parse_tools = enabled;
        self
    }

    fn prose(&mut self, text: &str) -> Option<String> {
        let text = if self.after_call {
            self.after_call = false;
            text.strip_prefix('\n').unwrap_or(text)
        } else {
            text
        };
        if text.is_empty() {
            None
        } else {
            Some(text.to_string())
        }
    }

    fn validate_tool_name_prefix(prefix: &str) -> Result<(), ToolParseError> {
        if prefix.contains(TOOL_CALLS_OPEN)
            || prefix.contains(THINK_OPEN)
            || prefix.contains(THINK_CLOSE)
            || prefix.contains('{')
            || prefix.contains('}')
        {
            return Err(ToolParseError::Malformed(
                "expected [ARGS] after [TOOL_CALLS]<name>".to_string(),
            ));
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<Vec<Outcome>, ToolParseError> {
        let mut out = Vec::new();
        loop {
            match &mut self.state {
                State::Thinking => match self.raw.find(THINK_CLOSE) {
                    Some(pos) => {
                        if pos > 0 {
                            out.push(Outcome::Reasoning(self.raw[..pos].to_string()));
                        }
                        self.raw.drain(..pos + THINK_CLOSE.len());
                        self.after_think = true;
                        self.state = State::Content;
                    }
                    None => {
                        let hold = trailing_prefix_hold(&self.raw, &[THINK_CLOSE]);
                        let cut = self.raw.len() - hold;
                        if cut > 0 {
                            out.push(Outcome::Reasoning(self.raw[..cut].to_string()));
                            self.raw.drain(..cut);
                        }
                        break;
                    }
                },
                State::Content => {
                    if self.after_think {
                        let leading = self.raw.len() - self.raw.trim_start_matches('\n').len();
                        if leading > 0 {
                            self.raw.drain(..leading);
                        }
                        if self.raw.is_empty() {
                            break;
                        }
                        self.after_think = false;
                    }
                    let tool_pos = if self.parse_tools {
                        self.raw.find(TOOL_CALLS_OPEN)
                    } else {
                        None
                    };
                    let next = match (self.raw.find(THINK_OPEN), tool_pos) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    let Some(pos) = next else {
                        let markers: &[&str] = if self.parse_tools {
                            &[THINK_OPEN, TOOL_CALLS_OPEN]
                        } else {
                            &[THINK_OPEN]
                        };
                        let hold = trailing_prefix_hold(&self.raw, markers);
                        let cut = self.raw.len() - hold;
                        if cut > 0 {
                            let chunk = self.raw[..cut].to_string();
                            self.raw.drain(..cut);
                            if let Some(prose) = self.prose(&chunk) {
                                out.push(Outcome::Content(prose));
                            }
                        }
                        break;
                    };
                    if pos > 0 {
                        let chunk = self.raw[..pos].to_string();
                        self.raw.drain(..pos);
                        if let Some(prose) = self.prose(&chunk) {
                            out.push(Outcome::Content(prose));
                        }
                    }
                    if self.raw.starts_with(THINK_OPEN) {
                        self.raw.drain(..THINK_OPEN.len());
                        self.state = State::Thinking;
                    } else if self.parse_tools && self.raw.starts_with(TOOL_CALLS_OPEN) {
                        self.raw.drain(..TOOL_CALLS_OPEN.len());
                        self.state = State::ToolName;
                    }
                }
                State::ToolName => match self.raw.find(ARGS_OPEN) {
                    Some(pos) => {
                        Self::validate_tool_name_prefix(&self.raw[..pos])?;
                        let name = self.raw[..pos].trim().to_string();
                        if name.is_empty() {
                            return Err(ToolParseError::Malformed(
                                "tool name after [TOOL_CALLS] is empty".to_string(),
                            ));
                        }
                        self.raw.drain(..pos + ARGS_OPEN.len());
                        self.state = State::ToolArgsWaitBrace { name };
                    }
                    None => {
                        Self::validate_tool_name_prefix(&self.raw)?;
                        break;
                    }
                },
                State::ToolArgsWaitBrace { name } => {
                    let ws = self
                        .raw
                        .as_bytes()
                        .iter()
                        .take_while(|b| b.is_ascii_whitespace())
                        .count();
                    if ws > 0 {
                        self.raw.drain(..ws);
                    }
                    if self.raw.is_empty() {
                        break;
                    }
                    if self.raw.as_bytes()[0] != b'{' {
                        return Err(ToolParseError::Malformed(format!(
                            "expected JSON object '{{' after [ARGS] for tool '{name}'"
                        )));
                    }
                    let name = std::mem::take(name);
                    self.state = State::ToolArgsJson {
                        name,
                        scan_pos: 0,
                        depth: 0,
                        in_string: false,
                        escape: false,
                    };
                }
                State::ToolArgsJson {
                    name,
                    scan_pos,
                    depth,
                    in_string,
                    escape,
                } => {
                    let bytes = self.raw.as_bytes();
                    let mut closed_at = None;
                    while *scan_pos < bytes.len() {
                        let b = bytes[*scan_pos];
                        *scan_pos += 1;
                        if *in_string {
                            if *escape {
                                *escape = false;
                            } else if b == b'\\' {
                                *escape = true;
                            } else if b == b'"' {
                                *in_string = false;
                            }
                        } else {
                            match b {
                                b'"' => *in_string = true,
                                b'{' => *depth += 1,
                                b'}' => {
                                    *depth -= 1;
                                    if *depth == 0 {
                                        closed_at = Some(*scan_pos);
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    let Some(end) = closed_at else {
                        break;
                    };
                    let tool_name = std::mem::take(name);
                    let json_slice = &self.raw[..end];
                    let value: Value = serde_json::from_str(json_slice).map_err(|err| {
                        ToolParseError::Malformed(format!(
                            "invalid JSON arguments for tool '{tool_name}': {err}"
                        ))
                    })?;
                    let Value::Object(map) = value else {
                        return Err(ToolParseError::Malformed(format!(
                            "expected JSON object arguments for tool '{tool_name}'"
                        )));
                    };
                    out.push(Outcome::Call(ParsedCall::json(tool_name, map)));
                    self.raw.drain(..end);
                    self.after_call = true;
                    self.state = State::Content;
                }
            }
        }
        Ok(out)
    }
}

impl NativeToolParser for MistralToolsParser {
    fn feed(&mut self, delta: &str) -> Result<Vec<Outcome>, ToolParseError> {
        self.raw.push_str(delta);
        self.drain()
    }

    fn finish(mut self: Box<Self>) -> (Vec<Outcome>, bool) {
        let mut out = Vec::new();
        let mut truncated = false;
        match self.state {
            State::Thinking => {
                let hold = trailing_prefix_hold(&self.raw, &[THINK_CLOSE]);
                let cut = if hold >= 2 {
                    truncated = true;
                    self.raw.len() - hold
                } else {
                    self.raw.len()
                };
                if cut > 0 {
                    out.push(Outcome::Reasoning(self.raw[..cut].to_string()));
                }
            }
            State::Content => {
                let markers: &[&str] = if self.parse_tools {
                    &[TOOL_CALLS_OPEN, THINK_OPEN]
                } else {
                    &[THINK_OPEN]
                };
                let hold = trailing_prefix_hold(&self.raw, markers);
                if hold > 0 {
                    truncated = true;
                    let cut = self.raw.len() - hold;
                    if cut > 0 {
                        let chunk = self.raw[..cut].to_string();
                        self.raw.drain(..cut);
                        if let Some(prose) = self.prose(&chunk) {
                            out.push(Outcome::Content(prose));
                        }
                    }
                } else if !self.raw.is_empty() {
                    let trailing = std::mem::take(&mut self.raw);
                    if let Some(prose) = self.prose(&trailing) {
                        out.push(Outcome::Content(prose));
                    }
                }
            }
            State::ToolName | State::ToolArgsWaitBrace { .. } | State::ToolArgsJson { .. } => {
                truncated = true;
            }
        }
        (out, truncated)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::engine::FinishReason;
    use crate::parsers::{parser_for_format, Assembler, OutEvent, OutputFormat, ParsedArguments};
    use crate::protocol::{CompletionStop, ResolvedToolChoice};

    fn merge_outcomes(outcomes: Vec<Outcome>) -> Vec<Outcome> {
        let mut merged: Vec<Outcome> = Vec::new();
        for item in outcomes {
            match (merged.last_mut(), item) {
                (Some(Outcome::Reasoning(prev)), Outcome::Reasoning(next)) => {
                    prev.push_str(&next);
                }
                (Some(Outcome::Content(prev)), Outcome::Content(next)) => {
                    prev.push_str(&next);
                }
                (_, other) => merged.push(other),
            }
        }
        merged
    }

    fn feed_bytes(starts_in_thinking: bool, input: &str) -> (Vec<Outcome>, bool) {
        let mut parser = Box::new(MistralToolsParser::new(starts_in_thinking));
        let mut out = Vec::new();
        for ch in input.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            out.extend(parser.feed(s).unwrap());
        }
        let (tail, truncated) = parser.finish();
        out.extend(tail);
        (merge_outcomes(out), truncated)
    }

    #[test]
    fn parses_thinking_and_back_to_back_json_calls_byte_by_byte() {
        let stream = concat!(
            "plan with } brace[/THINK]",
            "[TOOL_CALLS]fn1[ARGS]{\"id\":\"123\",\"flag\":\"true\",\"empty\":\"null\",\"nested\":{\"a\":\"}\"}}",
            "[TOOL_CALLS]fn2[ARGS]{\"n\":42}"
        );
        let (outcomes, truncated) = feed_bytes(true, stream);
        assert!(!truncated);
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0], Outcome::Reasoning("plan with } brace".into()));
        let expected_fn1 = json!({
            "id": "123",
            "flag": "true",
            "empty": "null",
            "nested": {"a": "}"}
        });
        assert_eq!(
            outcomes[1],
            Outcome::Call(ParsedCall::json(
                "fn1",
                expected_fn1.as_object().unwrap().clone()
            ))
        );
        let expected_fn2 = json!({"n": 42});
        assert_eq!(
            outcomes[2],
            Outcome::Call(ParsedCall::json(
                "fn2",
                expected_fn2.as_object().unwrap().clone()
            ))
        );
    }

    #[test]
    fn handles_non_thinking_start_explicit_think_whitespace_and_trailing_text() {
        let stream = concat!(
            "Preface ",
            "[THINK]step 1[/THINK]\n",
            "[TOOL_CALLS]search[ARGS] {\"q\": \"escaped \\\"}\\\" and \\\\\\\"}\"} \n",
            "[TOOL_CALLS]ping[ARGS]{}\n",
            "Done."
        );
        let (outcomes, truncated) = feed_bytes(false, stream);
        assert!(!truncated);
        assert_eq!(
            outcomes,
            vec![
                Outcome::Content("Preface ".into()),
                Outcome::Reasoning("step 1".into()),
                Outcome::Call(ParsedCall::json(
                    "search",
                    json!({"q": "escaped \"}\" and \\\"}"})
                        .as_object()
                        .unwrap()
                        .clone()
                )),
                Outcome::Content(" \n".into()),
                Outcome::Call(ParsedCall::json("ping", serde_json::Map::new())),
                Outcome::Content("Done.".into()),
            ]
        );
    }

    #[test]
    fn multibyte_utf8_never_splits_across_reasoning_content_or_json_args() {
        let stream = concat!(
            "思考東京😀[/THINK]\n",
            "回复你好世界🚀",
            "[TOOL_CALLS]greet[ARGS]{\"city\":\"東京🚀\",\"note\":\"brace } 你好\"}",
            "[TOOL_CALLS]noop[ARGS]{}\n",
            "完成🎉"
        );
        let expected = vec![
            Outcome::Reasoning("思考東京😀".into()),
            Outcome::Content("回复你好世界🚀".into()),
            Outcome::Call(ParsedCall::json(
                "greet",
                json!({"city": "東京🚀", "note": "brace } 你好"})
                    .as_object()
                    .unwrap()
                    .clone(),
            )),
            Outcome::Call(ParsedCall::json("noop", serde_json::Map::new())),
            Outcome::Content("完成🎉".into()),
        ];

        let (outcomes, truncated) = feed_bytes(true, stream);
        assert!(!truncated);
        assert_eq!(outcomes, expected);

        for (split_idx, _) in stream.char_indices() {
            let (left, right) = stream.split_at(split_idx);
            let mut parser = Box::new(MistralToolsParser::new(true));
            let mut out = parser.feed(left).unwrap();
            out.extend(parser.feed(right).unwrap());
            let (tail, trunc) = parser.finish();
            out.extend(tail);
            assert!(!trunc, "split_idx={split_idx}");
            assert_eq!(merge_outcomes(out), expected, "split_idx={split_idx}");
        }
    }

    #[test]
    fn truncated_tool_calls_at_eof_emit_zero_calls_and_report_truncation() {
        let truncated_cases = [
            "Answer [TOOL",
            "[TOOL_CALLS]fn",
            "[TOOL_CALLS]fn[AR",
            "[TOOL_CALLS]fn[ARGS]",
            "[TOOL_CALLS]fn[ARGS]   ",
            "[TOOL_CALLS]fn[ARGS]{\"k\":\"unclosed",
            "[TOOL_CALLS]fn[ARGS]{\"nested\":{\"a\":1}",
            "[TOOL_CALLS]fn[ARGS]{\"s\":\"escaped quote \\\"",
        ];
        for case in truncated_cases {
            let (outcomes, truncated) = feed_bytes(false, case);
            assert!(truncated, "expected truncated=true for {case:?}");
            assert!(
                !outcomes.iter().any(|o| matches!(o, Outcome::Call(_))),
                "must not fabricate calls for {case:?}: {outcomes:?}"
            );
        }

        // Assembler maps FinishReason::Length + truncated -> CompletionStop::Length.
        let mut assembler = Assembler::new(
            Vec::new(),
            ResolvedToolChoice::Required,
            parser_for_format(OutputFormat::MistralLarge5, false),
        );
        assert!(assembler
            .on_text("[TOOL_CALLS]fn[ARGS]{\"k\":\"unclosed")
            .unwrap()
            .is_empty());
        let (_, stop) = assembler.finish(FinishReason::Length).unwrap();
        assert_eq!(stop, CompletionStop::Length);
    }

    #[test]
    fn ignores_tool_markers_inside_thinking_and_rejects_malformed_syntax() {
        let stream = "Consider [TOOL_CALLS]fake[ARGS]{\"a\":1} first.[/THINK]Real answer.";
        let (outcomes, truncated) = feed_bytes(true, stream);
        assert!(!truncated);
        assert_eq!(
            outcomes,
            vec![
                Outcome::Reasoning("Consider [TOOL_CALLS]fake[ARGS]{\"a\":1} first.".into()),
                Outcome::Content("Real answer.".into()),
            ]
        );

        // Verify immediate emission on closing `}` before any subsequent tokens arrive.
        let mut eager = Box::new(MistralToolsParser::new(false));
        assert!(eager
            .feed("[TOOL_CALLS]fn1[ARGS]{\"a\":1")
            .unwrap()
            .is_empty());
        let emitted = eager.feed("}").unwrap();
        assert_eq!(
            emitted,
            vec![Outcome::Call(ParsedCall::json(
                "fn1",
                json!({"a": 1}).as_object().unwrap().clone()
            ))]
        );
        let (tail, truncated) = eager.finish();
        assert!(tail.is_empty());
        assert!(!truncated);

        for bad in [
            "[TOOL_CALLS][ARGS]{}",
            "[TOOL_CALLS]fn[ARGS][1,2]",
            "[TOOL_CALLS]fn[ARGS]{\"a\":}",
            "[TOOL_CALLS]fn{\"a\":1}",
        ] {
            let mut parser = MistralToolsParser::new(false);
            assert!(parser.feed(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn assembler_preserves_json_types_verbatim_for_unoffered_and_anyof_tools() {
        let mut assembler = Assembler::new(
            vec![crate::engine::ToolSpec {
                name: "declared_anyof".to_string(),
                description: None,
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "id": { "anyOf": [{"type": "string"}, {"type": "integer"}] },
                        "flag": { "anyOf": [{"type": "string"}, {"type": "boolean"}] },
                        "empty": { "anyOf": [{"type": "string"}, {"type": "null"}] },
                        "n": { "type": "integer" }
                    }
                })),
            }],
            ResolvedToolChoice::Auto,
            parser_for_format(OutputFormat::MistralLarge5, false),
        );
        let input = concat!(
            "[TOOL_CALLS]declared_anyof[ARGS]{\"id\":\"123\",\"flag\":\"true\",\"empty\":\"null\",\"n\":42}",
            "[TOOL_CALLS]unoffered[ARGS]{\"id\":\"123\",\"flag\":\"true\",\"empty\":\"null\",\"n\":42}"
        );
        let mut calls = Vec::new();
        for ch in input.chars() {
            let mut buf = [0u8; 4];
            for ev in assembler.on_text(ch.encode_utf8(&mut buf)).unwrap() {
                if let OutEvent::ToolCall(tc) = ev {
                    calls.push(tc);
                }
            }
        }
        assert_eq!(calls.len(), 2);
        for (idx, expected_name) in [(0, "declared_anyof"), (1, "unoffered")] {
            assert_eq!(calls[idx]["function"]["name"], expected_name);
            let args: serde_json::Value =
                serde_json::from_str(calls[idx]["function"]["arguments"].as_str().unwrap())
                    .unwrap();
            assert_eq!(args["id"], json!("123"));
            assert_eq!(args["flag"], json!("true"));
            assert_eq!(args["empty"], json!("null"));
            assert_eq!(args["n"], json!(42));
        }

        // Verify ParsedArguments variant directly.
        let mut p = MistralToolsParser::new(false);
        let outcomes = p.feed("[TOOL_CALLS]fn[ARGS]{\"x\":\"123\"}").unwrap();
        assert!(matches!(
            &outcomes[0],
            Outcome::Call(ParsedCall {
                arguments: ParsedArguments::JsonObject(_),
                ..
            })
        ));
    }

    #[test]
    fn finish_emits_prose_before_trailing_partial_marker_in_content() {
        let mut parser = Box::new(MistralToolsParser::new(false));
        let fed = parser.feed("Answer [TOOL").unwrap();
        let (finished, truncated) = parser.finish();
        assert!(truncated, "trailing partial marker must mark truncated");
        let combined: String = fed
            .into_iter()
            .chain(finished)
            .filter_map(|o| match o {
                Outcome::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(combined, "Answer ");
    }

    #[test]
    fn parse_tools_false_passes_literal_tool_calls_through_as_content() {
        let mut parser = Box::new(MistralToolsParser::new(true).with_tool_parsing(false));
        let input = "Thinking.[/THINK]Use [TOOL_CALLS]fn1[ARGS]{\"a\":1} literally.";
        let mut out = Vec::new();
        for ch in input.chars() {
            let mut buf = [0u8; 4];
            out.extend(parser.feed(ch.encode_utf8(&mut buf)).unwrap());
        }
        let (tail, truncated) = parser.finish();
        out.extend(tail);
        assert!(!truncated);
        assert!(
            !out.iter().any(|o| matches!(o, Outcome::Call(_))),
            "must not emit tool calls when parse_tools is false"
        );
        let reasoning: String = out
            .iter()
            .filter_map(|o| match o {
                Outcome::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = out
            .iter()
            .filter_map(|o| match o {
                Outcome::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Thinking.");
        assert_eq!(content, "Use [TOOL_CALLS]fn1[ARGS]{\"a\":1} literally.");
    }

    #[test]
    fn finish_marks_truncated_on_partial_think_close_in_thinking() {
        let mut parser = Box::new(MistralToolsParser::new(true));
        let fed = parser.feed("Reasoning [/THI").unwrap();
        let (tail, truncated) = parser.finish();
        assert!(truncated, "trailing partial [/THINK] must mark truncated");
        let combined: String = fed
            .into_iter()
            .chain(tail)
            .filter_map(|o| match o {
                Outcome::Reasoning(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(combined, "Reasoning ");
    }
}
