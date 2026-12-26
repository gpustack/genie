//! The Hy4 `:opensource` reasoning and native tool-call output format.
//!
//! `Hy4-flash` (`hy_v4_flash`) chat templates emit reasoning inside
//! `<think:opensource>...</think:opensource>` and native tool calls as:
//!
//! ```text
//! <tool_calls:opensource>
//! <tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource>
//! </tool_calls:opensource>
//! ```
//!
//! Multiple `<tool_call:opensource>...</tool_call:opensource>` blocks may appear
//! inside a single `<tool_calls:opensource>...</tool_calls:opensource>` wrapper.
//! Each completed call is emitted as soon as its `</tool_call:opensource>` tag
//! closes, while `finish` still reports `truncated = true` (`CompletionStop::Length`)
//! if the stream ends before `</tool_calls:opensource>` closes.

use super::{NativeToolParser, Outcome, ParsedCall, ToolParseError};

const THINK_OPEN: &str = "<think:opensource>";
const THINK_CLOSE: &str = "</think:opensource>";
const CALLS_OPEN: &str = "<tool_calls:opensource>";
const CALLS_CLOSE: &str = "</tool_calls:opensource>";
const CALL_OPEN: &str = "<tool_call:opensource>";
const CALL_CLOSE: &str = "</tool_call:opensource>";
const ARG_KEY_OPEN: &str = "<arg_key:opensource>";
const ARG_KEY_CLOSE: &str = "</arg_key:opensource>";
const ARG_VALUE_OPEN: &str = "<arg_value:opensource>";
const ARG_VALUE_CLOSE: &str = "</arg_value:opensource>";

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

/// Streaming parser for the Hy4 `:opensource` reasoning and tool-call format.
pub struct Hy4OpensourceToolParser {
    raw: String,
    thinking: bool,
    after_think: bool,
    in_tool_calls: bool,
    calls_in_group: usize,
    after_call: bool,
}

impl Hy4OpensourceToolParser {
    /// Create a streaming parser; when `starts_in_thinking` is `true`, the
    /// generation prompt already opened `<think:opensource>` without closing it.
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            raw: String::new(),
            thinking: starts_in_thinking,
            after_think: false,
            in_tool_calls: false,
            calls_in_group: 0,
            after_call: false,
        }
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

    fn drain(&mut self) -> Result<Vec<Outcome>, ToolParseError> {
        let mut out = Vec::new();
        loop {
            if self.thinking {
                match self.raw.find(THINK_CLOSE) {
                    Some(position) => {
                        if position > 0 {
                            out.push(Outcome::Reasoning(self.raw[..position].to_string()));
                        }
                        self.raw.drain(..position + THINK_CLOSE.len());
                        self.thinking = false;
                        self.after_think = true;
                        continue;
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
                }
            }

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

            if self.in_tool_calls {
                let ws = self.raw.len() - self.raw.trim_start().len();
                if ws > 0 {
                    self.raw.drain(..ws);
                }
                if self.raw.is_empty() {
                    break;
                }
                if self.raw.starts_with(CALLS_CLOSE) {
                    if self.calls_in_group == 0 {
                        return Err(ToolParseError::Malformed(
                            "empty <tool_calls:opensource> block".to_string(),
                        ));
                    }
                    self.raw.drain(..CALLS_CLOSE.len());
                    self.in_tool_calls = false;
                    self.calls_in_group = 0;
                    self.after_call = true;
                    continue;
                }
                if self.raw.starts_with(CALL_OPEN) {
                    match self.parse_single_call()? {
                        Some(call) => {
                            self.calls_in_group += 1;
                            out.push(Outcome::Call(call));
                            continue;
                        }
                        None => break,
                    }
                }
                if CALLS_CLOSE.starts_with(&self.raw) || CALL_OPEN.starts_with(&self.raw) {
                    break;
                }
                return Err(ToolParseError::Malformed(
                    "expected <tool_call:opensource> or </tool_calls:opensource>".to_string(),
                ));
            }

            let next = [
                self.raw.find(THINK_OPEN),
                self.raw.find(CALLS_OPEN),
                self.raw.find(CALL_OPEN),
            ]
            .into_iter()
            .flatten()
            .min();

            let Some(position) = next else {
                let hold = trailing_prefix_hold(&self.raw, &[THINK_OPEN, CALLS_OPEN, CALL_OPEN]);
                let cut = self.raw.len() - hold;
                if cut > 0 {
                    let prose = self.raw[..cut].to_string();
                    self.raw.drain(..cut);
                    if let Some(prose) = self.prose(&prose) {
                        out.push(Outcome::Content(prose));
                    }
                }
                break;
            };

            if position > 0 {
                let prose = self.raw[..position].to_string();
                self.raw.drain(..position);
                if let Some(prose) = self.prose(&prose) {
                    out.push(Outcome::Content(prose));
                }
            }

            if self.raw.starts_with(THINK_OPEN) {
                self.raw.drain(..THINK_OPEN.len());
                self.thinking = true;
                continue;
            }
            if self.raw.starts_with(CALLS_OPEN) {
                self.raw.drain(..CALLS_OPEN.len());
                self.in_tool_calls = true;
                self.calls_in_group = 0;
                continue;
            }
            match self.parse_single_call()? {
                Some(call) => {
                    self.after_call = true;
                    out.push(Outcome::Call(call));
                }
                None => break,
            }
        }
        Ok(out)
    }

    fn parse_single_call(&mut self) -> Result<Option<ParsedCall>, ToolParseError> {
        let malformed = |detail: &str| ToolParseError::Malformed(detail.to_string());
        let mut cursor = CALL_OPEN.len();
        let rest_after_open = &self.raw[cursor..];
        let next_tag = match (
            rest_after_open.find(ARG_KEY_OPEN),
            rest_after_open.find(CALL_CLOSE),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some(name_rel_end) = next_tag else {
            if let Some(lt) = rest_after_open.find('<') {
                let tail = &rest_after_open[lt..];
                if !(ARG_KEY_OPEN.starts_with(tail) || CALL_CLOSE.starts_with(tail)) {
                    return Err(malformed(
                        "expected <arg_key:opensource> or </tool_call:opensource> after function name",
                    ));
                }
            }
            if rest_after_open[..rest_after_open.find('<').unwrap_or(rest_after_open.len())]
                .contains('>')
            {
                return Err(malformed("unexpected '>' in function name"));
            }
            return Ok(None);
        };

        let raw_name = &rest_after_open[..name_rel_end];
        if raw_name.contains('<') || raw_name.contains('>') {
            return Err(malformed("unexpected tag delimiter in function name"));
        }
        let name = raw_name.trim().to_string();
        if name.is_empty() {
            return Err(malformed("the function name is empty"));
        }
        cursor += name_rel_end;

        let mut parameters: Vec<(String, String)> = Vec::new();
        loop {
            let head = skip_ws(&self.raw, cursor);
            let rest = &self.raw[head..];
            if rest.is_empty() {
                return Ok(None);
            }
            if rest.starts_with(CALL_CLOSE) {
                cursor = head + CALL_CLOSE.len();
                self.raw.drain(..cursor);
                return Ok(Some(ParsedCall::xml(name, parameters)));
            }
            if rest.starts_with(ARG_KEY_OPEN) {
                cursor = head + ARG_KEY_OPEN.len();
                let key_rest = &self.raw[cursor..];
                let Some(key_end) = key_rest.find(ARG_KEY_CLOSE) else {
                    if let Some(lt) = key_rest.find('<') {
                        let tail = &key_rest[lt..];
                        if !ARG_KEY_CLOSE.starts_with(tail) {
                            return Err(malformed("unexpected tag inside <arg_key:opensource>"));
                        }
                    }
                    return Ok(None);
                };
                let raw_key = &key_rest[..key_end];
                if raw_key.contains('<') || raw_key.contains('>') {
                    return Err(malformed(
                        "unexpected tag delimiter inside <arg_key:opensource>",
                    ));
                }
                let key = raw_key.trim().to_string();
                if key.is_empty() {
                    return Err(malformed("an argument key is empty"));
                }
                cursor += key_end + ARG_KEY_CLOSE.len();

                let val_head = skip_ws(&self.raw, cursor);
                let val_start = match expect_token(&self.raw, val_head, ARG_VALUE_OPEN) {
                    Step::Got(pos) => pos,
                    Step::Incomplete => return Ok(None),
                    Step::Malformed => {
                        return Err(malformed(
                            "expected <arg_value:opensource> after </arg_key:opensource>",
                        ));
                    }
                };
                let Some(val_end) = self.raw[val_start..].find(ARG_VALUE_CLOSE) else {
                    return Ok(None);
                };
                let value = self.raw[val_start..val_start + val_end].to_string();
                parameters.push((key, value));
                cursor = val_start + val_end + ARG_VALUE_CLOSE.len();
                continue;
            }
            if CALL_CLOSE.starts_with(rest) || ARG_KEY_OPEN.starts_with(rest) {
                return Ok(None);
            }
            return Err(malformed(
                "expected <arg_key:opensource> or </tool_call:opensource>",
            ));
        }
    }
}

impl NativeToolParser for Hy4OpensourceToolParser {
    fn feed(&mut self, delta: &str) -> Result<Vec<Outcome>, ToolParseError> {
        self.raw.push_str(delta);
        self.drain()
    }

    fn finish(mut self: Box<Self>) -> (Vec<Outcome>, bool) {
        let mut out = Vec::new();
        let mut truncated = false;
        if self.thinking {
            if !self.raw.is_empty() {
                out.push(Outcome::Reasoning(std::mem::take(&mut self.raw)));
            }
        } else if self.in_tool_calls
            || self.raw.contains(CALLS_OPEN)
            || self.raw.contains(CALL_OPEN)
            || trailing_prefix_hold(&self.raw, &[CALLS_OPEN, CALL_OPEN, THINK_OPEN]) > 0
        {
            truncated = true;
        } else if !self.raw.is_empty() {
            let trailing = std::mem::take(&mut self.raw);
            if let Some(trailing) = self.prose(&trailing) {
                out.push(Outcome::Content(trailing));
            }
        }
        (out, truncated)
    }
}

enum Step {
    Got(usize),
    Incomplete,
    Malformed,
}

fn expect_token(raw: &str, cursor: usize, token: &str) -> Step {
    let rest = &raw[cursor..];
    if rest.len() >= token.len() {
        if rest.starts_with(token) {
            Step::Got(cursor + token.len())
        } else {
            Step::Malformed
        }
    } else if token.starts_with(rest) {
        Step::Incomplete
    } else {
        Step::Malformed
    }
}

fn skip_ws(raw: &str, cursor: usize) -> usize {
    cursor
        + raw[cursor..]
            .len()
            .saturating_sub(raw[cursor..].trim_start().len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsers::ParsedArguments;

    fn single_call(name: &str, args: &[(&str, &str)]) -> String {
        let mut out = format!("<tool_call:opensource>{name}");
        for (k, v) in args {
            out.push_str(&format!(
                "<arg_key:opensource>{k}</arg_key:opensource><arg_value:opensource>{v}</arg_value:opensource>"
            ));
        }
        out.push_str("</tool_call:opensource>");
        out
    }

    fn wrapped_calls(calls: &[(&str, &[(&str, &str)])]) -> String {
        let mut out = String::from("<tool_calls:opensource>\n");
        for (name, args) in calls {
            out.push_str(&single_call(name, args));
            out.push('\n');
        }
        out.push_str("</tool_calls:opensource>\n");
        out
    }

    #[test]
    fn streams_thinking_prose_and_multi_call_blocks_across_arbitrary_splits() {
        let stream = format!(
            "plan step 1</think:opensource>\nLet me check.{}",
            wrapped_calls(&[
                ("get_weather", &[("city", "Tokyo"), ("days", "3")]),
                ("get_time", &[("tz", "Asia/Tokyo")]),
            ])
        );

        for chunk_size in [1usize, 2, 5, 13, stream.len()] {
            let mut parser = Box::new(Hy4OpensourceToolParser::new(true));
            let mut outcomes = Vec::new();
            let bytes = stream.as_bytes();
            let mut idx = 0;
            while idx < bytes.len() {
                let end = (idx + chunk_size).min(bytes.len());
                // Advance to UTF-8 char boundary if needed (input is ASCII here).
                let delta = std::str::from_utf8(&bytes[idx..end]).unwrap();
                outcomes.extend(parser.feed(delta).unwrap());
                idx = end;
            }
            let (tail, truncated) = parser.finish();
            assert!(!truncated, "chunk_size={chunk_size}");
            outcomes.extend(tail);

            let mut reasoning = String::new();
            let mut content = String::new();
            let mut calls = Vec::new();
            for item in outcomes {
                match item {
                    Outcome::Reasoning(r) => reasoning.push_str(&r),
                    Outcome::Content(c) => content.push_str(&c),
                    Outcome::Call(call) => calls.push(call),
                }
            }
            assert_eq!(reasoning, "plan step 1", "chunk_size={chunk_size}");
            assert_eq!(content, "Let me check.", "chunk_size={chunk_size}");
            assert_eq!(calls.len(), 2, "chunk_size={chunk_size}");
            assert_eq!(calls[0].name, "get_weather");
            assert_eq!(
                calls[0].arguments,
                ParsedArguments::XmlStrings(vec![
                    ("city".to_string(), "Tokyo".to_string()),
                    ("days".to_string(), "3".to_string()),
                ])
            );
            assert_eq!(calls[1].name, "get_time");
            assert_eq!(
                calls[1].arguments,
                ParsedArguments::XmlStrings(vec![("tz".to_string(), "Asia/Tokyo".to_string())])
            );
        }
    }

    #[test]
    fn value_containing_literal_call_close_does_not_break_outer_call() {
        let raw = wrapped_calls(&[(
            "write_snippet",
            &[("body", "example </tool_call:opensource> literal")],
        )]);
        let mut parser = Box::new(Hy4OpensourceToolParser::new(false));
        let mut outcomes = parser.feed(&raw).unwrap();
        let (tail, truncated) = parser.finish();
        assert!(!truncated);
        outcomes.extend(tail);
        assert_eq!(
            outcomes,
            vec![Outcome::Call(ParsedCall::xml(
                "write_snippet",
                vec![(
                    "body".to_string(),
                    "example </tool_call:opensource> literal".to_string(),
                )],
            ))]
        );
    }

    #[test]
    fn truncated_and_malformed_inputs_report_cleanly() {
        let full = wrapped_calls(&[("ping", &[])]);
        let mut parser = Box::new(Hy4OpensourceToolParser::new(false));
        let _ = parser.feed(&full[..full.len() - 8]).unwrap();
        let (_, truncated) = parser.finish();
        assert!(
            truncated,
            "unclosed </tool_calls:opensource> must report truncation"
        );

        let mut partial_tag = Box::new(Hy4OpensourceToolParser::new(false));
        let first = partial_tag.feed("hello <tool_call:open").unwrap();
        assert_eq!(first, vec![Outcome::Content("hello ".to_string())]);
        let (tail, partial_truncated) = partial_tag.finish();
        assert!(
            partial_truncated,
            "trailing partial opening tag must report truncation"
        );
        assert!(
            tail.is_empty(),
            "partial opening tag must not leak as assistant content"
        );

        for bad in [
            "<tool_calls:opensource></tool_calls:opensource>",
            "<tool_calls:opensource><tool_call:opensource></tool_call:opensource></tool_calls:opensource>",
            "<tool_calls:opensource><tool_call:opensource>fn<arg_key:opensource></arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        ] {
            let mut p = Hy4OpensourceToolParser::new(false);
            assert!(p.feed(bad).is_err(), "expected malformed error for: {bad}");
        }
    }

    #[test]
    fn duplicate_parameters_are_preserved_in_order_and_last_value_wins() {
        let raw = wrapped_calls(&[("fn_dup", &[("x", "1"), ("y", "keep"), ("x", "2")])]);
        let mut parser = Box::new(Hy4OpensourceToolParser::new(false));
        let mut outcomes = parser.feed(&raw).unwrap();
        let (tail, truncated) = parser.finish();
        assert!(!truncated);
        outcomes.extend(tail);
        assert_eq!(
            outcomes,
            vec![Outcome::Call(ParsedCall::xml(
                "fn_dup",
                vec![
                    ("x".to_string(), "1".to_string()),
                    ("y".to_string(), "keep".to_string()),
                    ("x".to_string(), "2".to_string()),
                ],
            ))]
        );

        let mut assembler = crate::parsers::Assembler::new(
            Vec::new(),
            crate::protocol::ResolvedToolChoice::Auto,
            Box::new(Hy4OpensourceToolParser::new(false)),
        );
        let events = assembler.on_text(&raw).unwrap();
        let crate::parsers::OutEvent::ToolCall(tc) = &events[0] else {
            panic!("expected tool call");
        };
        let args: serde_json::Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["x"], 2);
        assert_eq!(args["y"], "keep");
    }
}
