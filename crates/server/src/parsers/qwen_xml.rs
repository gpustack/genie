//! The Qwen `<tool_call>` XML output format.
//!
//! This is the native shape the current model's chat template instructs:
//!
//! ```text
//! <tool_call>
//! <function=name>
//! <parameter=city>
//! lisbon
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! The parser is a streaming state machine over the deltas. Reasoning
//! regions come first: with thinking enabled the generation prompt opens
//! `<think>`, so the output starts inside reasoning, and anything that
//! looks like a tool call there is never a call. A block the stream ends
//! on before it closes is reported as truncated, never as a call.
//!
//! Values are raw text: exactly one leading and one trailing newline are
//! formatting, everything else is content, so multi-line values survive.
//! The parser walks block structure instead of searching for the first
//! closing tag, so a `</tool_call>` literal inside a parameter value does
//! not break the block. A value cannot contain its own closing
//! `</parameter>` tag; the format has no escaping, and that input fails as
//! malformed.

use super::{NativeToolParser, Outcome, ParsedCall, ToolParseError};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

/// Length in bytes of the longest trailing suffix of `text` that is a non-empty
/// strict prefix of any marker in `markers`.
///
/// Every marker starts with ASCII `<`, so any matching suffix begins on a valid
/// UTF-8 character boundary. Holding back only a genuine trailing marker prefix
/// (instead of a fixed byte window) lets the first streamed token flush
/// immediately without waiting for extra decode rounds while still never
/// emitting a split marker as text.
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

/// The streaming parser for the Qwen XML tool-call format.
pub struct QwenXmlToolParser {
    raw: String,
    thinking: bool,
    /// Whether `<tool_call>` blocks should be parsed as tool invocations.
    /// Disabled when no tools are offered or `tool_choice` is `none`, so
    /// literal `<tool_call>` mentions in prose never trigger parser failures.
    parse_tools: bool,
    /// Whether the last thing the parser produced was a call block, so the
    /// newline that closes the block is not read as prose.
    after_call: bool,
    /// Whether `</think>` was just consumed and leading separator newlines
    /// after it have not yet ended.
    after_think: bool,
}

impl QwenXmlToolParser {
    /// With thinking enabled, the generation prompt opens `<think>`, so the
    /// output starts in reasoning.
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            raw: String::new(),
            thinking: starts_in_thinking,
            parse_tools: true,
            after_call: false,
            after_think: false,
        }
    }

    /// Enable or disable `<tool_call>` block parsing while preserving
    /// `<think>...</think>` reasoning extraction.
    pub fn with_tool_parsing(mut self, enabled: bool) -> Self {
        self.parse_tools = enabled;
        self
    }

    /// The prose the parser emits, with the newline that terminates a call
    /// block removed.
    ///
    /// The template writes `</tool_call>` and then its own newline, and that
    /// newline closes the block rather than continuing the answer. The
    /// newline *before* the marker is the model's: it separates the answer
    /// from the marker, so it stays in the content.
    fn prose(&mut self, text: &str) -> Option<String> {
        let mut text = text;
        if self.after_think {
            text = text.trim_start_matches('\n');
            if !text.is_empty() {
                self.after_think = false;
            }
        }
        let text = if self.after_call {
            self.after_call = false;
            text.strip_prefix('\n').unwrap_or(text)
        } else {
            text
        };
        if text.is_empty() {
            return None;
        }
        Some(text.to_string())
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
                self.raw.drain(..leading);
                if !self.raw.is_empty() {
                    self.after_think = false;
                }
            }
            let call_open = if self.parse_tools {
                self.raw.find(CALL_OPEN)
            } else {
                None
            };
            let next = match (self.raw.find(THINK_OPEN), call_open) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let Some(position) = next else {
                let markers: &[&str] = if self.parse_tools {
                    &[THINK_OPEN, CALL_OPEN]
                } else {
                    &[THINK_OPEN]
                };
                let hold = trailing_prefix_hold(&self.raw, markers);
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
            match self.parse_block()? {
                Some(call) => out.push(Outcome::Call(call)),
                None => break,
            }
        }
        Ok(out)
    }

    /// Parse one `<tool_call>` block at the start of the buffer.
    ///
    /// `Ok(None)` means the block may still complete with more data; the
    /// buffer is left untouched so it is re-parsed after the next feed.
    fn parse_block(&mut self) -> Result<Option<ParsedCall>, ToolParseError> {
        let malformed = |detail: &str| ToolParseError::Malformed(detail.to_string());
        let mut cursor = match expect_token(
            &self.raw,
            skip_ws(&self.raw, CALL_OPEN.len()),
            FUNCTION_OPEN,
        ) {
            Step::Got(cursor) => cursor,
            Step::Incomplete => return Ok(None),
            Step::Malformed => return Err(malformed("expected <function=NAME> after <tool_call>")),
        };
        let Some(greater) = self.raw[cursor..].find('>') else {
            return Ok(None);
        };
        let name = self.raw[cursor..cursor + greater].trim().to_string();
        if name.is_empty() {
            return Err(malformed("the function name is empty"));
        }
        cursor += greater + 1;

        let mut parameters: Vec<(String, String)> = Vec::new();
        loop {
            let head = skip_ws(&self.raw, cursor);
            let token = next_block_token(&self.raw, head);
            match token {
                BlockToken::FunctionClose => {
                    cursor = match expect_token(&self.raw, head, FUNCTION_CLOSE) {
                        Step::Got(cursor) => cursor,
                        _ => unreachable!("classified as function close"),
                    };
                    break;
                }
                BlockToken::ParameterOpen => {
                    cursor = head + PARAMETER_OPEN.len();
                    let Some(greater) = self.raw[cursor..].find('>') else {
                        return Ok(None);
                    };
                    let parameter = self.raw[cursor..cursor + greater].trim().to_string();
                    if parameter.is_empty() {
                        return Err(malformed("a parameter name is empty"));
                    }
                    cursor += greater + 1;
                    let Some(value_end) = self.raw[cursor..].find(PARAMETER_CLOSE) else {
                        return Ok(None);
                    };
                    let mut value = self.raw[cursor..cursor + value_end].to_string();
                    if value.starts_with('\n') {
                        value.remove(0);
                    }
                    if value.ends_with('\n') {
                        value.pop();
                    }
                    cursor += value_end + PARAMETER_CLOSE.len();
                    parameters.push((parameter, value));
                }
                BlockToken::Incomplete => return Ok(None),
                BlockToken::Malformed => {
                    return Err(malformed(
                        "expected a <parameter=NAME> block or </function>",
                    ));
                }
            }
        }
        let tail = match expect_token(&self.raw, skip_ws(&self.raw, cursor), CALL_CLOSE) {
            Step::Got(cursor) => cursor,
            Step::Incomplete => return Ok(None),
            Step::Malformed => return Err(malformed("expected </tool_call> after </function>")),
        };
        self.raw.drain(..tail);
        // The block is closed; the newline that follows it closes the block
        // rather than continuing the answer.
        self.after_call = true;
        Ok(Some(ParsedCall::xml(name, parameters)))
    }
}

impl NativeToolParser for QwenXmlToolParser {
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
        } else if self.parse_tools && self.raw.contains(CALL_OPEN) {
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

/// Consume a literal token; text shorter than the token but still a prefix
/// of it counts as incomplete, since more data may complete it.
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

enum BlockToken {
    FunctionClose,
    ParameterOpen,
    Incomplete,
    Malformed,
}

fn next_block_token(raw: &str, cursor: usize) -> BlockToken {
    let rest = &raw[cursor..];
    if rest.starts_with(FUNCTION_CLOSE) {
        return BlockToken::FunctionClose;
    }
    if rest.starts_with(PARAMETER_OPEN) {
        return BlockToken::ParameterOpen;
    }
    if FUNCTION_CLOSE.starts_with(rest) || PARAMETER_OPEN.starts_with(rest) {
        return BlockToken::Incomplete;
    }
    BlockToken::Malformed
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

    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let mut text = format!("<tool_call>\n<function={name}>\n");
        for (parameter, value) in parameters {
            text.push_str(&format!("<parameter={parameter}>\n{value}\n</parameter>\n"));
        }
        text.push_str("</function>\n</tool_call>\n");
        text
    }

    fn feed_all(parser: &mut QwenXmlToolParser, text: &str) -> Vec<Outcome> {
        let mut out = parser.feed(text).unwrap();
        let (trailing, _) =
            Box::new(std::mem::replace(parser, QwenXmlToolParser::new(false))).finish();
        out.extend(trailing);
        out
    }

    #[test]
    fn a_complete_call_parses_with_raw_string_values() {
        let mut parser = QwenXmlToolParser::new(false);
        let outcomes = feed_all(
            &mut parser,
            &format!("Sure.{}", block("weather", &[("city", "lisbon")])),
        );
        // The newline the template writes after `</tool_call>` closes the
        // block; it is not another line of the answer. The newline *before*
        // the marker is the model's and stays in the content.
        assert_eq!(
            outcomes,
            vec![
                Outcome::Content("Sure.".to_string()),
                Outcome::Call(ParsedCall::xml(
                    "weather",
                    vec![("city".to_string(), "lisbon".to_string())],
                )),
            ]
        );
    }

    /// The newline before the marker belongs to the answer; the one after
    /// the closing tag belongs to the block.
    #[test]
    fn the_newline_around_a_call_is_split_between_the_answer_and_the_block() {
        let mut parser = QwenXmlToolParser::new(false);
        let outcomes = feed_all(
            &mut parser,
            &format!("Sure.\n{}", block("weather", &[("city", "lisbon")])),
        );
        assert_eq!(
            text_of(&outcomes),
            "Sure.\n",
            "the model's newline stays and the block's does not"
        );
    }

    /// Everything the parser emitted as prose or reasoning, concatenated.
    fn text_of(outcomes: &[Outcome]) -> String {
        outcomes
            .iter()
            .filter_map(|outcome| match outcome {
                Outcome::Content(text) | Outcome::Reasoning(text) => Some(text.as_str()),
                Outcome::Call(_) => None,
            })
            .collect()
    }

    /// The hold-back cuts a byte offset out of text that may be multi-byte.
    /// A cut that lands inside a character must move down to the boundary,
    /// so these feed text whose length is just past the hold-back and whose
    /// bytes are multi-byte. Each panicked before the fix.
    #[test]
    fn multibyte_prose_is_cut_on_a_character_boundary() {
        let mut parser = QwenXmlToolParser::new(false);
        let outcomes = feed_all(&mut parser, "你好世界");
        assert_eq!(text_of(&outcomes), "你好世界", "no character is lost");
    }

    /// The same cut on the reasoning side, which is the branch the template
    /// takes by default: a generation prompt that opens `<think>` starts the
    /// output inside reasoning.
    #[test]
    fn multibyte_reasoning_is_cut_on_a_character_boundary() {
        let mut parser = QwenXmlToolParser::new(true);
        let outcomes = feed_all(&mut parser, "你好世界");
        assert_eq!(text_of(&outcomes), "你好世界", "no character is lost");
    }

    /// Four bytes per character, so the byte offset past the hold-back is
    /// inside one of them rather than between two of them.
    #[test]
    fn an_emoji_is_never_split_by_the_hold_back() {
        let mut parser = QwenXmlToolParser::new(false);
        let outcomes = feed_all(&mut parser, "😀😀😀😀");
        assert_eq!(text_of(&outcomes), "😀😀😀😀", "no emoji is torn");
    }

    /// A marker that arrives across two deltas is still found after
    /// multi-byte text, and the text ahead of it reaches the reader whole.
    #[test]
    fn a_split_marker_after_multibyte_text_is_still_found() {
        let mut parser = QwenXmlToolParser::new(false);
        let whole = format!("你好世界{}", block("weather", &[("city", "里斯本")]));
        let split = whole.find(CALL_OPEN).expect("the marker is present") + 5;
        let early = parser.feed(&whole[..split]).unwrap();
        assert!(
            early
                .iter()
                .all(|outcome| !matches!(outcome, Outcome::Call(_))),
            "an unclosed block is never a call"
        );
        let late = parser.feed(&whole[split..]).unwrap();
        let calls: Vec<&ParsedCall> = late
            .iter()
            .filter_map(|outcome| match outcome {
                Outcome::Call(call) => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "the completed block parses once");
        let ParsedArguments::XmlStrings(params) = &calls[0].arguments else {
            panic!("expected XML arguments");
        };
        assert_eq!(params[0].1, "里斯本");
        let mut all = early;
        all.extend(late);
        assert_eq!(
            text_of(&all),
            "你好世界",
            "every character before the marker survives"
        );
    }

    #[test]
    fn a_block_split_across_deltas_parses_once_complete() {
        let mut parser = QwenXmlToolParser::new(false);
        let whole = block("weather", &[("city", "lisbon")]);
        // Split inside the `<function=` token itself, not only between tags.
        assert!(parser.feed(&whole[..11]).unwrap().is_empty());
        assert!(parser.feed(&whole[11..15]).unwrap().is_empty());
        let outcomes = parser.feed(&whole[15..]).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert!(matches!(outcomes[0], Outcome::Call(_)));
    }

    #[test]
    fn multiple_calls_parse_in_order_and_values_survive_markers() {
        let mut parser = QwenXmlToolParser::new(false);
        let text = format!(
            "{}{}",
            block("a", &[("x", "has </tool_call> inside")]),
            block("b", &[])
        );
        let outcomes = feed_all(&mut parser, &text);
        let calls: Vec<&ParsedCall> = outcomes
            .iter()
            .filter_map(|outcome| match outcome {
                Outcome::Call(call) => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        let ParsedArguments::XmlStrings(params0) = &calls[0].arguments else {
            panic!("expected XML arguments");
        };
        assert_eq!(params0[0].1, "has </tool_call> inside");
        assert_eq!(calls[1].name, "b");
        let ParsedArguments::XmlStrings(params1) = &calls[1].arguments else {
            panic!("expected XML arguments");
        };
        assert_eq!(params1.len(), 0);
    }

    #[test]
    fn empty_and_multiline_and_empty_string_parameters() {
        let mut parser = QwenXmlToolParser::new(false);
        let text = block("f", &[("empty", ""), ("lines", "one\ntwo"), ("blank", " ")]);
        let outcomes = feed_all(&mut parser, &text);
        match &outcomes[0] {
            Outcome::Call(call) => {
                let ParsedArguments::XmlStrings(params) = &call.arguments else {
                    panic!("expected XML arguments");
                };
                assert_eq!(params[0], ("empty".to_string(), String::new()));
                assert_eq!(params[1], ("lines".to_string(), "one\ntwo".to_string()));
                assert_eq!(params[2], ("blank".to_string(), " ".to_string()));
            }
            other => panic!("expected a call, got {other:?}"),
        }
    }

    #[test]
    fn a_truncated_block_is_never_a_call() {
        let mut parser = QwenXmlToolParser::new(false);
        let whole = block("weather", &[("city", "lisbon")]);
        let outcomes = feed_all(&mut parser, &whole[..whole.len() - 10]);
        assert!(outcomes
            .iter()
            .all(|outcome| !matches!(outcome, Outcome::Call(_))));

        let mut parser = QwenXmlToolParser::new(false);
        parser.feed(&whole[..whole.len() - 10]).unwrap();
        let (_, truncated) = Box::new(parser).finish();
        assert!(truncated, "the unclosed block must be reported");

        let (_, truncated) = Box::new(QwenXmlToolParser::new(false)).finish();
        assert!(!truncated, "a clean stream is not truncated");
    }

    #[test]
    fn structural_breakage_fails_as_malformed() {
        let mut parser = QwenXmlToolParser::new(false);
        let error = parser
            .feed("<tool_call>\ngarbage</tool_call>\n")
            .unwrap_err();
        assert!(matches!(error, ToolParseError::Malformed(_)));

        let mut parser = QwenXmlToolParser::new(false);
        let error = parser
            .feed("<tool_call>\n<function=>\n</function>\n</tool_call>\n")
            .unwrap_err();
        assert!(matches!(error, ToolParseError::Malformed(_)));
    }

    #[test]
    fn duplicate_parameters_are_preserved_in_order_for_last_value_wins() {
        let mut parser = QwenXmlToolParser::new(false);
        let outcomes = feed_all(
            &mut parser,
            "<tool_call>\n<function=a>\n<parameter=x>1</parameter>\n<parameter=x>2</parameter>\n</function>\n</tool_call>\n",
        );
        assert_eq!(
            outcomes,
            vec![Outcome::Call(ParsedCall::xml(
                "a",
                vec![
                    ("x".to_string(), "1".to_string()),
                    ("x".to_string(), "2".to_string()),
                ],
            ))]
        );
    }

    #[test]
    fn tags_inside_reasoning_are_never_calls() {
        let mut parser = QwenXmlToolParser::new(true);
        let fake = block("evil", &[]);
        let text = format!(
            "thinking about {fake}still thinking</think>\nanswer{}",
            block("real", &[])
        );
        let outcomes = feed_all(&mut parser, &text);
        let reasoning: String = outcomes
            .iter()
            .filter_map(|outcome| match outcome {
                Outcome::Reasoning(text) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(reasoning.contains("thinking about"), "{reasoning}");
        assert!(
            reasoning.contains("<tool_call>"),
            "the fake block stays in reasoning"
        );
        let calls: Vec<&ParsedCall> = outcomes
            .iter()
            .filter_map(|outcome| match outcome {
                Outcome::Call(call) => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "real");
        assert!(outcomes
            .iter()
            .any(|outcome| matches!(outcome, Outcome::Content(text) if text.contains("answer"))));
    }

    #[test]
    fn first_token_flushes_immediately_without_marker_prefix() {
        let mut thinking = QwenXmlToolParser::new(true);
        let first = thinking.feed("The").unwrap();
        assert_eq!(first.len(), 1);
        assert!(matches!(&first[0], Outcome::Reasoning(text) if text == "The"));

        let partial = thinking.feed(" end</thi").unwrap();
        assert_eq!(partial.len(), 1);
        assert!(matches!(&partial[0], Outcome::Reasoning(text) if text == " end"));

        let closed = thinking.feed("nk>\nHi").unwrap();
        assert_eq!(closed.len(), 1);
        assert!(matches!(&closed[0], Outcome::Content(text) if text == "Hi"));
    }

    #[test]
    fn disabled_tool_parsing_streams_tool_tags_as_prose_without_truncation() {
        let mut parser = Box::new(QwenXmlToolParser::new(true).with_tool_parsing(false));
        let stream =
            "plan step</think>\nSee <tool_call>\n{\"x\":1}\n</tool_call> and <tool_call> tail";
        let mut reasoning = String::new();
        let mut content = String::new();
        for chunk in stream.as_bytes().chunks(3) {
            let text = std::str::from_utf8(chunk).unwrap();
            for outcome in parser.feed(text).unwrap() {
                match outcome {
                    Outcome::Reasoning(r) => reasoning.push_str(&r),
                    Outcome::Content(c) => content.push_str(&c),
                    Outcome::Call(call) => panic!("unexpected call: {call:?}"),
                }
            }
        }
        let (tail, truncated) = parser.finish();
        assert!(
            !truncated,
            "unclosed <tool_call> must not report truncation"
        );
        for outcome in tail {
            match outcome {
                Outcome::Reasoning(r) => reasoning.push_str(&r),
                Outcome::Content(c) => content.push_str(&c),
                Outcome::Call(call) => panic!("unexpected trailing call: {call:?}"),
            }
        }
        assert_eq!(reasoning, "plan step");
        assert_eq!(
            content,
            "See <tool_call>\n{\"x\":1}\n</tool_call> and <tool_call> tail"
        );
    }
}
