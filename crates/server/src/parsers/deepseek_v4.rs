//! The DeepSeek-V4.1 `<think>` + DSML parallel tool-call output format.
//!
//! DeepSeek-V4.1 emits optional reasoning inside `<think>...</think>` followed
//! by prose and/or one or more parallel tool invocations inside a DSML block:
//!
//! ```text
//! <｜DSML｜ calls>
//! <｜DSML｜ invoke name="get_weather">
//! <｜DSML｜ parameter name="city" string="true">Tokyo</｜DSML｜ parameter>
//! <｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
//! </｜DSML｜ invoke>
//! <｜DSML｜ invoke name="get_time">
//! <｜DSML｜ parameter name="tz" string="true">Asia/Tokyo</｜DSML｜ parameter>
//! </｜DSML｜ invoke>
//! </｜DSML｜ calls>
//! ```
//!
//! Also tolerates non-space V3.2 (`<｜DSML｜function_calls>`) and V4
//! (`<｜DSML｜tool_calls>`) DSML block variants gracefully when encountered.
//!
//! Streaming contract:
//! - When `starts_in_thinking` is `true` (generation prompt opened `<think>`),
//!   output starts inside reasoning and transitions out on `</think>` (or, when
//!   tool parsing is enabled, on a DSML calls block opener if the model jumps
//!   directly into tool calls).
//! - Holds back only genuine trailing strict prefixes of active delimiters; since
//!   every marker begins with ASCII `<`, cut offsets always fall on a valid
//!   UTF-8 character boundary.
//! - Each `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` emits as soon as it closes
//!   so parallel tool calls stream incrementally, while `finish` reports
//!   `truncated = true` if the stream ends inside an unclosed DSML block.
//! - Preserves `string="true|false"` per-parameter typing hints for
//!   [`super::Assembler`] via [`NativeToolParser::feed_typed`] and
//!   [`NativeToolParser::finish_typed`].

use super::{
    NativeToolParser, Outcome, ParsedCall, ToolParseError, TypedOutcome, TypedParameter,
    TypedParsedCall,
};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

const V41_CALLS_OPEN: &str = "<｜DSML｜ calls>";
const V41_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const V41_INVOKE_OPEN: &str = "<｜DSML｜ invoke";
const V41_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const V41_PARAM_OPEN: &str = "<｜DSML｜ parameter";
const V41_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

const V32_CALLS_OPEN: &str = "<｜DSML｜function_calls>";
const V32_CALLS_CLOSE: &str = "</｜DSML｜function_calls>";
const V4_CALLS_OPEN: &str = "<｜DSML｜tool_calls>";
const V4_CALLS_CLOSE: &str = "</｜DSML｜tool_calls>";
const COMPACT_INVOKE_OPEN: &str = "<｜DSML｜invoke";
const COMPACT_INVOKE_CLOSE: &str = "</｜DSML｜invoke>";
const COMPACT_PARAM_OPEN: &str = "<｜DSML｜parameter";
const COMPACT_PARAM_CLOSE: &str = "</｜DSML｜parameter>";

const DSML_PREFIX_MIN_TRUNCATION_BYTES: usize = "<｜".len();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsmlDialect {
    /// V4.1: `<｜DSML｜ calls>` ... `</｜DSML｜ calls>`
    V41,
    /// V4: `<｜DSML｜tool_calls>` ... `</｜DSML｜tool_calls>`
    V4,
    /// V3.2: `<｜DSML｜function_calls>` ... `</｜DSML｜function_calls>`
    V32,
}

impl DsmlDialect {
    const fn calls_open(self) -> &'static str {
        match self {
            Self::V41 => V41_CALLS_OPEN,
            Self::V4 => V4_CALLS_OPEN,
            Self::V32 => V32_CALLS_OPEN,
        }
    }

    const fn calls_close(self) -> &'static str {
        match self {
            Self::V41 => V41_CALLS_CLOSE,
            Self::V4 => V4_CALLS_CLOSE,
            Self::V32 => V32_CALLS_CLOSE,
        }
    }
}

const CALLS_DIALECTS: [DsmlDialect; 3] = [DsmlDialect::V41, DsmlDialect::V4, DsmlDialect::V32];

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

fn is_strict_prefix_of_any(text: &str, markers: &[&str]) -> bool {
    !text.is_empty()
        && markers
            .iter()
            .any(|marker| text.len() < marker.len() && marker.starts_with(text))
}

fn find_first_calls_open(text: &str) -> Option<(usize, DsmlDialect)> {
    CALLS_DIALECTS
        .iter()
        .filter_map(|&dialect| text.find(dialect.calls_open()).map(|pos| (pos, dialect)))
        .min_by_key(|&(pos, _)| pos)
}

fn find_open_tag_end(
    raw: &str,
    attr_start: usize,
    tag_label: &str,
) -> Result<Option<usize>, ToolParseError> {
    let bytes = raw.as_bytes();
    let mut quote: Option<u8> = None;
    let mut pos = attr_start;
    while pos < bytes.len() {
        let b = bytes[pos];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Ok(Some(pos));
                } else if b == b'<' {
                    return Err(ToolParseError::Malformed(format!(
                        "unexpected '<' inside {tag_label} opening tag"
                    )));
                }
            }
        }
        pos += 1;
    }
    Ok(None)
}

struct TagAttrs {
    name: String,
    is_string: Option<bool>,
}

fn parse_tag_attributes(
    attrs: &str,
    tag_label: &str,
    allow_string_attr: bool,
) -> Result<TagAttrs, ToolParseError> {
    let bytes = attrs.as_bytes();
    let mut pos = 0usize;
    let mut found_name: Option<String> = None;
    let mut found_string: Option<bool> = None;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let key_start = pos;
        while pos < bytes.len()
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'='
            && bytes[pos] != b'<'
            && bytes[pos] != b'>'
        {
            pos += 1;
        }
        let key = &attrs[key_start..pos];
        if key.is_empty() {
            return Err(ToolParseError::Malformed(format!(
                "malformed attribute in {tag_label}"
            )));
        }
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'=' {
            return Err(ToolParseError::Malformed(format!(
                "expected '=' after attribute '{key}' in {tag_label}"
            )));
        }
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || !matches!(bytes[pos], b'"' | b'\'') {
            return Err(ToolParseError::Malformed(format!(
                "attribute '{key}' in {tag_label} must be quoted"
            )));
        }
        let quote = bytes[pos];
        pos += 1;
        let val_start = pos;
        while pos < bytes.len() && bytes[pos] != quote {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(ToolParseError::Malformed(format!(
                "unterminated quote for attribute '{key}' in {tag_label}"
            )));
        }
        let val = &attrs[val_start..pos];
        pos += 1;

        match key {
            "name" => {
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    return Err(ToolParseError::Malformed(format!(
                        "attribute 'name' in {tag_label} must not be empty"
                    )));
                }
                if found_name.is_some() {
                    return Err(ToolParseError::Malformed(format!(
                        "duplicate 'name' attribute in {tag_label}"
                    )));
                }
                found_name = Some(trimmed.to_string());
            }
            "string" if allow_string_attr => {
                if found_string.is_some() {
                    return Err(ToolParseError::Malformed(format!(
                        "duplicate 'string' attribute in {tag_label}"
                    )));
                }
                found_string = match val.trim() {
                    "true" => Some(true),
                    "false" => Some(false),
                    other => {
                        return Err(ToolParseError::Malformed(format!(
                            "attribute 'string' in {tag_label} must be \"true\" or \"false\", got \"{other}\""
                        )));
                    }
                };
            }
            _ => {}
        }
    }

    let name = found_name.ok_or_else(|| {
        ToolParseError::Malformed(format!("missing required 'name' attribute in {tag_label}"))
    })?;
    Ok(TagAttrs {
        name,
        is_string: found_string,
    })
}

fn starts_with_any<'a>(text: &str, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|prefix| text.starts_with(prefix))
}

fn find_first_tag<'a>(text: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    tags.iter()
        .filter_map(|&tag| text.find(tag).map(|pos| (pos, tag)))
        .min_by_key(|&(pos, _)| pos)
}

/// Maximum byte length of a DSML parameter closing tag (`</｜DSML｜ parameter>`).
const MAX_PARAM_CLOSE_BYTES: usize = V41_PARAM_CLOSE.len();

/// Incremental state while streaming a single `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` block.
struct PendingInvoke {
    name: String,
    parameters: Vec<TypedParameter>,
    open_param: Option<TagAttrs>,
    /// Byte offset inside `DeepSeekV4ToolParser::raw` from which to resume scanning
    /// for the closing parameter tag, keeping large streamed payloads strictly O(n).
    param_scan_offset: usize,
}

/// Streaming parser for DeepSeek-V4.1 `<think>` reasoning and DSML parallel tool calls.
pub struct DeepSeekV4ToolParser {
    raw: String,
    thinking: bool,
    parse_tools: bool,
    in_tool_calls: Option<DsmlDialect>,
    pending_invoke: Option<PendingInvoke>,
    calls_in_group: usize,
    after_think: bool,
    after_call: bool,
}

impl DeepSeekV4ToolParser {
    /// Create a streaming parser; when `starts_in_thinking` is `true`, the
    /// generation prompt already opened `<think>` at token 0.
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            raw: String::new(),
            thinking: starts_in_thinking,
            parse_tools: true,
            in_tool_calls: None,
            pending_invoke: None,
            calls_in_group: 0,
            after_think: false,
            after_call: false,
        }
    }

    /// Enable or disable DSML tool-call parsing while keeping `<think>` extraction active.
    pub fn with_tool_parsing(mut self, enabled: bool) -> Self {
        self.parse_tools = enabled;
        self
    }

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
            None
        } else {
            Some(text.to_string())
        }
    }

    fn drain_typed(&mut self) -> Result<Vec<TypedOutcome>, ToolParseError> {
        let mut out = Vec::new();
        loop {
            if self.thinking {
                let think_end = self.raw.find(THINK_CLOSE);
                let dsml_end = if self.parse_tools {
                    find_first_calls_open(&self.raw)
                } else {
                    None
                };
                match (think_end, dsml_end) {
                    (Some(t_pos), d_opt) if d_opt.is_none_or(|(d_pos, _)| t_pos <= d_pos) => {
                        if t_pos > 0 {
                            out.push(TypedOutcome::Reasoning(self.raw[..t_pos].to_string()));
                        }
                        self.raw.drain(..t_pos + THINK_CLOSE.len());
                        self.thinking = false;
                        self.after_think = true;
                        continue;
                    }
                    (_, Some((d_pos, dialect))) => {
                        if d_pos > 0 {
                            out.push(TypedOutcome::Reasoning(self.raw[..d_pos].to_string()));
                        }
                        self.raw.drain(..d_pos + dialect.calls_open().len());
                        self.thinking = false;
                        self.after_think = false;
                        self.in_tool_calls = Some(dialect);
                        self.calls_in_group = 0;
                        continue;
                    }
                    (None, None) => {
                        let markers: &[&str] = if self.parse_tools {
                            &[THINK_CLOSE, V41_CALLS_OPEN, V32_CALLS_OPEN, V4_CALLS_OPEN]
                        } else {
                            &[THINK_CLOSE]
                        };
                        let hold = trailing_prefix_hold(&self.raw, markers);
                        let cut = self.raw.len() - hold;
                        if cut > 0 {
                            out.push(TypedOutcome::Reasoning(self.raw[..cut].to_string()));
                            self.raw.drain(..cut);
                        }
                        break;
                    }
                    _ => unreachable!("think_end and dsml_end covered"),
                }
            }

            if self.after_think {
                let leading = self.raw.len() - self.raw.trim_start_matches('\n').len();
                if leading > 0 {
                    self.raw.drain(..leading);
                }
                if !self.raw.is_empty() {
                    self.after_think = false;
                }
            }

            if let Some(dialect) = self.in_tool_calls {
                if let Some(mut invoke) = self.pending_invoke.take() {
                    if let Some(param_attrs) = invoke.open_param.take() {
                        // Scan only the newly appended window (with overlap for split tags)
                        // so streaming arbitrarily large tool arguments stays O(n).
                        let mut start = invoke.param_scan_offset.min(self.raw.len());
                        while start > 0 && !self.raw.is_char_boundary(start) {
                            start -= 1;
                        }
                        if let Some((close_rel, close_tag)) = find_first_tag(
                            &self.raw[start..],
                            &[V41_PARAM_CLOSE, COMPACT_PARAM_CLOSE],
                        ) {
                            let close_pos = start + close_rel;
                            let value = self.raw[..close_pos].to_string();
                            self.raw.drain(..close_pos + close_tag.len());
                            invoke.parameters.push(TypedParameter {
                                name: param_attrs.name,
                                value,
                                is_string: param_attrs.is_string,
                            });
                            invoke.param_scan_offset = 0;
                            self.pending_invoke = Some(invoke);
                            continue;
                        }
                        invoke.param_scan_offset =
                            self.raw.len().saturating_sub(MAX_PARAM_CLOSE_BYTES);
                        invoke.open_param = Some(param_attrs);
                        self.pending_invoke = Some(invoke);
                        break;
                    }

                    let ws = self.raw.len() - self.raw.trim_start().len();
                    if ws > 0 {
                        self.raw.drain(..ws);
                    }
                    if self.raw.is_empty() {
                        self.pending_invoke = Some(invoke);
                        break;
                    }
                    if let Some(close_tag) =
                        starts_with_any(&self.raw, &[V41_INVOKE_CLOSE, COMPACT_INVOKE_CLOSE])
                    {
                        self.raw.drain(..close_tag.len());
                        self.calls_in_group += 1;
                        out.push(TypedOutcome::Call(TypedParsedCall {
                            name: invoke.name,
                            parameters: invoke.parameters,
                        }));
                        continue;
                    }
                    if let Some(param_open) =
                        starts_with_any(&self.raw, &[V41_PARAM_OPEN, COMPACT_PARAM_OPEN])
                    {
                        let param_after_tag = param_open.len();
                        if param_after_tag == self.raw.len() {
                            self.pending_invoke = Some(invoke);
                            break;
                        }
                        if !self.raw.as_bytes()[param_after_tag].is_ascii_whitespace() {
                            return Err(ToolParseError::Malformed(format!(
                                "expected whitespace after '{param_open}'"
                            )));
                        }
                        let Some(param_gt) =
                            find_open_tag_end(&self.raw, param_after_tag, param_open)?
                        else {
                            self.pending_invoke = Some(invoke);
                            break;
                        };
                        let param_attrs = parse_tag_attributes(
                            &self.raw[param_after_tag..param_gt],
                            param_open,
                            true,
                        )?;
                        self.raw.drain(..param_gt + 1);
                        invoke.open_param = Some(param_attrs);
                        invoke.param_scan_offset = 0;
                        self.pending_invoke = Some(invoke);
                        continue;
                    }
                    if is_strict_prefix_of_any(
                        &self.raw,
                        &[
                            V41_INVOKE_CLOSE,
                            COMPACT_INVOKE_CLOSE,
                            V41_PARAM_OPEN,
                            COMPACT_PARAM_OPEN,
                        ],
                    ) {
                        self.pending_invoke = Some(invoke);
                        break;
                    }
                    return Err(ToolParseError::Malformed(
                        "expected DSML parameter or </｜DSML｜ invoke> inside DSML invoke block"
                            .to_string(),
                    ));
                }

                let ws = self.raw.len() - self.raw.trim_start().len();
                if ws > 0 {
                    self.raw.drain(..ws);
                }
                if self.raw.is_empty() {
                    break;
                }
                let close_tag = dialect.calls_close();
                if self.raw.starts_with(close_tag) {
                    if self.calls_in_group == 0 {
                        return Err(ToolParseError::Malformed(format!(
                            "empty {} block",
                            dialect.calls_open()
                        )));
                    }
                    self.raw.drain(..close_tag.len());
                    self.in_tool_calls = None;
                    self.calls_in_group = 0;
                    self.after_call = true;
                    continue;
                }
                if let Some(open_tag) =
                    starts_with_any(&self.raw, &[V41_INVOKE_OPEN, COMPACT_INVOKE_OPEN])
                {
                    let after_tag = open_tag.len();
                    if after_tag == self.raw.len() {
                        break;
                    }
                    if !self.raw.as_bytes()[after_tag].is_ascii_whitespace() {
                        return Err(ToolParseError::Malformed(format!(
                            "expected whitespace after '{open_tag}'"
                        )));
                    }
                    let Some(open_gt) = find_open_tag_end(&self.raw, after_tag, open_tag)? else {
                        break;
                    };
                    let invoke_attrs =
                        parse_tag_attributes(&self.raw[after_tag..open_gt], open_tag, false)?;
                    self.raw.drain(..open_gt + 1);
                    self.pending_invoke = Some(PendingInvoke {
                        name: invoke_attrs.name,
                        parameters: Vec::new(),
                        open_param: None,
                        param_scan_offset: 0,
                    });
                    continue;
                }
                if is_strict_prefix_of_any(
                    &self.raw,
                    &[close_tag, V41_INVOKE_OPEN, COMPACT_INVOKE_OPEN],
                ) {
                    break;
                }
                return Err(ToolParseError::Malformed(format!(
                    "expected DSML invoke or {close_tag} inside tool calls block"
                )));
            }

            let think_open = self.raw.find(THINK_OPEN);
            let calls_open = if self.parse_tools {
                find_first_calls_open(&self.raw)
            } else {
                None
            };
            match (think_open, calls_open) {
                (Some(t_pos), c_opt) if c_opt.is_none_or(|(c_pos, _)| t_pos <= c_pos) => {
                    if t_pos > 0 {
                        let prose = self.raw[..t_pos].to_string();
                        self.raw.drain(..t_pos);
                        if let Some(prose) = self.prose(&prose) {
                            out.push(TypedOutcome::Content(prose));
                        }
                    }
                    self.raw.drain(..THINK_OPEN.len());
                    self.thinking = true;
                    continue;
                }
                (_, Some((c_pos, dialect))) => {
                    if c_pos > 0 {
                        let prose = self.raw[..c_pos].to_string();
                        self.raw.drain(..c_pos);
                        if let Some(prose) = self.prose(&prose) {
                            out.push(TypedOutcome::Content(prose));
                        }
                    }
                    self.raw.drain(..dialect.calls_open().len());
                    self.in_tool_calls = Some(dialect);
                    self.calls_in_group = 0;
                    continue;
                }
                (None, None) => {
                    let markers: &[&str] = if self.parse_tools {
                        &[THINK_OPEN, V41_CALLS_OPEN, V32_CALLS_OPEN, V4_CALLS_OPEN]
                    } else {
                        &[THINK_OPEN]
                    };
                    let hold = trailing_prefix_hold(&self.raw, markers);
                    let cut = self.raw.len() - hold;
                    if cut > 0 {
                        let prose = self.raw[..cut].to_string();
                        self.raw.drain(..cut);
                        if let Some(prose) = self.prose(&prose) {
                            out.push(TypedOutcome::Content(prose));
                        }
                    }
                    break;
                }
                _ => unreachable!("think_open and calls_open covered"),
            }
        }
        Ok(out)
    }

    fn finish_typed_inner(mut self) -> (Vec<TypedOutcome>, bool) {
        let mut out = Vec::new();
        let mut truncated = false;
        if self.thinking {
            if self.parse_tools {
                let held = trailing_prefix_hold(
                    &self.raw,
                    &[V41_CALLS_OPEN, V32_CALLS_OPEN, V4_CALLS_OPEN],
                );
                if held >= DSML_PREFIX_MIN_TRUNCATION_BYTES {
                    let keep = self.raw.len() - held;
                    self.raw.truncate(keep);
                    truncated = true;
                }
            }
            if !self.raw.is_empty() {
                out.push(TypedOutcome::Reasoning(std::mem::take(&mut self.raw)));
            }
        } else if self.in_tool_calls.is_some()
            || self.pending_invoke.is_some()
            || (self.parse_tools
                && (find_first_calls_open(&self.raw).is_some()
                    || trailing_prefix_hold(
                        &self.raw,
                        &[V41_CALLS_OPEN, V32_CALLS_OPEN, V4_CALLS_OPEN],
                    ) >= DSML_PREFIX_MIN_TRUNCATION_BYTES))
        {
            truncated = true;
        } else if !self.raw.is_empty() {
            let trailing = std::mem::take(&mut self.raw);
            if let Some(trailing) = self.prose(&trailing) {
                out.push(TypedOutcome::Content(trailing));
            }
        }
        (out, truncated)
    }
}

fn typed_to_untyped(outcomes: Vec<TypedOutcome>) -> Vec<Outcome> {
    outcomes
        .into_iter()
        .map(|item| match item {
            TypedOutcome::Reasoning(r) => Outcome::Reasoning(r),
            TypedOutcome::Content(c) => Outcome::Content(c),
            TypedOutcome::Call(call) => Outcome::Call(ParsedCall::xml(
                call.name,
                call.parameters
                    .into_iter()
                    .map(|p| (p.name, p.value))
                    .collect(),
            )),
            TypedOutcome::JsonCall { name, arguments } => {
                Outcome::Call(ParsedCall::json(name, arguments))
            }
        })
        .collect()
}

impl NativeToolParser for DeepSeekV4ToolParser {
    fn feed(&mut self, delta: &str) -> Result<Vec<Outcome>, ToolParseError> {
        self.feed_typed(delta).map(typed_to_untyped)
    }

    fn finish(self: Box<Self>) -> (Vec<Outcome>, bool) {
        let (typed, truncated) = self.finish_typed();
        (typed_to_untyped(typed), truncated)
    }

    fn feed_typed(&mut self, delta: &str) -> Result<Vec<TypedOutcome>, ToolParseError> {
        self.raw.push_str(delta);
        self.drain_typed()
    }

    fn finish_typed(self: Box<Self>) -> (Vec<TypedOutcome>, bool) {
        (*self).finish_typed_inner()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::engine::{FinishReason, ToolSpec};
    use crate::parsers::{Assembler, OutEvent};
    use crate::protocol::{CompletionStop, ResolvedToolChoice};

    type DsmlParamSpec<'a> = (&'a str, bool, &'a str);

    fn v41_calls(invokes: &[(&str, &[DsmlParamSpec<'_>])]) -> String {
        let mut out = String::from("<｜DSML｜ calls>\n");
        for (name, params) in invokes {
            out.push_str(&format!("<｜DSML｜ invoke name=\"{name}\">\n"));
            for (pname, is_string, pval) in *params {
                let s = if *is_string { "true" } else { "false" };
                out.push_str(&format!(
                    "<｜DSML｜ parameter name=\"{pname}\" string=\"{s}\">{pval}</｜DSML｜ parameter>\n"
                ));
            }
            out.push_str("</｜DSML｜ invoke>\n");
        }
        out.push_str("</｜DSML｜ calls>\n");
        out
    }

    fn run_streaming_assembler(
        starts_in_thinking: bool,
        parse_tools: bool,
        offered: Vec<ToolSpec>,
        text: &str,
        chunk_chars: usize,
    ) -> (String, String, Vec<serde_json::Value>, CompletionStop) {
        let parser =
            Box::new(DeepSeekV4ToolParser::new(starts_in_thinking).with_tool_parsing(parse_tools));
        let mut assembler = Assembler::new(offered, ResolvedToolChoice::Auto, parser);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();

        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(chunk_chars.max(1)) {
            let delta: String = chunk.iter().collect();
            for ev in assembler.on_text(&delta).unwrap() {
                match ev {
                    OutEvent::Reasoning(r) => reasoning.push_str(&r),
                    OutEvent::Content(c) => content.push_str(&c),
                    OutEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        let (tail, stop) = assembler.finish(FinishReason::Stop).unwrap();
        for ev in tail {
            match ev {
                OutEvent::Reasoning(r) => reasoning.push_str(&r),
                OutEvent::Content(c) => content.push_str(&c),
                OutEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        (reasoning, content, calls, stop)
    }

    #[test]
    fn plain_text_non_streaming_and_char_streaming_with_eof_angle_bracket() {
        let input = "Hello 東京! Comparing 1 < 2 and trailing <";
        for chunk_chars in [1, 2, 7, input.chars().count()] {
            let (reasoning, content, calls, stop) =
                run_streaming_assembler(false, false, Vec::new(), input, chunk_chars);
            assert!(reasoning.is_empty());
            assert_eq!(content, input);
            assert!(calls.is_empty());
            assert_eq!(stop, CompletionStop::Stop);
        }
    }

    #[test]
    fn starts_in_thinking_true_and_false_and_bare_think_close() {
        let text = "Step 1: check city.\nStep 2: respond.</think>\nFinal answer.";
        for chunk_chars in [1, 3, text.chars().count()] {
            let (reasoning, content, calls, stop) =
                run_streaming_assembler(true, true, Vec::new(), text, chunk_chars);
            assert_eq!(reasoning, "Step 1: check city.\nStep 2: respond.");
            assert_eq!(content, "Final answer.");
            assert!(calls.is_empty());
            assert_eq!(stop, CompletionStop::Stop);
        }

        // Bare `</think>` at start when `starts_in_thinking = true` produces empty reasoning and clean content.
        let (reasoning, content, _, _) =
            run_streaming_assembler(true, true, Vec::new(), "</think>Direct reply.", 1);
        assert!(reasoning.is_empty());
        assert_eq!(content, "Direct reply.");

        // `starts_in_thinking = false` emits content directly without waiting for `</think>`,
        // while explicit `<think>...</think>` still extracts reasoning.
        let (_, direct_content, _, _) =
            run_streaming_assembler(false, false, Vec::new(), "No thinking needed.", 1);
        assert_eq!(direct_content, "No thinking needed.");

        let (explicit_r, explicit_c, _, _) = run_streaming_assembler(
            false,
            false,
            Vec::new(),
            "<think>Internal check</think>\nVisible reply.",
            1,
        );
        assert_eq!(explicit_r, "Internal check");
        assert_eq!(explicit_c, "Visible reply.");
    }

    #[test]
    fn single_and_parallel_dsml_tool_calls_with_typed_json_and_string_params() {
        let single = v41_calls(&[(
            "get_weather",
            &[
                ("city", true, "Paris"),
                ("zip", true, "75001"),
                ("days", false, "3"),
                ("metric", false, "true"),
            ],
        )]);
        let (_, content, calls, stop) =
            run_streaming_assembler(false, true, Vec::new(), &single, 1);
        assert!(content.is_empty());
        assert_eq!(stop, CompletionStop::ToolCalls);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], json!("Paris"));
        // Even with no schema (`offered` empty), `string="true"` keeps `"75001"` as string!
        assert_eq!(args["zip"], json!("75001"));
        assert_eq!(args["days"], json!(3));
        assert_eq!(args["metric"], json!(true));

        // Parallel 3-call DSML block with nested JSON objects/arrays and trailing prose.
        let parallel = format!(
            "Thinking through tools.</think>\nLet me run three checks.\n{}",
            v41_calls(&[
                (
                    "search",
                    &[("query", true, "Rust 2024"), ("limit", false, "10")]
                ),
                (
                    "batch_eval",
                    &[
                        ("items", false, "[1, 2, 3]"),
                        ("config", false, r#"{"mode":"fast","retries":2}"#),
                        ("dry_run", false, "false"),
                    ],
                ),
                ("note", &[("body", true, "true"), ("count", false, "42")]),
            ])
        );
        let full = format!("{parallel}Trailing summary.");
        for chunk_chars in [1, 2, 5, full.chars().count()] {
            let (reasoning, content, calls, stop) =
                run_streaming_assembler(true, true, Vec::new(), &full, chunk_chars);
            assert_eq!(reasoning, "Thinking through tools.");
            assert_eq!(content, "Let me run three checks.\nTrailing summary.");
            assert_eq!(stop, CompletionStop::ToolCalls);
            assert_eq!(calls.len(), 3);
            assert_eq!(calls[0]["index"], 0);
            assert_eq!(calls[0]["function"]["name"], "search");
            assert_eq!(calls[1]["index"], 1);
            assert_eq!(calls[1]["function"]["name"], "batch_eval");
            assert_eq!(calls[2]["index"], 2);
            assert_eq!(calls[2]["function"]["name"], "note");

            let a0: serde_json::Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(a0, json!({"query": "Rust 2024", "limit": 10}));

            let a1: serde_json::Value =
                serde_json::from_str(calls[1]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                a1,
                json!({
                    "items": [1, 2, 3],
                    "config": {"mode": "fast", "retries": 2},
                    "dry_run": false
                })
            );

            let a2: serde_json::Value =
                serde_json::from_str(calls[2]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(a2["body"], json!("true"));
            assert_eq!(a2["count"], json!(42));
        }
    }

    #[test]
    fn tolerates_non_space_v32_and_v4_dsml_variants_and_direct_thinking_to_calls() {
        let v32 = "<｜DSML｜function_calls>\n\
                   <｜DSML｜invoke name=\"ping\">\n\
                   <｜DSML｜parameter name=\"host\" string=\"true\">localhost</｜DSML｜parameter>\n\
                   </｜DSML｜invoke>\n\
                   </｜DSML｜function_calls>\n";
        let (_, _, calls, stop) = run_streaming_assembler(false, true, Vec::new(), v32, 1);
        assert_eq!(stop, CompletionStop::ToolCalls);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "ping");
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"host": "localhost"}));

        // Direct transition from thinking into `<｜DSML｜ calls>` without `</think>`.
        let direct = format!(
            "Need weather first.\n\n{}",
            v41_calls(&[("get_weather", &[("city", true, "Tokyo")])])
        );
        for chunk_chars in [1, direct.chars().count()] {
            let (reasoning, content, calls, stop) =
                run_streaming_assembler(true, true, Vec::new(), &direct, chunk_chars);
            assert_eq!(reasoning, "Need weather first.\n\n");
            assert!(content.is_empty());
            assert_eq!(stop, CompletionStop::ToolCalls);
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["function"]["name"], "get_weather");
        }
    }

    #[test]
    fn utf8_multibyte_boundaries_truncated_blocks_and_malformed_inputs() {
        // Multi-byte CJK + emoji across 1-char splits inside parameter values and prose.
        let text = format!(
            "思考中🚀</think>\n你好世界{}",
            v41_calls(&[("echo", &[("msg", true, "東京✨\n第二行")])])
        );
        let (reasoning, content, calls, stop) =
            run_streaming_assembler(true, true, Vec::new(), &text, 1);
        assert_eq!(reasoning, "思考中🚀");
        assert_eq!(content, "你好世界");
        assert_eq!(stop, CompletionStop::ToolCalls);
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["msg"], json!("東京✨\n第二行"));

        // Truncated DSML block at EOF reports `truncated = true` and does not emit partial tag.
        let mut p = Box::new(DeepSeekV4ToolParser::new(false));
        let early = p.feed("Hi <｜DSML｜ cal").unwrap();
        assert_eq!(early, vec![Outcome::Content("Hi ".to_string())]);
        let (tail, truncated) = p.finish();
        assert!(truncated);
        assert!(tail.is_empty());

        // Truncated DSML block at EOF inside thinking drops the partial DSML prefix
        // without leaking raw markup into reasoning.
        let mut pt = Box::new(DeepSeekV4ToolParser::new(true));
        let early_t = pt.feed("Step 1 <｜DSML｜ cal").unwrap();
        assert_eq!(early_t, vec![Outcome::Reasoning("Step 1 ".to_string())]);
        let (tail_t, truncated_t) = pt.finish();
        assert!(truncated_t);
        assert!(tail_t.is_empty());

        // Large streamed tool parameter (64 KiB fed in small chunks) parses in linear time
        // and preserves exact multi-byte payload contents.
        let big_payload = "line-東京-0123456789abcdef\n".repeat(2048);
        let big_dsml = v41_calls(&[("write_file", &[("content", true, &big_payload)])]);
        let (_, _, big_calls, big_stop) =
            run_streaming_assembler(false, true, Vec::new(), &big_dsml, 7);
        assert_eq!(big_stop, CompletionStop::ToolCalls);
        assert_eq!(big_calls.len(), 1);
        let big_args: serde_json::Value =
            serde_json::from_str(big_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(big_args["content"], json!(big_payload));

        // Malformed DSML blocks fail cleanly.
        for bad in [
            "<｜DSML｜ calls></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"\"></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"x\" string=\"maybe\">1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls>garbage</｜DSML｜ calls>",
        ] {
            let mut p = DeepSeekV4ToolParser::new(false);
            assert!(p.feed(bad).is_err(), "expected malformed error for: {bad}");
        }
    }
}
