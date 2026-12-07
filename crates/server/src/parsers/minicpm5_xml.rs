//! The MiniCPM5 `<think>` + XML `<function>/<param>` native tool-call format.
//!
//! `minicpm5_moe` chat templates emit reasoning inside `<think>...</think>` and
//! native tool calls as:
//!
//! ```text
//! <function name="get_weather"><param name="city">Beijing</param><param name="note"><![CDATA[line1
//! line2]]></param></function>
//! ```
//!
//! Multiple `<function ...>...</function>` calls may appear in one response.
//! A `</param>` or `</function>` inside a `<![CDATA[...]]>` block is treated as
//! literal parameter text and never closes the enclosing tag.

use super::{NativeToolParser, Outcome, ParsedCall, ToolParseError};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const FUNC_OPEN: &str = "<function";
const FUNC_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<param";
const PARAM_CLOSE: &str = "</param>";
const CDATA_OPEN: &str = "<![CDATA[";
const CDATA_CLOSE: &str = "]]>";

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

/// Find the closing `</function>` tag outside any `<![CDATA[...]]>` section.
///
/// Returns `None` if no closing tag exists yet (or an unclosed CDATA section
/// hides the rest of the buffer during streaming).
fn find_function_close(text: &str, mut start: usize, is_final: bool) -> Option<usize> {
    while let Some(rel_end) = text[start..].find(FUNC_CLOSE) {
        let end = start + rel_end;
        if let Some(rel_cdata) = text[start..end].find(CDATA_OPEN) {
            let cdata_start = start + rel_cdata;
            let after_open = cdata_start + CDATA_OPEN.len();
            if let Some(rel_cdata_end) = text[after_open..].find(CDATA_CLOSE) {
                start = after_open + rel_cdata_end + CDATA_CLOSE.len();
                continue;
            }
            return if is_final { Some(end) } else { None };
        }
        return Some(end);
    }
    None
}

/// Parse `<tag name="value"...>` or `<tagname="value"...>` starting at `0` in `s`.
///
/// Returns `Some((attr_value, end_byte_offset_after_gt))` or `None` if malformed.
fn parse_named_open_tag(s: &str, tag: &str) -> Option<(String, usize)> {
    let rest = s.strip_prefix(tag)?;
    let gt_rel = rest.find('>')?;
    let attrs = &rest[..gt_rel];
    // Require whitespace or immediate `name=` (for collapsed `<functionname=...>`).
    let trimmed = attrs.trim_start();
    let after_name_kw = trimmed.strip_prefix("name")?;
    let after_eq = after_name_kw.trim_start().strip_prefix('=')?.trim_start();
    let quote = after_eq.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let val_start = &after_eq[quote.len_utf8()..];
    let val_end = val_start.find(quote)?;
    let value = val_start[..val_end].trim().to_string();
    if value.is_empty() {
        return None;
    }
    Some((value, tag.len() + gt_rel + 1))
}

fn unescape_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let entity = &after[..semi];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Read one parameter body starting right after `<param name="...">` up to `</param>`
/// (respecting `<![CDATA[...]]>`). Returns `(decoded_value, next_pos_in_body)`.
fn read_param_value(body: &str, start: usize) -> (String, usize) {
    let trimmed_start = start + (body[start..].len() - body[start..].trim_start().len());
    if body[trimmed_start..].starts_with(CDATA_OPEN) {
        let content_start = trimmed_start + CDATA_OPEN.len();
        if let Some(rel_end) = body[content_start..].find(CDATA_CLOSE) {
            let cdata_end = content_start + rel_end;
            let val = body[content_start..cdata_end].to_string();
            let mut after = cdata_end + CDATA_CLOSE.len();
            let ws = body[after..].len() - body[after..].trim_start().len();
            if body[after + ws..].starts_with(PARAM_CLOSE) {
                after = after + ws + PARAM_CLOSE.len();
            }
            return (val, after);
        }
    }

    if let Some(rel_close) = body[start..].find(PARAM_CLOSE) {
        let close_pos = start + rel_close;
        // Guard against an unclosed param followed immediately by another `<param`.
        if let Some(rel_next) = body[start..close_pos].find(PARAM_OPEN) {
            let stop = start + rel_next;
            let raw = body[start..stop].trim();
            return (unescape_xml_entities(raw), stop);
        }
        let raw = &body[start..close_pos];
        return (unescape_xml_entities(raw), close_pos + PARAM_CLOSE.len());
    }

    if let Some(rel_next) = body[start..].find(PARAM_OPEN) {
        let stop = start + rel_next;
        let raw = body[start..stop].trim();
        return (unescape_xml_entities(raw), stop);
    }

    (unescape_xml_entities(body[start..].trim()), body.len())
}

fn parse_function_block(block: &str) -> Result<ParsedCall, ToolParseError> {
    let (name, body_start) = parse_named_open_tag(block, FUNC_OPEN).ok_or_else(|| {
        ToolParseError::Malformed(format!("malformed <function> opener in '{block}'"))
    })?;
    let body = block[body_start..]
        .strip_suffix(FUNC_CLOSE)
        .ok_or_else(|| ToolParseError::Malformed("missing </function> closing tag".into()))?;

    let mut parameters = Vec::new();
    let mut pos = 0usize;
    while pos < body.len() {
        let ws = body[pos..].len() - body[pos..].trim_start().len();
        pos += ws;
        if pos >= body.len() {
            break;
        }
        if !body[pos..].starts_with(PARAM_OPEN) {
            return Err(ToolParseError::Malformed(format!(
                "unexpected text inside <function name=\"{name}\">: '{}'",
                &body[pos..body.len().min(pos + 32)]
            )));
        }
        let (param_name, tag_len) =
            parse_named_open_tag(&body[pos..], PARAM_OPEN).ok_or_else(|| {
                ToolParseError::Malformed(format!(
                    "malformed <param> opener inside <function name=\"{name}\">"
                ))
            })?;
        let (value, next_pos) = read_param_value(body, pos + tag_len);
        parameters.push((param_name, value));
        pos = next_pos;
    }

    Ok(ParsedCall { name, parameters })
}

/// Streaming parser for MiniCPM5 `<think>` + `<function>/<param>` XML output.
pub struct MiniCpm5XmlToolParser {
    raw: String,
    thinking: bool,
    after_think: bool,
    after_call: bool,
}

impl MiniCpm5XmlToolParser {
    /// Create a streaming parser; when `starts_in_thinking` is `true`, the
    /// generation prompt already emitted `<think>\n`.
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            raw: String::new(),
            thinking: starts_in_thinking,
            after_think: false,
            after_call: false,
        }
    }

    fn emit_prose(&mut self, text: &str, out: &mut Vec<Outcome>) {
        let text = if self.after_call {
            self.after_call = false;
            text.strip_prefix('\n').unwrap_or(text)
        } else {
            text
        };
        if !text.is_empty() {
            out.push(Outcome::Content(text.to_string()));
        }
    }

    fn drain(&mut self, is_final: bool) -> Result<(Vec<Outcome>, bool), ToolParseError> {
        let mut out = Vec::new();
        let mut truncated = false;

        loop {
            if self.thinking {
                match self.raw.find(THINK_CLOSE) {
                    Some(pos) => {
                        if pos > 0 {
                            out.push(Outcome::Reasoning(self.raw[..pos].to_string()));
                        }
                        self.raw.drain(..pos + THINK_CLOSE.len());
                        self.thinking = false;
                        self.after_think = true;
                        continue;
                    }
                    None => {
                        if is_final {
                            if !self.raw.is_empty() {
                                out.push(Outcome::Reasoning(std::mem::take(&mut self.raw)));
                            }
                            break;
                        }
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

            let next_think = self.raw.find(THINK_OPEN);
            let next_func = self.raw.find(FUNC_OPEN);
            match (next_think, next_func) {
                (Some(tp), Some(fp)) if tp < fp => {
                    if tp > 0 {
                        let before = self.raw[..tp].to_string();
                        self.emit_prose(&before, &mut out);
                    }
                    self.raw.drain(..tp + THINK_OPEN.len());
                    if self.raw.starts_with('\n') {
                        self.raw.drain(..1);
                    }
                    self.thinking = true;
                    continue;
                }
                (Some(tp), None) => {
                    if tp > 0 {
                        let before = self.raw[..tp].to_string();
                        self.emit_prose(&before, &mut out);
                    }
                    self.raw.drain(..tp + THINK_OPEN.len());
                    if self.raw.starts_with('\n') {
                        self.raw.drain(..1);
                    }
                    self.thinking = true;
                    continue;
                }
                (_, Some(fp)) => {
                    if fp > 0 {
                        let before = self.raw[..fp].to_string();
                        self.emit_prose(&before, &mut out);
                        self.raw.drain(..fp);
                    }
                    // Wait until the `<function ...>` opening tag closes with `>`.
                    let Some(open_gt) = self.raw.find('>') else {
                        if is_final {
                            truncated = true;
                            self.raw.clear();
                        }
                        break;
                    };
                    // If `<function` wasn't followed by a valid `name=...` attribute before `>`,
                    // treat `<function` as plain prose rather than stalling forever.
                    if parse_named_open_tag(&self.raw[..=open_gt], FUNC_OPEN).is_none() {
                        let lit = self.raw[..FUNC_OPEN.len()].to_string();
                        self.emit_prose(&lit, &mut out);
                        self.raw.drain(..FUNC_OPEN.len());
                        continue;
                    }
                    let Some(close_pos) = find_function_close(&self.raw, open_gt + 1, is_final)
                    else {
                        if is_final {
                            truncated = true;
                            self.raw.clear();
                        }
                        break;
                    };
                    let block_end = close_pos + FUNC_CLOSE.len();
                    let block = self.raw[..block_end].to_string();
                    self.raw.drain(..block_end);
                    let call = parse_function_block(&block)?;
                    out.push(Outcome::Call(call));
                    self.after_call = true;
                    continue;
                }
                (None, None) => {
                    if is_final {
                        if !self.raw.is_empty() {
                            let tail = std::mem::take(&mut self.raw);
                            self.emit_prose(&tail, &mut out);
                        }
                        break;
                    }
                    let hold = trailing_prefix_hold(&self.raw, &[THINK_OPEN, FUNC_OPEN]);
                    let cut = self.raw.len() - hold;
                    if cut > 0 {
                        let prose = self.raw[..cut].to_string();
                        self.raw.drain(..cut);
                        self.emit_prose(&prose, &mut out);
                    }
                    break;
                }
            }
        }

        Ok((out, truncated))
    }
}

impl NativeToolParser for MiniCpm5XmlToolParser {
    fn feed(&mut self, delta: &str) -> Result<Vec<Outcome>, ToolParseError> {
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        self.raw.push_str(delta);
        let (outcomes, _) = self.drain(false)?;
        Ok(outcomes)
    }

    fn finish(mut self: Box<Self>) -> (Vec<Outcome>, bool) {
        match self.drain(true) {
            Ok((outcomes, truncated)) => (outcomes, truncated),
            Err(_) => (Vec::new(), true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_chunks(starts_in_thinking: bool, chunks: &[&str]) -> (Vec<Outcome>, bool) {
        let mut parser = Box::new(MiniCpm5XmlToolParser::new(starts_in_thinking));
        let mut all = Vec::new();
        for chunk in chunks {
            all.extend(parser.feed(chunk).unwrap());
        }
        let (tail, truncated) = parser.finish();
        all.extend(tail);
        (all, truncated)
    }

    fn merge_outcomes(outcomes: Vec<Outcome>) -> Vec<Outcome> {
        let mut merged: Vec<Outcome> = Vec::new();
        for o in outcomes {
            match (merged.last_mut(), o) {
                (Some(Outcome::Reasoning(a)), Outcome::Reasoning(b)) => a.push_str(&b),
                (Some(Outcome::Content(a)), Outcome::Content(b)) => a.push_str(&b),
                (_, other) => merged.push(other),
            }
        }
        merged
    }

    #[test]
    fn parses_thinking_content_multiple_calls_and_cdata_char_by_char() {
        let full = "Let me check.\n</think>\n\nChecking now.\n<function name=\"get_weather\"><param name=\"city\">Beijing</param><param name=\"code\"><![CDATA[if a < b && c:\n  print(\"</param></function>\")]]></param></function>\n<function name=\"get_time\"><param name=\"tz\">Asia/Shanghai &amp; UTC+8</param></function>";
        let char_chunks: Vec<String> = full.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = char_chunks.iter().map(String::as_str).collect();

        let (outcomes, truncated) = run_chunks(true, &refs);
        assert!(!truncated);
        let merged = merge_outcomes(outcomes);
        assert_eq!(
            merged,
            vec![
                Outcome::Reasoning("Let me check.\n".into()),
                Outcome::Content("Checking now.\n".into()),
                Outcome::Call(ParsedCall {
                    name: "get_weather".into(),
                    parameters: vec![
                        ("city".into(), "Beijing".into()),
                        (
                            "code".into(),
                            "if a < b && c:\n  print(\"</param></function>\")".into()
                        ),
                    ],
                }),
                Outcome::Call(ParsedCall {
                    name: "get_time".into(),
                    parameters: vec![("tz".into(), "Asia/Shanghai & UTC+8".into())],
                }),
            ]
        );
    }

    #[test]
    fn reports_truncated_unclosed_function_call() {
        let (outcomes, truncated) = run_chunks(
            false,
            &["Hello <function name=\"search\"><param name=\"q\">rust"],
        );
        assert!(truncated);
        assert_eq!(
            merge_outcomes(outcomes),
            vec![Outcome::Content("Hello ".into())]
        );
    }
}
