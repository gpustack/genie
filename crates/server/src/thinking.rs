//! Model-agnostic thinking controls and prior-turn thinking pruning.
//!
//! All HTTP endpoints (`POST /v1/chat/completions`, `POST /v1/responses`, and
//! `POST /v1/messages`) normalize into [`crate::engine::GenerateParams`] via
//! shared helpers here:
//! - Prior assistant `reasoning_content` pruning (`preserve_thinking: false`
//!   or Anthropic `context_management` `clear_thinking_20251015`) runs once on
//!   the normalized `Vec<Message>` before the engine sees the request.
//! - Request-level `thinking_budget` and `enable_thinking` flags are validated
//!   uniformly and mapped so `thinking_budget == Some(0)` cleanly disables
//!   thinking when `enable_thinking` is unset.

use serde_json::Value;

use crate::anthropic::AnthropicError;
use crate::engine::{Message, Role};
use crate::error::ApiError;

/// How prior assistant turns' `reasoning_content` should be pruned before
/// handing the conversation to the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingHistoryPolicy {
    /// Keep all prior `reasoning_content` entries as sent by the client.
    PreserveAll,
    /// Clear `reasoning_content` on all prior assistant turns.
    ClearAll,
    /// Keep `reasoning_content` only on the most recent `keep_turns` assistant
    /// turns; clear it on all earlier assistant turns.
    KeepLastAssistantTurns(usize),
}

/// Apply `policy` to a normalized conversation in-place before engine admission.
pub fn prune_thinking_history(messages: &mut [Message], policy: ThinkingHistoryPolicy) {
    match policy {
        ThinkingHistoryPolicy::PreserveAll => {}
        ThinkingHistoryPolicy::ClearAll => {
            for message in messages.iter_mut() {
                if message.role == Role::Assistant {
                    message.reasoning_content = None;
                }
            }
        }
        ThinkingHistoryPolicy::KeepLastAssistantTurns(keep_turns) => {
            if keep_turns == 0 {
                prune_thinking_history(messages, ThinkingHistoryPolicy::ClearAll);
                return;
            }
            let mut kept = 0usize;
            for message in messages.iter_mut().rev() {
                if message.role == Role::Assistant {
                    if kept < keep_turns {
                        kept += 1;
                    } else {
                        message.reasoning_content = None;
                    }
                }
            }
        }
    }
}

/// Parse an optional non-negative integer field (`usize`), rejecting negative,
/// non-integer, or out-of-range values with 400 `invalid_value`.
pub fn parse_optional_non_negative_usize(
    value: Option<&Value>,
    field: &str,
    allow_null: bool,
) -> Result<Option<usize>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if allow_null && value.is_null() {
        return Ok(None);
    }
    let number = value.as_u64().ok_or_else(|| {
        ApiError::invalid_value(field, format!("'{field}' must be a non-negative integer"))
    })?;
    let parsed = usize::try_from(number)
        .map_err(|_| ApiError::invalid_value(field, format!("'{field}' is out of range")))?;
    Ok(Some(parsed))
}

/// Parse an optional boolean field, rejecting non-booleans with 400.
pub fn parse_optional_bool(
    value: Option<&Value>,
    field: &str,
    allow_null: bool,
) -> Result<Option<bool>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if allow_null && value.is_null() {
        return Ok(None);
    }
    value
        .as_bool()
        .map(Some)
        .ok_or_else(|| ApiError::invalid_value(field, format!("'{field}' must be a boolean")))
}

/// Parse OpenAI-compatible `chat_template_kwargs` (`enable_thinking`, `preserve_thinking`).
///
/// Rejects non-objects, unknown nested fields, and non-boolean values with 400.
pub fn parse_chat_template_kwargs(
    value: Option<&Value>,
) -> Result<(Option<bool>, Option<bool>), ApiError> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    let object = value.as_object().ok_or_else(|| {
        ApiError::invalid_value(
            "chat_template_kwargs",
            "'chat_template_kwargs' must be an object".into(),
        )
    })?;
    for key in object.keys() {
        if !matches!(key.as_str(), "enable_thinking" | "preserve_thinking") {
            let field = format!("chat_template_kwargs.{key}");
            return Err(ApiError::unsupported_parameter(
                field.clone(),
                format!("'{field}' is not supported by this server"),
            ));
        }
    }
    let enable_thinking = parse_optional_bool(
        object.get("enable_thinking"),
        "chat_template_kwargs.enable_thinking",
        false,
    )?;
    let preserve_thinking = parse_optional_bool(
        object.get("preserve_thinking"),
        "chat_template_kwargs.preserve_thinking",
        false,
    )?;
    Ok((enable_thinking, preserve_thinking))
}

/// Merge a top-level boolean thinking flag with a nested/kwargs equivalent,
/// rejecting explicit conflicting values with 400 `invalid_value`.
pub fn merge_non_conflicting_bool(
    primary: Option<bool>,
    secondary: Option<bool>,
    primary_field: &str,
    secondary_field: &str,
) -> Result<Option<bool>, ApiError> {
    match (primary, secondary) {
        (Some(a), Some(b)) if a != b => Err(ApiError::invalid_value(
            primary_field,
            format!("'{primary_field}' conflicts with '{secondary_field}'"),
        )),
        (Some(a), _) => Ok(Some(a)),
        (None, b) => Ok(b),
    }
}

/// Merge two optional `usize` budgets, rejecting explicit conflicting values.
pub fn merge_non_conflicting_usize(
    primary: Option<usize>,
    secondary: Option<usize>,
    primary_field: &str,
    secondary_field: &str,
) -> Result<Option<usize>, ApiError> {
    match (primary, secondary) {
        (Some(a), Some(b)) if a != b => Err(ApiError::invalid_value(
            primary_field,
            format!("'{primary_field}' conflicts with '{secondary_field}'"),
        )),
        (Some(a), _) => Ok(Some(a)),
        (None, b) => Ok(b),
    }
}

/// Resolve effective `enable_thinking` passed to templates and output parsers.
///
/// When `enable_thinking` is unset (`None`) and `thinking_budget == Some(0)`,
/// disables thinking at the template level (`Some(false)`) so zero thinking
/// tokens are generated. Explicit `enable_thinking: Some(true)` with
/// `thinking_budget: Some(0)` stays `Some(true)` so the engine closes thinking
/// immediately upon entering it.
pub fn resolve_effective_enable_thinking(
    enable_thinking: Option<bool>,
    thinking_budget: Option<usize>,
) -> Option<bool> {
    match (enable_thinking, thinking_budget) {
        (None, Some(0)) => Some(false),
        _ => enable_thinking,
    }
}

/// Parse Anthropic `context_management` for `clear_thinking_20251015` edits.
///
/// `keep` supports:
/// - omitted or `null`: keep the last `1` assistant turn's thinking (Anthropic default)
/// - `"all"`: keep all prior assistant thinking
/// - `{"type": "thinking_turns", "value": N}`: keep the most recent `N` assistant
///   turns (`value: 0` clears all prior assistant thinking).
pub fn parse_anthropic_context_management(
    value: Option<&Value>,
) -> Result<ThinkingHistoryPolicy, AnthropicError> {
    let Some(value) = value else {
        return Ok(ThinkingHistoryPolicy::PreserveAll);
    };
    if value.is_null() {
        return Ok(ThinkingHistoryPolicy::PreserveAll);
    }
    let obj = value.as_object().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'context_management' must be an object",
        )
    })?;
    let Some(edits_val) = obj.get("edits") else {
        return Ok(ThinkingHistoryPolicy::PreserveAll);
    };
    if edits_val.is_null() {
        return Ok(ThinkingHistoryPolicy::PreserveAll);
    }
    let edits = edits_val.as_array().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'context_management.edits' must be an array",
        )
    })?;

    let mut policy = ThinkingHistoryPolicy::PreserveAll;
    for (idx, edit) in edits.iter().enumerate() {
        let edit_obj = edit.as_object().ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("context_management.edits[{idx}] must be an object"),
            )
        })?;
        let kind = edit_obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("context_management.edits[{idx}].type must be a string"),
                )
            })?;
        if kind != "clear_thinking_20251015" {
            continue;
        }
        policy = parse_clear_thinking_keep(edit_obj.get("keep"), idx)?;
    }
    Ok(policy)
}

fn parse_clear_thinking_keep(
    keep: Option<&Value>,
    edit_idx: usize,
) -> Result<ThinkingHistoryPolicy, AnthropicError> {
    let field = format!("context_management.edits[{edit_idx}].keep");
    let Some(keep) = keep else {
        return Ok(ThinkingHistoryPolicy::KeepLastAssistantTurns(1));
    };
    match keep {
        Value::Null => Ok(ThinkingHistoryPolicy::KeepLastAssistantTurns(1)),
        Value::String(s) if s == "all" => Ok(ThinkingHistoryPolicy::PreserveAll),
        Value::String(other) => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            format!("{field} = '{other}' is not supported; use \"all\" or {{\"type\": \"thinking_turns\", \"value\": N}}"),
        )),
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.type must be 'thinking_turns'"),
                )
            })?;
            if kind != "thinking_turns" {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.type = '{kind}' is not supported; use 'thinking_turns'"),
                ));
            }
            let val = obj.get("value").ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.value is required"),
                )
            })?;
            let n = val.as_u64().ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.value must be a non-negative integer"),
                )
            })?;
            let turns = usize::try_from(n).map_err(|_| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.value is out of range"),
                )
            })?;
            Ok(ThinkingHistoryPolicy::KeepLastAssistantTurns(turns))
        }
        _ => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            format!("{field} must be \"all\" or {{\"type\": \"thinking_turns\", \"value\": N}}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Content;
    use serde_json::json;

    fn assistant(text: &str, reasoning: Option<&str>) -> Message {
        Message {
            role: Role::Assistant,
            content: Content::text(text),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: reasoning.map(str::to_string),
        }
    }

    fn user(text: &str) -> Message {
        Message {
            role: Role::User,
            content: Content::text(text),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn prune_clear_all_strips_every_assistant_reasoning() {
        let mut msgs = vec![
            user("q1"),
            assistant("a1", Some("t1")),
            user("q2"),
            assistant("a2", Some("t2")),
            user("q3"),
        ];
        prune_thinking_history(&mut msgs, ThinkingHistoryPolicy::ClearAll);
        assert_eq!(msgs[1].reasoning_content, None);
        assert_eq!(msgs[3].reasoning_content, None);
        assert_eq!(msgs[1].content, Content::text("a1"));
        assert_eq!(msgs[3].content, Content::text("a2"));
    }

    #[test]
    fn prune_keep_last_turns_keeps_only_recent_n_assistant_turns() {
        let base = vec![
            user("q1"),
            assistant("a1", Some("t1")),
            user("q2"),
            assistant("a2", Some("t2")),
            user("q3"),
            assistant("a3", Some("t3")),
            user("q4"),
        ];

        let mut keep_1 = base.clone();
        prune_thinking_history(
            &mut keep_1,
            ThinkingHistoryPolicy::KeepLastAssistantTurns(1),
        );
        assert_eq!(keep_1[1].reasoning_content, None);
        assert_eq!(keep_1[3].reasoning_content, None);
        assert_eq!(keep_1[5].reasoning_content.as_deref(), Some("t3"));

        let mut keep_2 = base.clone();
        prune_thinking_history(
            &mut keep_2,
            ThinkingHistoryPolicy::KeepLastAssistantTurns(2),
        );
        assert_eq!(keep_2[1].reasoning_content, None);
        assert_eq!(keep_2[3].reasoning_content.as_deref(), Some("t2"));
        assert_eq!(keep_2[5].reasoning_content.as_deref(), Some("t3"));

        let mut keep_0 = base.clone();
        prune_thinking_history(
            &mut keep_0,
            ThinkingHistoryPolicy::KeepLastAssistantTurns(0),
        );
        assert_eq!(keep_0[1].reasoning_content, None);
        assert_eq!(keep_0[3].reasoning_content, None);
        assert_eq!(keep_0[5].reasoning_content, None);

        let mut keep_all = base;
        prune_thinking_history(&mut keep_all, ThinkingHistoryPolicy::PreserveAll);
        assert_eq!(keep_all[1].reasoning_content.as_deref(), Some("t1"));
        assert_eq!(keep_all[3].reasoning_content.as_deref(), Some("t2"));
        assert_eq!(keep_all[5].reasoning_content.as_deref(), Some("t3"));
    }

    #[test]
    fn anthropic_context_management_parses_all_variants() {
        assert_eq!(
            parse_anthropic_context_management(None).unwrap(),
            ThinkingHistoryPolicy::PreserveAll
        );
        assert_eq!(
            parse_anthropic_context_management(Some(&json!({
                "edits": [{"type": "clear_thinking_20251015"}]
            })))
            .unwrap(),
            ThinkingHistoryPolicy::KeepLastAssistantTurns(1)
        );
        assert_eq!(
            parse_anthropic_context_management(Some(&json!({
                "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
            })))
            .unwrap(),
            ThinkingHistoryPolicy::PreserveAll
        );
        assert_eq!(
            parse_anthropic_context_management(Some(&json!({
                "edits": [{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 0}}]
            })))
            .unwrap(),
            ThinkingHistoryPolicy::KeepLastAssistantTurns(0)
        );
        assert_eq!(
            parse_anthropic_context_management(Some(&json!({
                "edits": [{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 2}}]
            })))
            .unwrap(),
            ThinkingHistoryPolicy::KeepLastAssistantTurns(2)
        );
        assert!(parse_anthropic_context_management(Some(&json!({
            "edits": [{"type": "clear_thinking_20251015", "keep": "none"}]
        })))
        .is_err());
        assert!(parse_anthropic_context_management(Some(&json!({
            "edits": [{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": -1}}]
        })))
        .is_err());
    }
}
