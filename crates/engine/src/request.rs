//! What one generation request carries.
//!
//! A request offers a prompt two ways: a rendered conversation in `messages`,
//! or a raw string in `prompt`. Exactly one of the two is accepted.
//!
//! A message's content is an **ordered list** of text and visual parts rather
//! than one string beside a side channel. A caller that writes
//! `text, image, text, video, image` gets that sequence back, twice over for the
//! repeated image. A visual part carries every original frame — its own bytes
//! or reference, its own real timestamp, and its position — so nothing is
//! flattened or dropped on the way in.
//!
//! What a visual part deliberately does **not** carry is a plan. Geometry, a
//! merge size and a selected-frame list are all serde data here, so storing one
//! would let an unchecked grid pose as a checked one. Placeholder counts and
//! timestamp markers are only ever *derived*, by [`prepare_visuals`], from a
//! real [`vision::VisualPlan`] this crate admits through `plan_request`. The
//! binding of a request's full header identity, its source bytes' cache
//! identity and the decoder namespace belongs to the task that runs the visual
//! tower; this task does not claim that holding any plan proves the raw source
//! matches it.
//!
//! Tool traffic is first class here rather than refused. A tool call the model
//! wrote arrives as an assistant `Message` carrying `tool_calls`, and the
//! result the server computed comes back as a `Role::Tool` `Message` naming
//! its `tool_call_id`. That is what lets a conversation continue after a tool
//! ran. Argument text stays exactly as the model wrote it: this crate never
//! parses it, and a caller parses the raw output itself.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{invalid, GenerationError};
use crate::sampling::SamplingOverrides;
use qwen3_5::chat::{
    Content as RenderContent, ContentPart as RenderPart, PreparedGroup, PreparedImage,
    PreparedSequence, PreparedVisual, TextPart as RenderText,
};

// ---------------------------------------------------------------------------
// Ordered content
// ---------------------------------------------------------------------------

/// One part of a message's content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ContentPart {
    /// Prose.
    Text(TextPart),
    /// A visual, with every original frame still attached.
    Visual(VisualPart),
}

/// A message's content, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Content {
    parts: Vec<ContentPart>,
}

impl Default for Content {
    /// One empty text part.
    ///
    /// A blank message is a blank *text* message, and it stays one after this
    /// change: the value the template receives is still a string, so a caller
    /// that never mentioned a visual sees no difference at all.
    fn default() -> Self {
        Self::text("")
    }
}

impl Content {
    /// A single text part.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            parts: vec![ContentPart::Text(TextPart(text.into()))],
        }
    }

    /// An ordered sequence of parts.
    pub fn from_parts(parts: Vec<ContentPart>) -> Self {
        Self { parts }
    }

    /// The parts, in order.
    pub fn parts(&self) -> &[ContentPart] {
        &self.parts
    }

    /// Whether this content carries no part at all.
    pub fn has_no_parts(&self) -> bool {
        self.parts.is_empty()
    }

    /// Whether this content says nothing.
    ///
    /// No parts at all, or only empty text parts. Both matter: a blank message
    /// is deliberately **one empty text part** rather than no parts, so that the
    /// value the template receives keeps its type. Treating "no parts" as the
    /// whole test would let a blank turn through as a turn that said something.
    pub fn says_nothing(&self) -> bool {
        self.parts.iter().all(|part| match part {
            ContentPart::Text(text) => text.0.is_empty(),
            ContentPart::Visual(_) => false,
        })
    }

    /// The visual parts, in order.
    pub fn visuals(&self) -> impl Iterator<Item = &VisualPart> {
        self.parts.iter().filter_map(|part| match part {
            ContentPart::Visual(visual) => Some(visual),
            ContentPart::Text(_) => None,
        })
    }

    /// Every visual part in this request, with where it sits.
    ///
    /// Walks the whole conversation rather than one message, because the request
    /// bounds apply to the request and not to a turn.
    pub(crate) fn visual_slots(messages: &[Message]) -> Vec<VisualSlot> {
        let mut slots = Vec::new();
        for (message, entry) in messages.iter().enumerate() {
            for (part, item) in entry.content.parts.iter().enumerate() {
                if matches!(item, ContentPart::Visual(_)) {
                    slots.push(VisualSlot { message, part });
                }
            }
        }
        slots
    }

    /// Lower to the render layer's ordered content, keeping the order.
    ///
    /// A visual is refused rather than skipped. Turning one into render content
    /// is [`PreparedVisuals::apply`]'s job, because only an admitted plan says
    /// what its placeholders are; a visual that reached here unadmitted would
    /// otherwise be rendered as nothing at all, which is the silent drop this
    /// whole change exists to make impossible.
    pub fn to_render(&self) -> Result<RenderContent, GenerationError> {
        self.parts
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => Ok(RenderPart::Text(RenderText::from(text.0.clone()))),
                ContentPart::Visual(_) => Err(invalid(
                    "a visual reached the render layer without an admitted plan".to_string(),
                )),
            })
            .collect::<Result<Vec<_>, GenerationError>>()
            .map(RenderContent::from_parts)
    }
}

/// Prose, as one ordered part.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TextPart(String);

impl TextPart {
    /// The text as written.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TextPart {
    fn from(text: &str) -> Self {
        Self(text.to_string())
    }
}

impl From<String> for TextPart {
    fn from(text: String) -> Self {
        Self(text)
    }
}

/// Which codec a visual is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualKind {
    /// One image.
    Image,
    /// An ordered frame sequence.
    FrameSequence,
}

/// One original frame, with everything the caller gave it.
///
/// The bytes, or the reference naming them, are per frame rather than per part:
/// the input is a frame sequence the caller already has, not one blob this
/// crate demuxes. A frame the plan will not select stays here all the same.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawFrame {
    /// When this frame sits, as the caller reported it.
    pub seconds: f64,
    /// The frame itself.
    pub source: VisualSource,
}

/// Where a visual's pixels are.
///
/// A reference is carried, never opened: no path is read and no socket is
/// touched here. Resolving one is the HTTP layer's policy decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualSource {
    /// The bytes themselves.
    Inline(Vec<u8>),
    /// Something that names them.
    Reference(String),
}

impl VisualSource {
    /// Whether this source carries nothing at all.
    fn is_empty(&self) -> bool {
        match self {
            Self::Inline(bytes) => bytes.is_empty(),
            Self::Reference(name) => name.trim().is_empty(),
        }
    }
}

/// A visual part: every original frame, in order, and which codec it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualPart {
    /// Which codec these frames are.
    pub kind: VisualKind,
    /// The original frames, unsorted and undeduplicated.
    pub frames: Vec<RawFrame>,
}

/// Where one visual part sits in a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisualSlot {
    /// Index into the request's messages.
    pub message: usize,
    /// Index into that message's parts.
    pub part: usize,
}

// ---------------------------------------------------------------------------
// Admitting a request's visuals
// ---------------------------------------------------------------------------

/// One visual asset, paired with the plan it was planned under.
pub struct PlannedAsset<'a> {
    /// Which part this plan belongs to.
    pub slot: VisualSlot,
    /// The plan the caller computed and this crate did not.
    pub plan: &'a vision::VisualPlan,
}

/// The render content of one admitted request, one entry per message.
///
/// Built during [`prepare_visuals`] and **not** afterwards. This type exists
/// precisely so that a prepared admission cannot be pointed at a different set
/// of messages: there is no method that takes messages, so there is nothing to
/// rebind. Checking only that "there are the same number of visuals" was enough
/// to hand an image's placeholders to a sequence sitting at the same index, and
/// a same-count-different-slot request is exactly the shape that slips through
/// such a check.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PreparedVisuals {
    content: Vec<RenderContent>,
}

impl PreparedVisuals {
    /// The render content for each message of the prepared request, in order.
    pub fn render_content(&self) -> &[RenderContent] {
        &self.content
    }
}

/// Admit every visual of one request and derive what each renders.
///
/// This is the request-level boundary, and it is deliberately not per message:
/// the per-request bounds apply to the request, so a conversation cannot reach
/// them again by splitting its images across turns. The order of work is the
/// point — **every** kind, count and order is checked and the whole request is
/// admitted through [`vision::plan_request`] *before* a single placeholder count
/// or marker is derived, so a request over budget cannot first build a large
/// expansion and then discover it.
///
/// It also re-runs the raw content checks. Its parameter is `&[Message]`, not a
/// `&GenerationRequest`, so a caller can reach this function without having
/// validated anything; leaving the checks to the caller would mean the public
/// entry point could admit an image with no frames, or a sequence whose frames
/// were never checked, and only a caller who happened to think of it first
/// would be protected. Every **original** frame is checked, not the subset a
/// plan will select.
///
/// Pure and CPU-only. T11's visual execution enters here rather than building
/// its own admission.
pub fn prepare_visuals<'a>(
    messages: &[Message],
    assets: &[PlannedAsset<'a>],
) -> Result<PreparedVisuals, GenerationError> {
    prepare_visuals_with_limits(messages, assets, ::vision::RequestLimits::default())
}

/// Admit every visual of one request against explicit [`vision::RequestLimits`]
/// and derive what each renders.
pub fn prepare_visuals_with_limits<'a>(
    messages: &[Message],
    assets: &[PlannedAsset<'a>],
    limits: ::vision::RequestLimits,
) -> Result<PreparedVisuals, GenerationError> {
    // Every visual part the request holds, in order. This is what the caller
    // has to have planned for, exactly and in this order.
    let expected = Content::visual_slots(messages);
    if assets.len() != expected.len() {
        return Err(invalid(format!(
            "the request holds {} visual parts but {} plans were supplied",
            expected.len(),
            assets.len()
        )));
    }
    for (index, (slot, wanted)) in assets.iter().zip(expected.iter()).enumerate() {
        if slot.slot != *wanted {
            return Err(invalid(format!(
                "visual {index} was planned for message {} part {}, but the request's visual \
                 {index} is message {} part {}",
                slot.slot.message, slot.slot.part, wanted.message, wanted.part
            )));
        }
    }

    // The whole request at once, so the image, frame and merged-token
    // bounds cannot be earned one message at a time.
    let plans: Vec<::vision::VisualPlan> = assets.iter().map(|asset| asset.plan.clone()).collect();
    let total = ::vision::plan_request_with_limits(&plans, limits)
        .map_err(|refusal| invalid(format!("the request's visual plans are refused: {refusal}")))?;

    // The raw content is checked here as well as in `GenerationRequest::validate`.
    // This function takes `&[Message]`, so reaching it does not imply anything
    // was validated, and an empty image or an unchecked unsampled frame would
    // otherwise pass straight through into a prepared visual.
    for slot in &expected {
        let part = visual_at(messages, *slot)?;
        validate_visual(
            &format!("GenerationRequest.messages[{}].content", slot.message),
            slot.part,
            part,
        )?;
    }

    // The render content is finished **here**, against these messages, so the
    // admission cannot be pointed at another request afterwards.
    let mut content = Vec::with_capacity(messages.len());
    let mut admitted = assets.iter().zip(expected.iter());
    for message in messages {
        let mut parts = Vec::with_capacity(message.content.parts().len());
        for (position, part) in message.content.parts().iter().enumerate() {
            match part {
                ContentPart::Text(text) => {
                    parts.push(RenderPart::Text(RenderText::from(text.0.clone())));
                }
                ContentPart::Visual(_) => {
                    let (asset, slot) = admitted.next().ok_or_else(|| {
                        invalid(format!(
                            "GenerationRequest.messages[{}].content[{position}] is a visual with \
                             no admitted plan",
                            content.len()
                        ))
                    })?;
                    // The part, the plan and the slot are already known to line
                    // up; lower the plan against the part they name.
                    let raw = visual_at(messages, *slot)?;
                    lower_visual(raw, asset.plan)
                        .map(RenderPart::Visual)
                        .map(|part| parts.push(part))?;
                }
            }
        }
        content.push(RenderContent::from_parts(parts));
    }

    let _ = total;
    Ok(PreparedVisuals { content })
}

/// The visual part a slot names.
fn visual_at(messages: &[Message], slot: VisualSlot) -> Result<&VisualPart, GenerationError> {
    let message = messages.get(slot.message).ok_or_else(|| {
        invalid(format!(
            "a visual names message {}, which the request does not hold",
            slot.message
        ))
    })?;
    match message.content.parts.get(slot.part) {
        Some(ContentPart::Visual(visual)) => Ok(visual),
        Some(ContentPart::Text(_)) => Err(invalid(format!(
            "GenerationRequest.messages[{}].content[{}] is text, not a visual",
            slot.message, slot.part
        ))),
        None => Err(invalid(format!(
            "GenerationRequest.messages[{}].content has no part {}",
            slot.message, slot.part
        ))),
    }
}

/// Derive one visual's placeholders and markers from a real plan.
///
/// The plan is the only source of geometry. The raw frames are the only source
/// of time. Nothing here samples, resizes or re-plans: the sampler already ran
/// when the plan was made, and running it twice would thin the sequence a
/// second time.
fn lower_visual(
    part: &VisualPart,
    plan: &vision::VisualPlan,
) -> Result<PreparedVisual, GenerationError> {
    let kind = match plan.kind() {
        ::vision::limits::InputKind::Image => VisualKind::Image,
        ::vision::limits::InputKind::FrameSequence => VisualKind::FrameSequence,
    };
    if kind != part.kind {
        return Err(invalid(format!(
            "the visual declares {} but its plan is {}",
            match part.kind {
                VisualKind::Image => "an image",
                VisualKind::FrameSequence => "a frame sequence",
            },
            match kind {
                VisualKind::Image => "an image",
                VisualKind::FrameSequence => "a frame sequence",
            }
        )));
    }

    let geometry = plan.geometry();
    let merge = geometry.spatial_merge_size();
    let grid = plan.grid();
    let placeholders = merged_count(grid.h, grid.w, merge)?;

    if part.kind == VisualKind::Image {
        return Ok(PreparedVisual::Image(PreparedImage { placeholders }));
    }

    // Which frames the plan kept, taken from the raw sequence by real index.
    // An index the raw sequence does not hold is refused rather than clamped.
    let mut seconds = Vec::with_capacity(plan.sampled().len());
    for (position, index) in plan.sampled().iter().enumerate() {
        let frame = part.frames.get(*index as usize).ok_or_else(|| {
            invalid(format!(
                "the plan selected source frame {index} at position {position}, but the visual \
                 holds {} raw frames",
                part.frames.len()
            ))
        })?;
        seconds.push(frame.seconds);
    }
    if seconds.is_empty() {
        return Err(invalid(
            "a frame sequence's plan selected no frames".to_string(),
        ));
    }

    // T4's own grouping and formatting, so the marker is the one the pinned
    // processor produces rather than one recomputed here.
    let groups =
        ::vision::positions::temporal_group_seconds(&seconds, geometry.temporal_patch_size())
            .map_err(|error| {
                invalid(format!(
                    "the visual's timestamps could not be grouped: {error}"
                ))
            })?;
    let mut prepared = Vec::with_capacity(groups.len());
    for group in groups {
        prepared.push(PreparedGroup {
            marker: Some(::vision::positions::seconds_marker(group)),
            placeholders,
        });
    }
    Ok(PreparedVisual::Sequence(PreparedSequence {
        groups: prepared,
    }))
}

/// `h * w / merge^2`, checked.
///
/// The product is done in `u64` because two `u32` extents multiply past 32
/// bits before the merge divides them back down, and a hostile extent must be a
/// refusal rather than a wrapped count that then reserves the wrong amount.
fn merged_count(h: u32, w: u32, merge: u32) -> Result<u32, GenerationError> {
    if merge == 0 {
        return Err(invalid("the merge size is zero".to_string()));
    }
    if h == 0 || w == 0 {
        return Err(invalid(format!(
            "a visual grid of {h} by {w} holds no placeholder"
        )));
    }
    let h = u64::from(h);
    let w = u64::from(w);
    let merge = u64::from(merge);
    let patches = h
        .checked_mul(w)
        .ok_or_else(|| invalid("a visual grid's patch count overflows".to_string()))?;
    if patches % (merge * merge) != 0 {
        return Err(invalid(format!(
            "a visual grid of {h} by {w} is not a whole number of {merge}-by-{merge} merges"
        )));
    }
    let merged = patches / (merge * merge);
    u32::try_from(merged).map_err(|_| {
        invalid(format!(
            "a visual grid contributes {merged} placeholders, which does not fit this build"
        ))
    })
}

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Instructions that frame the conversation.
    System,
    /// A person, or a caller acting as one.
    User,
    /// The model. May carry tool calls instead of prose.
    Assistant,
    /// The result of one tool call, answered back to the model.
    Tool,
}

impl Role {
    /// The wire name of this role.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }

    /// Map a wire role name. Matching ignores ASCII case. An unrecognised
    /// name is an error naming the accepted names; it is never silently
    /// mapped to a default.
    pub fn parse(name: &str) -> Result<Self, GenerationError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "system" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            _ => Err(invalid(format!(
                "unknown role {name:?}; expected one of system, user, assistant, tool"
            ))),
        }
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One tool call the model asked for, or one a caller is replaying.
///
/// `arguments` is a JSON object, not the raw text a wire request carried.
/// The OpenAI surface sends `function.arguments` as a JSON string, and the
/// model directory's own template iterates the arguments as items, so the
/// engine parses the string once and hands the template an object. Nothing
/// here re-types a value: a JSON string `"123"` stays a string and is never
/// turned into the number `123`, because the tool's schema decides which it
/// was and only the caller knows that schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Identifies the call so a later tool message can answer it. Stable for
    /// the life of one call, so a stream and a replay agree.
    pub id: String,
    /// The declared tool this call names.
    pub name: String,
    /// The arguments, as the template receives them.
    pub arguments: Value,
}

impl ToolCall {
    /// Build a call from the wire form, where the arguments arrive as JSON
    /// text. The text has to parse and has to be an object; a bare array or
    /// scalar is refused rather than quietly wrapped, because the template
    /// would render something the caller never wrote.
    pub fn from_json_arguments(
        id: impl Into<String>,
        name: impl Into<String>,
        raw: &str,
    ) -> Result<Self, GenerationError> {
        let arguments: Value = serde_json::from_str(raw)
            .map_err(|error| invalid(format!("tool call arguments are not valid JSON: {error}")))?;
        if !arguments.is_object() {
            return Err(invalid(format!(
                "tool call arguments must be a JSON object, got {arguments}"
            )));
        }
        Ok(Self {
            id: id.into(),
            name: name.into(),
            arguments,
        })
    }
}

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Who wrote this turn.
    pub role: Role,
    /// The turn's content, in order.
    ///
    /// A tool call turn carries its prose here as a text part and its calls in
    /// `tool_calls`. A blank turn is one empty text part, so the value the
    /// template receives is the string it has always received.
    #[serde(default)]
    pub content: Content,
    /// Tool calls the model asked for. Only an assistant turn carries these.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Which call a `Role::Tool` turn answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// An optional speaker name the template may render.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Thinking text the model produced on this turn.
    ///
    /// Kept apart from `content` so a replayed conversation can render the
    /// thinking separately, and so thinking never leaks into an answer the
    /// caller reads as the model's final text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl Default for Message {
    /// A blank user turn, so `..Default::default()` names only the fields a
    /// caller actually sets. `Role` itself has no default: parsing an unknown
    /// wire role must stay an error rather than quietly become a user turn.
    fn default() -> Self {
        Self {
            role: Role::User,
            content: Content::default(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }
}

impl Message {
    /// A plain prose turn.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self::with_content(role, Content::text(content))
    }

    /// A turn whose content is already ordered.
    ///
    /// This is the entry point an ordered source takes. It takes the whole
    /// content, so no part is dropped on the way across.
    pub fn with_content(role: Role, content: Content) -> Self {
        Self {
            role,
            content,
            ..Default::default()
        }
    }

    /// The result of one tool call, addressed back to the model.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::tool_result_with_content(tool_call_id, Content::text(content))
    }

    /// A tool result whose content is already ordered.
    pub fn tool_result_with_content(tool_call_id: impl Into<String>, content: Content) -> Self {
        Self {
            role: Role::Tool,
            content,
            tool_call_id: Some(tool_call_id.into()),
            ..Default::default()
        }
    }
}

/// A tool the model may call.
///
/// `parameters` is a JSON Schema declaration kept as parsed JSON so the model
/// directory's own template can render it verbatim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    /// The name the model must write in a tool call.
    pub name: String,
    /// What the tool does, for a caller that has to choose between tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for the arguments. `None` states that the tool takes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

impl Tool {
    /// A tool that takes no arguments.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            parameters: None,
        }
    }

    /// The OpenAI wire shape, which is also the shape the model's own
    /// template reads.
    ///
    /// The engine keeps a flat `Tool` because that is what a caller fills in,
    /// while the template reads `{"type":"function","function":{...}}`. This
    /// is the one place the two meet. Key order is fixed here so a rendered
    /// prompt is byte-identical for the same request, which is what makes a
    /// seed reproduce.
    pub fn to_wire_json(&self) -> Value {
        let mut function = serde_json::Map::new();
        function.insert("name".to_string(), Value::String(self.name.clone()));
        if let Some(description) = &self.description {
            function.insert(
                "description".to_string(),
                Value::String(description.clone()),
            );
        }
        // An absent schema is rendered as an empty object rather than null, so
        // the template always sees a mapping it can iterate.
        let parameters = self.parameters.clone().unwrap_or_else(|| {
            let mut empty = serde_json::Map::new();
            empty.insert("type".to_string(), Value::String("object".to_string()));
            Value::Object(empty)
        });
        function.insert("parameters".to_string(), parameters);

        let mut tool = serde_json::Map::new();
        tool.insert("type".to_string(), Value::String("function".to_string()));
        tool.insert("function".to_string(), Value::Object(function));
        Value::Object(tool)
    }
}

/// How the model must choose a tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides, and may answer with prose instead.
    Auto,
    /// The model must not call a tool.
    None,
    /// The model must call some tool.
    Required,
    /// The model must call this named tool.
    Named(String),
}

impl ToolChoice {
    /// Map a wire value. Both spellings in use are accepted: the bare name
    /// `"auto"`, and the object form
    /// `{"type":"function","function":{"name":"..."}}`.
    pub fn parse(value: &Value) -> Result<Self, GenerationError> {
        match value {
            Value::String(name) => match name.as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" => Ok(Self::Required),
                other => Err(invalid(format!(
                    "unknown tool_choice {other:?}; expected one of auto, none, required"
                ))),
            },
            Value::Object(_) => {
                let name = value
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        invalid(
                            "tool_choice object needs a function.name; \
                             expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
                        )
                    })?;
                if name.is_empty() {
                    return Err(invalid("tool_choice function.name is empty"));
                }
                Ok(Self::Named(name.to_string()))
            }
            other => Err(invalid(format!(
                "tool_choice must be a string or an object, got {other}"
            ))),
        }
    }

    /// The wire spelling of the three simple choices.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Auto => Some("auto"),
            Self::None => Some("none"),
            Self::Required => Some("required"),
            Self::Named(_) => None,
        }
    }
}

/// The thinking budgets the model directory's own template accepts.
///
/// Read from `chat_template.jinja`: it compares the resolved value against
/// exactly this set and raises on anything else. Validating here means the
/// caller gets an error naming the field, instead of the template's own
/// message surfacing from inside a render.
pub const REASONING_EFFORTS: [&str; 3] = ["xhigh", "medium", "low"];

/// One generation request.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// The conversation. Rendered with the model directory's own template.
    /// Empty when `prompt` is used.
    pub messages: Vec<Message>,
    /// A raw prompt, used instead of `messages` when the caller already holds
    /// rendered text. Exactly one of the two is accepted.
    pub prompt: Option<String>,
    /// How many tokens to generate. Must be at least 1 when present.
    pub max_tokens: Option<u32>,
    /// Strings that end generation. Matched across token boundaries and
    /// never emitted.
    pub stop: Option<Vec<String>>,
    /// Optional RNG seed. Same explicit seed plus same request reproduces the
    /// same tokens; `None` draws a fresh seed per request.
    pub seed: Option<u64>,
    /// Per-request sampling values. Highest precedence.
    pub sampling: SamplingOverrides,
    /// The tools the model may call.
    pub tools: Vec<Tool>,
    /// How the model must choose among them.
    pub tool_choice: Option<ToolChoice>,
    /// Whether the template opens a thinking turn. `None` leaves the
    /// template's own default.
    ///
    /// This is the variable the template publishes as `enable_thinking`. It
    /// is carried here and named, rather than folded into a template
    /// string, so no model name or thinking marker is hard coded into the
    /// engine.
    pub enable_thinking: Option<bool>,
    /// The caller's thinking budget. The template reads it as `thinking`.
    ///
    /// The model directory's template accepts only the values in
    /// [`REASONING_EFFORTS`] and raises on anything else, so the engine
    /// refuses a value the template would reject, by name, at submit time.
    /// This build still refuses the field itself, because its
    /// `RenderOptions` has nowhere to carry it yet.
    pub reasoning_effort: Option<String>,
    /// Optional token budget for the thinking region.
    ///
    /// `None` leaves thinking unbounded. `Some(0)` disables thinking or closes
    /// the thinking region immediately before emitting thinking tokens.
    pub thinking_budget: Option<usize>,
    /// Suppress stopping on end-of-sequence tokens when `true`.
    ///
    /// Generation continues until `max_tokens`, context exhaustion, or an
    /// explicit user `stop` string.
    pub ignore_eos: bool,
}

impl GenerationRequest {
    /// A request that renders one user turn.
    pub fn from_user(content: impl Into<String>) -> Self {
        Self {
            messages: vec![Message::new(Role::User, content)],
            prompt: None,
            max_tokens: None,
            stop: None,
            seed: None,
            sampling: SamplingOverrides::default(),
            tools: Vec::new(),
            tool_choice: None,
            enable_thinking: None,
            reasoning_effort: None,
            thinking_budget: None,
            ignore_eos: false,
        }
    }

    /// A request that sends rendered text the caller already holds.
    pub fn from_prompt(prompt: impl Into<String>) -> Self {
        Self {
            messages: Vec::new(),
            prompt: Some(prompt.into()),
            ..Self::from_user("")
        }
    }

    /// Reject a request outside the range the engine accepts.
    ///
    /// The worker calls this, so a bad field arrives as the last event of a
    /// stream rather than as a refusal at submit time. The message names the
    /// field that is wrong.
    pub fn validate(&self) -> Result<(), GenerationError> {
        self.validate_inner(true)
    }

    /// Validate all request fields except `reasoning_effort`, allowing model
    /// residents with architecture-specific effort domains (such as numeric
    /// `1..=100` for `DeepSeek-V4.1-Flash`) to validate `reasoning_effort`
    /// using their single-source-of-truth parser.
    pub fn validate_without_reasoning_effort(&self) -> Result<(), GenerationError> {
        self.validate_inner(false)
    }

    /// Validate a request for `DeepSeek-V4.1-Flash`, resolving numeric
    /// `reasoning_effort` (`1..=100`, OpenAI aliases `low`/`medium`/`high`/
    /// `xhigh`/`max`, or `0`/`none`/`off`/`no_think`, default `75`) through
    /// [`deepseek_v4_flash::encoding::parse_reasoning_effort`] and
    /// [`deepseek_v4_flash::encoding::resolve_reasoning_effort`].
    pub fn validate_for_deepseek_v4_flash(
        &self,
    ) -> Result<deepseek_v4_flash::ReasoningEffort, GenerationError> {
        self.validate_without_reasoning_effort()?;
        self.resolve_deepseek_v4_reasoning_effort()
    }

    /// Resolve and validate `DeepSeek-V4.1-Flash` `reasoning_effort` +
    /// `enable_thinking` consistency without cloning the request.
    pub fn resolve_deepseek_v4_reasoning_effort(
        &self,
    ) -> Result<deepseek_v4_flash::ReasoningEffort, GenerationError> {
        let parsed = match self.reasoning_effort.as_deref() {
            Some(raw) => Some(
                deepseek_v4_flash::parse_reasoning_effort(raw)
                    .map_err(|err| invalid(format!("GenerationRequest.reasoning_effort: {err}")))?,
            ),
            None => None,
        };
        deepseek_v4_flash::resolve_reasoning_effort(self.enable_thinking, parsed).map_err(|err| {
            invalid(format!(
                "GenerationRequest.enable_thinking/reasoning_effort: {err}"
            ))
        })
    }

    fn validate_inner(&self, check_default_reasoning_effort: bool) -> Result<(), GenerationError> {
        self.validate_prompt_source()?;
        self.validate_generation_fields(check_default_reasoning_effort)?;
        self.sampling.validate("GenerationRequest.sampling")?;
        validate_messages(&self.messages)?;
        validate_tools(&self.tools, self.tool_choice.as_ref())?;
        Ok(())
    }

    /// Exactly one prompt source.
    fn validate_prompt_source(&self) -> Result<(), GenerationError> {
        match (&self.prompt, self.messages.is_empty()) {
            (Some(prompt), true) if prompt.is_empty() => Err(invalid(
                "GenerationRequest.prompt is present but empty; \
                 state messages instead or give the prompt text",
            )),
            (Some(_), true) => Ok(()),
            (None, false) => Ok(()),
            (Some(_), false) => Err(invalid(
                "GenerationRequest takes exactly one prompt source; \
                 messages and prompt are both set",
            )),
            (None, true) => Err(invalid(
                "GenerationRequest needs a prompt; messages is empty and prompt is None",
            )),
        }
    }

    fn validate_generation_fields(
        &self,
        check_default_reasoning_effort: bool,
    ) -> Result<(), GenerationError> {
        if self.max_tokens == Some(0) {
            return Err(invalid(
                "GenerationRequest.max_tokens must be at least 1 when present",
            ));
        }
        if let Some(stop) = &self.stop {
            for (index, string) in stop.iter().enumerate() {
                if string.is_empty() {
                    return Err(invalid(format!("GenerationRequest.stop[{index}] is empty")));
                }
            }
        }
        if check_default_reasoning_effort {
            if let Some(effort) = &self.reasoning_effort {
                if !REASONING_EFFORTS.contains(&effort.as_str()) {
                    return Err(invalid(format!(
                        "GenerationRequest.reasoning_effort is {effort:?}; the \
                         model template accepts one of {}",
                        REASONING_EFFORTS.join(", ")
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Check the conversation, and the links inside it.
///
/// A tool result is only meaningful when it answers a call the conversation
/// already made, so the call identifiers are tracked as the turns are walked.
/// This crate does not execute tools; it only refuses a result that points at
/// nothing.
fn validate_messages(messages: &[Message]) -> Result<(), GenerationError> {
    let mut called: Vec<&str> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        validate_message(index, message)?;
        for call in &message.tool_calls {
            called.push(&call.id);
        }
        if message.role == Role::Tool {
            let call_id = message.tool_call_id.as_deref().unwrap_or_default();
            if !called.contains(&call_id) {
                return Err(invalid(format!(
                    "GenerationRequest.messages[{index}] answers tool_call_id \
                     {call_id:?}, which no earlier assistant turn asked for"
                )));
            }
        }
    }
    Ok(())
}

/// Check one raw visual part, before any plan is admitted for it.
///
/// The order is **shape, then frames**, and it is worth stating because it is
/// what a refusal reports. An image must hold exactly one frame and a frame
/// sequence at least one, and that is settled before a single frame is read; a
/// part that fails there never reaches the per-frame rules at all. Only once the
/// shape holds are the frames checked, each in the order it appears, for a
/// finite time, then a time that does not go backwards, then a source that is
/// not empty.
///
/// Every **original** frame is checked, not only the subset a plan will later
/// select: the unsampled frames stay in the request, and a sequence whose
/// discarded frames are malformed is still a sequence this build will not
/// silently thin.
fn validate_visual(at: &str, position: usize, visual: &VisualPart) -> Result<(), GenerationError> {
    let where_ = format!("{at}.content[{position}]");

    match visual.kind {
        VisualKind::Image if visual.frames.len() != 1 => Err(invalid(format!(
            "{where_} is an image and holds {} frames; an image is exactly one",
            visual.frames.len()
        ))),
        VisualKind::FrameSequence if visual.frames.is_empty() => Err(invalid(format!(
            "{where_} is a frame sequence and holds no frames"
        ))),
        _ => Ok(()),
    }?;

    let mut previous: Option<f64> = None;
    for (index, frame) in visual.frames.iter().enumerate() {
        if !frame.seconds.is_finite() {
            return Err(invalid(format!(
                "{where_}.frames[{index}].seconds is {} and must be a finite time",
                frame.seconds
            )));
        }
        if let Some(before) = previous {
            if frame.seconds < before {
                return Err(invalid(format!(
                    "{where_}.frames[{index}].seconds is {} but the frame before it is {before}; \
                     frame times must not go backwards",
                    frame.seconds
                )));
            }
        }
        previous = Some(frame.seconds);
        if frame.source.is_empty() {
            return Err(invalid(format!(
                "{where_}.frames[{index}] carries no source at all"
            )));
        }
    }
    Ok(())
}

/// Check one conversation turn. Tool traffic has to name itself, otherwise the
/// template has no way to bind a result back to its call.
fn validate_message(index: usize, message: &Message) -> Result<(), GenerationError> {
    let at = format!("GenerationRequest.messages[{index}]");

    for (position, part) in message.content.parts().iter().enumerate() {
        if let ContentPart::Visual(visual) = part {
            validate_visual(&at, position, visual)?;
        }
    }

    if message.role != Role::Tool
        && message.content.says_nothing()
        && message.tool_calls.is_empty()
        && message
            .reasoning_content
            .as_deref()
            .unwrap_or_default()
            .is_empty()
    {
        // A thinking turn with nothing else is still a turn: with thinking
        // on, a tool round trip can carry one. Tool results may also carry
        // empty content (e.g. silent shell commands) and are validated below
        // by their required `tool_call_id`.
        return Err(invalid(format!(
            "{at} has no content, no tool_calls and no reasoning_content"
        )));
    }

    if message.role != Role::Assistant && !message.tool_calls.is_empty() {
        return Err(invalid(format!(
            "{at} carries tool_calls but its role is {}; only an assistant turn calls tools",
            message.role
        )));
    }

    if message.role == Role::Tool {
        let call_id = message
            .tool_call_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .ok_or_else(|| {
                invalid(format!(
                    "{at} is a tool turn and needs a tool_call_id naming the call it answers"
                ))
            })?;
        if call_id.trim().is_empty() {
            return Err(invalid(format!("{at} has a blank tool_call_id")));
        }
    }

    for (position, call) in message.tool_calls.iter().enumerate() {
        if call.id.is_empty() {
            return Err(invalid(format!("{at}.tool_calls[{position}].id is empty")));
        }
        if call.name.is_empty() {
            return Err(invalid(format!(
                "{at}.tool_calls[{position}].name is empty"
            )));
        }
    }

    Ok(())
}

/// Check the declared tools and the choice made over them.
fn validate_tools(tools: &[Tool], choice: Option<&ToolChoice>) -> Result<(), GenerationError> {
    let mut seen: Vec<&str> = Vec::with_capacity(tools.len());
    for (index, tool) in tools.iter().enumerate() {
        if tool.name.is_empty() {
            return Err(invalid(format!(
                "GenerationRequest.tools[{index}].name is empty"
            )));
        }
        if seen.contains(&tool.name.as_str()) {
            return Err(invalid(format!(
                "GenerationRequest.tools names {:?} more than once",
                tool.name
            )));
        }
        seen.push(&tool.name);
    }

    if let Some(ToolChoice::Named(name)) = choice {
        if !seen.contains(&name.as_str()) {
            return Err(invalid(format!(
                "GenerationRequest.tool_choice names tool {name:?}, which is not declared"
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool_named(name: &str) -> Tool {
        Tool::new(name)
    }

    #[test]
    fn a_tool_renders_as_the_openai_envelope() {
        let tool = Tool {
            name: "get_weather".to_string(),
            description: Some("Read the weather".to_string()),
            parameters: Some(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            })),
        };
        assert_eq!(
            tool.to_wire_json(),
            json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Read the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}}
                    }
                }
            })
        );
    }

    #[test]
    fn a_tool_with_no_schema_still_offers_a_mapping() {
        // The template iterates parameters, so null would leave it with
        // nothing to render.
        assert_eq!(
            Tool::new("ping").to_wire_json(),
            json!({
                "type": "function",
                "function": {"name": "ping", "parameters": {"type": "object"}}
            })
        );
    }

    #[test]
    fn a_tool_renders_identically_every_time() {
        // A seed only reproduces if the prompt bytes are stable, so key
        // order cannot depend on how the caller filled the struct in.
        let tool = Tool {
            name: "t".to_string(),
            description: Some("d".to_string()),
            parameters: Some(json!({"type": "object"})),
        };
        assert_eq!(
            tool.to_wire_json().to_string(),
            tool.to_wire_json().to_string()
        );
    }

    #[test]
    fn the_templates_reasoning_budgets_are_accepted() {
        // Read from the model directory's own template, which compares the
        // resolved value against exactly this set.
        for effort in ["xhigh", "medium", "low"] {
            let mut request = GenerationRequest::from_user("hi");
            request.reasoning_effort = Some(effort.to_string());
            assert!(request.validate().is_ok(), "{effort} must be accepted");
        }
    }

    #[test]
    fn a_reasoning_budget_the_template_would_raise_is_refused_early() {
        let mut request = GenerationRequest::from_user("hi");
        request.reasoning_effort = Some("extreme".to_string());
        let message = request.validate().expect_err("refused").to_string();
        assert!(
            message.contains("GenerationRequest.reasoning_effort"),
            "got {message:?}"
        );
        // The error names what is accepted, so the caller does not have to
        // read the template to find out.
        for effort in REASONING_EFFORTS {
            assert!(message.contains(effort), "got {message:?}");
        }
    }

    #[test]
    fn an_unstated_reasoning_budget_is_left_to_the_template() {
        // The template defaults to xhigh when the variable is absent, so an
        // absent value must stay absent rather than being invented here.
        let request = GenerationRequest::from_user("hi");
        assert!(request.reasoning_effort.is_none());
        assert!(request.validate().is_ok());
    }

    #[test]
    fn deepseek_v4_numeric_reasoning_effort_aliases_and_conflict_validation() {
        use deepseek_v4_flash::{ReasoningEffort, DEFAULT_REASONING_EFFORT};

        // Unspecified defaults to 75.
        let req = GenerationRequest::from_user("hi");
        assert_eq!(
            req.validate_for_deepseek_v4_flash().unwrap(),
            ReasoningEffort::Numeric(DEFAULT_REASONING_EFFORT)
        );

        // Numeric 1..=100, aliases, and disable values.
        for (raw, expected) in [
            ("1", ReasoningEffort::Numeric(1)),
            ("42", ReasoningEffort::Numeric(42)),
            ("75", ReasoningEffort::Numeric(75)),
            ("100", ReasoningEffort::Numeric(100)),
            ("low", ReasoningEffort::Numeric(25)),
            ("minimal", ReasoningEffort::Numeric(25)),
            ("medium", ReasoningEffort::Numeric(50)),
            ("high", ReasoningEffort::Numeric(75)),
            ("xhigh", ReasoningEffort::Numeric(90)),
            ("max", ReasoningEffort::Numeric(100)),
            ("0", ReasoningEffort::Disabled),
            ("none", ReasoningEffort::Disabled),
            ("off", ReasoningEffort::Disabled),
            ("no_think", ReasoningEffort::Disabled),
        ] {
            let mut r = GenerationRequest::from_user("hi");
            r.reasoning_effort = Some(raw.to_string());
            assert_eq!(
                r.validate_for_deepseek_v4_flash().unwrap(),
                expected,
                "raw={raw}"
            );
        }

        // Invalid values rejected with InvalidRequest naming reasoning_effort.
        for bad in ["", "-1", "101", "50.0", "75.5", "+50", "ultra"] {
            let mut r = GenerationRequest::from_user("hi");
            r.reasoning_effort = Some(bad.to_string());
            let err = r
                .validate_for_deepseek_v4_flash()
                .expect_err(&format!("expected rejection for {bad:?}"));
            assert!(
                matches!(err, GenerationError::InvalidRequest(_)),
                "got {err:?}"
            );
            assert!(err.to_string().contains("reasoning_effort"), "got {}", err);
        }

        // Conflicting enable_thinking and reasoning_effort rejected.
        let mut conflict_false_num = GenerationRequest::from_user("hi");
        conflict_false_num.enable_thinking = Some(false);
        conflict_false_num.reasoning_effort = Some("50".to_string());
        assert!(matches!(
            conflict_false_num.validate_for_deepseek_v4_flash(),
            Err(GenerationError::InvalidRequest(_))
        ));

        let mut conflict_true_off = GenerationRequest::from_user("hi");
        conflict_true_off.enable_thinking = Some(true);
        conflict_true_off.reasoning_effort = Some("off".to_string());
        assert!(matches!(
            conflict_true_off.validate_for_deepseek_v4_flash(),
            Err(GenerationError::InvalidRequest(_))
        ));

        // Consistent combinations pass.
        let mut ok_disabled = GenerationRequest::from_user("hi");
        ok_disabled.enable_thinking = Some(false);
        assert_eq!(
            ok_disabled.validate_for_deepseek_v4_flash().unwrap(),
            ReasoningEffort::Disabled
        );
        ok_disabled.reasoning_effort = Some("0".to_string());
        assert_eq!(
            ok_disabled.validate_for_deepseek_v4_flash().unwrap(),
            ReasoningEffort::Disabled
        );
    }

    #[test]
    fn every_role_parses_from_its_wire_name() {
        assert_eq!(Role::parse("system").expect("system"), Role::System);
        assert_eq!(Role::parse("user").expect("user"), Role::User);
        assert_eq!(
            Role::parse("assistant").expect("assistant"),
            Role::Assistant
        );
        assert_eq!(Role::parse("tool").expect("tool"), Role::Tool);
    }

    #[test]
    fn role_parsing_ignores_case_and_padding() {
        assert_eq!(Role::parse("System").expect("System"), Role::System);
        assert_eq!(Role::parse("  TOOL  ").expect("TOOL"), Role::Tool);
    }

    #[test]
    fn an_unknown_role_is_rejected_and_names_the_accepted_ones() {
        let error = Role::parse("developer").expect_err("developer is not a role here");
        let message = error.to_string();
        for accepted in ["system", "user", "assistant", "tool"] {
            assert!(
                message.contains(accepted),
                "the message must name {accepted}, got {message:?}"
            );
        }
        assert!(!message.contains("developer is"), "got {message:?}");
    }

    #[test]
    fn role_renders_as_its_wire_name() {
        assert_eq!(Role::System.to_string(), "system");
        assert_eq!(Role::Tool.as_str(), "tool");
    }

    #[test]
    fn a_plain_user_request_validates() {
        assert!(GenerationRequest::from_user("hello").validate().is_ok());
    }

    #[test]
    fn a_raw_prompt_request_validates() {
        assert!(GenerationRequest::from_prompt("rendered text")
            .validate()
            .is_ok());
    }

    #[test]
    fn a_request_with_no_prompt_source_is_rejected() {
        let request = GenerationRequest::from_user("");
        let message = request.validate().expect_err("empty").to_string();
        assert!(message.contains("GenerationRequest"), "got {message:?}");
    }

    #[test]
    fn two_prompt_sources_are_rejected() {
        let mut request = GenerationRequest::from_user("hello");
        request.prompt = Some("also this".to_string());
        let message = request.validate().expect_err("two sources").to_string();
        assert!(
            message.contains("exactly one prompt source"),
            "got {message:?}"
        );
    }

    #[test]
    fn an_empty_raw_prompt_is_rejected() {
        let request = GenerationRequest::from_prompt("");
        assert!(request.validate().is_err());
    }

    #[test]
    fn zero_max_tokens_is_rejected() {
        let mut request = GenerationRequest::from_user("hello");
        request.max_tokens = Some(0);
        let message = request.validate().expect_err("zero").to_string();
        assert!(message.contains("max_tokens"), "got {message:?}");
    }

    #[test]
    fn one_max_tokens_is_accepted() {
        let mut request = GenerationRequest::from_user("hello");
        request.max_tokens = Some(1);
        assert!(request.validate().is_ok());
    }

    #[test]
    fn an_empty_stop_string_is_rejected_and_names_the_index() {
        let mut request = GenerationRequest::from_user("hello");
        request.stop = Some(vec!["</tool>".to_string(), String::new()]);
        let message = request.validate().expect_err("empty stop").to_string();
        assert!(message.contains("stop[1]"), "got {message:?}");
    }

    #[test]
    fn a_tool_turn_needs_the_call_it_answers() {
        let request = GenerationRequest {
            messages: vec![Message::new(Role::Tool, "the answer")],
            ..GenerationRequest::from_user("")
        };
        let message = request.validate().expect_err("no call id").to_string();
        assert!(message.contains("tool_call_id"), "got {message:?}");
    }

    #[test]
    fn a_tool_turn_with_a_call_id_validates() {
        // The result only binds when the conversation also carries the call.
        let request = GenerationRequest {
            messages: vec![
                Message {
                    role: Role::Assistant,
                    content: Content::default(),
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "Oslo"}),
                    }],
                    ..Default::default()
                },
                Message::tool_result("call_1", "the answer"),
            ],
            ..GenerationRequest::from_user("")
        };
        assert!(request.validate().is_ok());
    }

    #[test]
    fn an_empty_tool_result_validates() {
        // Silent shell commands (mkdir, rm, touch) return empty tool output;
        // the server accepts content: "" / null on tool messages, and engine
        // validation must allow them when tool_call_id binds to an earlier call.
        for content in [
            Content::text(""),
            Content::default(),
            Content::from_parts(vec![]),
        ] {
            let request = GenerationRequest {
                messages: vec![
                    Message {
                        role: Role::Assistant,
                        content: Content::default(),
                        tool_calls: vec![ToolCall {
                            id: "call_1".to_string(),
                            name: "bash".to_string(),
                            arguments: json!({"command": "mkdir -p /tmp/x"}),
                        }],
                        ..Default::default()
                    },
                    Message::tool_result_with_content("call_1", content),
                ],
                ..GenerationRequest::from_user("")
            };
            assert!(request.validate().is_ok());
        }
    }

    #[test]
    fn an_assistant_tool_call_turn_validates() {
        let request = GenerationRequest {
            messages: vec![Message {
                role: Role::Assistant,
                content: Content::default(),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: json!({"city": "Oslo"}),
                }],
                ..Default::default()
            }],
            tools: vec![tool_named("get_weather")],
            ..GenerationRequest::from_user("")
        };
        assert!(request.validate().is_ok());
    }

    #[test]
    fn wire_arguments_must_be_a_json_object() {
        let call = ToolCall::from_json_arguments("call_1", "get_weather", r#"{"city":"Oslo"}"#)
            .expect("an object is accepted");
        assert_eq!(call.arguments, json!({"city": "Oslo"}));

        // An array parses, but the template renders arguments as the items of
        // an object, so it is refused rather than quietly wrapped.
        assert!(ToolCall::from_json_arguments("c", "n", "[1,2]").is_err());
        assert!(ToolCall::from_json_arguments("c", "n", "\"text\"").is_err());
        assert!(ToolCall::from_json_arguments("c", "n", "not json").is_err());
    }

    #[test]
    fn a_numeric_string_argument_stays_a_string() {
        // The tool's schema decides the type. Re-typing here would hand a
        // caller a number for something it declared as a string.
        let text =
            ToolCall::from_json_arguments("call_1", "n", r#"{"count":"123"}"#).expect("accepted");
        assert_eq!(text.arguments["count"], json!("123"));

        let number =
            ToolCall::from_json_arguments("call_1", "n", r#"{"count":123}"#).expect("accepted");
        assert_eq!(number.arguments["count"], json!(123));
    }

    #[test]
    fn a_tool_result_must_answer_a_call_the_conversation_made() {
        let request = GenerationRequest {
            messages: vec![
                Message::new(Role::User, "weather?"),
                Message::tool_result("call_unknown", "sunny"),
            ],
            ..GenerationRequest::from_user("")
        };
        let message = request
            .validate()
            .expect_err("a dangling reference is refused")
            .to_string();
        assert!(message.contains("call_unknown"), "got {message:?}");
        assert!(
            message.contains("no earlier assistant turn"),
            "got {message:?}"
        );
    }

    #[test]
    fn a_tool_result_ahead_of_its_call_cannot_be_bound() {
        // The template renders the conversation in the order given, so a
        // result before its call has nothing to attach to.
        let request = GenerationRequest {
            messages: vec![
                Message::tool_result("call_1", "sunny"),
                Message {
                    role: Role::Assistant,
                    content: Content::default(),
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "t".to_string(),
                        arguments: json!({}),
                    }],
                    ..Default::default()
                },
            ],
            ..GenerationRequest::from_user("")
        };
        assert!(request.validate().is_err());
    }

    #[test]
    fn a_tool_call_without_an_id_is_rejected() {
        let request = GenerationRequest {
            messages: vec![Message {
                role: Role::Assistant,
                content: Content::default(),
                tool_calls: vec![ToolCall {
                    id: String::new(),
                    name: "get_weather".to_string(),
                    arguments: json!({}),
                }],
                ..Default::default()
            }],
            ..GenerationRequest::from_user("")
        };
        let message = request.validate().expect_err("no id").to_string();
        assert!(message.contains("tool_calls[0].id"), "got {message:?}");
    }

    #[test]
    fn tool_calls_on_a_non_assistant_turn_are_rejected() {
        let request = GenerationRequest {
            messages: vec![Message {
                role: Role::User,
                content: Content::text("asking"),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: json!({}),
                }],
                ..Default::default()
            }],
            ..GenerationRequest::from_user("")
        };
        let message = request.validate().expect_err("wrong role").to_string();
        assert!(
            message.contains("only an assistant turn calls tools"),
            "got {message:?}"
        );
    }

    #[test]
    fn a_turn_with_neither_content_nor_calls_is_rejected() {
        let request = GenerationRequest {
            messages: vec![Message::new(Role::User, "")],
            ..GenerationRequest::from_user("")
        };
        assert!(request.validate().is_err());
    }

    #[test]
    fn a_tool_result_continues_the_conversation_after_a_call() {
        // The whole point of the tool surface: ask, answer, keep going.
        let request = GenerationRequest {
            messages: vec![
                Message::new(Role::User, "weather in Oslo?"),
                Message {
                    role: Role::Assistant,
                    content: Content::default(),
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "Oslo"}),
                    }],
                    ..Default::default()
                },
                Message::tool_result("call_1", r#"{"temp_c":3}"#),
            ],
            tools: vec![Tool {
                name: "get_weather".to_string(),
                description: Some("Read the weather".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}}
                })),
            }],
            tool_choice: Some(ToolChoice::Auto),
            ..GenerationRequest::from_user("")
        };
        assert!(request.validate().is_ok());
    }

    #[test]
    fn a_duplicate_tool_name_is_rejected() {
        let request = GenerationRequest {
            messages: vec![Message::new(Role::User, "hi")],
            tools: vec![tool_named("a"), tool_named("a")],
            ..GenerationRequest::from_user("")
        };
        let message = request.validate().expect_err("duplicate").to_string();
        assert!(message.contains("more than once"), "got {message:?}");
    }

    #[test]
    fn tool_choice_naming_an_undeclared_tool_is_rejected() {
        let request = GenerationRequest {
            messages: vec![Message::new(Role::User, "hi")],
            tools: vec![tool_named("a")],
            tool_choice: Some(ToolChoice::Named("b".to_string())),
            ..GenerationRequest::from_user("")
        };
        let message = request.validate().expect_err("undeclared").to_string();
        assert!(message.contains("not declared"), "got {message:?}");
    }

    #[test]
    fn tool_choice_naming_a_declared_tool_is_accepted() {
        let request = GenerationRequest {
            messages: vec![Message::new(Role::User, "hi")],
            tools: vec![tool_named("a")],
            tool_choice: Some(ToolChoice::Named("a".to_string())),
            ..GenerationRequest::from_user("")
        };
        assert!(request.validate().is_ok());
    }

    #[test]
    fn tool_choice_parses_the_bare_names() {
        assert_eq!(
            ToolChoice::parse(&json!("auto")).expect("auto"),
            ToolChoice::Auto
        );
        assert_eq!(
            ToolChoice::parse(&json!("none")).expect("none"),
            ToolChoice::None
        );
        assert_eq!(
            ToolChoice::parse(&json!("required")).expect("required"),
            ToolChoice::Required
        );
    }

    #[test]
    fn tool_choice_parses_the_object_form() {
        let value = json!({"type": "function", "function": {"name": "get_weather"}});
        assert_eq!(
            ToolChoice::parse(&value).expect("named"),
            ToolChoice::Named("get_weather".to_string())
        );
    }

    #[test]
    fn an_unknown_tool_choice_is_rejected() {
        assert!(ToolChoice::parse(&json!("maybe")).is_err());
        assert!(ToolChoice::parse(&json!(7)).is_err());
        assert!(ToolChoice::parse(&json!({"type": "function"})).is_err());
        assert!(ToolChoice::parse(&json!({"function": {"name": ""}})).is_err());
    }

    #[test]
    fn a_tool_keeps_its_schema_verbatim() {
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "a city"}},
            "required": ["city"]
        });
        let tool = Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(schema.clone()),
        };
        let text = serde_json::to_string(&tool).expect("serialise");
        let parsed: Tool = serde_json::from_str(&text).expect("deserialise");
        assert_eq!(parsed.parameters, Some(schema));
    }

    #[test]
    fn a_message_round_trips_with_its_tool_traffic() {
        let message = Message {
            role: Role::Assistant,
            content: Content::default(),
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Oslo"}),
            }],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        };
        let text = serde_json::to_string(&message).expect("serialise");
        let parsed: Message = serde_json::from_str(&text).expect("deserialise");
        assert_eq!(parsed, message);

        let result = Message::tool_result("call_1", "sunny");
        let text = serde_json::to_string(&result).expect("serialise");
        let parsed: Message = serde_json::from_str(&text).expect("deserialise");
        assert_eq!(parsed, result);
    }

    #[test]
    fn a_role_decodes_from_its_wire_name() {
        let parsed: Role = serde_json::from_str("\"tool\"").expect("deserialise");
        assert_eq!(parsed, Role::Tool);
    }

    #[test]
    fn bad_sampling_is_rejected_with_the_request_layer_named() {
        let mut request = GenerationRequest::from_user("hi");
        request.sampling.top_k = Some(-3);
        let message = request.validate().expect_err("bad sampling").to_string();
        assert!(
            message.starts_with("GenerationRequest.sampling."),
            "got {message:?}"
        );
    }

    // ---- ordered content and the lowering boundary -----------------------

    /// The tower's own geometry: patch 16, two temporal slots, merge 2.
    fn tower() -> vision::geometry::PatchGeometry {
        vision::geometry::PatchGeometry::new(16, 2, 2).expect("the tower's geometry")
    }

    fn frame(seconds: f64, byte: u8) -> RawFrame {
        RawFrame {
            seconds,
            source: VisualSource::Inline(vec![byte]),
        }
    }

    fn image_part() -> VisualPart {
        VisualPart {
            kind: VisualKind::Image,
            frames: vec![frame(0.0, 1)],
        }
    }

    fn user_message(content: Content) -> Vec<Message> {
        vec![Message::with_content(Role::User, content)]
    }

    #[test]
    fn a_blank_message_is_still_one_empty_text_part() {
        // The value the template receives must not change type for a caller
        // that never mentioned a visual.
        let message = Message::default();
        assert_eq!(
            message.content.parts(),
            &[ContentPart::Text(TextPart::default())]
        );
        assert_eq!(
            message
                .content
                .to_render()
                .expect("text-only")
                .parts()
                .len(),
            1
        );
    }

    #[test]
    fn part_order_and_a_repeated_image_survive_the_round_trip() {
        let content = Content::from_parts(vec![
            ContentPart::Text(TextPart::from("a")),
            ContentPart::Visual(image_part()),
            ContentPart::Text(TextPart::from("b")),
            ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![frame(0.0, 1), frame(0.5, 2)],
            }),
            ContentPart::Text(TextPart::from("c")),
            ContentPart::Visual(image_part()),
        ]);
        assert_eq!(content.parts().len(), 6);
        assert_eq!(content.visuals().count(), 3);
        // The same image really is twice, not deduplicated by equality.
        let shapes: Vec<_> = content.visuals().map(|visual| visual.kind).collect();
        assert_eq!(
            shapes,
            vec![
                VisualKind::Image,
                VisualKind::FrameSequence,
                VisualKind::Image
            ]
        );
    }

    #[test]
    fn an_unsampled_frame_and_a_duplicate_time_stay_in_the_raw_content() {
        // The plan will keep two of these three frames; the third and the
        // repeated timestamp must survive on the raw content all the same,
        // because they are what the caller gave and what T11 will need.
        let content = Content::from_parts(vec![ContentPart::Visual(VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![frame(0.0, 1), frame(1.0, 2), frame(1.0, 3)],
        })]);
        let visual = content.visuals().next().expect("one visual");
        assert_eq!(visual.frames.len(), 3);
        assert_eq!(visual.frames[2].seconds, 1.0);
        assert_eq!(visual.frames[2].source, VisualSource::Inline(vec![3]));
    }

    #[test]
    fn the_f5_fixture_lowers_to_two_groups_of_four_with_the_ties_as_written() {
        // grid [2,4,4] at tps 2 with a 2x2 merge is four placeholders per group,
        // and the group means 0.25 and 1.25 format to `0.2` and `1.2` because
        // both round a tie to even.
        let plan = vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 0.5, 1.0, 1.5])
            .expect("the sequence plans");
        assert_eq!(plan.grid().t, 2);
        assert_eq!((plan.grid().h, plan.grid().w), (4, 4));

        let part = VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![frame(0.0, 1), frame(0.5, 2), frame(1.0, 3), frame(1.5, 4)],
        };
        let prepared = lower_visual(&part, &plan).expect("the visual lowers");
        let groups = prepared.groups();
        assert_eq!(groups.len(), 2, "one block per temporal group");
        for group in &groups {
            assert_eq!(group.placeholders, 4, "h*w/merge^2 is four");
        }
        assert_eq!(groups[0].marker.as_deref(), Some("<0.2 seconds>"));
        assert_eq!(groups[1].marker.as_deref(), Some("<1.2 seconds>"));
    }

    #[test]
    fn the_l4_sampler_boundary_lowers_from_the_times_the_plan_actually_selected() {
        // time-uniform nearest plus dedup keeps indices 0, 2 and 3 of
        // [0, 0.5, 1, 10], so the real times are [0, 1, 10] — not 0, 1, 1.5 and
        // certainly not index/2. At tps 2 that is groups of [0.5] and [10], and
        // the last group repeats the last frame.
        let plan = vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 0.5, 1.0, 10.0])
            .expect("the sequence plans");
        assert_eq!(plan.sampled(), &[0, 2, 3], "the pinned selection");

        let part = VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![frame(0.0, 1), frame(0.5, 2), frame(1.0, 3), frame(10.0, 4)],
        };
        let groups = lower_visual(&part, &plan)
            .expect("the visual lowers")
            .groups();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].marker.as_deref(), Some("<0.5 seconds>"));
        assert_eq!(
            groups[1].marker.as_deref(),
            Some("<10.0 seconds>"),
            "the real tenth second, not an index-derived one"
        );
    }

    #[test]
    fn an_image_lowers_to_its_merged_count_and_carries_no_marker() {
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        // Written out rather than read back from the plan: the tower's minimum
        // planned area is 65536 pixels, so a 64x64 input is planned at 256x256,
        // which is 16x16 patches, which is 16*16/4 = 64 merged placeholders.
        assert_eq!((plan.resized().width, plan.resized().height), (256, 256));
        assert_eq!((plan.grid().h, plan.grid().w), (16, 16));
        let prepared = lower_visual(&image_part(), &plan).expect("the image lowers");
        let groups = prepared.groups();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].placeholders, 64);
        assert_eq!(groups[0].marker, None);
    }

    #[test]
    fn an_odd_frame_count_pads_the_last_group_with_the_last_frame_not_zero() {
        // Three frames at tps 2 is two groups; the second has only one real
        // frame, and T4's grouping repeats the last one rather than padding
        // with a zero time.
        let plan = vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 0.5, 1.0])
            .expect("the sequence plans");
        assert_eq!(plan.sampled(), &[0, 1, 2]);
        let part = VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![frame(0.0, 1), frame(0.5, 2), frame(1.0, 3)],
        };
        let groups = lower_visual(&part, &plan)
            .expect("the visual lowers")
            .groups();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].marker.as_deref(), Some("<0.2 seconds>"));
        // The last group pads by repeating the last frame, so its mean is the
        // last frame's own time and not a zero or a half of one.
        assert_eq!(groups[1].marker.as_deref(), Some("<1.0 seconds>"));
    }

    #[test]
    fn a_visual_declared_as_an_image_but_planned_as_a_sequence_is_refused() {
        let plan = vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 0.5])
            .expect("the sequence plans");
        let error = lower_visual(&image_part(), &plan)
            .expect_err("the declared kind must match the plan")
            .to_string();
        assert!(
            error.contains("declares an image but its plan is a frame sequence"),
            "both kinds must be named, with which is which: {error}"
        );
    }

    #[test]
    fn a_visual_is_refused_on_its_shape_before_any_of_its_frames_are_read() {
        // Both cases here are **shape** refusals, which is what the name says
        // and what the body does. It calls `validate_message` and admits no plan
        // at all, so it says nothing about ordering against plan admission, and
        // it never reaches a frame's own seconds or source. The per-frame rules
        // are pinned by the two tests that follow.
        let too_many = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![frame(0.0, 1), frame(0.5, 2)],
            })]),
        );
        let error = validate_message(0, &too_many)
            .expect_err("an image is one frame")
            .to_string();
        assert!(error.contains("an image is exactly one"), "got {error}");

        let empty = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: Vec::new(),
            })]),
        );
        let error = validate_message(0, &empty)
            .expect_err("a sequence is not empty")
            .to_string();
        assert!(error.contains("holds no frames"), "got {error}");
    }

    #[test]
    fn a_time_that_goes_backwards_or_is_not_finite_is_refused() {
        let backwards = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![frame(1.0, 1), frame(0.5, 2)],
            })]),
        );
        let error = validate_message(0, &backwards)
            .expect_err("frame times must not go backwards")
            .to_string();
        assert!(error.contains("must not go backwards"), "got {error}");

        let infinite = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![frame(f64::INFINITY, 1)],
            })]),
        );
        let error = validate_message(0, &infinite)
            .expect_err("a frame time must be finite")
            .to_string();
        assert!(error.contains("finite"), "got {error}");
    }

    #[test]
    fn a_frame_with_no_source_is_refused() {
        let message = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Reference("  ".to_string()),
                }],
            })]),
        );
        let error = validate_message(0, &message)
            .expect_err("a frame must carry something")
            .to_string();
        assert!(error.contains("carries no source"), "got {error}");
    }

    #[test]
    fn a_visual_with_no_plan_never_reaches_the_render_layer() {
        let content = Content::from_parts(vec![ContentPart::Visual(image_part())]);
        let error = content
            .to_render()
            .expect_err("a visual must be prepared first")
            .to_string();
        assert!(error.contains("without an admitted plan"), "got {error}");
    }

    #[test]
    fn an_image_larger_than_this_build_can_describe_is_refused_rather_than_wrapped() {
        // Two `u32` extents multiply past 32 bits before the merge divides them
        // back down, so the product is done in `u64` and the narrow cast is
        // checked.
        assert_eq!(merged_count(4, 4, 2).expect("four"), 4);
        let error = merged_count(u32::MAX, u32::MAX, 1).expect_err("past this build");
        assert!(error.to_string().contains("does not fit"), "got {error}");
        assert!(
            merged_count(0, 4, 2).is_err(),
            "a zero extent holds nothing"
        );
        assert!(
            merged_count(4, 4, 0).is_err(),
            "a zero merge divides by zero"
        );
        assert!(
            merged_count(5, 5, 2).is_err(),
            "not a whole number of merges"
        );
    }

    // ---- the request-level boundary -------------------------------------

    #[test]
    fn a_request_is_admitted_once_for_all_of_its_visuals_not_one_at_a_time() {
        // Each plan on its own is inside every bound; together they are over the
        // request's merged-token bound. Checking one at a time would pass this,
        // which is exactly the hole a per-message check leaves.
        //
        // 1024x1024 is planned at its own extent, so it contributes 64*64/4 =
        // 1024 merged tokens. Sixteen of them is the image cap, and 16384 is
        // twice the 8192 merged-token bound — so the count is inside its cap and
        // only the request total is over.
        let plan = vision::VisualPlan::image(tower(), 1024, 1024).expect("one image plans");
        assert_eq!(plan.merged_tokens(), Some(1024));
        let images = vision::limits::MAX_IMAGES as usize;
        assert_eq!(images, 16);
        assert!(
            images as u64 * 1024 > vision::limits::MAX_MERGED_TOKENS,
            "this fixture has to actually cross the request bound"
        );
        let messages: Vec<Message> = (0..images)
            .map(|_| {
                Message::with_content(
                    Role::User,
                    Content::from_parts(vec![ContentPart::Visual(image_part())]),
                )
            })
            .collect();
        let assets: Vec<PlannedAsset<'_>> = messages
            .iter()
            .enumerate()
            .map(|(index, _)| PlannedAsset {
                slot: VisualSlot {
                    message: index,
                    part: 0,
                },
                plan: &plan,
            })
            .collect();

        // One plan, admitted on its own: fine.
        prepare_visuals(&messages[..1], &assets[..1]).expect("a single image is admitted");

        let error = prepare_visuals(&messages, &assets)
            .expect_err("the whole request must be admitted at once")
            .to_string();
        assert!(
            error.contains("visual plans are refused"),
            "the request bound, not a per-item one, refused this: {error}"
        );
        // The refusal carries the quantity that crossed, so it can be acted on.
        assert!(
            error.contains("16384"),
            "the aggregate must be named: {error}"
        );
    }

    #[test]
    fn a_plan_supplied_for_the_wrong_part_is_refused_before_anything_is_derived() {
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        let messages = user_message(Content::from_parts(vec![
            ContentPart::Text(TextPart::from("a")),
            ContentPart::Visual(image_part()),
        ]));
        let assets = vec![PlannedAsset {
            slot: VisualSlot {
                message: 0,
                part: 0,
            },
            plan: &plan,
        }];
        let error = prepare_visuals(&messages, &assets)
            .expect_err("part 0 is text, not the visual")
            .to_string();
        assert!(error.contains("but the request's visual"), "got {error}");
    }

    #[test]
    fn too_few_or_too_many_plans_for_the_parts_a_request_holds_are_refused() {
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        let messages = user_message(Content::from_parts(vec![
            ContentPart::Text(TextPart::from("a")),
            ContentPart::Visual(image_part()),
        ]));
        let slot = VisualSlot {
            message: 0,
            part: 1,
        };
        let none: Vec<PlannedAsset<'_>> = Vec::new();
        let error = prepare_visuals(&messages, &none)
            .expect_err("one visual part needs one plan")
            .to_string();
        assert!(
            error.contains("holds 1 visual parts but 0 plans"),
            "got {error}"
        );

        let doubled = vec![
            PlannedAsset { slot, plan: &plan },
            PlannedAsset { slot, plan: &plan },
        ];
        let error = prepare_visuals(&messages, &doubled)
            .expect_err("two plans for one visual part")
            .to_string();
        assert!(error.contains("but 2 plans"), "got {error}");
    }

    #[test]
    fn admitted_visuals_substitute_into_the_ordered_content_in_place() {
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        let messages = user_message(Content::from_parts(vec![
            ContentPart::Text(TextPart::from("before ")),
            ContentPart::Visual(image_part()),
            ContentPart::Text(TextPart::from(" after")),
        ]));
        let prepared = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 1,
                },
                plan: &plan,
            }],
        )
        .expect("the request is admitted");

        let parts = prepared.render_content()[0].parts();
        assert_eq!(parts.len(), 3, "the order and the part count survive");
        assert!(is_text(&parts[0]), "text stays text");
        assert!(is_visual(&parts[1]), "the visual is the admitted one");
        assert!(is_text(&parts[2]), "text stays text");
        assert_eq!(
            prepared.render_content().len(),
            1,
            "one entry per message of the prepared request"
        );
    }

    fn is_text(part: &qwen3_5::chat::ContentPart) -> bool {
        matches!(part, qwen3_5::chat::ContentPart::Text(_))
    }

    fn is_visual(part: &qwen3_5::chat::ContentPart) -> bool {
        matches!(
            part,
            qwen3_5::chat::ContentPart::Visual(qwen3_5::chat::PreparedVisual::Image(_))
        )
    }

    fn is_sequence(part: &qwen3_5::chat::ContentPart) -> bool {
        matches!(
            part,
            qwen3_5::chat::ContentPart::Visual(qwen3_5::chat::PreparedVisual::Sequence(_))
        )
    }

    #[test]
    fn two_frame_sequences_in_separate_messages_keep_their_own_ordered_markers() {
        // Two sequences, one per message, on disjoint source times with a plan
        // each. What is under test is that a message's markers come from its own
        // frames and stay in its own order: the two plans are identical, so the
        // only thing that can tell the two messages apart is the frame list each
        // was lowered against.
        //
        // This is a **lowering-order** claim and nothing more. It does not bind
        // a request's raw source bytes, or the cache identity of those bytes, to
        // the plan that describes them. That binding belongs to T11 and no part
        // of it is exercised here.
        let early = [0.0, 0.5, 1.0, 1.5];
        let late = [10.0, 10.5, 11.0, 11.5];
        let early_plan =
            vision::VisualPlan::frame_sequence(tower(), 64, 64, &early).expect("early plans");
        let late_plan =
            vision::VisualPlan::frame_sequence(tower(), 64, 64, &late).expect("late plans");

        // The control: both plans select the same indices and describe the same
        // grid, so a marker could only come from the raw frame times.
        assert_eq!(early_plan.sampled(), late_plan.sampled());
        assert_eq!(early_plan.grid().t, late_plan.grid().t);
        assert_eq!((early_plan.grid().h, early_plan.grid().w), (4, 4));

        let sequence = |seconds: &[f64]| {
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: seconds
                    .iter()
                    .enumerate()
                    .map(|(index, at)| frame(*at, index as u8 + 1))
                    .collect(),
            })])
        };
        let messages = vec![
            Message::with_content(Role::User, sequence(&early)),
            Message::with_content(Role::User, sequence(&late)),
        ];
        let prepared = prepare_visuals(
            &messages,
            &[
                PlannedAsset {
                    slot: VisualSlot {
                        message: 0,
                        part: 0,
                    },
                    plan: &early_plan,
                },
                PlannedAsset {
                    slot: VisualSlot {
                        message: 1,
                        part: 0,
                    },
                    plan: &late_plan,
                },
            ],
        )
        .expect("both sequences are admitted");

        let content = prepared.render_content();
        assert_eq!(content.len(), 2, "one entry per message");

        let markers = |index: usize| -> Vec<Option<String>> {
            let part = &content[index].parts()[0];
            assert!(is_sequence(part), "message {index} holds a sequence");
            match part {
                qwen3_5::chat::ContentPart::Visual(PreparedVisual::Sequence(sequence)) => sequence
                    .groups
                    .iter()
                    .map(|group| group.marker.clone())
                    .collect(),
                other => unreachable!("checked above: {other:?}"),
            }
        };

        // Each message carries its own markers, in its own order. The group
        // means are 0.25 and 1.25, then 10.25 and 11.25, and each rounds its
        // tie to even.
        let first = markers(0);
        let second = markers(1);
        assert_eq!(
            first,
            vec![
                Some("<0.2 seconds>".to_string()),
                Some("<1.2 seconds>".to_string())
            ]
        );
        assert_eq!(
            second,
            vec![
                Some("<10.2 seconds>".to_string()),
                Some("<11.2 seconds>".to_string())
            ]
        );

        // The reason this case can fail loudly: the two sets share no spelling,
        // so neither message could be lowered from the other's frames.
        assert!(
            first.iter().all(|marker| !second.contains(marker)),
            "the two marker sets must be disjoint for this to mean anything: {first:?} vs {second:?}"
        );
    }

    // ---- I3: the admission is bound to the request it was prepared for -----

    #[test]
    fn a_prepared_admission_is_finished_at_prepare_time_not_applied_later() {
        // There is no method that takes messages, so there is nothing to point
        // the admission at. What is left is content for the request that was
        // prepared, and it is exactly that request's shape.
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        let messages = user_message(Content::from_parts(vec![
            ContentPart::Text(TextPart::from("a")),
            ContentPart::Visual(image_part()),
            ContentPart::Text(TextPart::from("b")),
        ]));
        let prepared = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 1,
                },
                plan: &plan,
            }],
        )
        .expect("the request is admitted");
        let content = prepared.render_content();
        assert_eq!(content.len(), messages.len(), "one entry per message");
        for (rendered, message) in content.iter().zip(messages.iter()) {
            assert_eq!(
                rendered.parts().len(),
                message.content.parts().len(),
                "the prepared content keeps the part positions it was prepared for"
            );
        }
    }

    #[test]
    fn the_same_number_of_visuals_at_a_different_slot_is_refused() {
        // Both requests hold exactly one visual, so a check that only counted
        // them would pass and hand the image's placeholders to whatever sat at
        // the same index.
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");

        let image_first = user_message(Content::from_parts(vec![
            ContentPart::Visual(image_part()),
            ContentPart::Text(TextPart::from("b")),
        ]));
        let text_first = user_message(Content::from_parts(vec![
            ContentPart::Text(TextPart::from("a")),
            ContentPart::Visual(image_part()),
        ]));
        // Both are one visual at message 0, differing only in the part index.
        assert_eq!(
            Content::visual_slots(&image_first),
            vec![VisualSlot {
                message: 0,
                part: 0
            }],
            "the image sits at part 0"
        );
        assert_eq!(
            Content::visual_slots(&text_first),
            vec![VisualSlot {
                message: 0,
                part: 1
            }],
            "and the text-first request's visual sits at part 1, so the two \
             requests hold the same number of visuals at different slots"
        );

        // The plan written for the image-first request is refused by the
        // text-first request, which holds that visual at part 1.
        let error = prepare_visuals(
            &text_first,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 0,
                },
                plan: &plan,
            }],
        )
        .expect_err("slot 0 of this request is text")
        .to_string();
        assert!(
            error.contains("but the request's visual 0 is message 0 part 1"),
            "both slots must be named: {error}"
        );

        // And the correctly-slotted plan does produce content whose visual sits
        // at part 1, which is the binding being pinned.
        let prepared = prepare_visuals(
            &text_first,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 1,
                },
                plan: &plan,
            }],
        )
        .expect("the request is admitted");
        let parts = prepared.render_content()[0].parts();
        assert!(is_text(&parts[0]));
        assert!(
            is_visual(&parts[1]),
            "the visual is at the slot it was planned for"
        );
    }

    #[test]
    fn a_visual_at_the_right_slot_of_another_kind_is_refused() {
        // Same slot, same count, different codec: a length check cannot see
        // this, so the derivation compares the part's kind with the plan's.
        let image_plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        let messages = user_message(Content::from_parts(vec![ContentPart::Visual(VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![frame(0.0, 1), frame(0.5, 2)],
        })]));
        let error = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 0,
                },
                plan: &image_plan,
            }],
        )
        .expect_err("the plan is for an image")
        .to_string();
        assert!(
            error.contains("declares a frame sequence but its plan is an image"),
            "both kinds must be named, with which is which: {error}"
        );

        // A sequence planned for the sequence at the same slot does lower, and
        // the kind comes from the plan rather than from the slot index.
        let sequence_plan =
            vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 0.5]).expect("the plans");
        let prepared = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 0,
                },
                plan: &sequence_plan,
            }],
        )
        .expect("the request is admitted");
        assert!(is_sequence(&prepared.render_content()[0].parts()[0]));
    }

    // ---- I2: the public boundary re-checks the raw content ---------------

    #[test]
    fn prepare_visuals_refuses_an_image_with_no_frames_without_validate_ever_running() {
        // `prepare_visuals` takes `&[Message]`, so reaching it does not imply
        // `GenerationRequest::validate` ran. The empty image must be refused
        // here on its own account.
        let plan = vision::VisualPlan::image(tower(), 64, 64).expect("the image plans");
        let messages = user_message(Content::from_parts(vec![ContentPart::Visual(VisualPart {
            kind: VisualKind::Image,
            frames: Vec::new(),
        })]));
        let error = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 0,
                },
                plan: &plan,
            }],
        )
        .expect_err("an image with no frames is not a visual")
        .to_string();
        assert!(error.contains("an image is exactly one"), "got {error}");
    }

    #[test]
    fn prepare_visuals_checks_a_frame_no_plan_will_select() {
        // The L4 shape: times [0, 0.5, 1, 10] keep indices 0, 2 and 3, so frame
        // 1 is never read by the lowering. Its source is still empty, and the
        // raw content is not empty.
        let plan = vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 0.5, 1.0, 10.0])
            .expect("the sequence plans");
        assert_eq!(plan.sampled(), &[0, 2, 3], "frame 1 is not selected");

        let messages = user_message(Content::from_parts(vec![ContentPart::Visual(VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![
                frame(0.0, 1),
                RawFrame {
                    seconds: 0.5,
                    source: VisualSource::Reference(String::new()),
                },
                frame(1.0, 3),
                frame(10.0, 4),
            ],
        })]));
        let error = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 0,
                },
                plan: &plan,
            }],
        )
        .expect_err("an unselected frame with no source is still a bad frame")
        .to_string();
        assert!(
            error.contains("frames[1]") && error.contains("carries no source"),
            "the unselected frame must be named: {error}"
        );
    }

    #[test]
    fn prepare_visuals_refuses_a_frame_time_that_goes_backwards() {
        let plan = vision::VisualPlan::frame_sequence(tower(), 64, 64, &[0.0, 1.0])
            .expect("the sequence plans");
        let messages = user_message(Content::from_parts(vec![ContentPart::Visual(VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![frame(1.0, 1), frame(0.0, 2)],
        })]));
        let error = prepare_visuals(
            &messages,
            &[PlannedAsset {
                slot: VisualSlot {
                    message: 0,
                    part: 0,
                },
                plan: &plan,
            }],
        )
        .expect_err("raw frame times must not go backwards")
        .to_string();
        assert!(error.contains("must not go backwards"), "got {error}");
    }

    #[test]
    fn this_crates_visual_token_cap_is_the_vision_crates_bound() {
        // The model crate cannot depend on `vision`, so it restates the merged
        // token bound. This test is what stops the restatement from drifting.
        assert_eq!(
            qwen3_5::chat::MAX_MERGED_VISUAL_TOKENS,
            ::vision::limits::MAX_MERGED_TOKENS,
            "the restated bound must stay equal to the one it mirrors"
        );
    }

    #[test]
    fn ignore_eos_defaults_to_false_on_generation_request() {
        assert!(!GenerationRequest::from_user("hi").ignore_eos);
        assert!(!GenerationRequest::from_prompt("hi").ignore_eos);
    }
}
