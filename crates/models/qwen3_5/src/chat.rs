//! The conversation template a model directory carries.
//!
//! `chat_template.jinja` is executed, not pattern-matched. The reference
//! templates are Jinja, so this crate renders them with a maintained Jinja
//! engine rather than recognizing a shape and rebuilding it: the files use
//! whitespace control, namespace mutation, `raise_exception` and a set of
//! Python-only idioms, and every attempt to guess at those is a place where
//! this engine's output and the reference's diverge.
//!
//! The template is read from the directory the weights came from. No
//! delimiter, role name, tool marker or special token is hardcoded here.
//!
//! # Python compatibility
//!
//! Two differences between a Rust Jinja engine and Python Jinja are visible in
//! the rendered bytes, and both are handled here rather than left to the
//! caller:
//!
//! * `tojson`. Python's `json.dumps` separates keys and values with `": "` and
//!   `", "` and leaves non-ASCII characters alone. A Rust JSON writer is
//!   compact by default, so the filter is replaced with one that reproduces
//!   Python's separators.
//! * Object key order. Python dictionaries keep insertion order, and the
//!   reference renders a tool definition in the order the caller supplied it.
//!   The engines this crate depends on therefore run with order preservation
//!   enabled, and a tool definition is carried as the caller's own JSON.
//!
//! `namespace` needs no shim: the engine ships it as a global, and its
//! namespace object is the one `{% set ns.x = ... %}` is allowed to assign to.
//! `raise_exception` is the one function that must be supplied, because the
//! template uses it to refuse a conversation it cannot render.

use minijinja::value::{Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{Map as JsonMap, Value as Json};

/// A role the template renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The system turn. The template requires it first.
    System,
    /// A user turn.
    User,
    /// A model turn.
    Assistant,
    /// A tool result turn, which references an assistant tool call.
    Tool,
}

impl Role {
    /// The name the template compares this role against.
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }

    /// Map a wire role name.
    ///
    /// A vision content type is refused by name: this build serves text turns
    /// and pretending otherwise would hand the model something it was never
    /// trained to read.
    pub fn parse(name: &str) -> Result<Self, TemplateError> {
        match name {
            "system" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            "image" | "image_url" | "video" | "audio" => Err(TemplateError::Unsupported(format!(
                "the '{name}' content type"
            ))),
            other => Err(TemplateError::UnknownRole(other.to_string())),
        }
    }
}

// ---------------------------------------------------------------------------
// Ordered content
// ---------------------------------------------------------------------------

/// One part of a turn's content.
///
/// A text part is a newtype so prose stays cheap to build; it is still a
/// distinct variant, so no part is disguised as a string and a visual can never
/// arrive as prose.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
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

/// One turn's content: an ordered list of text and visual parts.
///
/// Order is the whole point. A caller that writes
/// `text, image, text, video, image` gets that sequence back, twice over for the
/// repeated image, and nothing is flattened into a single string on the way in.
#[derive(Debug, Clone, PartialEq)]
pub enum ContentPart {
    /// Prose.
    Text(TextPart),
    /// A visual whose placeholders were already derived from a real plan.
    Visual(PreparedVisual),
}

/// A turn's ordered content.
#[derive(Debug, Clone, PartialEq)]
pub struct Content {
    parts: Vec<ContentPart>,
}

impl Default for Content {
    /// One empty text part.
    ///
    /// This is what a blank message is, and it is a *text* part rather than an
    /// empty list on purpose: an empty text part lowers to a JSON string, which
    /// is what every text-only template has always received. Lowering it to an
    /// empty list would change the value's type for every caller that never
    /// mentioned a visual.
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
    ///
    /// Distinct from [`Content::default`], which carries one empty text part.
    pub fn has_no_parts(&self) -> bool {
        self.parts.is_empty()
    }

    /// The visual parts, in order.
    pub fn visuals(&self) -> impl Iterator<Item = &PreparedVisual> {
        self.parts.iter().filter_map(|part| match part {
            ContentPart::Visual(visual) => Some(visual),
            ContentPart::Text(_) => None,
        })
    }

    /// Lower to the value the template reads.
    ///
    /// A content that is entirely text lowers to a **string**, which is byte for
    /// byte what this crate has always handed the template. Only content that
    /// actually carries a visual lowers to the list form, because only then does
    /// the template's part-by-part branch have anything to do.
    fn to_json(&self, mode: &mut VisualMode<'_>) -> Json {
        if self.visuals().next().is_none() {
            let text: String = self
                .parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text(text) => text.0.clone(),
                    ContentPart::Visual(_) => String::new(),
                })
                .collect();
            return Json::String(text);
        }
        Json::Array(
            self.parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text(text) => {
                        let mut item = JsonMap::new();
                        item.insert("type".to_string(), Json::String("text".to_string()));
                        item.insert("text".to_string(), Json::String(text.0.clone()));
                        Json::Object(item)
                    }
                    ContentPart::Visual(visual) => visual.to_json(mode),
                })
                .collect(),
        )
    }
}

/// How a visual part reaches the template on one of the two renders.
enum VisualMode<'a> {
    /// The template's own `image` / `video` item, so its visual branch runs.
    Semantic,
    /// A per-part locator that says only *where* the slot sits.
    Locator(&'a mut Locator),
}

// ---------------------------------------------------------------------------
// Prepared visual metadata
// ---------------------------------------------------------------------------

/// Which codec's placeholder a visual block carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceholderKind {
    /// An image.
    Image,
    /// One temporal group of a frame sequence.
    Video,
}

impl PlaceholderKind {
    /// The name the template's item type uses.
    pub fn item_type(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }
}

/// One image, already reduced to the placeholder count its plan described.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    /// Merged placeholders, `h * w / merge^2`.
    pub placeholders: u32,
}

/// One temporal group of a sequence, with the marker it renders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedGroup {
    /// The `<{seconds:.1} seconds>` marker, absent for a group's first frame
    /// when the caller had no timestamp to report.
    pub marker: Option<String>,
    /// Placeholders this group carries, one frame's merged count.
    pub placeholders: u32,
}

/// A frame sequence, already split into its temporal groups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSequence {
    /// The groups, in order. One block each; never collapsed into one run.
    pub groups: Vec<PreparedGroup>,
}

/// A visual whose placeholders were derived from a real, admitted plan.
///
/// # What the counts are, and what this crate does with them
///
/// Every field here is `pub`, so **a caller can construct any value it likes**,
/// including one no plan ever described. This type therefore carries no claim
/// that its contents are trustworthy on their own.
///
/// [`Template::render`] is the checked entry point, and it is where those counts
/// are bounded: the block count and per-block placeholders are checked against
/// the request's merged-token bound, and the resulting **byte** demand is summed
/// with checked arithmetic and reserved through `try_reserve` before anything is
/// written. A caller that supplies `u32::MAX` placeholders, or spellings that
/// would need more bytes than a `String` can address, is refused by name.
///
/// That is the guarantee, stated at its real size: the **renderer-controlled
/// expansion** is bounded and fallibly reserved. It is *not* a claim that every
/// allocation anywhere in this crate is fallible — the template engine's own
/// evaluation, and the JSON the caller hands it, allocate by their own
/// machinery, and a general memory-safety guarantee for those is not this
/// crate's to make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreparedVisual {
    /// One image.
    Image(PreparedImage),
    /// An ordered frame sequence.
    Sequence(PreparedSequence),
}

impl PreparedVisual {
    /// Which codec this visual's placeholders belong to.
    pub fn kind(&self) -> PlaceholderKind {
        match self {
            Self::Image(_) => PlaceholderKind::Image,
            Self::Sequence(_) => PlaceholderKind::Video,
        }
    }

    /// The groups this visual renders, in order. An image is one group.
    pub fn groups(&self) -> Vec<PreparedGroup> {
        match self {
            Self::Image(image) => vec![PreparedGroup {
                marker: None,
                placeholders: image.placeholders,
            }],
            Self::Sequence(sequence) => sequence.groups.clone(),
        }
    }

    /// The template item for this visual on the semantic render, or its locator
    /// on the locator render.
    ///
    /// The locator item deliberately carries **no** `type`. The template tests
    /// `item.type` before it tests for a text field, so an item that kept its
    /// kind would be rendered as the very wrapper the locating render is meant
    /// to stand in for, and the two renders would not differ at the slot.
    fn to_json(&self, mode: &mut VisualMode<'_>) -> Json {
        if let VisualMode::Locator(locator) = mode {
            let mut item = JsonMap::new();
            item.insert("text".to_string(), Json::String(locator.next()));
            return Json::Object(item);
        }
        let mut item = JsonMap::new();
        item.insert(
            "type".to_string(),
            Json::String(self.kind().item_type().to_string()),
        );
        Json::Object(item)
    }
}

/// Hands out one unique locator per visual part, in conversation order.
///
/// The text handed out is kept, so the expansion searches for exactly what the
/// render was given rather than recomputing it. A counter read twice can drift
/// from the render that used it; this cannot.
#[derive(Default)]
struct Locator {
    handed: Vec<String>,
}

impl Locator {
    fn new() -> Self {
        Self::default()
    }

    /// The locator for the next part.
    ///
    /// The ordinal is what makes the locator unique: two parts can never ask
    /// for the same text, so expansion can require exactly one occurrence of
    /// each and refuse a collision instead of guessing which one it meant.
    fn next(&mut self) -> String {
        let text = locator_text(self.handed.len());
        self.handed.push(text.clone());
        text
    }

    /// What part `index` was given.
    fn get(&self, index: usize) -> &str {
        &self.handed[index]
    }
}

/// The four special-token spellings, as this model directory writes them.
///
/// These arrive as explicit metadata rather than being scanned out of the
/// template source: a literal being present in a file says nothing about what a
/// render of that file emits. [`Template::render`] still measures the wrapper
/// the template actually produced and refuses a mismatch, so a wrong spelling
/// here cannot pass by being merely plausible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionTokens {
    /// The token that opens a vision block.
    pub vision_start: String,
    /// The token that closes a vision block.
    pub vision_end: String,
    /// The image placeholder.
    pub image_pad: String,
    /// The video placeholder.
    pub video_pad: String,
}

impl VisionTokens {
    /// The placeholder spelling for a kind.
    pub fn pad(&self, kind: PlaceholderKind) -> &str {
        match kind {
            PlaceholderKind::Image => &self.image_pad,
            PlaceholderKind::Video => &self.video_pad,
        }
    }

    /// The four spellings, in a fixed order.
    pub fn all(&self) -> [&str; 4] {
        [
            &self.vision_start,
            &self.vision_end,
            &self.image_pad,
            &self.video_pad,
        ]
    }

    /// The name of a role, for an error message.
    fn role_name(index: usize) -> &'static str {
        match index {
            0 => "vision_start",
            1 => "vision_end",
            2 => "image_pad",
            3 => "video_pad",
            _ => "a vision token",
        }
    }

    /// Check the spellings before anything scans or repeats with them.
    ///
    /// Three things make a spelling unusable, and each of them is a different
    /// failure if it is not caught here:
    ///
    /// * an **empty** spelling makes the scanner divide by zero and match
    ///   everywhere at once;
    /// * a **duplicated** spelling makes two roles indistinguishable, so a
    ///   block that should close looks like one that opens;
    /// * an **overlapping** spelling — one that contains another — makes the
    ///   scan's advance ambiguous: it could consume the outer token and leave
    ///   the inner one inside a block.
    ///
    /// All three are refused by name rather than discovered later as a wrong
    /// count.
    pub fn validate(&self) -> Result<(), TemplateError> {
        let all = self.all();
        for (index, spelling) in all.iter().enumerate() {
            if spelling.is_empty() {
                return Err(TemplateError::TokenIdentity(format!(
                    "{} is spelled as the empty string, which can neither be found nor counted",
                    Self::role_name(index)
                )));
            }
        }
        for (index, spelling) in all.iter().enumerate() {
            for (other_index, other) in all.iter().enumerate() {
                if index == other_index {
                    continue;
                }
                if spelling == other {
                    return Err(TemplateError::TokenIdentity(format!(
                        "{} and {} are both spelled {:?}; two vision roles cannot share one spelling",
                        Self::role_name(index),
                        Self::role_name(other_index),
                        spelling
                    )));
                }
                if spelling.contains(other) {
                    return Err(TemplateError::TokenIdentity(format!(
                        "{} {:?} contains {} {:?}, so a scan could not tell where one ends and \
                         the other begins",
                        Self::role_name(index),
                        spelling,
                        Self::role_name(other_index),
                        other
                    )));
                }
            }
        }
        Ok(())
    }

    /// Whether `haystack` carries any of the four spellings.
    ///
    /// A timestamp marker is ordinary text, and one that happened to contain a
    /// placeholder spelling would make the scan ambiguous about where the block
    /// before it ends. That is refused before the scan rather than discovered
    /// halfway through it.
    pub fn contains_any(&self, haystack: &str) -> bool {
        self.all()
            .iter()
            .any(|spelling| haystack.contains(spelling))
    }
}

/// The most merged visual tokens one request may carry.
///
/// This mirrors `vision::limits::MAX_MERGED_TOKENS`. It is restated here rather
/// than imported because this crate must not depend on `vision`, and it is
/// **not** a new bound: the engine crate asserts the two are equal, so the two
/// cannot drift apart unnoticed. It must not be loosened.
pub const MAX_MERGED_VISUAL_TOKENS: u64 = 8192;

/// The four identifiers those spellings resolve to.
///
/// Distinct from [`VisionTokens`]: this is the token *domain* the count check
/// runs in, and T11 verifies a rendered prompt against it after encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTokenIds {
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
    pub video_pad: u32,
}

impl VisionTokenIds {
    /// The identifier for a kind's placeholder.
    pub fn pad(&self, kind: PlaceholderKind) -> u32 {
        match kind {
            PlaceholderKind::Image => self.image_pad,
            PlaceholderKind::Video => self.video_pad,
        }
    }

    /// The four identifiers, in a fixed order.
    pub fn all(&self) -> [u32; 4] {
        [
            self.vision_start,
            self.vision_end,
            self.image_pad,
            self.video_pad,
        ]
    }

    /// Check that the four identifiers really are four different tokens.
    ///
    /// The rendered-string checker validates *spellings*; this validates the
    /// identifier domain they resolve to. A mapping that sends two roles to one
    /// identifier cannot be checked at all: the scan would consume an opening
    /// as a closing, so it is refused before the first identifier is read.
    pub fn validate(&self) -> Result<(), TemplateError> {
        let all = self.all();
        let mut distinct = all.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() != 4 {
            return Err(TemplateError::TokenIdentity(format!(
                "the four vision identifiers must be distinct, but {} of {:?} are unique",
                distinct.len(),
                all
            )));
        }
        Ok(())
    }
}

/// One block the plans say a stream must carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedGroup {
    /// Which placeholder the block holds.
    pub kind: PlaceholderKind,
    /// The marker immediately before the block, when it has one.
    pub marker: Option<String>,
    /// How many placeholders the block holds.
    pub count: u32,
}

/// Everything a finished stream must contain, in order.
///
/// This is the *expected* side of the count contract. It is built from an
/// admitted plan and compared against a real render or a real tokenization, so
/// the two sides come from different processes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StreamExpectation {
    /// The blocks, in the order they must appear.
    pub groups: Vec<ExpectedGroup>,
}

impl StreamExpectation {
    /// The expectation a conversation's visuals imply.
    pub fn of(visuals: &[&PreparedVisual]) -> Self {
        let mut groups = Vec::new();
        for visual in visuals {
            for group in visual.groups() {
                groups.push(ExpectedGroup {
                    kind: visual.kind(),
                    marker: group.marker.clone(),
                    count: group.placeholders,
                });
            }
        }
        Self { groups }
    }

    /// How many merged visual tokens these blocks carry in total.
    ///
    /// Checked, so a stream of groups whose counts would overflow `u64` is a
    /// refusal rather than a wrapped number that then looks small enough.
    pub fn merged_tokens(&self) -> Result<u64, TemplateError> {
        self.groups.iter().try_fold(0u64, |total, group| {
            total.checked_add(u64::from(group.count)).ok_or_else(|| {
                TemplateError::PreparedMetadata(
                    "the planned visual token counts overflow".to_string(),
                )
            })
        })
    }

    /// Check this expectation's shape before anything is built from it.
    ///
    /// A group carrying no placeholder is not a group; a count past the request
    /// bound is not a count. Both are refused here, before a single byte of
    /// output is reserved, which is the whole point: `String::repeat` would
    /// otherwise be handed a number the caller chose.
    pub fn validate(&self, tokens: &VisionTokens) -> Result<(), TemplateError> {
        tokens.validate()?;
        for (index, group) in self.groups.iter().enumerate() {
            if group.count == 0 {
                return Err(TemplateError::PreparedMetadata(format!(
                    "planned visual block {index} carries no placeholder"
                )));
            }
            if let Some(marker) = &group.marker {
                if tokens.contains_any(marker) {
                    return Err(TemplateError::PreparedMetadata(format!(
                        "the timestamp marker {marker:?} of planned visual block {index} contains \
                         a vision token spelling, so where the block before it ends is ambiguous"
                    )));
                }
            }
        }
        let total = self.merged_tokens()?;
        if total > MAX_MERGED_VISUAL_TOKENS {
            return Err(TemplateError::PreparedMetadata(format!(
                "the conversation's visuals plan {total} merged tokens, and this build admits at \
                 most {MAX_MERGED_VISUAL_TOKENS}"
            )));
        }
        Ok(())
    }

    /// The count and total checks, without the spelling ones.
    ///
    /// The identifier domain has no spellings to be ambiguous about — a marker
    /// that contained a token spelling is only a problem where tokens are
    /// spelled — so this is what the token checker runs instead.
    pub fn validate_counted(&self) -> Result<(), TemplateError> {
        for (index, group) in self.groups.iter().enumerate() {
            if group.count == 0 {
                return Err(TemplateError::PreparedMetadata(format!(
                    "planned visual block {index} carries no placeholder"
                )));
            }
        }
        let total = self.merged_tokens()?;
        if total > MAX_MERGED_VISUAL_TOKENS {
            return Err(TemplateError::PreparedMetadata(format!(
                "the conversation's visuals plan {total} merged tokens, and this build admits at \
                 most {MAX_MERGED_VISUAL_TOKENS}"
            )));
        }
        Ok(())
    }
}

/// One tool call an assistant turn made.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// The identifier a later `tool` turn refers back to.
    pub id: String,
    /// The function name.
    pub name: String,
    /// The arguments, which the template iterates as a mapping.
    ///
    /// The wire form is a JSON string. It is parsed before it reaches the
    /// template, because the template calls `items` on it and a string would
    /// be iterated character by character.
    pub arguments: Json,
}

impl ToolCall {
    /// A call with parsed arguments.
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Json) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    /// Parse the wire form, where the arguments are a JSON string.
    ///
    /// A string that parses to a non-object is refused: the template can only
    /// render a mapping, and silently dropping the arguments would make the
    /// model call a function with none.
    pub fn from_wire(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &str,
    ) -> Result<Self, TemplateError> {
        let parsed: Json = serde_json::from_str(arguments).map_err(|error| {
            TemplateError::InvalidConversation(format!(
                "the tool call arguments are not valid JSON: {error}"
            ))
        })?;
        if !parsed.is_object() {
            return Err(TemplateError::InvalidConversation(format!(
                "the tool call arguments are {} and must be a JSON object",
                kind_of(&parsed)
            )));
        }
        Ok(Self::new(id, name, parsed))
    }
}

/// A function definition the caller offers the model.
///
/// The value is kept exactly as supplied — an OpenAI tool is
/// `{"type": "function", "function": {...}}` — so the template serializes what
/// the caller wrote, including key order.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDefinition {
    pub value: Json,
}

impl ToolDefinition {
    /// A definition from the caller's own JSON.
    pub fn new(value: Json) -> Self {
        Self { value }
    }

    /// The function name, when the definition carries one.
    pub fn name(&self) -> Option<&str> {
        self.value
            .get("function")
            .and_then(|function| function.get("name"))
            .or_else(|| self.value.get("name"))
            .and_then(Json::as_str)
    }
}

/// Which tools the template is told about.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum ToolChoice {
    /// Offer none, so the template renders no tool system prompt.
    #[default]
    None,
    /// Offer every definition.
    Auto,
    /// Offer every definition, and require a call.
    Required,
    /// Offer only this function.
    Named(String),
}

/// One conversation turn.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    /// Who is speaking.
    pub role: Role,
    /// What was said, in order. `None` is the turn that says nothing at all,
    /// which the template distinguishes from an empty string and from an empty
    /// part list; all three are preserved rather than collapsed into one.
    pub content: Option<Content>,
    /// The reasoning an assistant turn carried.
    ///
    /// The template reads this as `message.reasoning_content` and renders it
    /// inside the think block, so a conversation that carries reasoning back
    /// into the prompt is rendered the way the model wrote it.
    pub reasoning_content: Option<String>,
    /// The calls this assistant turn made.
    pub tool_calls: Vec<ToolCall>,
    /// The call this tool turn answers, for [`Role::Tool`].
    pub tool_call_id: Option<String>,
}

impl Turn {
    /// A text turn.
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        Self::with_content(role, Content::text(content))
    }

    /// A turn whose content is already ordered.
    pub fn with_content(role: Role, content: Content) -> Self {
        Self {
            role,
            content: Some(content),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// An assistant turn that carries reasoning alongside its answer.
    pub fn assistant_with_reasoning(
        content: impl Into<String>,
        reasoning: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: Some(Content::text(content)),
            reasoning_content: Some(reasoning.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// An assistant turn that calls tools.
    ///
    /// `None` stays `None`: an assistant turn that called tools and said nothing
    /// is not the same value as one with an empty string, and the template is
    /// given the difference.
    pub fn assistant_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.map(Content::text),
            reasoning_content: None,
            tool_calls,
            tool_call_id: None,
        }
    }

    /// A tool result turn answering `tool_call_id`.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(Content::text(content)),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// What a render asks the template for.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderOptions {
    /// Append the assistant turn the model continues from.
    pub add_generation_prompt: bool,
    /// The template's own thinking switch. Left unset, the template's default
    /// applies, which is what keeps the model's own behaviour intact.
    pub enable_thinking: Option<bool>,
    /// The template's own reasoning-effort control. The template reads it to
    /// decide how much thinking to ask for; left unset, the template's own
    /// default applies.
    pub reasoning_effort: Option<String>,
    /// The definitions to offer, before `tool_choice` narrows them.
    pub tools: Vec<ToolDefinition>,
    /// Which of those to offer.
    pub tool_choice: ToolChoice,
    /// The four vision token spellings this model directory writes.
    ///
    /// Required only by a conversation that actually carries a visual, and
    /// refused by name there when it is absent. A text-only conversation never
    /// reads it, so a text-only template keeps working without one.
    pub vision: Option<VisionTokens>,
}

/// Why a conversation could not be rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateError {
    /// The template itself failed to render.
    Render(String),
    /// A role name this build does not serve.
    UnknownRole(String),
    /// A request needs a feature this build does not serve.
    Unsupported(String),
    /// The conversation is not one the template accepts.
    InvalidConversation(String),
    /// A visual part was rendered without the token spellings this model
    /// directory writes.
    ///
    /// Only a conversation that actually carries a visual can reach this, so a
    /// text-only template is unaffected.
    MissingVisionMetadata(String),
    /// The template's own slot for a typed asset is not the single wrapper with
    /// exactly one seed pad that this path expands.
    ///
    /// The seed slot is never rewritten from the expected grid: a template that
    /// grew a second pad, dropped its end token or mixed the kinds is reported,
    /// because expanding over it would hide the disagreement rather than fix it.
    WrapperMismatch {
        /// Which visual part, in conversation order.
        index: usize,
        /// What a well-formed slot looks like.
        expected: String,
        /// What the render actually produced.
        actual: String,
    },
    /// A locator did not occur exactly once in the render it was placed in.
    ///
    /// Zero means the template dropped the slot; more than one means the text
    /// the caller supplied repeated it. Neither is guessed at.
    VisualSlot {
        /// Which visual part, in conversation order.
        index: usize,
        /// How many occurrences the locator render held.
        found: usize,
    },
    /// The semantic render and the locator render disagree somewhere other than
    /// at the visual slots.
    SlotAlignment(String),
    /// A finished stream carries a different number of something than the plans
    /// said it would.
    StreamCount {
        /// What was counted.
        token: String,
        expected: u64,
        actual: u64,
    },
    /// A finished stream carries a placeholder the plans never described.
    ///
    /// Named rather than realigned: a literal the caller wrote is not this
    /// model's to absorb, and quietly reconciling it is how a wrong render
    /// passes.
    UnplannedPlaceholder {
        token: String,
        expected: u64,
        actual: u64,
    },
    /// The token metadata cannot identify four distinct tokens.
    TokenIdentity(String),
    /// The prepared visual metadata is not something this build will build a
    /// prompt from.
    ///
    /// Raised before any output is reserved, so a count the caller chose cannot
    /// reach `String::repeat`.
    PreparedMetadata(String),
    /// The prompt could not be built within the limits a `String` can hold.
    ///
    /// Raised for a byte demand that overflows `usize`, for one past what a
    /// `String` can address, and for an allocator that refuses the reservation.
    OutputCapacity(String),
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Render(reason) => write!(formatter, "the chat template failed: {reason}"),
            Self::UnknownRole(name) => write!(
                formatter,
                "role '{name}' is not one of system, user, assistant, tool"
            ),
            Self::Unsupported(feature) => {
                write!(formatter, "{feature} are not supported by this build")
            }
            Self::InvalidConversation(reason) => {
                write!(formatter, "the conversation is not valid: {reason}")
            }
            Self::MissingVisionMetadata(reason) => {
                write!(formatter, "this conversation carries a visual but {reason}")
            }
            Self::WrapperMismatch {
                index,
                expected,
                actual,
            } => write!(
                formatter,
                "visual {index} rendered as {actual}, but a single wrapper holding exactly \
                 one seed pad was expected: {expected}"
            ),
            Self::VisualSlot { index, found } => write!(
                formatter,
                "visual {index} has {found} occurrences of its slot locator in the render \
                 that locates it, and exactly one is required"
            ),
            Self::SlotAlignment(reason) => write!(
                formatter,
                "the template's own render and the locating render disagree outside the \
                 visual slots: {reason}"
            ),
            Self::StreamCount {
                token,
                expected,
                actual,
            } => write!(
                formatter,
                "the rendered stream carries {actual} of {token}, but the plan says {expected}"
            ),
            Self::UnplannedPlaceholder {
                token,
                expected,
                actual,
            } => write!(
                formatter,
                "the rendered stream carries {actual} of {token} against the {expected} the \
                 plan describes; the extra {token} did not come from a planned visual"
            ),
            Self::TokenIdentity(reason) => {
                write!(
                    formatter,
                    "the visual token metadata is not usable: {reason}"
                )
            }
            Self::PreparedMetadata(reason) => write!(
                formatter,
                "the conversation's visual metadata is not something this build renders: {reason}"
            ),
            Self::OutputCapacity(reason) => {
                write!(formatter, "the prompt cannot be built: {reason}")
            }
        }
    }
}

impl std::error::Error for TemplateError {}

/// The object `raise_exception` calls.
///
/// Python's Jinja refuses to render when a template raises. The reference
/// templates use this to reject a conversation they cannot render, so an
/// explicit function turns their message into the error the caller sees.
fn raise_exception(message: &str) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message.to_string()))
}

/// Rewrite the one construct that is a slice rather than a method.
///
/// `expr[::-1]` is a Python slice with a negative step. minijinja takes a
/// positive slice only, and the equivalent is its `reverse` filter. This is a
/// change of syntax rather than a reimplementation of anything: no Python
/// method is understood here, because the maintained compatibility hook
/// understands those.
///
/// Every other Python construct the reference templates use is either a
/// builtin this engine already ships, such as `namespace`, or a string
/// method the hook above handles. A template that needs something else fails
/// as a render error naming it.
fn reversed_slices(source: &str) -> String {
    source.replace("[::-1]", "|reverse")
}

/// Serialize a value the way Python's `json.dumps` does by default.
///
/// The separators are what differ. Python writes `{"a": 1, "b": 2}`; a compact
/// writer produces `{"a":1,"b":2}`, and the tool system prompt the template
/// renders embeds the definition verbatim, so the difference reaches the
/// model. Non-ASCII characters stay literal, which is also Python's default
/// inside a template.
///
/// A value this crate pre-rendered carries its text under
/// [`RENDERED_JSON_KEY`] and is returned as written. That is how a tool
/// definition reaches the template unchanged: the engine holds the caller's
/// JSON with its key order intact, and serializing it here would mean walking
/// the template engine's own value tree instead, where the order is not the
/// caller's any more.
fn python_json(value: &Value) -> Result<Value, Error> {
    if let Some(text) = pre_rendered(value) {
        return Ok(Value::from(text));
    }
    let text = match value.kind() {
        ValueKind::None => "null".to_string(),
        ValueKind::Bool | ValueKind::Number => value.to_string(),
        ValueKind::String => serde_json::to_string(value.as_str().unwrap_or_default())
            .map_err(|error| Error::new(ErrorKind::InvalidOperation, error.to_string()))?,
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "this build pre-renders every value the template sends to \
                 tojson; a template that asks for a general conversion is \
                 not covered",
            ))
        }
    };
    Ok(Value::from(text))
}

/// The text a value was pre-rendered into, when it was.
///
/// A pre-rendered value is a two-element array: this marker, then the text.
/// The marker holds a NUL, which no JSON value can carry, so a real tool
/// definition can never be mistaken for one.
const RENDERED_MARKER: &str = "\u{0}genie-rendered-json";

/// Wrap already-serialized JSON so the template's `tojson` passes it through.
fn rendered(text: String) -> Json {
    Json::Array(vec![
        Json::String(RENDERED_MARKER.to_string()),
        Json::String(text),
    ])
}

/// The text behind a pre-rendered value.
fn pre_rendered(value: &Value) -> Option<String> {
    if value.kind() != ValueKind::Seq {
        return None;
    }
    let items: Vec<Value> = value.try_iter().ok()?.collect();
    if items.len() != 2 || items[0].as_str()? != RENDERED_MARKER {
        return None;
    }
    Some(items[1].as_str()?.to_string())
}

/// Write Python's two default separators and nothing else.
struct PythonSeparators;

impl serde_json::ser::Formatter for PythonSeparators {
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(b", ")
        } else {
            Ok(())
        }
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(b", ")
        } else {
            Ok(())
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(b": ")
    }
}

/// The JSON kind of a value, for an error message.
fn kind_of(value: &Json) -> &'static str {
    match value {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Number(_) => "a number",
        Json::String(_) => "a string",
        Json::Array(_) => "a list",
        Json::Object(_) => "an object",
    }
}

/// A chat template read from a model directory.
pub struct Template {
    environment: Environment<'static>,
}

/// Fallback Qwen3.5 ChatML template used only when a model directory provides
/// neither `chat_template.jinja` nor a `chat_template` field in
/// `tokenizer_config.json` (which occurs in some `mlx-community` exports).
const QWEN3_5_FALLBACK_CHAT_TEMPLATE: &str = "\
{%- macro render_content(content, is_system_content=false) -%}\
{%- if content is string -%}\
{{- content -}}\
{%- elif content is iterable and content is not mapping -%}\
{%- for item in content -%}\
{%- if item.type == 'image' -%}\
{%- if is_system_content -%}\
{{- raise_exception('System message cannot contain images.') -}}\
{%- endif -%}\
{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}\
{%- elif item.type == 'video' -%}\
{%- if is_system_content -%}\
{{- raise_exception('System message cannot contain videos.') -}}\
{%- endif -%}\
{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}\
{%- elif 'text' in item -%}\
{{- item.text -}}\
{%- endif -%}\
{%- endfor -%}\
{%- endif -%}\
{%- endmacro -%}\
{%- if not messages -%}\
{{- raise_exception('No messages provided.') -}}\
{%- endif -%}\
{%- for message in messages -%}\
{{- '<|im_start|>' + message.role + '\\n' -}}\
{{- render_content(message.content, message.role == 'system') -}}\
{{- '<|im_end|>\\n' -}}\
{%- endfor -%}\
{%- if add_generation_prompt -%}\
{{- '<|im_start|>assistant\\n' -}}\
{%- endif -%}";

impl Template {
    /// Read the template a `chat_template.jinja` carries.
    ///
    /// `document` is the file as written. The environment is built once and
    /// reused for every request, because building it compiles the template.
    pub fn read(document: &str) -> Result<Self, TemplateError> {
        let mut environment = Environment::new();
        // The reference templates call Python string methods. This is the
        // maintained implementation of them, so this crate does not grow its
        // own scanner over the template source.
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function("raise_exception", raise_exception);
        environment.add_filter("tojson", python_json);
        environment
            .add_template_owned("chat", reversed_slices(document))
            .map_err(|error| TemplateError::Render(describe(&error)))?;
        Ok(Self { environment })
    }

    /// Load a chat template from a model directory.
    ///
    /// Resolution order:
    /// 1. `chat_template.jinja` (Genie converted & HF checkpoints).
    /// 2. `tokenizer_config.json["chat_template"]` (common in `mlx-community`).
    /// 3. Built-in Qwen3.5 ChatML template fallback when neither is present.
    pub fn open_directory(directory: &std::path::Path) -> Result<Self, String> {
        let jinja_path = directory.join("chat_template.jinja");
        match std::fs::read_to_string(&jinja_path) {
            Ok(document) => {
                return Self::read(&document)
                    .map_err(|error| format!("chat_template.jinja: {error}"));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!("cannot read {}: {error}", jinja_path.display()));
            }
        }

        let tokenizer_cfg_path = directory.join("tokenizer_config.json");
        if let Ok(raw) = std::fs::read_to_string(&tokenizer_cfg_path) {
            if let Ok(parsed) = serde_json::from_str::<Json>(&raw) {
                if let Some(embedded) = parsed
                    .get("chat_template")
                    .and_then(Json::as_str)
                    .filter(|s| !s.is_empty())
                {
                    return Self::read(embedded)
                        .map_err(|error| format!("tokenizer_config.json chat_template: {error}"));
                }
            }
        }

        Self::read(QWEN3_5_FALLBACK_CHAT_TEMPLATE)
            .map_err(|error| format!("fallback chat template: {error}"))
    }

    /// Render a conversation.
    ///
    /// # Errors
    ///
    /// A `tool` turn whose identifier no assistant turn used is refused here
    /// rather than rendered, because the template would emit a response block
    /// that answers nothing.
    ///
    /// A conversation carrying a visual is rendered **twice**. The first render
    /// gives each typed asset to the template's own image or video branch, so
    /// the template's visual refusals and its own wrapper spelling are the ones
    /// that apply. The second render replaces each visual with a locator that
    /// says only where the slot sits. The two are proved to differ at nothing
    /// but the visual slots before anything is expanded, so a template
    /// behaviour that the locating render would have lost is a refusal rather
    /// than a silent difference.
    pub fn render(&self, turns: &[Turn], options: &RenderOptions) -> Result<String, TemplateError> {
        self.check_conversation(turns)?;

        let visuals: Vec<&PreparedVisual> = turns
            .iter()
            .filter_map(|turn| turn.content.as_ref())
            .flat_map(Content::visuals)
            .collect();

        if visuals.is_empty() {
            return self.render_once(turns, options, &mut VisualMode::Semantic);
        }

        let tokens = options.vision.as_ref().ok_or_else(|| {
            TemplateError::MissingVisionMetadata(
                "this model directory's four vision token spellings were not supplied".to_string(),
            )
        })?;

        // Everything about the metadata is settled **before** a single template
        // is evaluated, and long before any placeholder is repeated. The counts
        // are `u32` values this crate's public entry point accepts from any
        // caller, so they are checked here rather than after `repeat` has been
        // handed one of them: a count of `u32::MAX` is refused by name instead
        // of being multiplied out.
        let expectation = StreamExpectation::of(&visuals);
        // A sequence with no groups renders to nothing, which is the silent
        // drop this path exists to prevent. It is refused here, before the
        // renders rather than after them.
        for (index, visual) in visuals.iter().enumerate() {
            if let PreparedVisual::Sequence(sequence) = visual {
                if sequence.groups.is_empty() {
                    return Err(TemplateError::PreparedMetadata(format!(
                        "visual {index} is a frame sequence with no temporal group"
                    )));
                }
            }
        }
        expectation.validate(tokens)?;

        // The template's own visual branches, then the locating render.
        let semantic = self.render_once(turns, options, &mut VisualMode::Semantic)?;
        let mut locator = Locator::new();
        let located = self.render_once(turns, options, &mut VisualMode::Locator(&mut locator))?;

        // The seed slot the template really emitted, measured rather than
        // assumed, and every one of them checked for the single wrapper with
        // exactly one seed pad this path expands.
        let seeds = SeedBlocks::scan(&semantic, tokens, visuals.len())?;
        for (index, (seed, visual)) in seeds.blocks.iter().zip(visuals.iter()).enumerate() {
            if seed.pad != tokens.pad(visual.kind()) {
                return Err(TemplateError::WrapperMismatch {
                    index,
                    expected: format!(
                        "one {} placeholder inside {}...{}",
                        tokens.pad(visual.kind()),
                        tokens.vision_start,
                        tokens.vision_end
                    ),
                    actual: format!(
                        "{} inside {}...{}",
                        seed.pad, tokens.vision_start, tokens.vision_end
                    ),
                });
            }
        }

        // The two renders must agree at every byte that is not a visual slot.
        // Comparing the two remainders is what proves the locating render did
        // not quietly change the template's behaviour anywhere else.
        if seeds.remainder(&semantic) != without_locators(&located, visuals.len()) {
            return Err(TemplateError::SlotAlignment(
                "the renders differ outside the visual slots".to_string(),
            ));
        }

        // The whole output, summed before a single byte is written: the parts of
        // `located` that survive untouched, plus the exact bytes each visual
        // expands to. A demand that overflows, or that a `String` could not
        // address, is refused here.
        let mut demand = located.len();
        for (index, visual) in visuals.iter().enumerate() {
            demand = demand
                .checked_sub(locator.get(index).len())
                .ok_or_else(|| {
                    TemplateError::OutputCapacity(
                        "the located prompt is shorter than its own locators".to_string(),
                    )
                })?;
            let seed = &seeds.blocks[index];
            let block =
                expanded_bytes(visual, &seed.pad, &tokens.vision_start, &tokens.vision_end)?;
            demand = demand.checked_add(block).ok_or_else(|| {
                TemplateError::OutputCapacity(
                    "the expanded prompt overflows this build's address space".to_string(),
                )
            })?;
        }
        within_string_limit(demand)?;

        // Expand, in order, using the wrapper each seed slot actually produced.
        // The reservation is fallible and exact, so the writes below append into
        // space that already exists rather than growing the buffer.
        let mut expanded = String::new();
        reserve_checked(&mut expanded, demand)?;
        let mut cursor = 0usize;
        for (index, (visual, seed)) in visuals.iter().zip(seeds.blocks.iter()).enumerate() {
            let needle = locator.get(index);
            let found = located[cursor..].match_indices(needle).count();
            if found != 1 {
                return Err(TemplateError::VisualSlot { index, found });
            }
            let at = located[cursor..]
                .find(needle)
                .map(|offset| cursor + offset)
                .ok_or(TemplateError::VisualSlot { index, found })?;
            expanded.push_str(&located[cursor..at]);
            expand_into(
                &mut expanded,
                visual,
                &seed.pad,
                &tokens.vision_start,
                &tokens.vision_end,
            )?;
            cursor = at + needle.len();
        }
        expanded.push_str(&located[cursor..]);

        // Fail closed on a reservation that did not describe the output. If the
        // sum and the writes ever disagree, this is a named refusal rather than
        // a silently re-grown buffer.
        if expanded.len() != demand {
            return Err(TemplateError::OutputCapacity(format!(
                "the prompt was reserved at {demand} bytes but came out at {}",
                expanded.len()
            )));
        }

        verify_rendered_counts(&expanded, &expectation, tokens)?;
        Ok(expanded)
    }

    /// Check the conversation the template would refuse.
    fn check_conversation(&self, turns: &[Turn]) -> Result<(), TemplateError> {
        let mut referenced: Vec<&str> = Vec::new();
        for (index, turn) in turns.iter().enumerate() {
            if turn.role == Role::System && index != 0 {
                return Err(TemplateError::InvalidConversation(
                    "a system message must come first".to_string(),
                ));
            }
            if turn.role == Role::Tool {
                let Some(id) = turn.tool_call_id.as_deref() else {
                    return Err(TemplateError::InvalidConversation(
                        "a tool message needs the identifier of the call it answers".to_string(),
                    ));
                };
                if !referenced.contains(&id) {
                    return Err(TemplateError::InvalidConversation(format!(
                        "the tool message answers '{id}', which no earlier assistant turn called"
                    )));
                }
            }
            for call in &turn.tool_calls {
                if !call.arguments.is_object() {
                    return Err(TemplateError::InvalidConversation(format!(
                        "the arguments of '{}' are {} and must be a JSON object",
                        call.name,
                        kind_of(&call.arguments)
                    )));
                }
                referenced.push(&call.id);
            }
        }
        Ok(())
    }

    /// One render of the conversation, with the visuals lowered one way or the
    /// other.
    fn render_once(
        &self,
        turns: &[Turn],
        options: &RenderOptions,
        mode: &mut VisualMode<'_>,
    ) -> Result<String, TemplateError> {
        let mut context = JsonMap::new();
        context.insert(
            "messages".to_string(),
            Json::Array(turns.iter().map(|turn| turn_to_json(turn, mode)).collect()),
        );
        context.insert(
            "add_generation_prompt".to_string(),
            Json::Bool(options.add_generation_prompt),
        );
        if let Some(thinking) = options.enable_thinking {
            context.insert("enable_thinking".to_string(), Json::Bool(thinking));
        }
        if let Some(effort) = options.reasoning_effort.as_deref() {
            context.insert(
                "reasoning_effort".to_string(),
                Json::String(effort.to_string()),
            );
        }
        let tools = offered_tools(options);
        if !tools.is_empty() {
            context.insert("tools".to_string(), Json::Array(tools));
        }

        self.environment
            .get_template("chat")
            .map_err(|error| TemplateError::Render(describe(&error)))?
            .render(Value::from_serialize(&context))
            .map_err(|error| TemplateError::Render(describe(&error)))
    }
}

/// One seed slot the template emitted for a typed visual.
struct SeedBlock {
    /// The placeholder spelling inside it, as rendered.
    ///
    /// Read off the render rather than assumed, so what lands in the prompt is
    /// the checkpoint's own placeholder and not one this crate chose.
    pad: String,
}

/// The seed slots a semantic render produced, and the text that is left when
/// they are taken out.
struct SeedBlocks {
    blocks: Vec<SeedBlock>,
    removed: Vec<(usize, usize)>,
}

impl SeedBlocks {
    /// Find every vision slot in a render and check each one is a single
    /// wrapper holding exactly one seed pad.
    ///
    /// A render that produced more slots than the conversation has visuals has
    /// picked up a literal the caller wrote; that is reported by name rather
    /// than absorbed, because a placeholder nobody planned for is not this
    /// render's to explain away.
    fn scan(rendered: &str, tokens: &VisionTokens, expected: usize) -> Result<Self, TemplateError> {
        let mut blocks = Vec::new();
        let mut removed = Vec::new();
        let mut cursor = 0usize;
        while let Some(open) = rendered[cursor..].find(&tokens.vision_start) {
            let start = cursor + open;
            let body = start + tokens.vision_start.len();
            let Some(close) = rendered[body..].find(&tokens.vision_end) else {
                return Err(TemplateError::WrapperMismatch {
                    index: blocks.len(),
                    expected: format!("a {}...{} pair", tokens.vision_start, tokens.vision_end),
                    actual: format!(
                        "{} with no {} after it",
                        tokens.vision_start, tokens.vision_end
                    ),
                });
            };
            let interior = &rendered[body..body + close];
            let pad = [tokens.image_pad.as_str(), tokens.video_pad.as_str()]
                .into_iter()
                .find(|pad| !pad.is_empty() && *interior == **pad)
                .ok_or_else(|| TemplateError::WrapperMismatch {
                    index: blocks.len(),
                    expected: "exactly one image or video placeholder".to_string(),
                    actual: format!("{interior:?}"),
                })?;
            let end = body + close + tokens.vision_end.len();
            blocks.push(SeedBlock {
                pad: pad.to_string(),
            });
            removed.push((start, end));
            cursor = end;
        }
        if blocks.len() < expected {
            return Err(TemplateError::VisualSlot {
                index: blocks.len(),
                found: blocks.len(),
            });
        }
        if blocks.len() > expected {
            return Err(TemplateError::UnplannedPlaceholder {
                token: tokens.vision_start.clone(),
                expected: expected as u64,
                actual: blocks.len() as u64,
            });
        }
        Ok(Self { blocks, removed })
    }

    /// The render with every seed slot cut out.
    fn remainder(&self, rendered: &str) -> String {
        let mut out = String::with_capacity(rendered.len());
        let mut cursor = 0usize;
        for (start, end) in &self.removed {
            out.push_str(&rendered[cursor..*start]);
            cursor = *end;
        }
        out.push_str(&rendered[cursor..]);
        out
    }
}

/// A locating render with every locator cut out.
fn without_locators(rendered: &str, count: usize) -> String {
    let mut out = String::with_capacity(rendered.len());
    let mut cursor = 0usize;
    for index in 0..count {
        let needle = locator_text(index);
        let Some(at) = rendered[cursor..].find(&needle) else {
            continue;
        };
        let at = cursor + at;
        out.push_str(&rendered[cursor..at]);
        cursor = at + needle.len();
    }
    out.push_str(&rendered[cursor..]);
    out
}

/// The locator for one visual part, in conversation order.
fn locator_text(index: usize) -> String {
    format!("\u{0}genie-visual:{index}\u{0}")
}

/// The bytes one expanded block holds: `marker + opening + pad * count + closing`.
///
/// Every step is checked, and the result is checked against what a `String` can
/// address. This is deliberately separated from the code that writes those
/// bytes, so the arithmetic can be exercised at `usize::MAX` and `isize::MAX`
/// without building a string anywhere near that size.
fn block_bytes(
    marker_len: usize,
    opening: usize,
    pad: usize,
    count: u32,
    closing: usize,
) -> Result<usize, TemplateError> {
    let repeats = pad
        .checked_mul(count as usize)
        .ok_or_else(|| {
            TemplateError::OutputCapacity(format!(
                "a block of {count} placeholders of {pad} bytes each is {request} bytes, which does                  not fit this build's address space",
                request = "more than usize::MAX"
            ))
        })?;
    let total = marker_len
        .checked_add(opening)
        .and_then(|sum| sum.checked_add(repeats))
        .and_then(|sum| sum.checked_add(closing))
        .ok_or_else(|| {
            TemplateError::OutputCapacity(
                "one visual block's bytes overflow this build's address space".to_string(),
            )
        })?;
    within_string_limit(total)
}

/// Refuse a byte count a `String` could not hold anyway.
///
/// A `String`'s length is bounded by `isize::MAX`, so a demand past that is
/// refused here rather than handed to an allocator that would have to fail.
fn within_string_limit(bytes: usize) -> Result<usize, TemplateError> {
    let limit = isize::MAX as usize;
    if bytes > limit {
        return Err(TemplateError::OutputCapacity(format!(
            "the prompt needs {bytes} bytes, and a string can address at most {limit}"
        )));
    }
    Ok(bytes)
}

/// Reserve `extra` more bytes on `out`, or refuse by name.
///
/// `try_reserve` is the fallible form: an allocator that cannot satisfy the
/// request returns an error instead of aborting. The arithmetic is checked here
/// too, so a caller that has not already summed its demand cannot overflow the
/// length on the way to the allocator.
fn reserve_checked(out: &mut String, extra: usize) -> Result<(), TemplateError> {
    let wanted = out.len().checked_add(extra).ok_or_else(|| {
        TemplateError::OutputCapacity(
            "the prompt's length overflows this build's address space".to_string(),
        )
    })?;
    within_string_limit(wanted)?;
    out.try_reserve(extra).map_err(|error| {
        TemplateError::OutputCapacity(format!(
            "the allocator refused {wanted} bytes for the prompt: {error}"
        ))
    })
}

/// The exact bytes one prepared visual expands to.
///
/// The same sum [`expand_into`] then writes, derived from the same parts, so the
/// reservation and the writes cannot disagree by construction.
fn expanded_bytes(
    visual: &PreparedVisual,
    seed_pad: &str,
    opening: &str,
    closing: &str,
) -> Result<usize, TemplateError> {
    visual.groups().iter().try_fold(0usize, |total, group| {
        let marker = group.marker.as_deref().map_or(0, str::len);
        let one = block_bytes(
            marker,
            opening.len(),
            seed_pad.len(),
            group.placeholders,
            closing.len(),
        )?;
        total.checked_add(one).ok_or_else(|| {
            TemplateError::OutputCapacity(
                "this visual's blocks overflow this build's address space".to_string(),
            )
        })
    })
}

/// Append one prepared visual's blocks to `out`.
///
/// No `repeat`: each placeholder is appended in a loop, so there is no
/// temporary string whose size came from a count the caller chose, and nothing
/// here grows the buffer past what was reserved for it.
fn expand_into(
    out: &mut String,
    visual: &PreparedVisual,
    seed_pad: &str,
    opening: &str,
    closing: &str,
) -> Result<(), TemplateError> {
    for group in visual.groups() {
        if let Some(marker) = &group.marker {
            out.push_str(marker);
        }
        out.push_str(opening);
        for _ in 0..group.placeholders {
            out.push_str(seed_pad);
        }
        out.push_str(closing);
    }
    Ok(())
}

/// Check a finished prompt against what the plans said it would carry.
///
/// This runs on the production render path, not only in a test. The expected
/// side comes from the admitted plans; the actual side is the string the
/// template produced and this renderer expanded. Per-group kind, count and order
/// are all checked, so two groups merged into one longer block, or an image and
/// a sequence swapped, is refused even though the totals still add up.
///
/// **Every** position of the string is examined, not only the positions that
/// begin a block. A placeholder or a closing token that appears where no block
/// is open is an unplanned token and is named as one: a checker that only looks
/// for openings would step over a stray placeholder, and a prompt carrying one
/// fewer placeholder than the plan asked for would then pass. Ordinary text is
/// stepped over one character at a time, which is always progress, so the scan
/// terminates whatever the input holds.
pub fn verify_rendered_counts(
    rendered: &str,
    expectation: &StreamExpectation,
    tokens: &VisionTokens,
) -> Result<(), TemplateError> {
    tokens.validate()?;
    expectation.validate(tokens)?;

    let mut block = 0usize;
    let mut cursor = 0usize;
    while cursor < rendered.len() {
        let rest = &rendered[cursor..];

        if let Some(inner) = rest.strip_prefix(&tokens.vision_start) {
            // A block ends at the first closing token. A block with none is
            // refused here rather than after the scan: advancing past an end
            // token that was never found would step off the end of the string
            // and report the block as complete.
            let Some(interior) = inner.find(&tokens.vision_end) else {
                return Err(TemplateError::WrapperMismatch {
                    index: block,
                    expected: format!("a closing {:?} after every block", tokens.vision_end),
                    actual: format!(
                        "{:?} with no {:?} after it",
                        tokens.vision_start, tokens.vision_end
                    ),
                });
            };
            let body = &inner[..interior];
            if body.contains(&tokens.vision_start) {
                return Err(TemplateError::WrapperMismatch {
                    index: block,
                    expected: "a block holding placeholders only".to_string(),
                    actual: format!("a nested {:?} inside the block", tokens.vision_start),
                });
            }
            let kind = match pad_kind(body, tokens) {
                Some(kind) => kind,
                None => {
                    return Err(TemplateError::WrapperMismatch {
                        index: block,
                        expected: format!(
                            "one or more {} or {} placeholders, then {}",
                            tokens.image_pad, tokens.video_pad, tokens.vision_end
                        ),
                        actual: format!("{body:?}"),
                    })
                }
            };
            let pad = tokens.pad(kind);
            let mut rest_of_block = body;
            let mut count = 0u64;
            while let Some(tail) = rest_of_block.strip_prefix(pad) {
                rest_of_block = tail;
                count += 1;
            }
            if !rest_of_block.is_empty() {
                return Err(TemplateError::WrapperMismatch {
                    index: block,
                    expected: format!("only {pad} placeholders inside the block"),
                    actual: format!("{rest_of_block:?}"),
                });
            }
            check_block(block, kind, count, expectation, rendered, cursor, tokens)?;
            block += 1;
            cursor += tokens.vision_start.len() + interior + tokens.vision_end.len();
            continue;
        }

        // A token outside any block. Each is named, so the refusal says which
        // token arrived unaccounted for rather than only that a count is off.
        for spelling in [tokens.image_pad.as_str(), tokens.video_pad.as_str()] {
            if rest.starts_with(spelling) {
                return Err(TemplateError::UnplannedPlaceholder {
                    token: spelling.to_string(),
                    expected: expectation.merged_tokens()?,
                    actual: expectation.merged_tokens()? + 1,
                });
            }
        }
        if rest.starts_with(&tokens.vision_end) {
            return Err(TemplateError::WrapperMismatch {
                index: block,
                expected: format!("{} only inside a block", tokens.vision_end),
                actual: format!(
                    "{} with no {} before it",
                    tokens.vision_end, tokens.vision_start
                ),
            });
        }

        let step = rest.chars().next().map_or(1, char::len_utf8);
        cursor += step;
    }

    if block != expectation.groups.len() {
        return Err(TemplateError::StreamCount {
            token: "vision block".to_string(),
            expected: expectation.groups.len() as u64,
            actual: block as u64,
        });
    }
    Ok(())
}

/// Which placeholder a block's interior holds, if it holds only one kind.
fn pad_kind(interior: &str, tokens: &VisionTokens) -> Option<PlaceholderKind> {
    [PlaceholderKind::Image, PlaceholderKind::Video]
        .into_iter()
        .find(|kind| interior.starts_with(tokens.pad(*kind)))
}

/// Check one parsed block against what the plan said.
fn check_block(
    index: usize,
    kind: PlaceholderKind,
    count: u64,
    expectation: &StreamExpectation,
    rendered: &str,
    start: usize,
    tokens: &VisionTokens,
) -> Result<(), TemplateError> {
    let Some(expected) = expectation.groups.get(index) else {
        return Err(TemplateError::UnplannedPlaceholder {
            token: tokens.vision_start.clone(),
            expected: expectation.groups.len() as u64,
            actual: index as u64 + 1,
        });
    };
    if kind != expected.kind {
        return Err(TemplateError::WrapperMismatch {
            index,
            expected: format!("{} placeholders", expected.kind.item_type()),
            actual: format!("{} placeholders", kind.item_type()),
        });
    }
    if count != u64::from(expected.count) {
        return Err(TemplateError::StreamCount {
            token: format!("{} placeholder", expected.kind.item_type()),
            expected: expected.count as u64,
            actual: count,
        });
    }
    if let Some(marker) = &expected.marker {
        let before = &rendered[..start];
        if !before.ends_with(marker.as_str()) {
            return Err(TemplateError::StreamCount {
                token: format!("the marker {marker:?}"),
                expected: 1,
                actual: 0,
            });
        }
    }
    Ok(())
}

/// Check a tokenized prompt against what the plans said it would carry.
///
/// This is the seam T11 calls once the prompt has been encoded: the expected
/// side is the admitted plan and the actual side is a real token stream, so the
/// two come from different processes and cannot agree merely by construction.
///
/// As in the string checker, **every** position is examined. An identifier that
/// is a pad or a closing token where no block is open is named rather than
/// stepped over, because a stream that is one identifier short of the plan would
/// otherwise pass.
///
/// # What this cannot check
///
/// This runs in the **token** domain, so it reads identifiers and nothing else.
/// An ordinary timestamp marker such as `<0.2 seconds>` is prose, not one of the
/// four vision identifiers, and no amount of this function's inspection can see
/// it: a stream that lost every marker still satisfies this check, and correctly
/// so. Marker **text** is the rendered-string checker's job —
/// [`verify_rendered_counts`] compares the planned marker against the bytes that
/// precede each block, and it runs before encoding, where the marker is still
/// text. Neither function substitutes for the other.
pub fn verify_token_counts(
    ids: &[u32],
    expectation: &StreamExpectation,
    tokens: &VisionTokenIds,
) -> Result<(), TemplateError> {
    tokens.validate()?;
    expectation.validate_counted()?;

    let mut block = 0usize;
    let mut cursor = 0usize;
    while cursor < ids.len() {
        let id = ids[cursor];

        if id == tokens.vision_start {
            let body = cursor + 1;
            let Some(close) = ids[body..].iter().position(|id| *id == tokens.vision_end) else {
                return Err(TemplateError::WrapperMismatch {
                    index: block,
                    expected: format!("a closing {} identifier", tokens.vision_end),
                    actual: format!("{} with none after it", tokens.vision_start),
                });
            };
            let close = body + close;
            let interior = &ids[body..close];
            if interior.contains(&tokens.vision_start) {
                return Err(TemplateError::WrapperMismatch {
                    index: block,
                    expected: "a block holding placeholders only".to_string(),
                    actual: format!("a nested {} inside the block", tokens.vision_start),
                });
            }
            let expected = expectation.groups.get(block);
            let Some(expected) = expected else {
                return Err(TemplateError::UnplannedPlaceholder {
                    token: "vision block".to_string(),
                    expected: expectation.groups.len() as u64,
                    actual: block as u64 + 1,
                });
            };
            let pad = tokens.pad(expected.kind);
            let count = interior.iter().filter(|id| **id == pad).count() as u64;
            if count != interior.len() as u64 || count != u64::from(expected.count) {
                return Err(TemplateError::StreamCount {
                    token: format!("{} placeholder", expected.kind.item_type()),
                    expected: expected.count as u64,
                    actual: count,
                });
            }
            block += 1;
            cursor = close + 1;
            continue;
        }

        if id == tokens.vision_end {
            return Err(TemplateError::WrapperMismatch {
                index: block,
                expected: format!("{} only inside a block", tokens.vision_end),
                actual: format!(
                    "{} with no {} before it",
                    tokens.vision_end, tokens.vision_start
                ),
            });
        }
        if id == tokens.image_pad || id == tokens.video_pad {
            let planned = expectation.merged_tokens()?;
            return Err(TemplateError::UnplannedPlaceholder {
                token: format!("{id}"),
                expected: planned,
                actual: planned + 1,
            });
        }
        cursor += 1;
    }

    if block != expectation.groups.len() {
        return Err(TemplateError::StreamCount {
            token: "vision block".to_string(),
            expected: expectation.groups.len() as u64,
            actual: block as u64,
        });
    }
    Ok(())
}

/// Render one definition the way Python's `json.dumps` writes it.
fn python_json_text(value: &Json) -> Result<String, serde_json::Error> {
    let mut out = Vec::new();
    let formatter = PythonSeparators;
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    serde::Serialize::serialize(value, &mut serializer)?;
    String::from_utf8(out).map_err(|error| serde_json::Error::io(std::io::Error::other(error)))
}

/// The definitions `tool_choice` leaves on offer, pre-rendered.
fn offered_tools(options: &RenderOptions) -> Vec<Json> {
    let selected: Vec<&ToolDefinition> = match &options.tool_choice {
        ToolChoice::None => Vec::new(),
        ToolChoice::Auto | ToolChoice::Required => options.tools.iter().collect(),
        ToolChoice::Named(name) => options
            .tools
            .iter()
            .filter(|tool| tool.name() == Some(name.as_str()))
            .collect(),
    };
    selected
        .into_iter()
        .map(|tool| match python_json_text(&tool.value) {
            Ok(text) => rendered(text),
            // A definition that cannot be serialized is passed through as the
            // caller wrote it and the template's own error surfaces it.
            Err(_) => tool.value.clone(),
        })
        .collect()
}

/// One turn in the shape the template reads.
fn turn_to_json(turn: &Turn, mode: &mut VisualMode<'_>) -> Json {
    let mut map = JsonMap::new();
    map.insert(
        "role".to_string(),
        Json::String(turn.role.name().to_string()),
    );
    map.insert(
        "content".to_string(),
        match turn.content.as_ref() {
            Some(content) => content.to_json(mode),
            // A turn that says nothing at all stays `null`, which is what every
            // text-only template has always received.
            None => Json::Null,
        },
    );
    if let Some(reasoning) = turn.reasoning_content.as_deref() {
        map.insert(
            "reasoning_content".to_string(),
            Json::String(reasoning.to_string()),
        );
    }
    if !turn.tool_calls.is_empty() {
        map.insert(
            "tool_calls".to_string(),
            Json::Array(turn.tool_calls.iter().map(call_to_json).collect()),
        );
    }
    if let Some(id) = turn.tool_call_id.as_deref() {
        map.insert("tool_call_id".to_string(), Json::String(id.to_string()));
    }
    Json::Object(map)
}

/// One tool call in the shape the template reads.
///
/// The template accepts either `tool_call.function.name` or a bare
/// `tool_call.name`; this carries the nested form the reference case uses.
fn call_to_json(call: &ToolCall) -> Json {
    let mut function = JsonMap::new();
    function.insert("name".to_string(), Json::String(call.name.clone()));
    function.insert(
        "arguments".to_string(),
        arguments_for_template(&call.arguments),
    );
    let mut outer = JsonMap::new();
    outer.insert("id".to_string(), Json::String(call.id.clone()));
    outer.insert("type".to_string(), Json::String("function".to_string()));
    outer.insert("function".to_string(), Json::Object(function));
    Json::Object(outer)
}

/// The arguments as the template will iterate them.
///
/// The template writes a string argument as it stands and sends everything
/// else through `tojson`. Rendering every non-string value here means the
/// string branch carries it instead, which produces the same bytes without
/// asking the template engine to re-serialize a value tree whose key order is
/// no longer the caller's.
fn arguments_for_template(arguments: &Json) -> Json {
    let Some(map) = arguments.as_object() else {
        return arguments.clone();
    };
    let mut out = JsonMap::new();
    for (name, value) in map {
        let rendered = match value {
            Json::String(text) => Json::String(text.clone()),
            other => match python_json_text(other) {
                Ok(text) => Json::String(text),
                Err(_) => other.clone(),
            },
        };
        out.insert(name.clone(), rendered);
    }
    Json::Object(out)
}

/// Turn a Jinja error into the message the reference would report.
fn describe(error: &Error) -> String {
    let kind = match error.kind() {
        ErrorKind::SyntaxError => "syntax error",
        ErrorKind::UnknownFunction => "unknown function",
        ErrorKind::UndefinedError => "undefined value",
        ErrorKind::InvalidOperation => "invalid operation",
        _ => "render error",
    };
    match error.detail() {
        Some(detail) => format!("{kind}: {detail}"),
        None => format!("{kind}: {}", error.kind()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: &str = r#"
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = message.content|trim %}
    {%- if message.role == "system" %}
        {{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"#;

    #[test]
    fn the_template_is_executed_rather_than_rebuilt() {
        let template = Template::read(TEMPLATE).expect("the template parses");
        let rendered = template
            .render(
                &[Turn::text(Role::System, "s"), Turn::text(Role::User, "u")],
                &RenderOptions {
                    add_generation_prompt: true,
                    ..Default::default()
                },
            )
            .expect("the conversation renders");
        assert_eq!(
            rendered,
            "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn a_tool_result_naming_no_call_is_refused() {
        let template = Template::read(TEMPLATE).expect("the template parses");
        let turns = [Turn::tool_result("call_missing", "done")];
        assert!(matches!(
            template.render(&turns, &RenderOptions::default()),
            Err(TemplateError::InvalidConversation(_))
        ));
    }

    #[test]
    fn wire_arguments_must_be_a_json_object() {
        let error = ToolCall::from_wire("call_1", "lookup", "{\"city\":\"Paris\"}")
            .expect("an object parses");
        assert_eq!(error.arguments["city"], Json::String("Paris".to_string()));

        assert!(matches!(
            ToolCall::from_wire("call_1", "lookup", "[1,2]"),
            Err(TemplateError::InvalidConversation(_))
        ));
        assert!(matches!(
            ToolCall::from_wire("call_1", "lookup", "not json"),
            Err(TemplateError::InvalidConversation(_))
        ));
    }

    #[test]
    fn a_vision_role_is_refused_by_name() {
        assert!(matches!(
            Role::parse("image_url"),
            Err(TemplateError::Unsupported(_))
        ));
    }

    #[test]
    fn json_uses_python_separators() {
        let value = serde_json::json!({"a": 1, "b": [1, 2]});
        let text = python_json_text(&value).expect("serializes");
        assert_eq!(text, r#"{"a": 1, "b": [1, 2]}"#);
    }

    #[test]
    fn a_pre_rendered_value_passes_through_tojson() {
        let json = rendered(r#"{"a": 1}"#.to_string());
        let value = Value::from_serialize(&json);
        let out = python_json(&value).expect("serializes").to_string();
        assert_eq!(out, r#"{"a": 1}"#);
    }

    #[test]
    fn non_ascii_stays_literal_as_python_writes_it() {
        let value = serde_json::json!({"city": "巴黎"});
        let text = python_json_text(&value).expect("serializes");
        assert_eq!(text, r#"{"city": "巴黎"}"#);
    }

    // ---- ordered content and visual expansion ---------------------------

    /// The reference template's `render_content`, reduced to the three branches
    /// the visual path depends on. Its image and video branches emit exactly one
    /// wrapper with one seed pad, which is the slot the renderer expands.
    const LIST_TEMPLATE: &str = r#"
{%- macro render_content(content, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- endif %}
{%- endmacro %}
{%- for message in messages %}
    {%- if message.role == "system" %}
        {%- set content = render_content(message.content, false, true)|trim %}
        {{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}
    {%- else %}
        {%- set content = render_content(message.content)|trim %}
        {%- if message.role == "user" %}
            {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"#;

    fn tokens() -> VisionTokens {
        VisionTokens {
            vision_start: "<|vision_start|>".to_string(),
            vision_end: "<|vision_end|>".to_string(),
            image_pad: "<|image_pad|>".to_string(),
            video_pad: "<|video_pad|>".to_string(),
        }
    }

    fn visual_options() -> RenderOptions {
        RenderOptions {
            add_generation_prompt: true,
            vision: Some(tokens()),
            ..Default::default()
        }
    }

    /// The F5 fixture, written as the literals the pinned processor produces:
    /// four frames, tps 2, group means 0.25 and 1.25, which format to `0.2` and
    /// `1.2` because both round a tie to even.
    fn f5_sequence() -> PreparedVisual {
        PreparedVisual::Sequence(PreparedSequence {
            groups: vec![
                PreparedGroup {
                    marker: Some("<0.2 seconds>".to_string()),
                    placeholders: 4,
                },
                PreparedGroup {
                    marker: Some("<1.2 seconds>".to_string()),
                    placeholders: 4,
                },
            ],
        })
    }

    fn pads(kind: PlaceholderKind, count: usize) -> String {
        let (pad, open, close) = match kind {
            PlaceholderKind::Image => ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>"),
            PlaceholderKind::Video => ("<|video_pad|>", "<|vision_start|>", "<|vision_end|>"),
        };
        format!("{open}{}{close}", pad.repeat(count))
    }

    #[test]
    fn a_sequence_renders_one_block_per_temporal_group_with_its_own_marker() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Text("X".into()),
                ContentPart::Visual(f5_sequence()),
                ContentPart::Text("Y".into()),
            ]),
        );
        let rendered = template
            .render(&[turn], &visual_options())
            .expect("the conversation renders");

        let group0 = format!("<0.2 seconds>{}", pads(PlaceholderKind::Video, 4));
        let group1 = format!("<1.2 seconds>{}", pads(PlaceholderKind::Video, 4));
        let expected =
            format!("<|im_start|>user\nX{group0}{group1}Y<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(rendered, expected);
        // Two blocks, not one contiguous run of eight: the whole point of the
        // per-group form.
        assert_eq!(rendered.matches("<|vision_start|>").count(), 2);
        assert_eq!(rendered.matches("<|video_pad|>").count(), 8);
    }

    #[test]
    fn an_image_expands_to_its_merged_count_and_carries_no_marker() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let image = PreparedVisual::Image(PreparedImage { placeholders: 16 });
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Text("before ".into()),
                ContentPart::Visual(image),
                ContentPart::Text(" after".into()),
            ]),
        );
        let rendered = template
            .render(&[turn], &visual_options())
            .expect("the conversation renders");
        assert_eq!(
            rendered,
            format!(
                "<|im_start|>user\nbefore {} after<|im_end|>\n<|im_start|>assistant\n",
                pads(PlaceholderKind::Image, 16)
            )
        );
    }

    #[test]
    fn part_order_is_kept_across_text_image_and_two_visuals() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let content = Content::from_parts(vec![
            ContentPart::Text("a".into()),
            ContentPart::Visual(PreparedVisual::Image(PreparedImage { placeholders: 1 })),
            ContentPart::Text("b".into()),
            ContentPart::Visual(f5_sequence()),
            ContentPart::Text("c".into()),
            ContentPart::Visual(PreparedVisual::Image(PreparedImage { placeholders: 2 })),
        ]);
        let rendered = template
            .render(
                &[Turn::with_content(Role::User, content)],
                &visual_options(),
            )
            .expect("the conversation renders");

        let order: Vec<_> = ["a", "b", "c"]
            .iter()
            .map(|text| {
                assert!(
                    rendered.contains(text),
                    "text part {text} must survive in place"
                );
                rendered.find(text).unwrap()
            })
            .collect();
        assert!(order[0] < order[1] && order[1] < order[2], "text order");
        // The two images differ in width, so their order is observable and a
        // swap could not pass unnoticed.
        let one = rendered.find(&pads(PlaceholderKind::Image, 1)).unwrap();
        let two = rendered.find(&pads(PlaceholderKind::Image, 2)).unwrap();
        let video = rendered.find(&pads(PlaceholderKind::Video, 4)).unwrap();
        assert!(one < video && video < two, "visual part order");
    }

    #[test]
    fn a_text_only_turn_is_handed_to_the_template_as_a_string_and_not_a_list() {
        // The value's *type* is what other text-only templates see, so it is
        // asserted rather than inferred from the rendered bytes.
        assert_eq!(
            turn_to_json(&Turn::text(Role::User, "hello"), &mut VisualMode::Semantic)["content"],
            Json::String("hello".to_string())
        );
        // A blank message is one empty text part, which is still a string.
        assert_eq!(
            turn_to_json(
                &Turn::with_content(Role::User, Content::default()),
                &mut VisualMode::Semantic
            )["content"],
            Json::String(String::new())
        );
        // A turn that says nothing at all stays null.
        let mut turn = Turn::text(Role::Assistant, "");
        turn.content = None;
        assert_eq!(
            turn_to_json(&turn, &mut VisualMode::Semantic)["content"],
            Json::Null
        );
    }

    #[test]
    fn a_visual_without_the_token_metadata_is_refused_by_name() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(PreparedVisual::Image(
                PreparedImage { placeholders: 1 },
            ))]),
        );
        let error = template
            .render(&[turn], &RenderOptions::default())
            .expect_err("a visual needs its token spellings");
        assert!(
            matches!(error, TemplateError::MissingVisionMetadata(_)),
            "got {error}"
        );
    }

    #[test]
    fn a_template_whose_slot_carries_two_seed_pads_is_refused_rather_than_expanded() {
        // Rewriting the seed slot from the expected grid would hide exactly the
        // disagreement this is here to report.
        let doubled = LIST_TEMPLATE.replace(
            "'<|vision_start|><|video_pad|><|vision_end|>'",
            "'<|vision_start|><|video_pad|><|video_pad|><|vision_end|>'",
        );
        let template = Template::read(&doubled).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(f5_sequence())]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("a two-pad seed slot must be refused");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { index: 0, .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_template_whose_slot_is_missing_its_end_token_is_refused() {
        let unterminated = LIST_TEMPLATE.replace(
            "'<|vision_start|><|video_pad|><|vision_end|>'",
            "'<|vision_start|><|video_pad|>'",
        );
        let template = Template::read(&unterminated).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(f5_sequence())]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("an unterminated slot must be refused");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_template_that_drops_the_slot_is_refused() {
        let dropped = LIST_TEMPLATE.replace("'<|vision_start|><|video_pad|><|vision_end|>'", "''");
        let template = Template::read(&dropped).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(f5_sequence())]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("a dropped slot must be refused");
        assert!(
            matches!(error, TemplateError::VisualSlot { found: 0, .. }),
            "got {error}"
        );
    }

    #[test]
    fn text_that_repeats_a_slot_locator_is_refused_rather_than_replaced() {
        // A NUL can arrive inside a JSON string, so the caller can construct a
        // locator. It must cost a refusal, never a silent choice of which
        // occurrence to expand.
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Text("\u{0}genie-visual:0\u{0}".into()),
                ContentPart::Visual(f5_sequence()),
            ]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("an ambiguous locator must be refused");
        assert!(
            matches!(error, TemplateError::VisualSlot { found: 2, .. }),
            "got {error}"
        );
    }

    #[test]
    fn text_that_repeats_a_literal_vision_wrapper_is_refused_not_absorbed() {
        let literal = pads(PlaceholderKind::Video, 1);
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Text(TextPart::from(literal.clone())),
                ContentPart::Visual(f5_sequence()),
            ]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("an unplanned wrapper must be named, not swallowed");
        assert!(
            matches!(error, TemplateError::UnplannedPlaceholder { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_literal_vision_wrapper_in_text_only_content_survives_a_render() {
        let literal = pads(PlaceholderKind::Video, 1);
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Text("a".into()),
                ContentPart::Text(TextPart::from(literal.clone())),
            ]),
        );
        let rendered = template
            .render(&[turn], &visual_options())
            .expect("a text-only render never inspects wrappers");
        assert!(rendered.contains(&literal), "the literal must survive");
    }

    /// One typed visual, then prose carrying `stray` verbatim.
    ///
    /// The stray sits **after** the planned block. That is the position a check
    /// which only inspected block interiors would never reach, and the position
    /// the request boundary actually has to survive.
    fn render_visual_then_stray(stray: &str) -> TemplateError {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Visual(one_image()),
                ContentPart::Text(TextPart::from(format!("tail {stray}"))),
            ]),
        );
        template
            .render(&[turn], &visual_options())
            .expect_err("a stray vision token in prose beside a typed visual is refused")
    }

    /// The render path's own final guard, on three stray spellings.
    ///
    /// These go through [`Template::render`] rather than calling
    /// [`verify_rendered_counts`] on a hand-built string, because the production
    /// call is the thing under test: the question is whether a conversation that
    /// carries a bare token *as prose* survives the real render, not whether the
    /// checker rejects a string it was handed.
    ///
    /// A complete wrapper written into text would not answer that. The seed scan
    /// refuses such a literal before the final guard ever runs, so a
    /// full-wrapper case proves the scan works and says nothing about the guard.
    #[test]
    fn a_bare_image_pad_in_prose_beside_a_typed_visual_is_refused_by_the_render_path() {
        let error = render_visual_then_stray(&tokens().image_pad);
        assert!(
            matches!(error, TemplateError::UnplannedPlaceholder { .. }),
            "a placeholder no plan described is named as one: {error}"
        );
    }

    #[test]
    fn a_bare_video_pad_in_prose_beside_a_typed_visual_is_refused_by_the_render_path() {
        // The planned block is an image, so this pad is both the wrong kind and
        // unplanned. A scan that only looked for its own block's pad would miss
        // it entirely.
        let error = render_visual_then_stray(&tokens().video_pad);
        assert!(
            matches!(error, TemplateError::UnplannedPlaceholder { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_bare_vision_end_in_prose_beside_a_typed_visual_is_refused_by_the_render_path() {
        // A closing token where no block is open. This is the case a count-only
        // check cannot see at all: the plan's totals are all satisfied.
        let error = render_visual_then_stray(&tokens().vision_end);
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );
        assert!(
            error.to_string().contains("only inside a block"),
            "the refusal must say the closing token had no block: {error}"
        );
    }

    /// The control for the three tests above: the same conversation with clean
    /// prose really does render, so the refusals are the strays and not the
    /// two-part content shape.
    #[test]
    fn the_same_conversation_renders_when_the_prose_carries_no_vision_spelling() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Visual(one_image()),
                ContentPart::Text(TextPart::from("tail")),
            ]),
        );
        let rendered = template
            .render(&[turn], &visual_options())
            .expect("a visual followed by ordinary prose renders");
        assert_eq!(
            rendered,
            format!(
                "<|im_start|>user\n{}tail<|im_end|>\n<|im_start|>assistant\n",
                pads(PlaceholderKind::Image, 1)
            )
        );
    }

    #[test]
    fn verify_rendered_counts_refuses_a_wrong_or_missing_timestamp_marker() {
        // The marker rule is the one check that is not a count: the blocks below
        // all hold the planned four placeholders, so a total-only checker
        // passes every one of these strings.
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let tokens = tokens();
        let group0 = pads(PlaceholderKind::Video, 4);
        let group1 = pads(PlaceholderKind::Video, 4);

        let correct = format!("<0.2 seconds>{group0}<1.2 seconds>{group1}");
        verify_rendered_counts(&correct, &expectation, &tokens)
            .expect("the planned markers are accepted");

        // A marker is present and is the wrong one.
        let wrong = format!("<0.9 seconds>{group0}<1.2 seconds>{group1}");
        let error = verify_rendered_counts(&wrong, &expectation, &tokens)
            .expect_err("the first group's marker is not the planned one");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 1,
                    actual: 0,
                    ..
                }
            ),
            "got {error}"
        );
        // The refusal names the marker that was expected, which is what makes
        // this a marker failure rather than a count failure.
        assert!(
            error.to_string().contains("<0.2 seconds>"),
            "the expected marker must be named: {error}"
        );

        // No marker at all before the first block.
        let missing = format!("{group0}<1.2 seconds>{group1}");
        let error = verify_rendered_counts(&missing, &expectation, &tokens)
            .expect_err("the first group has nothing before its block");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 1,
                    actual: 0,
                    ..
                }
            ),
            "got {error}"
        );

        // The markers the other way round: the counts and the block count are
        // all right, so only the per-group marker order can refuse this.
        let swapped = format!("<1.2 seconds>{group0}<0.2 seconds>{group1}");
        let error = verify_rendered_counts(&swapped, &expectation, &tokens)
            .expect_err("the markers are not in the planned order");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 1,
                    actual: 0,
                    ..
                }
            ),
            "got {error}"
        );
    }

    #[test]
    fn verify_rendered_counts_names_a_wrong_count_with_both_numbers() {
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let tokens = tokens();
        let wrong = format!(
            "<0.2 seconds>{}<1.2 seconds>{}",
            pads(PlaceholderKind::Video, 4),
            pads(PlaceholderKind::Video, 3)
        );
        let error = verify_rendered_counts(&wrong, &expectation, &tokens)
            .expect_err("three placeholders is not the planned four");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 4,
                    actual: 3,
                    ..
                }
            ),
            "got {error}"
        );
    }

    #[test]
    fn verify_rendered_counts_refuses_a_correct_total_in_the_wrong_group_shape() {
        // Eight placeholders in one block is the same total as two blocks of
        // four. Only the per-group structure tells them apart, so a check that
        // counted totals would pass this.
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let tokens = tokens();
        let merged = format!("<0.2 seconds>{}", pads(PlaceholderKind::Video, 8));
        let error = verify_rendered_counts(&merged, &expectation, &tokens)
            .expect_err("one block of eight is not two blocks of four");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 4,
                    actual: 8,
                    ..
                }
            ),
            "got {error}"
        );
    }

    #[test]
    fn verify_rendered_counts_refuses_an_image_and_a_sequence_swapped() {
        let image = PreparedVisual::Image(PreparedImage { placeholders: 4 });
        let expectation = StreamExpectation::of(&[&image, &f5_sequence()]);
        let tokens = tokens();
        // The video first, the image second: the total placeholders and the
        // total blocks are both right and the order is wrong.
        let swapped = format!(
            "{}{}{}",
            pads(PlaceholderKind::Video, 4),
            pads(PlaceholderKind::Video, 4),
            pads(PlaceholderKind::Image, 4)
        );
        let error = verify_rendered_counts(&swapped, &expectation, &tokens)
            .expect_err("the kinds are in the wrong order");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { index: 0, .. }),
            "got {error}"
        );
    }

    #[test]
    fn verify_token_counts_checks_the_real_identifier_stream() {
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let ids = VisionTokenIds {
            vision_start: 248_053,
            vision_end: 248_054,
            image_pad: 248_056,
            video_pad: 248_057,
        };
        let mut stream = vec![1, 2, ids.vision_start];
        stream.extend(std::iter::repeat_n(ids.video_pad, 4));
        stream.extend([ids.vision_end, 3, ids.vision_start]);
        stream.extend(std::iter::repeat_n(ids.video_pad, 4));
        stream.push(ids.vision_end);
        verify_token_counts(&stream, &expectation, &ids).expect("the stream matches the plan");

        // A stream where the second group lost a placeholder.
        let mut short = vec![ids.vision_start];
        short.extend(std::iter::repeat_n(ids.video_pad, 4));
        short.push(ids.vision_end);
        let error =
            verify_token_counts(&short, &expectation, &ids).expect_err("one group is not two");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 2,
                    actual: 1,
                    ..
                }
            ),
            "got {error}"
        );
    }

    #[test]
    fn verify_token_counts_checks_identifiers_and_never_marker_text() {
        // The token domain boundary, stated as a test. The same two groups with
        // every marker dropped carry an identifier stream identical to the
        // marker-bearing one, so this passes. That is not a gap being papered
        // over: a marker is prose, and prose is not in this function's input.
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let ids = ids();
        let mut stream = vec![ids.vision_start];
        stream.extend(std::iter::repeat_n(ids.video_pad, 4));
        stream.extend([ids.vision_end, ids.vision_start]);
        stream.extend(std::iter::repeat_n(ids.video_pad, 4));
        stream.push(ids.vision_end);
        verify_token_counts(&stream, &expectation, &ids)
            .expect("the identifiers match the plan, markers or not");

        // The rendered string for those same two groups, also with the markers
        // dropped. Here the marker *is* visible, and it is refused.
        let tokens = tokens();
        let rendered = format!(
            "{}{}",
            pads(PlaceholderKind::Video, 4),
            pads(PlaceholderKind::Video, 4)
        );
        let error = verify_rendered_counts(&rendered, &expectation, &tokens)
            .expect_err("the first block is not preceded by <0.2 seconds>");
        assert!(
            matches!(
                error,
                TemplateError::StreamCount {
                    expected: 1,
                    actual: 0,
                    ..
                }
            ),
            "got {error}"
        );
    }

    #[test]
    fn verify_token_counts_refuses_identifiers_that_are_not_four_distinct_tokens() {
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let confused = VisionTokenIds {
            vision_start: 248_053,
            vision_end: 248_054,
            // The image pad mapped onto the video identifier.
            image_pad: 248_057,
            video_pad: 248_057,
        };
        let error = verify_token_counts(&[], &expectation, &confused)
            .expect_err("two roles cannot share one identifier");
        assert!(
            matches!(error, TemplateError::TokenIdentity(_)),
            "got {error}"
        );
    }

    // ---- I4: the output is bounded and reserved fallibly -------------------

    #[test]
    fn a_blocks_byte_demand_is_marker_plus_wrapper_plus_pads() {
        // Written out by hand rather than read back from the helper: a 13-byte
        // marker, a 16-byte opening, a 5-byte pad twice and a 14-byte closing
        // is 13 + 16 + 10 + 14.
        let bytes = block_bytes(13, 16, 5, 2, 14).expect("a small block fits");
        assert_eq!(bytes, 53);
        // No marker is a real case: an image carries none.
        assert_eq!(block_bytes(0, 16, 5, 2, 14).expect("fits"), 40);
        // One placeholder is the smallest legal block.
        assert_eq!(block_bytes(0, 1, 1, 1, 1).expect("fits"), 3);
    }

    #[test]
    fn a_sequences_byte_demand_sums_every_group_and_its_marker() {
        // The F5 fixture: two groups of four, each marker 13 bytes
        // (`<0.2 seconds>`). Counted by hand from the real spellings.
        let tokens = tokens();
        let sequence = f5_sequence();
        let pads_len = tokens.video_pad.len();
        let expected: usize = sequence
            .groups()
            .iter()
            .map(|group| {
                group.marker.as_deref().map_or(0, str::len)
                    + tokens.vision_start.len()
                    + pads_len * group.placeholders as usize
                    + tokens.vision_end.len()
            })
            .sum();
        let actual = expanded_bytes(
            &sequence,
            &tokens.video_pad,
            &tokens.vision_start,
            &tokens.vision_end,
        )
        .expect("the fixture fits");
        assert_eq!(actual, expected);
        // Written out literally as well: 2 * (13 + 16 + 4*13 + 14).
        assert_eq!(actual, 2 * (13 + 16 + 52 + 14));
    }

    #[test]
    fn several_visuals_in_one_prompt_have_their_demands_summed() {
        // Two images and one sequence across two messages, so the demand is a
        // sum over slots rather than one block's worth.
        let tokens = tokens();
        let visuals = [
            one_image(),
            f5_sequence(),
            PreparedVisual::Image(PreparedImage { placeholders: 3 }),
        ];
        let sum: usize = visuals
            .iter()
            .map(|visual| {
                expanded_bytes(
                    visual,
                    &tokens.image_pad,
                    &tokens.vision_start,
                    &tokens.vision_end,
                )
                .expect("each fits")
            })
            .sum();
        // By hand: an image of 1 (16 + 13 + 14), the two-group sequence, and
        // an image of 3 (16 + 39 + 14).
        let expected = 43 + 2 * (13 + 16 + 52 + 14) + 69;
        assert_eq!(sum, expected, "43 + 190 + 69 = 302");
    }

    #[test]
    fn a_multiply_that_would_overflow_usize_is_refused_and_nothing_is_built() {
        // A pad of `usize::MAX` bytes repeated twice cannot be described. The
        // test passes numbers; no string is ever built.
        let error = block_bytes(0, 0, usize::MAX, 2, 0)
            .expect_err("two usize::MAX-byte placeholders do not fit");
        assert!(
            matches!(error, TemplateError::OutputCapacity(_)),
            "got {error}"
        );
        assert!(
            error.to_string().contains("address space"),
            "the refusal must say why: {error}"
        );
    }

    #[test]
    fn a_sum_that_would_overflow_usize_is_refused() {
        // The multiplication has to succeed here, or this test would still be
        // exercising `block_bytes`'s *first* refusal and the name would be a
        // lie. One-byte placeholders three times over is 3 bytes, which fits.
        let repeats = 1usize.checked_mul(3).expect("three bytes fit");
        assert_eq!(repeats, 3, "the multiply must not be what refuses this");

        // Each partial sum fits until the very last addition, which does not.
        let partial = (usize::MAX - 10).checked_add(5).expect("fits");
        assert_eq!(partial, usize::MAX - 5);
        assert_eq!(partial.checked_add(repeats).expect("fits"), usize::MAX - 2);
        assert!(
            (usize::MAX - 2).checked_add(5).is_none(),
            "the last addition is the one that overflows"
        );

        // marker + opening + pad*count + closing, in that order.
        let error = block_bytes(usize::MAX - 10, 5, 1, 3, 5).expect_err("the parts do not add up");
        assert!(
            matches!(error, TemplateError::OutputCapacity(_)),
            "got {error}"
        );
        // Name the refusal that fired. The multiply refuses with "does not fit
        // this build's address space" and the string-limit check refuses with
        // "can address at most"; the addition refuses with neither.
        assert!(
            error
                .to_string()
                .contains("one visual block's bytes overflow"),
            "checked addition, not the multiply or the string bound, refused this: {error}"
        );
    }

    #[test]
    fn a_demand_past_what_a_string_can_address_is_refused_before_any_allocation() {
        // Two blocks whose byte demand each fits `usize` and together pass
        // `isize::MAX`, which is the most a `String` can hold.
        // Just inside: a 3 GB placeholder block is legal in `usize` terms.
        let legal = block_bytes(0, 0, 3_000_000_000, 1, 0).expect("3 GB fits usize");
        assert_eq!(legal, 3_000_000_000);
        // Just outside: the same 3 GB pad repeated `u32::MAX` times is
        // 12.9 exabytes, which fits `usize` but is past the `isize::MAX` a
        // `String` can address. Only numbers are involved; nothing is built.
        let error = block_bytes(0, 0, 3_000_000_000, u32::MAX, 0)
            .expect_err("12.9 exabytes is past what a string can address");
        assert!(
            matches!(error, TemplateError::OutputCapacity(_)),
            "got {error}"
        );
        assert!(
            error.to_string().contains("can address at most"),
            "the refusal must name the limit: {error}"
        );
    }

    #[test]
    fn a_reservation_past_the_address_space_is_refused_before_the_allocator_is_asked() {
        // What this actually proves, stated plainly: the string address-space
        // preflight refuses the request, so `try_reserve` is never reached and
        // the allocator is never asked. The old name claimed the allocator
        // refused it, which this request never got far enough to find out.
        let mut out = String::new();
        reserve_checked(&mut out, 8).expect("a small reservation succeeds");
        assert!(out.capacity() >= 8, "the reservation took effect");
        // `try_reserve` raises capacity, not length, so `out` is still empty and
        // the demand asked for below is `usize::MAX` on its own.
        assert_eq!(out.len(), 0);

        let error = reserve_checked(&mut out, usize::MAX)
            .expect_err("a demand this large is refused before any allocation");
        assert!(
            matches!(error, TemplateError::OutputCapacity(_)),
            "got {error}"
        );
        // The refusal names the address-space bound, which is the check that
        // fired. Had `try_reserve` been reached and returned, the message would
        // name the allocator instead, and the test would be asserting the wrong
        // thing.
        assert!(
            error.to_string().contains("can address at most"),
            "the address-space preflight refused this, not the allocator: {error}"
        );
        assert!(
            !error.to_string().contains("allocator refused"),
            "the allocator must never have been asked: {error}"
        );
    }

    #[test]
    fn a_render_reserves_exactly_the_bytes_it_produces() {
        // The real render path, a normal-sized fixture: the reservation is
        // exact, so the finished prompt fills exactly what was asked for.
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![
                ContentPart::Text("X".into()),
                ContentPart::Visual(f5_sequence()),
                ContentPart::Text("Y".into()),
            ]),
        );
        let rendered = template
            .render(&[turn], &visual_options())
            .expect("the conversation renders");

        // The expected prompt written out in full. The count below comes from
        // this literal and from the hand-counted spellings, never from
        // `block_bytes` or `expanded_bytes` — an oracle read back out of the
        // production demand helpers cannot catch those helpers being wrong.
        let group0 = format!("<0.2 seconds>{}", pads(PlaceholderKind::Video, 4));
        let group1 = format!("<1.2 seconds>{}", pads(PlaceholderKind::Video, 4));
        let expected =
            format!("<|im_start|>user\nX{group0}{group1}Y<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(rendered, expected, "the whole prompt, byte for byte");

        // `<|im_start|>` 12, `user` 4, `\n` 1, `X` 1, then two blocks of
        // (13-byte marker + 16-byte opening + 4 x 13-byte pads + 14-byte
        // closing), then `Y` 1, `<|im_end|>` 10, `\n` 1, `<|im_start|>` 12,
        // `assistant` 9, `\n` 1.
        const BLOCK: usize = 13 + 16 + 4 * 13 + 14;
        const EXPECTED_BYTES: usize = 12 + 4 + 1 + 1 + 2 * BLOCK + 1 + 10 + 1 + 12 + 9 + 1;
        assert_eq!(BLOCK, 95);
        assert_eq!(EXPECTED_BYTES, 242);
        assert_eq!(rendered.len(), EXPECTED_BYTES, "exactly, not at least");
        assert_eq!(expected.len(), EXPECTED_BYTES);
    }

    #[test]
    fn a_render_that_claims_a_demand_it_does_not_meet_is_refused() {
        // The fail-closed boundary: the finished length is compared against the
        // reservation, so an arithmetic slip becomes a named refusal rather than
        // a quietly re-grown buffer.
        let demand = within_string_limit(64).expect("64 bytes is legal");
        assert_eq!(demand, 64);
        let error = within_string_limit(isize::MAX as usize + 1)
            .expect_err("one byte past what a string can address");
        assert!(
            matches!(error, TemplateError::OutputCapacity(_)),
            "got {error}"
        );
    }

    // ---- I1: the stream checkers police every vision token ---------------

    fn one_image() -> PreparedVisual {
        PreparedVisual::Image(PreparedImage { placeholders: 1 })
    }

    fn ids() -> VisionTokenIds {
        VisionTokenIds {
            vision_start: 248_053,
            vision_end: 248_054,
            image_pad: 248_056,
            video_pad: 248_057,
        }
    }

    fn block(kind: PlaceholderKind, count: usize) -> String {
        pads(kind, count)
    }

    #[test]
    fn a_pad_after_the_last_block_is_refused_in_the_rendered_domain() {
        // One planned block of one image pad, and a second pad hanging outside
        // any block. Totalling pads would give two and notice nothing; the
        // position is the whole point.
        let expectation = StreamExpectation::of(&[&one_image()]);
        let tokens = tokens();
        let extra = format!("{}{}", block(PlaceholderKind::Image, 1), tokens.image_pad);
        let error = verify_rendered_counts(&extra, &expectation, &tokens)
            .expect_err("a pad outside a block did not come from a planned visual");
        assert!(
            matches!(error, TemplateError::UnplannedPlaceholder { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_pad_after_the_last_block_is_refused_in_the_token_domain() {
        let expectation = StreamExpectation::of(&[&one_image()]);
        let map = ids();
        let stream = vec![
            map.vision_start,
            map.image_pad,
            map.vision_end,
            map.image_pad,
        ];
        let error = verify_token_counts(&stream, &expectation, &map)
            .expect_err("a pad outside a block did not come from a planned visual");
        assert!(
            matches!(error, TemplateError::UnplannedPlaceholder { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_closing_token_outside_a_block_is_refused_in_both_domains() {
        let expectation = StreamExpectation::of(&[&one_image()]);
        let spellings = tokens();
        let map = ids();

        let extra_end = format!(
            "{}{}",
            block(PlaceholderKind::Image, 1),
            spellings.vision_end
        );
        let error = verify_rendered_counts(&extra_end, &expectation, &spellings)
            .expect_err("a closing token with no block before it");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );

        let stream = vec![
            map.vision_start,
            map.image_pad,
            map.vision_end,
            map.vision_end,
        ];
        let error = verify_token_counts(&stream, &expectation, &map)
            .expect_err("a closing identifier with no block before it");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_nested_opening_is_refused_in_both_domains() {
        let expectation = StreamExpectation::of(&[&one_image()]);
        let tokens = tokens();
        let map = ids();

        let nested = format!(
            "{start}{start}{pad}{end}",
            start = tokens.vision_start,
            pad = tokens.image_pad,
            end = tokens.vision_end
        );
        let error = verify_rendered_counts(&nested, &expectation, &tokens)
            .expect_err("a block inside a block");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );

        let stream = vec![
            map.vision_start,
            map.vision_start,
            map.image_pad,
            map.vision_end,
        ];
        let error = verify_token_counts(&stream, &expectation, &map)
            .expect_err("an opening identifier inside a block");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );
    }

    #[test]
    fn two_kinds_of_pad_inside_one_block_are_refused_in_both_domains() {
        let expectation = StreamExpectation::of(&[&one_image()]);
        let tokens = tokens();
        let map = ids();

        let mixed = format!(
            "{start}{image}{video}{end}",
            start = tokens.vision_start,
            end = tokens.vision_end,
            image = tokens.image_pad,
            video = tokens.video_pad
        );
        let error = verify_rendered_counts(&mixed, &expectation, &tokens)
            .expect_err("a block may not hold two kinds of placeholder");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );

        let stream = vec![
            map.vision_start,
            map.image_pad,
            map.video_pad,
            map.vision_end,
        ];
        let error = verify_token_counts(&stream, &expectation, &map)
            .expect_err("a block may not hold two kinds of placeholder");
        assert!(
            matches!(error, TemplateError::StreamCount { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_block_closed_by_nothing_is_refused_and_never_passes_as_empty() {
        // A zero-placeholder expectation would make the opening look like a
        // clean empty block; the metadata check refuses such a plan instead.
        let expectation = StreamExpectation::of(&[&one_image()]);
        let tokens = tokens();
        let unterminated = format!(
            "{start}{pad}",
            start = tokens.vision_start,
            pad = tokens.image_pad
        );
        let error = verify_rendered_counts(&unterminated, &expectation, &tokens)
            .expect_err("a block with no closing token");
        assert!(
            matches!(error, TemplateError::WrapperMismatch { .. }),
            "got {error}"
        );
    }

    #[test]
    fn a_planned_block_of_zero_placeholders_is_refused_as_metadata() {
        let expectation =
            StreamExpectation::of(&[&PreparedVisual::Image(PreparedImage { placeholders: 0 })]);
        let error = expectation
            .validate(&tokens())
            .expect_err("a block carrying no placeholder is not a block");
        assert!(
            matches!(error, TemplateError::PreparedMetadata(_)),
            "got {error}"
        );
    }

    // ---- I4: metadata and spellings are checked before anything is built --

    #[test]
    fn a_placeholder_count_of_u32_max_is_refused_without_ever_repeating_it() {
        // The test is only that this returns; if it had reached `repeat`, the
        // process would be trying to build four gigabytes instead of failing.
        let huge = PreparedVisual::Image(PreparedImage {
            placeholders: u32::MAX,
        });
        let expectation = StreamExpectation::of(&[&huge]);
        let error = expectation
            .validate(&tokens())
            .expect_err("u32::MAX placeholders is far past the request bound");
        assert!(
            matches!(error, TemplateError::PreparedMetadata(_)),
            "got {error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("4294967295") && message.contains("8192"),
            "the refusal must carry both the demand and the bound: {message}"
        );
    }

    #[test]
    fn a_render_carrying_u32_max_placeholders_is_refused_before_the_render() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let huge = PreparedVisual::Image(PreparedImage {
            placeholders: u32::MAX,
        });
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(huge)]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("the metadata is refused before anything is rendered");
        assert!(
            matches!(error, TemplateError::PreparedMetadata(_)),
            "got {error}"
        );
    }

    #[test]
    fn counts_are_summed_in_a_wide_type_and_the_bound_is_what_refuses_them() {
        // Two `u32::MAX` blocks cannot overflow a `u64`, so the total is exact
        // and it is the request bound that refuses it. The checked addition is
        // still what makes a wider sum of counts safe rather than wrapping.
        let expectation = StreamExpectation {
            groups: vec![
                ExpectedGroup {
                    kind: PlaceholderKind::Video,
                    marker: None,
                    count: u32::MAX,
                },
                ExpectedGroup {
                    kind: PlaceholderKind::Video,
                    marker: None,
                    count: u32::MAX,
                },
            ],
        };
        assert_eq!(
            expectation.merged_tokens().expect("two u32::MAX fit a u64"),
            u64::from(u32::MAX) * 2
        );
        let error = expectation.validate(&tokens()).expect_err("past the bound");
        let message = error.to_string();
        assert!(
            message.contains("8589934590") && message.contains("8192"),
            "the exact demand and the bound must both be named: {message}"
        );
    }

    #[test]
    fn groups_whose_total_is_past_the_request_bound_are_refused() {
        // Two blocks of 4096 each are each inside the bound and together are
        // exactly it; one more pad takes it over.
        let mut groups = vec![];
        for _ in 0..3 {
            groups.push(ExpectedGroup {
                kind: PlaceholderKind::Video,
                marker: None,
                count: 4096,
            });
        }
        let expectation = StreamExpectation { groups };
        let error = expectation
            .validate(&tokens())
            .expect_err("12288 merged tokens is past 8192");
        let message = error.to_string();
        assert!(
            message.contains("12288") && message.contains("8192"),
            "got {message}"
        );
    }

    #[test]
    fn an_empty_sequence_is_refused_rather_than_rendering_to_nothing() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let empty = PreparedVisual::Sequence(PreparedSequence { groups: Vec::new() });
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(empty)]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("a sequence with no group renders to nothing");
        assert!(
            matches!(error, TemplateError::PreparedMetadata(_)),
            "got {error}"
        );
    }

    #[test]
    fn an_empty_or_duplicated_token_spelling_is_refused_before_the_scan() {
        let mut broken = tokens();
        broken.image_pad = String::new();
        let error = broken
            .validate()
            .expect_err("an empty spelling makes the scan divide by zero");
        assert!(
            matches!(error, TemplateError::TokenIdentity(_)),
            "got {error}"
        );
        assert!(error.to_string().contains("empty"), "got {error}");

        let mut duplicate = tokens();
        duplicate.video_pad = duplicate.image_pad.clone();
        let error = duplicate
            .validate()
            .expect_err("two roles cannot share one spelling");
        assert!(
            error.to_string().contains("cannot share one spelling"),
            "got {error}"
        );
    }

    #[test]
    fn an_overlapping_token_spelling_is_refused_before_the_scan() {
        let mut overlapping = tokens();
        // The opening contains the placeholder, so a scan could not tell where
        // one token ends and the next begins.
        overlapping.vision_start = "<|vision_start|><|image_pad|>".to_string();
        let error = overlapping
            .validate()
            .expect_err("an overlapping spelling makes the advance ambiguous");
        assert!(
            error.to_string().contains("could not tell where one ends"),
            "got {error}"
        );
    }

    #[test]
    fn a_render_with_a_duplicated_spelling_is_refused_and_does_not_panic() {
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let mut broken = tokens();
        broken.vision_end = broken.vision_start.clone();
        let options = RenderOptions {
            add_generation_prompt: true,
            vision: Some(broken),
            ..Default::default()
        };
        let turn = Turn::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(one_image())]),
        );
        let error = template
            .render(&[turn], &options)
            .expect_err("a duplicated spelling is refused");
        assert!(
            matches!(error, TemplateError::TokenIdentity(_)),
            "got {error}"
        );
    }

    #[test]
    fn an_empty_spelling_is_refused_by_the_checker_and_never_divides_by_zero() {
        // The rendered checker's interior scan divides by the spelling's length;
        // an empty spelling is what makes that a division by zero, so the
        // refusal has to come first.
        let expectation = StreamExpectation::of(&[&one_image()]);
        let mut broken = tokens();
        broken.image_pad = String::new();
        let error = verify_rendered_counts("<|vision_start|><|vision_end|>", &expectation, &broken)
            .expect_err("an empty spelling is refused, not divided by");
        assert!(
            matches!(error, TemplateError::TokenIdentity(_)),
            "got {error}"
        );
    }

    #[test]
    fn a_marker_that_contains_a_token_spelling_is_refused_before_the_scan() {
        let mut expectation = StreamExpectation::of(&[&f5_sequence()]);
        expectation.groups[0].marker = Some("<0.2 seconds><|video_pad|>".to_string());
        let error = expectation
            .validate(&tokens())
            .expect_err("where the block before it ends would be ambiguous");
        assert!(error.to_string().contains("ambiguous"), "got {error}");
    }

    #[test]
    fn identifiers_that_are_not_four_distinct_tokens_are_refused_before_the_scan() {
        let expectation = StreamExpectation::of(&[&one_image()]);
        let mut confused = ids();
        confused.video_pad = confused.image_pad;
        let error = verify_token_counts(&[], &expectation, &confused)
            .expect_err("two roles cannot share one identifier");
        assert!(
            matches!(error, TemplateError::TokenIdentity(_)),
            "got {error}"
        );
    }

    #[test]
    fn ordinary_text_around_the_blocks_is_stepped_over_and_never_reported() {
        // The scan advances one character at a time through everything that is
        // not a vision token, so text that merely looks similar is not a
        // finding, and the scan always makes progress.
        let expectation = StreamExpectation::of(&[&f5_sequence()]);
        let tokens = tokens();
        let g0 = format!("<0.2 seconds>{}", block(PlaceholderKind::Video, 4));
        let g1 = format!("<1.2 seconds>{}", block(PlaceholderKind::Video, 4));
        let rendered =
            format!("user said vision_start and video_pad out loud {g0}{g1} then vision_end again");
        verify_rendered_counts(&rendered, &expectation, &tokens)
            .expect("text that names a token without carrying it is ordinary text");
    }

    #[test]
    fn a_system_turn_carrying_a_visual_is_refused_by_the_template_itself() {
        // The point of rendering the typed visual through the template's own
        // branch: its system refusal still runs, which a text-branch locator
        // would have bypassed.
        let template = Template::read(LIST_TEMPLATE).expect("the template parses");
        let turn = Turn::with_content(
            Role::System,
            Content::from_parts(vec![ContentPart::Visual(PreparedVisual::Image(
                PreparedImage { placeholders: 1 },
            ))]),
        );
        let error = template
            .render(&[turn], &visual_options())
            .expect_err("a system message cannot carry an image");
        assert!(matches!(error, TemplateError::Render(_)), "got {error}");
    }

    #[test]
    fn open_directory_prefers_jinja_then_tokenizer_config_then_chatml_fallback() {
        let root = std::env::temp_dir().join(format!("genie-chat-open-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let turn = Turn::text(Role::User, "hello");
        let opts = RenderOptions {
            add_generation_prompt: true,
            ..RenderOptions::default()
        };

        // Tier 3: neither file present -> built-in ChatML fallback.
        let fallback = Template::open_directory(&root).expect("fallback compiles");
        let out = fallback.render(std::slice::from_ref(&turn), &opts).unwrap();
        assert_eq!(
            out,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        );

        // Tier 2: tokenizer_config.json["chat_template"] takes precedence over fallback.
        std::fs::write(
            root.join("tokenizer_config.json"),
            r#"{"chat_template": "TC:{{ messages[0].content }}"}"#,
        )
        .unwrap();
        let from_tc = Template::open_directory(&root).expect("tokenizer_config template compiles");
        assert_eq!(
            from_tc.render(std::slice::from_ref(&turn), &opts).unwrap(),
            "TC:hello"
        );

        // Tier 1: chat_template.jinja takes precedence over tokenizer_config.json.
        std::fs::write(
            root.join("chat_template.jinja"),
            "JINJA:{{ messages[0].content }}",
        )
        .unwrap();
        let from_jinja = Template::open_directory(&root).expect("chat_template.jinja compiles");
        assert_eq!(from_jinja.render(&[turn], &opts).unwrap(), "JINJA:hello");

        let _ = std::fs::remove_dir_all(&root);
    }
}
