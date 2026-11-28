//! The chat template, against the official Python reference.
//!
//! The expected bytes in `fixtures/` were produced by the official Python
//! Jinja through the Hugging Face chat-template compiler, running the same
//! `chat_template.jinja` this crate runs, with the Hugging Face tokenizer.
//! The four cases are a plain turn, a Unicode turn, a turn that offers a tool
//! and a turn that continues from a tool result.
//!
//! The model directory is not committed. Point `GENIE_MODEL_DIR` at a
//! converted directory. A host that has one runs the comparison; a host that
//! has none skips each test and says why, so a run that could not compare
//! reports the skip rather than failing for want of a directory.

// Every test in this file needs a converted model directory, so the whole
// file is behind the model-directory feature. A host that has none — which
// includes every CI runner — compiles it out rather than failing it. With
// the feature on, each test decides for itself: the directory is there, the
// comparison runs; the directory is absent, the test says why it did nothing.
#![cfg(feature = "model-dir-tests")]
use std::path::{Path, PathBuf};

use qwen3_5::chat::{
    verify_token_counts, Content, ContentPart, PreparedGroup, PreparedImage, PreparedSequence,
    PreparedVisual, RenderOptions, Role, StreamExpectation, Template, TemplateError, ToolChoice,
    ToolDefinition, Turn, VisionTokenIds, VisionTokens,
};
use qwen3_5::tokenizer::Tokenizer;
use serde_json::Value;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The converted model directory on this host, or the reason there is none.
///
/// The directory is not committed, so a host without one has nothing to
/// compare against. The reason names the variable rather than the path, so a
/// run's log holds no host path.
fn model_directory() -> Result<PathBuf, String> {
    let path = std::env::var("GENIE_MODEL_DIR").unwrap_or_default();
    if path.trim().is_empty() {
        return Err("GENIE_MODEL_DIR is not set".to_string());
    }
    let directory = PathBuf::from(path);
    if !directory.is_dir() {
        return Err("GENIE_MODEL_DIR does not name a directory".to_string());
    }
    Ok(directory)
}

/// The converted model directory, or `None` when this host has none.
///
/// The reason is printed, so a run's log says why a test did nothing rather
/// than leaving a silent pass behind.
fn model_directory_or_skip() -> Option<PathBuf> {
    match model_directory() {
        Ok(directory) => Some(directory),
        Err(reason) => {
            eprintln!("skipped: {reason}");
            None
        }
    }
}

fn load_template(directory: &Path) -> Template {
    let document = std::fs::read_to_string(directory.join("chat_template.jinja"))
        .expect("the directory holds chat_template.jinja");
    Template::read(&document).expect("the template parses")
}

fn lookup_city() -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "lookup_city",
            "description": "Look up a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    })
}

fn options(with_tools: bool) -> RenderOptions {
    RenderOptions {
        add_generation_prompt: true,
        // The reference was produced with thinking switched off, so the
        // generation prompt matches the closed-think form.
        enable_thinking: Some(false),
        reasoning_effort: None,
        tools: if with_tools {
            vec![ToolDefinition::new(lookup_city())]
        } else {
            Vec::new()
        },
        tool_choice: if with_tools {
            ToolChoice::Auto
        } else {
            ToolChoice::None
        },
        // The four cases this file has always run are text-only, so no vision
        // metadata is supplied. A conversation that carries a visual is refused
        // by name without it, which is the point: a text-only path never needs
        // one.
        vision: None,
    }
}

fn expected(name: &str, extension: &str) -> String {
    std::fs::read_to_string(fixtures().join(format!("{name}.{extension}")))
        .unwrap_or_else(|error| panic!("the fixture {name}.{extension} must exist: {error}"))
}

#[test]
fn a_plain_turn_matches_the_reference_bytes() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let template = load_template(&directory);
    let rendered = template
        .render(
            &[Turn::text(Role::User, "Reply with Hello.")],
            &options(false),
        )
        .expect("the conversation renders");
    assert_eq!(rendered, expected("plain", "txt"));
}

#[test]
fn a_unicode_turn_matches_the_reference_bytes() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let template = load_template(&directory);
    // The reference input is decomposed, so this also exercises the
    // normalizer: the tokenizer composes it before it matches anything.
    let rendered = template
        .render(
            &[Turn::text(Role::User, "cafe\u{0301} \u{4e2d}\u{6587}")],
            &options(false),
        )
        .expect("the conversation renders");
    assert_eq!(rendered, expected("unicode", "txt"));
}

#[test]
fn a_turn_with_tools_matches_the_reference_bytes() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let template = load_template(&directory);
    let rendered = template
        .render(&[Turn::text(Role::User, "Look up Paris.")], &options(true))
        .expect("the conversation renders");
    assert_eq!(rendered, expected("tools", "txt"));
}

#[test]
fn a_tool_result_turn_matches_the_reference_bytes() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let template = load_template(&directory);
    let call = qwen3_5::chat::ToolCall::new("call_reference", "lookup_city", lookup_city_call());
    let turns = vec![
        Turn::text(Role::User, "Look up Paris."),
        Turn::assistant_calls(None, vec![call]),
        Turn::tool_result("call_reference", "Paris is in France."),
    ];
    let rendered = template
        .render(&turns, &options(true))
        .expect("the conversation renders");
    assert_eq!(rendered, expected("tool-result", "txt"));
}

fn lookup_city_call() -> Value {
    serde_json::json!({"city": "Paris"})
}

#[test]
fn rendered_bytes_tokenize_to_the_reference_identifiers() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let document = std::fs::read_to_string(directory.join("tokenizer.json"))
        .expect("the directory holds a tokenizer");
    let tokenizer = Tokenizer::from_json(&document).expect("the tokenizer parses");
    let template = load_template(&directory);

    for (name, turns, with_tools) in [
        (
            "plain",
            vec![Turn::text(Role::User, "Reply with Hello.")],
            false,
        ),
        (
            "unicode",
            vec![Turn::text(Role::User, "cafe\u{0301} \u{4e2d}\u{6587}")],
            false,
        ),
        (
            "tools",
            vec![Turn::text(Role::User, "Look up Paris.")],
            true,
        ),
    ] {
        let rendered = template
            .render(&turns, &options(with_tools))
            .unwrap_or_else(|error| panic!("{name} renders: {error}"));
        let ids = tokenizer
            .encode(&rendered)
            .unwrap_or_else(|error| panic!("{name} encodes: {error}"));
        let want: Vec<u32> = serde_json::from_str(&expected(name, "tokens.json"))
            .unwrap_or_else(|error| panic!("the {name} token fixture parses: {error}"));
        assert_eq!(ids, want, "{name} produced different identifiers");
    }
}

#[test]
fn a_special_token_survives_the_pre_tokenizer() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let document = std::fs::read_to_string(directory.join("tokenizer.json"))
        .expect("the directory holds a tokenizer");
    let tokenizer = Tokenizer::from_json(&document).expect("the tokenizer parses");
    let rendered = load_template(&directory)
        .render(
            &[Turn::text(Role::User, "Reply with Hello.")],
            &options(false),
        )
        .expect("the conversation renders");
    let ids = tokenizer.encode(&rendered).expect("the text encodes");

    let start = tokenizer
        .id_of("<|im_start|>")
        .expect("this vocabulary holds the turn delimiter");
    let end = tokenizer
        .id_of("<|im_end|>")
        .expect("this vocabulary holds the turn terminator");
    // Two opens: the user turn and the assistant turn. One close: the user
    // turn. The assistant turn is still open, because the generation prompt
    // has not been answered yet.
    assert_eq!(
        ids.iter().filter(|id| **id == start).count(),
        2,
        "both turn delimiters must be whole identifiers"
    );
    assert_eq!(ids.iter().filter(|id| **id == end).count(), 1);
}

#[test]
fn an_empty_conversation_is_refused_with_the_templates_own_message() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let error = load_template(&directory)
        .render(&[], &options(false))
        .expect_err("an empty conversation must be refused");
    let message = error.to_string();
    assert!(
        message.contains("No messages provided."),
        "the template's own message must survive, got: {message}"
    );
}

// ---- visual rendering against the model's own template --------------------

/// The four token spellings this directory's tokenizer actually holds.
fn vision_tokens(tokenizer: &Tokenizer) -> VisionTokens {
    let spelling = |name: &str| {
        assert!(
            tokenizer.id_of(name).is_some(),
            "this vocabulary must hold {name}"
        );
        name.to_string()
    };
    VisionTokens {
        vision_start: spelling("<|vision_start|>"),
        vision_end: spelling("<|vision_end|>"),
        image_pad: spelling("<|image_pad|>"),
        video_pad: spelling("<|video_pad|>"),
    }
}

/// The same four, as the identifiers the model's own config declares.
fn vision_token_ids(directory: &Path) -> VisionTokenIds {
    let document = std::fs::read_to_string(directory.join("config.json"))
        .expect("the directory holds a config");
    let config = qwen3_5::config::Config::from_json(&document).expect("the config parses");
    let surface = config
        .visual()
        .expect("this config serves a visual surface");
    VisionTokenIds {
        vision_start: surface.vision_start_token_id,
        vision_end: surface.vision_end_token_id,
        image_pad: surface.image_token_id,
        video_pad: surface.video_token_id,
    }
}

fn vision_options(vision: VisionTokens) -> RenderOptions {
    RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        vision: Some(vision),
        ..options(false)
    }
}

/// The F5 fixture: four frames at tps 2, group means 0.25 and 1.25, four
/// placeholders per group. The markers are written as the literals the pinned
/// processor produces rather than recomputed here.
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

#[test]
fn the_four_vision_tokens_are_the_ones_the_template_and_the_config_agree_on() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let tokenizer = Tokenizer::from_json(
        &std::fs::read_to_string(directory.join("tokenizer.json")).expect("a tokenizer"),
    )
    .expect("the tokenizer parses");
    let ids = vision_token_ids(&directory);

    // The template's literal and the tokenizer's identifier must be the same
    // token, or the wrapper this crate emits is not the one the model reads.
    assert_eq!(tokenizer.id_of("<|vision_start|>"), Some(ids.vision_start));
    assert_eq!(tokenizer.id_of("<|vision_end|>"), Some(ids.vision_end));
    assert_eq!(tokenizer.id_of("<|image_pad|>"), Some(ids.image_pad));
    assert_eq!(tokenizer.id_of("<|video_pad|>"), Some(ids.video_pad));

    // And the template really emits them: the document contains each spelling.
    let document =
        std::fs::read_to_string(directory.join("chat_template.jinja")).expect("a template");
    for token in [
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ] {
        assert!(document.contains(token), "{token} must be in the template");
    }
}

#[test]
fn the_models_own_template_renders_one_block_per_temporal_group() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let tokenizer = Tokenizer::from_json(
        &std::fs::read_to_string(directory.join("tokenizer.json")).expect("a tokenizer"),
    )
    .expect("the tokenizer parses");
    let tokens = vision_tokens(&tokenizer);

    let rendered = load_template(&directory)
        .render(
            &[Turn::with_content(
                Role::User,
                Content::from_parts(vec![
                    ContentPart::Text("X".into()),
                    ContentPart::Visual(f5_sequence()),
                    ContentPart::Text("Y".into()),
                ]),
            )],
            &vision_options(tokens.clone()),
        )
        .expect("the conversation renders");

    // Two blocks, four placeholders each, each immediately after its own marker.
    assert_eq!(rendered.matches("<|vision_start|>").count(), 2);
    assert_eq!(rendered.matches("<|vision_end|>").count(), 2);
    assert_eq!(rendered.matches("<|video_pad|>").count(), 8);
    assert!(
        rendered.contains("<0.2 seconds><|vision_start|>"),
        "group 0"
    );
    assert!(
        rendered.contains("<1.2 seconds><|vision_start|>"),
        "group 1"
    );
    // The surrounding text is still the template's own, including the
    // closed-think generation prompt this directory writes when thinking is off.
    assert!(
        rendered.starts_with("<|im_start|>user\nX"),
        "got {rendered}"
    );
    assert!(
        rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "got {rendered}"
    );
}

#[test]
fn a_text_only_render_is_unchanged_by_the_visual_path_being_present() {
    // The reference cases still pass on their own; this pins that a turn with
    // no visual at all is unaffected even when the token metadata is supplied.
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let tokenizer = Tokenizer::from_json(
        &std::fs::read_to_string(directory.join("tokenizer.json")).expect("a tokenizer"),
    )
    .expect("the tokenizer parses");
    let rendered = load_template(&directory)
        .render(
            &[Turn::text(Role::User, "Reply with Hello.")],
            &vision_options(vision_tokens(&tokenizer)),
        )
        .expect("the conversation renders");
    assert_eq!(rendered, expected("plain", "txt"));
}

#[test]
fn the_tokenized_prompt_carries_exactly_the_planned_placeholders() {
    // The second, independent boundary: the rendered string is encoded by the
    // real tokenizer and the resulting identifier stream is counted. The
    // expectation comes from the plan; the count comes from a real tokenization.
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let tokenizer = Tokenizer::from_json(
        &std::fs::read_to_string(directory.join("tokenizer.json")).expect("a tokenizer"),
    )
    .expect("the tokenizer parses");
    let tokens = vision_tokens(&tokenizer);

    let rendered = load_template(&directory)
        .render(
            &[Turn::with_content(
                Role::User,
                Content::from_parts(vec![
                    ContentPart::Text("X".into()),
                    ContentPart::Visual(f5_sequence()),
                    ContentPart::Text("Y".into()),
                ]),
            )],
            &vision_options(tokens.clone()),
        )
        .expect("the conversation renders");

    let ids = tokenizer.encode(&rendered).expect("the text encodes");
    let expectation = StreamExpectation::of(&[&f5_sequence()]);
    verify_token_counts(&ids, &expectation, &vision_token_ids(&directory))
        .expect("the real token stream carries exactly the planned placeholders");
}

#[test]
fn a_system_turn_carrying_an_image_is_refused_by_the_template_itself() {
    // The typed visual goes through the template's own image branch, so the
    // template's own refusal is what fires — not a check this crate invented.
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let tokenizer = Tokenizer::from_json(
        &std::fs::read_to_string(directory.join("tokenizer.json")).expect("a tokenizer"),
    )
    .expect("the tokenizer parses");
    let error = load_template(&directory)
        .render(
            &[Turn::with_content(
                Role::System,
                Content::from_parts(vec![ContentPart::Visual(PreparedVisual::Image(
                    PreparedImage { placeholders: 4 },
                ))]),
            )],
            &vision_options(vision_tokens(&tokenizer)),
        )
        .expect_err("the template refuses an image in a system message");
    let message = error.to_string();
    assert!(
        message.contains("System message cannot contain"),
        "the template's own refusal must be what surfaces: {message}"
    );
}

#[test]
fn text_that_repeats_a_literal_vision_wrapper_is_refused_not_absorbed() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let tokenizer = Tokenizer::from_json(
        &std::fs::read_to_string(directory.join("tokenizer.json")).expect("a tokenizer"),
    )
    .expect("the tokenizer parses");
    let literal = "<|vision_start|><|video_pad|><|vision_end|>";
    let error = load_template(&directory)
        .render(
            &[Turn::with_content(
                Role::User,
                Content::from_parts(vec![
                    ContentPart::Text(literal.into()),
                    ContentPart::Visual(f5_sequence()),
                ]),
            )],
            &vision_options(vision_tokens(&tokenizer)),
        )
        .expect_err("an unplanned wrapper must be named, not swallowed");
    assert!(
        matches!(error, TemplateError::UnplannedPlaceholder { .. }),
        "got {error}"
    );
}
