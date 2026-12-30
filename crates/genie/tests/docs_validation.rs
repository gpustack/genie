#![forbid(unsafe_code)]

//! Anchor-level internal Markdown link validation across `docs/`, `README.md`,
//! `tools/*/README.md`, and `.agents/skills/`, including a broken-anchor
//! negative control.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve repository root")
}

/// Convert a Markdown heading into a GitHub-style slug anchor.
fn github_heading_slug(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    let mut in_code = false;
    let chars: Vec<char> = raw.trim().chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '`' {
            in_code = !in_code;
            i += 1;
            continue;
        }
        // Strip inline markdown link syntax `[label](url)` -> `label`.
        if !in_code && c == '[' {
            if let Some(close_bracket) = chars[i + 1..].iter().position(|&ch| ch == ']') {
                let close_idx = i + 1 + close_bracket;
                if chars.get(close_idx + 1) == Some(&'(') {
                    if let Some(close_paren) =
                        chars[close_idx + 2..].iter().position(|&ch| ch == ')')
                    {
                        for &ch in &chars[i + 1..close_idx] {
                            if ch != '`' && ch != '*' && ch != '_' {
                                cleaned.push(ch);
                            }
                        }
                        i = close_idx + 2 + close_paren + 1;
                        continue;
                    }
                }
            }
        }
        if !in_code && matches!(c, '*' | '_') {
            i += 1;
            continue;
        }
        cleaned.push(c);
        i += 1;
    }

    let mut slug = String::with_capacity(cleaned.len());
    for c in cleaned.trim().to_lowercase().chars() {
        if c.is_alphanumeric() || c == '-' || c == '_' {
            slug.push(c);
        } else if c == ' ' {
            slug.push('-');
        }
    }
    slug
}

fn collect_heading_anchors(markdown: &str) -> HashSet<String> {
    let mut anchors = HashSet::new();
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut in_fence = false;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('#') {
            let heading = rest.trim_start_matches('#');
            if heading.starts_with(' ') {
                let base = github_heading_slug(heading.trim());
                if base.is_empty() {
                    continue;
                }
                let count = counts.entry(base.clone()).or_insert(0);
                if *count == 0 {
                    anchors.insert(base);
                } else {
                    anchors.insert(format!("{base}-{count}"));
                }
                *count += 1;
            }
        }
    }
    anchors
}

/// Extract relative Markdown link targets `[...](target)` outside fenced code blocks
/// and inline code spans.
fn extract_markdown_links(markdown: &str) -> Vec<(usize, String)> {
    let mut links = Vec::new();
    let mut in_fence = false;
    for (line_idx, line) in markdown.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        let mut in_inline_code = false;
        while i < bytes.len() {
            if bytes[i] == b'`' {
                in_inline_code = !in_inline_code;
                i += 1;
                continue;
            }
            if !in_inline_code && bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                let start = i + 2;
                let mut depth = 1usize;
                let mut j = start;
                while j < bytes.len() && depth > 0 {
                    match bytes[j] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    if depth > 0 {
                        j += 1;
                    }
                }
                if depth == 0 && j > start {
                    let raw = line[start..j].trim();
                    let target = raw
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .trim_matches(|c| c == '<' || c == '>');
                    if !target.is_empty() {
                        links.push((line_idx + 1, target.to_string()));
                    }
                    i = j + 1;
                    continue;
                }
            }
            i += 1;
        }
    }
    links
}

fn validate_markdown_document(path: &Path, content: &str, root: &Path) -> Vec<String> {
    let mut errors = Vec::new();
    let parent = path.parent().unwrap_or(root);
    let self_anchors = collect_heading_anchors(content);

    for (line_no, target) in extract_markdown_links(content) {
        if target.starts_with("http://")
            || target.starts_with("https://")
            || target.starts_with("mailto:")
            || target.starts_with("file://")
        {
            continue;
        }
        let (file_part, anchor_part) = match target.split_once('#') {
            Some((f, a)) => (f, Some(a)),
            None => (target.as_str(), None),
        };

        if file_part.is_empty() {
            if let Some(anchor) = anchor_part {
                if !self_anchors.contains(anchor) {
                    errors.push(format!(
                        "{}:{}: broken same-file anchor '#{anchor}'",
                        path.display(),
                        line_no
                    ));
                }
            }
            continue;
        }

        let resolved = parent.join(file_part);
        if !resolved.exists() {
            errors.push(format!(
                "{}:{}: broken file link '{target}' (resolved '{}')",
                path.display(),
                line_no,
                resolved.display()
            ));
            continue;
        }
        if let Some(anchor) = anchor_part {
            if resolved.is_file() {
                match std::fs::read_to_string(&resolved) {
                    Ok(target_md) => {
                        let target_anchors = collect_heading_anchors(&target_md);
                        if !target_anchors.contains(anchor) {
                            errors.push(format!(
                                "{}:{}: broken anchor '#{anchor}' in '{}'",
                                path.display(),
                                line_no,
                                resolved.display()
                            ));
                        }
                    }
                    Err(err) => {
                        errors.push(format!(
                            "{}:{}: cannot read link target '{}': {err}",
                            path.display(),
                            line_no,
                            resolved.display()
                        ));
                    }
                }
            }
        }
    }
    errors
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_md_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("md") {
            out.push(p);
        }
    }
}

#[test]
fn markdown_internal_file_and_anchor_links_resolve_cleanly() {
    let root = repo_root();
    let mut files = vec![root.join("README.md")];
    collect_md_files(&root.join("docs"), &mut files);
    collect_md_files(&root.join(".agents/skills"), &mut files);
    if let Ok(entries) = std::fs::read_dir(root.join("tools")) {
        for entry in entries.flatten() {
            let readme = entry.path().join("README.md");
            if readme.is_file() {
                files.push(readme);
            }
        }
    }
    files.sort();
    files.dedup();
    assert!(
        files.len() >= 10,
        "expected at least 10 Markdown files, found {}",
        files.len()
    );

    let mut all_errors = Vec::new();
    for file in &files {
        let content = std::fs::read_to_string(file)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        all_errors.extend(validate_markdown_document(file, &content, &root));
    }
    assert!(
        all_errors.is_empty(),
        "found {} broken internal Markdown links:\n{}",
        all_errors.len(),
        all_errors.join("\n")
    );
}

#[test]
fn markdown_link_validator_negative_control_rejects_broken_anchor() {
    let root = repo_root();
    let synthetic_path = root.join("docs/serve.md");
    let broken_doc = "See [missing section](models.md#nonexistent-anchor-negative-control).\n";
    let errors = validate_markdown_document(&synthetic_path, broken_doc, &root);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("broken anchor '#nonexistent-anchor-negative-control'")),
        "negative control must reject a broken cross-file anchor, got: {errors:?}"
    );
}
