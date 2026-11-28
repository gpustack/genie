#!/usr/bin/env python3
"""Verify KEP structure, metadata, self-containment, and links for specs/*.md."""

from __future__ import annotations

import pathlib
import re
import sys

VALID_STATUSES = {
    "Specified",
    "Planned",
    "Building",
    "Built",
    "Shipped",
    "Superseded",
    "Withdrawn",
}
VALID_TYPES = {"Feature", "Bug fix"}
REQUIRED_H2 = [
    "## Summary",
    "## Motivation",
    "## Proposal",
    "## Design Details",
    "## Alternatives",
    "## Open Questions",
]
REQUIRED_H3 = [
    "### Goals",
    "### Non-Goals",
    "### User Stories",
    "### Core Features & Acceptance Criteria",
    "### Notes / Constraints / Caveats",
    "### Boundaries",
    "### Risks and Mitigations",
    "### Commands",
    "### Project Structure",
    "### Code Style",
    "### Implementation Plan",
    "### Test Plan",
]
FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}|\d+)-[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
FORBIDDEN_PATH_RES = [
    (re.compile(r"/Users/"), "host-specific /Users/ path"),
    (re.compile(r"\.claude/"), "uncommitted .claude/ reference"),
    (re.compile(r"\bspec-(?:S\d+|PERF)/"), "off-repo program worktree reference"),
]
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def strip_fenced_code(lines: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((idx, line))
    return out


def validate_spec(path: pathlib.Path, repo_root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    rel = path.relative_to(repo_root)

    if not FILENAME_RE.match(path.name):
        errors.append(
            f"{rel}: filename must match yyyy-MM-dd-slug.md or <issue>-slug.md"
        )

    text = path.read_text(encoding="utf-8")
    raw_lines = text.splitlines()
    if not raw_lines or not raw_lines[0].startswith("# Spec: "):
        errors.append(f"{rel}:1: first line must start with '# Spec: '")

    prose = strip_fenced_code(raw_lines)

    status_val: str | None = None
    type_val: str | None = None
    for _, line in prose[:15]:
        if line.startswith("Status: "):
            status_val = line.removeprefix("Status: ").strip()
        elif line.startswith("Type: "):
            type_val = line.removeprefix("Type: ").strip()

    if status_val is None:
        errors.append(f"{rel}: missing 'Status: <state>' metadata near top")
    else:
        head_status = status_val.split("(", 1)[0].strip()
        if head_status not in VALID_STATUSES:
            errors.append(
                f"{rel}: invalid Status '{status_val}' (expected one of {sorted(VALID_STATUSES)})"
            )

    if type_val is None:
        errors.append(f"{rel}: missing 'Type: <Feature | Bug fix>' metadata near top")
    elif type_val not in VALID_TYPES:
        errors.append(
            f"{rel}: invalid Type '{type_val}' (expected one of {sorted(VALID_TYPES)})"
        )

    headings = {line.strip() for _, line in prose if line.startswith("#")}
    for req in REQUIRED_H2 + REQUIRED_H3:
        if req not in headings:
            errors.append(f"{rel}: missing required KEP section '{req}'")

    if status_val and status_val.split("(", 1)[0].strip() in {"Built", "Shipped"}:
        for lineno, line in prose:
            if "TODO — completed by" in line or "TODO - completed by" in line:
                errors.append(
                    f"{rel}:{lineno}: Shipped/Built spec still contains planning placeholder"
                )

    for lineno, line in prose:
        for pat, desc in FORBIDDEN_PATH_RES:
            if pat.search(line):
                errors.append(f"{rel}:{lineno}: forbidden {desc}")
        for match in MD_LINK_RE.finditer(line):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (path.parent / target_path).resolve()
            try:
                resolved.relative_to(repo_root.resolve())
            except ValueError:
                errors.append(f"{rel}:{lineno}: link '{target}' escapes repository root")
                continue
            if not resolved.exists():
                errors.append(f"{rel}:{lineno}: broken relative link '{target}'")

    return errors


def main(argv: list[str]) -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    if len(argv) > 1:
        spec_files = [pathlib.Path(arg).resolve() for arg in argv[1:]]
    else:
        specs_dir = repo_root / "specs"
        if not specs_dir.is_dir():
            print("error: specs/ directory does not exist", file=sys.stderr)
            return 1
        spec_files = sorted(specs_dir.glob("*.md"))

    if not spec_files:
        print("error: no spec files found under specs/", file=sys.stderr)
        return 1

    all_errors: list[str] = []
    for spec in spec_files:
        all_errors.extend(validate_spec(spec, repo_root))

    if all_errors:
        for err in all_errors:
            print(f"error: {err}", file=sys.stderr)
        return 1

    print(f"specs: ok ({len(spec_files)} spec file(s) validated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
