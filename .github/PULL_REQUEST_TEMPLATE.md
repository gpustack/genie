<!-- Thanks for sending a pull request! Here are some reminders:

1. Conventional Commit title: feat(<scope>): ..., fix(<scope>): ..., perf(<scope>): ...,
   docs(<scope>): ..., refactor(<scope>): ..., test(<scope>): ..., chore(<scope>): ...
   (single scope without commas, lowercase description, no trailing period).
2. If this PR is a work in progress, open it as a Draft.
3. Every commit must include a Developer Certificate of Origin (DCO) sign-off:
   `git commit -s` -> `Signed-off-by: Full Name <email>`, with body lines <= 72 chars.
4. Keep `crates/metal` strictly model-agnostic and verify Metal changes with `make verify`.
-->

#### What type of PR is this?

<!--
Add one of the following kinds:
/kind bug
/kind cleanup
/kind documentation
/kind feature
/kind performance
/kind design

Optionally add one or more of the following kinds if applicable:
/kind api-change
/kind deprecation
/kind failing-test
/kind regression

Set the affected area(s):
/area metal
/area models
/area engine
/area cache
/area spec
/area sampling
/area vision
/area server
/area cli
/area tools
/area docs
/area ci
-->

## Summary

<!-- Why this change is needed, technical approach, and any compatibility or performance considerations. -->

## Related Issues

<!--
Keep the line below that matches what this PR actually does to the issue, and delete the other two.
`Fixes #<n>`     — the issue is fully resolved by this PR; GitHub closes it on merge.
`Addresses #<n>` — this PR advances the issue but does not finish it; leaves issue open.
`Relates #<n>`   — context only, no resolution claimed; leaves issue open.
-->
Fixes #
Addresses #
Relates #

## Verification

<!-- Confirm verification steps performed locally: -->
- [ ] `make lint` passed cleanly
- [ ] `make test cpu` / `make test` passed cleanly
- [ ] `make verify` and `make verify negative-control` passed cleanly (required for Metal kernel changes)
- [ ] `make lint commits <base>` passed cleanly (Conventional Commits, <= 72 char body lines, DCO `Signed-off-by`)

#### Does this PR introduce a user-facing change?

<!--
If no, write "NONE" in the release-note block below.
If yes, provide a concise explanation and note any required CLI or config notes.
-->
```release-note
NONE
```
