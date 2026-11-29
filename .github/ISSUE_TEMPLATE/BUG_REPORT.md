---
name: Bug Report
about: Report a reproducible defect in Genie
title: "[Bug] "
labels: ["bug"]
type: Bug
---

<!-- Keep the title at or under 80 characters, prefix included: one clause naming the symptom, not
     the diagnosis. Detail belongs in the body.

If the matter is security related or involves sensitive credentials, do not file it here —
disclose it privately according to responsible disclosure practices.
-->

### Steps to Reproduce

<!-- Provide minimal, reproducible CLI commands, HTTP requests, or unit test steps. -->
1. 
2. 
3. 

### Actual Behavior

<!-- What actually happened, including exact error output or token mismatch. -->

### Expected Behavior

<!-- What should have happened under the contract or specification. -->

### How this was found

<!-- Tick one: -->
- [ ] **Hit it** — encountered while running Genie
- [ ] **Reported** — reported by an operator or user
- [ ] **Worked out** — derived from reading code, specifications, or kernel contracts

### Environment

- Genie version / commit (`genie --version`): 
- Apple Silicon chip & RAM (e.g. M2 Ultra 192 GiB, M5 Max 64 GiB): 
- macOS version: 
- Model checkpoint & quantization (e.g. Q4G64, BF16, MLX): 
- Surface (`genie serve` | `genie generate` | `tools/convert` | `tools/verify`): 

### Additional Context

<!-- Paste relevant stderr startup block or diagnostics. Scrub local paths, tokens, and credentials. -->
