# Genie Documentation

Genie is a macOS inference engine for Apple Silicon shipped as a single `genie` binary.

## Usage Guides

- [Model Selection & Execution Guide](models.md) — pick the best MLX or GSQ-RCO GGUF model, KV format, and speculator by Apple Silicon UMA tier (`16` to `192+ GiB`).
- [Serving and Generation](serve.md) — run `genie serve`, `genie generate`, and `genie --version`, and call the HTTP API.
- [Model Conversion](convert.md) — convert and validate local model checkpoints with `tools/convert`.
- [Benchmarking](bench.md) — benchmark `genie` across multiple inference engines using `tools/bench` (`make bench`).
