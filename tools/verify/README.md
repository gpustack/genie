# genie-verify

Command-line wrapper for Genie's shipped Metal kernel verification suite,
S11 operator validation gates, logits replay checks, and shadow regression
comparisons. Every subcommand writes one JSON object (or array) to stdout.

```sh
# Verify all shipped Metal kernels on the local Apple Silicon GPU
cargo run --release -p genie-verify -- kernels
cargo run --release -p genie-verify -- kernels --kernel q4_decode_pair,rmsnorm
cargo run --release -p genie-verify -- kernels --list
cargo run --release -p genie-verify -- kernels --negative-control

# Or via Makefile
make verify
make verify list
make verify gate
make verify --kernel q4_decode_pair

# S11 operator validation gate, replay, and shadow checks
cargo run -p genie-verify -- gate --operator <name> --candidate <program> \
  [--worker <path>] [--timeout-ms <n>] [--seed <n>] [--reference <path>]
cargo run -p genie-verify -- replay --baseline <path> --candidate <path>
cargo run -p genie-verify -- replay --make <path> --model <name> [--steps <n>] [--vocabulary <n>]
cargo run -p genie-verify -- shadow --baseline <path> --candidate <path>
cargo run -p genie-verify -- worker
cargo run -p genie-verify -- programs
```

The `kernels` suite opens `metal::nn::Device::open` against the real GPU and
shipped `.metallib` and verifies each core hot-path kernel family against an
independent CPU reference. The validation gate, replay comparator, and shadow
timing logic live in `crates/metal`.
