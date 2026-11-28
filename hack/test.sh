#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

function test_workspace() {
  genie::log::info "cargo test --workspace"
  cargo test --workspace
}

function test_cpu() {
  genie::log::info "running device-free workspace tests"
  cargo test --workspace --exclude metal --exclude qwen3_5 --exclude engine --exclude inkling2
  cargo test -p metal --no-default-features --lib
  cargo test -p qwen3_5 --no-default-features --lib
  cargo test -p engine --no-default-features --lib
  cargo test -p inkling2 --no-default-features --lib
}

function test_convert() {
  genie::log::info "running converter unit tests"
  PYTHONPATH=tools python3 -m unittest discover \
    --start-directory tools/convert/tests/unit \
    --top-level-directory tools
}

function test_harness() {
  genie::log::info "running benchmark harness unit tests"
  PYTHONPATH=tools/bench python3 -m unittest discover \
    --start-directory tools/bench/tests \
    --top-level-directory tools/bench
}

genie::log::info "+++ TEST +++"
case "${1:-}" in
  "")
    test_workspace
    ;;
  cpu)
    test_cpu
    ;;
  convert)
    test_convert
    ;;
  harness)
    test_harness
    ;;
  *)
    genie::log::fatal "unknown test target '${1}'; expected: [cpu|convert|harness]"
    ;;
esac
genie::log::info "--- TEST ---"
