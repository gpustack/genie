#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

function ensure_fixture_q4() {
  local shard="${ROOT_DIR}/crates/models/qwen3_5/tests/data/fixture-q4/model-00001-of-00001-q4g64.safetensors"
  local archive="${shard}.gz"
  if [[ ! -f "${shard}" && -f "${archive}" ]]; then
    genie::log::info "unpacking compressed fixture-q4 shard"
    local tmp="${shard}.tmp.$$"
    gunzip -c "${archive}" > "${tmp}"
    mv -f "${tmp}" "${shard}"
  fi
}

function configure_local_concurrency() {
  # On local macOS developer machines (outside CI), leave CPU headroom for
  # desktop scheduling unless the caller explicitly sets CARGO_BUILD_JOBS.
  if [[ -n "${CI:-}" ]]; then
    return
  fi
  if [[ -z "${CARGO_BUILD_JOBS:-}" ]]; then
    local ncpu
    ncpu="$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"
    if (( ncpu > 4 )); then
      export CARGO_BUILD_JOBS=$((ncpu - 4))
    fi
  fi
}

function test_workspace() {
  ensure_fixture_q4
  configure_local_concurrency
  # Avoid process-wide footprint interference between concurrent GPU tests.
  # GENIE_TEST_THREADS can override the default for targeted parallel runs.
  local threads="${GENIE_TEST_THREADS:-1}"
  genie::log::info "cargo test --workspace -- --test-threads=${threads}"
  cargo test --workspace -- --test-threads="${threads}"
}

function test_cpu() {
  ensure_fixture_q4
  configure_local_concurrency
  genie::log::info "running device-free workspace tests"
  # Keep the exact same `--workspace --no-default-features --exclude genie-verify`
  # package selection across both invocations so Cargo reuses one unified feature
  # graph without recompiling dependencies between unit and integration targets.
  local common_args=(--workspace --no-default-features --exclude genie-verify)
  cargo test "${common_args[@]}" --lib --bins
  cargo test "${common_args[@]}" \
    --test ane_ffn_device \
    --test package \
    --test tower \
    --test config_geometry \
    --test ledger_coverage \
    --test norm_shape \
    --test review_controls \
    --test values \
    --test vision_parity \
    --test parity \
    --test agent_protocols \
    --test http_api \
    --test muse_glimmer_video \
    --test muse_glimmer_cli \
    --test isolated_decode \
    --test pipeline_bench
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

function test_report() {
  genie::log::info "running report toolkit unit tests"
  PYTHONPATH=tools/report python3 -m unittest discover \
    --start-directory tools/report/tests \
    --top-level-directory tools/report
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
  report)
    test_report
    ;;
  *)
    genie::log::fatal "unknown test target '${1}'; expected: [cpu|convert|harness|report]"
    ;;
esac
genie::log::info "--- TEST ---"
