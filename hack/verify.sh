#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

function verify_kernels() {
  genie::log::info "running shipped Metal kernel verification"
  cargo run --quiet --release -p genie-verify -- kernels "$@"
}

function verify_list() {
  cargo run --quiet --release -p genie-verify -- kernels --list
}

function verify_negative_control() {
  local suite="${1:-rmsnorm}"
  genie::log::info "running shipped Metal kernel negative-control check (${suite})"
  if cargo run --quiet --release -p genie-verify -- kernels --kernel "${suite}" --negative-control >/dev/null; then
    genie::log::fatal "expected negative control for '${suite}' to be rejected"
  fi
  genie::log::info "negative control rejected as expected (${suite})"
}

function verify_roofline() {
  genie::log::info "running hardware-sensed cold-DRAM Roofline verification"
  cargo run --quiet --release -p genie-verify -- roofline "$@"
}

function verify_roofline_negative_control() {
  genie::log::info "running hardware-sensed Roofline negative-control check"
  local status=0
  cargo run --quiet --release -p genie-verify -- roofline --negative-control >/dev/null || status=$?
  if [[ "${status}" -ne 1 ]]; then
    genie::log::fatal "expected roofline negative control to exit with code 1, got ${status}"
  fi
  genie::log::info "roofline negative control rejected with exit code 1 as expected"
}

genie::log::info "+++ VERIFY +++"
case "${1:-}" in
  "")
    verify_kernels
    ;;
  kernels)
    shift
    verify_kernels "$@"
    ;;
  list)
    verify_list
    ;;
  negative-control)
    shift
    verify_negative_control "${1:-rmsnorm}"
    ;;
  roofline)
    shift
    verify_roofline "$@"
    ;;
  roofline-negative-control)
    verify_roofline_negative_control
    ;;
  --*)
    verify_kernels "$@"
    ;;
  *)
    genie::log::fatal "unknown verify target '${1}'; expected: [kernels|list|negative-control|roofline|roofline-negative-control|--kernel ...]"
    ;;
esac
genie::log::info "--- VERIFY ---"
