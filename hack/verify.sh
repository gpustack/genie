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
  --*)
    verify_kernels "$@"
    ;;
  *)
    genie::log::fatal "unknown verify target '${1}'; expected: [kernels|list|negative-control|--kernel ...]"
    ;;
esac
genie::log::info "--- VERIFY ---"
