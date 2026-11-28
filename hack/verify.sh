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

function verify_gate() {
  genie::log::info "running S11 operator validation gate smoke check"
  cargo run --quiet --release -p genie-verify -- gate --operator scale_add --candidate scale_add
  if cargo run --quiet --release -p genie-verify -- gate --operator scale_add --candidate scale_add_tail; then
    genie::log::fatal "expected negative control candidate scale_add_tail to be rejected"
  fi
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
  gate)
    verify_gate
    ;;
  --*)
    verify_kernels "$@"
    ;;
  *)
    genie::log::fatal "unknown verify target '${1}'; expected: [kernels|list|gate|--kernel ...]"
    ;;
esac
genie::log::info "--- VERIFY ---"
