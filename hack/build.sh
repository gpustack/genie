#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

function build_binary() {
  genie::log::info "MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET} cargo build --release --locked -p genie"
  cargo build --release --locked -p genie
  genie::log::info "built ${ROOT_DIR}/target/release/genie"
}

function build_metallib() {
  local out="${1:-${ROOT_DIR}/crates/metal/kernels/build}"
  genie::log::info "rebuilding Metal kernel libraries into ${out}"
  bash "${ROOT_DIR}/hack/lib/build-metallib.sh" "${out}"
}

genie::log::info "+++ BUILD +++"
case "${1:-}" in
  "")
    build_binary
    ;;
  metallib)
    shift
    build_metallib "$@"
    ;;
  *)
    genie::log::fatal "unknown build target '${1}'; expected: [metallib]"
    ;;
esac
genie::log::info "--- BUILD ---"
