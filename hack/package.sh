#!/usr/bin/env bash
# Build the standalone release tarball, sha256 digest, and @gpustack/genie npm package.
#
# Usage:
#   make package           # build dist/genie-<ver>-aarch64-apple-darwin.tar.gz and dist/gpustack-genie-<ver>.tgz
#   make package install   # also install @gpustack/genie locally via npm and verify `genie --version`
#
# Environment:
#   OUTPUT_DIR       Output directory (defaults to dist/)
#   PACKAGE_VERSION  Optional SemVer override for the npm tarball (defaults to Cargo manifest version)

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

readonly BINARY_NAME="genie"
readonly TARGET_TRIPLE="aarch64-apple-darwin"
readonly LICENSE_PATH="${ROOT_DIR}/LICENSE"
readonly README_PATH="${ROOT_DIR}/README.md"
readonly MACHO_MAGIC="cffaedfe"
readonly STAGED_FILES="LICENSE README.md genie"

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/dist}"
WORKDIR=""

cleanup() {
  if [[ -n "${WORKDIR}" && -d "${WORKDIR}" ]]; then
    rm -rf "${WORKDIR}"
  fi
}

require_host() {
  local kernel machine
  kernel="$(uname -s)"
  machine="$(uname -m)"
  if [[ "${kernel}" != "Darwin" ]]; then
    genie::log::fatal "genie ships for macOS only; this host reports '${kernel}'"
  fi
  if [[ "${machine}" != "arm64" ]]; then
    genie::log::fatal "genie ships for Apple Silicon only; this host reports '${machine}'"
  fi
  command -v cargo >/dev/null 2>&1 || genie::log::fatal "cargo was not found on PATH"
  for f in "${LICENSE_PATH}" "${README_PATH}"; do
    [[ -f "${f}" ]] || genie::log::fatal "required file missing: ${f}"
  done
}

manifest_version() {
  local identity
  identity="$(cargo pkgid -p "${BINARY_NAME}")"
  printf '%s' "${identity}" | sed -E 's/.*[#@]([^@]*)$/\1/'
}

verify_standalone() {
  local binary="$1"
  local expect_version="$2"
  local sandbox="${WORKDIR}/standalone"
  local metallib_dir="${WORKDIR}/metallib-verify"
  mkdir -p "${sandbox}" "${metallib_dir}"
  cp "${binary}" "${sandbox}/${BINARY_NAME}"

  bash "${ROOT_DIR}/hack/lib/build-metallib.sh" "${metallib_dir}" "${ROOT_DIR}/crates/metal/kernels" >/dev/null

  local output
  output="$(cd "${sandbox}" && "./${BINARY_NAME}" --version 2>&1)"

  local reported
  reported="$(printf '%s\n' "${output}" | sed -n 's/^genie //p')"
  if [[ "${reported}" != "${expect_version}" ]]; then
    genie::log::fatal "standalone binary reports version '${reported}'; expected '${expect_version}'"
  fi

  local expected_digest actual_digest
  expected_digest="$(shasum -a 256 "${metallib_dir}/genie.metallib" | awk '{print $1}')"
  actual_digest="$(printf '%s\n' "${output}" | sed -n 's/^metallib sha256 //p')"
  if [[ "${actual_digest}" != "${expected_digest}" ]]; then
    genie::log::fatal "standalone metallib digest '${actual_digest}' != freshly compiled '${expected_digest}'"
  fi

  expected_digest="$(shasum -a 256 "${metallib_dir}/genie-mlp-fused.metallib" | awk '{print $1}')"
  actual_digest="$(printf '%s\n' "${output}" | awk '/^apple8-mlp metallib sha256 / { n++; digest=$4 } END { if (n == 1) print digest }')"
  if [[ -z "${expected_digest}" || "${actual_digest}" != "${expected_digest}" ]]; then
    genie::log::fatal "standalone Apple8 MLP digest '${actual_digest}' != freshly compiled '${expected_digest}'"
  fi

  if LC_ALL=C grep -q -F "${ROOT_DIR}" "${binary}"; then
    genie::log::fatal "binary embeds repository path '${ROOT_DIR}'"
  fi
  genie::log::info "standalone check passed (version ${reported}, both metallib digests verified, no repo path)"
}

package_release() {
  require_host
  mkdir -p "${OUTPUT_DIR}"
  WORKDIR="$(mktemp -d -t genie-package.XXXXXX)"
  trap cleanup EXIT

  bash "${ROOT_DIR}/hack/build.sh"
  local binary="${ROOT_DIR}/target/release/${BINARY_NAME}"
  local version release_version
  version="$(manifest_version)"
  release_version="${PACKAGE_VERSION:-${version}}"
  verify_standalone "${binary}" "${version}"

  local dir_name="${BINARY_NAME}-${release_version}"
  local stage_root="${WORKDIR}/stage/${dir_name}"
  mkdir -p "${stage_root}"
  cp "${binary}" "${stage_root}/${BINARY_NAME}"
  cp "${LICENSE_PATH}" "${stage_root}/LICENSE"
  cp "${README_PATH}" "${stage_root}/README.md"

  local staged
  staged="$(cd "${stage_root}" && find . -type f | sed 's|^\./||' | LC_ALL=C sort | tr '\n' ' ' | sed 's/ $//')"
  if [[ "${staged}" != "${STAGED_FILES}" ]]; then
    genie::log::fatal "staged tree holds '${staged}'; expected '${STAGED_FILES}'"
  fi

  local magic
  magic="$(head -c 4 "${stage_root}/${BINARY_NAME}" | od -An -tx1 | tr -d ' \n')"
  if [[ "${magic}" != "${MACHO_MAGIC}" ]]; then
    genie::log::fatal "staged binary magic '${magic}' != expected Mach-O '${MACHO_MAGIC}'"
  fi

  local archive_name="${BINARY_NAME}-${release_version}-${TARGET_TRIPLE}.tar.gz"
  local uncompressed="${WORKDIR}/${archive_name%.tar.gz}.tar"
  COPYFILE_DISABLE=1 tar -cf "${uncompressed}" -C "${WORKDIR}/stage" "${dir_name}"
  gzip -n -9 -c "${uncompressed}" > "${OUTPUT_DIR}/${archive_name}"

  local digest
  digest="$(shasum -a 256 "${OUTPUT_DIR}/${archive_name}" | awk '{print $1}')"
  printf '%s  %s\n' "${digest}" "${archive_name}" > "${OUTPUT_DIR}/${archive_name}.sha256"
  genie::log::info "wrote ${OUTPUT_DIR}/${archive_name} (sha256 ${digest})"

  command -v node >/dev/null 2>&1 || genie::log::fatal "node was not found on PATH"
  node "${ROOT_DIR}/hack/lib/pack-npm.mjs" \
    --version "${release_version}" \
    --binary "${binary}" \
    --out-dir "${OUTPUT_DIR}"
}

install_local() {
  command -v npm >/dev/null 2>&1 || genie::log::fatal "npm was not found on PATH"
  local version
  version="${PACKAGE_VERSION:-$(manifest_version)}"
  local tarball="${OUTPUT_DIR}/gpustack-genie-${version}.tgz"
  [[ -f "${tarball}" ]] || genie::log::fatal "npm tarball missing at ${tarball}"
  genie::log::info "installing ${tarball} locally via npm"
  npm install -g --ignore-scripts "${tarball}"
  "${BINARY_NAME}" --version
}

genie::log::info "+++ PACKAGE +++"
case "${1:-}" in
  "")
    package_release
    ;;
  install)
    package_release
    install_local
    ;;
  *)
    genie::log::fatal "unknown package target '${1}'; expected: [install]"
    ;;
esac
genie::log::info "--- PACKAGE ---"
