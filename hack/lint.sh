#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

function lint_dirty() {
  if [[ -n "$(git status --porcelain)" ]]; then
    git status --short
    genie::log::fatal "working tree is dirty"
  fi
  genie::log::info "working tree is clean"
}

function lint_commits() {
  local baseline="${1:-}"
  if [[ -z "${baseline}" ]]; then
    genie::log::fatal "missing baseline; usage: make lint commits <baseline>"
  fi

  local base_sha
  if ! base_sha="$(git rev-parse --verify "${baseline}^{commit}" 2>/dev/null)"; then
    genie::log::fatal "baseline ref is not a valid commit: ${baseline}"
  fi
  if ! git merge-base --is-ancestor "${base_sha}" HEAD 2>/dev/null; then
    genie::log::fatal "baseline ${base_sha} is not an ancestor of HEAD"
  fi

  local count
  count="$(git rev-list --no-merges --count "${base_sha}..HEAD")"
  genie::log::info "checking ${count} commit(s) in ${base_sha}..HEAD"
  if [[ "${count}" -eq 0 ]]; then
    genie::log::info "no commits to check"
    return 0
  fi

  local commitsar_bin="${COMMITSAR_BIN:-}"
  if [[ -n "${commitsar_bin}" && -x "${commitsar_bin}" ]]; then
    if "${commitsar_bin}" --help 2>&1 | grep -q -- '--config-path'; then
      if [[ ! -f ".commitsar.yml" ]]; then
        genie::log::fatal "missing committed .commitsar.yml at repository root"
      fi
      local tmpdir
      tmpdir="$(mktemp -d -t commitsar.XXXXXX)"
      trap 'rm -rf "${tmpdir:-}"' RETURN
      cp ".commitsar.yml" "${tmpdir}/.commitsar.yml"
      if grep -q '^  upstreamBranch:' "${tmpdir}/.commitsar.yml"; then
        awk -v base="${base_sha}" '
          /^  upstreamBranch:/ { print "  upstreamBranch: " base; next }
          { print }
        ' "${tmpdir}/.commitsar.yml" > "${tmpdir}/.commitsar.yml.tmp"
        mv "${tmpdir}/.commitsar.yml.tmp" "${tmpdir}/.commitsar.yml"
      else
        printf '  upstreamBranch: %s\n' "${base_sha}" >> "${tmpdir}/.commitsar.yml"
      fi
      "${commitsar_bin}" --config-path "${tmpdir}"
    else
      genie::log::warn "COMMITSAR_BIN (${commitsar_bin}) does not support --config-path; using built-in Conventional Commits check"
    fi
  fi

  local title_re='^(feat|fix|perf|refactor|test|docs|chore|build|ci|revert|style)(\([a-z0-9._/-]+\))?!?: [a-z].*[^.]$'
  local sha
  while IFS= read -r sha; do
    [[ -z "${sha}" ]] && continue
    local subject
    subject="$(git log -1 --format='%s' "${sha}")"
    if [[ ! "${subject}" =~ ${title_re} ]]; then
      genie::log::fatal "commit ${sha} subject violates Conventional Commits: ${subject}"
    fi
    local trailers
    trailers="$(git log -1 --format='%(trailers)' "${sha}")"
    if ! printf '%s\n' "${trailers}" | grep -q '^Signed-off-by:'; then
      genie::log::fatal "commit ${sha} is missing the DCO 'Signed-off-by:' trailer"
    fi
    local body lineno=0 line
    body="$(git log -1 --format='%b' "${sha}")"
    while IFS= read -r line; do
      lineno=$((lineno + 1))
      if [[ "${#line}" -gt 72 ]]; then
        genie::log::fatal "commit ${sha} body line ${lineno} is ${#line} characters (>72)"
      fi
    done <<< "${body}"
  done < <(git rev-list --no-merges "${base_sha}..HEAD")
}

function lint_metallib() {
  local rc=0
  python3 "${ROOT_DIR}/hack/lib/verify-metallib.py" --probe >/dev/null 2>&1 || rc=$?
  if [[ "${rc}" -eq 15 ]]; then
    genie::log::warn "Metal toolchain is not installed on this machine; skipping metallib compile check"
    return 0
  elif [[ "${rc}" -ne 0 ]]; then
    genie::log::fatal "Metal toolchain probe failed (exit ${rc})"
  fi
  local tmpdir
  tmpdir="$(mktemp -d -t genie-metallib-lint.XXXXXX)"
  trap 'rm -rf "${tmpdir:-}"' RETURN
  bash "${ROOT_DIR}/hack/lib/build-metallib.sh" "${tmpdir}" "${ROOT_DIR}/crates/metal/kernels" >/dev/null
  genie::log::info "metallib sources compiled cleanly with zero warnings"
}

function lint_specs() {
  python3 "${ROOT_DIR}/hack/lib/verify-specs.py"
}

function lint_rust() {
  genie::log::info "cargo fmt --all -- --check"
  cargo fmt --all -- --check
  genie::log::info "cargo clippy --workspace --all-targets -- -D warnings"
  cargo clippy --workspace --all-targets -- -D warnings
  lint_metallib
  lint_specs
}

genie::log::info "+++ LINT +++"
case "${1:-}" in
  "")
    lint_rust
    ;;
  dirty)
    lint_dirty
    ;;
  commits)
    shift
    lint_commits "$@"
    ;;
  metallib)
    lint_metallib
    ;;
  specs)
    lint_specs
    ;;
  *)
    genie::log::fatal "unknown lint target '${1}'; expected: [dirty|commits <baseline>|metallib|specs]"
    ;;
esac
genie::log::info "--- LINT ---"
