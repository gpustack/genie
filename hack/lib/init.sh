#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

unset CDPATH

export LC_ALL=C
export LANG=C

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"

genie::log::info() {
  printf '[INFO] %s\n' "$*"
}

genie::log::warn() {
  printf '[WARN] %s\n' "$*" >&2
}

genie::log::fatal() {
  printf '[FATAL] %s\n' "$*" >&2
  exit 1
}
