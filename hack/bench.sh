#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"
cd "${ROOT_DIR}"

genie::log::info "+++ BENCH +++"
python3 "${ROOT_DIR}/tools/bench/run.py" "$@"
genie::log::info "--- BENCH ---"
