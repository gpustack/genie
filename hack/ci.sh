#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

make -C "${ROOT_DIR}" lint
make -C "${ROOT_DIR}" test
make -C "${ROOT_DIR}" verify roofline
make -C "${ROOT_DIR}" build
