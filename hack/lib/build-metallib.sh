#!/usr/bin/env bash
# Build the committed metallibs and the kernel selection table.
#
# Usage: hack/build-metallib.sh <output-directory> [kernel-root]
# Python 3 reads the compiler identity with the same parser as the gate.
#
# <output-directory> receives eight files: `genie.metallib`,
# `genie-mlp-fused.metallib`, `genie-tensor.metallib`, `kernels.table`, `build-identity.txt`,
# `nn_half_variant.rs`, `nn_row_variant.rs` and `nn_gemv_p1.rs`. Nothing
# else is written
# there, so two runs can be compared byte for byte and the result can be
# compared byte for byte against `crates/metal/kernels/build/`.
#
# The opt-in Apple8 MLP is linked separately to preserve the main library identity.
# A kernel marked with a `.tensor`
# sidecar uses the Metal 4 tensor operations, which need the M5's matrix
# units. The Metal driver compiles a library's functions when the library is
# loaded, and a device without those units may not be able to compile such a
# function, so a library that carried one could fail to load as a whole and
# leave the device with no kernels at all. The tensor library is therefore
# loaded only by a device that reports a family the kernel's own `.family`
# sidecar declares.
#
# The three files are not equally portable. `kernels.table` is generated from
# the committed family sidecars, so every machine builds the same table from
# the same tree. `genie.metallib` is compiled, and the Metal compiler writes
# bytes that depend on its own version and on the target it compiles for, so
# another toolchain produces different bytes from the same sources.
# `build-identity.txt` records the toolchain that produced the other two, so a
# machine that does not own the artifact can tell that a byte-level
# comparison does not apply to it.
#
# [kernel-root] defaults to `crates/metal/kernels` and exists so a test can
# drive the script from a fixture tree. The fixture tree uses the same layout
# as the committed one.
#
# # The phase-one GEMV kernel
#
# `NN_GEMV_P1=1` compiles the phase-one GEMV kernel (the approved design's
# inner loop: SG8-class threadgroups at a swept size, eight rows per lane
# with a four-row row, uint4 lane slices with a uint2 row, double-buffered
# weight staging, and an intra-threadgroup K split with per-row simd_sum
# reduction - no global partials, no extra dispatches) into `genie.metallib`
# beside the row family. Unset or `0` compiles none of it and the library is
# byte for byte the committed one. The geometry knobs
# (`NN_GEMV_P1_TG` 64|128|256, `NN_GEMV_P1_ROWS` 8|4, `NN_GEMV_P1_U4` 1|0,
# `NN_GEMV_P1_KS` 1|2|4|8, `NN_GEMV_P1_TOKENS` 1|2|3) are passed to this
# one kernel's compile and written into `nn_gemv_p1.rs`, which
# `crates/metal/src/nn.rs` includes: the host's dispatch shape and the
# compiled kernel are one decision. An unknown value of any knob fails
# here by name.
#
# The kernel set is driven by the committed `<name>.family` sidecars, not by
# the build machine's device and not by a glob of `.metal` files. Each sidecar
# requires a matching `<name>.metal` source. That is what makes "missing
# source" a detectable condition rather than an absence nobody notices.
#
# Failure contract. The script exits non-zero on:
#   - a missing `xcrun`
#   - a missing Metal toolchain
#   - a compile failure
#   - a missing source
#   - a non-empty warning stream from the compiler or the linker
#
# The Metal toolchain is a separate Xcode component. `xcrun metal` exists
# without it and then fails, so the script names that case itself rather than
# reporting it as a compile failure of the committed sources. The install is
# `xcodebuild -downloadComponent MetalToolchain`. That install is a
# system-level change, so the script never performs it and never asks for it.
#
# `cargo build` does not run this script. Its outputs are committed static
# artifacts that `crates/metal/src/metallib.rs` embeds with `include_bytes!`.
# The developer gate runs this script into a temporary directory and proves the
# committed artifacts are fresh.
#
# # The nn_linear_half tile variant
#
# `NN_HALF_VARIANT` names a committed tile shape for the half-operand kernel,
# for example `r32c128t256` (rows x cols x threads). The name maps to three
# `-D` macros passed to that kernel's compile alone; the kernel's own variant
# table is the gate on which shapes exist and errors out on any other. With
# the variable unset or empty the kernel compiles with the shipped shape —
# `r64c64t128`, adopted from the direct-lane-load screen that proved the
# steel schedule bitwise-identical to the schedule it replaced — and the
# compile command is the one this script has always run. The
# variant is also written into `nn_half_variant.rs`, which
# `crates/metal/src/nn.rs` includes, so the dispatch constants and the
# compiled kernel are one decision made in one place: a cargo build after
# this script always sees constants that agree with the library's bytes.

set -u

# Deterministic traversal and formatting regardless of the invoking shell.
LC_ALL=C
export LC_ALL
LANG=C
export LANG

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
readonly DEFAULT_KERNEL_ROOT="${REPO_ROOT}/crates/metal/kernels"
readonly METALLIB_NAME="genie.metallib"
readonly TENSOR_METALLIB_NAME="genie-tensor.metallib"
readonly TABLE_NAME="kernels.table"
readonly IDENTITY_NAME="build-identity.txt"
readonly VARIANT_NAME="nn_half_variant.rs"
readonly ROW_VARIANT_NAME="nn_row_variant.rs"

# Per-library Metal language standard and macOS deployment target:
# - `main` (`genie.metallib`) and `apple8-mlp` (`genie-mlp-fused.metallib`)
#   target macOS 14.0+ / Metal 3.1 (AIR 2.6) so one shipped binary loads cleanly
#   on macOS 14 (Sonoma), macOS 15 (Sequoia), and macOS 26+ (Tahoe).
#   `-Wno-c++17-extensions` silences compile-time `if constexpr` diagnostics
#   under C++14-based Metal 3.1 (purely front-end lowered into AIR 2.6).
# - `tensor` (`genie-tensor.metallib`) targets macOS 26.0+ / Metal 4.0 (AIR 2.8)
#   and is loaded only when the device reports Apple10+ and Metal 4.
# Explicitly enforce `-ffast-math` so unqualified `exp2`/`log2`/`rsqrt` always lower to hardware
# `@air.fast_*` intrinsics (identical to `fast::*`, while `precise::*` still lowers to `@air.*`)
# regardless of future SDK default changes.
readonly BASELINE_METAL_FLAGS="-std=metal3.1 -mmacosx-version-min=14.0 -ffast-math -Wno-c++17-extensions"
readonly TENSOR_METAL_FLAGS="-std=metal4.0 -mmacosx-version-min=26.0 -ffast-math"

WORKDIR=""
OUTPUT_DIR=""
METAL_COMPILER_VERSION=""
METAL_TARGET_TRIPLE=""

# The nn_linear_half tile variant: the id as given, and the -D macros the
# kernel's compile takes. Empty means the shipped shape.
NN_HALF_VARIANT_ID=""
NN_HALF_VARIANT_FLAGS=""

# The nn_linear_row shape variant, the same mechanism for the decode's
# row-kernel family. Empty means the shipped shape.
NN_ROW_VARIANT_ID=""
NN_ROW_VARIANT_FLAGS=""

# The row family's split-K factor: unset or 1 compiles none of it (the
# shipped library), 8 or 4 compiles the split pair at that factor.
NN_ROW_SPLITK_FACTOR=1
NN_ROW_SPLITK_FLAGS=""

log() {
    printf '%s\n' "$*"
}

fail() {
    printf 'hack/build-metallib.sh: %s\n' "$1" >&2
    exit 1
}

cleanup() {
    if [ -n "${WORKDIR}" ] && [ -d "${WORKDIR}" ]; then
        rm -rf "${WORKDIR}" || fail "could not remove ${WORKDIR}"
    fi
}

# Run a command and record its command line, exit status, stdout and stderr.
# The captured streams are what the four failure cases are decided on.
run_logged() {
    local out="${WORKDIR}/run.stdout"
    local err="${WORKDIR}/run.stderr"
    local status
    log "+ $*"
    "$@" >"${out}" 2>"${err}"
    status=$?
    log "  exit: ${status}"
    if [ -s "${out}" ]; then
        log "  stdout:"
        sed 's/^/    | /' "${out}"
    else
        log "  stdout: <empty>"
    fi
    if [ -s "${err}" ]; then
        log "  stderr:"
        sed 's/^/    | /' "${err}"
    else
        log "  stderr: <empty>"
    fi
    return "${status}"
}

require_arguments() {
    if [ "$#" -lt 1 ]; then
        fail "missing output directory; usage: hack/build-metallib.sh <output-directory> [kernel-root]"
    fi
    if [ -z "$1" ]; then
        fail "output directory is empty; usage: hack/build-metallib.sh <output-directory> [kernel-root]"
    fi
    OUTPUT_DIR="$1"
}

require_xcrun() {
    if ! command -v xcrun >/dev/null 2>&1; then
        fail "xcrun was not found on PATH; the metallib build needs the Xcode command line tools"
    fi
}

# The Metal compiler's own identity: the version that wrote the bytes and the
# target it compiled for. `xcrun metal` exists on a machine whose Metal
# toolchain component is not installed, and it then fails, so the toolchain is
# checked here and named here instead of surfacing later as a compile failure
# of the committed sources.
require_metal_toolchain() {
    local out="${WORKDIR}/metal-version.stdout"
    local err="${WORKDIR}/metal-version.stderr"
    local status
    log "--- metal toolchain ---"
    log "+ xcrun metal --version"
    xcrun metal --version >"${out}" 2>"${err}"
    status=$?
    log "  exit: ${status}"
    if [ -s "${out}" ]; then
        log "  stdout:"
        sed 's/^/    | /' "${out}"
    else
        log "  stdout: <empty>"
    fi
    if [ -s "${err}" ]; then
        log "  stderr:"
        sed 's/^/    | /' "${err}"
    else
        log "  stderr: <empty>"
    fi
    if [ "${status}" -ne 0 ]; then
        fail "xcrun metal --version exited ${status}; see the command diagnostics above"
    fi
    local identity
    identity="$(python3 "${SCRIPT_DIR}/verify-metallib.py" --parse-version <"${out}")" ||
        fail "xcrun metal --version produced an invalid compiler identity"
    METAL_COMPILER_VERSION="${identity%%$'\n'*}"
    METAL_TARGET_TRIPLE="${identity#*$'\n'}"
}

require_kernel_root() {
    local kernel_root="$1"
    if [ ! -d "${kernel_root}" ]; then
        fail "kernel root is not a directory: ${kernel_root}"
    fi
}

# Collect the committed family sidecars, in a stable order.
collect_sidecars() {
    find "${KERNEL_ROOT}" -type f -name '*.family' -not -path '*/build/*' | LC_ALL=C sort
}

# Collect the committed tensor markers, in a stable order.
#
# A marker names a kernel that is compiled into the tensor library rather than
# into the main one. Its presence is the declaration; it holds no values.
collect_tensor_markers() {
    find "${KERNEL_ROOT}" -type f -name '*.tensor' -not -path '*/build/*' | LC_ALL=C sort
}

require_non_empty_kernel_set() {
    if [ -z "${SIDECARS}" ]; then
        fail "no committed family sidecar found under ${KERNEL_ROOT}; nothing to build"
    fi
}

# Each sidecar names a kernel, and the kernel must have a committed source.
resolve_source() {
    local sidecar="$1"
    local dir
    local name
    dir="$(dirname "${sidecar}")"
    name="$(basename "${sidecar}" .family)"
    SOURCE="${dir}/${name}.metal"
    KERNEL_NAME="${name}"
    if [ ! -f "${SOURCE}" ]; then
        fail "missing source ${SOURCE}: the family sidecar ${sidecar#${KERNEL_ROOT}/} declares kernel '${name}' but no .metal source was committed for it"
    fi
    if [ ! -r "${SOURCE}" ]; then
        fail "source ${SOURCE} is not readable"
    fi
}

compile_source() {
    local source="$1"
    local target="$2"
    local air="${WORKDIR}/${KERNEL_NAME}.air"
    local err="${WORKDIR}/compile.stderr"
    local status
    local target_flags=""
    case "${target}" in
        tensor) target_flags="${TENSOR_METAL_FLAGS}" ;;
        main | apple8-mlp) target_flags="${BASELINE_METAL_FLAGS}" ;;
        *) fail "unknown compile target '${target}' for kernel '${KERNEL_NAME}'" ;;
    esac
    # The tile variant's macros are the nn_linear_half compile's alone, and
    # the row shape's macros are the nn_linear_row compile's alone; every
    # other kernel compiles with the per-library target flags alone.
    local extra_args=""
    if [ "${KERNEL_NAME}" = "nn_linear_half" ]; then
        # shellcheck disable=SC2086
        extra_args="${NN_HALF_VARIANT_FLAGS}"
    elif [ "${KERNEL_NAME}" = "nn_linear_row" ]; then
        # shellcheck disable=SC2086
        extra_args="${NN_ROW_VARIANT_FLAGS} ${NN_ROW_FUSED_FLAGS} ${NN_ROW_SPLITK_FLAGS} ${NN_GEMV_P1_FLAGS}"
    fi
    log "--- compile ${KERNEL_NAME} (${target}) ---"
    log "+ xcrun metal -c ${target_flags} ${extra_args} ${source} -o ${air}"
    # shellcheck disable=SC2086
    xcrun metal -c ${target_flags} ${extra_args} "${source}" -o "${air}" >"${WORKDIR}/compile.stdout" 2>"${err}"
    status=$?
    log "  exit: ${status}"
    if [ -s "${WORKDIR}/compile.stdout" ]; then
        log "  stdout:"
        sed 's/^/    | /' "${WORKDIR}/compile.stdout"
    else
        log "  stdout: <empty>"
    fi
    if [ -s "${err}" ]; then
        log "  stderr:"
        sed 's/^/    | /' "${err}"
    else
        log "  stderr: <empty>"
    fi
    if [ "${status}" -ne 0 ]; then
        fail "compile failure for kernel '${KERNEL_NAME}' from ${source}; xcrun metal -c exited ${status}"
    fi
    # A zero exit with diagnostics on stderr is a warning stream. The gate
    # treats it as a failure so a new kernel cannot land with warnings.
    if [ -s "${err}" ]; then
        fail "non-empty warning stream while compiling kernel '${KERNEL_NAME}' from ${source}; a clean compile writes nothing to stderr"
    fi
    if [ ! -f "${air}" ]; then
        fail "xcrun metal -c exited 0 for kernel '${KERNEL_NAME}' but produced no ${air}"
    fi
    case "${target}" in
        tensor) TENSOR_AIR_FILES="${TENSOR_AIR_FILES} ${air}" ;;
        apple8-mlp) MLP_AIR_FILE="${air}" ;;
        main) AIR_FILES="${AIR_FILES} ${air}" ;;
    esac
}

link_metallib() {
    local err="${WORKDIR}/run.stderr"
    local air_files="$1"
    local name="$2"
    log "--- link ${name} ---"
    # shellcheck disable=SC2086
    if ! run_logged xcrun metallib ${air_files} -o "${OUTPUT_DIR}/${name}"; then
        fail "xcrun metallib failed while linking ${OUTPUT_DIR}/${name}"
    fi
    # A zero exit with diagnostics on stderr is a warning stream. The compile
    # path already rejects that; the header contract names the linker too, so
    # the link rejects it here rather than letting a warning through the gate.
    if [ -s "${err}" ]; then
        fail "non-empty warning stream while linking ${OUTPUT_DIR}/${name}; a clean link writes nothing to stderr"
    fi
    if [ ! -f "${OUTPUT_DIR}/${name}" ]; then
        fail "xcrun metallib exited 0 but produced no ${OUTPUT_DIR}/${name}"
    fi
}

# The sidecar body, with comments and blank lines removed, is the declared
# family set. The table is generated from it so it is a property of the
# committed tree rather than of the machine running this script.
sidecar_families() {
    local sidecar="$1"
    sed -e 's/#.*$//' -e 's/[[:space:]]//g' "${sidecar}" | grep -v '^$' | LC_ALL=C sort
}

require_declared_families() {
    local families="$1"
    local sidecar="$2"
    if [ -z "${families}" ]; then
        fail "family sidecar ${sidecar#${KERNEL_ROOT}/} declares no GPU family"
    fi
    local family
    while IFS= read -r family; do
        case "${family}" in
            apple[0-9]* | mac[0-9]* | common[0-9]* | metal[0-9]*) ;;
            *) fail "family '${family}' in ${sidecar#${KERNEL_ROOT}/} is not a Metal GPU family name" ;;
        esac
    done <<<"${families}"
}

write_table() {
    local table="${OUTPUT_DIR}/${TABLE_NAME}"
    local sidecar
    local families
    {
        printf '# genie kernel selection table\n'
        printf '#\n'
        printf '# Generated by hack/build-metallib.sh from the committed\n'
        printf '# per-kernel family sidecars under crates/metal/kernels.\n'
        printf '# Do not edit by hand and do not derive it from a device: the\n'
        printf '# runtime keeps the entries whose family the current device\n'
        printf '# reports through supports_family.\n'
        printf '# format: 1 entry per kernel, then one family line per kernel\n'
        while IFS= read -r sidecar; do
            KERNEL_NAME="$(basename "${sidecar}" .family)"
            families="$(sidecar_families "${sidecar}")"
            printf 'kernel %s\n' "${KERNEL_NAME}"
            while IFS= read -r family; do
                printf '  family %s\n' "${family}"
            done <<<"${families}"
        done <<<"${SIDECARS}"
    } >"${table}"
}

# The nn_linear_half tile variant this run compiles.
#
# The names come from the committed tuning matrix in nn_linear_half.metal;
# the kernel's own preprocessor table is the second gate and errors out on
# errors out on anything else. Unset, empty, or `shipped` all mean the
# shipped default, `r64c64t128` — the direct-lane-load screen's winner,
# adopted as the default — and the sweep-era `r32c64t256` stays a named row
# so the shape it shipped remains reproducible. An unknown name is a hard
# failure here, not a silent fall-back to the shipped shape: a typo must not
# quietly measure the wrong kernel.
resolve_half_variant() {
    NN_HALF_VARIANT_ID="${NN_HALF_VARIANT:-}"
    case "${NN_HALF_VARIANT_ID}" in
        "" | "shipped")
            NN_HALF_VARIANT_ID="r64c64t128"
            ;;
    esac
    case "${NN_HALF_VARIANT_ID}" in
        r64c64t128)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=64 -D NN_HALF_ROWS=64 -D NN_HALF_THREADS=128"
            ;;
        r32c64t128)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=64 -D NN_HALF_ROWS=32 -D NN_HALF_THREADS=128"
            ;;
        r32c32t128)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=32 -D NN_HALF_ROWS=32 -D NN_HALF_THREADS=128"
            ;;
        r32c128t128)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=128 -D NN_HALF_ROWS=32 -D NN_HALF_THREADS=128"
            ;;
        r16c64t128)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=64 -D NN_HALF_ROWS=16 -D NN_HALF_THREADS=128"
            ;;
        r32c64t64)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=64 -D NN_HALF_ROWS=32 -D NN_HALF_THREADS=64"
            ;;
        r32c64t256)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=64 -D NN_HALF_ROWS=32 -D NN_HALF_THREADS=256"
            ;;
        r32c128t256)
            NN_HALF_VARIANT_FLAGS="-D NN_HALF_COLS=128 -D NN_HALF_ROWS=32 -D NN_HALF_THREADS=256"
            ;;
        *)
            fail "unknown NN_HALF_VARIANT '${NN_HALF_VARIANT_ID}'; the committed matrix is: shipped (r64c64t128), r32c64t128, r32c32t128, r32c128t128, r16c64t128, r32c64t64, r32c64t256, r32c128t256"
            ;;
    esac
    if [ -n "${NN_HALF_VARIANT_FLAGS}" ]; then
        log "--- nn_linear_half variant ${NN_HALF_VARIANT_ID} ---"
    fi
}

# The nn_linear_row shape variant, as Rust constants.
#
# `crates/metal/src/nn.rs` includes this file beside the half variant's, so
# the row family's dispatch constants (lanes) and the batched dispatch's
# gates come from the same run that compiled the kernels. `consolidated`
# lowers the two gates so the grouped kernel engages for the decode's shapes;
# every other id keeps the committed gates.
# The phase-one GEMV kernel's build flag and geometry knobs. Unset or 0
# compiles none of it; 1 compiles `q4_gemv_p1` with the knob geometry. An
# unknown value of any knob fails by name.
resolve_gemv_p1() {
    NN_GEMV_P1_ENABLED=0
    NN_GEMV_P1_FLAGS=""
    case "${NN_GEMV_P1:-}" in
        "" | "0")
            ;;
        "1")
            NN_GEMV_P1_ENABLED=1
            ;;
        *)
            fail "unknown NN_GEMV_P1 '${NN_GEMV_P1}'; the flag is 1 (compile the phase-one GEMV kernel) or unset/0 (default, none)"
            ;;
    esac
    case "${NN_GEMV_P1_TG:-128}" in
        64 | 128 | 256) P1_TG="${NN_GEMV_P1_TG:-128}" ;;
        *) fail "unknown NN_GEMV_P1_TG '${NN_GEMV_P1_TG}'; the committed sizes are 64, 128, 256" ;;
    esac
    case "${NN_GEMV_P1_ROWS:-8}" in
        8 | 4) P1_ROWS="${NN_GEMV_P1_ROWS:-8}" ;;
        *) fail "unknown NN_GEMV_P1_ROWS '${NN_GEMV_P1_ROWS}'; the committed row counts are 8 (primary) and 4" ;;
    esac
    case "${NN_GEMV_P1_U4:-1}" in
        1 | 0) P1_U4="${NN_GEMV_P1_U4:-1}" ;;
        *) fail "unknown NN_GEMV_P1_U4 '${NN_GEMV_P1_U4}'; the widths are 1 (uint4 lane slices) and 0 (uint2)" ;;
    esac
    case "${NN_GEMV_P1_KS:-1}" in
        1 | 2 | 4 | 8) P1_KS="${NN_GEMV_P1_KS:-1}" ;;
        *) fail "unknown NN_GEMV_P1_KS '${NN_GEMV_P1_KS}'; the committed K splits are 1, 2, 4, 8" ;;
    esac
    case "${NN_GEMV_P1_TOKENS:-2}" in
        1 | 2 | 3) P1_TOKENS="${NN_GEMV_P1_TOKENS:-2}" ;;
        *) fail "unknown NN_GEMV_P1_TOKENS '${NN_GEMV_P1_TOKENS}'; the committed token bounds are 1, 2, 3" ;;
    esac
    if [ "${NN_GEMV_P1_ENABLED}" = "1" ]; then
        NN_GEMV_P1_FLAGS="-D NN_GEMV_P1 -D NN_GEMV_P1_TG=${P1_TG} -D NN_GEMV_P1_ROWS=${P1_ROWS} -D NN_GEMV_P1_U4=${P1_U4} -D NN_GEMV_P1_KS=${P1_KS} -D NN_GEMV_P1_TOKENS=${P1_TOKENS}"
        log "--- phase-one GEMV on: tg=${P1_TG} rows=${P1_ROWS} u4=${P1_U4} ks=${P1_KS} tokens=${P1_TOKENS} ---"
    fi
}

# The phase-one GEMV marker, as Rust constants. Written on every run: the
# shipped build writes it with the kernel off, so the committed set is
# stable and the host can name the knob values it was built with.
write_gemv_p1() {
    local marker="${OUTPUT_DIR}/nn_gemv_p1.rs"
    {
        printf '// Generated by hack/build-metallib.sh. The phase-one GEMV kernel the
// metallib beside this file carries, if any. Do not edit by hand: set
// NN_GEMV_P1 (and its geometry knobs) and rerun the script. The shipped
// build writes the kernel off and stays byte for byte the committed
// library.
//
// The constants are private on purpose: nn.rs includes this file and
// re-exports them under their own names, so the numbers here are not part
// of the crate API.
'
        printf 'const P1_ENABLED: bool = %s;\n' "$([ "${NN_GEMV_P1_ENABLED}" = "1" ] && echo true || echo false)"
        printf 'const P1_TG_SIZE: usize = %d;\n' "${P1_TG}"
        printf 'const P1_ROWS_PER_LANE: usize = %d;\n' "${P1_ROWS}"
        printf 'const P1_U4_WIDTH: bool = %s;\n' "$([ "${P1_U4}" = "1" ] && echo true || echo false)"
        printf 'const P1_K_SPLIT: usize = %d;\n' "${P1_KS}"
        printf 'const P1_TOKENS: usize = %d;\n' "${P1_TOKENS}"
    } >"${marker}"
}

write_row_variant() {
    local variant="${OUTPUT_DIR}/${ROW_VARIANT_NAME}"
    local lanes=32 min_groups=512 min_bytes=131072 fused=0
    case "${NN_ROW_VARIANT_ID}" in
        l64w16 | l64w32)   lanes=64  ;;
        l128w16 | l128w32) lanes=128 ;;
        consolidated)      min_groups=1 min_bytes=0 ;;
    esac
    if [ "${NN_ROW_FUSED_ENABLED}" = "1" ]; then
        fused=1
    fi
    {
        printf '// Generated by hack/build-metallib.sh. The nn_linear_row shape
// variant the metallib beside this file was compiled with. Do not edit by
// hand: set NN_ROW_VARIANT (and NN_ROW_FUSED for the fused row kernels) and
// rerun the script. The shipped default is consolidated — the decode
// battle winner, adopted as the default: the grouped kernel engages on
// the one-token decode. l32w16, the bare one-row kernel, stays a named row
// for reproducibility; consolidated keeps that kernel shape and lowers the
// batched dispatch gates instead. The fused flag compiles
// q4_matmul_row_fused2 and fused3, which take two and three weights of the
// family per dispatch.
//
// The constants are private on purpose: nn.rs includes this file and
// re-exports them under their own names, so the numbers here are not part
// of the crate API.
'
        printf 'const NN_ROW_VARIANT_ID: &str = "%s";\n' "${NN_ROW_VARIANT_ID}"
        printf 'const NN_ROW_LANES: usize = %d;\n' "${lanes}"
        printf 'const NN_ROW_GROUP_MIN_THREADGROUPS: usize = %d;\n' "${min_groups}"
        printf 'const NN_ROW_GROUP_MIN_ACTIVATION_BYTES: usize = %d;\n' "${min_bytes}"
        printf 'const NN_ROW_FUSED: bool = %s;\n' "$([ "${fused}" = "1" ] && echo true || echo false)"
        printf 'const NN_ROW_SPLITK_FACTOR: usize = %d;\n' "${NN_ROW_SPLITK_FACTOR}"
    } >"${variant}"
}

# The identity of the toolchain that produced the other two files.
#
# The Metal compiler writes bytes that depend on its own version and on the
# target it compiles for, so the same sources compile to different bytes on a
# different toolchain. This file records the toolchain that wrote them, so a
# machine that does not own the artifact can tell that a byte-level
# comparison does not apply to it instead of reading a difference as a stale
# artifact.
#
# The nn_linear_row shape variant this run compiles, the decode row-kernel
# family's side of the same mechanism.
#
# `l<lanes>w<words>` names the threadgroup's lane count and the packed words
# one lane owns (4 = sixteen-byte loads, 8 = thirty-two-byte loads).
# `consolidated` keeps the shipped kernel shape and flips the dispatch: the
# grouped kernel engages for the decode's shapes too, so the many
# per-projection dispatches fold into a quarter of them. Its metallib is
# byte-identical to the shipped one — only the dispatch constants in the
# marker move. It is the shipped default: unset and `shipped` resolve to
# it, and `l32w16` stays a named row. An unknown name is a hard failure.
#
# `NN_ROW_FUSED=1` compiles the fused row kernels (q4_matmul_row_fused2 and
# fused3: two and three of the family's weights per dispatch, for the MLP's
# gate/up and the attention's q/k/v). The fused kernels exist at the shipped
# shape only — a fused build beside any other row shape is refused — and the
# default (unset) compiles none of it, byte for byte the shipped library.
resolve_row_variant() {
    NN_ROW_VARIANT_ID="${NN_ROW_VARIANT:-}"
    case "${NN_ROW_VARIANT_ID}" in
        "" | "shipped")
            # The shipped default is `consolidated`, the decode battle's
            # winner, adopted the way the half variant's sweep winner was
            # (the ADOPT-T256 pattern): unset and `shipped` resolve to it,
            # and `l32w16` stays a named row so the bare one-row kernel
            # remains reproducible.
            NN_ROW_VARIANT_ID="consolidated"
            NN_ROW_VARIANT_FLAGS=""
            ;;
        l32w16)
            NN_ROW_VARIANT_FLAGS=""
            ;;
        l64w16)
            NN_ROW_VARIANT_FLAGS="-D NN_ROW_LANES=64 -D NN_ROW_SUB_WORDS=4"
            ;;
        l128w16)
            NN_ROW_VARIANT_FLAGS="-D NN_ROW_LANES=128 -D NN_ROW_SUB_WORDS=4"
            ;;
        l32w32)
            NN_ROW_VARIANT_FLAGS="-D NN_ROW_LANES=32 -D NN_ROW_SUB_WORDS=8"
            ;;
        l64w32)
            NN_ROW_VARIANT_FLAGS="-D NN_ROW_LANES=64 -D NN_ROW_SUB_WORDS=8"
            ;;
        l128w32)
            NN_ROW_VARIANT_FLAGS="-D NN_ROW_LANES=128 -D NN_ROW_SUB_WORDS=8"
            ;;
        consolidated)
            NN_ROW_VARIANT_FLAGS=""
            ;;
        *)
            fail "unknown NN_ROW_VARIANT '${NN_ROW_VARIANT_ID}'; the committed matrix is: consolidated (the shipped default), l32w16 (the one-row kernel), l64w16, l128w16, l32w32, l64w32, l128w32"
            ;;
    esac
    if [ -n "${NN_ROW_VARIANT_FLAGS}" ]; then
        log "--- nn_linear_row variant ${NN_ROW_VARIANT_ID} ---"
    fi
}

# The fused row kernels' build flag. `NN_ROW_FUSED=1` compiles
# q4_matmul_row_fused2 and fused3 into the library; unset keeps the library
# byte for byte the shipped one. The fused kernels exist at the shipped row
# shape only, so a fused build beside any other shape is refused here.
resolve_row_fused() {
    NN_ROW_FUSED_ENABLED=0
    NN_ROW_FUSED_FLAGS=""
    case "${NN_ROW_FUSED:-}" in
        "" | "0")
            ;;
        "1")
            case "${NN_ROW_VARIANT_ID}" in
                "" | "shipped" | "l32w16" | "consolidated")
                    ;;
                *)
                    fail "NN_ROW_FUSED=1 needs the shipped row shape (unset NN_ROW_VARIANT, shipped, l32w16, or consolidated); the fused kernels exist at that shape only"
                    ;;
            esac
            NN_ROW_FUSED_ENABLED=1
            NN_ROW_FUSED_FLAGS="-D NN_ROW_FUSED"
            ;;
        *)
            fail "unknown NN_ROW_FUSED '${NN_ROW_FUSED}'; the flag is 1 (compile the fused row kernels) or unset/0 (default, none)"
            ;;
    esac
    if [ "${NN_ROW_FUSED_ENABLED}" = "1" ]; then
        log "--- nn_linear_row fused kernels on ---"
    fi
}

# The row family's split-K flag. `NN_ROW_SPLITK=8|4` compiles the split and
# reduce kernels and pins the factor the dispatch asks for (the effective
# split is capped by the row's own block count at dispatch time); unset or 1
# compiles none of it, byte for byte the shipped library.
resolve_row_splitk() {
    NN_ROW_SPLITK_FACTOR=1
    NN_ROW_SPLITK_FLAGS=""
    case "${NN_ROW_SPLITK:-}" in
        "" | "0" | "1")
            ;;
        "8" | "4")
            NN_ROW_SPLITK_FACTOR="${NN_ROW_SPLITK}"
            NN_ROW_SPLITK_FLAGS="-D NN_ROW_SPLITK_ON -D NN_ROW_SPLITK_FACTOR=${NN_ROW_SPLITK}"
            log "--- nn_linear_row split-K ${NN_ROW_SPLITK} ---"
            ;;
        *)
            fail "unknown NN_ROW_SPLITK '${NN_ROW_SPLITK}'; the flag is 8 or 4 (compile the split-K pair at that factor) or unset/1 (default, none)"
            ;;
    esac
}

# The nn_linear_half tile variant, as Rust constants.
#
# `crates/metal/src/nn.rs` includes this file, so the dispatch constants and
# the library's bytes come from one run of this script. The constants' names
# are the file's contract with that include; the comment in it says where the
# values come from.
write_variant() {
    local variant="${OUTPUT_DIR}/${VARIANT_NAME}"
    local cols=64 rows=64 threads=128
    case "${NN_HALF_VARIANT_ID}" in
        r32c64t128)  cols=64  rows=32 threads=128 ;;
        r32c32t128)  cols=32  rows=32 threads=128 ;;
        r32c128t128) cols=128 rows=32 threads=128 ;;
        r16c64t128)  cols=64  rows=16 threads=128 ;;
        r32c64t64)   cols=64  rows=32 threads=64  ;;
        r32c64t256)  cols=64  rows=32 threads=256 ;;
        r32c128t256) cols=128 rows=32 threads=256 ;;
    esac
    {
        printf '// Generated by hack/build-metallib.sh. The nn_linear_half tile
// variant the metallib beside this file was compiled with. Do not edit by
// hand: set NN_HALF_VARIANT and rerun the script. The shipped shape is
// r64c64t128 (rows x cols x threads), the direct-lane-load screen winner
// adopted as the default; r32c64t256, the M2U sweep winner the steel
// schedule replaced, stays in the matrix as a named row.
//
// The constants are private on purpose: nn.rs includes this file and
// re-exports the three dispatch constants under their own names, so the
// numbers here are not part of the crate API.
'
        printf 'const NN_HALF_VARIANT_ID: &str = "%s";\n' "${NN_HALF_VARIANT_ID}"
        printf 'const NN_HALF_COLS: usize = %d;\n' "${cols}"
        printf 'const NN_HALF_ROWS: usize = %d;\n' "${rows}"
        printf 'const NN_HALF_THREADS: usize = %d;\n' "${threads}"
    } >"${variant}"
}

# The GPU is not recorded because it does not enter the compiled bytes. The
# compiler targets the architecture, and the driver compiles the library for
# the GPU that loads it. The runtime namespace, which does name the GPU, is a
# different thing and is keyed elsewhere.
write_identity() {
    local identity="${OUTPUT_DIR}/${IDENTITY_NAME}"
    {
        printf '# genie build identity\n'
        printf '#\n'
        printf '# Generated by hack/build-metallib.sh. It records the Metal\n'
        printf '# toolchain that produced genie.metallib in this directory.\n'
        printf '# The metallib bytes belong to that toolchain, so only a\n'
        printf '# machine with the same toolchain can compare a regenerated\n'
        printf '# metallib with the committed one byte for byte.\n'
        printf '#\n'
        printf '# format: one key=value pair per line\n'
        printf 'metal-compiler-version=%s\n' "${METAL_COMPILER_VERSION}"
        printf 'metal-target-triple=%s\n' "${METAL_TARGET_TRIPLE}"
    } >"${identity}"
}

main() {
    require_arguments "$@"
    require_xcrun
    KERNEL_ROOT="${2:-${DEFAULT_KERNEL_ROOT}}"
    require_kernel_root "${KERNEL_ROOT}"
    resolve_half_variant
    resolve_row_variant
    resolve_row_fused
    resolve_row_splitk
    resolve_gemv_p1

    mkdir -p "${OUTPUT_DIR}" || fail "could not create output directory ${OUTPUT_DIR}"
    WORKDIR="$(mktemp -d -t genie-metallib.XXXXXX)" || fail "could not create a temporary work directory"
    trap cleanup EXIT

    SIDECARS="$(collect_sidecars)"
    require_non_empty_kernel_set

    MARKERS="$(collect_tensor_markers)"

    # Every source is resolved before anything is compiled, so a tree that
    # declares a kernel it does not carry is reported as a missing source on
    # every machine, including one whose Metal toolchain is not installed.
    SOURCES=()
    while IFS= read -r sidecar; do
        [ -n "${sidecar}" ] || continue
        resolve_source "${sidecar}"
        SOURCES+=("${SOURCE}")
    done <<<"${SIDECARS}"

    # Every tensor marker is resolved before anything is compiled, so a marker
    # without a source or without a family sidecar is reported on every
    # machine rather than on one that happens to have a tensor library.
    TENSOR_SOURCES=()
    TENSOR_SOURCE_NAMES=()
    while IFS= read -r marker; do
        [ -n "${marker}" ] || continue
        name="$(basename "${marker}" .tensor)"
        source="${KERNEL_ROOT}/${name}.metal"
        if [ ! -f "${source}" ]; then
            fail "missing source ${source}: the tensor marker ${marker#${KERNEL_ROOT}/} declares kernel '${name}' but no .metal source was committed for it"
        fi
        if [ ! -f "${KERNEL_ROOT}/${name}.family" ]; then
            fail "missing family sidecar ${KERNEL_ROOT}/${name}.family: the tensor marker ${marker#${KERNEL_ROOT}/} declares kernel '${name}' but the kernel declares no GPU family"
        fi
        TENSOR_SOURCES+=("${source}")
        TENSOR_SOURCE_NAMES+=("${name}")
    done <<<"${MARKERS}"

    require_metal_toolchain

    AIR_FILES=""
    MLP_AIR_FILE=""
    for source in ${SOURCES[@]+"${SOURCES[@]}"}; do
        KERNEL_NAME="$(basename "${source}" .metal)"
        case " ${TENSOR_SOURCE_NAMES[*]-} " in
            *" ${KERNEL_NAME} "*)
                # A tensor kernel is compiled into the tensor library only.
                continue
                ;;
        esac
        if [ "${KERNEL_NAME}" = nn_mlp_fused ]; then
            compile_source "${source}" apple8-mlp
        else
            compile_source "${source}" main
        fi
    done

    TENSOR_AIR_FILES=""
    for source in ${TENSOR_SOURCES[@]+"${TENSOR_SOURCES[@]}"}; do
        KERNEL_NAME="$(basename "${source}" .metal)"
        compile_source "${source}" tensor
    done

    link_metallib "${AIR_FILES}" "${METALLIB_NAME}"
    link_metallib "${TENSOR_AIR_FILES}" "${TENSOR_METALLIB_NAME}"
    if [ -n "${MLP_AIR_FILE}" ]; then
        link_metallib "${MLP_AIR_FILE}" genie-mlp-fused.metallib
    fi

    while IFS= read -r sidecar; do
        [ -n "${sidecar}" ] || continue
        require_declared_families "$(sidecar_families "${sidecar}")" "${sidecar}"
    done <<<"${SIDECARS}"
    write_table
    write_identity
    write_variant
    write_row_variant
    write_gemv_p1

    log "wrote ${OUTPUT_DIR}/${METALLIB_NAME}"
    log "wrote ${OUTPUT_DIR}/${TENSOR_METALLIB_NAME}"
    log "wrote ${OUTPUT_DIR}/${TABLE_NAME}"
    log "wrote ${OUTPUT_DIR}/${IDENTITY_NAME}"
    log "wrote ${OUTPUT_DIR}/${VARIANT_NAME}"
    log "wrote ${OUTPUT_DIR}/${ROW_VARIANT_NAME}"
    log "wrote ${OUTPUT_DIR}/nn_gemv_p1.rs"
    log "hack/build-metallib.sh: ok"
}

main "$@"