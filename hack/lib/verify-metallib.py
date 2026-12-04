"""Build the kernel artifacts in a private directory and check their freshness."""

from contextlib import contextmanager
import difflib
from enum import IntEnum
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile


KERNELS = Path("crates/metal/kernels")
STAMP = "build-identity.txt"
REQUIRED = {
    STAMP,
    "kernels.table",
    "genie.metallib",
    "genie-tensor.metallib",
    "nn_gemv_p1.rs",
    "nn_half_variant.rs",
    "nn_row_variant.rs",
}
PRODUCER_KEYS = ("metal-compiler-version", "metal-target-triple")
METALLIB_PLATFORM_MACOS = 1
BASELINE_TARGET = ("macos", 14, 0, (3, 1))
TENSOR_TARGET = ("macos", 26, 0, (4, 0))


class Verdict(IntEnum):
    # Internal statuses avoid the interpreter's own invocation errors (1, 2).
    FRESH = 0
    FAILED = 1
    STALE_TABLE = 12
    STALE_LIBRARY = 13
    DIFFERENT_PRODUCER = 14
    TOOL_ABSENT = 15


class MissingToolchain(Exception):
    """The command line tools or the Metal compiler component is absent."""


def producer(fields):
    values = {}
    for key, raw_value in fields:
        if key not in PRODUCER_KEYS:
            continue
        value = raw_value.strip(" \t\r")
        if key in values or not value or not value.isascii() or not value.isprintable():
            raise ValueError(f"duplicate or invalid {key}")
        if value == "unknown":
            raise ValueError(f"cannot establish producer: {key}=unknown")
        values[key] = value
    if len(values) != len(PRODUCER_KEYS):
        raise ValueError("missing compiler version or target")
    return tuple(values[key] for key in PRODUCER_KEYS)


def detect_toolchain():
    try:
        probe = subprocess.run(
            ["xcrun", "metal", "--version"], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        if any(os.path.lexists(Path(d) / "xcrun") for d in os.get_exec_path()):
            raise
        raise MissingToolchain("xcrun was not found on PATH") from None
    if probe.returncode:
        diagnostic = probe.stderr.strip()
        missing_component = (
            "error: cannot execute tool 'metal' due to missing Metal Toolchain; "
            "use: xcodebuild -downloadComponent MetalToolchain"
        )
        known_absences = {
            (
                72,
                'xcrun: error: unable to find utility "metal", not a developer tool or in PATH',
            ),
            (1, missing_component),
            (1, "xcrun: " + missing_component),
        }
        if (probe.returncode, diagnostic) in known_absences:
            raise MissingToolchain(diagnostic)
        raise ValueError(
            f"xcrun metal --version exited {probe.returncode}: {diagnostic!r}"
        )
    return parse_version(probe.stdout)


def parse_version(text):
    labels = {"Apple metal version": PRODUCER_KEYS[0], "Target:": PRODUCER_KEYS[1]}
    fields = re.findall(
        r"^[ \t]*(Apple metal version(?=[ \t\r\n]|$)|Target:)([^\n]*)", text, re.M
    )
    return producer((labels[label], value) for label, value in fields)


def artifact_names(directory):
    names = set()
    for entry in directory.iterdir():
        if not stat.S_ISREG(entry.lstat().st_mode):
            raise ValueError(f"expected a regular artifact: {entry!r}")
        entry.name.encode("utf-8")
        names.add(entry.name)
    return names


def read_producer(directory):
    records = []
    for line in (directory / STAMP).read_bytes().decode("utf-8").split("\n"):
        key, sep, value = line.partition("=")
        if sep:
            records.append((key.strip(" \t\r"), value))
    return producer(records)


def display_name(name):
    return name if name.isprintable() else repr(name)


def files_match(left, right):
    result = subprocess.run(["cmp", "-s", left, right], check=False)
    if result.returncode not in (0, 1):
        raise ValueError(
            f"could not compare {left.name!r}: cmp exited {result.returncode}"
        )
    return result.returncode == 0


@contextmanager
def build_directory():
    # Only restore permissions on the directory we created. In particular,
    # a builder can leave a hard link or symlink to a file outside this tree.
    path = Path(tempfile.mkdtemp(prefix="genie-freshness-"))
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        # No builder has run. Only remove the empty directory we created.
        path.rmdir()
        raise
    try:
        yield path
    finally:
        try:
            if not os.path.samestat(os.fstat(fd), path.lstat()):
                raise ValueError(f"temporary directory was replaced: {path}")
            os.fchmod(fd, 0o700)
            shutil.rmtree(path)
        except OSError as error:
            raise ValueError(f"could not retire {path}: {error}") from error
        finally:
            os.close(fd)


def report_producer(label, identity):
    version, target = identity
    print(f"{label}: metal-compiler-version={version}")
    print(f"metal-target-triple={target}")


def verify():
    committed = KERNELS / "build"
    try:
        names = artifact_names(committed)
        if STAMP not in names:
            raise ValueError("missing build-identity.txt")
        recorded = read_producer(committed)
    except (OSError, ValueError):
        print("committed producer: unknown")
        raise
    report_producer("committed producer", recorded)
    required = REQUIRED.copy()
    # The Apple8 builder links a third library from this kernel declaration.
    if "nn_mlp_fused.family" in {entry.name for entry in KERNELS.iterdir()}:
        required.add("genie-mlp-fused.metallib")
    if required - names:
        raise ValueError(f"missing required artifacts: {sorted(required - names)!r}")

    current = detect_toolchain()
    report_producer("this machine's toolchain", current)
    with build_directory() as generated:
        build = subprocess.run(
            ["bash", "hack/lib/build-metallib.sh", generated],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        for line in build.stdout.splitlines():
            print("  " + line)
        build.check_returncode()
        actual_names = artifact_names(generated)
        if names != actual_names:
            raise ValueError(
                f"different artifact file sets: {sorted(names ^ actual_names)!r}"
            )
        print("file set: matches")
        if read_producer(generated) != current:
            raise ValueError(
                "the generated producer record differs from the detected toolchain"
            )

        for name in sorted(names):
            if name == STAMP or name.endswith(".metallib"):
                continue
            left, right = committed / name, generated / name
            if not files_match(left, right):
                print(f"portable artifact differs: {name!r}")
                if name == "kernels.table":
                    for line in difflib.diff_bytes(
                        difflib.unified_diff,
                        left.read_bytes().splitlines(True),
                        right.read_bytes().splitlines(True),
                    ):
                        print("  " + line.decode(errors="replace").rstrip())
                    print("selection table: stale")
                    return Verdict.STALE_TABLE
                return Verdict.FAILED
        print("selection table: fresh")
        if recorded != current:
            print("metallib: unproven-toolchain")
            return Verdict.DIFFERENT_PRODUCER
        if not files_match(committed / STAMP, generated / STAMP):
            raise ValueError("build-identity.txt differs under the same producer")
        for name in sorted(names):
            if name.endswith(".metallib"):
                if not files_match(committed / name, generated / name):
                    print(f"metallib: stale ({display_name(name)})")
                    return Verdict.STALE_LIBRARY
                print(f"{display_name(name)}: fresh")
    print("metallib: fresh")
    return Verdict.FRESH


def parse_metallib_header(path):
    """Parse the binary MTLB header for platform and deployment version."""
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"MTLB":
        raise ValueError(f"{path.name}: not a valid MTLB metallib")
    file_major_flags, file_minor, file_bugfix, file_type_flags, platform_flags, plat_major, plat_minor, plat_update = struct.unpack(
        "<HHHBBHBB", data[4:16]
    )
    return {
        "macos_target": bool(file_major_flags & 0x8000),
        "file_major": file_major_flags & 0x7FFF,
        "file_minor": file_minor,
        "file_bugfix": file_bugfix,
        "stub": bool(file_type_flags & 0x80),
        "file_type": file_type_flags & 0x7F,
        "arch_64bit": bool(platform_flags & 0x80),
        "platform": platform_flags & 0x7F,
        "platform_major": plat_major,
        "platform_minor": plat_minor,
        "platform_update": plat_update,
    }


def inspect_metallib_metal_versions(path):
    """Return the set of (metal_major, metal_minor) from MTLB function VERS tags.

    Reading the binary MTLB function table directly is independent of
    `metal-vtool` text output differences across Xcode versions.
    """
    data = Path(path).read_bytes()
    if len(data) < 40 or data[:4] != b"MTLB":
        raise ValueError(f"{path.name}: not a valid MTLB metallib")
    _, fn_off, fn_sz = struct.unpack_from("<QQQ", data, 16)
    end = fn_off + fn_sz
    if fn_off < 40 or fn_sz < 4 or end > len(data):
        raise ValueError(f"{path.name}: invalid MTLB function list range")
    versions = set()
    pos = fn_off + 4
    while pos + 4 <= end:
        entry_sz = struct.unpack_from("<I", data, pos)[0]
        if entry_sz == 0:
            break
        cur = pos + 4
        entry_end = min(pos + entry_sz, end)
        while cur + 4 <= entry_end:
            tag = data[cur : cur + 4]
            cur += 4
            if tag == b"ENDT":
                break
            if cur + 2 > entry_end:
                break
            tlen = struct.unpack_from("<H", data, cur)[0]
            cur += 2
            payload = data[cur : cur + tlen]
            cur += tlen
            if tag == b"VERS" and len(payload) >= 8:
                _, _, metal_major, metal_minor = struct.unpack("<HHHH", payload[:8])
                versions.add((metal_major, metal_minor))
        pos += entry_sz
    if not versions:
        raise ValueError(f"{path.name}: MTLB function table reported no Metal language versions")
    return versions


def check_library_target(path, expected):
    """Assert that a metallib's MTLB header and Metal language version match expected."""
    _, exp_major, exp_minor, exp_metal = expected
    header = parse_metallib_header(path)
    if header["platform"] != METALLIB_PLATFORM_MACOS or not header["arch_64bit"]:
        raise ValueError(
            f"{path.name}: expected 64-bit macOS metallib, got platform={header['platform']} "
            f"arch_64bit={header['arch_64bit']}"
        )
    if (header["platform_major"], header["platform_minor"]) != (exp_major, exp_minor):
        raise ValueError(
            f"{path.name}: expected macOS {exp_major}.{exp_minor}, got "
            f"{header['platform_major']}.{header['platform_minor']}"
        )
    versions = inspect_metallib_metal_versions(path)
    if versions != {exp_metal}:
        raise ValueError(
            f"{path.name}: expected Metal {exp_metal[0]}.{exp_metal[1]}, got {sorted(versions)}"
        )
    print(
        f"{path.name}: macOS {header['platform_major']}.{header['platform_minor']} / "
        f"Metal {exp_metal[0]}.{exp_metal[1]} ok"
    )


def check_targets(directory):
    """Verify baseline (Metal 3.1 / macOS 14.0) vs tensor (Metal 4.0 / macOS 26.0) targets."""
    root = Path(directory)
    check_library_target(root / "genie.metallib", BASELINE_TARGET)
    mlp = root / "genie-mlp-fused.metallib"
    if mlp.exists():
        check_library_target(mlp, BASELINE_TARGET)
    check_library_target(root / "genie-tensor.metallib", TENSOR_TARGET)
    return Verdict.FRESH


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--probe"]:
            for value in detect_toolchain():
                print(value)
        elif sys.argv[1:] == ["--parse-version"]:
            for value in parse_version(sys.stdin.buffer.read().decode("utf-8")):
                print(value)
        elif len(sys.argv) == 3 and sys.argv[1] == "--check-targets":
            sys.exit(check_targets(sys.argv[2]))
        elif sys.argv[1:]:
            raise ValueError("unexpected arguments")
        else:
            sys.exit(verify())
    except MissingToolchain as error:
        print(f"the Metal toolchain is not available on this machine: {error}")
        sys.exit(Verdict.TOOL_ABSENT)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"artifact verification failed: {error}", file=sys.stderr)
        sys.exit(Verdict.FAILED)
