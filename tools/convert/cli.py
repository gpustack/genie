"""The converter command entry.

Subcommands:

    convert  --source <model dir|hf-repo> --out <output dir> [options]
    validate --out <output dir>
    upload   --out <output dir> --upload-repo <owner/name> [options]
    profile  --config <config.json> --index <index.json> --out <profile.json>
    dwq

`convert` refuses an architecture the converter does not serve, names the
refusal, and writes nothing on refusal. `validate` exits nonzero when
any finding stands. `dwq` is the resource-gated entry point: with the
gate open it refuses, names the unset resource inputs, and writes no
output, performing no teacher work of any kind.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from convert.convert.drive import INDEX_NAME, PROFILE_NAME, convert_model
from convert.convert.manifest import PRESERVE_SENSITIVE_TIERS, PRESETS, SUPPORTED_BITS
from convert.convert.validate import validate_output

DWQ_UNSET_INPUTS = (
    "calibration_set_size",
    "calibration_sequence_count",
    "teacher_memory_budget",
    "teacher_forward_pass_budget",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="convert.cli", description="the Genie development-time converter"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert = subparsers.add_parser("convert", help="convert one model directory")
    convert.add_argument(
        "--source",
        required=True,
        help="read-only model directory or Hugging Face repo ID (org/model)",
    )
    convert.add_argument("--out", required=True, help="output directory, must be empty")
    convert.add_argument(
        "--manifest",
        default=None,
        help="quantization manifest; defaults to the committed one",
    )
    convert.add_argument(
        "--preset",
        choices=PRESETS,
        default=None,
        help="precision preset: q4, q4-dynamic, q5, q5-dynamic, q6, q6-dynamic, q8, or q8-dynamic",
    )
    convert.add_argument(
        "--bits",
        type=int,
        choices=SUPPORTED_BITS,
        default=None,
        help="override base bit width (4, 5, 6, or 8)",
    )
    convert.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="quantization group size (must be 64)",
    )
    convert.add_argument(
        "--preserve-sensitive",
        choices=PRESERVE_SENSITIVE_TIERS,
        default=None,
        help=(
            "declarative BF16 preservation tier applied after preset rules and "
            "before --rule overrides: gates, sensitive, trunk, or non-expert"
        ),
    )
    convert.add_argument(
        "--rule",
        action="append",
        default=[],
        metavar="PATTERN:TARGET",
        help="repeatable per-tensor precision override (<glob>:<4|5|6|8|bf16>)",
    )
    convert.add_argument(
        "--method",
        choices=("rtn", "awq"),
        default="rtn",
        help="quantization method: rtn (default, stdlib-only) or awq",
    )
    convert.add_argument(
        "--hadamard",
        action="store_true",
        default=False,
        help="apply offline runtime-transparent R1 block-Hadamard residual pre-rotation before quantization",
    )
    convert.add_argument(
        "--calibration-data",
        default="tulu3",
        help="calibration preset (tulu3, bartowski-v3, pile-val, neuralmagic), local file, or hf:<repo>",
    )
    convert.add_argument(
        "--calibration-samples",
        type=int,
        default=256,
        help="number of calibration samples for AWQ (default: 256)",
    )
    convert.add_argument(
        "--calibration-seq-len",
        type=int,
        default=1024,
        help="max sequence length per calibration sample (default: 1024)",
    )
    convert.add_argument(
        "--calibration-cache-dir",
        default=None,
        help="calibration cache directory (default: $GENIE_CONVERT_CACHE/calibration or ~/.cache/genie-convert/calibration)",
    )
    convert.add_argument(
        "--speculator",
        default=None,
        help="optional DFlash2 speculator directory or Hugging Face repo ID to bundle into <out>/speculator/",
    )
    convert.add_argument(
        "--bundle-drafter",
        default=None,
        help="optional DFlash2 drafter directory or Hugging Face repo ID to bundle into <out>/dflash2/",
    )
    convert.add_argument(
        "--source-repo",
        default=None,
        metavar="OWNER/NAME",
        help="optional upstream Hugging Face repo ID recorded in README.md base_model metadata when converting from a local directory",
    )
    convert.add_argument(
        "--speculator-source-repo",
        default=None,
        metavar="OWNER/NAME",
        help="optional upstream Hugging Face repo ID for the bundled speculator/drafter recorded in README.md and profile.json",
    )
    mtp_group = convert.add_mutually_exclusive_group()
    mtp_group.add_argument(
        "--no-mtp",
        action="store_true",
        default=False,
        help="drop native mtp.* multi-token prediction weights even when no drafter is bundled",
    )
    mtp_group.add_argument(
        "--keep-mtp",
        action="store_true",
        default=False,
        help="retain native mtp.* multi-token prediction weights alongside a bundled --speculator/--bundle-drafter",
    )
    convert.add_argument(
        "--upload-repo",
        default=None,
        metavar="OWNER/NAME",
        help="validate output and upload <out> to this Hugging Face Hub model repo",
    )
    convert.add_argument(
        "--hf-token",
        default=None,
        help="optional Hugging Face token (falls back to HF_TOKEN, HUGGING_FACE_HUB_TOKEN, or cached login)",
    )
    convert.add_argument(
        "--upload-private",
        action="store_true",
        default=False,
        help="create or target a private Hugging Face Hub repository when uploading",
    )
    convert.add_argument(
        "--upload-commit-message",
        default=None,
        help="optional commit message for Hugging Face Hub upload",
    )
    convert.add_argument(
        "--upload-collection",
        default=None,
        metavar="OWNER/SLUG",
        help="optional Hugging Face collection slug (e.g. gpustack/genie) to register the uploaded repo into",
    )

    validate = subparsers.add_parser("validate", help="validate a converted output")
    validate.add_argument("--out", required=True, help="converted output directory")

    upload = subparsers.add_parser(
        "upload",
        help="validate and upload an already-converted output directory to Hugging Face Hub",
    )
    upload.add_argument("--out", required=True, help="converted output directory")
    upload.add_argument(
        "--upload-repo",
        required=True,
        metavar="OWNER/NAME",
        help="target Hugging Face Hub model repo ID",
    )
    upload.add_argument(
        "--upload-collection",
        default=None,
        metavar="OWNER/SLUG",
        help="optional Hugging Face collection slug (e.g. gpustack/genie) to register the uploaded repo into",
    )
    upload.add_argument(
        "--private",
        "--upload-private",
        dest="private",
        action="store_true",
        default=False,
        help="create or target a private Hugging Face Hub repository",
    )
    upload.add_argument(
        "--hf-token",
        default=None,
        help="optional Hugging Face token (falls back to HF_TOKEN, HUGGING_FACE_HUB_TOKEN, or cached login)",
    )
    upload.add_argument(
        "--commit-message",
        "--upload-commit-message",
        dest="commit_message",
        default=None,
        help="optional commit message for Hugging Face Hub upload",
    )

    profile = subparsers.add_parser("profile", help="build the model profile")
    profile.add_argument("--config", required=True, help="the model config.json")
    profile.add_argument("--index", required=True, help="the converted output index")
    profile.add_argument("--out", required=True, help="profile.json path to write")

    subparsers.add_parser("dwq", help="the resource-gated DWQ entry point")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        return _convert(args)
    if args.command == "validate":
        return _validate(args)
    if args.command == "upload":
        return _upload(args)
    if args.command == "profile":
        return _profile(args)
    if args.command == "dwq":
        return _dwq()
    parser.error(f"unknown command {args.command}")  # pragma: no cover
    return 2


def _progress(stage: str, shard: str, done: int, total: int, size: int) -> None:
    label = {
        "start": "converting",
        "tensors": "progress ",
        "done": "written  ",
    }[stage]
    print(
        f"[{label}] {shard}: {done} of {total} emitted tensors, {size} bytes",
        flush=True,
    )


def _convert(args) -> int:
    from convert.convert.upload import redact_token, resolve_hf_token

    manifest = args.manifest
    preset = args.preset
    if preset is None and args.manifest is None:
        preset = "q4"

    print(f"source   : {args.source}", flush=True)
    print(f"out      : {args.out}", flush=True)
    print(f"manifest : {manifest or 'auto'}", flush=True)
    if preset is not None:
        print(f"preset   : {preset}", flush=True)
    if args.preserve_sensitive is not None:
        print(f"preserve : {args.preserve_sensitive}", flush=True)
    print(f"method   : {args.method}", flush=True)
    if args.hadamard:
        print("hadamard : r1 (block_size=128)", flush=True)
    if args.speculator is not None:
        print(f"speculator: {args.speculator}", flush=True)
    if args.bundle_drafter is not None:
        print(f"drafter  : {args.bundle_drafter}", flush=True)
    if args.no_mtp:
        print("mtp      : disabled (--no-mtp)", flush=True)
    elif args.keep_mtp:
        print("mtp      : retained (--keep-mtp)", flush=True)
    if args.upload_repo is not None:
        print(f"upload   : {args.upload_repo}", flush=True)
    if args.upload_collection is not None:
        print(f"collection: {args.upload_collection}", flush=True)

    resolved_token = resolve_hf_token(args.hf_token)
    try:
        summary = convert_model(
            args.source,
            args.out,
            manifest,
            progress=_progress,
            preset=preset,
            bits=args.bits,
            group_size=args.group_size,
            preserve_sensitive=args.preserve_sensitive,
            rules=tuple(args.rule or ()),
            method=args.method,
            hadamard=args.hadamard,
            calibration_data=args.calibration_data,
            calibration_samples=args.calibration_samples,
            calibration_seq_len=args.calibration_seq_len,
            calibration_cache_dir=args.calibration_cache_dir,
            speculator=args.speculator,
            bundle_drafter=args.bundle_drafter,
            source_repo=args.source_repo,
            speculator_source_repo=args.speculator_source_repo,
            keep_mtp=True if args.keep_mtp else (False if args.no_mtp else None),
            upload_repo=args.upload_repo,
            hf_token=args.hf_token,
            upload_private=args.upload_private,
            upload_commit_message=args.upload_commit_message,
            upload_collection=args.upload_collection,
        )
    except Exception as exc:  # noqa: BLE001 - a refusal is the command's product
        detail = redact_token(str(exc), resolved_token)
        print(f"convert refused: {detail}", file=sys.stderr, flush=True)
        return 1
    mtp_info = summary.get("mtp")
    if isinstance(mtp_info, dict):
        state = "kept" if mtp_info.get("retained") else "dropped"
        print(
            f"mtp      : {state} ({mtp_info.get('tensor_count', 0)} tensors, {mtp_info.get('reason')})",
            flush=True,
        )
    print(json.dumps(summary, indent=2), flush=True)
    print(
        f"index    : {Path(args.out) / INDEX_NAME}",
        flush=True,
    )
    print(
        f"profile  : {Path(args.out) / PROFILE_NAME}",
        flush=True,
    )
    return 0


def _validate(args) -> int:
    findings = validate_output(args.out)
    if not findings:
        print(f"ok: {args.out} satisfies every checked rule", flush=True)
        return 0
    for finding in findings:
        print(str(finding), file=sys.stderr, flush=True)
    print(f"{len(findings)} finding(s)", file=sys.stderr, flush=True)
    return 1


def _upload(args) -> int:
    from convert.convert.upload import (
        redact_token,
        resolve_hf_token,
        upload_model_dir,
    )

    print(f"out      : {args.out}", flush=True)
    print(f"upload   : {args.upload_repo}", flush=True)
    if args.upload_collection is not None:
        print(f"collection: {args.upload_collection}", flush=True)

    resolved_token = resolve_hf_token(args.hf_token)
    try:
        result = upload_model_dir(
            args.out,
            args.upload_repo,
            token=args.hf_token,
            private=args.private,
            commit_message=args.commit_message,
            collection_slug=args.upload_collection,
        )
    except Exception as exc:  # noqa: BLE001 - a refusal is the command's product
        detail = redact_token(str(exc), resolved_token)
        print(f"upload refused: {detail}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, indent=2), flush=True)
    return 0


def _profile(args) -> int:
    from convert.convert.profile import build_profile, load_config

    try:
        config = load_config(args.config)
        index = json.loads(Path(args.index).read_text(encoding="utf-8"))
        profile = build_profile(config, index, runtime_files=())
    except Exception as exc:  # noqa: BLE001 - a refusal is the command's product
        print(f"profile refused: {exc}", file=sys.stderr, flush=True)
        return 1
    Path(args.out).write_text(
        json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"profile written: {args.out}", flush=True)
    return 0


def _dwq() -> int:
    print("dwq refused: the resource gate is open", file=sys.stderr, flush=True)
    for name in DWQ_UNSET_INPUTS:
        print(f"  unset resource input: {name}", file=sys.stderr, flush=True)
    print(
        "no calibration run, no teacher pass and no output were performed",
        file=sys.stderr,
        flush=True,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
