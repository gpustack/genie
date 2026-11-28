"""Manifest parsing, content digest, pattern semantics, and precision policies.

The manifest is the only source of the quantization set. No shape test
may stand in for it, anywhere.

Pattern semantics are `fnmatch.fnmatchcase` against the full tensor key
and nothing else. Matching is therefore case-sensitive, and a single
star crosses dots as well as one name segment. No regular expression is
accepted and no case folding is applied, so a manifest cannot mean one
thing to the writer and another to the checker.

Mixed-precision presets (`q4`, `q4-dynamic`, `q5`, `q6`, `q8`) and repeatable
`--rule <pattern>:<4|5|6|8|bf16>` overrides resolve on top of the manifest
classification while keeping excluded (`mtp.*`) and vision (`model.visual.*`)
guards intact.

Every expected failure is a returned `ManifestError`. Malformed input
raises nothing else.
"""

from __future__ import annotations

import fnmatch
import hashlib
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# The quantized classes, in manifest order. A pattern belongs to exactly
# one of them, or to `preserve`.
QUANTIZED_CLASSES = (
    "linear_attention_projection",
    "full_attention_projection",
    "common_projection",
    "embedding_and_head",
)
INKLING2_MODEL_TYPE = "inkling2_loop"
INKLING2_QUANTIZED_CLASSES = (
    "moe_expert_projection",
    "attention_projection",
    "embedding_and_head",
)
QUANTIZED_CLASSES_BY_MODEL_TYPE = {
    "qwen3_5": QUANTIZED_CLASSES,
    INKLING2_MODEL_TYPE: INKLING2_QUANTIZED_CLASSES,
}
PRESERVED_CLASS = "preserve"
EXCLUDED_CLASS = "exclude"

# CF-3 excludes the vision tower by an explicit rule rather than by its
# shapes: 84 of the 111 vision two-dimensional weights have an input
# dimension divisible by 64, so a bare divisibility test would have
# quantized them. The prediction tower is excluded too.
VISION_PREFIX = "model.visual."
VISION_PREFIXES = ("model.visual.", "model.vision.", "vision_tower.")
PREDICTION_PREFIX = "mtp."

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "manifest.toml"
INKLING2_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "manifest_inkling2.toml"

SUPPORTED_BITS = (4, 5, 6, 8)
SUPPORTED_GROUP_SIZE = 64
PRESETS = (
    "q4",
    "q4-dynamic",
    "q5",
    "q5-dynamic",
    "q6",
    "q6-dynamic",
    "q8",
    "q8-dynamic",
)


class ManifestError(Exception):
    """A manifest is malformed, or breaks a rule against a real key set."""


@dataclass(frozen=True)
class Match:
    """One manifest class whose pattern matched a key."""

    class_name: str
    pattern: str


@dataclass(frozen=True)
class PrecisionRule:
    """One per-tensor precision override rule (`bits=None` means BF16)."""

    pattern: str
    bits: int | None


@dataclass(frozen=True)
class PrecisionPlan:
    """Resolved per-tensor precision assignment for a conversion run."""

    classification: object
    base_bits: int
    group_size: int
    bits_by_key: dict[str, int]
    overrides: dict[str, dict[str, int] | bool]
    preset: str | None = None

    @property
    def is_mixed(self) -> bool:
        return bool(self.overrides)


@dataclass(frozen=True)
class Manifest:
    """A parsed manifest and the digest of the exact bytes it came from."""

    version: int
    mode: str
    bits: int
    group_size: int
    quantized: tuple[tuple[str, tuple[str, ...]], ...]
    preserve: tuple[str, ...]
    digest: str
    source_name: str
    model_type: str = "qwen3_5"
    exclude: tuple[str, ...] = ()

    def is_excluded(self, key: str) -> bool:
        """Return True when `key` matches an explicit manifest `exclude` pattern."""
        return any(fnmatch.fnmatchcase(key, pattern) for pattern in self.exclude)

    def quantized_patterns(self, key: str) -> tuple[Match, ...]:
        """Return the quantized classes that select `key`."""
        return tuple(
            match for match in self.matches(key) if match.class_name != PRESERVED_CLASS
        )

    def matches(self, key: str) -> tuple[Match, ...]:
        """Return every class whose pattern matches `key`.

        The order is the manifest's own class order and then pattern
        order inside a class, so a report names them deterministically.
        """
        found: list[Match] = []
        for class_name, patterns in self.quantized:
            for pattern in patterns:
                if fnmatch.fnmatchcase(key, pattern):
                    found.append(Match(class_name, pattern))
        for pattern in self.preserve:
            if fnmatch.fnmatchcase(key, pattern):
                found.append(Match(PRESERVED_CLASS, pattern))
        return tuple(found)


def default_manifest_path_for_config(config: dict) -> Path:
    """Return the committed manifest path matching `config`'s model_type."""
    if isinstance(config, dict) and config.get("model_type") == INKLING2_MODEL_TYPE:
        return INKLING2_MANIFEST_PATH
    return MANIFEST_PATH


def load(path: Path | str = MANIFEST_PATH) -> Manifest:
    """Parse a manifest and record the digest of its exact bytes.

    The file is read once. The digest is taken over those exact bytes
    and the parse consumes the same bytes, so the recorded digest is the
    file's identity and never a hash of a normalized object.
    """
    target = Path(path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest: {exc}") from None

    digest = hashlib.sha256(raw).hexdigest()

    try:
        document = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ManifestError(f"{target.name} is not valid TOML: {exc}") from None

    return _build(document, digest, target.name)


def manifest_for_text_only(manifest: Manifest) -> Manifest:
    """Adapt a VLM manifest to also cover text-only `model.*` tensor keys.

    Text-only `Qwen3_5ForCausalLM` checkpoints omit the `.language_model.`
    segment (`model.embed_tokens.weight`, `model.layers.*`, `model.norm.weight`).
    Patterns already without that segment (such as `lm_head.weight` or
    `*.input_layernorm.weight`) stay untouched.
    """

    def _expand(patterns: tuple[str, ...]) -> tuple[str, ...]:
        expanded: list[str] = []
        seen: set[str] = set()
        for pattern in patterns:
            if pattern not in seen:
                expanded.append(pattern)
                seen.add(pattern)
            if pattern.startswith("model.language_model."):
                alt = "model." + pattern[len("model.language_model.") :]
                if alt not in seen:
                    expanded.append(alt)
                    seen.add(alt)
        return tuple(expanded)

    return Manifest(
        version=manifest.version,
        mode=manifest.mode,
        bits=manifest.bits,
        group_size=manifest.group_size,
        quantized=tuple(
            (name, _expand(patterns)) for name, patterns in manifest.quantized
        ),
        preserve=_expand(manifest.preserve),
        digest=manifest.digest,
        source_name=manifest.source_name,
    )


def manifest_with_mtp(manifest: Manifest) -> Manifest:
    """Extend a `qwen3_5` manifest to classify native `mtp.*` head tensors.

    Linear projections (`mtp.fc`, `mtp.layers.*.self_attn.*_proj`, and
    `mtp.layers.*.mlp.*_proj`) join their matching quantized classes while
    the MTP RMSNorm weights stay preserved verbatim in BF16.
    """
    mtp_quant_by_class: dict[str, tuple[str, ...]] = {
        "full_attention_projection": (
            "mtp.layers.*.self_attn.q_proj.weight",
            "mtp.layers.*.self_attn.k_proj.weight",
            "mtp.layers.*.self_attn.v_proj.weight",
            "mtp.layers.*.self_attn.o_proj.weight",
        ),
        "common_projection": (
            "mtp.fc.weight",
            "mtp.layers.*.mlp.gate_proj.weight",
            "mtp.layers.*.mlp.up_proj.weight",
            "mtp.layers.*.mlp.down_proj.weight",
        ),
    }
    mtp_preserve = (
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
    )

    def _append(existing: tuple[str, ...], extra: tuple[str, ...]) -> tuple[str, ...]:
        merged = list(existing)
        seen = set(existing)
        for pattern in extra:
            if pattern not in seen:
                merged.append(pattern)
                seen.add(pattern)
        return tuple(merged)

    return Manifest(
        version=manifest.version,
        mode=manifest.mode,
        bits=manifest.bits,
        group_size=manifest.group_size,
        quantized=tuple(
            (name, _append(patterns, mtp_quant_by_class.get(name, ())))
            for name, patterns in manifest.quantized
        ),
        preserve=_append(manifest.preserve, mtp_preserve),
        digest=manifest.digest,
        source_name=manifest.source_name,
        model_type=manifest.model_type,
        exclude=manifest.exclude,
    )


def parse_rule(spec: str) -> PrecisionRule:
    """Parse one `--rule <pattern>:<4|5|6|8|bf16>` specification."""
    if not isinstance(spec, str) or ":" not in spec:
        raise ManifestError(
            f"invalid rule '{spec}'; expected '<pattern>:<4|5|6|8|bf16>'"
        )
    pattern, _, target = spec.rpartition(":")
    pattern = pattern.strip()
    target = target.strip().lower()
    if not pattern:
        raise ManifestError(
            f"invalid rule '{spec}'; pattern must be non-empty"
        )
    if target == "bf16":
        return PrecisionRule(pattern=pattern, bits=None)
    if target in ("4", "5", "6", "8"):
        return PrecisionRule(pattern=pattern, bits=int(target))
    raise ManifestError(
        f"invalid rule '{spec}'; target precision must be one of 4, 5, 6, 8, or bf16"
    )


def _boundary_and_gate_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for embeddings, output head, and GDN decay/update gates."""
    return [
        PrecisionRule("model.language_model.embed_tokens.weight", bits),
        PrecisionRule("model.embed_tokens.weight", bits),
        PrecisionRule("lm_head.weight", bits),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.in_proj_a.weight", bits
        ),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.in_proj_b.weight", bits
        ),
        PrecisionRule("model.layers.*.linear_attn.in_proj_a.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_b.weight", bits),
    ]


def _attention_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for full self-attention projections (including optional MTP head)."""
    return [
        PrecisionRule(
            "model.language_model.layers.*.self_attn.*_proj.weight", bits
        ),
        PrecisionRule("model.layers.*.self_attn.*_proj.weight", bits),
        PrecisionRule("mtp.layers.*.self_attn.*_proj.weight", bits),
        PrecisionRule("mtp.fc.weight", bits),
    ]


def _boundary_mlp_and_gdn_out_rules(
    bits: int | None, *, num_hidden_layers: int | None
) -> list[PrecisionRule]:
    """Rules for first/last MLP layers and GDN output projections."""
    rules: list[PrecisionRule] = [
        PrecisionRule(
            "model.language_model.layers.0.mlp.*_proj.weight", bits
        ),
        PrecisionRule("model.layers.0.mlp.*_proj.weight", bits),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.out_proj.weight", bits
        ),
        PrecisionRule("model.layers.*.linear_attn.out_proj.weight", bits),
    ]
    if num_hidden_layers is not None and num_hidden_layers > 0:
        last = num_hidden_layers - 1
        rules.append(
            PrecisionRule(
                f"model.language_model.layers.{last}.mlp.*_proj.weight", bits
            )
        )
        rules.append(
            PrecisionRule(f"model.layers.{last}.mlp.*_proj.weight", bits)
        )
    return rules


def _inkling2_boundary_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Inkling-2-Mini embeddings and output head."""
    return [
        PrecisionRule("model.llm.embed.weight", bits),
        PrecisionRule("model.llm.unembed.weight", bits),
        PrecisionRule("model.llm.embed_tokens.weight", bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _inkling2_attention_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Inkling-2-Mini attention projections."""
    return [
        PrecisionRule("model.llm.layers.*.attn.wq_du.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wk_dv.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wv_dv.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wo_ud.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wr_du.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.gate_attn.weight", bits),
    ]


def build_preset_rules(
    preset: str,
    *,
    num_hidden_layers: int | None = None,
    model_type: str = "qwen3_5",
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a named precision preset."""
    if preset not in PRESETS:
        raise ManifestError(
            f"unknown preset '{preset}'; expected one of {', '.join(PRESETS)}"
        )
    if preset == "q4":
        return 4, ()
    if preset == "q5":
        return 5, ()
    if preset == "q6":
        return 6, ()
    if preset == "q8":
        return 8, ()

    if model_type == INKLING2_MODEL_TYPE:
        if preset == "q4-dynamic":
            # MoE experts at Q4G64; attention projections at Q6G64; embed/unembed at Q8G64.
            rules = [
                *_inkling2_boundary_rules(8),
                *_inkling2_attention_rules(6),
            ]
            return 4, tuple(rules)
        if preset == "q5-dynamic":
            # MoE experts at Q5G64; attention projections & embed/unembed at Q8G64.
            rules = [
                *_inkling2_boundary_rules(8),
                *_inkling2_attention_rules(8),
            ]
            return 5, tuple(rules)
        if preset == "q6-dynamic":
            # MoE experts at Q6G64; attention projections & embed/unembed at Q8G64.
            rules = [
                *_inkling2_boundary_rules(8),
                *_inkling2_attention_rules(8),
            ]
            return 6, tuple(rules)
        # `q8-dynamic`: MoE experts & attention at Q8G64; embed/unembed in BF16.
        return 8, tuple(_inkling2_boundary_rules(None))

    if preset == "q4-dynamic":
        # Unsloth-Dynamic-aligned mixed precision on top of Q4G64.
        rules = [
            *_boundary_and_gate_rules(8),
            *_attention_rules(6),
            *_boundary_mlp_and_gdn_out_rules(
                6, num_hidden_layers=num_hidden_layers
            ),
        ]
        return 4, tuple(rules)

    if preset == "q5-dynamic":
        # Mixed precision on top of Q5G64: 8-bit boundary/gates/attention, 6-bit out_proj & first/last MLP.
        rules = [
            *_boundary_and_gate_rules(8),
            *_attention_rules(8),
            *_boundary_mlp_and_gdn_out_rules(
                6, num_hidden_layers=num_hidden_layers
            ),
        ]
        return 5, tuple(rules)

    if preset == "q6-dynamic":
        # Mixed precision on top of Q6G64: 8-bit boundary/gates/attention/out_proj & first/last MLP.
        rules = [
            *_boundary_and_gate_rules(8),
            *_attention_rules(8),
            *_boundary_mlp_and_gdn_out_rules(
                8, num_hidden_layers=num_hidden_layers
            ),
        ]
        return 6, tuple(rules)

    # `q8-dynamic`: near-lossless Q8G64 with unquantized BF16 embeddings, head, and GDN gates.
    return 8, tuple(_boundary_and_gate_rules(None))


def module_base_name(weight_key: str) -> str:
    """Return the module path without its trailing `.weight`/`.blocks` or `_weight`/`_blocks` suffix."""
    for suffix in (".weight", "_weight", ".blocks", "_blocks"):
        if weight_key.endswith(suffix):
            return weight_key[: -len(suffix)]
    return weight_key


def _canonical_rule_key(weight_key: str) -> str:
    if weight_key.endswith(".blocks"):
        return weight_key[: -len(".blocks")] + ".weight"
    if weight_key.endswith("_blocks"):
        return weight_key[: -len("_blocks")] + "_weight"
    return weight_key


def resolve_precision_plan(
    classification,
    manifest: Manifest,
    *,
    preset: str | None = None,
    bits: int | None = None,
    group_size: int | None = None,
    rules: Sequence[str | PrecisionRule] = (),
    num_hidden_layers: int | None = None,
    allow_mtp: bool = False,
) -> PrecisionPlan:
    """Resolve per-tensor bit widths and overrides from manifest + preset + rules.

    Preset rules apply first, followed by explicit `--rule` arguments in order
    so later rules override earlier ones. Vision (`model.visual.*`) keys can
    never be quantized; `mtp.*` keys are guarded unless `allow_mtp=True`.
    """
    from .classify import Classification

    resolved_group_size = (
        manifest.group_size if group_size is None else group_size
    )
    if resolved_group_size != SUPPORTED_GROUP_SIZE:
        raise ManifestError(
            f"group_size must be {SUPPORTED_GROUP_SIZE}, got {resolved_group_size}"
        )

    preset_rules: tuple[PrecisionRule, ...] = ()
    if preset is not None:
        base_bits, preset_rules = build_preset_rules(
            preset,
            num_hidden_layers=num_hidden_layers,
            model_type=manifest.model_type,
        )
    else:
        base_bits = manifest.bits

    if bits is not None:
        base_bits = bits

    if base_bits not in SUPPORTED_BITS:
        raise ManifestError(
            f"bits must be one of {SUPPORTED_BITS}, got {base_bits}"
        )

    parsed_user_rules = tuple(
        rule if isinstance(rule, PrecisionRule) else parse_rule(rule)
        for rule in rules
    )

    # Guard against explicit user rules targeting forbidden towers for quantization.
    for rule in parsed_user_rules:
        if rule.bits is not None and (
            any(rule.pattern.startswith(p) for p in VISION_PREFIXES)
            or (not allow_mtp and rule.pattern.startswith(PREDICTION_PREFIX))
        ):
            raise ManifestError(
                f"rule '{rule.pattern}:{rule.bits}' cannot quantize "
                "vision or prediction tensors"
            )

    all_rules = preset_rules + parsed_user_rules

    originally_quantized = set(classification.quantized)
    bits_by_key: dict[str, int] = {
        key: base_bits for key in classification.quantized
    }
    preserved_list: list[str] = list(classification.preserved)
    preserved_set = set(preserved_list)
    demoted_to_bf16: set[str] = set()

    def _matches_rule(key: str, pattern: str) -> bool:
        if fnmatch.fnmatchcase(key, pattern):
            return True
        canon = _canonical_rule_key(key)
        return canon != key and fnmatch.fnmatchcase(canon, pattern)

    for rule in all_rules:
        if rule.bits is None:
            # Demote matching quantized keys to BF16 (preserved).
            for key in list(bits_by_key):
                if _matches_rule(key, rule.pattern):
                    del bits_by_key[key]
                    if key not in preserved_set:
                        preserved_list.append(key)
                        preserved_set.add(key)
                    if key in originally_quantized:
                        demoted_to_bf16.add(key)
        else:
            # Update matching quantized keys; promote demoted or non-vision keys.
            for key in list(bits_by_key):
                if _matches_rule(key, rule.pattern):
                    bits_by_key[key] = rule.bits
            for key in list(demoted_to_bf16):
                if _matches_rule(key, rule.pattern):
                    demoted_to_bf16.remove(key)
                    preserved_set.discard(key)
                    preserved_list = [k for k in preserved_list if k != key]
                    bits_by_key[key] = rule.bits

    final_quantized = tuple(
        key for key in classification.quantized if key in bits_by_key
    ) + tuple(
        key for key in bits_by_key if key not in originally_quantized
    )
    final_preserved = tuple(preserved_list)

    overrides: dict[str, dict[str, int] | bool] = {}
    for key in sorted(final_quantized):
        key_bits = bits_by_key[key]
        if key_bits != base_bits:
            overrides[module_base_name(key)] = {
                "bits": key_bits,
                "group_size": resolved_group_size,
            }
    for key in sorted(demoted_to_bf16):
        overrides[module_base_name(key)] = False

    updated_classification = Classification(
        excluded=classification.excluded,
        quantized=final_quantized,
        preserved=final_preserved,
    )
    return PrecisionPlan(
        classification=updated_classification,
        base_bits=base_bits,
        group_size=resolved_group_size,
        bits_by_key=bits_by_key,
        overrides=overrides,
        preset=preset,
    )


def validate_against_keys(
    manifest: Manifest, keys, *, allow_mtp: bool = False
) -> None:
    """Check a manifest against a real key set.

    Two rules reject it. No quantized pattern may select a vision tensor
    (or a prediction tensor unless `allow_mtp=True`), because those towers
    are gated by rule and not by shape. And no two quantized patterns may
    both match one key, because that key would then have no single
    quantized class.

    A failure names the offending key, or both offending patterns.
    """
    for key in keys:
        selected = manifest.quantized_patterns(key)
        if not selected:
            continue

        first = selected[0]
        if any(key.startswith(prefix) for prefix in VISION_PREFIXES):
            raise ManifestError(
                f"quantized pattern '{first.pattern}' in class "
                f"'{first.class_name}' selects the vision tensor '{key}'"
            )
        if not allow_mtp and key.startswith(PREDICTION_PREFIX):
            raise ManifestError(
                f"quantized pattern '{first.pattern}' in class "
                f"'{first.class_name}' selects the prediction tensor '{key}'"
            )

        if len(selected) > 1:
            second = selected[1]
            raise ManifestError(
                f"quantized patterns overlap on '{key}': "
                f"'{first.pattern}' in class '{first.class_name}' and "
                f"'{second.pattern}' in class '{second.class_name}'"
            )


def _build(document: dict, digest: str, source_name: str) -> Manifest:
    if not document:
        raise ManifestError(f"{source_name}: the manifest is empty")

    if "model_type" in document:
        model_type = _require_str(document, "model_type", source_name)
        if model_type not in QUANTIZED_CLASSES_BY_MODEL_TYPE:
            raise ManifestError(
                f"{source_name}: unsupported manifest model_type {model_type!r}; "
                f"expected one of {sorted(QUANTIZED_CLASSES_BY_MODEL_TYPE)}"
            )
    else:
        model_type = "qwen3_5"

    expected_classes = QUANTIZED_CLASSES_BY_MODEL_TYPE[model_type]
    known = set(expected_classes) | {
        PRESERVED_CLASS,
        "version",
        "mode",
        "bits",
        "group_size",
    }
    if "model_type" in document:
        known.add("model_type")
    if model_type != "qwen3_5" or EXCLUDED_CLASS in document:
        if model_type != "qwen3_5":
            known.add(EXCLUDED_CLASS)
    unknown = sorted(set(document) - known)
    if unknown:
        raise ManifestError(
            f"{source_name}: unknown manifest key(s): {', '.join(unknown)}"
        )

    version = _require_int(document, "version", source_name)
    if version < 1:
        raise ManifestError(
            f"{source_name}: 'version' must be 1 or greater, got {version}"
        )

    mode = _require_str(document, "mode", source_name)
    bits = _require_int(document, "bits", source_name)
    if bits < 1:
        raise ManifestError(f"{source_name}: 'bits' must be 1 or greater, got {bits}")

    group_size = _require_int(document, "group_size", source_name)
    if group_size < 1:
        raise ManifestError(
            f"{source_name}: 'group_size' must be 1 or greater, got {group_size}"
        )

    quantized = tuple(
        (name, _require_patterns(document, name, source_name))
        for name in expected_classes
    )
    preserve = _require_patterns(document, PRESERVED_CLASS, source_name)
    exclude = (
        _require_patterns(document, EXCLUDED_CLASS, source_name)
        if EXCLUDED_CLASS in document
        else ()
    )

    return Manifest(
        version=version,
        mode=mode,
        bits=bits,
        group_size=group_size,
        quantized=quantized,
        preserve=preserve,
        digest=digest,
        source_name=source_name,
        model_type=model_type,
        exclude=exclude,
    )


def _require_int(document: dict, name: str, source_name: str) -> int:
    if name not in document:
        raise ManifestError(f"{source_name}: missing required key '{name}'")
    value = document[name]
    # `bool` is an `int` subclass, so it is rejected explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(
            f"{source_name}: '{name}' must be an integer, "
            f"got {type(value).__name__}"
        )
    return value


def _require_str(document: dict, name: str, source_name: str) -> str:
    if name not in document:
        raise ManifestError(f"{source_name}: missing required key '{name}'")
    value = document[name]
    if not isinstance(value, str) or not value:
        raise ManifestError(
            f"{source_name}: '{name}' must be a non-empty string"
        )
    return value


def _require_patterns(document: dict, name: str, source_name: str) -> tuple[str, ...]:
    if name not in document:
        raise ManifestError(f"{source_name}: missing required class '{name}'")
    value = document[name]
    if not isinstance(value, list) or not value:
        raise ManifestError(
            f"{source_name}: class '{name}' must be a non-empty list"
        )
    for pattern in value:
        if not isinstance(pattern, str) or not pattern:
            raise ManifestError(
                f"{source_name}: class '{name}' holds a pattern that is "
                "not a non-empty string"
            )
    return tuple(value)
