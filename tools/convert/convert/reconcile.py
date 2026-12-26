"""CF-2 and CF-4: the source total decomposed into its three causes.

The source total is smaller than the emitted total for two independent
reasons, and this module keeps them apart. The excluded prediction
tensors are removed, and the quantized modules occupy fewer bytes than
their bfloat16 sources. The decomposition is therefore

    source_total = excluded + reduction + preserved + quantized_output

where `reduction` is `quantized_source - quantized_output`, both measured
from real byte lengths rather than predicted from shapes. The `residual`
is what those four measured terms leave over, and a legal conversion has
a residual of zero.

Two things this module deliberately does not say. It does not claim a
quantization happened: a set whose emitted tensors keep their source
length reports a reduction of zero, which is a pass-through and not a
4-bit result. And it does not verify that the emitted tensors are
quantized correctly, because no quantization has run; it only accounts
for the bytes that exist.

Every figure is derived from an actual byte length. No byte total, layer
count or case count of any real model is written down here.

Expected failures are `ReconcileError`; malformed input raises nothing
else.
"""

from __future__ import annotations

from dataclasses import dataclass

from .classify import Classification

# CF-3: a quantized module of output width `out` and input width `in`
# emits a packed `.weight`, a `.scales` and a `.biases` tensor. MoE expert
# tensors named `*_weight` (e.g. Inkling-2-Mini `w13_weight`, `w2_weight`)
# emit `*_weight`, `*_scales` and `*_biases`.
PACKED_SUFFIX = ".weight"
SCALES_SUFFIX = ".scales"
BIASES_SUFFIX = ".biases"
UNDERSCORE_PACKED_SUFFIX = "_weight"
UNDERSCORE_SCALES_SUFFIX = "_scales"
UNDERSCORE_BIASES_SUFFIX = "_biases"
BLOCKS_SUFFIX = ".blocks"
UNDERSCORE_BLOCKS_SUFFIX = "_blocks"


class ReconcileError(Exception):
    """A source set and an emitted set cannot be reconciled."""


@dataclass(frozen=True)
class Reconciliation:
    """The measured decomposition, and whether it closes."""

    source_total: int
    excluded_bytes: int
    excluded_keys: tuple[str, ...]
    preserved_bytes: int
    preserved_source_bytes: int
    preserved_tensors: int
    quantized_source_bytes: int
    quantized_output_bytes: int
    quantized_modules: int
    reduction: int
    emitted_total: int
    residual: int

    @property
    def closes(self) -> bool:
        """True when the four measured terms account for the source total."""
        return self.residual == 0


def quantized_module_keys(weight_key: str) -> tuple[str, str, str]:
    """Return the three emitted keys of one quantized module.

    Supports standard `.weight` modules (emitting `.weight`, `.scales`,
    `.biases`), `_weight` MoE expert banks (emitting `_weight`, `_scales`,
    `_biases`), and MXFP4 `.blocks` / `_blocks` weights (emitting `.weight` /
    `_weight` + scales/biases).
    """
    if not isinstance(weight_key, str) or not weight_key:
        raise ReconcileError("a quantized module key is not a non-empty string")
    if weight_key.endswith(PACKED_SUFFIX):
        base = weight_key[: -len(PACKED_SUFFIX)]
        if not base:
            raise ReconcileError(
                f"quantized module key '{weight_key}' has no module name"
            )
        return (weight_key, f"{base}{SCALES_SUFFIX}", f"{base}{BIASES_SUFFIX}")
    if weight_key.endswith(UNDERSCORE_PACKED_SUFFIX):
        base = weight_key[: -len(UNDERSCORE_PACKED_SUFFIX)]
        if not base:
            raise ReconcileError(
                f"quantized module key '{weight_key}' has no module name"
            )
        return (
            weight_key,
            f"{base}{UNDERSCORE_SCALES_SUFFIX}",
            f"{base}{UNDERSCORE_BIASES_SUFFIX}",
        )
    if weight_key.endswith(BLOCKS_SUFFIX):
        base = weight_key[: -len(BLOCKS_SUFFIX)]
        if not base:
            raise ReconcileError(
                f"quantized module key '{weight_key}' has no module name"
            )
        return (
            f"{base}{PACKED_SUFFIX}",
            f"{base}{SCALES_SUFFIX}",
            f"{base}{BIASES_SUFFIX}",
        )
    if weight_key.endswith(UNDERSCORE_BLOCKS_SUFFIX):
        base = weight_key[: -len(UNDERSCORE_BLOCKS_SUFFIX)]
        if not base:
            raise ReconcileError(
                f"quantized module key '{weight_key}' has no module name"
            )
        return (
            f"{base}{UNDERSCORE_PACKED_SUFFIX}",
            f"{base}{UNDERSCORE_SCALES_SUFFIX}",
            f"{base}{UNDERSCORE_BIASES_SUFFIX}",
        )
    raise ReconcileError(
        f"quantized module key '{weight_key}' does not end in "
        f"'{PACKED_SUFFIX}', '{UNDERSCORE_PACKED_SUFFIX}', "
        f"'{BLOCKS_SUFFIX}', or '{UNDERSCORE_BLOCKS_SUFFIX}'"
    )


def reconcile(
    source: dict[str, int],
    emitted: dict[str, int],
    *,
    classification: Classification,
    promoted_preserved: dict[str, tuple[str, int]] | None = None,
    mxfp4_modules: set[str] | frozenset[str] | None = None,
) -> Reconciliation:
    """Decompose the source total against the emitted byte lengths.

    `source` maps each source key to its stored byte count and `emitted`
    maps each emitted key to the byte count it actually occupies. Both
    are measurements; nothing is derived from a shape here.

    When `promoted_preserved` is supplied, it maps preserved source keys whose
    representation changed (e.g. FP8/NVFP4/MXFP4/MXFP8/F16/F32 promoted to
    BF16) to `(emitted_name, expected_emitted_nbytes)` so the conversion byte
    delta is accounted for while still catching any missing or resized tensor
    in `residual`.
    """
    excluded = set(classification.excluded)
    quantized = tuple(classification.quantized)
    preserved = tuple(classification.preserved)
    promoted = promoted_preserved or {}

    for key in source:
        _check_length(source, key, "source")
        if key not in excluded and key not in _quantized_set(quantized) and key not in set(preserved):
            raise ReconcileError(
                f"source key '{key}' belongs to no class, so it cannot be "
                "reconciled"
            )
    for key in emitted:
        _check_length(emitted, key, "emitted")

    missing = sorted(
        key
        for key in tuple(excluded) + preserved + quantized
        if key not in source
    )
    if missing:
        raise ReconcileError(
            f"classified key '{missing[0]}' has no source byte count, so it "
            "cannot be reconciled"
        )

    quantized_emitted_scales = {
        quantized_module_keys(key)[1] for key in quantized
    }
    _reject_emitted_for_excluded(emitted, excluded, quantized_emitted_scales)

    preserved_emitted_names = tuple(
        promoted[key][0] if key in promoted else key for key in preserved
    )
    emitted_for = _emitted_by_module(
        emitted,
        quantized,
        preserved_emitted_names,
        mxfp4_modules=mxfp4_modules or frozenset(),
    )

    excluded_bytes = sum(source[key] for key in excluded)
    preserved_source_bytes = sum(source[key] for key in preserved)
    quantized_source_bytes = sum(source[key] for key in quantized)

    # A preserved tensor that never made it out contributes nothing, and
    # its expected bytes stay in the residual.
    preserved_bytes = 0
    promotion_delta = 0
    for key in preserved:
        if key in promoted:
            out_name, expected_nbytes = promoted[key]
            promotion_delta += source[key] - expected_nbytes
        else:
            out_name = key
        length = emitted.get(out_name)
        if length is not None:
            preserved_bytes += length

    quantized_output_bytes = sum(
        sum(emitted[key] for key in keys) for keys in emitted_for.values()
    )
    emitted_total = sum(emitted.values())
    accounted = preserved_bytes + quantized_output_bytes
    if accounted != emitted_total:
        raise ReconcileError(
            f"the emitted set holds {emitted_total} bytes, but the preserved "
            f"and quantized tensors account for {accounted}"
        )

    source_total = sum(source.values())
    reduction = (quantized_source_bytes - quantized_output_bytes) + promotion_delta
    residual = source_total - (
        excluded_bytes + reduction + preserved_bytes + quantized_output_bytes
    )

    return Reconciliation(
        source_total=source_total,
        excluded_bytes=excluded_bytes,
        excluded_keys=tuple(sorted(excluded)),
        preserved_bytes=preserved_bytes,
        preserved_source_bytes=preserved_source_bytes,
        preserved_tensors=len(preserved),
        quantized_source_bytes=quantized_source_bytes,
        quantized_output_bytes=quantized_output_bytes,
        quantized_modules=len(quantized),
        reduction=reduction,
        emitted_total=emitted_total,
        residual=residual,
    )


def _quantized_set(quantized: tuple[str, ...]) -> set[str]:
    return set(quantized)


def _check_length(lengths: dict[str, int], key: str, side: str) -> None:
    """Refuse one mapping whose byte count is not a natural number."""
    size = lengths[key]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ReconcileError(
            f"{side} key '{key}' has byte count {size!r}, which is not a "
            "non-negative integer"
        )


def _reject_emitted_for_excluded(
    emitted: dict[str, int],
    excluded,
    quantized_emitted_scales: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Refuse an emitted key that came from an excluded source key.

    A consumed source scale companion (e.g. MXFP4 `*.scales`) whose name is
    reused by the newly emitted affine `.scales` / `_scales` tensor of a
    quantized module is allowed because it is owned by that quantized module.
    """
    for key in emitted:
        if key in excluded and key not in quantized_emitted_scales:
            raise ReconcileError(
                f"excluded key '{key}' is present in the emitted set"
            )


def _emitted_by_module(
    emitted: dict[str, int],
    quantized: tuple[str, ...],
    preserved: tuple[str, ...],
    *,
    mxfp4_modules: set[str] | frozenset[str] = frozenset(),
) -> dict[str, tuple[str, ...]]:
    """Map each quantized module to the emitted keys it must hold (3 for affine, 2 for mxfp4)."""
    wanted: dict[str, tuple[str, ...]] = {}
    for key in quantized:
        w_key, s_key, b_key = quantized_module_keys(key)
        wanted[key] = (w_key, s_key) if key in mxfp4_modules else (w_key, s_key, b_key)
    accounted: set[str] = set()
    by_module: dict[str, tuple[str, ...]] = {}

    for key in quantized:
        keys = wanted[key]
        missing = [name for name in keys if name not in emitted]
        if missing:
            raise ReconcileError(
                f"quantized module '{key}' is missing its "
                f"'{missing[0]}' tensor"
            )
        by_module[key] = keys
        accounted.update(keys)

    # A preserved tensor is emitted under its own name, so it is
    # accounted for too. Anything left names no source key.
    accounted.update(preserved)
    stray = sorted(key for key in emitted if key not in accounted)
    if stray:
        raise ReconcileError(
            f"emitted key '{stray[0]}' belongs to no source key, so it is "
            "unaccounted for"
        )
    return by_module
