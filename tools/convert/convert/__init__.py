"""Development-only converter package for the genie model lane.

The converter is a Python development tool. It is not part of the
shipped binary, it creates no Python binding, and it adds no Cargo
workspace member. Nothing in this package runs at build time.

The quantization set has exactly one source: `manifest.toml`, parsed by
`manifest.py`. No shape test may stand in for it.

`classify.py` applies the exclusion set before any manifest pattern and
then assigns every remaining key exactly one class. Both modules declare
their public names here, which is what makes them reachable.
"""

from .classify import (
    AmbiguousKeyError,
    Classification,
    ClassificationError,
    EXCLUDED,
    EXCLUDED_PREFIX,
    KEYS_FIXTURE_PATH,
    PRESERVED,
    QUANTIZED,
    UnknownKeyError,
    classify_key,
    classify_keys,
    load_keys,
)
from .manifest import (
    MANIFEST_PATH,
    PRESERVED_CLASS,
    PREDICTION_PREFIX,
    QUANTIZED_CLASSES,
    VISION_PREFIX,
    Manifest,
    ManifestError,
    Match,
    load as load_manifest,
    validate_against_keys,
)

__all__ = [
    "AmbiguousKeyError",
    "Classification",
    "ClassificationError",
    "EXCLUDED",
    "EXCLUDED_PREFIX",
    "KEYS_FIXTURE_PATH",
    "MANIFEST_PATH",
    "Match",
    "Manifest",
    "ManifestError",
    "PRESERVED",
    "PRESERVED_CLASS",
    "PREDICTION_PREFIX",
    "QUANTIZED",
    "QUANTIZED_CLASSES",
    "VISION_PREFIX",
    "UnknownKeyError",
    "classify_key",
    "classify_keys",
    "load_keys",
    "load_manifest",
    "validate_against_keys",
]
