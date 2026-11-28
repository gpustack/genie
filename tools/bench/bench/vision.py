"""Deterministic synthetic PNG generation and multimodal capability checks."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import struct
import zlib

from .config import ENGINE_REPOS


DEFAULT_VISION_SIZE = (1024, 1024)
DEFAULT_VISION_PROMPT = (
    "Describe the 4 colored quadrants (top-left, top-right, bottom-left, bottom-right), "
    "the top bar, and the center shape concisely."
)
DEFAULT_VISION_FOLLOWUP_PROMPT = (
    "In one short sentence, which quadrant is blue and what color is the center square?"
)


def parse_vision_size(raw: str) -> tuple[int, int]:
    """Parse a `WxH` image dimension string (e.g. `1024x1024` or `1280x720`)."""

    text = raw.strip().lower()
    if "x" not in text:
        raise ValueError(f"invalid vision size {raw!r}; expected WIDTHxHEIGHT (e.g. 1024x1024)")
    left, right = text.split("x", 1)
    try:
        width = int(left)
        height = int(right)
    except ValueError as exc:
        raise ValueError(f"invalid vision size {raw!r}; width and height must be integers") from exc
    if width < 32 or height < 32:
        raise ValueError(f"vision size {width}x{height} must be at least 32x32")
    return width, height


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def make_synthetic_png(width: int, height: int, *, salt: str | int = 0) -> bytes:
    """Build a deterministic high-contrast RGB PNG in pure Python with zero external deps.

    Layout:
    - Top header bar (dark slate with a bright cyan bottom rule)
    - Four high-contrast quadrants below the header:
      * Top-Left: crimson red with horizontal table lines
      * Top-Right: emerald green with vertical column dividers
      * Bottom-Left: cobalt blue with grid lines
      * Bottom-Right: golden yellow with horizontal stripes
    - Crisp white center square framed by a dark border
    - Deterministic 8x8 salt patch in the top-left corner derived from `salt` so cold
      requests carry distinct pixel digests without altering high-level semantics.
    """

    if width < 32 or height < 32:
        raise ValueError(f"synthetic PNG dimensions must be >= 32x32, got {width}x{height}")

    header_h = max(16, height // 10)
    rule_h = max(2, height // 128)
    body_h = height - header_h
    mid_y = header_h + body_h // 2
    mid_x = width // 2

    box_half_w = max(8, width // 8)
    box_half_h = max(8, body_h // 6)
    border = max(2, min(width, height) // 128)
    cx0, cx1 = mid_x - box_half_w, mid_x + box_half_w
    cy0, cy1 = mid_y - box_half_h, mid_y + box_half_h

    # Palette (RGB)
    slate = bytes((28, 36, 48))
    cyan = bytes((40, 210, 235))
    red = bytes((215, 45, 45))
    red_line = bytes((150, 25, 25))
    green = bytes((35, 175, 65))
    green_line = bytes((20, 120, 42))
    blue = bytes((40, 95, 220))
    blue_line = bytes((24, 60, 155))
    yellow = bytes((235, 200, 30))
    yellow_line = bytes((175, 145, 18))
    white = bytes((250, 250, 250))
    ink = bytes((20, 20, 24))

    # Deterministic 8x8 salt patch (24 bytes per scanline for 8 pixels)
    digest = hashlib.sha256(f"genie-vision-salt:{salt}".encode("utf-8")).digest()
    salt_rows = [
        bytes(digest[(r * 3 + c) % len(digest)] for c in range(24))
        for r in range(8)
    ]

    # Reusable scanline templates (each starts with PNG filter byte 0x00)
    header_row = b"\x00" + slate * width
    rule_row = b"\x00" + cyan * width

    # Top-half left (red) / right (green)
    tr_seg = bytearray()
    col_step = max(16, (width - mid_x) // 6)
    for x in range(width - mid_x):
        tr_seg.extend(green_line if (x % col_step) < 2 else green)
    tr_bytes = bytes(tr_seg)
    top_plain = b"\x00" + (red * mid_x) + tr_bytes
    top_grid = b"\x00" + (red_line * mid_x) + tr_bytes

    # Bottom-half left (blue) / right (yellow)
    bl_seg = bytearray()
    bcol_step = max(16, mid_x // 6)
    for x in range(mid_x):
        bl_seg.extend(blue_line if (x % bcol_step) < 2 else blue)
    bl_bytes = bytes(bl_seg)
    bot_plain = b"\x00" + bl_bytes + (yellow * (width - mid_x))
    bot_grid = b"\x00" + (blue_line * mid_x) + (yellow_line * (width - mid_x))

    def _overlay_center_box(row: bytes, *, is_border: bool) -> bytes:
        inner_fill = ink * (cx1 - cx0) if is_border else (
            ink * border + white * max(0, (cx1 - cx0) - 2 * border) + ink * border
        )
        start = 1 + cx0 * 3
        end = 1 + cx1 * 3
        return row[:start] + inner_fill[: end - start] + row[end:]

    top_border_row = _overlay_center_box(top_plain, is_border=True)
    top_box_row = _overlay_center_box(top_plain, is_border=False)
    bot_border_row = _overlay_center_box(bot_plain, is_border=True)
    bot_box_row = _overlay_center_box(bot_plain, is_border=False)

    grid_step = max(16, body_h // 12)
    scanlines: list[bytes] = []
    for y in range(height):
        if y < 8:
            scanlines.append(b"\x00" + salt_rows[y] + header_row[1 + 24 :])
        elif y < header_h - rule_h:
            scanlines.append(header_row)
        elif y < header_h:
            scanlines.append(rule_row)
        elif y < mid_y:
            if cy0 <= y < cy0 + border:
                scanlines.append(top_border_row)
            elif cy0 + border <= y < mid_y:
                scanlines.append(top_box_row)
            elif ((y - header_h) % grid_step) < 2:
                scanlines.append(top_grid)
            else:
                scanlines.append(top_plain)
        else:
            if mid_y <= y < cy1 - border:
                scanlines.append(bot_box_row)
            elif cy1 - border <= y < cy1:
                scanlines.append(bot_border_row)
            elif ((y - mid_y) % grid_step) < 2:
                scanlines.append(bot_grid)
            else:
                scanlines.append(bot_plain)

    raw = b"".join(scanlines)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=1))
        + _png_chunk(b"IEND", b"")
    )


def png_to_data_url(png_bytes: bytes) -> str:
    """Encode raw PNG bytes as an OpenAI-compatible base64 data URL."""

    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def make_vision_messages(data_url: str, prompt_text: str = DEFAULT_VISION_PROMPT) -> list[dict]:
    """Build a single-turn OpenAI multimodal chat messages array."""

    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]


def make_vision_multiturn_messages(
    data_url: str,
    turn1_prompt: str,
    turn1_reply: str,
    turn2_prompt: str = DEFAULT_VISION_FOLLOWUP_PROMPT,
) -> list[dict]:
    """Build a two-turn OpenAI multimodal conversation reusing the exact same image."""

    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": turn1_prompt},
            ],
        },
        {"role": "assistant", "content": turn1_reply},
        {"role": "user", "content": turn2_prompt},
    ]


def _dir_has_vision_config(directory: Path) -> bool | None:
    """Return True/False if `config.json` exists and declares `vision_config`, else None."""

    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return bool(data.get("vision_config"))


def find_mmproj_sibling(gguf_path: Path) -> Path | None:
    """Look for a GGUF multimodal projector (`*mmproj*.gguf`) next to `gguf_path`."""

    parent = gguf_path.parent if gguf_path.is_file() else gguf_path
    if not parent.is_dir():
        return None
    for candidate in sorted(parent.glob("*.gguf")):
        if "mmproj" in candidate.name.lower() and candidate.is_file():
            return candidate
    return None


def detect_vision_capability(
    engine: str,
    model_path: Path | None,
    *,
    dry_run: bool = False,
) -> tuple[bool, str | None]:
    """Return `(supported, skip_reason)` for running vision suites on `(engine, model_path)`."""

    meta = ENGINE_REPOS.get(engine)
    support = meta.vision_support if meta else "unsupported"

    if support == "unsupported":
        if engine == "mlx-dspark":
            return (
                False,
                "mlx-dspark does not support multimodal image_url inputs (drops image parts)",
            )
        if engine == "mlx-lm":
            return (
                False,
                "mlx-lm server does not serve vision_tower for this checkpoint (text-only)",
            )
        if engine == "uzu":
            return (
                False,
                "uzu server does not support image_url content parts",
            )
        return False, f"{engine} does not support multimodal vision inputs"

    if model_path is None:
        return False, f"no model path resolved for {engine}"

    if support == "mmproj":
        if dry_run and not model_path.exists():
            return False, f"{engine} requires a matching mmproj GGUF file for vision inputs"
        mmproj = find_mmproj_sibling(model_path)
        if mmproj is None:
            return (
                False,
                f"{engine} requires an mmproj GGUF beside {model_path.name} (none cached)",
            )
        return True, None

    if support in ("native", "mlx-or-mmproj"):
        if model_path.is_dir():
            has_vc = _dir_has_vision_config(model_path)
            if has_vc is False:
                return False, f"model directory {model_path.name} has no vision_config"
            return True, None
        if model_path.is_file() and model_path.suffix.lower() == ".gguf":
            if find_mmproj_sibling(model_path) is not None:
                return True, None
            return (
                False,
                f"{engine} GGUF {model_path.name} has no mmproj sibling "
                "(pass an MLX VLM directory via --model-dir to enable vision)",
            )
        if dry_run:
            return True, None
        return True, None

    return False, f"unrecognized vision capability {support!r} for {engine}"


def is_vision_unsupported_error(status_code: int, body: str) -> bool:
    """Detect HTTP error responses indicating the server lacks vision/image_url support."""

    if status_code not in (400, 404, 422, 500, 501):
        return False
    lowered = body.lower()
    markers = (
        "image_url",
        "image input is not supported",
        "mmproj",
        "only 'text' content type is supported",
        "unsupported message content part",
        "multimodal",
        "vision is not supported",
        "does not support image",
    )
    return any(marker in lowered for marker in markers)
