"""Quality gates for a painter's reply.

check(reply_text) -> (ok, reasons, image)
check_detailed(reply_text) -> GateResult with every number exposed (and .ok/.reasons/.image)

A reply passes if: it contains a complete <svg ...>...</svg>, the SVG is within MAX_SVG_CHARS, parses
and renders with paintkit.render, uses at most MAX_DISALLOWED elements outside the prompt's allow-list,
isn't blank (pixel std >= MIN_STD), and isn't one flat colour (dominant coarse colour <= MAX_DOMINANT).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from paintkit.kit import with_kit
from paintkit.prompt import ALLOWED_ELEMENTS, CANVAS, MAX_SVG_CHARS
from paintkit.render import HARMLESS, RenderError, parse_svg, render_svg_with_stats

MAX_DISALLOWED = 2      # tolerance for stray disallowed elements (title/desc/metadata never count)
MIN_STD = 6.0           # grey-level std (0-255) below this = blank
MAX_DOMINANT = 0.97     # share of pixels in the single most common coarse colour
QUANT_LEVELS = 8        # per channel, for the dominant-colour test (8 -> 512 bins)

_SVG_RE = re.compile(r"<svg\b.*?</svg\s*>", re.S | re.I)


@dataclass
class GateResult:
    ok: bool
    reasons: list = field(default_factory=list)
    image: object = None
    svg: str | None = None
    svg_chars: int = 0
    disallowed: dict = field(default_factory=dict)
    n_disallowed: int = 0
    pixel_std: float | None = None
    dominant_frac: float | None = None
    render_warnings: list = field(default_factory=list)

    def numbers(self):
        return {"ok": self.ok, "reasons": self.reasons, "svg_chars": self.svg_chars,
                "disallowed": self.disallowed, "n_disallowed": self.n_disallowed,
                "pixel_std": self.pixel_std, "dominant_frac": self.dominant_frac}


def extract_svg(text):
    """First complete <svg ...>...</svg> in a reply (code fences / chatter around it are ignored)."""
    if not isinstance(text, str):
        return None
    m = _SVG_RE.search(text)
    return m.group(0) if m else None


def _disallowed(root):
    allowed = set(ALLOWED_ELEMENTS)
    c = Counter()
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in allowed and tag not in HARMLESS:
            c[tag] += 1
    return dict(c)


def image_stats(image):
    a = np.asarray(image.convert("RGB"), dtype=np.float32)
    grey = a @ np.array([0.299, 0.587, 0.114], np.float32)
    std = float(grey.std())
    q = (a // (256 // QUANT_LEVELS)).astype(np.int32)
    codes = (q[..., 0] * QUANT_LEVELS + q[..., 1]) * QUANT_LEVELS + q[..., 2]
    dom = float(np.bincount(codes.ravel()).max() / codes.size)
    return std, dom


def check_detailed(text, size=CANVAS) -> GateResult:
    r = GateResult(ok=False)
    svg = extract_svg(text)
    if svg is None:
        low = text.lower() if isinstance(text, str) else ""
        r.reasons.append("no_svg: truncated (no </svg>)" if "<svg" in low else "no_svg")
        return r
    r.svg, r.svg_chars = svg, len(svg)
    if len(svg) > MAX_SVG_CHARS:
        r.reasons.append(f"too_long: {len(svg)} > {MAX_SVG_CHARS} chars")
    try:
        root = parse_svg(with_kit(svg))
    except RenderError as e:
        r.reasons.append(f"parse_error: {e}")
        return r
    r.disallowed = _disallowed(root)
    r.n_disallowed = sum(r.disallowed.values())
    if r.n_disallowed > MAX_DISALLOWED:
        r.reasons.append("disallowed_elements: " + ", ".join(f"{k}x{v}" for k, v in sorted(r.disallowed.items())))
    try:
        img, st = render_svg_with_stats(with_kit(svg), size)
    except RenderError as e:
        r.reasons.append(f"render_error: {e}")
        return r
    r.image, r.render_warnings = img, st["warnings"]
    r.pixel_std, r.dominant_frac = image_stats(img)
    if r.pixel_std < MIN_STD:
        r.reasons.append(f"blank: pixel std {r.pixel_std:.1f} < {MIN_STD}")
    elif r.dominant_frac > MAX_DOMINANT:
        r.reasons.append(f"flat: one colour covers {r.dominant_frac:.1%} > {MAX_DOMINANT:.0%}")
    r.ok = not r.reasons
    return r


def check(text, size=CANVAS):
    """-> (ok, reasons, image). image is None when the SVG couldn't be rendered."""
    r = check_detailed(text, size)
    return r.ok, r.reasons, r.image
