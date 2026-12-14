"""Small SVG renderer: pure Python + numpy + Pillow.

Supports exactly the subset in paintkit/prompt.py, because the judges' rerun (Halo Docker image) has no
SVG library and may install nothing. Anything outside the subset is skipped and counted, never fatal.

Pipeline: parse (xml.etree, DOCTYPE/ENTITY refused) -> walk the tree with a current transform and inherited
style -> each shape becomes polygons in device space -> a vectorised scanline rasteriser computes winding
numbers on a supersampled grid (nonzero / evenodd) -> coverage x paint (flat colour or gradient) is
alpha-composited (premultiplied float32) into the current layer. Groups/elements with opacity<1, a filter,
clip-path or mask get their own layer, which goes filter -> clip -> mask -> opacity into the parent.

Filters: a graph of primitives (in/in2/result, SourceGraphic/SourceAlpha) run on the device-pixel crop of
the filter region, in linearRGB (default) or sRGB per color-interpolation-filters. Pixel maths lives in
paintkit/filters.py: feTurbulence is the SVG 1.1 reference Perlin code, vectorised; feDisplacementMap,
feColorMatrix, feComponentTransfer, feComposite, feBlend, feMerge, feOffset, feFlood, feMorphology and
feGaussianBlur follow the spec and match resvg (except resvg's double-applied displacement scale).
clipPath (units, transform, clip-rule, nested clip-path) and mask (luminance, units, region) are supported.

Public API:
    render_svg(svg_text, size=512) -> PIL.Image (RGB, over white)
    render_svg_with_stats(svg_text, size=512) -> (PIL.Image, dict)
    RenderError
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
from PIL import Image

from paintkit import filters as fx

MAX_INPUT_CHARS = 200_000   # hard cap on what we even try to parse (gates use the tighter prompt cap)
MAX_ELEMENTS = 5_000
MAX_POINTS = 400_000        # total flattened points across the document
MAX_DEPTH = 64
SUPERSAMPLE = 3
FLATTEN_TOL = 0.08          # max chord error in final-pixel units

SVG_NS = "{http://www.w3.org/2000/svg}"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"

SHAPES = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path"}
CONTAINERS = {"svg", "g"}
PAINT_SERVERS = {"linearGradient", "radialGradient"}
HARMLESS = {"title", "desc", "metadata"}  # ignored silently, not counted as unsupported
FILTER_PRIMITIVES = {"feGaussianBlur", "feTurbulence", "feDisplacementMap", "feColorMatrix", "feComponentTransfer",
                     "feComposite", "feBlend", "feMerge", "feOffset", "feFlood", "feMorphology"}
FILTER_CHILDREN = {"feFuncR", "feFuncG", "feFuncB", "feFuncA", "feMergeNode"}
# referenced-only elements: never drawn where they appear in the tree
NON_RENDERING = {"defs", "stop", "filter", "clipPath", "mask"} | PAINT_SERVERS | FILTER_PRIMITIVES | FILTER_CHILDREN
SUPPORTED = SHAPES | CONTAINERS | NON_RENDERING

# filter safety limits (inputs beyond these are clamped or refused, never allowed to hang)
MAX_FILTER_PRIMITIVES = 32     # per <filter>; the rest are ignored
MAX_OCTAVES = 10               # numOctaves is clamped (octave 11+ adds < 1/8 of a 8-bit level)
MAX_BASE_FREQ = 1000.0         # larger baseFrequency is pure aliasing anyway
MAX_FILTER_WORK = 700e6        # weighted pixel ops per document (~10M per 0.1 s; real 300-mark paintings use 50-290M) -> RenderError
TURB_TILE = 128                # feTurbulence is cached per document in tiles of this many device pixels
MAX_TURB_TILES = 1024          # 256 KB each -> <= 256 MB; beyond that tiles are computed but not kept
FILTER_MARGIN = 96.0           # user units around the painted source that a filter may affect (approximation)
MAX_REF_DEPTH = 8              # nested clip-path / mask references
# resvg 0.4x (the fidelity reference) applies feDisplacementMap's `scale` twice (offset = scale^2 * (C - .5)).
# Browsers and the spec use scale once; so do we. Set True only to compare against resvg pixel-for-pixel.
RESVG_DISPLACEMENT_COMPAT = False


class RenderError(ValueError):
    """The input can't be rendered (not SVG, malformed XML, unsafe XML, too large, ...)."""


# --------------------------------------------------------------------------------------------------
# colours

NAMED_COLORS = {
    "aliceblue": (240, 248, 255), "antiquewhite": (250, 235, 215), "aqua": (0, 255, 255),
    "aquamarine": (127, 255, 212), "azure": (240, 255, 255), "beige": (245, 245, 220),
    "bisque": (255, 228, 196), "black": (0, 0, 0), "blanchedalmond": (255, 235, 205),
    "blue": (0, 0, 255), "blueviolet": (138, 43, 226), "brown": (165, 42, 42),
    "burlywood": (222, 184, 135), "cadetblue": (95, 158, 160), "chartreuse": (127, 255, 0),
    "chocolate": (210, 105, 30), "coral": (255, 127, 80), "cornflowerblue": (100, 149, 237),
    "cornsilk": (255, 248, 220), "crimson": (220, 20, 60), "cyan": (0, 255, 255),
    "darkblue": (0, 0, 139), "darkcyan": (0, 139, 139), "darkgoldenrod": (184, 134, 11),
    "darkgray": (169, 169, 169), "darkgreen": (0, 100, 0), "darkgrey": (169, 169, 169),
    "darkkhaki": (189, 183, 107), "darkmagenta": (139, 0, 139), "darkolivegreen": (85, 107, 47),
    "darkorange": (255, 140, 0), "darkorchid": (153, 50, 204), "darkred": (139, 0, 0),
    "darksalmon": (233, 150, 122), "darkseagreen": (143, 188, 143), "darkslateblue": (72, 61, 139),
    "darkslategray": (47, 79, 79), "darkslategrey": (47, 79, 79), "darkturquoise": (0, 206, 209),
    "darkviolet": (148, 0, 211), "deeppink": (255, 20, 147), "deepskyblue": (0, 191, 255),
    "dimgray": (105, 105, 105), "dimgrey": (105, 105, 105), "dodgerblue": (30, 144, 255),
    "firebrick": (178, 34, 34), "floralwhite": (255, 250, 240), "forestgreen": (34, 139, 34),
    "fuchsia": (255, 0, 255), "gainsboro": (220, 220, 220), "ghostwhite": (248, 248, 255),
    "gold": (255, 215, 0), "goldenrod": (218, 165, 32), "gray": (128, 128, 128),
    "grey": (128, 128, 128), "green": (0, 128, 0), "greenyellow": (173, 255, 47),
    "honeydew": (240, 255, 240), "hotpink": (255, 105, 180), "indianred": (205, 92, 92),
    "indigo": (75, 0, 130), "ivory": (255, 255, 240), "khaki": (240, 230, 140),
    "lavender": (230, 230, 250), "lavenderblush": (255, 240, 245), "lawngreen": (124, 252, 0),
    "lemonchiffon": (255, 250, 205), "lightblue": (173, 216, 230), "lightcoral": (240, 128, 128),
    "lightcyan": (224, 255, 255), "lightgoldenrodyellow": (250, 250, 210), "lightgray": (211, 211, 211),
    "lightgreen": (144, 238, 144), "lightgrey": (211, 211, 211), "lightpink": (255, 182, 193),
    "lightsalmon": (255, 160, 122), "lightseagreen": (32, 178, 170), "lightskyblue": (135, 206, 250),
    "lightslategray": (119, 136, 153), "lightslategrey": (119, 136, 153),
    "lightsteelblue": (176, 196, 222), "lightyellow": (255, 255, 224), "lime": (0, 255, 0),
    "limegreen": (50, 205, 50), "linen": (250, 240, 230), "magenta": (255, 0, 255),
    "maroon": (128, 0, 0), "mediumaquamarine": (102, 205, 170), "mediumblue": (0, 0, 205),
    "mediumorchid": (186, 85, 211), "mediumpurple": (147, 112, 219), "mediumseagreen": (60, 179, 113),
    "mediumslateblue": (123, 104, 238), "mediumspringgreen": (0, 250, 154),
    "mediumturquoise": (72, 209, 204), "mediumvioletred": (199, 21, 133), "midnightblue": (25, 25, 112),
    "mintcream": (245, 255, 250), "mistyrose": (255, 228, 225), "moccasin": (255, 228, 181),
    "navajowhite": (255, 222, 173), "navy": (0, 0, 128), "oldlace": (253, 245, 230),
    "olive": (128, 128, 0), "olivedrab": (107, 142, 35), "orange": (255, 165, 0),
    "orangered": (255, 69, 0), "orchid": (218, 112, 214), "palegoldenrod": (238, 232, 170),
    "palegreen": (152, 251, 152), "paleturquoise": (175, 238, 238), "palevioletred": (219, 112, 147),
    "papayawhip": (255, 239, 213), "peachpuff": (255, 218, 185), "peru": (205, 133, 63),
    "pink": (255, 192, 203), "plum": (221, 160, 221), "powderblue": (176, 224, 230),
    "purple": (128, 0, 128), "rebeccapurple": (102, 51, 153), "red": (255, 0, 0),
    "rosybrown": (188, 143, 143), "royalblue": (65, 105, 225), "saddlebrown": (139, 69, 19),
    "salmon": (250, 128, 114), "sandybrown": (244, 164, 96), "seagreen": (46, 139, 87),
    "seashell": (255, 245, 238), "sienna": (160, 82, 45), "silver": (192, 192, 192),
    "skyblue": (135, 206, 235), "slateblue": (106, 90, 205), "slategray": (112, 128, 144),
    "slategrey": (112, 128, 144), "snow": (255, 250, 250), "springgreen": (0, 255, 127),
    "steelblue": (70, 130, 180), "tan": (210, 180, 140), "teal": (0, 128, 128),
    "thistle": (216, 191, 216), "tomato": (255, 99, 71), "turquoise": (64, 224, 208),
    "violet": (238, 130, 238), "wheat": (245, 222, 179), "white": (255, 255, 255),
    "whitesmoke": (245, 245, 245), "yellow": (255, 255, 0), "yellowgreen": (154, 205, 50),
}

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _hsl_to_rgb(h, s, l):
    h = (h % 360) / 360.0
    def f(n):
        k = (n + h * 12) % 12
        a = s * min(l, 1 - l)
        return l - a * max(-1, min(k - 3, 9 - k, 1))
    return (f(0) * 255, f(8) * 255, f(4) * 255)


def parse_color(value, current_color=(0.0, 0.0, 0.0)):
    """Return (r, g, b, a) with r,g,b in 0..255 and a in 0..1, or None for 'none'/unparseable."""
    if value is None:
        return None
    v = value.strip().lower()
    if not v or v == "none":
        return None
    if v == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    if v == "currentcolor":
        return (*current_color, 1.0)
    if v.startswith("#"):
        h = v[1:]
        if not re.fullmatch(r"[0-9a-f]+", h):
            return None
        if len(h) in (3, 4):
            vals = [int(c * 2, 16) for c in h]
        elif len(h) in (6, 8):
            vals = [int(h[i:i + 2], 16) for i in range(0, len(h), 2)]
        else:
            return None
        a = vals[3] / 255.0 if len(vals) == 4 else 1.0
        return (float(vals[0]), float(vals[1]), float(vals[2]), a)
    m = re.fullmatch(r"(rgba?|hsla?)\((.*)\)", v)
    if m:
        kind, body = m.group(1), m.group(2)
        parts = [p for p in re.split(r"[\s,/]+", body.strip()) if p]
        if len(parts) < 3:
            return None
        try:
            def num(p):
                x = _num(p[:-1] if p.endswith("%") else p.replace("deg", ""))
                if x is None:
                    raise ValueError(p)
                return x
            a = 1.0
            if len(parts) >= 4:
                a = num(parts[3]) / 100.0 if parts[3].endswith("%") else num(parts[3])
            if kind.startswith("rgb"):
                rgb = [num(p) * 2.55 if p.endswith("%") else num(p) for p in parts[:3]]
            else:
                rgb = list(_hsl_to_rgb(num(parts[0]), num(parts[1]) / 100.0, num(parts[2]) / 100.0))
        except ValueError:
            return None
        rgb = [min(255.0, max(0.0, c)) for c in rgb]
        return (rgb[0], rgb[1], rgb[2], min(1.0, max(0.0, a)))
    if v in NAMED_COLORS:
        return (*map(float, NAMED_COLORS[v]), 1.0)
    return None


# --------------------------------------------------------------------------------------------------
# numbers, lengths, transforms

MAX_COORD = 1e6  # any number beyond this is treated as invalid (keeps inf/nan out of the maths)


def _num(text):
    """float() that rejects inf/nan and absurd magnitudes (returns None)."""
    try:
        x = float(text)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and abs(x) <= MAX_COORD else None


def _nums(text):
    out = [_num(t) for t in _NUM_RE.findall(text or "")]
    return out if all(x is not None for x in out) else None


def _float(v, default=0.0):
    if v is None:
        return default
    m = _NUM_RE.match(v.strip())
    x = _num(m.group(0)) if m else None
    return default if x is None else x


def _length(v, ref, default=0.0):
    """Parse a length; '%' is relative to ref. Units like px are ignored (treated as user units)."""
    if v is None:
        return default
    s = v.strip()
    m = _NUM_RE.match(s)
    x = _num(m.group(0)) if m else None
    if x is None:
        return default
    rest = s[m.end():].strip().lower()
    if rest == "%":
        return x * ref / 100.0
    return x * {"": 1, "px": 1, "pt": 4 / 3, "pc": 16, "mm": 3.7795, "cm": 37.795, "in": 96}.get(rest, 1)


def _frac(v, default):
    """objectBoundingBox-style number: '50%' -> 0.5, '0.5' -> 0.5."""
    if v is None:
        return default
    s = v.strip()
    m = _NUM_RE.match(s)
    x = _num(m.group(0)) if m else None
    if x is None:
        return default
    return x / 100.0 if s[m.end():].strip() == "%" else x


IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)  # (a,b,c,d,e,f): x' = a x + c y + e ; y' = b x + d y + f


def mat_mul(m1, m2):
    """m1 then applied after m2: returns m1 * m2 (apply m2 first)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + c1 * b2, b1 * a2 + d1 * b2, a1 * c2 + c1 * d2, b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1)


def mat_inv(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) < 1e-12:
        return None
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return (ia, ib, ic, id_, -(ia * e + ic * f), -(ib * e + id_ * f))


def mat_apply(m, pts):
    a, b, c, d, e, f = m
    x, y = pts[:, 0], pts[:, 1]
    return np.stack([a * x + c * y + e, b * x + d * y + f], axis=1)


def mat_scale(m):
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) or 1e-9


_TF_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", re.I)


def parse_transform(s):
    m = IDENTITY
    if not s:
        return m
    for name, args in _TF_RE.findall(s):
        n = _nums(args)
        if n is None:
            return IDENTITY if m == IDENTITY else m
        name = name.lower()
        t = None
        if name == "matrix" and len(n) == 6:
            t = tuple(n)
        elif name == "translate" and n:
            t = (1, 0, 0, 1, n[0], n[1] if len(n) > 1 else 0)
        elif name == "scale" and n:
            t = (n[0], 0, 0, n[1] if len(n) > 1 else n[0], 0, 0)
        elif name == "rotate" and n:
            r = math.radians(n[0])
            co, si = math.cos(r), math.sin(r)
            t = (co, si, -si, co, 0, 0)
            if len(n) >= 3:
                cx, cy = n[1], n[2]
                t = mat_mul(mat_mul((1, 0, 0, 1, cx, cy), t), (1, 0, 0, 1, -cx, -cy))
        elif name == "skewx" and n:
            t = (1, 0, math.tan(math.radians(n[0])), 1, 0, 0)
        elif name == "skewy" and n:
            t = (1, math.tan(math.radians(n[0])), 0, 1, 0, 0)
        if t is not None:
            m = mat_mul(m, t)
    return m


# --------------------------------------------------------------------------------------------------
# path data -> subpaths of points (user space)

_PATH_TOKEN = re.compile(r"([MmZzLlHhVvCcSsQqTtAa])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([\s,]+)|(.)")
_ARGC = {"m": 2, "l": 2, "h": 1, "v": 1, "c": 6, "s": 4, "q": 4, "t": 2, "a": 7, "z": 0}


class PathError(ValueError):
    pass


def tokenize_path(d):
    """Yield (cmd, [args]) with arc flags handled (they may be written without separators)."""
    out = []
    i, n = 0, len(d)
    cmd = None
    args = []
    flag_re = re.compile(r"[\s,]*([01])")
    num_re = re.compile(r"[\s,]*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
    while i < n:
        c = d[i]
        if c in "MmZzLlHhVvCcSsQqTtAa":
            if cmd is not None:
                out.append((cmd, args))
            cmd, args = c, []
            i += 1
            continue
        if c in " \t\r\n,":
            i += 1
            continue
        if cmd is None:
            raise PathError("path data must start with a command")
        # arc flags are args 3 and 4 (0-based) of each 7-tuple
        if cmd in "Aa" and len(args) % 7 in (3, 4):
            m = flag_re.match(d, i)
            if not m:
                raise PathError("bad arc flag")
            args.append(float(m.group(1)))
            i = m.end()
            continue
        m = num_re.match(d, i)
        if not m:
            raise PathError(f"unexpected character {c!r} in path data")
        x = _num(m.group(1))
        if x is None:
            raise PathError("number out of range in path data")
        args.append(x)
        i = m.end()
    if cmd is not None:
        out.append((cmd, args))
    return out


def _wang_n(ctrl_dev, degree, tol):
    """Number of segments needed to flatten a Bezier to tol (Wang's formula)."""
    p = ctrl_dev
    L = 0.0
    for i in range(len(p) - 2):
        dx = p[i][0] - 2 * p[i + 1][0] + p[i + 2][0]
        dy = p[i][1] - 2 * p[i + 1][1] + p[i + 2][1]
        L = max(L, math.hypot(dx, dy))
    n = math.ceil(math.sqrt(degree * (degree - 1) / 8.0 * L / tol)) if L > 0 else 1
    return max(1, min(n, 200))


def _cubic(p0, p1, p2, p3, scale, tol):
    n = _wang_n([(x * scale, y * scale) for x, y in (p0, p1, p2, p3)], 3, tol)
    t = np.linspace(0, 1, n + 1)[1:, None]
    mt = 1 - t
    P = [np.array(p) for p in (p0, p1, p2, p3)]
    return mt ** 3 * P[0] + 3 * mt * mt * t * P[1] + 3 * mt * t * t * P[2] + t ** 3 * P[3]


def _quad(p0, p1, p2, scale, tol):
    n = _wang_n([(x * scale, y * scale) for x, y in (p0, p1, p2)], 2, tol)
    t = np.linspace(0, 1, n + 1)[1:, None]
    mt = 1 - t
    P = [np.array(p) for p in (p0, p1, p2)]
    return mt * mt * P[0] + 2 * mt * t * P[1] + t * t * P[2]


def _n_for_radius(r_dev, sweep=2 * math.pi, tol=FLATTEN_TOL):
    if r_dev <= tol:
        return 4
    step = 2 * math.acos(max(-1.0, 1 - tol / r_dev))
    return max(4, min(1024, math.ceil(abs(sweep) / max(step, 1e-3))))


def _arc(p0, rx, ry, phi_deg, fa, fs, p1, scale, tol):
    """SVG endpoint arc -> points (excluding p0). Implements spec F.6.5/F.6.6."""
    x1, y1 = p0
    x2, y2 = p1
    if (x1, y1) == (x2, y2):
        return np.empty((0, 2))
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return np.array([[x2, y2]])
    phi = math.radians(phi_deg % 360)
    co, si = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p = co * dx + si * dy
    y1p = -si * dx + co * dy
    lam = (x1p / rx) ** 2 + (y1p / ry) ** 2
    if lam > 1:
        s = math.sqrt(lam)
        rx, ry = rx * s, ry * s
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(max(0.0, num / den)) if den else 0.0
    if fa == fs:
        coef = -coef
    cxp = coef * rx * y1p / ry
    cyp = -coef * ry * x1p / rx
    cx = co * cxp - si * cyp + (x1 + x2) / 2
    cy = si * cxp + co * cyp + (y1 + y2) / 2

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    th1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dth = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not fs and dth > 0:
        dth -= 2 * math.pi
    elif fs and dth < 0:
        dth += 2 * math.pi
    n = _n_for_radius(max(rx, ry) * scale, dth, tol)
    t = th1 + dth * np.linspace(0, 1, n + 1)[1:]
    ex, ey = rx * np.cos(t), ry * np.sin(t)
    pts = np.stack([co * ex - si * ey + cx, si * ex + co * ey + cy], axis=1)
    pts[-1] = (x2, y2)
    return pts


def parse_path(d, scale=1.0, tol=FLATTEN_TOL, errors=None):
    """Path data -> list of (Nx2 array, closed). On bad data, render up to the error (SVG spec)."""
    subpaths = []
    cur = []           # list of arrays for current subpath
    closed = False
    cx = cy = 0.0      # current point
    sx = sy = 0.0      # subpath start
    last_ctrl = None   # (x, y, kind) for S/T reflection
    try:
        tokens = tokenize_path(d or "")
    except PathError as e:
        if errors is not None:
            errors.append(str(e))
        tokens = _tokenize_prefix(d or "")

    def flush():
        nonlocal cur, closed
        if cur:
            pts = np.concatenate(cur, axis=0)
            if len(pts) >= 1:
                subpaths.append((pts, closed))
        cur, closed = [], False

    for ci, (cmd, args) in enumerate(tokens):
        lc = cmd.lower()
        rel = cmd.islower()
        k = _ARGC[lc]
        if lc == "z":
            if cur:
                closed = True
                flush()
            cx, cy = sx, sy
            last_ctrl = None
            continue
        if k == 0 or len(args) < k:
            if errors is not None:
                errors.append(f"too few args for {cmd}")
            break
        if len(args) % k:
            if errors is not None:
                errors.append(f"extra args for {cmd}")
            args = args[: len(args) - len(args) % k]
        for j in range(0, len(args), k):
            a = args[j:j + k]
            if lc == "m":
                if j == 0:
                    flush()
                    x, y = (cx + a[0], cy + a[1]) if rel else (a[0], a[1])
                    cx, cy = sx, sy = x, y
                    cur = [np.array([[x, y]])]
                    last_ctrl = None
                    continue
                lc_eff = "l"
            else:
                lc_eff = lc
            if not cur:  # drawing command without moveto after Z: start at current point
                cur = [np.array([[cx, cy]])]
                sx, sy = cx, cy
            ox, oy = (cx, cy) if rel else (0.0, 0.0)
            if lc_eff == "l":
                x, y = ox + a[0], oy + a[1]
                cur.append(np.array([[x, y]]))
                cx, cy, last_ctrl = x, y, None
            elif lc_eff == "h":
                x = (cx + a[0]) if rel else a[0]
                cur.append(np.array([[x, cy]]))
                cx, last_ctrl = x, None
            elif lc_eff == "v":
                y = (cy + a[0]) if rel else a[0]
                cur.append(np.array([[cx, y]]))
                cy, last_ctrl = y, None
            elif lc_eff == "c":
                p1 = (ox + a[0], oy + a[1]); p2 = (ox + a[2], oy + a[3]); p3 = (ox + a[4], oy + a[5])
                cur.append(_cubic((cx, cy), p1, p2, p3, scale, tol))
                cx, cy = p3
                last_ctrl = (p2[0], p2[1], "c")
            elif lc_eff == "s":
                if last_ctrl and last_ctrl[2] == "c":
                    p1 = (2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1])
                else:
                    p1 = (cx, cy)
                p2 = (ox + a[0], oy + a[1]); p3 = (ox + a[2], oy + a[3])
                cur.append(_cubic((cx, cy), p1, p2, p3, scale, tol))
                cx, cy = p3
                last_ctrl = (p2[0], p2[1], "c")
            elif lc_eff == "q":
                p1 = (ox + a[0], oy + a[1]); p2 = (ox + a[2], oy + a[3])
                cur.append(_quad((cx, cy), p1, p2, scale, tol))
                cx, cy = p2
                last_ctrl = (p1[0], p1[1], "q")
            elif lc_eff == "t":
                if last_ctrl and last_ctrl[2] == "q":
                    p1 = (2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1])
                else:
                    p1 = (cx, cy)
                p2 = (ox + a[0], oy + a[1])
                cur.append(_quad((cx, cy), p1, p2, scale, tol))
                cx, cy = p2
                last_ctrl = (p1[0], p1[1], "q")
            elif lc_eff == "a":
                p1 = (ox + a[5], oy + a[6])
                pts = _arc((cx, cy), a[0], a[1], a[2], a[3] != 0, a[4] != 0, p1, scale, tol)
                if len(pts):
                    cur.append(pts)
                cx, cy = p1
                last_ctrl = None
    flush()
    return subpaths


def _tokenize_prefix(d):
    """Tokenize as much of a broken path as possible."""
    lo, hi = 0, len(d)
    best = []
    # binary search for the longest prefix that tokenizes cleanly
    while lo < hi:
        mid = (lo + hi + 1) // 2
        try:
            best_try = tokenize_path(d[:mid])
            best = best_try
            lo = mid
        except PathError:
            hi = mid - 1
    return best


# --------------------------------------------------------------------------------------------------
# basic shapes -> subpaths

def _ellipse_pts(cx, cy, rx, ry, scale):
    n = _n_for_radius(max(rx, ry) * scale)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)


def _rect_pts(x, y, w, h, rx, ry, scale):
    if rx <= 0 or ry <= 0:
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)
    n = max(2, _n_for_radius(max(rx, ry) * scale, math.pi / 2))
    t = np.linspace(0, math.pi / 2, n + 1)
    c, s = np.cos(t), np.sin(t)
    parts = [
        np.stack([x + w - rx + rx * s, y + ry - ry * c], 1),       # top-right corner
        np.stack([x + w - rx + rx * c, y + h - ry + ry * s], 1),   # bottom-right
        np.stack([x + rx - rx * s, y + h - ry + ry * c], 1),       # bottom-left
        np.stack([x + rx - rx * c, y + ry - ry * s], 1),           # top-left
    ]
    return np.concatenate(parts, 0)


def _points_attr(s):
    nums = _nums(s) or []
    if len(nums) % 2:
        nums = nums[:-1]
    return np.array(nums, dtype=float).reshape(-1, 2)


# --------------------------------------------------------------------------------------------------
# stroking (user space) -> list of closed polygons, each with positive orientation

def _orient(poly):
    x, y = poly[:, 0], poly[:, 1]
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return poly[::-1] if area < 0 else poly


def stroke_polys(pts, closed, width, cap, join, miterlimit, scale):
    hw = width / 2.0
    if hw <= 0 or len(pts) == 0:
        return []
    # drop consecutive duplicates
    keep = np.ones(len(pts), bool)
    keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > 1e-9, axis=1)
    pts = pts[keep]
    if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 2:
        if cap in ("round", "square") and len(pts) == 1:
            p = pts[0]
            if cap == "round":
                return [_ellipse_pts(p[0], p[1], hw, hw, scale)]
            return [np.array([[p[0] - hw, p[1] - hw], [p[0] + hw, p[1] - hw],
                              [p[0] + hw, p[1] + hw], [p[0] - hw, p[1] + hw]])]
        return []
    seg_pts = np.concatenate([pts, pts[:1]], 0) if closed else pts
    d = np.diff(seg_pts, axis=0)
    ln = np.hypot(d[:, 0], d[:, 1])
    u = d / ln[:, None]
    nrm = np.stack([-u[:, 1], u[:, 0]], 1) * hw
    p0, p1 = seg_pts[:-1], seg_pts[1:]
    # all segment quads at once: shape (S, 4, 2)
    quads = np.stack([p0 + nrm, p1 + nrm, p1 - nrm, p0 - nrm], 1)
    polys = [_orient(q) for q in quads]
    nseg = len(u)
    # joins
    joins = range(nseg) if closed else range(1, nseg)
    for i in joins:
        a, b = (i - 1) % nseg, i
        v = seg_pts[i] if i < len(seg_pts) else seg_pts[0]
        cross = u[a, 0] * u[b, 1] - u[a, 1] * u[b, 0]
        dot = float(np.dot(u[a], u[b]))
        if abs(cross) < 1e-9 and dot > 0:
            continue
        if join == "round":
            polys.append(_ellipse_pts(v[0], v[1], hw, hw, scale))
            continue
        sgn = -1.0 if cross > 0 else 1.0   # outer side
        o1 = v + sgn * nrm[a]
        o2 = v + sgn * nrm[b]
        if join in ("miter", "miter-clip", "arcs"):
            cos_half = math.sqrt(max(0.0, (1 + dot) / 2))
            if cos_half > 1e-6 and 1.0 / cos_half <= miterlimit:
                bis = (nrm[a] + nrm[b])
                bl = np.hypot(*bis)
                if bl > 1e-12:
                    mp = v + sgn * bis / bl * (hw / cos_half)
                    polys.append(_orient(np.array([v, o1, mp, o2])))
                    continue
        polys.append(_orient(np.array([v, o1, o2])))
    if not closed:
        for end, uu, sgn in ((pts[0], u[0], -1), (pts[-1], u[-1], 1)):
            if cap == "round":
                polys.append(_ellipse_pts(end[0], end[1], hw, hw, scale))
            elif cap == "square":
                nn = np.array([-uu[1], uu[0]]) * hw
                ext = end + sgn * uu * hw
                polys.append(_orient(np.array([end + nn, ext + nn, ext - nn, end - nn])))
    return polys


# --------------------------------------------------------------------------------------------------
# rasteriser

def rasterize(polys, W, H, ss=SUPERSAMPLE, evenodd=False):
    """Polygons in device px -> (coverage float32 [h, w], (x0, y0)) cropped to their bbox, or None."""
    polys = [p for p in polys if len(p) >= 3]
    if not polys:
        return None
    allp = np.concatenate(polys, 0)
    if not np.all(np.isfinite(allp)):
        polys = [p for p in polys if np.all(np.isfinite(p))]
        if not polys:
            return None
        allp = np.concatenate(polys, 0)
    x0 = max(0, int(math.floor(allp[:, 0].min())))
    y0 = max(0, int(math.floor(allp[:, 1].min())))
    x1 = min(W, int(math.ceil(allp[:, 0].max())))
    y1 = min(H, int(math.ceil(allp[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return None
    w, h = x1 - x0, y1 - y0
    sw, sh = w * ss, h * ss
    A = np.concatenate(polys, 0)
    B = np.concatenate([np.roll(p, -1, axis=0) for p in polys], 0)
    ax = (A[:, 0] - x0) * ss; ay = (A[:, 1] - y0) * ss
    bx = (B[:, 0] - x0) * ss; by = (B[:, 1] - y0) * ss
    direction = np.where(by > ay, 1, -1).astype(np.int16)
    ya = np.minimum(ay, by); yb = np.maximum(ay, by)
    xa = np.where(by > ay, ax, bx); xb = np.where(by > ay, bx, ax)
    # sample rows at j + 0.5: rows j with ya <= j+0.5 < yb
    j0 = np.clip(np.ceil(ya - 0.5), 0, sh).astype(np.int64)
    j1 = np.clip(np.ceil(yb - 0.5), 0, sh).astype(np.int64)
    cnt = j1 - j0
    m = cnt > 0
    if not np.any(m):
        return None
    j0, cnt, direction = j0[m], cnt[m], direction[m]
    xa, xb, ya, yb = xa[m], xb[m], ya[m], yb[m]
    slope = (xb - xa) / (yb - ya)
    total = int(cnt.sum())
    eidx = np.repeat(np.arange(len(cnt)), cnt)
    starts = np.cumsum(cnt) - cnt
    rows = j0[eidx] + (np.arange(total) - starts[eidx])
    xs = xa[eidx] + (rows + 0.5 - ya[eidx]) * slope[eidx]
    cols = np.clip(np.ceil(xs - 0.5), 0, sw).astype(np.int64)
    acc = np.zeros(sh * (sw + 1), np.int32)
    np.add.at(acc, rows * (sw + 1) + cols, direction[eidx])
    wind = np.cumsum(acc.reshape(sh, sw + 1)[:, :sw], axis=1)
    inside = (wind & 1).astype(bool) if evenodd else (wind != 0)
    cov = inside.reshape(h, ss, w, ss).sum(axis=(1, 3), dtype=np.int32).astype(np.float32) / (ss * ss)
    return cov, (x0, y0)


# --------------------------------------------------------------------------------------------------
# blur

def _box_sizes(sigma):
    d = int(math.floor(sigma * 3 * math.sqrt(2 * math.pi) / 4 + 0.5))
    return d


def _box_blur_axis(a, d, axis, offset):
    """Box blur of width d along axis; offset shifts the window (for even d per SVG spec)."""
    if d <= 1:
        return a
    n = a.shape[axis]
    pad = d
    pw = [(0, 0)] * a.ndim
    pw[axis] = (pad + 1, pad + 1)
    p = np.pad(a, pw)
    c = np.cumsum(p, axis=axis, dtype=np.float64)
    lo = d // 2 + offset
    hi = d - lo
    idx = np.arange(n) + pad + 1
    s = np.take(c, idx + hi - 1, axis=axis) - np.take(c, idx - lo - 1, axis=axis)
    return (s / d).astype(np.float32)


def _gauss_axis(a, sigma, axis):
    r = int(math.ceil(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pw = [(0, 0)] * a.ndim
    pw[axis] = (r, r)
    p = np.pad(a, pw)
    out = np.zeros_like(a)
    n = a.shape[axis]
    for i, kv in enumerate(k):
        out += kv * np.take(p, np.arange(i, i + n), axis=axis)
    return out


def blur(layer, sx, sy):
    """Gaussian blur of a premultiplied [H, W, 4] float layer; SVG-style 3x box for sigma >= 2."""
    out = layer
    for sigma, axis in ((sx, 1), (sy, 0)):
        if sigma <= 0.05:
            continue
        if sigma < 2.0:
            out = _gauss_axis(out, sigma, axis)
        else:
            d = _box_sizes(sigma)
            if d % 2:
                for _ in range(3):
                    out = _box_blur_axis(out, d, axis, 0)
            else:
                out = _box_blur_axis(out, d, axis, 0)
                out = _box_blur_axis(out, d, axis, -1)
                out = _box_blur_axis(out, d + 1, axis, 0)
    return out


# --------------------------------------------------------------------------------------------------
# renderer

INHERITED = {
    "fill": "black", "stroke": "none", "stroke-width": "1", "fill-opacity": "1", "stroke-opacity": "1",
    "fill-rule": "nonzero", "stroke-linecap": "butt", "stroke-linejoin": "miter",
    "stroke-miterlimit": "4", "color": "black", "visibility": "visible", "clip-rule": "nonzero",
}
NON_INHERITED = ("opacity", "filter", "display", "transform", "stop-color", "stop-opacity", "clip-path", "mask",
                 "flood-color", "flood-opacity", "color-interpolation-filters")
STYLE_PROPS = set(INHERITED) | set(NON_INHERITED)


def _local_name(tag):
    if not isinstance(tag, str):
        return None
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_style(s):
    out = {}
    for decl in (s or "").split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            k = k.strip().lower()
            v = re.sub(r"\s*!important\s*$", "", v.strip())
            if k and v:
                out[k] = v
    return out


def _props(el):
    """Presentation attributes overridden by inline style."""
    p = {k: v for k, v in el.attrib.items() if k in STYLE_PROPS}
    p.update({k: v for k, v in _parse_style(el.get("style")).items() if k in STYLE_PROPS})
    return p


def _href(el):
    h = el.get("href") or el.get(XLINK_HREF)
    if h and h.startswith("#"):
        return h[1:]
    return None


def _url_id(v):
    m = re.match(r"\s*url\(\s*['\"]?#([^'\")\s]+)['\"]?\s*\)\s*(.*)$", v or "")
    if m:
        return m.group(1), m.group(2).strip() or None
    return None, None


class _Renderer:
    def __init__(self, root, size):
        self.size = size
        self.W = self.H = size
        self.stats = Counter()
        self.unsupported = Counter()
        self.warnings = []
        self.ids = {}
        self.points = 0
        self.n_elements = 0
        self.parent = {}
        self.filter_work = 0.0
        self.turb_cache = {}
        self.turb_tiles = 0
        self.last_filter_rect = None
        self.active_refs = []   # clip-path / mask ids being resolved (cycle guard)
        for el in root.iter():
            self.n_elements += 1
            for ch in el:
                self.parent[ch] = el
            i = el.get("id")
            if i and i not in self.ids:
                self.ids[i] = el
        if self.n_elements > MAX_ELEMENTS:
            raise RenderError(f"too many elements ({self.n_elements} > {MAX_ELEMENTS})")
        vb = root.get("viewBox")
        vbn = _nums(vb) or []
        w = _length(root.get("width"), 512, 0) if root.get("width") and "%" not in root.get("width") else 0
        h = _length(root.get("height"), 512, 0) if root.get("height") and "%" not in root.get("height") else 0
        if len(vbn) == 4 and vbn[2] > 0 and vbn[3] > 0:
            self.vb = tuple(vbn)
        else:
            self.vb = (0.0, 0.0, w or (h or 512.0), h or (w or 512.0))
        vx, vy, vw, vh = self.vb
        # The output is always size x size. If width/height give a non-square aspect, fit that box.
        ow, oh = (w or vw), (h or vh)
        k = size / max(ow, oh)
        bw, bh = ow * k, oh * k
        bx, by = (size - bw) / 2, (size - bh) / 2
        par = (root.get("preserveAspectRatio") or "xMidYMid meet").strip()
        if par.startswith("none"):
            m = (bw / vw, 0, 0, bh / vh, bx - vx * bw / vw, by - vy * bh / vh)
        else:
            s = min(bw / vw, bh / vh) if "slice" not in par else max(bw / vw, bh / vh)
            align = par.split()[0]
            fx = 0.0 if "xMin" in align else (1.0 if "xMax" in align else 0.5)
            fy = 0.0 if "YMin" in align else (1.0 if "YMax" in align else 0.5)
            tx = bx + (bw - vw * s) * fx - vx * s
            ty = by + (bh - vh * s) * fy - vy * s
            m = (s, 0, 0, s, tx, ty)
        self.root_ctm = mat_mul(m, parse_transform(root.get("transform")))
        self.vp_w, self.vp_h = vw, vh

    # ---- style
    def _style(self, el, parent_style):
        p = _props(el)
        st = {k: v for k, v in parent_style.items() if k in INHERITED}
        for k, v in p.items():
            if v.strip() == "inherit":
                if k in parent_style:
                    st[k] = parent_style[k]
                continue
            st[k] = v
        return st

    # ---- tree walk
    def render(self, root):
        layer = np.zeros((self.H, self.W, 4), np.float32)
        style = dict(INHERITED)
        self._children(root, self.root_ctm, style, layer, 0)
        return layer

    def _children(self, el, ctm, style, layer, depth):
        for ch in el:
            self._node(ch, ctm, style, layer, depth + 1)

    def _node(self, el, ctm, pstyle, layer, depth):
        tag = _local_name(el.tag)
        if tag is None:  # comment / processing instruction
            return
        if depth > MAX_DEPTH:
            self.warnings.append("max nesting depth exceeded")
            return
        if tag not in SUPPORTED:
            if tag not in HARMLESS:
                self.unsupported[tag] += 1
            return
        self.stats[tag] += 1
        if tag in NON_RENDERING:
            # defs content is only used by reference; non-rendering elements in the tree too
            for sub in el.iter():
                st = _local_name(sub.tag)
                if sub is not el and st and st not in SUPPORTED and st not in HARMLESS:
                    self.unsupported[st] += 1
            return
        style = self._style(el, pstyle)
        if style.get("display", "").strip() == "none":
            return
        tf = el.get("transform")
        if tf is None and "transform" in _parse_style(el.get("style")):
            tf = _parse_style(el.get("style"))["transform"]
        cm = mat_mul(ctm, parse_transform(tf)) if tf else ctm
        opacity = min(1.0, max(0.0, _frac(style.get("opacity"), 1.0)))
        if opacity <= 0:
            return
        fid, _ = _url_id(style.get("filter"))
        flt = self.ids.get(fid) if fid else None
        if fid and (flt is None or _local_name(flt.tag) != "filter"):
            # a reference to a missing filter disables rendering of the element (SVG spec / resvg)
            self.warnings.append(f"missing filter #{fid}")
            return
        clip = self._ref(style.get("clip-path"), "clipPath")
        mask = self._ref(style.get("mask"), "mask")
        if clip is False or mask is False:
            return   # reference to the wrong kind of element (or a cycle): not rendered, like resvg
        fx_ = (flt, clip, mask)
        if tag in CONTAINERS:
            if tag == "svg":  # nested svg: treat as a group (x/y/viewBox ignored)
                self.unsupported["svg(nested)"] += 1
            if opacity < 1 or flt is not None or clip is not None or mask is not None:
                sub = np.zeros_like(layer)
                self._children(el, cm, style, sub, depth)
                bbox = self._bbox_of(el, cm) if (flt is not None or clip is not None or mask is not None) else None
                sub = self._effects(sub, fx_, cm, bbox, depth)
                if sub is not None:
                    self._composite_fx(layer, sub, opacity, fx_)
            else:
                self._children(el, cm, style, layer, depth)
            return
        if style.get("visibility", "visible").strip() in ("hidden", "collapse"):
            return
        self._shape(el, tag, cm, style, layer, opacity, fx_, depth)

    def _ref(self, value, kind):
        """clip-path/mask reference -> element, None (no/missing reference: ignored) or False (don't render)."""
        rid, _ = _url_id(value)
        if not rid:
            return None
        el = self.ids.get(rid)
        if el is None:
            self.warnings.append(f"missing {kind} #{rid}")
            return None
        if _local_name(el.tag) != kind or rid in self.active_refs or len(self.active_refs) >= MAX_REF_DEPTH:
            return False
        return el

    def _composite_fx(self, layer, sub, opacity, fx_):
        """Composite an effects layer; a filter-only layer is non-zero only inside its working rect."""
        r = self.last_filter_rect if (fx_[0] is not None and fx_[1] is None and fx_[2] is None) else None
        if r is not None:
            x0, y0, x1, y1 = r
            _composite(layer[y0:y1, x0:x1], sub[y0:y1, x0:x1], opacity)
        else:
            _composite(layer, sub, opacity)

    def _effects(self, sub, fx_, ctm, bbox, depth):
        """filter -> clip-path -> mask on an isolated layer (SVG order). None = draw nothing."""
        flt, clip, mask = fx_
        self.last_filter_rect = None
        if flt is not None:
            sub = self._apply_filter(sub, flt, ctm, bbox)
            if self.last_filter_rect is None:
                self.last_filter_rect = (0, 0, 0, 0)   # filter produced nothing
        if clip is not None:
            cov = self._clip_coverage(clip, ctm, bbox, depth)
            if cov is None:
                return None
            sub *= cov[..., None]
        if mask is not None:
            m = self._mask_values(mask, ctm, bbox, depth)
            if m is None:
                return None
            sub *= m[..., None]
        return sub

    # ---- geometry
    def _geometry(self, el, tag, scale):
        """-> (list of (pts, closed) in user space, fillable)"""
        L = lambda a, ref, d=0.0: _length(el.get(a), ref, d)
        vw, vh = self.vp_w, self.vp_h
        diag = math.sqrt((vw * vw + vh * vh) / 2)
        if tag == "rect":
            x, y, w, h = L("x", vw), L("y", vh), L("width", vw), L("height", vh)
            if w <= 0 or h <= 0:
                return [], True
            rxa, rya = el.get("rx"), el.get("ry")
            rx = L("rx", vw) if rxa not in (None, "auto") else None
            ry = L("ry", vh) if rya not in (None, "auto") else None
            if rx is None and ry is None:
                rx = ry = 0.0
            elif rx is None:
                rx = ry
            elif ry is None:
                ry = rx
            rx, ry = min(max(rx, 0), w / 2), min(max(ry, 0), h / 2)
            return [(_rect_pts(x, y, w, h, rx, ry, scale), True)], True
        if tag == "circle":
            r = L("r", diag)
            if r <= 0:
                return [], True
            return [(_ellipse_pts(L("cx", vw), L("cy", vh), r, r, scale), True)], True
        if tag == "ellipse":
            rx, ry = L("rx", vw, -1), L("ry", vh, -1)
            if el.get("rx") in (None, "auto"):
                rx = ry
            if el.get("ry") in (None, "auto"):
                ry = rx
            if rx <= 0 or ry <= 0:
                return [], True
            return [(_ellipse_pts(L("cx", vw), L("cy", vh), rx, ry, scale), True)], True
        if tag == "line":
            p = np.array([[L("x1", vw), L("y1", vh)], [L("x2", vw), L("y2", vh)]])
            return [(p, False)], False
        if tag in ("polyline", "polygon"):
            p = _points_attr(el.get("points"))
            if len(p) < 2:
                return [], True
            return [(p, tag == "polygon")], True
        if tag == "path":
            errs = []
            sp = parse_path(el.get("d", ""), scale, FLATTEN_TOL, errs)
            if errs:
                self.warnings.append("path: " + errs[0])
            return sp, True
        return [], True

    def _bbox_of(self, el, ctm):
        """User-space (in the element's coordinate system) bbox of a shape or group; None if empty."""
        tag = _local_name(el.tag)
        if tag in SHAPES:
            sp, _ = self._geometry(el, tag, mat_scale(ctm))
            pts = [p for p, _ in sp if len(p)]
            if not pts:
                return None
            a = np.concatenate(pts, 0)
            return (a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max())
        if tag in CONTAINERS:
            boxes = []
            for ch in el:
                ct = _local_name(ch.tag)
                if ct not in SHAPES and ct not in CONTAINERS:
                    continue
                tf = parse_transform(ch.get("transform"))
                b = self._bbox_of(ch, mat_mul(ctm, tf))
                if b is None:
                    continue
                corners = mat_apply(tf, np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]))
                boxes.append((corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()))
            if not boxes:
                return None
            b = np.array(boxes)
            return (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())
        return None

    def _shape(self, el, tag, ctm, style, layer, opacity, fx_, depth=0):
        flt = fx_[0]
        scale = mat_scale(ctm)
        subpaths, fillable = self._geometry(el, tag, scale)
        if not subpaths:
            return
        self.points += sum(len(p) for p, _ in subpaths)
        if self.points > MAX_POINTS:
            raise RenderError("too much geometry")
        allp = np.concatenate([p for p, _ in subpaths], 0)
        bbox = (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max())
        cur_color = (parse_color(style.get("color")) or (0, 0, 0, 1))[:3]

        fill_paint = self._paint(style.get("fill"), cur_color) if fillable else None
        stroke_paint = self._paint(style.get("stroke"), cur_color)
        sw = _length(style.get("stroke-width"), math.sqrt((self.vp_w ** 2 + self.vp_h ** 2) / 2), 1.0)
        if sw <= 0:
            stroke_paint = None
        if fill_paint is None and stroke_paint is None:
            return
        target = layer
        own = any(f is not None for f in fx_) or (opacity < 1 and fill_paint is not None and stroke_paint is not None)
        if own:
            target = np.zeros_like(layer)
        mult = 1.0 if own else opacity
        if fill_paint is not None:
            polys = [mat_apply(ctm, p) for p, _ in subpaths if len(p) >= 3]
            evenodd = style.get("fill-rule", "nonzero").strip() == "evenodd"
            r = rasterize(polys, self.W, self.H, SUPERSAMPLE, evenodd)
            if r is not None:
                fo = min(1.0, max(0.0, _frac(style.get("fill-opacity"), 1.0)))
                self._fill(target, r, fill_paint, fo * mult, ctm, bbox)
        if stroke_paint is not None:
            cap = style.get("stroke-linecap", "butt").strip()
            join = style.get("stroke-linejoin", "miter").strip()
            ml = max(1.0, _float(style.get("stroke-miterlimit"), 4.0))
            polys = []
            for p, closed in subpaths:
                for q in stroke_polys(p, closed, sw, cap, join, ml, scale):
                    polys.append(mat_apply(ctm, q))
            r = rasterize(polys, self.W, self.H, SUPERSAMPLE, False)
            if r is not None:
                so = min(1.0, max(0.0, _frac(style.get("stroke-opacity"), 1.0)))
                self._fill(target, r, stroke_paint, so * mult, ctm, bbox)
        if own:
            target = self._effects(target, fx_, ctm, bbox, depth)
            if target is not None:
                self._composite_fx(layer, target, opacity, fx_)

    # ---- paint
    def _paint(self, value, cur_color):
        if value is None:
            return None
        v = value.strip()
        if v.startswith("url("):
            gid, fallback = _url_id(v)
            g = self.ids.get(gid)
            if g is not None and _local_name(g.tag) in PAINT_SERVERS:
                return ("grad", g)
            return self._paint(fallback, cur_color) if fallback else None
        c = parse_color(v, cur_color)
        if c is None:
            if v.lower() not in ("none", ""):
                self.warnings.append(f"bad colour {v!r}")
            return None
        return ("color", c)

    def _fill(self, target, raster, paint, alpha_mult, ctm, bbox):
        cov, (x0, y0) = raster
        h, w = cov.shape
        if paint[0] == "color":
            r, g, b, a = paint[1]
            a *= alpha_mult
            if a <= 0:
                return
            src_a = cov * a
            src = np.empty((h, w, 4), np.float32)
            src[..., 0] = src_a * (r / 255.0)
            src[..., 1] = src_a * (g / 255.0)
            src[..., 2] = src_a * (b / 255.0)
            src[..., 3] = src_a
        else:
            rgba = self._gradient(paint[1], ctm, bbox, x0, y0, w, h)
            if rgba is None:
                return
            if isinstance(rgba, tuple):  # single colour
                return self._fill(target, raster, ("color", rgba), alpha_mult, ctm, bbox)
            src = rgba * (cov * alpha_mult)[..., None]
        dst = target[y0:y0 + h, x0:x0 + w]
        dst *= (1.0 - src[..., 3:4])
        dst += src

    def _grad_attrs(self, g):
        """Resolve href chain: attributes and stops."""
        chain, seen = [], set()
        cur = g
        while cur is not None and id(cur) not in seen and len(chain) < 16:
            seen.add(id(cur))
            chain.append(cur)
            hid = _href(cur)
            nxt = self.ids.get(hid) if hid else None
            cur = nxt if nxt is not None and _local_name(nxt.tag) in PAINT_SERVERS else None

        def attr(name):
            for e in chain:
                if e.get(name) is not None:
                    # x1.. only inherit from same-kind gradients; units/transform/spread from any
                    if name in ("gradientUnits", "gradientTransform", "spreadMethod") or \
                            _local_name(e.tag) == _local_name(g.tag):
                        return e.get(name)
            return None

        stops = []
        for e in chain:
            ss = [s for s in e if _local_name(s.tag) == "stop"]
            if ss:
                stops = ss
                break
        return attr, stops

    def _stops_lut(self, stops):
        parsed = []
        last = 0.0
        for s in stops:
            p = _props(s)
            off = min(1.0, max(0.0, _frac(s.get("offset") if s.get("offset") is not None
                                          else p.get("offset"), 0.0)))
            off = max(off, last)
            last = off
            col = p.get("stop-color", "black")
            c = parse_color(col, (0, 0, 0))
            if c is None:
                c = (0.0, 0.0, 0.0, 0.0) if col.strip().lower() == "none" else (0.0, 0.0, 0.0, 1.0)
            op = min(1.0, max(0.0, _frac(p.get("stop-opacity"), 1.0)))
            parsed.append((off, c[0] / 255, c[1] / 255, c[2] / 255, c[3] * op))
        if not parsed:
            return None
        if len(parsed) == 1:
            o, r, g, b, a = parsed[0]
            return (r * 255, g * 255, b * 255, a)
        arr = np.array(parsed, np.float64)
        t = np.linspace(0, 1, 1024)
        cols = np.stack([np.interp(t, arr[:, 0], arr[:, i], left=arr[0, i], right=arr[-1, i])
                         for i in range(1, 5)], 1)
        # handle duplicate offsets (hard stops): np.interp picks the right-most on ties, fine
        lut = np.empty((1024, 4), np.float32)
        lut[:, :3] = cols[:, :3] * cols[:, 3:4]
        lut[:, 3] = cols[:, 3]
        return lut

    def _gradient(self, g, ctm, bbox, x0, y0, w, h):
        attr, stops = self._grad_attrs(g)
        lut = self._stops_lut(stops)
        if lut is None:
            return None
        if isinstance(lut, tuple):
            return lut
        units = (attr("gradientUnits") or "objectBoundingBox").strip()
        obb = units != "userSpaceOnUse"
        gt = parse_transform(attr("gradientTransform"))
        # pixel centres -> user space -> (bbox units) -> gradient space
        m = ctm
        if obb:
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if bw <= 0 or bh <= 0:
                return None
            m = mat_mul(m, (bw, 0, 0, bh, bbox[0], bbox[1]))
        m = mat_mul(m, gt)
        inv = mat_inv(m)
        if inv is None:
            return None
        ys, xs = np.mgrid[y0:y0 + h, x0:x0 + w].astype(np.float32)
        xs += 0.5
        ys += 0.5
        a, b, c, d, e, f = inv
        gx = a * xs + c * ys + e
        gy = b * xs + d * ys + f
        vw, vh = self.vp_w, self.vp_h
        diag = math.sqrt((vw * vw + vh * vh) / 2)

        def coord(name, default_frac, ref):
            v = attr(name)
            if obb:
                return _frac(v, default_frac)
            return _length(v, ref, default_frac * ref) if v is not None else default_frac * ref

        if _local_name(g.tag) == "linearGradient":
            x1, y1 = coord("x1", 0.0, vw), coord("y1", 0.0, vh)
            x2, y2 = coord("x2", 1.0, vw), coord("y2", 0.0, vh)
            dx, dy = x2 - x1, y2 - y1
            dd = dx * dx + dy * dy
            if dd <= 1e-12:
                return tuple(np.concatenate([lut[-1, :3] / max(lut[-1, 3], 1e-6) * 255, lut[-1, 3:]]).tolist())
            t = ((gx - x1) * dx + (gy - y1) * dy) / dd
        else:
            cx, cy = coord("cx", 0.5, vw), coord("cy", 0.5, vh)
            r = coord("r", 0.5, diag)
            fxv, fyv = attr("fx"), attr("fy")
            fx = coord("fx", 0.5, vw) if fxv is not None else cx
            fy = coord("fy", 0.5, vh) if fyv is not None else cy
            if r <= 0:
                return tuple(np.concatenate([lut[-1, :3] / max(lut[-1, 3], 1e-6) * 255, lut[-1, 3:]]).tolist())
            # keep focus inside the circle
            fdx, fdy = fx - cx, fy - cy
            fl = math.hypot(fdx, fdy)
            if fl > r * 0.999:
                k = r * 0.999 / fl
                fx, fy = cx + fdx * k, cy + fdy * k
            if abs(fx - cx) < 1e-9 and abs(fy - cy) < 1e-9:
                t = np.hypot(gx - cx, gy - cy) / r
            else:
                # point p = f + t * (q - f) where q on circle; solve |f + s*(p-f) - c| = r for s, t = 1/s
                px, py = gx - fx, gy - fy
                ox, oy = fx - cx, fy - cy
                A = px * px + py * py
                B = 2 * (px * ox + py * oy)
                C = ox * ox + oy * oy - r * r
                disc = np.sqrt(np.maximum(B * B - 4 * A * C, 0))
                s = (-B + disc) / np.maximum(2 * A, 1e-12)
                t = np.where(A > 1e-12, 1.0 / np.maximum(s, 1e-12), 0.0)
        t = np.nan_to_num(np.asarray(t, np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
        spread = (attr("spreadMethod") or "pad").strip()
        if spread == "repeat":
            t = t - np.floor(t)
        elif spread == "reflect":
            t = np.abs(((t % 2) + 2) % 2)
            t = np.where(t > 1, 2 - t, t)
        idx = (np.clip(t, 0.0, 1.0) * 1023 + 0.5).astype(np.int32)
        return lut[idx]

    # ---- filters
    def _work(self, amount):
        self.filter_work += amount
        if self.filter_work > MAX_FILTER_WORK:
            raise RenderError("filter work budget exceeded")

    def _cif(self, el):
        """color-interpolation-filters of a primitive (inherited through the filter and its ancestors)."""
        cur = el
        for _ in range(MAX_DEPTH):
            if cur is None:
                break
            v = _props(cur).get("color-interpolation-filters")
            if v is not None and v.strip() != "inherit":
                return "srgb" if v.strip() == "sRGB" else "linear"   # auto / unknown -> linearRGB (resvg)
            cur = self.parent.get(cur)
        return "linear"

    def _apply_filter(self, sub, flt, ctm, bbox):
        out = np.zeros_like(sub)
        region = self._filter_region(flt, ctm, bbox)
        if region is None:
            return out
        x0, y0, x1, y1 = region
        xi0, yi0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        xi1, yi1 = min(self.W, int(math.ceil(x1))), min(self.H, int(math.ceil(y1)))
        if xi1 <= xi0 or yi1 <= yi0:
            return out
        # Deliberate approximation (speed): the working region is the filter region intersected with the
        # device bbox of the painted source content expanded by FILTER_MARGIN user units. It differs from the
        # spec only where a filter's output reaches more than FILTER_MARGIN units beyond its source (a bare
        # feFlood/feTurbulence result, a big feOffset or displacement + blur tails). This lets paintings put a
        # full-canvas-region filter on hundreds of small marks.
        cr = _content_rect(sub)
        if cr is None:
            return out
        mx = FILTER_MARGIN * math.hypot(ctm[0], ctm[1])
        my = FILTER_MARGIN * math.hypot(ctm[2], ctm[3])
        xi0 = max(xi0, int(math.floor(cr[0] - mx)))
        yi0 = max(yi0, int(math.floor(cr[1] - my)))
        xi1 = min(xi1, int(math.ceil(cr[2] + mx)))
        yi1 = min(yi1, int(math.ceil(cr[3] + my)))
        if xi1 <= xi0 or yi1 <= yi0:
            return out
        prims = [p for p in flt if _local_name(p.tag) and _local_name(p.tag) not in HARMLESS]
        if not prims:
            return out   # an empty filter makes the element invisible (spec / resvg)
        if len(prims) > MAX_FILTER_PRIMITIVES:
            self.warnings.append(f"filter has {len(prims)} primitives; only {MAX_FILTER_PRIMITIVES} used")
            prims = prims[:MAX_FILTER_PRIMITIVES]
        rect = (xi0, yi0, xi1, yi1)
        img, cs = self._run_filter(prims, flt, sub[yi0:yi1, xi0:xi1], rect, ctm, bbox)
        out[yi0:yi1, xi0:xi1] = fx.convert(img, cs, "srgb")
        self.last_filter_rect = (xi0, yi0, xi1, yi1)
        return out

    def _run_filter(self, prims, flt, src, rect, ctm, bbox):
        xi0, yi0, xi1, yi1 = rect
        h, w = src.shape[:2]
        area = float(h * w)
        obb = (flt.get("primitiveUnits") or "userSpaceOnUse").strip() == "objectBoundingBox"
        bw = (bbox[2] - bbox[0]) if bbox is not None else 0.0
        bh = (bbox[3] - bbox[1]) if bbox is not None else 0.0
        if obb and (bw <= 0 or bh <= 0):
            return np.zeros_like(src), "srgb"
        ux, uy = (bw, bh) if obb else (1.0, 1.0)
        sx = math.hypot(ctm[0], ctm[1])
        sy = math.hypot(ctm[2], ctm[3])
        source = (src, "srgb")
        results = {}
        prev = None

        def get_input(prim, attr):
            name = (prim.get(attr) or "").strip()
            if name == "SourceAlpha":
                a = np.zeros_like(src)
                a[..., 3] = src[..., 3]
                return a, "srgb"
            if name in ("SourceGraphic", "BackgroundImage", "BackgroundAlpha", "FillPaint", "StrokePaint"):
                return source    # resvg treats the unsupported inputs as SourceGraphic
            if name and name in results:
                return results[name]
            return prev if prev is not None else source

        def in_cs(prim, attr, cs):
            img, c = get_input(prim, attr)
            return fx.convert(img, c, cs)

        def nums(prim, attr, default):
            v = prim.get(attr)
            if v is None:
                return default
            n = _nums(v)
            return n if n else default

        for prim in prims:
            tag = _local_name(prim.tag)
            self.stats[tag] += 1
            cs = self._cif(prim)
            self._work(area)
            res = None
            if tag == "feGaussianBlur":
                sd = nums(prim, "stdDeviation", [0.0])
                a, b = sd[0], (sd[1] if len(sd) > 1 else sd[0])
                img, c = get_input(prim, "in")
                if a < 0 or b < 0 or (a == 0 and b == 0):
                    res = (img, c)   # disabled: passes the input through (resvg)
                else:
                    self._work(2 * area)
                    dsx, dsy = min(a * ux * sx, 200.0), min(b * uy * sy, 200.0)
                    res = (blur(fx.convert(img, c, cs), dsx, dsy), cs)
            elif tag == "feOffset":
                img, c = get_input(prim, "in")
                dx = _float(prim.get("dx"), 0.0) * ux * sx
                dy = _float(prim.get("dy"), 0.0) * uy * sy
                res = (fx.shift(img, int(max(-1e5, min(1e5, dx))), int(max(-1e5, min(1e5, dy)))), c)
            elif tag == "feFlood":
                p = _props(prim)
                col = parse_color(p.get("flood-color", "black"),
                                  (parse_color(self._inherited_color(prim)) or (0, 0, 0, 1))[:3])
                col = col if col is not None else (0.0, 0.0, 0.0, 0.0)
                op = min(1.0, max(0.0, _frac(p.get("flood-opacity"), 1.0))) * col[3]
                img = np.empty_like(src)
                img[...] = np.array([col[0] / 255 * op, col[1] / 255 * op, col[2] / 255 * op, op], np.float32)
                res = (fx.quantize(img), "srgb")
            elif tag == "feTurbulence":
                res = (self._turbulence(prim, rect, ctm, sx, sy, area), cs)
            elif tag == "feColorMatrix":
                kind = (prim.get("type") or "matrix").strip()
                m = fx.color_matrix_values(kind, _nums(prim.get("values")) if prim.get("values") is not None else None)
                if kind == "saturate" and prim.get("values") is not None and m is not None:
                    v = _nums(prim.get("values")) or [1.0]
                    m = fx.color_matrix_values("saturate", [min(1.0, max(0.0, v[0]))])
                res = (fx.color_matrix(in_cs(prim, "in", cs), m), cs)
            elif tag == "feComponentTransfer":
                funcs = {}
                for f in prim:
                    ft = _local_name(f.tag)
                    ch = {"feFuncR": 0, "feFuncG": 1, "feFuncB": 2, "feFuncA": 3}.get(ft)
                    if ch is None:
                        continue
                    self.stats[ft] += 1
                    attrs = {k: _float(f.get(k), d) for k, d in (("slope", 1.0), ("intercept", 0.0),
                             ("amplitude", 1.0), ("exponent", 1.0), ("offset", 0.0))}
                    attrs["tableValues"] = _nums(f.get("tableValues")) or []
                    funcs[ch] = ((f.get("type") or "identity").strip(), attrs)
                res = (fx.component_transfer(in_cs(prim, "in", cs), funcs), cs)
            elif tag == "feComposite":
                op = (prim.get("operator") or "over").strip()
                k = tuple(_float(prim.get(f"k{i}"), 0.0) for i in range(1, 5))
                res = (fx.composite(in_cs(prim, "in", cs), in_cs(prim, "in2", cs), op, k), cs)
            elif tag == "feBlend":
                mode = (prim.get("mode") or "normal").strip()
                res = (fx.blend(in_cs(prim, "in", cs), in_cs(prim, "in2", cs), mode), cs)
            elif tag == "feMerge":
                acc = np.zeros_like(src)
                for node in prim:
                    if _local_name(node.tag) != "feMergeNode":
                        continue
                    self.stats["feMergeNode"] += 1
                    self._work(area)
                    acc = fx.composite(in_cs(node, "in", cs), acc, "over")
                res = (acc, cs)
            elif tag == "feMorphology":
                r = nums(prim, "radius", [0.0])
                rx, ry = r[0], (r[1] if len(r) > 1 else r[0])
                op = (prim.get("operator") or "erode").strip()
                rx = max(1.0, min(rx * ux * sx, float(w)))   # radius <= 1 acts like 1 in resvg
                ry = max(1.0, min(ry * uy * sy, float(h)))
                self._work(area * (math.log2(rx + 1) + math.log2(ry + 1)))
                res = (fx.morphology(in_cs(prim, "in", cs), rx, ry, op == "dilate"), cs)
            elif tag == "feDisplacementMap":
                scale = _float(prim.get("scale"), 0.0)
                if RESVG_DISPLACEMENT_COMPAT:
                    scale = scale * abs(scale)
                scale = max(-1e5, min(1e5, scale))
                img = in_cs(prim, "in", cs)
                disp = in_cs(prim, "in2", cs)
                res = (fx.displacement_map(img, disp, scale * ux * sx, scale * uy * sy,
                                           (prim.get("xChannelSelector") or "A").strip(),
                                           (prim.get("yChannelSelector") or "A").strip()), cs)
            else:
                self.unsupported[tag] += 1
                res = get_input(prim, "in")   # unknown primitive: pass its input through
            img, c = res
            sr = self._subregion(prim, rect, ctm, bbox, obb)
            if sr is not None:
                cut = np.zeros_like(img)
                a0, b0, a1, b1 = sr
                cut[b0:b1, a0:a1] = img[b0:b1, a0:a1]
                img = cut
            res = (img.astype(np.float32, copy=False), c)
            name = (prim.get("result") or "").strip()
            if name:
                results[name] = res
            prev = res
        return prev

    def _inherited_color(self, el):
        cur = el
        for _ in range(MAX_DEPTH):
            if cur is None:
                break
            v = _props(cur).get("color")
            if v is not None and v.strip() != "inherit":
                return v
            cur = self.parent.get(cur)
        return "black"

    def _turbulence(self, prim, rect, ctm, sx, sy, area):
        xi0, yi0, xi1, yi1 = rect
        bf = _nums(prim.get("baseFrequency") or "0") or [0.0]
        fx_, fy_ = bf[0], (bf[1] if len(bf) > 1 else bf[0])
        octaves = int(_float(prim.get("numOctaves"), 1.0))
        seed = int(_float(prim.get("seed"), 0.0))   # truncated, like resvg
        fractal = (prim.get("type") or "turbulence").strip() == "fractalNoise"
        h, w = yi1 - yi0, xi1 - xi0
        if fx_ < 0 or fy_ < 0 or octaves <= 0 or sx < 1e-9 or sy < 1e-9:
            return np.zeros((h, w, 4), np.float32)
        if octaves > MAX_OCTAVES:
            self.warnings.append(f"numOctaves {octaves} clamped to {MAX_OCTAVES}")
            octaves = MAX_OCTAVES
        fx_, fy_ = min(fx_, MAX_BASE_FREQ), min(fy_, MAX_BASE_FREQ)
        # resvg samples the noise at integer device pixels p mapped back with the transform's scale and
        # translation only: point = (p - t) / s. With q = p - floor(t) that is (q - frac(t)) / s, so every element
        # whose translation has the same sub-pixel part shares one noise field indexed by q (marks placed with
        # translate() all hit it). The field is cached per document and grown on demand: exact, never resampled.
        stitch = (prim.get("stitchTiles") or "noStitch").strip()   # ignored by the maths, kept in the key
        tx, ty = ctm[4], ctm[5]
        ix, iy = math.floor(tx), math.floor(ty)
        ox, oy = tx - ix, ty - iy
        key = (seed, fx_, fy_, octaves, fractal, stitch, round(ox, 9), round(oy, 9), sx, sy)
        a0, a1, b0, b1 = xi0 - ix, xi1 - ix, yi0 - iy, yi1 - iy   # requested q range

        tiles = self.turb_cache.get(key)
        if tiles is None:
            # first use of this noise (often a one-off sub-pixel offset): compute exactly the crop; tile from the
            # second use on
            self.turb_cache[key] = {}
            self._work(6 * octaves * (a1 - a0) * (b1 - b0))
            xs = (np.arange(a0, a1, dtype=np.float64) - ox) / sx
            ys = (np.arange(b0, b1, dtype=np.float64) - oy) / sy
            return fx.premultiply_u8(fx.turbulence_rows_parallel(seed, fx_, fy_, octaves, fractal, xs, ys))
        T = TURB_TILE
        out = np.empty((b1 - b0, a1 - a0, 4), np.float32)
        for tj in range(b0 // T, (b1 - 1) // T + 1):
            for ti in range(a0 // T, (a1 - 1) // T + 1):
                tile = tiles.get((ti, tj))
                if tile is None:
                    self._work(6 * octaves * T * T)
                    xs = (np.arange(ti * T, ti * T + T, dtype=np.float64) - ox) / sx
                    ys = (np.arange(tj * T, tj * T + T, dtype=np.float64) - oy) / sy
                    tile = fx.premultiply_u8(fx.turbulence_rows_parallel(seed, fx_, fy_, octaves, fractal, xs, ys))
                    if self.turb_tiles < MAX_TURB_TILES:
                        tiles[(ti, tj)] = tile
                        self.turb_tiles += 1
                # overlap of this tile with the requested q range
                q0, q1 = max(a0, ti * T), min(a1, ti * T + T)
                r0, r1 = max(b0, tj * T), min(b1, tj * T + T)
                out[r0 - b0:r1 - b0, q0 - a0:q1 - a0] = tile[r0 - tj * T:r1 - tj * T, q0 - ti * T:q1 - ti * T]
        return out

    def _subregion(self, prim, rect, ctm, bbox, obb):
        """Primitive subregion (x/y/width/height on the primitive) in crop pixels, or None for the full region."""
        names = ("x", "y", "width", "height")
        if all(prim.get(n) is None for n in names):
            return None
        xi0, yi0, xi1, yi1 = rect
        inv = mat_inv(ctm)
        if inv is None:
            return None
        # the filter region back in user space supplies the missing values
        c = mat_apply(inv, np.array([[xi0, yi0], [xi1, yi0], [xi1, yi1], [xi0, yi1]], float))
        fr = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max() - c[:, 0].min(), c[:, 1].max() - c[:, 1].min())
        vals = []
        for i, n in enumerate(names):
            v = prim.get(n)
            if v is None:
                vals.append(fr[i])
            elif obb and bbox is not None:
                b = (bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1])
                f = _frac(v, 0.0)
                vals.append(b[i] + f * b[i + 2] if i < 2 else f * b[i])
            else:
                ref = self.vp_w if i in (0, 2) else self.vp_h
                vals.append(_length(v, ref, fr[i]))
        x, y, ww, hh = vals
        if ww <= 0 or hh <= 0:
            return (0, 0, 0, 0)
        d = mat_apply(ctm, np.array([[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]]))
        a0 = int(math.floor(d[:, 0].min())) - xi0
        b0 = int(math.floor(d[:, 1].min())) - yi0
        a1 = int(math.ceil(d[:, 0].max())) - xi0
        b1 = int(math.ceil(d[:, 1].max())) - yi0
        W, H = xi1 - xi0, yi1 - yi0
        return (max(0, min(W, a0)), max(0, min(H, b0)), max(0, min(W, a1)), max(0, min(H, b1)))

    def _filter_region(self, flt, ctm, bbox):
        units = (flt.get("filterUnits") or "objectBoundingBox").strip()
        if units == "userSpaceOnUse":
            vw, vh = self.vp_w, self.vp_h
            x = _length(flt.get("x"), vw, -0.1 * vw)
            y = _length(flt.get("y"), vh, -0.1 * vh)
            w = _length(flt.get("width"), vw, 1.2 * vw)
            h = _length(flt.get("height"), vh, 1.2 * vh)
        else:
            if bbox is None:
                return None
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if bw <= 0 or bh <= 0:
                # zero-width/height bbox (a straight line): use the margin box instead of vanishing
                m = FILTER_MARGIN
                c = mat_apply(ctm, np.array([[bbox[0] - m, bbox[1] - m], [bbox[2] + m, bbox[1] - m],
                                             [bbox[2] + m, bbox[3] + m], [bbox[0] - m, bbox[3] + m]]))
                return (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
            x = bbox[0] + _frac(flt.get("x"), -0.1) * bw
            y = bbox[1] + _frac(flt.get("y"), -0.1) * bh
            w = _frac(flt.get("width"), 1.2) * bw
            h = _frac(flt.get("height"), 1.2) * bh
        if w <= 0 or h <= 0:
            return (0, 0, 0, 0)
        c = mat_apply(ctm, np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
        return (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())

    # ---- clipping and masking
    def _clip_coverage(self, cp, ctm, bbox, depth):
        """<clipPath> -> coverage [H, W] in 0..1 (union of its shapes' fills), or None to clip everything."""
        cid = cp.get("id")
        self.active_refs.append(cid)
        try:
            m = mat_mul(ctm, parse_transform(cp.get("transform")))
            if (cp.get("clipPathUnits") or "userSpaceOnUse").strip() == "objectBoundingBox":
                if bbox is None or bbox[2] - bbox[0] <= 0 or bbox[3] - bbox[1] <= 0:
                    return None
                m = mat_mul(m, (bbox[2] - bbox[0], 0, 0, bbox[3] - bbox[1], bbox[0], bbox[1]))
            cov = np.zeros((self.H, self.W), np.float32)
            cp_style = self._style(cp, dict(INHERITED))
            for ch in cp:
                tag = _local_name(ch.tag)
                if tag is None or tag in HARMLESS:
                    continue
                if tag not in SHAPES:
                    self.unsupported[f"{tag}(in clipPath)"] += 1
                    continue
                self.stats[tag] += 1
                st = self._style(ch, cp_style)
                if st.get("display", "").strip() == "none" or \
                        st.get("visibility", "visible").strip() in ("hidden", "collapse"):
                    continue
                cm = mat_mul(m, parse_transform(ch.get("transform")))
                sp, fillable = self._geometry(ch, tag, mat_scale(cm))
                if not fillable:
                    continue
                self.points += sum(len(p) for p, _ in sp)
                if self.points > MAX_POINTS:
                    raise RenderError("too much geometry")
                polys = [mat_apply(cm, p) for p, _ in sp if len(p) >= 3]
                r = rasterize(polys, self.W, self.H, SUPERSAMPLE, st.get("clip-rule", "nonzero").strip() == "evenodd")
                if r is None:
                    continue
                c, (x0, y0) = r
                hh, ww = c.shape
                dst = cov[y0:y0 + hh, x0:x0 + ww]
                dst += c * (1 - dst)
            inner = self._ref(cp.get("clip-path"), "clipPath")
            if inner is False:
                return None
            if inner is not None:
                c2 = self._clip_coverage(inner, ctm, bbox, depth)
                if c2 is None:
                    return None
                cov *= c2
            return cov
        finally:
            self.active_refs.pop()

    def _mask_values(self, mk, ctm, bbox, depth):
        """<mask> -> per-pixel luminance x alpha [H, W], clipped to the mask region; None = hide everything."""
        mid = mk.get("id")
        self.active_refs.append(mid)
        try:
            if (mk.get("maskUnits") or "objectBoundingBox").strip() == "userSpaceOnUse":
                vw, vh = self.vp_w, self.vp_h
                x, y = _length(mk.get("x"), vw, -0.1 * vw), _length(mk.get("y"), vh, -0.1 * vh)
                w, h = _length(mk.get("width"), vw, 1.2 * vw), _length(mk.get("height"), vh, 1.2 * vh)
            else:
                if bbox is None:
                    return None
                bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                x = bbox[0] + _frac(mk.get("x"), -0.1) * bw
                y = bbox[1] + _frac(mk.get("y"), -0.1) * bh
                w, h = _frac(mk.get("width"), 1.2) * bw, _frac(mk.get("height"), 1.2) * bh
            if w <= 0 or h <= 0:
                return None
            cm = ctm
            if (mk.get("maskContentUnits") or "userSpaceOnUse").strip() == "objectBoundingBox":
                if bbox is None or bbox[2] - bbox[0] <= 0 or bbox[3] - bbox[1] <= 0:
                    return None
                cm = mat_mul(ctm, (bbox[2] - bbox[0], 0, 0, bbox[3] - bbox[1], bbox[0], bbox[1]))
            content = np.zeros((self.H, self.W, 4), np.float32)
            self._children(mk, cm, self._style(mk, dict(INHERITED)), content, depth + 1)
            lum = content[..., 0] * 0.2125 + content[..., 1] * 0.7154 + content[..., 2] * 0.0721
            reg = rasterize([mat_apply(ctm, np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))],
                            self.W, self.H, SUPERSAMPLE)
            out = np.zeros((self.H, self.W), np.float32)
            if reg is not None:
                c, (x0, y0) = reg
                hh, ww = c.shape
                out[y0:y0 + hh, x0:x0 + ww] = np.clip(lum[y0:y0 + hh, x0:x0 + ww], 0, 1) * c
            inner = self._ref(mk.get("mask"), "mask")
            if inner is not None and inner is not False:
                m2 = self._mask_values(inner, ctm, bbox, depth)
                out = out * m2 if m2 is not None else out * 0
            return out
        finally:
            self.active_refs.pop()


def _content_rect(layer):
    """Device bbox (x0, y0, x1, y1) of the non-transparent pixels of a layer, or None."""
    a = layer[..., 3]
    rows = np.flatnonzero(a.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(a[rows[0]:rows[-1] + 1].any(axis=0))
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def _composite(dst, src, opacity=1.0):
    if opacity < 1.0:
        src = src * opacity
    dst *= (1.0 - src[..., 3:4])
    dst += src


# --------------------------------------------------------------------------------------------------
# public API

_UNSAFE_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.I)


def parse_svg(svg_text):
    if not isinstance(svg_text, str):
        raise RenderError("svg_text must be a str")
    if len(svg_text) > MAX_INPUT_CHARS:
        raise RenderError(f"input too long ({len(svg_text)} > {MAX_INPUT_CHARS} chars)")
    if _UNSAFE_RE.search(svg_text):
        raise RenderError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(svg_text.strip())
    except ET.ParseError as e:
        raise RenderError(f"XML parse error: {e}") from None
    if _local_name(root.tag) != "svg":
        raise RenderError(f"root element is <{_local_name(root.tag)}>, not <svg>")
    return root


def render_svg_with_stats(svg_text, size=512):
    """Render and also return a stats dict: element counts, unsupported elements, warnings."""
    root = parse_svg(svg_text)
    try:
        r = _Renderer(root, size)
        layer = r.render(root)
    except RenderError:
        raise
    except (ValueError, ZeroDivisionError, OverflowError, MemoryError, IndexError, TypeError) as e:
        raise RenderError(f"render failed: {type(e).__name__}: {e}") from None
    # composite over white
    layer = np.nan_to_num(layer, nan=0.0, posinf=1.0, neginf=0.0)
    rgb = layer[..., :3] + (1.0 - layer[..., 3:4])
    img = Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    stats = {
        "elements": dict(r.stats),
        "unsupported": dict(r.unsupported),
        "n_unsupported": int(sum(r.unsupported.values())),
        "warnings": r.warnings[:20],
        "points": r.points,
    }
    return img, stats


def render_svg(svg_text, size=512):
    """Render SVG text to a size x size RGB PIL image (over white). Raises RenderError on bad input."""
    return render_svg_with_stats(svg_text, size)[0]


if __name__ == "__main__":  # python -m paintkit.render in.svg out.png
    import sys
    import time
    src = open(sys.argv[1], encoding="utf-8").read()
    t = time.perf_counter()
    im, st = render_svg_with_stats(src)
    print(f"{(time.perf_counter() - t) * 1000:.0f} ms", st)
    im.save(sys.argv[2] if len(sys.argv) > 2 else "out.png")
