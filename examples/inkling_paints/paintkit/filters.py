"""SVG filter primitives on numpy arrays (pure numpy, no SVG library).

Every image here is a float32 array [h, w, 4] of PREMULTIPLIED RGBA in 0..1, tagged by the caller with
the colour space it is in ("srgb" or "linear"). The maths follows SVG 1.1 / Filter Effects 1 and, where the
spec leaves room, resvg (the fidelity reference): e.g. feDisplacementMap samples nearest-neighbour, and
values are rounded to 8 bits where resvg stores 8-bit pixmaps (turbulence output, colour-space changes),
so our output matches it to within a level or two.

render.py owns the filter graph (inputs/results, regions, units); this module is just the pixel maths.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

# --------------------------------------------------------------------------------------------------
# colour spaces


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


_U8 = np.arange(256, dtype=np.float64) / 255.0
LUT_TO_LINEAR = np.floor(_srgb_to_linear(_U8) * 255 + 0.5).astype(np.float32)
LUT_TO_SRGB = np.floor(_linear_to_srgb(_U8) * 255 + 0.5).astype(np.float32)


def quantize(img):
    """Round to the 8-bit grid (what resvg stores between steps)."""
    return np.floor(np.clip(img, 0, 1) * 255 + 0.5) * (1 / 255)


def demultiply(img):
    a = img[..., 3:4]
    rgb = np.where(a > 0, img[..., :3] / np.maximum(a, 1e-12), 0)
    return np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)], axis=-1).astype(np.float32)


def premultiply(img):
    out = img.copy()
    out[..., :3] *= out[..., 3:4]
    return out


def convert(img, src_cs, dst_cs):
    """Change colour space (via 8-bit demultiplied LUTs, like resvg). No-op if the spaces match."""
    if src_cs == dst_cs:
        return img
    lut = LUT_TO_LINEAR if dst_cs == "linear" else LUT_TO_SRGB
    p = np.floor(np.clip(img, 0, 1) * 255 + 0.5)
    a = p[..., 3:4]
    c = np.where(a > 0, np.floor(p[..., :3] * 255 / np.maximum(a, 1) + 0.5), 0)
    c = lut[np.clip(c, 0, 255).astype(np.intp)]
    out = np.empty_like(img)
    out[..., :3] = np.floor(c * a / 255 + 0.5) / 255
    out[..., 3:4] = a / 255
    return out


# --------------------------------------------------------------------------------------------------
# feTurbulence: a direct port of the reference code in SVG 1.1 section 15.24, vectorised over pixels.

_BSIZE = 0x100
_BM = 0xFF
_PERLIN_N = 0x1000
_RAND_M = 2147483647
_RAND_A = 16807
_RAND_Q = 127773
_RAND_R = 2836


def _setup_seed(seed):
    if seed <= 0:
        seed = -(seed % (_RAND_M - 1)) + 1   # C '%' truncates; seed <= 0 here so use the C semantics
    if seed > _RAND_M - 1:
        seed = _RAND_M - 1
    return seed


def _c_mod(a, b):
    """C99 '%' (sign follows the dividend)."""
    return int(math.fmod(a, b))


def _random(seed):
    result = _RAND_A * (seed % _RAND_Q) - _RAND_R * (seed // _RAND_Q)
    if result <= 0:
        result += _RAND_M
    return result


@lru_cache(maxsize=32)
def perlin_tables(seed):
    """-> (lattice selector int[514], gradients float32[514, 4, 2]) exactly as the spec's init()."""
    seed = int(seed)
    if seed <= 0:
        seed = -_c_mod(seed, _RAND_M - 1) + 1
    if seed > _RAND_M - 1:
        seed = _RAND_M - 1
    lattice = [0] * (_BSIZE + _BSIZE + 2)
    grad = [[[0.0, 0.0] for _ in range(_BSIZE + _BSIZE + 2)] for _ in range(4)]
    for k in range(4):
        for i in range(_BSIZE):
            lattice[i] = i
            for j in range(2):
                seed = _random(seed)
                grad[k][i][j] = float((seed % (_BSIZE + _BSIZE)) - _BSIZE) / _BSIZE
            g0, g1 = grad[k][i]
            s = math.sqrt(g0 * g0 + g1 * g1)
            if s > 0:
                grad[k][i][0] = g0 / s
                grad[k][i][1] = g1 / s
    i = _BSIZE
    while True:
        i -= 1
        if i == 0:
            break
        k = lattice[i]
        seed = _random(seed)
        j = seed % _BSIZE
        lattice[i] = lattice[j]
        lattice[j] = k
    for i in range(_BSIZE + 2):
        lattice[_BSIZE + i] = lattice[i]
        for k in range(4):
            grad[k][_BSIZE + i] = list(grad[k][i])
    sel = np.array(lattice, dtype=np.intp)
    g = np.array(grad, dtype=np.float64).transpose(1, 0, 2)  # [514, 4 channels, 2]
    return sel, g.astype(np.float32)


def _setup(v):
    t = v + _PERLIN_N
    it = np.trunc(t)
    b0 = it.astype(np.int64) & _BM
    b1 = (b0 + 1) & _BM
    r0 = (t - it).astype(np.float32)
    return b0, b1, r0, r0 - np.float32(1.0)


def turbulence(seed, base_fx, base_fy, octaves, fractal, xs, ys):
    """Noise for the pixel grid with user-space x coords `xs` (1-D, per column) and y coords `ys` (per row).

    Returns non-premultiplied RGBA float32 [len(ys), len(xs), 4], quantised to 8 bits like resvg.
    """
    sel, g = perlin_tables(seed)
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    h, w = len(ys), len(xs)
    total = np.zeros((h, w, 4), np.float32)
    fx, fy, ratio = float(base_fx), float(base_fy), 1.0
    gx, gy = np.ascontiguousarray(g[:, :, 0]), np.ascontiguousarray(g[:, :, 1])   # [514, 4]
    for _ in range(int(octaves)):
        bx0, bx1, rx0, rx1 = _setup(xs * fx)
        by0, by1, ry0, ry1 = _setup(ys * fy)
        i = sel[bx0]
        j = sel[bx1]
        b00 = sel[by0[:, None] + i[None, :]]
        b10 = sel[by0[:, None] + j[None, :]]
        b01 = sel[by1[:, None] + i[None, :]]
        b11 = sel[by1[:, None] + j[None, :]]
        sx = (rx0 * rx0 * (3 - 2 * rx0))[None, :, None]
        sy = (ry0 * ry0 * (3 - 2 * ry0))[:, None, None]
        X0, X1 = rx0[None, :, None], rx1[None, :, None]
        Y0, Y1 = ry0[:, None, None], ry1[:, None, None]
        u = X0 * gx[b00] + Y0 * gy[b00]
        v = X1 * gx[b10] + Y0 * gy[b10]
        a = u + sx * (v - u)
        u = X0 * gx[b01] + Y1 * gy[b01]
        v = X1 * gx[b11] + Y1 * gy[b11]
        b = u + sx * (v - u)
        n = a + sy * (b - a)
        if fractal:
            total += n * np.float32(1.0 / ratio)
        else:
            total += np.abs(n) * np.float32(1.0 / ratio)
        fx *= 2
        fy *= 2
        ratio *= 2
    if fractal:
        total = (total * 255 + 255) / 2
    else:
        total = total * 255
    return np.floor(np.clip(total, 0, 255) + 0.5) * np.float32(1 / 255)


_POOL = None
_THREADS = max(1, min(4, os.cpu_count() or 1))


def turbulence_rows_parallel(seed, base_fx, base_fy, octaves, fractal, xs, ys):
    """turbulence() split into row bands on a few threads (numpy releases the GIL); identical output."""
    global _POOL
    ys = np.asarray(ys, np.float64)
    n = len(ys) * len(xs)
    k = 1 if n < 8_000 else (2 if n < 60_000 else _THREADS)
    k = min(k, _THREADS, len(ys))
    if k <= 1:
        return turbulence(seed, base_fx, base_fy, octaves, fractal, xs, ys)
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_THREADS)
    bands = np.array_split(ys, k)
    parts = list(_POOL.map(lambda b: turbulence(seed, base_fx, base_fy, octaves, fractal, xs, b), bands))
    return np.concatenate(parts, axis=0)


def premultiply_u8(rgba):
    """resvg's multiply_alpha on an 8-bit image (rgba non-premultiplied, values on the 1/255 grid)."""
    out = rgba.copy()
    out[..., :3] = np.floor(rgba[..., :3] * rgba[..., 3:4] * 255 + 0.5) / 255
    return out


# --------------------------------------------------------------------------------------------------
# feColorMatrix / feComponentTransfer (both on non-premultiplied values)

def color_matrix_values(kind, values):
    """-> 4x5 matrix or None (identity)."""
    kind = (kind or "matrix").strip()
    if kind == "saturate":
        s = 1.0 if not values else values[0]
        s = max(0.0, s)
        return np.array([
            [0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s, 0, 0],
            [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s, 0, 0],
            [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s, 0, 0],
            [0, 0, 0, 1, 0]], np.float32)
    if kind == "hueRotate":
        a = math.radians(values[0] if values else 0.0)
        c, s = math.cos(a), math.sin(a)
        return np.array([
            [0.213 + c * 0.787 - s * 0.213, 0.715 - c * 0.715 - s * 0.715, 0.072 - c * 0.072 + s * 0.928, 0, 0],
            [0.213 - c * 0.213 + s * 0.143, 0.715 + c * 0.285 + s * 0.140, 0.072 - c * 0.072 - s * 0.283, 0, 0],
            [0.213 - c * 0.213 - s * 0.787, 0.715 - c * 0.715 + s * 0.715, 0.072 + c * 0.928 + s * 0.072, 0, 0],
            [0, 0, 0, 1, 0]], np.float32)
    if kind == "luminanceToAlpha":
        return np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
                         [0.2125, 0.7154, 0.0721, 0, 0]], np.float32)
    if kind == "matrix":
        if values is None or len(values) != 20:
            return None
        return np.array(values, np.float32).reshape(4, 5)
    return None


def color_matrix(img, m):
    if m is None:
        return img
    c = demultiply(img)
    out = c @ m[:, :4].T + m[:, 4]
    out = np.clip(out, 0, 1).astype(np.float32)
    return premultiply(out)


def transfer_channel(c, ftype, attrs):
    """One feFuncX applied to a non-premultiplied channel array (0..1)."""
    ftype = (ftype or "identity").strip()
    if ftype in ("table", "discrete"):
        v = attrs.get("tableValues") or []
        if not v:
            return c
        v = np.asarray(v, np.float32)
        n = len(v)
        if ftype == "table":
            if n == 1:
                return np.full_like(c, v[0])
            k = np.clip(np.floor(c * (n - 1)), 0, n - 2).astype(np.intp)
            return v[k] + (c - k / (n - 1)) * (n - 1) * (v[k + 1] - v[k])
        k = np.clip(np.floor(c * n), 0, n - 1).astype(np.intp)
        return v[k]
    if ftype == "linear":
        return attrs.get("slope", 1.0) * c + attrs.get("intercept", 0.0)
    if ftype == "gamma":
        return attrs.get("amplitude", 1.0) * np.power(c, attrs.get("exponent", 1.0)) + attrs.get("offset", 0.0)
    return c


def component_transfer(img, funcs):
    """funcs: {channel index: (type, attrs)}."""
    if not funcs:
        return img
    c = demultiply(img)
    for ch, (ftype, attrs) in funcs.items():
        with np.errstate(all="ignore"):
            v = transfer_channel(c[..., ch], ftype, attrs)
        c[..., ch] = np.clip(np.nan_to_num(v, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
    return premultiply(c)


# --------------------------------------------------------------------------------------------------
# feComposite / feBlend / feMerge (premultiplied)

def composite(i1, i2, op, k=(0.0, 0.0, 0.0, 0.0)):
    a1, a2 = i1[..., 3:4], i2[..., 3:4]
    if op == "in":
        return i1 * a2
    if op == "out":
        return i1 * (1 - a2)
    if op == "atop":
        return i1 * a2 + i2 * (1 - a1)
    if op == "xor":
        return i1 * (1 - a2) + i2 * (1 - a1)
    if op == "lighter":
        return np.minimum(i1 + i2, 1)
    if op == "arithmetic":
        k1, k2, k3, k4 = k
        out = np.float32(k1) * i1 * i2 + np.float32(k2) * i1 + np.float32(k3) * i2 + np.float32(k4)
        out = np.clip(out, 0, 1)
        out[..., :3] = np.minimum(out[..., :3], out[..., 3:4])
        return out.astype(np.float32)
    return i1 + i2 * (1 - a1)   # over


def blend(src, dst, mode):
    """feBlend: src = `in` (top), dst = `in2` (bottom). Premultiplied W3C compositing formulas."""
    S, D = src[..., :3], dst[..., :3]
    Sa, Da = src[..., 3:4], dst[..., 3:4]
    out_a = Sa + Da - Sa * Da
    if mode == "multiply":
        rgb = S * D + S * (1 - Da) + D * (1 - Sa)
    elif mode == "screen":
        rgb = S + D - S * D
    elif mode == "darken":
        rgb = S + D - np.maximum(S * Da, D * Sa)
    elif mode == "lighten":
        rgb = S + D - np.minimum(S * Da, D * Sa)
    elif mode in ("overlay", "hard-light"):
        if mode == "overlay":   # overlay(S, D) = hard-light(D, S)
            A, B, Aa, Ba = D, S, Da, Sa
        else:
            A, B, Aa, Ba = S, D, Sa, Da
        # hard-light with A as the "source": 2A <= Aa ? 2AB : AaBa - 2(Ba-B)(Aa-A)
        hl = np.where(2 * A <= Aa, 2 * A * B, Aa * Ba - 2 * (Ba - B) * (Aa - A))
        rgb = hl + S * (1 - Da) + D * (1 - Sa)
    elif mode == "difference":
        rgb = S + D - 2 * np.minimum(S * Da, D * Sa)
    elif mode == "exclusion":
        rgb = S + D - 2 * S * D
    elif mode == "color-dodge":
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(D == 0, S * (1 - Da),
                         np.where(S >= Sa, Sa * Da + S * (1 - Da) + D * (1 - Sa),
                                  Sa * np.minimum(Da, D * Sa / np.maximum(Sa - S, 1e-12)) + S * (1 - Da) + D * (1 - Sa)))
        rgb = t
    elif mode == "color-burn":
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(D >= Da, Sa * Da + S * (1 - Da) + D * (1 - Sa),
                         np.where(S == 0, D * (1 - Sa),
                                  Sa * (Da - np.minimum(Da, (Da - D) * Sa / np.maximum(S, 1e-12))) + S * (1 - Da) + D * (1 - Sa)))
        rgb = t
    elif mode == "soft-light":
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(Da > 0, D / np.maximum(Da, 1e-12), 0)
            s2 = 2 * S
            m4 = 4 * m
            dark = D * (Sa + (s2 - Sa) * (1 - m))
            mid = D * Sa + Da * (s2 - Sa) * ((m4 * m4 + m4) * (m - 1) + 7 * m)
            lite = D * Sa + Da * (s2 - Sa) * (np.sqrt(m) - m)
            t = np.where(s2 <= Sa, dark, np.where(4 * D <= Da, mid, lite))
        rgb = t + S * (1 - Da) + D * (1 - Sa)
    else:   # normal (and unsupported non-separable modes)
        rgb = S + D * (1 - Sa)
    out = np.empty_like(src)
    out[..., :3] = np.clip(rgb, 0, None)
    out[..., 3:4] = out_a
    out[..., :3] = np.minimum(out[..., :3], out_a)
    return out


# --------------------------------------------------------------------------------------------------
# feOffset / feMorphology / feDisplacementMap

def shift(img, dx, dy):
    """Integer shift; pixels shifted in are transparent."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    if abs(dx) >= w or abs(dy) >= h:
        return out
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = img[ys, xs]
    return out


def _window_reduce(a, lo, hi, axis, fn, fill):
    """out[i] = fn(a[i+lo .. i+hi]) along axis; out-of-range samples count as `fill` (log-step doubling)."""
    n = a.shape[axis]
    size = hi - lo + 1
    if size <= 0:
        return a
    l0, r0 = max(0, -lo), max(0, hi)
    pad = [(0, 0)] * a.ndim
    pad[axis] = (l0, r0)
    p = np.pad(a, pad, constant_values=fill)
    L = p.shape[axis] - size + 1

    def sl(start, stop):
        s = [slice(None)] * a.ndim
        s[axis] = slice(start, stop)
        return tuple(s)

    cur, width, offset, result, rem = p, 1, 0, None, size
    while rem:
        if rem & 1:
            seg = cur[sl(offset, offset + L)]
            result = seg if result is None else fn(result, seg)
            offset += width
        rem >>= 1
        if rem:
            cur = fn(cur[sl(0, cur.shape[axis] - width)], cur[sl(width, cur.shape[axis])])
            width *= 2
    start = lo + l0
    return result[sl(start, start + n)]


def morphology(img, rx, ry, dilate):
    """resvg's window: offsets [-ceil(r), ceil(r) - 1] on each axis, out-of-range pixels ignored."""
    h, w = img.shape[:2]
    cx = min(int(math.ceil(rx)) * 2, w)
    cy = min(int(math.ceil(ry)) * 2, h)
    tx, ty = cx // 2, cy // 2
    fn = np.maximum if dilate else np.minimum
    fill = -1.0 if dilate else 2.0
    out = img
    if cx > 0:
        out = _window_reduce(out, -tx, cx - 1 - tx, 1, fn, fill)
    if cy > 0:
        out = _window_reduce(out, -ty, cy - 1 - ty, 0, fn, fill)
    return np.clip(out, 0, 1).astype(np.float32)


_CH = {"R": 0, "G": 1, "B": 2, "A": 3}


def displacement_map(src, disp, scale_x, scale_y, xch, ych):
    """P'(x,y) = P(x + sx*(XC-.5), y + sy*(YC-.5)); nearest sample, outside = transparent (as resvg)."""
    h, w = src.shape[:2]
    dq = np.floor(np.clip(disp, 0, 1) * 255 + 0.5) / 255   # resvg reads 8-bit premultiplied values
    ox = dq[..., _CH.get(xch, 3)] - 0.5
    oy = dq[..., _CH.get(ych, 3)] - 0.5
    X = np.arange(w, dtype=np.float32)[None, :] + ox * np.float32(scale_x)
    Y = np.arange(h, dtype=np.float32)[:, None] + oy * np.float32(scale_y)
    X = np.sign(X) * np.floor(np.abs(X) + 0.5)    # Rust f32::round (half away from zero)
    Y = np.sign(Y) * np.floor(np.abs(Y) + 0.5)
    ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    xi = np.where(ok, X, 0).astype(np.intp)
    yi = np.where(ok, Y, 0).astype(np.intp)
    out = src[yi, xi]
    out[~ok] = 0
    return out
