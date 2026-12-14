"""Filters, clipping and masking: unit tests, resvg fidelity, robustness and speed."""

import random
import time

import numpy as np
import pytest

from paintkit import filters as fx
from paintkit.gates import check_detailed
from paintkit.render import RenderError, render_svg, render_svg_with_stats
from paintkit.tests.filter_fixtures import FILTER_FIXTURES, full_painting

H = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
E = "</svg>"
SQ = '<rect x="100" y="100" width="300" height="300" fill="#ff0000" %s/>'


def px(img, x, y):
    return tuple(int(v) for v in img.getpixel((x, y)))


def solid(rgba, h=4, w=4):
    a = np.empty((h, w, 4), np.float32)
    a[...] = rgba
    return a


# ---- feTurbulence (values below were read from resvg: the port must reproduce them exactly)

def test_turbulence_matches_reference_values():
    xs = np.arange(10, 14, dtype=float)
    n = fx.turbulence(1, 0.05, 0.05, 1, False, xs, np.array([10.0]))
    assert (np.round(n[0, :, 3] * 255).astype(int) == [80, 90, 99, 106]).all()
    n = fx.turbulence(2, 0.05, 0.05, 1, False, xs, np.array([10.0]))
    assert (np.round(n[0, :, 3] * 255).astype(int) == [4, 10, 16, 23]).all()


def test_turbulence_seed_handling_and_tables():
    sel, g = fx.perlin_tables(0)
    assert sel.shape == (514,) and g.shape == (514, 4, 2)
    assert sorted(sel[:256].tolist()) == list(range(256))          # a permutation
    assert np.allclose(np.hypot(g[..., 0], g[..., 1]), 1, atol=1e-6)  # unit gradients
    assert (sel[256:] == sel[:258]).all()
    # seed -1 maps to 2 via setup_seed; resvg truncates fractional seeds
    s1, _ = fx.perlin_tables(-1)
    s2, _ = fx.perlin_tables(2)
    assert (s1 == s2).all()
    img1 = render_svg(H + '<filter id="f"><feTurbulence baseFrequency="0.05" seed="1.9"/></filter>'
                      '<rect width="512" height="512" filter="url(#f)"/>' + E)
    img2 = render_svg(H + '<filter id="f"><feTurbulence baseFrequency="0.05" seed="1"/></filter>'
                      '<rect width="512" height="512" filter="url(#f)"/>' + E)
    assert img1.tobytes() == img2.tobytes()


def test_fractal_noise_is_mid_grey_on_average():
    xs = np.arange(256, dtype=float)
    n = fx.turbulence(3, 0.05, 0.05, 4, True, xs, xs)
    assert abs(n.mean() - 0.5) < 0.05 and n.std() > 0.03


# ---- pixel primitives

def test_colour_space_roundtrip_and_lut():
    assert fx.LUT_TO_LINEAR[128] == 55 and fx.LUT_TO_SRGB[55] == 128
    img = fx.quantize(np.random.default_rng(0).random((8, 8, 4)).astype(np.float32))
    img[..., :3] *= img[..., 3:4]
    back = fx.convert(fx.convert(img, "srgb", "linear"), "linear", "srgb")
    assert np.abs(back - img)[..., 3].max() < 1e-6
    assert fx.convert(img, "srgb", "srgb") is img


def test_composite_operators():
    a, b = solid([0.5, 0, 0, 0.5]), solid([0, 0, 1, 1])
    assert np.allclose(fx.composite(a, b, "over")[0, 0], [0.5, 0, 0.5, 1])
    assert np.allclose(fx.composite(a, b, "in")[0, 0], [0.5, 0, 0, 0.5])
    assert np.allclose(fx.composite(a, b, "out")[0, 0], 0)
    assert np.allclose(fx.composite(a, b, "atop")[0, 0], [0.5, 0, 0.5, 1])
    assert np.allclose(fx.composite(a, b, "xor")[0, 0], [0, 0, 0.5, 0.5])
    ar = fx.composite(a, b, "arithmetic", (0, 1, 1, 0))
    assert np.allclose(ar[0, 0], [0.5, 0, 1, 1])
    ar = fx.composite(a, b, "arithmetic", (0, 0, 0, 2))  # clamped, rgb <= alpha
    assert np.allclose(ar[0, 0], 1)


def test_blend_modes():
    s, d = solid([0.6, 0.6, 0.6, 1]), solid([0.5, 0.2, 1.0, 1])
    assert np.allclose(fx.blend(s, d, "multiply")[0, 0], [0.3, 0.12, 0.6, 1])
    assert np.allclose(fx.blend(s, d, "screen")[0, 0], [0.8, 0.68, 1.0, 1])
    assert np.allclose(fx.blend(s, d, "darken")[0, 0], [0.5, 0.2, 0.6, 1])
    assert np.allclose(fx.blend(s, d, "lighten")[0, 0], [0.6, 0.6, 1.0, 1])
    assert np.allclose(fx.blend(s, d, "normal")[0, 0], [0.6, 0.6, 0.6, 1])
    ov = fx.blend(s, d, "overlay")[0, 0]   # backdrop 0.5 -> 2*s*d = 0.6 ; 0.2 -> 0.24 ; 1.0 -> 1
    assert np.allclose(ov, [0.6, 0.24, 1.0, 1])
    t = fx.blend(solid([0, 0, 0, 0]), d, "multiply")
    assert np.allclose(t, d)   # transparent source leaves the backdrop


def test_color_matrix_and_transfer():
    img = solid([0.8, 0.4, 0.2, 1])
    grey = fx.color_matrix(img, fx.color_matrix_values("saturate", [0]))[0, 0]
    assert np.allclose(grey[:3], grey[0], atol=1e-6)
    l2a = fx.color_matrix(img, fx.color_matrix_values("luminanceToAlpha", None))[0, 0]
    assert np.allclose(l2a, [0, 0, 0, 0.2125 * 0.8 + 0.7154 * 0.4 + 0.0721 * 0.2], atol=1e-6)
    assert fx.color_matrix_values("matrix", [1, 2, 3]) is None
    c = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float32)
    assert np.allclose(fx.transfer_channel(c, "table", {"tableValues": [0, 1, 0]}), [0, 0.5, 1, 0.5, 0])
    assert np.allclose(fx.transfer_channel(c, "discrete", {"tableValues": [0.2, 0.8]}), [0.2, 0.2, 0.8, 0.8, 0.8])
    assert np.allclose(fx.transfer_channel(c, "linear", {"slope": 2, "intercept": -0.5}), [-0.5, 0, 0.5, 1, 1.5])
    assert np.allclose(fx.transfer_channel(c, "gamma", {"amplitude": 1, "exponent": 2, "offset": 0}), c * c)


def test_morphology_and_shift():
    a = np.zeros((9, 9, 4), np.float32)
    a[4, 4] = 1
    d = fx.morphology(a, 1, 1, dilate=True)   # resvg window: offsets -1..0
    assert d[4:6, 4:6, 3].sum() == 4 and d[..., 3].sum() == 4
    assert fx.morphology(d, 1, 1, dilate=False)[..., 3].sum() == 1
    s = fx.shift(a, 2, -3)
    assert s[1, 6, 3] == 1 and s[..., 3].sum() == 1
    assert fx.shift(a, 50, 0).sum() == 0


def test_displacement_shift():
    src = np.zeros((20, 20, 4), np.float32)
    src[10, 10] = 1
    disp = solid([1.0, 0.5, 0, 1], 20, 20)     # R = 1 -> sample x + 0.5 * scale
    out = fx.displacement_map(src, disp, 8, 8, "R", "G")
    assert out[10, 6, 3] == 1 and out[..., 3].sum() == 1


# ---- filters through the renderer

def test_flood_and_offset_and_empty_filter():
    img = render_svg(H + '<filter id="f"><feFlood flood-color="#0000ff" flood-opacity="1"/></filter>'
                     + SQ % 'filter="url(#f)"' + E)
    assert px(img, 250, 250) == (0, 0, 255) and px(img, 75, 250) == (0, 0, 255)  # fills the -10% region
    assert px(img, 50, 250) == (255, 255, 255)
    img = render_svg(H + '<filter id="f"/>' + SQ % 'filter="url(#f)"' + E)
    assert px(img, 250, 250) == (255, 255, 255)   # empty filter: element not rendered
    img = render_svg(H + '<filter id="f" x="0" y="0" width="1.5" height="1.5"><feOffset dx="30" dy="20"/></filter>'
                     + SQ % 'filter="url(#f)"' + E)
    assert px(img, 115, 250) == (255, 255, 255) and px(img, 420, 410) == (255, 0, 0)


def test_named_results_and_source_alpha():
    img = render_svg(H + '<filter id="f"><feFlood flood-color="lime" result="g"/>'
                     '<feComposite in="g" in2="SourceAlpha" operator="in" result="c"/>'
                     '<feMerge><feMergeNode in="SourceGraphic"/><feMergeNode in="c"/></feMerge></filter>'
                     + SQ % 'filter="url(#f)"' + E)
    assert px(img, 250, 250) == (0, 255, 0) and px(img, 80, 250) == (255, 255, 255)


def test_linear_vs_srgb_interpolation_differs():
    body = ('<filter id="f" color-interpolation-filters="%s"><feTurbulence baseFrequency="0.05"/></filter>'
            '<rect width="512" height="512" filter="url(#f)"/>')
    lin = np.asarray(render_svg(H + body % "linearRGB" + E), float)
    srgb = np.asarray(render_svg(H + body % "sRGB" + E), float)
    assert np.abs(lin - srgb).mean() > 5


def test_clip_path():
    clip = '<clipPath id="c"><circle cx="250" cy="250" r="100"/></clipPath>'
    img = render_svg(H + clip + SQ % 'clip-path="url(#c)"' + E)
    assert px(img, 250, 250) == (255, 0, 0) and px(img, 110, 110) == (255, 255, 255)
    obb = '<clipPath id="c" clipPathUnits="objectBoundingBox"><rect x="0.5" y="0" width="0.5" height="1"/></clipPath>'
    img = render_svg(H + obb + '<g clip-path="url(#c)">' + SQ % '' + '</g>' + E)
    assert px(img, 150, 250) == (255, 255, 255) and px(img, 350, 250) == (255, 0, 0)
    eo = ('<clipPath id="c"><path clip-rule="evenodd" d="M100 100 h300 v300 h-300z M200 200 h100 v100 h-100z"/>'
          '</clipPath>')
    img = render_svg(H + eo + SQ % 'clip-path="url(#c)"' + E)
    assert px(img, 250, 250) == (255, 255, 255) and px(img, 150, 150) == (255, 0, 0)


def test_clip_and_mask_reference_rules():
    # missing reference: ignored (resvg); reference to the wrong element kind: not rendered
    assert px(render_svg(H + SQ % 'clip-path="url(#nope)"' + E), 250, 250) == (255, 0, 0)
    assert px(render_svg(H + SQ % 'mask="url(#nope)"' + E), 250, 250) == (255, 0, 0)
    img = render_svg(H + '<linearGradient id="g"/>' + SQ % 'clip-path="url(#g)"' + E)
    assert px(img, 250, 250) == (255, 255, 255)
    # self-referencing clip / mask: no crash, no recursion
    render_svg(H + '<clipPath id="c" clip-path="url(#c)"><rect width="9" height="9"/></clipPath>'
               + SQ % 'clip-path="url(#c)"' + E)
    render_svg(H + '<mask id="m"><rect width="512" height="512" fill="white" mask="url(#m)"/></mask>'
               + SQ % 'mask="url(#m)"' + E)


def test_mask_luminance():
    def masked(fill):
        return render_svg(H + f'<mask id="m"><rect width="512" height="512" fill="{fill}"/></mask>'
                          + SQ % 'mask="url(#m)"' + E)
    assert px(masked("white"), 250, 250) == (255, 0, 0)
    assert px(masked("black"), 250, 250) == (255, 255, 255)
    r, g, b = px(masked("#808080"), 250, 250)
    assert r == 255 and abs(g - 127) <= 2
    # default mask region is the bbox -10%..120%; maskContentUnits=objectBoundingBox
    img = render_svg(H + '<mask id="m" maskContentUnits="objectBoundingBox"><rect width="0.5" height="1" fill="white"/></mask>'
                     + SQ % 'mask="url(#m)"' + E)
    assert px(img, 150, 250) == (255, 0, 0) and px(img, 350, 250) == (255, 255, 255)


def test_gates_allow_new_elements():
    for name in ("paper_grain_multiply", "clip_silhouette_washes", "mask_gradient_fade", "chain_bleed_5"):
        r = check_detailed(FILTER_FIXTURES[name])
        assert r.n_disallowed == 0, (name, r.disallowed)
    _, st = render_svg_with_stats(FILTER_FIXTURES["full_painting"])
    assert st["n_unsupported"] == 0


# ---- fidelity vs resvg (dev-only dependency)

@pytest.mark.parametrize("name", sorted(FILTER_FIXTURES))
def test_filter_fixture_fidelity(name):
    pytest.importorskip("resvg_py")
    from paintkit.tests.compare_reference import reference
    ours = np.asarray(render_svg(FILTER_FIXTURES[name]), np.int16)
    ref = np.asarray(reference(FILTER_FIXTURES[name]), np.int16)
    assert np.abs(ours - ref).mean() < 6.0


# ---- robustness and limits

def test_absurd_parameters_are_clamped_not_fatal():
    img, st = render_svg_with_stats(
        H + '<filter id="f"><feTurbulence baseFrequency="1e5 -3" numOctaves="1000000"/></filter>'
        '<filter id="g" filterUnits="userSpaceOnUse" x="-1e5" y="-1e5" width="1e6" height="1e6">'
        '<feTurbulence type="fractalNoise" baseFrequency="1e5" numOctaves="999999"/></filter>'
        '<filter id="d"><feDisplacementMap scale="1e300" in2="SourceGraphic"/><feMorphology radius="1e6"/>'
        '<feOffset dx="1e6" dy="-1e6"/><feGaussianBlur stdDeviation="1e6"/></filter>'
        + SQ % 'filter="url(#f)"' + SQ % 'filter="url(#g)"' + SQ % 'filter="url(#d)"' + E)
    assert any("numOctaves" in w for w in st["warnings"])


def test_filter_work_budget_raises_render_error():
    svg = H + "".join(f'<filter id="f{i}" filterUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">'
                      f'<feTurbulence baseFrequency="0.05" numOctaves="10" seed="{i}"/></filter>'
                      f'<rect width="512" height="512" filter="url(#f{i})"/>' for i in range(60)) + E
    t = time.perf_counter()
    with pytest.raises(RenderError):
        render_svg(svg)
    assert time.perf_counter() - t < 6


def test_too_many_primitives_truncated():
    prims = '<feOffset dx="1"/>' * 200
    _, st = render_svg_with_stats(H + f'<filter id="f">{prims}</filter>' + SQ % 'filter="url(#f)"' + E)
    assert any("primitives" in w for w in st["warnings"])


_FUZZ_ATTRS = ["scale", "in", "in2", "result", "numOctaves", "radius", "baseFrequency", "values", "tableValues",
               "k1", "k4", "stdDeviation", "x", "y", "width", "height", "dx", "dy", "seed", "type", "operator", "mode",
               "slope", "exponent", "amplitude", "clip-path", "mask", "filter", "clipPathUnits", "maskUnits",
               "maskContentUnits", "primitiveUnits", "filterUnits", "xChannelSelector", "flood-color", "flood-opacity",
               "color-interpolation-filters", "transform", "clip-rule", "opacity", "d", "r"]
_FUZZ_VALS = ["-9e99", "nan", "inf", "-1", "0", "1e6", "1e5 1e5", "x", "", "url(#paper)", "url(#m)", "url(#fz)",
              "SourceAlpha", "objectBoundingBox", "userSpaceOnUse", "1 2 3", "1e-30", "999999", "R", "arithmetic",
              "rotate(90)", "scale(0)", "matrix(0 0 0 0 0 0)", "scale(1e5)", "-50%", "300%", "10 -10"]
_FUZZ_TAGS = ["feTurbulence", "feDisplacementMap", "feMorphology", "feMerge", "feMergeNode", "feFuncA", "feFlood",
              "feComposite", "feBlend", "feColorMatrix", "feComponentTransfer", "feOffset", "feGaussianBlur",
              "mask", "clipPath", "filter", "g", "rect", "circle", "path"]


def mutate_svg(svg, rng):
    """Structure-preserving mutation: random attributes/elements on a parsed tree (so XML stays valid)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(svg)
    for _ in range(rng.randint(1, 10)):
        els = list(root.iter())
        el = rng.choice(els)
        r = rng.random()
        if r < 0.55:
            el.set(rng.choice(_FUZZ_ATTRS), rng.choice(_FUZZ_VALS))
        elif r < 0.85:
            ch = ET.SubElement(el, rng.choice(_FUZZ_TAGS))
            for _ in range(rng.randint(0, 3)):
                ch.set(rng.choice(_FUZZ_ATTRS), rng.choice(_FUZZ_VALS))
            if rng.random() < 0.3:
                ch.set("id", rng.choice(["paper", "m", "fz"]))
        elif len(el):
            el.remove(rng.choice(list(el)))
    return ET.tostring(root, encoding="unicode")


def test_fuzz_filter_documents_only_render_error():
    rng = random.Random(7)
    base = list(FILTER_FIXTURES.values())
    for _ in range(150):
        try:
            render_svg(mutate_svg(rng.choice(base), rng), size=rng.choice([64, 128]))
        except RenderError:
            pass


# ---- speed

def six_kb_painting():
    """~6 KB painting with 4 filters (paper grain, wet edges, granulation, glow) + clip + mask."""
    svg = full_painting().replace(
        "</defs>", '<filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="6" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>', 1)
    extra, rng = [], np.random.default_rng(3)
    while len(svg) + sum(map(len, extra)) < 6000:
        x, y = rng.integers(40, 470, 2)
        f = ["wet", "glow", "gran"][len(extra) % 3]
        extra.append(f'<path d="M{x} {y} q25 -30 60 -4 t40 25 c-20 25 -80 30 -100 -21z" '
                     f'fill="#{rng.integers(0, 0xffffff):06x}" fill-opacity="0.4" filter="url(#{f})"/>')
    return svg.replace("</g></svg>", "".join(extra) + "</g></svg>")


def test_speed_six_kb_painting_with_filters():
    svg = six_kb_painting()
    assert 5500 < len(svg) < 7000
    render_svg(svg)
    t = time.perf_counter()
    for _ in range(3):
        render_svg(svg)
    assert (time.perf_counter() - t) / 3 < 1.5


# ---- many filtered marks (kit swatch brush): noise cache, working-region margin, budget

def _marks_svg(n=300, seed=0):
    rng = np.random.default_rng(seed)
    parts = [H, '<g filter="url(#paper)"><rect width="512" height="512" fill="#f5efe0"/>',
             '<g transform="translate(256 256) rotate(17)">']
    for _ in range(n):
        x, y = rng.uniform(-230, 230, 2)
        parts.append(f'<path d="M-6 0q6-3 12 0" transform="translate({x:.0f} {y:.1f}) rotate({rng.integers(0, 180)})" '
                     f'stroke="#c58" stroke-width="3" filter="url(#swatch)"/>')
    return "".join(parts) + "</g></g>" + E


def test_noise_cache_is_exact():
    from paintkit import render as R
    svg = H + "".join(f'<circle cx="{40 + 30 * i}" cy="{60 + 20 * i}" r="8" fill="#a33" transform="translate({i * 7} 3)" '
                      f'filter="url(#n)"/>' for i in range(12)) + \
        '<filter id="n" filterUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">' \
        '<feTurbulence type="fractalNoise" baseFrequency="0.07" numOctaves="3" seed="4" result="t"/>' \
        '<feComposite in="t" in2="SourceGraphic" operator="in"/></filter>' + E
    cached = render_svg(svg)
    old = R.TURB_TILE, R.MAX_TURB_TILES
    try:
        R.MAX_TURB_TILES = 0   # tiles computed but never kept -> every crop computed fresh
        fresh = render_svg(svg)
    finally:
        R.TURB_TILE, R.MAX_TURB_TILES = old
    assert cached.tobytes() == fresh.tobytes()


def test_straight_line_with_obb_filter_renders():
    img = render_svg(H + '<filter id="b"><feGaussianBlur stdDeviation="2"/></filter>'
                     '<line x1="50" y1="256" x2="450" y2="256" stroke="black" stroke-width="6" filter="url(#b)"/>' + E)
    assert px(img, 250, 256)[0] < 100


def test_three_hundred_kit_marks_render_fast():
    from paintkit.kit import with_kit
    svg = with_kit(_marks_svg(300))
    render_svg(svg)
    t = time.perf_counter()
    render_svg(svg)
    assert time.perf_counter() - t < 6.0
