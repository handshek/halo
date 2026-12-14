import time

import numpy as np
import pytest

from paintkit.render import (RenderError, parse_color, parse_path, parse_transform, rasterize,
                             render_svg, render_svg_with_stats, mat_apply)
from paintkit.tests.fixtures import FIXTURES

H = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'


def px(img, x, y):
    return tuple(img.getpixel((x, y)))


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_fixtures_render(name):
    img = render_svg(FIXTURES[name])
    assert img.size == (512, 512) and img.mode == "RGB"
    assert np.asarray(img).std() > 1


def test_rect_colors_exact():
    img = render_svg(H + '<rect x="100" y="100" width="200" height="200" fill="#ff0000"/></svg>')
    assert px(img, 200, 200) == (255, 0, 0)
    assert px(img, 50, 50) == (255, 255, 255)
    # anti-aliased half-pixel edge
    img = render_svg(H + '<rect x="100.5" y="0" width="200" height="512" fill="black"/></svg>')
    assert 60 < px(img, 100, 10)[0] < 195  # 3x supersampling: 1/3..2/3 coverage


def test_fill_opacity_blend():
    img = render_svg(H + '<rect width="512" height="512" fill="blue"/>'
                     '<rect width="512" height="512" fill="red" fill-opacity="0.5"/></svg>')
    r, g, b = px(img, 10, 10)
    assert abs(r - 128) <= 1 and g == 0 and abs(b - 128) <= 1


def test_group_opacity_is_isolated():
    # two overlapping opaque circles in a 0.5 group: overlap must equal non-overlap of the top one
    img = render_svg(H + '<g opacity="0.5"><rect x="0" y="0" width="300" height="512" fill="red"/>'
                     '<rect x="200" y="0" width="312" height="512" fill="red"/></g></svg>')
    assert px(img, 250, 10) == px(img, 100, 10)


def test_evenodd_vs_nonzero():
    d = "M0 0 H512 V512 H0 Z M128 128 H384 V384 H128 Z"
    nz = render_svg(H + f'<path d="{d}" fill="black"/></svg>')
    eo = render_svg(H + f'<path d="{d}" fill="black" fill-rule="evenodd"/></svg>')
    assert px(nz, 256, 256) == (0, 0, 0)
    assert px(eo, 256, 256) == (255, 255, 255)


def test_style_overrides_attribute():
    img = render_svg(H + '<rect width="512" height="512" fill="red" style="fill: #00ff00"/></svg>')
    assert px(img, 10, 10) == (0, 255, 0)


def test_inheritance_and_current_color():
    img = render_svg(H + '<g fill="blue" color="lime"><rect width="256" height="512"/>'
                     '<rect x="256" width="256" height="512" fill="currentColor"/></g></svg>')
    assert px(img, 10, 10) == (0, 0, 255) and px(img, 300, 10) == (0, 255, 0)


def test_transform_compose():
    m = parse_transform("translate(10 20) scale(2)")
    p = mat_apply(m, np.array([[1.0, 1.0]]))
    assert np.allclose(p, [[12, 22]])
    m = parse_transform("rotate(90 50 50)")
    assert np.allclose(mat_apply(m, np.array([[100.0, 50.0]])), [[50, 100]])


def test_colors():
    assert parse_color("#abc")[:3] == (170, 187, 204)
    assert parse_color("rgb(10%,20%,100%)")[:3] == pytest.approx((25.5, 51, 255))
    assert parse_color("none") is None
    assert parse_color("CornflowerBlue")[:3] == (100, 149, 237)
    assert parse_color("currentColor", (1, 2, 3)) == (1, 2, 3, 1.0)
    assert parse_color("hsl(0,100%,50%)")[:3] == pytest.approx((255, 0, 0))


def test_viewbox_scaling():
    img = render_svg('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
                     '<rect x="50" y="0" width="50" height="100" fill="black"/></svg>')
    assert px(img, 300, 10) == (0, 0, 0) and px(img, 200, 10) == (255, 255, 255)


def test_gradient_endpoints():
    img = render_svg(H + '<defs><linearGradient id="g"><stop offset="0" stop-color="#000"/>'
                     '<stop offset="1" stop-color="#fff"/></linearGradient></defs>'
                     '<rect width="512" height="512" fill="url(#g)"/></svg>')
    assert px(img, 2, 10)[0] < 5 and px(img, 509, 10)[0] > 250 and abs(px(img, 256, 10)[0] - 128) < 4


def test_missing_gradient_uses_fallback_or_none():
    img = render_svg(H + '<rect width="512" height="512" fill="url(#nope) red"/></svg>')
    assert px(img, 10, 10) == (255, 0, 0)
    img = render_svg(H + '<rect width="512" height="512" fill="url(#nope)"/></svg>')
    assert px(img, 10, 10) == (255, 255, 255)


def test_blur_spreads():
    sharp = render_svg(H + '<rect x="200" y="200" width="112" height="112" fill="black"/></svg>')
    soft = render_svg(H + '<defs><filter id="b"><feGaussianBlur stdDeviation="10"/></filter></defs>'
                      '<rect x="200" y="200" width="112" height="112" fill="black" filter="url(#b)"/></svg>')
    assert px(sharp, 195, 256) == (255, 255, 255)
    assert px(soft, 195, 256)[0] < 230


def test_unknown_elements_skipped_and_counted():
    img, st = render_svg_with_stats(H + '<text>hi</text><image href="a.png"/><style>.a{}</style>'
                                    '<rect width="10" height="10"/></svg>')
    assert st["unsupported"] == {"text": 1, "image": 1, "style": 1}
    assert px(img, 5, 5) == (0, 0, 0)


@pytest.mark.parametrize("bad", [
    "", "not xml", "<svg", "<html></html>",
    '<!DOCTYPE svg [<!ENTITY a "aaaa">]><svg xmlns="http://www.w3.org/2000/svg">&a;</svg>',
    '<?xml version="1.0"?><!DOCTYPE svg><svg/>',
    "<svg>" + "x" * 300_000 + "</svg>",
])
def test_bad_input_raises(bad):
    with pytest.raises(RenderError):
        render_svg(bad)


def test_non_str_raises():
    with pytest.raises(RenderError):
        render_svg(None)


def test_garbage_attributes_dont_crash():
    svg = (H + '<rect x="abc" y="" width="-5" height="1e999" fill="#zzz" stroke-width="q"/>'
           '<circle r="nan" fill="red"/><path d="M 10 10 L 20 Q" stroke="black"/>'
           '<polygon points="1,2,3" fill="red"/><path d="garbage"/>'
           '<g transform="rotate(oops)"><ellipse rx="10" ry="0"/></g>'
           '<rect width="10" height="10" filter="url(#missing)"/>'
           '<rect width="100" height="100" fill="url(#g)"/><linearGradient id="g"/></svg>')
    render_svg(svg)


def test_rasterize_full_square():
    cov, (x0, y0) = rasterize([np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)], 512, 512)
    assert (x0, y0) == (0, 0) and cov.shape == (10, 10) and np.allclose(cov, 1)


def typical_svg():
    """~4 KB watercolour-like SVG: gradients, several blurred groups, many translucent paths."""
    base = FIXTURES["watercolor_scene"].replace("</svg>", "")
    extra = []
    rng = np.random.default_rng(1)
    while len(base) + sum(map(len, extra)) < 3900:
        x, y = rng.integers(30, 480, 2)
        extra.append(f'<path d="M{x} {y} q30 -40 70 -5 t50 30 c-20 30 -90 40 -120 -25z" '
                     f'fill="#{rng.integers(0, 0xffffff):06x}" fill-opacity="0.35" filter="url(#wash)"/>')
    return base + "".join(extra) + "</svg>"


def test_speed_typical_svg():
    svg = typical_svg()
    assert 3800 < len(svg) < 6000
    render_svg(svg)
    t = time.perf_counter()
    for _ in range(3):
        render_svg(svg)
    assert (time.perf_counter() - t) / 3 < 0.5


def test_speed_heavy_svg():
    """~6 KB of many translucent blurred paths: the worst realistic case."""
    parts = ['<defs><filter id="b"><feGaussianBlur stdDeviation="6"/></filter></defs>'
             '<rect width="512" height="512" fill="#f7f0e1"/>']
    rng = np.random.default_rng(0)
    while sum(map(len, parts)) < 5600:
        x, y = rng.integers(20, 490, 2)
        parts.append(f'<path d="M{x} {y} c40 -30 90 10 60 60 s-80 40 -60 -60z" fill="#4a7" '
                     f'fill-opacity="0.4" filter="url(#b)"/>')
    svg = H + "".join(parts) + "</svg>"
    t = time.perf_counter()
    render_svg(svg)
    assert time.perf_counter() - t < 2.0
