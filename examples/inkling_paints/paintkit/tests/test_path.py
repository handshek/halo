import math

import numpy as np
import pytest

from paintkit.render import PathError, parse_path, tokenize_path


def test_tokenize_compact_numbers():
    assert tokenize_path("M10-20.5.5L1e2,3") == [("M", [10, -20.5, 0.5]), ("L", [100, 3])]


def test_tokenize_arc_flags_without_separators():
    assert tokenize_path("a25 25 0 1150 0") == [("a", [25, 25, 0, 1, 1, 50, 0])]
    assert tokenize_path("A5,5,0,0,1,10,10") == [("A", [5, 5, 0, 0, 1, 10, 10])]


def test_tokenize_errors():
    with pytest.raises(PathError):
        tokenize_path("10 10")
    with pytest.raises(PathError):
        tokenize_path("M 10 10 L # 5")


def test_lines_abs_rel_implicit():
    (pts, closed), = parse_path("M10 10 20 10 l0 10 h-10 v-10 z")
    assert closed
    assert np.allclose(pts, [[10, 10], [20, 10], [20, 20], [10, 20], [10, 10]])


def test_relative_moveto_after_close():
    sp = parse_path("m10 10 h10 v10 z m5 5 h1")
    assert len(sp) == 2
    assert np.allclose(sp[1][0][0], [15, 15])  # relative to the subpath start after z
    assert not sp[1][1]


def test_cubic_endpoints_and_smooth_reflection():
    (pts, _), = parse_path("M0 0 C 0 100 100 100 100 0 S 200 -100 200 0")
    assert np.allclose(pts[0], [0, 0]) and np.allclose(pts[-1], [200, 0])
    # first curve peaks at y=75, the reflected one dips to y=-75
    assert pts[:, 1].max() == pytest.approx(75, abs=0.5)
    assert pts[:, 1].min() == pytest.approx(-75, abs=0.5)


def test_quad_and_t():
    (pts, _), = parse_path("M0 0 Q 50 100 100 0 T 200 0")
    assert pts[:, 1].max() == pytest.approx(50, abs=0.5)
    assert pts[:, 1].min() == pytest.approx(-50, abs=0.5)


def test_arc_semicircle():
    (pts, _), = parse_path("M0 0 A 50 50 0 0 1 100 0")
    r = np.hypot(pts[:, 0] - 50, pts[:, 1])
    assert np.allclose(r, 50, atol=1e-6)
    assert pts[:, 1].min() == pytest.approx(-50, abs=0.2)  # sweep=1 goes through negative y


def test_arc_large_flag_and_radius_scaling():
    (pts, _), = parse_path("M0 0 A 10 10 0 0 0 100 0")  # radius too small -> scaled to 50
    r = np.hypot(pts[:, 0] - 50, pts[:, 1])
    assert np.allclose(r, 50, atol=1e-6)
    (big, _), = parse_path("M0 0 A 60 60 0 1 0 60 0")
    (small, _), = parse_path("M0 0 A 60 60 0 0 0 60 0")
    span = lambda p: np.ptp(p[:, 1])
    assert span(big) > span(small)


def test_arc_zero_radius_is_line():
    (pts, _), = parse_path("M0 0 A 0 10 0 0 0 30 40")
    assert np.allclose(pts[-1], [30, 40]) and len(pts) == 2


def test_broken_path_renders_prefix():
    errs = []
    sp = parse_path("M0 0 L10 0 L10 10 L # 4", errors=errs)
    assert errs and len(sp) == 1 and np.allclose(sp[0][0][-1], [10, 10])


def test_too_few_args_stops():
    errs = []
    sp = parse_path("M0 0 L10 0 C 1 2", errors=errs)
    assert errs and np.allclose(sp[0][0][-1], [10, 0])


def test_flattening_density_scales():
    (lo, _), = parse_path("M0 0 C 0 100 100 100 100 0", scale=0.5)
    (hi, _), = parse_path("M0 0 C 0 100 100 100 100 0", scale=8)
    assert len(hi) > len(lo)
