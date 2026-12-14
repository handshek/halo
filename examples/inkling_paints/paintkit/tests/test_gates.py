from paintkit.gates import check, check_detailed, extract_svg
from paintkit.prompt import MAX_SVG_CHARS
from paintkit.tests.fixtures import FIXTURES

H = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
GOOD = FIXTURES["watercolor_scene"]


def test_good_passes():
    ok, reasons, img = check(GOOD)
    assert ok, reasons
    assert img.size == (512, 512)


def test_extract_from_fenced_chatter():
    reply = "Sure! Here is your painting:\n```svg\n" + GOOD + "\n```\nHope you like it."
    assert extract_svg(reply) == GOOD
    assert check(reply)[0]


def test_first_svg_only():
    two = GOOD + "\n" + H + '<rect width="5" height="5"/></svg>'
    assert extract_svg(two) == GOOD


def test_no_svg():
    ok, reasons, img = check("I cannot paint that.")
    assert not ok and reasons == ["no_svg"] and img is None


def test_truncated():
    ok, reasons, _ = check(GOOD[:-20])
    assert not ok and "truncated" in reasons[0]


def test_parse_error():
    ok, reasons, _ = check(H + '<rect width="5" height="5"></svg>')
    assert not ok and reasons[0].startswith("parse_error")


def test_too_long():
    pad = '<rect x="1" y="1" width="2" height="2" fill="#123456" fill-opacity="0.01"/>' * (MAX_SVG_CHARS // 60)
    ok, reasons, _ = check(GOOD.replace("</svg>", pad + "</svg>"))
    assert not ok and any(r.startswith("too_long") for r in reasons)


def test_blank():
    r = check_detailed(H + '<rect width="512" height="512" fill="#f8f1e3"/></svg>')
    assert not r.ok and r.reasons[0].startswith("blank") and r.pixel_std < 1


def test_flat():
    r = check_detailed(H + '<rect width="512" height="512" fill="#f8f1e3"/>'
                       '<circle cx="256" cy="256" r="40" fill="black"/></svg>')
    # small dark dot: std high enough, but the paper covers > 97%
    assert not r.ok and r.reasons[0].startswith("flat"), r.numbers()


def test_pale_painting_not_flat():
    r = check_detailed(H + '<rect width="512" height="512" fill="#f8f1e3"/>'
                       '<ellipse cx="256" cy="300" rx="200" ry="120" fill="#9bb7d4" fill-opacity="0.5"/>'
                       '<circle cx="180" cy="180" r="60" fill="#e8a87c" fill-opacity="0.6"/></svg>')
    assert r.ok, r.numbers()


def test_disallowed_tolerance():
    one = GOOD.replace("</svg>", '<text x="1" y="9">a</text></svg>')
    r = check_detailed(one)
    assert r.ok and r.disallowed == {"text": 1}
    many = GOOD.replace("</svg>", '<text>a</text><image href="x"/><use href="#a"/></svg>')
    r = check_detailed(many)
    assert not r.ok and any(x.startswith("disallowed_elements") for x in r.reasons)
    assert "image" in r.reasons[-1] and "use" in r.reasons[-1]


def test_title_is_harmless():
    r = check_detailed(GOOD.replace("<defs>", "<title>x</title><desc>y</desc><defs>"))
    assert r.ok and r.n_disallowed == 0


def test_numbers_exposed():
    n = check_detailed(GOOD).numbers()
    assert set(n) >= {"svg_chars", "pixel_std", "dominant_frac", "n_disallowed"}
