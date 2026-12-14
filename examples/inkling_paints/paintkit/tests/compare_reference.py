"""Compare paintkit.render against resvg (reference) on the hand-written fixtures.

Run: .venv/bin/python -m paintkit.tests.compare_reference            (basic fixtures -> out/compare.png)
     .venv/bin/python -m paintkit.tests.compare_reference --filters  (filter/clip/mask -> out/filters_compare.png)
Rows: ours | resvg | |diff| x4. Prints mean abs pixel diff (0-255) per fixture.
Needs resvg-py, which is a dev-only dependency (never imported by the eval).

resvg-py 0.5.0 applies feDisplacementMap's scale twice (offset = scale^2 * (C - 0.5)); we follow the spec and
browsers (scale once). So the reference SVG gets scale -> sign(s) * sqrt(|s|) before resvg renders it, which
makes resvg's output the spec-correct image. (render.RESVG_DISPLACEMENT_COMPAT=True reproduces the bug instead.)
"""

import io
import math
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from paintkit.render import render_svg_with_stats
from paintkit.tests.filter_fixtures import FILTER_FIXTURES
from paintkit.tests.fixtures import FIXTURES

OUT = Path(__file__).parent / "out"


def _spec_displacement(svg):
    def fix(m):
        s = float(m.group(2))
        return f'{m.group(1)}"{math.copysign(math.sqrt(abs(s)), s):.6g}"'
    return re.sub(r'(<feDisplacementMap\b[^>]*?\bscale=)"([^"]*)"', fix, svg)


def reference(svg, size=512):
    import resvg_py
    svg = _spec_displacement(svg)
    png = resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size, background="#ffffff")
    return Image.open(io.BytesIO(bytes(png))).convert("RGB")


def main(size=512, fixtures=None, out_name="compare.png"):
    OUT.mkdir(exist_ok=True)
    fixtures = FIXTURES if fixtures is None else fixtures
    rows, results = [], []
    for name, svg in fixtures.items():
        t = time.perf_counter()
        ours, st = render_svg_with_stats(svg, size)
        ms = (time.perf_counter() - t) * 1000
        ref = reference(svg, size)
        a, b = np.asarray(ours, np.int16), np.asarray(ref, np.int16)
        d = np.abs(a - b)
        mad = float(d.mean())
        bad = float((d.max(axis=2) > 32).mean() * 100)
        results.append((name, mad, bad, ms))
        diff = Image.fromarray(np.clip(d * 4, 0, 255).astype(np.uint8))
        rows.append((name, ours, ref, diff, mad))
        print(f"{name:38s} MAD {mad:6.2f}  px>32: {bad:5.2f}%  {ms:6.0f} ms  unsupported={st['unsupported']}")
    mads = [r[1] for r in results]
    print(f"\nmean MAD {np.mean(mads):.2f}  median {np.median(mads):.2f}  max {np.max(mads):.2f} "
          f"| mean render {np.mean([r[3] for r in results]):.0f} ms")
    t = 192
    sheet = Image.new("RGB", (3 * t + 220, len(rows) * t), "white")
    dr = ImageDraw.Draw(sheet)
    for i, (name, o, r, d, mad) in enumerate(rows):
        for j, im in enumerate((o, r, d)):
            sheet.paste(im.resize((t, t), Image.LANCZOS), (220 + j * t, i * t))
        dr.text((6, i * t + 8), f"{name}\nMAD {mad:.2f}\nours | resvg | diff x4", fill="black")
    sheet.save(OUT / out_name)
    return results


if __name__ == "__main__":
    import sys
    if "--filters" in sys.argv:
        main(fixtures=FILTER_FIXTURES, out_name="filters_compare.png")
    else:
        main()
