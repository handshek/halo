"""Shorten an SVG by dropping its smallest marks (leaf elements on their own line) until it fits a character budget.

Keeps every wash/large shape and the overall composition; removes the tiniest detail marks first. Groups that end up
empty are removed too. Display/training-data tool only; the eval never calls it.
"""
from __future__ import annotations

import re

NUM = re.compile(r"-?\d*\.?\d+")
LEAF = re.compile(r"^\s*<(path|rect|ellipse|circle|polygon|polyline|line)\b[^>]*/>\s*$")


def _area(line: str) -> float:
    tag = LEAF.match(line).group(1)
    if tag == "rect":
        w = re.search(r'\bwidth="([\d.]+)"', line); h = re.search(r'\bheight="([\d.]+)"', line)
        return float(w.group(1)) * float(h.group(1)) if w and h else 1e9
    if tag in ("circle", "ellipse"):
        r = [float(x) for x in re.findall(r'\br[xy]?="([\d.]+)"', line)] or [1e4]
        return 3.14 * r[0] * (r[-1])
    m = re.search(r'\b(?:d|points)="([^"]*)"', line)
    if not m:
        return 1e9
    d = m.group(1)
    nums = [float(x) for x in NUM.findall(d)]
    if len(nums) < 4:
        return 0.0
    relative = bool(re.search(r"[a-z]", d.replace("e", "")))
    if relative:  # rough: walk relative commands as offsets from the first point
        xs, ys, x, y = [], [], nums[0], nums[1]
        for i in range(2, len(nums) - 1, 2):
            x += nums[i]; y += nums[i + 1]; xs.append(x); ys.append(y)
        xs.append(nums[0]); ys.append(nums[1])
    else:
        xs, ys = nums[0::2], nums[1::2]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def trim(svg: str, budget: int) -> str:
    lines = svg.split("\n")
    if len(svg) <= budget:
        return svg
    in_defs = False
    cands = []
    for i, ln in enumerate(lines):
        if "<defs" in ln: in_defs = True
        if "</defs>" in ln: in_defs = False; continue
        if not in_defs and LEAF.match(ln) and 'width="512"' not in ln:
            cands.append((_area(ln), i))
    cands.sort()
    drop, size = set(), len(svg)
    for area, i in cands:
        if size <= budget:
            break
        drop.add(i); size -= len(lines[i]) + 1
    out = [ln for i, ln in enumerate(lines) if i not in drop]
    text = "\n".join(out)
    prev = None
    while prev != text:  # remove groups left empty
        prev = text
        text = re.sub(r"\n\s*<g\b[^>]*>\s*\n\s*</g>", "", text)
    return text
