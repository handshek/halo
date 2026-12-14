"""Pick the best of N base-model samples per prompt (self-distillation data).

Gates every sample (same gates as the eval), scores the passing ones with the *selection* scorer (LAION CLIP, a
different model from the eval's SigLIP 2, so we do not train to the test), adds a small bonus for using the
watercolor brushes, and keeps the top `k` per prompt as SFT rows.

    python -m paintkit.pick_samples runs/samples/pilot.jsonl --out data/self_pilot.jsonl --k 1
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from multiprocessing import Pool

from paintkit.gates import check_detailed, extract_svg
from paintkit.prompt import build_instruction

BRUSH_RE = re.compile(r'filter="url\(#(swatch|wet|bleed|grain|dry|paper)\)"')


ART = "an atmospheric fine-art watercolor painting on textured paper, soft washes, painterly, moody light"
KID = "a children's cartoon illustration, flat clip art, cute simple vector drawing"


def _gate(row):
    g = check_detailed(row["reply"])
    if not g.ok:
        return row, None, g.reasons[:1]
    return row, g.image.convert("RGB").resize((384, 384)), []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=7000)
    ap.add_argument("--brush-bonus", type=float, default=0.5, help="added per distinct brush used, max 3 brushes")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--style-weight", type=float, default=0.0,
                    help="weight on (fine-art watercolor minus cartoon/clip-art) similarity, same CLIP model")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--scored", default=None, help="write every scored sample here")
    a = ap.parse_args(argv)

    rows = [json.loads(line) for p in a.samples for line in open(p)]
    with Pool(a.workers) as pool:
        gated = pool.map(_gate, rows, chunksize=4)
    reasons = defaultdict(int)
    ok_rows, imgs = [], []
    for row, img, why in gated:
        if img is None:
            reasons[(why or ["?"])[0].split(":")[0]] += 1
            continue
        ok_rows.append(row)
        imgs.append(img)
    from paintkit.score import score_batch
    scores = score_batch([r["prompt"] for r in ok_rows], imgs, model_id="select", device=a.device) if ok_rows else []
    style = [0.0] * len(ok_rows)
    if ok_rows and a.style_weight:
        art = score_batch([ART] * len(ok_rows), imgs, model_id="select", device=a.device, template="{prompt}")
        kid = score_batch([KID] * len(ok_rows), imgs, model_id="select", device=a.device, template="{prompt}")
        style = [float(x) - float(y) for x, y in zip(art, kid)]
    by = defaultdict(list)
    for r, s, st in zip(ok_rows, scores, style):
        svg = extract_svg(r["reply"])
        brushes = len(set(BRUSH_RE.findall(svg)))
        r = {**r, "svg": svg, "chars": len(svg), "select": float(s), "brushes": brushes,
             "style": st,
             "rank": float(s) + a.brush_bonus * min(brushes, 3) + a.style_weight * st}
        by[r["prompt_id"]].append(r)
    if a.scored:
        with open(a.scored, "w") as f:
            for lst in by.values():
                for r in lst:
                    f.write(json.dumps({k: v for k, v in r.items() if k != "reply"}) + "\n")
    kept = []
    for pid, lst in by.items():
        lst = [r for r in lst if r["chars"] <= a.max_chars and r["select"] >= a.min_score]
        lst.sort(key=lambda r: -r["rank"])
        kept += lst[: a.k]
    with open(a.out, "w") as f:
        for r in kept:
            f.write(json.dumps({"messages": [{"role": "user", "content": build_instruction(r["prompt"])},
                                             {"role": "assistant", "content": r["svg"]}],
                                "reasoning_effort": "none", "prompt_id": r["prompt_id"],
                                "source_model": "self: thinkingmachines/Inkling-2-Mini (best-of-N)",
                                "select": r["select"], "brushes": r["brushes"]}) + "\n")
    n_prompts = len({r["prompt_id"] for r in rows})
    all_sel = sorted(r["select"] for lst in by.values() for r in lst)
    best = sorted(r["select"] for r in kept)
    q = lambda xs, p: round(xs[int(p * (len(xs) - 1))], 1) if xs else None  # noqa: E731
    print(json.dumps({"samples": len(rows), "prompts": n_prompts, "passed": len(ok_rows), "fail_reasons": reasons,
                      "kept": len(kept), "all_select_p50": q(all_sel, .5), "kept_select_p10_50_90":
                      [q(best, .1), q(best, .5), q(best, .9)],
                      "kept_chars_p50": q(sorted(r["chars"] for r in kept), .5),
                      "kept_brushes_p50": q(sorted(r["brushes"] for r in kept), .5)},
                     default=dict))


if __name__ == "__main__":
    main()
