"""Pick the best practice pictures: gates + SELECTION scorer, best K per prompt -> SFT jsonl.

Usage:
    python -m paintkit.select_best generated.jsonl --out sft.jsonl [--k 2] [--min-score 22]
        [--scorer select] [--device mps] [--sheet contact.png] [--stats stats.json] [--scored scored.jsonl]

Input rows:  {"prompt_id", "prompt", "model", "sample", "svg"}   ("svg" may be the raw reply)
Output rows: {"messages": [{"role": "user", "content": build_instruction(prompt)},
                           {"role": "assistant", "content": <extracted svg>}],
              "reasoning_effort": "none", "prompt_id": ..., "source_model": ...}
"reasoning_effort" is read by the Halo config (reasoning_effort_field) so training turns thinking off
the same way the eval does.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from paintkit.gates import check_detailed
from paintkit.prompt import build_instruction

DEFAULT_K = 2
DEFAULT_MIN_SCORE = 22.0  # 100 * cosine under the "select" scorer; tune from the score histogram


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"warning: bad json on line {ln}", file=sys.stderr)


def contact_sheet(items, path, tile=192, cols=6):
    """items: list of (image, caption)."""
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 34)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (im, cap) in enumerate(items):
        x, y = (i % cols) * tile, (i // cols) * (tile + 34)
        sheet.paste(im.resize((tile, tile), Image.LANCZOS), (x, y))
        d.text((x + 3, y + tile + 2), cap[:34], fill="black")
        d.text((x + 3, y + tile + 16), cap[34:68], fill="black")
    sheet.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("generated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    ap.add_argument("--scorer", default="select", help="score preset (never 'eval': don't train to the test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--stats", default=None, help="stats json path (default: <out>.stats.json)")
    ap.add_argument("--sheet", default=None, help="contact sheet png (default: <out>.sheet.png)")
    ap.add_argument("--sheet-n", type=int, default=36)
    ap.add_argument("--scored", default=None, help="optional: write every candidate with gate+score info")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.scorer == "eval":
        ap.error("--scorer eval would train to the test; use 'select'")

    from paintkit.score import score_batch

    t0 = time.time()
    rows = list(read_jsonl(a.generated))
    gate_fail = Counter()
    by_model = defaultdict(Counter)
    cands = []  # (row, svg, image)
    for r in rows:
        g = check_detailed(r.get("svg", ""))
        m = r.get("model", "?")
        by_model[m]["total"] += 1
        r["_gate"] = g.numbers()
        if g.ok:
            by_model[m]["passed_gates"] += 1
            cands.append((r, g.svg, g.image))
        else:
            for reason in g.reasons:
                gate_fail[reason.split(":")[0]] += 1
    print(f"{len(rows)} rows, {len(cands)} pass gates ({time.time() - t0:.0f}s)", file=sys.stderr)

    scores = []
    for s in range(0, len(cands), 256):
        chunk = cands[s:s + 256]
        scores += score_batch([c[0]["prompt"] for c in chunk], [c[2] for c in chunk], model_id=a.scorer,
                              device=a.device, batch_size=a.batch_size)
        print(f"scored {min(s + 256, len(cands))}/{len(cands)}", file=sys.stderr)

    per_prompt = defaultdict(list)
    for (r, svg, im), sc in zip(cands, scores):
        r["_score"] = sc
        per_prompt[r["prompt_id"]].append((sc, r, svg, im))

    kept, below = [], 0
    for pid, lst in per_prompt.items():
        lst.sort(key=lambda x: -x[0])
        good = [x for x in lst if x[0] >= a.min_score]
        below += len(lst) - len(good)
        kept += good[:a.k]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for sc, r, svg, im in kept:
            f.write(json.dumps({
                "messages": [{"role": "user", "content": build_instruction(r["prompt"])},
                             {"role": "assistant", "content": svg}],
                "reasoning_effort": "none",
                "prompt_id": r["prompt_id"],
                "source_model": r.get("model", "?"),
            }, ensure_ascii=False) + "\n")
    if a.scored:
        with open(a.scored, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r.get(k) for k in ("prompt_id", "prompt", "model", "sample")}
                                   | {"gate": r["_gate"], "score": r.get("_score")}) + "\n")

    all_prompts = {r["prompt_id"] for r in rows}
    sel_by_model = Counter(r.get("model", "?") for _, r, _, _ in kept)
    srt = sorted(scores)
    q = lambda p: round(srt[min(len(srt) - 1, int(p * len(srt)))], 2) if srt else None
    stats = {
        "input_rows": len(rows), "passed_gates": len(cands), "gate_failures": dict(gate_fail),
        "prompts": len(all_prompts), "prompts_with_kept": len({r["prompt_id"] for _, r, _, _ in kept}),
        "kept_rows": len(kept), "below_min_score": below, "k": a.k, "min_score": a.min_score,
        "scorer": a.scorer, "score_quantiles": {"p10": q(.1), "p50": q(.5), "p90": q(.9)},
        "kept_score_mean": round(sum(x[0] for x in kept) / len(kept), 2) if kept else None,
        "per_model": {m: dict(c) | {"kept": sel_by_model.get(m, 0)} for m, c in by_model.items()},
        "seconds": round(time.time() - t0, 1),
    }
    stats_path = a.stats or str(out) + ".stats.json"
    Path(stats_path).write_text(json.dumps(stats, indent=2))
    random.seed(a.seed)
    sample = random.sample(kept, min(a.sheet_n, len(kept)))
    contact_sheet([(im, f"{sc:.1f} {r['prompt']}") for sc, r, _, im in sample],
                  a.sheet or str(out) + ".sheet.png")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
