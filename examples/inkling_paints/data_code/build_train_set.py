"""Build the training set: the base model's own best painting per prompt (best-of-16 self-distillation).

Pipeline that produced the published dataset (500 rows):

1. Sample. modal/sample_app.py serves the base Inkling-2-Mini with vLLM (thinking off, rendered exactly like the
   eval) and paints every prompt of data/train.jsonl 8 times, twice with different seeds:
       sample(prompts_path=".../train.jsonl", tag="base-n8-s1", n=8, seed=1)   # temperature 0.7, top_p 0.95,
       sample(prompts_path=".../train.jsonl", tag="base-n8-s2", n=8, seed=2)   # max_tokens 4096
   -> 16 samples per prompt.
2. Gate and score. paintkit/pick_samples.py renders every sample, drops the ones that fail the eval's gates
   (no SVG, too long, parse error, blank, flat, disallowed elements) and scores the rest with the SELECTION scorer
   (LAION CLIP ViT-L/14, a different model from the eval's SigLIP 2, so training never targets the test scorer):
       python -m paintkit.pick_samples samples.jsonl --out /dev/null --scored scored.jsonl --max-chars 6000
3. Pick (this file). Per prompt, keep finished samples (finish == "stop") of at most 6,000 characters, rank them by
   selection score + 0.5 per distinct watercolor brush (up to 3), keep the best one, shuffle with seed 7.

    python data_code/build_train_set.py scored.jsonl --out train.jsonl

The 500 prompts are a subset of data/train.jsonl; none overlaps data/eval.jsonl or data/gallery.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paintkit.prompt import build_instruction  # noqa: E402

SOURCE = "self: thinkingmachines/Inkling-2-Mini (best-of-N)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scored", help="scored samples from paintkit.pick_samples --scored")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--brush-bonus", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    by = defaultdict(list)
    for line in open(a.scored):
        r = json.loads(line)
        if r["finish"] != "stop" or r["chars"] > a.max_chars:
            continue
        r["rank"] = r["select"] + a.brush_bonus * min(r["brushes"], 3)
        by[r["prompt_id"]].append(r)
    kept = [max(v, key=lambda r: r["rank"]) for v in by.values()]
    random.Random(a.seed).shuffle(kept)
    with open(a.out, "w") as f:
        for r in kept:
            f.write(json.dumps({
                "messages": [{"role": "user", "content": build_instruction(r["prompt"])},
                             {"role": "assistant", "content": r["svg"]}],
                "reasoning_effort": "none", "prompt_id": r["prompt_id"], "source_model": SOURCE,
                "select": r["select"], "brushes": r["brushes"]}) + "\n")
    print(json.dumps({"prompts": len(by), "kept": len(kept)}))


if __name__ == "__main__":
    main()
