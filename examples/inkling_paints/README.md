# Inkling Paints

LoRA SFT of `thinkingmachines/Inkling-2-Mini` with Halo, on one GPU, so it paints clearer watercolor-style SVG
pictures from a short text prompt. Submission for the White Circle Halo Competition, track `ft-inkling`.

The look: soft watercolor on cream, grainy paper, with see-through washes, a few colors and one clear subject.
Inspired by Surya's ([@kickingkeys](https://x.com/kickingkeys)) code paintings. The model writes the shapes and
colors; six SVG brush filters in `paintkit/kit.py` (`swatch`, `wet`, `bleed`, `grain`, `dry`, `paper`) add the texture.

- Adapter: https://huggingface.co/bunee/inkling-paints-lora
- Training data (500 rows): https://huggingface.co/datasets/bunee/inkling-paints-data
- Writeup: https://huggingface.co/spaces/bunee/inkling-paints

## Result

150 held-out PartiPrompts, 3 seeds per side, temperature 0.7, top_p 0.95, thinking off, up to 7,168 new tokens.

| | seed 0 | seed 1 | seed 2 | mean | pass rate |
|---|---|---|---|---|---|
| Inkling-2-Mini | 12.96 | 12.75 | 12.67 | 12.80 | 92% |
| + adapter | 13.25 | 12.96 | 13.48 | **13.23** | 96% |

Score: each reply's SVG is rendered (paintkit/render.py, numpy + Pillow) and scored as 100 x the SigLIP 2
(`google/siglip2-so400m-patch14-384`) cosine between the picture and its prompt, clipped at 0. A reply scores 0 if
it fails a gate: no SVG, more than 12,000 characters, does not parse or render, blank or one flat colour, or uses
elements outside the allowed list (paintkit/gates.py).

## Evaluate (one model, one seed)

From the repository root, inside the Halo 1.3.1 image, one GPU with ~70 GB free (measured on H200: 55-100 min per
seed, most of it generation):

```bash
# base
python examples/inkling_paints/eval_paints.py --seed 0 --out /tmp/inkling-paints-eval/base-s0
# with the adapter
python examples/inkling_paints/eval_paints.py --adapter bunee/inkling-paints-lora --seed 0 \
  --out /tmp/inkling-paints-eval/lora-s0
```

Seeds 0, 1 and 2. `summary.json` in `--out` holds `score_mean` and `pass_rate`; `results.jsonl` holds every reply.

## Train

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py examples/inkling_paints/inkling2-mini-paints-lora.yaml \
  --report_to=none --output_dir=/tmp/paints-C
```

63 optimizer steps, about 25 minutes on one H200. Eval loss 0.157 at step 0, 0.136 at step 63.

## Data

`data_code/build_train_set.py` documents and runs the pipeline: the base model paints each training prompt 16 times
(`modal/sample_app.py`, vLLM, rendered exactly like the eval), `paintkit/pick_samples.py` gates and scores them with
a separate picking scorer (LAION CLIP ViT-L/14, never the eval scorer), and the best finished painting of at most
6,000 characters per prompt is kept. Prompts: `data_code/build_prompts.py` from PartiPrompts (Apache-2.0, pinned
commit in `data_code/SOURCES.md`) plus templated fills for training. `data/eval.jsonl` (150) and
`data/gallery.jsonl` (26) never overlap `data/train.jsonl`.

## Files

| Path | What |
|---|---|
| `eval_paints.py` | the eval: generate with HF transformers, render, gate, score |
| `inkling2-mini-paints-lora.yaml` | the Halo config of the submitted run |
| `paintkit/` | SVG renderer, watercolor brush filters, gates, scorers, best-of-N picker |
| `data/` | eval, gallery and train prompts |
| `data_code/` | prompt building and training-set building |
| `modal/` | the Modal apps that ran sampling, training and eval (one H200) |
