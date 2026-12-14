# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius
- Team lead: @handshek
- Branch of the public fork that holds the final code: work

## What changed and why

`examples/inkling_paints/` adds a recipe that teaches Inkling-2-Mini to paint watercolor-style SVG pictures from a
short prompt, with its own eval. The base model painted each training prompt 16 times; a separate picking scorer
(LAION CLIP ViT-L/14, not the eval scorer) kept its best finished SVG for 500 prompts, and Halo trained a LoRA on
those rows on one H200 (63 steps, about 25 minutes, `inkling2-mini-paints-lora.yaml`). The trained model shows the
subject more clearly and almost never runs out of length. Two earlier runs on teacher paintings from Kimi K3.1 Pro
(Nebius Token Factory) scored below the base: paintings far from the student's own style made it loop on one brush
until the token limit, so the submitted run uses only the base model's own best work.

## Result

Paint score (0-100): mean over 150 held-out PartiPrompts of 100 x SigLIP 2 so400m cosine between the rendered
SVG and its prompt, 0 when the SVG fails a gate. One H200, Inkling-2-Mini, temperature 0.7, top_p 0.95, up to
7,168 new tokens, thinking off, 3 seeds per side.

- Mean of 3 seeds: 12.80 -> 13.23
- Seed 0: 12.96 -> 13.25
- Seed 1: 12.75 -> 12.96
- Seed 2: 12.67 -> 13.48
- Render pass rate, mean of 3 seeds: 92.0% -> 96.2%

## How to reproduce

```bash
python examples/inkling_paints/eval_paints.py --adapter bunee/inkling-paints-lora --seed 0 --out /tmp/inkling-paints-eval/lora-s0
```

One GPU with ~70 GB free, measured on H200: about 100 minutes per seed, most of it generation. Drop `--adapter ...` to score the base; seeds 0, 1, 2.

## What it builds on

Nothing.

## Limits

A modest gain (+0.43 points): clearer subjects and fewer failed renders, not a new painting skill. SVG caps
texture at about 20-50 shapes under 12,000 characters, so pictures read as soft shapes rather than brushwork.
SigLIP 2 rewards prompt match, not beauty, and some prompts got worse. One training seed, one picking rule, no RL.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @handshek, 2026-12-12
