# Scorer models

Every model below was checked with
`python3 -I ~/.agents/skills/hf-model-safety/scripts/check_hf_repo.py <repo> --revision <sha>` before download
(2026-12-13). Loaded with `use_safetensors=True`, `trust_remote_code=False`, revision pinned. Only
`*.json`, `*.safetensors`, `*.txt` and `tokenizer.model` files were downloaded (no pickle `.bin`).

| Preset | Repo | Revision SHA | Licence | Checker exit | Notes |
|---|---|---|---|---|---|
| `eval` | google/siglip2-so400m-patch14-384 | e8e487298228002f3d8a82e0cd5c8ea9c567f57f | Apache-2.0 | 0 (nothing flagged) | 4.5 GB safetensors, ~1.1B params |
| `select` | laion/CLIP-ViT-L-14-laion2B-s32B-b82K | 1627032197142fbe2a7cfec626f4ced3ae60d07a | MIT | 0 (nothing flagged; pickle `.bin` present but not downloaded, `model.safetensors` used) | 1.7 GB, OpenCLIP trained by LAION |
| `eval-base` (comparison only) | google/siglip2-base-patch16-224 | 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2 | Apache-2.0 | 0 (nothing flagged) | 1.5 GB |

Rejected:

| Repo | Revision SHA | Licence | Checker exit | Why rejected |
|---|---|---|---|---|
| laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K | 84c9828e63dc9a9351d1fe637c346d4c1c4db341 | MIT | 1 (FLAG: pickle-only weights) | no safetensors |
| laion/CLIP-ViT-H-14-laion2B-s32B-b79K | 1c2b8495b28150b8a4922ee1c8edee224c284c0c | MIT | 1 (in a joint run, due to the DataComp flag; this repo itself: pickle present with safetensors alongside) | fine, but 3.9 GB; ViT-L is enough for ranking |

Reference renderer for fidelity tests only (dev dependency, never used by the eval): `resvg-py==0.5.0`.
