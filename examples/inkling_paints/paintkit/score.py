"""Picture-prompt match scoring with open image-text models (transformers only).

Signature:
    score_batch(prompts: list[str], images: list[PIL.Image | None], model_id: str = "eval",
                device: str | None = None, template: str | None = None, batch_size: int = 16,
                details: bool = False) -> list[float]            (details=False)
                                         -> list[dict]             (details=True)

    model_id: a preset name ("eval", "select") or a raw HF repo id (then pass revision via PRESETS-like
              dict, or it loads "main": only for experiments).
    images[i] is None  -> score 0.0 (use None for pictures that failed paintkit.gates).
    device: "cuda" / "mps" / "cpu"; default picks cuda > mps > cpu.
    template: text prompt format, default from the preset; "{prompt}" is replaced by the prompt.

Headline per-image score ("score"):
    eval   (SigLIP 2): 100 * cosine(image, text), clipped at 0. Gate failures score 0.
    select (LAION CLIP): 100 * cosine(image, text), clipped at 0. Gate failures score 0.
    details=True also returns raw "cosine" and, for SigLIP, the sigmoid match probability
    "prob" = sigmoid(logit_scale * cos + logit_bias) (CLIP has no calibrated bias: prob is None).

Why the eval scorer and the selection scorer differ: we pick training pictures with one model and measure
with another, so the trained painter can't just learn the eval model's quirks.
Weights: safetensors only, revisions pinned, trust_remote_code never. See paintkit/MODELS.md.
"""

from __future__ import annotations

import math

import torch

PRESETS = {
    # EVAL: SigLIP 2 so400m @384. Strongest open SigLIP 2 fixed-res checkpoint; eval is only
    # ~150 prompts x 3 seeds x 2 models, so quality of the judge matters more than speed. Apache-2.0.
    "eval": {
        "repo": "google/siglip2-so400m-patch14-384",
        "revision": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
        "kind": "siglip",
        "template": "{prompt}",
    },
    # SELECT: LAION OpenCLIP ViT-L/14 trained on LAION-2B. MIT licence,
    # transformers CLIPModel with model.safetensors. ~0.43B params: fast enough for ~10k candidates.
    "select": {
        "repo": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "revision": "1627032197142fbe2a7cfec626f4ced3ae60d07a",
        "kind": "clip",
        "template": "a watercolor painting of {prompt}",
    },
    # small/fast SigLIP 2 alternative, used only for comparisons.
    "eval-base": {
        "repo": "google/siglip2-base-patch16-224",
        "revision": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "kind": "siglip",
        "template": "{prompt}",
    },
}

_CACHE: dict = {}


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _spec(model_id):
    if model_id in PRESETS:
        return dict(PRESETS[model_id])
    kind = "siglip" if "siglip" in model_id.lower() else "clip"
    return {"repo": model_id, "revision": "main", "kind": kind, "template": "{prompt}"}


def load(model_id="eval", device=None):
    from transformers import AutoModel, AutoProcessor
    spec = _spec(model_id)
    device = device or default_device()
    key = (spec["repo"], spec["revision"], device)
    if key not in _CACHE:
        kw = dict(revision=spec["revision"], trust_remote_code=False)
        model = AutoModel.from_pretrained(spec["repo"], use_safetensors=True, dtype=torch.float32, **kw)
        proc = AutoProcessor.from_pretrained(spec["repo"], **kw)
        model.eval().to(device)
        _CACHE[key] = (model, proc, spec)
    return _CACHE[key]


def _feats(out):
    """transformers 5 may return a ModelOutput from get_*_features; take the pooled embedding."""
    if isinstance(out, torch.Tensor):
        return out
    for name in ("pooler_output", "image_embeds", "text_embeds"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    return out[0]


@torch.no_grad()
def embed_texts(texts, model, proc, spec, device):
    if spec["kind"] == "siglip":
        # SigLIP 2 was trained on lowercase text padded to 64 tokens
        enc = proc(text=[t.lower() for t in texts], padding="max_length", max_length=64,
                   truncation=True, return_tensors="pt")
    else:
        enc = proc(text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    if spec["kind"] == "siglip":
        enc.pop("attention_mask", None)  # SigLIP text tower ignores padding masks (trained without)
    f = _feats(model.get_text_features(**enc))
    return torch.nn.functional.normalize(f.float(), dim=-1)


@torch.no_grad()
def embed_images(images, model, proc, spec, device):
    enc = proc(images=[im.convert("RGB") for im in images], return_tensors="pt")
    f = _feats(model.get_image_features(pixel_values=enc["pixel_values"].to(device)))
    return torch.nn.functional.normalize(f.float(), dim=-1)


def score_batch(prompts, images, model_id="eval", device=None, template=None, batch_size=16,
                details=False):
    if len(prompts) != len(images):
        raise ValueError("prompts and images must have the same length")
    model, proc, spec = load(model_id, device)
    dev = next(model.parameters()).device
    tmpl = template or spec["template"]
    scale = bias = None
    if spec["kind"] == "siglip":
        scale = float(model.logit_scale.exp())
        bias = float(model.logit_bias)
    out = [None] * len(prompts)
    idx = [i for i, im in enumerate(images) if im is not None]
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        tf = embed_texts([tmpl.format(prompt=prompts[i].strip()) for i in b], model, proc, spec, dev)
        imf = embed_images([images[i] for i in b], model, proc, spec, dev)
        cos = (tf * imf).sum(-1).cpu().tolist()
        for i, c in zip(b, cos):
            prob = 1 / (1 + math.exp(-(scale * c + bias))) if scale is not None else None
            out[i] = {"score": max(0.0, 100.0 * c), "cosine": c, "prob": prob, "passed": True}
    for i in range(len(out)):
        if out[i] is None:
            out[i] = {"score": 0.0, "cosine": None, "prob": None, "passed": False}
    return out if details else [o["score"] for o in out]
