"""Paint the held-out prompts with Inkling-2-Mini (base, or base + our LoRA adapter) and score the pictures.

Needs a CUDA GPU with ~70+ GB free and the Halo training image (transformers >= 5.24,
peft 0.22, torch). Scoring comes from paintkit.score.

One judge run = one model, one seed:

    python examples/inkling_paints/eval_paints.py --model thinkingmachines/Inkling-2-Mini --seed 0 \
        --out /tmp/inkling-paints-eval/base-s0
    python examples/inkling_paints/eval_paints.py --model thinkingmachines/Inkling-2-Mini \
        --adapter bunee/inkling-paints-lora --seed 0 --out /tmp/inkling-paints-eval/lora-s0

Design notes (evidence in research/halo-eval.md):
- HF transformers `generate` inside the training image. No vLLM: it is a separate container the judges' one command
  cannot start, and Halo has never served a Mini adapter on any engine.
- Thinking off: the chat template is rendered with reasoning_effort="none", then the answer is opened by hand with
  "<|message_model|><|content_text|>", so the reply is the SVG text itself. The template alone does not stop
  thinking (model card: "Setting reasoning effort to its minimum does not fully disable reasoning").
  Training rows must render the same way (reasoning_effort column + `reasoning_effort_field` in the Halo config).
- Base and adapter take the same path: stock from_pretrained, plain PEFT load (checked tensor by tensor), merged.
- Writes only under --out, which must be outside the repository. No tokens, no logging services.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# Offline-friendly and quiet: no telemetry, no tokens read from the environment by accident.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # examples/inkling_paints/ -> repo root (adjust if the folder moves)
for path in (HERE, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from paintkit.prompt import build_instruction  # noqa: E402

DEFAULT_PROMPTS = HERE / "data" / "eval.jsonl"  # 150 held-out prompts, also mirrored on HF as the eval dataset

# Inkling 2 special tokens (tokenizer_config.json of thinkingmachines/Inkling-2-Mini @ 5703cc2).
ANSWER_OPEN = "<|message_model|><|content_text|>"
END_MESSAGE = "<|end_message|>"  # 200010, closes the text block
END_SAMPLING = "<|content_model_end_sampling|>"  # 200006, the release's eos
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini", help="Base model, HF id or local dir.")
    p.add_argument("--revision", default=None, help="Pin the base model's commit (recommended).")
    p.add_argument("--adapter", default=None, help="LoRA adapter, HF id or local dir. Omit to score the base.")
    p.add_argument("--adapter_revision", default=None)
    p.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="JSONL with 'id' and 'prompt'.")
    p.add_argument("--num_prompts", type=int, default=0, help="Cap (0 = all). For smoke tests.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="Output folder, outside the repository.")
    p.add_argument("--batch_size", type=int, default=0, help="0 = pick from GPU memory (see pick_batch_size).")
    p.add_argument("--max_new_tokens", type=int, default=7168)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--no_score", action="store_true", help="Generate and save only.")
    return p.parse_args()


def refuse_out_inside_repo(out: Path) -> None:
    out = out.resolve()
    if out == REPO_ROOT or REPO_ROOT in out.parents:
        raise SystemExit(f"--out {out} is inside the repository {REPO_ROOT}; write outputs elsewhere (e.g. /tmp).")


def load_prompts(path: str, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def pick_batch_size(requested: int) -> int:
    """Weights are ~53 GB in bf16. KV cache per sequence of ~2.3k tokens is roughly 0.2-0.3 GB (20 of 24 layers are
    1,024-token sliding window; looped layers cache once per pass). A guess, to be replaced by a measured number."""
    if requested:
        return requested
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return 150 if total_gb > 120 else 48


def resolve_adapter_as_model(args) -> None:
    """If --model names an adapter (judges may pass our finetune.checkpoint as the model), use it as --adapter and
    take the base from its adapter_config.json."""
    if args.adapter:
        return
    from huggingface_hub import file_exists, hf_hub_download

    local = Path(args.model)
    if local.is_dir():
        config_path = local / "adapter_config.json"
        if not config_path.exists():
            return
    elif file_exists(args.model, "adapter_config.json", revision=args.revision):
        config_path = Path(hf_hub_download(args.model, "adapter_config.json", revision=args.revision))
    else:
        return
    base = json.loads(config_path.read_text())["base_model_name_or_path"]
    args.adapter, args.adapter_revision = args.model, args.revision
    args.model, args.revision = base, None
    print(f"--model is an adapter; base {base}", flush=True)


def load_model(args):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    resolve_adapter_as_model(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    # from_pretrained dequantizes the release's NVFP4/MXFP8 experts to bf16 (agent-docs/models/inkling2.md, Mini).
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        model = attach_adapter(model, args.adapter, args.adapter_revision)
    model.eval()
    return tokenizer, model


def attach_adapter(model, adapter: str, revision: str | None):
    """Plain PEFT load, then every saved tensor checked against the live one, then merged for decode speed.
    Halo's docs warn PEFT respells adapter keys through the checkpoint renames and can drop some silently
    (agent-docs/optimization/peft.md 'Reloading elsewhere'); attention q/k/v/r/o '.linear' keys should survive,
    but we check instead of trusting it."""
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file

    local = adapter if Path(adapter).is_dir() else snapshot_download(adapter, revision=revision)
    peft_model = PeftModel.from_pretrained(model, local)
    saved = load_file(str(Path(local) / "adapter_model.safetensors"))
    live = get_peft_model_state_dict(peft_model)
    missing = sorted(set(saved) - set(live))
    if missing:
        raise SystemExit(f"Adapter keys with no live module ({len(missing)}), e.g. {missing[:3]}")
    differing = [k for k, v in saved.items() if not torch.equal(live[k].cpu(), v.to(live[k].dtype))]
    if differing:
        raise SystemExit(f"Adapter tensors loaded with other values ({len(differing)}), e.g. {differing[:3]}")
    print(f"adapter: {len(saved)} tensors loaded and verified from {adapter}", flush=True)
    return peft_model.merge_and_unload()


def render_prompt(tokenizer, prompt: str) -> str:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": build_instruction(prompt)}],
        tokenize=False,
        add_generation_prompt=True,  # this template ignores it and opens no assistant turn
        reasoning_effort="none",  # renders "Thinking effort level: 0"
    )
    return text + ANSWER_OPEN


@torch.inference_mode()
def generate(tokenizer, model, rows: list[dict], args) -> list[dict]:
    stop_ids = [tokenizer.convert_tokens_to_ids(END_MESSAGE), tokenizer.convert_tokens_to_ids(END_SAMPLING)]
    batch_size = pick_batch_size(args.batch_size)
    # Sort by prompt length so a batch pads little; the order is fixed, so a seed always meets the same batches.
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i]["prompt"]), rows[i]["id"]))
    results: dict[int, dict] = {}
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        texts = [render_prompt(tokenizer, rows[i]["prompt"]) for i in idx]
        # add_special_tokens=False: the rendered text already holds every special the template writes. Check in the
        # smoke test that this equals Halo's tokenize_rendered(..., for_generation=True) on one prompt.
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        torch.manual_seed(args.seed * 100_003 + start)
        t0 = time.time()
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=0,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        new = out[:, enc["input_ids"].shape[1] :]
        dt = time.time() - t0
        for row_i, tokens in zip(idx, new, strict=True):
            n_tokens = int((tokens != tokenizer.pad_token_id).sum())
            reply = tokenizer.decode(tokens, skip_special_tokens=True)
            match = SVG_RE.search(reply)
            results[row_i] = {
                **rows[row_i],
                "reply": reply,
                "svg": match.group(0) if match else "",
                "new_tokens": n_tokens,
                "hit_max_tokens": n_tokens >= args.max_new_tokens,
            }
        print(f"batch {start // batch_size}: {len(idx)} prompts, {new.shape[1]} steps, {dt:.0f}s", flush=True)
    return [results[i] for i in range(len(rows))]


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    refuse_out_inside_repo(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    rows = load_prompts(args.prompts, args.num_prompts)
    t0 = time.time()
    tokenizer, model = load_model(args)
    load_s = time.time() - t0
    painted = generate(tokenizer, model, rows, args)
    gen_s = time.time() - t0 - load_s
    del model
    torch.cuda.empty_cache()

    svg_dir = out / "svg"
    svg_dir.mkdir(exist_ok=True)
    for r in painted:
        (svg_dir / f"{r['id']}.svg").write_text(r["svg"])

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "seed": args.seed,
        "num_prompts": len(painted),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "svg_found_rate": sum(bool(r["svg"]) for r in painted) / len(painted),
        "hit_max_tokens_rate": sum(r["hit_max_tokens"] for r in painted) / len(painted),
        "load_seconds": round(load_s),
        "generate_seconds": round(gen_s),
    }
    if not args.no_score:
        from paintkit.gates import check_detailed
        from paintkit.score import score_batch

        gates = [check_detailed(r["svg"] or "") for r in painted]
        images = [g.image if g.ok else None for g in gates]  # a picture that fails a gate scores 0
        scores = score_batch([r["prompt"] for r in painted], images, model_id="eval", details=True)
        for r, g, s in zip(painted, gates, scores, strict=True):
            r["gate_ok"], r["gate_reasons"] = g.ok, g.reasons
            r["score"], r["score_details"] = float(s["score"]), s
        summary["pass_rate"] = sum(g.ok for g in gates) / len(gates)
        summary["score_mean"] = sum(r["score"] for r in painted) / len(painted)

    with (out / "results.jsonl").open("w") as f:
        for r in painted:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
