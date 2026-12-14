"""Best-of-N sampling from the *base* Inkling-2-Mini on Halo's Inkling 2 vLLM image (offline LLM API).

Prompts are rendered exactly like eval/eval_paints.py (chat template, reasoning_effort="none", answer opened by hand)
so the samples are what the student itself writes. Output: /mnt/halo/samples/<tag>.jsonl, one row per sample.

    modal deploy modal/sample_app.py
    python -c "import modal; modal.Function.from_name('inkling-paints-sample','sample').spawn(...)"
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MNT = "/mnt/halo"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REPO_ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 150 * 60  # hard cap per call

volume = modal.Volume.from_name("inkling-paints", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1")
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{MNT}/hf", "HF_HUB_DISABLE_TELEMETRY": "1",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(REPO_ROOT / "paintkit", "/root/paintkit", ignore=["__pycache__", "*.pyc", "tests"])
)
app = modal.App("inkling-paints-sample", image=image)

ANSWER_OPEN = "<|message_model|><|content_text|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"


@app.function(gpu="H200", volumes={MNT: volume}, cpu=8.0, memory=65536, timeout=TIMEOUT, retries=0)
def sample(prompts_path: str, tag: str, n: int = 8, seed: int = 0, max_tokens: int = 4096,
           temperature: float = 0.7, top_p: float = 0.95, limit: int = 0) -> dict:
    import sys
    import time

    sys.path.insert(0, "/root")
    from paintkit.prompt import build_instruction
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in open(prompts_path)]
    if limit:
        rows = rows[:limit]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    texts = [tok.apply_chat_template([{"role": "user", "content": build_instruction(r["prompt"])}], tokenize=False,
                                     add_generation_prompt=True, reasoning_effort="none") + ANSWER_OPEN for r in rows]
    stop_ids = [tok.convert_tokens_to_ids(END_MESSAGE), tok.convert_tokens_to_ids(END_SAMPLING)]
    t0 = time.time()
    llm = LLM(model=MODEL_ID, max_model_len=8192, gpu_memory_utilization=0.90, seed=seed, enable_prefix_caching=True)
    load_s = time.time() - t0
    sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=-1, max_tokens=max_tokens,
                        stop_token_ids=stop_ids, seed=seed, skip_special_tokens=True)
    prompts = [{"prompt_token_ids": tok(t, add_special_tokens=False)["input_ids"]} for t in texts]
    t1 = time.time()
    outs = llm.generate(prompts, sp)
    gen_s = time.time() - t1
    out_path = Path(MNT, "samples", f"{tag}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = hit = 0
    with out_path.open("w") as f:
        for r, o in zip(rows, outs, strict=True):
            for k, c in enumerate(o.outputs):
                hit += c.finish_reason == "length"
                n_rows += 1
                f.write(json.dumps({"prompt_id": r["id"], "prompt": r["prompt"], "category": r.get("category", ""),
                                    "sample": k, "seed": seed, "reply": c.text, "new_tokens": len(c.token_ids),
                                    "finish": c.finish_reason}) + "\n")
    volume.commit()
    stats = {"tag": tag, "prompts": len(rows), "samples": n_rows, "hit_max": hit, "load_s": round(load_s),
             "gen_s": round(gen_s), "out": str(out_path)}
    print(stats, flush=True)
    return stats
