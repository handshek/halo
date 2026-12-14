"""Inkling Paints on Modal: LoRA SFT of thinkingmachines/Inkling-2-Mini with Halo on one GPU.

Reused from Halo's human-docs/modal.md (competition branch): the public ECR image per GPU architecture, the
`.entrypoint([])` reset, the typing_extensions/aiohttp pin for the legacy Image Builder, the env block (HF_HOME,
TMPDIR, HALO_DATA_ROOT on the Volume, PYTORCH_CUDA_ALLOC_CONF, CUDA_DEVICE_MAX_CONNECTIONS), a Volume v2 at
/mnt/halo, `volume.commit()` before returning, and running the image's own Halo from /workspace. What differs: our
YAML is launched with the example's own command (`python scripts/training/sft.py <config>`) through a subprocess
instead of `whitehalo`, because `dataset` cannot be overridden on the command line and the file is ours anyway; and
every function has a hard timeout, the training subprocess a slightly shorter one so the Volume is committed before
Modal kills the container.

Free, offline plan (no Modal account or network needed):
    python modal/train_app.py --dry-run [--rows 2500 --avg-tokens 1600 --epochs 3]

Real runs (only once the user has set up Modal and approved the spend):
    modal run modal/train_app.py::prefetch                       # CPU only: ~20 GB of weights into the Volume cache
    modal run modal/train_app.py --data data/sft.jsonl --smoke   # 4 steps: load, compile, memory check
    modal run modal/train_app.py --data data/sft.jsonl           # the real run
    modal run modal/train_app.py --data data/sft.jsonl --resume --run-name <name>   # after a timeout/preemption
    modal run modal/train_app.py --eval --seed 0                                    # score the base model
    modal run modal/train_app.py --eval --seed 0 --adapter checkpoints/paints-v1/checkpoint-210  # ours
    modal volume ls inkling-paints /checkpoints

Knobs (environment variables read at import, so the image and GPU are fixed before Modal builds anything):
    PAINTS_GPU           H200 (default) | RTX-PRO-6000 (96 GB) | B200 | H100 is refused (80 GB < 66.7 GiB + margin)
    PAINTS_HALO_RELEASE  1.3.1 (default, what modal.md pins) | 1.3.0 (the release base_commit d1828363 is on)
    PAINTS_HALO_SRC      unset = the image's own Halo at /workspace; or a local Halo checkout whose
                         pyproject version equals PAINTS_HALO_RELEASE, mounted over /workspace/{halo,scripts,...}
    PAINTS_EVAL_DIR      folder laid out as examples/inkling_paints/ (eval_paints.py, paintkit/, data/eval.jsonl);
                         default: <PAINTS_HALO_SRC>/examples/inkling_paints if it exists, else assembled from this
                         repo's eval/eval_paints.py, paintkit/ and prompts/eval.jsonl
    PAINTS_HF_SECRET     name of the Modal Secret holding HF_TOKEN (default "hf-token", created by the user with
                         `modal secret create hf-token HF_TOKEN=...`); "none" for no secret. Never put a token in code
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import modal

# ---------------------------------------------------------------------------------------------------------------
# Fixed choices
# ---------------------------------------------------------------------------------------------------------------

APP_NAME = "inkling-paints"
VOLUME_NAME = "inkling-paints"
MNT = "/mnt/halo"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_LOCAL = REPO_ROOT / "halo" / "inkling2-mini-paints-lora.yaml"
CONFIG_REMOTE = "/root/paints/inkling2-mini-paints-lora.yaml"

# Hard timeouts (seconds). Training <= 4 h; small jobs <= 30 min.
TRAIN_TIMEOUT = 4 * 3600
TRAIN_SUBPROCESS_TIMEOUT = TRAIN_TIMEOUT - 12 * 60  # leave time to commit the Volume before Modal's kill
EVAL_TIMEOUT = 150 * 60  # one batch of 150; time = longest reply x step time. Base took 55-65 min; a long-writing model hit 100 min
SMALL_TIMEOUT = 30 * 60
LIST_TIMEOUT = 5 * 60
COMMIT_EVERY_S = 10 * 60  # background Volume commits, so a hard kill loses at most ~10 min of checkpoints

# GPU -> (Halo image architecture, memory in GB, Modal $/s). Prices: modal.com/pricing, read 2026-12-13.
GPUS = {
    "H200": ("hopper", 141, 0.001386),
    "RTX-PRO-6000": ("blackwell", 96, 0.000942),  # SM120: Halo docs say "not validated" for this card class
    "B200": ("blackwell", 180, 0.002081),
}
CPU_CORES = 8.0
MEM_REQUEST_MIB = 32 * 1024  # request (billed floor); the limit below lets the bf16 dequant load burst
MEM_LIMIT_MIB = 256 * 1024
CPU_PRICE_PER_CORE_S = 0.0000131
MEM_PRICE_PER_GIB_S = 0.00000222

GPU = os.environ.get("PAINTS_GPU", "H200")
if GPU not in GPUS:
    raise SystemExit(f"PAINTS_GPU={GPU!r}: pick one of {sorted(GPUS)} (H100's 80 GB is too small for a 52.8 GB model "
                     f"plus activations).")
ARCH, GPU_GB, GPU_PRICE_S = GPUS[GPU]
HALO_RELEASE = os.environ.get("PAINTS_HALO_RELEASE", "1.3.1")
if HALO_RELEASE not in ("1.3.0", "1.3.1"):
    raise SystemExit(f"PAINTS_HALO_RELEASE={HALO_RELEASE!r}: use 1.3.0 or 1.3.1.")
IMAGE_TAG = f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO_RELEASE}"
HALO_SRC = os.environ.get("PAINTS_HALO_SRC") or None
HF_SECRET_NAME = os.environ.get("PAINTS_HF_SECRET", "none")  # default none: env knobs must match locally and in the container

# ---------------------------------------------------------------------------------------------------------------
# Image, Volume, Secret (all lazy: nothing here talks to Modal until `modal run`)
# ---------------------------------------------------------------------------------------------------------------

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    # Only needed on Modal's legacy Image Builder (modal.md); harmless on 2025.06+.
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MNT}/hf",  # the ~20 GB release is cached on the Volume, downloaded once
            "HF_DATASETS_CACHE": f"{MNT}/hf/datasets",
            "TMPDIR": f"{MNT}/tmp",
            "HALO_DATA_ROOT": MNT,
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_file(CONFIG_LOCAL, CONFIG_REMOTE)
    .add_local_dir(REPO_ROOT / "paintkit", "/root/paints/paintkit", ignore=["__pycache__", "*.pyc"])
)


def _checkout_version(path: Path) -> str:
    text = (path / "pyproject.toml").read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise SystemExit(f"{path}/pyproject.toml names no version")
    return match.group(1)


if HALO_SRC:
    src = Path(HALO_SRC).expanduser().resolve()
    version = _checkout_version(src)
    if version != HALO_RELEASE:
        # A checkout on one release does not import in the other release's image (README, Dec 9 line).
        raise SystemExit(f"PAINTS_HALO_SRC is Halo {version} but the image is {HALO_RELEASE}; set "
                         f"PAINTS_HALO_RELEASE={version}.")
    for sub in ("halo", "scripts", "examples", "jinja-templates", "launcher-configs"):
        if (src / sub).is_dir():
            image = image.add_local_dir(src / sub, f"/workspace/{sub}", ignore=["__pycache__", "*.pyc"])

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
# The release is public and not gated, so the token only matters for a private dataset or a later upload.
# PAINTS_HF_SECRET=none runs without one.
SECRETS = [] if HF_SECRET_NAME.lower() == "none" else [modal.Secret.from_name(HF_SECRET_NAME)]

# The eval runs as the judges run it: `python examples/inkling_paints/eval_paints.py ...` from a checkout root, in the
# training image, with HF generate. Here that root is /root/paints (Halo still imports from /workspace via PYTHONPATH),
# so nothing is mounted inside the /workspace/examples mount above.
EVAL_ROOT = "/root/paints"
EVAL_REL = "examples/inkling_paints"
_eval_dir = os.environ.get("PAINTS_EVAL_DIR") or (
    str(Path(HALO_SRC, EVAL_REL)) if HALO_SRC and Path(HALO_SRC, EVAL_REL).is_dir() else ""
)
if _eval_dir:
    image = image.add_local_dir(_eval_dir, f"{EVAL_ROOT}/{EVAL_REL}", ignore=["__pycache__", "*.pyc"])
    EVAL_SOURCE = _eval_dir
else:  # the drafts in this repo, assembled into the layout eval_paints.py expects
    image = image.add_local_file(REPO_ROOT / "eval" / "eval_paints.py", f"{EVAL_ROOT}/{EVAL_REL}/eval_paints.py")
    image = image.add_local_dir(REPO_ROOT / "paintkit", f"{EVAL_ROOT}/{EVAL_REL}/paintkit",
                                ignore=["__pycache__", "*.pyc"])
    if (REPO_ROOT / "prompts" / "eval.jsonl").exists():
        image = image.add_local_file(REPO_ROOT / "prompts" / "eval.jsonl", f"{EVAL_ROOT}/{EVAL_REL}/data/eval.jsonl")
    EVAL_SOURCE = "this repo's eval/ + paintkit/ + prompts/eval.jsonl"

app = modal.App(APP_NAME, image=image)


def _dirs() -> None:
    for sub in ("hf/datasets", "tmp", "checkpoints", "data", "eval"):
        Path(MNT, sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------------------------------------------


@app.function(volumes={MNT: volume}, secrets=SECRETS, cpu=4.0, memory=8192, timeout=SMALL_TIMEOUT, retries=0)
def prefetch() -> str:
    """Download the release (~19.5 GB safetensors + 0.6 GB mtp + tokenizer) into the Volume's HF cache, on CPU."""
    from huggingface_hub import snapshot_download

    _dirs()
    path = snapshot_download(MODEL_ID)
    volume.commit()
    return path


@app.function(
    gpu=GPU,
    volumes={MNT: volume},
    secrets=SECRETS,
    cpu=CPU_CORES,
    memory=(MEM_REQUEST_MIB, MEM_LIMIT_MIB),
    timeout=TRAIN_TIMEOUT,
    retries=0,  # a retry would bill a second full run; resume by hand with --resume instead
)
def train(run_name: str, dataset: str, smoke: bool = False, resume: bool = False, extra_args: str = "") -> int:
    import shlex
    import subprocess
    import threading

    import yaml

    _dirs()
    out_dir = f"{MNT}/checkpoints/{run_name}"
    cfg = yaml.safe_load(Path(CONFIG_REMOTE).read_text())
    cfg["dataset"] = [dataset]  # `dataset` is a list and has no command-line override, so rewrite the YAML
    cfg_path = Path(f"{MNT}/tmp/{run_name}.yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    cmd = ["python", "scripts/training/sft.py", str(cfg_path), "--report_to=none", f"--output_dir={out_dir}"]
    if smoke:
        cmd += ["--max_steps=4", "--eval_strategy=no", "--save_strategy=no", "--eval_on_start=false",
                "--overwrite_output_dir=true", "--log_decoded_samples=true"]  # check "Thinking effort level: 0"
    if resume:
        cmd += ["--resume_from_checkpoint=true"]
    cmd += shlex.split(extra_args)
    print("launch:", " ".join(cmd), flush=True)

    stop = threading.Event()

    def _commit_loop() -> None:
        while not stop.wait(COMMIT_EVERY_S):
            try:
                volume.commit()
            except Exception as exc:  # noqa: BLE001 -- keep training; the final commit below still runs
                print(f"background commit failed: {exc}", flush=True)

    committer = threading.Thread(target=_commit_loop, daemon=True)
    committer.start()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    try:
        rc = subprocess.run(cmd, cwd="/workspace", env=env, timeout=TRAIN_SUBPROCESS_TIMEOUT, check=False).returncode
    except subprocess.TimeoutExpired:
        print(f"training hit its {TRAIN_SUBPROCESS_TIMEOUT}s cap; committing what was saved", flush=True)
        rc = 124
    finally:
        stop.set()
        volume.commit()
    return rc


@app.function(
    gpu=GPU,
    volumes={MNT: volume},
    secrets=SECRETS,
    cpu=CPU_CORES,
    memory=(MEM_REQUEST_MIB, MEM_LIMIT_MIB),
    timeout=EVAL_TIMEOUT,
    retries=0,
)
def eval_model(seed: int = 0, adapter: str = "", tag: str = "", num_prompts: int = 0, extra_args: str = "") -> int:
    """One model, one seed: the base when `adapter` is empty, else a LoRA dir on the Volume (relative to /mnt/halo)
    or a Hub ID. Results land in /mnt/halo/eval/<tag>-s<seed>."""
    import shlex
    import subprocess

    _dirs()
    tag = tag or ("base" if not adapter else Path(adapter).name)
    out = f"{MNT}/eval/{tag}-s{seed}"
    cmd = ["python", f"{EVAL_REL}/eval_paints.py", "--model", MODEL_ID, "--seed", str(seed), "--out", out]
    if adapter:
        local = Path(MNT, adapter)
        cmd += ["--adapter", str(local) if local.exists() else adapter]
    if num_prompts:
        cmd += ["--num_prompts", str(num_prompts)]
    cmd += shlex.split(extra_args)
    print("eval:", " ".join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, cwd=EVAL_ROOT, timeout=EVAL_TIMEOUT - 4 * 60, check=False).returncode
    except subprocess.TimeoutExpired:
        print("eval hit its cap; committing partial outputs", flush=True)
        rc = 124
    volume.commit()
    return rc


@app.function(volumes={MNT: volume}, cpu=1.0, memory=1024, timeout=LIST_TIMEOUT, retries=0)
def list_checkpoints(run_name: str = "") -> list[str]:
    root = Path(MNT, "checkpoints", run_name)
    return sorted(str(p.relative_to(MNT)) for p in root.glob("*") if p.is_dir()) if root.exists() else []


# ---------------------------------------------------------------------------------------------------------------
# Plan / cost estimate (pure local arithmetic)
# ---------------------------------------------------------------------------------------------------------------

TOKENS_PER_S = 2620  # example yaml: 16 x 8,192 packed tokens in ~50 s on one H200 (H200-measured; others unmeasured)
PACK_FILL = 0.85
MAX_LENGTH = 4096
GRAD_ACC = 16
OVERHEAD_S = 15 * 60  # load from Volume + dequant + FlexAttention warm-up + eval passes (estimate)


def plan(rows: int, avg_tokens: int, epochs: float, smoke: bool, data: str) -> str:
    train_tokens = rows * 0.97 * avg_tokens
    packed_rows = train_tokens / (MAX_LENGTH * PACK_FILL)
    steps = 4 if smoke else int(packed_rows / GRAD_ACC * epochs + 0.999)
    step_s = GRAD_ACC * MAX_LENGTH * PACK_FILL / TOKENS_PER_S
    wall_s = steps * step_s + OVERHEAD_S
    per_s = GPU_PRICE_S + CPU_CORES * CPU_PRICE_PER_CORE_S + (MEM_REQUEST_MIB / 1024) * MEM_PRICE_PER_GIB_S
    cap_h = TRAIN_TIMEOUT / 3600
    lines = [
        f"app {APP_NAME} | volume {VOLUME_NAME} (v2) at {MNT} | secret {HF_SECRET_NAME!r} (HF_TOKEN)",
        f"image {IMAGE_TAG} | Halo source: {'image /workspace' if not HALO_SRC else HALO_SRC}",
        f"gpu {GPU} ({GPU_GB} GB) | cpu {CPU_CORES} | mem {MEM_REQUEST_MIB // 1024}-{MEM_LIMIT_MIB // 1024} GiB",
        f"config {CONFIG_LOCAL.name} | dataset {data or '(yaml placeholder)'} | smoke={smoke}",
        f"timeouts: train {TRAIN_TIMEOUT // 60} min (subprocess {TRAIN_SUBPROCESS_TIMEOUT // 60}), "
        f"eval {EVAL_TIMEOUT // 60}, prefetch {SMALL_TIMEOUT // 60}, list {LIST_TIMEOUT // 60}",
        f"estimate: {rows} rows x {avg_tokens} tok, {epochs} epochs -> ~{steps} steps x ~{step_s:.0f} s "
        f"+ {OVERHEAD_S // 60} min overhead = ~{wall_s / 3600:.2f} GPU-h",
        f"price: ${GPU_PRICE_S}/s GPU (= ${GPU_PRICE_S * 3600:.2f}/h) + CPU/mem = ${per_s * 3600:.2f}/h "
        f"(modal.com/pricing, 2026-12-13)",
        f"cost: ~${wall_s * per_s:.2f} expected, ${TRAIN_TIMEOUT * per_s:.2f} worst case at the {cap_h:.0f} h timeout",
    ]
    if GPU != "H200":
        lines.append(f"note: tokens/s was measured on H200 only; {GPU} speed is a guess at the same rate")
    return "\n".join(lines)


@app.local_entrypoint()
def main(data: str = "", run_name: str = "paints-v1", smoke: bool = False, resume: bool = False,
         dry_run: bool = False, rows: int = 2500, avg_tokens: int = 1600, epochs: float = 3.0,
         extra_args: str = "", eval: bool = False, seed: int = 0, adapter: str = "", num_prompts: int = 0) -> None:
    if eval:
        print(f"eval: image {IMAGE_TAG}, gpu {GPU}, source {EVAL_SOURCE}, seed {seed}, adapter {adapter or '(base)'}, "
              f"timeout {EVAL_TIMEOUT // 60} min, worst case ${EVAL_TIMEOUT * GPU_PRICE_S:.2f} GPU")
        if dry_run:
            return
        rc = eval_model.remote(seed=seed, adapter=adapter, num_prompts=num_prompts, extra_args=extra_args)
        if rc != 0:
            raise SystemExit(rc)
        return
    if smoke and run_name == "paints-v1":
        run_name = "paints-smoke"
    print(plan(rows, avg_tokens, 4 if smoke else epochs, smoke, data))
    if dry_run:
        return
    dataset = "bunee/inkling-paints-sft@train"
    if data and Path(data).exists():
        remote = f"/data/{Path(data).name}"
        with volume.batch_upload(force=True) as batch:
            batch.put_file(data, remote)
        dataset = f"{MNT}{remote}"
    elif data:
        dataset = data  # a Hub ID such as org/name@split
    if epochs != 3.0 and "--num_train_epochs" not in extra_args:
        extra_args = f"{extra_args} --num_train_epochs={epochs}".strip()
    rc = train.remote(run_name=run_name, dataset=dataset, smoke=smoke, resume=resume, extra_args=extra_args)
    print("checkpoints:", list_checkpoints.remote(run_name))
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    # `python modal/train_app.py --dry-run`: the plan with no Modal account and no network.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--rows", type=int, default=2500)
    parser.add_argument("--avg-tokens", type=int, default=1600)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", default="")
    a = parser.parse_args()
    print(plan(a.rows, a.avg_tokens, a.epochs, a.smoke, a.data))
    sys.exit(0)
