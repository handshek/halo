"""Start jobs on the *deployed* app so they keep running when this machine disconnects.

`modal run --detach` jobs were cancelled when the local client was killed; spawned calls on a deployed app are not
tied to any client. Deploy first: `modal deploy modal/train_app.py`.

    python modal/spawn.py train --run-name paints-v2 --dataset /mnt/halo/data/sft_1000.jsonl --resume
    python modal/spawn.py eval --seed 0 [--adapter checkpoints/paints-v2/checkpoint-120] [--tag base]
"""
import argparse

import modal

APP = "inkling-paints"

p = argparse.ArgumentParser()
p.add_argument("job", choices=["train", "eval"])
p.add_argument("--run-name", default="")
p.add_argument("--dataset", default="")
p.add_argument("--resume", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--adapter", default="")
p.add_argument("--tag", default="")
p.add_argument("--num-prompts", type=int, default=0)
p.add_argument("--extra-args", default="")
a = p.parse_args()

if a.job == "train":
    call = modal.Function.from_name(APP, "train").spawn(run_name=a.run_name, dataset=a.dataset, resume=a.resume,
                                                         extra_args=a.extra_args)
else:
    call = modal.Function.from_name(APP, "eval_model").spawn(seed=a.seed, adapter=a.adapter, tag=a.tag,
                                                              num_prompts=a.num_prompts, extra_args=a.extra_args)
print(a.job, call.object_id)
