"""Train the DFlash2 drafter on Sigma (1 GPU). Batching / seeding / resumability mirror scripts/train.py.

  python baselines/dflash2/train.py --run bl-dflash2-60k            # re-running resumes from latest.pt

Recipe (see DIFFERENCES.md): SpecForge `dflash2` objective as configured for the Qwen3.8-27B DFlash2 recipe:
CE with exp(-(k-1)/7) slot decay + 1.0 * selector CE (teacher-forced, top-16, misses = 0 in the shared denominator),
AdamW(0.9, 0.999, wd 0), lr 5e-4, linear warmup 5% then constant, grad clip 1.0, no EMA, bf16 autocast.
Writes $SCD_RUNS/<run>/: latest.pt, step-{10000,...}.pt (weights loadable by drafter.build), train.jsonl, eval.jsonl.
"""
import argparse
import json
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.common.loop import FeatureTap  # noqa: E402
from baselines.dflash2.model import build_draft, train_batch  # noqa: E402
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.sigma import load_sigma  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--steps", type=int, default=60000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup_ratio", type=float, default=0.05)
p.add_argument("--gamma", type=float, default=7.0)
p.add_argument("--sel_coef", type=float, default=1.0)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--held_data", default="onpolicy_heldout.pt")
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--keep_every", type=int, default=10000)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_steps_this_job", type=int, default=0)
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
a = p.parse_args()

OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True

tok, model = load_sigma()
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]  # = scripts/train.py
held_rows = load_rows(a.held_data)
draft = build_draft(model.config).cuda().float()
params = [x for x in draft.parameters() if x.requires_grad]
tap = FeatureTap(model, draft.target_layer_ids)
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
WARM = int(a.warmup_ratio * a.steps)
lr_at = lambda s: a.lr * min(1.0, (s + 1) / WARM) if WARM else a.lr  # noqa: E731  (ConstantWarmupLR)
print(f"train rows {len(train_rows)} | held rows {len(held_rows)} | params {sum(x.numel() for x in params)/1e6:.1f}M "
      f"| layers {draft.target_layer_ids} | warmup {WARM}", flush=True)

step = 0
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=True)
    draft.load_state_dict(ck["draft"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print(f"resumed at step {step}", flush=True)


def batch_of(rows, rng_rows, gseed):
    g = torch.Generator().manual_seed(gseed)
    anchors = torch.stack(sample_anchors(rows, a.anchors, g, need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in rows])
    lens = torch.tensor([r[0].numel() for r in rows], device="cuda")
    return ids, lens, anchors


hr = random.Random(1234)
held_rows_f = [r for r in held_rows if r[0].numel() - r[1] >= 3 * a.anchors]
HELD = [batch_of([held_rows_f[i] for i in hr.sample(range(len(held_rows_f)), a.bs)], None, 1234 + j) for j in range(4)]


@torch.no_grad()
def run_eval(step):
    draft.eval()
    agg = {}
    for ids, lens, anchors in HELD:
        loss, st = train_batch(model, draft, ids, lens, anchors, tap, a.gamma, a.sel_coef)
        for k, v in {"loss": loss, **st}.items():
            agg[k] = agg.get(k, 0.0) + float(v) / len(HELD)
    draft.train()
    rec = {"step": step, **{f"held_{k}": round(v, 5) for k, v in agg.items()}}
    print(json.dumps(rec), flush=True)
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def save(step):
    sd = draft.state_dict()
    torch.save({"draft": sd, "opt": opt.state_dict(), "step": step}, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step % a.keep_every == 0 or step == a.steps:
        torch.save({"draft": {k: v.to(torch.bfloat16) for k, v in sd.items()}, "step": step,
                    "args": vars(a)}, os.path.join(OUT, f"step-{step}.pt"))


if step == 0:
    run_eval(0)
rng = random.Random(a.seed)
for _ in range(step):  # replay the data order on resume
    rng.sample(range(len(train_rows)), a.bs)
agg, n_agg, t_last, start = {}, 0, time.time(), step
while step < a.steps:
    rows = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    ids, lens, anchors = batch_of(rows, None, a.seed * 1000003 + step)
    for pg in opt.param_groups:
        pg["lr"] = lr_at(step)
    opt.zero_grad(set_to_none=True)
    loss, st = train_batch(model, draft, ids, lens, anchors, tap, a.gamma, a.sel_coef)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
    opt.step()
    step += 1
    for k, v in {"loss": loss.detach(), **st, "grad_norm": gn}.items():
        agg[k] = agg.get(k, 0.0) + v
    n_agg += 1
    if step % a.log_every == 0:
        rec = {k: round(float(v) / n_agg, 5) for k, v in agg.items()}
        rec.update({"lr": lr_at(step - 1), "step_time_s": round((time.time() - t_last) / n_agg, 4),
                    "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
        rec = {"step": step, **rec}
        print(json.dumps(rec), flush=True)
        with open(os.path.join(OUT, "train.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        agg, n_agg, t_last = {}, 0, time.time()
    if step % a.eval_every == 0 or step == a.steps:
        run_eval(step)
    if step % a.save_every == 0 or step == a.steps:
        save(step)
    if a.max_steps_this_job and step - start >= a.max_steps_this_job:
        save(step)
        break
print("done", flush=True)
