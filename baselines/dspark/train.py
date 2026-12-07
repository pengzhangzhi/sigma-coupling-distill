"""Train the DeepSpec DSpark (or DFlash) drafter on Sigma with online target features (1 GPU).

  python baselines/dspark/train.py --run bl-dspark-60k --variant dspark
  python baselines/dspark/train.py --run bl-dflash-60k --variant dflash

Batching mirrors scripts/train.py (global batch 8 rows, 16 blocks per row from scd.data.sample_anchors, seeded per
step, same row order), recipe mirrors DeepSpec (lr 6e-4, 4% linear warmup then cosine to 0, AdamW wd 0 with fp32
master weights over bf16 params, grad clip 1.0, no EMA). Each row is one DeepSpec micro-batch (local_batch_size 1):
loss normalised per row, averaged over the 8 rows (= gradient accumulation 8).
Writes $SCD_RUNS/<run>/: latest.pt (resume), step-<k>.pt (bf16 draft weights + cfg, loadable by drafter.build),
train.jsonl. Re-running the same command resumes.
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
from baselines.dspark.model import cosine_warmup_lr, dspark_loss  # noqa: E402
from baselines.dspark.sigma_draft import build_draft, make_cfg  # noqa: E402
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.sigma import clean_pass, load_sigma  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--variant", choices=["dspark", "dflash"], required=True)
p.add_argument("--steps", type=int, default=60000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--warmup_ratio", type=float, default=0.04)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--save_every", type=int, default=1000)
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
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]
cfg = make_cfg(model, a.variant)
torch.manual_seed(a.seed)
draft = build_draft(model, cfg).train()
params = [x for x in draft.parameters() if x.requires_grad]
master = [x.detach().float().clone().requires_grad_(True) for x in params]  # DeepSpec BF16Optimizer
opt = torch.optim.AdamW(master, lr=a.lr, weight_decay=0.0)
n_train = sum(x.numel() for x in params)
n_frozen = model.encoder.embed_tokens.weight.numel() + model.ar_head.weight.numel()
print(f"train rows {len(train_rows)} | {a.variant} trainable {n_train / 1e6:.1f}M + frozen Sigma embed/head "
      f"{n_frozen / 1e6:.1f}M | layers {cfg['target_layer_ids']}", flush=True)

step, latest = 0, os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=True)
    assert ck["cfg"] == cfg, "config changed since this run started"
    with torch.no_grad():
        for m, s in zip(master, ck["master"]):
            m.copy_(s)
        for x, m in zip(params, master):
            x.copy_(m.to(x.dtype))
    opt.load_state_dict(ck["opt"])
    step = ck["step"]
    print(f"resumed {latest} at step {step}", flush=True)
else:
    json.dump({"args": vars(a), "cfg": cfg, "trainable_params": n_train, "frozen_params": n_frozen},
              open(os.path.join(OUT, "config.json"), "w"), indent=1)


def save(step):
    sd = {k: v for k, v in draft.state_dict().items()}
    torch.save({"master": [m.detach() for m in master], "opt": opt.state_dict(), "step": step, "cfg": cfg}, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step % a.keep_every == 0 or step == a.steps:
        torch.save({"draft": sd, "cfg": cfg, "step": step}, os.path.join(OUT, f"step-{step}.pt"))


tap = FeatureTap(model, cfg["target_layer_ids"])


def batch_at(rng, step):
    batch = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    g = torch.Generator().manual_seed(a.seed * 1000003 + step)
    first = torch.stack(sample_anchors(batch, a.anchors, g, need_full_block=False)).cuda()  # first drafted position
    ids = pad_batch([r[0] for r in batch])
    T = ids.shape[1]
    pos = torch.arange(T, device="cuda")[None]
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")[:, None]
    plen = torch.tensor([r[1] for r in batch], device="cuda")[:, None]
    loss_mask = ((pos >= plen) & (pos < lens)).float()  # reply tokens (DeepSpec: assistant tokens)
    return ids, first - 1, loss_mask  # DSpark anchor = clean token before the first drafted position


def train_step(ids, anchors, loss_mask):
    with torch.no_grad():
        _, h_last = clean_pass(model, ids)
        feats = tap.pop()
    keep = torch.ones_like(anchors, dtype=torch.bool)
    out = draft(ids, feats, loss_mask, anchors, keep, h_last)
    loss, st = dspark_loss(out, cfg)
    loss.backward()
    return loss, st


rng = random.Random(a.seed)
for _ in range(step):  # replay the data order on resume
    rng.sample(range(len(train_rows)), a.bs)
if __name__ == "__main__":
    agg, n_agg, t_last, start = {}, 0, time.time(), step
    logf = open(os.path.join(OUT, "train.jsonl"), "a")
    while step < a.steps:
        ids, anchors, loss_mask = batch_at(rng, step)
        lr = cosine_warmup_lr(step, a.lr, a.steps, a.warmup_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr
        loss, st = train_step(ids, anchors, loss_mask)
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        with torch.no_grad():
            for x, m in zip(params, master):
                m.grad = x.grad.float() if x.grad is not None else None
            opt.step()
            opt.zero_grad(set_to_none=True)
            for x, m in zip(params, master):
                x.copy_(m.to(x.dtype))
                x.grad = None
        step += 1
        st["grad_norm"] = gn.item()
        for k, v in st.items():
            agg[k] = agg.get(k, 0.0) + v
        n_agg += 1
        if step % a.log_every == 0:
            rec = {"step": step, **{k: round(v / n_agg, 6) for k, v in agg.items()}, "lr": lr,
                   "step_time_s": round((time.time() - t_last) / n_agg, 4),
                   "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(json.dumps(rec), flush=True)
            agg, n_agg, t_last = {}, 0, time.time()
        if step % a.save_every == 0 or step == a.steps:
            save(step)
        if a.max_steps_this_job and step - start >= a.max_steps_this_job:
            break
    print("done", flush=True)
