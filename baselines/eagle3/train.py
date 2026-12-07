"""EAGLE-3 (DeepSpec recipe) on Sigma: 1 draft layer, fused features of Sigma layers 1,7,12,18,23, training-time test
(ttt_length 7, step weight 0.8^k), soft CE against Sigma's AR distribution through the frozen ar_head, frozen
embed_tokens. Target features / distributions computed online by a frozen Sigma clean pass every step.

Optimizer = DeepSpec BF16Optimizer: bf16 model weights, fp32 master copy, AdamW(lr 6e-4, wd 0, default betas),
warmup 4% then cosine to 0; grad clip 1.0. Batching mirrors scripts/train.py: global batch 8 rows/step drawn by
random.Random(seed) (replayed on resume), 1 GPU.

  python baselines/eagle3/train.py --run bl-eagle3-60k             # re-running resumes from latest.pt
Writes $SCD_RUNS/<run>/: latest.pt, step-{10000..60000}.pt ({"draft", "layers", "step"}; loadable by drafter.build),
train.jsonl (every --log_every steps), heldout.jsonl (every --eval_every steps).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.common.loop import FeatureTap  # noqa: E402
from baselines.eagle3.model import (STEP_LOSS_DECAY, TARGET_LAYERS, TTT_LENGTH, Eagle3Draft, sigma_rope,  # noqa: E402
                                    ttt_loss)
from scd.data import load_rows, pad_batch  # noqa: E402
from scd.sigma import clean_pass, load_sigma  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--steps", type=int, default=60000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--warmup_ratio", type=float, default=0.04)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--held_data", default="onpolicy_heldout.pt")
p.add_argument("--held_rows", type=int, default=64)
p.add_argument("--eval_every", type=int, default=2000)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--keep_every", type=int, default=10000)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_steps_this_job", type=int, default=0)
p.add_argument("--flops", action="store_true", help="measure FLOPs of one training step and exit")
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
a = p.parse_args()

OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True

tok, model = load_sigma()
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 1]
held_rows = [r for r in load_rows(a.held_data) if r[0].numel() - r[1] >= 1][: a.held_rows]
print(f"train rows {len(train_rows)} | held-out rows {len(held_rows)} | layers {TARGET_LAYERS}", flush=True)

torch.manual_seed(a.seed)
draft = Eagle3Draft.for_sigma(model, len(TARGET_LAYERS)).cuda().to(torch.bfloat16)
params = [x for x in draft.parameters()]
master = [x.detach().clone().float().requires_grad_(True) for x in params]
opt = torch.optim.AdamW(master, lr=a.lr, weight_decay=0.0)
WARM = int(a.warmup_ratio * a.steps)
embed, head_w, rope = model.encoder.embed_tokens, model.ar_head.weight, sigma_rope(model)
tap = FeatureTap(model, TARGET_LAYERS)
n_train = sum(x.numel() for x in params)
print(f"trainable draft params {n_train/1e6:.2f}M (+ frozen Sigma embed/head {(embed.weight.numel() + head_w.numel())/1e6:.1f}M)",
      flush=True)


def lr_at(s):
    """DeepSpec CosineAnnealingWarmupLR: (s+1)/W * lr during warmup, then cosine to 0 over steps - W."""
    if s < WARM:
        return a.lr * (s + 1) / WARM
    return a.lr * 0.5 * (1 + math.cos(math.pi * (s - WARM) / max(1, a.steps - WARM)))


def make_batch(rows):
    """Sigma clean pass -> (feats, ids, m0, row_norm, target-logit table, index, seq_len)."""
    ids = pad_batch([r[0] for r in rows])
    B, T = ids.shape
    L = torch.tensor([r[0].numel() for r in rows], device="cuda")
    P = torch.tensor([r[1] for r in rows], device="cuda")
    i = torch.arange(T, device="cuda")[None]
    # step-0 position i predicts token i+2: train iff token i+2 is a reply token (P <= i+2 <= L-1)
    m0 = (i + 2 >= P[:, None]) & (i + 2 <= L[:, None] - 1)
    with torch.no_grad():
        _, hfin = clean_pass(model, ids)
        feats = tap.pop()
        need = torch.zeros(B, T, dtype=torch.bool, device="cuda")
        need[:, 1:] = m0[:, :-1]  # target logits after token t are needed iff m0[t-1] (t = i+k+1, m0 shifted by k)
        rr, tt = need.nonzero(as_tuple=True)
        tab = model.ar_head(hfin[rr, tt])
        tidx = torch.zeros(B, T + 1, dtype=torch.long, device="cuda")
        tidx[rr, tt] = torch.arange(rr.numel(), device="cuda")
    row_norm = L.float() * B  # DeepSpec local_mean at local batch 1: sum over the row / its length, mean over rows
    return feats, ids, m0, row_norm, tab, tidx, L


def step_loss(rows):
    feats, ids, m0, row_norm, tab, tidx, L = make_batch(rows)
    loss, st = ttt_loss(draft, feats, ids, m0, row_norm, tab, tidx, embed, head_w, rope, TTT_LENGTH, STEP_LOSS_DECAY)
    return loss, st, int(m0.sum())


def heldout_eval(step):
    draft.eval()
    agg = {}
    with torch.no_grad():
        for s in range(0, len(held_rows), a.bs):
            loss, st, _ = step_loss(held_rows[s:s + a.bs])
            for k in ["tau_prob", "tau_greedy"]:
                agg.setdefault(k, []).append(float(st[k]))
            for k in ["accept", "acc", "ploss"]:
                for j, v in enumerate(st[k]):
                    agg.setdefault(f"{k}@{j}", []).append(float(v))
    draft.train()
    rec = {"step": step, **{k: sum(v) / len(v) for k, v in agg.items()}}
    with open(os.path.join(OUT, "heldout.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("heldout " + json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)


def save(step):
    ck = {"master": [x.detach() for x in master], "opt": opt.state_dict(), "step": step}
    torch.save(ck, os.path.join(OUT, "latest.pt.tmp"))
    os.replace(os.path.join(OUT, "latest.pt.tmp"), os.path.join(OUT, "latest.pt"))
    if step % a.keep_every == 0 or step == a.steps:
        torch.save({"draft": draft.state_dict(), "layers": TARGET_LAYERS, "step": step}, os.path.join(OUT, f"step-{step}.pt"))


step = 0
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=True)
    with torch.no_grad():
        for m, src, pp in zip(master, ck["master"], params):
            m.copy_(src); pp.copy_(src.to(pp.dtype))
    opt.load_state_dict(ck["opt"])
    step = ck["step"]
    print(f"resumed from {latest} at step {step}", flush=True)

rng = random.Random(a.seed)
for _ in range(step):
    rng.sample(range(len(train_rows)), a.bs)

if a.flops:
    from torch.utils.flop_counter import FlopCounterMode
    rows = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    step_loss(rows)[0].backward()  # warm-up
    for x in params:
        x.grad = None
    torch.cuda.synchronize(); t0 = time.time()
    with FlopCounterMode(display=False) as fc:
        loss, st, ntok = step_loss(rows)
        loss.backward()
    torch.cuda.synchronize()
    tot = fc.get_total_flops()
    T = max(r[0].numel() for r in rows)
    print(json.dumps({"flops_per_step": tot, "rows": a.bs, "padded_T": T, "reply_targets": ntok,
                      "valid_ttt_targets": int(sum(st["n"]))}), flush=True)
    sys.exit(0)

if step == 0:
    heldout_eval(0)
agg, n_agg, t_last, start = None, 0, time.time(), step
while step < a.steps:
    rows = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    lr = lr_at(step)
    for pg in opt.param_groups:
        pg["lr"] = lr
    loss, st, ntok = step_loss(rows)
    loss.backward()
    for m, pp in zip(master, params):
        m.grad = pp.grad.float() if pp.grad is not None else None
        pp.grad = None
    gn = torch.nn.utils.clip_grad_norm_(master, a.clip)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for m, pp in zip(master, params):
            pp.copy_(m.to(pp.dtype))
    step += 1
    v = torch.stack([loss.detach(), gn.float(), st["tau_prob"], st["tau_greedy"], *st["accept"], *st["acc"],
                     *st["ploss"], torch.tensor(float(ntok), device="cuda")])
    agg, n_agg = (v if agg is None else agg + v), n_agg + 1
    if step % a.log_every == 0:
        x = (agg / n_agg).tolist()
        K = TTT_LENGTH
        rec = {"step": step, "loss": x[0], "grad_norm": x[1], "tau_prob": x[2], "tau_greedy": x[3],
               "accept": x[4:4 + K], "acc": x[4 + K:4 + 2 * K], "ploss": x[4 + 2 * K:4 + 3 * K],
               "reply_targets_per_step": x[4 + 3 * K], "lr": lr, "step_time_s": (time.time() - t_last) / n_agg}
        line = json.dumps(rec)
        print(line, flush=True)
        with open(os.path.join(OUT, "train.jsonl"), "a") as f:
            f.write(line + "\n")
        agg, n_agg, t_last = None, 0, time.time()
    if step % a.eval_every == 0 or step == a.steps:
        heldout_eval(step)
        t_last = time.time()
    if step % a.save_every == 0 or step == a.steps:
        save(step)
    if a.max_steps_this_job and step - start >= a.max_steps_this_job:
        break
tap.close()
print("done", flush=True)
