"""Dual-teacher coupling distillation: TV to Sigma's one-call diffusion draft (same z) + lambda_AR * TV to Sigma's AR
verifier distribution (teacher-forced on the same on-policy continuation). Everything else is scripts/train.py.

  L = TV(q_s(.|z, prefix), q_diff(.|z, prefix)) + lambda_AR * TV(q_s(.|z, prefix), p_AR(.|prefix, x_<i))

p_AR at slot j of a block starting at position a is Sigma's AR head on the clean hidden at a+j-1 (causal pass over the
row, so it sees x_<a+j only), at T=1 exactly as the verifier computes it (ar_head(h).float().softmax(-1)). Slots past
the end of the row have no AR target and are masked from the AR term only. Both terms use the exp(-k/7) slot weights.
Every --decomp_every steps the two gradients are computed separately (norms, cosine); the update is identical.
With --lambda_ar 0 this reproduces scripts/train.py exactly.

Original scripts/train.py docstring:
Coupling distillation of Sigma's one-call drafter into an n-layer student (TV loss only).

  python scripts/train.py --run cd5 --n_layers 5                       # 1 GPU
  torchrun --nproc_per_node 2 scripts/train.py --run cd15 --n_layers 15  # data parallel, same global batch

Writes runs/<run>/: latest.pt (resume state), step-<k>.pt (EMA weights every --keep_every), best.pt (best held-out
expected AL), eval.jsonl (offline held-out metrics every --eval_every). Re-running the same command resumes.
"""
import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.distill import slot_weights  # noqa: E402
from scd.sigma import clean_pass, draft_logits, packed_positions  # noqa: E402
from scd.metrics import eval_offline  # noqa: E402
from scd.sigma import BLOCK, ED, DraftConsts, load_sigma  # noqa: E402
from scd.student import evenly_spaced_layers, student_from_teacher  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--n_layers", type=int, default=5, help="student depth; layers evenly spaced over Sigma's 26")
p.add_argument("--layers", default="", help="explicit teacher layer ids, e.g. 0,6,12,19,25 (overrides --n_layers)")
p.add_argument("--steps", type=int, default=60000)
p.add_argument("--bs", type=int, default=8, help="global batch (rows); split across GPUs")
p.add_argument("--anchors", type=int, default=16, help="32-token blocks per row")
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--decay_gamma", type=float, default=7.0, help="slot weight exp(-k/gamma)")
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--held_data", default="onpolicy_heldout.pt")
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_anchors", type=int, default=32)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--keep_every", type=int, default=10000)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lambda_ar", type=float, default=1.0)
p.add_argument("--decomp_every", type=int, default=50, help="steps between separate-gradient diagnostics")
p.add_argument("--init_from", default="", help="continue from another run's latest.pt (e.g. extend 60k -> 200k)")
p.add_argument("--rewarm", type=int, default=1000, help="with --init_from: steps to ramp lr from the old floor to the new schedule")
p.add_argument("--max_steps_this_job", type=int, default=0)
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
p.add_argument("--wandb", default="", help="W&B project name (off if empty)")
a = p.parse_args()

# ---- distributed setup (global batch is identical to 1-GPU training; each rank takes a contiguous slice)
WORLD, RANK = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if WORLD > 1:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
assert a.bs % WORLD == 0, "--bs must be divisible by the number of GPUs"
LB, MAIN = a.bs // WORLD, RANK == 0


def log(*x):
    if MAIN:
        print(*x, flush=True)


OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
LAYERS = [int(x) for x in a.layers.split(",")] if a.layers else evenly_spaced_layers(a.n_layers)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True

tok, model = load_sigma()
dc = DraftConsts(model)
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]
held_rows = load_rows(a.held_data)
log(f"train rows {len(train_rows)} | held-out rows {len(held_rows)} | GPUs {WORLD} | layers {LAYERS}")

# ---- student, EMA, optimizer (only the copied layers + final norm train; noise projection / head stay frozen)
student = student_from_teacher(model, LAYERS).cuda().float()
ema = student_from_teacher(model, LAYERS).cuda().float().requires_grad_(False)
params = list(student.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)


def cosine_lr(s):
    """Linear warmup, then cosine from lr to 0.1*lr at --steps."""
    if s < a.warmup:
        return a.lr * s / a.warmup
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))


step, best, S0 = 0, -1.0, None
latest = os.path.join(OUT, "latest.pt")
src = latest if os.path.exists(latest) else (a.init_from or None)
if src:
    ck = torch.load(src, map_location="cuda", weights_only=True)
    student.load_state_dict(ck["student"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    step, best = ck["step"], ck["best"]
    log(f"loaded {src} at step {step}")
if a.init_from:  # remember the step we continued from (survives resumes)
    sp = os.path.join(OUT, "schedule.json")
    if not os.path.exists(sp) and MAIN:
        json.dump({"init_from": a.init_from, "continued_from_step": step, "rewarm": a.rewarm, "steps": a.steps}, open(sp, "w"))
    S0 = json.load(open(sp))["continued_from_step"] if os.path.exists(sp) else step


def lr_at(s):
    """--init_from: ramp linearly from the old schedule's floor (0.1*lr) to the new cosine over --rewarm steps."""
    if S0 is not None and S0 <= s < S0 + a.rewarm:
        lo, hi = 0.1 * a.lr, cosine_lr(S0 + a.rewarm)
        return lo + (hi - lo) * (s - S0) / a.rewarm
    return cosine_lr(s)


if a.wandb and MAIN:
    import wandb
    wandb.init(project=a.wandb, name=a.run, id=a.run, resume="allow", dir=OUT,
               config={**vars(a), "layers": LAYERS, "world": WORLD, "student_params": sum(x.numel() for x in params)})


def run_eval(step):
    global best
    student.eval()
    res = eval_offline(model, dc, held_rows, a.eval_anchors, {"student_ema": ema, "student": student}, seed=1234)
    student.train()
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps({"step": step, **res}) + "\n")
    print(json.dumps({"step": step, **{k: round(v, 4) for k, v in res.items() if isinstance(v, float)}}), flush=True)
    if a.wandb:
        wandb.log({f"eval/{k}": v for k, v in res.items() if isinstance(v, float)}, step=step)
    if res["student_ema/expected_al"] > best:
        best = res["student_ema/expected_al"]
        torch.save({"ema": ema.state_dict(), "step": step, "expected_al": best, "layers": LAYERS}, os.path.join(OUT, "best.pt"))


def save(step):
    ck = {"student": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}
    torch.save(ck, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step % a.keep_every == 0 or step == a.steps:
        torch.save({"ema": ema.state_dict(), "step": step, "layers": LAYERS}, os.path.join(OUT, f"step-{step}.pt"))


def global_batch(rng, step):
    """The full batch of a.bs rows, identical on every rank (rows, anchors and z are seeded by step)."""
    batch = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    g = torch.Generator().manual_seed(a.seed * 1000003 + step)
    anchors = torch.stack(sample_anchors(batch, a.anchors, g, need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")
    zg = torch.Generator(device="cuda").manual_seed(a.seed * 1000003 + step + 7)
    z = torch.randn(a.bs, a.anchors * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zg)
    return ids, lens, anchors, z


def allreduce_grads(bucket=16):
    if WORLD == 1:
        return
    grads = [x.grad for x in params]
    for i in range(0, len(grads), bucket):
        chunk = grads[i:i + bucket]
        flat = torch.cat([g.reshape(-1) for g in chunk])
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        o = 0
        for g in chunk:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()


W = slot_weights(a.decay_gamma)


def dual_tv_loss(ids, lens, anchors, z):
    """-> (L_diff, L_ar, stats [tv_diff, tv_diff_slot1_4, top1_agree_teacher, tv_ar, tv_ar_slot1_4, top1_agree_ar]).
    L_diff is computed exactly as scd.distill.coupling_tv_loss."""
    B, T = ids.shape
    A = anchors.shape[1]
    with torch.no_grad():
        cache, hfin = clean_pass(model, ids)
        lt = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z, anchors, cache, T)
        pt = lt.softmax(-1)
        pos = packed_positions(anchors)  # [B, A*32] position each slot predicts
        valid = (pos < lens[:, None]).view(B, A, BLOCK)
        hid = hfin.gather(1, (pos - 1).clamp(max=T - 1)[..., None].expand(-1, -1, hfin.shape[-1]))  # hidden at pos-1
        lar = model.ar_head(hid).float()
        par = lar.softmax(-1)  # the verifier's T=1 distribution
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ls = draft_logits(model, dc, student.layers, student.norm, z, anchors, cache, T)
    qs = ls.softmax(-1)
    tv = 0.5 * (qs - pt).abs().sum(-1).view(B, A, BLOCK)
    l_diff = (tv * W).sum(-1).mean() / W.sum()
    tva = 0.5 * (qs - par).abs().sum(-1).view(B, A, BLOCK)
    wv = W * valid
    l_ar = (tva * wv).sum() / wv.sum()
    with torch.no_grad():
        am = ls.argmax(-1)
        v = valid.float()
        stats = torch.stack([tv.mean(), tv[..., :4].mean(), (am == lt.argmax(-1)).float().mean(),
                             (tva * v).sum() / v.sum(), (tva * v)[..., :4].sum() / v[..., :4].sum(),
                             ((am == lar.argmax(-1)).float().view(B, A, BLOCK) * v).sum() / v.sum()])
    return l_diff, l_ar, stats


def allreduce_list(gs, bucket=16):
    if WORLD == 1:
        return gs
    gs = [g.clone() for g in gs]
    for i in range(0, len(gs), bucket):
        chunk = gs[i:i + bucket]
        flat = torch.cat([g.reshape(-1) for g in chunk])
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        o = 0
        for g in chunk:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()
    return gs
if step == 0 and MAIN:
    run_eval(0)
if WORLD > 1:
    dist.barrier()
rng = random.Random(a.seed)
for _ in range(step):  # replay the data order on resume
    rng.sample(range(len(train_rows)), a.bs)
agg, n_agg, t_last, start = None, 0, time.time(), step
while step < a.steps:
    ids, lens, anchors, z = global_batch(rng, step)
    sl = slice(RANK * LB, (RANK + 1) * LB)
    for pg in opt.param_groups:
        pg["lr"] = lr_at(step)
    opt.zero_grad(set_to_none=True)
    l_diff, l_ar, stats = dual_tv_loss(ids[sl], lens[sl], anchors[sl], z[sl])
    loss = l_diff + a.lambda_ar * l_ar
    if a.decomp_every and (step + 1) % a.decomp_every == 0:  # same update, gradients of the two terms kept apart
        gd = allreduce_list(torch.autograd.grad(l_diff, params, retain_graph=True))
        ga = allreduce_list(torch.autograd.grad(l_ar, params))
        for x, u, w_ in zip(params, gd, ga):
            x.grad = u + a.lambda_ar * w_
        nd = torch.sqrt(sum((u.float() ** 2).sum() for u in gd))
        na = torch.sqrt(sum((w_.float() ** 2).sum() for w_ in ga))
        cs = sum((u.float() * w_.float()).sum() for u, w_ in zip(gd, ga)) / (nd * na + 1e-12)
        if MAIN:
            with open(os.path.join(OUT, "grad_decomp.jsonl"), "a") as f:
                f.write(json.dumps({"step": step + 1, "gn_diff": nd.item(), "gn_ar": na.item(), "cos": cs.item(),
                                    "l_diff": l_diff.item(), "l_ar": l_ar.item()}) + "\n")
    else:
        loss.backward()
        allreduce_grads()
    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
    opt.step()
    with torch.no_grad():
        for pe, ps in zip(ema.parameters(), student.parameters()):
            pe.lerp_(ps, 1 - a.ema)
    step += 1
    st = torch.cat([torch.stack([l_diff.detach(), l_ar.detach()]), stats, gn.reshape(1).float()])
    agg, n_agg = (st if agg is None else agg + st), n_agg + 1
    if step % a.log_every == 0:
        if WORLD > 1:
            dist.all_reduce(agg, op=dist.ReduceOp.AVG)
        v = (agg / n_agg).tolist()
        rec = {"loss_diff": v[0], "loss_ar": v[1], "tv_teacher": v[2], "tv_teacher_slot1_4": v[3], "top1_agree_teacher": v[4],
               "tv_ar": v[5], "tv_ar_slot1_4": v[6], "top1_agree_ar": v[7], "grad_norm": v[8],
               "lr": lr_at(step - 1), "step_time_s": (time.time() - t_last) / n_agg}
        log(json.dumps({"step": step, **{k: round(x, 6) for k, x in rec.items()}}))
        if a.wandb and MAIN:
            wandb.log({f"train/{k}": x for k, x in rec.items()}, step=step)
        agg, n_agg, t_last = None, 0, time.time()
    if MAIN and (step % a.eval_every == 0 or step == a.steps):
        run_eval(step)
    if MAIN and (step % a.save_every == 0 or step == a.steps):
        save(step)
    if WORLD > 1 and (step % a.eval_every == 0 or step % a.save_every == 0):
        dist.barrier()
    if a.max_steps_this_job and step - start >= a.max_steps_this_job:
        break
if WORLD > 1:
    dist.destroy_process_group()
log("done")
