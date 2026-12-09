"""IMLE-TV fine-tuning of CD5: minimum-over-K AR-verifier TV.

For every training block (one context + its 32-token on-policy continuation) we draw K independent noise blocks
z_1..z_K, run the student on each (no grad), and score each with the position-weighted TV to Sigma's AR verifier:

  L_k = sum_i w_i * TV(q_s(.|z_k, prefix)_i, p_AR_i) / sum_i w_i       (w_i = exp(-i/7), slots past the row end masked)
  k*  = argmin_k L_k   (one winner per block, over all 32 slots)
  L_IMLE = L_{k*}      (recomputed with gradients for the winning z only)

p_AR is Sigma's AR head, teacher-forced on the same continuation at T=1, computed once per step and shared by all K
candidates. No diffusion-teacher term, CE or REPA. Inference is unchanged: one fresh z, one student call.

Init: CD5 (data/cd5_tv_60k.pt, EMA weights) for both the student and its EMA; fresh AdamW. Step counter = additional
steps. Everything else (data, batch 8 rows x 16 blocks, slot decay, EMA 0.999, clip, warmup + cosine to 0.1*lr,
data order / anchor / noise seeding, DDP) follows scripts/train.py.

  torchrun --nproc_per_node 4 imle_tv/train_imle.py --run cd5-imle-k5 --steps 200000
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
from scd.data import data_path, load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.distill import slot_weights  # noqa: E402
from scd.metrics import expected_al, tv_chunked  # noqa: E402
from scd.sigma import BLOCK, ED, DraftConsts, clean_pass, draft_logits, load_sigma, packed_positions  # noqa: E402
from scd.student import student_from_teacher  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--init", default="cd5_tv_60k.pt", help="EMA checkpoint to start from (student and EMA)")
p.add_argument("--steps", type=int, default=200000, help="additional steps")
p.add_argument("--K", type=int, default=5)
p.add_argument("--bs", type=int, default=8, help="global batch (rows); split across GPUs")
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--decay_gamma", type=float, default=7.0)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--held_data", default="onpolicy_heldout.pt")
p.add_argument("--eval_every", type=int, default=2000)
p.add_argument("--eval_anchors", type=int, default=32)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--keep_every", type=int, default=20000)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_steps_this_job", type=int, default=0)
p.add_argument("--runs_dir", default=os.environ.get("SCD_RUNS", "runs"))
a = p.parse_args()

WORLD, RANK = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if WORLD > 1:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
assert a.bs % WORLD == 0
LB, MAIN = a.bs // WORLD, RANK == 0


def log(*x):
    if MAIN:
        print(*x, flush=True)


OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True

tok, model = load_sigma()
dc = DraftConsts(model)
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]
held_rows = load_rows(a.held_data)
init = torch.load(data_path(a.init), map_location="cuda", weights_only=True)
LAYERS = init["layers"]
log(f"train rows {len(train_rows)} | held-out rows {len(held_rows)} | GPUs {WORLD} | layers {LAYERS} | init {a.init} "
    f"(step {init.get('step')}) | K {a.K}")

student = student_from_teacher(model, LAYERS).cuda().float()
ema = student_from_teacher(model, LAYERS).cuda().float().requires_grad_(False)
student.load_state_dict(init["ema"]); ema.load_state_dict(init["ema"])
params = list(student.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)


def lr_at(s):
    if s < a.warmup:
        return a.lr * s / a.warmup
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))


step, gpu_s = 0, 0.0
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=True)
    student.load_state_dict(ck["student"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    step, gpu_s = ck["step"], ck.get("gpu_s", 0.0)
    log(f"resumed at step {step}")

W = slot_weights(a.decay_gamma)


# ---------------------------------------------------------------- loss pieces
def ar_target(ids, lens, anchors):
    """-> (cache, p_AR [B,A*32,V] fp32, slot weights*valid [B,A,32]). Computed once, shared by all candidates."""
    B, T = ids.shape
    A = anchors.shape[1]
    cache, hfin = clean_pass(model, ids)
    pos = packed_positions(anchors)
    valid = (pos < lens[:, None]).view(B, A, BLOCK)
    hid = hfin.gather(1, (pos - 1).clamp(max=T - 1)[..., None].expand(-1, -1, hfin.shape[-1]))
    par = model.ar_head(hid).float().softmax(-1)
    return cache, par, W * valid


def student_logits(z, anchors, cache, T, net=None):
    net = net or student
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return draft_logits(model, dc, net.layers, net.norm, z, anchors, cache, T)


def block_tv(logits, par, B, A):
    """per-slot TV [B,A,32] of softmax(logits) vs par."""
    return 0.5 * (logits.softmax(-1) - par).abs().sum(-1).view(B, A, BLOCK)


def block_loss(tv, wv):
    """per-block position-weighted TV [B,A] (blocks without valid slots -> 0)."""
    return (tv * wv).sum(-1) / wv.sum(-1).clamp(min=1e-9)


def imle_step(ids, lens, anchors, zs):
    """zs [K,B,A*32,ED]. Returns (loss with grad, stats dict of detached tensors)."""
    B, T = ids.shape
    A = anchors.shape[1]
    with torch.no_grad():
        cache, par, wv = ar_target(ids, lens, anchors)
        has = wv.sum(-1) > 0  # [B,A]
        Lk = torch.stack([block_loss(block_tv(student_logits(zs[k], anchors, cache, T), par, B, A), wv)
                          for k in range(zs.shape[0])])  # [K,B,A]; one candidate's logits alive at a time
        kstar = Lk.argmin(0)  # [B,A]
        zw = zs.view(zs.shape[0], B, A, BLOCK, ED).gather(
            0, kstar[None, :, :, None, None].expand(1, B, A, BLOCK, ED))[0].reshape(B, A * BLOCK, ED)
    ls = student_logits(zw, anchors, cache, T)
    tv = block_tv(ls, par, B, A)
    lw = block_loss(tv, wv)
    loss = (lw * has).sum() / has.sum().clamp(min=1)
    with torch.no_grad():
        h = has.float()
        n = h.sum().clamp(min=1)
        lmin = Lk.min(0).values
        st = {"tv_avgK": (Lk.mean(0) * h).sum() / n, "tv_minK": (lmin * h).sum() / n,
              "tv_rand": (Lk[0] * h).sum() / n,  # candidate 0 = a plain random z (no selection)
              "recompute_err": ((lw.detach() - lmin).abs() * h).max(),
              "win_k0": ((kstar == 0).float() * h).sum() / n}
    return loss, st


# ---------------------------------------------------------------- held-out diagnostics
@torch.no_grad()
def run_eval(step, net, K=5, seed=1234, max_anchor_batch=16):
    """Held-out on-policy rows, fixed anchors (need_full_block) and noise (z_1 == scd.metrics.eval_offline's z, so
    expected AL / TV numbers are comparable with scripts/train.py's eval.jsonl). Reports, for the given net:
      expected_al, tv_ar (fresh z_1), tv_ar_by_pos, tv_ar_minK (min over z_1..z_K of the block loss; selection
      diagnostic), tv_diff (TV to Sigma's diffusion draft, same z_1), top1_diff,
      sens_student = TV(q_s(z_1), q_s(z_2)) and sens_teacher = TV(q_t(z_1), q_t(z_2)) (noise sensitivity)."""
    gen = torch.Generator().manual_seed(seed)
    anchors = sample_anchors(held_rows, a.eval_anchors, gen, need_full_block=True)
    zgen = torch.Generator(device="cuda").manual_seed(seed + 1)
    zgen2 = torch.Generator(device="cuda").manual_seed(seed + 99)
    acc = {k: [] for k in ["al", "tv", "tvw_min", "tvw_rand", "tvd", "top1", "sens_s", "sens_t"]}
    for (ids, _), an in zip(held_rows, anchors):
        if an is None:
            continue
        seq = ids[None].cuda()
        T = seq.shape[1]
        cache, hfin = clean_pass(model, seq)
        for s in range(0, an.numel(), max_anchor_batch):
            an_ = an[s:s + max_anchor_batch][None].cuda()
            A = an_.shape[1]
            z1 = torch.randn(1, A * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen)
            zo = [torch.randn(1, A * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen2) for _ in range(K - 1)]
            tgt = (an_[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
            lp = model.ar_head(hfin[0, tgt]).float()
            l1 = student_logits(z1, an_, cache, T, net)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lt1 = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z1, an_, cache, T)[0]
                lt2 = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, zo[0], an_, cache, T)[0]
            tv1 = tv_chunked(l1, lp).view(A, BLOCK)
            acc["al"].append(expected_al(tv1)); acc["tv"].append(tv1)
            wl = [(tv1 * W).sum(-1) / W.sum()]
            l2 = None
            for zk in zo:
                lk = student_logits(zk, an_, cache, T, net)[0]
                l2 = lk if l2 is None else l2
                wl.append((tv_chunked(lk, lp).view(A, BLOCK) * W).sum(-1) / W.sum())
            wl = torch.stack(wl)
            acc["tvw_min"].append(wl.min(0).values); acc["tvw_rand"].append(wl[0])
            acc["tvd"].append(tv_chunked(l1, lt1).view(A, BLOCK))
            acc["top1"].append((l1.argmax(-1) == lt1.argmax(-1)).float().view(A, BLOCK))
            acc["sens_s"].append(tv_chunked(l1, l2).view(A, BLOCK))
            acc["sens_t"].append(tv_chunked(lt1, lt2).view(A, BLOCK))
    c = {k: torch.cat(v) for k, v in acc.items()}
    return {"step": step, "total_step": step + (init.get("step") or 0), "expected_al": c["al"].mean().item(),
            "tv_ar": c["tv"].mean().item(), "tv_ar_slot1_4": c["tv"][:, :4].mean().item(),
            "tvw_ar_rand": c["tvw_rand"].mean().item(), "tvw_ar_minK": c["tvw_min"].mean().item(),
            "tv_diff": c["tvd"].mean().item(), "top1_diff": c["top1"].mean().item(),
            "sens_student": c["sens_s"].mean().item(), "sens_student_slot1_4": c["sens_s"][:, :4].mean().item(),
            "sens_teacher": c["sens_t"].mean().item(), "sens_teacher_slot1_4": c["sens_t"][:, :4].mean().item(),
            "tv_ar_by_pos": c["tv"].mean(0).tolist(), "n_blocks": c["al"].shape[0]}


def do_eval(step):
    student.eval()
    rec = {**{f"ema/{k}": v for k, v in run_eval(step, ema).items()}}
    student.train()
    rec = {"step": step, "total_step": step + (init.get("step") or 0), **rec}
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items() if "by_pos" not in k}), flush=True)


def save(step):
    ck = {"student": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "gpu_s": gpu_s}
    torch.save(ck, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step % a.keep_every == 0 or step == a.steps:  # bf16 EMA, same format as data/cd5_tv_60k.pt
        tot = step + (init.get("step") or 0)
        torch.save({"ema": {k: v.to(torch.bfloat16) for k, v in ema.state_dict().items()}, "step": tot,
                    "add_step": step, "layers": LAYERS}, os.path.join(OUT, f"step-{tot}.pt"))


def global_batch(rng, step):
    batch = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    g = torch.Generator().manual_seed(a.seed * 1000003 + step)
    anchors = torch.stack(sample_anchors(batch, a.anchors, g, need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")
    zg = torch.Generator(device="cuda").manual_seed(a.seed * 1000003 + step + 7)
    zs = torch.randn(a.K, a.bs, a.anchors * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zg)
    return ids, lens, anchors, zs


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


if __name__ == "__main__":
    if step == 0 and MAIN:
        do_eval(0)
    if WORLD > 1:
        dist.barrier()
    rng = random.Random(a.seed)
    for _ in range(step):
        rng.sample(range(len(train_rows)), a.bs)
    agg, n_agg, t_last, start = None, 0, time.time(), step
    KEYS = ["loss", "tv_avgK", "tv_minK", "tv_rand", "recompute_err", "win_k0", "grad_norm"]
    while step < a.steps:
        t0 = time.time()
        ids, lens, anchors, zs = global_batch(rng, step)
        sl = slice(RANK * LB, (RANK + 1) * LB)
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss, st = imle_step(ids[sl], lens[sl], anchors[sl], zs[:, sl])
        loss.backward()
        allreduce_grads()
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        with torch.no_grad():
            for pe, ps in zip(ema.parameters(), student.parameters()):
                pe.lerp_(ps, 1 - a.ema)
        step += 1
        v = torch.stack([loss.detach(), st["tv_avgK"], st["tv_minK"], st["tv_rand"], st["recompute_err"], st["win_k0"],
                         gn.float()])
        agg, n_agg = (v if agg is None else agg + v), n_agg + 1
        if step % a.log_every == 0:
            if WORLD > 1:
                dist.all_reduce(agg, op=dist.ReduceOp.AVG)
            m = (agg / n_agg).tolist()
            dt = (time.time() - t_last) / n_agg
            gpu_s += dt * a.log_every * WORLD
            rec = {"step": step, **dict(zip(KEYS, m)), "gap_avg_min": m[1] - m[2], "lr": lr_at(step - 1),
                   "step_time_s": dt, "gpu_h": gpu_s / 3600}
            if MAIN:
                with open(os.path.join(OUT, "train.jsonl"), "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if step % (a.log_every * 10) == 0:
                    log(json.dumps({k: round(x, 5) if isinstance(x, float) else x for k, x in rec.items()}))
            agg, n_agg, t_last = None, 0, time.time()
        if MAIN and (step % a.eval_every == 0 or step == a.steps):
            do_eval(step)
            t_last = time.time()  # eval time excluded from throughput
        if MAIN and (step % a.save_every == 0 or step == a.steps):
            save(step)
        if WORLD > 1 and (step % a.eval_every == 0 or step % a.save_every == 0):
            dist.barrier()
        if a.max_steps_this_job and step - start >= a.max_steps_this_job:
            break
    if WORLD > 1:
        dist.destroy_process_group()
    log("done")
