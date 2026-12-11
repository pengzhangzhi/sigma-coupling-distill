"""Adversarial coupling distillation of CD5 (DMAD-style two-head discriminator + Soft-DiMO-style soft embeddings).

Student objective (per training batch, same z for student and teacher, exactly as in CD5):
  L_G = L_TV + lam * (L_G_T + L_G_R)
  L_TV  = original position-weighted coupling TV to Sigma's diffusion draft (scd.distill.coupling_tv_loss, gamma 7)
  L_G_T = -mean h_T(D(H_S)),  L_G_R = -mean h_R(D(H_S))            (DMAD linear generator loss, raw logits)
Discriminator (two independent binary heads, BCE, equal weights):
  L_D = BCE(h_T(D(H_T)),1) + BCE(h_T(D(H_S)),0) + BCE(h_R(D(H_R)),1) + BCE(h_R(D(H_S)),0)
H_x = p_x @ E: soft embeddings in Sigma's diffusion embedding space (E = unit-norm rows, [V,16]), p_T = Sigma's one-call
diffusion draft, p_S = student draft (same z), p_R = Sigma's AR head teacher-forced on the on-policy continuation.
D = frozen 26-layer Sigma diffusion backbone fed the soft block at the CLEAN endpoint gamma_0 (latent alpha_0 * H, no
noise, gamma_0 time embedding, Sigma's own input scaling), reading the clean-prefix KV cache through the packed block
mask (block a sees clean keys < anchor_a only, never the continuation), invalid slots (past the row end) masked as keys
and in pooling. Hidden states after layers [6,12,18,25] -> per-layer Linear(3072,256)+SiLU -> masked mean over the
block -> concat 1024 -> two heads Linear(1024,256)-SiLU-Linear(256,1). Only projections + heads train.

Schedule: 500 D-only warmup updates (student frozen) -> lam calibrated once so ||lam*grad(L_G_T+L_G_R)|| ~= 15% of
||grad L_TV|| (global-batch norms, mean over 20 batches; teacher and AR coefficients equal) -> 1:1 D/G updates.
Inference is unchanged (one z, one student call).

  torchrun --nproc_per_node 4 dmad_tv/train_dmad.py --run cd5-dmad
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import data_path, load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.distill import slot_weights  # noqa: E402
from scd.metrics import expected_al, tv_chunked  # noqa: E402
from scd.sigma import (BLOCK, ED, DraftConsts, clean_pass, draft_logits, load_sigma, packed_mask,  # noqa: E402
                       packed_positions, remote_module, run_layers)
from scd.student import student_from_teacher  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--init", default="cd5_tv_60k.pt")
p.add_argument("--steps", type=int, default=200000, help="additional student steps")
p.add_argument("--bs", type=int, default=8)
p.add_argument("--anchors", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--d_lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=100, help="student lr warmup")
p.add_argument("--d_warmup", type=int, default=500, help="D-only updates before the student moves")
p.add_argument("--calib_batches", type=int, default=20)
p.add_argument("--calib_target", type=float, default=0.15, help="||lam*grad GAN|| / ||grad TV|| at calibration")
p.add_argument("--lam", type=float, default=-1, help="fixed lam (skip calibration) if >= 0")
p.add_argument("--decay_gamma", type=float, default=7.0)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--d_clip", type=float, default=1.0)
p.add_argument("--train_data", default="onpolicy_train_25k.pt,onpolicy_train_25k_b.pt")
p.add_argument("--held_data", default="onpolicy_heldout.pt")
p.add_argument("--eval_every", type=int, default=2000)
p.add_argument("--eval_anchors", type=int, default=32)
p.add_argument("--eval_rows", type=int, default=0, help="0 = all held-out rows")
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--keep_every", type=int, default=10000)
p.add_argument("--diag_every", type=int, default=100)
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
DLAYERS = [6, 12, 18, 25]  # hidden after these (0-indexed) Sigma layers


def log(*x):
    if MAIN:
        print(*x, flush=True)


OUT = os.path.join(a.runs_dir, a.run)
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = True

tok, model = load_sigma()
dc = DraftConsts(model)
E = dc.E  # [V,16] fp32, unit rows (Sigma's replaid_embedding_matrix(), as used by its own sampler)
G0 = model.gamma_bounds()[0].reshape(1)  # clean endpoint (float64)
train_rows = [r for r in load_rows(a.train_data) if r[0].numel() - r[1] >= 3 * a.anchors]
held_rows = load_rows(a.held_data)
if a.eval_rows:
    held_rows = held_rows[:a.eval_rows]
init = torch.load(data_path(a.init), map_location="cuda", weights_only=True)
LAYERS = init["layers"]
log(f"train rows {len(train_rows)} | held-out rows {len(held_rows)} | GPUs {WORLD} | layers {LAYERS} | init {a.init} "
    f"(step {init.get('step')}) | gamma_0 {G0.item():.4f} gamma_1 {dc.gamma.item():.4f}")

student = student_from_teacher(model, LAYERS).cuda().float()
ema = student_from_teacher(model, LAYERS).cuda().float().requires_grad_(False)
student.load_state_dict(init["ema"]); ema.load_state_dict(init["ema"])
params = list(student.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)


class Disc(nn.Module):
    """Trainable part of the discriminator: per-layer projections (shared by both heads) + two heads."""

    def __init__(self, H=3072, d=256, n=len(DLAYERS)):
        super().__init__()
        self.proj = nn.ModuleList(nn.Linear(H, d) for _ in range(n))
        self.head_t = nn.Sequential(nn.Linear(n * d, 256), nn.SiLU(), nn.Linear(256, 1))
        self.head_r = nn.Sequential(nn.Linear(n * d, 256), nn.SiLU(), nn.Linear(256, 1))

    def pool(self, feats, valid):
        """feats: list of [B,A*32,3072]; valid [B,A,32] bool -> [B,A,1024] (masked mean over each block's slots)."""
        B, A, _ = valid.shape
        m = valid.float()[..., None]
        out = []
        for f, pr in zip(feats, self.proj):
            x = F.silu(pr(f.float())).view(B, A, BLOCK, -1)
            out.append((x * m).sum(2) / m.sum(2).clamp(min=1))
        return torch.cat(out, -1)

    def forward(self, feats, valid):
        h = self.pool(feats, valid)
        return self.head_t(h)[..., 0], self.head_r(h)[..., 0]  # [B,A] raw logits


torch.manual_seed(a.seed + 12345)  # identical D init on all ranks
disc = Disc().cuda()
dparams = list(disc.parameters())
dopt = torch.optim.AdamW(dparams, lr=a.d_lr, weight_decay=0.0)


def lr_at(s):
    if s < a.warmup:
        return a.lr * s / a.warmup
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))


state = {"step": 0, "d_warm": 0, "lam": a.lam if a.lam >= 0 else None, "gpu_s": 0.0, "calib": None}
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=False)
    student.load_state_dict(ck["student"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    disc.load_state_dict(ck["disc"]); dopt.load_state_dict(ck["dopt"])
    state.update(ck["state"])
    log(f"resumed: {state}")

W = slot_weights(a.decay_gamma)


# ---------------------------------------------------------------- pieces
def soft_ar(hfin, anchors, T):
    """Soft AR embedding H_R [B,A*32,16]: p_AR at slot pos from the clean hidden at pos-1 (teacher-forced)."""
    pos = packed_positions(anchors)
    hid = hfin.gather(1, (pos - 1).clamp(max=T - 1)[..., None].expand(-1, -1, hfin.shape[-1]))
    return model.ar_head(hid).float().softmax(-1) @ E


def valid_mask(anchors, lens):
    return (packed_positions(anchors) < lens[:, None]).view(anchors.shape[0], anchors.shape[1], BLOCK)


def disc_inputs(H):
    """Soft block H [B,Q,16] -> block input hidden at Sigma's clean endpoint gamma_0: latent z = alpha_0 * H (no
    noise), same scaling (z / sqrt(alpha^2/ED + sigma^2)), input projection and gamma embedding as _denoise_block."""
    with torch.autocast("cuda", enabled=False):
        g = G0.reshape(1, 1).expand(H.shape[0], H.shape[1])
        a2, s2 = torch.sigmoid(-g), torch.sigmoid(g)
        z = a2.sqrt().unsqueeze(-1).float() * H.float()
        x_in = z / (a2 / ED + s2).sqrt().unsqueeze(-1).float()
        h = F.linear(x_in, model.replaid_input_linear.weight.float())
        h = h + F.linear(remote_module(model)._gamma_embed(g.float(), 64), model.replaid_gamma_linear.weight.float())
        return h.to(torch.bfloat16)


def disc_feats(H, anchors, cache, T, valid):
    """Frozen Sigma backbone on the soft block -> hiddens after DLAYERS. valid [B,A,32]: invalid slots are not keys."""
    mask = packed_mask(anchors, T).clone()
    mask[..., T:] &= valid.reshape(valid.shape[0], 1, 1, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, hs = run_layers(model, model.encoder.layers[:DLAYERS[-1] + 1], disc_inputs(H), packed_positions(anchors),
                           mask, cache)
    return [hs[i] for i in DLAYERS]


def student_logits(z, anchors, cache, T, net=None):
    net = net or student
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return draft_logits(model, dc, net.layers, net.norm, z, anchors, cache, T)


def coupling_tv(ps, pt, B, A):
    """== scd.distill.coupling_tv_loss given ps = softmax(student logits) (checked in check_dmad.py)."""
    tv = 0.5 * (ps - pt).abs().sum(-1).view(B, A, BLOCK)
    return (tv * W).sum(-1).mean() / W.sum(), tv


def bce(x, y):
    return F.binary_cross_entropy_with_logits(x, torch.full_like(x, float(y)))


def prepare(ids, lens, anchors, z, student_grad):
    """Shared per-batch work: clean pass, teacher draft, AR soft target, student draft. Returns dict."""
    B, T = ids.shape
    A = anchors.shape[1]
    with torch.no_grad():
        cache, hfin = clean_pass(model, ids)
        lt = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z, anchors, cache, T)
        pt = lt.softmax(-1)
        HT = pt @ E
        HR = soft_ar(hfin, anchors, T)
        valid = valid_mask(anchors, lens)
    with torch.set_grad_enabled(student_grad):
        ls = student_logits(z, anchors, cache, T)
        ps = ls.softmax(-1)
        ltv, tv = coupling_tv(ps, pt, B, A)
        HS = ps @ E
    with torch.no_grad():
        top1 = (ls.argmax(-1) == lt.argmax(-1)).float().mean()
    del lt, pt
    return dict(B=B, T=T, A=A, anchors=anchors, cache=cache, HT=HT, HR=HR, HS=HS, valid=valid, ltv=ltv, tv=tv, ls=ls, top1=top1)


def d_update(fT, fR, fS_det, valid):
    """One discriminator step on detached features. Returns stats."""
    disc.requires_grad_(True)
    dopt.zero_grad(set_to_none=True)
    tT, rT = disc(fT, valid)
    tR, rR = disc(fR, valid)
    tS, rS = disc(fS_det, valid)
    ldt = bce(tT, 1) + bce(tS, 0)
    ldr = bce(rR, 1) + bce(rS, 0)
    (ldt + ldr).backward()
    allreduce([p_.grad for p_ in dparams])
    dgn = torch.nn.utils.clip_grad_norm_(dparams, a.d_clip)
    dopt.step()
    disc.requires_grad_(False)
    with torch.no_grad():
        return {"LD_T": ldt.detach(), "LD_R": ldr.detach(),
                "accD_T": 0.5 * ((tT > 0).float().mean() + (tS < 0).float().mean()),
                "accD_R": 0.5 * ((rR > 0).float().mean() + (rS < 0).float().mean()),
                "lT_pos": tT.mean(), "lT_neg": tS.mean(), "lR_pos": rR.mean(), "lR_neg": rS.mean(), "gnD": dgn.float()}


def allreduce(grads, bucket=16):
    if WORLD == 1:
        return
    for i in range(0, len(grads), bucket):
        chunk = grads[i:i + bucket]
        flat = torch.cat([g.reshape(-1) for g in chunk])
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        o = 0
        for g in chunk:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()


def component_grads(ltv, lgt, lgr):
    """Global-batch gradients of the three student objectives (separately)."""
    out = []
    for i, L in enumerate([ltv, lgt, lgr]):
        g = torch.autograd.grad(L, params, retain_graph=i < 2, allow_unused=True)
        g = [torch.zeros_like(p_) if x is None else x for p_, x in zip(params, g)]
        allreduce(g)
        out.append(g)
    return out


def gnorm(g):
    return torch.sqrt(sum((x.float() ** 2).sum() for x in g))


def gcos(g1, g2):
    return (sum((x.float() * y.float()).sum() for x, y in zip(g1, g2)) / (gnorm(g1) * gnorm(g2) + 1e-30))


# ---------------------------------------------------------------- held-out diagnostics
def ent_maxp(logits=None, probs=None):
    pr = probs if probs is not None else logits.float().softmax(-1)
    return -(pr * pr.clamp(min=1e-30).log()).sum(-1), pr.max(-1).values


@torch.no_grad()
def run_eval(step, net, seed=1234, max_anchor_batch=16):
    """Held-out on-policy rows, fixed anchors (full blocks) and noise (z_1 == scd.metrics.eval_offline's z).
    Student (net) vs AR target (fresh z), vs teacher (shared z), noise sensitivity, entropy / max-prob / soft-embedding
    norm of S, T, R, and held-out discriminator accuracy / logits."""
    gen = torch.Generator().manual_seed(seed)
    anchors = sample_anchors(held_rows, a.eval_anchors, gen, need_full_block=True)
    zgen = torch.Generator(device="cuda").manual_seed(seed + 1)
    zgen2 = torch.Generator(device="cuda").manual_seed(seed + 99)
    acc = {}

    def put(k, v):
        acc.setdefault(k, []).append(v)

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
            z2 = torch.randn(1, A * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen2)
            tgt = (an_[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
            lp = model.ar_head(hfin[0, tgt]).float()
            l1 = student_logits(z1, an_, cache, T, net)[0]
            l2 = student_logits(z2, an_, cache, T, net)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lt1 = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z1, an_, cache, T)[0]
                lt2 = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z2, an_, cache, T)[0]
            tv1 = tv_chunked(l1, lp).view(A, BLOCK)
            put("al", expected_al(tv1)); put("tv", tv1)
            put("tvd", tv_chunked(l1, lt1).view(A, BLOCK))
            put("top1", (l1.argmax(-1) == lt1.argmax(-1)).float().view(A, BLOCK))
            put("sens_s", tv_chunked(l1, l2).view(A, BLOCK)); put("sens_t", tv_chunked(lt1, lt2).view(A, BLOCK))
            Hs = {}
            for k, lg in (("S", l1), ("T", lt1), ("R", lp)):
                pr = lg.float().softmax(-1)
                e, mx = ent_maxp(probs=pr)
                Hs[k] = (pr @ E)[None]
                put(f"ent_{k}", e); put(f"maxp_{k}", mx); put(f"hnorm_{k}", Hs[k][0].norm(dim=-1))
                del pr
            valid = torch.ones(1, A, BLOCK, dtype=torch.bool, device="cuda")
            out = {k: disc(disc_feats(Hs[k], an_, cache, T, valid), valid) for k in Hs}
            for k in Hs:
                put(f"dT_{k}", out[k][0][0]); put(f"dR_{k}", out[k][1][0])
    c = {k: torch.cat([x.reshape(-1) if x.dim() <= 1 else x for x in v]) for k, v in acc.items()}
    r = {"step": step, "expected_al": c["al"].mean().item(), "tv_ar": c["tv"].mean().item(),
         "tv_ar_slot1_4": c["tv"][:, :4].mean().item(), "tv_diff": c["tvd"].mean().item(),
         "top1_diff": c["top1"].mean().item(), "sens_student": c["sens_s"].mean().item(),
         "sens_teacher": c["sens_t"].mean().item(), "tv_ar_by_pos": c["tv"].mean(0).tolist(),
         "n_blocks": c["al"].shape[0]}
    for k in "STR":
        r[f"ent_{k}"] = c[f"ent_{k}"].mean().item(); r[f"maxp_{k}"] = c[f"maxp_{k}"].mean().item()
        r[f"hnorm_{k}"] = c[f"hnorm_{k}"].mean().item()
        r[f"dT_logit_{k}"] = c[f"dT_{k}"].mean().item(); r[f"dR_logit_{k}"] = c[f"dR_{k}"].mean().item()
    r["heldD_acc_T"] = 0.5 * ((c["dT_T"] > 0).float().mean() + (c["dT_S"] < 0).float().mean()).item()
    r["heldD_acc_R"] = 0.5 * ((c["dR_R"] > 0).float().mean() + (c["dR_S"] < 0).float().mean()).item()
    return r


def do_eval(step):
    t0 = time.time()
    rec = {"step": step, "total_step": step + (init.get("step") or 0), "d_warm": state["d_warm"],
           **{f"ema/{k}": v for k, v in run_eval(step, ema).items()}}
    rec["eval_s"] = time.time() - t0
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items() if "by_pos" not in k}), flush=True)


def save(step):
    ck = {"student": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "disc": disc.state_dict(),
          "dopt": dopt.state_dict(), "state": state}
    torch.save(ck, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step % a.keep_every == 0 or step == a.steps:  # bf16 EMA, same format as data/cd5_tv_60k.pt
        torch.save({"ema": {k: v.to(torch.bfloat16) for k, v in ema.state_dict().items()},
                    "step": step + (init.get("step") or 0), "add_step": step, "layers": LAYERS, "lam": state["lam"]},
                   os.path.join(OUT, f"add-{step}.pt"))
        torch.save(disc.state_dict(), os.path.join(OUT, f"disc-{step}.pt"))


def global_batch(rng, key):
    """Full batch, identical on every rank. key = student step (>= 0) or a negative id for warmup/calibration."""
    batch = [train_rows[i] for i in rng.sample(range(len(train_rows)), a.bs)]
    g = torch.Generator().manual_seed(a.seed * 1000003 + key)
    anchors = torch.stack(sample_anchors(batch, a.anchors, g, need_full_block=False)).cuda()
    ids = pad_batch([r[0] for r in batch])
    lens = torch.tensor([r[0].numel() for r in batch], device="cuda")
    zg = torch.Generator(device="cuda").manual_seed(a.seed * 1000003 + key + 7)
    z = torch.randn(a.bs, a.anchors * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zg)
    return ids, lens, anchors, z


def local(batch):
    sl = slice(RANK * LB, (RANK + 1) * LB)
    return [x[sl] for x in batch]


def write(name, rec):
    if MAIN:
        with open(os.path.join(OUT, name), "a") as f:
            f.write(json.dumps({k: (v.item() if torch.is_tensor(v) else v) for k, v in rec.items()}) + "\n")


def mean_stats(d):
    v = torch.stack([x.float() for x in d.values()])
    if WORLD > 1:
        dist.all_reduce(v, op=dist.ReduceOp.AVG)
    return dict(zip(d.keys(), v.tolist()))


# ---------------------------------------------------------------- phases
def d_warmup():
    rng = random.Random(a.seed + 777)
    for _ in range(state["d_warm"]):
        rng.sample(range(len(train_rows)), a.bs)
    t_last = time.time()
    while state["d_warm"] < a.d_warmup:
        i = state["d_warm"]
        pb = prepare(*local(global_batch(rng, -(i + 1) * 101)), student_grad=False)
        with torch.no_grad():
            fT, fR, fS = [disc_feats(pb[k], pb["anchors"], pb["cache"], pb["T"], pb["valid"]) for k in ("HT", "HR", "HS")]
        st = d_update(fT, fR, fS, pb["valid"])
        state["d_warm"] += 1
        if state["d_warm"] % a.log_every == 0:
            m = mean_stats(st)
            dt = (time.time() - t_last) / a.log_every
            state["gpu_s"] += dt * a.log_every * WORLD
            write("dwarm.jsonl", {"d_step": state["d_warm"], **m, "step_time_s": dt, "gpu_h": state["gpu_s"] / 3600})
            if state["d_warm"] % 50 == 0:
                log(f"D warmup {state['d_warm']}: " + " ".join(f"{k} {v:.3f}" for k, v in m.items()))
            t_last = time.time()
        if MAIN and state["d_warm"] % 100 == 0:
            save(0)
        if WORLD > 1 and state["d_warm"] % 100 == 0:
            dist.barrier()


def calibrate():
    rng = random.Random(a.seed + 999)
    r_tv, r_gan, rows = [], [], []
    for i in range(a.calib_batches):
        pb = prepare(*local(global_batch(rng, -(i + 1) * 7919)), student_grad=True)
        fS = disc_feats(pb["HS"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
        gT, gR = disc(fS, pb["valid"])
        gtv, ggt, ggr = component_grads(pb["ltv"], -gT.mean(), -gR.mean())
        ngan = gnorm([x + y for x, y in zip(ggt, ggr)])
        rec = {"i": i, "gn_tv": gnorm(gtv).item(), "gn_gt": gnorm(ggt).item(), "gn_gr": gnorm(ggr).item(),
               "gn_gan": ngan.item(), "cos_tv_gt": gcos(gtv, ggt).item(), "cos_tv_gr": gcos(gtv, ggr).item(),
               "cos_gt_gr": gcos(ggt, ggr).item()}
        rows.append(rec); write("calib.jsonl", rec)
        r_tv.append(rec["gn_tv"]); r_gan.append(rec["gn_gan"])
        del gtv, ggt, ggr
    ratio = sorted(t / g for t, g in zip(r_tv, r_gan))[len(r_tv) // 2]
    lam = a.calib_target * ratio
    state["lam"], state["calib"] = lam, {"median_tv_over_gan": ratio, "target": a.calib_target,
                                         "mean_gn_tv": sum(r_tv) / len(r_tv), "mean_gn_gan": sum(r_gan) / len(r_gan)}
    log(f"calibrated lam_T = lam_R = {lam:.4e}  ({state['calib']})")
    if MAIN:
        json.dump({"lam_T": lam, "lam_R": lam, **state["calib"], "batches": rows}, open(os.path.join(OUT, "lambda.json"), "w"), indent=1)


def train_step(batch, step, diag):
    pb = prepare(*batch, student_grad=True)
    fS = disc_feats(pb["HS"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
    with torch.no_grad():
        fT = disc_feats(pb["HT"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
        fR = disc_feats(pb["HR"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
    td = time.time()
    dst = d_update(fT, fR, [f.detach() for f in fS], pb["valid"])
    del fT, fR
    gT, gR = disc(fS, pb["valid"])  # updated D, frozen; graph through the frozen backbone to H_S
    lgt, lgr = -gT.mean(), -gR.mean()
    lam = state["lam"]
    opt.zero_grad(set_to_none=True)
    dg = {}
    if diag:
        gtv, ggt, ggr = component_grads(pb["ltv"], lgt, lgr)
        for p_, x, y, w in zip(params, gtv, ggt, ggr):
            p_.grad = x + lam * (y + w)
        ngan = gnorm([x + y for x, y in zip(ggt, ggr)])
        dg = {"step": step, "gn_tv": gnorm(gtv).item(), "gn_gt": gnorm(ggt).item(), "gn_gr": gnorm(ggr).item(),
              "gn_gan_w": (lam * ngan).item(), "ratio_gan_tv": (lam * ngan / gnorm(gtv)).item(),
              "cos_tv_gt": gcos(gtv, ggt).item(), "cos_tv_gr": gcos(gtv, ggr).item(), "cos_gt_gr": gcos(ggt, ggr).item()}
        del gtv, ggt, ggr
    else:
        (pb["ltv"] + lam * (lgt + lgr)).backward()
        allreduce([p_.grad for p_ in params])
    gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
    opt.step()
    with torch.no_grad():
        for pe, ps in zip(ema.parameters(), student.parameters()):
            pe.lerp_(ps, 1 - a.ema)
        e, mx = ent_maxp(logits=pb["ls"].detach())
    st = {"L_TV": pb["ltv"].detach(), "L_GT": lgt.detach(), "L_GR": lgr.detach(),
          "L_G": (pb["ltv"] + lam * (lgt + lgr)).detach(), **dst, "gn_student": gn.float(), "top1": pb["top1"],
          "tv_slot1_4": pb["tv"][..., :4].mean().detach(), "ent_S": e.mean(), "maxp_S": mx.mean(),
          "hnorm_S": pb["HS"].detach().norm(dim=-1).mean(), "hnorm_T": pb["HT"].norm(dim=-1).mean(),
          "hnorm_R": pb["HR"].norm(dim=-1).mean()}
    return st, dg


if __name__ == "__main__":
    if MAIN and state["d_warm"] == 0 and state["step"] == 0:
        save(0)  # step-0 checkpoint (== CD5)
        do_eval(0)
    if WORLD > 1:
        dist.barrier()
    if state["d_warm"] < a.d_warmup:
        log(f"D warmup: {a.d_warmup} D-only updates (student frozen)")
        d_warmup()
        if MAIN:
            save(0)
            do_eval(0)  # held-out D accuracy after warmup
        if WORLD > 1:
            dist.barrier()
    if state["lam"] is None:
        calibrate()
        if MAIN:
            save(0)
        if WORLD > 1:
            dist.barrier()
    step = state["step"]
    rng = random.Random(a.seed)
    for _ in range(step):
        rng.sample(range(len(train_rows)), a.bs)
    agg, n_agg, t_last, start = None, 0, time.time(), step
    torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        diag = step % a.diag_every == 0
        st, dg = train_step(local(global_batch(rng, step)), step, diag)
        step += 1
        state["step"] = step
        if dg:
            write("diag.jsonl", dg)
        v = torch.stack([x.float() for x in st.values()])
        agg, n_agg = (v if agg is None else agg + v), n_agg + 1
        if step % a.log_every == 0:
            if WORLD > 1:
                dist.all_reduce(agg, op=dist.ReduceOp.AVG)
            m = dict(zip(st.keys(), (agg / n_agg).tolist()))
            dt = (time.time() - t_last) / n_agg
            state["gpu_s"] += dt * n_agg * WORLD
            rec = {"step": step, **m, "lam": state["lam"], "lr": lr_at(step - 1), "step_time_s": dt,
                   "gpu_h": state["gpu_s"] / 3600, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            write("train.jsonl", rec)
            if MAIN and step % (a.log_every * 10) == 0:
                log(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in rec.items()}))
            agg, n_agg, t_last = None, 0, time.time()
        if MAIN and (step % a.eval_every == 0 or step == a.steps):
            do_eval(step)
        if MAIN and (step % a.save_every == 0 or step == a.steps):
            save(step)
        if step % a.eval_every == 0 or step % a.save_every == 0:
            if WORLD > 1:
                dist.barrier()
            t_last = time.time()  # eval / save time excluded from throughput
        if a.max_steps_this_job and step - start >= a.max_steps_this_job:
            break
    if WORLD > 1:
        dist.destroy_process_group()
    log("done")
