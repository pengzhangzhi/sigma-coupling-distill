"""Pure DMAD adversarial fine-tuning of CD5 (Stage 2 on top of coupling distillation; no TV in the generator loss).

Generator:      L_G = -lam_T * mean h_T(D(H_S)) - lam_R * mean h_R(D(H_S))        (lam_T = lam_R = 0.005)
Discriminator:  L_D = BCE(h_T(D(H_T)),1) + BCE(h_T(D(H_S)),0) + BCE(h_R(D(H_R)),1) + BCE(h_R(D(H_S)),0)
Same soft embeddings, clean-endpoint frozen-Sigma discriminator backbone, masking, pooling and two heads as
train_dmad.py (imported from there). Fresh heads, no D warmup. DMAD order: G step on the current D, then D step on
the same (detached) student outputs. AdamW betas (0, 0.99), wd 0.01, clip 10, 500-step linear warmup then constant,
G lr 2e-6, D lr 2e-5. TV / AR TV etc. are eval-only diagnostics. A frozen copy of the TV+GAN run's discriminator
(--ref_disc) scores held-out student outputs as a fixed reference.

  torchrun --nproc_per_node 4 dmad_tv/train_pure.py --run cd5-dmad-pure --ref_disc runs/cd5-dmad/disc-70000.pt
"""
import json
import os
import random
import shutil
import sys
import time

import torch

# reuse every model / data / discriminator piece of the TV+GAN script; its argparse sees our extra flags, so strip them
_extra = ["--ref_disc", "--lam_t", "--lam_r", "--g_warmup", "--save_steps"]
_argv, _mine, i = [sys.argv[0]], {}, 1
while i < len(sys.argv):
    if sys.argv[i] in _extra:
        _mine[sys.argv[i][2:]] = sys.argv[i + 1]; i += 2
    else:
        _argv.append(sys.argv[i]); i += 1
sys.argv = _argv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dmad as m  # noqa: E402

a = m.a
REF = _mine.get("ref_disc", os.path.join(os.environ.get("SCD_RUNS", "runs"), "cd5-dmad", "disc-70000.pt"))
LAM_T, LAM_R = float(_mine.get("lam_t", 0.005)), float(_mine.get("lam_r", 0.005))
WARM = int(_mine.get("g_warmup", 500))
SAVE_STEPS = {int(x) for x in _mine.get("save_steps", "2000,4000,5000,6000,8000,10000").split(",")}
BETAS, WD, CLIP = (0.0, 0.99), 0.01, 10.0
MAIN, WORLD = m.MAIN, m.WORLD
OUT = m.OUT

# fresh optimizers with the DMAD recipe (m built its own; replace them). Student / EMA already = CD5 EMA weights.
torch.manual_seed(a.seed + 4242)  # fresh heads, identical on all ranks
m.disc = m.Disc().cuda()
disc = m.disc
dparams = list(disc.parameters())
m.dparams = dparams
params = m.params
opt = torch.optim.AdamW(params, lr=a.lr, betas=BETAS, weight_decay=WD)
dopt = torch.optim.AdamW(dparams, lr=a.d_lr, betas=BETAS, weight_decay=WD)
m.dopt = dopt
ref = m.Disc().cuda()
if MAIN and not os.path.exists(os.path.join(OUT, "ref_disc.pt")):
    shutil.copy(REF, os.path.join(OUT, "ref_disc.pt"))
if WORLD > 1:
    m.dist.barrier()
ref.load_state_dict(torch.load(os.path.join(OUT, "ref_disc.pt"), map_location="cuda", weights_only=True))
ref.requires_grad_(False)

state = {"step": 0, "gpu_s": 0.0}
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=False)
    m.student.load_state_dict(ck["student"]); m.ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    disc.load_state_dict(ck["disc"]); dopt.load_state_dict(ck["dopt"]); state.update(ck["state"])
    m.log(f"resumed: {state}")
m.log(f"pure DMAD: lam_T {LAM_T} lam_R {LAM_R} | G lr {a.lr} D lr {a.d_lr} | betas {BETAS} wd {WD} clip {CLIP} | "
      f"warmup {WARM} then constant | ref D {REF} | steps {a.steps}")


def lr_scale(s):
    return min(1.0, (s + 1) / WARM)


def g_step(pb, fS, diag):
    """Generator update through the current (frozen) D. Returns stats, diag dict."""
    disc.requires_grad_(False)
    gT, gR = disc(fS, pb["valid"])
    lgt, lgr = -gT.mean(), -gR.mean()
    opt.zero_grad(set_to_none=True)
    dg = {}
    if diag:  # separate gradients of the two adversarial objectives (global batch)
        g1 = torch.autograd.grad(lgt, params, retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(lgr, params, allow_unused=True)
        g1 = [torch.zeros_like(p) if x is None else x for p, x in zip(params, g1)]
        g2 = [torch.zeros_like(p) if x is None else x for p, x in zip(params, g2)]
        m.allreduce(g1); m.allreduce(g2)
        for p, x, y in zip(params, g1, g2):
            p.grad = LAM_T * x + LAM_R * y
        dg = {"gn_gt_raw": m.gnorm(g1).item(), "gn_gr_raw": m.gnorm(g2).item(), "cos_gt_gr": m.gcos(g1, g2).item()}
        del g1, g2
    else:
        (LAM_T * lgt + LAM_R * lgr).backward()
        m.allreduce([p.grad for p in params])
    gn = torch.nn.utils.clip_grad_norm_(params, CLIP)
    opt.step()
    with torch.no_grad():
        for pe, ps in zip(m.ema.parameters(), m.student.parameters()):
            pe.lerp_(ps, 1 - a.ema)
    return {"L_GT": lgt.detach(), "L_GR": lgr.detach(), "L_G": (LAM_T * lgt + LAM_R * lgr).detach(),
            "gnG_pre": gn.float(), "gnG_post": torch.clamp(gn.float(), max=CLIP)}, dg


def d_step(fT, fR, fS_det, valid):
    disc.requires_grad_(True)
    dopt.zero_grad(set_to_none=True)
    tT, rT = disc(fT, valid)
    tR, rR = disc(fR, valid)
    tS, rS = disc(fS_det, valid)
    ldt, ldr = m.bce(tT, 1) + m.bce(tS, 0), m.bce(rR, 1) + m.bce(rS, 0)
    (ldt + ldr).backward()
    m.allreduce([p.grad for p in dparams])
    gn = torch.nn.utils.clip_grad_norm_(dparams, CLIP)
    dopt.step()
    disc.requires_grad_(False)
    with torch.no_grad():
        return {"LD_T": ldt.detach(), "LD_R": ldr.detach(),
                "accD_T": 0.5 * ((tT > 0).float().mean() + (tS < 0).float().mean()),
                "accD_R": 0.5 * ((rR > 0).float().mean() + (rS < 0).float().mean()),
                "dT_on_T": tT.mean(), "dT_on_S": tS.mean(), "dT_on_R": tR.mean(),
                "dR_on_R": rR.mean(), "dR_on_S": rS.mean(), "dR_on_T": rT.mean(),
                "gnD_pre": gn.float(), "gnD_post": torch.clamp(gn.float(), max=CLIP)}


def train_step(batch, step, diag):
    pb = m.prepare(*batch, student_grad=True)  # computes the (eval-only) train-batch TV under the same graph; not in loss
    fS = m.disc_feats(pb["HS"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
    with torch.no_grad():
        fT = m.disc_feats(pb["HT"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
        fR = m.disc_feats(pb["HR"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
    gst, dg = g_step(pb, fS, diag)  # DMAD order: generator first
    dst = d_step(fT, fR, [f.detach() for f in fS], pb["valid"])
    with torch.no_grad():
        e, mx = m.ent_maxp(logits=pb["ls"].detach())
    st = {**gst, **dst, "tv_teacher_batch": pb["ltv"].detach(), "top1": pb["top1"], "ent_S": e.mean(), "maxp_S": mx.mean()}
    return st, dg


# ---------------------------------------------------------------- held-out eval (adds ref-D scores, H distances, D acc)
@torch.no_grad()
def run_eval(step, net, seed=1234, max_anchor_batch=16):
    base = m.run_eval(step, net, seed, max_anchor_batch)  # TVs, expected AL, top1, sensitivity, entropy, current-D
    gen = torch.Generator().manual_seed(seed)
    anchors = m.sample_anchors(m.held_rows, a.eval_anchors, gen, need_full_block=True)
    zgen = torch.Generator(device="cuda").manual_seed(seed + 1)  # same z_1 stream as m.run_eval
    acc = {}
    for (ids, _), an in zip(m.held_rows, anchors):
        if an is None:
            continue
        seq = ids[None].cuda()
        T = seq.shape[1]
        cache, hfin = m.clean_pass(m.model, seq)
        for s in range(0, an.numel(), max_anchor_batch):
            an_ = an[s:s + max_anchor_batch][None].cuda()
            A = an_.shape[1]
            z1 = torch.randn(1, A * m.BLOCK, m.ED, device="cuda", dtype=torch.float64, generator=zgen)
            tgt = (an_[0, :, None] + torch.arange(m.BLOCK, device="cuda") - 1).reshape(-1)
            H = {"S": m.student_logits(z1, an_, cache, T, net)[0].float().softmax(-1) @ m.E,
                 "R": m.model.ar_head(hfin[0, tgt]).float().softmax(-1) @ m.E}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                H["T"] = m.draft_logits(m.model, m.dc, m.model.encoder.layers, m.model.encoder.norm, z1, an_, cache, T)[0].float().softmax(-1) @ m.E
            acc.setdefault("dist_ST", []).append((H["S"] - H["T"]).norm(dim=-1))
            acc.setdefault("dist_SR", []).append((H["S"] - H["R"]).norm(dim=-1))
            valid = torch.ones(1, A, m.BLOCK, dtype=torch.bool, device="cuda")
            for k in "STR":
                f = m.disc_feats(H[k][None], an_, cache, T, valid)
                rt, rr = ref(f, valid)
                acc.setdefault(f"refT_{k}", []).append(rt[0]); acc.setdefault(f"refR_{k}", []).append(rr[0])
    c = {k: torch.cat(v) for k, v in acc.items()}
    for k in "STR":
        base[f"refD_T_logit_{k}"] = c[f"refT_{k}"].mean().item()
        base[f"refD_R_logit_{k}"] = c[f"refR_{k}"].mean().item()
    base["refD_T_fooled_S"] = (c["refT_S"] > 0).float().mean().item()  # fraction of student blocks ref D calls "teacher"
    base["refD_R_fooled_S"] = (c["refR_S"] > 0).float().mean().item()
    base["hdist_S_T"] = c["dist_ST"].mean().item()
    base["hdist_S_R"] = c["dist_SR"].mean().item()
    return base


def do_eval(step):
    t0 = time.time()
    rec = {"step": step, **{f"ema/{k}": v for k, v in run_eval(step, m.ema).items()}}
    rec["eval_s"] = time.time() - t0
    if MAIN:
        with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items() if "by_pos" not in k}), flush=True)


def save(step):
    ck = {"student": m.student.state_dict(), "ema": m.ema.state_dict(), "opt": opt.state_dict(), "disc": disc.state_dict(),
          "dopt": dopt.state_dict(), "state": state}
    torch.save(ck, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step in SAVE_STEPS or step == 0:
        torch.save({"ema": {k: v.to(torch.bfloat16) for k, v in m.ema.state_dict().items()}, "step": step + 60000,
                    "add_step": step, "layers": m.LAYERS, "lam": [LAM_T, LAM_R]}, os.path.join(OUT, f"add-{step}.pt"))
        torch.save(disc.state_dict(), os.path.join(OUT, f"disc-{step}.pt"))


if __name__ == "__main__":
    step = state["step"]
    if MAIN and step == 0 and not os.path.exists(os.path.join(OUT, "eval.jsonl")):
        save(0)
        do_eval(0)  # = original CD5 under the reference D (current D = fresh heads)
    if WORLD > 1:
        m.dist.barrier()
    rng = random.Random(a.seed)
    for _ in range(step):
        rng.sample(range(len(m.train_rows)), a.bs)
    agg, n_agg, t_last, start = None, 0, time.time(), step
    torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        sc = lr_scale(step)
        for pg in opt.param_groups:
            pg["lr"] = a.lr * sc
        for pg in dopt.param_groups:
            pg["lr"] = a.d_lr * sc
        diag = step % a.diag_every == 0
        st, dg = train_step(m.local(m.global_batch(rng, step)), step, diag)
        step += 1
        state["step"] = step
        if dg:
            m.write("diag.jsonl", {"step": step, **dg})
        v = torch.stack([x.float() for x in st.values()])
        agg, n_agg = (v if agg is None else agg + v), n_agg + 1
        if step % a.log_every == 0:
            if WORLD > 1:
                m.dist.all_reduce(agg, op=m.dist.ReduceOp.AVG)
            mm = dict(zip(st.keys(), (agg / n_agg).tolist()))
            dt = (time.time() - t_last) / n_agg
            state["gpu_s"] += dt * n_agg * WORLD
            rec = {"step": step, **mm, "lr_G": opt.param_groups[0]["lr"], "lr_D": dopt.param_groups[0]["lr"],
                   "step_time_s": dt, "gpu_h": state["gpu_s"] / 3600,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            m.write("train.jsonl", rec)
            if MAIN and step % (a.log_every * 10) == 0:
                m.log(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in rec.items()}))
            agg, n_agg, t_last = None, 0, time.time()
        if MAIN and (step % a.eval_every == 0 or step == a.steps):
            do_eval(step)
        if MAIN and (step % a.save_every == 0 or step in SAVE_STEPS or step == a.steps):
            save(step)
        if step % a.eval_every == 0 or step % a.save_every == 0 or step in SAVE_STEPS:
            if WORLD > 1:
                m.dist.barrier()
            t_last = time.time()
        if a.max_steps_this_job and step - start >= a.max_steps_this_job:
            break
    if WORLD > 1:
        m.dist.destroy_process_group()
    m.log("done")
