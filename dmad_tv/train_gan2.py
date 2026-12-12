"""DMAD-on-CD5, configurable (debugging / iteration runs). Builds on train_dmad.py (imported: Sigma, student, data,
discriminator backbone, pooling, heads) and adds the pieces of the official DMAD recipe our first runs lacked:

  --noise_tmax f   critic inputs are noised with Sigma's own forward process at t ~ U[0, f) (gamma linear in t from
                   gamma_0 to gamma_1, Sigma's log-SNR schedule): z = alpha_t * x + sigma_t * eps, Sigma's input scaling,
                   time embedding of gamma_t. One t per block index shared by T/R/S in the D step (DMAD); fresh t in the
                   G step. f = 0 -> clean endpoint (previous runs).
  --sn 1           frozen-gain spectral norm on every trainable D linear (W -> s0 W / sigma_max(W), s0 = init sigma).
  --input soft     H = p @ E for all three sources (previous runs; R = teacher-forced AR conditionals)
  --input sample   H = E[token]: R = the real on-policy continuation tokens (samples of p_AR), T = tokens sampled from
                   the teacher draft q_T(.|z), S = tokens sampled from q_S(.|z) with a straight-through gradient
                   (H_S = E[d] + p_S@E - sg(p_S@E)).
  --tv_w w         coupling TV weight in the generator loss (0 = pure DMAD).
  --gap_route 1    DMAD gap routing of the teacher term over 10 noise bands (needs noise).
Recipe defaults = DMAD frozen critic: AdamW (0, 0.99) wd 0.01, clip 10, 500-step warmup then constant, G then D.
Held-out eval adds mc_al (draft-conditioned MC acceptance, dmad_tv/mcal.py), the best offline proxy for real AL.
"""
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

_extra = {"--lam_t": "0.005", "--lam_r": "0.005", "--g_warmup": "500", "--save_steps": "2000,5000,10000",
          "--noise_tmax": "0", "--sn": "0", "--input": "soft", "--tv_w": "0", "--gap_route": "0", "--gap_tau": "0.5",
          "--mcal_rows": "0", "--critic": "diff", "--oracle_k": "2"}
_argv, _mine, i = [sys.argv[0]], {}, 1
while i < len(sys.argv):
    if sys.argv[i] in _extra:
        _mine[sys.argv[i][2:]] = sys.argv[i + 1]; i += 2
    else:
        _argv.append(sys.argv[i]); i += 1
sys.argv = _argv
cfg = {k[2:]: _mine.get(k[2:], v) for k, v in _extra.items()}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dmad as m  # noqa: E402
from mcal import mc_al  # noqa: E402

a = m.a
LAM_T, LAM_R, WARM = float(cfg["lam_t"]), float(cfg["lam_r"]), int(cfg["g_warmup"])
SAVE_STEPS = {int(x) for x in cfg["save_steps"].split(",")}
TMAX, SN, INPUT, TV_W = float(cfg["noise_tmax"]), int(cfg["sn"]), cfg["input"], float(cfg["tv_w"])
GAP, GAP_TAU = int(cfg["gap_route"]), float(cfg["gap_tau"])
CRITIC = cfg["critic"]  # diff: Sigma diffusion path (16-d E, gamma-conditioned); ar: Sigma AR path (3072-d token emb, causal)
# oracle (diagnostic, not a GAN): no learned D; the generator term is the exact verifier acceptance of the student's
# sampled block, i.e. -E_{d~q_S}[AL(d)] (REINFORCE with per-slot reward-to-go + leave-one-out baseline over K draws,
# plus the pathwise term through q in a_i = min(1, p_AR/q)). LAM_T = its weight, K = --oracle_k.
assert CRITIC in ("diff", "ar", "oracle") and not (CRITIC == "ar" and TMAX > 0)
ORACLE_K = int(cfg["oracle_k"])
BETAS, WD, CLIP = (0.0, 0.99), 0.01, 10.0
MAIN, WORLD, OUT = m.MAIN, m.WORLD, m.OUT
BLOCK, ED = m.BLOCK, m.ED
G0, G1 = m.G0.reshape(()), m.dc.gamma.reshape(())
assert INPUT in ("soft", "sample") and not (GAP and TMAX == 0)


class ScaledSN(nn.Module):
    """W -> gain * W / sigma_max(W); gain frozen at the initial sigma_max (layer unchanged at init). One power
    iteration per training-mode forward (DMAD's _ScaledSN, for 2-d Linear weights)."""

    def __init__(self, w):
        super().__init__()
        w = w.detach()
        u, v = torch.randn(w.shape[0], device=w.device), torch.randn(w.shape[1], device=w.device)
        for _ in range(200):
            v = F.normalize(w.t() @ u, dim=0); u = F.normalize(w @ v, dim=0)
        self.register_buffer("u", u.clone()); self.register_buffer("v", v.clone())
        self.register_buffer("gain", (u @ (w @ v)).clone())

    def forward(self, w):
        if self.training:
            with torch.no_grad():
                self.v.copy_(F.normalize(w.t() @ self.u, dim=0)); self.u.copy_(F.normalize(w @ self.v, dim=0))
        u, v = self.u.clone(), self.v.clone()
        return w * (self.gain / (u @ (w @ v)).clamp(min=1e-12))


torch.manual_seed(a.seed + 4242)  # identical fresh D (and SN vectors) on all ranks
disc = m.Disc().cuda()
if SN:
    for mod in disc.modules():
        if isinstance(mod, nn.Linear):
            parametrize.register_parametrization(mod, "weight", ScaledSN(mod.weight))
m.disc = disc
dparams = [p for p in disc.parameters() if p.requires_grad]
params = m.params
opt = torch.optim.AdamW(params, lr=a.lr, betas=BETAS, weight_decay=WD)
dopt = torch.optim.AdamW(dparams, lr=a.d_lr, betas=BETAS, weight_decay=WD)
gap_ema = torch.zeros(10, device="cuda"); gap_ready = torch.zeros(10, device="cuda")

state = {"step": 0, "gpu_s": 0.0}
latest = os.path.join(OUT, "latest.pt")
if os.path.exists(latest):
    ck = torch.load(latest, map_location="cuda", weights_only=False)
    m.student.load_state_dict(ck["student"]); m.ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    disc.load_state_dict(ck["disc"]); dopt.load_state_dict(ck["dopt"]); state.update(ck["state"])
    gap_ema.copy_(ck["gap_ema"]); gap_ready.copy_(ck["gap_ready"])
    m.log(f"resumed: {state}")
m.log(f"gan2 cfg {cfg} | G lr {a.lr} D lr {a.d_lr} | steps {a.steps} | gamma_0 {G0.item():.3f} gamma_1 {G1.item():.3f}")
if MAIN:
    json.dump({**cfg, "lr": a.lr, "d_lr": a.d_lr, "steps": a.steps, "bs": a.bs}, open(os.path.join(OUT, "cfg.json"), "w"))


# ---------------------------------------------------------------- critic inputs
def sample_t(B, A):
    return torch.rand(B, A, device="cuda") * TMAX if TMAX > 0 else None


def disc_inputs(H, t):
    """H [B,Q,16], t [B,A] or None (clean endpoint gamma_0). Sigma forward process + Sigma's input map."""
    B, Q, _ = H.shape
    with torch.autocast("cuda", enabled=False):
        if t is None:
            g = G0.expand(B, Q).double()
        else:
            g = (G0 + t.double() * (G1 - G0)).repeat_interleave(BLOCK, dim=1)
        a2, s2 = torch.sigmoid(-g), torch.sigmoid(g)
        z = a2.sqrt().unsqueeze(-1).float() * H.float()
        if t is not None:
            z = z + s2.sqrt().unsqueeze(-1).float() * torch.randn_like(z)
        x_in = z / (a2 / ED + s2).sqrt().unsqueeze(-1).float()
        h = F.linear(x_in, m.model.replaid_input_linear.weight.float())
        h = h + F.linear(m.remote_module(m.model)._gamma_embed(g.float(), 64), m.model.replaid_gamma_linear.weight.float())
        return h.to(torch.bfloat16)


def feats(H, pb, t):
    mask = m.packed_mask(pb["anchors"], pb["T"]).clone()
    mask[..., pb["T"]:] &= pb["valid"].reshape(pb["valid"].shape[0], 1, 1, -1)
    if CRITIC == "ar":  # verifier semantics: slot i sees the clean prefix and block slots <= i
        Q = H.shape[1]
        mask[..., pb["T"]:] &= torch.ones(Q, Q, dtype=torch.bool, device=H.device).tril()
        inp = H.to(torch.bfloat16)
    else:
        inp = disc_inputs(H, t)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, hs = m.run_layers(m.model, m.model.encoder.layers[:m.DLAYERS[-1] + 1], inp,
                             m.packed_positions(pb["anchors"]), mask, pb["cache"])
    return [hs[i] for i in m.DLAYERS]


def prepare(ids, lens, anchors, z):
    B, T = ids.shape
    A = anchors.shape[1]
    E = m.E if CRITIC == "diff" else m.model.encoder.embed_tokens.weight  # [V,16] fp32 | [V,3072] bf16
    with torch.no_grad():
        cache, hfin = m.clean_pass(m.model, ids)
        lt = m.draft_logits(m.model, m.dc, m.model.encoder.layers, m.model.encoder.norm, z, anchors, cache, T)
        pt = lt.softmax(-1)
        valid = m.valid_mask(anchors, lens)
        pos = m.packed_positions(anchors)
        if INPUT == "soft":
            HT = pt.to(E.dtype) @ E
            pos_ = (pos - 1).clamp(max=T - 1)
            HR = m.model.ar_head(hfin.gather(1, pos_[..., None].expand(-1, -1, hfin.shape[-1]))).float().softmax(-1).to(E.dtype) @ E
        else:
            HT = E[torch.multinomial(pt.view(-1, pt.shape[-1]), 1)[:, 0]].view(B, -1, E.shape[1])
            HR = E[ids.gather(1, pos.clamp(max=T - 1))]
    ls = m.student_logits(z, anchors, cache, T)
    ps = ls.softmax(-1)
    ltv, tv = m.coupling_tv(ps, pt, B, A)
    Hsoft = ps.to(E.dtype) @ E
    if INPUT == "soft":
        HS = Hsoft
    else:
        with torch.no_grad():
            d = torch.multinomial(ps.detach().view(-1, ps.shape[-1]), 1)[:, 0]
        HS = E[d].view(B, -1, E.shape[1]) + Hsoft - Hsoft.detach()  # straight-through
    with torch.no_grad():
        top1 = (ls.argmax(-1) == lt.argmax(-1)).float().mean()
        e, mx = m.ent_maxp(probs=ps.detach())
    return dict(B=B, T=T, A=A, anchors=anchors, cache=cache, hfin=hfin, ps=ps, HT=HT, HR=HR, HS=HS, valid=valid, ltv=ltv, tv=tv,
                top1=top1, ent=e.mean(), maxp=mx.mean())


@torch.no_grad()
def verify_logp(d, pb):
    """log p_AR(d_i | prefix, d_<i) for packed drafts d [B, A*32] (Sigma teacher-forced on [prefix, d], causal)."""
    B, T, anchors = pb["B"], pb["T"], pb["anchors"]
    Q = d.shape[1]
    mask = m.packed_mask(anchors, T).clone()
    mask[..., T:] &= pb["valid"].reshape(B, 1, 1, -1) & torch.ones(Q, Q, dtype=torch.bool, device=d.device).tril()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, _ = m.run_layers(m.model, m.model.encoder.layers, m.model.encoder.embed_tokens(d),
                            m.packed_positions(anchors), mask, pb["cache"])
        h = m.model.encoder.norm(h).view(B, -1, BLOCK, h.shape[-1])
        h0 = pb["hfin"].gather(1, (anchors - 1)[..., None].expand(-1, -1, h.shape[-1]))  # predicts slot 0
        hh = torch.cat([h0[:, :, None], h[:, :, :-1]], 2).reshape(B, Q, -1)
    out = torch.empty(B, Q, device=d.device)
    for b in range(B):
        lg = m.model.ar_head(hh[b]).float()
        out[b] = lg.gather(1, d[b, :, None])[:, 0] - lg.logsumexp(-1)
    return out


def oracle_loss(pb):
    """-(E_q[AL]) surrogate. Returns (loss, mean AL of the sampled drafts)."""
    B, A = pb["B"], pb["A"]
    ps = pb["ps"].view(B, A * BLOCK, -1)
    valid = pb["valid"].view(B, A, BLOCK).float()
    Rs, lq_all, rpath = [], [], []
    for _ in range(ORACLE_K):
        with torch.no_grad():
            d = torch.multinomial(ps.detach().view(-1, ps.shape[-1]).float(), 1)[:, 0].view(B, -1)
        lp = verify_logp(d, pb).view(B, A, BLOCK)
        q = ps.gather(2, d[..., None])[..., 0].float().view(B, A, BLOCK)
        acc = (lp.exp() / q).clamp(max=1) * valid  # pathwise in q
        cp = torch.cumprod(acc, 2)
        rtg = cp.detach().flip(2).cumsum(2).flip(2)  # reward-to-go: sum_{k>=j} prod_{i<=k} a_i (d_j affects k>=j)
        Rs.append(rtg); lq_all.append(q.clamp(min=1e-30).log()); rpath.append(1 + cp.sum(2))
    Rs = torch.stack(Rs)  # [K,B,A,32]
    base = (Rs.sum(0, keepdim=True) - Rs) / max(ORACLE_K - 1, 1) if ORACLE_K > 1 else Rs.mean()
    adv = (Rs - base)
    vs = valid.sum().clamp(min=1)
    score = -sum((adv[k] * lq_all[k] * valid).sum() for k in range(ORACLE_K)) / (ORACLE_K * vs / BLOCK)
    path = -sum(r.mean() for r in rpath) / ORACLE_K
    return score + path, torch.stack([r.detach().mean() for r in rpath]).mean()


def teacher_weight(t):
    if not GAP or gap_ready.sum() < 5:
        return None
    center = gap_ema[gap_ready > 0].median()
    band = (t / TMAX * 10).long().clamp(0, 9)
    return torch.sigmoid((center - gap_ema[band]) / GAP_TAU)


def train_step(batch, diag):
    pb = prepare(*batch)
    B, A = pb["B"], pb["A"]
    # ---- generator (DMAD order: G first, on the current D)
    disc.requires_grad_(False)
    if CRITIC == "oracle":
        lgt, al_s = oracle_loss(pb)
        lgr = 0 * lgt
    else:
        tG = sample_t(B, A)
        gT, gR = disc(feats(pb["HS"], pb, tG), pb["valid"])
        w = teacher_weight(tG) if tG is not None else None
        lgt = -gT.mean() if w is None else -(gT * w).sum() / w.sum().clamp(min=1.0)
        lgr = -gR.mean()
    loss = TV_W * pb["ltv"] + LAM_T * lgt + LAM_R * lgr
    opt.zero_grad(set_to_none=True)
    dg = {}
    if diag:
        gs = []
        snr = []
        for j, L in enumerate([pb["ltv"], lgt, lgr]):
            g = torch.autograd.grad(L, params, retain_graph=j < 2, allow_unused=True)
            g = [torch.zeros_like(p) if x is None else x for p, x in zip(params, g)]
            loc = torch.stack([sum((x.float() ** 2).sum() for x in g)])
            if WORLD > 1:
                m.dist.all_reduce(loc, op=m.dist.ReduceOp.AVG)
            m.allreduce(g); gs.append(g)
            glob_ = m.gnorm(g) ** 2  # E[cos(g_rank_i, g_rank_j)] = (n*|g_avg|^2 - mean|g_i|^2) / ((n-1) mean|g_i|^2)
            snr.append(((WORLD * glob_ - loc[0]) / ((WORLD - 1) * loc[0])).item() if WORLD > 1 else float("nan"))
        for p, x, y, z_ in zip(params, *gs):
            p.grad = TV_W * x + LAM_T * y + LAM_R * z_
        gan = [LAM_T * y + LAM_R * z_ for y, z_ in zip(gs[1], gs[2])]
        dg = {"gn_tv": m.gnorm(gs[0]).item(), "gn_gt_raw": m.gnorm(gs[1]).item(), "gn_gr_raw": m.gnorm(gs[2]).item(),
              "gn_gan_w": m.gnorm(gan).item(), "cos_gt_gr": m.gcos(gs[1], gs[2]).item(),
              "cos_tv_gan": m.gcos(gs[0], gan).item(), "xbatch_cos_tv": snr[0], "xbatch_cos_gt": snr[1],
              "xbatch_cos_gr": snr[2]}
        del gs, gan
    else:
        loss.backward()
        m.allreduce([p.grad for p in params])
    gn = torch.nn.utils.clip_grad_norm_(params, CLIP)
    opt.step()
    with torch.no_grad():
        for pe, ps_ in zip(m.ema.parameters(), m.student.parameters()):
            pe.lerp_(ps_, 1 - a.ema)
    if CRITIC == "oracle":
        z0 = torch.zeros((), device="cuda")
        st = {"L_TV": pb["ltv"].detach(), "L_GT": lgt.detach(), "L_GR": al_s, "L_G": loss.detach(), "LD_T": z0,
              "LD_R": z0, "accD_T": z0, "accD_R": z0, "gnG_pre": gn.float(), "top1": pb["top1"], "ent_S": pb["ent"],
              "maxp_S": pb["maxp"]}
        return st, dg
    # ---- discriminator (same student outputs, detached; one t per block index shared by T/R/S)
    disc.requires_grad_(True)
    tD = sample_t(B, A)
    with torch.no_grad():
        fT, fR, fS = (feats(pb[k].detach(), pb, tD) for k in ("HT", "HR", "HS"))
    dopt.zero_grad(set_to_none=True)
    tT, rT = disc(fT, pb["valid"]); tR, rR = disc(fR, pb["valid"]); tS, rS = disc(fS, pb["valid"])
    ldt, ldr = m.bce(tT, 1) + m.bce(tS, 0), m.bce(rR, 1) + m.bce(rS, 0)
    (ldt + ldr).backward()
    m.allreduce([p.grad for p in dparams])
    dgn = torch.nn.utils.clip_grad_norm_(dparams, CLIP)
    dopt.step()
    disc.requires_grad_(False)
    if GAP and tD is not None:
        with torch.no_grad():
            band = (tD / TMAX * 10).long().clamp(0, 9).reshape(-1)
            s = torch.zeros(4, 10, device="cuda")
            s[0].scatter_add_(0, band, rR.reshape(-1).float()); s[1].scatter_add_(0, band, torch.ones_like(band, dtype=torch.float))
            s[2].scatter_add_(0, band, rT.reshape(-1).float()); s[3] = s[1]
            if WORLD > 1:
                m.dist.all_reduce(s)
            ok = s[1] > 0
            now = s[0] / s[1].clamp(min=1) - s[2] / s[3].clamp(min=1)
            gap_ema.copy_(torch.where(ok & (gap_ready > 0), 0.99 * gap_ema + 0.01 * now, torch.where(ok, now, gap_ema)))
            gap_ready.copy_(torch.where(ok, torch.ones_like(gap_ready), gap_ready))
    with torch.no_grad():
        st = {"L_TV": pb["ltv"].detach(), "L_GT": lgt.detach(), "L_GR": lgr.detach(), "L_G": loss.detach(),
              "LD_T": ldt.detach(), "LD_R": ldr.detach(),
              "accD_T": 0.5 * ((tT > 0).float().mean() + (tS < 0).float().mean()),
              "accD_R": 0.5 * ((rR > 0).float().mean() + (rS < 0).float().mean()),
              "dT_T": tT.mean(), "dT_S": tS.mean(), "dT_R": tR.mean(), "dR_R": rR.mean(), "dR_S": rS.mean(),
              "dR_T": rT.mean(), "gnG_pre": gn.float(), "gnD_pre": dgn.float(), "top1": pb["top1"], "ent_S": pb["ent"],
              "maxp_S": pb["maxp"]}
    return st, dg


# ---------------------------------------------------------------- eval
@torch.no_grad()
def held_d_acc(n_rows=30, seed=4321):
    """Held-out D accuracy under the training input distribution (noise / sample mode), first n_rows rows."""
    rows = m.held_rows[:n_rows]
    gen = torch.Generator().manual_seed(seed)
    an_all = m.sample_anchors(rows, 16, gen, need_full_block=True)
    torch.manual_seed(seed)
    out = {k: [] for k in ("tT", "tS", "rR", "rS")}
    for (ids, plen), an in zip(rows, an_all):
        if an is None:
            continue
        ids_ = ids[None].cuda()
        lens = torch.tensor([ids.numel()], device="cuda")
        z = torch.randn(1, an.numel() * BLOCK, ED, device="cuda", dtype=torch.float64)
        pb = prepare(ids_, lens, an[None].cuda(), z)
        t = sample_t(1, an.numel())
        fT, fR, fS = (feats(pb[k], pb, t) for k in ("HT", "HR", "HS"))
        tT, _ = disc(fT, pb["valid"]); _, rR = disc(fR, pb["valid"]); tS, rS = disc(fS, pb["valid"])
        out["tT"].append(tT); out["tS"].append(tS); out["rR"].append(rR); out["rS"].append(rS)
    c = {k: torch.cat([x.reshape(-1) for x in v]) for k, v in out.items()}
    return {"heldD_T": 0.5 * ((c["tT"] > 0).float().mean() + (c["tS"] < 0).float().mean()).item(),
            "heldD_R": 0.5 * ((c["rR"] > 0).float().mean() + (c["rS"] < 0).float().mean()).item(),
            "heldD_dT_S": c["tS"].mean().item(), "heldD_dR_S": c["rS"].mean().item()}


def do_eval(step):
    t0 = time.time()
    disc.eval()
    rec = {"step": step, **{f"ema/{k}": v for k, v in m.run_eval(step, m.ema).items()}}
    rows = m.held_rows[:int(cfg["mcal_rows"])] if int(cfg["mcal_rows"]) else m.held_rows
    rec.update({f"ema/{k}": v for k, v in mc_al(m.model, m.dc, rows, m.ema.layers, m.ema.norm).items()})
    if CRITIC != "oracle":
        rec.update({f"ema/{k}": v for k, v in held_d_acc().items()})
    disc.train()
    rec["eval_s"] = time.time() - t0
    with open(os.path.join(OUT, "eval.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    keys = ("expected_al", "mc_al", "tv_ar", "tv_diff", "top1_diff", "sens_student", "ent_S", "heldD_T", "heldD_R")
    print(json.dumps({"step": step, **{k: round(rec[f"ema/{k}"], 4) for k in keys if f"ema/{k}" in rec}}), flush=True)


def save(step):
    ck = {"student": m.student.state_dict(), "ema": m.ema.state_dict(), "opt": opt.state_dict(), "disc": disc.state_dict(),
          "dopt": dopt.state_dict(), "state": state, "gap_ema": gap_ema, "gap_ready": gap_ready}
    torch.save(ck, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    if step in SAVE_STEPS or step == 0:
        torch.save({"ema": {k: v.to(torch.bfloat16) for k, v in m.ema.state_dict().items()}, "step": step + 60000,
                    "add_step": step, "layers": m.LAYERS, "cfg": cfg}, os.path.join(OUT, f"add-{step}.pt"))


if __name__ == "__main__":
    step = state["step"]
    if MAIN and step == 0 and not os.path.exists(os.path.join(OUT, "eval.jsonl")):
        save(0)
        do_eval(0)
    if WORLD > 1:
        m.dist.barrier()
    rng = random.Random(a.seed)
    for _ in range(step):
        rng.sample(range(len(m.train_rows)), a.bs)
    agg, n_agg, t_last, start = None, 0, time.time(), step
    while step < a.steps:
        sc = min(1.0, (step + 1) / WARM)
        for pg in opt.param_groups:
            pg["lr"] = a.lr * sc
        for pg in dopt.param_groups:
            pg["lr"] = a.d_lr * sc
        diag = step % a.diag_every == 0
        st, dg = train_step(m.local(m.global_batch(rng, step)), diag)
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
                   "step_time_s": dt, "gpu_h": state["gpu_s"] / 3600}
            if GAP:
                rec["gap_ema"] = gap_ema.tolist()
            m.write("train.jsonl", rec)
            if MAIN and step % (a.log_every * 50) == 0:
                m.log(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in rec.items() if k != "gap_ema"}))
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
