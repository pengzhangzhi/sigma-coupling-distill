"""Correctness checks + shortcut diagnostic + cost benchmark for dmad_tv/train_dmad.py (1 GPU, bs 8 = the real batch).
  python dmad_tv/check_dmad.py
"""
import os
import random
import sys
import time

import torch

sys.argv = [sys.argv[0], "--run", "check", "--runs_dir", os.environ.get("TMPDIR", "/tmp") + "/dmad_check"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dmad as t  # noqa: E402
from scd.distill import coupling_tv_loss  # noqa: E402
from scd.sigma import BLOCK, clean_pass, draft_logits, packed_positions  # noqa: E402
from scd.student import student_from_teacher  # noqa: E402

res = {}


def check(name, ok, msg=""):
    res[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)


def grads():
    return [None if p.grad is None else p.grad.detach().clone() for p in t.params]


def cmp(g1, g2):
    num = sum(((x - y).float() ** 2).sum() for x, y in zip(g1, g2)).sqrt()
    den = sum((y.float() ** 2).sum() for y in g2).sqrt()
    cos = sum((x.float() * y.float()).sum() for x, y in zip(g1, g2)) / (den * sum((x.float() ** 2).sum() for x in g1).sqrt())
    return (num / den).item(), cos.item()


rng = random.Random(5)
ids, lens, anchors, z = t.global_batch(rng, 3)
B, T = ids.shape
A = anchors.shape[1]

# 7. coupling TV == scd.distill.coupling_tv_loss (value and gradient)
t.opt.zero_grad(set_to_none=True)
ref_loss, _ = coupling_tv_loss(t.model, t.dc, t.student, ids, anchors, z, t.W)
ref_loss.backward()
g_ref = grads()
t.opt.zero_grad(set_to_none=True)  # determinism floor: the same reference backward twice (bf16 atomics in SDPA bwd)
coupling_tv_loss(t.model, t.dc, t.student, ids, anchors, z, t.W)[0].backward()
floor, _ = cmp(grads(), g_ref)
print(f"  gradient determinism floor (same CD5 loss, two backward passes): rel err {floor:.2e}")
TOL = max(3 * floor, 1e-3)
t.opt.zero_grad(set_to_none=True)
pb = t.prepare(ids, lens, anchors, z, student_grad=True)
pb["ltv"].backward()
e, c = cmp(grads(), g_ref)
check("coupling_tv_reproduces_CD5", abs(pb["ltv"].item() - ref_loss.item()) < 1e-6 and e < TOL,
      f"loss {pb['ltv'].item():.6f} vs {ref_loss.item():.6f}, grad rel err {e:.2e} cos {c:.6f}")
del pb

# 1. student and teacher get the same z: a student that IS the 26-layer teacher gives TV ~ 0 through prepare()
st_save = t.student
t.student = student_from_teacher(t.model, list(range(26))).cuda().to(torch.bfloat16)
with torch.no_grad():
    pb = t.prepare(ids, lens, anchors, z, student_grad=False)
check("same_noise_teacher_student", pb["tv"].mean().item() < 1e-2 and pb["top1"].item() > 0.99,
      f"TV(teacher-as-student, teacher) {pb['tv'].mean().item():.2e}, top1 {pb['top1'].item():.4f} "
      f"(vs fresh z: see TV of real student ~0.3)")
t.student = st_save
del pb

# 2/3. AR teacher forcing vs incremental pass; soft embeddings == explicit weighted averages
with torch.no_grad():
    pb = t.prepare(ids, lens, anchors, z, student_grad=False)
    worst_ar, worst_h = 0.0, 0.0
    for b, blk, j in [(0, 1, 0), (0, 1, 5), (1, 3, 17), (2, 0, 31)]:
        pos = anchors[b, blk].item() + j
        if pos >= lens[b].item():
            continue
        _, h = clean_pass(t.model, ids[b:b + 1, :pos])
        p_inc = t.model.ar_head(h[:, -1]).float().softmax(-1)[0]
        H_inc = (p_inc.double()[:, None] * t.E.double()).sum(0)
        worst_ar = max(worst_ar, (H_inc.float() - pb["HR"][b, blk * BLOCK + j]).abs().max().item())
    # explicit sum_v p_v E_v for student / teacher soft embeddings at a few slots
    cache, _ = clean_pass(t.model, ids)
    ls = t.student_logits(z, anchors, cache, T)
    lt = draft_logits(t.model, t.dc, t.model.encoder.layers, t.model.encoder.norm, z, anchors, cache, T)
    for (b, q) in [(0, 0), (1, 40), (3, 300)]:
        for lg, key in ((ls, "HS"), (lt, "HT")):
            pr = lg[b, q].double().softmax(-1)
            Hfull = (pr[:, None] * t.E.double()).sum(0)
            worst_h = max(worst_h, (Hfull.float() - pb[key][b, q]).abs().max().item())
check("AR_teacher_forced_vs_incremental", worst_ar < 3e-2, f"max |H_R - H_inc| {worst_ar:.2e} (bf16 padded vs unpadded)")
check("soft_embedding_explicit", worst_h < 1e-3, f"max |p@E - sum_v p_v E_v| {worst_h:.2e} (TF32 matmul)")
del pb, ls, lt

# 9. D input: clean endpoint. One-hot embeddings of the real continuation through the D path -> Sigma's own diffusion
# head (incl. its output prior at gamma_0) should read the tokens back; soft vs one-hot share the same function.
with torch.no_grad():
    pos = packed_positions(anchors)
    valid = t.valid_mask(anchors, lens)
    tokens = ids.gather(1, pos.clamp(max=T - 1))
    Hone = t.E[tokens]  # [B,Q,16]
    mask = t.packed_mask(anchors, T).clone()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hfin, _ = t.run_layers(t.model, t.model.encoder.layers, t.disc_inputs(Hone), pos, mask, cache)
    g0 = t.G0.reshape(1, 1)
    alpha0, s2 = torch.sigmoid(-g0).sqrt(), torch.sigmoid(g0)
    lg_head = t.model.diffusion_head(t.model.encoder.norm(hfin)).float()
    lg_full = lg_head + ((alpha0 / s2).float() * (alpha0.float() * Hone)) @ t.E.t()
    v = valid.reshape(B, -1)
    acc_head = (lg_head.argmax(-1) == tokens)[v].float().mean().item()
    acc_full = (lg_full.argmax(-1) == tokens)[v].float().mean().item()
    # same at the pure-noise endpoint input scaling would be wrong: compare with gamma_1 inputs (should be poor)
    xin_scale = (torch.sigmoid(-g0).sqrt() / (torch.sigmoid(-g0) / 16 + torch.sigmoid(g0)).sqrt()).item()
check("clean_endpoint_readback", acc_full > 0.99,
      f"gamma_0 {t.G0.item():.3f} alpha_0 {alpha0.item():.4f}, x_in = {xin_scale:.3f} * H; token read-back by Sigma "
      f"diffusion head on D's final hidden: head+prior (Sigma's clean-end readout) {acc_full:.4f}, head only {acc_head:.4f}")

# padded / invalid slots cannot leak: perturbing H at invalid slots changes no D output
with torch.no_grad():
    pb = t.prepare(ids, lens, anchors, z, student_grad=False)
    inv = ~valid.reshape(B, -1)
    print(f"  invalid slots in this batch: {inv.sum().item()} / {inv.numel()}")
    o1 = t.disc(t.disc_feats(pb["HS"], anchors, pb["cache"], T, valid), valid)
    H2 = pb["HS"].clone()
    H2[inv] = torch.randn_like(H2[inv]) * 3
    o2 = t.disc(t.disc_feats(H2, anchors, pb["cache"], T, valid), valid)
    d_inv = max((x - y).abs().max().item() for x, y in zip(o1, o2))
    # and the continuation is invisible: changing the clean tokens AFTER each block's anchor changes nothing
    ids2 = ids.clone()
    lastanc = anchors.min(1).values
    for b in range(B):
        ids2[b, lastanc[b] + 0:] = (ids2[b, lastanc[b]:] + 17) % 1000 + 5
    cache2, _ = clean_pass(t.model, ids2)
    o3 = t.disc(t.disc_feats(pb["HS"], anchors, cache2, T, valid), valid)
    first = anchors.argmin(1)
    d_cont = max((x - y)[torch.arange(B), first].abs().max().item() for x, y in zip(o1, o3))
check("no_leak_invalid_slots", d_inv < 1e-3, f"max |dD| after scrambling invalid slots {d_inv:.2e}")
check("no_leak_continuation", d_cont < 1e-3, f"max |dD| on first block after changing tokens >= its anchor {d_cont:.2e}")
del pb

# 4/5/6. gradient routing on a real train_step (lam > 0) and diag component grads
t.state["lam"] = 0.01
t.opt.zero_grad(set_to_none=True)
for pg in t.opt.param_groups:
    pg["lr"] = 0.0
pb = t.prepare(ids, lens, anchors, z, student_grad=True)
fS = t.disc_feats(pb["HS"], anchors, pb["cache"], T, pb["valid"])
with torch.no_grad():
    fT = t.disc_feats(pb["HT"], anchors, pb["cache"], T, pb["valid"])
    fR = t.disc_feats(pb["HR"], anchors, pb["cache"], T, pb["valid"])
t.d_update(fT, fR, [f.detach() for f in fS], pb["valid"])
check("no_student_grad_in_D_update", all(p.grad is None for p in t.params) and all(p.grad is not None for p in t.dparams),
      "student grads None after D update, D grads present")
dsnap = [p.detach().clone() for p in t.dparams]
gT, gR = t.disc(fS, pb["valid"])
gtv, ggt, ggr = t.component_grads(pb["ltv"], -gT.mean(), -gR.mean())
ngt, ngr, ntv = t.gnorm(ggt).item(), t.gnorm(ggr).item(), t.gnorm(gtv).item()
check("both_heads_nonzero_student_grads", ngt > 0 and ngr > 0 and t.gcos(ggt, ggr).item() < 0.9999,
      f"|g_TV| {ntv:.3e} |g_GT| {ngt:.3e} |g_GR| {ngr:.3e} cos(GT,GR) {t.gcos(ggt, ggr).item():.3f}")
check("no_grad_to_sigma", all(p.grad is None for p in t.model.parameters()), "all frozen Sigma params .grad is None")
check("D_frozen_in_G_update", all(torch.equal(x, y) for x, y in zip(dsnap, t.dparams)) and
      not any(p.requires_grad for p in t.dparams), "D params unchanged / requires_grad False during G")
del pb, fS, fT, fR, gtv, ggt, ggr

# 8. lam = 0 -> student gradient == coupling TV gradient (through the real train_step; lr 0, clip off)
t.state["lam"] = 0.0
clip = t.a.clip
t.a.clip = 1e9
t.opt.zero_grad(set_to_none=True)
t.train_step((ids, lens, anchors, z), 0, diag=False)
e0, c0 = cmp(grads(), g_ref)
t.opt.zero_grad(set_to_none=True)
t.train_step((ids, lens, anchors, z), 0, diag=True)
e1, c1 = cmp(grads(), g_ref)
check("lam0_equals_TV_grad", e0 < TOL and e1 < TOL, f"rel err {e0:.2e} (cos {c0:.6f}); diag path {e1:.2e}")
t.a.clip = clip
t.state["lam"] = None

# shortcut diagnostic: can block-mean entropy / max-prob / soft-embedding norm alone separate T vs S, R vs S?
with torch.no_grad():
    gen = torch.Generator().manual_seed(77)
    an_all = t.sample_anchors(t.held_rows[:120], 16, gen, need_full_block=True)
    zg = torch.Generator(device="cuda").manual_seed(78)
    feats = {k: [] for k in "STR"}
    for (rid, _), an in zip(t.held_rows[:120], an_all):
        if an is None:
            continue
        seq = rid[None].cuda()
        Tq = seq.shape[1]
        cache, hfin = clean_pass(t.model, seq)
        an_ = an[None].cuda()
        Aq = an_.shape[1]
        zz = torch.randn(1, Aq * BLOCK, t.ED, device="cuda", dtype=torch.float64, generator=zg)
        tgt = (an_[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
        lgs = {"S": t.student_logits(zz, an_, cache, Tq)[0], "R": t.model.ar_head(hfin[0, tgt]).float()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lgs["T"] = draft_logits(t.model, t.dc, t.model.encoder.layers, t.model.encoder.norm, zz, an_, cache, Tq)[0]
        for k, lg in lgs.items():
            pr = lg.float().softmax(-1)
            ent, mx = t.ent_maxp(probs=pr)
            hn = (pr @ t.E).norm(dim=-1)
            feats[k].append(torch.stack([ent.view(Aq, BLOCK).mean(1), mx.view(Aq, BLOCK).mean(1),
                                         hn.view(Aq, BLOCK).mean(1)], 1))
    F_ = {k: torch.cat(v) for k, v in feats.items()}
    n = F_["S"].shape[0]
    print(f"\nshortcut diagnostic ({n} held-out blocks per source; best single threshold fit on half, tested on half; "
          f"0.5 = chance)")
    print("  block means  S / T / R: " + " | ".join(
        f"{nm} {F_['S'][:, i].mean():.3f} / {F_['T'][:, i].mean():.3f} / {F_['R'][:, i].mean():.3f}"
        for i, nm in enumerate(["entropy", "maxp", "|H|"])))
    for pos_k in "TR":
        accs = []
        for i, nm in enumerate(["entropy", "maxp", "|H|"]):
            x = torch.cat([F_[pos_k][:, i], F_["S"][:, i]]).cpu()
            y = torch.cat([torch.ones(n), torch.zeros(n)])
            perm = torch.randperm(2 * n, generator=torch.Generator().manual_seed(0))
            tr, te = perm[:n], perm[n:]
            best = (0, 0, 1)
            for th in x[tr]:
                for sgn in (1, -1):
                    acc_ = ((sgn * (x[tr] - th) > 0).float() == y[tr]).float().mean().item()
                    if acc_ > best[0]:
                        best = (acc_, th, sgn)
            te_acc = ((best[2] * (x[te] - best[1]) > 0).float() == y[te]).float().mean().item()
            accs.append(f"{nm} {te_acc:.3f}")
        print(f"  {pos_k} vs S: " + ", ".join(accs))

# cost benchmark: one full train step (bs 8 on this GPU) broken down
t.state["lam"] = 0.01
for pg in t.opt.param_groups:
    pg["lr"] = 0.0


def tm(fn, n=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        out = fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n, out


torch.cuda.reset_peak_memory_stats()
t_full, _ = tm(lambda: t.train_step((ids, lens, anchors, z), 1, diag=False))
mem_full = torch.cuda.max_memory_allocated() / 2 ** 30
t_diag, _ = tm(lambda: t.train_step((ids, lens, anchors, z), 0, diag=True), n=2)


def tv_only():
    t.opt.zero_grad(set_to_none=True)
    loss, _ = coupling_tv_loss(t.model, t.dc, t.student, ids, anchors, z, t.W)
    loss.backward()


t_tv, _ = tm(tv_only)


def d_fwd_nograd():
    with torch.no_grad():
        pb = t.prepare(ids, lens, anchors, z, student_grad=False)
        return [t.disc_feats(pb[k], anchors, pb["cache"], T, pb["valid"]) for k in ("HT", "HR", "HS")]


t_prep_d, _ = tm(d_fwd_nograd)
with torch.no_grad():
    t_prep, _ = tm(lambda: t.prepare(ids, lens, anchors, z, student_grad=False))
print(f"\nbenchmark (1 GPU, bs 8 rows x 16 blocks): full DMAD step {t_full:.3f} s (diag step {t_diag:.3f} s), "
      f"peak mem {mem_full:.1f} GB | CD5 TV-only step {t_tv:.3f} s | no-grad prepare {t_prep:.3f} s, "
      f"+3 D backbone fwd {t_prep_d - t_prep:.3f} s")
print("ALL PASS" if all(res.values()) else f"FAIL: {[k for k, v in res.items() if not v]}")
