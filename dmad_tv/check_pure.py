"""Checks for train_pure.py (1 GPU): generator gradient == grad of lam_T*L_GT + lam_R*L_GR only (no TV); both heads give
nonzero, distinct student grads; no grad to Sigma; D step leaves student grads untouched; fresh heads; ref D loaded and
frozen.  python dmad_tv/check_pure.py"""
import os
import random
import sys

import torch

sys.argv = [sys.argv[0], "--run", "purecheck", "--runs_dir", os.environ.get("TMPDIR", "/tmp") + "/pure_check",
            "--ref_disc", os.environ["SCD_RUNS"] + "/cd5-dmad/disc-70000.pt", "--lr", "0", "--d_lr", "2e-5", "--steps", "10", "--eval_rows", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_pure as p  # noqa: E402

m, ok = p.m, True
p.CLIP = 1e9
ids, lens, anchors, z = m.global_batch(random.Random(1), 3)
pb = m.prepare(ids, lens, anchors, z, student_grad=True)
fS = m.disc_feats(pb["HS"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
gT, gR = p.disc(fS, pb["valid"])
ref_g = torch.autograd.grad(p.LAM_T * -gT.mean() + p.LAM_R * -gR.mean(), p.params, retain_graph=True)
ref_g2 = torch.autograd.grad(p.LAM_T * -gT.mean() + p.LAM_R * -gR.mean(), p.params, retain_graph=True)
floor = (sum(((x - y) ** 2).sum() for x, y in zip(ref_g2, ref_g)).sqrt() / sum((y ** 2).sum() for y in ref_g).sqrt()).item()
print(f"determinism floor (same adversarial grad twice, bf16 26-layer backward): rel err {floor:.2e}")
tv_g = torch.autograd.grad(pb["ltv"], p.params, retain_graph=True)
p.opt.zero_grad(set_to_none=True)
_, dg = p.g_step(pb, fS, diag=True)
got = [x.grad for x in p.params]
rel = (sum(((x - y) ** 2).sum() for x, y in zip(got, ref_g)).sqrt() / sum((y ** 2).sum() for y in ref_g).sqrt()).item()
c_tv = m.gcos(got, tv_g).item()
print(f"G grad vs grad(lam*adv only): rel err {rel:.2e}; cos with TV grad {c_tv:+.3f}; |g_GT| {dg['gn_gt_raw']:.2f} "
      f"|g_GR| {dg['gn_gr_raw']:.2f} cos(GT,GR) {dg['cos_gt_gr']:.3f}")
ok &= rel < max(3 * floor, 5e-3) and abs(c_tv) < 0.5 and dg["gn_gt_raw"] > 0 and dg["gn_gr_raw"] > 0 and dg["cos_gt_gr"] < 0.9999
ok &= all(x.grad is None for x in m.model.parameters())
print("no grad to Sigma:", all(x.grad is None for x in m.model.parameters()))
snap = [x.grad.clone() for x in p.params]
with torch.no_grad():
    fT = m.disc_feats(pb["HT"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
    fR = m.disc_feats(pb["HR"], pb["anchors"], pb["cache"], pb["T"], pb["valid"])
d0 = [x.detach().clone() for x in p.dparams]
st = p.d_step(fT, fR, [f.detach() for f in fS], pb["valid"])
same = all(torch.equal(x.grad, y) for x, y in zip(p.params, snap))
moved = any(not torch.equal(x, y) for x, y in zip(p.dparams, d0))
print("D step: student grads untouched", same, "| D params moved", moved, "| D acc", round(st["accD_T"].item(), 3), round(st["accD_R"].item(), 3))
ok &= same and moved
fresh = not torch.equal(p.disc.head_t[0].weight, p.ref.head_t[0].weight)
print("fresh heads differ from ref D:", fresh, "| ref D frozen:", not any(x.requires_grad for x in p.ref.parameters()))
ok &= fresh and not any(x.requires_grad for x in p.ref.parameters())
print("optim:", p.opt.defaults["betas"], p.opt.defaults["weight_decay"], p.dopt.defaults["betas"], "| lr scale at 0/250/500/9999:",
      [round(p.lr_scale(s), 4) for s in (0, 250, 499, 9999)])
print("ALL PASS" if ok else "FAIL")
