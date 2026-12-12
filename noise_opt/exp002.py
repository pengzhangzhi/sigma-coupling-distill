"""EXP-002: what is in the optimized noise? Magnitude vs information. No optimization: frozen CD5 is evaluated on the
same 512 held-out blocks (same contexts, same MC-AL uniforms as EXP-001) under noise inputs built from z0 and the
EXP-001 optimum z* (per block; norms are over the whole 512-d block vector):

  z0                 original Gaussian (= CD5)
  scale s            s * z0, s in {0, .5, 1.5, 2, 3, 4}
  rand_norm*         fresh Gaussian e, rescaled to ||z*||
  z0+rand_disp       z0 + e rescaled to ||z* - z0||  (random direction, oracle step size)
  z*_normalized      z* rescaled to ||z0||
  shuffled z*        z* of another block (other row/context)
  z0+shuffled_disp   z0 + (z* - z0) of another block
  z0+mean_disp       z0 + mean over a TRAINING split of (z* - z0)  (per slot/coord [32,16]; train_<tgt>_lr0.1.pt)
  interp a           z0 + a (z* - z0), a in {.25, .5, .75, 1, 1.25}  (a = 1: oracle z*)
  norm_only a        z0 rescaled to ||interp a||  (same norm, no learned direction)

  python noise_opt/exp002.py --src ar   (z* from results/noise_opt/ar_lr0.1.pt)
"""
import os
import sys

import torch

D = os.environ.get("NO_RESULTS", "/work/zp70/sigma_cd/results/noise_opt")
src = sys.argv[sys.argv.index("--src") + 1]
sys.argv = [sys.argv[0], "--target", src]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_opt as no  # noqa: E402

ED, BLOCK = no.ED, no.BLOCK
R = torch.load(os.path.join(D, f"{src}_lr0.1.pt"), weights_only=False)
ZS = R["z"][max(R["z"])].double()  # [N,32,16]
TR = torch.load(os.path.join(D, f"train_{src}_lr0.1.pt"), weights_only=False)
MEAN_DISP = (TR["z"][max(TR["z"])].double() - TR["meta"]["z0"].double()).mean(0)  # [32,16]
N = ZS.shape[0]
PERM = (torch.arange(N) + N // 2) % N  # partner block far away in the list -> a different row / context
g = torch.Generator().manual_seed(2024)
EPS = torch.randn(N, BLOCK, ED, generator=g, dtype=torch.float64)
EPS2 = torch.randn(N, BLOCK, ED, generator=g, dtype=torch.float64)
Z0_ALL = R["meta"]["z0"].double()
assert R["meta"]["row"].tolist() == [b[0] for r in no.row_ids for b in no.by_row[r]], "block order mismatch"


def nrm(x):
    return x.flatten(1).norm(dim=1)[:, None, None]


def conditions(z0, zs, idx):
    """z0, zs [A,32,16]; idx: global block indices -> {name: z}"""
    out = {"z0": z0}
    for s in (0.0, 0.5, 1.5, 2.0, 3.0, 4.0):
        out[f"scale {s:g}"] = s * z0
    e, e2 = EPS[idx].cuda(), EPS2[idx].cuda()
    out["rand_norm*"] = e / nrm(e) * nrm(zs)
    out["z0+rand_disp"] = z0 + e2 / nrm(e2) * nrm(zs - z0)
    out["z*_normalized"] = zs / nrm(zs) * nrm(z0)
    pz = ZS[PERM[idx]].cuda(); pz0 = Z0_ALL[PERM[idx]].cuda()
    out["shuffled z*"] = pz
    out["z0+shuffled_disp"] = z0 + (pz - pz0)
    out["z0+mean_disp(train)"] = z0 + MEAN_DISP.cuda()
    for al in (0.25, 0.5, 0.75, 1.0, 1.25):
        zi = z0 + al * (zs - z0)
        out[f"interp {al:g}"] = zi
        out[f"norm_only {al:g}"] = z0 / nrm(z0) * nrm(zi)
    return out


res, off = {}, 0
for ri, r in enumerate(no.row_ids):
    bl = no.by_row[r]
    ids, _ = no.rows[r]
    seq = ids[None].cuda()
    T = seq.shape[1]
    ans = [b[1] for b in bl]
    an_t = torch.tensor(ans, device="cuda")[None]
    A = len(ans)
    idx = torch.arange(off, off + A); off += A
    z0 = torch.stack([b[2] for b in bl])
    assert torch.allclose(z0.float().cpu(), Z0_ALL[idx].float())
    u = no.U[[no.gidx[b[3]] for b in bl]] if hasattr(no, "gidx") else no.U[idx]
    with torch.no_grad():
        cache, hfin = no.clean_pass(no.model, seq)
        PT = no.student_logits(z0.view(1, -1, ED), an_t, cache, T, no.TEACHER).float().softmax(-1).view(A, BLOCK, -1)
        ti = (an_t[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
        PAR = no.model.ar_head(hfin[0, ti]).float().softmax(-1).view(A, BLOCK, -1)
        for name, z in conditions(z0, ZS[idx].cuda(), idx).items():
            lq = no.student_logits(z.reshape(1, -1, ED), an_t, cache, T)
            m = no.metrics(lq, PT, PAR, z, z0, ids, ans, u)
            for k in ("tvT_w", "tvR_w", "exp_al", "mc_al", "ent", "z_norm", "dz_rel"):
                res.setdefault(name, {}).setdefault(k, []).append(m[k].cpu())
    if ri % 20 == 0:
        print(f"row {ri + 1}/{len(no.row_ids)}", flush=True)
res = {n: {k: torch.cat(v) for k, v in d.items()} for n, d in res.items()}
torch.save(res, os.path.join(D, f"exp002_{src}.pt"))


def hm(x):
    return (1 / (1 / x).mean()).item()


bi = torch.randint(0, N, (2000, N), generator=torch.Generator().manual_seed(0))
base = res["z0"]["mc_al"]
print(f"\n== EXP-002, z* from variant {'B (AR target)' if src == 'ar' else 'A (teacher target)'} lr 0.1, {N} blocks; "
      f"MC-AL: HM = harmonic mean over blocks (headline), AM = arithmetic mean")
print(f"{'condition':22s} {'|z|':>6} {'dz_rel':>6} {'tvT_w':>6} {'tvR_w':>6} {'expAL':>6} {'MC-AM':>6} {'MC-HM':>6}  ΔHM vs z0 [95% CI]")
for n, d in res.items():
    x = d["mc_al"]
    df = 1 / (1 / x[bi]).mean(1) - 1 / (1 / base[bi]).mean(1)
    print(f"{n:22s} {d['z_norm'].mean():6.1f} {d['dz_rel'].mean():6.2f} {d['tvT_w'].mean():6.3f} {d['tvR_w'].mean():6.3f} "
          f"{d['exp_al'].mean():6.3f} {x.mean():6.3f} {hm(x):6.3f}  {hm(x) - hm(base):+.3f} "
          f"[{df.quantile(.025):+.3f},{df.quantile(.975):+.3f}]")
