"""EXP-003 v2 diagnostics for a trained noise policy (EMA weights), on the same 512 held-out blocks / z0 / uniforms.
  alpha_a     z' = z0 + a f(z0, c),  a in {0 (=CD5), .25, .5, .75, 1, 1.25, 1.5}
  shuf_ctx    z' = z0 + f(z0, c_perm): contexts rolled by N/2 across blocks (other prompts); CD5's own prefix unchanged
  noise_k     k = 1..3 extra independent Gaussian inputs under the same context (alpha 1): MC-AL per noise, output
              sensitivity (TV between drafts for different z), residual spread std_z f / |f|, distinct top-1 rate
  python noise_policy/diag.py RUN_DIR/ckpt-20000.pt OUT.pt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CK, OUTP = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], "--target", "ar"]
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "noise_opt"))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import noise_opt as no  # noqa: E402
from policy import apply_policy, make_policy  # noqa: E402

model, BLOCK, ED = no.model, no.BLOCK, no.ED
HDIM = model.encoder.norm.weight.shape[0]
ck = torch.load(CK, map_location="cuda", weights_only=False)
net = make_policy(ck["arch"], HDIM).cuda().eval()
net.load_state_dict(ck["ema"])
GIDX = {b[3]: i for i, b in enumerate(no.blocks)}
N = len(no.blocks)
EXTRA = [torch.randn(N, BLOCK, ED, generator=torch.Generator().manual_seed(200 + k), dtype=torch.float64) for k in range(3)]
ALPHAS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]

with torch.no_grad():  # all contexts first (for the shuffle)
    C = torch.zeros(N, HDIM, device="cuda")
    for r in no.row_ids:
        bl = no.by_row[r]
        _, hf = no.clean_pass(model, no.rows[r][0][None].cuda())
        C[[GIDX[b[3]] for b in bl]] = hf[0, torch.tensor([b[1] for b in bl], device="cuda") - 1].float()
    PERM = torch.roll(torch.arange(N), N // 2)

res = {}
with torch.no_grad():
    for ri, r in enumerate(no.row_ids):
        bl = no.by_row[r]
        ids, _ = no.rows[r]
        seq = ids[None].cuda(); T = seq.shape[1]
        ans = [b[1] for b in bl]; A = len(ans)
        an_t = torch.tensor(ans, device="cuda")[None]
        idx = torch.tensor([GIDX[b[3]] for b in bl])
        z0 = torch.stack([b[2] for b in bl]).view(1, -1, ED)
        cache, hfin = no.clean_pass(model, seq)
        c = C[idx][None]
        PT = no.student_logits(z0, an_t, cache, T, no.TEACHER).float().softmax(-1).view(A, BLOCK, -1)
        ti = (an_t[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
        PAR = model.ar_head(hfin[0, ti]).float().softmax(-1).view(A, BLOCK, -1)

        def run(name, zp):
            lq = no.student_logits(zp, an_t, cache, T)
            m = no.metrics(lq, PT, PAR, zp.view(A, BLOCK, ED), z0.view(A, BLOCK, ED), ids, ans, no.U[idx])
            for k in ("mc_al", "tvR_w", "tvT_w", "ent", "z_norm"):
                res.setdefault(name, {}).setdefault(k, []).append(m[k].cpu())
            return lq.float().softmax(-1).view(A, BLOCK, -1)

        for al in ALPHAS:
            zp = apply_policy(net, z0, c, al)[0]
            q = run(f"alpha_{al}", zp)
            if al == 1.0:
                qs, ds = [q], [zp - z0]
        run("shuf_ctx", apply_policy(net, z0, C[PERM[idx]][None])[0])
        for k in range(3):
            zk = EXTRA[k][idx].cuda().view(1, -1, ED)
            zpk = apply_policy(net, zk, c)[0]
            qs.append(run(f"noise_{k + 1}", zpk)); ds.append(zpk - zk)
        sens = torch.stack([(0.5 * (qs[i] - qs[j]).abs().sum(-1)).mean(-1) for i in range(4) for j in range(i + 1, 4)]).mean(0)
        D = torch.stack(ds).view(4, A, -1).float()
        top1 = torch.stack([q.argmax(-1) for q in qs])  # [4,A,32]
        distinct = torch.tensor([[len(set(top1[:, a_, s].tolist())) for s in range(BLOCK)] for a_ in range(A)]).float().mean(-1)
        for k, v in {"sens_pairwise": sens.cpu(), "f_spread": (D.std(0).norm(dim=-1) / D.mean(0).norm(dim=-1).clamp(min=1e-9)).cpu(),
                     "f_norm": D.norm(dim=-1).mean(0).cpu(), "distinct_top1_of4": distinct}.items():
            res.setdefault("stochasticity", {}).setdefault(k, []).append(v)
        if ri % 20 == 0:
            print(f"row {ri}/{len(no.row_ids)}", flush=True)

out = {k: {m: torch.cat(v) for m, v in d.items()} for k, d in res.items()}
torch.save(out, OUTP)
g = torch.Generator().manual_seed(0)
bi = torch.randint(0, N, (2000, N), generator=g)
hm = lambda x: 1 / (1 / x).mean(-1)
base = out["alpha_0"]["mc_al"]
print(f"\n{CK}  ({N} blocks; dHM vs alpha 0 = CD5, paired bootstrap)")
for k, d in out.items():
    if k == "stochasticity":
        continue
    x = d["mc_al"]
    diff = hm(x[bi]) - hm(base[bi])
    print(f"{k:12s} HM {hm(x).item():.3f}  AM {x.mean():.3f}  dHM {(hm(x) - hm(base)).item():+.3f} "
          f"[{diff.quantile(.025):+.3f},{diff.quantile(.975):+.3f}]  tvR_w {d['tvR_w'].mean():.3f}  tvT_w {d['tvT_w'].mean():.3f}  "
          f"ent {d['ent'].mean():.2f}  |z'| {d['z_norm'].mean():.1f}")
s = out["stochasticity"]
print("stochasticity: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in s.items()))
