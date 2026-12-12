"""EXP-001: oracle noise optimization for a frozen CD5 drafter (ReNO-style diagnostic; no model parameter updates).

For 512 fixed held-out blocks (the dmad_tv/mcal.py anchors and z_0 stream, so step 0 is CD5 exactly as mcal measured
it), optimize only the student's input noise z [32 x 16] per block with Adam on the position-weighted TV (gamma 7):
  --target teacher : P_T = Sigma diffusion draft at the ORIGINAL z_0 (fixed)      (variant A)
  --target ar      : P_AR = Sigma AR head teacher-forced on the gold continuation  (variant B)
At steps 0,1,5,10,20,50,100 every block is evaluated: TV (weighted / unweighted) to both fixed targets, top-1 vs teacher,
expected AL (offline metric: AR TV on the gold prefix), entropy / max-p, noise statistics, and draft-conditioned MC-AL:
K drafts sampled from the optimized student q (inverse CDF with uniforms fixed per block/draw/slot, i.e. common random
numbers across steps and variants), verified by Sigma's AR head teacher-forced on [prefix, draft],
a_i = min(1, p_AR(d_i | prefix, d_<i) / q(d_i)), AL = 1 + sum_k prod_{i<=k} a_i. The Sigma teacher (at z_0) is scored the
same way as a reference.

  python noise_opt/noise_opt.py --target teacher --lr 0.1 --out results/noise_opt/A_lr0.1.pt
"""
import argparse
import hashlib
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import load_rows, pad_batch, sample_anchors  # noqa: E402
from scd.distill import slot_weights  # noqa: E402
from scd.metrics import expected_al  # noqa: E402
from scd.sigma import BLOCK, ED, DraftConsts, clean_pass, draft_logits, load_sigma  # noqa: E402
from scd.student import load_student  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--target", choices=["teacher", "ar"], default="ar")
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--evals", default="0,1,5,10,20,50,100")
p.add_argument("--n_blocks", type=int, default=512)
p.add_argument("--k_draws", type=int, default=8)
p.add_argument("--student", default=os.path.join(os.environ.get("SCD_DATA", "data"), "cd5_tv_60k.pt"))
p.add_argument("--held", default="onpolicy_heldout.pt")
p.add_argument("--max_rows", type=int, default=0, help="debug: only the first N rows that hold selected blocks")
p.add_argument("--first_rows", type=int, default=0, help="use only the first N rows of --held (e.g. a training split)")
p.add_argument("--out", default="")
a = p.parse_args()
EVALS = sorted({int(x) for x in a.evals.split(",")} | {0, a.steps})
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = False
tok, model = load_sigma()
dc = DraftConsts(model)
st, _ = load_student(model, a.student)
model.requires_grad_(False)
W = slot_weights(7.0)
TEACHER = (model.encoder.layers, model.encoder.norm)


def wsum(m_):
    h = hashlib.sha1()
    for t in list(m_.parameters()):
        h.update(t.detach().float().sum().cpu().numpy().tobytes()); h.update(t.detach().float().abs().sum().cpu().numpy().tobytes())
    return h.hexdigest()


w_student0, w_model0 = wsum(st), wsum(model)

# ---- the mcal.py block set and z_0 stream (seed 1234: anchors; seed 1235 on cuda: z, drawn per row in chunks of 16)
rows = load_rows(a.held)
if a.first_rows:
    rows = rows[:a.first_rows]
anchors = sample_anchors(rows, 32, torch.Generator().manual_seed(1234), need_full_block=True)
zgen = torch.Generator(device="cuda").manual_seed(1235)
blocks = []  # (row, anchor, z0 [32,16] float64, mcal block index)
for r, an in enumerate(anchors):
    if an is None:
        continue
    for s in range(0, an.numel(), 16):
        a_ = an[s:s + 16]
        z = torch.randn(1, a_.numel() * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zgen)
        for j in range(a_.numel()):
            blocks.append((r, a_[j].item(), z[0, j * BLOCK:(j + 1) * BLOCK].clone(), len(blocks)))
N_POOL = len(blocks)
sel = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(0))[: a.n_blocks].sort().values.tolist()
blocks = [blocks[i] for i in sel]
by_row = {}
for b in blocks:
    by_row.setdefault(b[0], []).append(b)
row_ids = sorted(by_row)[: a.max_rows or None]
NB = sum(len(by_row[r]) for r in row_ids)
# common random numbers for the MC drafts: per selected block (global order) x draw x slot
U = torch.rand(len(blocks), a.k_draws, BLOCK, generator=torch.Generator().manual_seed(77), dtype=torch.float64)
print(f"{len(blocks)} blocks from {len(by_row)} rows (of {len(rows)} held-out rows; mcal pool {N_POOL} blocks); "
      f"target={a.target} lr={a.lr} steps={a.steps} K={a.k_draws}", flush=True)


def student_logits(z64, an, cache, T, layers_norm=None):
    layers, norm = layers_norm or (st.layers, st.norm)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return draft_logits(model, dc, layers, norm, z64, an, cache, T)[0]  # [A*32, V] fp32


def wtv(tv):  # [A,32] -> [A] position-weighted TV (== coupling_tv_loss per block)
    return (tv * W).sum(-1) / W.sum()


@torch.no_grad()
def mc_al(ids, ans, q, u):
    """ids: gold row; ans [A] anchors; q [A,32,V] probs; u [A,K,32] uniforms -> per-block AL [A,K], slot-1 acc [A,K]."""
    A, K = u.shape[0], u.shape[1]
    cdf = q.double().cumsum(-1)  # [A,32,V]
    d = torch.searchsorted(cdf, (u.cuda().permute(0, 2, 1) * cdf[..., -1:]).contiguous()).clamp(max=q.shape[-1] - 1)
    d = d.permute(0, 2, 1)  # [A,K,32]
    qd = q[:, None].expand(-1, K, -1, -1).gather(3, d[..., None])[..., 0]  # [A,K,32]
    al = torch.empty(A, K, device="cuda")
    acc1 = torch.empty(A, K, device="cuda")
    items = [(i, k) for i in range(A) for k in range(K)]
    for s in range(0, len(items), 16):
        ch = items[s:s + 16]
        seqs = [torch.cat([ids[:ans[i]].cuda(), d[i, k]]) for i, k in ch]
        _, h = clean_pass(model, pad_batch(seqs))
        pos = torch.tensor([ans[i] for i, _ in ch], device="cuda")[:, None] + torch.arange(BLOCK, device="cuda") - 1
        hh = h.gather(1, pos[..., None].expand(-1, -1, h.shape[-1]))
        lg = model.ar_head(hh).float()
        dd = torch.stack([d[i, k] for i, k in ch])
        lp = lg.gather(2, dd[..., None])[..., 0] - lg.logsumexp(-1)
        qq = torch.stack([qd[i, k] for i, k in ch])
        acc = (lp.exp() / qq.clamp(min=1e-30)).clamp(max=1)
        for n, (i, k) in enumerate(ch):
            al[i, k] = 1 + torch.cumprod(acc[n], 0).sum()
            acc1[i, k] = acc[n, 0]
    return al, acc1


@torch.no_grad()
def metrics(lq, PT, PAR, z, z0, ids, ans, u):
    A = len(ans)
    q = lq.float().softmax(-1).view(A, BLOCK, -1)
    tvT = 0.5 * (q - PT).abs().sum(-1)
    tvR = 0.5 * (q - PAR).abs().sum(-1)
    ent = -(q * q.clamp(min=1e-30).log()).sum(-1)
    al, acc1 = mc_al(ids, ans, q, u)
    dz = (z - z0).view(A, -1).float()
    zf = z.view(A, -1).float()
    return {"tvT": tvT.mean(-1), "tvT_w": wtv(tvT), "tvR": tvR.mean(-1), "tvR_w": wtv(tvR),
            "top1T": (q.argmax(-1) == PT.argmax(-1)).float().mean(-1), "exp_al": expected_al(tvR),
            "mc_al": al.mean(-1), "mc_al_draws": al, "mc_acc1": acc1.mean(-1), "ent": ent.mean(-1),
            "maxp": q.max(-1).values.mean(-1), "z_norm": zf.norm(dim=-1), "dz_abs": dz.norm(dim=-1),
            "dz_rel": dz.norm(dim=-1) / z0.view(A, -1).float().norm(dim=-1), "z_mean": zf.mean(-1), "z_std": zf.std(-1),
            "tvT_by_slot": tvT, "tvR_by_slot": tvR}


if __name__ == "__main__":
    res = {s: {} for s in EVALS}
    res["teacher"] = {}
    z_saved = {s: [] for s in EVALS}
    meta = {"row": [], "anchor": [], "mcal_index": [], "z0": [], "u_index": []}
    checks = {"grad_nonzero_min": float("inf")}
    gidx = {b[3]: i for i, b in enumerate(blocks)}
    t0 = time.time()
    for ri, r in enumerate(row_ids):
        bl = by_row[r]
        ids, _ = rows[r]
        seq = ids[None].cuda()
        T = seq.shape[1]
        ans = [b[1] for b in bl]
        an_t = torch.tensor(ans, device="cuda")[None]
        A = len(ans)
        z0 = torch.stack([b[2] for b in bl])  # [A,32,16] float64
        u = U[[gidx[b[3]] for b in bl]]
        with torch.no_grad():
            cache, hfin = clean_pass(model, seq)
            lt = student_logits(z0.view(1, -1, ED), an_t, cache, T, TEACHER)
            PT = lt.float().softmax(-1).view(A, BLOCK, -1)
            tgt_idx = (an_t[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)
            PAR = model.ar_head(hfin[0, tgt_idx]).float().softmax(-1).view(A, BLOCK, -1)
            PT_hash, PAR_hash = PT.sum(-1).sum().item() + PT.max().item(), PAR.sum().item() + PAR.max().item()
            mt = metrics(lt, PT, PAR, z0, z0, ids, ans, u)
        for k, v in mt.items():
            res["teacher"].setdefault(k, []).append(v.cpu())
        P = PT if a.target == "teacher" else PAR
        zv = z0.float().clone().requires_grad_(True)
        opt = torch.optim.Adam([zv], lr=a.lr)
        for step in range(a.steps + 1):
            lq = student_logits(zv.double().view(1, -1, ED), an_t, cache, T)
            if step in EVALS:
                m_ = metrics(lq.detach(), PT, PAR, zv.detach().double(), z0, ids, ans, u)
                for k, v in m_.items():
                    res[step].setdefault(k, []).append(v.cpu())
                z_saved[step].append(zv.detach().cpu().clone())
            if step == a.steps:
                break
            q = lq.float().softmax(-1).view(A, BLOCK, -1)
            loss = wtv(0.5 * (q - P).abs().sum(-1)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                gn = zv.grad.view(A, -1).norm(dim=-1)
                checks["grad_nonzero_min"] = min(checks["grad_nonzero_min"], gn.min().item())
                assert torch.isfinite(zv.grad).all()
            opt.step()
        with torch.no_grad():  # targets untouched
            assert PT.sum(-1).sum().item() + PT.max().item() == PT_hash and PAR.sum().item() + PAR.max().item() == PAR_hash
        for b in bl:
            meta["row"].append(r); meta["anchor"].append(b[1]); meta["mcal_index"].append(b[3]); meta["u_index"].append(gidx[b[3]])
        meta["z0"].append(z0.float().cpu())
        if ri % 10 == 0:
            s0, sN = res[0], res[a.steps]
            print(f"row {ri + 1}/{len(row_ids)} ({time.time() - t0:.0f}s) blocks so far {sum(x.numel() for x in s0['mc_al'])} | "
                  f"tvT_w {torch.cat(s0['tvT_w']).mean():.3f}->{torch.cat(sN['tvT_w']).mean():.3f} "
                  f"tvR_w {torch.cat(s0['tvR_w']).mean():.3f}->{torch.cat(sN['tvR_w']).mean():.3f} "
                  f"mcAL {torch.cat(s0['mc_al']).mean():.3f}->{torch.cat(sN['mc_al']).mean():.3f}", flush=True)

    checks["weights_unchanged"] = (wsum(st) == w_student0) and (wsum(model) == w_model0)
    assert checks["weights_unchanged"], "model weights changed"
    assert checks["grad_nonzero_min"] > 0, "zero noise gradient"
    out = {k: {m_: torch.cat(v) for m_, v in d.items()} for k, d in res.items()}
    meta = {k: (torch.cat(v) if k == "z0" else torch.tensor(v)) for k, v in meta.items()}
    # step-0 reproduction: same blocks / z_0 as mcal.py's CD5 run (its per-block dump, 1 draw each, different draws)
    dump = os.environ.get("MCAL_CD5_DUMP", "/work/zp70/sigma_cd/results/dmad/mcal/cd5.pt")
    if os.path.exists(dump) and a.student.endswith("cd5_tv_60k.pt") and a.held == "onpolicy_heldout.pt" and not a.first_rows:
        ref = torch.load(dump)[meta["mcal_index"]]
        mine = out[0]["mc_al"]
        dd = mine - ref
        checks["step0_vs_mcal_dump"] = {"mine_K_draws": mine.mean().item(), "mcal_1_draw": ref.mean().item(),
                                        "diff": dd.mean().item(), "diff_se": (dd.std() / dd.numel() ** 0.5).item()}
    torch.save({"args": vars(a), "metrics": out, "z": {s: torch.cat(v) for s, v in z_saved.items()}, "meta": meta,
                "checks": checks, "held": a.held, "student": a.student, "n_blocks": NB}, a.out)
    print("checks", checks, flush=True)


    def hm(x):
        return (1 / (1 / x).mean()).item()


    print(f"\n== target={a.target} lr={a.lr}  ({NB} blocks, K={a.k_draws} paired draws/block)")
    print(f"{'step':>7} {'tvT_w':>6} {'tvT':>6} {'top1T':>6} {'tvR_w':>6} {'tvR':>6} {'expAL':>6} {'mcAM':>6} {'mcHM':>6} "
          f"{'dHM [95% CI]':>22} {'ent':>5} {'maxp':>5} {'|z|':>6} {'|dz|rel':>7}")
    g = torch.Generator().manual_seed(0)
    bi = torch.randint(0, NB, (2000, NB), generator=g)
    base = out[0]["mc_al"]
    for s in EVALS + ["teacher"]:
        d = out[s]
        x = d["mc_al"]
        diff = 1 / (1 / x[bi]).mean(1) - 1 / (1 / base[bi]).mean(1)
        print(f"{str(s):>7} {d['tvT_w'].mean():6.3f} {d['tvT'].mean():6.3f} {d['top1T'].mean():6.3f} {d['tvR_w'].mean():6.3f} "
              f"{d['tvR'].mean():6.3f} {d['exp_al'].mean():6.3f} {x.mean():6.3f} {hm(x):6.3f} "
              f"{hm(x) - hm(base):+7.3f} [{diff.quantile(.025):+.3f},{diff.quantile(.975):+.3f}] {d['ent'].mean():5.2f} "
              f"{d['maxp'].mean():5.3f} {d['z_norm'].mean():6.2f} {d['dz_rel'].mean():7.3f}")
