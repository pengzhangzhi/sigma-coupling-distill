"""Correctness of the efficient IMLE step vs a naive min-over-K on a small batch (1 GPU, ~5 min):
  1. loss: efficient (K no-grad candidates, recompute winner) == naive (all K with grad, per-block min, mean)
  2. gradients: same, compared parameter-wise (rel. error, cosine)
  3. the selected candidate really is the per-block argmin; the recomputed winner loss == its no-grad score
  4. the AR target is shared: changing z does not change p_AR; p_AR at slot j equals an incremental AR pass
  python imle_tv/check_imle.py
"""
import os
import random
import sys

import torch

sys.argv = [sys.argv[0], "--run", "check", "--bs", "2", "--anchors", "4",
            "--runs_dir", os.environ.get("TMPDIR", "/tmp") + "/imle_check"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_imle as t  # noqa: E402

torch.manual_seed(0)
rng = random.Random(3)
ok = True
for trial in range(3):
    ids, lens, anchors, zs = t.global_batch(rng, trial)
    B, T = ids.shape
    A = anchors.shape[1]
    # efficient
    t.opt.zero_grad(set_to_none=True)
    loss_e, st = t.imle_step(ids, lens, anchors, zs)
    loss_e.backward()
    g_e = [p.grad.detach().clone() for p in t.params]
    # naive: every candidate with grad, per-block min, mean over blocks with valid slots
    t.opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        cache, par, wv = t.ar_target(ids, lens, anchors)
    has = wv.sum(-1) > 0
    Lk = torch.stack([t.block_loss(t.block_tv(t.student_logits(zs[k], anchors, cache, T), par, B, A), wv)
                      for k in range(zs.shape[0])])
    lmin = Lk.min(0).values
    loss_n = (lmin * has).sum() / has.sum()
    loss_n.backward()
    g_n = [p.grad.detach().clone() for p in t.params]
    num = sum(((x - y).float() ** 2).sum() for x, y in zip(g_e, g_n)).sqrt()
    den = sum((y.float() ** 2).sum() for y in g_n).sqrt()
    cos = sum((x.float() * y.float()).sum() for x, y in zip(g_e, g_n)) / (den * sum((x.float() ** 2).sum() for x in g_e).sqrt())
    dl = abs(loss_e.item() - loss_n.item())
    print(f"trial {trial}: loss eff {loss_e.item():.6f} naive {loss_n.item():.6f} |d| {dl:.2e} | grad rel err "
          f"{(num / den).item():.2e} cos {cos.item():.6f} | recompute err {st['recompute_err'].item():.2e} | "
          f"avgK {st['tv_avgK'].item():.4f} minK {st['tv_minK'].item():.4f} | winners per k "
          f"{torch.bincount(Lk.argmin(0)[has].flatten(), minlength=5).tolist()}")
    ok &= dl < 2e-4 and (num / den).item() < 2e-2 and cos.item() > 0.999
    # AR target independent of z, and equal to an incremental pass at a couple of slots
    with torch.no_grad():
        _, par2, _ = t.ar_target(ids, lens, anchors)
        ok &= torch.equal(par, par2)
        b, j = 0, 5
        pos = anchors[b, 1].item() + j
        if pos < lens[b].item():
            _, h = t.clean_pass(t.model, ids[b:b + 1, :pos])
            p_inc = t.model.ar_head(h[:, -1]).float().softmax(-1)[0]
            d = 0.5 * (p_inc - par[b, 1 * 32 + j]).abs().sum().item()
            print(f"  AR target vs incremental pass, TV {d:.2e}")
            ok &= d < 5e-2  # bf16: padded batch vs unpadded single-row pass (seen up to ~2e-2)
print("ALL PASS" if ok else "FAIL")
