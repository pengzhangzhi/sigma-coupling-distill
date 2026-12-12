"""verify_logp (packed, causal over the draft) == mcal-style clean pass over [prefix, d]."""
import os, sys
import torch
sys.argv = [sys.argv[0], "--run", "chk", "--runs_dir", os.environ.get("TMPDIR", "/tmp") + "/chkor", "--critic", "oracle"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_gan2 as g
from scd.data import pad_batch
m = g.m
torch.manual_seed(0)
gen = torch.Generator().manual_seed(3)
an_all = m.sample_anchors(m.held_rows, 4, gen, need_full_block=True)
keep = [i for i, a_ in enumerate(an_all) if a_ is not None][:2]
rows, an_all = [m.held_rows[i] for i in keep], [an_all[i] for i in keep]
ids = pad_batch([r[0] for r in rows]).cuda()
lens = torch.tensor([r[0].numel() for r in rows], device="cuda")
A = min(a.numel() for a in an_all)
anchors = torch.stack([a[:A] for a in an_all]).cuda()
z = torch.randn(2, A * m.BLOCK, m.ED, device="cuda", dtype=torch.float64)
with torch.no_grad():
    pb = g.prepare(ids, lens, anchors, z)
    d = torch.multinomial(pb["ps"].reshape(-1, pb["ps"].shape[-1]).float(), 1)[:, 0].view(2, -1)
    lp = g.verify_logp(d, pb)
    err = []
    for b in range(2):
        for j in range(A):
            an = anchors[b, j].item()
            seq = torch.cat([ids[b, :an], d[b, j * 32:(j + 1) * 32]])[None]
            _, h = m.clean_pass(m.model, seq)
            ref = m.model.ar_head(h[0, an - 1:an + 31]).float().log_softmax(-1).gather(1, seq[0, an:an + 32, None])[:, 0]
            err.append((lp[b, j * 32:(j + 1) * 32] - ref).abs().max().item())
            print(b, j, "maxabs dlogp %.4f  mean logp %.3f" % (err[-1], ref.mean()))
    print("ok" if max(err) < 0.15 else "MISMATCH", max(err))
    l, al = g.oracle_loss(pb)
    print("oracle loss", l.item(), "AL of samples", al.item())
