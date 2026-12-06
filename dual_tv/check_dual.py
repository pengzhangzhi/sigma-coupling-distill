"""Checks for the dual-teacher loss.
  --ar      the AR target used in training (ar_head on the causal clean pass at pos-1) equals Sigma's AR distribution
            from a fresh incremental encode of x_<pos, and does not change when x_pos.. (current / future) change
  --lossless CKPT   T=1 losslessness of speculative sampling with that drafter (first-token chi-square vs AR control)

  python dual_tv/check_dual.py --ar
  python dual_tv/check_dual.py --lossless runs/cd5-dual/step-60000.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import eval_prompts, load_rows  # noqa: E402
from scd.sigma import DraftConsts, clean_pass, load_sigma, new_cache, packed_positions  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_sample  # noqa: E402
from scd.student import load_student  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ar", action="store_true")
p.add_argument("--lossless", default="")
p.add_argument("--n", type=int, default=4000)
a = p.parse_args()
torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
dev = "cuda"

if a.ar:
    print("== AR target: batched causal pass vs fresh incremental encode; no leakage of x_pos..")
    rows = load_rows("onpolicy_heldout.pt")[:3]
    for ids, plen in rows:
        ids = ids.to(dev)
        anchors = torch.tensor([[plen, plen + 40, plen + 100]], device=dev)
        pos = packed_positions(anchors)[0]
        pos = pos[pos < ids.numel()]
        with torch.no_grad():
            _, hfin = clean_pass(model, ids[None])
            par = model.ar_head(hfin[0, pos - 1]).float().softmax(-1)
            worst_tv, agree = 0.0, 0
            for k, x in enumerate(pos.tolist()[::7]):
                c = new_cache(model)
                h = model._encode_clean(ids[None, :x], 0, torch.arange(x, device=dev)[None],
                                        torch.ones(1, x, dtype=torch.bool, device=dev), c)
                ref = model.ar_head(h[:, -1]).float().softmax(-1)[0]
                mine = par[k * 7]
                worst_tv = max(worst_tv, 0.5 * (mine - ref).abs().sum().item())
                agree += int(mine.argmax() == ref.argmax())
            # leakage: scramble every token from the first predicted position on; AR target at that position must not move
            x0 = int(pos[0])
            ids2 = ids.clone()
            ids2[x0:] = torch.randint(0, model.config.vocab_size, (ids.numel() - x0,), device=dev)
            _, hfin2 = clean_pass(model, ids2[None])
            same = torch.equal(model.ar_head(hfin2[0, x0 - 1]), model.ar_head(hfin[0, x0 - 1]))
        n = len(pos.tolist()[::7])
        print(f"  row len {ids.numel()}: max TV(batched, incremental) {worst_tv:.4f} (bf16), argmax agree {agree}/{n}, "
              f"target at x0 unchanged after scrambling x0..: {same}")

if a.lossless:
    print(f"== losslessness at T=1 with {a.lossless} ({a.n} samples of the first token; chi2 df=40: mean 40, sd 8.9)")
    dc = DraftConsts(model)
    st, ck = load_student(model, a.lossless)
    fn = make_draft_fn(model, dc, st)
    ctx = eval_prompts(tok, 2)[1]
    with torch.no_grad():
        h = model._encode_clean(ctx[None], 0, torch.arange(ctx.numel(), device=dev)[None],
                                torch.ones(1, ctx.numel(), dtype=torch.bool, device=dev), new_cache(model))
        pr = model.ar_head(h[:, -1]).float().softmax(-1)[0]
    g = torch.Generator(device=dev).manual_seed(0)
    spec = torch.stack([spec_sample(model, ctx, fn, max_new=2, eos=None, gen=g)[0][0] for _ in range(a.n)])
    arx = torch.stack([ar_sample(model, ctx, max_new=1, eos=None, gen=g)[0] for _ in range(a.n)])
    top = pr.argsort(descending=True)[:40]

    def chi2(s):
        f = torch.bincount(s, minlength=pr.numel()).float() / a.n
        o = torch.cat([f[top], (1 - f[top].sum())[None]]) * a.n
        e = torch.cat([pr[top], (1 - pr[top].sum())[None]]) * a.n
        return float(((o - e) ** 2 / e).sum())

    print(f"  chi2 spec {chi2(spec):.1f} | chi2 AR control {chi2(arx):.1f}  (both should look like draws from chi2_40)")
