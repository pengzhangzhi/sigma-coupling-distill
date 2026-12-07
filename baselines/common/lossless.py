"""Losslessness gate for any drafter (T=1): sample the first 3 tokens of one held-out prompt NS times with the
drafter in a loop and with plain AR sampling, and compare token 1 with the exact AR distribution (chi2, df=40) and
tokens 2 and 3 with the AR samples (two-sample chi2, df ~40). Draws from chi2_40 have mean 40, sd 8.9; a broken
verifier gives hundreds or thousands.

  python baselines/common/lossless.py py:baselines.dspark.drafter:runs/dspark/step-10000.pt [--native] [--ns 4000]
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

p = argparse.ArgumentParser()
p.add_argument("spec")
p.add_argument("--native", action="store_true")
p.add_argument("--ns", type=int, default=4000)
p.add_argument("--prompt", type=int, default=1)
a = p.parse_args()

import importlib  # noqa: E402
from baselines.common.loop import native_loop, shared_loop  # noqa: E402
from baselines.common.refs import build_ref  # noqa: E402
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import load_sigma, new_cache  # noqa: E402
from scd.spec import ar_sample  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
if a.spec.startswith("py:"):
    _, mod, ck = a.spec.split(":", 2)
    dr = importlib.import_module(mod).build(model, ck)
else:
    kind, _, ck = a.spec.partition(":")
    dr = build_ref(model, kind, ck or None)
loop = native_loop if a.native else shared_loop
ctx = eval_prompts(tok, a.prompt + 1)[a.prompt]
with torch.no_grad():
    h = model._encode_clean(ctx[None], 0, torch.arange(ctx.numel(), device="cuda")[None],
                            torch.ones(1, ctx.numel(), dtype=torch.bool, device="cuda"), new_cache(model))
    p1 = model.ar_head(h[:, -1]).float().softmax(-1)[0]
V, NS = p1.numel(), a.ns
g = torch.Generator(device="cuda").manual_seed(0)
ar = torch.stack([ar_sample(model, ctx, max_new=3, eos=None, gen=g)[:3] for _ in range(NS)])
sp = torch.stack([loop(model, ctx, dr, max_new=3, eos=None, gen=g)[0][:3] for _ in range(NS)])


def chi2_exact(s):
    top = p1.argsort(descending=True)[:40]
    f = torch.bincount(s, minlength=V).float()
    o = torch.cat([f[top], (NS - f[top].sum())[None]])
    e = torch.cat([p1[top], (1 - p1[top].sum())[None]]) * NS
    return float(((o - e) ** 2 / e).sum())


def chi2_two(x, y):
    fx, fy = torch.bincount(x, minlength=V).float(), torch.bincount(y, minlength=V).float()
    top = (fx + fy).argsort(descending=True)[:40]
    ox = torch.cat([fx[top], (NS - fx[top].sum())[None]]); oy = torch.cat([fy[top], (NS - fy[top].sum())[None]])
    e = (ox + oy) / 2
    m = e > 0
    return float((((ox - e) ** 2 + (oy - e) ** 2)[m] / e[m]).sum())


print(f"{a.spec} [{loop.__name__}] NS={NS}")
print(f"  AR control : token1 chi2 {chi2_exact(ar[:, 0]):.1f}")
print(f"  drafter    : token1 chi2 {chi2_exact(sp[:, 0]):.1f} | token2 vs AR {chi2_two(sp[:, 1], ar[:, 1]):.1f} | "
      f"token3 vs AR {chi2_two(sp[:, 2], ar[:, 2]):.1f}   (all should look like chi2_40: ~40 +- 9)")
