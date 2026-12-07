"""Checks for the shared harness (run once on a GPU, ~10 min):
 1 shared_loop + CD5 / Sigma drafters == scd.spec.spec_sample token-for-token (same seeds)
 2 native_loop + our DFlash == the earlier canonical-DFlash loop (sigma_cd/src/sigma_lib.spec_sample_dflash_native)
 3 FeatureTap: features handed to drafters in both loops == a fresh full-sequence encode (bf16 tolerance)
 4 losslessness of both loops with a deliberately dependent, variable-length toy drafter (q_j depends on d_{j-1}):
   token 1 vs exact p (chi2), token 2 vs AR samples (two-sample chi2); df=40 -> mean 40, sd 8.9

  python baselines/common/check_loop.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.common.loop import FeatureTap, native_loop, shared_loop  # noqa: E402
from baselines.common.refs import DFlashOurs, ZDrafter  # noqa: E402
from scd.data import DATA_DIR, eval_prompts  # noqa: E402
from scd.sigma import load_sigma, new_cache  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_sample  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
prompts = eval_prompts(tok, 4)
G = lambda s: torch.Generator(device="cuda").manual_seed(s)
CD5 = os.path.join(DATA_DIR, "cd5_tv_60k.pt")
DFL = "/work/zp70/sigma_cd/runs/dflash-onpolicy-decay7-60k/step-60000.pt"

print("== 1 shared_loop == scd.spec.spec_sample")
for name, dr in [("sigma", ZDrafter(model)), ("cd5", ZDrafter(model, CD5))]:
    for i, pr in enumerate(prompts[:3]):
        a, sa = shared_loop(model, pr, dr, max_new=200, gen=G(i))
        b, sb = spec_sample(model, pr, dr.fn, max_new=200, gen=G(i))
        print(f"  {name} prompt {i}: identical {torch.equal(a, b)} rounds {sa['rounds']}/{sb['rounds']}", flush=True)

print("== 2 native_loop + our DFlash == old canonical DFlash loop")
sys.path.insert(0, "/work/zp70/sigma_cd/src")
import sigma_lib  # noqa: E402
dfl = DFlashOurs(model, DFL)
for i, pr in enumerate(prompts[:3]):
    a, sa = native_loop(model, pr, dfl, max_new=200, gen=G(i))
    b, sb = sigma_lib.spec_sample_dflash_native(model, pr, dfl.st, max_new=200, gen=G(i))
    n = min(a.numel(), b.numel()) - 1
    print(f"  prompt {i}: first {n} tokens identical {torch.equal(a[:n], b[:n])} | rounds {sa['rounds']}/{sb['rounds']}", flush=True)
a, sa = shared_loop(model, prompts[0], dfl, max_new=200, gen=G(0))
print(f"  our DFlash also runs in shared_loop: {sa['new_tokens']} tokens, AL {sa['new_tokens'] / sa['rounds']:.2f}")

print("== 3 FeatureTap alignment")
LAY = [1, 13, 24]


class Recorder:
    """Proposes from the AR head of a CD5 draft, records ctx.feats; checks are on the final ctx."""
    feat_layers, native = LAY, True

    def __init__(self):
        self.inner, self.last = ZDrafter(model, CD5), None

    def draft(self, ctx, gen):
        self.last = (ctx.ids.clone(), None if ctx.feats is None else ctx.feats.clone(), ctx.cache.seq_length())
        assert ctx.feats.shape[1] == ctx.cache.seq_length(), (ctx.feats.shape, ctx.cache.seq_length())
        d, q = self.inner.draft(ctx, gen)
        return d, q


rec = Recorder()
for loop in (shared_loop, native_loop):
    loop(model, prompts[1], rec, max_new=120, gen=G(5))
    ids, feats, T = rec.last
    tap = FeatureTap(model, LAY)
    with torch.no_grad():
        model._encode_clean(ids[:, :T], 0, torch.arange(T, device="cuda")[None], torch.ones(1, T, dtype=torch.bool, device="cuda"), new_cache(model))
    ref = tap.pop(); tap.close()
    err = ((feats.float() - ref.float()).norm(dim=-1) / ref.float().norm(dim=-1)).max().item()
    print(f"  {loop.__name__}: {T} positions, max relative error {err:.4f} (bf16 incremental vs full encode)", flush=True)

print("== 4 losslessness with a dependent, variable-length toy drafter")


class Toy:
    """n ~ U{1..8}; q_j = softmax(AR-ish logits of the anchor + noise keyed on d_{j-1}) -- deliberately wrong but valid."""
    feat_layers, native = [], True

    def draft(self, ctx, gen):
        n = int(torch.randint(1, 9, (1,), device="cuda", generator=gen).item())
        prev, ds, qs = ctx.ids[0, -1], [], []
        base = model.ar_head(model.encoder.embed_tokens(ctx.ids[:, -1:]))[0, 0].float()
        for _ in range(n):
            g = torch.Generator(device="cuda").manual_seed(int(prev.item()))
            q = (base + 3 * torch.randn(base.shape, device="cuda", generator=g)).softmax(-1)
            d = torch.multinomial(q, 1, generator=gen)[0]
            ds.append(d); qs.append(q); prev = d
        return torch.stack(ds), torch.stack(qs)


ctx_ids = prompts[2]
with torch.no_grad():
    h = model._encode_clean(ctx_ids[None], 0, torch.arange(ctx_ids.numel(), device="cuda")[None],
                            torch.ones(1, ctx_ids.numel(), dtype=torch.bool, device="cuda"), new_cache(model))
    p1 = model.ar_head(h[:, -1]).float().softmax(-1)[0]
NS = 4000
g = G(0)
ar = torch.stack([ar_sample(model, ctx_ids, max_new=2, eos=None, gen=g)[:2] for _ in range(NS)])
top1 = p1.argsort(descending=True)[:40]


def chi2_exact(s):
    f = torch.bincount(s, minlength=p1.numel()).float()
    o = torch.cat([f[top1], (NS - f[top1].sum())[None]])
    e = torch.cat([p1[top1], (1 - p1[top1].sum())[None]]) * NS
    return float(((o - e) ** 2 / e).sum())


def chi2_two(x, y):
    top = torch.bincount(torch.cat([x, y])).argsort(descending=True)[:40]
    fx, fy = torch.bincount(x, minlength=p1.numel()).float(), torch.bincount(y, minlength=p1.numel()).float()
    ox = torch.cat([fx[top], (NS - fx[top].sum())[None]]); oy = torch.cat([fy[top], (NS - fy[top].sum())[None]])
    e = (ox + oy) / 2
    m = e > 0
    return float((((ox - e) ** 2 + (oy - e) ** 2)[m] / e[m]).sum())


print(f"  AR control: token-1 chi2 {chi2_exact(ar[:, 0]):.1f}")
for loop in (shared_loop, native_loop):
    s = torch.stack([loop(model, ctx_ids, Toy(), max_new=2, eos=None, gen=g)[0][:2] for _ in range(NS)])
    print(f"  {loop.__name__}: token-1 chi2 {chi2_exact(s[:, 0]):.1f} | token-2 two-sample chi2 vs AR {chi2_two(s[:, 1], ar[:, 1]):.1f}", flush=True)
print("done")
