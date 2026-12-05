"""Correctness checks (run once on a new machine / after touching scd/):
  1. our greedy speculative loop reproduces Sigma's generate_speculative token-for-token, and equals AR greedy
  2. packed multi-block drafting (training / offline eval) == Sigma's per-block _denoise_block
  3. a "student" made of all 26 layers drafts exactly like Sigma in the decoding loop
  4. speculative sampling is lossless: first-token frequencies match the AR head's p (chi-square vs an AR control)

  python scripts/check.py [--n_lossless 4000]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import BLOCK, ED, DraftConsts, clean_pass, draft_logits, load_sigma, new_cache, packed_positions  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_greedy, spec_sample  # noqa: E402
from scd.student import student_from_teacher  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n_lossless", type=int, default=4000)
a = p.parse_args()
torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
dc = DraftConsts(model)
prompts = eval_prompts(tok, 3)
teacher = make_draft_fn(model, dc)
dev = "cuda"


def ar_greedy(ids, n):
    kv = torch.ones(1, ids.numel(), dtype=torch.bool, device=dev)
    cache = new_cache(model)
    h = model._encode_clean(ids[None], 0, torch.arange(ids.numel(), device=dev)[None], kv, cache)
    out = []
    for i in range(n):
        t = model.ar_head(h[:, -1]).argmax(-1)
        out.append(t)
        kv = torch.cat([kv, torch.ones(1, 1, dtype=torch.bool, device=dev)], 1)
        h = model._encode_clean(t[:, None], ids.numel() + i, torch.tensor([[ids.numel() + i]], device=dev), kv, cache)
    return torch.cat(out)


print("== 1. greedy loop vs Sigma's generate_speculative, and vs AR greedy")
for ids in prompts:
    off, st = model.generate_speculative(ids[None], max_new_tokens=160, return_stats=True, generator=torch.Generator(device=dev).manual_seed(0))
    off = off[0, ids.numel():]
    mine, st2 = spec_greedy(model, ids, teacher, max_new=160, gen=torch.Generator(device=dev).manual_seed(0))
    ar = ar_greedy(ids, 160)
    print(f"  identical tokens: {torch.equal(off, mine)} | rounds {st['rounds']} vs {st2['rounds']} | "
          f"same as AR greedy for {int((mine == ar).cumprod(0).sum())}/{ar.numel()} tokens (later bf16 near-ties may differ)")

print("== 2. packed drafting vs per-block _denoise_block (expect argmax agree ~1.0, small bf16 logit diffs)")
ids = prompts[0]
seq = torch.cat([ids, ar_greedy(ids, 120)])[None]
anchors = torch.tensor([[ids.numel() + 5, ids.numel() + 40, ids.numel() + 90]], device=dev)
z = torch.randn(1, anchors.shape[1] * BLOCK, ED, device=dev, dtype=torch.float64)
pos = packed_positions(anchors)
with torch.no_grad():
    cache, _ = clean_pass(model, seq)
    packed = draft_logits(model, dc, model.encoder.layers, model.encoder.norm, z, anchors, cache, seq.shape[1])
    for j in range(anchors.shape[1]):
        an = int(anchors[0, j])
        c2 = new_cache(model)
        kv = torch.ones(1, an, dtype=torch.bool, device=dev)
        model._encode_clean(seq[:, :an], 0, torch.arange(an, device=dev)[None], kv, c2)
        sl = slice(j * BLOCK, (j + 1) * BLOCK)
        ref = model._denoise_block(z[:, sl], dc.gamma, c2, kv, pos[:, sl], dc.E, None, 1.0)[0]
        pk = packed[:, sl]
        print(f"  anchor {an}: argmax agree {(pk.argmax(-1) == ref.argmax(-1)).float().mean():.3f}, "
              f"max|dlogit| {(pk - ref).abs().max():.3f} (logit scale {ref.abs().max():.1f})")

    print("== 3. 26-layer student == Sigma's drafter in the loop")
    st26 = student_from_teacher(model, list(range(26))).cuda().to(torch.bfloat16)
    a_t = teacher(z[:, :BLOCK], c2, kv, pos[:, -BLOCK:])
    a_s = make_draft_fn(model, dc, st26)(z[:, :BLOCK], c2, kv, pos[:, -BLOCK:])
    print(f"  argmax agree {(a_t.argmax(-1) == a_s.argmax(-1)).float().mean():.3f}, max|dlogit| {(a_t - a_s).abs().max():.4f}")
    del st26

print(f"== 4. losslessness at T=1 ({a.n_lossless} samples of the first token; chi2 df=40: mean 40, sd 8.9)")
ctx = prompts[1]
with torch.no_grad():
    kv = torch.ones(1, ctx.numel(), dtype=torch.bool, device=dev)
    h = model._encode_clean(ctx[None], 0, torch.arange(ctx.numel(), device=dev)[None], kv, new_cache(model))
    pr = model.ar_head(h[:, -1]).float().softmax(-1)[0]
g = torch.Generator(device=dev).manual_seed(0)
N = a.n_lossless
spec = torch.stack([spec_sample(model, ctx, teacher, max_new=2, eos=None, gen=g)[0][0] for _ in range(N)])
arx = torch.stack([ar_sample(model, ctx, max_new=1, eos=None, gen=g)[0] for _ in range(N)])
top = pr.argsort(descending=True)[:40]


def chi2(samples):
    f = torch.bincount(samples, minlength=pr.numel()).float() / N
    o = torch.cat([f[top], (1 - f[top].sum())[None]]) * N
    e = torch.cat([pr[top], (1 - pr[top].sum())[None]]) * N
    return float(((o - e) ** 2 / e).sum())


print(f"  chi2 spec {chi2(spec):.1f} | chi2 AR control {chi2(arx):.1f}  (both should look like draws from chi2_40)")
