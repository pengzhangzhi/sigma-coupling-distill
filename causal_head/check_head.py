"""Correctness checks for the causal head.
  1. spec_sample_q (head loop) with a plain backbone drafter == scd.spec.spec_sample token-for-token (same verify logic)
  2. vectorised K x K transitions == DFlash2's verbatim sequential CandidateSelector.select (q rows along its path),
     and teacher-forced pair_scores (training) == the same scores
  3. Gumbel chain sampler: returned q rows are the rows the path was drawn from; empirical (slot0, slot1) frequencies
     match the exact chain probabilities
  4. at DFlash2 init (std 0.02) the head ~= top-K truncation of the backbone
  5. end-to-end losslessness at T=1 with a strongly perturbed head: joint law of the first two committed tokens of
     spec_sample_q == AR sampling (two-sample chi-square)
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from head import CandidateSelector, make_head_draft_fn, sample_chain  # noqa: E402
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import BLOCK, ED, DraftConsts, load_sigma, new_cache, run_layers  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_sample  # noqa: E402
from scd.student import load_student  # noqa: E402
from spec_head import plain_draft_adapter, spec_sample_q  # noqa: E402

N_LOSSLESS = int(os.environ.get("N_LOSSLESS", 4000))
torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
dc = DraftConsts(model)
prompts = eval_prompts(tok, 3)
bb, _ = load_student(model, "data/cd5_tv_60k.pt")
V, H = model.config.vocab_size, model.config.hidden_size
G = lambda s: torch.Generator(device="cuda").manual_seed(s)
ok = True


def report(name, cond, msg):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {msg}", flush=True)


print("== 1. head loop with a plain drafter == spec_sample")
plain = make_draft_fn(model, dc, bb)
for i, pr in enumerate(prompts):
    o1, s1 = spec_sample(model, pr, plain, max_new=160, gen=G(i))
    o2, s2 = spec_sample_q(model, pr, plain_draft_adapter(plain), max_new=160, gen=G(i))
    report(f"prompt {i}", torch.equal(o1, o2) and s1 == s2, f"tokens equal {torch.equal(o1, o2)}, rounds {s1['rounds']}/{s2['rounds']}")

print("== 2. vectorised transitions == DFlash2 sequential select; training scores == same")
torch.manual_seed(0)
hd = CandidateSelector(V, H, init_std=0.15).cuda()  # large init so the pair term matters
pr = prompts[0]
with torch.no_grad():
    cache = new_cache(model)
    P = pr.numel()
    kv = torch.ones(1, P, dtype=torch.bool, device="cuda")
    model._encode_clean(pr[None], 0, torch.arange(P, device="cuda")[None], kv, cache)
    z = torch.randn(1, BLOCK, ED, device="cuda", dtype=torch.float64, generator=G(5))
    bpos = (P + torch.arange(BLOCK, device="cuda"))[None]
    mask = torch.ones(1, 1, BLOCK, P + BLOCK, dtype=torch.bool, device="cuda")
    h, _ = run_layers(model, bb.layers, dc.inputs(z), bpos, mask, cache)
    hn = bb.norm(h)
    lg = dc.logits(hn, z)
    anchor = pr[-1]
    torch.manual_seed(1)
    path_tok, cand_ref, q_ref, unary_ref = hd.select_reference(hn.float(), lg, anchor[None], 1.0)
    S = hd.transitions(hn[0], unary_ref[0], cand_ref[0], anchor)
    idx = (cand_ref[0] == path_tok[0][:, None]).float().argmax(-1)
    prev = torch.cat([idx.new_zeros(1), idx[:-1]])
    q_vec = S.softmax(-1)[torch.arange(BLOCK), prev]
    report("q rows along DFlash2 path", torch.allclose(q_vec, q_ref[0], atol=1e-5), f"max|dq| {(q_vec - q_ref[0]).abs().max():.2e}")
    pred = torch.cat([anchor[None], path_tok[0, :-1]])[None]
    s_tf = hd.pair_scores(hn, unary_ref, cand_ref, pred)[0]
    report("teacher-forced scores", torch.allclose(s_tf.softmax(-1), q_ref[0], atol=1e-5), f"max|dq| {(s_tf.softmax(-1) - q_ref[0]).abs().max():.2e}")
    pair_mag = (S - unary_ref[0][:, None, :]).abs().mean().item()
    print(f"  (pair-term mean |score| {pair_mag:.2f}: the head actually changes q)")

print("== 3. Gumbel chain sampler")
with torch.no_grad():
    Sx = torch.randn(BLOCK, 16, 16, device="cuda") * 2
    Sx[0] = Sx[0, :1].expand(16, 16)  # slot-0 rows identical, as in transitions()
    g = G(11)
    path, q = sample_chain(Sx, g)
    prev = torch.cat([path.new_zeros(1), path[:-1]])
    report("returned q == sampled rows", torch.allclose(q, Sx.softmax(-1)[torch.arange(BLOCK), prev]), "")
    N = 30000
    cnt = torch.zeros(16, 16)
    for _ in range(N):
        pth, _ = sample_chain(Sx, g)
        cnt[pth[0], pth[1]] += 1
    exact = (Sx[0, 0].softmax(-1)[:, None] * Sx[1].softmax(-1)).cpu()
    tv = 0.5 * (cnt / N - exact).abs().sum().item()
    e = exact * N
    m = e > 5
    chi = (((cnt - e) ** 2 / e)[m]).sum().item()
    report("joint(slot0, slot1)", chi < m.sum().item() + 4 * (2 * m.sum().item()) ** 0.5, f"TV {tv:.4f}, chi2 {chi:.1f} on {int(m.sum())} cells")

print("== 4. DFlash2 init (std 0.02) ~= top-K truncated backbone")
with torch.no_grad():
    torch.manual_seed(0)
    h0 = CandidateSelector(V, H).cuda()
    un, ca = h0.candidates(lg[0])
    q0 = h0.transitions(hn[0], un, ca, anchor).softmax(-1)
    qt = un.softmax(-1)[:, None, :]
    report("init == truncation", (q0 - qt).abs().max() < 2e-2, f"max|dq| {(q0 - qt).abs().max():.2e}")
    mass = lg[0].softmax(-1).gather(1, ca).sum(-1)
    print(f"  backbone q-mass in top-16 per slot: mean {mass.mean():.3f}, min {mass.min():.3f}")

print(f"== 5. losslessness at T=1 (joint of first two tokens, {N_LOSSLESS} samples each)")
torch.manual_seed(2)
hp = CandidateSelector(V, H, init_std=0.08).cuda().requires_grad_(False)
fn = make_head_draft_fn(model, dc, bb, hp)
ctx = prompts[1]
g = G(0)
sp, ar = [], []
acc1 = 0
for _ in range(N_LOSSLESS):
    o, st = spec_sample_q(model, ctx, fn, max_new=2, eos=None, gen=g)
    sp.append(o[:2]); acc1 += st["accepted"]
for _ in range(N_LOSSLESS):
    ar.append(ar_sample(model, ctx, max_new=2, eos=None, gen=g))
sp, ar = torch.stack(sp).cpu(), torch.stack(ar).cpu()
key = lambda x: x[:, 0] * V + x[:, 1]
ks, ka = key(sp), key(ar)
u, c = torch.unique(torch.cat([ks, ka]), return_counts=True)
top = u[c.argsort(descending=True)[:40]]
cs = torch.stack([(ks == t).sum() for t in top] + [(~torch.isin(ks, top)).sum()]).float()
cr = torch.stack([(ka == t).sum() for t in top] + [(~torch.isin(ka, top)).sum()]).float()
mm = (cs + cr) > 0
chi = (((cs - cr) ** 2 / (cs + cr))[mm]).sum().item()
df = int(mm.sum()) - 1
print(f"  accepted drafts per round (of max 2): {acc1 / N_LOSSLESS:.2f}; first-token distinct {sp[:, 0].unique().numel()}")
report("joint(t1,t2) spec vs AR", chi < df + 4 * (2 * df) ** 0.5, f"two-sample chi2 {chi:.1f}, df {df} (mean {df}, sd {(2 * df) ** 0.5:.1f})")
print("ALL PASS" if ok else "SOME CHECK FAILED")
