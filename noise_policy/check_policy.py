"""Correctness checks for EXP-003 v2, run before training.  python noise_policy/check_policy.py
 1 step 0 == CD5: zero-init policy returns z bit-for-bit and identical drafter logits (all 3 archs)
 2 gradients reach the policy (output layer at step 0, every tensor after one update); CD5 + Sigma weights unchanged
 3 no future information: the context c for a block is unchanged when every token at or after the anchor is replaced
 4 real loop: the hidden spec_sample hands the policy equals a clean causal pass's hidden at the last committed token,
   and the q used in the accept test is exactly CD5(z + f(z, c))
 5 fresh noise: training noise generators are disjoint from the eval z0 / z1 streams
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--target", "ar", "--max_rows", "3"]
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "noise_opt"))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import noise_opt as no  # noqa: E402
from policy import apply_policy, make_policy, policy_draft_fn  # noqa: E402
from scd.data import eval_prompts  # noqa: E402
from scd.spec import make_draft_fn, spec_sample  # noqa: E402

model, dc, st, BLOCK, ED = no.model, no.dc, no.st, no.BLOCK, no.ED
HDIM = model.encoder.norm.weight.shape[0]
res = {}
w_st0, w_model0 = no.wsum(st), no.wsum(model)

# ---- 1. step-0 reproduction
r = no.row_ids[0]
ids, _ = no.rows[r]
bl = no.by_row[r]
seq = ids[None].cuda(); T = seq.shape[1]
an_t = torch.tensor([b[1] for b in bl], device="cuda")[None]; A = an_t.shape[1]
z0 = torch.stack([b[2] for b in bl]).view(1, -1, ED)
cache, hfin = no.clean_pass(model, seq)
c = hfin[0, an_t[0] - 1][None]
with torch.no_grad():
    l_ref = no.student_logits(z0, an_t, cache, T)
    for arch in ("ctx_mlp", "ctxz_mlp", "tf"):
        net = make_policy(arch, HDIM).cuda()
        zp, _ = apply_policy(net, z0, c)
        res[f"1_{arch}_z_identical"] = bool(torch.equal(zp, z0))
        res[f"1_{arch}_logits_identical"] = bool(torch.equal(no.student_logits(zp, an_t, cache, T), l_ref))
        res[f"1_{arch}_params"] = sum(x.numel() for x in net.parameters())
print("hfin stats: mean |x| %.3f, std %.3f, per-token norm %.1f" % (c.abs().mean(), c.std(), c.norm(dim=-1).mean()), flush=True)

# ---- 2. gradients + frozen weights
PAR = model.ar_head(hfin[0, (an_t[0, :, None] + torch.arange(BLOCK, device="cuda") - 1).reshape(-1)]).float().softmax(-1).view(A, BLOCK, -1)
for arch in ("ctx_mlp", "ctxz_mlp", "tf"):
    net = make_policy(arch, HDIM).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for it in range(2):
        z = torch.randn(1, A * BLOCK, ED, device="cuda", dtype=torch.float64)
        zp, _ = apply_policy(net, z, c)
        q = no.student_logits(zp, an_t, cache, T).float().softmax(-1).view(A, BLOCK, -1)
        loss = no.wtv(0.5 * (q - PAR).abs().sum(-1)).mean()
        opt.zero_grad(); loss.backward()
        g = {n: (x.grad.norm().item() if x.grad is not None else 0.0) for n, x in net.named_parameters()}
        if it == 0:
            last = [n for n in g if n.startswith(("l2", "out"))]
            res[f"2_{arch}_step0_outlayer_grad"] = min(g[n] for n in last)
        else:
            res[f"2_{arch}_step1_min_grad_all"] = min(g.values())
        opt.step()
res["2_cd5_sigma_unchanged"] = (no.wsum(st) == w_st0) and (no.wsum(model) == w_model0)
res["2_cd5_requires_grad"] = any(x.requires_grad for x in st.parameters())

# ---- 3. no future information in c
g = torch.Generator().manual_seed(5)
an0 = an_t[0, A // 2].item()
seq2 = seq.clone()
seq2[0, an0:] = torch.randint(100, 30000, (T - an0,), generator=g).cuda()
_, hfin2 = no.clean_pass(model, seq2)
res["3_c_maxdiff_future_tokens_replaced"] = (hfin2[0, an0 - 1] - hfin[0, an0 - 1]).abs().max().item()
res["3_c_maxdiff_at_anchor_(should_be_>0)"] = (hfin2[0, an0] - hfin[0, an0]).abs().max().item()

# ---- 4. real loop: c and q
net = make_policy("tf", HDIM).cuda()
torch.nn.init.normal_(net.out.weight, std=0.05)  # non-trivial policy
rec = []
pdraft = policy_draft_fn(model, dc, st, net)
base = make_draft_fn(model, dc, st)


def recording(z, cache_, key_valid, block_pos, h=None):
    out = pdraft(z, cache_, key_valid, block_pos, h=h)
    zp, _ = apply_policy(net, z, h.reshape(1, 1, -1))
    expect = base(z + (zp - z), cache_, key_valid, block_pos)  # CD5(z + f(z, c)) computed independently
    rec.append((h.clone(), key_valid.shape[1], (out - expect).abs().max().item(),
                (out - base(z, cache_, key_valid, block_pos)).abs().max().item()))
    return out


recording.wants_h = True
pr = eval_prompts(no.tok, 1)[0].cuda()
out, stt = spec_sample(model, pr, recording, max_new=96, gen=torch.Generator(device="cuda").manual_seed(0))
full = torch.cat([pr, out])
_, hf = no.clean_pass(model, full[None])
dh = [(h[0] - hf[0, L - 1]).abs().max().item() / hf[0, L - 1].abs().max().item() for h, L, _, _ in rec]
res["4_rounds"] = len(rec)
res["4_c_rel_maxdiff_vs_clean_pass"] = max(dh)
res["4_q_vs_CD5(z+f)_maxdiff"] = max(r_[2] for r_ in rec)
res["4_q_vs_CD5(z)_mindiff_(should_be_>0)"] = min(r_[3] for r_ in rec)

# ---- 5. fresh noise: train z from torch.Generator('cuda').manual_seed(1_000_000 + step), eval z0 from mcal's cuda
# stream seed 1235 and z1 from CPU seed 99 -> distinct seeds; check numerically for the first 100 training steps
z0s = torch.stack([b[2] for b in no.blocks]).view(-1, BLOCK * ED)[:, :8].cuda()
hits = 0
for step_ in range(1, 101):
    zt = torch.randn(8, 16 * BLOCK, ED, device="cuda", dtype=torch.float64, generator=torch.Generator(device="cuda").manual_seed(1_000_000 + step_))
    zt = zt.view(-1, BLOCK * ED)[:, :8]
    hits += int((torch.cdist(zt, z0s) < 1e-9).any().item())
res["5_train_eval_noise_collisions_first100_steps"] = hits
res["2_cd5_sigma_unchanged_at_end"] = (no.wsum(st) == w_st0) and (no.wsum(model) == w_model0)
for k, v in res.items():
    print(f"{k:50s} {v}")
