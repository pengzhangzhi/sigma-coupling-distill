"""Gate 1: parity with the official z-lab DFlash2 code (imported from its repo path /work/zp70/z-lab-dflash) and with
the SpecForge selector scoring used by the training objective.

  python baselines/dflash2/check_parity.py

Checks (same weights, same inputs; fp32 unless stated):
  rope      draft rotary (Qwen3RotaryEmbedding, yarn from Sigma's config) == Sigma's own rotary
  init      SpecForge init: every conv is the identity, selector scores == unary logits
  packed    our packed multi-block training forward == official DFlash2DraftModel.forward, block by block
  incr      our incremental inference (draft KV cache of context, 2 rounds) == official forward with DynamicCache as
            in official dflash_generate (cache update + crop)
  selector  causal_head transitions (used for inference q) == official CandidateSelector.select q rows along the
            official sampled path (temperature 1)
  loss      our dflash2_loss == literal reference (SpecForge score_candidates + per-position loops)
"""
import importlib.util
import os
import sys
import types

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from baselines.dflash2 import model as M  # noqa: E402
from causal_head.head import CandidateSelector as _CS  # noqa: E402
from scd.sigma import load_sigma  # noqa: E402


def load_file(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


OFF = load_file("zlab_dflash_model", "/work/zp70/z-lab-dflash/dflash/model.py")  # the official repo, not our copy
init_stub = types.ModuleType("transformers.initialization")
init_stub.zeros_, init_stub.ones_ = torch.nn.init.zeros_, torch.nn.init.ones_
init_stub.normal_ = lambda t, std: torch.nn.init.normal_(t, std=std)
sys.modules["transformers.initialization"] = init_stub
import transformers  # noqa: E402
transformers.initialization = init_stub
SF = load_file("sf_cs", "/work/zp70/baseline_src/SpecForge/specforge/modeling/draft/heads/candidate_selector.py")

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_cudnn_sdp(False)
dev = "cuda"
tok, sigma = load_sigma()
E = sigma.encoder.embed_tokens.weight.float()
head = torch.nn.Linear(3072, sigma.config.vocab_size, bias=False).to(dev)
head.weight.data.copy_(sigma.ar_head.weight.float())
res = {}


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


# ---- rope
pos = torch.arange(3000, device=dev)[None]
ours = M.build_draft(sigma.config, init=True).to(dev)
c1, s1 = ours.rotary_emb(torch.zeros(1, device=dev), pos)
c2, s2 = sigma.encoder.rotary_emb(pos, torch.float32)
res["rope_maxabs"] = max(float((c1 - c2).abs().max()), float((s1 - s2).abs().max()))

# ---- init: identity convs and pair term 0
x = torch.randn(4, M.BLOCK, 3072, device=dev)
cv = ours.layers[0].attention_conv
y, ker = cv.prepare(x)
res["init_conv_identity_maxabs"] = max(float((y - x).abs().max()), float((cv.finish(x, ker) - x).abs().max()))
hcs = torch.randn(10, 3072, device=dev)
un, cand = torch.randn(10, 16, device=dev), torch.randint(0, 131072, (10, 16), device=dev)
pr = torch.randint(0, 131072, (10,), device=dev)
cs = ours.candidate_selector
sc = un + torch.einsum("nr,nkr->nk", cs.predecessor_codebook(pr) * cs.hidden_projection(hcs), cs.successor_codebook(cand))
res["init_selector_pairterm_maxabs"] = float((sc - un).abs().max())

# ---- random non-trivial weights (convs / successor non-zero) shared by ours and the official model
torch.manual_seed(1)
with torch.no_grad():
    for n, p_ in ours.named_parameters():
        if "norm" in n:
            p_.copy_(1 + 0.1 * torch.randn_like(p_))
        elif "base_kernel" in n:
            p_.copy_(torch.randn_like(p_) * 0.5)
        else:
            p_.normal_(0, 0.02)
off = OFF.DFlash2DraftModel(M.make_config(sigma.config)).to(dev)
missing = off.load_state_dict(ours.state_dict(), strict=True)
ours.eval(); off.eval()

# ---- packed forward vs official, block by block
B, T, A = 2, 120, 3
feats = torch.randn(B, T, 5 * 3072, device=dev)
ids = torch.randint(100, 131072, (B, T), device=dev)
apos = torch.tensor([[10, 47, 90], [5, 60, 100]], device=dev)
lens = torch.tensor([T, 110], device=dev)
blk = torch.full((B, A, M.BLOCK), M.MASK_ID, device=dev)
blk[:, :, 0] = ids.gather(1, apos)
valid_ctx = torch.arange(T, device=dev)[None] < lens[:, None]
emb = torch.nn.Embedding.from_pretrained(E)
with torch.no_grad():
    hp = M.packed_forward(ours, emb, feats, blk, apos, valid_ctx)
    err = 0.0
    for b in range(B):
        for i in range(A):
            p0 = int(apos[b, i])
            ho = off(position_ids=torch.arange(p0 + M.BLOCK, device=dev)[None], noise_embedding=F.embedding(blk[b:b + 1, i], E),
                     target_hidden=feats[b:b + 1, :p0])
            err = max(err, rel(hp[b, i], ho[0]))
res["packed_vs_official_relmax"] = err

# ---- incremental inference vs official cache usage (2 rounds)
inc = M.IncrementalDrafter(ours, types.SimpleNamespace(encoder=types.SimpleNamespace(embed_tokens=emb)))
seq = ids[:1]
f1 = feats[:1]
cache = OFF._make_cache(off.config) if hasattr(OFF.DynamicCache, "activate_past_recording") else OFF.DynamicCache()
err_inc, err_full = 0.0, 0.0
with torch.no_grad():
    prev_start = 0
    for N in (50, 77):  # committed length; anchor at N-1
        start = N - 1
        mine = inc.hidden(seq[:, :N], f1)
        th = f1[:, prev_start:start]
        noise = F.embedding(torch.cat([seq[:, start:N], torch.full((1, 32), M.MASK_ID, device=dev)], 1), E)
        ho = off(target_hidden=th, noise_embedding=noise, position_ids=torch.arange(prev_start, start + M.BLOCK, device=dev)[None],
                 past_key_values=cache, use_cache=True)[:, 1 - M.BLOCK:, :]
        cache.crop(start)
        prev_start = start
        full = off(target_hidden=f1[:, :start], noise_embedding=noise, position_ids=torch.arange(start + M.BLOCK, device=dev)[None])[0, 1:]
        err_inc, err_full = max(err_inc, rel(mine, ho[0])), max(err_full, rel(mine, full))
res["incremental_vs_official_cache_relmax"] = err_inc
res["incremental_vs_official_nocache_relmax"] = err_full

# ---- selector q: causal_head transitions vs official select (T=1), along the official path
with torch.no_grad():
    hn = mine[None]  # [1,32,H]
    lg = off.compute_logits(hn, head).float()
    torch.manual_seed(5)
    path, cands, qrows = off.candidate_selector.select(hn, lg, seq[:, 76], 1.0)
    unary = torch.gather(lg[0], 1, cands[0])
    S = _CS.transitions(off.candidate_selector, hn[0], unary, cands[0], seq[0, 76])  # [32,K,K]
    idx = (cands[0] == path[0][:, None]).long().argmax(1)
    prev = torch.cat([idx.new_zeros(1), idx[:-1]])
    q_mine = S.float().softmax(-1)[torch.arange(32, device=dev), prev]
    res["selector_q_vs_official_maxabs"] = float((q_mine - qrows[0]).abs().max())

# ---- loss vs literal reference (SpecForge score_candidates, per-position loop)
torch.manual_seed(7)
N, gamma = 64, 7.0
hid = torch.randn(N, 3072, device=dev)
with torch.no_grad():
    lgt = off.compute_logits(hid, head).float()
labels = torch.where(torch.rand(N, device=dev) < 0.6, lgt.topk(16, -1).indices[:, 3], torch.randint(0, 131072, (N,), device=dev))
preds = torch.randint(0, 131072, (N,), device=dev)
valid = torch.rand(N, device=dev) < 0.9
w = M.slot_weights(gamma, 32, dev).repeat(2)
loss, st = M.dflash2_loss(ours, head, hid, labels, preds, valid, w, 1.0, chunk=24)
sfc = SF.CandidateSelector(hidden_size=3072, vocab_size=131072, state_rank=256, top_k=16, initializer_range=0.02).to(dev)
sfc.predecessor_codebook.data.copy_(ours.candidate_selector.predecessor_codebook.weight)
sfc.successor_codebook.data.copy_(ours.candidate_selector.successor_codebook.weight)
sfc.hidden_projection.weight.data.copy_(ours.candidate_selector.hidden_projection.weight)
with torch.no_grad():
    lg_ = ours.compute_logits(hid, head).float()
    num_u = num_s = den = 0.0
    for n in range(N):
        wn = float(w[n]) * float(valid[n])
        den += wn
        num_u += wn * float(F.cross_entropy(lg_[n:n + 1], labels[n:n + 1]))
        vals, ids_ = torch.topk(lg_[n], 16)
        scr = sfc.score_candidates(candidate_ids=ids_[None], unary_logits=vals[None], hidden_states=hid[n:n + 1], predecessor_ids=preds[n:n + 1])
        hitn = (ids_ == labels[n]).nonzero()
        if len(hitn):
            num_s += wn * float(F.cross_entropy(scr, hitn[0]))
    ref = num_u / den + num_s / den
res["loss_ours"], res["loss_ref"] = float(loss), ref
res["loss_reldiff"] = abs(float(loss) - ref) / abs(ref)

for k, v in res.items():
    print(f"{k:42s} {v:.3e}")
ok = (res["rope_maxabs"] < 1e-4 and res["init_conv_identity_maxabs"] == 0 and res["init_selector_pairterm_maxabs"] == 0
      and res["packed_vs_official_relmax"] < 1e-4 and res["incremental_vs_official_cache_relmax"] < 1e-4
      and res["incremental_vs_official_nocache_relmax"] < 1e-4 and res["selector_q_vs_official_maxabs"] < 1e-5
      and res["loss_reldiff"] < 1e-5)
print("PARITY", "PASS" if ok else "FAIL")
