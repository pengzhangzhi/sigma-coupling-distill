"""Gate 1: parity of the port with the official DeepSpec EAGLE-3 code (imported from /work/zp70/DeepSpec, unmodified).

 A. Small config (H=256, 4 heads / 2 kv, 1 draft layer, V=1000, 5 target layers): same weights + same inputs ->
    official Qwen3Eagle3Model forward (step 0, TTT step 1 through its DynamicCache + flex mask) vs port, and official
    compute_eagle3_loss (all 7 TTT steps, flex_attention, fused Triton loss) vs port ttt_loss: loss and every gradient.
    fp32 and bf16, batch 1 and batch 2 (padded).
 B. On Sigma (real dims, random draft weights): the inference drafter's chain logits with teacher-forced tokens equal
    the TTT training forward's step-k logits at the same start position (training/inference consistency), both loops'
    feature layouts.

  python baselines/eagle3/parity.py
"""
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
DS = "/work/zp70/DeepSpec/"
for name in ["deepspec", "deepspec.modeling", "deepspec.modeling.eagle3"]:  # skip package __init__s (gemma4 needs tf 5)
    m = types.ModuleType(name); m.__path__ = [DS + name.replace(".", "/")]; sys.modules[name] = m
from deepspec.modeling.eagle3.loss import compute_eagle3_loss  # noqa: E402
from deepspec.modeling.eagle3.qwen3.modeling import Qwen3Eagle3Model  # noqa: E402
from transformers import DynamicCache, Qwen3Config  # noqa: E402

from baselines.eagle3.model import Eagle3Draft, ttt_loss  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


def small(dtype, B):
    torch.manual_seed(0)
    H, V, T = 256, 1000, 40
    cfg = Qwen3Config(vocab_size=V, hidden_size=H, intermediate_size=512, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, rope_theta=10000.0, attention_bias=False)
    cfg.target_layer_ids, cfg.ttt_length, cfg.step_loss_decay, cfg.draft_num_hidden_layers = [1, 3, 5, 7, 9], 7, 0.8, 1
    cfg.num_target_layers, cfg.tie_word_embeddings = 12, False
    cfg._attn_implementation = "flex_attention"
    off = Qwen3Eagle3Model(cfg).to(dev, dtype)
    with torch.no_grad():  # randomize norms too so they are actually tested
        for n, p in off.named_parameters():
            if "norm" in n:
                p.add_(0.1 * torch.randn_like(p))
    port = Eagle3Draft(H, 4, 2, 64, 512, 1e-6, 5).to(dev, dtype)
    sd = {k: v for k, v in off.state_dict().items() if not k.startswith(("embed_tokens", "lm_head", "rotary"))}
    port.load_state_dict(sd)

    def rope(pos, dt):
        return off.rotary_emb(torch.empty(0, device=dev, dtype=dt), pos)

    lens = [T, T - 9][:B]
    ids = torch.randint(0, V, (B, T), device=dev)
    am = torch.zeros(B, T, dtype=torch.long, device=dev)
    lm = torch.zeros(B, T, dtype=torch.long, device=dev)
    for b, L in enumerate(lens):
        am[b, :L] = 1
        lm[b, 6:L] = 1  # "reply" tokens
    feats = torch.randn(B, T, 5 * H, device=dev, dtype=dtype)
    hlast = torch.randn(B, T, H, device=dev, dtype=dtype)
    out = {}

    # forward, step 0 and step 1 (official through its DynamicCache, sdpa-free flex path)
    pos = torch.arange(T, device=dev)[None].expand(B, T)
    cur = torch.cat([ids[:, 1:], torch.zeros_like(ids[:, :1])], 1)
    with torch.no_grad():
        pkv = DynamicCache()
        o0 = off(hidden_states=feats, input_ids=cur, attention_mask=am, position_ids=pos, past_key_values=pkv,
                 use_cache=True, return_logits=True, rope_cache_step_offset=True)
        # port step 0 (pure causal)
        lay = port.layers[0]
        h = port.fc(feats)
        cos, sin = rope(pos, dtype)
        q, k, v = lay.self_attn.qkv(lay.pre(off.embed_tokens(cur), h), cos, sin)
        causal = pos[0][:, None] >= pos[0][None, :]
        p0 = lay.post(h, lay.self_attn.out(q, k, v, causal))
        valid = am.bool()
        out["fwd step0 hidden"] = rel(p0[valid], o0.hidden_states[valid])

    # loss + grads over all 7 TTT steps
    m0 = lm.clone().float()
    m0[torch.arange(B), am.sum(1) - 1] = 0
    batch = {"input_ids": ids, "attention_mask": am, "loss_mask": lm, "target_hidden_states": feats,
             "target_last_hidden_states": hlast}
    lo = compute_eagle3_loss(model=off, batch=batch, ttt_length=7, step_loss_decay=0.8)
    lo.backward()
    with torch.no_grad():
        tab = off.lm_head(hlast).reshape(B * T, V)
        tidx = torch.arange(B * T, device=dev).view(B, T)
        tidx = torch.cat([tidx, tidx[:, -1:]], 1)
    lp, st = ttt_loss(port, feats, ids, m0.bool(), torch.full((B,), float(B * T), device=dev), tab, tidx,
                      off.embed_tokens, off.lm_head.weight, rope, 7, 0.8, chunk=37)
    lp.backward()
    out["loss official"] = lo.item(); out["loss port"] = lp.item()
    worst = max(rel(pp.grad, op.grad) for (n, op), pp in
                zip([(n, x) for n, x in off.named_parameters() if n in sd], [port.state_dict(keep_vars=True)[n] for n in sd]))
    out["max grad rel err"] = worst
    return out


print("== A. official DeepSpec Qwen3Eagle3Model / compute_eagle3_loss vs port (small config)")
for dt in [torch.float32, torch.bfloat16]:
    for B in [1, 2]:
        r = small(dt, B)
        print(f"  {str(dt):15s} B={B}: " + " | ".join(f"{k} {v:.3e}" if 'err' in k or 'hidden' in k else f"{k} {v:.6f}"
                                                         for k, v in r.items()), flush=True)

# ---------------------------------------------------------------------------------------------------------------------
print("== B. inference drafter == TTT training forward (Sigma dims, random draft weights)")
from baselines.common.loop import FeatureTap, Ctx  # noqa: E402
from baselines.eagle3.drafter import Eagle3Drafter  # noqa: E402
from baselines.eagle3.model import TARGET_LAYERS, sigma_rope, SoftCEHead  # noqa: E402
from scd.data import load_rows  # noqa: E402
from scd.sigma import clean_pass, load_sigma  # noqa: E402

tok, model = load_sigma()
torch.manual_seed(0)
dm = Eagle3Draft.for_sigma(model).to(dev, torch.bfloat16)
ck = os.path.join(os.environ.get("TMPDIR", "/tmp"), "eagle3_rand.pt")
torch.save({"draft": dm.state_dict(), "layers": TARGET_LAYERS, "step": 0}, ck)
dr = Eagle3Drafter(model, ck, depth=7)
row = load_rows("onpolicy_heldout.pt")[3]
ids = row[0][: row[1] + 60].cuda()[None]
tap = FeatureTap(model, TARGET_LAYERS)
with torch.no_grad():
    _, hfin = clean_pass(model, ids)
    feats = tap.pop()
tap.close()
T = ids.shape[1]
N = row[1] + 20  # ctx = first N tokens (anchor = ids[N-1]); chain predicts tokens N.. N+6
# TTT forward: capture step-k logits at start position i = N-2 by hooking SoftCEHead inputs
cap = {}
orig = SoftCEHead.apply


def spy(hn, W, tab, tidx, w, chunk):
    cap.setdefault("h", []).append(hn.detach())
    return orig(hn, W, tab, tidx, w, chunk)


import baselines.eagle3.model as M  # noqa: E402
M.SoftCEHead.apply = staticmethod(spy)
m0 = torch.zeros(1, T, dtype=torch.bool, device=dev); m0[0, N - 2:N + 5] = True  # step k sees i = N-2-k .. N+4-k
tab = model.ar_head(hfin[0]); tidx = torch.cat([torch.arange(T, device=dev), torch.tensor([T - 1], device=dev)])[None]
with torch.no_grad():
    M.ttt_loss(dm, feats, ids, m0, torch.ones(1, device=dev), tab, tidx, model.encoder.embed_tokens,
               model.ar_head.weight, sigma_rope(model), 7, 0.8)
del M.SoftCEHead.apply
ttt_q = torch.stack([model.ar_head(h[k]).float().softmax(-1) for k, h in enumerate(cap["h"])])  # start i=N-2: token N+k


for loopname, clen in [("shared", N), ("native", N - 1)]:
    ctx = Ctx(model, ids[:, :N].clone(), None, None, feats[:, :clen])
    dr.reset(ctx)
    real_mult = torch.multinomial
    forced = iter(ids[0, N:N + 7].tolist())
    torch.multinomial = lambda q, n, generator=None: torch.tensor([[next(forced)]], device=dev)
    try:
        d, q = dr.draft(ctx, None)
    finally:
        torch.multinomial = real_mult
    tv = 0.5 * (q - ttt_q[: q.shape[0]]).abs().sum(-1)
    print(f"  {loopname:6s} loop: chain {q.shape[0]} tokens; TV(drafter q_j, TTT step-j q) per j: "
          + " ".join(f"{x:.4f}" for x in tv.tolist()), flush=True)
# incremental: draft at N, then extend to N+3 (as after 2 accepted + bonus), compare with fresh drafter at N+3
ctx = Ctx(model, ids[:, :N].clone(), None, None, feats[:, :N]); dr.reset(ctx)
g = torch.Generator(device=dev).manual_seed(0)
dr.draft(ctx, g)
ctx2 = Ctx(model, ids[:, :N + 3].clone(), None, None, feats[:, :N + 3])
g1 = torch.Generator(device=dev).manual_seed(1); d1, q1 = dr.draft(ctx2, g1)
dr.reset(ctx2); g2 = torch.Generator(device=dev).manual_seed(1); d2, q2 = dr.draft(ctx2, g2)
print(f"  incremental cache vs fresh prefill: same tokens {bool((d1 == d2).all())}, max TV {0.5 * (q1 - q2).abs().sum(-1).max():.2e}")
