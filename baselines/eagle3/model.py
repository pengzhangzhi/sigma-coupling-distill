"""EAGLE-3 draft head for Sigma: a port of DeepSpec's `Qwen3Eagle3Model` (deepspec/modeling/eagle3/qwen3/modeling.py)
and of its training-time-test loss (`compute_eagle3_loss`, deepspec/modeling/eagle3/loss.py).

Architecture (identical parameter names to the official module, so state dicts load across for the parity gate):
  fc                 Linear(5H -> H): fuses the OUTPUTS of 5 target layers (low ... high)
  layers.0           one decoder layer whose attention reads cat(input_layernorm(embed(token)), hidden_norm(hidden)) [2H]
                     (q/k/v: 2H -> heads; Qwen3-style q_norm/k_norm; o_proj; SwiGLU MLP at Sigma's width)
  norm               own RMSNorm (not inherited from the target; DeepSpec)
  embed_tokens / lm_head = Sigma's frozen `encoder.embed_tokens` / `ar_head` (references, never trained or saved).

Position i of the draft sequence holds (target feature of token i, embedding of token i+1) and predicts token i+2.
TTT step k re-feeds the step-(k-1) output hidden at the same i with token i+1+k and RoPE position i+k; its attention sees
the step-0 keys at positions <= i plus the keys of steps 1..k at position i (DeepSpec's `create_eagle3_attention_mask`).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_LAYERS = [1, 7, 12, 18, 23]  # DeepSpec rule (Qwen3 36L: 1,9,17,25,33; 40L: 1,10,19,28,37): 1 .. N-3, 5 evenly
TTT_LENGTH = 7
STEP_LOSS_DECAY = 0.8


class RMSNorm(nn.Module):  # == Qwen3RMSNorm / Sigma's NLCDRMSNorm
    def __init__(self, n, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.variance_epsilon = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dt)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attn(nn.Module):
    def __init__(self, H, nh, nkv, hd, eps):
        super().__init__()
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.q_proj = nn.Linear(2 * H, nh * hd, bias=False)
        self.k_proj = nn.Linear(2 * H, nkv * hd, bias=False)
        self.v_proj = nn.Linear(2 * H, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, H, bias=False)
        self.q_norm = RMSNorm(hd, eps)
        self.k_norm = RMSNorm(hd, eps)

    def qkv(self, x, cos, sin):
        """x [B,L,2H], cos/sin [B,L,hd] -> q [B,nh,L,hd], k/v [B,nkv,L,hd] (normed, rotated)."""
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, L, -1, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, L, -1, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(B, L, -1, self.hd).transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s, v

    def out(self, q, k, v, mask):
        g = self.nh // self.nkv
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), attn_mask=mask,
                                           scale=self.hd ** -0.5)
        B, _, L, _ = o.shape
        return self.o_proj(o.transpose(1, 2).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, H, I):
        super().__init__()
        self.gate_proj = nn.Linear(H, I, bias=False)
        self.up_proj = nn.Linear(H, I, bias=False)
        self.down_proj = nn.Linear(I, H, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, H, nh, nkv, hd, I, eps):
        super().__init__()
        self.self_attn = Attn(H, nh, nkv, hd, eps)
        self.mlp = MLP(H, I)
        self.hidden_norm = RMSNorm(H, eps)
        self.input_layernorm = RMSNorm(H, eps)
        self.post_attention_layernorm = RMSNorm(H, eps)

    def pre(self, emb, hidden):
        return torch.cat((self.input_layernorm(emb), self.hidden_norm(hidden)), -1)

    def post(self, hidden, attn_out):
        h = hidden + attn_out
        return h + self.mlp(self.post_attention_layernorm(h))


class Eagle3Draft(nn.Module):
    def __init__(self, H=3072, nh=32, nkv=8, hd=128, I=9216, eps=1e-5, n_feat=5, init_std=0.02):
        super().__init__()
        self.cfg = dict(H=H, nh=nh, nkv=nkv, hd=hd, I=I, eps=eps, n_feat=n_feat)
        self.fc = nn.Linear(n_feat * H, H, bias=False)
        self.layers = nn.ModuleList([Layer(H, nh, nkv, hd, I, eps)])
        self.norm = RMSNorm(H, eps)
        for m in self.modules():  # Qwen3PreTrainedModel._init_weights: Linear ~ N(0, initializer_range=0.02)
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_std)

    @classmethod
    def for_sigma(cls, model, n_feat=len(TARGET_LAYERS)):
        c = model.config
        return cls(c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.intermediate_size,
                   c.rms_norm_eps, n_feat)


def sigma_rope(model):
    """RoPE = the target's own (DeepSpec builds the draft config as a deep copy of the target config): Sigma's YaRN.
    Sigma's llama-4 query scaling is the identity below position 16384 and is omitted."""
    rot = model.encoder.rotary_emb

    def f(pos, dtype):  # pos [B,L]
        with torch.autocast("cuda", enabled=False):
            return rot(pos, dtype)
    return f


# ---------------------------------------------------------------------------------------------------------------------
# loss: soft cross-entropy against the target distribution, through the frozen full-vocab head, chunked, without
# keeping fp32 log-probs (same idea as DeepSpec's Triton FusedLogSoftmaxLoss; same math)

class SoftCEHead(torch.autograd.Function):
    """sum_n w_n * CE(softmax(tlogits[tidx_n]), log_softmax(hn_n @ W^T)).  Also returns per-row (top-1 agreement,
    1 - TV(draft, target)) as non-differentiable outputs. Saves the bf16 draft logits (like DeepSpec)."""

    @staticmethod
    def forward(ctx, hn, W, tab, tidx, w, chunk):
        lgs, loss = [], hn.new_zeros((), dtype=torch.float32)
        agree, acc = [], []
        for s in range(0, hn.shape[0], chunk):
            lg = hn[s:s + chunk] @ W.t()
            lf = lg.float()
            logp = lf - lf.logsumexp(-1, keepdim=True)
            t = tab[tidx[s:s + chunk]].float().softmax(-1)
            loss = loss + (w[s:s + chunk] * -(t * logp).sum(-1)).sum()
            agree.append((lg.argmax(-1) == t.argmax(-1)).float())
            acc.append((1 - 0.5 * (logp.exp() - t).abs().sum(-1)).clamp(0, 1))
            lgs.append(lg)
            del lf, logp, t
        ctx.save_for_backward(torch.cat(lgs) if lgs else hn.new_zeros(0, W.shape[0]), W, tab, tidx, w)
        ctx.chunk = chunk
        ag = torch.cat(agree) if agree else hn.new_zeros(0, dtype=torch.float32)
        ac = torch.cat(acc) if acc else hn.new_zeros(0, dtype=torch.float32)
        ctx.mark_non_differentiable(ag, ac)
        return loss, ag, ac

    @staticmethod
    def backward(ctx, g, _a, _b):
        lg, W, tab, tidx, w = ctx.saved_tensors
        out = []
        for s in range(0, lg.shape[0], ctx.chunk):
            p = lg[s:s + ctx.chunk].float().softmax(-1)
            t = tab[tidx[s:s + ctx.chunk]].float().softmax(-1)
            gl = (p - t) * (w[s:s + ctx.chunk] * g)[:, None]
            out.append(gl.to(W.dtype) @ W)
            del p, t, gl
        gh = torch.cat(out) if out else None
        return gh, None, None, None, None, None


def ttt_loss(draft, feats, ids, m0, row_norm, tab, tidx_bt, embed, head_w, rope, ttt=TTT_LENGTH,
             decay=STEP_LOSS_DECAY, chunk=2048, seq_len=None):
    """DeepSpec compute_eagle3_loss, generalized to per-row normalizers.

    feats [B,T,5H] target-layer outputs; ids [B,T]; m0 [B,T] bool step-0 position mask (position i trains on target
    p(. | tokens <= i+1), i.e. predicts token i+2); step k uses mask m0 shifted left by k (DeepSpec).
    row_norm [B]: loss of row r is divided by row_norm[r] (DeepSpec local_mean: B*T of the local batch).
    tab [M,V] target logits; tidx_bt [B,T] row of tab holding the target logits after token t (target of step k at
    position i is t = i+k+1). seq_len [B] valid lengths (queries beyond are don't-care).
    Returns (total loss, dict of per-step stats tensors)."""
    B, T = ids.shape
    dev = ids.device
    layer = draft.layers[0]
    hidden = draft.fc(feats)
    cur = torch.cat([ids[:, 1:], torch.zeros_like(ids[:, :1])], 1)
    pos = torch.arange(T, device=dev)
    causal = pos[:, None] >= pos[None, :]
    eye = torch.eye(T, dtype=torch.bool, device=dev)
    Ks, Vs = [], []
    total = hidden.new_zeros((), dtype=torch.float32)
    mk = m0.clone()
    st = {"ploss": [], "acc": [], "accept": [], "n": [], "acc_bt": [], "accept_bt": []}
    for k in range(ttt):
        emb = embed(cur)
        cos, sin = rope((pos + k)[None].expand(B, T), hidden.dtype)
        q, kk, v = layer.self_attn.qkv(layer.pre(emb, hidden), cos, sin)
        Ks.append(kk); Vs.append(v)
        mask = torch.cat([causal] + [eye] * k, 1)
        a = layer.self_attn.out(q, torch.cat(Ks, 2), torch.cat(Vs, 2), mask)
        hidden = layer.post(hidden, a)
        r, i = mk.nonzero(as_tuple=True)
        hn = draft.norm(hidden[r, i])
        w = (decay ** k) / row_norm[r].float()
        ls, ag, ac = SoftCEHead.apply(hn, head_w, tab, tidx_bt[r, i + k + 1], w, chunk)
        total = total + ls
        with torch.no_grad():
            n = max(r.numel(), 1)
            st["n"].append(r.numel())
            st["acc"].append(ag.sum() / n); st["accept"].append(ac.sum() / n)
            abt = torch.zeros(B, T, device=dev); abt[r, i] = ac; st["accept_bt"].append(abt)
            gbt = torch.zeros(B, T, device=dev); gbt[r, i] = ag; st["acc_bt"].append(gbt)
            st["ploss"].append(ls.detach() / decay ** k)  # DeepSpec ploss_k (step loss before the decay weight)
        cur = torch.cat([cur[:, 1:], torch.zeros_like(cur[:, :1])], 1)
        mk = torch.cat([mk[:, 1:], torch.zeros_like(mk[:, :1])], 1)
    with torch.no_grad():  # DeepSpec tau: 1 + sum_k prod_{j<=k} accept_j at each valid start position
        start = m0.float()
        cnt = start.sum().clamp(min=1)
        st["tau_prob"] = ((torch.stack(st["accept_bt"]).cumprod(0).sum(0) * start).sum() + start.sum()) / cnt
        st["tau_greedy"] = ((torch.stack(st["acc_bt"]).cumprod(0).sum(0) * start).sum() + start.sum()) / cnt
        del st["accept_bt"], st["acc_bt"]
    return total, st
