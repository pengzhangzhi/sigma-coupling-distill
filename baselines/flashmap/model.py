"""FlashMap on Sigma: a port of the official FlashMap DiT and its two-stage training objective.

Ported from the official training code (SpecForge fork, al-jshen/SpecForge@flashmap,
`specforge/modeling/draft/flashmap.py` and `specforge/algorithms/flashmap/model.py`), whose weight names match the
released checkpoints and the release inference code (al-jshen/flashmap, `flashmap/modeling_flashmap.py`). Parameter
names are kept identical so `parity.py` can load the same weights into the official modules.

Changes vs the official code (see DIFFERENCES.md): no transformers.PreTrainedModel / `transformers.initialization`
(the env has transformers 4.57; the official training code needs 5.x) -- the same init is applied by hand; SDPA with a
boolean context mask instead of flex attention (the official `attention_backend="sdpa"` path); randomness through
explicit generators (per-step seeding / resumability); target = Sigma (embed_tokens, ar_head, 26 layers, V=131072).

A block = the K tokens after an anchor (the last committed token) at positions anchor+1 .. anchor+K. Its state lives in
R^{K x V}: x_t = (1 - t) z + t onehot(y), z ~ N(0, I). The DiT reads the state through the target's frozen embedding E
(posterior softmax(t x / (1-t)^2) @ E, plus, for the flow map, the gated linear read-out (end - start) * x @ E),
self-attends within the block, cross-attends to [fc(target features at positions < anchor) | anchor_proj(E[anchor])],
and writes logits through the target's frozen LM head (Sigma's ar_head).
"""
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as _ckpt

DIAGONAL, BOUNDARY, OFF_DIAGONAL = 0, 1, 2


# ---------------------------------------------------------------- time schedule (official, verbatim math)

def decoding_error_rate(t, vocab_size, z_points=2001, z_max=10.0):
    """P_e(t): chance the argmax of (1 - t) z + t e_y is not y (float64 trapezoid)."""
    t = t.to(torch.float64).clamp(0.0, 1.0)
    z = torch.linspace(-z_max, z_max, z_points, dtype=torch.float64, device=t.device)
    log_phi = -0.5 * z ** 2 - 0.5 * math.log(2 * math.pi)
    c = t / (1.0 - t).clamp_min(torch.finfo(torch.float64).tiny)
    c = torch.where(t >= 1.0, torch.full_like(c, float("inf")), c)
    log_integrand = (vocab_size - 1) * torch.special.log_ndtr(z[None, :] + c[:, None]) + log_phi[None, :]
    p_correct = torch.trapezoid(log_integrand.exp(), z, dim=-1)
    return (1.0 - p_correct).clamp(0.0, 1.0)


class DecodingErrorSchedule:
    """tau(t) = (P_e(0) - P_e(t)) / P_e(0) and its inverse, tabulated (Flow Map Language Models eq. 25)."""

    def __init__(self, vocab_size, table_size=4001):
        t_table = torch.linspace(0.0, 1.0, table_size, dtype=torch.float64)
        p_e = decoding_error_rate(t_table, vocab_size)
        p_e0 = 1.0 - 1.0 / vocab_size
        tau_table = ((p_e0 - p_e) / p_e0).clamp(0.0, 1.0)
        tau_table[0], tau_table[-1] = 0.0, 1.0
        tau_table = torch.cummax(tau_table, dim=0).values
        self._tables = {torch.device("cpu"): (t_table, tau_table)}

    def _tables_on(self, device):
        device = torch.device(device)
        if device not in self._tables:
            t_table, tau_table = self._tables[torch.device("cpu")]
            self._tables[device] = (t_table.to(device), tau_table.to(device))
        return self._tables[device]

    @staticmethod
    def _interp(x, xs, ys):
        x64 = x.to(torch.float64).clamp(xs[0], xs[-1])
        idx = torch.searchsorted(xs, x64, right=True).clamp(1, xs.numel() - 1)
        x0, x1 = xs[idx - 1], xs[idx]
        y0, y1 = ys[idx - 1], ys[idx]
        w = torch.where(x1 > x0, (x64 - x0) / (x1 - x0), torch.zeros_like(x64))
        return (y0 + w * (y1 - y0)).float()

    def t(self, tau):
        t_table, tau_table = self._tables_on(tau.device)
        return self._interp(tau, tau_table, t_table)

    def jump_grid(self, num_steps):
        tau = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
        grid = self.t(tau)
        grid[0], grid[-1] = 0.0, 1.0
        return grid.tolist()


# ---------------------------------------------------------------- the DiT (official layer structure and names)

def default_config(**kw):
    """Official FlashMap config (configs/qwen3-8b-flashmap.json) with the target swapped for Sigma."""
    cfg = dict(target_hidden_size=3072, vocab_size=131072, target_layer_ids=[1, 6, 12, 18, 23], block_size=32,
               hidden_size=2048, num_hidden_layers=6, num_attention_heads=16, intermediate_size=8192, cond_dim=256,
               time_embed_dim=256, time_scale=1000.0, rope_theta=10000.0, rms_norm_eps=1e-6, qk_norm_eps=1e-5,
               layer_norm_eps=1e-6, initializer_range=0.02, flow_map=False)
    cfg.update(kw)
    return cfg


def rope_freqs(position_ids, head_dim, base):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=position_ids.device).float() / head_dim))
    angles = position_ids.float()[..., None] * inv_freq
    return torch.stack([angles.cos(), angles.sin()], dim=-1)


def apply_rotary_emb(x, freqs):
    """Interleaved-pair rotary embedding of x [B, T, heads, head_dim] in float32."""
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs = freqs[:, :, None]
    rotated = torch.stack([pairs[..., 0] * freqs[..., 0] - pairs[..., 1] * freqs[..., 1],
                           pairs[..., 1] * freqs[..., 0] + pairs[..., 0] * freqs[..., 1]], dim=-1)
    return rotated.flatten(3).type_as(x)


def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[..., None] * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def context_mask(anchor_positions, seq_len, block_size):
    """Boolean [B, 1, nA*K, 2S] mask over [features | anchor embeddings]: a block anchored at a sees features < a and
    the anchor embedding of the token at a (official create_context_mask, sdpa branch)."""
    anchor = anchor_positions.repeat_interleave(block_size, dim=1).unsqueeze(-1)
    kv_idx = torch.arange(2 * seq_len, device=anchor_positions.device).view(1, 1, -1)
    return ((kv_idx < anchor) | (kv_idx == anchor + seq_len)).unsqueeze(1)


class FlashMapRMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x * (self.weight.float() * torch.rsqrt(variance + self.eps)).to(x.dtype)


class FlashMapTimestepEmbedding(nn.Module):
    def __init__(self, cond_dim, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.linear_1 = nn.Linear(embed_dim, cond_dim)
        self.linear_2 = nn.Linear(cond_dim, cond_dim)

    def forward(self, t):
        e = timestep_embedding(t, self.embed_dim)
        return self.linear_2(F.silu(self.linear_1(e.to(self.linear_1.weight.dtype))))


class FlashMapAdaLayerNorm(nn.Module):
    def __init__(self, dim, cond_dim, eps):
        super().__init__()
        self.dim, self.eps = dim, eps
        self.linear = nn.Linear(cond_dim, 3 * dim)
        self.linear._flashmap_zero_init = True

    def forward(self, x, cond):
        scale, shift, gate = self.linear(F.silu(cond)).chunk(3, dim=-1)
        return F.layer_norm(x, (self.dim,), eps=self.eps) * (1 + scale) + shift, gate


class FlashMapAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.num_heads, self.head_dim = c["num_attention_heads"], d // c["num_attention_heads"]
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = FlashMapRMSNorm(self.head_dim, c["qk_norm_eps"])
        self.k_norm = FlashMapRMSNorm(self.head_dim, c["qk_norm_eps"])

    def _heads(self, x):
        return x.view(*x.shape[:2], self.num_heads, self.head_dim)

    def project_kv(self, x, freqs):
        keys = apply_rotary_emb(self.k_norm(self._heads(self.k_proj(x))), freqs)
        return keys.transpose(1, 2), self._heads(self.v_proj(x)).transpose(1, 2)

    def forward(self, x, freqs, keys, values, mask=None):
        b, n, _ = x.shape
        q = apply_rotary_emb(self.q_norm(self._heads(self.q_proj(x))), freqs).transpose(1, 2)
        q, keys = q.to(values.dtype), keys.to(values.dtype)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class FlashMapMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c["hidden_size"], c["intermediate_size"])
        self.fc2 = nn.Linear(c["intermediate_size"], c["hidden_size"])

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class FlashMapDecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, cd, eps = c["hidden_size"], c["cond_dim"], c["layer_norm_eps"]
        self.self_attn_adaln = FlashMapAdaLayerNorm(d, cd, eps)
        self.self_attn = FlashMapAttention(c)
        self.cross_attn_adaln = FlashMapAdaLayerNorm(d, cd, eps)
        self.cross_attn = FlashMapAttention(c)
        self.mlp_adaln = FlashMapAdaLayerNorm(d, cd, eps)
        self.mlp = FlashMapMLP(c)

    def forward(self, x, cond, freqs, block_size, context_kv, context_mask=None):
        b, n, d = x.shape
        h, gate = self.self_attn_adaln(x, cond)
        h = h.reshape(-1, block_size, d)
        bf = freqs.reshape(-1, block_size, *freqs.shape[2:])
        h = self.self_attn(h, bf, *self.self_attn.project_kv(h, bf))
        x = x + gate * h.reshape(b, n, d)
        h, gate = self.cross_attn_adaln(x, cond)
        x = x + gate * self.cross_attn(h, freqs, *context_kv, mask=context_mask)
        h, gate = self.mlp_adaln(x, cond)
        return x + gate * self.mlp(h)


class FlashMapDraftModel(nn.Module):
    """The FlashMap DiT (flow_map=True: the two-time flow map; False: the stage-1 flow). Same names as the official."""

    def __init__(self, cfg):
        super().__init__()
        self.config = c = dict(cfg)
        th, d = c["target_hidden_size"], c["hidden_size"]
        self.target_layer_ids, self.block_size, self.flow_map = list(c["target_layer_ids"]), c["block_size"], c["flow_map"]
        self.head_dim = d // c["num_attention_heads"]
        self.fc = nn.Linear(len(self.target_layer_ids) * th, d, bias=False)
        self.hidden_norm = FlashMapRMSNorm(d, c["rms_norm_eps"])
        self.anchor_proj = nn.Linear(th, d)
        self.anchor_norm = FlashMapRMSNorm(d, c["rms_norm_eps"])
        self.state_norm = FlashMapRMSNorm(th, c["rms_norm_eps"])
        if self.flow_map:
            self.noise_norm = FlashMapRMSNorm(th, c["rms_norm_eps"])
            self.register_buffer("noise_gate", torch.ones(1))
        self.x_embed = nn.Linear(th, d)
        self.time_embed = FlashMapTimestepEmbedding(c["cond_dim"], c["time_embed_dim"])
        if self.flow_map:
            self.jump_embed = FlashMapTimestepEmbedding(c["cond_dim"], c["time_embed_dim"])
            self.jump_embed.linear_1._flashmap_torch_init = True
            self.jump_embed.linear_2._flashmap_zero_init = True
        self.layers = nn.ModuleList(FlashMapDecoderLayer(c) for _ in range(c["num_hidden_layers"]))
        self.final_adaln = FlashMapAdaLayerNorm(d, c["cond_dim"], c["layer_norm_eps"])
        self.head = nn.Linear(d, th)
        self.head._flashmap_zero_init = True
        self.apply(self._init_weights)

    @torch.no_grad()
    def _init_weights(self, m):
        """Official FlashMapPreTrainedModel._init_weights: N(0, 0.02) linears with zero bias; zero AdaLN modulations,
        output head and end-time embedding output; nn.Linear default init for the end-time embedding's first layer."""
        if isinstance(m, nn.Linear):
            if getattr(m, "_flashmap_torch_init", False):
                m.reset_parameters()
                return
            if getattr(m, "_flashmap_zero_init", False):
                nn.init.zeros_(m.weight)
            else:
                nn.init.normal_(m.weight, mean=0.0, std=self.config["initializer_range"])
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, FlashMapRMSNorm):
            nn.init.ones_(m.weight)

    def freqs(self, position_ids):
        return rope_freqs(position_ids, self.head_dim, self.config["rope_theta"])

    def embed_state(self, state, start, end, embed_weight):
        """State [B, T, V] at per-slot start times [B, T] (and end times for a map) -> [B, T, target_hidden]."""
        evidence = (start / (1.0 - start).clamp_min(1e-3) ** 2).unsqueeze(-1)
        posterior = (state.float() * evidence).softmax(dim=-1)
        embedded = self.state_norm(posterior.to(embed_weight.dtype) @ embed_weight)
        if self.flow_map and end is not None:
            gate = (self.noise_gate * (end - start)).unsqueeze(-1)
            noise = self.noise_norm(state.to(embed_weight.dtype) @ embed_weight)
            embedded = embedded + gate.to(embedded.dtype) * noise
        return embedded

    def embed_context(self, target_hidden, anchor_embeddings):
        return torch.cat([self.hidden_norm(self.fc(target_hidden)), self.anchor_norm(self.anchor_proj(anchor_embeddings))], 1)

    def project_context(self, context, position_ids):
        f = self.freqs(position_ids)
        return [layer.cross_attn.project_kv(context, f) for layer in self.layers]

    def forward(self, state_embedding, start, position_ids, context_kv, context_mask=None, end=None):
        cond = self.time_embed(start * self.config["time_scale"])
        if end is not None:
            assert self.flow_map, "a flow takes no end time"
            cond = cond + self.jump_embed(end * self.config["time_scale"])
        f = self.freqs(position_ids)
        h = self.x_embed(state_embedding)
        for layer, kv in zip(self.layers, context_kv):
            h = layer(h, cond, f, self.block_size, kv, context_mask)
        h, _ = self.final_adaln(h, cond)
        return self.head(h)


def map_from_flow(flow):
    """Official initialize_map_from_flow: copy every shared weight; jump_embed / noise_norm keep their init."""
    m = FlashMapDraftModel({**flow.config, "flow_map": True}).to(next(flow.parameters()).device)
    res = m.load_state_dict(flow.state_dict(), strict=False)
    assert not res.unexpected_keys and all(k.startswith(("jump_embed.", "noise_norm.", "noise_gate")) for k in res.missing_keys), res
    return m


# ---------------------------------------------------------------- the two training objectives (OnlineFlashMapModel)

def slot_decay_weights(eval_mask, block_size, gamma):
    w = eval_mask.float()
    if gamma is not None and gamma > 0:
        w = w * torch.exp(-torch.arange(block_size, device=w.device).float() / gamma).view(1, 1, -1)
    return w


def _chunk_reduce(fn, *tensors, chunk):
    """Official checkpointed_chunk_reduce over dim 1 (blocks): sums fn's terms over chunks, checkpointing each chunk
    so the vocabulary-sized logits of only one chunk are alive at a time."""
    n = tensors[0].shape[1]
    tot = None
    for s in range(0, n, chunk or n):
        args = tuple(t.narrow(1, s, min(chunk or n, n - s)) for t in tensors)
        if chunk and torch.is_grad_enabled() and any(t.requires_grad for t in args):
            out = _ckpt(fn, *args, use_reentrant=False)
        else:
            out = fn(*args)
        tot = out if tot is None else tuple(a + b for a, b in zip(tot, out))
    return tot


class FlashMapObjective(nn.Module):
    """Stage 'flow' (CE of the denoiser vs the clean tokens) or 'map' (semigroup distillation from a frozen flow).

    forward(input_ids [B,S], hidden_states [B,S,5H], anchor_positions [B,nA], target_ids [B,nA,K], eval_mask [B,nA,K],
    gen) -> (loss_num, loss_den, metrics). The official loss is loss_num / loss_den (per rank)."""

    def __init__(self, draft, embed_tokens, lm_head, stage="flow", flow=None, gamma=7.0, chunk_blocks=128,
                 diagonal_fraction=0.5, boundary_prob=0.0625, antithetic=True):
        super().__init__()
        assert draft.flow_map == (stage == "map")
        self.draft_model, self.stage, self.gamma, self.chunk = draft, stage, gamma, chunk_blocks
        self.embed_tokens, self.lm_head = embed_tokens, lm_head
        object.__setattr__(self, "_teacher", None if flow is None else flow.requires_grad_(False).eval())
        self.block_size = draft.block_size
        self.vocab_size = draft.config["vocab_size"]
        self.schedule = DecodingErrorSchedule(self.vocab_size)
        self.diagonal_fraction, self.boundary_prob, self.antithetic = diagonal_fraction, boundary_prob, antithetic

    # -- randomness: overridable hooks (parity.py feeds the same draws to the official code)
    def sample_flow_times(self, shape, device, gen):
        tau = torch.rand(shape, dtype=torch.float64, device=device, generator=gen)
        return tau.float(), self.schedule.t(tau)

    def noise(self, shape, dtype, device, gen):
        return torch.randn(*shape, self.vocab_size, dtype=dtype, device=device, generator=gen)

    def _uniform(self, shape, device, gen):
        n = math.prod(shape)
        d = torch.rand(n, dtype=torch.float64, device=device, generator=gen)
        if self.antithetic:
            d = ((d + torch.arange(n, dtype=torch.float64, device=device)) / n)[torch.randperm(n, device=device, generator=gen)]
        return d.view(shape)

    def sample_map_times(self, shape, device, gen):
        """Official _sample_map_times: exact category counts at random places; diagonal tau_s = tau_t ~ U;
        boundary (0, 1); off-diagonal h ~ U, tau_s ~ U[0, 1-h], tau_t = tau_s + h; u at the tau midpoint."""
        n = math.prod(shape)
        nd = int(n * self.diagonal_fraction)
        nb = int(n * (self.diagonal_fraction + (1.0 - self.diagonal_fraction) * self.boundary_prob)) - nd
        kind = torch.full((n,), OFF_DIAGONAL, dtype=torch.long, device=device)
        kind[:nd], kind[nd:nd + nb] = DIAGONAL, BOUNDARY
        kind = kind[torch.randperm(n, device=device, generator=gen)].view(shape)
        diag, bnd = kind == DIAGONAL, kind == BOUNDARY
        tau_d = self._uniform(shape, device, gen)
        h = self._uniform(shape, device, gen)
        tau_s_off = self._uniform(shape, device, gen) * (1.0 - h)
        zero, one = torch.zeros_like(h), torch.ones_like(h)
        tau_s = torch.where(diag, tau_d, torch.where(bnd, zero, tau_s_off)).clamp(0, 1)
        tau_t = torch.where(diag, tau_d, torch.where(bnd, one, tau_s_off + h)).clamp(0, 1)
        tau_u = 0.5 * (tau_s + tau_t)
        s, u, t = (self.schedule.t(x).double() for x in (tau_s, tau_u, tau_t))
        return kind, torch.where(bnd, zero, s), u, torch.where(bnd, one, t)

    # -- shared pieces
    def _per_slot(self, x):
        return x.repeat_interleave(self.block_size, dim=1)

    def _interpolant(self, target_ids, slot_times, dtype, gen):
        flat = target_ids.reshape(target_ids.shape[0], -1)
        with torch.no_grad():
            state = self.noise(flat.shape, dtype, flat.device, gen)
            state *= (1.0 - slot_times).unsqueeze(-1).to(dtype)
            state.scatter_add_(-1, flat.unsqueeze(-1), slot_times.unsqueeze(-1).to(dtype))
        return state

    def _block_context(self, model, input_ids, hidden_states, anchor_positions):
        b, S = input_ids.shape
        ctx = model.embed_context(hidden_states, self.embed_tokens(input_ids))
        pos = torch.arange(S, device=input_ids.device).repeat(2).unsqueeze(0).expand(b, -1)
        return model.project_context(ctx, pos), context_mask(anchor_positions, S, self.block_size)

    def _evaluate(self, model, state, start, end, context, position_ids):
        return model(model.embed_state(state, start, end, self.embed_tokens.weight), start, position_ids,
                     context[0], context[1], end=end)

    def _probs(self, hidden):
        return self.lm_head(hidden).float().softmax(dim=-1)

    # -- stage 1
    def _flow_terms(self, hidden, target_ids, w):
        logits = self.lm_head(hidden)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target_ids.reshape(-1), reduction="none").view_as(w)
        with torch.no_grad():
            correct = ((logits.argmax(-1) == target_ids) & (w > 0)).float().sum()
        return (ce * w).sum(), correct

    def _flow(self, input_ids, hidden_states, anchors, target_ids, eval_mask, position_ids, gen):
        b, nA = anchors.shape
        taus, times = self.sample_flow_times((b, nA), input_ids.device, gen)
        st = self._per_slot(times)
        state = self._interpolant(target_ids, st, self.embed_tokens.weight.dtype, gen)
        context = self._block_context(self.draft_model, input_ids, hidden_states, anchors)
        hidden = self._evaluate(self.draft_model, state, st, None, context, position_ids)
        del state
        w = slot_decay_weights(eval_mask, self.block_size, self.gamma)
        num, correct = _chunk_reduce(self._flow_terms, hidden.reshape(b, nA, self.block_size, -1), target_ids, w,
                                     chunk=self.chunk)
        with torch.no_grad():  # loss per tau quartile, for monitoring (official metric)
            bins = (taus * 4).long().clamp(0, 3)
        return num, w.sum(), {"acc": (correct, eval_mask.float().sum()), "tau_bins": bins}

    # -- stage 2
    @torch.no_grad()
    def _semigroup_target(self, state, kind, s, u, t, flow_context, context, position_ids):
        ss, us, ts = (self._per_slot(x).float() for x in (s, u, t))
        target = self._probs(self._evaluate(self._teacher, state, ss, None, flow_context, position_ids))
        d_su = self._probs(self._evaluate(self.draft_model, state, ss, us, context, position_ids))
        cs = self._per_slot((1.0 - u) / (1.0 - s + 1e-8)).float().unsqueeze(-1)
        cd = self._per_slot((u - s) / (1.0 - s + 1e-8)).float().unsqueeze(-1)
        x_su = cs * state + cd * d_su
        d_ut = self._probs(self._evaluate(self.draft_model, x_su, us, ts, context, position_ids))
        del x_su
        g = (1.0 - t) * (u - s) / ((1.0 - u) * (t - s) + 1e-8)
        semi = d_ut.lerp_(d_su, self._per_slot(g).float().unsqueeze(-1))
        del d_su
        return torch.where(self._per_slot(kind == DIAGONAL).unsqueeze(-1), target, semi)

    def _map_terms(self, hidden, target, target_ids, w, groups):
        logp = self.lm_head(hidden).float().log_softmax(dim=-1)
        ce = -(target * logp).sum(-1)
        with torch.no_grad():
            ent = -(target * target.clamp_min(1e-9).log()).sum(-1)
            kl = (ce.detach() - ent) * w
            correct = ((logp.argmax(-1) == target_ids) & (w > 0)).float()
            gkl = (kl.unsqueeze(-1) * groups.unsqueeze(-2)).sum(dim=(0, 1, 2))
            gden = (w.unsqueeze(-1) * groups.unsqueeze(-2)).sum(dim=(0, 1, 2))
            gcor = (correct.unsqueeze(-1) * groups.unsqueeze(-2)).sum(dim=(0, 1, 2))
            gcnt = ((w > 0).unsqueeze(-1) & groups.unsqueeze(-2)).float().sum(dim=(0, 1, 2))
        return (ce * w).sum(), (ent * w).sum(), correct.sum(), gkl, gden, gcor, gcnt

    def _map(self, input_ids, hidden_states, anchors, target_ids, eval_mask, position_ids, gen, times=None):
        b, nA = anchors.shape
        kind, s, u, t = times if times is not None else self.sample_map_times((b, nA), input_ids.device, gen)
        state = self._interpolant(target_ids, self._per_slot(s).float(), torch.float32, gen)
        with torch.no_grad():
            flow_context = self._block_context(self._teacher, input_ids, hidden_states, anchors)
        context = self._block_context(self.draft_model, input_ids, hidden_states, anchors)
        target = self._semigroup_target(state, kind, s, u, t, flow_context, context, position_ids)
        del flow_context
        # Under torch.autocast, the student's weights were first cast inside the no_grad target computation and the
        # cached casts carry no grad_fn: without clearing the cache, the graded evaluation below would reuse them and
        # the DiT would get no gradient (only the context path, cast earlier with grad, would train).
        if torch.is_autocast_enabled():
            torch.clear_autocast_cache()
        hidden = self._evaluate(self.draft_model, state, self._per_slot(s).float(), self._per_slot(t).float(), context,
                                position_ids)
        del state
        groups = torch.stack([kind == DIAGONAL, kind != DIAGONAL, kind == BOUNDARY], dim=-1)
        w = slot_decay_weights(eval_mask, self.block_size, self.gamma)
        sh = (b, nA, self.block_size)
        num, ent, correct, gkl, gden, gcor, gcnt = _chunk_reduce(
            self._map_terms, hidden.reshape(*sh, -1), target.view(*sh, -1), target_ids, w, groups, chunk=self.chunk)
        return num, w.sum(), {"acc": (correct, eval_mask.float().sum()), "kl": (num.detach() - ent, w.sum()),
                              "kl_groups": (gkl, gden), "acc_groups": (gcor, gcnt)}

    def forward(self, input_ids, hidden_states, anchor_positions, target_ids, eval_mask, gen=None, times=None):
        offs = torch.arange(1, self.block_size + 1, device=input_ids.device)
        position_ids = (anchor_positions.unsqueeze(-1) + offs).flatten(1)
        if self.stage == "flow":
            return self._flow(input_ids, hidden_states, anchor_positions, target_ids, eval_mask, position_ids, gen)
        return self._map(input_ids, hidden_states, anchor_positions, target_ids, eval_mask, position_ids, gen, times)


def build_labels(ids, lens, first_pos, block_size):
    """Harness anchors (position of each block's FIRST drafted token, scd.data.sample_anchors) -> FlashMap anchors
    (the last committed token = first_pos - 1), target ids [B,nA,K] and eval mask (slot inside the row)."""
    anchors = first_pos - 1
    idx = first_pos.unsqueeze(-1) + torch.arange(block_size, device=ids.device)
    valid = idx < lens.view(-1, 1, 1)
    tgt = torch.gather(ids.unsqueeze(1).expand(-1, idx.shape[1], -1), 2, idx.clamp(max=ids.shape[1] - 1))
    return anchors, tgt, valid.int().cumprod(-1).bool()
