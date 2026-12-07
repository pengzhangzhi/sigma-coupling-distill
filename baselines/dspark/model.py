"""DSpark / DFlash draft model, vendored from DeepSpec (upstream 005e03b, deepspec/modeling/dspark/{qwen3/modeling.py,
common.py, markov_head.py, loss.py}) with only torch as a dependency, so the same file runs in the Sigma env
(transformers 4.57) and in the DeepSpec env (transformers 5.10, used by parity.py to compare against the original).

DFlash is this model with markov_rank=0 and no confidence head (exactly how DeepSpec's config/dflash defines it).

What is kept verbatim (math and op order): Qwen3-style draft decoder layers whose K/V are [projected target context ;
draft block] (q/k RMSNorm per head, RoPE, GQA, SwiGLU MLP), fc + hidden_norm over the concatenated target-layer
features, final norm, frozen target embedding / LM head, the vanilla Markov head (rank-r bigram bias
W2 W1[x_{k-1}] added to every slot's logits), the confidence head (linear on [h_k ; W1[x_{k-1}]]), the block layout
(slot 0 = clean anchor token embedding, slots 1.. = mask token; slot k predicts anchor+1+k), the attention pattern
(block sees target context strictly before its anchor + its own block, bidirectionally), eval_mask (contiguous valid
prefix), and the loss (decayed CE + L1 (=2 TV) to the target distribution + BCE of the confidence head against the
per-slot acceptance rate 1 - TV, with DeepSpec's per-microbatch normalisation).

Adaptations (see DIFFERENCES.md): the target embedding / LM head / RoPE are Sigma's modules, passed in (not copied, not
saved); attention is SDPA with a dense boolean mask instead of flex_attention + BlockMask; anchors are given by the
caller (our shared sampler) instead of being sampled inside forward().
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

DSPARK_DEFAULTS = dict(  # config/dspark/dspark_qwen3_4b.py
    num_draft_layers=5, markov_rank=256, markov_head_type="vanilla", confidence_head_alpha=1.0,
    confidence_head_with_markov=True, loss_decay_gamma=4.0, ce_loss_alpha=0.1, l1_loss_alpha=0.9,
)
DFLASH_DEFAULTS = dict(  # config/dflash/dflash_qwen3_4b.py
    num_draft_layers=5, markov_rank=0, confidence_head_alpha=0.0, loss_decay_gamma=4.0, ce_loss_alpha=1.0,
    l1_loss_alpha=0.0,
)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """DeepSpec's version: q uses the last q_len positions of cos/sin, k all of them. cos/sin [B, L, D]."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RMSNorm(nn.Module):  # == Qwen3RMSNorm
    def __init__(self, n, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.variance_epsilon = eps

    def forward(self, x):
        dt = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dt)


class MLP(nn.Module):  # == Qwen3MLP (silu)
    def __init__(self, h, i):
        super().__init__()
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Rotary(nn.Module):
    """cos/sin from a given inv_freq and attention scaling, computed in fp32 (no autocast), cast to x.dtype.
    == Qwen3RotaryEmbedding.forward; for Sigma we pass Sigma's own (YaRN) inv_freq / scaling."""

    def __init__(self, inv_freq, attention_scaling=1.0):
        super().__init__()
        self.register_buffer("inv_freq", inv_freq.detach().float().clone(), persistent=False)
        self.attention_scaling = float(attention_scaling)

    @torch.no_grad()
    def forward(self, x, position_ids):
        with torch.autocast("cuda", enabled=False):
            inv = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
            freqs = (inv @ position_ids[:, None, :].float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos() * self.attention_scaling, emb.sin() * self.attention_scaling
        return cos.to(x.dtype), sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        H, self.nh, self.nkv, self.hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.scaling = self.hd ** -0.5
        self.q_proj = nn.Linear(H, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(H, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(H, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, H, bias=False)
        self.q_norm = RMSNorm(self.hd, c["rms_norm_eps"])
        self.k_norm = RMSNorm(self.hd, c["rms_norm_eps"])

    def forward(self, h, ctx, cos, sin, mask=None, past=None):
        """h [B,Q,H] draft block, ctx [B,C,H] projected target context (new part only when `past` is used).
        cos/sin cover positions [ctx ; block]. mask: bool [B,1,Q,K] or None (= attend to everything).
        past: (k, v) of already-processed context (rotated, normed), returned updated with ctx (for inference)."""
        B, Q, _ = h.shape
        C = ctx.shape[1]
        q = self.q_norm(self.q_proj(h).view(B, Q, self.nh, self.hd)).transpose(1, 2)
        k = torch.cat([self.k_proj(ctx), self.k_proj(h)], 1).view(B, C + Q, self.nkv, self.hd)
        v = torch.cat([self.v_proj(ctx), self.v_proj(h)], 1).view(B, C + Q, self.nkv, self.hd)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        new_past = None
        if past is not None:
            new_past = (torch.cat([past[0], k[:, :, :C]], 2), torch.cat([past[1], v[:, :, :C]], 2))
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        g = self.nh // self.nkv
        k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling)
        return self.o_proj(o.transpose(1, 2).reshape(B, Q, self.nh * self.hd)), new_past


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c["hidden_size"], c["intermediate_size"])
        self.input_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def forward(self, h, ctx, cos, sin, mask=None, past=None):
        a, new_past = self.self_attn(self.input_layernorm(h), ctx, cos, sin, mask, past)
        h = h + a
        return h + self.mlp(self.post_attention_layernorm(h)), new_past


class VanillaMarkov(nn.Module):
    def __init__(self, V, r):
        super().__init__()
        self.markov_rank = r
        self.markov_w1 = nn.Embedding(V, r)
        self.markov_w2 = nn.Linear(r, V, bias=False)

    def get_prev_embeddings(self, ids):
        return self.markov_w1(ids.long())

    def bias(self, ids):
        return self.markov_w2(self.get_prev_embeddings(ids))


class AcceptRatePredictor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 1)

    def forward(self, x):
        return self.proj(x).squeeze(-1)


class DSparkDraft(nn.Module):
    """Trainable part of Qwen3DSparkModel. embed_tokens / lm_head / rotary are external frozen target modules
    (set with attach(); not registered as submodules, so they are neither trained nor saved)."""

    def __init__(self, cfg):
        super().__init__()
        c = self.cfg = dict(cfg)
        H = c["hidden_size"]
        self.target_layer_ids = list(c["target_layer_ids"])
        self.block_size, self.mask_token_id = int(c["block_size"]), int(c["mask_token_id"])
        self.layers = nn.ModuleList([DecoderLayer(c) for _ in range(c["num_draft_layers"])])
        self.norm = RMSNorm(H, c["rms_norm_eps"])
        self.fc = nn.Linear(len(self.target_layer_ids) * H, H, bias=False)
        self.hidden_norm = RMSNorm(H, c["rms_norm_eps"])
        r = int(c.get("markov_rank", 0))
        self.markov_head = VanillaMarkov(c["vocab_size"], r) if r > 0 else None
        if r > 0:
            assert c.get("markov_head_type", "vanilla") == "vanilla", "only the vanilla Markov head (official config)"
        self.confidence_head_with_markov = bool(c.get("confidence_head_with_markov", False))
        self.confidence_head = None
        if float(c.get("confidence_head_alpha", 0.0)) > 0:
            assert self.markov_head is not None or not self.confidence_head_with_markov
            self.confidence_head = AcceptRatePredictor(H + (r if self.confidence_head_with_markov else 0))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        """== Qwen3PreTrainedModel._init_weights as run by post_init() in the DeepSpec env: Linear / Embedding
        N(0, initializer_range), biases 0, RMSNorm weights 1."""
        std = float(self.cfg.get("initializer_range", 0.02))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                m.weight.normal_(0.0, std)
                if getattr(m, "bias", None) is not None:
                    m.bias.zero_()
            elif isinstance(m, RMSNorm):
                m.weight.fill_(1.0)

    def attach(self, embed_tokens, lm_head, rotary):
        self.__dict__["embed_tokens"], self.__dict__["lm_head"], self.__dict__["rotary_emb"] = embed_tokens, lm_head, rotary
        return self

    # ---- shared pieces
    def backbone(self, noise_emb, target_hidden, position_ids, mask=None, past=None):
        """== Qwen3DSparkModel._forward_backbone. position_ids cover [context ; block]. Returns (normed hidden, past)."""
        ctx = self.hidden_norm(self.fc(target_hidden))
        cos, sin = self.rotary_emb(noise_emb, position_ids)
        h, new_past = noise_emb, []
        for i, layer in enumerate(self.layers):
            h, p = layer(h, ctx, cos, sin, mask, None if past is None else past[i])
            new_past.append(p)
        return self.norm(h), (new_past if past is not None else None)

    def confidence(self, hidden, prev_ids):
        if self.confidence_head is None:
            return None
        if self.confidence_head_with_markov:
            pe = self.markov_head.get_prev_embeddings(prev_ids).to(hidden.dtype)
            return self.confidence_head(torch.cat([hidden, pe], -1)).float()
        return self.confidence_head(hidden).float()

    # ---- training forward (== Qwen3DSparkModel.forward with given anchors)
    def forward(self, input_ids, target_hidden_states, loss_mask, anchor_positions, block_keep_mask,
                target_last_hidden_states=None):
        """anchor_positions [B,A]: position of each block's clean anchor token (slot 0); slot k predicts
        anchor+1+k. Returns a dict with the same fields as DeepSpec's DSparkForwardOutput."""
        B, T = input_ids.shape
        dev, bs = input_ids.device, self.block_size
        A = anchor_positions.shape[1]
        # noise ids: anchor token at slot 0 (mask if block dropped), mask elsewhere   (create_noise_embed)
        noise_ids = torch.full((B, A, bs), self.mask_token_id, dtype=torch.long, device=dev)
        anchor_tok = torch.gather(input_ids, 1, anchor_positions)
        noise_ids[:, :, 0] = torch.where(block_keep_mask, anchor_tok, torch.full_like(anchor_tok, self.mask_token_id))
        noise_emb = self.embed_tokens(noise_ids.view(B, A * bs))
        ctx_pos = torch.arange(T, device=dev)[None].expand(B, -1)
        draft_pos = (anchor_positions[..., None] + torch.arange(bs, device=dev)).view(B, A * bs)
        pos = torch.cat([ctx_pos, draft_pos], 1)
        # dense mask == create_dspark_attention_mask's mask_mod
        q_blk = torch.arange(A * bs, device=dev) // bs
        q_anchor = anchor_positions.repeat_interleave(bs, dim=1)  # [B, A*bs]
        m_ctx = torch.arange(T, device=dev)[None, None, :] < q_anchor[:, :, None]
        m_drf = (q_blk[:, None] == q_blk[None, :])[None].expand(B, -1, -1)
        mask = torch.cat([m_ctx, m_drf], 2) & block_keep_mask.repeat_interleave(bs, dim=1)[:, :, None]
        out_h, _ = self.backbone(noise_emb, target_hidden_states, pos, mask[:, None])
        out4 = out_h.view(B, A, bs, -1)

        label_idx = anchor_positions[..., None] + torch.arange(1, bs + 1, device=dev).view(1, 1, -1)
        safe = label_idx.clamp(max=T - 1)
        safe = torch.where(block_keep_mask[..., None], safe, torch.zeros_like(safe))
        target_ids = torch.gather(input_ids[:, None].expand(-1, A, -1), 2, safe)
        aligned = None
        if target_last_hidden_states is not None:
            pidx = (safe - 1).clamp(min=0)
            th = torch.gather(target_last_hidden_states[:, None].expand(-1, A, -1, -1), 2,
                              pidx[..., None].expand(-1, -1, -1, target_last_hidden_states.size(-1)))
            aligned = self.lm_head(th)
        tl = torch.gather(loss_mask[:, None].expand(-1, A, -1), 2, safe)
        eval_mask = ((label_idx < T) & (tl > 0.5) & block_keep_mask[..., None]).to(torch.int32).cumprod(-1).bool()
        prev_ids = torch.cat([anchor_tok[..., None], target_ids[..., :-1]], -1)
        logits = self.lm_head(out_h).view(B, A, bs, -1)
        if self.markov_head is not None:
            logits = logits + self.markov_head.bias(prev_ids)
        conf = self.confidence(out4, prev_ids)
        return dict(draft_logits=logits, target_ids=target_ids, eval_mask=eval_mask, block_keep_mask=block_keep_mask,
                    confidence_pred=conf, aligned_target_logits=aligned)


def dspark_loss(out, cfg, per_row=True):
    """== deepspec/modeling/dspark/loss.py compute_dspark_loss at world_size 1 and local_batch_size 1, i.e. every
    row (micro-batch) is normalised by its own denominators; with per_row=True the B rows of `out` are treated as
    B gradient-accumulation micro-batches and averaged (== BaseTrainer's loss / gradient_accumulation_steps).
    Returns (loss, stats dict of per-batch means)."""
    dl, tid, em = out["draft_logits"], out["target_ids"], out["eval_mask"]
    B, A, bs, V = dl.shape
    gamma = cfg.get("loss_decay_gamma")
    w = em.float()
    if gamma is not None and gamma > 0:
        w = w * torch.exp(-torch.arange(bs, device=dl.device).float() / float(gamma)).view(1, 1, -1)
    red = (lambda x: x.sum(dim=(1, 2))) if per_row else (lambda x: x.sum().reshape(1))
    ce_tok = F.cross_entropy(dl.reshape(-1, V), tid.reshape(-1), reduction="none").view(B, A, bs)
    den = red(w)
    ce = red(ce_tok * w) / (den + 1e-6)
    aligned = out["aligned_target_logits"]
    acc = None
    l1 = torch.zeros_like(ce)
    a_ce, a_l1, a_cf = float(cfg["ce_loss_alpha"]), float(cfg["l1_loss_alpha"]), float(cfg.get("confidence_head_alpha", 0.0))
    if aligned is not None:  # (DFlash: only for the acceptance stats, no gradient)
        with torch.set_grad_enabled(torch.is_grad_enabled() and a_l1 > 0):
            dp = torch.softmax(dl.float(), -1)
            tp = torch.softmax(aligned.float(), -1)
            l1_tok = (dp - tp).abs().sum(-1)
            del dp, tp
        acc = (1.0 - 0.5 * l1_tok).clamp(0.0, 1.0)
        if a_l1 > 0:
            l1 = red(l1_tok * w) / (den + 1e-6)
    conf = torch.zeros_like(ce)
    if out["confidence_pred"] is not None:
        bce = F.binary_cross_entropy_with_logits(out["confidence_pred"].float(), acc.detach(), reduction="none") * w
        conf = red(bce) / (den + 1e-6)
    loss_rows = a_ce * ce + a_l1 * l1 + a_cf * conf
    loss = loss_rows.mean()
    with torch.no_grad():
        st = {"loss": loss.item(), "ce": ce.mean().item(), "l1": l1.mean().item(), "conf_bce": conf.mean().item()}
        emf = em.float()
        st["top1_acc"] = ((dl.argmax(-1) == tid).float() * emf).sum().item() / max(emf.sum().item(), 1.0)
        if acc is not None:
            va = acc * emf
            st["tau_prob"] = (va.cumprod(-1).sum(-1) + 1.0)[em.any(-1) & out["block_keep_mask"]].mean().item()
            st["accept_rate_slot0"] = va[..., 0].sum().item() / max(emf[..., 0].sum().item(), 1.0)
            if out["confidence_pred"] is not None:
                st["conf_abs_err"] = ((out["confidence_pred"].float().sigmoid() - acc).abs() * w).sum().item() / max(w.sum().item(), 1e-6)
    return loss, st


def cosine_warmup_lr(step, lr, total, warmup_ratio):
    """lr used at optimizer step `step` (0-based) by DeepSpec's CosineAnnealingWarmupLR(total, int(ratio*total))."""
    W = int(warmup_ratio * total)
    if step < W:
        return (step + 1) / W * lr
    return lr * (1 + math.cos(math.pi * (step - W) / (total - W))) / 2
