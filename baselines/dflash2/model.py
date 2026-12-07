"""DFlash2 drafter for Sigma: the official z-lab DFlash2DraftModel (vendored verbatim in official_model.py) plus

  * `packed_forward`: the official per-block forward, evaluated for many blocks of a row at once (training). Every
    block sees the target features of positions < its anchor and its own 33 slots (bidirectional, as the official
    config's is_causal=False); the dynamic convolutions run block-locally (reshape to [B*A, 33, H]) exactly as the
    official code runs them on a single block at inference. Parameters and sub-modules are the official ones.
  * `dflash2_loss`: the DFlash2 training objective as implemented by SGLang's SpecForge (`dflash2` protocol, the
    recipe used for the released Qwen3.8-27B DFlash2 config): exponentially position-decayed CE of the unary
    (backbone) logits + coefficient * selector CE over the unary top-K, teacher-forced on the gold predecessor,
    zero at positions whose gold token is not in the top-K, both normalised by the same weight sum.
  * `IncrementalDrafter`: inference with a draft KV cache of the context keys/values (as the official
    dflash_generate), returning the exact proposal q of the candidate-selector chain (lossless T=1).

Sigma adaptations: target = Sigma (26 layers, H=3072, V=131072); Sigma's frozen encoder.embed_tokens is the input
embedding, Sigma's frozen ar_head is the output head; draft dims mirror Sigma like the released drafters mirror their
targets; target_layer_ids = official build_target_layer_ids(26, 5) = [1, 6, 12, 18, 23]; block = anchor + 32 masks.
"""
import os
import sys

import torch
import torch.nn.functional as F
from transformers import Qwen3Config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official_model as om  # noqa: E402

N_DRAFT = 32  # draft tokens per block (= max draft budget)
BLOCK = N_DRAFT + 1  # DFlash block = anchor + N_DRAFT mask slots (official block_size convention)
MASK_ID = 20  # <SPECIAL_20>: an unused reserved token of Sigma's vocab (Sigma has no mask token)
N_LAYERS = 5
TOP_K, RANK = 16, 256  # official released configs (selector_top_k, selector_rank)
CONV_K, CONV_G = 2, 16  # official released configs (conv_kernel_size, conv_group_size)
SLIDING = 2048  # official released configs; never binds here (context + block < 2048)


def make_config(sigma_cfg):
    """Qwen3Config in the official DFlash2 layout (cf. z-lab/Qwen3.8-27B-DFlash2 config.json), dims from Sigma."""
    rp = sigma_cfg.rope_parameters
    return Qwen3Config(
        vocab_size=sigma_cfg.vocab_size, hidden_size=sigma_cfg.hidden_size,
        intermediate_size=sigma_cfg.intermediate_size, num_hidden_layers=N_LAYERS,
        num_attention_heads=sigma_cfg.num_attention_heads, num_key_value_heads=sigma_cfg.num_key_value_heads,
        head_dim=sigma_cfg.head_dim, hidden_act="silu", rms_norm_eps=sigma_cfg.rms_norm_eps,
        # Same RoPE as Sigma: Sigma's YaRN uses factor = max_position_embeddings / original_max (= 4096/16384), not
        # the nominal "factor" entry (see _yarn_inv_freq in Sigma's remote code); attention scaling = 1.
        max_position_embeddings=sigma_cfg.max_position_embeddings, rope_theta=rp["rope_theta"],
        rope_scaling={"rope_type": "yarn", "factor": sigma_cfg.max_position_embeddings / rp["original_max_position_embeddings"],
                      **{k: rp[k] for k in ("original_max_position_embeddings", "beta_fast", "beta_slow", "mscale",
                                            "mscale_all_dim")}},
        attention_bias=False, attention_dropout=0.0, initializer_range=0.02, tie_word_embeddings=False,
        use_sliding_window=True, sliding_window=SLIDING, max_window_layers=N_LAYERS,
        layer_types=["sliding_attention"] * N_LAYERS, is_causal=False,
        num_target_layers=sigma_cfg.num_hidden_layers,
        dflash_config=dict(block_size=BLOCK, conv_group_size=CONV_G, conv_kernel_size=CONV_K, mask_token_id=MASK_ID,
                           selector_rank=RANK, selector_top_k=TOP_K,
                           target_layer_ids=om.build_target_layer_ids(sigma_cfg.num_hidden_layers, N_LAYERS)),
    )


def build_draft(sigma_cfg, init=True):
    """Official DFlash2DraftModel. init=True applies the SpecForge training init (the official repo has no training
    code; its post_init leaves the conv base kernels uninitialised): Qwen3 init N(0, 0.02) for Linear/Embedding,
    RMSNorm = 1; every conv = identity (base kernel tap0 = 1, others 0; kernel projection 0); selector predecessor
    codebook and hidden projection N(0, 0.02), successor codebook 0 (pair term starts at exactly 0)."""
    torch.manual_seed(0)
    m = om.DFlash2DraftModel(make_config(sigma_cfg))
    if init:
        for layer in m.layers:
            for conv in (layer.attention_conv, layer.mlp_conv):
                with torch.no_grad():
                    conv.base_kernel.zero_()
                    conv.base_kernel[:, 0] = 1.0
                    conv.kernel_projection.weight.zero_()
        cs = m.candidate_selector
        torch.nn.init.normal_(cs.predecessor_codebook.weight, std=0.02)
        torch.nn.init.normal_(cs.hidden_projection.weight, std=0.02)
        torch.nn.init.zeros_(cs.successor_codebook.weight)
    return m


# ------------------------------------------------------------------------------------------------ packed forward

def _attn(attn, h, th, cos, sin, mask):
    """Official Qwen3DFlashAttention.forward without a cache, with an explicit (block-packed) mask."""
    bsz, q_len = h.shape[:-1]
    ctx_len = th.shape[1]
    d = attn.head_dim
    q = attn.q_norm(attn.q_proj(h).view(bsz, q_len, -1, d)).transpose(1, 2)
    k = torch.cat([attn.k_proj(th), attn.k_proj(h)], 1).view(bsz, ctx_len + q_len, -1, d)
    v = torch.cat([attn.v_proj(th), attn.v_proj(h)], 1).view(bsz, ctx_len + q_len, -1, d)
    k = attn.k_norm(k).transpose(1, 2)
    v = v.transpose(1, 2)
    q, k = om.apply_rotary_pos_emb(q, k, cos, sin)
    o, _ = om.ALL_ATTENTION_FUNCTIONS["sdpa"](attn, q, k, v, mask, dropout=0.0, scaling=attn.scaling,
                                              sliding_window=attn.sliding_window)
    return attn.o_proj(o.reshape(bsz, q_len, -1))


def _layer(layer, x, th, cos, sin, mask, nb):
    """Official Qwen3DFlashDecoderLayer.forward; convs applied per block ([B, nb*S, H] -> [B*nb, S, H])."""
    B, L, H = x.shape
    blk = lambda t: t.reshape(B * nb, L // nb, H)  # noqa: E731
    unb = lambda t: t.reshape(B, L, H)  # noqa: E731
    residual = x
    h = layer.input_layernorm(x)
    h, ker = layer.attention_conv.prepare(blk(h))
    h = _attn(layer.self_attn, unb(h), th, cos, sin, mask)
    h = unb(layer.attention_conv.finish(blk(h), ker))
    x = residual + h
    residual = x
    h = layer.post_attention_layernorm(x)
    h, ker = layer.mlp_conv.prepare(blk(h))
    h = layer.mlp(unb(h))
    h = unb(layer.mlp_conv.finish(blk(h), ker))
    return residual + h


def packed_mask(anchor_pos, T, valid_ctx=None, window=SLIDING):
    """anchor_pos [B,A] (position of each block's anchor token). Keys = T context positions, then A*S block slots.
    Block a sees context keys < anchor_a (and valid) and its own S slots (bidirectional), within the official
    non-causal sliding window |q - k| < window. -> [B,1,A*S,T+A*S] bool."""
    B, A = anchor_pos.shape
    dev = anchor_pos.device
    S = BLOCK
    qpos = (anchor_pos[:, :, None] + torch.arange(S, device=dev)).reshape(B, A * S)
    kctx = torch.arange(T, device=dev)
    ctx = kctx[None, None, :] < anchor_pos.repeat_interleave(S, 1)[:, :, None]
    ctx = ctx & ((qpos[:, :, None] - kctx[None, None, :]) < window)
    if valid_ctx is not None:
        ctx = ctx & valid_ctx[:, None, :]
    bid = torch.arange(A, device=dev).repeat_interleave(S)
    own = (bid[:, None] == bid[None, :])[None].expand(B, -1, -1)
    return torch.cat([ctx, own], 2)[:, None], qpos


def packed_forward(draft, embed, feats, block_ids, anchor_pos, valid_ctx=None):
    """feats [B,T,5H] target-layer outputs, block_ids [B,A,S] (anchor + masks), anchor_pos [B,A].
    -> final normed draft hidden [B,A,S,H] (official forward per block)."""
    B, A, S = block_ids.shape
    T = feats.shape[1]
    th = draft.hidden_norm(draft.fc(feats))
    x = F.embedding(block_ids.reshape(B, A * S), embed.weight)
    mask, qpos = packed_mask(anchor_pos, T, valid_ctx)
    kpos = torch.cat([torch.arange(T, device=x.device).expand(B, T), qpos], 1)
    cos, sin = draft.rotary_emb(x, kpos)
    for layer in draft.layers:
        x = _layer(layer, x, th, cos, sin, mask, A)
    return draft.norm(x).reshape(B, A, S, -1)


# ------------------------------------------------------------------------------------------------ loss

def slot_weights(gamma, n=N_DRAFT, device="cuda"):
    """DFlash / SpecForge exponential position weighting: w_k = exp(-(k-1)/gamma), k = 1..n."""
    return torch.exp(-torch.arange(n, device=device, dtype=torch.float32) / gamma)


def dflash2_loss(draft, out_head, hidden, labels, preds, valid, w, sel_coef=1.0, chunk=1024):
    """hidden [N,H] (prediction slots), labels/preds [N] (gold token / gold predecessor), valid [N] bool, w [N].
    loss = sum w*CE(unary) / sum w  +  sel_coef * sum w*[gold in topK]*CE_K(selector) / sum w.
    Chunked over positions so the [N,V] fp32 logits are never all alive at once."""
    cs = draft.candidate_selector
    wv = w * valid.float()
    den = wv.sum().clamp_min(1e-6)
    hp_all = cs.hidden_projection(hidden)
    tot_u, tot_s = hidden.new_zeros((), dtype=torch.float32), hidden.new_zeros((), dtype=torch.float32)
    st = torch.zeros(4, device=hidden.device)  # weighted: unary acc, covered, selector acc ; unweighted count
    for i in range(0, hidden.shape[0], chunk):
        sl = slice(i, i + chunk)
        lg = draft.compute_logits(hidden[sl], out_head).float()
        ce = F.cross_entropy(lg, labels[sl], reduction="none")
        unary, cand = torch.topk(lg, cs.top_k, dim=-1, sorted=False)
        scores = unary + torch.einsum("nr,nkr->nk", (cs.predecessor_codebook(preds[sl]) * hp_all[sl]).float(),
                                      cs.successor_codebook(cand).float())
        covered = cand == labels[sl, None]
        hit = covered.any(-1)
        sce = F.cross_entropy(scores, covered.long().argmax(-1), reduction="none") * hit
        tot_u = tot_u + (ce * wv[sl]).sum()
        tot_s = tot_s + (sce * wv[sl]).sum()
        with torch.no_grad():
            vv = valid[sl].float()
            st[0] += ((lg.argmax(-1) == labels[sl]).float() * vv).sum()
            st[1] += (hit.float() * vv).sum()
            st[2] += ((cand.gather(1, scores.argmax(-1, keepdim=True))[:, 0] == labels[sl]).float() * vv).sum()
            st[3] += vv.sum()
    lu, ls = tot_u / den, tot_s / den
    n = st[3].clamp_min(1)
    return lu + sel_coef * ls, {"ce_unary": lu.detach(), "ce_selector": ls.detach(), "acc_unary": st[0] / n,
                                "topk_recall": st[1] / n, "acc_selector": st[2] / n}


def train_batch(model, draft, ids, lens, anchors, tap, gamma, sel_coef=1.0):
    """One training batch in the harness convention: anchors [B,A] = first drafted position (scd.data.sample_anchors),
    so the block's anchor token sits at anchors-1. Frozen Sigma clean pass -> target features (online)."""
    from scd.sigma import clean_pass
    B, T = ids.shape
    with torch.no_grad():
        clean_pass(model, ids)
        feats = tap.pop()  # [B,T,5H] bf16
    apos = anchors - 1
    A = apos.shape[1]
    block = torch.full((B, A, BLOCK), MASK_ID, dtype=torch.long, device=ids.device)
    block[:, :, 0] = ids.gather(1, apos)
    valid_ctx = torch.arange(T, device=ids.device)[None] < lens[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hid = packed_forward(draft, model.encoder.embed_tokens, feats, block, apos, valid_ctx)[:, :, 1:]  # [B,A,32,H]
        lpos = apos[:, :, None] + 1 + torch.arange(N_DRAFT, device=ids.device)  # label positions
        valid = lpos < lens[:, None, None]
        labels = ids.gather(1, lpos.clamp(max=T - 1).reshape(B, -1)).reshape(B, A, N_DRAFT)
        preds = ids.gather(1, (lpos - 1).clamp(max=T - 1).reshape(B, -1)).reshape(B, A, N_DRAFT)
        w = slot_weights(gamma, device=ids.device).expand(B, A, -1)
        return dflash2_loss(draft, model.ar_head, hid.reshape(-1, hid.shape[-1]), labels.reshape(-1),
                            preds.reshape(-1), valid.reshape(-1), w.reshape(-1), sel_coef)


# ------------------------------------------------------------------------------------------------ inference

class IncrementalDrafter:
    """Official dflash_generate drafting step, with the draft KV cache holding context keys/values only (the official
    code crops the block's keys after every draft). Context = target features of committed positions < anchor."""

    def __init__(self, draft, model):
        self.d, self.m = draft, model
        self.reset_state()

    def reset_state(self):
        self.k = [None] * len(self.d.layers)
        self.v = [None] * len(self.d.layers)
        self.n = 0

    def _extend(self, feats, upto):
        """Append context keys/values for positions self.n .. upto-1."""
        if upto <= self.n:
            return
        th = self.d.hidden_norm(self.d.fc(feats[:, self.n:upto]))
        pos = torch.arange(self.n, upto, device=th.device)[None]
        cos, sin = self.d.rotary_emb(th, pos)
        for i, layer in enumerate(self.d.layers):
            a = layer.self_attn
            k = a.k_norm(a.k_proj(th).view(1, upto - self.n, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(th).view(1, upto - self.n, -1, a.head_dim).transpose(1, 2)
            k = (k * cos[:, None]) + (om.rotate_half(k) * sin[:, None])
            self.k[i] = k if self.k[i] is None else torch.cat([self.k[i], k], 2)
            self.v[i] = v if self.v[i] is None else torch.cat([self.v[i], v], 2)
        self.n = upto

    def hidden(self, ids, feats):
        """ids [1,N] committed (last = anchor), feats [1,>=N-1,5H]. -> normed hidden of the 32 mask slots [32,H]."""
        P = ids.shape[1] - 1
        if self.n > P:
            self.reset_state()
        self._extend(feats, P)
        blk = torch.full((1, BLOCK), MASK_ID, dtype=torch.long, device=ids.device)
        blk[0, 0] = ids[0, -1]
        x = F.embedding(blk, self.m.encoder.embed_tokens.weight)
        pos = P + torch.arange(BLOCK, device=ids.device)[None]
        cos, sin = self.d.rotary_emb(x, pos)
        mask = None
        if P + BLOCK > SLIDING:  # official non-causal sliding window (never binds for <= 2048 tokens)
            kpos = torch.arange(P + BLOCK, device=ids.device)
            mask = ((pos[0, :, None] - kpos[None]).abs() < SLIDING)[None, None]
        for i, layer in enumerate(self.d.layers):
            residual = x
            h = layer.input_layernorm(x)
            h, ker = layer.attention_conv.prepare(h)
            a = layer.self_attn
            q = a.q_norm(a.q_proj(h).view(1, BLOCK, -1, a.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(1, BLOCK, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(h).view(1, BLOCK, -1, a.head_dim).transpose(1, 2)
            q, k = om.apply_rotary_pos_emb(q, k, cos, sin)
            if self.k[i] is not None:
                k, v = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
            o, _ = om.ALL_ATTENTION_FUNCTIONS["sdpa"](a, q, k, v, mask, dropout=0.0, scaling=a.scaling,
                                                      sliding_window=a.sliding_window)
            h = a.o_proj(o.reshape(1, BLOCK, -1))
            x = residual + layer.attention_conv.finish(h, ker)
            residual = x
            h, ker = layer.mlp_conv.prepare(layer.post_attention_layernorm(x))
            x = residual + layer.mlp_conv.finish(layer.mlp(h), ker)
        return self.d.norm(x)[0, 1:]
