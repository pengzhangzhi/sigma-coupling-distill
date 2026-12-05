"""Sigma (Nemotron-Labs-Sigma-distill-spec-3B) access: loading, the one-call diffusion draft, packed multi-block drafting.

Sigma is a 26-layer model with two heads on a shared trunk: an AR head (the verifier / target distribution p) and a
diffusion head that drafts a whole 32-token block from Gaussian noise z in one call (the drafter q(.|z)). A drafter
layer reads Sigma's clean KV cache of the committed prefix at its own layer index.
"""
import os
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

SIGMA_ID = os.environ.get("SCD_SIGMA", "nvidia/Nemotron-Labs-Sigma-distill-spec-3B")
SIGMA_REVISION = os.environ.get("SCD_SIGMA_REVISION", "9769b2d388000e0ff61736d26359074efbf0dc9d")
BLOCK = 32  # tokens drafted per call
ED = 16  # latent (noise) dimension per token
N_LAYERS = 26


def load_sigma(device="cuda"):
    """Frozen bf16 Sigma + tokenizer. Needs transformers 4.5x (Sigma's remote code breaks on 5.x)."""
    kw = dict(trust_remote_code=True, revision=SIGMA_REVISION)
    tok = AutoTokenizer.from_pretrained(SIGMA_ID, **kw)
    model = AutoModel.from_pretrained(SIGMA_ID, dtype=torch.bfloat16, **kw).to(device).eval()
    model.requires_grad_(False)
    return tok, model


def remote_module(model):
    """Sigma's remote-code module (for KVCache, _gamma_embed)."""
    return sys.modules[type(model).__module__]


def new_cache(model):
    return remote_module(model).KVCache(model.config.num_hidden_layers)


class DraftConsts:
    """Input / output maps of Sigma's one-call draft at the pure-noise end of its schedule (gamma_1).
    Frozen and shared by teacher and student: inputs(z) is the noise projection, logits(h, z) is the diffusion head
    plus the analytic z-prior term. Both copy `_denoise_block` exactly so the teacher is reproduced bit-for-bit."""

    def __init__(self, model):
        _, g1 = model.gamma_bounds()
        self.gamma = g1.reshape(1)  # float64
        self.E = model.replaid_embedding_matrix().float()
        self.model = model

    def _g(self, z):
        b, q, _ = z.shape
        return self.gamma.reshape(1, 1).expand(b, q)

    def inputs(self, z):
        """z [B,Q,ED] float64 -> block input hidden [B,Q,H] bf16."""
        with torch.autocast("cuda", enabled=False):
            g = self._g(z)
            a2, s2 = torch.sigmoid(-g), torch.sigmoid(g)
            x_in = (z / (a2 / ED + s2).sqrt().unsqueeze(-1)).float()
            h = F.linear(x_in, self.model.replaid_input_linear.weight.float())
            h = h + F.linear(remote_module(self.model)._gamma_embed(g.float(), 64), self.model.replaid_gamma_linear.weight.float())
            return h.to(torch.bfloat16)

    def logits(self, hidden_normed, z):
        """Final-normed hidden [B,Q,H] -> draft logits [B,Q,V] fp32."""
        with torch.autocast("cuda", enabled=False):
            g = self._g(z)
            alpha, s2 = torch.sigmoid(-g).sqrt(), torch.sigmoid(g)
            lg = self.model.diffusion_head(hidden_normed.to(torch.bfloat16)).float()
            return lg + ((alpha / s2).unsqueeze(-1).float() * z.float()) @ self.E.t()


def run_layers(model, layers, h, pos, mask, cache):
    """Run block hidden h [B,Q,H] through `layers`, each reading the clean cache at its own layer index.
    Returns (final hidden, list of per-layer hiddens)."""
    # RoPE angles must be computed in fp32: inv_freq @ pos is a matmul and becomes garbage under bf16 autocast.
    with torch.autocast("cuda", enabled=False):
        cos, sin = model.encoder.rotary_emb(pos, torch.bfloat16)
    hs = []
    for layer in layers:
        h = layer(h, cos, sin, pos[0], mask, cache, "read")
        hs.append(h)
    return h, hs


def clean_pass(model, ids):
    """Causal pass over right-padded sequences [B,T]. Returns (KV cache of all layers, final hidden)."""
    B, T = ids.shape
    cache = new_cache(model)
    pos = torch.arange(T, device=ids.device)
    mask = (pos[:, None] >= pos[None, :])[None, None]
    h = model.encoder(model.encoder.embed_tokens(ids), position_ids=pos[None].expand(B, T),
                      storage_positions=pos, attn_mask=mask, cache=cache, cache_mode="write")
    return cache, h


# ---- packed drafting: many 32-token blocks per sequence in one forward (training / offline eval)

def packed_positions(anchors):
    """anchors [B,A] (position of each block's first token) -> positions [B, A*32]."""
    return (anchors[:, :, None] + torch.arange(BLOCK, device=anchors.device)).reshape(anchors.shape[0], -1)


def packed_mask(anchors, T):
    """Block a sees clean keys < anchor_a and its own 32 slots (bidirectional). -> [B,1,A*32,T+A*32] bool."""
    B, A = anchors.shape
    dev = anchors.device
    q_anchor = anchors.repeat_interleave(BLOCK, dim=1)
    clean = torch.arange(T, device=dev)[None, None, :] < q_anchor[:, :, None]
    bid = torch.arange(A, device=dev).repeat_interleave(BLOCK)
    own = (bid[:, None] == bid[None, :])[None].expand(B, -1, -1)
    return torch.cat([clean, own], dim=2)[:, None]


def draft_logits(model, dc, layers, norm, z, anchors, cache, T):
    """Packed one-call draft with arbitrary layers (teacher: all 26 + encoder.norm; student: its layers + norm)."""
    h, _ = run_layers(model, layers, dc.inputs(z), packed_positions(anchors), packed_mask(anchors, T), cache)
    return dc.logits(norm(h), z)
