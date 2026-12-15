"""Noise policies z' = z + f(z, c) in front of a frozen drafter (EXP-003 v2).

c = Sigma's final (normed) hidden state at the last committed token before the block: the state the verifier already
computed to get p for draft slot 0 (spec_sample's next_p), so deployment needs no extra forward. All output layers are
zero-initialized: at init z' == z exactly and the drafter is unchanged.

  ctx_mlp    f(c)    : Linear(3072,512) -> SiLU -> Linear(512,512)
  ctxz_mlp   f(z, c) : Linear(512+3072,512) -> SiLU -> Linear(512,512)
  tf         f(z, c) : per-slot Linear(16,128) + Linear(3072,128)(c) + learned pos emb -> 1 pre-norm bidirectional
                       Transformer layer (d 128, 4 heads, FFN 512, no dropout) -> LayerNorm -> Linear(128,16)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK, ED = 32, 16


class CtxMLP(nn.Module):
    def __init__(self, hdim, use_z, hid=512):
        super().__init__()
        self.use_z = use_z
        self.l1 = nn.Linear(hdim + (BLOCK * ED if use_z else 0), hid)
        self.l2 = nn.Linear(hid, BLOCK * ED)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, z, c):  # z [N,32,16] fp32, c [N,H] -> [N,32,16]
        x = torch.cat([z.flatten(1), c], -1) if self.use_z else c
        return self.l2(F.silu(self.l1(x))).view(-1, BLOCK, ED)


class NoiseTF(nn.Module):
    def __init__(self, hdim, d=128, heads=4, ffn=512):
        super().__init__()
        self.zin, self.cin = nn.Linear(ED, d), nn.Linear(hdim, d)
        self.pos = nn.Parameter(torch.randn(BLOCK, d) * 0.02)
        self.layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.ln, self.out = nn.LayerNorm(d), nn.Linear(d, ED)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, z, c):
        x = self.zin(z) + self.cin(c)[:, None] + self.pos
        return self.out(self.ln(self.layer(x)))


def make_policy(arch, hdim):
    return {"ctx_mlp": lambda: CtxMLP(hdim, False), "ctxz_mlp": lambda: CtxMLP(hdim, True), "tf": lambda: NoiseTF(hdim)}[arch]()


def apply_policy(net, z, c, alpha=1.0):
    """z [B, A*32, 16] float64, c [B, A, H] -> (z' float64 same shape, |f| per block [B*A]). alpha scales the residual.
    The residual is added in float64, so a zero residual returns z bit-for-bit."""
    B, A = c.shape[:2]
    d = net(z.reshape(B * A, BLOCK, ED).float(), c.reshape(B * A, -1).float())
    return (z.reshape(B * A, BLOCK, ED) + alpha * d.double()).view(B, A * BLOCK, ED), d.flatten(1).norm(dim=-1)


def policy_draft_fn(model, dc, student, net, alpha=1.0):
    """Real-loop drafter: spec_sample passes c (hidden at the last committed token) via draft.wants_h."""
    from scd.spec import make_draft_fn
    base = make_draft_fn(model, dc, student)

    def draft(z, cache, key_valid, block_pos, h=None):
        zp, _ = apply_policy(net, z, h.reshape(1, 1, -1), alpha)
        return base(zp, cache, key_valid, block_pos)
    draft.wants_h = True
    return draft
