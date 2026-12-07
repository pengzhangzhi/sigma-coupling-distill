"""Reference drafters in the shared interface (see loop.py): Sigma self-speculation, our CD5 student, and our earlier
DFlash-objective baseline (dflash-onpolicy-decay7-60k: CD5's architecture -- 5 copied Sigma layers reading Sigma's KV
cache -- with a clean anchor slot + 32 mask slots, Sigma's AR head, decayed CE on the same on-policy data).

Sigma and CD5 draw z ~ N(0, I) from `gen` exactly like scd.spec.spec_sample, so shared_loop reproduces it bit-for-bit.
"""
import torch
import torch.nn as nn

from scd.sigma import BLOCK, ED, DraftConsts, run_layers
from scd.spec import make_draft_fn
from scd.student import load_student, student_from_teacher


def _sample(q, gen):
    return torch.multinomial(q, 1, generator=gen)[..., 0]


class ZDrafter:
    """Sigma's own one-call diffusion drafter (ckpt=None) or a coupling-distilled student (CD5)."""
    feat_layers, native = [], False

    def __init__(self, model, ckpt=None):
        dc = DraftConsts(model)
        self.st = None if ckpt is None else load_student(model, ckpt)[0]
        self.fn = make_draft_fn(model, dc, self.st)

    def draft(self, ctx, gen):
        N = ctx.ids.shape[1]
        z = torch.randn(1, BLOCK, ED, device=ctx.ids.device, dtype=torch.float64, generator=gen)
        bpos = (N + torch.arange(BLOCK, device=z.device))[None]
        q = self.fn(z, ctx.cache, ctx.key_valid, bpos).float().softmax(-1)[0]
        return _sample(q, gen), q


DBLOCK = BLOCK + 1


class DFlashOurs:
    """Earlier DFlash-objective baseline (our architecture). Uses only Sigma's cache of positions < anchor plus the
    anchor's token embedding, so it runs in both loops. Draws a dummy z to keep the RNG stream of the old loops."""
    feat_layers, native = [], True

    def __init__(self, model, ckpt):
        ck = torch.load(ckpt, map_location="cuda", weights_only=True)
        st = student_from_teacher(model, ck["layers"])
        st.mask_emb = nn.Parameter(torch.zeros(model.config.hidden_size))
        st.load_state_dict(ck["ema"])
        self.st, self.model = st.cuda().to(torch.bfloat16).eval().requires_grad_(False), model

    def draft(self, ctx, gen):
        m, st, dev = self.model, self.st, ctx.ids.device
        torch.randn(1, BLOCK, ED, device=dev, dtype=torch.float64, generator=gen)  # RNG parity with old loops
        a = ctx.ids.shape[1] - 1  # anchor position; proposals at a+1 .. a+32
        T = ctx.cache.seq_length()
        pos = (a + torch.arange(DBLOCK, device=dev))[None]
        mask = torch.zeros(1, 1, DBLOCK, T + DBLOCK, dtype=torch.bool, device=dev)
        mask[..., :a] = ctx.key_valid[:, None, None, :a]
        mask[..., T:] = True
        h_in = torch.cat([m.encoder.embed_tokens(ctx.ids[:, -1:]).to(torch.bfloat16),
                          st.mask_emb.to(torch.bfloat16).expand(1, BLOCK, -1)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = run_layers(m, st.layers, h_in, pos, mask, ctx.cache)
            q = m.ar_head(st.norm(h)[:, 1:].to(torch.bfloat16)).float().softmax(-1)[0]
        return _sample(q, gen), q


def build_ref(model, kind, ckpt=None):
    return {"sigma": lambda: ZDrafter(model), "cd5": lambda: ZDrafter(model, ckpt),
            "dflash_ours": lambda: DFlashOurs(model, ckpt)}[kind]()
