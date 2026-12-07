"""FlashMap drafter in the shared loop interface (baselines/common/loop.py).

  build(model, ckpt)    1-step drafting for a flow-map (stage-2) checkpoint: one jump delta_{0,1}(z).
  build2(model, ckpt)   2-step drafting: jumps 0 -> t_1 -> 1 on the decoding-error grid (t_1 = t(tau=1/2)).
  A suffix `#steps=N` on the checkpoint path overrides the number of jumps (works with build, so bench.py /
  lossless.py specs can select it: py:baselines.flashmap.drafter:<ckpt>#steps=2).
  Stage-1 (flow / teacher) checkpoints are drafted by N Euler steps of the flow on the same grid
  (x <- ((1 - t) x + (t - s) D_s(x)) / (1 - s)); default N=16 (the paper's teacher comparison point).

Mirrors the release inference code (al-jshen/flashmap, FlashMapDraftModel.draft): the context cache holds the DiT's
cross-attention K/V of Sigma's features at committed positions < anchor; each draft writes the anchor token's embedding
at the anchor position; slots sit at positions anchor+1 .. anchor+32. A 1-step draft draws its noise as z @ L^T with
z ~ N(0, I_H), L L^T = E^T E (same distribution as x0 @ E, x0 ~ N(0, I_V)); multi-step drafts draw the full V-dim
noise. Given the noise, slots are independent draws from softmax(logits): q[j] is exact, so the loop stays lossless.
The drafter never needs Sigma's features of the anchor itself -> native=True.
"""
import torch
import torch.nn.functional as F

from baselines.flashmap.model import DecodingErrorSchedule, FlashMapDraftModel

DEFAULT_TEACHER_STEPS = 16


def load_draft(path, device="cuda", dtype=torch.bfloat16):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = FlashMapDraftModel(ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False), ck


class FlashMapDrafter:
    native = True

    def __init__(self, model, ckpt, num_steps=None):
        path, _, opt = ckpt.partition("#")
        if opt:
            k, _, v = opt.partition("=")
            assert k == "steps", f"unknown option {opt!r} (use #steps=N)"
            num_steps = int(v)
        self.m, _ = load_draft(path)
        self.model = model
        self.flow_map = self.m.flow_map
        self.num_steps = num_steps or (1 if self.flow_map else DEFAULT_TEACHER_STEPS)
        self.feat_layers = list(self.m.target_layer_ids)
        self.K = self.m.block_size
        self.E = model.encoder.embed_tokens.weight  # [V, H] bf16 (frozen target embedding)
        self.head = model.ar_head  # frozen target LM head (no bias)
        self.grid = DecodingErrorSchedule(self.E.shape[0]).jump_grid(self.num_steps)
        dev = self.E.device
        # target constants (release code target_constants): uniform-posterior embedding and the Cholesky factor of E^T E
        V = self.E.shape[0]
        self.uniform_embeds = torch.full((1, V), 1.0 / V, device=dev).to(self.E.dtype) @ self.E
        gram = sum(r.float().T @ r.float() for r in self.E.split(16384))
        self.factor = torch.linalg.cholesky(gram.cpu().double()).to(dev, self.m.fc.weight.dtype)
        self.kv, self.L = None, 0

    def reset(self, ctx):
        self.L = 0  # keep the buffer; positions >= L are overwritten before use

    MAXLEN = 2048

    def _ensure(self, n):
        if self.kv is None or self.kv.shape[4] < n:
            m = self.m
            shape = (len(m.layers), 2, 1, m.config["num_attention_heads"], max(n, self.MAXLEN, 0 if self.kv is None else 2 * self.kv.shape[4]), m.head_dim)
            buf = torch.zeros(shape, device=self.E.device, dtype=m.fc.weight.dtype)
            if self.kv is not None:
                buf[..., :self.L, :] = self.kv[..., :self.L, :]
            self.kv = buf

    @torch.no_grad()
    def _extend(self, feats, start):
        """Write the cross-attention K/V of committed features at positions start .. start+n-1 (extend_context)."""
        c = self.m.hidden_norm(self.m.fc(feats.to(self.m.fc.weight.dtype)))
        n = c.shape[1]
        self._ensure(start + n + 1)
        f = self.m.freqs(torch.arange(start, start + n, device=c.device)[None])
        for i, l in enumerate(self.m.layers):
            k, v = l.cross_attn.project_kv(c, f)
            self.kv[i, 0, :, :, start:start + n] = k
            self.kv[i, 1, :, :, start:start + n] = v
        self.L = start + n

    @torch.no_grad()
    def draft_logits(self, anchor_id, anchor_pos, gen=None, noise=None):
        """Logits [1, K, V] (fp32) for the block after the anchor token at anchor_pos; context = self.kv[:anchor_pos].
        noise [1, K, V] (optional) fixes x0 (then the 1-step draft also reads it through the full E)."""
        m, dev = self.m, self.E.device
        a_ctx = m.anchor_norm(m.anchor_proj(F.embedding(anchor_id.view(1, 1), self.E).to(m.fc.weight.dtype)))
        fa = m.freqs(torch.full((1, 1), anchor_pos, device=dev))
        self._ensure(anchor_pos + 1)
        for i, l in enumerate(m.layers):  # the anchor's embedding enters the context at the anchor's position
            ka, va = l.cross_attn.project_kv(a_ctx, fa)
            self.kv[i, 0, :, :, anchor_pos:anchor_pos + 1] = ka
            self.kv[i, 1, :, :, anchor_pos:anchor_pos + 1] = va
        context = [(kv[0], kv[1]) for kv in self.kv[:, :, :, :, :anchor_pos + 1]]
        pos = (anchor_pos + 1 + torch.arange(self.K, device=dev))[None]
        grid, dt = self.grid, m.fc.weight.dtype
        state = noise
        if state is None and self.flow_map and len(grid) == 2:
            z = torch.randn(1, self.K, self.factor.shape[0], device=dev, dtype=self.factor.dtype, generator=gen)
            emb = m.state_norm(self.uniform_embeds.expand(1, self.K, -1).to(dt)) + \
                (m.noise_gate * (grid[1] - 0.0)).to(dt) * m.noise_norm((z @ self.factor.T).to(dt))
        elif state is None:
            state = torch.randn(1, self.K, self.E.shape[0], device=dev, generator=gen)
        for s, t in zip(grid[:-1], grid[1:]):
            st = torch.full((1, self.K), s, device=dev)
            en = torch.full((1, self.K), t, device=dev) if self.flow_map else None
            if state is not None:
                emb = m.embed_state(state, st, en, self.E)
            hidden = m(emb.to(dt), st, pos, context, None, end=en)
            logits = F.linear(hidden.to(self.head.weight.dtype), self.head.weight).float()
            if t < 1.0:
                state = ((1.0 - t) * state + (t - s) * logits.softmax(-1)) / (1.0 - s)
        return logits

    @torch.no_grad()
    def draft(self, ctx, gen):
        a = ctx.ids.shape[1] - 1  # anchor position; features needed for positions < a
        self.L = min(self.L, a)  # committed features are final; only resync if ever ahead of the anchor
        if self.L < a:
            self._extend(ctx.feats[:, self.L:a], self.L)
        q = self.draft_logits(ctx.ids[0, -1], a, gen).softmax(-1)[0]
        d = torch.multinomial(q, 1, generator=gen)[:, 0]
        return d, q


def build(model, ckpt):
    return FlashMapDrafter(model, ckpt)


def build2(model, ckpt):
    return FlashMapDrafter(model, ckpt, num_steps=2)
