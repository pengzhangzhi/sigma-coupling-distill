"""EAGLE-3 drafter in the shared interface (baselines/common/loop.py): chain drafting, T=1, full-vocab q.

Mirrors DeepSpec's Qwen3Eagle3Evaluator (_init_context / _propose / _update): the draft KV cache holds one entry per
committed position i < N-1 built from (Sigma features of token i, embedding of token i+1); the last entry's output
hidden starts the chain; each drafted token is fed back with the previous output hidden (RoPE position N-1+j) and
attends to the whole context cache + the chain so far. Chain length = DeepSpec's max_proposal_tokens = ttt_length = 7
(the official default); it stops early after drafting EOS (DeepSpec: has_stop_token). Never uses the anchor's features,
so native=True.

  build(model, "path/step-60000.pt")          depth 7
  build(model, "path/step-60000.pt?depth=10")  other chain depth (tuning on held-out prompts 100:130 only)
"""
import torch

from baselines.eagle3.model import TTT_LENGTH, Eagle3Draft, sigma_rope

EOS = 2


class Eagle3Drafter:
    native = True

    def __init__(self, model, ckpt, depth=TTT_LENGTH):
        ck = torch.load(ckpt, map_location="cuda", weights_only=True)
        self.feat_layers = list(ck["layers"])
        self.draft_model = Eagle3Draft.for_sigma(model, len(self.feat_layers))
        self.draft_model.load_state_dict(ck["draft"])
        self.draft_model = self.draft_model.cuda().to(torch.bfloat16).eval().requires_grad_(False)
        self.embed, self.head, self.rope = model.encoder.embed_tokens, model.ar_head, sigma_rope(model)
        self.depth = int(depth)
        assert 1 <= self.depth <= 32
        self.K = self.V = self.h_last = None
        self.m = 0

    def reset(self, ctx):
        self.K = self.V = self.h_last = None
        self.m = 0

    def _trim(self, m):
        self.K, self.V, self.m = self.K[:, :, :m], self.V[:, :, :m], m

    @torch.no_grad()
    def _extend(self, ctx, need):
        """Make the context cache cover positions 0..need-1 (feature i, token i+1); h_last = output at need-1."""
        if self.K is not None and self.m >= need:  # resync after truncation: recompute the last entry
            self._trim(need - 1)
        dm, lay = self.draft_model, self.draft_model.layers[0]
        m, dev = self.m, ctx.ids.device
        L = need - m
        pos = torch.arange(m, need, device=dev)[None]
        hidden = dm.fc(ctx.feats[:, m:need].to(torch.bfloat16))
        emb = self.embed(ctx.ids[:, m + 1:need + 1])
        cos, sin = self.rope(pos, torch.bfloat16)
        q, k, v = lay.self_attn.qkv(lay.pre(emb, hidden), cos, sin)
        self.K = k if self.K is None else torch.cat([self.K, k], 2)
        self.V = v if self.V is None else torch.cat([self.V, v], 2)
        mask = torch.arange(need, device=dev)[None, :] <= pos[0][:, None]  # [L, need] causal
        h = lay.post(hidden, lay.self_attn.out(q, self.K, self.V, mask))
        self.h_last, self.m = h[:, -1:], need

    @torch.no_grad()
    def draft(self, ctx, gen):
        N = ctx.ids.shape[1]
        need = N - 1  # context positions 0..N-2 (the anchor ids[N-1] enters as the token of position N-2)
        if self.K is None or self.m != need:
            self._extend(ctx, need)
        dm, lay = self.draft_model, self.draft_model.layers[0]
        h, K, V = self.h_last, self.K, self.V
        ds, qs = [], []
        for j in range(self.depth):
            q = self.head(dm.norm(h[:, -1])).float().softmax(-1)  # [1,V] exact full-vocab draft distribution
            d = torch.multinomial(q, 1, generator=gen)[:, 0]
            ds.append(d); qs.append(q[0])
            if j == self.depth - 1 or int(d.item()) == EOS:
                break
            pos = torch.full((1, 1), N - 1 + j, device=h.device, dtype=torch.long)
            cos, sin = self.rope(pos, torch.bfloat16)
            qq, k, v = lay.self_attn.qkv(lay.pre(self.embed(d[None]), h), cos, sin)
            K, V = torch.cat([K, k], 2), torch.cat([V, v], 2)
            h = lay.post(h, lay.self_attn.out(qq, K, V, None))
        return torch.cat(ds), torch.stack(qs)


def build(model, ckpt_path):
    path, _, opt = ckpt_path.partition("?")
    kw = dict(x.split("=") for x in opt.split("&") if x)
    return Eagle3Drafter(model, path, depth=int(kw.get("depth", TTT_LENGTH)))
