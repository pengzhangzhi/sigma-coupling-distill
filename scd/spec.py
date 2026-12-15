"""Batch-size-1 decoding loops on Sigma: lossless T=1 speculative sampling with a pluggable one-call drafter,
plain AR sampling (the speedup baseline), and a greedy loop used only to check against Sigma's own implementation.

One speculative round (same structure as Sigma's generate_speculative):
  draft   q(.|z, prefix) for 32 slots in one call, sample d_1..d_32
  verify  encode the 32 drafted tokens with Sigma, AR head gives p for every slot
  accept  d_j with prob min(1, p/q) left to right; at the first rejection resample from (p - q)+;
          after a full accept sample a bonus token from p
  commit  accepted tokens + 1 bonus token, then encode the bonus token (Sigma's loop does this separately).
"""
import torch

from .sigma import BLOCK, ED, new_cache, run_layers


def make_draft_fn(model, dc, student=None):
    """draft(z [1,32,ED], cache, key_valid [1,L], block_pos [1,32]) -> logits [1,32,V].
    student=None gives Sigma's own 26-layer drafter (its _denoise_block)."""
    if student is None:
        def draft(z, cache, key_valid, block_pos):
            return model._denoise_block(z, dc.gamma, cache, key_valid, block_pos, dc.E, None, 1.0)[0]
        return draft

    def draft(z, cache, key_valid, block_pos):
        T = cache.seq_length()
        mask = torch.ones(1, 1, BLOCK, T + BLOCK, dtype=torch.bool, device=z.device)
        mask[:, :, :, :T] = key_valid[:, None, None, :]
        h, _ = run_layers(model, student.layers, dc.inputs(z), block_pos, mask, cache)
        return dc.logits(student.norm(h), z)
    return draft


class _Timer:
    """Per-round CUDA-event timing of draft / verify / rest (ms)."""

    def __init__(self, on):
        self.on, self.rounds = on, []

    def mark(self, i):
        if self.on:
            if i == 0:
                self.rounds.append([torch.cuda.Event(enable_timing=True) for _ in range(4)])
            self.rounds[-1][i].record()

    def stats(self):
        if not self.on:
            return {}
        torch.cuda.synchronize()
        tot = lambda a, b: sum(e[a].elapsed_time(e[b]) for e in self.rounds)
        return {"t_draft": tot(0, 1), "t_verify": tot(1, 2), "t_rest": tot(2, 3)}


def _ones(n, dev):
    return torch.ones(1, n, dtype=torch.bool, device=dev)


def _encode(model, ids, start, pos, key_valid, cache):
    return model._encode_clean(ids, start, pos, key_valid, cache)


def _truncate_eos(out, eos):
    if eos is not None:
        hit = (out == eos).nonzero()
        if len(hit):
            out = out[: hit[0, 0] + 1]
    return out


def _sample(probs, gen):
    return torch.multinomial(probs, 1, generator=gen)[..., 0]


@torch.no_grad()
def spec_sample(model, ids, draft, max_new=512, eos=2, gen=None, timing=False):
    """Lossless T=1 speculative sampling. Output is distributed exactly as AR sampling from Sigma's AR head.
    Returns (new token ids, {"rounds", "accepted", "new_tokens"[, "t_draft", "t_verify", "t_rest"]})."""
    dev = ids.device
    ids = ids[None] if ids.dim() == 1 else ids
    P = ids.shape[1]
    key_valid = _ones(P, dev)
    cache = new_cache(model)
    h = _encode(model, ids, 0, torch.arange(P, device=dev)[None], key_valid, cache)
    next_p = model.ar_head(h[:, -1]).float().softmax(-1)  # p for the first slot
    h_last = h[:, -1]  # verifier hidden at the last committed token (context for drafters with draft.wants_h)
    clean, rounds, acc, committed = ids.clone(), 0, 0, 0
    tm, slots = _Timer(timing), torch.arange(BLOCK, device=dev)
    kw = (lambda: {"h": h_last}) if getattr(draft, "wants_h", False) else dict
    while committed < max_new:
        L = clean.shape[1]
        bpos = (L + slots)[None]
        z = torch.randn(1, BLOCK, ED, device=dev, dtype=torch.float64, generator=gen)
        tm.mark(0)
        q = draft(z, cache, key_valid, bpos, **kw()).float().softmax(-1)[0]  # [32,V]
        d = _sample(q, gen)
        tm.mark(1)
        hv = _encode(model, d[None], L, bpos, torch.cat([key_valid, _ones(BLOCK, dev)], 1), cache)
        par = model.ar_head(hv[0]).float().softmax(-1)  # row j = p for position L+j+1
        tm.mark(2)
        p = torch.cat([next_p, par[:-1]], 0)  # p for draft slots 0..31
        ratio = (p[slots, d] / q[slots, d]).clamp(max=1.0)
        u = torch.rand(BLOCK, device=dev, generator=gen)
        k = int(torch.cumprod((u < ratio).long(), 0).sum().item())  # accepted drafts
        if k < BLOCK:
            resid = (p[k] - q[k]).clamp(min=0)
            s = resid.sum()
            bonus = _sample((resid / s if s > 0 else p[k])[None], gen)
        else:
            bonus = _sample(par[-1:], gen)
        take = min(k + 1, max_new - committed)
        new = torch.cat([d[:k], bonus], 0)[:take][None]
        clean = torch.cat([clean, new], 1)
        acc += min(k, take); committed += take; rounds += 1
        cache.trim(L + min(k, take))  # drop rejected drafts from the cache
        key_valid = torch.cat([key_valid, _ones(min(k, take), dev)], 1)
        if take == k + 1:  # encode the bonus token so the next round sees it
            key_valid = torch.cat([key_valid, _ones(1, dev)], 1)
            n = clean.shape[1] - 1
            hb = _encode(model, bonus[None], n, torch.tensor([[n]], device=dev), key_valid, cache)
            next_p = model.ar_head(hb[:, -1]).float().softmax(-1)
            h_last = hb[:, -1]
        tm.mark(3)
        if eos is not None and (new == eos).any():
            break
    out = _truncate_eos(clean[0, P:], eos)
    return out, {"rounds": rounds, "accepted": acc, "new_tokens": int(out.numel()), **tm.stats()}


@torch.no_grad()
def ar_sample(model, ids, max_new=512, eos=2, gen=None):
    """Plain T=1 AR sampling from Sigma's AR head (the speedup baseline)."""
    dev = ids.device
    ids = ids[None] if ids.dim() == 1 else ids
    P = ids.shape[1]
    kv = _ones(P, dev)
    cache = new_cache(model)
    h = _encode(model, ids, 0, torch.arange(P, device=dev)[None], kv, cache)
    out = []
    for i in range(max_new):
        t = _sample(model.ar_head(h[:, -1]).float().softmax(-1), gen)
        out.append(t)
        if eos is not None and int(t.item()) == eos:
            break
        kv = torch.cat([kv, _ones(1, dev)], 1)
        h = _encode(model, t[:, None], P + i, torch.tensor([[P + i]], device=dev), kv, cache)
    return torch.cat(out)


@torch.no_grad()
def spec_greedy(model, ids, draft, max_new=512, eos=None, gen=None):
    """Greedy speculative decoding, a re-implementation of Sigma's generate_speculative (used by scripts/check.py)."""
    dev = ids.device
    ids = ids[None] if ids.dim() == 1 else ids
    P = ids.shape[1]
    key_valid = _ones(P, dev)
    cache = new_cache(model)
    h = _encode(model, ids, 0, torch.arange(P, device=dev)[None], key_valid, cache)
    next_ar = model.ar_head(h[:, -1]).argmax(-1)
    clean, rounds, acc, committed = ids.clone(), 0, 0, 0
    while committed < max_new:
        L = clean.shape[1]
        bpos = (L + torch.arange(BLOCK, device=dev))[None]
        z = torch.randn(1, BLOCK, ED, device=dev, dtype=torch.float64, generator=gen)
        d = draft(z, cache, key_valid, bpos).argmax(-1)
        hv = _encode(model, d, L, bpos, torch.cat([key_valid, _ones(BLOCK, dev)], 1), cache)
        ar = model.ar_head(hv).argmax(-1)
        k = int(torch.cumprod((d == torch.cat([next_ar[:, None], ar[:, :-1]], 1))[0].long(), 0).sum().item())
        bonus = next_ar if k == 0 else ar[:, k - 1]
        take = min(k + 1, max_new - committed)
        new = torch.cat([d[:, :k], bonus[:, None]], 1)[:, :take]
        clean = torch.cat([clean, new], 1)
        acc += min(k, take); committed += take; rounds += 1
        cache.trim(L + min(k, take))
        key_valid = torch.cat([key_valid, _ones(min(k, take), dev)], 1)
        if take == k + 1:
            key_valid = torch.cat([key_valid, _ones(1, dev)], 1)
            n = clean.shape[1] - 1
            next_ar = model.ar_head(_encode(model, bonus[:, None], n, torch.tensor([[n]], device=dev), key_valid, cache)[:, -1]).argmax(-1)
        elif k > 0:
            next_ar = ar[:, take - 1]
        if eos is not None and (new == eos).any():
            break
    return _truncate_eos(clean[0, P:], eos), {"rounds": rounds, "accepted": acc}
