"""Lossless T=1 speculative sampling with a drafter that returns (tokens, proposal q) instead of logits.

Line-for-line the same round as scd.spec.spec_sample (same verify / accept / residual / bonus / cache logic);
only the draft step differs: the drafter gets the last committed token (the head's slot-0 predecessor) and returns
d [32] and q [32,V], where q[j] is the exact distribution d_j was sampled from given d_{<j}. Acceptance uses
min(1, p_j(d_j)/q_j(d_j)) and the residual (p_j - q_j)+, which is lossless for any autoregressive proposal.
`plain_draft_adapter` wraps an ordinary logits drafter so the checks can compare this loop to spec_sample exactly.
"""
import torch

from scd.sigma import BLOCK, ED, new_cache
from scd.spec import _encode, _ones, _sample, _Timer, _truncate_eos


def plain_draft_adapter(draft_logits_fn):
    def draft(z, cache, key_valid, bpos, anchor_tok, gen):
        q = draft_logits_fn(z, cache, key_valid, bpos).float().softmax(-1)[0]
        return _sample(q, gen), q
    return draft


@torch.no_grad()
def spec_sample_q(model, ids, draft, max_new=512, eos=2, gen=None, timing=False, head_events=None):
    dev = ids.device
    ids = ids[None] if ids.dim() == 1 else ids
    P = ids.shape[1]
    key_valid = _ones(P, dev)
    cache = new_cache(model)
    h = _encode(model, ids, 0, torch.arange(P, device=dev)[None], key_valid, cache)
    next_p = model.ar_head(h[:, -1]).float().softmax(-1)
    clean, rounds, acc, committed = ids.clone(), 0, 0, 0
    tm, slots = _Timer(timing), torch.arange(BLOCK, device=dev)
    if head_events is not None:
        head_events.clear()
    while committed < max_new:
        L = clean.shape[1]
        bpos = (L + slots)[None]
        z = torch.randn(1, BLOCK, ED, device=dev, dtype=torch.float64, generator=gen)
        tm.mark(0)
        d, q = draft(z, cache, key_valid, bpos, clean[0, -1], gen)
        tm.mark(1)
        hv = _encode(model, d[None], L, bpos, torch.cat([key_valid, _ones(BLOCK, dev)], 1), cache)
        par = model.ar_head(hv[0]).float().softmax(-1)
        tm.mark(2)
        p = torch.cat([next_p, par[:-1]], 0)
        ratio = (p[slots, d] / q[slots, d]).clamp(max=1.0)
        u = torch.rand(BLOCK, device=dev, generator=gen)
        k = int(torch.cumprod((u < ratio).long(), 0).sum().item())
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
        cache.trim(L + min(k, take))
        key_valid = torch.cat([key_valid, _ones(min(k, take), dev)], 1)
        if take == k + 1:
            key_valid = torch.cat([key_valid, _ones(1, dev)], 1)
            n = clean.shape[1] - 1
            hb = _encode(model, bonus[None], n, torch.tensor([[n]], device=dev), key_valid, cache)
            next_p = model.ar_head(hb[:, -1]).float().softmax(-1)
        tm.mark(3)
        if eos is not None and (new == eos).any():
            break
    out = _truncate_eos(clean[0, P:], eos)
    st = {"rounds": rounds, "accepted": acc, "new_tokens": int(out.numel()), **tm.stats()}
    if timing and head_events is not None and len(head_events) == len(tm.rounds):
        st["t_head"] = sum(e.elapsed_time(r[1]) for e, r in zip(head_events, tm.rounds))  # backbone logits -> draft end
    return out, st
