"""Shared speculative-decoding loops for every baseline (bs=1, T=1, lossless), with one drafter interface.

Drafter interface (duck-typed):
    drafter.feat_layers   list of Sigma layer ids whose OUTPUT hidden states the drafter needs ([] if none).
                          The loops capture them during every clean encode (prefill, verify, bonus) via FeatureTap.
    drafter.reset(ctx)    optional; called once after prefill.
    drafter.draft(ctx, gen) -> (d LongTensor [n], q FloatTensor [n, V])
                          n <= 32 drafted tokens for positions N .. N+n-1, where N = ctx.ids.shape[1].
                          q[j] MUST be the exact distribution d[j] was sampled from (it may depend on d[:j] -- Markov /
                          causal / autoregressive drafters are fine). Losslessness only needs that.
    drafter.native        True if the drafter works in native_loop (it never needs Sigma's cache / features of the
                          LAST committed token ctx.ids[:, -1], the "anchor"; it only embeds it). CD5 / Sigma: False.

ctx (Ctx): ids [1,N] committed tokens (the last one is the anchor); cache = Sigma KV cache; cache.seq_length() is N in
shared_loop and N-1 in native_loop (the anchor is not encoded yet); feats [1, cache_len, len(feat_layers)*H] aligned
with the cache (bf16); key_valid [1, cache_len]. Drafters that keep their own KV state must resync to ctx (positions
beyond what they have processed, and truncation after rejections: compare with ctx.ids.shape[1]).

shared_loop: Sigma's structure (= scd.spec.spec_sample): draft, verify the n drafts in one pass, accept/resample,
             then encode the bonus token separately so the next round sees it.  Used for every method (main table).
native_loop: DFlash/EAGLE structure: the bonus becomes the pending anchor and is verified together with the next
             round's drafts ([anchor, d_1..d_n] in one pass) -- one Sigma pass per round instead of two.
Both return (new tokens, stats) with stats: rounds, accepted, new_tokens, n_drafted, acc_hist (per-position counts),
and with timing=True t_draft / t_verify / t_rest (ms, CUDA events).
"""
import torch

from scd.sigma import new_cache

BLOCK = 32


class FeatureTap:
    """Forward hooks on Sigma layers that record each layer's output during CLEAN encodes (cache_mode == 'write').
    Drafting layers (cache_mode 'read') are ignored."""

    def __init__(self, model, layers):
        self.layers, self.out, self.hs = list(layers), {}, []
        for l in self.layers:
            self.hs.append(model.encoder.layers[l].register_forward_hook(self._hook(l)))

    def _hook(self, l):
        def f(mod, args, out):
            if len(args) >= 7 and args[6] == "write":
                self.out[l] = out
        return f

    def pop(self):
        """Concatenated features of the last clean encode [B, n, len(layers)*H] (None if no layers)."""
        if not self.layers:
            return None
        x = torch.cat([self.out[l] for l in self.layers], -1)
        self.out = {}
        return x

    def close(self):
        for h in self.hs:
            h.remove()


class Ctx:
    def __init__(self, model, ids, cache, key_valid, feats):
        self.model, self.ids, self.cache, self.key_valid, self.feats = model, ids, cache, key_valid, feats


def _ones(n, dev):
    return torch.ones(1, n, dtype=torch.bool, device=dev)


def _sample(probs, gen):
    return torch.multinomial(probs, 1, generator=gen)[..., 0]


def _cat(a, b):
    return b if a is None else (a if b is None else torch.cat([a, b], 1))


class _Timer:
    def __init__(self, on):
        self.on, self.ev = on, []

    def mark(self, i):
        if self.on:
            if i == 0:
                self.ev.append([torch.cuda.Event(enable_timing=True) for _ in range(4)])
            self.ev[-1][i].record()

    def stats(self):
        if not self.on:
            return {}
        torch.cuda.synchronize()
        tot = lambda a, b: sum(e[a].elapsed_time(e[b]) for e in self.ev)
        return {"t_draft": tot(0, 1), "t_verify": tot(1, 2), "t_rest": tot(2, 3)}


def _accept(p, q, d, gen):
    """Leviathan acceptance over n drafted slots. p, q [n+1?, V] -> (k accepted, next token). p has n+1 rows
    (row n = distribution after a full accept)."""
    n = d.numel()
    sl = torch.arange(n, device=d.device)
    ratio = (p[sl, d] / q[sl, d]).clamp(max=1.0)
    u = torch.rand(n, device=d.device, generator=gen)
    k = int(torch.cumprod((u < ratio).long(), 0).sum().item())
    if k < n:
        resid = (p[k] - q[k]).clamp(min=0)
        s = resid.sum()
        nxt = _sample((resid / s if s > 0 else p[k])[None], gen)
    else:
        nxt = _sample(p[n:n + 1], gen)
    return k, nxt


def _truncate_eos(out, eos):
    if eos is not None:
        hit = (out == eos).nonzero()
        if len(hit):
            out = out[: hit[0, 0] + 1]
    return out


def _encode(model, tap, toks, start, kv, cache):
    pos = (start + torch.arange(toks.shape[1], device=toks.device))[None]
    h = model._encode_clean(toks, start, pos, kv, cache)
    return h, tap.pop()


@torch.no_grad()
def shared_loop(model, ids, drafter, max_new=512, eos=2, gen=None, timing=False):
    dev = ids.device
    ids = ids[None] if ids.dim() == 1 else ids
    P = ids.shape[1]
    tap = FeatureTap(model, drafter.feat_layers)
    try:
        cache = new_cache(model)
        kv = _ones(P, dev)
        h, feats = _encode(model, tap, ids, 0, kv, cache)
        next_p = model.ar_head(h[:, -1]).float().softmax(-1)
        ctx = Ctx(model, ids.clone(), cache, kv, feats)
        if hasattr(drafter, "reset"):
            drafter.reset(ctx)
        tm, rounds, acc, committed, ndr = _Timer(timing), 0, 0, 0, 0
        hist = torch.zeros(BLOCK + 1, dtype=torch.long)
        while committed < max_new:
            N = ctx.ids.shape[1]
            tm.mark(0)
            d, q = drafter.draft(ctx, gen)
            q = q.float()
            n = d.numel()
            tm.mark(1)
            hv, fv = _encode(model, tap, d[None], N, torch.cat([ctx.key_valid, _ones(n, dev)], 1), cache)
            par = model.ar_head(hv[0]).float().softmax(-1)
            tm.mark(2)
            p = torch.cat([next_p, par], 0)  # rows 0..n
            k, bonus = _accept(p, q, d, gen)
            take = min(k + 1, max_new - committed)
            new = torch.cat([d[:k], bonus], 0)[:take][None]
            kk = min(k, take)
            cache.trim(N + kk)
            ctx.key_valid = torch.cat([ctx.key_valid, _ones(kk, dev)], 1)
            ctx.feats = _cat(ctx.feats, None if fv is None else fv[:, :kk])
            ctx.ids = torch.cat([ctx.ids, new], 1)
            acc += kk; committed += take; rounds += 1; ndr += n; hist[k] += 1
            if take == k + 1:
                ctx.key_valid = torch.cat([ctx.key_valid, _ones(1, dev)], 1)
                hb, fb = _encode(model, tap, bonus[None], ctx.ids.shape[1] - 1, ctx.key_valid, cache)
                ctx.feats = _cat(ctx.feats, fb)
                next_p = model.ar_head(hb[:, -1]).float().softmax(-1)
            tm.mark(3)
            if eos is not None and (new == eos).any():
                break
    finally:
        tap.close()
    out = _truncate_eos(ctx.ids[0, P:], eos)
    return out, {"rounds": rounds, "accepted": acc, "new_tokens": int(out.numel()), "n_drafted": ndr,
                 "acc_hist": hist.tolist(), **tm.stats()}


@torch.no_grad()
def native_loop(model, ids, drafter, max_new=512, eos=2, gen=None, timing=False):
    assert getattr(drafter, "native", False), "drafter needs the anchor's Sigma features; use shared_loop"
    dev = ids.device
    ids = ids[None] if ids.dim() == 1 else ids
    P = ids.shape[1]
    tap = FeatureTap(model, drafter.feat_layers)
    try:
        cache = new_cache(model)
        kv = _ones(P, dev)
        h, feats = _encode(model, tap, ids, 0, kv, cache)
        pending = _sample(model.ar_head(h[:, -1]).float().softmax(-1), gen)  # sampled from p, not encoded yet
        ctx = Ctx(model, torch.cat([ids, pending[None]], 1), cache, kv, feats)
        if hasattr(drafter, "reset"):
            drafter.reset(ctx)
        tm, rounds, acc, committed, ndr = _Timer(timing), 0, 0, 1, 0
        hist = torch.zeros(BLOCK + 1, dtype=torch.long)
        done = eos is not None and int(pending.item()) == eos
        while not done and committed < max_new:
            L = cache.seq_length()  # anchor sits at position L == ctx.ids.shape[1]-1
            tm.mark(0)
            d, q = drafter.draft(ctx, gen)
            q = q.float()
            n = d.numel()
            tm.mark(1)
            blk = torch.cat([ctx.ids[0, -1:], d])[None]
            hv, fv = _encode(model, tap, blk, L, torch.cat([ctx.key_valid, _ones(n + 1, dev)], 1), cache)
            p = model.ar_head(hv[0]).float().softmax(-1)  # row j = p after blk[j]; rows 0..n
            tm.mark(2)
            k, nxt = _accept(p, q, d, gen)
            take = min(k + 1, max_new - committed)  # accepted drafts + the new pending token
            kk = min(k, take)
            cache.trim(L + 1 + kk)  # anchor + accepted drafts are now in the cache
            ctx.key_valid = torch.cat([ctx.key_valid, _ones(1 + kk, dev)], 1)
            ctx.feats = _cat(ctx.feats, None if fv is None else fv[:, :1 + kk])
            new = torch.cat([d[:k], nxt])[:take][None]
            ctx.ids = torch.cat([ctx.ids, new], 1)
            acc += kk; committed += take; rounds += 1; ndr += n; hist[k] += 1
            tm.mark(3)
            if eos is not None and (new == eos).any():
                done = True
    finally:
        tap.close()
    out = _truncate_eos(ctx.ids[0, P:], eos)
    # tokens/round convention: each round commits its accepted drafts + 1 new token (same as shared_loop).
    return out, {"rounds": rounds, "accepted": acc, "new_tokens": int(out.numel()), "n_drafted": ndr,
                 "acc_hist": hist.tolist(), **tm.stats()}


@torch.no_grad()
def ar_loop(model, ids, max_new=512, eos=2, gen=None):
    from scd.spec import ar_sample
    return ar_sample(model, ids, max_new=max_new, eos=eos, gen=gen)
