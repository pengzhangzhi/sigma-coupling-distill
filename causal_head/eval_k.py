"""Inference-only shortlist-size diagnostic: frozen cd5_tv_60k backbone, frozen K=16-trained causal head.

Methods (interleaved per prompt, same seeds as every previous eval: seed = prompt + 1000*s):
  ar          plain AR sampling (speedup reference)
  full        original drafter, full vocabulary (== scd.spec.spec_sample, checked token-for-token)
  kN_off      backbone probabilities restricted to its top-N and renormalised
  kN_on       the K=16-trained CandidateSelector run with top_k=N (zero-shot / out-of-distribution for N != 16)
All are lossless T=1: acceptance uses the exact proposal q_j(.|d_<j) the token was sampled from, residual (p-q)+.

Per round we also log (on the verified slots 0..k, whose target p is conditioned on the true prefix):
  hist of accepted drafts k (acceptance by block position), target p-mass in the top-N, backbone q-mass in the top-N.

  python causal_head/eval_k.py --bench                                       # runtime / memory of the head vs K
  python causal_head/eval_k.py --name kdiag --seeds 0 --prompts 0:50 --methods ar,full,k16_off,k16_on,...
  python causal_head/eval_k.py --name kdiag --summarize
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from head import load_head, sample_chain  # noqa: E402

from scd.sigma import BLOCK, ED, new_cache, run_layers  # noqa: E402
from scd.spec import _encode, _ones, _sample, _Timer, _truncate_eos, ar_sample  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", default="kdiag")
p.add_argument("--methods", default="ar,full,k16_off,k16_on,k256_off,k256_on,k1024_off,k1024_on")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--prompts", default="0:100")
p.add_argument("--max_new", type=int, default=512)
p.add_argument("--backbone", default="data/cd5_tv_60k.pt")
p.add_argument("--head", default="runs/cd5-causalhead/head-40000.pt")
p.add_argument("--out_dir", default="results/kdiag")
p.add_argument("--bench", action="store_true")
p.add_argument("--summarize", action="store_true")
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)


# ---------------------------------------------------------------- summary (CPU only)
def summarize():
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.out_dir, f"{a.name}_*.jsonl"))) for l in open(f)]
    keys = sorted({(r["i"], r["s"]) for r in recs})
    methods = [m for m in a.methods.split(",") if any(r["m"] == m for r in recs)]
    byk = {(r["i"], r["s"], r["m"]): r for r in recs}
    keys = [k for k in keys if all((k[0], k[1], m) in byk for m in methods)]  # complete prompt-seed pairs only
    prompts = sorted({k[0] for k in keys})
    P, NB = len(prompts), 2000
    pix = {i: j for j, i in enumerate(prompts)}
    F = ["time", "tokens", "rounds", "accepted", "t_draft", "t_head", "t_verify", "t_rest", "pm_sum", "qm_sum", "n_ver"]
    agg = {m: {f: torch.zeros(P, dtype=torch.float64) for f in F} for m in methods}
    hist = {m: torch.zeros(BLOCK + 1, dtype=torch.float64) for m in methods}
    for (i, s) in keys:
        for m in methods:
            r = byk[(i, s, m)]
            for f in F:
                agg[m][f][pix[i]] += r.get(f, 0.0)
            if "hist" in r:
                hist[m] += torch.tensor(r["hist"], dtype=torch.float64)
    idx = torch.randint(0, P, (NB, P), generator=torch.Generator().manual_seed(0))
    R = lambda m, n, d, b=False: (agg[m][n][idx].sum(1) / agg[m][d][idx].sum(1)) if b else (agg[m][n].sum() / agg[m][d].sum()).item()
    ci = lambda x: [x.quantile(0.025).item(), x.quantile(0.975).item()]
    ar_b, ar = R("ar", "tokens", "time", True), R("ar", "tokens", "time")
    out = {"n_prompts": P, "n_pairs": len(keys), "ar_tok_per_s": ar, "methods": {}}
    gpu = sorted({r.get("gpu", "?") for r in recs})
    print(f"{len(keys)} prompt-seed pairs ({P} prompts) on {gpu}; AR {ar:.1f} tok/s; 95% CI paired bootstrap over prompts")
    print(f"{'method':10s} {'AL':>6s} {'[CI]':>15s} {'draft':>6s} {'head':>6s} {'round':>6s} {'tok/s':>6s} {'speedup':>7s} {'[CI]':>15s} {'p-mass':>6s} {'q-mass':>6s}")
    for m in methods:
        if m == "ar":
            continue
        h = hist[m]
        acc_ge = [(h[j:].sum() / h.sum()).item() for j in range(1, BLOCK + 1)]  # P(slot j-1 accepted)
        d = {"AL": R(m, "tokens", "rounds"), "AL_ci": ci(R(m, "tokens", "rounds", True)),
             "ms_draft": R(m, "t_draft", "rounds"), "ms_head": R(m, "t_head", "rounds"),
             "ms_verify": R(m, "t_verify", "rounds"), "ms_rest": R(m, "t_rest", "rounds"),
             "ms_round": 1000 * R(m, "time", "rounds"), "tok_per_s": R(m, "tokens", "time"),
             "speedup": R(m, "tokens", "time") / ar, "speedup_ci": ci(R(m, "tokens", "time", True) / ar_b),
             "target_pmass_topk": R(m, "pm_sum", "n_ver") if agg[m]["n_ver"].sum() > 0 else 1.0,
             "draft_qmass_topk": R(m, "qm_sum", "n_ver") if agg[m]["n_ver"].sum() > 0 else 1.0,
             "p_accept_slot": acc_ge}
        out["methods"][m] = d
        print(f"{m:10s} {d['AL']:6.3f} [{d['AL_ci'][0]:.3f},{d['AL_ci'][1]:.3f}] {d['ms_draft']:6.2f} {d['ms_head']:6.2f} "
              f"{d['ms_round']:6.2f} {d['tok_per_s']:6.1f} {d['speedup']:6.3f}x [{d['speedup_ci'][0]:.3f},{d['speedup_ci'][1]:.3f}] "
              f"{d['target_pmass_topk']:6.3f} {d['draft_qmass_topk']:6.3f}")
    for x, y in [("k256_on", "k256_off"), ("k1024_on", "k1024_off"), ("k16_on", "k16_off"), ("k256_off", "full"),
                 ("k1024_off", "full"), ("k256_on", "full"), ("k1024_on", "full"), ("k16_off", "full")]:
        if x in out["methods"] and y in out["methods"]:
            dal = R(x, "tokens", "rounds", True) - R(y, "tokens", "rounds", True)
            dsp = (R(x, "tokens", "time", True) - R(y, "tokens", "time", True)) / ar_b
            e = {"dAL": out["methods"][x]["AL"] - out["methods"][y]["AL"], "dAL_ci": ci(dal),
                 "dspeedup": out["methods"][x]["speedup"] - out["methods"][y]["speedup"], "dspeedup_ci": ci(dsp)}
            out[f"diff:{x}-{y}"] = e
            print(f"  {x} - {y}: AL {e['dAL']:+.3f} [{e['dAL_ci'][0]:+.3f},{e['dAL_ci'][1]:+.3f}] | "
                  f"speedup {e['dspeedup']:+.3f} [{e['dspeedup_ci'][0]:+.3f},{e['dspeedup_ci'][1]:+.3f}]")
    json.dump(out, open(os.path.join(a.out_dir, f"{a.name}_summary.json"), "w"), indent=1)


if a.summarize:
    summarize()
    sys.exit(0)

# ---------------------------------------------------------------- GPU part
from scd.data import eval_prompts, load_rows, sample_anchors  # noqa: E402
from scd.sigma import DraftConsts, clean_pass, load_sigma, packed_mask, packed_positions  # noqa: E402
from scd.student import load_student  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
dc = DraftConsts(model)
V = model.config.vocab_size
bb, _ = load_student(model, a.backbone)
head, hck = load_head(model, a.head)
print(f"backbone {a.backbone} | head {a.head} step {hck['step']} trained K={hck['cfg']['top_k']} rank={hck['cfg']['rank']}", flush=True)
EV = []


def backbone(z, cache, key_valid, bpos):
    T = cache.seq_length()
    mask = torch.ones(1, 1, BLOCK, T + BLOCK, dtype=torch.bool, device=z.device)
    mask[:, :, :, :T] = key_valid[:, None, None, :]
    h, _ = run_layers(model, bb.layers, dc.inputs(z), bpos, mask, cache)
    hn = bb.norm(h)
    return hn, dc.logits(hn, z)[0]


def mark():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    EV.append(e)


def make(method):
    """-> draft(z, cache, kv, bpos, anchor, gen) returning (d [32], q [32,V], cand [32,K] or None, lg [32,V])."""
    if method == "full":
        def f(z, cache, kv, bpos, anchor, gen):
            hn, lg = backbone(z, cache, kv, bpos)
            mark()
            q = lg.float().softmax(-1)
            return _sample(q, gen), q, None, lg
        return f
    K, on = int(method[1:].split("_")[0]), method.endswith("_on")

    def f(z, cache, kv, bpos, anchor, gen):
        hn, lg = backbone(z, cache, kv, bpos)
        mark()
        if on:
            head.top_k = K
            unary, cand = head.candidates(lg)
            path, qk = sample_chain(head.transitions(hn[0], unary, cand, anchor), gen)
            d = cand.gather(1, path[:, None])[:, 0]
            q = torch.zeros(BLOCK, V, device=z.device).scatter_(1, cand, qk)
            return d, q, cand, lg
        v, cand = lg.float().topk(K, -1)
        q = torch.zeros(BLOCK, V, device=z.device).scatter_(1, cand, v.softmax(-1))
        return _sample(q, gen), q, cand, lg
    return f


@torch.no_grad()
def spec_k(ids, draft, gen, max_new, eos=2):
    """scd.spec.spec_sample round, drafter returns its exact proposal q; plus coverage / position stats (no syncs added)."""
    dev = ids.device
    ids = ids[None]
    P = ids.shape[1]
    key_valid = _ones(P, dev)
    cache = new_cache(model)
    h = _encode(model, ids, 0, torch.arange(P, device=dev)[None], key_valid, cache)
    next_p = model.ar_head(h[:, -1]).float().softmax(-1)
    clean, rounds, acc, committed = ids.clone(), 0, 0, 0
    tm, slots = _Timer(True), torch.arange(BLOCK, device=dev)
    EV.clear()
    hist = [0] * (BLOCK + 1)
    pm = torch.zeros((), device=dev, dtype=torch.float64); qm = pm.clone(); nver = 0
    while committed < max_new:
        L = clean.shape[1]
        bpos = (L + slots)[None]
        z = torch.randn(1, BLOCK, ED, device=dev, dtype=torch.float64, generator=gen)
        tm.mark(0)
        d, q, cand, lg = draft(z, cache, key_valid, bpos, clean[0, -1], gen)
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
        nv = min(k + 1, BLOCK)  # slots whose p is conditioned on the true prefix
        if cand is not None:
            pm += p[:nv].gather(1, cand[:nv]).sum().double()
            qm += lg[:nv].float().softmax(-1).gather(1, cand[:nv]).sum().double()
            nver += nv
        hist[k] += 1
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
    st = {"rounds": rounds, "accepted": acc, **tm.stats(), "hist": hist, "pm_sum": pm.item(), "qm_sum": qm.item(), "n_ver": nver}
    st["t_head"] = sum(e.elapsed_time(r[1]) for e, r in zip(EV, tm.rounds))  # backbone logits -> proposal ready
    return out, st


if a.bench:
    print("== runtime / memory of selection vs K (one 32-slot block, after the backbone)")
    pr = eval_prompts(tok, 1)[0]
    cache = new_cache(model)
    P = pr.numel()
    with torch.no_grad():
        model._encode_clean(pr[None], 0, torch.arange(P, device="cuda")[None], torch.ones(1, P, dtype=torch.bool, device="cuda"), cache)
        z = torch.randn(1, BLOCK, ED, device="cuda", dtype=torch.float64)
        bpos = (P + torch.arange(BLOCK, device="cuda"))[None]
        kv = torch.ones(1, P, dtype=torch.bool, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(0)
        for m in ["full", "k16_off", "k16_on", "k256_off", "k256_on", "k1024_off", "k1024_on"]:
            fn = make(m)
            for _ in range(5):
                fn(z, cache, kv, bpos, pr[-1], g)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            EV.clear(); t0 = time.perf_counter(); n = 50
            ends = []
            for _ in range(n):
                fn(z, cache, kv, bpos, pr[-1], g)
                e = torch.cuda.Event(enable_timing=True); e.record(); ends.append(e)
            torch.cuda.synchronize()
            tot = (time.perf_counter() - t0) / n * 1000
            sel = sum(s.elapsed_time(e) for s, e in zip(EV, ends)) / n
            print(f"  {m:10s} draft total {tot:6.2f} ms | selection after backbone {sel:6.2f} ms | "
                  f"peak extra mem {(torch.cuda.max_memory_allocated() - base) / 2**20:7.1f} MiB", flush=True)
    print("== sanity: method 'full' == scd.spec.spec_sample token-for-token")
    from scd.spec import make_draft_fn, spec_sample
    for i, prm in enumerate(eval_prompts(tok, 3)):
        o1, s1 = spec_sample(model, prm, make_draft_fn(model, dc, bb), max_new=200, gen=torch.Generator(device="cuda").manual_seed(i))
        o2, s2 = spec_k(prm, make("full"), torch.Generator(device="cuda").manual_seed(i), 200)
        print(f"  prompt {i}: identical {torch.equal(o1, o2)} rounds {s1['rounds']}/{s2['rounds']}", flush=True)
    print("== losslessness at T=1: joint law of the first two tokens, spec (k1024_on, k256_off) vs AR, 3000 samples each")
    ctx = eval_prompts(tok, 2)[1]
    g = torch.Generator(device="cuda").manual_seed(0)
    arx = torch.stack([ar_sample(model, ctx, max_new=2, eos=None, gen=g) for _ in range(3000)]).cpu()
    ka = arx[:, 0] * V + arx[:, 1]
    for m in ["k1024_on", "k256_off"]:
        sp = torch.stack([spec_k(ctx, make(m), g, 2, eos=None)[0][:2] for _ in range(3000)]).cpu()
        ks = sp[:, 0] * V + sp[:, 1]
        u, c = torch.unique(torch.cat([ks, ka]), return_counts=True)
        top = u[c.argsort(descending=True)[:40]]
        cs = torch.stack([(ks == t).sum() for t in top] + [(~torch.isin(ks, top)).sum()]).float()
        cr = torch.stack([(ka == t).sum() for t in top] + [(~torch.isin(ka, top)).sum()]).float()
        mm = (cs + cr) > 0
        chi = (((cs - cr) ** 2 / (cs + cr))[mm]).sum().item()
        print(f"  {m}: two-sample chi2 {chi:.1f}, df {int(mm.sum()) - 1} (sd {(2 * (int(mm.sum()) - 1)) ** 0.5:.1f})", flush=True)
    print("== offline candidate coverage on Sigma's own T=1 samples (on-policy held-out rows, 32 blocks/row)")
    rows = load_rows("onpolicy_heldout.pt")
    anchors = sample_anchors(rows, 32, torch.Generator().manual_seed(1234), need_full_block=True)
    zg = torch.Generator(device="cuda").manual_seed(1235)
    Ks = [16, 64, 256, 1024]
    hit = {k: 0.0 for k in Ks}; pmass = {k: 0.0 for k in Ks}; qmass = {k: 0.0 for k in Ks}; N = 0
    with torch.no_grad():
        for (ids, _), an in zip(rows, anchors):
            if an is None:
                continue
            seq = ids[None].cuda()
            T = seq.shape[1]
            cache, hfin = clean_pass(model, seq)
            for s in range(0, an.numel(), 16):
                anc = an[s:s + 16][None].cuda()
                zz = torch.randn(1, anc.shape[1] * BLOCK, ED, device="cuda", dtype=torch.float64, generator=zg)
                pos = packed_positions(anc)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h, _ = run_layers(model, bb.layers, dc.inputs(zz), pos, packed_mask(anc, T), cache)
                    hn = bb.norm(h)
                lg = dc.logits(hn, zz)[0]
                qf = lg.softmax(-1)
                lp = model.ar_head(hfin[0, pos[0] - 1]).float().softmax(-1)
                tgt = seq[0, pos[0]]
                order = lg.topk(max(Ks), -1).indices
                for k in Ks:
                    c = order[:, :k]
                    hit[k] += (c == tgt[:, None]).any(-1).float().sum().item()
                    pmass[k] += lp.gather(1, c).sum().item()
                    qmass[k] += qf.gather(1, c).sum().item()
                N += pos.shape[1]
    cov = {k: {"sampled_token_in_topk": hit[k] / N, "target_pmass": pmass[k] / N, "draft_qmass": qmass[k] / N} for k in Ks}
    for k in Ks:
        print(f"  K={k:5d}: Sigma-sampled token in top-K {cov[k]['sampled_token_in_topk']:.3f} | target p-mass {cov[k]['target_pmass']:.3f} "
              f"| draft q-mass {cov[k]['draft_qmass']:.3f}   ({N} slots)")
    json.dump(cov, open(os.path.join(a.out_dir, "offline_coverage.json"), "w"), indent=1)
    sys.exit(0)

# ---------------------------------------------------------------- real-loop shard
methods = a.methods.split(",")
fns = {m: make(m) for m in methods if m != "ar"}
prompts = eval_prompts(tok, 100)
lo, hi = map(int, a.prompts.split(":"))
seeds = [int(s) for s in a.seeds.split(",")]
gen = lambda s: torch.Generator(device="cuda").manual_seed(s)
for m, fn in fns.items():  # warm-up
    spec_k(prompts[0], fn, gen(0), 64)
ar_sample(model, prompts[0], max_new=64, gen=gen(0))
path = os.path.join(a.out_dir, f"{a.name}_s{a.seeds.replace(',', '-')}_p{lo}-{hi}.jsonl")
done = {(json.loads(l)["i"], json.loads(l)["s"]) for l in open(path) if json.loads(l)["m"] == methods[-1]} if os.path.exists(path) else set()
f = open(path, "a")
gpu = torch.cuda.get_device_name(0)


def timed(fn):
    torch.cuda.synchronize(); t0 = time.perf_counter(); out = fn(); torch.cuda.synchronize()
    return out, time.perf_counter() - t0


t0 = time.time()
for s in seeds:
    for i in range(lo, hi):
        if (i, s) in done:
            continue
        seed, rows = i + 1000 * s, []
        for m in methods:
            if m == "ar":
                out, dt = timed(lambda: ar_sample(model, prompts[i], max_new=a.max_new, gen=gen(seed)))
                rows.append({"i": i, "s": s, "m": "ar", "time": dt, "tokens": out.numel(), "gpu": gpu})
            else:
                (out, st), dt = timed(lambda: spec_k(prompts[i], fns[m], gen(seed), a.max_new))
                rows.append({"i": i, "s": s, "m": m, "time": dt, "tokens": out.numel(), "gpu": gpu, **st})
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        if (i + 1) % 10 == 0:
            print(f"seed {s} prompt {i + 1} ({time.time() - t0:.0f}s)", flush=True)
print("shard done", flush=True)
