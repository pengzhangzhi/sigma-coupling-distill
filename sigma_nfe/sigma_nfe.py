"""Sigma self-spec with 1 vs 2 diffusion calls per round (official two-call procedure of generate_speculative):
grid = Sigma._log_snr_gamma_grid(calls, gamma_0, gamma_1); call i denoises at grid[i]; between calls
z <- sqrt(sigmoid(-g_s)) * x_reconst + sqrt(sigmoid(g_s)) * fresh_noise; the draft is read out from the last call's
logits. 1 call == our existing teacher (grid[0] = gamma_1). Drafts are sampled at T=1 from softmax(final logits) and
verified with the unmodified lossless loop scd.spec.spec_sample (the proposal is conditioned on z and the fresh noise,
which are independent of the target, so acceptance with q = softmax(final logits) stays exact).

  python sigma_nfe/sigma_nfe.py --check
  python sigma_nfe/sigma_nfe.py --seeds 0 --prompts 0:50
  python sigma_nfe/sigma_nfe.py --summarize
"""
import argparse
import glob
import json
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--check", action="store_true")
p.add_argument("--summarize", action="store_true")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--prompts", default="0:100")
p.add_argument("--out_dir", default="results/nfe")
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
import torch  # noqa: E402

if a.summarize:
    recs = [json.loads(l) for f in glob.glob(os.path.join(a.out_dir, "nfe_s*.jsonl")) for l in open(f)]
    by = {(r["i"], r["s"], r["m"]): r for r in recs}
    keys = sorted({(r["i"], r["s"]) for r in recs if all((r["i"], r["s"], m) in by for m in ["nfe1", "nfe2"])})
    prompts = sorted({k[0] for k in keys}); pix = {i: j for j, i in enumerate(prompts)}; P = len(prompts)
    agg = {m: {f: torch.zeros(P, dtype=torch.float64) for f in ["tokens", "rounds", "t_draft", "time"]} for m in ["nfe1", "nfe2"]}
    for (i, s) in keys:
        for m in agg:
            for f in agg[m]:
                agg[m][f][pix[i]] += by[(i, s, m)].get(f, 0.0)
    idx = torch.randint(0, P, (2000, P), generator=torch.Generator().manual_seed(0))
    R = lambda m, n, d, b=False: (agg[m][n][idx].sum(1) / agg[m][d][idx].sum(1)) if b else (agg[m][n].sum() / agg[m][d].sum()).item()
    ci = lambda x: [x.quantile(0.025).item(), x.quantile(0.975).item()]
    out = {"pairs": len(keys), "gpu": sorted({r.get("gpu") for r in recs})}
    for m in agg:
        out[m] = {"AL": R(m, "tokens", "rounds"), "AL_ci": ci(R(m, "tokens", "rounds", True)), "ms_draft": R(m, "t_draft", "rounds")}
    rel = R("nfe2", "tokens", "rounds", True) / R("nfe1", "tokens", "rounds", True) - 1
    out["rel_AL"] = out["nfe2"]["AL"] / out["nfe1"]["AL"] - 1
    out["rel_AL_ci"] = ci(rel)
    out["dAL_ci"] = ci(R("nfe2", "tokens", "rounds", True) - R("nfe1", "tokens", "rounds", True))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.out_dir, "nfe_summary.json"), "w"), indent=1)
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import DraftConsts, load_sigma, new_cache  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_greedy, spec_sample  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
dc = DraftConsts(model)
g0, g1 = model.gamma_bounds()
E = model.replaid_embedding_matrix().float()
HOLD = {"gen": None}  # the per-run generator; the 2-call draft takes its fresh noise from it (after z, as Sigma does)


def make_nfe_draft(calls):
    grid = model._log_snr_gamma_grid(calls, g0, g1, "cuda")

    def draft(z, cache, key_valid, block_pos):
        for i in range(calls):
            logits, x_reconst, _, _ = model._denoise_block(z, grid[i:i + 1], cache, key_valid, block_pos, E, None, 1.0)
            if i + 1 < calls:
                gs = grid[i + 1:i + 2]
                noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=HOLD["gen"])
                z = torch.sigmoid(-gs).sqrt() * x_reconst.double() + torch.sigmoid(gs).sqrt() * noise
        return logits
    return draft


drafts = {"nfe1": make_nfe_draft(1), "nfe2": make_nfe_draft(2)}


def run(m, pr, seed, **kw):
    g = torch.Generator(device="cuda").manual_seed(seed)
    HOLD["gen"] = g
    return spec_sample(model, pr, drafts[m], gen=g, **kw)


if a.check:
    prompts = eval_prompts(tok, 3)
    print("== greedy loop with our drafts == Sigma's official generate_speculative(diffusion_calls_per_round=c)")
    for c in (1, 2):
        for i, pr in enumerate(prompts):
            off, st = model.generate_speculative(pr[None], max_new_tokens=160, diffusion_calls_per_round=c, return_stats=True,
                                                 generator=torch.Generator(device="cuda").manual_seed(i))
            g = torch.Generator(device="cuda").manual_seed(i)
            HOLD["gen"] = g
            mine, st2 = spec_greedy(model, pr, drafts[f"nfe{c}"], max_new=160, gen=g)
            print(f"  calls={c} prompt {i}: identical {torch.equal(off[0, pr.numel():], mine)} | rounds {st['rounds']}/{st2['rounds']} "
                  f"| official AL (excl. bonus) {st['mean_accepted_length']:.2f}", flush=True)
    print("== 1-call draft == our existing teacher draft fn (bit-exact logits)")
    with torch.no_grad():
        pr = prompts[0]; P = pr.numel(); c_ = new_cache(model)
        model._encode_clean(pr[None], 0, torch.arange(P, device="cuda")[None], torch.ones(1, P, dtype=torch.bool, device="cuda"), c_)
        z = torch.randn(1, 32, 16, device="cuda", dtype=torch.float64)
        kv = torch.ones(1, P, dtype=torch.bool, device="cuda"); bp = (P + torch.arange(32, device="cuda"))[None]
        print(f"  equal: {torch.equal(drafts['nfe1'](z, c_, kv, bp), make_draft_fn(model, dc)(z, c_, kv, bp))}")
    print("== losslessness at T=1 with the 2-call draft (first token, 4000 samples; chi2 df=40: mean 40, sd 8.9)")
    ctx = prompts[1]
    with torch.no_grad():
        h = model._encode_clean(ctx[None], 0, torch.arange(ctx.numel(), device="cuda")[None],
                                torch.ones(1, ctx.numel(), dtype=torch.bool, device="cuda"), new_cache(model))
        pr_ = model.ar_head(h[:, -1]).float().softmax(-1)[0]
    g = torch.Generator(device="cuda").manual_seed(0); HOLD["gen"] = g
    spec = torch.stack([spec_sample(model, ctx, drafts["nfe2"], max_new=2, eos=None, gen=g)[0][0] for _ in range(4000)])
    arx = torch.stack([ar_sample(model, ctx, max_new=1, eos=None, gen=g)[0] for _ in range(4000)])
    top = pr_.argsort(descending=True)[:40]

    def chi2(s):
        f = torch.bincount(s, minlength=pr_.numel()).float() / 4000
        o = torch.cat([f[top], (1 - f[top].sum())[None]]) * 4000
        e = torch.cat([pr_[top], (1 - pr_[top].sum())[None]]) * 4000
        return float(((o - e) ** 2 / e).sum())
    print(f"  chi2 spec {chi2(spec):.1f} | chi2 AR control {chi2(arx):.1f}")
    sys.exit(0)

prompts = eval_prompts(tok, 100)
lo, hi = map(int, a.prompts.split(":"))
seeds = [int(s) for s in a.seeds.split(",")]
for m in drafts:
    run(m, prompts[0], 0, max_new=64, timing=True)
path = os.path.join(a.out_dir, f"nfe_s{a.seeds.replace(',', '-')}_p{lo}-{hi}.jsonl")
f = open(path, "a")
gpu = torch.cuda.get_device_name(0)
t0 = time.time()
for s in seeds:
    for i in range(lo, hi):
        rows = []
        for m in drafts:
            torch.cuda.synchronize(); t = time.perf_counter()
            out, st = run(m, prompts[i], i + 1000 * s, max_new=512, timing=True)
            torch.cuda.synchronize()
            rows.append({"i": i, "s": s, "m": m, "time": time.perf_counter() - t, "tokens": out.numel(), "gpu": gpu, **st})
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        if (i + 1) % 10 == 0:
            print(f"seed {s} prompt {i + 1} ({time.time() - t0:.0f}s)", flush=True)
print("shard done")
