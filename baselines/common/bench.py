"""Real-loop benchmark for the baseline comparison (bs=1, T=1, top-p 1, up to 512 new tokens, EOS stop).
100 held-out prompts x 3 paired seeds (seed = prompt + 1000*s), all methods interleaved per prompt on one GPU; shard
prompts over GPUs/jobs with --prompts lo:hi and merge with --summarize.

Method spec  name=KIND[:CKPT][@native]
  ar                                   AR sampling (speedup baseline; always run unless --no_ar)
  sigma | cd5:PATH | dflash_ours:PATH  reference drafters (common/refs.py)
  py:MODULE:PATH                       a baseline: MODULE.build(model, PATH) -> drafter (common/loop.py interface)
  @native                              run in native_loop instead of shared_loop

  python baselines/common/bench.py --name main --prompts 0:50 sigma cd5=cd5:$SCD_DATA/cd5_tv_60k.pt \
      dspark=py:baselines.dspark.drafter:runs/dspark/step-60000.pt dspark_nat=py:baselines.dspark.drafter:...@native
  python baselines/common/bench.py --name main --summarize
"""
import argparse
import glob
import importlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

p = argparse.ArgumentParser()
p.add_argument("methods", nargs="*", help="name=spec (see docstring)")
p.add_argument("--name", required=True)
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--prompts", default="0:100")
p.add_argument("--max_new", type=int, default=512)
p.add_argument("--no_ar", action="store_true")
p.add_argument("--summarize", action="store_true")
p.add_argument("--out_dir", default=os.path.join(os.environ.get("SCD_RESULTS", "/work/zp70/sigma_cd/results"), "baselines"))
a = p.parse_args()
import torch  # noqa: E402

D = os.path.join(a.out_dir, a.name)
os.makedirs(D, exist_ok=True)


def summarize():
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(D, "shard_*.jsonl"))) for l in open(f)]
    methods = list(dict.fromkeys(r["m"] for r in recs))
    keys = sorted({(r["i"], r["s"]) for r in recs})
    have = {(r["i"], r["s"], r["m"]) for r in recs}
    keys = [k for k in keys if all((*k, m) in have for m in methods)]  # paired: every method on every (prompt, seed)
    keep = set(keys)
    recs = [r for r in recs if (r["i"], r["s"]) in keep]
    prompts = sorted({k[0] for k in keys}); seeds = sorted({k[1] for k in keys})
    pix = {i: j for j, i in enumerate(prompts)}
    P = len(prompts)
    F = ["time", "tokens", "rounds", "accepted", "t_draft", "t_verify", "n_drafted"]
    agg = {m: {f: torch.zeros(P, dtype=torch.float64) for f in F} for m in methods}
    per_seed = {m: {s: {f: 0.0 for f in F} for s in seeds} for m in methods}
    hist = {m: torch.zeros(33, dtype=torch.float64) for m in methods}
    for r in recs:
        for f in F:
            agg[r["m"]][f][pix[r["i"]]] += r.get(f, 0.0)
            per_seed[r["m"]][r["s"]][f] += r.get(f, 0.0)
        if "acc_hist" in r:
            hist[r["m"]] += torch.tensor(r["acc_hist"], dtype=torch.float64)
    idx = torch.randint(0, P, (2000, P), generator=torch.Generator().manual_seed(0))
    R = lambda m, n, d: (agg[m][n].sum() / agg[m][d].sum()).item()
    RB = lambda m, n, d: agg[m][n][idx].sum(1) / agg[m][d][idx].sum(1)
    ci = lambda x: [x.quantile(0.025).item(), x.quantile(0.975).item()]
    sd = lambda m, n, d: torch.tensor([per_seed[m][s][n] / max(per_seed[m][s][d], 1e-9) for s in seeds]).std().item()
    out = {"gpu": sorted({r.get("gpu", "?") for r in recs}), "pairs": len(keys), "prompts": P, "seeds": seeds, "methods": {}}
    ar = "ar" in methods
    if ar:
        out["ar_tok_per_s"] = R("ar", "tokens", "time")
    print(f"{len(keys)} (prompt, seed) pairs, {P} prompts, seeds {seeds}, GPU {out['gpu']}; 95% CI = paired bootstrap over prompts")
    if ar:
        print(f"AR: {out['ar_tok_per_s']:.1f} tok/s")
    for m in methods:
        if m == "ar":
            continue
        h = hist[m]
        surv = [(h[j:].sum() / h.sum()).item() for j in range(1, 33)]  # P(at least j drafts accepted)
        cond = [(h[j:].sum() / h[j - 1:].sum()).item() if h[j - 1:].sum() > 0 else None for j in range(1, 33)]
        r = {"AL": R(m, "tokens", "rounds"), "AL_ci": ci(RB(m, "tokens", "rounds")), "AL_sd_seeds": sd(m, "tokens", "rounds"),
             "drafted_per_round": R(m, "accepted", "rounds"), "drafts_per_round": R(m, "n_drafted", "rounds"),
             "ms_draft": R(m, "t_draft", "rounds"), "ms_verify": R(m, "t_verify", "rounds"),
             "ms_round": 1000 * R(m, "time", "rounds"), "tok_per_s": R(m, "tokens", "time"),
             "accept_survival": surv, "accept_conditional": cond}
        if ar:
            r["speedup"] = r["tok_per_s"] / out["ar_tok_per_s"]
            r["speedup_ci"] = ci(RB(m, "tokens", "time") / RB("ar", "tokens", "time"))
            r["speedup_sd_seeds"] = torch.tensor([(per_seed[m][s]["tokens"] / per_seed[m][s]["time"]) /
                                                  (per_seed["ar"][s]["tokens"] / per_seed["ar"][s]["time"]) for s in seeds]).std().item()
        out["methods"][m] = r
        sp = f" | {r['speedup']:.2f}x [{r['speedup_ci'][0]:.2f},{r['speedup_ci'][1]:.2f}]" if ar else ""
        print(f"{m:22s} AL {r['AL']:.3f} [{r['AL_ci'][0]:.2f},{r['AL_ci'][1]:.2f}] sd {r['AL_sd_seeds']:.3f} | drafts/round "
              f"{r['drafts_per_round']:.1f} | draft {r['ms_draft']:.2f} ms verify {r['ms_verify']:.2f} round {r['ms_round']:.2f} ms | "
              f"{r['tok_per_s']:.1f} tok/s{sp}")
    json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1)


if a.summarize:
    summarize()
    sys.exit(0)

from scd.data import eval_prompts  # noqa: E402
from scd.sigma import load_sigma  # noqa: E402
from scd.spec import ar_sample  # noqa: E402
from baselines.common.loop import native_loop, shared_loop  # noqa: E402
from baselines.common.refs import build_ref  # noqa: E402

torch.backends.cuda.enable_cudnn_sdp(False)
tok, model = load_sigma()
lo, hi = map(int, a.prompts.split(":"))
prompts = eval_prompts(tok, 100)  # 0:100 = test
if hi > 100:  # 100.. = validation prompts (tuning / checkpoint choice only; common/valprompts.py)
    from baselines.common.valprompts import val_prompts
    prompts += val_prompts(tok, hi - 100)


def build(spec):
    loop = native_loop if spec.endswith("@native") else shared_loop
    spec = spec.removesuffix("@native")
    if spec.startswith("py:"):
        _, mod, ckpt = spec.split(":", 2)
        return importlib.import_module(mod).build(model, ckpt), loop
    kind, _, ckpt = spec.partition(":")
    return build_ref(model, kind, ckpt or None), loop


methods = {}
for m in a.methods:
    name, spec = m.split("=", 1) if "=" in m else (m, m)
    methods[name] = build(spec)
    print(f"{name}: {spec}", flush=True)
gen = lambda s: torch.Generator(device="cuda").manual_seed(s)
for dr, loop in methods.values():  # warm-up
    loop(model, prompts[0], dr, max_new=64, gen=gen(0))
ar_sample(model, prompts[0], max_new=64, gen=gen(0))

seeds = [int(s) for s in a.seeds.split(",")]
path = os.path.join(D, f"shard_{lo}-{hi}_s{'-'.join(map(str, seeds))}.jsonl")
done = set()
if os.path.exists(path):
    for l in open(path):
        r = json.loads(l)
        done.add((r["i"], r["s"]))
f = open(path, "a")
gpu = torch.cuda.get_device_name(0)


def timed(fn):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


t0 = time.time()
for s in seeds:
    for i in range(lo, hi):
        if (i, s) in done:
            continue
        seed, rows = i + 1000 * s, []
        if not a.no_ar:
            out, dt = timed(lambda: ar_sample(model, prompts[i], max_new=a.max_new, gen=gen(seed)))
            rows.append({"i": i, "s": s, "m": "ar", "time": dt, "tokens": out.numel(), "gpu": gpu})
        for name, (dr, loop) in methods.items():
            (out, st), dt = timed(lambda: loop(model, prompts[i], dr, max_new=a.max_new, gen=gen(seed), timing=True))
            rows.append({"i": i, "s": s, "m": name, "time": dt, "tokens": out.numel(), "gpu": gpu, **st})
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        if (i + 1) % 10 == 0:
            print(f"seed {s} prompt {i + 1} ({time.time() - t0:.0f}s)", flush=True)
print("shard done")
