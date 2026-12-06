"""Real decoding benchmark = scripts/eval_speed.py of the public repo (same prompts, seeds, interleaving, verify logic,
bootstrap) plus drafters with the causal head (run through spec_head.spec_sample_q, which also times the head).

  python causal_head/eval_head.py --name final cd5=data/cd5_tv_60k.pt \
      --head cd5_head=data/cd5_tv_60k.pt::runs/cd5-causalhead/head-40000.pt --seeds 3
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from head import load_head, make_head_draft_fn  # noqa: E402
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import DraftConsts, load_sigma  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_sample  # noqa: E402
from scd.student import load_student  # noqa: E402
from spec_head import spec_sample_q  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("drafters", nargs="*", help="name=path/to/backbone.pt")
p.add_argument("--head", action="append", default=[], help="name=backbone.pt::head.pt")
p.add_argument("--name", required=True)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--n_prompts", type=int, default=100)
p.add_argument("--max_new", type=int, default=512)
p.add_argument("--no_ref", action="store_true")
p.add_argument("--out_dir", default="results")
a = p.parse_args()
torch.backends.cuda.enable_cudnn_sdp(False)

tok, model = load_sigma()
dc = DraftConsts(model)
prompts = eval_prompts(tok, a.n_prompts)
drafts = {} if a.no_ref else {"sigma_selfspec": ("plain", make_draft_fn(model, dc))}
for spec in a.drafters:
    name, path = spec.split("=", 1)
    st, ck = load_student(model, path)
    drafts[name] = ("plain", make_draft_fn(model, dc, st))
    print(f"{name}: {path} step {ck['step']} layers {ck['layers']}", flush=True)
HEAD_EV = []
for spec in a.head:
    name, paths = spec.split("=", 1)
    bpath, hpath = paths.split("::")
    st, ck = load_student(model, bpath)
    hd, hck = load_head(model, hpath)
    drafts[name] = ("head", make_head_draft_fn(model, dc, st, hd, HEAD_EV))
    print(f"{name}: backbone {bpath} step {ck['step']} | head {hpath} step {hck['step']} cfg {hck['cfg']}", flush=True)
gen = lambda s: torch.Generator(device="cuda").manual_seed(s)


def run_spec(kind, fn, pr, **kw):
    if kind == "plain":
        return spec_sample(model, pr, fn, **kw)
    return spec_sample_q(model, pr, fn, head_events=HEAD_EV, **kw)


for kind, fn in drafts.values():  # warm-up
    run_spec(kind, fn, prompts[0], max_new=64, gen=gen(0), timing=True)
ar_sample(model, prompts[0], max_new=64, gen=gen(0))

os.makedirs(a.out_dir, exist_ok=True)
path = os.path.join(a.out_dir, f"speed_{a.name}.jsonl")
recs = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
done = {(r["i"], r["s"]) for r in recs if r["m"] == (list(drafts) or ["ar"])[-1]}
f = open(path, "a")


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


t_start = time.time()
for s in range(a.seeds):
    for i, pr in enumerate(prompts):
        if (i, s) in done:
            continue
        seed, rows = i + 1000 * s, []
        if not a.no_ref:
            out, dt = timed(lambda: ar_sample(model, pr, max_new=a.max_new, gen=gen(seed)))
            rows.append({"i": i, "s": s, "m": "ar", "time": dt, "tokens": out.numel()})
        for k, (kind, fn) in drafts.items():
            (out, st), dt = timed(lambda: run_spec(kind, fn, pr, max_new=a.max_new, gen=gen(seed), timing=True))
            rows.append({"i": i, "s": s, "m": k, "time": dt, "tokens": out.numel(), **st})
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        recs += rows
        if (i + 1) % 20 == 0:
            print(f"seed {s} prompt {i + 1} ({time.time() - t_start:.0f}s)", flush=True)

# ---- summary: paired bootstrap over prompts (all seeds of a prompt resampled together)
P, NB = a.n_prompts, 2000
methods = ([] if a.no_ref else ["ar"]) + list(drafts)
FIELDS = ["time", "tokens", "rounds", "accepted", "t_draft", "t_verify", "t_rest", "t_head"]
agg = {m: {k: torch.zeros(P) for k in FIELDS} for m in methods}
for r in recs:
    if r["m"] in agg:
        for k in FIELDS:
            agg[r["m"]][k][r["i"]] += r.get(k, 0.0)
idx = torch.randint(0, P, (NB, P), generator=torch.Generator().manual_seed(0))


def ratio(m, num, den, boot=False):
    n, d = agg[m][num], agg[m][den]
    return n[idx].sum(1) / d[idx].sum(1) if boot else (n.sum() / d.sum()).item()


def ci(x):
    return [x.quantile(0.025).item(), x.quantile(0.975).item()]


summary = {}
print(f"\n{a.seeds} seeds x {P} prompts on {torch.cuda.get_device_name(0)}; 95% CIs: paired bootstrap over prompts")
if not a.no_ref:
    print(f"AR: {ratio('ar', 'tokens', 'time'):.1f} tok/s")
for m in drafts:
    r = {"tokens_per_round": ratio(m, "tokens", "rounds"), "tokens_ci": ci(ratio(m, "tokens", "rounds", True)),
         "drafted_per_round": ratio(m, "accepted", "rounds"), "drafted_ci": ci(ratio(m, "accepted", "rounds", True)),
         "tok_per_s": ratio(m, "tokens", "time"), "ms_draft_per_round": ratio(m, "t_draft", "rounds"),
         "ms_head_per_round": ratio(m, "t_head", "rounds"), "ms_verify_per_round": ratio(m, "t_verify", "rounds"),
         "ms_rest_per_round": ratio(m, "t_rest", "rounds"), "ms_per_round": 1000 * ratio(m, "time", "rounds")}
    if not a.no_ref:
        r["speedup"] = r["tok_per_s"] / ratio("ar", "tokens", "time")
        r["speedup_ci"] = ci(ratio(m, "tokens", "time", True) / ratio("ar", "tokens", "time", True))
    summary[m] = r
    sp = f" | speedup {r['speedup']:.3f}x [{r['speedup_ci'][0]:.3f},{r['speedup_ci'][1]:.3f}]" if "speedup" in r else ""
    print(f"{m:16s} tokens/round {r['tokens_per_round']:.3f} [{r['tokens_ci'][0]:.3f},{r['tokens_ci'][1]:.3f}] | "
          f"draft {r['ms_draft_per_round']:.2f} ms (head {r['ms_head_per_round']:.2f}), round {r['ms_per_round']:.2f} ms | "
          f"{r['tok_per_s']:.1f} tok/s{sp}")
names = [m for m in drafts if m != "sigma_selfspec"]
for x in names:
    for y in [m for m in drafts if m != x]:
        d = ratio(x, "accepted", "rounds", True) - ratio(y, "accepted", "rounds", True)
        dd = ratio(x, "accepted", "rounds") - ratio(y, "accepted", "rounds")
        e = {"drafted": dd, "ci": ci(d), "p_le_0": (d <= 0).float().mean().item()}
        if not a.no_ref:
            sx = ratio(x, "tokens", "time", True) / ratio("ar", "tokens", "time", True)
            sy = ratio(y, "tokens", "time", True) / ratio("ar", "tokens", "time", True)
            e["speedup_diff"] = summary[x]["speedup"] - summary[y]["speedup"]
            e["speedup_diff_ci"] = ci(sx - sy)
            e["speedup_p_le_0"] = (sx - sy <= 0).float().mean().item()
        summary[f"diff:{x}-{y}"] = e
        extra = f" | speedup {e['speedup_diff']:+.3f} [{e['speedup_diff_ci'][0]:+.3f},{e['speedup_diff_ci'][1]:+.3f}]" if "speedup_diff" in e else ""
        print(f"  {x} - {y}: {dd:+.3f} [{ci(d)[0]:+.3f},{ci(d)[1]:+.3f}] drafted/round{extra}")
json.dump({"gpu": torch.cuda.get_device_name(0), "seeds": a.seeds,
           "ar_tok_per_s": None if a.no_ref else ratio("ar", "tokens", "time"), "summary": summary},
          open(os.path.join(a.out_dir, f"speed_{a.name}_summary.json"), "w"), indent=1)
