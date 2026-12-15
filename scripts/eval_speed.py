"""Real decoding benchmark (bs=1, T=1, up to 512 new tokens, EOS stop) on the first 100 held-out prompts:
AR sampling vs Sigma self-speculation vs distilled drafters, all on one GPU, methods interleaved per prompt with the
same seeds (seed = prompt + 1000*s). Reports tokens/round (AL incl. bonus), draft latency, tok/s, speedup vs AR,
with paired bootstrap 95% CIs over prompts.

  python scripts/eval_speed.py --name final cd5=runs/cd5/best.pt cd15=runs/cd15/best.pt --seeds 3

Writes results/speed_<name>.jsonl (per prompt; resumable) and results/speed_<name>_summary.json.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import eval_prompts  # noqa: E402
from scd.sigma import DraftConsts, load_sigma  # noqa: E402
from scd.spec import ar_sample, make_draft_fn, spec_sample  # noqa: E402
from scd.student import load_student  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("drafters", nargs="*", help="name=path/to/ckpt.pt, or name=student.pt+policy_ckpt.pt (noise_policy)")
p.add_argument("--name", required=True)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--seed0", type=int, default=0, help="first seed (split seeds across jobs, then merge the jsonl files)")
p.add_argument("--n_prompts", type=int, default=100)
p.add_argument("--max_new", type=int, default=512)
p.add_argument("--no_ref", action="store_true", help="skip AR and Sigma (learning-curve evals of drafters only)")
p.add_argument("--out_dir", default="results")
a = p.parse_args()
torch.backends.cuda.enable_cudnn_sdp(False)

tok, model = load_sigma()
dc = DraftConsts(model)
prompts = eval_prompts(tok, a.n_prompts)
drafts = {} if a.no_ref else {"sigma_selfspec": make_draft_fn(model, dc)}
for spec in a.drafters:
    name, path = spec.split("=", 1)
    path, pol = (path.split("+", 1) + [""])[:2]
    st, ck = load_student(model, path)
    drafts[name] = make_draft_fn(model, dc, st)
    if pol:  # learned noise policy z' = z + f(z, c) in front of the frozen student
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "noise_policy"))
        from policy import make_policy, policy_draft_fn
        pk = torch.load(pol, map_location="cuda", weights_only=False)
        net = make_policy(pk["arch"], model.encoder.norm.weight.shape[0]).cuda().eval()
        net.load_state_dict(pk["ema"])
        drafts[name] = policy_draft_fn(model, dc, st, net)
        print(f"{name}: + noise policy {pol} ({pk['arch']}, step {pk['step']})", flush=True)
    print(f"{name}: {path} step {ck['step']} layers {ck['layers']}", flush=True)
gen = lambda s: torch.Generator(device="cuda").manual_seed(s)

for fn in drafts.values():  # warm-up
    spec_sample(model, prompts[0], fn, max_new=64, gen=gen(0))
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
for s in range(a.seed0, a.seed0 + a.seeds):
    for i, pr in enumerate(prompts):
        if (i, s) in done:
            continue
        seed, rows = i + 1000 * s, []
        if not a.no_ref:
            out, dt = timed(lambda: ar_sample(model, pr, max_new=a.max_new, gen=gen(seed)))
            rows.append({"i": i, "s": s, "m": "ar", "time": dt, "tokens": out.numel()})
        for k, fn in drafts.items():
            (out, st), dt = timed(lambda: spec_sample(model, pr, fn, max_new=a.max_new, gen=gen(seed), timing=True))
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
agg = {m: {k: torch.zeros(P) for k in ["time", "tokens", "rounds", "accepted", "t_draft"]} for m in methods}
for r in recs:
    if r["m"] in agg:
        for k in agg[r["m"]]:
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
    r = {"tokens_per_round": ratio(m, "tokens", "rounds"), "drafted_per_round": ratio(m, "accepted", "rounds"),
         "drafted_ci": ci(ratio(m, "accepted", "rounds", True)), "tok_per_s": ratio(m, "tokens", "time"),
         "ms_draft_per_round": ratio(m, "t_draft", "rounds"), "ms_per_round": 1000 * ratio(m, "time", "rounds")}
    if not a.no_ref:
        r["speedup"] = r["tok_per_s"] / ratio("ar", "tokens", "time")
        r["speedup_ci"] = ci(ratio(m, "tokens", "time", True) / ratio("ar", "tokens", "time", True))
    summary[m] = r
    sp = f" | speedup {r['speedup']:.3f}x [{r['speedup_ci'][0]:.3f},{r['speedup_ci'][1]:.3f}]" if "speedup" in r else ""
    print(f"{m:16s} tokens/round {r['tokens_per_round']:.3f} | drafted/round {r['drafted_per_round']:.3f} "
          f"[{r['drafted_ci'][0]:.3f},{r['drafted_ci'][1]:.3f}] | draft {r['ms_draft_per_round']:.2f} ms, "
          f"round {r['ms_per_round']:.2f} ms | {r['tok_per_s']:.1f} tok/s{sp}")
names = [m for m in drafts if m != "sigma_selfspec"]
for x in names:
    for y in [m for m in drafts if m != x]:
        d = ratio(x, "accepted", "rounds", True) - ratio(y, "accepted", "rounds", True)
        dd = ratio(x, "accepted", "rounds") - ratio(y, "accepted", "rounds")
        summary[f"diff:{x}-{y}"] = {"drafted": dd, "ci": ci(d), "p_le_0": (d <= 0).float().mean().item()}
        print(f"  {x} - {y}: {dd:+.3f} [{ci(d)[0]:+.3f},{ci(d)[1]:+.3f}] drafted/round")
json.dump({"gpu": torch.cuda.get_device_name(0), "seeds": a.seeds,
           "ar_tok_per_s": None if a.no_ref else ratio("ar", "tokens", "time"), "summary": summary},
          open(os.path.join(a.out_dir, f"speed_{a.name}_summary.json"), "w"), indent=1)
