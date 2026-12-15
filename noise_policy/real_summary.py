"""Merge the split-seed real-loop runs (scripts/eval_speed.py --seed0) and summarize: tokens/round (AL incl. bonus),
draft ms/round, tok/s, speedup vs AR, paired bootstrap over prompts (all seeds of a prompt resampled together).
  python noise_policy/real_summary.py DIR (e.g. results/noise_policy/real)"""
import glob, json, sys
import torch
D = sys.argv[1]
recs = [json.loads(l) for f in sorted(glob.glob(D + "/speed_*.jsonl")) for l in open(f)]
methods = list(dict.fromkeys(r["m"] for r in recs))
P, NB = 100, 2000
agg = {m: {k: torch.zeros(P) for k in ["time", "tokens", "rounds", "accepted", "t_draft"]} for m in methods}
for r in recs:
    for k in agg[r["m"]]:
        agg[r["m"]][k][r["i"]] += r.get(k, 0.0)
seeds = len({r["s"] for r in recs})
idx = torch.randint(0, P, (NB, P), generator=torch.Generator().manual_seed(0))
rat = lambda m, n, d, b=False: (agg[m][n][idx].sum(1) / agg[m][d][idx].sum(1)) if b else (agg[m][n].sum() / agg[m][d].sum()).item()
ci = lambda x: [x.quantile(.025).item(), x.quantile(.975).item()]
out = {"seeds": seeds, "n_prompts": P}
print(f"{D}: {seeds} seeds x {P} prompts")
for m in methods:
    r = {"tok_per_s": rat(m, "tokens", "time")}
    if m != "ar":
        r.update(al=rat(m, "tokens", "rounds"), al_ci=ci(rat(m, "tokens", "rounds", True)), ms_draft=rat(m, "t_draft", "rounds"),
                 ms_round=1000 * rat(m, "time", "rounds"), speedup=r["tok_per_s"] / rat("ar", "tokens", "time"),
                 speedup_ci=ci(rat(m, "tokens", "time", True) / rat("ar", "tokens", "time", True)))
        if m != "cd5" and "cd5" in agg:
            dal = rat(m, "tokens", "rounds", True) - rat("cd5", "tokens", "rounds", True)
            dsp = rat(m, "tokens", "time", True) / rat("cd5", "tokens", "time", True)
            r.update(dal_vs_cd5=r["al"] - rat("cd5", "tokens", "rounds"), dal_ci=ci(dal),
                     speed_ratio_vs_cd5=r["tok_per_s"] / rat("cd5", "tokens", "time"), speed_ratio_ci=ci(dsp))
    out[m] = r
    s = f"{m:15s} {r['tok_per_s']:6.1f} tok/s"
    if m != "ar":
        s += (f" | AL {r['al']:.3f} [{r['al_ci'][0]:.3f},{r['al_ci'][1]:.3f}] | draft {r['ms_draft']:.2f} ms round {r['ms_round']:.2f} ms"
              f" | speedup {r['speedup']:.3f}x [{r['speedup_ci'][0]:.3f},{r['speedup_ci'][1]:.3f}]")
        if "dal_vs_cd5" in r:
            s += (f" | dAL vs CD5 {r['dal_vs_cd5']:+.3f} [{r['dal_ci'][0]:+.3f},{r['dal_ci'][1]:+.3f}]"
                  f" tok/s ratio {r['speed_ratio_vs_cd5']:.3f} [{r['speed_ratio_ci'][0]:.3f},{r['speed_ratio_ci'][1]:.3f}]")
    print(s)
json.dump(out, open(D + "/summary.json", "w"), indent=1)
