"""Results table + 3 plots for IMLE-TV fine-tuning of CD5.
  python imle_tv/report.py --run_dir runs/cd5-imle-k5 --res results/imle --out imle_tv/results
"""
import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True)
p.add_argument("--res", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
BASE = 60000

ev = [json.loads(x) for x in open(os.path.join(a.run_dir, "eval.jsonl"))]
ev = {e["step"]: e for e in ev}
tr = [json.loads(x) for x in open(os.path.join(a.run_dir, "train.jsonl"))]


def per_prompt(path, m):
    """{(i,s): (accepted, rounds, tokens, time)} for method m."""
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["m"] == m:
            out[(r["i"], r["s"])] = (r["accepted"], r["rounds"], r["tokens"], r["time"], r.get("t_draft", 0.0))
    return out


ref_path = os.path.join(a.res, "speed_ref.jsonl")
ref = json.load(open(os.path.join(a.res, "speed_ref_summary.json")))
ar_tps = ref["ar_tok_per_s"]
base = per_prompt(ref_path, "cd5_tv")
rng = np.random.default_rng(0)


def stats(pp, other=None):
    keys = sorted(pp)
    acc, rnd, tok, tim, td = (np.array([pp[k][j] for k in keys]) for j in range(5))
    r = {"AL": tok.sum() / rnd.sum(), "drafted": acc.sum() / rnd.sum(), "draft_ms": td.sum() / rnd.sum(),
         "tok_s": tok.sum() / tim.sum(), "n": len(keys)}
    r["speedup"] = r["tok_s"] / ar_tps
    if other is not None:  # paired bootstrap over prompts (all seeds of a prompt together) of drafted/round diff
        P = sorted({k[0] for k in keys})
        A = {i: [k for k in keys if k[0] == i] for i in P}

        def agg(d, ks):
            return np.array([sum(d[k][0] for k in A[i]) for i in ks]), np.array([sum(d[k][1] for k in A[i]) for i in ks])
        a1, r1 = agg(pp, P)
        a0, r0 = agg(other, P)
        idx = rng.integers(0, len(P), (2000, len(P)))
        d = a1[idx].sum(1) / r1[idx].sum(1) - a0[idx].sum(1) / r0[idx].sum(1)
        r["diff"] = a1.sum() / r1.sum() - a0.sum() / r0.sum()
        r["diff_ci"] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
    return r


rows = [("Original CD5", BASE, stats(base), ev.get(0))]
for s in range(20000, 200001, 20000):
    f = os.path.join(a.res, "curve", f"speed_imle_{BASE + s}.jsonl")
    if os.path.exists(os.path.join(a.res, "curve", f"speed_imle_{BASE + s}_summary.json")):
        pp = per_prompt(f, "imle")
        rows.append(("CD5 + IMLE-TV", BASE + s, stats({k: v for k, v in pp.items() if k in base}, base), ev.get(s)))

hdr = ("| Method | Total steps | Real AL ↑ | Δ drafted/round vs CD5 [95% CI] | Expected AL ↑ | AR TV ↓ | Draft ms | Tok/s ↑ "
       "| Speedup ↑ |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
lines = [hdr]
for name, tot, r, e in rows:
    d = f"{r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]" if "diff" in r else "—"
    ex = f"{e['ema/expected_al']:.3f}" if e else "—"
    tv = f"{e['ema/tv_ar']:.4f}" if e else "—"
    lines.append(f"| {name} | {tot // 1000}k | {r['AL']:.3f} | {d} | {ex} | {tv} | {r['draft_ms']:.1f} | {r['tok_s']:.1f} "
                 f"| {r['speedup']:.2f}× |")
fin = os.path.join(a.res, "speed_final_summary.json")
extra = ""
if os.path.exists(fin):
    F = json.load(open(fin))
    S = F["summary"]
    extra = (f"\nFinal interleaved run (one process; AR {F['ar_tok_per_s']:.1f} tok/s): "
             + "; ".join(f"{m} AL {S[m]['tokens_per_round']:.3f}, {S[m]['tok_per_s']:.1f} tok/s, {S[m]['speedup']:.3f}× "
                         f"[{S[m]['speedup_ci'][0]:.3f}, {S[m]['speedup_ci'][1]:.3f}]"
                         for m in ["sigma_selfspec", "cd5_tv", "imle_260k"] if m in S)
             + (f"; IMLE−CD5 drafted/round {S['diff:imle_260k-cd5_tv']['drafted']:+.3f} "
                f"[{S['diff:imle_260k-cd5_tv']['ci'][0]:+.3f}, {S['diff:imle_260k-cd5_tv']['ci'][1]:+.3f}]"
                if "diff:imle_260k-cd5_tv" in S else "") + "\n")
sig = ref["summary"]["sigma_selfspec"]
table = ("\n".join(lines) + f"\n\nA100, 100 held-out prompts × 3 paired seeds, T=1. AR {ar_tps:.1f} tok/s; Sigma self-spec AL "
         f"{sig['tokens_per_round']:.3f}, {sig['speedup']:.2f}×. Real AL includes the bonus token. Expected AL / AR TV: "
         f"offline, held-out on-policy rows, EMA weights, one fresh z.\n" + extra)
open(os.path.join(a.out, "table.md"), "w").write(table)
json.dump({"rows": [{"name": n, "total_steps": t, **r, "offline": {k: v for k, v in (e or {}).items() if "by_pos" not in k}}
                    for n, t, r, e in rows]}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
print(table)

# ---- plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
x = [(t - BASE) // 1000 for _, t, _, _ in rows[1:]]
ax[0].plot(x, [r["AL"] for _, _, r, _ in rows[1:]], "o-", color="#c0392b", label="CD5 + IMLE-TV (K=5)")
ax[0].axhline(rows[0][2]["AL"], color="k", ls="--", label=f"original CD5 ({rows[0][2]['AL']:.2f})")
ax[0].set(xlabel="additional steps (k)", ylabel="real AL (tokens/round, incl. bonus)", title="Real AL (3 seeds)")
ax[0].legend()
st = np.array([t["step"] for t in tr]) / 1000
k = max(1, len(tr) // 400)


def sm(v, w=50):
    v = np.array(v)
    return np.convolve(v, np.ones(w) / w, mode="valid") if len(v) > w else v


for key, c, lab in [("tv_avgK", "#7f8c8d", "mean over K=5 (= random z)"), ("tv_minK", "#c0392b", "min over K=5 (trained)")]:
    v = sm([t[key] for t in tr])
    ax[1].plot(st[len(st) - len(v):][::k], v[::k], color=c, label=lab)
ax[1].set(xlabel="additional steps (k)", ylabel="position-weighted AR TV (train)", title="Train: min vs mean TV over candidates")
ax[1].legend()
es = sorted(ev)
ax[2].plot([s / 1000 for s in es], [ev[s]["ema/tv_ar"] for s in es], "o-", ms=3, color="#c0392b", label="AR TV, fresh z (all slots)")
ax2 = ax[2].twinx()
ax2.plot([s / 1000 for s in es], [ev[s]["ema/tvw_ar_rand"] for s in es], "s-", ms=3, color="#2980b9", label="position-weighted")
ax2.plot([s / 1000 for s in es], [ev[s]["ema/tvw_ar_minK"] for s in es], "^-", ms=3, color="#27ae60", label="position-weighted, min over 5 z")
ax[2].set(xlabel="additional steps (k)", ylabel="mean AR TV", title="Held-out AR TV (EMA)")
ax2.set_ylabel("position-weighted AR TV")
h1, l1 = ax[2].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "imle_curves.png"), dpi=130)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.0))
ax[0].plot([s / 1000 for s in es], [ev[s]["ema/sens_student"] for s in es], "o-", ms=3, label="student")
ax[0].axhline(ev[0]["ema/sens_teacher"], color="k", ls="--", label="Sigma drafter")
ax[0].set(xlabel="additional steps (k)", ylabel="TV(q(z1), q(z2))", title="Noise sensitivity (held-out)")
ax[0].legend()
ax[1].plot([s / 1000 for s in es], [ev[s]["ema/tv_diff"] for s in es], "o-", ms=3)
ax[1].set(xlabel="additional steps (k)", ylabel="TV to Sigma diffusion draft (same z)", title="Diffusion-teacher TV (diagnostic)")
ax[2].plot(st[::k][:len(sm([t['grad_norm'] for t in tr])[::k])], sm([t["grad_norm"] for t in tr])[::k])
ax[2].set(xlabel="additional steps (k)", ylabel="grad norm (pre-clip)", title="Gradient norm")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "imle_diagnostics.png"), dpi=130)
