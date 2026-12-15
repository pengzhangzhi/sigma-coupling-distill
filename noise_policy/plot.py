"""EXP-003 v2 figure: (a) held-out MC-AL HM change vs training step (EMA, better lr per method),
(b) residual-scale sweep and shuffled context for the three policies.  python noise_policy/plot.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
R = "/work/zp70/sigma_cd/results/noise_policy"
RUNS = {"Context MLP": "ctx_mlp_lr1e-4", "Context + noise MLP": "ctxz_mlp_lr3e-4", "Noise Transformer": "tf_lr3e-4",
        "CD5 AR-TV fine-tune": "ft_lr1e-5"}
COL = dict(zip(RUNS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
rows = json.load(open(R + "/summary_offline.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, run in RUNS.items():
    rr = [r for r in rows if r["run"] == run]
    s = [0] + [r["step"] for r in rr]; d = [0] + [r["dhm"] for r in rr]
    lo = [0] + [r["dhm_ci"][0] for r in rr]; hi = [0] + [r["dhm_ci"][1] for r in rr]
    ax[0].plot(s, d, "-o", color=COL[name], lw=2, ms=6, label=name)
    ax[0].fill_between(s, lo, hi, color=COL[name], alpha=0.12, lw=0)
ax[0].axhline(0, color="#9c9c9c", lw=1)
ax[0].set(xlabel="training step", ylabel="Δ MC-AL HM vs CD5 (95% CI)", title="(a) held-out, EMA weights")
ax[0].text(20000, 0.757 * 0.25, "25% of oracle", ha="right", va="bottom", fontsize=8, color="#6b6b6b")
ax[0].axhline(0.757 * 0.25, color="#9c9c9c", lw=1, ls="--")
alphas = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
for name, run in list(RUNS.items())[:3]:
    dg = torch.load(f"{R}/{run}/diag-20000.pt")
    hm = lambda x: (1 / (1 / x).mean()).item()
    b = hm(dg["alpha_0"]["mc_al"])
    ax[1].plot(alphas, [hm(dg[f"alpha_{a}"]["mc_al"]) - b for a in alphas], "-o", color=COL[name], lw=2, ms=6, label=name)
    ax[1].plot([1.0], [hm(dg["shuf_ctx"]["mc_al"]) - b], "x", color=COL[name], ms=10, mew=2)
ax[1].axhline(0, color="#9c9c9c", lw=1)
ax[1].set(xlabel="residual scale α  (×: α=1 with shuffled context)", ylabel="Δ MC-AL HM vs CD5", title="(b) z' = z + α f(z, c)")
for a_ in ax:
    a_.spines[["top", "right"]].set_visible(False); a_.grid(alpha=0.25)
ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("noise_policy/exp003v2.png", dpi=130)
