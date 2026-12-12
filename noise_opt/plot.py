"""EXP-001 figures from the four result files. python noise_opt/plot.py <results dir>"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

D = sys.argv[1]
RUNS = [("teacher", "0.01", "A: teacher target, lr 0.01"), ("teacher", "0.1", "A: teacher target, lr 0.1"),
        ("ar", "0.01", "B: AR target, lr 0.01"), ("ar", "0.1", "B: AR target, lr 0.1")]
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
R = {}
for t, lr, lab in RUNS:
    p = os.path.join(D, f"{t}_lr{lr}.pt")
    if os.path.exists(p):
        R[lab] = torch.load(p, weights_only=False)


def hm(x):
    return (1 / (1 / x).mean()).item()


def steps(r):
    return sorted(k for k in r["metrics"] if k != "teacher")


def style(ax, title, xl, yl):
    ax.set_title(title, fontsize=10, color=TXT)
    ax.set_xlabel(xl, color=SUB); ax.set_ylabel(yl, color=SUB)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def xs(r):  # step axis with 0 shown at 0.5 on a log scale
    return [max(s, 0.5) for s in steps(r)]


fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))
# 1-2: TV curves (weighted, as optimized)
for ax, key, title in [(axs[0, 0], "tvT_w", "1. Weighted TV to the fixed diffusion teacher"),
                       (axs[0, 1], "tvR_w", "2. Weighted TV to the fixed AR targets")]:
    for c, (lab, r) in zip(C, R.items()):
        ax.plot(xs(r), [r["metrics"][s][key].mean() for s in steps(r)], color=c, lw=2, marker="o", ms=4, label=lab)
    sig = next(iter(R.values()))["metrics"]["teacher"][key].mean()
    ax.axhline(sig, color=SUB, ls="--", lw=1)
    ax.text(0.55, sig, " Sigma teacher", color=SUB, fontsize=8, va="bottom")
    ax.set_xscale("log")
    style(ax, title, "noise optimization steps (0 plotted at 0.5)", "weighted TV")
    ax.legend(fontsize=8, frameon=False)
# 3: MC-AL HM vs steps
ax = axs[0, 2]
for c, (lab, r) in zip(C, R.items()):
    ax.plot(xs(r), [hm(r["metrics"][s]["mc_al"]) for s in steps(r)], color=c, lw=2, marker="o", ms=4, label=lab)
r0 = next(iter(R.values()))
for v, lab in [(hm(r0["metrics"][0]["mc_al"]), "CD5 (step 0)"), (hm(r0["metrics"]["teacher"]["mc_al"]), "Sigma teacher")]:
    ax.axhline(v, color=SUB, ls="--", lw=1); ax.text(0.55, v, " " + lab, color=SUB, fontsize=8, va="bottom")
ax.set_xscale("log")
style(ax, "3. MC-AL (harmonic mean over blocks)", "noise optimization steps (0 plotted at 0.5)", "tokens / round")
ax.legend(fontsize=8, frameon=False)
# 4: MC-AL vs relative displacement
ax = axs[1, 0]
for c, (lab, r) in zip(C, R.items()):
    ax.plot([r["metrics"][s]["dz_rel"].mean() for s in steps(r)], [hm(r["metrics"][s]["mc_al"]) for s in steps(r)],
            color=c, lw=2, marker="o", ms=4, label=lab)
style(ax, "4. MC-AL vs noise displacement", "mean ||z - z0|| / ||z0||", "MC-AL (HM)")
ax.legend(fontsize=8, frameon=False)
# 5: per-block MC-AL improvement at the final step
ax = axs[1, 1]
for c, (lab, r) in zip(C, R.items()):
    d = (r["metrics"][steps(r)[-1]]["mc_al"] - r["metrics"][0]["mc_al"]).numpy()
    ax.hist(d, bins=60, range=(-6, 10), histtype="step", lw=2, color=c, label=f"{lab} (median {float(torch.tensor(d).median()):+.2f})")
ax.axvline(0, color=SUB, lw=1)
style(ax, "5. Per-block MC-AL change, final step vs step 0", "Δ MC-AL per block (mean of 8 paired draws)", "blocks")
ax.legend(fontsize=8, frameon=False)
# 6: TV improvement vs MC-AL improvement (per block, final step), the optimized TV for each variant
ax = axs[1, 2]
for c, (lab, r) in zip(C, R.items()):
    key = "tvT_w" if lab.startswith("A") else "tvR_w"
    m = r["metrics"]
    dtv = (m[0][key] - m[steps(r)[-1]][key]).numpy()
    dal = (m[steps(r)[-1]]["mc_al"] - m[0]["mc_al"]).numpy()
    rho = torch.corrcoef(torch.stack([torch.tensor(dtv), torch.tensor(dal)]))[0, 1].item()
    ax.scatter(dtv, dal, s=9, color=c, alpha=0.45, label=f"{lab}: r = {rho:+.2f}", linewidths=0)
ax.axhline(0, color=SUB, lw=1); ax.axvline(0, color=SUB, lw=1)
style(ax, "6. Per block: optimized-TV reduction vs MC-AL gain", "reduction in the optimized weighted TV", "Δ MC-AL")
ax.legend(fontsize=8, frameon=False, markerscale=2)
fig.suptitle("EXP-001: oracle noise optimization of frozen CD5 (512 held-out blocks, 100 Adam steps on z only)",
             fontsize=12, color=TXT)
fig.tight_layout()
fig.savefig(os.path.join(D, "noise_opt.png"), dpi=120)
print("saved", os.path.join(D, "noise_opt.png"))
