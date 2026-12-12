"""EXP-002 figure: MC-AL (HM) vs noise norm for learned direction (interpolation) vs magnitude only. python noise_opt/plot002.py <dir>"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
D = sys.argv[1]
hm = lambda x: (1 / (1 / x).mean()).item()
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, src, title in zip(axs, ("ar", "teacher"), ("z* from B (AR target)", "z* from A (teacher target)")):
    r = torch.load(os.path.join(D, f"exp002_{src}.pt"))
    def series(names):
        return [r[n]["z_norm"].mean().item() for n in names], [hm(r[n]["mc_al"]) for n in names]
    al = ["z0", "interp 0.25", "interp 0.5", "interp 0.75", "interp 1", "interp 1.25"]
    no = ["z0", "norm_only 0.25", "norm_only 0.5", "norm_only 0.75", "norm_only 1", "norm_only 1.25"]
    sc = ["scale 0", "scale 0.5", "z0", "scale 1.5", "scale 2", "scale 3", "scale 4"]
    for names, c, lab in ((al, "#257de0", "z0 + α(z* − z0), α = 0…1.25"), (no, "#f47230", "z0 rescaled to the same norm"),
                          (sc, "#00b894", "s · z0, s = 0…4")):
        x, y = series(names)
        ax.plot(x, y, color=c, lw=2, marker="o", ms=5, label=lab)
    for n, mk, lab in (("z*_normalized", "D", "z* rescaled to ‖z0‖"), ("rand_norm*", "s", "random, ‖z*‖"),
                       ("shuffled z*", "X", "z* of another context"), ("z0+mean_disp(train)", "^", "z0 + train mean displacement")):
        ax.scatter([r[n]["z_norm"].mean().item()], [hm(r[n]["mc_al"])], marker=mk, s=60, color="#666666", zorder=3)
        ax.annotate(lab, (r[n]["z_norm"].mean().item(), hm(r[n]["mc_al"])), xytext=(6, -3), textcoords="offset points", fontsize=8, color="#444444")
    ax.axhline(hm(r["z0"]["mc_al"]), color="#999999", lw=1, ls="--")
    ax.set_title(title, fontsize=10, color="#191919"); ax.set_xlabel("mean ‖z‖ (Gaussian shell ≈ 22.6)", color="#666666")
    ax.grid(color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
axs[0].set_ylabel("MC-AL, harmonic mean over 512 blocks", color="#666666")
fig.suptitle("EXP-002: the optimized direction carries the gain; magnitude alone never helps", fontsize=11, color="#191919")
fig.tight_layout(); fig.savefig(os.path.join(D, "exp002.png"), dpi=120); print("ok")
