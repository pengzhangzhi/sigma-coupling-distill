"""Debug-round figure: held-out MC-AL (harmonic mean over anchors ~ real tokens/round) change vs step, one panel per
critic family. python dmad_tv/plot_debug.py <out.png>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = os.environ.get("SCD_RUNS", "/work/zp70/sigma_cd/runs")
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
PANELS = [
    ("Diffusion-path critic (noised, SN)", [("r1-soft-n5-sn", "soft emb"), ("r1-samp-n5-sn", "sampled tokens"),
                                           ("r1-samp-n5-sn-gap", "sampled + gap routing"), ("r2-glr5e-7", "sampled, G lr 5e-7")]),
    ("Controls / TV hybrids (diffusion critic)", [("r2-nullD", "random frozen D"), ("r2-aronly", "AR head only"),
                                                 ("r2-hyb-l04", "TV + GAN λ0.04"), ("r2-hyb-l15", "TV + GAN λ0.15")]),
    ("AR-path critic (3072-d emb, causal)", [("r3-ar-samp", "sampled, pure GAN"), ("r3-ar-soft", "soft, pure GAN"),
                                            ("r3-ar-samp-hyb04", "TV + GAN λ0.04"), ("r3-ar-samp-hyb15", "TV + GAN λ0.15")]),
    ("Oracle critic = exact verifier acceptance", [("r4-oracle-pure", "oracle only"), ("r4-oracle-tv-l02", "TV + oracle 0.02"),
                                                   ("r4-oracle-tv-l1", "TV + oracle 0.1"), ("r4-oracle-tv-l1-lr1e5", "TV + oracle 0.1, lr 1e-5")]),
]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
for ax, (title, runs) in zip(axs, PANELS):
    for c, (r, lab) in zip(C, runs):
        p = os.path.join(R, r, "eval.jsonl")
        if not os.path.exists(p):
            continue
        ev = [json.loads(x) for x in open(p)]
        b = ev[0]["ema/mc_al_hm"]
        ax.plot([e["step"] / 1000 for e in ev], [e["ema/mc_al_hm"] - b for e in ev], color=c, lw=2, label=lab)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_title(title, fontsize=10, color="#191919")
    ax.set_xlabel("fine-tune steps (k)", color="#666666")
    ax.set_ylim(-0.2, 0.1)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
axs[0].set_ylabel("Δ MC-AL (harmonic mean) vs step 0", color="#666666")
fig.suptitle("Held-out MC acceptance length change during adversarial fine-tuning of CD5 (Sigma MC-AL = +0.76; collapsed runs clipped at -0.2)",
             fontsize=11, color="#191919")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=130)
