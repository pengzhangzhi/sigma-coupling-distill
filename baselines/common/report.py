"""Final baseline table + 3 plots from results/baselines/{final,final_eagle}/summary.json, curves, compute files.
Writes baselines/results/{final_table.md, final.json, al_vs_compute.png, accept_by_position.png, al_vs_latency.png}.

  python baselines/common/report.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BL = os.path.dirname(HERE)
OUT = os.path.join(BL, "results")
RES = os.path.join(os.environ.get("SCD_RESULTS", "/work/zp70/sigma_cd/results"), "baselines")
RUNS = os.environ.get("SCD_RUNS", "/work/zp70/sigma_cd/runs")


def load(name):
    p = os.path.join(RES, name, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


main, eag = load("final"), load("final_eagle")
M = dict(main["methods"])
AR = {"final": main["ar_tok_per_s"]}
if eag:
    for k, v in eag["methods"].items():
        if k.startswith("eagle3"):
            M[k] = v
    AR["eagle"] = eag["ar_tok_per_s"]


def gpu_hours(run, n_gpus):
    """Measured: sum over train.jsonl records of step_time_s x steps covered, x GPUs."""
    p = os.path.join(RUNS, run, "train.jsonl")
    if not os.path.exists(p):
        return None
    last, tot = 0, 0.0
    for l in open(p):
        r = json.loads(l)
        if "step_time_s" in r:
            tot += r["step_time_s"] * (r["step"] - last)
        last = r["step"]
    return n_gpus * tot / 3600


cj = lambda f: json.load(open(os.path.join(BL, f)))
ds = cj("dspark/compute.json")
fm_t, fm_s = cj("flashmap/compute_flow.json"), cj("flashmap/compute_map.json")
COMP = {  # trainable params, FLOPs/step (incl. frozen Sigma forward), steps, measured GPU-h (hardware)
    "eagle3": (cj("eagle3/compute.json")["trainable_params"], cj("eagle3/compute.json")["flops_per_train_step"] * 0.87, 60000,
               gpu_hours("bl-eagle3-60k", 1), "A100"),
    "dflash": (ds["dflash"]["trainable_params"], ds["dflash"]["flops_per_step"], 60000, gpu_hours("bl-dflash-60k", 1), "A100"),
    "dspark": (ds["dspark"]["trainable_params"], ds["dspark"]["flops_per_step"], 60000, gpu_hours("bl-dspark-60k", 1), "H200"),
    "dflash2": (cj("dflash2/compute.json")["params_trainable"], cj("dflash2/compute.json")["flops_per_step"], 60000,
                gpu_hours("bl-dflash2-60k", 1), "A100"),
}
ft = fm_t.get("flops_per_step") or fm_t.get("flops_per_train_step")
fs = fm_s.get("flops_per_step") or fm_s.get("flops_per_train_step")
ptr = fm_t.get("trainable_params") or fm_t.get("params_trainable")
gh_fm = (gpu_hours("bl-flashmap-teacher", 2) or 0) + (gpu_hours("bl-flashmap-distill", 2) or 0)
COMP["flashmap"] = (ptr, None, None, gh_fm, "H200", 60000 * ft + 36000 * fs)
cdp = os.path.join(OUT, "cd5_compute.json")
cd = json.load(open(cdp)) if os.path.exists(cdp) else None
if cd:
    COMP["cd5"] = (cd["trainable_params"], cd["flops_per_step"], 60000, cd["train_gpu_hours"], "H200")


def total_flops(k):
    c = COMP.get(k)
    if c is None:
        return None
    return c[5] if len(c) > 5 else c[1] * c[2]


ROWS = [  # (label, shared key, native key, compute key)
    ("EAGLE-3 (chain, 7 drafts)", "eagle3", "eagle3_nat", "eagle3"),
    ("DFlash", "dflash", "dflash_nat", "dflash"),
    ("DFlash2", "dflash2", "dflash2_nat", "dflash2"),
    ("DSpark", "dspark", "dspark_nat", "dspark"),
    ("FlashMap (1-step)", "flashmap1", "flashmap1_nat", "flashmap"),
    ("FlashMap (2-step)", "flashmap2", "flashmap2_nat", "flashmap"),
    ("Sigma self-speculation", "sigma", None, None),
    ("Ours (CD5)", "cd5", None, "cd5"),
]
EXTRA = [
    ("DFlash objective on CD5's architecture (earlier run)", "dflash_ours", "dflash_ours_nat", None),
    ("FlashMap 1-step, ckpt chosen on validation (distill 12k)", "flashmap1_valsel", "flashmap1_valsel_nat", "flashmap"),
    ("FlashMap 2-step, ckpt chosen on validation (distill 12k)", "flashmap2_valsel", None, "flashmap"),
    ("FlashMap flow teacher, 1 Euler step (no distillation)", "flashmap_teacher1", None, None),
]
f2 = lambda x, d=2: "—" if x is None else f"{x:.{d}f}"


def row(label, s, n, c):
    r, rn = M.get(s), M.get(n) if n else None
    if r is None:
        return f"| {label} | " + " | ".join(["pending"] * 9) + " |"
    cc = COMP.get(c) if c else None
    par = f"{cc[0] / 1e6:.0f}M" if cc and cc[0] else "—"
    gh = f"{cc[3]:.1f} ({cc[4]})" if cc and cc[3] else "—"
    al = f"{r['AL']:.2f} ± {r['AL_sd_seeds']:.2f}"
    nat = "—" if rn is None else f"{rn['AL']:.2f} / {rn['ms_round']:.1f} / {rn['speedup']:.2f}×"
    return (f"| {label} | {par} | {gh} | {al} | {r['drafts_per_round']:.0f} | {r['ms_draft']:.1f} | {r['ms_round']:.1f} | "
            f"{r['tok_per_s']:.1f} | {r['speedup']:.2f}× [{r['speedup_ci'][0]:.2f}, {r['speedup_ci'][1]:.2f}] | {nat} |")


hdr = ("| Method | Trainable params | Train GPU-h | Real AL ↑ (mean ± sd over 3 seeds) | Drafts / round | Draft ms ↓ | "
       "Round ms ↓ | Tok/s ↑ | Speedup ↑ [95% CI] | Native loop: AL / round ms / speedup |\n|" + "---|" * 10)
gpu = sorted(set(main["gpu"]) | set(eag["gpu"] if eag else []))
lines = [f"Shared loop (Sigma's loop, bonus encoded separately) unless noted; {main['pairs']} (prompt, seed) pairs; GPU {gpu}; "
         f"AR {AR['final']:.1f} tok/s" + (f" (EAGLE-3 job: {AR['eagle']:.1f})" if eag else "") + ".", "",
         "| AR | — | — | 1.00 | — | — | " + f"{1000 / AR['final']:.1f} | {AR['final']:.1f} | 1.00× | — |".replace("| — | — | 1.00 |", "| — | — | 1.00 |"),
         ]
lines = lines[:2] + [hdr] + [lines[2]] + [row(*r) for r in ROWS] + ["", "Extra rows:", "", hdr] + [row(*r) for r in EXTRA]
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "final_table.md"), "w").write("\n".join(lines) + "\n")
json.dump({"methods": M, "ar_tok_per_s": AR, "compute": {k: list(v) for k, v in COMP.items()},
           "total_train_flops": {k: total_flops(k) for k in COMP}}, open(os.path.join(OUT, "final.json"), "w"), indent=1)
print("\n".join(lines))

# ---- plots
COL = {"eagle3": "#c0392b", "dflash": "#2980b9", "dflash2": "#16a085", "dspark": "#8e44ad", "flashmap1": "#d35400",
       "flashmap2": "#e67e22", "sigma": "#7f8c8d", "cd5": "#111111"}
NAME = {"eagle3": "EAGLE-3", "dflash": "DFlash", "dflash2": "DFlash2", "dspark": "DSpark", "flashmap1": "FlashMap 1-step",
        "flashmap2": "FlashMap 2-step", "sigma": "Sigma self-spec", "cd5": "CD5 (ours)"}

# 1 AL vs training compute (curves: 1 seed real AL at checkpoints; final points: 3 seeds)
curves = json.load(open(os.path.join(OUT, "curves.json"))) if os.path.exists(os.path.join(OUT, "curves.json")) else {}
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for k, ck in [("eagle3", "eagle3"), ("dflash", "dflash"), ("dflash2", "dflash2"), ("dspark", "dspark")]:
    if k in curves and COMP[ck][1]:
        xs = [p["step"] * COMP[ck][1] for p in curves[k]]
        ax.plot(xs, [p["AL"] for p in curves[k]], "o-", color=COL[k], label=NAME[k], ms=3)
if "flashmap1" in curves:
    xs = [60000 * ft + p["step"] * fs for p in curves["flashmap1"]]
    ax.plot(xs, [p["AL"] for p in curves["flashmap1"]], "o-", color=COL["flashmap1"], label="FlashMap 1-step (distill steps)", ms=3)
if "cd5" in COMP and "cd5" in M:
    ax.plot([total_flops("cd5")], [M["cd5"]["AL"]], "*", color=COL["cd5"], ms=14, label="CD5 (ours, 60k)")
ax.axhline(M["sigma"]["AL"], color=COL["sigma"], ls="--", lw=1, label="Sigma self-spec (no training)")
ax.set_xscale("log"); ax.set_xlabel("training FLOPs (incl. frozen Sigma forward)"); ax.set_ylabel("real AL (tokens / round)")
ax.set_title("Real AL vs training compute (curves: 1 seed; star: 3 seeds)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "al_vs_compute.png"), dpi=150); plt.close(fig)

# 2 acceptance probability by draft position (conditional: P(accept j | accepted 1..j-1)), shared loop
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for k in ["eagle3", "dflash", "dflash2", "dspark", "flashmap1", "flashmap2", "sigma", "cd5"]:
    if k in M:
        c = [x for x in M[k]["accept_conditional"] if x is not None]
        c = c[: int(round(M[k]["drafts_per_round"]))]
        ax.plot(range(1, len(c) + 1), c, "-", color=COL[k], label=NAME[k], lw=2 if k == "cd5" else 1.2)
ax.set_xlabel("draft position j"); ax.set_ylabel("P(accept j | accepted 1..j-1)"); ax.set_ylim(0, 1); ax.grid(alpha=.3)
ax.set_title("Acceptance by draft position (shared loop, 3 seeds x 100 prompts)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "accept_by_position.png"), dpi=150); plt.close(fig)

# 3 AL vs total round latency (shared = filled, native = hollow); Pareto frontier over all points
fig, ax = plt.subplots(figsize=(6.4, 4.2))
pts = []
for k in ["eagle3", "dflash", "dflash2", "dspark", "flashmap1", "flashmap2", "sigma", "cd5"]:
    for suf, mk in [("", "o"), ("_nat", "s")]:
        r = M.get(k + suf)
        if r:
            ax.plot(r["ms_round"], r["AL"], mk, color=COL[k], mfc=COL[k] if suf == "" else "none", ms=7,
                    label=NAME[k] if suf == "" else None)
            pts.append((r["ms_round"], r["AL"]))
pts.sort()
fr, best = [], -1
for x, y in pts:
    if y > best:
        fr.append((x, y)); best = y
ax.step([p[0] for p in fr], [p[1] for p in fr], where="post", color="k", lw=.8, ls=":", label="Pareto frontier")
for t in [1.5, 2, 3]:  # iso-throughput lines: tok/s = AL / round  ->  AL = t * AR_speed * round
    xs = [20, 100]
    ax.plot(xs, [t * AR["final"] * x / 1000 for x in xs], color="0.85", lw=.8, zorder=0)
    ax.text(26, t * AR["final"] * 26 / 1000, f"{t}x AR", fontsize=6, color="0.5", rotation=20)
ax.set_xlabel("round latency (ms; draft + verify + rest)"); ax.set_ylabel("real AL (tokens / round)")
ax.set_xlim(20, 100); ax.set_ylim(0, max(p[1] for p in pts) * 1.15); ax.grid(alpha=.3)
ax.set_title("AL vs round latency (filled: shared loop, hollow: native loop)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "al_vs_latency.png"), dpi=150); plt.close(fig)
print("wrote", OUT)
