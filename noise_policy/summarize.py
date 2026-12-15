"""EXP-003 v2 offline table: every run's EMA checkpoints vs step 0 (CD5) on the same 512 held-out blocks / z0 / uniforms,
paired bootstrap 95% CI on dHM (2000 resamples of blocks), and the fraction of the oracle gain (EXP-001 B, per-block
noise optimized against the AR target: +0.757 HM on A100 vs this run's H200 CD5 baseline; deltas are comparable).
  python noise_policy/summarize.py"""
import glob, json, os
import torch
R = "/work/zp70/sigma_cd/results/noise_policy"
ORACLE = 0.757
hm = lambda x: 1 / (1 / x).mean(-1)
rows = []
for d in sorted(glob.glob(R + "/*/done.json")):
    d = os.path.dirname(d); run = os.path.basename(d)
    base = torch.load(f"{d}/eval-raw-0.pt")
    N = base["mc_al"].numel()
    bi = torch.randint(0, N, (2000, N), generator=torch.Generator().manual_seed(0))
    info = json.load(open(f"{d}/done.json"))
    for f in sorted(glob.glob(f"{d}/eval-ema-*.pt"), key=lambda s: int(s.split("-")[-1][:-3])):
        step = int(f.split("-")[-1][:-3]); e = torch.load(f)
        x, b = e["mc_al"], base["mc_al"]
        diff = hm(x[bi]) - hm(b[bi]); dam = x[bi].mean(-1) - b[bi].mean(-1)
        rows.append({"run": run, "step": step, "params": info["n_params"], "gpu_h": info["train_gpu_h"],
                     "tvR_w": e["tvR_w"].mean().item(), "tvR": e["tvR"].mean().item(), "tvT_w": e["tvT_w"].mean().item(),
                     "exp_al": e["exp_al"].mean().item(), "hm": hm(x).item(), "dhm": (hm(x) - hm(b)).item(),
                     "dhm_ci": [diff.quantile(.025).item(), diff.quantile(.975).item()], "am": x.mean().item(),
                     "dam": (x.mean() - b.mean()).item(), "dam_ci": [dam.quantile(.025).item(), dam.quantile(.975).item()],
                     "frac_oracle": (hm(x) - hm(b)).item() / ORACLE, "ent": e["ent"].mean().item(), "sens": e["sens"].mean().item(),
                     "z_norm": e["z_norm"].mean().item(), "dz_rel": e["dz_rel"].mean().item()})
json.dump(rows, open(R + "/summary_offline.json", "w"), indent=1)
print(f"{'run':16s} {'step':>5s} {'tvR_w':>6s} {'tvT_w':>6s} {'expAL':>6s} {'HM':>6s} {'dHM [95% CI]':>23s} {'AM':>6s} {'dAM [95% CI]':>23s} {'%orc':>5s} {'ent':>5s} {'sens':>5s} {'|z|':>5s} {'dz':>5s}")
for r in rows:
    print(f"{r['run']:16s} {r['step']:5d} {r['tvR_w']:6.3f} {r['tvT_w']:6.3f} {r['exp_al']:6.3f} {r['hm']:6.3f} "
          f"{r['dhm']:+.3f} [{r['dhm_ci'][0]:+.3f},{r['dhm_ci'][1]:+.3f}] {r['am']:6.3f} {r['dam']:+.3f} [{r['dam_ci'][0]:+.3f},{r['dam_ci'][1]:+.3f}] "
          f"{100 * r['frac_oracle']:5.1f} {r['ent']:5.2f} {r['sens']:5.3f} {r['z_norm']:5.1f} {r['dz_rel']:5.2f}")
