"""EXP-003 progress table. python noise_opt/status3.py"""
import glob, json, os
D = os.environ.get("NO_RESULTS", "/work/zp70/sigma_cd/results/noise_opt") + "/exp003"
K = ["mc_hm", "mc_am", "tvR_w", "tvT_w", "exp_al", "sens", "ent", "z_norm", "dz_rel"]
for d in sorted(glob.glob(D + "/*")):
    if os.path.basename(d) == "smoke" or not os.path.exists(d + "/eval.jsonl"):
        continue
    ev = [json.loads(x) for x in open(d + "/eval.jsonl")]
    tr = open(d + "/train.jsonl").readlines()[-1] if os.path.exists(d + "/train.jsonl") else "{}"
    t = json.loads(tr)
    print(f"== {os.path.basename(d)}  train step {t.get('step')} loss {t.get('loss', 0):.4f} {t.get('s_per_step', 0):.2f}s/step")
    print("  step " + " ".join(f"{k:>7s}" for k in K))
    for e in ev:
        print(f"  {e['step']:>5d} " + " ".join(f"{e[k]:7.3f}" for k in K))
