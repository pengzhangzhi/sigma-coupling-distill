"""EXP-003 v2 progress table.  python noise_policy/status.py"""
import glob, json, os
D = os.environ.get("NP_RESULTS", "/work/zp70/sigma_cd/results/noise_policy")
K = ["mc_hm", "mc_am", "tvR_w", "tvR", "tvT_w", "exp_al", "sens", "ent", "z_norm", "dz_rel"]
for d in sorted(glob.glob(D + "/*")):
    if "smoke" in d or not os.path.exists(d + "/eval.jsonl"):
        continue
    ev = {(e["step"], e["w"]): e for e in map(json.loads, open(d + "/eval.jsonl"))}  # last write wins (resumes)
    t = json.loads(open(d + "/train.jsonl").readlines()[-1]) if os.path.exists(d + "/train.jsonl") else {}
    print(f"== {os.path.basename(d)}  step {t.get('step')} loss {t.get('loss', 0):.4f} {t.get('s_per_step', 0):.2f}s/step "
          f"gpu_h {t.get('train_gpu_h', 0):.2f}")
    print("  step   w   " + " ".join(f"{k:>7s}" for k in K))
    for (s, w), e in sorted(ev.items()):
        print(f"  {s:>5d} {w:>4s} " + " ".join(f"{e[k]:7.3f}" for k in K))
