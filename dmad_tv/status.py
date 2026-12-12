"""Compare gan2 runs: python dmad_tv/status.py r1-*  (held-out EMA metrics per eval step + latest train stats)."""
import glob
import json
import os
import sys

R = os.environ.get("SCD_RUNS", "/work/zp70/sigma_cd/runs")
K = [("expected_al", "expAL"), ("mc_al_hm", "mcHM"), ("mc_al", "mcAL"), ("tv_diff", "tvT"), ("tv_ar", "tvAR"),
     ("top1_diff", "top1"), ("sens_student", "sens"), ("ent_S", "ent"), ("heldD_T", "dT"), ("heldD_R", "dR")]
runs = sorted({d for p in sys.argv[1:] for d in glob.glob(os.path.join(R, p))})
for d in runs:
    ev = [json.loads(x) for x in open(os.path.join(d, "eval.jsonl"))] if os.path.exists(os.path.join(d, "eval.jsonl")) else []
    tr = open(os.path.join(d, "train.jsonl")).readlines()[-1] if os.path.exists(os.path.join(d, "train.jsonl")) else None
    print(f"== {os.path.basename(d)}" + (f"  (train step {json.loads(tr)['step']}, {json.loads(tr)['step_time_s']:.2f}s/step, "
          f"accD {json.loads(tr)['accD_T']:.2f}/{json.loads(tr)['accD_R']:.2f}, L_GT {json.loads(tr)['L_GT']:.2f} L_GR {json.loads(tr)['L_GR']:.2f})" if tr else ""))
    print("  step " + " ".join(f"{n:>6s}" for _, n in K))
    for e in ev:
        print(f"  {e['step']:>4d} " + " ".join(f"{e.get('ema/' + k, float('nan')):6.3f}" for k, _ in K))
