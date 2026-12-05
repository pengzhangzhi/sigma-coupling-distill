"""Offline drafter metrics on the on-policy held-out set (teacher-forced, T=1, identical anchors and z for all drafters):
expected AL (tokens/round incl. bonus), TV to the AR target, teacher-student TV, top-1 agreement with Sigma's drafter.

  python scripts/eval_offline.py runs/cd5/best.pt runs/cd15/step-100000.pt [--out results/offline.json]

Cheap (~3 min per checkpoint) and hardware independent; real speed needs scripts/eval_speed.py.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scd.data import load_rows  # noqa: E402
from scd.metrics import eval_offline  # noqa: E402
from scd.sigma import DraftConsts, load_sigma  # noqa: E402
from scd.student import load_student  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--data", default="onpolicy_heldout.pt")
p.add_argument("--anchors", type=int, default=512, help="blocks per held-out row (512 = all positions)")
p.add_argument("--out", default="")
a = p.parse_args()
torch.backends.cuda.enable_cudnn_sdp(False)

tok, model = load_sigma()
dc = DraftConsts(model)
rows = load_rows(a.data)
results = {}
for path in a.ckpts:  # one drafter at a time (each run sees the same anchors and z: same seed)
    st, ck = load_student(model, path)
    r = eval_offline(model, dc, rows, a.anchors, {"teacher": None, "student": st}, seed=777)
    results[path] = {"step": ck["step"], "layers": ck["layers"], **{k: v for k, v in r.items() if not k.endswith("by_pos")}}
    print(f"{path} (step {ck['step']}): expected AL {r['student/expected_al']:.3f} (Sigma {r['teacher/expected_al']:.3f}) | "
          f"TV to Sigma {r['student/tv_teacher']:.4f} | top-1 agree {r['student/top1_agree_teacher']:.4f}", flush=True)
    del st
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
