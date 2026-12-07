#!/bin/bash
# Gate 1 (parity, DeepSpec env) + gate 5 (compute.json) + a resume check (40 steps straight vs 25 + resume).
set -e
source /work/zp70/sigma_cd/env.sh  # defines $PY (not exported by a100.sbatch)
[ "$SKIP_PARITY" = 1 ] || \
/work/zp70/deepspec_run/env/bin/python baselines/dspark/parity.py
$PY baselines/dspark/compute.py --n 8
R=$SCD_RUNS
rm -rf $R/bl-dspark-resumeA $R/bl-dspark-resumeB
$PY baselines/dspark/train.py --run bl-dspark-resumeA --variant dspark --steps 40 --save_every 20 --keep_every 40 --log_every 5
$PY baselines/dspark/train.py --run bl-dspark-resumeB --variant dspark --steps 40 --save_every 20 --keep_every 40 --log_every 5 --max_steps_this_job 25
$PY baselines/dspark/train.py --run bl-dspark-resumeB --variant dspark --steps 40 --save_every 20 --keep_every 40 --log_every 5
echo "== resume check (step, loss A, loss B)"
$PY - <<'P'
import json, os
R = os.environ["SCD_RUNS"]
ld = lambda r: {}.__class__((d["step"], d["loss"]) for d in map(json.loads, open(f"{R}/{r}/train.jsonl")))
a, b = ld("bl-dspark-resumeA"), ld("bl-dspark-resumeB")
for s in sorted(a): print(s, a[s], b.get(s))
P
rm -f $R/bl-dspark-resumeA/latest.pt $R/bl-dspark-resumeB/latest.pt
