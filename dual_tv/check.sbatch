#!/bin/bash
#SBATCH -p h200-hp -A azhanglab_h200_hp --qos=azhanglab_h200 --gres=gpu:h200:1 -c 8 --mem=160G -t 2:00:00 -J dual-check
#SBATCH -o /work/zp70/sigma_cd/logs/dual-check-%j.out
source /work/zp70/sigma_cd/env.sh
export SCD_DATA=/work/zp70/scd_release SCD_RUNS=/work/zp70/sigma_cd/runs SCD_SIGMA=/work/zp70/sigma_cd/hf/hub/models--nvidia--Nemotron-Labs-Sigma-distill-spec-3B/snapshots/9769b2d388000e0ff61736d26359074efbf0dc9d
cd /work/zp70/sigma-coupling-distill
nvidia-smi -L
$PY dual_tv/check_dual.py --ar
R=/work/zp70/sigma_cd/runs; rm -rf $R/scratch-dual-base $R/scratch-dual-l0 $R/scratch-dual-l1
echo "=== baseline train.py 30 steps"
$PY scripts/train.py --run scratch-dual-base --steps 60000 --max_steps_this_job 30 --log_every 10 | grep '^{"step"'
echo "=== train_dual.py lambda 0, decomposition every 10 steps"
$PY dual_tv/train_dual.py --run scratch-dual-l0 --lambda_ar 0 --decomp_every 10 --steps 60000 --max_steps_this_job 30 --log_every 10 | grep '^{"step"'
echo "=== train_dual.py lambda 1, 300 steps (timing)"
$PY dual_tv/train_dual.py --run scratch-dual-l1 --lambda_ar 1 --steps 60000 --max_steps_this_job 300 --log_every 50 --eval_every 100000 | grep '^{"step"'
cat $R/scratch-dual-l1/grad_decomp.jsonl
echo DONE
