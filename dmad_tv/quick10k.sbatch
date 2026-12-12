#!/bin/bash
# 10k inspection: real-loop AL of CD5 vs DMAD-10k, interleaved on one H200 (3 paired seeds, 100 prompts, T=1).
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:1 -c 8 --mem=100G -t 6:00:00 -J dmad-q10k
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-q10k-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
R=$SCD_RUNS/cd5-dmad
until [ -f $R/add-10000.pt ]; do sleep 30; done; sleep 30
$PY scripts/eval_speed.py --no_ref --name q10k --seeds 3 --out_dir /work/zp70/sigma_cd/results/dmad/h200 cd5_tv=/work/zp70/scd_release/cd5_tv_60k.pt dmad_10k=$R/add-10000.pt 2>&1 | grep -v Warning
