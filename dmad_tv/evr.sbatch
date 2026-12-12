#!/bin/bash
# Paired real-loop eval (one job, methods interleaved per prompt, same seeds). ARGS = name=ckpt ...
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:1 -c 8 --mem=100G -t 20:00:00
#SBATCH -o /work/zp70/sigma_cd/logs/evr-%x-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
$PY scripts/eval_speed.py --no_ref --name $NAME --seeds ${SEEDS:-6} --out_dir /work/zp70/sigma_cd/results/dmad/h200 $ARGS 2>&1 | grep -v Warning
