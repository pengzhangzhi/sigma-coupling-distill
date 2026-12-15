#!/bin/bash
# sbatch --export=ALL,ARGS="--arch tf --lr 3e-4 --run tf_lr3e-4" -J np-tf3 noise_policy/train.sbatch   (requeues on preemption; resumes)
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:1 -c 8 --mem=120G -t 23:00:00 --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/np-%x-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
$PY ${SCRIPT:-noise_policy/train_policy.py} $ARGS 2>&1 | grep -v -i -E "warn|tokenizer|Loading"
