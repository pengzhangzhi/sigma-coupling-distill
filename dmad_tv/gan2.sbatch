#!/bin/bash
# Generic train_gan2.py launcher. Usage:
#   sbatch -J <run> <partition flags> --export=ALL,RUN=<run>,NG=<gpus>,ARGS="<gan2 flags>" dmad_tv/gan2.sbatch
#SBATCH -c 16 --mem=200G -t 12:00:00 --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/gan2-%x-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
nvidia-smi -L
$PY -m torch.distributed.run --standalone --nproc_per_node ${NG:-2} dmad_tv/train_gan2.py --run $RUN --steps ${STEPS:-10000} \
  --lr ${GLR:-2e-6} --d_lr ${DLR:-2e-5} --eval_every ${EV:-1000} $ARGS 2>&1 | grep -v -i warn
