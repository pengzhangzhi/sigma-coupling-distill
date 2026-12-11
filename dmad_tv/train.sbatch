#!/bin/bash
# DMAD-style adversarial coupling distillation of CD5, 4x H200 DDP (same global batch as 1 GPU). Requeue resumes.
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:4 -c 32 --mem=400G -t 24:00:00 -J dmad-train --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-train-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
nvidia-smi -L
$PY -m torch.distributed.run --standalone --nproc_per_node 4 dmad_tv/train_dmad.py --run ${RUN:-cd5-dmad} --steps 200000
