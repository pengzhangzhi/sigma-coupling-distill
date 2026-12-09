#!/bin/bash
# IMLE-TV fine-tuning of CD5 (200k additional steps), 4x A100 DDP (same global batch as 1 GPU). Requeue resumes.
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:4 -c 32 --mem=400G -t 4-00:00:00 -J imle-train --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/imle-train-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
nvidia-smi -L
$PY -m torch.distributed.run --standalone --nproc_per_node 4 imle_tv/train_imle.py --run ${RUN:-cd5-imle-k5} --steps 200000 2>&1 | grep -v Warning
