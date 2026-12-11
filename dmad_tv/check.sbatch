#!/bin/bash
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:1 -c 8 --mem=200G -t 2:00:00 -J dmad-check
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-check-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
nvidia-smi -L
$PY dmad_tv/check_dmad.py 2>&1 | grep -v Warning
