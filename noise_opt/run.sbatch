#!/bin/bash
# sbatch --export=ALL,TGT=teacher,LR=0.1 noise_opt/run.sbatch   (EXTRA= for debug flags)
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=120G -t 8:00:00 -J noiseopt
#SBATCH -o /work/zp70/sigma_cd/logs/noiseopt-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
mkdir -p /work/zp70/sigma_cd/results/noise_opt
$PY noise_opt/noise_opt.py --target $TGT --lr $LR --out /work/zp70/sigma_cd/results/noise_opt/${OUTN:-${TGT}_lr${LR}}.pt $EXTRA 2>&1 | grep -v -i -E "warn|tokenizer|Loading"
