#!/bin/bash
# Real-loop eval of one DMAD checkpoint on H200 (3 paired seeds, 100 prompts, T=1); paired against cd5_tv in speed_q10k.jsonl (same GPU type, deterministic seeds).
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:1 -c 8 --mem=100G -t 6:00:00 -J dmad-h200ev
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-h200ev-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
$PY scripts/eval_speed.py --no_ref --name dmad_$S --seeds 3 --out_dir /work/zp70/sigma_cd/results/dmad/h200 dmad=$SCD_RUNS/cd5-dmad/add-$S.pt 2>&1 | grep -v Warning
