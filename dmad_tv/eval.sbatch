#!/bin/bash
# Real-loop evals on A100 (same GPU type and protocol as the CD5 / Sigma reference in results/imle/speed_ref*):
# step-0 reproduction (1 seed), then every 10k DMAD checkpoint as it appears (100 prompts x 3 paired seeds, T=1).
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:2 -c 16 --mem=200G -t 4-00:00:00 -J dmad-eval --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-eval-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
R=$SCD_RUNS/${RUN:-cd5-dmad}; O=/work/zp70/sigma_cd/results/dmad; L=/work/zp70/sigma_cd/logs
mkdir -p $O/curve $O/claims; rm -rf $O/claims/*
worker() {
  g=$1
  while true; do
    left=0
    for s in 0 $(seq 10000 10000 200000); do
      [ -f $O/curve/speed_dmad_${s}_summary.json ] && continue
      left=1
      [ -f $R/add-$s.pt ] || continue
      mkdir $O/claims/$s 2>/dev/null || continue
      sleep 20
      n=3; [ $s = 0 ] && n=1
      CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_speed.py --no_ref --name dmad_$s --seeds $n --out_dir $O/curve dmad=$R/add-$s.pt >> $L/dmad-eval-curve.log 2>&1
    done
    [ $left = 0 ] && break
    sleep 120
  done
}
nvidia-smi -L
worker 0 & worker 1 & wait; echo DONE
