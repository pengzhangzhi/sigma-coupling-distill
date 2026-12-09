#!/bin/bash
# Real-loop evals (A100, 100 held-out prompts x 3 paired seeds, T=1): refs (AR, Sigma, CD5) on GPU 0, then every 20k
# IMLE checkpoint as it appears (3 GPUs, claim by mkdir), then the final interleaved run (AR, Sigma, CD5, IMLE-260k).
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:3 -c 24 --mem=300G -t 4-00:00:00 -J imle-eval --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/imle-eval-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
R=$SCD_RUNS/${RUN:-cd5-imle-k5}; BASE=/work/zp70/scd_release/cd5_tv_60k.pt; O=/work/zp70/sigma_cd/results/imle; L=/work/zp70/sigma_cd/logs
mkdir -p $O/curve $O/claims; rm -rf $O/claims/*   # one eval job at a time: stale claims from a preempted run are void
worker() {
  g=$1
  if [ $g = 0 ] && [ ! -f $O/speed_ref_summary.json ]; then
    CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_speed.py --name ref --seeds 3 --out_dir $O cd5_tv=$BASE >> $L/imle-eval-ref.log 2>&1
  fi
  while true; do
    left=0
    for s in 80000 100000 120000 140000 160000 180000 200000 220000 240000 260000; do
      [ -f $O/curve/speed_imle_${s}_summary.json ] && continue
      left=1
      [ -f $R/step-$s.pt ] || continue
      mkdir $O/claims/$s 2>/dev/null || continue
      sleep 20
      CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_speed.py --no_ref --name imle_$s --seeds 3 --out_dir $O/curve imle=$R/step-$s.pt >> $L/imle-eval-curve.log 2>&1
    done
    [ $left = 0 ] && break
    sleep 120
  done
  if [ $g = 0 ]; then
    CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_speed.py --name final --seeds 3 --out_dir $O cd5_tv=$BASE imle_260k=$R/step-260000.pt >> $L/imle-eval-final.log 2>&1
  fi
}
nvidia-smi -L
worker 0 & worker 1 & worker 2 & wait; echo DONE
