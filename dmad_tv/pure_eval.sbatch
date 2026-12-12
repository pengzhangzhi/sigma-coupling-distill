#!/bin/bash
# Real-loop evals on H200 (100 prompts x 3 paired seeds, T=1): AR/Sigma/CD5 reference (for speedup + CD5 determinism
# vs speed_q10k), then pure-DMAD 2k/5k/10k as they appear. All paired against cd5_tv on the same GPU type.
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:2 -c 16 --mem=200G -t 12:00:00 -J dmad-pev --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-pev-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
R=$SCD_RUNS/cd5-dmad-pure; O=/work/zp70/sigma_cd/results/dmad/h200; L=/work/zp70/sigma_cd/logs
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_speed.py --name ref --seeds 3 --out_dir $O cd5_tv=/work/zp70/scd_release/cd5_tv_60k.pt >> $L/dmad-pev-ref.log 2>&1 &
(
for s in 2000 5000 10000; do
  until [ -f $R/add-$s.pt ]; do sleep 60; done; sleep 30
  CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_speed.py --no_ref --name pure_$s --seeds 3 --out_dir $O dmad_pure=$R/add-$s.pt >> $L/dmad-pev-pure.log 2>&1
done
) &
wait; echo DONE
