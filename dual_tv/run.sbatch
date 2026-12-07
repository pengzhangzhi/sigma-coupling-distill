#!/bin/bash
# GPUs 0-1: dual-teacher training (DDP, same global batch as the 1-GPU baseline). GPU 2: real-AL curve (1 seed) every
# 10k steps. Then: paired 3-seed eval (AR, Sigma, TV-only baseline, dual) on GPU 2; offline metrics + lossless on GPU 0.
#SBATCH -p h200-hp -A azhanglab_h200_hp --qos=azhanglab_h200 --gres=gpu:h200:3 -c 24 --mem=360G -t 16:00:00 -J dual-run
#SBATCH -o /work/zp70/sigma_cd/logs/dual-run-%j.out
source /work/zp70/sigma_cd/env.sh
export SCD_DATA=/work/zp70/scd_release SCD_RUNS=/work/zp70/sigma_cd/runs SCD_SIGMA=/work/zp70/sigma_cd/hf/hub/models--nvidia--Nemotron-Labs-Sigma-distill-spec-3B/snapshots/9769b2d388000e0ff61736d26359074efbf0dc9d
cd /work/zp70/sigma-coupling-distill
RUN=${RUN:-cd5-dual-l1}; R=$SCD_RUNS/$RUN; BASE=/work/zp70/scd_release/cd5_tv_60k.pt; OUTD=/work/zp70/sigma_cd/results/dual
L=/work/zp70/sigma_cd/logs; mkdir -p $OUTD
nvidia-smi -L
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --standalone --nproc_per_node 2 dual_tv/train_dual.py --run $RUN --lambda_ar 1 \
  --steps 60000 > $L/dual-train-$SLURM_JOB_ID.log 2>&1 &
TP=$!
for s in 10000 20000 30000 40000 50000 60000; do
  until [ -f $R/step-$s.pt ] || ! kill -0 $TP 2>/dev/null; do sleep 30; done
  [ -f $R/step-$s.pt ] || break
  sleep 10
  CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_speed.py --no_ref --seeds 1 --name curve_dual_$s --out_dir $OUTD/curve \
    dual=$R/step-$s.pt >> $L/dual-curve-$SLURM_JOB_ID.log 2>&1
done
wait $TP; echo "train exit $?"
CUDA_VISIBLE_DEVICES=0 bash -c "$PY dual_tv/check_dual.py --lossless $R/step-60000.pt; \
  $PY scripts/eval_offline.py $BASE $R/step-60000.pt --out $OUTD/offline.json" > $L/dual-offline-$SLURM_JOB_ID.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_speed.py --name final3 --seeds 3 --out_dir $OUTD cd5_tv=$BASE dual=$R/step-60000.pt \
  > $L/dual-final-$SLURM_JOB_ID.log 2>&1
echo "final exit $?"; wait; echo DONE
