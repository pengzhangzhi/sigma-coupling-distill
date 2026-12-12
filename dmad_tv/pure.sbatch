#!/bin/bash
# Pure DMAD fine-tuning of CD5, 10k steps, 4x H200 DDP. Runs check_pure.py first (1 GPU), then training.
#SBATCH -p scavenger-h200 -A azhanglab_h200_s --qos=azhanglab_h200 --gres=gpu:h200:4 -c 32 --mem=400G -t 8:00:00 -J dmad-pure --requeue
#SBATCH -o /work/zp70/sigma_cd/logs/dmad-pure-%j.out --open-mode=append
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
nvidia-smi -L
R=$SCD_RUNS/cd5-dmad-pure
if [ ! -f $R/latest.pt ]; then
  CUDA_VISIBLE_DEVICES=0 $PY dmad_tv/check_pure.py 2>&1 | grep -v Warning | tee /work/zp70/sigma_cd/logs/dmad-pure-check.log
  grep -q "ALL PASS" /work/zp70/sigma_cd/logs/dmad-pure-check.log || { echo "CHECK FAILED"; exit 1; }
fi
$PY -m torch.distributed.run --standalone --nproc_per_node 4 dmad_tv/train_pure.py --run cd5-dmad-pure --steps 10000 \
  --lr 2e-6 --d_lr 2e-5 --eval_every 1000 --ref_disc $SCD_RUNS/cd5-dmad/disc-70000.pt 2>&1 | grep -v Warning
