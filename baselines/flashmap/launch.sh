#!/bin/bash
# FlashMap long runs on the DGX: stage-1 flow teacher (60k steps, 2 GPUs), then stage-2 flow-map distillation
# (36k steps, 2 GPUs) chained with afterok. Both resume from latest.pt if requeued (partition PreemptMode=REQUEUE).
# NOTE (2026-12-07): the A100s were preempted, so the actual runs were launched on H200 instead (coordinator approved):
#   same commands with -p h200-hp -A azhanglab_h200_hp --qos=azhanglab_h200 --gres=gpu:h200:2 (teacher job 63406269, distill 63406270).
cd /work/zp70/sigma-coupling-distill
TJ=$(sbatch --parsable -J bl-flashmap-teacher --gres=gpu:nvidia_a100-sxm4-80gb:2 -t 3-00:00:00 \
  --export=ALL,CMD='$PY -m torch.distributed.run --standalone --nproc_per_node 2 baselines/flashmap/train.py --stage flow --run bl-flashmap-teacher' \
  baselines/common/a100.sbatch)
DJ=$(sbatch --parsable -J bl-flashmap-distill --dependency=afterok:$TJ --gres=gpu:nvidia_a100-sxm4-80gb:2 -t 3-00:00:00 \
  --export=ALL,CMD='$PY -m torch.distributed.run --standalone --nproc_per_node 2 baselines/flashmap/train.py --stage map --run bl-flashmap-distill --teacher $SCD_RUNS/bl-flashmap-teacher/step-60000.pt --keep_every 6000' \
  baselines/common/a100.sbatch)
echo "teacher $TJ distill $DJ"
