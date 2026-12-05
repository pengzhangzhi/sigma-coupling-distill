#!/bin/bash
# Example: sbatch --gres=gpu:2 --export=ALL,RUN=cd15,ARGS="--n_layers 15 --steps 200000" slurm/train.sbatch
# Resubmitting the same job resumes from runs/$RUN/latest.pt (use --requeue on preemptible partitions).
#SBATCH -c 16 --mem=240G -t 24:00:00 -J scd-train --requeue
#SBATCH -o logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
NG=$(nvidia-smi -L | wc -l)
torchrun --standalone --nproc_per_node=$NG scripts/train.py --run ${RUN:?} ${ARGS:-}
