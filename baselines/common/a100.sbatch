#!/bin/bash
# Generic A100 job for the baselines: sbatch --gres=gpu:nvidia_a100-sxm4-80gb:N -J NAME --export=ALL,CMD='...' a100.sbatch
# Runs CMD from the repo root with the pinned env. Override -t / --gres on the sbatch line.
# NOTE: --export splits on commas, so a CMD containing commas (e.g. --seeds 0,1) gets truncated: put such commands in a
# script file and pass CMD="source file.sh".
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=120G -t 24:00:00
#SBATCH -o /work/zp70/sigma_cd/logs/baselines/%x-%j.log
source /work/zp70/sigma_cd/env.sh
export SCD_DATA=/work/zp70/scd_release SCD_SIGMA=/work/zp70/sigma_cd/hf/hub/models--nvidia--Nemotron-Labs-Sigma-distill-spec-3B/snapshots/9769b2d388000e0ff61736d26359074efbf0dc9d
export SCD_RUNS=/work/zp70/sigma_cd/runs SCD_RESULTS=/work/zp70/sigma_cd/results
cd /work/zp70/sigma-coupling-distill && nvidia-smi -L && echo "CMD: $CMD" && eval "$CMD"
