#!/bin/bash
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=100G -t 2:00:00 -J dprobe
#SBATCH -o /work/zp70/sigma_cd/logs/dprobe-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
$PY dmad_tv/d_probe.py --run_from $SCD_RUNS/$RUNF 2>&1 | grep -v -i warn | grep -v Loading
