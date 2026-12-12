#!/bin/bash
#SBATCH -p cellbio-dgx-low -A chatterjee --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=120G -t 1:00:00 -J gan2-smoke
#SBATCH -o /work/zp70/sigma_cd/logs/gan2-smoke-%j.out
source /work/zp70/sigma-coupling-distill/imle_tv/env.sh
cd /work/zp70/sigma-coupling-distill
T=/tmp/gan2smoke_$SLURM_JOB_ID
for cfg in "--critic ar --input sample --sn 1 --tv_w 1 --lam_t 0.04 --lam_r 0.04" "--critic ar --input soft --sn 1"; do
  rm -rf $T
  $PY dmad_tv/train_gan2.py --run s --runs_dir $T --steps 20 --eval_every 10 --eval_rows 3 --mcal_rows 3 --diag_every 5 --log_every 5 --save_every 10 --lr 2e-6 --d_lr 2e-5 $cfg 2>&1 | grep -v -i warn | tail -8
  python3 -c "import json;[print({k:(round(v,3) if isinstance(v,float) else v) for k,v in json.loads(l).items() if k in ('step','L_TV','L_GT','L_GR','LD_T','LD_R','accD_T','accD_R','gnG_pre','step_time_s')}) for l in open('$T/s/train.jsonl')]"
  cat $T/s/diag.jsonl
done
