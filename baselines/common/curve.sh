#!/bin/bash
# Learning curves: real-loop AL (shared loop, 1 seed, 100 test prompts, no AR) for every step-<10k multiple>.pt of each
# run, as checkpoints appear; exits when every run has its final checkpoint evaluated.
#   CURVE="dflash=baselines.dspark.drafter:bl-dflash-60k dspark=baselines.dspark.drafter:bl-dspark-60k ..." bash curve.sh
source /work/zp70/sigma_cd/env.sh  # defines $PY (not exported by the job wrapper)
FINAL=${FINAL:-1000000}
while true; do
  left=0
  for item in $CURVE; do
    name=${item%%=*}; rest=${item#*=}; mod=${rest%%:*}; run=${rest#*:}
    for s in ${STEPS:-10000 20000 30000 40000 50000 60000}; do
      [ $s -gt $FINAL ] && continue
      out=$SCD_RESULTS/baselines/curve_${name}_$s/summary.json
      [ -f $out ] && continue
      ck=$SCD_RUNS/$run/step-$s.pt
      if [ -f $ck ]; then
        $PY baselines/common/bench.py --name curve_${name}_$s --seeds 0 --no_ar $name=py:$mod:$ck && \
        $PY baselines/common/bench.py --name curve_${name}_$s --summarize | tail -1
      else left=1; fi
    done
  done
  [ $left = 0 ] && break
  sleep 600
done
