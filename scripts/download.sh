#!/bin/bash
# Download Sigma (pinned revision) and this project's data + a trained 5-layer drafter into ./data.
set -e
cd "$(dirname "$0")/.."
REL=https://github.com/pengzhangzhi/sigma-coupling-distill/releases/download/data-v1
mkdir -p data
huggingface-cli download nvidia/Nemotron-Labs-Sigma-distill-spec-3B --revision 9769b2d388000e0ff61736d26359074efbf0dc9d > /dev/null
for f in onpolicy_heldout.pt onpolicy_train_25k.pt onpolicy_train_25k_b.pt wildchat_writing_50k_prompts.jsonl.gz cd5_tv_60k.pt; do
  [ -f data/$f ] || curl -fsSL --retry 3 -o data/$f $REL/$f
done
[ -f data/wildchat_writing_50k_prompts.jsonl ] || gunzip -k data/wildchat_writing_50k_prompts.jsonl.gz
echo "done: $(ls data | tr '\n' ' ')"
