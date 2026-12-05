# Sigma coupling distillation

Distill the one-call diffusion drafter of [Nemotron-Labs-Sigma-distill-spec-3B](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-distill-spec-3B) (26 layers) into a few-layer drafter for lossless speculative sampling.

The student is a few of Sigma's own layers that read Sigma's KV cache. It is trained so that, **for the same noise z**, its 32-token draft matches Sigma's draft slot by slot in total variation (TV).

| Drafter (WildChat writing, T=1, 1×H200) | Tokens / round | Draft latency | Speedup vs AR |
|---|---:|---:|---:|
| Sigma self-spec (26 layers) | 4.48 | 14.5 ms | 1.47× |
| Ours, 5 layers, 60k steps | 3.27 | 3.8 ms | 1.42× |

## Setup

```bash
git clone https://github.com/pengzhangzhi/sigma-coupling-distill && cd sigma-coupling-distill
pip install -r requirements.txt     # Python 3.12, pinned torch 2.9.1 / transformers 4.57.3
bash scripts/download.sh            # Sigma weights (HF cache) + data + a trained 5-layer drafter -> data/
python scripts/check.py             # correctness checks, ~10 min on one GPU
```

Set `HF_HOME` to a large disk first. Sigma is 6 GB. `SCD_DATA` and `SCD_RUNS` move `data/` and `runs/`.

## Data

The data is WildChat-1M English prompts from the writing task: 50k for training and 100 held out (`data/wildchat_writing_heldout.jsonl`). Training uses **on-policy** replies sampled from Sigma's AR head at T=1, not the dataset's own replies. `download.sh` fetches the replies we used, about 49k rows and 19M tokens. To regenerate them, which takes about 2 H200-hours per 25k rows:

```bash
python scripts/gen_onpolicy.py --start 0     --n 25000 --seed 0 --out data/onpolicy_train_25k.pt
python scripts/gen_onpolicy.py --start 25000 --n 25000 --seed 2 --out data/onpolicy_train_25k_b.pt
python scripts/gen_onpolicy.py --src data/wildchat_writing_heldout.jsonl --n 100 --seed 1 --out data/onpolicy_heldout.pt
```

## Training

```bash
python scripts/train.py --run cd5 --n_layers 5 --steps 60000                        # 1 GPU, ~5 h on H200
torchrun --nproc_per_node 2 scripts/train.py --run cd15 --n_layers 15 --steps 200000  # 2 GPUs, same global batch
```

- **Student:** `--n_layers` copies of Sigma's layers, evenly spaced with the first and last included (5 → 0, 6, 12, 19, 25), plus the final norm. The noise projection and diffusion head stay frozen.
- **Loss:** TV(student q(·|z, prefix), Sigma q(·|z, prefix)). Each batch holds 8 rows with 16 random 32-token blocks each, and slot k is weighted by exp(−k/7).
- **Optimizer:** AdamW at lr 3e-5 with warmup, then cosine down to 10% of lr. EMA 0.999.
- **Outputs:** everything goes to `runs/<run>/`:
  - `latest.pt`: resume state. Rerunning the same command resumes.
  - `step-*.pt`: EMA weights saved during training.
  - `best.pt`: the checkpoint with the best held-out expected AL.
  - `eval.jsonl`: held-out metrics every 1k steps.
- **Continuing a run to more steps:** `--init_from runs/cd5/latest.pt --steps 200000`. The learning rate re-warms to the longer schedule over 1k steps.
- **Slurm:** an example job script is in `slurm/train.sbatch`.

## Evaluation

```bash
python scripts/eval_offline.py data/cd5_tv_60k.pt runs/cd15/best.pt              # ~3 min / checkpoint, any GPU
python scripts/eval_speed.py --name final cd5=data/cd5_tv_60k.pt --seeds 3          # ~1 h / drafter, real decoding
```

- **Offline (teacher-forced, on-policy held-out):**
  - expected AL, in tokens per round including the bonus token;
  - teacher–student TV;
  - top-1 agreement with Sigma's drafter.
- **Speed:** real batch-size-1 decoding on the 100 held-out prompts, up to 512 tokens. Reported for AR sampling, Sigma self-spec and each drafter: tokens per round, draft latency, tok/s and speedup vs AR, with paired bootstrap 95% CIs. The methods share seeds and are interleaved on one GPU, so run every method on the **same GPU type**. The pinned versions reproduce our per-prompt results exactly.

Offline AL is much higher than real AL, because long copy-like runs dominate the per-position average. Compare drafters on real AL.

## Code

```
scd/sigma.py     load Sigma; one-call draft inputs/logits; packed multi-block drafting over the KV cache
scd/student.py   student = copied Sigma layers; layer choice; checkpoint loading
scd/distill.py   the coupling TV loss
scd/data.py      prompts, chat template, token rows, batching, block sampling
scd/metrics.py   offline expected AL / TV / agreement
scd/spec.py      lossless T=1 speculative sampling, AR sampling, greedy reference loop
scripts/         download, gen_onpolicy, train, eval_offline, eval_speed, check
```
